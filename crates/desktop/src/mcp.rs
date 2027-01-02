use std::borrow::Cow;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use desktop_proto::{
    ActParams, FindParams, HostEntryStatus, HostStatus, ListWindowsParams, MenuParams,
    OverlayParams, ReadTextParams, RpcMethod, RpcResult, ScreenshotParams, SessionStartParams,
    SnapshotParams, SnapshotRenderOptions, WaitParams, is_input_value_role, rendered_display_name,
    sanitize_text, write_visible_actions,
};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    JsonObject, ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{ErrorData, ServerHandler, ServiceExt as _};
use serde_json::{Value, json};

use crate::client::DesktopClient;

const INSTRUCTIONS: &str = "Desktop(`host`,def \"local\"). Use `find(query)`/`{query}` over `snapshot`,`@eN` over `screenshot`(`max_width`:0=full). \
`act`:`{steps:[{op:\"click\",ref|query,role?}|{op:\"set_text\",ref|query,text}|{op:\"key\",combo}|{op:\"wait\",until:{kind:\"exists\"|\"gone\"|\"settled\"|\"title_changed\"|\"any_of\"|\"focused_app\",query?,app?,quiet_ms?,conditions?}}|open_app|open_url|open_file|read_text|menu],after?:\"diff\"|\"snapshot\",focus_mode?,release_after?}`(avoid `sleep`). \
`overlay`:`{items:[{target:{ref}|{x,y,width,height}|{x,y}}]}|{clear:true}`.";

#[must_use]
pub fn instructions() -> &'static str {
    INSTRUCTIONS
}

pub struct DesktopMcp {
    client: Arc<DesktopClient>,
}

impl DesktopMcp {
    #[must_use]
    pub fn new(socket_path: PathBuf) -> Self {
        Self::new_with_fleet(socket_path, crate::client::default_fleet_path())
    }

    #[must_use]
    pub fn new_with_fleet(socket_path: PathBuf, fleet_path: PathBuf) -> Self {
        let caller = std::env::var("DESKTOP_CALLER")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "mcp".into());
        Self {
            client: Arc::new(DesktopClient::new_with_fleet(
                socket_path,
                fleet_path,
                caller,
            )),
        }
    }

    pub async fn dispatch(&self, name: &str, mut args: Value) -> Result<Vec<ContentBlock>, String> {
        let host = args
            .as_object_mut()
            .and_then(|m| m.remove("host"))
            .and_then(|v| v.as_str().map(str::to_string));

        let mut snap_opts = SnapshotRenderOptions::default();

        let method = match name {
            "list_hosts" => {
                let hosts = self.client.list_hosts().await;
                return Ok(vec![ContentBlock::text(render_hosts(&hosts))]);
            }
            "status" => RpcMethod::Status,
            "session_start" => {
                let p: SessionStartParams = parse_args(name, args)?;
                RpcMethod::SessionStart(p)
            }
            "session_end" => RpcMethod::SessionEnd,
            "resume" => RpcMethod::Resume,
            "list_windows" => {
                let p: ListWindowsParams = parse_args(name, args)?;
                RpcMethod::ListWindows(p)
            }
            "snapshot" => {
                let p: SnapshotParams = parse_args(name, args)?;
                snap_opts.include_bounds = p.include_bounds;
                RpcMethod::Snapshot(p)
            }
            "find" => {
                let p: FindParams = parse_args(name, args)?;
                RpcMethod::Find(p)
            }
            "screenshot" => {
                let p: ScreenshotParams = parse_args(name, args)?;
                RpcMethod::Screenshot(p)
            }
            "act" => {
                let p: ActParams = parse_args(name, args)?;
                RpcMethod::Act(p)
            }
            "read_text" => {
                let p: ReadTextParams = parse_args(name, args)?;
                RpcMethod::ReadText(p)
            }
            "menu" => {
                let p: MenuParams = parse_args(name, args)?;
                RpcMethod::Menu(p)
            }
            "wait" => {
                let p: WaitParams = parse_args(name, args)?;
                RpcMethod::Wait(p)
            }
            "overlay" => {
                let p: OverlayParams = parse_args(name, args)?;
                RpcMethod::Overlay(p)
            }
            other => {
                return Err(format!("unknown tool {other:?}; call tools/list"));
            }
        };

        let result = self
            .client
            .call(host.as_deref(), method)
            .await
            .map_err(|e| e.to_string())?;

        Ok(render_result_with_options(result, snap_opts))
    }
}

fn tool_usage_hint(name: &str) -> Option<&'static str> {
    match name {
        "overlay" => Some(
            "Expected e.g. {\"items\":[{\"target\":{\"x\":10,\"y\":20,\"width\":200,\"height\":80},\"style\":\"box\",\"label\":\"Look here\",\"color\":\"blue\",\"ttl_ms\":4000}]} or {\"items\":[{\"target\":{\"ref\":\"@e1\"},\"label\":\"Click\",\"sticky\":true}]} or {\"items\":[{\"target\":{\"x\":100,\"y\":100},\"style\":\"pointer\"}]} or {\"clear\":true} (ttl_ms defaults to 15000ms; use width/height, not w/h)",
        ),
        "act" => Some(
            "Expected e.g. {\"steps\":[{\"op\":\"click\",\"ref\":\"@e1\"}],\"after\":\"snapshot\",\"dry_run\":false}",
        ),
        "wait" => Some(
            "Expected e.g. {\"condition\":{\"kind\":\"exists\",\"query\":\"Save\"},\"timeout_ms\":5000,\"after\":\"snapshot\"}",
        ),
        "snapshot" => Some(
            "Expected e.g. {\"app\":\"Safari\",\"window_id\":123,\"include_bounds\":false,\"max_nodes\":80}",
        ),
        "screenshot" => Some(
            "Expected e.g. {\"target\":{\"kind\":\"window\",\"window_id\":123},\"format\":\"jpeg\",\"max_width\":1280}",
        ),
        "find" => Some("Expected e.g. {\"query\":\"Submit\",\"app\":\"Safari\"}"),
        "read_text" => {
            Some("Expected e.g. {\"ref\":\"@e1\"} or {\"window_id\":123,\"mode\":\"selection\"}")
        }
        "menu" => Some("Expected e.g. {\"app\":\"Safari\",\"path\":[\"File\",\"New Tab\"]}"),
        _ => None,
    }
}

fn parse_args<T: serde::de::DeserializeOwned>(name: &str, args: Value) -> Result<T, String> {
    serde_json::from_value(args).map_err(|err| match tool_usage_hint(name) {
        Some(hint) => format!("invalid arguments for {name}: {err}. {hint}"),
        None => format!("invalid arguments for {name}: {err}"),
    })
}

fn format_status_line(st: &HostStatus) -> String {
    let screen = match st.screen_state {
        desktop_proto::ScreenState::Unlocked => "unlocked",
        desktop_proto::ScreenState::DisplayAsleep => "display_asleep",
        desktop_proto::ScreenState::ScreenLocked => "screen_locked",
    };
    let policy = match st.policy_mode {
        desktop_proto::PolicyMode::Open => "open",
        desktop_proto::PolicyMode::Confirm => "confirm",
    };
    let ax = if st.permissions.accessibility {
        "ok"
    } else {
        "missing"
    };
    let sc = if st.permissions.screen_recording {
        "ok"
    } else {
        "missing"
    };
    let lease = match &st.active_lease {
        Some(l) => format!("{} ({})", l.owner, l.session_id),
        None => "none".into(),
    };
    let mut line = format!(
        "{} ({}) v{} · {} · displays={} · ax={} sc={} · policy={} · lease={}",
        st.host, st.os, st.version, screen, st.displays, ax, sc, policy, lease
    );
    if !st.isolated_sessions.is_empty() {
        let _ = write!(line, " · isolated={}", st.isolated_sessions.len());
    }
    line
}

fn render_status(st: &HostStatus) -> String {
    let mut out = format_status_line(st);
    for iso in &st.isolated_sessions {
        let owner = sanitize_text(&iso.owner, 64);
        let session_id = sanitize_text(&iso.session_id, 80);
        let _ = write!(out, "\n  - {owner} ({session_id})");
        if let Some(output) = iso
            .output_name
            .as_deref()
            .map(|s| sanitize_text(s, 64))
            .filter(|s| !s.is_empty())
        {
            let _ = write!(out, " · output={output}");
            if let Some(di) = iso.display_index {
                let _ = write!(out, " (d{di})");
            }
        } else if let Some(di) = iso.display_index {
            let _ = write!(out, " · d{di}");
        }
    }
    out
}

/// Render `list_hosts` concisely (1 line per host, omitting private socket paths on online peers).
#[must_use]
pub fn render_hosts(hosts: &[HostEntryStatus]) -> String {
    if hosts.is_empty() {
        return "no hosts configured".into();
    }
    let mut out = String::new();
    for (i, h) in hosts.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if let Some(st) = &h.status {
            let _ = write!(
                out,
                "{}: online ({}ms) · {}",
                h.alias,
                h.latency_ms,
                format_status_line(st)
            );
        } else {
            let err = sanitize_text(h.error.as_deref().unwrap_or("unreachable"), 120);
            let _ = write!(out, "{}: offline ({}ms) · {}", h.alias, h.latency_ms, err);
        }
    }
    out
}

/// Render an RPC result into compact MCP content blocks using default snapshot options.
#[must_use]
pub fn render_result(result: RpcResult) -> Vec<ContentBlock> {
    render_result_with_options(result, SnapshotRenderOptions::default())
}

/// Render an RPC result into compact MCP content blocks with explicit snapshot rendering options.
#[must_use]
pub fn render_result_with_options(
    result: RpcResult,
    snap_opts: SnapshotRenderOptions,
) -> Vec<ContentBlock> {
    match result {
        RpcResult::Status(st) => vec![ContentBlock::text(render_status(&st))],
        RpcResult::Windows { displays, windows } => {
            vec![ContentBlock::text(render_windows(&displays, &windows))]
        }
        RpcResult::Session {
            lease,
            woke_display,
        } => {
            let ttl_mins = (lease.expires_at - lease.acquired_at).num_minutes().max(0);
            let mut line = format!(
                "session: {} · owner={} · ttl={}m",
                lease.session_id, lease.owner, ttl_mins
            );
            if let Some(apps) = &lease.apps
                && !apps.is_empty()
            {
                let _ = write!(line, " · apps=[{}]", apps.join(","));
            }
            if let Some(output) = &lease.output_name {
                let _ = write!(line, " · output={output}");
                if let Some(di) = lease.display_index {
                    let _ = write!(line, " (d{di})");
                }
            }
            if woke_display {
                line.push_str(" · woke_display");
            }
            vec![ContentBlock::text(line)]
        }
        RpcResult::Released { message } => vec![ContentBlock::text(message)],
        RpcResult::Resumed { message, .. } => vec![ContentBlock::text(message)],
        RpcResult::Snapshot(snap) => {
            vec![ContentBlock::text(
                snap.render_compact_with_options(snap_opts),
            )]
        }
        RpcResult::Find {
            snapshot_id,
            matches,
        } => vec![ContentBlock::text(render_find(&snapshot_id, &matches))],
        RpcResult::Screenshot(shot) => render_screenshot(&shot),
        RpcResult::Act(act) => {
            let mut blocks = Vec::new();
            let mut summary = if act.dry_run {
                format!(
                    "act (dry_run): {}/{} steps planned in {} ms",
                    act.completed, act.total, act.duration_ms
                )
            } else {
                format!(
                    "act: {}/{} steps succeeded in {} ms",
                    act.completed, act.total, act.duration_ms
                )
            };
            if act.stopped_early {
                summary.push_str(" (stopped early)");
            } else if act.paused_early {
                if let Some(step) = act.paused_step {
                    let _ = write!(summary, " (paused by user at step {step})");
                } else {
                    summary.push_str(" (paused by user)");
                }
            }
            if act.released {
                summary.push_str(" · session released");
            }
            if let Some(err) = &act.error {
                let _ = write!(summary, "\nerror: {err}");
            }
            for step in &act.steps {
                let detail = if step.used_background {
                    step.detail
                        .strip_suffix(" (background)")
                        .unwrap_or(&step.detail)
                } else {
                    step.detail.as_str()
                };
                let confirm_tag = match step.confirmed {
                    Some(true) => "confirmed, ",
                    Some(false) => "denied, ",
                    None => "",
                };
                let _ = write!(
                    summary,
                    "\n  [{}] {} ({}{}{}ms): {}",
                    step.index,
                    step.op,
                    confirm_tag,
                    if step.used_background { "bg, " } else { "" },
                    step.duration_ms,
                    detail
                );
                for warning in &step.warnings {
                    let _ = write!(summary, "\n    warning: {warning}");
                }
            }
            if let Some(diff) = &act.diff {
                summary.push_str("\n\n");
                summary.push_str(&diff.render_compact());
            }
            if let Some(snap) = &act.snapshot {
                summary.push_str("\n\n");
                summary.push_str(&snap.render_compact());
            }
            blocks.push(ContentBlock::text(summary));
            if let Some(shot) = &act.screenshot {
                blocks.extend(render_screenshot(shot));
            }
            blocks
        }
        RpcResult::ReadText(rt) => {
            let line = if rt.text.is_empty() {
                format!("read_text ({}): (empty)", rt.source)
            } else {
                format!("read_text ({}): {}", rt.source, rt.text)
            };
            vec![ContentBlock::text(line)]
        }
        RpcResult::Menu { detail } => vec![ContentBlock::text(detail)],
        RpcResult::Wait {
            matched,
            elapsed_ms,
            detail,
            snapshot,
            diff,
            screenshot,
        } => {
            let state = if matched { "matched" } else { "timed out" };
            let mut summary = format!("wait: {state} in {elapsed_ms}ms ({detail})");
            if let Some(diff) = &diff {
                summary.push_str("\n\n");
                summary.push_str(&diff.render_compact());
            }
            if let Some(snap) = &snapshot {
                summary.push_str("\n\n");
                summary.push_str(&snap.render_compact());
            }
            let mut blocks = vec![ContentBlock::text(summary)];
            if let Some(shot) = &screenshot {
                blocks.extend(render_screenshot(shot));
            }
            blocks
        }
        RpcResult::Overlay {
            active,
            ids,
            cleared,
        } => {
            let text = if active == 0 {
                "overlay: cleared".into()
            } else if cleared {
                format!("overlay: replaced ({active} active: {})", ids.join(", "))
            } else {
                format!("overlay: {active} active ({})", ids.join(", "))
            };
            vec![ContentBlock::text(text)]
        }
        RpcResult::SecretPrompt(res) => {
            // Defense-in-depth: never render secret field values into MCP tool output.
            vec![ContentBlock::text(format!(
                "secret_prompt {}: {:?}",
                res.request_id, res.status
            ))]
        }
        RpcResult::SecretPromptCancelled {
            request_id,
            cancelled,
        } => vec![ContentBlock::text(format!(
            "secret_prompt {request_id}: cancelled={cancelled}"
        ))],
        other => vec![ContentBlock::text(
            serde_json::to_string(&other).unwrap_or_else(|_| "{}".into()),
        )],
    }
}

fn render_windows(
    displays: &[desktop_proto::DisplayInfo],
    windows: &[desktop_proto::WindowInfo],
) -> String {
    if displays.is_empty() && windows.is_empty() {
        return "no windows".into();
    }
    let mut out = String::new();
    for d in displays {
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = write!(
            out,
            "d{}{} {:.0}x{:.0} [{:.0},{:.0}] ({}x{}px {:.1}x)",
            d.index,
            if d.main { " main" } else { "" },
            d.bounds.width,
            d.bounds.height,
            d.bounds.x,
            d.bounds.y,
            d.pixel_width,
            d.pixel_height,
            d.scale
        );
    }
    for w in windows {
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = write!(out, "w{} [{}", w.id, w.app.name);
        if let Some(bid) = &w.app.bundle_id
            && !bid.is_empty()
        {
            let _ = write!(out, " ({bid})");
        }
        out.push(']');
        let title = sanitize_text(&w.title, 80);
        if !title.is_empty() {
            let _ = write!(out, " {title:?}");
        }
        let _ = write!(
            out,
            " [{:.0},{:.0} {:.0}x{:.0}]",
            w.bounds.x, w.bounds.y, w.bounds.width, w.bounds.height
        );
        if let Some(di) = w.display_index {
            let _ = write!(out, " d{di}");
        }
        if w.focused {
            out.push_str(" focused");
        }
        if w.minimized {
            out.push_str(" minimized");
        }
        if !w.on_screen {
            out.push_str(" offscreen");
        }
        if w.layer != 0 {
            let _ = write!(out, " layer={}", w.layer);
        }
        if (w.alpha - 1.0).abs() > 0.01 {
            let _ = write!(out, " alpha={:.2}", w.alpha);
        }
    }
    out
}

fn render_find(snapshot_id: &str, matches: &[desktop_proto::FindMatch]) -> String {
    let mut out = format!("snapshot_id: {snapshot_id} · {} match(es)", matches.len());
    for m in matches {
        let _ = write!(out, "\n{} {}", m.ref_id, m.role);
        let name = rendered_display_name(m.title.as_deref(), m.label.as_deref());
        let val = m
            .value
            .as_deref()
            .map(|s| sanitize_text(s, 120))
            .filter(|s| !s.is_empty());
        let folded_text_value =
            name.is_none() && matches!(m.role.as_str(), "text" | "heading") && val.is_some();
        if let Some(n) = &name {
            let _ = write!(out, " {n:?}");
        } else if folded_text_value && let Some(v) = &val {
            let _ = write!(out, " {v:?}");
        }
        if !folded_text_value && let Some(v) = &val {
            let duplicates_name =
                !is_input_value_role(&m.role) && name.as_deref().is_some_and(|n| n == v.as_str());
            if !duplicates_name {
                let _ = write!(out, " value={v:?}");
            }
        }
        write_visible_actions(&mut out, &m.role, &m.actions);
        let compact_path = compact_find_path(&m.path);
        if !compact_path.is_empty() {
            let _ = write!(out, " · path: {compact_path}");
        }
    }
    out
}

fn compact_find_path(path: &[String]) -> String {
    let window_title = path
        .first()
        .and_then(|s| s.strip_prefix("window:"))
        .map(str::trim);
    let filtered: Vec<String> = path
        .iter()
        .filter(|seg| {
            if seg.starts_with("window:") || seg.as_str() == "window" {
                return false;
            }
            if seg.starts_with("webarea:") || seg.as_str() == "webarea" {
                return false;
            }
            if let Some(wt) = window_title
                && seg.strip_prefix("group:") == Some(wt)
            {
                return false;
            }
            true
        })
        .map(|seg| sanitize_text(seg, 40))
        .collect();
    let keep = filtered.len().saturating_sub(3);
    filtered[keep..].join(" > ")
}

fn render_screenshot(shot: &desktop_proto::ScreenshotResult) -> Vec<ContentBlock> {
    let mut blocks = Vec::new();
    if let Some(b64) = &shot.data_base64 {
        blocks.push(ContentBlock::image(b64.clone(), shot.mime_type.clone()));
    }
    let mut meta = format!(
        "{}x{} {} · hash={} · bounds=[{:.0},{:.0} {:.0}x{:.0}]",
        shot.width,
        shot.height,
        shot.mime_type,
        shot.hash,
        shot.display_bounds.x,
        shot.display_bounds.y,
        shot.display_bounds.width,
        shot.display_bounds.height,
    );
    if shot.unchanged {
        meta.push_str(" · unchanged (omitted image)");
    }
    if let Some(sid) = &shot.snapshot_id {
        let _ = write!(
            meta,
            " · snapshot_id={sid} · annotated={} refs",
            shot.annotated_refs.len()
        );
    }
    for warning in &shot.warnings {
        let _ = write!(meta, "\nwarning: {warning}");
    }
    blocks.push(ContentBlock::text(meta));
    blocks
}

fn make_tool(name: &'static str, description: &'static str, schema: Value) -> Tool {
    let obj: JsonObject = schema.as_object().cloned().unwrap_or_default();
    Tool::new(
        Cow::Borrowed(name),
        Cow::Borrowed(description),
        Arc::new(obj),
    )
}

#[must_use]
pub fn tools() -> Vec<Tool> {
    let host_prop = json!({ "type": "string" });
    let focus_prop = json!({
        "type": "string",
        "enum": ["auto", "background", "foreground"]
    });
    let screenshot_target_schema = json!({
        "type": "object",
        "required": ["kind"],
        "properties": {
            "kind": { "type": "string", "enum": ["display", "window", "app", "region"] },
            "index": { "type": "integer" },
            "window_id": { "type": "integer" },
            "app": { "type": "string" },
            "x": { "type": "number" },
            "y": { "type": "number" },
            "width": { "type": "number" },
            "height": { "type": "number" },
            "display": { "type": "integer" }
        },
        "additionalProperties": false
    });
    let wait_condition_schema = json!({
        "type": "object",
        "required": ["kind"],
        "properties": {
            "kind": {
                "type": "string",
                "enum": [
                    "exists",
                    "gone",
                    "focused_app",
                    "window_title_contains",
                    "title_changed",
                    "settled",
                    "visual_change",
                    "any_of"
                ]
            },
            "query": { "type": "string" },
            "role": { "type": "string" },
            "ref": { "type": "string" },
            "app": { "type": "string" },
            "window_id": { "type": "integer" },
            "text": { "type": "string" },
            "from": { "type": "string" },
            "quiet_ms": { "type": "integer" },
            "target": { "type": "object" },
            "conditions": { "type": "array", "items": { "type": "object" } }
        },
        "additionalProperties": false
    });
    let action_step_schema = json!({
        "type": "object",
        "required": ["op"],
        "description": concat!(
            "T=ref|query|x,y(shot px|display pt);",
            "click|hover|scroll|drag|set_text|set_clipboard|key|open_app|open_url|open_file|focus_window|move_window|menu|read_text|wait|sleep{ms<=5000}|overlay|session_end"
        ),
        "properties": {
            "op": {
                "type": "string",
                "enum": [
                    "click",
                    "hover",
                    "drag",
                    "scroll",
                    "set_text",
                    "key",
                    "open_app",
                    "open_url",
                    "open_file",
                    "focus_window",
                    "move_window",
                    "menu",
                    "read_text",
                    "set_clipboard",
                    "wait",
                    "sleep",
                    "overlay",
                    "session_end"
                ]
            },
            "ref": { "type": "string" },
            "query": { "type": "string" },
            "role": { "type": "string" },
            "x": { "type": "number" },
            "y": { "type": "number" },
            "width": { "type": "number" },
            "height": { "type": "number" },
            "display": { "type": "integer" },
            "button": { "type": "string", "enum": ["left", "right", "middle"] },
            "count": { "type": "integer" },
            "modifiers": { "type": "array", "items": { "type": "string" } },
            "mode": {
                "type": "string",
                "enum": ["auto", "semantic", "pointer", "value", "selection", "clipboard"]
            },
            "from": { "type": "object", "description": "ref|query|x,y,display" },
            "to": { "type": "object", "description": "ref|query|x,y,display" },
            "direction": { "type": "string", "enum": ["up", "down", "left", "right"] },
            "amount": { "type": "integer" },
            "text": { "type": "string" },
            "replace": { "type": "boolean" },
            "submit": { "type": "boolean" },
            "method": { "type": "string", "enum": ["auto", "ax", "paste", "type"] },
            "combo": { "type": "string" },
            "repeat": { "type": "integer" },
            "app": { "type": "string" },
            "url": { "type": "string" },
            "file_path": { "type": "string" },
            "window_id": { "type": "integer" },
            "path": { "type": "array", "items": { "type": "string" } },
            "reveal": { "type": "boolean" },
            "until": wait_condition_schema.clone(),
            "timeout_ms": { "type": "integer" },
            "ms": { "type": "integer" },
            "items": { "type": "array", "items": { "type": "object" } },
            "clear": { "type": "boolean" },
            "confirm": { "type": "boolean" }
        },
        "additionalProperties": false
    });

    vec![
        make_tool(
            "list_hosts",
            "List hosts.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        ),
        make_tool(
            "status",
            "Health, perms, lease.",
            json!({ "type": "object", "properties": { "host": host_prop }, "additionalProperties": false }),
        ),
        make_tool(
            "session_start",
            "Acquire lease.",
            json!({
                "type": "object",
                "properties": {
                    "host": host_prop,
                    "reason": { "type": "string" },
                    "apps": { "type": "array", "items": { "type": "string" } },
                    "wait_for_lease_ms": { "type": "integer" },
                    "isolated_output": { "type": "boolean" },
                    "output_name": { "type": "string" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "session_end",
            "Release lease.",
            json!({ "type": "object", "properties": { "host": host_prop }, "additionalProperties": false }),
        ),
        make_tool(
            "resume",
            "Resume session.",
            json!({ "type": "object", "properties": { "host": host_prop }, "additionalProperties": false }),
        ),
        make_tool(
            "list_windows",
            "Displays/windows.",
            json!({
                "type": "object",
                "properties": {
                    "host": host_prop,
                    "app": { "type": "string" },
                    "include_displays": { "type": "boolean", "default": true }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "snapshot",
            "AX tree (@eN).",
            json!({
                "type": "object",
                "properties": {
                    "host": host_prop,
                    "app": { "type": "string" },
                    "window_id": { "type": "integer" },
                    "root_ref": { "type": "string" },
                    "max_depth": { "type": "integer" },
                    "max_nodes": { "type": "integer" },
                    "focus_mode": focus_prop,
                    "include_bounds": { "type": "boolean", "default": false }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "find",
            "Find @eN.",
            json!({
                "type": "object",
                "required": ["query"],
                "properties": {
                    "host": host_prop,
                    "query": { "type": "string" },
                    "role": { "type": "string" },
                    "app": { "type": "string" },
                    "window_id": { "type": "integer" },
                    "limit": { "type": "integer" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "screenshot",
            "Screenshot.",
            json!({
                "type": "object",
                "properties": {
                    "host": host_prop,
                    "target": screenshot_target_schema,
                    "annotate": { "type": "boolean" },
                    "format": { "type": "string", "enum": ["jpeg", "png"], "default": "jpeg" },
                    "max_width": { "type": "integer", "description": "px(0=full)" },
                    "if_changed_since": { "type": "string" },
                    "focus_mode": focus_prop
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "act",
            "Run 1..25 steps",
            json!({
                "type": "object",
                "required": ["steps"],
                "properties": {
                    "host": host_prop,
                    "steps": {
                        "type": "array",
                        "items": action_step_schema
                    },
                    "after": { "type": "string", "enum": ["none", "snapshot", "diff", "screenshot", "annotated"] },
                    "expect_snapshot": { "type": "string" },
                    "focus_mode": focus_prop,
                    "release_after": { "type": "boolean" },
                    "dry_run": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "read_text",
            "Read text/clipboard.",
            json!({
                "type": "object",
                "properties": {
                    "host": host_prop,
                    "ref": { "type": "string" },
                    "window_id": { "type": "integer" },
                    "mode": { "type": "string", "enum": ["value", "selection", "clipboard"], "default": "value" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "menu",
            "Invoke menu.",
            json!({
                "type": "object",
                "required": ["app", "path"],
                "properties": {
                    "host": host_prop,
                    "app": { "type": "string" },
                    "path": { "type": "array", "items": { "type": "string" } }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "wait",
            "Wait UI.",
            json!({
                "type": "object",
                "required": ["condition"],
                "properties": {
                    "host": host_prop,
                    "condition": wait_condition_schema,
                    "timeout_ms": { "type": "integer", "default": 5000 },
                    "after": { "type": "string", "enum": ["none", "snapshot", "diff", "screenshot", "annotated"] }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "overlay",
            "Overlays.",
            json!({
                "type": "object",
                "properties": {
                    "host": host_prop,
                    "clear": { "type": "boolean", "default": false },
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["target"],
                            "properties": {
                                "id": { "type": "string" },
                                "target": { "type": "object", "description": "ref|x,y,width,height|x,y" },
                                "style": { "type": "string", "enum": ["box", "circle", "arrow", "pointer", "callout"] },
                                "label": { "type": "string" },
                                "color": { "type": "string" },
                                "ttl_ms": { "type": "integer" },
                                "sticky": { "type": "boolean" },
                                "dismissible": { "type": "boolean" }
                            },
                            "additionalProperties": false
                        }
                    }
                },
                "additionalProperties": false
            }),
        ),
    ]
}

impl ServerHandler for DesktopMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(
                "agent-desktop",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions(INSTRUCTIONS)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(tools()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let args = Value::Object(request.arguments.unwrap_or_default());
        let result = match self.dispatch(&request.name, args).await {
            Ok(blocks) => CallToolResult::success(blocks),
            Err(err) => CallToolResult::error(vec![ContentBlock::text(format!("error: {err}"))]),
        };
        Ok(result.into())
    }
}

/// Serve the MCP protocol over stdio until EOF.
pub async fn serve_stdio(socket_path: PathBuf, fleet_path: PathBuf) -> Result<()> {
    let handler = DesktopMcp::new_with_fleet(socket_path, fleet_path);
    let client = Arc::clone(&handler.client);
    let running = handler.serve(rmcp::transport::stdio()).await?;
    let res = running.waiting().await;
    client.disconnect_all_remotes().await;
    res?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use desktop_core::mock::MockBackend;
    use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock};
    use desktop_daemon::server::serve_uds;
    use tempfile::TempDir;
    use tokio::sync::watch;

    use super::*;

    #[tokio::test]
    async fn mcp_end_to_end_over_real_uds_socket() {
        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("desktopd.sock");
        let engine = Arc::new(DesktopEngine::new(
            Arc::new(MockBackend::new()),
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));
        let (tx, rx) = watch::channel(false);
        let s_sock = sock.clone();
        let server = tokio::spawn(async move { serve_uds(s_sock, engine, rx).await });
        for _ in 0..50 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let mcp = DesktopMcp::new(sock);

        // Verify exact 14-tool surface (including `overlay` and `resume`).
        assert_eq!(tools().len(), 14);

        // Snapshot works directly (auto-lease) and omits child bounds by default.
        let snap_blocks = mcp.dispatch("snapshot", json!({})).await.unwrap();
        assert_eq!(snap_blocks.len(), 1);
        let snap_txt = snap_blocks[0].as_text().unwrap().text.as_str();
        assert!(snap_txt.contains("snapshot_id: s1"));
        assert!(snap_txt.contains("@e3 button \"Save\""));
        assert!(!snap_txt.contains("actions=[press]"));

        // Opt-in include_bounds=true emits element bounds.
        let snap_bounds_blocks = mcp
            .dispatch("snapshot", json!({ "include_bounds": true }))
            .await
            .unwrap();
        let snap_bounds_txt = snap_bounds_blocks[0].as_text().unwrap().text.as_str();
        assert!(snap_bounds_txt.contains("@e3 button \"Save\" ["));

        // Compact list_windows, status, find, read_text omit pretty-JSON bloat.
        let status_blocks = mcp.dispatch("status", json!({})).await.unwrap();
        let status_txt = status_blocks[0].as_text().unwrap().text.as_str();
        assert!(status_txt.contains("mock-mac"));
        assert!(!status_txt.starts_with('{'));

        let lw_blocks = mcp.dispatch("list_windows", json!({})).await.unwrap();
        let lw_txt = lw_blocks[0].as_text().unwrap().text.as_str();
        assert!(lw_txt.contains("w101 [Notes"));
        assert!(!lw_txt.starts_with('{'));

        let find_blocks = mcp
            .dispatch("find", json!({ "query": "Save" }))
            .await
            .unwrap();
        let find_txt = find_blocks[0].as_text().unwrap().text.as_str();
        assert!(find_txt.contains("snapshot_id:"));
        assert!(find_txt.contains("@e3 button \"Save\""));
        assert!(!find_txt.starts_with('{'));

        // Screenshot returns image + metadata, then unchanged omits image.
        let shot_blocks = mcp
            .dispatch("screenshot", json!({ "annotate": true }))
            .await
            .unwrap();
        assert_eq!(shot_blocks.len(), 2);

        // Batched act with dry_run previews planned steps without mutating or releasing.
        let dry_blocks = mcp
            .dispatch(
                "act",
                json!({
                    "dry_run": true,
                    "steps": [
                        { "op": "click", "ref": "@e3", "confirm": true },
                        { "op": "key", "combo": "Return" }
                    ]
                }),
            )
            .await
            .unwrap();
        let dry_txt = dry_blocks[0].as_text().unwrap().text.as_str();
        assert!(dry_txt.contains("act (dry_run): 2/2 steps planned"));
        assert!(dry_txt.contains("[confirm]"));

        // Batched act with per-step confirm: true executes when allowed and reports confirmed.
        let confirm_blocks = mcp
            .dispatch(
                "act",
                json!({
                    "steps": [
                        { "op": "click", "ref": "@e3", "confirm": true }
                    ]
                }),
            )
            .await
            .unwrap();
        let confirm_txt = confirm_blocks[0].as_text().unwrap().text.as_str();
        assert!(confirm_txt.contains("1/1 steps succeeded"));
        assert!(confirm_txt.contains("confirmed"));

        // Batched act with post-action snapshot, inline read_text, and release_after.
        let act_blocks = mcp
            .dispatch(
                "act",
                json!({
                    "steps": [
                        { "op": "open_app", "app": "Notes" },
                        { "op": "set_text", "ref": "@e2", "text": "hello", "replace": true },
                        { "op": "click", "ref": "@e3" },
                        { "op": "read_text", "mode": "value", "ref": "@e2" },
                        { "op": "menu", "app": "Notes", "path": ["File", "New Note"] }
                    ],
                    "after": "snapshot",
                    "focus_mode": "background",
                    "release_after": true
                }),
            )
            .await
            .unwrap();
        let act_txt = act_blocks[0].as_text().unwrap().text.as_str();
        assert!(act_txt.contains("5/5 steps succeeded"));
        assert!(act_txt.contains("session released"));
        assert!(act_txt.contains("mock-Value-@e2"));
        assert!(act_txt.contains("snapshot_id:"));
        assert!(!act_txt.contains("(background)"));

        // Guide Mode overlay tool resolves @eN refs and clears cleanly.
        let ov_blocks = mcp
            .dispatch(
                "overlay",
                json!({
                    "items": [
                        { "id": "hint", "target": { "ref": "@e3" }, "style": "callout", "label": "Save", "dismissible": true }
                    ]
                }),
            )
            .await
            .unwrap();
        assert!(
            ov_blocks[0]
                .as_text()
                .unwrap()
                .text
                .contains("overlay: 1 active (hint)")
        );
        let ov_clear = mcp
            .dispatch("overlay", json!({ "clear": true }))
            .await
            .unwrap();
        assert_eq!(ov_clear[0].as_text().unwrap().text, "overlay: cleared");

        // Batched act with open_url works cleanly and validates schemes.
        let url_blocks = mcp
            .dispatch(
                "act",
                json!({
                    "steps": [
                        { "op": "open_url", "url": "https://www.youtube.com" }
                    ],
                    "release_after": true
                }),
            )
            .await
            .unwrap();
        let url_txt = url_blocks[0].as_text().unwrap().text.as_str();
        assert!(url_txt.contains("1/1 steps succeeded"));
        assert!(url_txt.contains("open_url"));
        assert!(url_txt.contains("https://www.youtube.com"));

        // Strict overlay rejects unknown fields (durationMs, w/h) with actionable hint.
        let bad_ov_err = mcp
            .dispatch(
                "overlay",
                json!({
                    "durationMs": 4000,
                    "items": [{ "target": { "x": 489, "y": 182, "w": 1467, "h": 1004 } }]
                }),
            )
            .await
            .expect_err("unknown overlay fields must fail");
        assert!(bad_ov_err.contains("Expected e.g."));
        assert!(bad_ov_err.contains("width"));

        // Explicit session_end remains safe & idempotent after release_after.
        let end_blocks = mcp.dispatch("session_end", json!({})).await.unwrap();
        let end_txt = end_blocks[0].as_text().unwrap().text.as_str();
        assert!(end_txt.contains("No matching active session"));
        assert!(!end_txt.starts_with('{'));

        // Inline overlay step inside `act` batch + `wait(after)` returning snapshot/screenshot in 1 turn.
        let inline_ov = mcp
            .dispatch(
                "act",
                json!({
                    "steps": [
                        {
                            "op": "overlay",
                            "items": [
                                { "id": "inline-hint", "target": { "ref": "@e3" }, "style": "box", "label": "Here" }
                            ]
                        },
                        { "op": "overlay", "clear": true }
                    ],
                    "release_after": true
                }),
            )
            .await
            .unwrap();
        let inline_ov_txt = inline_ov[0].as_text().unwrap().text.as_str();
        assert!(inline_ov_txt.contains("2/2 steps succeeded"));
        assert!(inline_ov_txt.contains("inline-hint"));
        assert!(inline_ov_txt.contains("overlay: cleared"));

        let wait_snap = mcp
            .dispatch(
                "wait",
                json!({
                    "condition": { "kind": "exists", "query": "Save", "role": "button" },
                    "timeout_ms": 500,
                    "after": "snapshot"
                }),
            )
            .await
            .unwrap();
        assert_eq!(wait_snap.len(), 1);
        let wait_snap_txt = wait_snap[0].as_text().unwrap().text.as_str();
        assert!(wait_snap_txt.contains("wait: matched"));
        assert!(wait_snap_txt.contains("snapshot_id:"));

        let wait_shot = mcp
            .dispatch(
                "wait",
                json!({
                    "condition": { "kind": "focused_app", "app": "Notes" },
                    "timeout_ms": 500,
                    "after": "screenshot"
                }),
            )
            .await
            .unwrap();
        assert_eq!(
            wait_shot.len(),
            3,
            "wait(after=screenshot) should return wait text + image + screenshot metadata"
        );

        // Pillar 1: query-targeted act steps + after:"diff" + wait(settled|any_of).
        let _ = mcp.dispatch("snapshot", json!({})).await.unwrap();
        let query_diff_act = mcp
            .dispatch(
                "act",
                json!({
                    "steps": [
                        { "op": "set_text", "query": "Secret", "role": "textfield", "text": "updated" },
                        { "op": "click", "query": "Save", "role": "button" }
                    ],
                    "after": "diff"
                }),
            )
            .await
            .unwrap();
        let query_diff_txt = query_diff_act[0].as_text().unwrap().text.as_str();
        assert!(query_diff_txt.contains("2/2 steps succeeded"));
        assert!(query_diff_txt.contains("(diff vs "));

        let wait_any = mcp
            .dispatch(
                "wait",
                json!({
                    "condition": {
                        "kind": "any_of",
                        "conditions": [
                            { "kind": "exists", "query": "Nonexistent" },
                            { "kind": "focused_app", "app": "Notes" }
                        ]
                    },
                    "timeout_ms": 500,
                    "after": "diff"
                }),
            )
            .await
            .unwrap();
        let wait_any_txt = wait_any[0].as_text().unwrap().text.as_str();
        assert!(wait_any_txt.contains("wait: matched"));
        assert!(wait_any_txt.contains("any_of[1]"));
        assert!(wait_any_txt.contains("(diff vs "));

        let _ = mcp.dispatch("session_end", json!({})).await.unwrap();

        // Resume works over MCP cleanly when idle and renders concise paused act summaries.
        let resume_blocks = mcp.dispatch("resume", json!({})).await.unwrap();
        let resume_txt = resume_blocks[0].as_text().unwrap().text.as_str();
        assert!(resume_txt.contains("No active desktop session"));

        let paused_blocks = render_result(RpcResult::Act(Box::new(desktop_proto::ActResult {
            completed: 1,
            total: 3,
            stopped_early: false,
            paused_early: true,
            paused_step: Some(1),
            dry_run: false,
            error: Some(desktop_proto::RpcError::with_next(
                desktop_proto::ErrorCode::PausedByUser,
                "paused by the user (physical mouse movement); session lease is preserved",
                "Wait for the user to finish or click Resume on the pill, then call resume.",
            )),
            duration_ms: 25,
            steps: vec![],
            snapshot: None,
            diff: None,
            screenshot: None,
            released: false,
        })));
        let paused_txt = paused_blocks[0].as_text().unwrap().text.as_str();
        assert!(paused_txt.contains("paused by user at step 1"));
        assert!(paused_txt.contains("PausedByUser"));
        assert!(paused_txt.contains("call resume"));

        let _ = tx.send(true);
        let _ = server.await;
    }

    fn assert_mcp_schema_safe(value: &Value, path: &str) {
        const DISALLOWED_KEYS: &[&str] =
            &["$ref", "$defs", "definitions", "oneOf", "anyOf", "allOf"];
        match value {
            Value::Object(map) => {
                for (k, v) in map {
                    assert!(
                        !DISALLOWED_KEYS.contains(&k.as_str()),
                        "schema at {path}.{k} uses unsupported JSON Schema keyword {k:?}"
                    );
                    assert_mcp_schema_safe(v, &format!("{path}.{k}"));
                }
            }
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    assert_mcp_schema_safe(item, &format!("{path}[{i}]"));
                }
            }
            _ => {}
        }
    }

    #[test]
    fn mcp_tools_schema_documents_every_act_op_and_wait_condition() {
        let all_tools = tools();
        assert_eq!(all_tools.len(), 14);

        for tool in &all_tools {
            let schema_val = Value::Object((*tool.input_schema).clone());
            assert_eq!(
                schema_val["type"], "object",
                "tool {} root must be object",
                tool.name
            );
            assert_mcp_schema_safe(&schema_val, tool.name.as_ref());
        }

        let act = all_tools.iter().find(|t| t.name == "act").unwrap();
        let act_schema = Value::Object((*act.input_schema).clone());
        assert_eq!(act_schema["properties"]["release_after"]["type"], "boolean");
        assert_eq!(act_schema["properties"]["dry_run"]["type"], "boolean");

        let step_items = &act_schema["properties"]["steps"]["items"];
        let ops: Vec<&str> = step_items["properties"]["op"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for expected_op in [
            "click",
            "hover",
            "drag",
            "scroll",
            "set_text",
            "key",
            "open_app",
            "open_url",
            "open_file",
            "focus_window",
            "move_window",
            "menu",
            "read_text",
            "set_clipboard",
            "wait",
            "sleep",
            "overlay",
            "session_end",
        ] {
            assert!(
                ops.contains(&expected_op),
                "missing op {expected_op} in act schema"
            );
            assert!(
                step_items["description"]
                    .as_str()
                    .unwrap()
                    .contains(expected_op),
                "missing op {expected_op} in act step description"
            );
        }

        let step_props = step_items["properties"].as_object().unwrap();
        for expected_field in [
            "op",
            "ref",
            "query",
            "role",
            "x",
            "y",
            "width",
            "height",
            "display",
            "button",
            "count",
            "modifiers",
            "mode",
            "from",
            "to",
            "direction",
            "amount",
            "text",
            "replace",
            "submit",
            "method",
            "combo",
            "repeat",
            "app",
            "url",
            "file_path",
            "window_id",
            "path",
            "reveal",
            "until",
            "timeout_ms",
            "ms",
            "items",
            "clear",
            "confirm",
        ] {
            assert!(
                step_props.contains_key(expected_field),
                "missing ActionStep field {expected_field} in act schema"
            );
        }

        let snapshot = all_tools.iter().find(|t| t.name == "snapshot").unwrap();
        let snapshot_schema = Value::Object((*snapshot.input_schema).clone());
        assert_eq!(
            snapshot_schema["properties"]["include_bounds"]["type"],
            "boolean"
        );

        let screenshot = all_tools.iter().find(|t| t.name == "screenshot").unwrap();
        let screenshot_schema = Value::Object((*screenshot.input_schema).clone());
        assert_eq!(
            screenshot_schema["properties"]["target"]["required"],
            json!(["kind"])
        );
        assert_eq!(
            screenshot_schema["properties"]["max_width"]["type"],
            "integer"
        );

        for endpoint in ["from", "to"] {
            let target_schema = &step_props[endpoint];
            assert_eq!(target_schema["type"], "object");
            let desc = target_schema["description"].as_str().unwrap();
            assert!(
                desc.contains("ref") && desc.contains("x,y,display"),
                "{endpoint} description should document target shape: {desc}"
            );
        }

        let wait = all_tools.iter().find(|t| t.name == "wait").unwrap();
        let wait_schema = Value::Object((*wait.input_schema).clone());
        assert_eq!(
            wait_schema["properties"]["after"]["enum"],
            json!(["none", "snapshot", "diff", "screenshot", "annotated"])
        );
        let cond_schema = &wait_schema["properties"]["condition"];
        let kinds: Vec<&str> = cond_schema["properties"]["kind"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let until_schema = &step_items["properties"]["until"];
        assert_eq!(until_schema["type"], "object");
        assert_eq!(until_schema["required"], json!(["kind"]));
        let until_kinds: Vec<&str> = until_schema["properties"]["kind"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for expected_kind in [
            "exists",
            "gone",
            "focused_app",
            "window_title_contains",
            "title_changed",
            "settled",
            "visual_change",
            "any_of",
        ] {
            assert!(
                kinds.contains(&expected_kind),
                "missing WaitCondition kind {expected_kind}"
            );
            assert!(
                until_kinds.contains(&expected_kind),
                "act.steps[].until.properties.kind missing {expected_kind}"
            );
        }
        let cond_props = cond_schema["properties"].as_object().unwrap();
        let until_props = until_schema["properties"].as_object().unwrap();
        for field in [
            "kind",
            "query",
            "role",
            "ref",
            "app",
            "window_id",
            "text",
            "from",
            "quiet_ms",
            "target",
            "conditions",
        ] {
            assert!(
                cond_props.contains_key(field),
                "missing WaitCondition field {field}"
            );
            assert!(
                until_props.contains_key(field),
                "act.steps[].until.properties missing WaitCondition field {field}"
            );
        }

        assert!(INSTRUCTIONS.contains("open_app"));
        assert!(INSTRUCTIONS.contains("open_url"));
        assert!(INSTRUCTIONS.contains("find(query)"));
        assert!(INSTRUCTIONS.contains("wait"));
        assert!(INSTRUCTIONS.contains("read_text"));
        assert!(INSTRUCTIONS.contains("menu"));
        assert!(INSTRUCTIONS.contains("release_after"));
        assert!(INSTRUCTIONS.contains("max_width"));
        assert!(INSTRUCTIONS.contains("overlay"));
        assert!(INSTRUCTIONS.contains(r#"steps:[{op:"click",ref|query,role?}"#));
        assert!(INSTRUCTIONS.contains(r#"{op:"set_text",ref|query,text}"#));
        assert!(INSTRUCTIONS.contains(r#"{op:"key",combo}"#));
        assert!(INSTRUCTIONS.contains(r#"{op:"wait",until:{kind:"#));
        assert!(INSTRUCTIONS.len() < 550);

        let bad_overlay = parse_args::<OverlayParams>("overlay", json!({"items":[{"bounds":{}}]}))
            .expect_err("missing target must fail");
        assert!(bad_overlay.contains("Expected e.g."));
        assert!(bad_overlay.contains("\"target\":{\"x\":10"));
        assert!(bad_overlay.contains("\"clear\":true"));

        // Verify every documented overlay & read_text example parses and validates cleanly.
        for sample in [
            json!({"items":[{"target":{"x":10,"y":20,"width":200,"height":80},"style":"box","label":"Look here","color":"blue","ttl_ms":4000}]}),
            json!({"items":[{"target":{"ref":"@e1"},"label":"Click","sticky":true}]}),
            json!({"items":[{"target":{"x":100,"y":100},"style":"pointer"}]}),
            json!({"clear":true}),
        ] {
            let parsed: OverlayParams = parse_args("overlay", sample).expect("valid overlay hint");
            parsed.validate().expect("overlay hint validates");
        }
        for sample in [
            json!({"ref":"@e1"}),
            json!({"window_id":123,"mode":"selection"}),
        ] {
            let _: ReadTextParams = parse_args("read_text", sample).expect("valid read_text hint");
        }

        let steps_desc = act.input_schema["properties"]["steps"]["items"]["description"]
            .as_str()
            .unwrap();
        assert!(steps_desc.contains("sleep{ms<=5000}"));
        assert!(steps_desc.contains("shot px|display pt"));

        let act_bytes = serde_json::to_string(act).unwrap().len();
        assert!(
            act_bytes <= 2_700,
            "act tool compact JSON ({act_bytes} B) exceeded 2700 B ceiling (with inlined until schema + move_window; still below 3015 B baseline)"
        );

        let total_tools_bytes: usize = all_tools
            .iter()
            .map(|t| serde_json::to_string(t).unwrap().len())
            .sum();
        assert!(
            total_tools_bytes < 7_400,
            "tools/list compact JSON ({total_tools_bytes} B) exceeded 7400 B ceiling"
        );

        let overlay = all_tools.iter().find(|t| t.name == "overlay").unwrap();
        let overlay_schema = Value::Object((*overlay.input_schema).clone());
        let overlay_styles: Vec<&str> =
            overlay_schema["properties"]["items"]["items"]["properties"]["style"]["enum"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
        assert_eq!(
            overlay_styles,
            vec!["box", "circle", "arrow", "pointer", "callout"]
        );

        // Verify find preserves explicit `value=` on populated input fields matching their title.
        let find_input = render_find(
            "s9",
            &[desktop_proto::FindMatch {
                ref_id: "@e4".into(),
                role: "textfield".into(),
                title: Some("Search".into()),
                label: None,
                value: Some("Search".into()),
                bounds: None,
                actions: vec![desktop_proto::ElementAction::SetValue],
                path: vec!["window:App".into(), "toolbar".into()],
            }],
        );
        assert!(find_input.contains("@e4 textfield \"Search\" value=\"Search\""));
    }

    #[test]
    fn render_result_surfaces_screenshot_and_step_overlay_warnings() {
        let shot_blocks = render_result(RpcResult::Screenshot(Box::new(
            desktop_proto::ScreenshotResult {
                snapshot_id: None,
                width: 1280,
                height: 720,
                display_bounds: desktop_proto::Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1280.0,
                    height: 720.0,
                },
                mime_type: "image/jpeg".into(),
                hash: "deadbeef".into(),
                unchanged: false,
                data_base64: None,
                annotated_refs: vec![],
                warnings: vec![
                    "layer=23 overlay \"Notification Center\" (com.apple.notificationcenterui) covers [0,0 1920x1080]".into(),
                ],
            },
        )));
        let shot_text = match &shot_blocks[0] {
            ContentBlock::Text(text) => text.text.as_str(),
            other => panic!("expected text block, got {other:?}"),
        };
        assert!(shot_text.contains("\nwarning: layer=23 overlay \"Notification Center\""));

        let act_blocks = render_result(RpcResult::Act(Box::new(desktop_proto::ActResult {
            completed: 1,
            total: 1,
            stopped_early: false,
            paused_early: false,
            paused_step: None,
            dry_run: false,
            error: None,
            duration_ms: 25,
            steps: vec![desktop_proto::StepOutcome {
                index: 0,
                op: "click".into(),
                ok: true,
                detail: "clicked (1700, 80)".into(),
                used_background: false,
                duration_ms: 25,
                text: None,
                preview_bounds: None,
                preview_point: None,
                confirmed: None,
                warnings: vec![
                    "click at (1700, 80) may hit layer=23 overlay \"Notification Center\"".into(),
                ],
            }],
            snapshot: None,
            diff: None,
            screenshot: None,
            released: false,
        })));
        let act_text = match &act_blocks[0] {
            ContentBlock::Text(text) => text.text.as_str(),
            other => panic!("expected text block, got {other:?}"),
        };
        assert!(act_text.contains("\n    warning: click at (1700, 80) may hit layer=23 overlay"));
    }

    fn sample_status_lease(
        owner: &str,
        session_id: &str,
        output_name: Option<&str>,
        display_index: Option<u32>,
    ) -> desktop_proto::LeaseInfo {
        let now = chrono::Utc::now();
        desktop_proto::LeaseInfo {
            session_id: session_id.into(),
            owner: owner.into(),
            acquired_at: now,
            expires_at: now + chrono::Duration::minutes(5),
            apps: None,
            output_name: output_name.map(str::to_string),
            display_index,
        }
    }

    fn sample_host_status(
        active_lease: Option<desktop_proto::LeaseInfo>,
        isolated_sessions: Vec<desktop_proto::LeaseInfo>,
    ) -> HostStatus {
        HostStatus {
            host: "demo-linux".into(),
            os: "linux".into(),
            version: "0.1.0".into(),
            screen_state: desktop_proto::ScreenState::Unlocked,
            permissions: desktop_proto::PermissionsStatus {
                accessibility: true,
                screen_recording: true,
            },
            policy_mode: desktop_proto::PolicyMode::Open,
            active_lease,
            displays: 2,
            isolated_sessions,
        }
    }

    #[test]
    fn render_status_omits_isolated_lines_when_empty() {
        let empty = sample_host_status(None, vec![]);
        let blocks =
            render_result_with_options(RpcResult::Status(empty), SnapshotRenderOptions::default());
        let text = blocks[0].as_text().unwrap().text.as_str();
        assert_eq!(
            text,
            "demo-linux (linux) v0.1.0 · unlocked · displays=2 · ax=ok sc=ok · policy=open · lease=none"
        );
        assert_eq!(text.lines().count(), 1);
    }

    #[test]
    fn render_status_lists_active_isolated_sessions_and_sanitizes_fields() {
        let status = sample_host_status(
            Some(sample_status_lease("alice", "sess-primary", None, None)),
            vec![
                sample_status_lease("worker-1", "sess-iso-1", Some("AD-11111111"), Some(1)),
                sample_status_lease("worker-2", "sess-iso-2", Some("AD-22222222"), None),
                sample_status_lease("worker-3", "sess-iso-3", None, None),
                sample_status_lease("worker-4", "sess-iso-4", None, Some(2)),
                sample_status_lease(
                    "worker\n\u{202E}5",
                    "sess\tiso-5",
                    Some("AD-5\r\nx"),
                    Some(3),
                ),
            ],
        );
        let blocks =
            render_result_with_options(RpcResult::Status(status), SnapshotRenderOptions::default());
        let text = blocks[0].as_text().unwrap().text.as_str();
        assert_eq!(
            text,
            concat!(
                "demo-linux (linux) v0.1.0 · unlocked · displays=2 · ax=ok sc=ok · policy=open · lease=alice (sess-primary) · isolated=5\n",
                "  - worker-1 (sess-iso-1) · output=AD-11111111 (d1)\n",
                "  - worker-2 (sess-iso-2) · output=AD-22222222\n",
                "  - worker-3 (sess-iso-3)\n",
                "  - worker-4 (sess-iso-4) · d2\n",
                "  - worker 5 (sess iso-5) · output=AD-5 x (d3)",
            )
        );
    }

    #[test]
    fn render_hosts_stays_single_line_per_host_with_isolated_count() {
        let hosts = vec![
            HostEntryStatus {
                alias: "local".into(),
                addr: "unix:///tmp/desktopd.sock".into(),
                reachable: true,
                latency_ms: 4,
                status: Some(sample_host_status(None, vec![])),
                error: None,
            },
            HostEntryStatus {
                alias: "linux-box".into(),
                addr: "https://100.64.0.10:7777".into(),
                reachable: true,
                latency_ms: 12,
                status: Some(sample_host_status(
                    Some(sample_status_lease("alice", "sess-primary", None, None)),
                    vec![
                        sample_status_lease("worker-1", "sess-iso-1", Some("AD-11111111"), Some(1)),
                        sample_status_lease("worker-2", "sess-iso-2", Some("AD-22222222"), None),
                    ],
                )),
                error: None,
            },
            HostEntryStatus {
                alias: "peer-off".into(),
                addr: "https://100.64.0.11:7777".into(),
                reachable: false,
                latency_ms: 500,
                status: None,
                error: Some("connection refused".into()),
            },
        ];

        let rendered = render_hosts(&hosts);
        assert_eq!(rendered.lines().count(), 3);
        assert_eq!(
            rendered,
            concat!(
                "local: online (4ms) · demo-linux (linux) v0.1.0 · unlocked · displays=2 · ax=ok sc=ok · policy=open · lease=none\n",
                "linux-box: online (12ms) · demo-linux (linux) v0.1.0 · unlocked · displays=2 · ax=ok sc=ok · policy=open · lease=alice (sess-primary) · isolated=2\n",
                "peer-off: offline (500ms) · connection refused",
            )
        );
        assert!(!rendered.contains("sess-iso-1"));
        assert!(!rendered.contains("AD-11111111"));
    }
}
