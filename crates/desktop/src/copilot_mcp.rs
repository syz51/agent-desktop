//! Built-in stdio MCP server (`desktop copilot mcp`) injected exclusively into
//! `desktop-copilot`'s warm `agy acp --stdio` sessions via ACP `session/new`
//! `mcpServers`.
//!
//! Exposes 11 lean Copilot-native tools without adding schema bloat to the
//! general-purpose 14-tool `desktop mcp` server:
//! - `notify`: non-blocking native OS notification + HUD unread badge/toast
//! - `reminder`: daemon-backed non-blocking timers/reminders (`add`/`list`/`cancel`)
//! - `history_search`: fast SQLite FTS5 `bm25` recall over `history.db` episodes & events
//! - `threads`: inspect, watch (settle notify / Copilot wakeup), pin/unpin, archive, and prune tracked sessions
//! - `fleet_status`: read-only Fleet Hub reachability, `hub_seq`, peer presence, sandbox mode, and Tailscale peer resolution
//! - `allowlist`: list (`auto-allowed`) or add/remove (explicit HUD Allow/Deny approval required) host-local sandbox allowlist rules & extra directories
//! - `host_projects_list`, `host_sessions_list`, `host_session_read`, `host_session_launch`,
//!   `host_session_send`: Layer-3-agnostic interactive host tools backed by `BoardHostThreadRunner`
//!   (`board host` with automatic local `t3` fallback), running outside `agy`'s Seatbelt terminal sandbox

use std::borrow::Cow;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::Result;
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use desktop_copilot::{
    BoardHostThreadRunner, Clock, CopilotConfig, DEFAULT_REMINDER_TARGET_HOST, EpisodicRecord,
    HostProject, HubNotifyRequest, HubRole, HubSyncClient, MemoryStore, NotificationRequest,
    ReminderInput, SanitizedNotification, SystemClock, ThreadRunner as _, ThreadSummary,
    load_layered_copilot_config, sanitize_notification, send_os_notification, validate_target_host,
};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    JsonObject, ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{ErrorData, ServerHandler, ServiceExt as _};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::copilot::{
    AllowlistMutationOp, AllowlistMutationTarget, COPILOT_SANDBOX_MODE_ENV, HudControlAction,
    HudControlRequest, default_hud_control_socket_path, persist_sandbox_allowlist_mutation,
    send_hud_control_request,
};

const MAX_REMINDER_DELAY_SECS: i64 = 365 * 24 * 3600;
const DEFAULT_HISTORY_LIMIT: usize = 10;
const MAX_HISTORY_LIMIT: usize = 50;
const DEFAULT_HOST_READ_MESSAGES: usize = 6;
const MAX_HOST_READ_MESSAGES: usize = 50;
const MIN_HOST_LAUNCH_TIMEOUT_SECS: u64 = 90;
const TAILSCALE_STATUS_TIMEOUT: Duration = Duration::from_millis(2_500);
#[cfg(target_os = "macos")]
const MACOS_TAILSCALE_APP_BIN: &str = "/Applications/Tailscale.app/Contents/MacOS/Tailscale";

const INSTRUCTIONS: &str = "Copilot-native helpers (zero focus steal, non-blocking, outside terminal sandbox). \
Use `notify` to ping the user via macOS notification + HUD badge/toast; \
`reminder` for daemon-backed delayed reminders or follow-up wakeup turns (never use blocking `schedule`); \
`history_search` for fast SQLite FTS5 recall over past Copilot episodes and background events; \
`threads` to watch (notify/wake on settle), pin/unpin, archive, or prune tracked sessions; \
`fleet_status` for read-only Fleet Hub reachability, peer presence, and Tailscale IP/alias mapping; \
`allowlist` to inspect (`list`) or request explicit user permission (`add`/`remove`) to manage host-local sandbox allowlist rules or extra directories; \
`host_projects_list`, `host_sessions_list`, `host_session_read`, `host_session_launch`, and `host_session_send` to list, inspect, launch, and steer Orca / T3 Code / remote interactive coding sessions via `board host` outside the Seatbelt sandbox.";

#[must_use]
pub fn instructions() -> &'static str {
    INSTRUCTIONS
}

pub struct CopilotMcp {
    config: CopilotConfig,
    memory: Arc<MemoryStore>,
    clock: Arc<dyn Clock>,
    control_sock: Option<PathBuf>,
    notify_on_settle_default: bool,
}

impl CopilotMcp {
    #[must_use]
    pub fn new(cfg: CopilotConfig, control_sock: Option<PathBuf>) -> Self {
        let clock: Arc<dyn Clock> = Arc::new(SystemClock);
        let notify_on_settle_default = cfg.watcher.notify_on_settle_default;
        let memory = Arc::new(MemoryStore::new(cfg.clone(), Arc::clone(&clock)));
        Self {
            config: cfg,
            memory,
            clock,
            control_sock,
            notify_on_settle_default,
        }
    }

    #[must_use]
    pub fn with_clock(
        cfg: CopilotConfig,
        clock: Arc<dyn Clock>,
        control_sock: Option<PathBuf>,
    ) -> Self {
        let notify_on_settle_default = cfg.watcher.notify_on_settle_default;
        let memory = Arc::new(MemoryStore::new(cfg.clone(), Arc::clone(&clock)));
        Self {
            config: cfg,
            memory,
            clock,
            control_sock,
            notify_on_settle_default,
        }
    }

    pub async fn dispatch(&self, name: &str, args: Value) -> Result<Vec<ContentBlock>, String> {
        match name {
            "notify" => self.handle_notify(args).await,
            "reminder" => self.handle_reminder(args).await,
            "history_search" => self.handle_history_search(args),
            "threads" => self.handle_threads(args).await,
            "fleet_status" => self.handle_fleet_status(args).await,
            "allowlist" => self.handle_allowlist(args).await,
            "host_projects_list" => self.handle_host_projects_list(args).await,
            "host_sessions_list" => self.handle_host_sessions_list(args).await,
            "host_session_read" => self.handle_host_session_read(args).await,
            "host_session_launch" => self.handle_host_session_launch(args).await,
            "host_session_send" => self.handle_host_session_send(args).await,
            other => Err(format!("unknown copilot tool {other:?}; call tools/list")),
        }
    }

    async fn ping_hud(&self, req: HudControlRequest) -> Option<String> {
        #[cfg(unix)]
        {
            let sock = self.control_sock.as_deref()?;
            match send_hud_control_request(sock, req).await {
                Ok(resp) if resp.ok => Some(resp.message),
                Ok(resp) => {
                    tracing::debug!(message = %resp.message, "HUD control socket returned non-ok");
                    None
                }
                Err(err) => {
                    tracing::debug!(error = %err, "HUD control socket unavailable");
                    None
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = req;
            None
        }
    }

    async fn deliver_local_notification(
        &self,
        notif: NotificationRequest,
        clean: &SanitizedNotification,
        route_note: Option<&str>,
    ) -> Result<Vec<ContentBlock>, String> {
        if let Some(msg) = self
            .ping_hud(HudControlRequest::notify(notif.clone()))
            .await
        {
            let text = match route_note {
                Some(note) => format!("{msg} ({note})"),
                None => msg,
            };
            return Ok(vec![ContentBlock::text(text)]);
        }

        // HUD daemon is not running (e.g. CLI `desktop copilot ask` mode): deliver OS notification directly.
        let os_res = tokio::task::spawn_blocking(move || send_os_notification(&notif))
            .await
            .map_err(|e| format!("notification task failed: {e}"))?
            .map_err(|e| e.to_string())?;

        let extra = match route_note {
            Some(note) => format!("; {note}"),
            None => String::new(),
        };
        let summary = if os_res.delivered {
            format!(
                "notify: delivered via {} (HUD daemon not connected{extra}) — {}: {}",
                os_res.backend, clean.title, clean.body
            )
        } else {
            format!(
                "notify: {} failed ({}{extra}) — {}: {}",
                os_res.backend,
                os_res.warning.as_deref().unwrap_or("unknown error"),
                clean.title,
                clean.body
            )
        };
        Ok(vec![ContentBlock::text(summary)])
    }

    async fn handle_notify(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: NotifyToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for notify: {e}"))?;
        let notif = NotificationRequest {
            title: req.title,
            body: req.body,
            subtitle: req.subtitle,
            sound: req.sound,
            toast: req.toast,
            badge: req.badge,
        };
        let clean = sanitize_notification(&notif).map_err(|e| e.to_string())?;

        let Some(raw_target) = req.target_host.as_deref() else {
            return self.deliver_local_notification(notif, &clean, None).await;
        };

        let target = validate_target_host(raw_target).map_err(|e| e.to_string())?;
        let local_alias = self
            .config
            .canonical_host_alias()
            .map(ToString::to_string)
            .unwrap_or_else(|| self.config.normalize_host(&self.config.default_host));
        let is_local_target =
            target.eq_ignore_ascii_case("local") || target.eq_ignore_ascii_case(&local_alias);

        if self.config.hub.role == HubRole::Spoke && self.config.hub.normalized_url().is_some() {
            if is_local_target {
                let note = format!("target_host={local_alias} local delivery");
                return self
                    .deliver_local_notification(notif, &clean, Some(&note))
                    .await;
            }
            let hub_req = HubNotifyRequest {
                origin_host: local_alias.clone(),
                target_host: target.clone(),
                notification: notif.clone(),
            };
            match HubSyncClient::from_config(&self.config) {
                Ok(client) => match client.send_notification(&hub_req).await {
                    Ok(resp) if resp.delivered => {
                        let resolved = resp.resolved_target.as_deref().unwrap_or(&target);
                        return Ok(vec![ContentBlock::text(format!(
                            "notify: delivered to {resolved} via hub — {}: {}",
                            clean.title, clean.body
                        ))]);
                    }
                    Ok(resp) if resp.queued => {
                        return Ok(vec![ContentBlock::text(format!(
                            "notify: queued on hub for {target} — {}: {}",
                            clean.title, clean.body
                        ))]);
                    }
                    Ok(_) => {
                        return Ok(vec![ContentBlock::text(format!(
                            "notify: accepted by hub for {target} — {}: {}",
                            clean.title, clean.body
                        ))]);
                    }
                    Err(err) => {
                        if target == DEFAULT_REMINDER_TARGET_HOST {
                            let note = format!(
                                "hub unreachable ({err}); fell back to local delivery on {local_alias}"
                            );
                            return self
                                .deliver_local_notification(notif, &clean, Some(&note))
                                .await;
                        }
                        return Err(format!(
                            "notify: failed routing notification to remote host {target:?} via hub ({err}); verify Fleet Hub reachability"
                        ));
                    }
                },
                Err(err) => {
                    if target == DEFAULT_REMINDER_TARGET_HOST {
                        let note = format!(
                            "hub client unavailable ({err}); fell back to local delivery on {local_alias}"
                        );
                        return self
                            .deliver_local_notification(notif, &clean, Some(&note))
                            .await;
                    }
                    return Err(format!(
                        "notify: cannot route notification to remote host {target:?} ({err})"
                    ));
                }
            }
        }

        if target == DEFAULT_REMINDER_TARGET_HOST || is_local_target {
            let note = format!("standalone local delivery for target_host={target}");
            return self
                .deliver_local_notification(notif, &clean, Some(&note))
                .await;
        }

        Err(format!(
            "notify: cannot route to remote host {target:?} because Fleet Hub spoke mode is not configured (run `desktop copilot fleet init --role spoke --hub-url <URL>`)"
        ))
    }

    async fn handle_reminder(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: ReminderToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for reminder: {e}"))?;

        match req.action.trim().to_ascii_lowercase().as_str() {
            "add" => {
                let fire_at =
                    resolve_reminder_fire_at(self.clock.now(), req.in_seconds, req.at.as_deref())?;
                let target_host = match req.target_host.as_deref() {
                    Some(raw) => Some(validate_target_host(raw).map_err(|e| e.to_string())?),
                    None => None,
                };
                let title = req
                    .title
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Copilot Reminder")
                    .to_string();
                let message = req
                    .message
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&title)
                    .to_string();
                let rec = self
                    .memory
                    .add_reminder(ReminderInput {
                        title,
                        message,
                        fire_at,
                        wake_prompt: req.wake_prompt,
                        target_host,
                    })
                    .map_err(|e| e.to_string())?;

                let hud_acked = self
                    .ping_hud(HudControlRequest::simple(
                        HudControlAction::RemindersChanged,
                    ))
                    .await
                    .is_some();

                let mode = if rec.wake_prompt.is_some() {
                    "notify+wake"
                } else {
                    "notify"
                };
                let effective_target = rec
                    .target_host
                    .as_deref()
                    .unwrap_or(DEFAULT_REMINDER_TARGET_HOST);
                let daemon_note = if hud_acked {
                    "HUD daemon scheduled"
                } else {
                    "saved in history.db (start `desktop copilot hud` to fire automatically)"
                };
                Ok(vec![ContentBlock::text(format!(
                    "reminder #{} scheduled for {} ({mode}; target={effective_target}; {daemon_note}): {} — {}",
                    rec.id,
                    rec.fire_at.to_rfc3339(),
                    rec.title,
                    rec.message
                ))])
            }
            "list" => {
                let limit = req.limit.unwrap_or(20).clamp(1, 100);
                let items = self
                    .memory
                    .list_reminders(req.include_completed, limit)
                    .map_err(|e| e.to_string())?;
                if items.is_empty() {
                    return Ok(vec![ContentBlock::text("reminders: none")]);
                }
                let mut out = format!("reminders ({}):", items.len());
                for r in items {
                    let wake_tag = if r.wake_prompt.is_some() {
                        " [wake]"
                    } else {
                        ""
                    };
                    let target = r
                        .target_host
                        .as_deref()
                        .unwrap_or(DEFAULT_REMINDER_TARGET_HOST);
                    let _ = write!(
                        out,
                        "\n- #{} [{}]{wake_tag} [target={target}] at {} · {}: {}",
                        r.id,
                        r.status,
                        r.fire_at.to_rfc3339(),
                        r.title,
                        r.message
                    );
                }
                Ok(vec![ContentBlock::text(out)])
            }
            "cancel" => {
                let id = req
                    .id
                    .ok_or_else(|| "reminder cancel requires numeric `id`".to_string())?;
                let cancelled = self.memory.cancel_reminder(id).map_err(|e| e.to_string())?;
                if let Some(rec) = cancelled {
                    let _ = self
                        .ping_hud(HudControlRequest::simple(
                            HudControlAction::RemindersChanged,
                        ))
                        .await;
                    Ok(vec![ContentBlock::text(format!(
                        "reminder #{} cancelled ({})",
                        rec.id, rec.title
                    ))])
                } else {
                    Ok(vec![ContentBlock::text(format!(
                        "reminder #{id} was not pending or does not exist"
                    ))])
                }
            }
            other => Err(format!(
                "unknown reminder action {other:?}; expected \"add\", \"list\", or \"cancel\""
            )),
        }
    }

    fn handle_history_search(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: HistorySearchToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for history_search: {e}"))?;
        let limit = req
            .limit
            .unwrap_or(DEFAULT_HISTORY_LIMIT)
            .clamp(1, MAX_HISTORY_LIMIT);

        match req
            .kind
            .as_deref()
            .unwrap_or("episodes")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "episodes" => {
                let query = req
                    .query
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(query) = query {
                    let hits = self
                        .memory
                        .search_episodes(query, req.app.as_deref(), req.host.as_deref(), limit)
                        .map_err(|e| e.to_string())?;
                    if hits.is_empty() {
                        return Ok(vec![ContentBlock::text(format!(
                            "history_search: 0 episode matches for {query:?}"
                        ))]);
                    }
                    let mut out = format!("history_search: {} episode match(es)", hits.len());
                    append_episode_lines(&mut out, hits.into_iter().map(|hit| hit.record));
                    Ok(vec![ContentBlock::text(out)])
                } else {
                    let episodes = self
                        .memory
                        .list_recent_episodes(req.app.as_deref(), req.host.as_deref(), limit)
                        .map_err(|e| e.to_string())?;
                    if episodes.is_empty() {
                        return Ok(vec![ContentBlock::text(
                            "history_search: 0 recent episodes found",
                        )]);
                    }
                    let mut out = format!("history_search: {} recent episode(s)", episodes.len());
                    append_episode_lines(&mut out, episodes);
                    Ok(vec![ContentBlock::text(out)])
                }
            }
            "events" => {
                let events = self
                    .memory
                    .list_recent_events(req.event_kind.as_deref(), req.thread_id.as_deref(), limit)
                    .map_err(|e| e.to_string())?;
                if events.is_empty() {
                    return Ok(vec![ContentBlock::text(
                        "history_search: 0 background events found",
                    )]);
                }
                let mut out = format!("history_search: {} background event(s)", events.len());
                for ev in events {
                    let transition = match (ev.previous_status.as_deref(), ev.status.as_deref()) {
                        (Some(prev), Some(curr)) => format!(" ({prev} -> {curr})"),
                        (None, Some(curr)) => format!(" ({curr})"),
                        _ => String::new(),
                    };
                    let _ = write!(
                        out,
                        "\n- #{} [{}] {} via {}{transition}: {}",
                        ev.id,
                        ev.timestamp.to_rfc3339(),
                        ev.kind,
                        ev.source,
                        ev.summary
                    );
                }
                Ok(vec![ContentBlock::text(out)])
            }
            other => Err(format!(
                "unknown history_search kind {other:?}; expected \"episodes\" or \"events\""
            )),
        }
    }

    async fn handle_threads(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: ThreadsToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for threads: {e}"))?;

        match req.action.trim().to_ascii_lowercase().as_str() {
            "list" => {
                let state = self.memory.load_desk_state().map_err(|e| e.to_string())?;
                let items: Vec<_> = state
                    .active_threads
                    .iter()
                    .filter(|t| req.include_archived || !t.archived)
                    .collect();
                if items.is_empty() {
                    return Ok(vec![ContentBlock::text("threads: none")]);
                }
                let mut out = format!("threads ({}):", items.len());
                for t in items {
                    let mut tags = String::new();
                    if t.pinned {
                        tags.push_str(" [pinned]");
                    }
                    if t.archived {
                        tags.push_str(" [archived]");
                    }
                    if let Some(env_id) =
                        t.environment_id.as_deref().filter(|s| !s.trim().is_empty())
                    {
                        let _ = write!(tags, " [env={env_id}]");
                    }
                    if t.wake_prompt.is_some() {
                        tags.push_str(" [wake]");
                    } else if t.notify_on_settle {
                        tags.push_str(" [notify]");
                    }
                    let _ = write!(
                        out,
                        "\n- {} [{}]{tags} {} ({}): {}",
                        t.thread_id, t.status, t.project, t.host, t.topic
                    );
                }
                Ok(vec![ContentBlock::text(out)])
            }
            "watch" => {
                let tid = req
                    .thread_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "threads watch requires `thread_id`".to_string())?;
                let notify_on_settle = req
                    .notify_on_settle
                    .unwrap_or(self.notify_on_settle_default);
                let watched = self
                    .memory
                    .watch_thread(
                        tid,
                        req.host.as_deref(),
                        req.project.as_deref(),
                        req.topic.as_deref(),
                        req.status.as_deref(),
                        notify_on_settle,
                        req.wake_prompt.as_deref(),
                    )
                    .map_err(|e| e.to_string())?;
                let _ = self
                    .ping_hud(HudControlRequest::simple(HudControlAction::ThreadsChanged))
                    .await;
                let wake_note = if watched.wake_prompt.is_some() {
                    " + Copilot wakeup"
                } else {
                    ""
                };
                Ok(vec![ContentBlock::text(format!(
                    "threads: watching {} [{}] (notify={}{wake_note})",
                    watched.thread_id, watched.status, watched.notify_on_settle
                ))])
            }
            "pin" | "unpin" => {
                let pinned = req.action.eq_ignore_ascii_case("pin");
                let tid = req
                    .thread_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("threads {} requires `thread_id`", req.action))?;
                let updated = self
                    .memory
                    .set_thread_pinned(tid, pinned)
                    .map_err(|e| e.to_string())?;
                if updated.is_some() {
                    let _ = self
                        .ping_hud(HudControlRequest::simple(HudControlAction::ThreadsChanged))
                        .await;
                }
                match updated {
                    Some(t) => Ok(vec![ContentBlock::text(format!(
                        "threads: {} {} ({})",
                        if pinned { "pinned" } else { "unpinned" },
                        t.thread_id,
                        t.topic
                    ))]),
                    None => Ok(vec![ContentBlock::text(format!(
                        "threads: {tid} is not in desk_state"
                    ))]),
                }
            }
            "archive" | "unarchive" => {
                let archived = req.action.eq_ignore_ascii_case("archive");
                let tid = req
                    .thread_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("threads {} requires `thread_id`", req.action))?;
                let updated = self
                    .memory
                    .set_thread_archived(tid, archived)
                    .map_err(|e| e.to_string())?;
                if updated.is_some() {
                    let _ = self
                        .ping_hud(HudControlRequest::simple(HudControlAction::ThreadsChanged))
                        .await;
                }
                match updated {
                    Some(t) => Ok(vec![ContentBlock::text(format!(
                        "threads: {} {} ({})",
                        if archived { "archived" } else { "unarchived" },
                        t.thread_id,
                        t.topic
                    ))]),
                    None => Ok(vec![ContentBlock::text(format!(
                        "threads: {tid} is not in desk_state"
                    ))]),
                }
            }
            "prune" => {
                let max_age_secs = req.max_age_hours.map(|h| h.saturating_mul(3600));
                let report = self
                    .memory
                    .prune_tracked_threads(max_age_secs, req.remove_archived)
                    .map_err(|e| e.to_string())?;
                if !report.archived_ids.is_empty() || !report.removed_ids.is_empty() {
                    let _ = self
                        .ping_hud(HudControlRequest::simple(HudControlAction::ThreadsChanged))
                        .await;
                }
                Ok(vec![ContentBlock::text(format!(
                    "threads pruned: archived={} removed={} remaining_active={} remaining_archived={}",
                    report.archived_ids.len(),
                    report.removed_ids.len(),
                    report.remaining_active,
                    report.remaining_archived
                ))])
            }
            other => Err(format!(
                "unknown threads action {other:?}; expected \"list\", \"watch\", \"pin\", \"unpin\", \"archive\", \"unarchive\", or \"prune\""
            )),
        }
    }

    fn effective_live_config(&self) -> CopilotConfig {
        let mut cfg = load_layered_copilot_config(Some(&self.config.memory_dir))
            .ok()
            .flatten()
            .map(|l| l.config)
            .unwrap_or_else(|| self.config.clone());
        if let Ok(raw_mode) = std::env::var(COPILOT_SANDBOX_MODE_ENV)
            && let Ok(mode) = raw_mode.parse::<desktop_copilot::SandboxMode>()
        {
            cfg.sandbox_mode = mode;
            cfg.unsafe_skip_permissions = mode.is_bypass();
        }
        cfg
    }

    fn build_host_runner(
        &self,
        min_timeout: Option<Duration>,
    ) -> (CopilotConfig, BoardHostThreadRunner) {
        let cfg = self.effective_live_config();
        let mut runner = BoardHostThreadRunner::from_config(&cfg);
        if let Some(min_t) = min_timeout {
            if runner.timeout < min_t {
                runner.timeout = min_t;
            }
            if let Some(ref mut fb) = runner.fallback
                && fb.timeout < min_t
            {
                fb.timeout = min_t;
            }
        }
        (cfg, runner)
    }

    async fn handle_host_projects_list(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: HostProjectsListToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for host_projects_list: {e}"))?;
        let (cfg, runner) = self.build_host_runner(None);
        let device_label = normalize_host_mcp_device(&cfg, req.device.as_deref());
        let runner_host = (device_label != "local").then(|| device_label.clone());

        let projects =
            run_host_blocking(move |stop| runner.list_projects(runner_host.as_deref(), stop))
                .await?;

        let payload = json!({
            "device": device_label,
            "projects": projects.iter().map(format_host_project_json).collect::<Vec<_>>(),
        });
        let rendered = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed serializing host_projects_list response: {e}"))?;
        Ok(vec![ContentBlock::text(rendered)])
    }

    async fn handle_host_sessions_list(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: HostSessionsListToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for host_sessions_list: {e}"))?;
        let (cfg, runner) = self.build_host_runner(None);
        let device_label = normalize_host_mcp_device(&cfg, req.device.as_deref());
        let runner_host = (device_label != "local").then(|| device_label.clone());
        let project_arg = req.project.clone();
        let active_only = req.active;

        let sessions = run_host_blocking(move |stop| {
            runner.list_threads_with_options(
                project_arg.as_deref(),
                runner_host.as_deref(),
                active_only,
                stop,
            )
        })
        .await?;

        let payload = json!({
            "device": device_label,
            "sessions": sessions
                .iter()
                .map(|s| format_host_session_json(s, &device_label, None, None))
                .collect::<Vec<_>>(),
        });
        let rendered = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed serializing host_sessions_list response: {e}"))?;
        Ok(vec![ContentBlock::text(rendered)])
    }

    async fn handle_host_session_read(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: HostSessionReadToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for host_session_read: {e}"))?;
        let session_id = req.session_id.trim().to_string();
        if session_id.is_empty() {
            return Err("host_session_read requires a non-empty `session_id`".to_string());
        }
        let messages = match req.messages {
            Some(0) => {
                return Err(format!(
                    "host_session_read `messages` must be between 1 and {MAX_HOST_READ_MESSAGES}"
                ));
            }
            Some(n) => n.min(MAX_HOST_READ_MESSAGES),
            None => DEFAULT_HOST_READ_MESSAGES,
        };
        let (cfg, runner) = self.build_host_runner(None);
        let device_label = normalize_host_mcp_device(&cfg, req.device.as_deref());
        let runner_host = (device_label != "local").then(|| device_label.clone());

        let (summary, recent_messages) = run_host_blocking(move |stop| {
            runner.show_thread_with_recent_messages(
                &session_id,
                runner_host.as_deref(),
                Some(messages),
                stop,
            )
        })
        .await?;

        let payload = format_host_session_json(
            &summary,
            &device_label,
            None,
            (!recent_messages.is_empty()).then_some(recent_messages.as_slice()),
        );
        let rendered = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed serializing host_session_read response: {e}"))?;
        Ok(vec![ContentBlock::text(rendered)])
    }

    async fn handle_host_session_launch(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: HostSessionLaunchToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for host_session_launch: {e}"))?;
        let project = req.project.trim().to_string();
        if project.is_empty() {
            return Err("host_session_launch requires a non-empty `project`".to_string());
        }
        let prompt = req.prompt.trim().to_string();
        if prompt.is_empty() {
            return Err("host_session_launch requires a non-empty `prompt`".to_string());
        }
        let (cfg, runner) =
            self.build_host_runner(Some(Duration::from_secs(MIN_HOST_LAUNCH_TIMEOUT_SECS)));
        let device_label = normalize_host_mcp_device(&cfg, req.device.as_deref());
        let runner_host = (device_label != "local").then(|| device_label.clone());
        let title_arg = req.title.clone();
        let worktree_arg = req.worktree.clone();

        let summary = run_host_blocking(move |stop| {
            runner.start_thread_with_options(
                &project,
                &prompt,
                runner_host.as_deref(),
                title_arg.as_deref(),
                worktree_arg.as_deref(),
                stop,
            )
        })
        .await?;

        let payload = format_host_session_json(&summary, &device_label, None, None);
        let rendered = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed serializing host_session_launch response: {e}"))?;
        Ok(vec![ContentBlock::text(rendered)])
    }

    async fn handle_host_session_send(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: HostSessionSendToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for host_session_send: {e}"))?;
        let session_id = req.session_id.trim().to_string();
        if session_id.is_empty() {
            return Err("host_session_send requires a non-empty `session_id`".to_string());
        }
        let message = req.message.trim().to_string();
        if message.is_empty() {
            return Err("host_session_send requires a non-empty `message`".to_string());
        }
        let (cfg, runner) = self.build_host_runner(None);
        let device_label = normalize_host_mcp_device(&cfg, req.device.as_deref());
        let runner_host = (device_label != "local").then(|| device_label.clone());
        let steer = req.steer;

        let summary = run_host_blocking(move |stop| {
            runner.send_thread_with_options(
                &session_id,
                &message,
                runner_host.as_deref(),
                steer,
                stop,
            )
        })
        .await?;

        let payload = format_host_session_json(&summary, &device_label, Some(true), None);
        let rendered = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed serializing host_session_send response: {e}"))?;
        Ok(vec![ContentBlock::text(rendered)])
    }

    async fn handle_fleet_status(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: FleetStatusToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for fleet_status: {e}"))?;
        let cfg = self.effective_live_config();
        let last_hub_seq = self.memory.last_hub_seq().unwrap_or(0);
        let queued_outbox = self.memory.count_unsynced_outbox().unwrap_or(0);

        let hub_future = async {
            if cfg.hub.role != HubRole::Spoke {
                return (None, None, Vec::new());
            }
            match HubSyncClient::from_config(&cfg) {
                Ok(client) => match client.health().await {
                    Ok(health) => {
                        let presence = client
                            .delta(health.hub_seq)
                            .await
                            .map(|d| d.presence)
                            .unwrap_or_default();
                        (Some(health), None, presence)
                    }
                    Err(err) => (None, Some(err.to_string()), Vec::new()),
                },
                Err(err) => (None, Some(err.to_string()), Vec::new()),
            }
        };

        let tailscale_future = async {
            if req.include_tailscale {
                Some(query_tailscale_peers_async().await)
            } else {
                None
            }
        };

        let ((hub_health, hub_error, hub_peers), ts_result) =
            tokio::join!(hub_future, tailscale_future);

        let ts_peers = ts_result.as_ref().and_then(|r| r.as_ref().ok());
        let hub_url = cfg.hub.normalized_url();
        let matched_hub_peer = hub_url
            .as_deref()
            .zip(ts_peers)
            .and_then(|(url, peers)| match_tailscale_peer_for_url(url, peers));

        let alias = cfg.canonical_host_alias().unwrap_or("local");
        let mut out = format!(
            "fleet_status: role={} · host_alias={} · sandbox_mode={} · last_hub_seq={} · queued_outbox={}",
            cfg.hub.role,
            alias,
            cfg.effective_sandbox_mode(),
            last_hub_seq,
            queued_outbox,
        );

        if let Some(url) = hub_url.as_deref() {
            if let Some(peer) = matched_hub_peer {
                let _ = write!(
                    out,
                    "\nhub_url: {url} (tailscale peer: {}, {})",
                    peer.hostname,
                    if peer.online { "online" } else { "offline" }
                );
            } else {
                let _ = write!(out, "\nhub_url: {url}");
            }
        }

        if cfg.hub.role == HubRole::Spoke {
            if let Some(h) = hub_health {
                let connected = if h.connected_hosts.is_empty() {
                    "none".to_string()
                } else {
                    h.connected_hosts.join(", ")
                };
                let _ = write!(
                    out,
                    "\nhub: online (v{}, hub_seq={}, pending_reminders={}, connected=[{}])",
                    h.version, h.hub_seq, h.pending_reminders, connected
                );
            } else if let Some(err) = hub_error {
                let _ = write!(out, "\nhub: unreachable ({err})");
            }
        }

        if !hub_peers.is_empty() {
            let _ = write!(out, "\nhub_peers ({}):", hub_peers.len());
            for p in &hub_peers {
                let state = if !p.online {
                    "offline"
                } else if p.screen_locked {
                    "online, locked"
                } else {
                    "online, unlocked"
                };
                let _ = write!(
                    out,
                    "\n- {} [{state}] last_activity={}",
                    p.host_alias,
                    p.last_activity_at.to_rfc3339()
                );
            }
        }

        if let Some(ts_res) = &ts_result {
            match ts_res {
                Ok(peers) if !peers.is_empty() => {
                    let _ = write!(out, "\ntailscale_peers ({}):", peers.len());
                    for p in peers {
                        let mut tags: Vec<&str> = Vec::new();
                        if p.is_self {
                            tags.push("self");
                        }
                        if matched_hub_peer.is_some_and(|m| m.hostname == p.hostname) {
                            tags.push("hub");
                        }
                        tags.push(if p.online { "online" } else { "offline" });
                        let ip = p.display_ip().unwrap_or("-");
                        let os = p.os.as_deref().unwrap_or("-");
                        let _ = write!(
                            out,
                            "\n- {} [{}] ip={ip} ({os})",
                            p.hostname,
                            tags.join(", ")
                        );
                    }
                }
                Ok(_) => {
                    out.push_str("\ntailscale_peers: none");
                }
                Err(err) => {
                    let _ = write!(out, "\ntailscale: unavailable ({err})");
                }
            }
        }

        Ok(vec![ContentBlock::text(out)])
    }

    async fn handle_allowlist(&self, args: Value) -> Result<Vec<ContentBlock>, String> {
        let req: AllowlistToolArgs = serde_json::from_value(args)
            .map_err(|e| format!("invalid arguments for allowlist: {e}"))?;
        let action = req.action.trim().to_ascii_lowercase();

        match action.as_str() {
            "list" => {
                let cfg = self.effective_live_config();
                let mut out = format!(
                    "allowlist: sandbox_mode={} · isolated_gemini_dir={}",
                    cfg.effective_sandbox_mode(),
                    cfg.isolated_gemini_dir
                );
                if cfg.sandbox_allow.is_empty() {
                    out.push_str("\nsandbox_allow: (none)");
                } else {
                    let _ = write!(out, "\nsandbox_allow ({}):", cfg.sandbox_allow.len());
                    for rule in &cfg.sandbox_allow {
                        let _ = write!(out, "\n- {rule}");
                    }
                }
                if cfg.extra_add_dirs.is_empty() {
                    out.push_str("\nextra_add_dirs: (none)");
                } else {
                    let _ = write!(out, "\nextra_add_dirs ({}):", cfg.extra_add_dirs.len());
                    for dir in &cfg.extra_add_dirs {
                        let _ = write!(out, "\n- {}", dir.display());
                    }
                }
                Ok(vec![ContentBlock::text(out)])
            }
            "add" | "remove" => {
                let op = if action == "add" {
                    AllowlistMutationOp::Add
                } else {
                    AllowlistMutationOp::Remove
                };
                let rule = req.rule.as_deref().map(str::trim).filter(|s| !s.is_empty());
                let dir = req.dir.as_deref().map(str::trim).filter(|s| !s.is_empty());
                let target = match (rule, dir) {
                    (Some(_), Some(_)) => {
                        return Err("pass either `rule` or `dir`, not both".to_string());
                    }
                    (None, None) => {
                        return Err(format!(
                            "allowlist {action} requires either `rule` (command/read_file/write_file/read_url) or `dir` (extra_add_dirs)"
                        ));
                    }
                    (Some(r), None) => AllowlistMutationTarget::Rule(r.to_string()),
                    (None, Some(d)) => AllowlistMutationTarget::Dir(d.to_string()),
                };

                let report = persist_sandbox_allowlist_mutation(
                    Some(&self.config.memory_dir),
                    op,
                    target,
                    true,
                )
                .map_err(|e| e.to_string())?;
                tracing::info!(
                    action = %action,
                    field = report.field,
                    entry = %report.entry,
                    changed = report.changed,
                    reason = ?req.reason.as_deref().map(str::trim).filter(|s| !s.is_empty()),
                    "processed copilot allowlist mutation"
                );

                let reload_note = if report.changed {
                    match self
                        .ping_hud(HudControlRequest::simple(HudControlAction::Reload))
                        .await
                    {
                        Some(msg) => format!("; {msg}"),
                        None => "; reload Copilot session to apply".to_string(),
                    }
                } else {
                    String::new()
                };

                let verb = match (op, report.changed) {
                    (AllowlistMutationOp::Add, true) => "added",
                    (AllowlistMutationOp::Add, false) => "already present",
                    (AllowlistMutationOp::Remove, true) => "removed",
                    (AllowlistMutationOp::Remove, false) => "not found",
                };

                Ok(vec![ContentBlock::text(format!(
                    "allowlist: {verb} `{}` in {} ({} total; saved to {}{reload_note})",
                    report.entry,
                    report.field,
                    report.total_entries,
                    report.config_path.display(),
                ))])
            }
            other => Err(format!(
                "unknown allowlist action {other:?}; expected \"list\", \"add\", or \"remove\""
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TailscalePeerSummary {
    pub hostname: String,
    pub dns_name: Option<String>,
    pub tailscale_ips: Vec<String>,
    pub os: Option<String>,
    pub online: bool,
    pub is_self: bool,
}

impl TailscalePeerSummary {
    pub(crate) fn display_ip(&self) -> Option<&str> {
        self.tailscale_ips
            .iter()
            .find(|ip| ip.contains('.'))
            .or_else(|| self.tailscale_ips.first())
            .map(String::as_str)
    }
}

pub(crate) fn parse_tailscale_status_json(raw: &str) -> Result<Vec<TailscalePeerSummary>, String> {
    let val: Value = serde_json::from_str(raw)
        .map_err(|err| format!("failed parsing tailscale status JSON: {err}"))?;
    let mut peers = Vec::new();
    if let Some(self_node) = val.get("Self")
        && let Some(summary) = parse_tailscale_node(self_node, true)
    {
        peers.push(summary);
    }
    if let Some(peer_map) = val.get("Peer").and_then(Value::as_object) {
        let mut remote: Vec<TailscalePeerSummary> = peer_map
            .values()
            .filter_map(|node| parse_tailscale_node(node, false))
            .collect();
        remote.sort_by(|a, b| {
            a.hostname
                .to_ascii_lowercase()
                .cmp(&b.hostname.to_ascii_lowercase())
        });
        peers.extend(remote);
    }
    Ok(peers)
}

fn parse_tailscale_node(node: &Value, is_self: bool) -> Option<TailscalePeerSummary> {
    let obj = node.as_object()?;
    let dns_name = obj
        .get("DNSName")
        .and_then(Value::as_str)
        .map(|s| s.trim().trim_end_matches('.').to_string())
        .filter(|s| !s.is_empty());
    let hostname = obj
        .get("HostName")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            dns_name
                .as_deref()
                .and_then(|d| d.split('.').next())
                .map(ToString::to_string)
        })?;
    let tailscale_ips: Vec<String> = obj
        .get("TailscaleIPs")
        .and_then(Value::as_array)
        .map(|ips| {
            ips.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    let os = obj
        .get("OS")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let online = obj
        .get("Online")
        .and_then(Value::as_bool)
        .unwrap_or(is_self);
    Some(TailscalePeerSummary {
        hostname,
        dns_name,
        tailscale_ips,
        os,
        online,
        is_self,
    })
}

pub(crate) fn extract_url_host(url: &str) -> Option<&str> {
    let rest = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or(url.trim());
    let authority = rest.split('/').next()?;
    let host_port = authority.rsplit('@').next()?;
    if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().filter(|s| !s.is_empty())
    } else {
        host_port.split(':').next().filter(|s| !s.is_empty())
    }
}

pub(crate) fn match_tailscale_peer_for_url<'a>(
    url: &str,
    peers: &'a [TailscalePeerSummary],
) -> Option<&'a TailscalePeerSummary> {
    let host = extract_url_host(url)?.trim().trim_end_matches('.');
    peers.iter().find(|p| {
        p.tailscale_ips
            .iter()
            .any(|ip| ip.eq_ignore_ascii_case(host))
            || p.hostname.eq_ignore_ascii_case(host)
            || p.dns_name
                .as_deref()
                .is_some_and(|d| d.eq_ignore_ascii_case(host))
    })
}

fn resolve_tailscale_cli_candidates() -> Vec<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let mut candidates = vec![PathBuf::from("tailscale")];
        let app_bin = PathBuf::from(MACOS_TAILSCALE_APP_BIN);
        if app_bin.is_file() {
            candidates.push(app_bin);
        }
        candidates
    }
    #[cfg(not(target_os = "macos"))]
    {
        vec![PathBuf::from("tailscale")]
    }
}

async fn query_tailscale_peers_async() -> Result<Vec<TailscalePeerSummary>, String> {
    let mut last_err = "tailscale CLI not found".to_string();
    for bin in resolve_tailscale_cli_candidates() {
        let mut cmd = tokio::process::Command::new(&bin);
        cmd.args(["status", "--json"]).kill_on_drop(true);
        match tokio::time::timeout(TAILSCALE_STATUS_TIMEOUT, cmd.output()).await {
            Ok(Ok(out)) if out.status.success() => {
                let stdout = String::from_utf8_lossy(&out.stdout);
                return parse_tailscale_status_json(&stdout);
            }
            Ok(Ok(out)) => {
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                last_err = if stderr.is_empty() {
                    format!("{} exited with status {}", bin.display(), out.status)
                } else {
                    stderr
                };
            }
            Ok(Err(err)) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Ok(Err(err)) => {
                last_err = format!("failed running {}: {err}", bin.display());
            }
            Err(_) => {
                return Err(format!(
                    "tailscale status timed out after {}ms",
                    TAILSCALE_STATUS_TIMEOUT.as_millis()
                ));
            }
        }
    }
    Err(last_err)
}

fn append_episode_lines(out: &mut String, episodes: impl IntoIterator<Item = EpisodicRecord>) {
    for r in episodes {
        let _ = write!(
            out,
            "\n- #{} [{}] host={} app={}: {}",
            r.id,
            r.timestamp.to_rfc3339(),
            r.host,
            r.app.as_deref().unwrap_or("-"),
            r.summary
        );
        let mut ptrs = Vec::new();
        if let Some(tid) = r.thread_id {
            ptrs.push(format!("thread={tid}"));
        }
        if let Some(pr) = r.pr_url {
            ptrs.push(format!("pr={pr}"));
        }
        if let Some(bid) = r.board_id {
            ptrs.push(format!("board={bid}"));
        }
        if !ptrs.is_empty() {
            let _ = write!(out, " ({})", ptrs.join(", "));
        }
    }
}

pub(crate) fn resolve_reminder_fire_at(
    now: DateTime<Utc>,
    in_seconds: Option<i64>,
    at: Option<&str>,
) -> Result<DateTime<Utc>, String> {
    match (in_seconds, at.map(str::trim).filter(|s| !s.is_empty())) {
        (Some(_), Some(_)) => Err("pass either `in_seconds` or `at`, not both".to_string()),
        (None, None) => Err(
            "reminder add requires either `in_seconds` (1..=31536000) or RFC3339 `at`".to_string(),
        ),
        (Some(secs), None) => {
            if !(1..=MAX_REMINDER_DELAY_SECS).contains(&secs) {
                return Err(format!(
                    "`in_seconds` must be between 1 and {MAX_REMINDER_DELAY_SECS}"
                ));
            }
            Ok(now + ChronoDuration::seconds(secs))
        }
        (None, Some(ts_raw)) => DateTime::parse_from_rfc3339(ts_raw)
            .map(|dt| dt.with_timezone(&Utc))
            .map_err(|err| format!("invalid RFC3339 `at` timestamp {ts_raw:?}: {err}")),
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NotifyToolArgs {
    title: String,
    body: String,
    #[serde(default)]
    subtitle: Option<String>,
    #[serde(default)]
    sound: bool,
    #[serde(default)]
    toast: bool,
    #[serde(default = "default_true")]
    badge: bool,
    #[serde(default)]
    target_host: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReminderToolArgs {
    action: String,
    #[serde(default)]
    id: Option<i64>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    in_seconds: Option<i64>,
    #[serde(default)]
    at: Option<String>,
    #[serde(default)]
    wake_prompt: Option<String>,
    #[serde(default)]
    target_host: Option<String>,
    #[serde(default)]
    include_completed: bool,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HistorySearchToolArgs {
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    app: Option<String>,
    #[serde(default)]
    host: Option<String>,
    #[serde(default)]
    event_kind: Option<String>,
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ThreadsToolArgs {
    action: String,
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    host: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    topic: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    notify_on_settle: Option<bool>,
    #[serde(default)]
    wake_prompt: Option<String>,
    #[serde(default)]
    max_age_hours: Option<u64>,
    #[serde(default)]
    remove_archived: bool,
    #[serde(default)]
    include_archived: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FleetStatusToolArgs {
    #[serde(default = "default_true")]
    include_tailscale: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AllowlistToolArgs {
    action: String,
    #[serde(default)]
    rule: Option<String>,
    #[serde(default)]
    dir: Option<String>,
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostProjectsListToolArgs {
    #[serde(default)]
    device: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostSessionsListToolArgs {
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    active: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostSessionReadToolArgs {
    session_id: String,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    messages: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostSessionLaunchToolArgs {
    project: String,
    prompt: String,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    worktree: Option<String>,
    #[serde(default)]
    device: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostSessionSendToolArgs {
    session_id: String,
    message: String,
    #[serde(default)]
    steer: bool,
    #[serde(default)]
    device: Option<String>,
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

async fn run_host_blocking<T, F>(work: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce(&AtomicBool) -> Result<T, desktop_copilot::CopilotError> + Send + 'static,
{
    let stop = Arc::new(AtomicBool::new(false));
    let guard = CancelOnDrop(Arc::clone(&stop));
    let res = tokio::task::spawn_blocking(move || work(&stop))
        .await
        .map_err(|e| format!("host runner task failed: {e}"))?
        .map_err(|e| e.to_string());
    // Completed normally: disarm drop guard only after the blocking worker finished.
    drop(guard);
    res
}

fn normalize_host_mcp_device(cfg: &CopilotConfig, raw: Option<&str>) -> String {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return "local".to_string();
    };
    if trimmed.eq_ignore_ascii_case("local") {
        return "local".to_string();
    }
    if let Some(local_alias) = cfg.canonical_host_alias() {
        if trimmed.eq_ignore_ascii_case(local_alias) {
            return "local".to_string();
        }
        if let Some(local_dev) = cfg
            .fleet_meta
            .get(local_alias)
            .and_then(|m| m.board_device.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && trimmed.eq_ignore_ascii_case(local_dev)
        {
            return "local".to_string();
        }
    }
    trimmed.to_string()
}

fn format_host_project_json(project: &HostProject) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("id".to_string(), Value::String(project.id.clone()));
    map.insert("name".to_string(), Value::String(project.name.clone()));
    if let Some(root) = project
        .root_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert("root_path".to_string(), Value::String(root.to_string()));
    }
    if let Some(branch) = project
        .default_branch
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert(
            "default_branch".to_string(),
            Value::String(branch.to_string()),
        );
    }
    Value::Object(map)
}

fn format_host_session_json(
    summary: &ThreadSummary,
    device: &str,
    delivered: Option<bool>,
    messages: Option<&[Value]>,
) -> Value {
    let mut map = serde_json::Map::new();
    map.insert(
        "session_id".to_string(),
        Value::String(summary.thread_id.clone()),
    );
    if let Some(agent_id) = summary
        .agent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert("agent_id".to_string(), Value::String(agent_id.to_string()));
    }
    if let Some(host_kind) = summary
        .host_kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert(
            "host_kind".to_string(),
            Value::String(host_kind.to_string()),
        );
    }
    if let Some(project) = summary
        .project
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert("project".to_string(), Value::String(project.to_string()));
    }
    if let Some(cwd) = summary
        .cwd
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert("cwd".to_string(), Value::String(cwd.to_string()));
    }
    if !summary.title.trim().is_empty() {
        map.insert(
            "title".to_string(),
            Value::String(summary.title.trim().to_string()),
        );
    }
    map.insert("status".to_string(), Value::String(summary.status.clone()));
    if let Some(updated_at) = summary
        .updated_at
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert(
            "updated_at".to_string(),
            Value::String(updated_at.to_string()),
        );
    }
    if let Some(deep_link) = summary
        .deep_link
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert(
            "deep_link".to_string(),
            Value::String(deep_link.to_string()),
        );
    }
    map.insert("device".to_string(), Value::String(device.to_string()));
    if let Some(ok) = delivered {
        map.insert("delivered".to_string(), Value::Bool(ok));
    }
    if let Some(last) = summary
        .last_message
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert("last_message".to_string(), Value::String(last.to_string()));
    }
    if let Some(msgs) = messages {
        map.insert("messages".to_string(), Value::Array(msgs.to_vec()));
    }
    Value::Object(map)
}

const fn default_true() -> bool {
    true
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
    vec![
        make_tool(
            "notify",
            "Send a non-blocking macOS/OS notification and update the HUD unread badge/optional toast without stealing focus (optionally routed via Fleet Hub using target_host).",
            json!({
                "type": "object",
                "required": ["title", "body"],
                "properties": {
                    "title": { "type": "string" },
                    "body": { "type": "string" },
                    "subtitle": { "type": "string" },
                    "sound": { "type": "boolean", "default": false },
                    "toast": { "type": "boolean", "default": false },
                    "badge": { "type": "boolean", "default": true },
                    "target_host": { "type": "string", "description": "Optional delivery target host: \"active\" (most recently active unlocked fleet host) or an explicit host alias" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "reminder",
            "Schedule, list, or cancel daemon-backed non-blocking timers/reminders (optionally waking Copilot with wake_prompt and targeting \"active\" or an explicit fleet host alias).",
            json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["add", "list", "cancel"] },
                    "id": { "type": "integer" },
                    "title": { "type": "string" },
                    "message": { "type": "string" },
                    "in_seconds": { "type": "integer", "minimum": 1, "maximum": 31536000 },
                    "at": { "type": "string", "description": "RFC3339 timestamp" },
                    "wake_prompt": { "type": "string", "description": "Optional follow-up prompt run automatically by Copilot when due" },
                    "target_host": { "type": "string", "description": "Optional delivery target host for action=\"add\": \"active\" (default, follow-me) or an explicit host alias" },
                    "include_completed": { "type": "boolean", "default": false },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "history_search",
            "Fast SQLite FTS5 search over past Copilot episodes or recent background events in history.db.",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Optional FTS5 search keywords; when omitted or empty for kind=\"episodes\", lists the most recent episodes" },
                    "kind": { "type": "string", "enum": ["episodes", "events"], "default": "episodes" },
                    "app": { "type": "string" },
                    "host": { "type": "string" },
                    "event_kind": { "type": "string" },
                    "thread_id": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "threads",
            "List, watch (notify/wake on settle), pin/unpin, archive/unarchive, or prune tracked T3 threads in desk_state.json.",
            json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["list", "watch", "pin", "unpin", "archive", "unarchive", "prune"] },
                    "thread_id": { "type": "string" },
                    "host": { "type": "string" },
                    "project": { "type": "string" },
                    "topic": { "type": "string" },
                    "status": { "type": "string" },
                    "notify_on_settle": { "type": "boolean", "description": "Optional override; defaults to [watcher].notify_on_settle_default in copilot.toml (false by default)" },
                    "wake_prompt": { "type": "string", "description": "Optional follow-up prompt run by Copilot when thread settles or needs input" },
                    "max_age_hours": { "type": "integer", "minimum": 0 },
                    "remove_archived": { "type": "boolean", "default": false },
                    "include_archived": { "type": "boolean", "default": false }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "fleet_status",
            "Read-only Fleet Copilot Hub health, hub_seq, local outbox depth, sandbox_mode, peer presence, and Tailscale IP/alias mapping (runs outside the terminal sandbox).",
            json!({
                "type": "object",
                "properties": {
                    "include_tailscale": { "type": "boolean", "default": true, "description": "Query local Tailscale CLI (`tailscale status --json`, including macOS Tailscale.app fallback) to map Hub IP to peer alias" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "allowlist",
            "Inspect (`list`, auto-allowed) or request explicit user HUD approval (`add`/`remove`) to manage host-local Copilot sandbox allowlist rules (`command(...)`, `read_file(...)`, `write_file(...)`, `read_url(...)`) or `extra_add_dirs` in copilot.local.toml.",
            json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["list", "add", "remove"] },
                    "rule": { "type": "string", "description": "Validated Antigravity permission rule: command(<prefix>), read_file(<abs-path>), write_file(<abs-path>), or read_url(<domain>)" },
                    "dir": { "type": "string", "description": "Absolute directory path to add/remove in extra_add_dirs" },
                    "reason": { "type": "string", "description": "Short explanation shown to the user in the HUD Allow/Deny prompt" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "host_projects_list",
            "List projects registered on the interactive cockpit host (Orca / T3 Code / remote device via `board host projects`, running outside the terminal sandbox).",
            json!({
                "type": "object",
                "properties": {
                    "device": { "type": "string", "description": "Optional fleet host or board device alias (omit or pass \"local\" for the local machine)" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "host_sessions_list",
            "List interactive coding sessions on the cockpit host (Orca / T3 Code / remote device via `board host sessions`, running outside the terminal sandbox).",
            json!({
                "type": "object",
                "properties": {
                    "device": { "type": "string", "description": "Optional fleet host or board device alias (omit or pass \"local\" for the local machine)" },
                    "project": { "type": "string", "description": "Optional project name, repo key, or path filter" },
                    "active": { "type": "boolean", "default": false, "description": "Only return currently active/running sessions" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "host_session_read",
            "Read normalized state and recent messages of an interactive coding session (via `board host read`, running outside the terminal sandbox).",
            json!({
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": { "type": "string", "description": "Session/thread ID to inspect" },
                    "device": { "type": "string", "description": "Optional fleet host or board device alias" },
                    "messages": { "type": "integer", "minimum": 1, "maximum": 50, "default": 6, "description": "Maximum number of recent messages to return" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "host_session_launch",
            "Launch a new interactive coding session/thread on Orca, T3 Code, or a remote device (via `board host launch`, running outside the terminal sandbox). `project` accepts a repo/project name (e.g. \"agent-desktop\"), repo key, board slug, or absolute path directly.",
            json!({
                "type": "object",
                "required": ["project", "prompt"],
                "properties": {
                    "project": { "type": "string", "description": "Project name (e.g. \"agent-desktop\"), repo key, board slug, or absolute directory path" },
                    "prompt": { "type": "string", "description": "Initial prompt for the new session" },
                    "title": { "type": "string", "description": "Optional short session title" },
                    "worktree": { "type": "string", "description": "Optional worktree mode: \"auto\"/\"new\", \"none\"/\"local\", or a git base ref (e.g. \"origin/main\")" },
                    "device": { "type": "string", "description": "Optional fleet host or board device alias" }
                },
                "additionalProperties": false
            }),
        ),
        make_tool(
            "host_session_send",
            "Send a follow-up message to wake or steer an existing interactive coding session (via `board host send`, running outside the terminal sandbox).",
            json!({
                "type": "object",
                "required": ["session_id", "message"],
                "properties": {
                    "session_id": { "type": "string", "description": "Target session/thread ID" },
                    "message": { "type": "string", "description": "Message text to send" },
                    "steer": { "type": "boolean", "default": false, "description": "Steer an active turn immediately when supported by the host" },
                    "device": { "type": "string", "description": "Optional fleet host or board device alias" }
                },
                "additionalProperties": false
            }),
        ),
    ]
}

impl ServerHandler for CopilotMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(
                "agent-desktop-copilot",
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

/// Serve the built-in `copilot` MCP protocol over stdio until EOF.
pub async fn serve_stdio(cfg: CopilotConfig, control_sock: Option<PathBuf>) -> Result<()> {
    let sock = control_sock.or_else(|| Some(default_hud_control_socket_path()));
    let handler = CopilotMcp::new(cfg, sock);
    let running = handler.serve(rmcp::transport::stdio()).await?;
    running.waiting().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;
    use desktop_copilot::{EpisodicRecord, MockClock};
    use tempfile::TempDir;

    use super::*;

    fn sample_time() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 23, 8, 0, 0)
            .single()
            .expect("valid timestamp")
    }

    #[tokio::test]
    async fn copilot_mcp_tools_cover_reminders_history_search_and_thread_pruning() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let mcp = CopilotMcp::with_clock(cfg.clone(), clock.clone(), None);

        assert_eq!(tools().len(), 11);

        // 1. Reminders: add, list, cancel.
        let added = mcp
            .dispatch(
                "reminder",
                json!({
                    "action": "add",
                    "title": "Follow up on PR #71",
                    "message": "Check CI status",
                    "in_seconds": 300,
                    "wake_prompt": "Check PR #71 checks and ping me if failing."
                }),
            )
            .await
            .expect("add reminder");
        let added_txt = added[0].as_text().unwrap().text.as_str();
        assert!(added_txt.contains("reminder #1 scheduled"));
        assert!(added_txt.contains("notify+wake"));

        let listed = mcp
            .dispatch("reminder", json!({ "action": "list" }))
            .await
            .expect("list reminders");
        let listed_txt = listed[0].as_text().unwrap().text.as_str();
        assert!(listed_txt.contains("#1 [pending] [wake]"));
        assert!(listed_txt.contains("Follow up on PR #71"));

        let cancelled = mcp
            .dispatch("reminder", json!({ "action": "cancel", "id": 1 }))
            .await
            .expect("cancel reminder");
        assert!(cancelled[0].as_text().unwrap().text.contains("cancelled"));

        // 2. History search over FTS5 episodes.
        let store = MemoryStore::new(cfg.clone(), clock.clone());
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: sample_time(),
                app: Some("Terminal".into()),
                host: "local".into(),
                summary: "Fixed overlay clamping bug on Retina displays".into(),
                thread_id: Some("t3-42".into()),
                pr_url: Some("https://github.com/example/repo/pull/42".into()),
                board_id: Some("agent-desktop-42".into()),
                hub_seq: None,
            })
            .unwrap();
        let search = mcp
            .dispatch(
                "history_search",
                json!({ "query": "overlay clamping", "app": "Terminal", "limit": 5 }),
            )
            .await
            .expect("history search");
        let search_txt = search[0].as_text().unwrap().text.as_str();
        assert!(search_txt.contains("1 episode match"));
        assert!(search_txt.contains("thread=t3-42"));
        assert!(search_txt.contains("board=agent-desktop-42"));

        // 3. Threads: watch, pin, archive, prune.
        let watched = mcp
            .dispatch(
                "threads",
                json!({
                    "action": "watch",
                    "thread_id": "t3-active",
                    "project": "agent-desktop",
                    "topic": "Implement reminders",
                    "notify_on_settle": true,
                    "wake_prompt": "Summarize t3-active result"
                }),
            )
            .await
            .expect("watch thread");
        assert!(
            watched[0]
                .as_text()
                .unwrap()
                .text
                .contains("watching t3-active")
        );
        assert!(
            watched[0]
                .as_text()
                .unwrap()
                .text
                .contains("Copilot wakeup")
        );

        mcp.dispatch(
            "threads",
            json!({
                "action": "watch",
                "thread_id": "t3-done-stale",
                "project": "agent-desktop",
                "topic": "Old finished thread",
                "status": "completed",
                "notify_on_settle": false
            }),
        )
        .await
        .expect("register completed thread");

        mcp.dispatch(
            "threads",
            json!({
                "action": "watch",
                "thread_id": "t3-done-pinned",
                "project": "agent-desktop",
                "topic": "Important reference",
                "status": "completed",
                "notify_on_settle": false
            }),
        )
        .await
        .expect("register pinned candidate");

        mcp.dispatch(
            "threads",
            json!({ "action": "pin", "thread_id": "t3-done-pinned" }),
        )
        .await
        .expect("pin thread");

        let pruned = mcp
            .dispatch(
                "threads",
                json!({ "action": "prune", "remove_archived": true }),
            )
            .await
            .expect("prune threads");
        let pruned_txt = pruned[0].as_text().unwrap().text.as_str();
        assert!(pruned_txt.contains("archived=1"));
        assert!(pruned_txt.contains("removed=1"));
        assert!(pruned_txt.contains("remaining_active=2"));

        let list_after = mcp
            .dispatch("threads", json!({ "action": "list" }))
            .await
            .expect("list threads");
        let list_after_txt = list_after[0].as_text().unwrap().text.as_str();
        assert!(list_after_txt.contains("t3-active"));
        assert!(list_after_txt.contains("t3-done-pinned [completed] [pinned]"));
        assert!(!list_after_txt.contains("t3-done-stale"));
    }

    #[tokio::test]
    async fn history_search_empty_query_lists_recent_episodes_with_filters() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let mcp = CopilotMcp::with_clock(cfg.clone(), clock.clone(), None);

        // Empty DB with omitted query succeeds without error.
        let empty_res = mcp
            .dispatch("history_search", json!({}))
            .await
            .expect("omitted query on empty db");
        assert_eq!(
            empty_res[0].as_text().unwrap().text,
            "history_search: 0 recent episodes found"
        );

        let store = MemoryStore::new(cfg, clock.clone());
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: sample_time(),
                app: Some("Terminal".into()),
                host: "local".into(),
                summary: "Checked cargo build".into(),
                thread_id: Some("t3-1".into()),
                pr_url: None,
                board_id: None,
                hub_seq: None,
            })
            .unwrap();
        clock.advance(ChronoDuration::seconds(30));
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: Some("Safari".into()),
                host: "remote-mac".into(),
                summary: "Reviewed PR checks".into(),
                thread_id: None,
                pr_url: Some("https://github.com/example/repo/pull/99".into()),
                board_id: None,
                hub_seq: None,
            })
            .unwrap();

        // Empty string and omitted query both return recent episodes newest-first.
        for args in [
            json!({}),
            json!({ "kind": "episodes", "query": "" }),
            json!({ "kind": "episodes", "query": "   " }),
        ] {
            let res = mcp
                .dispatch("history_search", args)
                .await
                .expect("recent episodes fallback");
            let txt = res[0].as_text().unwrap().text.as_str();
            assert!(txt.contains("history_search: 2 recent episode(s)"));
            let idx_pr = txt.find("Reviewed PR checks").expect("newest episode");
            let idx_build = txt.find("Checked cargo build").expect("older episode");
            assert!(idx_pr < idx_build, "recent episodes should be newest-first");
        }

        // Optional app/host filters apply on empty-query fallback.
        let filtered = mcp
            .dispatch(
                "history_search",
                json!({ "app": "Terminal", "host": "local", "limit": 5 }),
            )
            .await
            .expect("filtered recent episodes");
        let filtered_txt = filtered[0].as_text().unwrap().text.as_str();
        assert!(filtered_txt.contains("history_search: 1 recent episode(s)"));
        assert!(filtered_txt.contains("Checked cargo build"));
        assert!(filtered_txt.contains("thread=t3-1"));
        assert!(!filtered_txt.contains("Reviewed PR checks"));
    }

    #[tokio::test]
    async fn threads_watch_uses_configured_notify_on_settle_default() {
        let tmp = TempDir::new().unwrap();
        let clock = Arc::new(MockClock::new(sample_time()));

        // Default config has watcher.notify_on_settle_default == false.
        let cfg_default = CopilotConfig::with_memory_dir(tmp.path().join("default"));
        assert!(!cfg_default.watcher.notify_on_settle_default);
        let mcp_default = CopilotMcp::with_clock(cfg_default.clone(), clock.clone(), None);
        let res = mcp_default
            .dispatch(
                "threads",
                json!({
                    "action": "watch",
                    "thread_id": "t3-quiet",
                    "project": "agent-desktop",
                    "topic": "Quiet watch"
                }),
            )
            .await
            .expect("watch with default notify=false");
        assert!(res[0].as_text().unwrap().text.contains("notify=false"));

        // Explicit notify_on_settle: true overrides default false.
        let res_override = mcp_default
            .dispatch(
                "threads",
                json!({
                    "action": "watch",
                    "thread_id": "t3-loud",
                    "notify_on_settle": true
                }),
            )
            .await
            .expect("watch with explicit notify=true");
        assert!(
            res_override[0]
                .as_text()
                .unwrap()
                .text
                .contains("notify=true")
        );

        // Configured watcher.notify_on_settle_default = true makes omitted notify_on_settle true.
        let mut cfg_notify = CopilotConfig::with_memory_dir(tmp.path().join("notify-on"));
        cfg_notify.watcher.notify_on_settle_default = true;
        let mcp_notify = CopilotMcp::with_clock(cfg_notify, clock, None);
        let res_cfg = mcp_notify
            .dispatch(
                "threads",
                json!({
                    "action": "watch",
                    "thread_id": "t3-cfg-default"
                }),
            )
            .await
            .expect("watch with configured notify=true");
        assert!(res_cfg[0].as_text().unwrap().text.contains("notify=true"));

        // Explicit notify_on_settle: false still overrides configured true.
        let res_cfg_off = mcp_notify
            .dispatch(
                "threads",
                json!({
                    "action": "watch",
                    "thread_id": "t3-cfg-override-off",
                    "notify_on_settle": false
                }),
            )
            .await
            .expect("watch with explicit notify=false");
        assert!(
            res_cfg_off[0]
                .as_text()
                .unwrap()
                .text
                .contains("notify=false")
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_reminder_and_notify_target_host_validation_and_hub_routing() {
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        use desktop_copilot::{
            HubConfig, HubDeliveryEvent, HubRole, HubStore, HubSyncClient, HubSyncWorker,
            SHARED_CONFIG_FILENAME, bind_hub_http, serve_hub_http,
        };
        use tokio::sync::watch;

        // Verify schema advertises target_host on both notify and reminder.
        let tool_list = tools();
        for name in ["notify", "reminder"] {
            let t = tool_list
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("missing tool {name}"));
            let props = t
                .input_schema
                .get("properties")
                .unwrap()
                .as_object()
                .unwrap();
            assert!(
                props.contains_key("target_host"),
                "tool {name} schema must include target_host"
            );
        }

        // Start a loopback Hub server.
        let clock = Arc::new(MockClock::new(sample_time()));
        let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
        let hub_cfg = HubConfig {
            role: HubRole::Hub,
            bind: "127.0.0.1".into(),
            port: 0,
            token: Some("mcp-target-host-token".into()),
            require_tailscale: false,
            ..HubConfig::default()
        };
        let (listener, addr, router, hub_handle) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(async move {
            let _ = serve_hub_http(listener, router, shutdown_rx).await;
        });
        let hub_url = format!("http://{addr}");

        // Configure Spoke A (`mac-a`) MCP handler.
        let dir_a = TempDir::new().unwrap();
        let mut cfg_a = CopilotConfig::with_memory_dir(dir_a.path());
        cfg_a.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(hub_url.clone()),
            token: Some("mcp-target-host-token".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mcp_a = CopilotMcp::with_clock(cfg_a.clone(), clock.clone(), None);

        // 1. Reminder target_host boundary validation rejects invalid values.
        for bad in ["", "   ", "mac/b", "-bad", "mac b"] {
            let err = mcp_a
                .dispatch(
                    "reminder",
                    json!({
                        "action": "add",
                        "title": "Bad target",
                        "in_seconds": 60,
                        "target_host": bad
                    }),
                )
                .await
                .expect_err("invalid reminder target_host must fail");
            assert!(err.contains("target_host"));
        }

        // Valid explicit target_host persists into MemoryStore and forwards to HubStore!
        let add_explicit = mcp_a
            .dispatch(
                "reminder",
                json!({
                    "action": "add",
                    "title": "Deploy check",
                    "message": "Check Air status",
                    "in_seconds": 120,
                    "target_host": "mac-b"
                }),
            )
            .await
            .expect("add reminder with explicit target_host");
        let add_txt = add_explicit[0].as_text().unwrap().text.as_str();
        assert!(add_txt.contains("target=mac-b"));

        let list_txt = mcp_a
            .dispatch("reminder", json!({ "action": "list" }))
            .await
            .expect("list reminders")[0]
            .as_text()
            .unwrap()
            .text
            .clone();
        assert!(list_txt.contains("[target=mac-b]"));

        // Sync Spoke A -> HubStore receives exact target_host = "mac-b".
        let mem_a = Arc::new(MemoryStore::new(cfg_a.clone(), clock.clone()));
        let worker_a = HubSyncWorker::new(
            cfg_a.clone(),
            dir_a.path().join(SHARED_CONFIG_FILENAME),
            mem_a,
            clock.clone(),
            HubSyncClient::from_config(&cfg_a).unwrap(),
        );
        worker_a.sync_once().await.expect("sync spoke A to hub");
        let snap = hub_store.snapshot().unwrap();
        assert_eq!(snap.reminders.len(), 1);
        assert_eq!(snap.reminders[0].target_host.as_deref(), Some("mac-b"));

        // 2. Notify target_host boundary validation rejects invalid values.
        let bad_notify = mcp_a
            .dispatch(
                "notify",
                json!({
                    "title": "Ping",
                    "body": "Bad target",
                    "target_host": "bad/host"
                }),
            )
            .await
            .expect_err("invalid notify target_host must fail");
        assert!(bad_notify.contains("target_host"));

        // 3. Standalone mode rejects remote target_host with actionable message.
        let dir_standalone = TempDir::new().unwrap();
        let cfg_standalone = CopilotConfig::with_memory_dir(dir_standalone.path());
        let mcp_standalone = CopilotMcp::with_clock(cfg_standalone, clock.clone(), None);
        let standalone_err = mcp_standalone
            .dispatch(
                "notify",
                json!({
                    "title": "Ping",
                    "body": "Remote attempt",
                    "target_host": "mac-b"
                }),
            )
            .await
            .expect_err("standalone remote notify must error");
        assert!(standalone_err.contains("fleet init --role spoke"));

        // 4. Connect Spoke B (`mac-b`) to Hub stream -> MCP notify(target_host: "mac-b") delivers live!
        //    Also set `default_host = "mac-b"` on Spoke A to verify `hub.host_alias` ("mac-a")
        //    still governs origin_host and local-vs-remote routing.
        let mut cfg_a_remote_default = cfg_a.clone();
        cfg_a_remote_default.default_host = "mac-b".into();
        let mcp_a_remote_default =
            CopilotMcp::with_clock(cfg_a_remote_default, clock.clone(), None);

        let dir_b = TempDir::new().unwrap();
        let mut cfg_b = CopilotConfig::with_memory_dir(dir_b.path());
        cfg_b.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-b".into()),
            url: Some(hub_url.clone()),
            token: Some("mcp-target-host-token".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_b = Arc::new(MemoryStore::new(cfg_b.clone(), clock.clone()));
        let worker_b = HubSyncWorker::new(
            cfg_b.clone(),
            dir_b.path().join(SHARED_CONFIG_FILENAME),
            mem_b,
            clock.clone(),
            HubSyncClient::from_config(&cfg_b).unwrap(),
        );
        let stop_b = Arc::new(AtomicBool::new(false));
        let (handle_b, mut rx_b) = worker_b.spawn(stop_b);
        let health_client = HubSyncClient::from_config(&cfg_a).unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if handle_b.status().connected
                    && health_client
                        .health()
                        .await
                        .is_ok_and(|h| h.connected_hosts.iter().any(|x| x == "mac-b"))
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "spoke B should register on hub stream before live notify (status={:?})",
                handle_b.status()
            )
        });

        let live_res = mcp_a_remote_default
            .dispatch(
                "notify",
                json!({
                    "title": "Build Ready",
                    "body": "Tests green on mac-a",
                    "toast": true,
                    "target_host": "mac-b"
                }),
            )
            .await
            .expect("live notify to mac-b");
        assert!(
            live_res[0]
                .as_text()
                .unwrap()
                .text
                .contains("notify: delivered to mac-b via hub")
        );

        let recv_b = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match rx_b.recv().await {
                    Some(HubDeliveryEvent::Notification {
                        notification,
                        origin_host,
                    }) => break (notification, origin_host),
                    Some(_) => continue,
                    None => panic!("spoke B delivery channel closed"),
                }
            }
        })
        .await
        .expect("spoke B should receive MCP-routed notification");
        assert_eq!(recv_b.0.title, "Build Ready");
        assert_eq!(recv_b.1, "mac-a");

        // 5. Offline host (`mac-c`) queues on Hub and drains when `mac-c` connects later!
        let queued_res = mcp_a
            .dispatch(
                "notify",
                json!({
                    "title": "Offline Ping",
                    "body": "Waiting for mac-c",
                    "target_host": "mac-c"
                }),
            )
            .await
            .expect("queued notify to offline mac-c");
        assert!(
            queued_res[0]
                .as_text()
                .unwrap()
                .text
                .contains("notify: queued on hub for mac-c")
        );

        let dir_c = TempDir::new().unwrap();
        let mut cfg_c = CopilotConfig::with_memory_dir(dir_c.path());
        cfg_c.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-c".into()),
            url: Some(hub_url),
            token: Some("mcp-target-host-token".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_c = Arc::new(MemoryStore::new(cfg_c.clone(), clock.clone()));
        let worker_c = HubSyncWorker::new(
            cfg_c.clone(),
            dir_c.path().join(SHARED_CONFIG_FILENAME),
            mem_c,
            clock,
            HubSyncClient::from_config(&cfg_c).unwrap(),
        );
        let stop_c = Arc::new(AtomicBool::new(false));
        let (handle_c, mut rx_c) = worker_c.spawn(stop_c);

        let recv_c = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match rx_c.recv().await {
                    Some(HubDeliveryEvent::Notification {
                        notification,
                        origin_host,
                    }) => break (notification, origin_host),
                    Some(_) => continue,
                    None => panic!("spoke C delivery channel closed"),
                }
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "spoke C should receive queued MCP notification on reconnect (status={:?})",
                handle_c.status()
            )
        });
        assert_eq!(recv_c.0.title, "Offline Ping");
        assert_eq!(recv_c.1, "mac-a");

        handle_b.request_shutdown();
        handle_c.request_shutdown();
        let _ = shutdown_tx.send(true);
        hub_handle.shutdown().await;
        let _ = server_task.await;
    }

    #[test]
    fn tailscale_status_json_parser_and_hub_url_matcher() {
        let sample = r#"{
            "Self": {
                "HostName": "mac-a",
                "DNSName": "mac-a.example.ts.net.",
                "TailscaleIPs": ["100.64.0.10", "fd7a::10"],
                "OS": "macOS",
                "Online": true
            },
            "Peer": {
                "node-1": {
                    "HostName": "hub-vps",
                    "DNSName": "hub-vps.example.ts.net.",
                    "TailscaleIPs": ["100.64.0.2", "fd7a::2"],
                    "OS": "linux",
                    "Online": true
                },
                "node-2": {
                    "HostName": "mac-b",
                    "DNSName": "mac-b.example.ts.net.",
                    "TailscaleIPs": ["100.64.0.11"],
                    "OS": "macOS",
                    "Online": false
                }
            }
        }"#;
        let peers = parse_tailscale_status_json(sample).expect("parse tailscale json");
        assert_eq!(peers.len(), 3);
        assert!(peers[0].is_self);
        assert_eq!(peers[0].hostname, "mac-a");
        assert_eq!(peers[0].display_ip(), Some("100.64.0.10"));

        let matched =
            match_tailscale_peer_for_url("http://100.64.0.2:9488", &peers).expect("match hub IP");
        assert_eq!(matched.hostname, "hub-vps");
        assert!(matched.online);

        let matched_v6 =
            match_tailscale_peer_for_url("http://[fd7a::2]:9488", &peers).expect("match hub IPv6");
        assert_eq!(matched_v6.hostname, "hub-vps");

        let matched_dns = match_tailscale_peer_for_url("https://mac-b.example.ts.net:9487", &peers)
            .expect("match DNSName");
        assert_eq!(matched_dns.hostname, "mac-b");
        assert!(!matched_dns.online);
    }

    #[tokio::test]
    async fn copilot_mcp_fleet_status_and_allowlist_crud_roundtrip() {
        use desktop_copilot::{
            HubConfig, HubRole, HubStore, LOCAL_CONFIG_FILENAME, SHARED_CONFIG_FILENAME,
            bind_hub_http, serve_hub_http,
        };
        use tokio::sync::watch;

        let clock = Arc::new(MockClock::new(sample_time()));
        let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
        let hub_cfg = HubConfig {
            role: HubRole::Hub,
            bind: "127.0.0.1".into(),
            port: 0,
            token: Some("fleet-status-test-token".into()),
            require_tailscale: false,
            ..HubConfig::default()
        };
        let (listener, addr, router, hub_handle) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(async move {
            let _ = serve_hub_http(listener, router, shutdown_rx).await;
        });

        let tmp = TempDir::new().unwrap();
        let mem_dir = tmp.path().join("agent-desktop").join("copilot");
        std::fs::create_dir_all(&mem_dir).unwrap();
        let shared_path = tmp
            .path()
            .join("agent-desktop")
            .join(SHARED_CONFIG_FILENAME);
        std::fs::write(&shared_path, "model = \"gemini-4-neon\"\n").unwrap();
        let local_path = tmp.path().join("agent-desktop").join(LOCAL_CONFIG_FILENAME);
        std::fs::write(
            &local_path,
            format!(
                "[hub]\nrole = \"spoke\"\nhost_alias = \"mac-a\"\nurl = \"http://{addr}\"\ntoken = \"fleet-status-test-token\"\n"
            ),
        )
        .unwrap();

        let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
        cfg.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(format!("http://{addr}")),
            token: Some("fleet-status-test-token".into()),
            ..HubConfig::default()
        };
        let mcp = CopilotMcp::with_clock(cfg, clock, None);

        // 1. fleet_status queries live Hub health without Tailscale subprocess.
        let status = mcp
            .dispatch("fleet_status", json!({ "include_tailscale": false }))
            .await
            .expect("fleet_status");
        let status_txt = status[0].as_text().unwrap().text.as_str();
        assert!(status_txt.contains("role=spoke"));
        assert!(status_txt.contains("host_alias=mac-a"));
        assert!(status_txt.contains("sandbox_mode=auto"));
        assert!(status_txt.contains("hub: online"));

        // 2. allowlist list starts empty.
        let list0 = mcp
            .dispatch("allowlist", json!({ "action": "list" }))
            .await
            .expect("allowlist list");
        assert!(
            list0[0]
                .as_text()
                .unwrap()
                .text
                .contains("sandbox_allow: (none)")
        );

        // 3. allowlist add rule persists to copilot.local.toml (never touching shared config).
        let added = mcp
            .dispatch(
                "allowlist",
                json!({
                    "action": "add",
                    "rule": "command(gh pr view)",
                    "reason": "Inspect pull request status"
                }),
            )
            .await
            .expect("allowlist add rule");
        let added_txt = added[0].as_text().unwrap().text.as_str();
        assert!(added_txt.contains("added `command(gh pr view)` in sandbox_allow"));

        // Duplicate add is idempotent.
        let dup = mcp
            .dispatch(
                "allowlist",
                json!({ "action": "add", "rule": "command(  gh   pr view )" }),
            )
            .await
            .expect("allowlist duplicate add");
        assert!(
            dup[0]
                .as_text()
                .unwrap()
                .text
                .contains("already present `command(gh pr view)`")
        );

        // Dangerous rule is rejected cleanly.
        assert!(
            mcp.dispatch(
                "allowlist",
                json!({ "action": "add", "rule": "command(sudo)" }),
            )
            .await
            .is_err()
        );

        // Add directory to extra_add_dirs.
        let extra_dir = tmp.path().join("workspace-repo");
        std::fs::create_dir_all(&extra_dir).unwrap();
        let added_dir = mcp
            .dispatch(
                "allowlist",
                json!({
                    "action": "add",
                    "dir": extra_dir.to_str().unwrap(),
                    "reason": "Read project files"
                }),
            )
            .await
            .expect("allowlist add dir");
        assert!(
            added_dir[0]
                .as_text()
                .unwrap()
                .text
                .contains("in extra_add_dirs")
        );

        // Verify list reflects both entries and shared config was untouched.
        let list1 = mcp
            .dispatch("allowlist", json!({ "action": "list" }))
            .await
            .expect("allowlist list after add");
        let list1_txt = list1[0].as_text().unwrap().text.as_str();
        assert!(list1_txt.contains("command(gh pr view)"));
        assert!(list1_txt.contains("workspace-repo"));
        assert_eq!(
            std::fs::read_to_string(&shared_path).unwrap(),
            "model = \"gemini-4-neon\"\n"
        );
        assert!(local_path.is_file());

        // Remove both entries cleanly.
        let removed_rule = mcp
            .dispatch(
                "allowlist",
                json!({ "action": "remove", "rule": "command(gh pr view)" }),
            )
            .await
            .expect("allowlist remove rule");
        assert!(
            removed_rule[0]
                .as_text()
                .unwrap()
                .text
                .contains("removed `command(gh pr view)`")
        );
        let removed_dir = mcp
            .dispatch(
                "allowlist",
                json!({ "action": "remove", "dir": extra_dir.to_str().unwrap() }),
            )
            .await
            .expect("allowlist remove dir");
        assert!(removed_dir[0].as_text().unwrap().text.contains("removed `"));

        // Also verify lower-layer preservation & non-resurrection when legacy copilot.toml defines sandbox_allow.
        let legacy_path = tmp.path().join("agent-desktop").join("copilot.toml");
        std::fs::write(&legacy_path, "sandbox_allow = [\"command(ps)\"]\n").unwrap();
        // Reset local_path without sandbox_allow so it inherits from legacy layer.
        std::fs::write(
            &local_path,
            format!(
                "[hub]\nrole = \"spoke\"\nhost_alias = \"mac-a\"\nurl = \"http://{addr}\"\ntoken = \"fleet-status-test-token\"\n"
            ),
        )
        .unwrap();
        mcp.dispatch(
            "allowlist",
            json!({ "action": "add", "rule": "command(gh)" }),
        )
        .await
        .expect("add over legacy layer");
        let after_add = mcp
            .dispatch("allowlist", json!({ "action": "list" }))
            .await
            .unwrap();
        let after_add_txt = after_add[0].as_text().unwrap().text.as_str();
        assert!(after_add_txt.contains("command(ps)"));
        assert!(after_add_txt.contains("command(gh)"));

        // Removing both must persist an empty array so command(ps) does not resurrect from legacy.
        mcp.dispatch(
            "allowlist",
            json!({ "action": "remove", "rule": "command(ps)" }),
        )
        .await
        .unwrap();
        mcp.dispatch(
            "allowlist",
            json!({ "action": "remove", "rule": "command(gh)" }),
        )
        .await
        .unwrap();
        let after_clear = mcp
            .dispatch("allowlist", json!({ "action": "list" }))
            .await
            .unwrap();
        assert!(
            after_clear[0]
                .as_text()
                .unwrap()
                .text
                .contains("sandbox_allow: (none)")
        );

        let _ = shutdown_tx.send(true);
        hub_handle.shutdown().await;
        let _ = server_task.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn copilot_mcp_host_tools_roundtrip_local_remote_and_validation() {
        use std::os::unix::fs::PermissionsExt as _;

        let tmp = TempDir::new().unwrap();
        let mem_dir = tmp.path().join("mem");
        std::fs::create_dir_all(&mem_dir).unwrap();
        let args_log = tmp.path().join("board-args.log");

        let fake_board = tmp.path().join("fake-board");
        let script = format!(
            r#"#!/bin/sh
printf '%s\n' "$*" >> {log}
if [ "$1" != "host" ]; then
  echo "unexpected command $*" >&2
  exit 2
fi
shift
sub="$1"
shift
case "$sub" in
  projects)
    printf '%s\n' '[{{"id":"github.com/example/agent-desktop","name":"agent-desktop","root_path":"/work/agent-desktop","default_branch":"main"}}]'
    ;;
  sessions)
    printf '%s\n' '[{{"session_id":"orca-sess-1","agent_id":"orca:orca-sess-1","host_kind":"orca","project":"agent-desktop","title":"Investigate latency","status":"running","updated_at":"2026-12-26T12:00:00Z","deep_link":"orca://session/orca-sess-1"}}]'
    ;;
  read)
    big_msg=$(printf 'x%.0s' $(seq 1 2000))
    printf '{{"session_id":"%s","host_kind":"orca","project":"agent-desktop","title":"Investigate latency","status":"running","messages":[{{"role":"user","text":"first prompt","at":"2026-12-26T12:00:00Z"}},{{"role":"assistant","text":"%s","at":"2026-12-26T12:01:00Z"}},{{"role":"assistant","text":"final status ok","at":"2026-12-26T12:02:00Z"}}]}}' "$1" "$big_msg"
    ;;
  launch)
    printf '%s\n' '{{"session_id":"orca-sess-new","agent_id":"orca:orca-sess-new","host_kind":"orca","project":"agent-desktop","cwd":"/work/agent-desktop","title":"Fix Copilot launch","status":"starting","deep_link":"orca://session/orca-sess-new"}}'
    ;;
  send)
    printf '%s\n' '{{"session_id":"orca-sess-new","delivered":true,"host_kind":"orca","status":"running","last_message":"steered update"}}'
    ;;
  *)
    echo "unknown host subcommand $sub" >&2
    exit 2
    ;;
esac
"#,
            log = args_log.display()
        );
        std::fs::write(&fake_board, script).unwrap();
        let mut perms = std::fs::metadata(&fake_board).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_board, perms).unwrap();

        let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
        cfg.board_bin = fake_board.clone();
        cfg.hub.host_alias = Some("mac-pro".into());
        cfg.fleet_meta.insert(
            "mac-pro".into(),
            desktop_copilot::FleetHostMeta {
                board_device: Some("mac-pro-dev".into()),
                ..Default::default()
            },
        );
        cfg.fleet_meta.insert(
            "mac-air".into(),
            desktop_copilot::FleetHostMeta {
                board_device: Some("mac-air-dev".into()),
                ..Default::default()
            },
        );

        let clock = Arc::new(MockClock::new(sample_time()));
        let mcp = CopilotMcp::with_clock(cfg, clock, None);

        // Verify all 5 host_* tools are registered with expected names.
        let all_tools = tools();
        let tool_names: Vec<&str> = all_tools.iter().map(|t| t.name.as_ref()).collect();
        for expected in [
            "host_projects_list",
            "host_sessions_list",
            "host_session_read",
            "host_session_launch",
            "host_session_send",
        ] {
            assert!(
                tool_names.contains(&expected),
                "missing expected copilot MCP tool {expected}"
            );
        }

        // 1. host_projects_list (local + local alias normalization + remote device).
        let proj_local = mcp
            .dispatch("host_projects_list", json!({}))
            .await
            .expect("host_projects_list local");
        let proj_local_json: Value =
            serde_json::from_str(&proj_local[0].as_text().unwrap().text).unwrap();
        assert_eq!(proj_local_json["device"], "local");
        assert_eq!(proj_local_json["projects"][0]["name"], "agent-desktop");

        let proj_self_alias = mcp
            .dispatch("host_projects_list", json!({ "device": "mac-pro-dev" }))
            .await
            .expect("host_projects_list self board_device alias");
        let proj_self_json: Value =
            serde_json::from_str(&proj_self_alias[0].as_text().unwrap().text).unwrap();
        assert_eq!(proj_self_json["device"], "local");

        let proj_remote = mcp
            .dispatch("host_projects_list", json!({ "device": "mac-air" }))
            .await
            .expect("host_projects_list remote");
        let proj_remote_json: Value =
            serde_json::from_str(&proj_remote[0].as_text().unwrap().text).unwrap();
        assert_eq!(proj_remote_json["device"], "mac-air");

        // 2. host_sessions_list with project + active filters.
        let sessions = mcp
            .dispatch(
                "host_sessions_list",
                json!({ "project": "agent-desktop", "active": true }),
            )
            .await
            .expect("host_sessions_list");
        let sessions_json: Value =
            serde_json::from_str(&sessions[0].as_text().unwrap().text).unwrap();
        assert_eq!(sessions_json["device"], "local");
        assert_eq!(sessions_json["sessions"][0]["session_id"], "orca-sess-1");
        assert_eq!(sessions_json["sessions"][0]["host_kind"], "orca");

        // 3. host_session_read returns structured recent messages even on large payloads.
        let read = mcp
            .dispatch(
                "host_session_read",
                json!({ "session_id": "orca-sess-1", "messages": 3 }),
            )
            .await
            .expect("host_session_read");
        let read_json: Value = serde_json::from_str(&read[0].as_text().unwrap().text).unwrap();
        assert_eq!(read_json["session_id"], "orca-sess-1");
        assert_eq!(read_json["last_message"], "final status ok");
        let msgs = read_json["messages"].as_array().expect("messages array");
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[2]["text"], "final status ok");

        // 4. host_session_launch works directly by project name without host_projects_list.
        let launched = mcp
            .dispatch(
                "host_session_launch",
                json!({
                    "project": "agent-desktop",
                    "prompt": "-start investigating",
                    "title": "Fix Copilot launch",
                    "worktree": "auto"
                }),
            )
            .await
            .expect("host_session_launch");
        let launched_json: Value =
            serde_json::from_str(&launched[0].as_text().unwrap().text).unwrap();
        assert_eq!(launched_json["session_id"], "orca-sess-new");
        assert_eq!(launched_json["host_kind"], "orca");
        assert_eq!(launched_json["status"], "starting");
        assert_eq!(launched_json["device"], "local");

        // 5. host_session_send with steer.
        let sent = mcp
            .dispatch(
                "host_session_send",
                json!({
                    "session_id": "orca-sess-new",
                    "message": "Check tests too",
                    "steer": true
                }),
            )
            .await
            .expect("host_session_send");
        let sent_json: Value = serde_json::from_str(&sent[0].as_text().unwrap().text).unwrap();
        assert_eq!(sent_json["session_id"], "orca-sess-new");
        assert_eq!(sent_json["delivered"], true);
        assert_eq!(sent_json["last_message"], "steered update");

        // 6. Boundary validation rejects blank required fields, messages=0, and unknown fields.
        assert!(
            mcp.dispatch("host_session_read", json!({ "session_id": "   " }))
                .await
                .is_err()
        );
        assert!(
            mcp.dispatch(
                "host_session_read",
                json!({ "session_id": "orca-sess-1", "messages": 0 })
            )
            .await
            .is_err()
        );
        assert!(
            mcp.dispatch(
                "host_session_launch",
                json!({ "project": "", "prompt": "hi" })
            )
            .await
            .is_err()
        );
        assert!(
            mcp.dispatch(
                "host_session_launch",
                json!({ "project": "agent-desktop", "prompt": "  " })
            )
            .await
            .is_err()
        );
        assert!(
            mcp.dispatch(
                "host_session_send",
                json!({ "session_id": "orca-sess-new", "message": "" })
            )
            .await
            .is_err()
        );
        assert!(
            mcp.dispatch("host_projects_list", json!({ "unexpected": true }))
                .await
                .is_err()
        );

        // Verify recorded board CLI invocations: self board_device omits --device,
        // remote alias mapped, leading-hyphen escaped, steer passed.
        let log_body = std::fs::read_to_string(&args_log).unwrap();
        assert!(
            !log_body.contains("--device mac-pro-dev"),
            "self board_device alias must execute locally without --device: {log_body}"
        );
        assert!(log_body.contains("host projects --device mac-air-dev --json"));
        assert!(log_body.contains("host sessions --project agent-desktop --active --json"));
        assert!(log_body.contains("host launch --project agent-desktop --prompt=-start investigating --title Fix Copilot launch --worktree auto --json"));
        assert!(
            log_body.contains("host send orca-sess-new --message Check tests too --steer --json")
        );

        // Verify launch min_timeout propagates to LocalT3Runner fallback too.
        let (_, launch_runner) =
            mcp.build_host_runner(Some(Duration::from_secs(MIN_HOST_LAUNCH_TIMEOUT_SECS)));
        assert_eq!(
            launch_runner.timeout,
            Duration::from_secs(MIN_HOST_LAUNCH_TIMEOUT_SECS)
        );
        assert_eq!(
            launch_runner.fallback.as_ref().expect("fallback").timeout,
            Duration::from_secs(MIN_HOST_LAUNCH_TIMEOUT_SECS)
        );
    }
}
