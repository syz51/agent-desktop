//! Tier 2 `desktop copilot` CLI handlers, [`DesktopTransport`] adapter for
//! [`DesktopClient`], and the native macOS HUD + warm [`AgyStreamSession`] +
//! zero-token [`desktop_copilot::ThreadWatcher`] runtime coordinator.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use desktop_copilot::{
    AgyStreamSession, CopilotConfig, DesktopCallFuture, DesktopTransport, FleetPeerSummary,
    LlmEffort, MemoryStore, RuntimeIdentity, StreamTurnEvent, StreamTurnOptions, SystemClock,
    display_model_name, format_tool_activity_line,
};
use desktop_proto::{ListWindowsParams, RpcMethod, RpcResult, WindowInfo};
use serde::Serialize;

use crate::client::DesktopClient;

impl DesktopTransport for DesktopClient {
    fn call<'a>(&'a self, host: Option<&'a str>, method: RpcMethod) -> DesktopCallFuture<'a> {
        Box::pin(async move { DesktopClient::call(self, host, method).await })
    }
}

/// Optional CLI overrides applied on top of [`CopilotConfig::default`].
#[derive(Debug, Clone, Default)]
pub struct CopilotConfigOverrides {
    pub memory_dir: Option<PathBuf>,
    pub model: Option<String>,
    pub effort: Option<LlmEffort>,
    pub agy_bin: Option<PathBuf>,
    pub unsafe_skip_permissions: bool,
}

/// Build and validate a [`CopilotConfig`], applying optional CLI overrides.
pub fn build_copilot_config(overrides: CopilotConfigOverrides) -> Result<CopilotConfig> {
    let mut cfg = match overrides.memory_dir {
        Some(dir) => CopilotConfig::with_memory_dir(dir),
        None => CopilotConfig::default(),
    };
    if let Some(model) = overrides.model {
        cfg.model = model;
    }
    if let Some(effort) = overrides.effort {
        cfg.default_effort = effort;
    }
    if let Some(agy_bin) = overrides.agy_bin {
        cfg.agy_bin = agy_bin;
    }
    if overrides.unsafe_skip_permissions {
        cfg.unsafe_skip_permissions = true;
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Validate an explicit `--cwd` CLI override at the boundary so typos fail fast
/// instead of silently falling back to `$HOME`.
pub fn validate_explicit_cwd(cwd: Option<PathBuf>) -> Result<Option<PathBuf>> {
    if let Some(dir) = cwd {
        if !dir.is_dir() {
            anyhow::bail!(
                "--cwd {} does not exist or is not a directory",
                dir.display()
            );
        }
        return Ok(Some(dir));
    }
    Ok(None)
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct FocusedContext {
    app: Option<String>,
    bundle_id: Option<String>,
    window_title: Option<String>,
    window_id: Option<u32>,
}

/// Platform-neutral snapshot of the application that was frontmost immediately
/// before the Copilot HUD took focus.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct PreviousAppHint {
    name: String,
    bundle_id: Option<String>,
    pid: i32,
}

fn is_agent_desktop_window(
    w: &WindowInfo,
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> bool {
    own_window_id.is_some_and(|wid| w.id == wid)
        || own_pid.is_some_and(|pid| w.app.pid == Some(pid))
        || w.app
            .bundle_id
            .as_deref()
            .is_some_and(|b| b.eq_ignore_ascii_case("com.syz.agent-desktop"))
        || w.app.name.eq_ignore_ascii_case("AgentDesktop")
}

fn is_normal_visible_window(
    w: &WindowInfo,
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> bool {
    !is_agent_desktop_window(w, own_pid, own_window_id)
        && w.on_screen
        && !w.minimized
        && w.layer == 0
}

fn focused_context_from_window(w: &WindowInfo) -> FocusedContext {
    FocusedContext {
        app: (!w.app.name.trim().is_empty()).then(|| w.app.name.clone()),
        bundle_id: w
            .app
            .bundle_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        window_title: (!w.title.trim().is_empty()).then(|| w.title.clone()),
        window_id: Some(w.id),
    }
}

/// Select the true user-facing focused window from `ListWindows`, compensating
/// for the Copilot HUD (`AgentDesktop`) temporarily taking macOS key focus when
/// the user summons `Option+Space` and submits a prompt.
#[cfg(any(target_os = "macos", test))]
fn select_focused_window(
    windows: &[WindowInfo],
    previous_app: Option<&PreviousAppHint>,
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> FocusedContext {
    if let Some(prev) = previous_app {
        let candidates: Vec<&WindowInfo> = windows
            .iter()
            .filter(|w| is_normal_visible_window(w, own_pid, own_window_id))
            .collect();

        let matched = u32::try_from(prev.pid)
            .ok()
            .filter(|pid| *pid > 0)
            .and_then(|pid| candidates.iter().copied().find(|w| w.app.pid == Some(pid)))
            .or_else(|| {
                prev.bundle_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .and_then(|bid| {
                        candidates.iter().copied().find(|w| {
                            w.app
                                .bundle_id
                                .as_deref()
                                .is_some_and(|wb| wb.eq_ignore_ascii_case(bid))
                        })
                    })
            })
            .or_else(|| {
                let name = prev.name.trim();
                (!name.is_empty()).then_some(name).and_then(|n| {
                    candidates
                        .iter()
                        .copied()
                        .find(|w| w.app.name.eq_ignore_ascii_case(n))
                })
            });

        if let Some(w) = matched {
            return focused_context_from_window(w);
        }

        // Preserve at least the pre-HUD app identity when the app has no normal
        // visible window (e.g. minimized or desktop/Finder with no open windows).
        let fallback_name = (!prev.name.trim().is_empty()).then(|| prev.name.clone());
        let fallback_bid = prev
            .bundle_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if fallback_name.is_some() || fallback_bid.is_some() {
            return FocusedContext {
                app: fallback_name,
                bundle_id: fallback_bid,
                window_title: None,
                window_id: None,
            };
        }
    }

    select_focused_window_without_previous_app(windows, own_pid, own_window_id)
}

fn select_focused_window_without_previous_app(
    windows: &[WindowInfo],
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> FocusedContext {
    if let Some(w) = windows
        .iter()
        .find(|w| w.focused && !is_agent_desktop_window(w, own_pid, own_window_id))
    {
        return focused_context_from_window(w);
    }

    if let Some(w) = windows
        .iter()
        .find(|w| is_normal_visible_window(w, own_pid, own_window_id))
    {
        return focused_context_from_window(w);
    }

    FocusedContext::default()
}

/// Fetch zero-vision focused-window metadata from `desktopd` with a short 2s timeout.
/// Non-fatal if `desktopd` is unreachable or no window is focused.
async fn fetch_focused_context_cli(client: &DesktopClient, host: &str) -> FocusedContext {
    let res = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        client.call(
            Some(host),
            RpcMethod::ListWindows(ListWindowsParams {
                app: None,
                include_displays: false,
            }),
        ),
    )
    .await;
    match res {
        Ok(Ok(RpcResult::Windows { windows, .. })) => {
            select_focused_window_without_previous_app(&windows, None, None)
        }
        Ok(Ok(_)) => FocusedContext::default(),
        Ok(Err(err)) => {
            tracing::debug!(error = %err, host, "focused-window context lookup skipped");
            FocusedContext::default()
        }
        Err(_) => {
            tracing::debug!(host, "focused-window context lookup timed out");
            FocusedContext::default()
        }
    }
}

#[cfg(target_os = "macos")]
async fn fetch_focused_context_hud(
    client: &DesktopClient,
    host: &str,
    previous_app: Option<&PreviousAppHint>,
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> FocusedContext {
    let res = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        client.call(
            Some(host),
            RpcMethod::ListWindows(ListWindowsParams {
                app: None,
                include_displays: false,
            }),
        ),
    )
    .await;
    match res {
        Ok(Ok(RpcResult::Windows { windows, .. })) => {
            select_focused_window(&windows, previous_app, own_pid, own_window_id)
        }
        Ok(Ok(_)) => select_focused_window(&[], previous_app, own_pid, own_window_id),
        Ok(Err(err)) => {
            tracing::debug!(error = %err, host, "focused-window context lookup skipped");
            select_focused_window(&[], previous_app, own_pid, own_window_id)
        }
        Err(_) => {
            tracing::debug!(host, "focused-window context lookup timed out");
            select_focused_window(&[], previous_app, own_pid, own_window_id)
        }
    }
}

/// Query `desktopd` (status + fleet hosts) concurrently with bounded timeouts
/// to build a grounded [`RuntimeIdentity`] for Turn 1 of a fresh session.
///
/// The `list_hosts()` timeout (`3s`) exceeds `DesktopClient::list_hosts`'s
/// per-peer connect timeout (`1.5s`) so an offline/asleep peer never drops
/// online peers from the fleet summary.
async fn fetch_runtime_identity(
    client: &DesktopClient,
    target_host: &str,
    cwd: Option<&Path>,
) -> RuntimeIdentity {
    let (status_res, hosts_res) = tokio::join!(
        tokio::time::timeout(
            std::time::Duration::from_millis(1500),
            client.call(Some("local"), RpcMethod::Status),
        ),
        tokio::time::timeout(std::time::Duration::from_millis(3000), client.list_hosts()),
    );

    let mut identity = RuntimeIdentity {
        target_host: target_host.to_string(),
        cwd: cwd.map(Path::to_path_buf),
        ..RuntimeIdentity::default()
    };

    if let Ok(Ok(RpcResult::Status(st))) = status_res {
        if !st.host.trim().is_empty() {
            identity.local_hostname = Some(st.host);
        }
        if !st.os.trim().is_empty() {
            identity.platform = st.os;
        }
    }

    if let Ok(hosts) = hosts_res {
        identity.fleet_peers = hosts
            .into_iter()
            .map(|h| FleetPeerSummary {
                name: h.alias,
                host_name: h.status.map(|s| s.host),
                online: h.reachable,
            })
            .collect();
    }

    identity
}

/// Derive a compact chip label for the HUD header/footer (e.g. `"Hydrogen"`, `"Helium"`, `"Carbon"`, `"Neon"`).
#[cfg(any(target_os = "macos", test))]
fn hud_chip_model_label(slug: &str) -> String {
    let lower = slug.trim().to_ascii_lowercase();
    if lower.contains("hydrogen") {
        return "Hydrogen".to_string();
    }
    if lower.contains("helium") {
        return "Helium".to_string();
    }
    if lower.contains("carbon") {
        return "Carbon".to_string();
    }
    if lower.contains("neon") {
        return "Neon".to_string();
    }
    let display = display_model_name(slug);
    display
        .split(" (")
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&display)
        .to_string()
}

/// Ordered live activity-line tracker for a single streaming Copilot turn.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Default)]
struct HudActivityTracker {
    entries: Vec<(Option<usize>, String)>,
}

#[cfg(any(target_os = "macos", test))]
impl HudActivityTracker {
    fn new_starting() -> Self {
        Self {
            entries: vec![(None, "⠋ Inspecting active window…".to_string())],
        }
    }

    fn on_phase(&mut self, phase: &str) {
        let trimmed = phase.trim();
        if trimmed.is_empty() {
            return;
        }
        let line = format!("⠋ {trimmed}");
        if let Some((None, existing)) = self.entries.last_mut()
            && existing.starts_with("⠋ ")
        {
            *existing = line;
            return;
        }
        self.entries.push((None, line));
    }

    fn on_init(&mut self, model: &str, tool_count: usize) {
        let ready = format!(
            "✓ Session ready ({}, {} tools)",
            display_model_name(model),
            tool_count
        );
        if let Some(pos) = self
            .entries
            .iter()
            .position(|(step, line)| step.is_none() && line.starts_with("⠋ "))
        {
            self.entries[pos] = (None, ready);
        } else {
            self.entries.push((None, ready));
        }
    }

    fn on_tool_start(&mut self, step_index: usize, name: &str, detail: Option<&str>) {
        // Clear any trailing transient non-tool phase spinner once a concrete tool starts.
        if let Some((None, existing)) = self.entries.last()
            && existing.starts_with("⠋ ")
        {
            self.entries.pop();
        }
        let line = format_tool_activity_line(name, detail, false, false, None);
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|(idx, _)| *idx == Some(step_index))
        {
            entry.1 = line;
        } else {
            self.entries.push((Some(step_index), line));
        }
    }

    fn on_tool_done(
        &mut self,
        step_index: usize,
        name: &str,
        detail: Option<&str>,
        duration_secs: Option<f64>,
        failed: bool,
    ) {
        let line = format_tool_activity_line(name, detail, true, failed, duration_secs);
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|(idx, _)| *idx == Some(step_index))
        {
            entry.1 = line;
        } else {
            self.entries.push((Some(step_index), line));
        }
    }

    fn on_cancelled(&mut self) {
        self.mark_inflight_aborted();
        self.entries.push((None, "✗ Stopped by user".to_string()));
    }

    fn finish_error_lines(&mut self) -> Vec<String> {
        self.mark_inflight_aborted();
        self.lines()
    }

    fn finish_lines(&mut self) -> Vec<String> {
        self.strip_transient_spinners();
        self.lines()
    }

    fn lines(&self) -> Vec<String> {
        self.entries.iter().map(|(_, line)| line.clone()).collect()
    }

    fn strip_transient_spinners(&mut self) {
        self.entries
            .retain(|(step, line)| !(step.is_none() && line.starts_with("⠋ ")));
    }

    fn mark_inflight_aborted(&mut self) {
        self.strip_transient_spinners();
        for (_, line) in &mut self.entries {
            if let Some(rest) = line.strip_prefix("⠋ ") {
                *line = format!("✗ {rest}");
            }
        }
    }
}

/// Execute a single `desktop copilot ask <PROMPT>` turn via [`AgyStreamSession`].
pub async fn run_ask(
    client: Arc<DesktopClient>,
    cfg: CopilotConfig,
    prompt: String,
    mut opts: StreamTurnOptions,
    no_visual: bool,
    json_out: bool,
) -> Result<()> {
    let clock = Arc::new(SystemClock);
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    let target_host = opts
        .host
        .clone()
        .unwrap_or_else(|| cfg.default_host.clone());

    opts.runtime_identity =
        Some(fetch_runtime_identity(&client, &target_host, opts.cwd.as_deref()).await);

    if !no_visual {
        let focused = fetch_focused_context_cli(&client, &target_host).await;
        opts.focused_app = focused.app;
        opts.focused_bundle_id = focused.bundle_id;
        opts.focused_window = focused.window_title;
        opts.focused_window_id = focused.window_id;
    }

    if !json_out {
        opts.on_event = Some(Arc::new(|ev| match ev {
            StreamTurnEvent::Phase(p) => {
                eprintln!("  ⠋ {p}");
            }
            StreamTurnEvent::Init {
                model, tool_count, ..
            } => {
                eprintln!(
                    "  ✓ Session ready ({}, {} tools)",
                    display_model_name(&model),
                    tool_count
                );
            }
            StreamTurnEvent::ToolStart { name, detail, .. } => {
                eprintln!(
                    "  {}",
                    format_tool_activity_line(&name, detail.as_deref(), false, false, None)
                );
            }
            StreamTurnEvent::ToolDone {
                name,
                detail,
                duration_secs,
                failed,
                ..
            } => {
                eprintln!(
                    "  {}",
                    format_tool_activity_line(
                        &name,
                        detail.as_deref(),
                        true,
                        failed,
                        duration_secs
                    )
                );
            }
            StreamTurnEvent::TextDelta(_)
            | StreamTurnEvent::Usage(_)
            | StreamTurnEvent::TurnDone { .. }
            | StreamTurnEvent::Error(_) => {}
        }));
    }

    let session = AgyStreamSession::new(cfg, clock, memory);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_sig = Arc::clone(&stop);
    let ctrlc_handle = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            stop_sig.store(true, Ordering::Relaxed);
        }
    });

    let outcome = session.send_turn(&prompt, opts, &stop).await;
    ctrlc_handle.abort();
    let outcome = outcome?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
    } else {
        println!("{}", outcome.reply);
        eprintln!(
            "[copilot: {}, {} tool(s), {} ctx ({} cached), {:.1}s]",
            outcome.model,
            outcome.tools_used.len(),
            outcome.usage.context_tokens,
            outcome.usage.cache_read_tokens,
            outcome.duration_secs,
        );
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct CopilotStateView {
    memory_dir: PathBuf,
    profile_path: PathBuf,
    playbooks_dir: PathBuf,
    desk_state_path: PathBuf,
    history_db_path: PathBuf,
    default_host: String,
    model: String,
    smart_model: String,
    effort: LlmEffort,
    unsafe_skip_permissions: bool,
    agy_bin: PathBuf,
    t3_bin: PathBuf,
    board_bin: PathBuf,
    playbooks: Vec<String>,
    desk_state: desktop_copilot::DeskState,
}

/// Inspect persistent `DeskState`, active tracked threads, rolling recent actions,
/// transient pointers, active model/effort, and resolved binary paths.
pub fn run_state(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let desk_state = memory.load_desk_state()?;
    let playbooks = memory.list_playbooks()?;

    let effective_model = desk_state
        .preferred_model
        .as_deref()
        .unwrap_or(&cfg.model)
        .to_string();
    let model_source_note = if desk_state.preferred_model.is_some() {
        " [persisted]"
    } else {
        ""
    };

    if json_out {
        let view = CopilotStateView {
            memory_dir: cfg.memory_dir.clone(),
            profile_path: cfg.profile_path.clone(),
            playbooks_dir: cfg.playbooks_dir.clone(),
            desk_state_path: cfg.desk_state_path.clone(),
            history_db_path: cfg.history_db_path.clone(),
            default_host: cfg.default_host.clone(),
            model: effective_model,
            smart_model: cfg.smart_model.clone(),
            effort: cfg.default_effort,
            unsafe_skip_permissions: cfg.unsafe_skip_permissions,
            agy_bin: cfg.agy_bin.clone(),
            t3_bin: cfg.t3_bin.clone(),
            board_bin: cfg.board_bin.clone(),
            playbooks,
            desk_state,
        };
        println!("{}", serde_json::to_string_pretty(&view)?);
        return Ok(());
    }

    println!("memory_dir: {}", cfg.memory_dir.display());
    println!("profile:    {}", cfg.profile_path.display());
    println!(
        "playbooks:  {} ({} loaded on demand)",
        cfg.playbooks_dir.display(),
        playbooks.len()
    );
    println!("desk_state: {}", cfg.desk_state_path.display());
    println!("history_db: {}", cfg.history_db_path.display());
    println!(
        "model:      {} ({}) · effort={}{}",
        effective_model,
        display_model_name(&effective_model),
        cfg.default_effort,
        model_source_note,
    );
    println!(
        "binaries:   agy={} t3={} board={}",
        cfg.agy_bin.display(),
        cfg.t3_bin.display(),
        cfg.board_bin.display(),
    );
    println!(
        "pointers:   host={} window={} pr={} file={}",
        desk_state.last_host.as_deref().unwrap_or("-"),
        desk_state.last_window.as_deref().unwrap_or("-"),
        desk_state.last_pr.as_deref().unwrap_or("-"),
        desk_state.last_file.as_deref().unwrap_or("-"),
    );

    if desk_state.active_threads.is_empty() {
        println!("tracked_threads: none");
    } else {
        println!("tracked_threads ({}):", desk_state.active_threads.len());
        for t in &desk_state.active_threads {
            println!(
                "  {} [{}] {} ({}) — {} (updated {})",
                t.thread_id,
                t.status,
                t.project,
                t.host,
                t.topic,
                t.updated_at.to_rfc3339(),
            );
        }
    }

    if desk_state.recent_actions.is_empty() {
        println!("recent_actions: none");
    } else {
        println!("recent_actions ({}):", desk_state.recent_actions.len());
        for a in &desk_state.recent_actions {
            println!(
                "  [{}] {} ({}): {}",
                a.timestamp.to_rfc3339(),
                a.rung,
                if a.ok { "ok" } else { "err" },
                a.summary,
            );
        }
    }

    Ok(())
}

/// Poll interval while waiting for the user's interactive permission decision
/// in the HUD so in-band `stop` cancellation returns promptly.
#[cfg(any(target_os = "macos", test))]
const PERMISSION_WAIT_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(25);

/// Brief settle window when the HUD callback resolves with `false` so a
/// concurrent `HudCommand` (`StopActiveTurn`, `ResetContext`, `Submit`,
/// `SelectModel`, `Quit`) that synchronously cleared the prompt on the AppKit
/// main thread can advance `interrupt_epoch` / `stop` before we classify the
/// decision as `Deny` vs `Cancel`.
#[cfg(any(target_os = "macos", test))]
const PERMISSION_DENY_CANCEL_SETTLE: std::time::Duration = std::time::Duration::from_millis(20);

/// Serializes interactive HUD permission prompt show/clear dispatches with a
/// monotonic generation counter so a detached blocking thread from a cancelled
/// or timed-out turn can never clear a newer turn's permission prompt.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Default)]
struct PermissionPromptGate {
    generation: std::sync::Mutex<u64>,
}

#[cfg(any(target_os = "macos", test))]
impl PermissionPromptGate {
    fn begin_prompt(&self, show: impl FnOnce()) -> u64 {
        let mut generation = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *generation = generation.wrapping_add(1);
        let my_gen = *generation;
        show();
        my_gen
    }

    fn clear_if_matching(&self, expected_gen: u64, clear: impl FnOnce()) -> bool {
        let generation = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *generation == expected_gen {
            clear();
            true
        } else {
            false
        }
    }

    fn clear_any(&self, clear: impl FnOnce()) {
        let mut generation = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *generation = generation.wrapping_add(1);
        clear();
    }
}

/// Wait on a one-shot boolean permission decision from the interactive HUD
/// while observing both `stop` and `interrupt_epoch` so turn cancellation
/// dismisses the prompt cleanly and never misclassifies an interruption as
/// `Deny`.
///
/// - `Ok(true)` (while not interrupted) -> [`desktop_copilot::PermissionDecision::Allow`]
/// - `Ok(false)` / `Err(Disconnected)` (while not interrupted after `deny_settle`) -> [`desktop_copilot::PermissionDecision::Deny`]
/// - `stop` becomes `true` or `interrupt_epoch` advances -> invokes `on_cancel()` and returns [`desktop_copilot::PermissionDecision::Cancel`]
#[cfg(any(target_os = "macos", test))]
fn await_hud_permission_decision(
    rx: &std::sync::mpsc::Receiver<bool>,
    stop: &AtomicBool,
    interrupt_epoch: &std::sync::atomic::AtomicU64,
    prompt_epoch: u64,
    deny_settle: std::time::Duration,
    on_cancel: impl FnOnce(),
) -> desktop_copilot::PermissionDecision {
    use std::sync::mpsc::RecvTimeoutError;

    use desktop_copilot::PermissionDecision;

    let is_interrupted =
        || stop.load(Ordering::Acquire) || interrupt_epoch.load(Ordering::Acquire) != prompt_epoch;

    loop {
        if is_interrupted() {
            on_cancel();
            return PermissionDecision::Cancel;
        }
        match rx.recv_timeout(PERMISSION_WAIT_POLL_INTERVAL) {
            Ok(true) => {
                if is_interrupted() {
                    on_cancel();
                    return PermissionDecision::Cancel;
                }
                return PermissionDecision::Allow;
            }
            Ok(false) | Err(RecvTimeoutError::Disconnected) => {
                if is_interrupted() {
                    on_cancel();
                    return PermissionDecision::Cancel;
                }
                if !deny_settle.is_zero() {
                    std::thread::sleep(deny_settle);
                    if is_interrupted() {
                        on_cancel();
                        return PermissionDecision::Cancel;
                    }
                }
                return PermissionDecision::Deny;
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

/// Bridge ACP `session/request_permission` callbacks to the native macOS HUD
/// inline Allow / Deny strip without coupling `desktop-macos` to `desktop-copilot`.
#[cfg(target_os = "macos")]
fn make_hud_permission_handler(
    hud: desktop_macos::hud::HudHandle,
    prompt_gate: Arc<PermissionPromptGate>,
    interrupt_epoch: Arc<std::sync::atomic::AtomicU64>,
) -> desktop_copilot::PermissionPromptHandler {
    use desktop_copilot::{PermissionDecision, PermissionRequest};
    use desktop_macos::hud::HudPermissionRequest;

    Arc::new(move |req: PermissionRequest, stop: Arc<AtomicBool>| {
        if stop.load(Ordering::Acquire) {
            return PermissionDecision::Cancel;
        }
        let prompt_epoch = interrupt_epoch.load(Ordering::Acquire);
        let hud_req = HudPermissionRequest {
            id: req.id,
            tool_name: req.tool_name,
            title: req.title,
            detail: req.detail,
        };
        let (tx, rx) = std::sync::mpsc::channel::<bool>();
        let my_gen = prompt_gate.begin_prompt(|| {
            hud.show_permission_prompt(hud_req, move |allow| {
                let _ = tx.send(allow);
            });
        });
        await_hud_permission_decision(
            &rx,
            &stop,
            &interrupt_epoch,
            prompt_epoch,
            PERMISSION_DENY_CANCEL_SETTLE,
            || {
                prompt_gate.clear_if_matching(my_gen, || {
                    hud.clear_permission_prompt();
                });
            },
        )
    })
}

/// Snapshot `(context_tokens, cache_read_tokens)` from `session.usage()` and
/// mirror them into the HUD coordinator's atomic counters so hot ACP model
/// switches preserve live session usage rather than zeroing it.
#[cfg(any(target_os = "macos", test))]
fn sync_session_usage_counters(
    session: &AgyStreamSession,
    last_ctx_tokens: &std::sync::atomic::AtomicU64,
    last_cached_tokens: &std::sync::atomic::AtomicU64,
) -> (u64, u64) {
    let usage = session.usage();
    last_ctx_tokens.store(usage.context_tokens, Ordering::Relaxed);
    last_cached_tokens.store(usage.cache_read_tokens, Ordering::Relaxed);
    (usage.context_tokens, usage.cache_read_tokens)
}

/// Spawn a best-effort zero-token background `agy acp` pre-warm task that never
/// mutates HUD UI state or marks the HUD working.
#[cfg(any(target_os = "macos", test))]
fn spawn_background_prewarm(
    session: &Arc<AgyStreamSession>,
    cwd: Option<PathBuf>,
    stop: &Arc<AtomicBool>,
) -> tokio::task::JoinHandle<()> {
    let session = Arc::clone(session);
    let stop = Arc::clone(stop);
    tokio::spawn(async move {
        match session.prewarm(cwd, &stop).await {
            Ok(()) => {
                tracing::debug!(
                    pid = ?session.child_pid(),
                    "background agy acp pre-warm complete"
                );
            }
            Err(desktop_copilot::CopilotError::Cancelled(_)) => {
                tracing::debug!("background agy acp pre-warm cancelled");
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "best-effort background agy acp pre-warm failed"
                );
            }
        }
    })
}

/// Signal `prewarm_stop` and await (or abort + briefly await) any in-flight
/// background pre-warm task so no orphan `agy acp` child process survives
/// Reset or Quit.
#[cfg(any(target_os = "macos", test))]
async fn stop_and_await_prewarm(
    prewarm_stop: &AtomicBool,
    prewarm_task: &mut Option<tokio::task::JoinHandle<()>>,
) {
    prewarm_stop.store(true, Ordering::Release);
    if let Some(mut task) = prewarm_task.take()
        && tokio::time::timeout(std::time::Duration::from_secs(2), &mut task)
            .await
            .is_err()
    {
        task.abort();
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut task).await;
    }
}

/// Reset ephemeral copilot context and transient pointers while preserving
/// standing profile rules, playbooks, tracked threads, and episodic history.
pub fn run_reset(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let desk_state = memory.clear_transient_pointers()?;
    if let Err(err) = memory.checkpoint_wal() {
        tracing::debug!(error = %err, "best-effort WAL checkpoint on copilot reset failed");
    }
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "reset": true,
                "active_threads": desk_state.active_threads.len(),
                "recent_actions": desk_state.recent_actions.len(),
            }))?
        );
    } else {
        println!(
            "Reset ephemeral copilot context and transient pointers (preserved {} tracked thread(s) and profile/history).",
            desk_state.active_threads.len()
        );
    }
    Ok(())
}

/// Print `profile.md` and available lazy playbook slugs.
pub fn run_memory_show(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let profile = memory.load_profile()?;
    let playbooks = memory.list_playbooks()?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "profile_path": cfg.profile_path,
                "profile": profile,
                "playbooks": playbooks,
            }))?
        );
    } else {
        print!("{profile}");
        if !profile.ends_with('\n') {
            println!();
        }
        println!("\nPlaybooks ({}):", playbooks.len());
        if playbooks.is_empty() {
            println!("  (none)");
        } else {
            for slug in playbooks {
                println!("  - {slug}");
            }
        }
    }
    Ok(())
}

/// Append a standing rule to `profile.md` and display the unified diff.
pub fn run_memory_add_rule(cfg: &CopilotConfig, rule: &str, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let update = memory.append_profile_rule(rule)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&update)?);
    } else {
        if update.added {
            println!(
                "Updated {} ({} bytes):",
                update.path.display(),
                update.size_bytes
            );
            print!("{}", update.diff);
        } else {
            println!(
                "Rule already present in {} ({} bytes).",
                update.path.display(),
                update.size_bytes
            );
        }
        if let Some(warning) = update.size_warning {
            eprintln!("warning: {warning}");
        }
    }
    Ok(())
}

/// List available lazy playbooks in `playbooks_dir`.
pub fn run_memory_playbooks(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let playbooks = memory.list_playbooks()?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&playbooks)?);
    } else if playbooks.is_empty() {
        println!("No playbooks saved in {}.", cfg.playbooks_dir.display());
    } else {
        for slug in playbooks {
            println!("{slug}");
        }
    }
    Ok(())
}

/// Query SQLite FTS5 episodic history on demand.
pub fn run_memory_search(
    cfg: &CopilotConfig,
    query: &str,
    app: Option<&str>,
    host: Option<&str>,
    limit: usize,
    json_out: bool,
) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let hits = memory.search_episodes(query, app, host, limit)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&hits)?);
    } else if hits.is_empty() {
        println!("No episodic history matches for {query:?}.");
    } else {
        for hit in hits {
            let r = hit.record;
            println!(
                "#{} [{}] host={} app={} (rank {:.2})\n  {}",
                r.id,
                r.timestamp.to_rfc3339(),
                r.host,
                r.app.as_deref().unwrap_or("-"),
                hit.rank,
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
                println!("  pointers: {}", ptrs.join(", "));
            }
        }
    }
    Ok(())
}

/// Default LaunchAgent label for the macOS Copilot HUD (matches `packaging/macos/build-app.sh`).
pub const DEFAULT_COPILOT_LAUNCH_AGENT_LABEL: &str = "com.syz.agent-desktop-copilot";

/// Lifecycle operation for managing the macOS Copilot HUD LaunchAgent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CopilotLifecycleAction {
    Start,
    Stop,
    Restart,
}

impl CopilotLifecycleAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Stop => "stop",
            Self::Restart => "restart",
        }
    }
}

/// Parsed state of a macOS LaunchAgent from `launchctl print gui/<uid>/<label>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct LaunchAgentStatus {
    pub loaded: bool,
    pub running: bool,
    pub state: Option<String>,
    pub pid: Option<u32>,
}

/// Structured result returned by `desktop copilot start|stop|restart`.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CopilotLifecycleReport {
    pub action: CopilotLifecycleAction,
    pub operation: String,
    pub label: String,
    pub domain: String,
    pub service_target: String,
    pub plist_path: PathBuf,
    pub loaded: bool,
    pub running: bool,
    pub state: Option<String>,
    pub pid: Option<u32>,
    pub message: String,
}

fn validate_local_lifecycle_host(
    action: CopilotLifecycleAction,
    explicit_host: Option<&str>,
) -> Result<()> {
    if let Some(host) = explicit_host
        && !host.trim().eq_ignore_ascii_case("local")
    {
        anyhow::bail!(
            "`desktop copilot {}` only manages the local macOS LaunchAgent; omit `--host` or pass `--host local` (got `{host}`)",
            action.as_str()
        );
    }
    Ok(())
}

#[cfg(any(not(target_os = "macos"), test))]
fn non_macos_lifecycle_error(action: CopilotLifecycleAction) -> anyhow::Error {
    anyhow::anyhow!(
        "`desktop copilot {}` manages the macOS Copilot HUD LaunchAgent ({DEFAULT_COPILOT_LAUNCH_AGENT_LABEL}) and is only supported on macOS.\n\
         On Linux, run `desktop copilot ask \"<prompt>\"` directly (or manage `desktopd` with `systemctl --user`).",
        action.as_str()
    )
}

#[cfg(any(target_os = "macos", test))]
const BOOTOUT_WAIT_POLLS: usize = 30;
#[cfg(any(target_os = "macos", test))]
const BOOTOUT_WAIT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);
#[cfg(any(target_os = "macos", test))]
const START_WAIT_POLLS: usize = 30;
#[cfg(any(target_os = "macos", test))]
const START_WAIT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct LaunchctlTarget {
    uid: u32,
    label: String,
    plist_path: PathBuf,
}

#[cfg(any(target_os = "macos", test))]
impl LaunchctlTarget {
    fn domain(&self) -> String {
        format!("gui/{}", self.uid)
    }

    fn service(&self) -> String {
        format!("gui/{}/{}", self.uid, self.label)
    }

    fn print_args(&self) -> Vec<std::ffi::OsString> {
        vec!["print".into(), self.service().into()]
    }

    fn bootstrap_args(&self) -> Vec<std::ffi::OsString> {
        vec![
            "bootstrap".into(),
            self.domain().into(),
            self.plist_path.as_os_str().to_os_string(),
        ]
    }

    fn bootout_args(&self) -> Vec<std::ffi::OsString> {
        vec!["bootout".into(), self.service().into()]
    }

    fn kickstart_args(&self, kill_running: bool) -> Vec<std::ffi::OsString> {
        if kill_running {
            vec!["kickstart".into(), "-k".into(), self.service().into()]
        } else {
            vec!["kickstart".into(), self.service().into()]
        }
    }
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct CommandOutput {
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
}

#[cfg(any(target_os = "macos", test))]
impl CommandOutput {
    fn success(&self) -> bool {
        self.exit_code == Some(0)
    }
}

#[cfg(any(target_os = "macos", test))]
fn resolve_copilot_launch_agent_label(
    copilot_label_env: Option<&str>,
    bundle_id_env: Option<&str>,
) -> Result<String> {
    let label = if let Some(raw) = copilot_label_env.map(str::trim).filter(|s| !s.is_empty()) {
        raw.to_string()
    } else if let Some(bundle) = bundle_id_env.map(str::trim).filter(|s| !s.is_empty()) {
        format!("{bundle}-copilot")
    } else {
        DEFAULT_COPILOT_LAUNCH_AGENT_LABEL.to_string()
    };

    if label.contains('/')
        || label.contains('\\')
        || label.contains("..")
        || label.chars().any(char::is_whitespace)
    {
        anyhow::bail!(
            "invalid Copilot LaunchAgent label {label:?}; must not contain path separators, '..', or whitespace"
        );
    }

    Ok(label)
}

#[cfg(any(target_os = "macos", test))]
fn resolve_launch_agent_plist_path(home_dir: &Path, label: &str) -> PathBuf {
    home_dir
        .join("Library")
        .join("LaunchAgents")
        .join(format!("{label}.plist"))
}

#[cfg(any(target_os = "macos", test))]
fn parse_uid_output(stdout: &str) -> Result<u32> {
    let trimmed = stdout.trim();
    trimmed.parse::<u32>().map_err(|_| {
        anyhow::anyhow!("failed to parse numeric user ID from `id -u` output: {trimmed:?}")
    })
}

#[cfg(any(target_os = "macos", test))]
fn is_launchctl_service_not_found(exit_code: Option<i32>, stderr: &str) -> bool {
    if matches!(exit_code, Some(113) | Some(3)) {
        return true;
    }
    let lower = stderr.to_ascii_lowercase();
    lower.contains("could not find service")
        || lower.contains("no such process")
        || lower.contains("service not found")
}

#[cfg(any(target_os = "macos", test))]
fn is_launchctl_bootout_in_progress(exit_code: Option<i32>, stderr: &str) -> bool {
    exit_code == Some(36)
        || stderr
            .to_ascii_lowercase()
            .contains("operation now in progress")
}

/// Parse top-level `state` and `pid` fields from `launchctl print gui/<uid>/<label>` output.
///
/// `launchctl print` indents top-level service attributes by exactly one leading tab (`\tkey = value`)
/// and opens/closes nested blocks at one leading tab (`\tblock = {` ... `\t}`), while nested entries
/// use two or more tabs. Matching on single-tab structure ignores nested coalition blocks and
/// prevents arbitrary environment variable values (e.g. JSON or multi-line strings containing `{` or
/// `}`) from corrupting block tracking before `pid`.
#[cfg(any(target_os = "macos", test))]
fn parse_launchctl_print_status(stdout: &str) -> LaunchAgentStatus {
    let mut in_service_block = false;
    let mut in_nested_block = false;
    let mut state: Option<String> = None;
    let mut pid: Option<u32> = None;

    for raw_line in stdout.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if !in_service_block {
            if !line.starts_with('\t') && line.trim_end().ends_with(" = {") {
                in_service_block = true;
            }
            continue;
        }
        if line == "}" && !in_nested_block {
            break;
        }

        let is_top_level = line.starts_with('\t') && !line.starts_with("\t\t");
        if !is_top_level {
            continue;
        }

        if in_nested_block {
            if line == "\t}" {
                in_nested_block = false;
            }
            continue;
        }

        if line.trim_end().ends_with(" = {") {
            in_nested_block = true;
            continue;
        }

        let trimmed = line.trim();
        if let Some((key, value)) = trimmed.split_once(" = ") {
            match key.trim() {
                "state" if state.is_none() => {
                    let v = value.trim();
                    if !v.is_empty() {
                        state = Some(v.to_string());
                    }
                }
                "pid" if pid.is_none() => {
                    if let Ok(parsed) = value.trim().parse::<u32>() {
                        pid = Some(parsed);
                    }
                }
                _ => {}
            }
        }
    }

    let running = match state.as_deref() {
        Some(s) => s.eq_ignore_ascii_case("running"),
        None => pid.is_some(),
    };

    LaunchAgentStatus {
        loaded: true,
        running,
        state,
        pid,
    }
}

#[cfg(any(target_os = "macos", test))]
fn missing_plist_error(plist_path: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "Copilot HUD LaunchAgent plist is not installed at {}.\n\
         Install and bootstrap it first by running:\n  ./packaging/macos/build-app.sh --copilot",
        plist_path.display()
    )
}

#[cfg(any(target_os = "macos", test))]
fn format_launchctl_failure(args: &[std::ffi::OsString], out: &CommandOutput) -> anyhow::Error {
    let cmd_display = args
        .iter()
        .map(|a| a.to_string_lossy())
        .collect::<Vec<_>>()
        .join(" ");
    let detail = out.stderr.trim();
    let fallback = out.stdout.trim();
    let msg = if !detail.is_empty() {
        detail
    } else if !fallback.is_empty() {
        fallback
    } else {
        "no output"
    };
    let code = out
        .exit_code
        .map_or_else(|| "signal".to_string(), |c| c.to_string());
    anyhow::anyhow!("`launchctl {cmd_display}` failed (exit {code}): {msg}")
}

#[cfg(any(target_os = "macos", test))]
fn query_launch_agent_status<F>(
    target: &LaunchctlTarget,
    run_launchctl: &mut F,
) -> Result<LaunchAgentStatus>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    let args = target.print_args();
    let out = run_launchctl(&args)?;
    if out.success() {
        Ok(parse_launchctl_print_status(&out.stdout))
    } else if is_launchctl_service_not_found(out.exit_code, &out.stderr) {
        Ok(LaunchAgentStatus::default())
    } else {
        Err(format_launchctl_failure(&args, &out))
    }
}

#[cfg(any(target_os = "macos", test))]
fn build_lifecycle_report(
    action: CopilotLifecycleAction,
    operation: &str,
    target: &LaunchctlTarget,
    status: LaunchAgentStatus,
    message: String,
) -> CopilotLifecycleReport {
    CopilotLifecycleReport {
        action,
        operation: operation.to_string(),
        label: target.label.clone(),
        domain: target.domain(),
        service_target: target.service(),
        plist_path: target.plist_path.clone(),
        loaded: status.loaded,
        running: status.running,
        state: status.state,
        pid: status.pid,
        message,
    }
}

#[cfg(any(target_os = "macos", test))]
fn format_pid_suffix(pid: Option<u32>) -> String {
    pid.map_or_else(String::new, |p| format!(", pid {p}"))
}

#[cfg(any(target_os = "macos", test))]
fn wait_until_running<F>(
    target: &LaunchctlTarget,
    action: CopilotLifecycleAction,
    previous_pid: Option<u32>,
    run_launchctl: &mut F,
    sleep_fn: &mut impl FnMut(std::time::Duration),
) -> Result<LaunchAgentStatus>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    let is_ready = |st: &LaunchAgentStatus| {
        st.loaded
            && st.running
            && match previous_pid {
                Some(old_pid) => st.pid.is_some_and(|p| p != old_pid),
                None => true,
            }
    };

    let mut status = query_launch_agent_status(target, run_launchctl)?;
    for _ in 0..START_WAIT_POLLS {
        if is_ready(&status) {
            return Ok(status);
        }
        sleep_fn(START_WAIT_INTERVAL);
        status = query_launch_agent_status(target, run_launchctl)?;
    }

    if is_ready(&status) {
        return Ok(status);
    }

    let state_desc = status.state.as_deref().unwrap_or(if status.loaded {
        "unknown"
    } else {
        "not loaded"
    });
    if let Some(old_pid) = previous_pid
        && status.running
        && status.pid == Some(old_pid)
    {
        anyhow::bail!(
            "timed out waiting for Copilot HUD LaunchAgent ({}) to respawn with a new PID after `desktop copilot {}` (still running pid {old_pid})",
            target.service(),
            action.as_str()
        );
    }
    anyhow::bail!(
        "Copilot HUD LaunchAgent ({}) did not reach running state after `desktop copilot {}` (state={state_desc}); check ~/.local/state/agent-desktop/copilot.err.log",
        target.service(),
        action.as_str()
    )
}

#[cfg(any(target_os = "macos", test))]
enum BootstrapOutcome {
    Bootstrapped(LaunchAgentStatus),
    AlreadyLoaded(LaunchAgentStatus),
}

#[cfg(any(target_os = "macos", test))]
fn bootstrap_and_start<F>(
    target: &LaunchctlTarget,
    action: CopilotLifecycleAction,
    run_launchctl: &mut F,
    sleep_fn: &mut impl FnMut(std::time::Duration),
) -> Result<BootstrapOutcome>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    let bootstrap_args = target.bootstrap_args();
    let out = run_launchctl(&bootstrap_args)?;
    if !out.success() {
        // Reconcile TOCTOU race where another caller bootstrapped the agent concurrently.
        let current = query_launch_agent_status(target, run_launchctl)?;
        if current.loaded {
            return Ok(BootstrapOutcome::AlreadyLoaded(current));
        }
        return Err(format_launchctl_failure(&bootstrap_args, &out));
    }

    let after = query_launch_agent_status(target, run_launchctl)?;
    if after.loaded && after.running {
        return Ok(BootstrapOutcome::Bootstrapped(after));
    }
    if after.loaded && !after.running {
        let kickstart_args = target.kickstart_args(false);
        let ks = run_launchctl(&kickstart_args)?;
        if !ks.success() {
            return Err(format_launchctl_failure(&kickstart_args, &ks));
        }
    }
    let running = wait_until_running(target, action, None, run_launchctl, sleep_fn)?;
    Ok(BootstrapOutcome::Bootstrapped(running))
}

#[cfg(any(target_os = "macos", test))]
fn execute_copilot_launch_agent_action<F>(
    action: CopilotLifecycleAction,
    target: &LaunchctlTarget,
    plist_exists: bool,
    mut run_launchctl: F,
    mut sleep_fn: impl FnMut(std::time::Duration),
) -> Result<CopilotLifecycleReport>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    match action {
        CopilotLifecycleAction::Start => {
            if !plist_exists {
                return Err(missing_plist_error(&target.plist_path));
            }
            let current = query_launch_agent_status(target, &mut run_launchctl)?;
            if !current.loaded {
                match bootstrap_and_start(target, action, &mut run_launchctl, &mut sleep_fn)? {
                    BootstrapOutcome::Bootstrapped(after) => {
                        let msg = format!(
                            "Started Copilot HUD LaunchAgent ({}{}).",
                            target.label,
                            format_pid_suffix(after.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "bootstrapped",
                            target,
                            after,
                            msg,
                        ))
                    }
                    BootstrapOutcome::AlreadyLoaded(loaded) if loaded.running => {
                        let msg = format!(
                            "Copilot HUD LaunchAgent is already running ({}{}).",
                            target.label,
                            format_pid_suffix(loaded.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "already_running",
                            target,
                            loaded,
                            msg,
                        ))
                    }
                    BootstrapOutcome::AlreadyLoaded(_) => {
                        let kickstart_args = target.kickstart_args(false);
                        let out = run_launchctl(&kickstart_args)?;
                        if !out.success() {
                            return Err(format_launchctl_failure(&kickstart_args, &out));
                        }
                        let after = wait_until_running(
                            target,
                            action,
                            None,
                            &mut run_launchctl,
                            &mut sleep_fn,
                        )?;
                        let msg = format!(
                            "Started Copilot HUD LaunchAgent ({}{}).",
                            target.label,
                            format_pid_suffix(after.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "kickstarted",
                            target,
                            after,
                            msg,
                        ))
                    }
                }
            } else if current.running {
                let msg = format!(
                    "Copilot HUD LaunchAgent is already running ({}{}).",
                    target.label,
                    format_pid_suffix(current.pid)
                );
                Ok(build_lifecycle_report(
                    action,
                    "already_running",
                    target,
                    current,
                    msg,
                ))
            } else {
                let kickstart_args = target.kickstart_args(false);
                let out = run_launchctl(&kickstart_args)?;
                if !out.success() {
                    if is_launchctl_service_not_found(out.exit_code, &out.stderr) {
                        // Agent was unloaded concurrently between `print` and `kickstart`.
                        match bootstrap_and_start(
                            target,
                            action,
                            &mut run_launchctl,
                            &mut sleep_fn,
                        )? {
                            BootstrapOutcome::Bootstrapped(after)
                            | BootstrapOutcome::AlreadyLoaded(after) => {
                                let msg = format!(
                                    "Started Copilot HUD LaunchAgent ({}{}).",
                                    target.label,
                                    format_pid_suffix(after.pid)
                                );
                                return Ok(build_lifecycle_report(
                                    action,
                                    "bootstrapped",
                                    target,
                                    after,
                                    msg,
                                ));
                            }
                        }
                    }
                    return Err(format_launchctl_failure(&kickstart_args, &out));
                }
                let after =
                    wait_until_running(target, action, None, &mut run_launchctl, &mut sleep_fn)?;
                let msg = format!(
                    "Started Copilot HUD LaunchAgent ({}{}).",
                    target.label,
                    format_pid_suffix(after.pid)
                );
                Ok(build_lifecycle_report(
                    action,
                    "kickstarted",
                    target,
                    after,
                    msg,
                ))
            }
        }
        CopilotLifecycleAction::Stop => {
            let current = query_launch_agent_status(target, &mut run_launchctl)?;
            if !current.loaded {
                if !plist_exists {
                    return Err(missing_plist_error(&target.plist_path));
                }
                let msg = format!(
                    "Copilot HUD LaunchAgent is already stopped ({}).",
                    target.label
                );
                return Ok(build_lifecycle_report(
                    action,
                    "already_stopped",
                    target,
                    current,
                    msg,
                ));
            }

            let bootout_args = target.bootout_args();
            let out = run_launchctl(&bootout_args)?;
            if !out.success()
                && !is_launchctl_service_not_found(out.exit_code, &out.stderr)
                && !is_launchctl_bootout_in_progress(out.exit_code, &out.stderr)
            {
                return Err(format_launchctl_failure(&bootout_args, &out));
            }

            let mut after = query_launch_agent_status(target, &mut run_launchctl)?;
            for _ in 0..BOOTOUT_WAIT_POLLS {
                if !after.loaded {
                    break;
                }
                sleep_fn(BOOTOUT_WAIT_INTERVAL);
                after = query_launch_agent_status(target, &mut run_launchctl)?;
            }
            if after.loaded {
                anyhow::bail!(
                    "timed out waiting for Copilot HUD LaunchAgent ({}) to unload after `launchctl bootout`",
                    target.service()
                );
            }

            let msg = if plist_exists {
                format!(
                    "Stopped Copilot HUD LaunchAgent ({}); plist preserved at {}.",
                    target.label,
                    target.plist_path.display()
                )
            } else {
                format!("Stopped Copilot HUD LaunchAgent ({}).", target.label)
            };
            Ok(build_lifecycle_report(
                action,
                "booted_out",
                target,
                after,
                msg,
            ))
        }
        CopilotLifecycleAction::Restart => {
            if !plist_exists {
                return Err(missing_plist_error(&target.plist_path));
            }
            let current = query_launch_agent_status(target, &mut run_launchctl)?;
            if current.loaded {
                let kickstart_args = target.kickstart_args(true);
                let out = run_launchctl(&kickstart_args)?;
                if !out.success() {
                    if is_launchctl_service_not_found(out.exit_code, &out.stderr) {
                        // Agent was unloaded concurrently between `print` and `kickstart -k`.
                        match bootstrap_and_start(
                            target,
                            action,
                            &mut run_launchctl,
                            &mut sleep_fn,
                        )? {
                            BootstrapOutcome::Bootstrapped(after)
                            | BootstrapOutcome::AlreadyLoaded(after) => {
                                let msg = format!(
                                    "Started Copilot HUD LaunchAgent ({}{}; was not loaded).",
                                    target.label,
                                    format_pid_suffix(after.pid)
                                );
                                return Ok(build_lifecycle_report(
                                    action,
                                    "bootstrapped",
                                    target,
                                    after,
                                    msg,
                                ));
                            }
                        }
                    }
                    return Err(format_launchctl_failure(&kickstart_args, &out));
                }
                let after = wait_until_running(
                    target,
                    action,
                    current.pid,
                    &mut run_launchctl,
                    &mut sleep_fn,
                )?;
                let msg = format!(
                    "Restarted Copilot HUD LaunchAgent ({}{}).",
                    target.label,
                    format_pid_suffix(after.pid)
                );
                Ok(build_lifecycle_report(
                    action,
                    "restarted",
                    target,
                    after,
                    msg,
                ))
            } else {
                match bootstrap_and_start(target, action, &mut run_launchctl, &mut sleep_fn)? {
                    BootstrapOutcome::Bootstrapped(after) => {
                        let msg = format!(
                            "Started Copilot HUD LaunchAgent ({}{}; was not loaded).",
                            target.label,
                            format_pid_suffix(after.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "bootstrapped",
                            target,
                            after,
                            msg,
                        ))
                    }
                    BootstrapOutcome::AlreadyLoaded(loaded) => {
                        let kickstart_args = target.kickstart_args(true);
                        let out = run_launchctl(&kickstart_args)?;
                        if !out.success() {
                            return Err(format_launchctl_failure(&kickstart_args, &out));
                        }
                        let after = wait_until_running(
                            target,
                            action,
                            loaded.pid,
                            &mut run_launchctl,
                            &mut sleep_fn,
                        )?;
                        let msg = format!(
                            "Restarted Copilot HUD LaunchAgent ({}{}).",
                            target.label,
                            format_pid_suffix(after.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "restarted",
                            target,
                            after,
                            msg,
                        ))
                    }
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn current_numeric_uid() -> Result<u32> {
    let out = std::process::Command::new("id")
        .arg("-u")
        .output()
        .map_err(|err| anyhow::anyhow!("failed to run `id -u`: {err}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        anyhow::bail!("`id -u` failed: {}", stderr.trim());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_uid_output(&stdout)
}

#[cfg(target_os = "macos")]
fn run_system_launchctl(args: &[std::ffi::OsString]) -> Result<CommandOutput> {
    let out = std::process::Command::new("launchctl")
        .args(args)
        .output()
        .map_err(|err| anyhow::anyhow!("failed to execute `launchctl`: {err}"))?;
    Ok(CommandOutput {
        exit_code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

/// Start, stop, or restart the macOS Copilot HUD LaunchAgent (`com.syz.agent-desktop-copilot`).
#[cfg(target_os = "macos")]
pub fn run_copilot_lifecycle(
    action: CopilotLifecycleAction,
    explicit_host: Option<&str>,
    json_out: bool,
) -> Result<()> {
    validate_local_lifecycle_host(action, explicit_host)?;

    let copilot_label_env = std::env::var("AGENT_DESKTOP_COPILOT_LABEL").ok();
    let bundle_id_env = std::env::var("AGENT_DESKTOP_BUNDLE_ID").ok();
    let label =
        resolve_copilot_launch_agent_label(copilot_label_env.as_deref(), bundle_id_env.as_deref())?;
    let home_dir = dirs::home_dir().ok_or_else(|| {
        anyhow::anyhow!("cannot resolve home directory ($HOME) for LaunchAgent plist path")
    })?;
    let plist_path = resolve_launch_agent_plist_path(&home_dir, &label);
    let uid = current_numeric_uid()?;
    let target = LaunchctlTarget {
        uid,
        label,
        plist_path,
    };
    let plist_exists = target.plist_path.is_file();

    let report = execute_copilot_launch_agent_action(
        action,
        &target,
        plist_exists,
        run_system_launchctl,
        std::thread::sleep,
    )?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("{}", report.message);
    }
    Ok(())
}

/// Non-macOS fallback for `desktop copilot start|stop|restart`.
#[cfg(not(target_os = "macos"))]
pub fn run_copilot_lifecycle(
    action: CopilotLifecycleAction,
    explicit_host: Option<&str>,
    _json_out: bool,
) -> Result<()> {
    validate_local_lifecycle_host(action, explicit_host)?;
    Err(non_macos_lifecycle_error(action))
}

/// Parse a user-facing hotkey string (e.g. `"option+space"`, `"alt+space"`,
/// `"cmd+shift+space"`) into macOS [`desktop_macos::hud::HudHotkey`].
#[cfg(target_os = "macos")]
pub fn parse_hud_hotkey(combo: &str) -> Result<desktop_macos::hud::HudHotkey> {
    let parsed = desktop_proto::parse_key_combo(combo, true)
        .map_err(|err| anyhow::anyhow!("invalid --hotkey {combo:?}: {err}"))?;
    Ok(desktop_macos::hud::HudHotkey {
        key_code: parsed.key.macos_keycode(),
        command: parsed.modifiers.cmd,
        option: parsed.modifiers.alt,
        control: parsed.modifiers.ctrl,
        shift: parsed.modifiers.shift,
    })
}

/// Launch the native macOS Menu-Bar + Floating Copilot HUD on the main thread,
/// bridged to a background multi-thread Tokio runtime hosting a warm persistent
/// [`AgyStreamSession`] and the zero-token [`desktop_copilot::ThreadWatcher`].
///
/// On Linux and other non-macOS platforms, prints a clear message explaining
/// that the native HUD is macOS-only and suggests `desktop copilot ask`.
#[cfg(target_os = "macos")]
pub fn run_hud(
    socket: PathBuf,
    fleet: PathBuf,
    cfg: CopilotConfig,
    host: String,
    hotkey_override: Option<String>,
    cwd_override: Option<PathBuf>,
    has_explicit_model: bool,
) -> Result<()> {
    use desktop_macos::hud::{
        HudCommand as MacHudCommand, HudConfig, HudHandle, HudHotkey, run_hud_main_loop,
    };

    let hotkey = match hotkey_override {
        Some(combo) => parse_hud_hotkey(&combo)?,
        None => HudHotkey::default(),
    };

    let ready_hint = format!("{host} ready");
    let hud_config = HudConfig {
        hotkey,
        ready_hint,
        ..HudConfig::default()
    };

    let hud_handle = HudHandle::new();
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<MacHudCommand>();
    let (wid_tx, wid_rx) = tokio::sync::mpsc::unbounded_channel::<Option<u32>>();
    desktop_macos::hud::set_hud_window_id_hook(move |wid| {
        let _ = wid_tx.send(wid);
    });

    let worker_hud = hud_handle.clone();
    std::thread::Builder::new()
        .name("desktop-copilot-hud-rt".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    tracing::error!(error = %err, "failed to start Tokio runtime for copilot HUD");
                    worker_hud.shutdown();
                    return;
                }
            };
            rt.block_on(run_hud_coordinator(
                socket,
                fleet,
                cfg,
                host,
                cwd_override,
                has_explicit_model,
                worker_hud,
                cmd_rx,
                wid_rx,
            ));
        })?;

    run_hud_main_loop(hud_config, cmd_tx);
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
async fn run_hud_coordinator(
    socket: PathBuf,
    fleet: PathBuf,
    cfg: CopilotConfig,
    host: String,
    cwd_override: Option<PathBuf>,
    has_explicit_model: bool,
    hud: desktop_macos::hud::HudHandle,
    cmd_rx: std::sync::mpsc::Receiver<desktop_macos::hud::HudCommand>,
    mut wid_rx: tokio::sync::mpsc::UnboundedReceiver<Option<u32>>,
) {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    use desktop_copilot::{
        CopilotError, LocalT3Runner, ThreadWatcher, WatcherConfig, count_active_tracked_threads,
    };
    use desktop_macos::hud::{HudCommand as MacHudCommand, HudLiveUpdate};

    let client = Arc::new(DesktopClient::new_with_fleet(
        socket.clone(),
        fleet.clone(),
        "copilot-hud",
    ));
    // Dedicated out-of-band control client so Stop / overlay clear never block behind
    // an in-flight local UDS RPC holding `client`'s connection mutex.
    let control_client = Arc::new(DesktopClient::new_with_fleet(
        socket.clone(),
        fleet.clone(),
        "copilot-hud-ctrl",
    ));
    // Dedicated persistent local UDS client strictly for HUD window capture-exclusion sync so
    // exclusion refreshes never contend with emergency `Stop` RPCs on `control_client`, and
    // transient startup/restart failures retry with bounded backoff while the HUD is visible.
    let exclusion_client = DesktopClient::new_with_fleet(socket, fleet, "copilot-hud-excl");
    let excl_task = tokio::spawn(async move {
        let mut desired: Option<u32> = None;
        let mut pending_sync = false;
        let mut retry_delay = std::time::Duration::from_millis(250);
        loop {
            if !pending_sync {
                let Some(mut latest) = wid_rx.recv().await else {
                    break;
                };
                while let Ok(next) = wid_rx.try_recv() {
                    latest = next;
                }
                desired = latest;
                pending_sync = true;
                retry_delay = std::time::Duration::from_millis(250);
            }

            let window_ids: Vec<u32> = desired.into_iter().collect();
            let res = tokio::time::timeout(
                std::time::Duration::from_secs(3),
                exclusion_client.call(
                    Some("local"),
                    RpcMethod::SetExcludedWindows(desktop_proto::ExcludeWindowsParams {
                        window_ids,
                    }),
                ),
            )
            .await;
            match res {
                Ok(Ok(_)) => {
                    pending_sync = false;
                    retry_delay = std::time::Duration::from_millis(250);
                }
                Ok(Err(err)) => {
                    tracing::debug!(
                        error = %err,
                        "best-effort HUD capture exclusion update failed"
                    );
                    if desired.is_none() {
                        pending_sync = false;
                    } else {
                        tokio::select! {
                            maybe_next = wid_rx.recv() => {
                                let Some(mut latest) = maybe_next else {
                                    break;
                                };
                                while let Ok(next) = wid_rx.try_recv() {
                                    latest = next;
                                }
                                desired = latest;
                                retry_delay = std::time::Duration::from_millis(250);
                            }
                            () = tokio::time::sleep(retry_delay) => {
                                retry_delay = (retry_delay * 2).min(std::time::Duration::from_secs(2));
                            }
                        }
                    }
                }
                Err(_) => {
                    tracing::debug!("best-effort HUD capture exclusion update timed out");
                    if desired.is_none() {
                        pending_sync = false;
                    } else {
                        tokio::select! {
                            maybe_next = wid_rx.recv() => {
                                let Some(mut latest) = maybe_next else {
                                    break;
                                };
                                while let Ok(next) = wid_rx.try_recv() {
                                    latest = next;
                                }
                                desired = latest;
                                retry_delay = std::time::Duration::from_millis(250);
                            }
                            () = tokio::time::sleep(retry_delay) => {
                                retry_delay = (retry_delay * 2).min(std::time::Duration::from_secs(2));
                            }
                        }
                    }
                }
            }
        }
        if desired.is_some() {
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(300),
                exclusion_client.call(
                    Some("local"),
                    RpcMethod::SetExcludedWindows(desktop_proto::ExcludeWindowsParams::default()),
                ),
            )
            .await;
        }
    });

    let clock = Arc::new(SystemClock);
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    if let Err(err) = memory.ensure_layout() {
        tracing::warn!(error = %err, "failed materializing copilot memory layout at HUD startup");
    }
    let persisted_model = if !has_explicit_model {
        memory
            .load_desk_state()
            .ok()
            .and_then(|ds| ds.preferred_model)
    } else {
        None
    };
    let t3 = Arc::new(LocalT3Runner::from_config(&cfg));

    let watcher_stop = Arc::new(AtomicBool::new(false));
    let watcher = ThreadWatcher::new(
        memory.clone(),
        t3,
        clock.clone(),
        WatcherConfig {
            show_guide_callout: false,
            overlay_host: Some(host.clone()),
            ..WatcherConfig::default()
        },
    )
    .with_desktop_transport(client.clone());
    let watcher_notifier = watcher.notifier();
    let (watcher_handle, mut watcher_events) = watcher.spawn(watcher_stop.clone());

    let prompt_gate = Arc::new(PermissionPromptGate::default());
    let interrupt_epoch = Arc::new(AtomicU64::new(0));
    let active_turn_stop_shared: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));

    let session = Arc::new(
        AgyStreamSession::new(cfg, clock, memory.clone()).with_permission_handler(
            make_hud_permission_handler(
                hud.clone(),
                Arc::clone(&prompt_gate),
                Arc::clone(&interrupt_epoch),
            ),
        ),
    );
    if let Some(saved_model) = persisted_model
        && let Err(err) = session.set_model(&saved_model)
    {
        tracing::warn!(
            model = %saved_model,
            error = %err,
            "ignoring invalid persisted preferred_model in desk_state.json"
        );
    }
    let last_ctx_tokens = Arc::new(AtomicU64::new(0));
    let last_cached_tokens = Arc::new(AtomicU64::new(0));

    // Publish initial idle status with active model and 0 context/cached tokens.
    let initial_tracked = memory
        .load_desk_state()
        .map(|s| count_active_tracked_threads(&s.active_threads))
        .unwrap_or(0);
    let initial_model = session.model();
    hud.push_live_update(HudLiveUpdate {
        working: false,
        phase_label: Some("Idle".into()),
        model_slug: Some(initial_model.clone()),
        model_label: Some(hud_chip_model_label(&initial_model)),
        context_tokens: Some(0),
        cached_tokens: Some(0),
        tracked_threads: Some(initial_tracked),
        activity_lines: Some(Vec::new()),
        reply_text: None,
        append_reply_delta: None,
    });

    // Zero-token background pre-warm: complete ACP `initialize` + `session/new`
    // while the HUD sits idle so remote HTTP MCP servers (e.g. `t3-code`) finish
    // connecting before Turn 1.
    let mut prewarm_stop = Arc::new(AtomicBool::new(false));
    let mut prewarm_task: Option<tokio::task::JoinHandle<()>> = Some(spawn_background_prewarm(
        &session,
        cwd_override.clone(),
        &prewarm_stop,
    ));

    // Bridge blocking std::sync::mpsc receiver onto an async Tokio channel (zero polling).
    // Immediately advance `interrupt_epoch` and trip the active turn's stop flag on
    // interrupting commands so a concurrent permission prompt cleared by AppKit on the
    // main thread resolves as `Cancel` rather than `Deny`.
    let (async_cmd_tx, mut async_cmd_rx) = tokio::sync::mpsc::unbounded_channel();
    let cmd_session = Arc::clone(&session);
    let cmd_interrupt_epoch = Arc::clone(&interrupt_epoch);
    let cmd_active_stop = Arc::clone(&active_turn_stop_shared);
    let _ = std::thread::Builder::new()
        .name("desktop-copilot-hud-cmd".into())
        .spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                let interrupts_turn = match &cmd {
                    MacHudCommand::Submit(_)
                    | MacHudCommand::ResetContext
                    | MacHudCommand::StopActiveTurn
                    | MacHudCommand::Quit => true,
                    MacHudCommand::SelectModel(slug) => {
                        !slug.trim().eq_ignore_ascii_case(&cmd_session.model())
                    }
                };
                if interrupts_turn {
                    cmd_interrupt_epoch.fetch_add(1, Ordering::AcqRel);
                    if let Ok(guard) = cmd_active_stop.lock()
                        && let Some(stop_flag) = guard.as_ref()
                    {
                        stop_flag.store(true, Ordering::Release);
                    }
                }
                let is_quit = matches!(cmd, MacHudCommand::Quit);
                if async_cmd_tx.send(cmd).is_err() || is_quit {
                    break;
                }
            }
        });

    let mut active_turn_stop: Option<Arc<AtomicBool>> = None;
    let mut active_turn_task: Option<tokio::task::JoinHandle<()>> = None;
    let mut watcher_open = true;

    let spawn_oob_stop = |ctrl: &Arc<DesktopClient>, target_host: &str| {
        let ctrl = Arc::clone(ctrl);
        let h = target_host.to_string();
        tokio::spawn(async move {
            let _ = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                ctrl.call(Some(h.as_str()), RpcMethod::Stop),
            )
            .await;
        });
    };

    loop {
        tokio::select! {
            maybe_cmd = async_cmd_rx.recv() => {
                let Some(cmd) = maybe_cmd else {
                    break;
                };
                match cmd {
                    MacHudCommand::Submit(prompt) => {
                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(prev_stop) = active_turn_stop.take()
                            && was_running
                        {
                            prev_stop.store(true, Ordering::Release);
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(prev_task) = active_turn_task.take() {
                            let _ = prev_task.await;
                        }

                        prompt_gate.clear_any(|| hud.clear_permission_prompt());
                        hud.set_turn_step_count(0);

                        let turn_stop = Arc::new(AtomicBool::new(false));
                        active_turn_stop = Some(turn_stop.clone());
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = Some(turn_stop.clone());
                        }

                        let active_model = session.model();
                        let tracked_now = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        let ctx_now = last_ctx_tokens.load(Ordering::Relaxed);
                        let cached_now = last_cached_tokens.load(Ordering::Relaxed);

                        let tracker = Arc::new(Mutex::new(HudActivityTracker::new_starting()));
                        let initial_lines = tracker
                            .lock()
                            .map(|t| t.lines())
                            .unwrap_or_default();

                        hud.push_live_update(HudLiveUpdate {
                            working: true,
                            phase_label: Some("Starting…".into()),
                            model_slug: Some(active_model.clone()),
                            model_label: Some(hud_chip_model_label(&active_model)),
                            context_tokens: Some(ctx_now),
                            cached_tokens: Some(cached_now),
                            tracked_threads: Some(tracked_now),
                            activity_lines: Some(initial_lines),
                            reply_text: Some(String::new()),
                            append_reply_delta: None,
                        });

                        let is_local_host = host.eq_ignore_ascii_case("local");
                        let previous_app_hint = if is_local_host {
                            hud.previous_app().map(|p| PreviousAppHint {
                                name: p.name,
                                bundle_id: p.bundle_id,
                                pid: p.pid,
                            })
                        } else {
                            None
                        };
                        let own_pid = is_local_host.then_some(std::process::id());
                        let own_window_id = if is_local_host {
                            desktop_macos::hud::hud_panel_window_id()
                        } else {
                            None
                        };

                        let session_ref = Arc::clone(&session);
                        let memory_ref = Arc::clone(&memory);
                        let client_ref = Arc::clone(&client);
                        let hud_ref = hud.clone();
                        let host_ref = host.clone();
                        let cwd_ref = cwd_override.clone();
                        let ctx_ref = Arc::clone(&last_ctx_tokens);
                        let cached_ref = Arc::clone(&last_cached_tokens);
                        let notifier_ref = watcher_notifier.clone();
                        let gate_ref = Arc::clone(&prompt_gate);

                        active_turn_task = Some(tokio::spawn(async move {
                            let needs_identity = session_ref.needs_turn1_preamble();
                            let (focused, runtime_identity) = tokio::join!(
                                fetch_focused_context_hud(
                                    &client_ref,
                                    &host_ref,
                                    previous_app_hint.as_ref(),
                                    own_pid,
                                    own_window_id,
                                ),
                                async {
                                    if needs_identity {
                                        Some(
                                            fetch_runtime_identity(
                                                &client_ref,
                                                &host_ref,
                                                cwd_ref.as_deref(),
                                            )
                                            .await,
                                        )
                                    } else {
                                        None
                                    }
                                }
                            );

                            let cb_hud = hud_ref.clone();
                            let cb_tracker = Arc::clone(&tracker);
                            let cb_ctx = Arc::clone(&ctx_ref);
                            let cb_cached = Arc::clone(&cached_ref);
                            let cb_step_count = Arc::new(AtomicUsize::new(0));
                            let streamed_any = Arc::new(AtomicBool::new(false));
                            let cb_streamed = Arc::clone(&streamed_any);

                            let opts = StreamTurnOptions {
                                host: Some(host_ref),
                                focused_app: focused.app,
                                focused_bundle_id: focused.bundle_id,
                                focused_window: focused.window_title,
                                focused_window_id: focused.window_id,
                                runtime_identity,
                                cwd: cwd_ref,
                                timeout_ms: None,
                                on_event: Some(Arc::new(move |ev| match ev {
                                    StreamTurnEvent::Phase(phase) => {
                                        let lines = cb_tracker
                                            .lock()
                                            .map(|mut t| {
                                                t.on_phase(&phase);
                                                t.lines()
                                            })
                                            .unwrap_or_default();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            phase_label: Some(phase),
                                            activity_lines: Some(lines),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::Init {
                                        model, tool_count, ..
                                    } => {
                                        let lines = cb_tracker
                                            .lock()
                                            .map(|mut t| {
                                                t.on_init(&model, tool_count);
                                                t.lines()
                                            })
                                            .unwrap_or_default();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            model_slug: Some(model.clone()),
                                            model_label: Some(hud_chip_model_label(&model)),
                                            activity_lines: Some(lines),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::ToolStart {
                                        step_index,
                                        name,
                                        detail,
                                    } => {
                                        let step_count =
                                            cb_step_count.fetch_add(1, Ordering::Relaxed) + 1;
                                        cb_hud.set_turn_step_count(step_count);
                                        let lines = cb_tracker
                                            .lock()
                                            .map(|mut t| {
                                                t.on_tool_start(
                                                    step_index,
                                                    &name,
                                                    detail.as_deref(),
                                                );
                                                t.lines()
                                            })
                                            .unwrap_or_default();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            phase_label: Some(format!("Running {name}…")),
                                            activity_lines: Some(lines),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::ToolDone {
                                        step_index,
                                        name,
                                        detail,
                                        duration_secs,
                                        failed,
                                    } => {
                                        let lines = cb_tracker
                                            .lock()
                                            .map(|mut t| {
                                                t.on_tool_done(
                                                    step_index,
                                                    &name,
                                                    detail.as_deref(),
                                                    duration_secs,
                                                    failed,
                                                );
                                                t.lines()
                                            })
                                            .unwrap_or_default();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            activity_lines: Some(lines),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::TextDelta(delta) => {
                                        cb_streamed.store(true, Ordering::Relaxed);
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            phase_label: Some("Responding…".into()),
                                            append_reply_delta: Some(delta),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::Usage(u) => {
                                        cb_ctx.store(u.context_tokens, Ordering::Relaxed);
                                        cb_cached.store(u.cache_read_tokens, Ordering::Relaxed);
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            context_tokens: Some(u.context_tokens),
                                            cached_tokens: Some(u.cache_read_tokens),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::TurnDone { .. }
                                    | StreamTurnEvent::Error(_) => {}
                                })),
                            };

                            let res = session_ref.send_turn(&prompt, opts, &turn_stop).await;
                            // Defensively clear any active inline approval strip once the turn ends.
                            gate_ref.clear_any(|| hud_ref.clear_permission_prompt());
                            // Wake ThreadWatcher in case the turn added or updated tracked T3 threads.
                            notifier_ref.notify_threads_changed();
                            let tracked = memory_ref
                                .load_desk_state()
                                .map(|s| count_active_tracked_threads(&s.active_threads))
                                .unwrap_or(0);

                            match res {
                                Ok(outcome) => {
                                    ctx_ref.store(outcome.usage.context_tokens, Ordering::Relaxed);
                                    cached_ref
                                        .store(outcome.usage.cache_read_tokens, Ordering::Relaxed);
                                    let lines = tracker
                                        .lock()
                                        .map(|mut t| t.finish_lines())
                                        .unwrap_or_default();
                                    hud_ref.push_live_update(HudLiveUpdate {
                                        working: false,
                                        phase_label: Some("Idle".into()),
                                        model_slug: Some(outcome.model.clone()),
                                        model_label: Some(hud_chip_model_label(&outcome.model)),
                                        context_tokens: Some(outcome.usage.context_tokens),
                                        cached_tokens: Some(outcome.usage.cache_read_tokens),
                                        tracked_threads: Some(tracked),
                                        activity_lines: Some(lines),
                                        reply_text: Some(outcome.reply),
                                        append_reply_delta: None,
                                    });
                                }
                                Err(CopilotError::Cancelled(_)) => {
                                    let usage = session_ref.usage();
                                    ctx_ref.store(usage.context_tokens, Ordering::Relaxed);
                                    cached_ref.store(usage.cache_read_tokens, Ordering::Relaxed);
                                    let lines = tracker
                                        .lock()
                                        .map(|mut t| {
                                            t.on_cancelled();
                                            t.lines()
                                        })
                                        .unwrap_or_else(|_| vec!["✗ Stopped by user".into()]);
                                    let reply_text = if streamed_any.load(Ordering::Relaxed) {
                                        None
                                    } else {
                                        Some("Stopped.".into())
                                    };
                                    hud_ref.push_live_update(HudLiveUpdate {
                                        working: false,
                                        phase_label: Some("Stopped".into()),
                                        context_tokens: Some(usage.context_tokens),
                                        cached_tokens: Some(usage.cache_read_tokens),
                                        tracked_threads: Some(tracked),
                                        activity_lines: Some(lines),
                                        reply_text,
                                        ..HudLiveUpdate::default()
                                    });
                                }
                                Err(err) => {
                                    let usage = session_ref.usage();
                                    ctx_ref.store(usage.context_tokens, Ordering::Relaxed);
                                    cached_ref.store(usage.cache_read_tokens, Ordering::Relaxed);
                                    let lines = tracker
                                        .lock()
                                        .map(|mut t| t.finish_error_lines())
                                        .unwrap_or_default();
                                    hud_ref.push_live_update(HudLiveUpdate {
                                        working: false,
                                        phase_label: Some("Error".into()),
                                        context_tokens: Some(usage.context_tokens),
                                        cached_tokens: Some(usage.cache_read_tokens),
                                        tracked_threads: Some(tracked),
                                        activity_lines: Some(lines),
                                        reply_text: Some(format!("Error: {err}")),
                                        ..HudLiveUpdate::default()
                                    });
                                }
                            }
                        }));
                    }
                    MacHudCommand::SelectModel(slug) => {
                        let requested = slug.trim();
                        if requested.eq_ignore_ascii_case(&session.model()) {
                            continue;
                        }

                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(prev_stop) = active_turn_stop.take()
                            && was_running
                        {
                            prev_stop.store(true, Ordering::Release);
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(prev_task) = active_turn_task.take() {
                            let _ = prev_task.await;
                        }
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = None;
                        }
                        prompt_gate.clear_any(|| hud.clear_permission_prompt());

                        let tracked = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        match session.set_model(requested) {
                            Ok(()) => {
                                if let Err(err) = memory.set_preferred_model(Some(requested)) {
                                    tracing::warn!(error = %err, "failed persisting preferred_model in desk_state");
                                }
                                let (ctx_tokens, cached_tokens) = sync_session_usage_counters(
                                    &session,
                                    &last_ctx_tokens,
                                    &last_cached_tokens,
                                );
                                let pretty = display_model_name(requested);
                                hud.push_live_update(HudLiveUpdate {
                                    working: false,
                                    phase_label: Some("Idle".into()),
                                    model_slug: Some(requested.to_string()),
                                    model_label: Some(hud_chip_model_label(requested)),
                                    context_tokens: Some(ctx_tokens),
                                    cached_tokens: Some(cached_tokens),
                                    tracked_threads: Some(tracked),
                                    activity_lines: Some(Vec::new()),
                                    reply_text: Some(format!("Switched model to {pretty}")),
                                    append_reply_delta: None,
                                });
                            }
                            Err(err) => {
                                let current = session.model();
                                let (ctx_tokens, cached_tokens) = sync_session_usage_counters(
                                    &session,
                                    &last_ctx_tokens,
                                    &last_cached_tokens,
                                );
                                hud.push_live_update(HudLiveUpdate {
                                    working: false,
                                    phase_label: Some("Error".into()),
                                    model_slug: Some(current.clone()),
                                    model_label: Some(hud_chip_model_label(&current)),
                                    context_tokens: Some(ctx_tokens),
                                    cached_tokens: Some(cached_tokens),
                                    tracked_threads: Some(tracked),
                                    reply_text: Some(format!("Model switch failed: {err}")),
                                    ..HudLiveUpdate::default()
                                });
                            }
                        }
                    }
                    MacHudCommand::StopActiveTurn => {
                        if prewarm_task.as_ref().is_some_and(|t| !t.is_finished()) {
                            prewarm_stop.store(true, Ordering::Release);
                        }
                        if let Some(stop) = &active_turn_stop {
                            stop.store(true, Ordering::Release);
                        }
                        prompt_gate.clear_any(|| hud.clear_permission_prompt());
                        spawn_oob_stop(&control_client, &host);
                    }
                    MacHudCommand::ResetContext => {
                        stop_and_await_prewarm(&prewarm_stop, &mut prewarm_task).await;
                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(stop) = active_turn_stop.take()
                            && was_running
                        {
                            stop.store(true, Ordering::Release);
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(task) = active_turn_task.take() {
                            let _ = task.await;
                        }
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = None;
                        }
                        prompt_gate.clear_any(|| hud.clear_permission_prompt());
                        hud.set_turn_step_count(0);
                        let _ = session.reset();
                        let _ = tokio::time::timeout(
                            std::time::Duration::from_secs(2),
                            control_client.call(
                                Some(host.as_str()),
                                RpcMethod::Overlay(desktop_proto::OverlayParams {
                                    items: Vec::new(),
                                    clear: true,
                                }),
                            ),
                        )
                        .await;
                        last_ctx_tokens.store(0, Ordering::Relaxed);
                        last_cached_tokens.store(0, Ordering::Relaxed);
                        let tracked = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        let active_model = session.model();
                        hud.push_live_update(HudLiveUpdate {
                            working: false,
                            phase_label: Some("Idle".into()),
                            model_slug: Some(active_model.clone()),
                            model_label: Some(hud_chip_model_label(&active_model)),
                            context_tokens: Some(0),
                            cached_tokens: Some(0),
                            tracked_threads: Some(tracked),
                            activity_lines: Some(Vec::new()),
                            reply_text: Some(String::new()),
                            append_reply_delta: None,
                        });
                        // Pre-warm a fresh 0-token ACP session for the next Turn 1.
                        prewarm_stop = Arc::new(AtomicBool::new(false));
                        prewarm_task = Some(spawn_background_prewarm(
                            &session,
                            cwd_override.clone(),
                            &prewarm_stop,
                        ));
                    }
                    MacHudCommand::Quit => {
                        prewarm_stop.store(true, Ordering::Release);
                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(stop) = active_turn_stop.take()
                            && was_running
                        {
                            stop.store(true, Ordering::Release);
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                            spawn_oob_stop(&control_client, &host);
                        } else {
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                        }
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = None;
                        }
                        break;
                    }
                }
            }
            maybe_ev = watcher_events.recv(), if watcher_open => {
                let Some(ev) = maybe_ev else {
                    watcher_open = false;
                    continue;
                };
                // Zero LLM tokens: preserve real session tokens, update tracked thread badge,
                // and display a non-blocking HUD toast.
                let tracked = memory
                    .load_desk_state()
                    .map(|s| count_active_tracked_threads(&s.active_threads))
                    .unwrap_or(0);
                let is_working = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                hud.push_live_update(HudLiveUpdate {
                    working: is_working,
                    context_tokens: Some(last_ctx_tokens.load(Ordering::Relaxed)),
                    cached_tokens: Some(last_cached_tokens.load(Ordering::Relaxed)),
                    tracked_threads: Some(tracked),
                    ..HudLiveUpdate::default()
                });
                hud.show_toast(&ev.title, &ev.notification);
            }
        }
    }

    prompt_gate.clear_any(|| hud.clear_permission_prompt());
    desktop_macos::hud::clear_hud_window_id_hook();
    // Dropping `wid_tx` lets `excl_task` send a best-effort clear and drop its UDS socket
    // cleanly; cap the wait so a stalled local daemon never delays HUD Quit.
    let mut excl_task = excl_task;
    if tokio::time::timeout(std::time::Duration::from_millis(500), &mut excl_task)
        .await
        .is_err()
    {
        excl_task.abort();
    }
    watcher_stop.store(true, Ordering::Relaxed);
    watcher_handle.shutdown().await;
    stop_and_await_prewarm(&prewarm_stop, &mut prewarm_task).await;
    if let Some(mut task) = active_turn_task
        && tokio::time::timeout(std::time::Duration::from_secs(4), &mut task)
            .await
            .is_err()
    {
        task.abort();
        // Await the aborted task briefly so its RAII `ActiveWarmGuard` finishes
        // terminating any `agy acp` process group before `hud.shutdown()` exits the app.
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut task).await;
    }
    // Dropping `session` terminates any warm `agy acp` child process cleanly via Drop
    // without wiping persisted `desk_state.json` transient pointers.
    drop(session);
    if let Err(err) = memory.checkpoint_wal() {
        tracing::debug!(error = %err, "best-effort WAL checkpoint on HUD shutdown failed");
    }
    client.disconnect_all_remotes().await;
    control_client.disconnect_all_remotes().await;
    hud.shutdown();
}

/// Non-macOS fallback for `desktop copilot hud`.
#[cfg(not(target_os = "macos"))]
pub fn run_hud(
    _socket: PathBuf,
    _fleet: PathBuf,
    _cfg: CopilotConfig,
    _host: String,
    _hotkey_override: Option<String>,
    _cwd_override: Option<PathBuf>,
    _has_explicit_model: bool,
) -> Result<()> {
    println!(
        "The native Menu-Bar + Global Hotkey Copilot HUD (`desktop copilot hud`) is macOS-only.\n\
         On Linux, use `desktop copilot ask \"<prompt>\"` (and `desktop copilot state` / `memory`)."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activity_tracker_orders_phases_init_tools_and_cancel_cleanly() {
        let mut t = HudActivityTracker::new_starting();
        assert_eq!(t.lines(), vec!["⠋ Inspecting active window…"]);

        t.on_phase("Starting Hydrogen session…");
        assert_eq!(t.lines(), vec!["⠋ Starting Hydrogen session…"]);

        t.on_init("gemini-4-hydrogen", 24);
        assert_eq!(
            t.lines(),
            vec!["✓ Session ready (Hydrogen (Fast), 24 tools)"]
        );

        t.on_phase("Thinking…");
        assert_eq!(
            t.lines(),
            vec!["✓ Session ready (Hydrogen (Fast), 24 tools)", "⠋ Thinking…"]
        );

        t.on_tool_start(3, "run_command", Some("git status -sb"));
        assert_eq!(
            t.lines(),
            vec![
                "✓ Session ready (Hydrogen (Fast), 24 tools)",
                "⠋ run_command: git status -sb"
            ]
        );

        t.on_tool_done(3, "run_command", Some("git status -sb"), Some(0.25), false);
        assert_eq!(
            t.lines(),
            vec![
                "✓ Session ready (Hydrogen (Fast), 24 tools)",
                "✓ run_command: git status -sb (0.2s)"
            ]
        );

        t.on_phase("Thinking…");
        assert_eq!(
            t.finish_lines(),
            vec![
                "✓ Session ready (Hydrogen (Fast), 24 tools)",
                "✓ run_command: git status -sb (0.2s)"
            ]
        );

        t.on_tool_start(4, "run_command", Some("cargo test"));
        t.on_cancelled();
        assert_eq!(
            t.lines(),
            vec![
                "✓ Session ready (Hydrogen (Fast), 24 tools)",
                "✓ run_command: git status -sb (0.2s)",
                "✗ run_command: cargo test",
                "✗ Stopped by user"
            ]
        );

        let mut err_tracker = HudActivityTracker::new_starting();
        err_tracker.on_init("gemini-4-neon", 12);
        err_tracker.on_tool_start(1, "run_command", Some("cargo clippy"));
        assert_eq!(
            err_tracker.finish_error_lines(),
            vec![
                "✓ Session ready (Neon (Smart), 12 tools)",
                "✗ run_command: cargo clippy"
            ]
        );
    }

    #[test]
    fn validate_explicit_cwd_accepts_existing_dir_and_rejects_missing_path() {
        let tmp = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            validate_explicit_cwd(Some(tmp.path().to_path_buf())).unwrap(),
            Some(tmp.path().to_path_buf())
        );
        assert_eq!(validate_explicit_cwd(None).unwrap(), None);

        let missing = tmp.path().join("definitely-does-not-exist");
        assert!(validate_explicit_cwd(Some(missing)).is_err());
    }

    #[test]
    fn hud_chip_model_label_strips_parenthetical_suffix() {
        assert_eq!(hud_chip_model_label("gemini-4-hydrogen"), "Hydrogen");
        assert_eq!(hud_chip_model_label("gemini-helium"), "Helium");
        assert_eq!(hud_chip_model_label("gemini-helium-low"), "Helium");
        assert_eq!(hud_chip_model_label("gemini-4-carbon"), "Carbon");
        assert_eq!(hud_chip_model_label("gemini-4-neon"), "Neon");
    }

    fn sample_window(
        id: u32,
        pid: u32,
        app_name: &str,
        bundle_id: Option<&str>,
        title: &str,
        focused: bool,
    ) -> WindowInfo {
        WindowInfo {
            id,
            app: desktop_proto::AppInfo {
                pid: Some(pid),
                name: app_name.to_string(),
                bundle_id: bundle_id.map(ToString::to_string),
                path: None,
                running: true,
            },
            title: title.to_string(),
            bounds: desktop_proto::Rect {
                x: 0.0,
                y: 0.0,
                width: 1200.0,
                height: 800.0,
            },
            display_index: Some(0),
            focused,
            minimized: false,
            on_screen: true,
            layer: 0,
            alpha: 1.0,
        }
    }

    #[test]
    fn select_focused_window_uses_previous_app_and_excludes_hud() {
        let windows = vec![
            sample_window(
                10,
                999,
                "AgentDesktop",
                Some("com.syz.agent-desktop"),
                "Copilot",
                true,
            ),
            sample_window(20, 401, "Safari", Some("com.apple.Safari"), "Docs", false),
            sample_window(
                35431,
                502,
                "T3 Code",
                Some("com.t3.code"),
                "agent-desktop / Copilot",
                false,
            ),
        ];

        // Priority 1: match previous_app by PID even when HUD holds macOS focus.
        let prev = PreviousAppHint {
            name: "T3 Code".into(),
            bundle_id: Some("com.t3.code".into()),
            pid: 502,
        };
        let selected = select_focused_window(&windows, Some(&prev), Some(999), Some(10));
        assert_eq!(selected.app.as_deref(), Some("T3 Code"));
        assert_eq!(selected.bundle_id.as_deref(), Some("com.t3.code"));
        assert_eq!(
            selected.window_title.as_deref(),
            Some("agent-desktop / Copilot")
        );
        assert_eq!(selected.window_id, Some(35431));

        // Priority 1 fallback: preserve app metadata when no normal visible window matches.
        let prev_no_win = PreviousAppHint {
            name: "Finder".into(),
            bundle_id: Some("com.apple.finder".into()),
            pid: 777,
        };
        let fallback_prev =
            select_focused_window(&windows, Some(&prev_no_win), Some(999), Some(10));
        assert_eq!(fallback_prev.app.as_deref(), Some("Finder"));
        assert_eq!(fallback_prev.bundle_id.as_deref(), Some("com.apple.finder"));
        assert_eq!(fallback_prev.window_id, None);

        // Priority 2: when previous_app is None, skip HUD (including non-bundle binary matched by PID/wid).
        let unbundled_hud = vec![
            sample_window(77, 8888, "desktop", None, "Copilot", true),
            sample_window(20, 401, "Safari", Some("com.apple.Safari"), "Docs", false),
        ];
        let no_prev = select_focused_window(&unbundled_hud, None, Some(8888), Some(77));
        assert_eq!(no_prev.app.as_deref(), Some("Safari"));
        assert_eq!(no_prev.window_id, Some(20));
    }

    #[test]
    fn permission_bridge_handles_allow_deny_disconnected_and_stop_cancels() {
        use std::sync::atomic::AtomicU64;
        use std::sync::mpsc;

        use desktop_copilot::PermissionDecision;

        let epoch = AtomicU64::new(0);
        let no_settle = std::time::Duration::ZERO;

        // 1. Allow decision
        let (tx, rx) = mpsc::channel();
        tx.send(true).unwrap();
        let stop = AtomicBool::new(false);
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        assert_eq!(decision, PermissionDecision::Allow);
        assert!(!cancelled_cb.load(Ordering::Relaxed));

        // 2. Deny decision
        let (tx, rx) = mpsc::channel();
        tx.send(false).unwrap();
        let stop = AtomicBool::new(false);
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        assert_eq!(decision, PermissionDecision::Deny);
        assert!(!cancelled_cb.load(Ordering::Relaxed));

        // 3. Disconnected sender while not stopped -> safe Deny
        let (tx, rx) = mpsc::channel::<bool>();
        drop(tx);
        let stop = AtomicBool::new(false);
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        assert_eq!(decision, PermissionDecision::Deny);
        assert!(!cancelled_cb.load(Ordering::Relaxed));

        // 4. Stop trips while waiting -> invokes on_cancel and returns Cancel
        let (_tx, rx) = mpsc::channel::<bool>();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(40));
            stop_bg.store(true, Ordering::Release);
        });
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        handle.join().unwrap();
        assert_eq!(decision, PermissionDecision::Cancel);
        assert!(cancelled_cb.load(Ordering::Relaxed));

        // 5. Stop + clear_permission_prompt race (stop=true and rx yields Ok(false)) -> Cancel
        let (tx, rx) = mpsc::channel::<bool>();
        let stop = AtomicBool::new(true);
        tx.send(false).unwrap();
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        assert_eq!(decision, PermissionDecision::Cancel);
        assert!(cancelled_cb.load(Ordering::Relaxed));

        // 6. AppKit main-thread Stop/Submit/Reset race: cb(false) arrives just before the
        //    command bridge advances interrupt_epoch -> settle window classifies it as Cancel.
        let (tx, rx) = mpsc::channel::<bool>();
        let stop = AtomicBool::new(false);
        let shared_epoch = Arc::new(AtomicU64::new(7));
        let bg_epoch = Arc::clone(&shared_epoch);
        tx.send(false).unwrap();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            bg_epoch.fetch_add(1, Ordering::AcqRel);
        });
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(
            &rx,
            &stop,
            &shared_epoch,
            7,
            PERMISSION_DENY_CANCEL_SETTLE,
            || {
                cancelled_cb.store(true, Ordering::Relaxed);
            },
        );
        handle.join().unwrap();
        assert_eq!(decision, PermissionDecision::Cancel);
        assert!(cancelled_cb.load(Ordering::Relaxed));
    }

    #[test]
    fn permission_prompt_gate_blocks_stale_clear_from_dismissing_newer_prompt() {
        let gate = PermissionPromptGate::default();
        let cleared = AtomicBool::new(false);

        let gen1 = gate.begin_prompt(|| {});
        let gen2 = gate.begin_prompt(|| {});
        assert_ne!(gen1, gen2);

        // Stale gen1 clear from an orphaned blocking thread must NOT dismiss gen2.
        assert!(!gate.clear_if_matching(gen1, || {
            cleared.store(true, Ordering::Relaxed);
        }));
        assert!(!cleared.load(Ordering::Relaxed));

        // Matching gen2 clear DOES dismiss gen2.
        assert!(gate.clear_if_matching(gen2, || {
            cleared.store(true, Ordering::Relaxed);
        }));
        assert!(cleared.load(Ordering::Relaxed));

        // Coordinator clear_any invalidates gen2 so a subsequent late clear is a no-op.
        let late_cleared = AtomicBool::new(false);
        gate.clear_any(|| {});
        assert!(!gate.clear_if_matching(gen2, || {
            late_cleared.store(true, Ordering::Relaxed);
        }));
        assert!(!late_cleared.load(Ordering::Relaxed));
    }

    #[test]
    fn sync_session_usage_counters_mirrors_cold_session_zero_usage() {
        use std::sync::atomic::AtomicU64;

        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = CopilotConfig::with_memory_dir(tmp.path().join("copilot"));
        let clock = Arc::new(SystemClock);
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0);
        let ctx = AtomicU64::new(999);
        let cached = AtomicU64::new(555);

        let (c, k) = sync_session_usage_counters(&session, &ctx, &cached);
        assert_eq!((c, k), (0, 0));
        assert_eq!(ctx.load(Ordering::Relaxed), 0);
        assert_eq!(cached.load(Ordering::Relaxed), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn select_model_preserves_live_usage_across_hot_acp_switch() {
        use std::os::unix::fs::PermissionsExt as _;
        use std::sync::atomic::AtomicU64;

        let tmp = tempfile::tempdir().expect("tempdir");
        let script_path = tmp.path().join("fake-agy-hot-switch.sh");
        let script = r###"#!/bin/sh
set -u
SESSION_ID="acp-hot-$$"
extract_id() { printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'; }
extract_str() { printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"; }
while IFS= read -r line; do
  [ -z "$line" ] && continue
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{},"agentInfo":{"name":"fake-acp","version":"1.0"}}}\n' "$ID"
      ;;
    session/new)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"%s","models":{},"modes":{},"configOptions":[]}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":[]}}\n' "$ID"
      ;;
    session/prompt)
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"%s","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"ok"}}}}\n' "$SESSION_ID"
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"%s","update":{"sessionUpdate":"usage_update","used":4321,"_meta":{"antigravity":{"turnUsage":{"inputTokens":1121,"outputTokens":10,"cachedReadTokens":3200,"thoughtTokens":0,"totalTokens":1131}}}}}}\n' "$SESSION_ID"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn","usage":{"inputTokens":1121,"outputTokens":10,"cachedReadTokens":3200,"thoughtTokens":0,"totalTokens":1131}}}\n' "$ID"
      ;;
  esac
done
"###;
        std::fs::write(&script_path, script).expect("write fake acp script");
        let mut perms = std::fs::metadata(&script_path)
            .expect("script metadata")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).expect("chmod +x fake acp script");

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("copilot"));
        cfg.agy_bin = script_path;
        let clock = Arc::new(SystemClock);
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0);

        let stop = AtomicBool::new(false);
        let outcome = session
            .send_turn(
                "Ping",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 1 succeeds");
        assert_eq!(outcome.usage.context_tokens, 4321);
        assert_eq!(outcome.usage.cache_read_tokens, 3200);
        let pid_before = session.child_pid().expect("warm pid after turn 1");

        // Hot-switch model in place over ACP session/set_config_option.
        session
            .set_model("gemini-4-neon")
            .expect("hot model switch succeeds");
        assert_eq!(session.child_pid(), Some(pid_before));

        let last_ctx = AtomicU64::new(0);
        let last_cached = AtomicU64::new(0);
        let (ctx_after, cached_after) =
            sync_session_usage_counters(&session, &last_ctx, &last_cached);
        assert_eq!(ctx_after, 4321);
        assert_eq!(cached_after, 3200);
        assert_eq!(last_ctx.load(Ordering::Relaxed), 4321);
        assert_eq!(last_cached.load(Ordering::Relaxed), 3200);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_prewarm_lifecycle_warms_and_stops_cleanly() {
        use std::os::unix::fs::PermissionsExt as _;

        let tmp = tempfile::tempdir().expect("tempdir");
        let script_path = tmp.path().join("fake-agy-hud-prewarm.sh");
        let script = r###"#!/bin/sh
set -u
SESSION_ID="acp-hud-prewarm-$$"
extract_id() { printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'; }
extract_str() { printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"; }
while IFS= read -r line; do
  [ -z "$line" ] && continue
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{}}}\n' "$ID"
      ;;
    session/new)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"%s"}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":[]}}\n' "$ID"
      ;;
  esac
done
"###;
        std::fs::write(&script_path, script).expect("write fake acp script");
        let mut perms = std::fs::metadata(&script_path)
            .expect("script metadata")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).expect("chmod +x fake acp script");

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("copilot"));
        cfg.agy_bin = script_path;
        let clock = Arc::new(SystemClock);
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session =
            Arc::new(AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0));

        let prewarm_stop = Arc::new(AtomicBool::new(false));
        let mut prewarm_task = Some(spawn_background_prewarm(
            &session,
            Some(tmp.path().to_path_buf()),
            &prewarm_stop,
        ));
        if let Some(task) = prewarm_task.take() {
            task.await.expect("prewarm task joins cleanly");
        }
        assert!(session.is_warm());
        assert!(session.needs_turn1_preamble());
        assert_eq!(session.usage().turn_count, 0);

        // Reset + re-prewarm + stop_and_await_prewarm cleanup path.
        session.reset().expect("reset clears warm process");
        assert!(!session.is_warm());

        let stop2 = Arc::new(AtomicBool::new(false));
        let mut task2 = Some(spawn_background_prewarm(
            &session,
            Some(tmp.path().to_path_buf()),
            &stop2,
        ));
        stop_and_await_prewarm(&stop2, &mut task2).await;
        assert!(task2.is_none());
        assert!(stop2.load(Ordering::Acquire));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn parse_hud_hotkey_accepts_option_and_cmd_shift_combos() {
        let opt = parse_hud_hotkey("option+space").expect("option+space");
        assert_eq!(opt.key_code, desktop_macos::hud::KEY_CODE_SPACE);
        assert!(opt.option);
        assert!(!opt.command);
        assert!(!opt.shift);
        assert!(!opt.control);

        let cmd_shift = parse_hud_hotkey("cmd+shift+space").expect("cmd+shift+space");
        assert_eq!(cmd_shift.key_code, desktop_macos::hud::KEY_CODE_SPACE);
        assert!(cmd_shift.command);
        assert!(cmd_shift.shift);
        assert!(!cmd_shift.option);

        assert!(parse_hud_hotkey("hyper+space").is_err());
    }

    #[test]
    fn resolves_copilot_launch_agent_label_and_plist_path() {
        assert_eq!(
            resolve_copilot_launch_agent_label(None, None).unwrap(),
            DEFAULT_COPILOT_LAUNCH_AGENT_LABEL
        );
        assert_eq!(
            resolve_copilot_launch_agent_label(None, Some("com.example.desk")).unwrap(),
            "com.example.desk-copilot"
        );
        assert_eq!(
            resolve_copilot_launch_agent_label(
                Some("com.example.custom-hud"),
                Some("com.example.desk"),
            )
            .unwrap(),
            "com.example.custom-hud"
        );
        // Whitespace-only overrides fall back cleanly.
        assert_eq!(
            resolve_copilot_launch_agent_label(Some("   "), Some("")).unwrap(),
            DEFAULT_COPILOT_LAUNCH_AGENT_LABEL
        );
        // Reject path traversal and whitespace.
        assert!(resolve_copilot_launch_agent_label(Some("../evil"), None).is_err());
        assert!(resolve_copilot_launch_agent_label(Some("a/b"), None).is_err());
        assert!(resolve_copilot_launch_agent_label(Some("com.syz bad"), None).is_err());

        let plist = resolve_launch_agent_plist_path(
            Path::new("/Users/alice"),
            DEFAULT_COPILOT_LAUNCH_AGENT_LABEL,
        );
        assert_eq!(
            plist,
            PathBuf::from("/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist")
        );
    }

    #[test]
    fn constructs_launchctl_arguments_accurately() {
        let target = LaunchctlTarget {
            uid: 501,
            label: DEFAULT_COPILOT_LAUNCH_AGENT_LABEL.to_string(),
            plist_path: PathBuf::from(
                "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
            ),
        };
        assert_eq!(target.domain(), "gui/501");
        assert_eq!(target.service(), "gui/501/com.syz.agent-desktop-copilot");
        assert_eq!(
            target.print_args(),
            vec![
                std::ffi::OsString::from("print"),
                std::ffi::OsString::from("gui/501/com.syz.agent-desktop-copilot"),
            ]
        );
        assert_eq!(
            target.bootstrap_args(),
            vec![
                std::ffi::OsString::from("bootstrap"),
                std::ffi::OsString::from("gui/501"),
                std::ffi::OsString::from(
                    "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist"
                ),
            ]
        );
        assert_eq!(
            target.bootout_args(),
            vec![
                std::ffi::OsString::from("bootout"),
                std::ffi::OsString::from("gui/501/com.syz.agent-desktop-copilot"),
            ]
        );
        assert_eq!(
            target.kickstart_args(false),
            vec![
                std::ffi::OsString::from("kickstart"),
                std::ffi::OsString::from("gui/501/com.syz.agent-desktop-copilot"),
            ]
        );
        assert_eq!(
            target.kickstart_args(true),
            vec![
                std::ffi::OsString::from("kickstart"),
                std::ffi::OsString::from("-k"),
                std::ffi::OsString::from("gui/501/com.syz.agent-desktop-copilot"),
            ]
        );
    }

    #[test]
    fn parses_launchctl_print_status_and_ignores_nested_coalition_states() {
        let running_out = r#"gui/501/com.syz.agent-desktop-copilot = {
	active count = 4
	path = /Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist
	type = LaunchAgent
	state = running

	arguments = {
		/Applications/AgentDesktop.app/Contents/MacOS/desktop
		copilot
		hud
	}

	pid = 61332

	resource coalition = {
		ID = 118828
		state = active
	}
}"#;
        let running = parse_launchctl_print_status(running_out);
        assert_eq!(
            running,
            LaunchAgentStatus {
                loaded: true,
                running: true,
                state: Some("running".to_string()),
                pid: Some(61332),
            }
        );

        let stopped_out = r#"gui/501/com.syz.agent-desktop-copilot = {
	active count = 0
	type = LaunchAgent
	state = not running
	last exit code = 0

	resource coalition = {
		ID = 118828
		state = active
	}
}"#;
        let stopped = parse_launchctl_print_status(stopped_out);
        assert_eq!(
            stopped,
            LaunchAgentStatus {
                loaded: true,
                running: false,
                state: Some("not running".to_string()),
                pid: None,
            }
        );

        // Nested `state = active` and environment values containing braces before top-level
        // fields must not corrupt top-level `state`/`pid` parsing.
        let env_with_braces = "gui/501/com.syz.agent-desktop-copilot = {\n\
\tstate = running\n\
\tinherited environment = {\n\
\t\tJSON_OPEN => {\"a\": {\n\
}\n\
\t\tSNIPPET => fn() {\n\
\t}\n\
\tpid = 61332\n\
\tresource coalition = {\n\
\t\tstate = active\n\
\t\tpid = 999\n\
\t}\n\
}\n";
        let parsed_braces = parse_launchctl_print_status(env_with_braces);
        assert_eq!(
            parsed_braces,
            LaunchAgentStatus {
                loaded: true,
                running: true,
                state: Some("running".to_string()),
                pid: Some(61332),
            }
        );

        let nested_only = r#"gui/501/com.syz.agent-desktop-copilot = {
	resource coalition = {
		state = active
		pid = 999
	}
	state = waiting
}"#;
        let waiting = parse_launchctl_print_status(nested_only);
        assert_eq!(
            waiting,
            LaunchAgentStatus {
                loaded: true,
                running: false,
                state: Some("waiting".to_string()),
                pid: None,
            }
        );

        assert_eq!(parse_uid_output("501\n").unwrap(), 501);
        assert!(parse_uid_output("not-a-uid").is_err());

        assert!(is_launchctl_service_not_found(Some(113), ""));
        assert!(is_launchctl_service_not_found(Some(3), ""));
        assert!(is_launchctl_service_not_found(
            Some(1),
            "Could not find service \"com.syz.agent-desktop-copilot\" in domain for user gui: 501"
        ));
        assert!(!is_launchctl_service_not_found(
            Some(5),
            "Bootstrap failed: 5: Input/output error"
        ));
        assert!(is_launchctl_bootout_in_progress(Some(36), ""));
        assert!(is_launchctl_bootout_in_progress(
            Some(1),
            "Boot-out failed: 36: Operation now in progress"
        ));
        assert!(!is_launchctl_bootout_in_progress(
            Some(5),
            "Input/output error"
        ));
    }

    #[test]
    fn validates_local_host_and_non_macos_lifecycle_errors() {
        assert!(validate_local_lifecycle_host(CopilotLifecycleAction::Start, None).is_ok());
        assert!(validate_local_lifecycle_host(CopilotLifecycleAction::Stop, Some("local")).is_ok());
        assert!(
            validate_local_lifecycle_host(CopilotLifecycleAction::Restart, Some("LOCAL")).is_ok()
        );
        let remote_err =
            validate_local_lifecycle_host(CopilotLifecycleAction::Restart, Some("air"))
                .unwrap_err()
                .to_string();
        assert!(remote_err.contains("local macOS LaunchAgent"));
        assert!(remote_err.contains("air"));

        for action in [
            CopilotLifecycleAction::Start,
            CopilotLifecycleAction::Stop,
            CopilotLifecycleAction::Restart,
        ] {
            let err = non_macos_lifecycle_error(action).to_string();
            assert!(err.contains(action.as_str()));
            assert!(err.contains("only supported on macOS"));
            assert!(err.contains("desktop copilot ask"));
        }
    }

    fn sample_launchctl_target() -> LaunchctlTarget {
        LaunchctlTarget {
            uid: 501,
            label: DEFAULT_COPILOT_LAUNCH_AGENT_LABEL.to_string(),
            plist_path: PathBuf::from(
                "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
            ),
        }
    }

    fn ok_out(stdout: &str) -> CommandOutput {
        CommandOutput {
            exit_code: Some(0),
            stdout: stdout.to_string(),
            stderr: String::new(),
        }
    }

    fn not_found_out() -> CommandOutput {
        CommandOutput {
            exit_code: Some(113),
            stdout: String::new(),
            stderr: "Could not find service \"com.syz.agent-desktop-copilot\" in domain for user gui: 501".to_string(),
        }
    }

    const SAMPLE_RUNNING_PRINT: &str =
        "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 4242\n}\n";
    const SAMPLE_STOPPED_PRINT: &str =
        "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = not running\n}\n";

    #[test]
    fn lifecycle_start_handles_missing_plist_unloaded_stopped_and_running() {
        let target = sample_launchctl_target();

        // 1. Missing plist gives clear actionable install guidance.
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            false,
            |_| panic!("launchctl should not be called when plist is missing"),
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("./packaging/macos/build-app.sh --copilot"));
        assert!(err.contains("com.syz.agent-desktop-copilot.plist"));

        // 2. Unloaded -> bootstrap (and kickstart if not immediately running).
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            not_found_out(),
            ok_out(""),
            ok_out(SAMPLE_STOPPED_PRINT),
            ok_out(""),
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "bootstrapped");
        assert!(report.loaded);
        assert!(report.running);
        assert_eq!(report.pid, Some(4242));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec![
                    "bootstrap",
                    "gui/501",
                    "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
                ],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["kickstart", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 3. Loaded & stopped (e.g. after Menu Bar Quit) -> kickstart without -k.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_STOPPED_PRINT),
            ok_out(""),
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "kickstarted");
        assert!(report.running);
        assert_eq!(report.pid, Some(4242));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["kickstart", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 4. Loaded & already running -> idempotent no-op.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(ok_out(SAMPLE_RUNNING_PRINT))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "already_running");
        assert!(report.running);
        assert_eq!(report.pid, Some(4242));
        assert_eq!(
            calls,
            vec![vec!["print", "gui/501/com.syz.agent-desktop-copilot"]]
        );
    }

    #[test]
    fn lifecycle_stop_handles_bootout_already_stopped_and_missing_plist() {
        let target = sample_launchctl_target();

        // 1. Loaded -> bootout + polls until unloaded (plist preserved).
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut sleeps = 0usize;
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_RUNNING_PRINT),
            ok_out(""),
            ok_out(SAMPLE_STOPPED_PRINT),
            not_found_out(),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| sleeps += 1,
        )
        .unwrap();
        assert_eq!(report.operation, "booted_out");
        assert!(!report.loaded);
        assert!(!report.running);
        assert_eq!(report.pid, None);
        assert!(report.message.contains("plist preserved"));
        assert_eq!(sleeps, 1);
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["bootout", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 2. Unloaded + plist exists -> idempotent already_stopped.
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            true,
            |_| Ok(not_found_out()),
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "already_stopped");
        assert!(!report.loaded);

        // 3. Unloaded + plist missing -> actionable install error.
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            false,
            |_| Ok(not_found_out()),
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("./packaging/macos/build-app.sh --copilot"));
    }

    #[test]
    fn lifecycle_restart_kickstarts_loaded_or_bootstraps_unloaded_and_serializes_json() {
        let target = sample_launchctl_target();

        // 1. Loaded -> kickstart -k.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_RUNNING_PRINT),
            ok_out(""),
            ok_out(
                "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 7777\n}\n",
            ),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "restarted");
        assert_eq!(report.pid, Some(7777));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["kickstart", "-k", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        let json: serde_json::Value = serde_json::to_value(&report).unwrap();
        assert_eq!(json["action"], "restart");
        assert_eq!(json["operation"], "restarted");
        assert_eq!(json["label"], DEFAULT_COPILOT_LAUNCH_AGENT_LABEL);
        assert_eq!(json["domain"], "gui/501");
        assert_eq!(
            json["service_target"],
            "gui/501/com.syz.agent-desktop-copilot"
        );
        assert_eq!(json["loaded"], true);
        assert_eq!(json["running"], true);
        assert_eq!(json["pid"], 7777);

        // 2. Unloaded -> bootstrap (already running on RunAtLoad -> no redundant kickstart).
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            not_found_out(),
            ok_out(""),
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "bootstrapped");
        assert_eq!(report.pid, Some(4242));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec![
                    "bootstrap",
                    "gui/501",
                    "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
                ],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 3. Missing plist -> actionable install error.
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            false,
            |_| panic!("launchctl should not be called when plist is missing"),
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("./packaging/macos/build-app.sh --copilot"));
    }

    #[test]
    fn lifecycle_handles_races_polling_timeouts_orphaned_stop_and_errors() {
        let target = sample_launchctl_target();

        // 1. Restart polls past stale pre-restart PID until new PID appears.
        let mut sleeps = 0usize;
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_RUNNING_PRINT), // initial pid 4242
            ok_out(""),                   // kickstart -k
            ok_out(SAMPLE_RUNNING_PRINT), // still old pid 4242 while shutting down
            ok_out(SAMPLE_STOPPED_PRINT), // spawning
            ok_out(
                "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 8888\n}\n",
            ),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |_| Ok(replies.pop_front().expect("stubbed reply")),
            |_| sleeps += 1,
        )
        .unwrap();
        assert_eq!(report.operation, "restarted");
        assert_eq!(report.pid, Some(8888));
        assert_eq!(sleeps, 2);

        // 2. Restart TOCTOU: agent unloaded between `print` and `kickstart -k` -> falls back to bootstrap.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_RUNNING_PRINT),
            not_found_out(), // kickstart -k sees unloaded
            ok_out(""),      // bootstrap fallback
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "bootstrapped");
        assert!(
            calls
                .iter()
                .any(|c| c.first().map(String::as_str) == Some("bootstrap"))
        );

        // 3. Start TOCTOU: concurrent bootstrap before our bootstrap -> reconciles as already_running.
        let mut replies = std::collections::VecDeque::from([
            not_found_out(),
            CommandOutput {
                exit_code: Some(5),
                stdout: String::new(),
                stderr: "Bootstrap failed: 5: Input/output error".into(),
            },
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |_| Ok(replies.pop_front().expect("stubbed reply")),
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "already_running");
        assert_eq!(report.pid, Some(4242));

        // 4. Stop tolerates EINPROGRESS (exit 36) and exit 3 from bootout, and supports orphaned loaded agent without plist.
        for bootout_reply in [
            CommandOutput {
                exit_code: Some(36),
                stdout: String::new(),
                stderr: "Boot-out failed: 36: Operation now in progress".into(),
            },
            CommandOutput {
                exit_code: Some(3),
                stdout: String::new(),
                stderr: "Boot-out failed: 3: No such process".into(),
            },
        ] {
            let mut replies = std::collections::VecDeque::from([
                ok_out(SAMPLE_RUNNING_PRINT),
                bootout_reply,
                not_found_out(),
            ]);
            let report = execute_copilot_launch_agent_action(
                CopilotLifecycleAction::Stop,
                &target,
                false,
                |_| Ok(replies.pop_front().expect("stubbed reply")),
                |_| {},
            )
            .unwrap();
            assert_eq!(report.operation, "booted_out");
            assert!(!report.loaded);
            assert!(!report.message.contains("plist preserved"));
        }

        // 5. Stop timeout after BOOTOUT_WAIT_POLLS returns a clear error.
        let mut poll_sleeps = 0usize;
        let mut first = true;
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            true,
            |args| {
                if args.first().and_then(|s| s.to_str()) == Some("bootout") {
                    first = false;
                    Ok(ok_out(""))
                } else {
                    Ok(ok_out(SAMPLE_RUNNING_PRINT))
                }
            },
            |_| poll_sleeps += 1,
        )
        .unwrap_err()
        .to_string();
        assert!(!first);
        assert_eq!(poll_sleeps, BOOTOUT_WAIT_POLLS);
        assert!(err.contains("timed out waiting"));

        // 6. Start timeout when service fails to reach running state points to copilot.err.log.
        let mut start_sleeps = 0usize;
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |args| {
                if args.first().and_then(|s| s.to_str()) == Some("kickstart") {
                    Ok(ok_out(""))
                } else {
                    Ok(ok_out(SAMPLE_STOPPED_PRINT))
                }
            },
            |_| start_sleeps += 1,
        )
        .unwrap_err()
        .to_string();
        assert_eq!(start_sleeps, START_WAIT_POLLS);
        assert!(err.contains("copilot.err.log"));

        // 7. Non-not-found launchctl errors surface command, exit code, and stderr/stdout detail.
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            true,
            |_| {
                Ok(CommandOutput {
                    exit_code: Some(125),
                    stdout: String::new(),
                    stderr: "Domain does not support specified action".into(),
                })
            },
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("launchctl print"));
        assert!(err.contains("exit 125"));
        assert!(err.contains("Domain does not support specified action"));
    }
}
