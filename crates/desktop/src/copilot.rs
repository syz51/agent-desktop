//! Tier 2 `desktop copilot` CLI handlers, [`DesktopTransport`] adapter for
//! [`DesktopClient`], and the native macOS HUD + warm [`AgyStreamSession`] +
//! zero-token [`desktop_copilot::ThreadWatcher`] runtime coordinator.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use desktop_copilot::{
    AgyStreamSession, CopilotConfig, DesktopCallFuture, DesktopTransport, LlmEffort, MemoryStore,
    StreamTurnEvent, StreamTurnOptions, SystemClock, display_model_name, format_tool_activity_line,
};
use desktop_proto::{ListWindowsParams, RpcMethod, RpcResult};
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

#[derive(Debug, Default, Clone)]
struct FocusedContext {
    app: Option<String>,
    bundle_id: Option<String>,
    window_title: Option<String>,
}

/// Fetch zero-vision focused-window metadata from `desktopd` with a short 2s timeout.
/// Non-fatal if `desktopd` is unreachable or no window is focused.
async fn fetch_focused_context(client: &DesktopClient, host: &str) -> FocusedContext {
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
            if let Some(w) = windows.into_iter().find(|w| w.focused) {
                FocusedContext {
                    app: (!w.app.name.trim().is_empty()).then_some(w.app.name),
                    bundle_id: w.app.bundle_id.filter(|s| !s.trim().is_empty()),
                    window_title: (!w.title.trim().is_empty()).then_some(w.title),
                }
            } else {
                FocusedContext::default()
            }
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

/// Derive a compact chip label for the HUD header/footer (e.g. `"Hydrogen"`, `"Carbon"`, `"Neon"`).
#[cfg(any(target_os = "macos", test))]
fn hud_chip_model_label(slug: &str) -> String {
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

    if !no_visual {
        let focused = fetch_focused_context(&client, &target_host).await;
        opts.focused_app = focused.app;
        opts.focused_bundle_id = focused.bundle_id;
        opts.focused_window = focused.window_title;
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

    if json_out {
        let view = CopilotStateView {
            memory_dir: cfg.memory_dir.clone(),
            profile_path: cfg.profile_path.clone(),
            playbooks_dir: cfg.playbooks_dir.clone(),
            desk_state_path: cfg.desk_state_path.clone(),
            history_db_path: cfg.history_db_path.clone(),
            default_host: cfg.default_host.clone(),
            model: cfg.model.clone(),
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
        "model:      {} ({}) · effort={}",
        cfg.model,
        display_model_name(&cfg.model),
        cfg.default_effort,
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

/// Reset ephemeral copilot context and transient pointers while preserving
/// standing profile rules, playbooks, tracked threads, and episodic history.
pub fn run_reset(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let desk_state = memory.clear_transient_pointers()?;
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
    hud: desktop_macos::hud::HudHandle,
    cmd_rx: std::sync::mpsc::Receiver<desktop_macos::hud::HudCommand>,
    mut wid_rx: tokio::sync::mpsc::UnboundedReceiver<Option<u32>>,
) {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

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

    let session = Arc::new(AgyStreamSession::new(cfg, clock, memory.clone()));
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

    // Bridge blocking std::sync::mpsc receiver onto an async Tokio channel (zero polling).
    let (async_cmd_tx, mut async_cmd_rx) = tokio::sync::mpsc::unbounded_channel();
    let _ = std::thread::Builder::new()
        .name("desktop-copilot-hud-cmd".into())
        .spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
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
                            prev_stop.store(true, Ordering::Relaxed);
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(prev_task) = active_turn_task.take() {
                            let _ = prev_task.await;
                        }

                        let turn_stop = Arc::new(AtomicBool::new(false));
                        active_turn_stop = Some(turn_stop.clone());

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

                        let session_ref = Arc::clone(&session);
                        let memory_ref = Arc::clone(&memory);
                        let client_ref = Arc::clone(&client);
                        let hud_ref = hud.clone();
                        let host_ref = host.clone();
                        let cwd_ref = cwd_override.clone();
                        let ctx_ref = Arc::clone(&last_ctx_tokens);
                        let cached_ref = Arc::clone(&last_cached_tokens);
                        let notifier_ref = watcher_notifier.clone();

                        active_turn_task = Some(tokio::spawn(async move {
                            let focused = fetch_focused_context(&client_ref, &host_ref).await;

                            let cb_hud = hud_ref.clone();
                            let cb_tracker = Arc::clone(&tracker);
                            let cb_ctx = Arc::clone(&ctx_ref);
                            let cb_cached = Arc::clone(&cached_ref);
                            let streamed_any = Arc::new(AtomicBool::new(false));
                            let cb_streamed = Arc::clone(&streamed_any);

                            let opts = StreamTurnOptions {
                                host: Some(host_ref),
                                focused_app: focused.app,
                                focused_bundle_id: focused.bundle_id,
                                focused_window: focused.window_title,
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
                            prev_stop.store(true, Ordering::Relaxed);
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(prev_task) = active_turn_task.take() {
                            let _ = prev_task.await;
                        }

                        let tracked = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        match session.set_model(requested) {
                            Ok(()) => {
                                last_ctx_tokens.store(0, Ordering::Relaxed);
                                last_cached_tokens.store(0, Ordering::Relaxed);
                                let pretty = display_model_name(requested);
                                hud.push_live_update(HudLiveUpdate {
                                    working: false,
                                    phase_label: Some("Idle".into()),
                                    model_slug: Some(requested.to_string()),
                                    model_label: Some(hud_chip_model_label(requested)),
                                    context_tokens: Some(0),
                                    cached_tokens: Some(0),
                                    tracked_threads: Some(tracked),
                                    activity_lines: Some(Vec::new()),
                                    reply_text: Some(format!("Switched model to {pretty}")),
                                    append_reply_delta: None,
                                });
                            }
                            Err(err) => {
                                let current = session.model();
                                let usage = session.usage();
                                last_ctx_tokens.store(usage.context_tokens, Ordering::Relaxed);
                                last_cached_tokens
                                    .store(usage.cache_read_tokens, Ordering::Relaxed);
                                hud.push_live_update(HudLiveUpdate {
                                    working: false,
                                    phase_label: Some("Error".into()),
                                    model_slug: Some(current.clone()),
                                    model_label: Some(hud_chip_model_label(&current)),
                                    context_tokens: Some(usage.context_tokens),
                                    cached_tokens: Some(usage.cache_read_tokens),
                                    tracked_threads: Some(tracked),
                                    reply_text: Some(format!("Model switch failed: {err}")),
                                    ..HudLiveUpdate::default()
                                });
                            }
                        }
                    }
                    MacHudCommand::StopActiveTurn => {
                        if let Some(stop) = &active_turn_stop {
                            stop.store(true, Ordering::Relaxed);
                        }
                        spawn_oob_stop(&control_client, &host);
                    }
                    MacHudCommand::ResetContext => {
                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(stop) = active_turn_stop.take()
                            && was_running
                        {
                            stop.store(true, Ordering::Relaxed);
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(task) = active_turn_task.take() {
                            let _ = task.await;
                        }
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
                    }
                    MacHudCommand::Quit => {
                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(stop) = active_turn_stop.take()
                            && was_running
                        {
                            stop.store(true, Ordering::Relaxed);
                            spawn_oob_stop(&control_client, &host);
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
    if let Some(task) = active_turn_task {
        let _ = task.await;
    }
    // Dropping `session` terminates any warm `agy` child process cleanly via Drop
    // without wiping persisted `desk_state.json` transient pointers.
    drop(session);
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
        assert_eq!(hud_chip_model_label("gemini-4-carbon"), "Carbon");
        assert_eq!(hud_chip_model_label("gemini-4-neon"), "Neon");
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
}
