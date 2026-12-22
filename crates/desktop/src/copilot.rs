//! Tier 2 `desktop copilot` CLI handlers, [`DesktopTransport`] adapter for
//! [`DesktopClient`], and the native macOS HUD + zero-token [`ThreadWatcher`]
//! runtime coordinator.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use desktop_copilot::{
    AgyRunBackend, CopilotConfig, CopilotEngine, DesktopCallFuture, DesktopTransport,
    LocalCliRunner, LocalT3Runner, MemoryStore, SystemClock, TurnOptions,
};
use desktop_proto::RpcMethod;
use serde::Serialize;

use crate::client::DesktopClient;

impl DesktopTransport for DesktopClient {
    fn call<'a>(&'a self, host: Option<&'a str>, method: RpcMethod) -> DesktopCallFuture<'a> {
        Box::pin(async move { DesktopClient::call(self, host, method).await })
    }
}

/// Build and validate a [`CopilotConfig`], optionally re-rooted to `memory_dir`.
pub fn build_copilot_config(memory_dir: Option<PathBuf>) -> Result<CopilotConfig> {
    let cfg = match memory_dir {
        Some(dir) => CopilotConfig::with_memory_dir(dir),
        None => CopilotConfig::default(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Execute a single `desktop copilot ask <PROMPT>` turn using the production
/// `AgyRunBackend`, `LocalCliRunner`, `LocalT3Runner`, and `DesktopClient`.
pub async fn run_ask(
    client: Arc<DesktopClient>,
    cfg: CopilotConfig,
    prompt: String,
    opts: TurnOptions,
    json_out: bool,
) -> Result<()> {
    let clock = Arc::new(SystemClock);
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    let llm = Arc::new(AgyRunBackend::from_config(&cfg));
    let cli = Arc::new(LocalCliRunner::from_config(&cfg));
    let t3 = Arc::new(LocalT3Runner::from_config(&cfg));
    let engine = CopilotEngine::new(cfg, clock, memory, llm, cli, t3, client);

    let stop = Arc::new(AtomicBool::new(false));
    let stop_sig = Arc::clone(&stop);
    let ctrlc_handle = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            stop_sig.store(true, Ordering::Relaxed);
        }
    });

    let outcome = engine.run_turn(&prompt, opts, &stop).await;
    ctrlc_handle.abort();
    let outcome = outcome?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
    } else {
        println!("{}", outcome.reply);
        let rungs: Vec<&str> = outcome.rungs_used.iter().map(|r| r.as_str()).collect();
        eprintln!(
            "[copilot: {} step(s), rungs={}, ~{} tokens{}]",
            outcome.steps_executed,
            if rungs.is_empty() {
                "none".to_string()
            } else {
                rungs.join(",")
            },
            outcome.budget.total_tokens,
            if outcome.escalated { ", escalated" } else { "" },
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
    agy_run_path: PathBuf,
    t3_bin: PathBuf,
    board_bin: PathBuf,
    playbooks: Vec<String>,
    desk_state: desktop_copilot::DeskState,
}

/// Inspect persistent `DeskState`, active tracked threads, rolling recent actions,
/// transient pointers, and copilot memory paths.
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
            agy_run_path: cfg.agy_run_path.clone(),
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
        "binaries:   agy-run={} t3={} board={}",
        cfg.agy_run_path.display(),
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
/// bridged to a background multi-thread Tokio runtime executing [`CopilotEngine`]
/// and the zero-token [`desktop_copilot::ThreadWatcher`].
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
        ready_hint: ready_hint.clone(),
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
                socket, fleet, cfg, host, ready_hint, worker_hud, cmd_rx, wid_rx,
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
    ready_hint: String,
    hud: desktop_macos::hud::HudHandle,
    cmd_rx: std::sync::mpsc::Receiver<desktop_macos::hud::HudCommand>,
    mut wid_rx: tokio::sync::mpsc::UnboundedReceiver<Option<u32>>,
) {
    use desktop_copilot::{
        CopilotError, ThreadWatcher, WatcherConfig, count_active_tracked_threads,
    };
    use desktop_macos::hud::{HudCommand as MacHudCommand, HudStatusUpdate};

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
    let llm = Arc::new(AgyRunBackend::from_config(&cfg));
    let cli = Arc::new(LocalCliRunner::from_config(&cfg));
    let t3 = Arc::new(LocalT3Runner::from_config(&cfg));

    let watcher_stop = Arc::new(AtomicBool::new(false));
    let watcher = ThreadWatcher::new(
        memory.clone(),
        t3.clone(),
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

    let engine = Arc::new(
        CopilotEngine::new(cfg, clock, memory.clone(), llm, cli, t3, client.clone())
            .with_watcher_notifier(watcher_notifier),
    );

    // Publish initial `Idle · 0 tokens` status.
    let initial_tracked = memory
        .load_desk_state()
        .map(|s| count_active_tracked_threads(&s.active_threads))
        .unwrap_or(0);
    hud.set_status(HudStatusUpdate {
        working: false,
        phase_label: Some("Idle".into()),
        rung_hint: Some(ready_hint.clone()),
        token_count: 0,
        tracked_threads: initial_tracked,
        reply_text: None,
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
                        if let Some(prev_stop) = active_turn_stop.take() {
                            prev_stop.store(true, Ordering::Relaxed);
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(prev_task) = active_turn_task.take() {
                            let _ = prev_task.await;
                        }

                        let turn_stop = Arc::new(AtomicBool::new(false));
                        active_turn_stop = Some(turn_stop.clone());

                        let tracked_now = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        hud.set_status(HudStatusUpdate {
                            working: true,
                            phase_label: Some("Thinking...".into()),
                            rung_hint: Some("Gemini 4 Neon".into()),
                            token_count: 0,
                            tracked_threads: tracked_now,
                            reply_text: None,
                        });

                        let engine_ref = Arc::clone(&engine);
                        let memory_ref = Arc::clone(&memory);
                        let hud_ref = hud.clone();
                        let host_ref = host.clone();
                        let ready_ref = ready_hint.clone();
                        let step_hud = hud.clone();
                        let step_mem = Arc::clone(&memory);

                        let opts = TurnOptions {
                            host: Some(host_ref),
                            on_step: Some(Arc::new(move |prog| {
                                let tracked = step_mem
                                    .load_desk_state()
                                    .map(|s| count_active_tracked_threads(&s.active_threads))
                                    .unwrap_or(0);
                                step_hud.set_status(HudStatusUpdate {
                                    working: true,
                                    phase_label: Some(format!("Step {} · {}", prog.step, prog.rung)),
                                    rung_hint: Some(prog.effort.as_str().to_string()),
                                    token_count: 0,
                                    tracked_threads: tracked,
                                    reply_text: None,
                                });
                            })),
                            ..TurnOptions::default()
                        };

                        active_turn_task = Some(tokio::spawn(async move {
                            let res = engine_ref.run_turn(&prompt, opts, &turn_stop).await;
                            let tracked = memory_ref
                                .load_desk_state()
                                .map(|s| count_active_tracked_threads(&s.active_threads))
                                .unwrap_or(0);
                            match res {
                                Ok(outcome) => {
                                    hud_ref.set_status(HudStatusUpdate {
                                        working: false,
                                        phase_label: Some("Idle".into()),
                                        rung_hint: Some(ready_ref),
                                        token_count: outcome.budget.total_tokens as u64,
                                        tracked_threads: tracked,
                                        reply_text: Some(outcome.reply),
                                    });
                                }
                                Err(CopilotError::Cancelled(_)) => {
                                    hud_ref.set_status(HudStatusUpdate {
                                        working: false,
                                        phase_label: Some("Idle".into()),
                                        rung_hint: Some(ready_ref),
                                        token_count: 0,
                                        tracked_threads: tracked,
                                        reply_text: Some("Stopped.".into()),
                                    });
                                }
                                Err(err) => {
                                    hud_ref.set_status(HudStatusUpdate {
                                        working: false,
                                        phase_label: Some("Idle".into()),
                                        rung_hint: Some(ready_ref),
                                        token_count: 0,
                                        tracked_threads: tracked,
                                        reply_text: Some(format!("Error: {err}")),
                                    });
                                }
                            }
                        }));
                    }
                    MacHudCommand::SelectModel(_) => {}
                    MacHudCommand::StopActiveTurn => {
                        if let Some(stop) = &active_turn_stop {
                            stop.store(true, Ordering::Relaxed);
                        }
                        spawn_oob_stop(&control_client, &host);
                    }
                    MacHudCommand::ResetContext => {
                        if let Some(stop) = active_turn_stop.take() {
                            stop.store(true, Ordering::Relaxed);
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(task) = active_turn_task.take() {
                            let _ = task.await;
                        }
                        let _ = engine.reset();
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
                        let tracked = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        hud.set_status(HudStatusUpdate {
                            working: false,
                            phase_label: Some("Idle".into()),
                            rung_hint: Some(ready_hint.clone()),
                            token_count: 0,
                            tracked_threads: tracked,
                            reply_text: Some(String::new()),
                        });
                    }
                    MacHudCommand::Quit => {
                        if let Some(stop) = active_turn_stop.take() {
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
                // Zero LLM tokens: show non-blocking HUD toast and update tracked thread badge.
                let tracked = memory
                    .load_desk_state()
                    .map(|s| count_active_tracked_threads(&s.active_threads))
                    .unwrap_or(0);
                let is_working = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                if !is_working {
                    hud.set_status(HudStatusUpdate {
                        working: false,
                        phase_label: Some("Idle".into()),
                        rung_hint: Some(ready_hint.clone()),
                        token_count: 0,
                        tracked_threads: tracked,
                        reply_text: None,
                    });
                }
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
    fn build_copilot_config_uses_custom_memory_dir() {
        let cfg = build_copilot_config(Some(PathBuf::from("/tmp/example-copilot-cli"))).unwrap();
        assert_eq!(cfg.memory_dir, PathBuf::from("/tmp/example-copilot-cli"));
        assert_eq!(
            cfg.profile_path,
            PathBuf::from("/tmp/example-copilot-cli/profile.md")
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn parse_hud_hotkey_maps_modifiers_and_space() {
        let hk = parse_hud_hotkey("option+space").unwrap();
        assert_eq!(hk.key_code, desktop_macos::hud::KEY_CODE_SPACE);
        assert!(hk.option);
        assert!(!hk.command);
        assert!(!hk.control);
        assert!(!hk.shift);

        let hk2 = parse_hud_hotkey("cmd+shift+space").unwrap();
        assert_eq!(hk2.key_code, desktop_macos::hud::KEY_CODE_SPACE);
        assert!(hk2.command);
        assert!(hk2.shift);
        assert!(!hk2.option);

        assert!(parse_hud_hotkey("hyper+space").is_err());
    }
}
