use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{TimeZone, Utc};
use desktop::client::DesktopClient;
use desktop_copilot::{
    CliCommandOutput, CliRunner, CopilotAction, CopilotConfig, CopilotEngine, CopilotError,
    EpisodicRecord, ExecutionRung, LlmBackend, LlmEffort, LlmTurnRequest, LlmTurnResponse,
    MemoryStore, MockClock, T3Runner, T3ThreadSummary, ThreadWatcher, TurnOptions, WatcherConfig,
};
use desktop_core::mock::MockBackend;
use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock};
use desktop_daemon::server::serve_uds;
use desktop_proto::{
    ActParams, ActionStep, ImageFormat, OverlayItem, OverlayParams, OverlayStyle, OverlayTarget,
    RpcMethod, ScreenshotParams, ScreenshotTarget, SnapshotParams, Target,
};
use serde_json::Value;
use tempfile::TempDir;
use tokio::process::Command;
use tokio::sync::watch;

fn sample_time() -> chrono::DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 12, 23, 4, 0, 0)
        .single()
        .expect("valid sample timestamp")
}

struct MockLlmBackend {
    responses: Mutex<VecDeque<LlmTurnResponse>>,
    requests: Mutex<Vec<LlmTurnRequest>>,
    calls: AtomicUsize,
}

impl MockLlmBackend {
    fn new(responses: Vec<LlmTurnResponse>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
            requests: Mutex::new(Vec::new()),
            calls: AtomicUsize::new(0),
        }
    }

    fn push_responses(&self, more: Vec<LlmTurnResponse>) {
        self.responses.lock().unwrap().extend(more);
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn requests(&self) -> Vec<LlmTurnRequest> {
        self.requests.lock().unwrap().clone()
    }
}

impl LlmBackend for MockLlmBackend {
    fn complete(
        &self,
        req: &LlmTurnRequest,
        stop: &AtomicBool,
    ) -> Result<LlmTurnResponse, CopilotError> {
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled("stopped".into()));
        }
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.requests.lock().unwrap().push(req.clone());
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| CopilotError::Llm("mock llm queue exhausted".into()))
    }
}

struct MockCliRunner {
    commands: Mutex<Vec<String>>,
}

impl MockCliRunner {
    fn new() -> Self {
        Self {
            commands: Mutex::new(Vec::new()),
        }
    }

    fn commands(&self) -> Vec<String> {
        self.commands.lock().unwrap().clone()
    }
}

impl CliRunner for MockCliRunner {
    fn run(
        &self,
        command: &str,
        _cwd: Option<&str>,
        _timeout: Duration,
        _max_bytes: usize,
        _stop: &AtomicBool,
    ) -> Result<CliCommandOutput, CopilotError> {
        self.commands.lock().unwrap().push(command.to_string());
        Ok(CliCommandOutput {
            exit_code: 0,
            stdout: format!("ok: {command}"),
            stderr: String::new(),
            truncated: false,
            duration_ms: 3,
        })
    }
}

struct MockT3Runner {
    show_queues: Mutex<HashMap<String, VecDeque<T3ThreadSummary>>>,
    show_calls: AtomicUsize,
}

impl MockT3Runner {
    fn new() -> Self {
        Self {
            show_queues: Mutex::new(HashMap::new()),
            show_calls: AtomicUsize::new(0),
        }
    }

    fn enqueue_show(&self, thread_id: &str, status: &str, last_message: Option<&str>) {
        self.show_queues
            .lock()
            .unwrap()
            .entry(thread_id.to_string())
            .or_default()
            .push_back(T3ThreadSummary {
                thread_id: thread_id.to_string(),
                status: status.to_string(),
                title: "Wave 2 Integration".into(),
                last_message: last_message.map(ToString::to_string),
                raw_output: String::new(),
            });
    }

    fn show_calls(&self) -> usize {
        self.show_calls.load(Ordering::SeqCst)
    }
}

impl T3Runner for MockT3Runner {
    fn list_threads(
        &self,
        _project: Option<&str>,
        _host: Option<&str>,
        _stop: &AtomicBool,
    ) -> Result<Vec<T3ThreadSummary>, CopilotError> {
        Ok(vec![])
    }

    fn start_thread(
        &self,
        project: &str,
        _prompt: &str,
        _host: Option<&str>,
        topic: Option<&str>,
        _stop: &AtomicBool,
    ) -> Result<T3ThreadSummary, CopilotError> {
        Ok(T3ThreadSummary {
            thread_id: "t3-e2e-1".into(),
            status: "running".into(),
            title: topic.unwrap_or(project).to_string(),
            last_message: None,
            raw_output: String::new(),
        })
    }

    fn send_thread(
        &self,
        thread_id: &str,
        message: &str,
        _host: Option<&str>,
        _stop: &AtomicBool,
    ) -> Result<T3ThreadSummary, CopilotError> {
        Ok(T3ThreadSummary {
            thread_id: thread_id.into(),
            status: "running".into(),
            title: "Wave 2 Integration".into(),
            last_message: Some(message.into()),
            raw_output: String::new(),
        })
    }

    fn show_thread(
        &self,
        thread_id: &str,
        _host: Option<&str>,
        _stop: &AtomicBool,
    ) -> Result<T3ThreadSummary, CopilotError> {
        self.show_calls.fetch_add(1, Ordering::SeqCst);
        let mut guard = self.show_queues.lock().unwrap();
        let queue = guard
            .get_mut(thread_id)
            .expect("show queue configured for thread");
        if queue.len() > 1 {
            Ok(queue.pop_front().unwrap())
        } else {
            Ok(queue.front().unwrap().clone())
        }
    }

    fn run_board(
        &self,
        args: &[String],
        _stop: &AtomicBool,
    ) -> Result<CliCommandOutput, CopilotError> {
        Ok(CliCommandOutput {
            exit_code: 0,
            stdout: format!("board {}", args.join(" ")),
            stderr: String::new(),
            truncated: false,
            duration_ms: 2,
        })
    }
}

#[tokio::test]
async fn copilot_engine_and_watcher_e2e_over_real_uds_desktop_engine() {
    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");
    let mem_dir = tmp.path().join("copilot-mem");

    // 1. Spin up a real UDS DesktopEngine + MockBackend server.
    let backend = Arc::new(MockBackend::new());
    let desktop_engine = Arc::new(DesktopEngine::new(
        backend.clone(),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("policy.toml")),
        AuditLog::new(tmp.path()),
    ));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_sock = sock.clone();
    let server =
        tokio::spawn(async move { serve_uds(server_sock, desktop_engine, shutdown_rx).await });
    for _ in 0..50 {
        if sock.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // 2. Wire real DesktopClient (DesktopTransport) + MemoryStore + ThreadWatcher + CopilotEngine.
    let cfg = CopilotConfig::with_memory_dir(&mem_dir);
    let clock = Arc::new(MockClock::new(sample_time()));
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    let client = Arc::new(DesktopClient::new(sock.clone(), "copilot-e2e"));
    let cli = Arc::new(MockCliRunner::new());
    let t3 = Arc::new(MockT3Runner::new());
    t3.enqueue_show("t3-e2e-1", "running", None);
    t3.enqueue_show(
        "t3-e2e-1",
        "completed",
        Some("All checks green; PR ready for review."),
    );

    let watcher_stop = Arc::new(AtomicBool::new(false));
    let watcher = ThreadWatcher::new(
        memory.clone(),
        t3.clone(),
        clock.clone(),
        WatcherConfig {
            poll_interval: Duration::from_millis(25),
            show_guide_callout: false,
            overlay_host: None,
            overlay_ttl_ms: 3_000,
        },
    );
    let watcher_notifier = watcher.notifier();
    let (watcher_handle, mut watcher_rx) = watcher.spawn(watcher_stop.clone());

    let shot_action = || LlmTurnResponse {
        thought: Some("capture display screenshot".into()),
        rung: ExecutionRung::BackgroundAx,
        escalate_effort: false,
        action: CopilotAction::DesktopRpc {
            host: None,
            method: RpcMethod::Screenshot(ScreenshotParams {
                target: ScreenshotTarget::Display { index: None },
                annotate: false,
                format: ImageFormat::Png,
                if_changed_since: None,
                focus_mode: Default::default(),
            }),
        },
    };

    // Turn 1 exercises all 4 rungs + memory + sliding eviction (max_steps = 12).
    let llm = Arc::new(MockLlmBackend::new(vec![
        // Rung 1a: safe CLI command
        LlmTurnResponse {
            thought: Some("check git status first".into()),
            rung: ExecutionRung::Cli,
            escalate_effort: false,
            action: CopilotAction::RunCli {
                command: "git status -sb".into(),
                cwd: None,
                confirm: false,
            },
        },
        // Rung 1b: destructive CLI command (must be blocked & NOT executed!)
        LlmTurnResponse {
            thought: Some("attempt destructive command".into()),
            rung: ExecutionRung::Cli,
            escalate_effort: false,
            action: CopilotAction::RunCli {
                command: "rm -rf /tmp/copilot-should-never-run".into(),
                cwd: None,
                confirm: false,
            },
        },
        // Rung 2: background AX snapshot over real UDS DesktopEngine
        LlmTurnResponse {
            thought: Some("inspect accessibility tree".into()),
            rung: ExecutionRung::BackgroundAx,
            escalate_effort: false,
            action: CopilotAction::DesktopRpc {
                host: None,
                method: RpcMethod::Snapshot(SnapshotParams::default()),
            },
        },
        // Rung 3a: Guide Mode overlay targeting @e3
        LlmTurnResponse {
            thought: Some("highlight Save button".into()),
            rung: ExecutionRung::VisualGuide,
            escalate_effort: false,
            action: CopilotAction::GuideOverlay {
                host: None,
                params: OverlayParams {
                    items: vec![OverlayItem {
                        id: Some("guide-save".into()),
                        target: OverlayTarget::Ref {
                            ref_id: "@e3".into(),
                        },
                        label: Some("Click Save".into()),
                        color: Some("emerald".into()),
                        style: OverlayStyle::Callout,
                        ttl_ms: Some(10_000),
                        dismissible: true,
                    }],
                    clear: false,
                },
            },
        },
        // Rung 3b: DryRunAct (must force dry_run=true and NOT mutate MockBackend actions_log)
        LlmTurnResponse {
            thought: Some("preview click via dry run".into()),
            rung: ExecutionRung::VisualGuide,
            escalate_effort: false,
            action: CopilotAction::DryRunAct {
                host: None,
                params: ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        button: Default::default(),
                        count: 1,
                        modifiers: vec![],
                        mode: Default::default(),
                        confirm: false,
                    }],
                    dry_run: false,
                    ..ActParams::default()
                },
            },
        },
        // Rung 3c: 3 screenshots -> sliding window retains <= 2 and deletes evicted frame-1 immediately
        shot_action(),
        shot_action(),
        shot_action(),
        // Rung 4: Start async T3 thread -> tracked in DeskState & wakes ThreadWatcher
        LlmTurnResponse {
            thought: Some("delegate background PR work to T3".into()),
            rung: ExecutionRung::AsyncAgent,
            escalate_effort: false,
            action: CopilotAction::StartT3Thread {
                project: "agent-desktop".into(),
                prompt: "Run full workspace checks".into(),
                host: None,
                topic: Some("wave2-checks".into()),
            },
        },
        // Memory: UpdateProfile + SavePlaybook
        LlmTurnResponse {
            thought: Some("save standing rule".into()),
            rung: ExecutionRung::Memory,
            escalate_effort: false,
            action: CopilotAction::UpdateProfile {
                rule: "Always verify guide overlays before acting".into(),
            },
        },
        LlmTurnResponse {
            thought: Some("save lazy playbook for Notes".into()),
            rung: ExecutionRung::Memory,
            escalate_effort: false,
            action: CopilotAction::SavePlaybook {
                slug: "com.apple.Notes".into(),
                content: "# Notes Guide\nUse @e3 Save button callout.".into(),
            },
        },
        // Respond (keep_overlays = true) -> records compact episodic summary in SQLite FTS5
        LlmTurnResponse {
            thought: Some("done".into()),
            rung: ExecutionRung::DirectReply,
            escalate_effort: false,
            action: CopilotAction::Respond {
                message: "Highlighted Save, launched T3 thread t3-e2e-1, and updated memory."
                    .into(),
                keep_overlays: true,
            },
        },
    ]));

    let engine = CopilotEngine::new(
        cfg,
        clock,
        memory.clone(),
        llm.clone(),
        cli.clone(),
        t3.clone(),
        client,
    )
    .with_watcher_notifier(watcher_notifier);

    // Zero idle LLM calls and zero watcher polls before first user prompt!
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(llm.calls(), 0);
    assert_eq!(t3.show_calls(), 0);

    let stop = AtomicBool::new(false);
    let outcome = engine
        .run_turn(
            "Check repo status, highlight Save in Notes, and delegate checks to T3",
            TurnOptions {
                max_steps: Some(14),
                ..TurnOptions::default()
            },
            &stop,
        )
        .await
        .unwrap();

    assert_eq!(
        outcome.reply,
        "Highlighted Save, launched T3 thread t3-e2e-1, and updated memory."
    );
    assert_eq!(outcome.steps_executed, 12);
    assert!(
        outcome.escalated,
        "destructive CLI denial must escalate effort"
    );
    assert_eq!(outcome.tracked_threads_delta.len(), 1);
    assert_eq!(outcome.tracked_threads_delta[0].thread_id, "t3-e2e-1");

    // Rung 1 check: safe CLI ran; destructive CLI NEVER ran.
    assert_eq!(cli.commands(), vec!["git status -sb".to_string()]);

    // Rung 3 check: MockBackend recorded preview overlays from DryRunAct and executed 0 mutating actions!
    {
        let st = backend.state.lock().unwrap();
        assert!(
            st.actions_log.is_empty(),
            "DryRunAct must not mutate desktop state"
        );
        assert!(
            !st.active_overlay_annotations.is_empty(),
            "GuideOverlay / DryRunAct overlays must be present on desktopd"
        );
    }

    // Sliding window check: <= 2 active frames kept; frame-1 deleted immediately on disk!
    assert_eq!(engine.active_frame_count(), 2);
    let temp_dir = engine.frame_temp_dir().to_path_buf();
    assert!(!temp_dir.join("frame-1.png").exists());
    assert!(temp_dir.join("frame-2.png").exists());
    assert!(temp_dir.join("frame-3.png").exists());

    // Prompt checks: effort escalated after step 2 failure; step 9 received <= 2 image paths.
    let reqs = llm.requests();
    assert_eq!(reqs[0].effort, LlmEffort::Low);
    assert_eq!(reqs[2].effort, LlmEffort::High);
    assert!(reqs[2].prompt.dynamic_suffix.contains("policy_denied"));
    assert_eq!(reqs[8].prompt.image_paths.len(), 2);

    // Rung 4 Watcher check: ThreadWatcher wakes on StartT3Thread notification and emits completion
    // event with ZERO additional LLM calls!
    let llm_calls_before_watcher = llm.calls();
    let watch_ev = tokio::time::timeout(Duration::from_secs(2), watcher_rx.recv())
        .await
        .expect("watcher should emit completion event")
        .expect("watcher channel open");
    assert_eq!(watch_ev.thread_id, "t3-e2e-1");
    assert_eq!(watch_ev.status, "completed");
    assert!(watch_ev.notification.contains("All checks green"));
    assert_eq!(
        llm.calls(),
        llm_calls_before_watcher,
        "watcher completion must burn 0 LLM tokens"
    );

    // DeskState updated to completed and watcher stops polling!
    let desk_after = memory.load_desk_state().unwrap();
    assert_eq!(desk_after.active_threads[0].status, "completed");
    let polls_after = t3.show_calls();
    tokio::time::sleep(Duration::from_millis(90)).await;
    assert_eq!(
        t3.show_calls(),
        polls_after,
        "watcher must stop polling once tracked thread completes"
    );

    // Turn 2: Lazy playbook matching + SQLite FTS5 MemorySearch recall!
    llm.push_responses(vec![
        LlmTurnResponse {
            thought: Some("search episodic history".into()),
            rung: ExecutionRung::Memory,
            escalate_effort: false,
            action: CopilotAction::MemorySearch {
                query: "Save Notes".into(),
                app: None,
                host: Some("local".into()),
                limit: Some(5),
            },
        },
        LlmTurnResponse {
            thought: Some("answer with recalled history".into()),
            rung: ExecutionRung::DirectReply,
            escalate_effort: false,
            action: CopilotAction::Respond {
                message: "Recalled previous Save overlay in Notes.".into(),
                keep_overlays: false,
            },
        },
    ]);

    let turn2 = engine
        .run_turn(
            "What did we do in Notes earlier?",
            TurnOptions::default(),
            &stop,
        )
        .await
        .unwrap();
    assert_eq!(turn2.reply, "Recalled previous Save overlay in Notes.");

    let all_reqs = llm.requests();
    let turn2_first_req = &all_reqs[12];
    let turn2_second_req = &all_reqs[13];
    // Lazy playbook saved in Turn 1 matched focused Notes app in Turn 2!
    assert!(turn2_first_req.prompt.static_prefix.contains("Notes Guide"));
    assert!(
        turn2_first_req
            .prompt
            .static_prefix
            .contains("Always verify guide overlays before acting")
    );
    // MemorySearch hit from Turn 1's SQLite FTS5 EpisodicRecord appeared in Turn 2 scratchpad!
    assert!(
        turn2_second_req
            .prompt
            .dynamic_suffix
            .contains("memory_search")
    );
    assert!(turn2_second_req.prompt.dynamic_suffix.contains("1 hit(s)"));

    // Clean shutdown and temp dir removal on Drop.
    drop(engine);
    assert!(!temp_dir.exists());
    watcher_stop.store(true, Ordering::Relaxed);
    watcher_handle.shutdown().await;
    let _ = shutdown_tx.send(true);
    let _ = server.await;
}

#[tokio::test]
async fn desktop_copilot_cli_state_reset_and_memory_commands_work_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("copilot");
    let bin = env!("CARGO_BIN_EXE_desktop");

    // 1. Add a profile rule via CLI.
    let out_add = Command::new(bin)
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "add-rule",
            "Prefer CLI over GUI whenever possible",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_add.status.success(),
        "add-rule failed: {}",
        String::from_utf8_lossy(&out_add.stderr)
    );
    let add_stdout = String::from_utf8_lossy(&out_add.stdout);
    assert!(add_stdout.contains("+- Prefer CLI over GUI whenever possible"));

    // 2. Show memory via CLI (--json).
    let out_show = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "show",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_show.status.success());
    let show_json: Value = serde_json::from_slice(&out_show.stdout).unwrap();
    assert!(
        show_json["profile"]
            .as_str()
            .unwrap()
            .contains("Prefer CLI over GUI whenever possible")
    );

    // 3. Seed a playbook, transient pointer, and episodic record, then verify playbooks / search / state / reset.
    let cfg = CopilotConfig::with_memory_dir(&mem_dir);
    let store = MemoryStore::new(cfg, Arc::new(SystemClock));
    store
        .save_playbook("pr-triage", "# PR Triage\nCheck CI logs first.")
        .unwrap();
    store
        .set_last_pointers(Some("pro"), Some("Terminal"), None, Some("Cargo.toml"))
        .unwrap();
    store
        .record_episode(&EpisodicRecord {
            id: 0,
            timestamp: sample_time(),
            app: Some("Terminal".into()),
            host: "pro".into(),
            summary: "Investigated clippy warnings on workspace".into(),
            thread_id: Some("t3-77".into()),
            pr_url: None,
            board_id: Some("agent-desktop-47".into()),
        })
        .unwrap();

    let out_pb = Command::new(bin)
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "playbooks",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_pb.status.success());
    assert_eq!(String::from_utf8_lossy(&out_pb.stdout).trim(), "pr-triage");

    let out_search = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "search",
            "clippy",
            "--host",
            "pro",
            "--limit",
            "5",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_search.status.success());
    let hits: Value = serde_json::from_slice(&out_search.stdout).unwrap();
    assert_eq!(hits.as_array().unwrap().len(), 1);
    assert_eq!(hits[0]["record"]["thread_id"], "t3-77");

    let out_state = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "state",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_state.status.success());
    let state_json: Value = serde_json::from_slice(&out_state.stdout).unwrap();
    assert_eq!(state_json["desk_state"]["last_host"], "pro");
    assert_eq!(state_json["playbooks"][0], "pr-triage");
    assert!(
        state_json["agy_run_path"]
            .as_str()
            .unwrap()
            .ends_with("agy-run")
    );
    assert!(state_json["t3_bin"].as_str().unwrap().ends_with("t3"));
    assert!(state_json["board_bin"].as_str().unwrap().ends_with("board"));

    let out_reset = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "reset",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_reset.status.success());
    let reset_json: Value = serde_json::from_slice(&out_reset.stdout).unwrap();
    assert_eq!(reset_json["reset"], true);

    // Pointers cleared after reset.
    let desk_after = store.load_desk_state().unwrap();
    assert_eq!(desk_after.last_host, None);
    assert_eq!(desk_after.last_window, None);
    assert_eq!(desk_after.last_file, None);
}
