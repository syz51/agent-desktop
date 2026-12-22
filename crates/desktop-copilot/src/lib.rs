#![forbid(unsafe_code)]

//! Tier 2 always-on OS collaborator (`desktop-copilot`).
//!
//! This crate owns the shared domain types, configuration, error contract, and
//! mockable trait boundaries consumed by the memory, sliding context, 4-rung
//! router, watcher/engine, and platform HUD modules.

pub mod agy_session;
pub mod context;
pub mod engine;
pub mod memory;
pub mod router;
pub mod types;
pub mod watcher;

pub use agy_session::{
    AgyStreamSession, DEFAULT_STREAM_TURN_TIMEOUT_MS, SessionUsage, StreamEventCallback,
    StreamTurnEvent, StreamTurnOptions, StreamTurnOutcome, build_agy_stream_args,
    format_tool_activity_line,
};
pub use context::{
    DEFAULT_SYSTEM_PROMPT, PromptBuilder, SlidingVisualWindow, TurnScratchEntry,
    estimate_text_tokens,
};
#[cfg(any(test, feature = "testing"))]
pub use desktop_core::clock::MockClock;
pub use desktop_core::{Clock, SystemClock};
pub use engine::{
    ConfirmCallback, CopilotEngine, DEFAULT_LLM_TIMEOUT_MS, DesktopCallFuture, DesktopTransport,
    StepCallback, StepProgress, TurnOptions,
};
pub use memory::{MemoryStore, ProfileUpdate};
pub use router::{
    AgyRunBackend, EffortPolicy, LocalCliRunner, LocalT3Runner, copilot_response_json_schema,
    is_destructive_cli_command, truncate_head_tail,
};
pub use types::{
    ActionLogEntry, COPILOT_MODEL_CHOICES, CliCommandOutput, CliRunner, CopilotAction,
    CopilotConfig, CopilotError, CopilotTurnOutcome, DEFAULT_AUTO_RESET_CONTEXT_TOKENS,
    DEFAULT_CLI_MAX_OUTPUT_BYTES, DEFAULT_CLI_TIMEOUT_SECS, DEFAULT_COPILOT_MODEL, DEFAULT_HOST,
    DEFAULT_HOTKEY, DEFAULT_IDLE_RESET_SECS, DEFAULT_MAX_ACTION_LOG, DEFAULT_MAX_STEPS_PER_TURN,
    DEFAULT_MAX_VISUAL_FRAMES, DEFAULT_SMART_COPILOT_MODEL, DeskState, EpisodicRecord,
    ExecutionRung, HudBridge, HudCommand, HudStatus, LlmBackend, LlmEffort, LlmTurnRequest,
    LlmTurnResponse, LoadedPlaybook, MIN_AUTO_RESET_CONTEXT_TOKENS, MemoryBundle, MemorySearchHit,
    SlidingPrompt, T3Runner, T3ThreadSummary, TokenBudgetEstimate, TrackedThread, VisualFrameRef,
    display_model_name, resolve_executable,
};
pub use watcher::{
    DEFAULT_WATCHER_OVERLAY_TTL_MS, DEFAULT_WATCHER_POLL_INTERVAL_SECS, ThreadWatcher,
    ThreadWatcherHandle, WatcherConfig, WatcherEvent, WatcherNotifier,
    count_active_tracked_threads, format_watcher_notification, is_active_pollable_thread,
    is_attention_status,
};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use chrono::{TimeZone, Utc};
    use desktop_proto::{
        ActParams, ActionStep, ErrorCode, OverlayItem, OverlayParams, OverlayTarget, RpcError,
        RpcMethod, SnapshotParams, Target,
    };

    use super::*;

    fn sample_time() -> chrono::DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 23, 1, 30, 0)
            .single()
            .expect("valid sample timestamp")
    }

    #[test]
    fn config_defaults_and_validation() {
        let cfg = CopilotConfig::default();
        assert_eq!(cfg.idle_reset_secs, 600);
        assert_eq!(cfg.max_visual_frames, 2);
        assert_eq!(cfg.max_action_log, 10);
        assert_eq!(cfg.max_steps_per_turn, 8);
        assert_eq!(cfg.default_effort, LlmEffort::Low);
        assert_eq!(cfg.default_host, "local");
        assert_eq!(cfg.hotkey.as_deref(), Some(DEFAULT_HOTKEY));
        assert_eq!(cfg.cli_timeout_secs, 30);
        assert_eq!(cfg.cli_max_output_bytes, 16_384);
        assert!(cfg.profile_path.ends_with("copilot/profile.md"));
        assert!(cfg.playbooks_dir.ends_with("copilot/playbooks"));
        assert!(cfg.desk_state_path.ends_with("copilot/desk_state.json"));
        assert!(cfg.history_db_path.ends_with("copilot/history.db"));
        assert_eq!(cfg.agy_bin.file_name(), Some(std::ffi::OsStr::new("agy")));
        assert_eq!(
            cfg.agy_run_path.file_name(),
            Some(std::ffi::OsStr::new("agy-run"))
        );
        assert_eq!(cfg.model, DEFAULT_COPILOT_MODEL);
        assert_eq!(cfg.smart_model, DEFAULT_SMART_COPILOT_MODEL);
        assert_eq!(
            cfg.auto_reset_context_tokens,
            DEFAULT_AUTO_RESET_CONTEXT_TOKENS
        );
        assert_eq!(cfg.t3_bin.file_name(), Some(std::ffi::OsStr::new("t3")));
        assert_eq!(
            cfg.board_bin.file_name(),
            Some(std::ffi::OsStr::new("board"))
        );
        assert_eq!(cfg.idle_reset_duration(), Duration::from_secs(600));
        assert_eq!(cfg.cli_timeout(), Duration::from_secs(30));
        cfg.validate().expect("default config must be valid");

        let json = serde_json::to_string(&cfg).expect("serialize default config");
        let parsed: CopilotConfig =
            serde_json::from_str(&json).expect("deserialize default config");
        assert_eq!(parsed, cfg);

        // Partial JSON fills defaults and re-roots memory paths when memory_dir is set.
        let partial: CopilotConfig = serde_json::from_str(
            r#"{"memory_dir":"/tmp/isolated-copilot","default_host":"workstation","hotkey":null}"#,
        )
        .expect("deserialize partial config");
        assert_eq!(partial.memory_dir, PathBuf::from("/tmp/isolated-copilot"));
        assert_eq!(
            partial.profile_path,
            PathBuf::from("/tmp/isolated-copilot/profile.md")
        );
        assert_eq!(
            partial.playbooks_dir,
            PathBuf::from("/tmp/isolated-copilot/playbooks")
        );
        assert_eq!(
            partial.desk_state_path,
            PathBuf::from("/tmp/isolated-copilot/desk_state.json")
        );
        assert_eq!(
            partial.history_db_path,
            PathBuf::from("/tmp/isolated-copilot/history.db")
        );
        assert_eq!(partial.default_host, "workstation");
        assert_eq!(partial.hotkey, None);
        assert_eq!(partial.idle_reset_secs, DEFAULT_IDLE_RESET_SECS);
        assert_eq!(partial.model, DEFAULT_COPILOT_MODEL);
        assert_eq!(partial.smart_model, DEFAULT_SMART_COPILOT_MODEL);
        assert_eq!(
            partial.auto_reset_context_tokens,
            DEFAULT_AUTO_RESET_CONTEXT_TOKENS
        );
        assert_eq!(
            partial.agy_bin.file_name(),
            Some(std::ffi::OsStr::new("agy"))
        );
        let partial_roundtrip: CopilotConfig = serde_json::from_str(
            &serde_json::to_string(&partial).expect("serialize partial config"),
        )
        .expect("round-trip partial config");
        assert_eq!(partial_roundtrip, partial);

        // Explicit derived-path override wins over memory_dir derivation.
        let custom_profile: CopilotConfig = serde_json::from_str(
            r#"{"memory_dir":"/tmp/isolated-copilot","profile_path":"/tmp/custom-profile.md"}"#,
        )
        .expect("deserialize custom profile override");
        assert_eq!(
            custom_profile.profile_path,
            PathBuf::from("/tmp/custom-profile.md")
        );
        assert_eq!(
            custom_profile.history_db_path,
            PathBuf::from("/tmp/isolated-copilot/history.db")
        );
    }

    #[test]
    fn config_with_memory_dir_and_validation_rejects_bad_values() {
        let cfg = CopilotConfig::with_memory_dir("/tmp/example-copilot");
        assert_eq!(cfg.memory_dir, PathBuf::from("/tmp/example-copilot"));
        assert_eq!(
            cfg.profile_path,
            PathBuf::from("/tmp/example-copilot/profile.md")
        );
        assert_eq!(
            cfg.playbooks_dir,
            PathBuf::from("/tmp/example-copilot/playbooks")
        );
        assert_eq!(
            cfg.desk_state_path,
            PathBuf::from("/tmp/example-copilot/desk_state.json")
        );
        assert_eq!(
            cfg.history_db_path,
            PathBuf::from("/tmp/example-copilot/history.db")
        );
        cfg.validate().expect("custom memory_dir config valid");

        let mut bad = cfg.clone();
        bad.idle_reset_secs = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.max_visual_frames = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.max_steps_per_turn = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.default_host = "   ".into();
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.hotkey = Some("  ".into());
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.hotkey = Some("cmd+".into());
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.hotkey = Some("hyper+space".into());
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.history_db_path = PathBuf::new();
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.agy_bin = PathBuf::from("   ");
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.model = "   ".into();
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.model = "claude-sonnet".into();
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.smart_model = "gpt-4o".into();
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.auto_reset_context_tokens = 7_999;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.agy_run_path = PathBuf::from("   ");
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.cli_timeout_secs = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg;
        bad.cli_max_output_bytes = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));
    }

    #[test]
    fn dry_run_act_always_forces_dry_run_true_on_deserialization() {
        let omitted: CopilotAction = serde_json::from_str(
            r#"{"kind":"dry_run_act","params":{"steps":[{"op":"click","ref":"@e1"}]}}"#,
        )
        .expect("deserialize DryRunAct with omitted dry_run");
        match omitted {
            CopilotAction::DryRunAct { params, .. } => assert!(params.dry_run),
            other => panic!("expected DryRunAct, got {other:?}"),
        }

        let explicit_false: CopilotAction = serde_json::from_str(
            r#"{"kind":"dry_run_act","params":{"steps":[{"op":"click","ref":"@e1"}],"dry_run":false}}"#,
        )
        .expect("deserialize DryRunAct with dry_run=false");
        match explicit_false {
            CopilotAction::DryRunAct { params, .. } => assert!(params.dry_run),
            other => panic!("expected DryRunAct, got {other:?}"),
        }
    }

    #[test]
    fn rpc_error_conversion_preserves_stop_policy_and_input_variants() {
        assert!(matches!(
            CopilotError::from(RpcError::new(ErrorCode::StoppedByUser, "double esc")),
            CopilotError::Cancelled(_)
        ));
        assert!(matches!(
            CopilotError::from(RpcError::new(ErrorCode::PausedByUser, "paused")),
            CopilotError::Cancelled(_)
        ));
        assert!(matches!(
            CopilotError::from(RpcError::new(ErrorCode::PolicyDenied, "not allowed")),
            CopilotError::PolicyDenied(_)
        ));
        assert!(matches!(
            CopilotError::from(RpcError::new(ErrorCode::InvalidInput, "bad ref")),
            CopilotError::InvalidInput(_)
        ));
        assert!(matches!(
            CopilotError::from(RpcError::new(ErrorCode::BackendError, "ax failed")),
            CopilotError::Desktop(_)
        ));
    }

    #[test]
    fn copilot_action_all_variants_serde_roundtrip() {
        let actions: Vec<(CopilotAction, &str, ExecutionRung)> = vec![
            (
                CopilotAction::RunCli {
                    command: "git status -sb".into(),
                    cwd: Some("/tmp/repo".into()),
                    confirm: true,
                },
                "run_cli",
                ExecutionRung::Cli,
            ),
            (
                CopilotAction::DesktopRpc {
                    host: Some("local".into()),
                    method: RpcMethod::Snapshot(SnapshotParams {
                        app: Some("Notes".into()),
                        ..SnapshotParams::default()
                    }),
                },
                "desktop_rpc",
                ExecutionRung::BackgroundAx,
            ),
            (
                CopilotAction::GuideOverlay {
                    host: None,
                    params: OverlayParams {
                        items: vec![OverlayItem {
                            id: Some("step-1".into()),
                            target: OverlayTarget::Ref {
                                ref_id: "@e1".into(),
                            },
                            label: Some("Click Save".into()),
                            color: Some("emerald".into()),
                            style: Default::default(),
                            ttl_ms: Some(5_000),
                            dismissible: true,
                        }],
                        clear: false,
                    },
                },
                "guide_overlay",
                ExecutionRung::VisualGuide,
            ),
            (
                CopilotAction::DryRunAct {
                    host: Some("local".into()),
                    params: ActParams {
                        steps: vec![ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e1".into(),
                            },
                            button: Default::default(),
                            count: 1,
                            modifiers: vec![],
                            mode: Default::default(),
                            confirm: false,
                        }],
                        dry_run: true,
                        ..ActParams::default()
                    },
                },
                "dry_run_act",
                ExecutionRung::VisualGuide,
            ),
            (
                CopilotAction::StartT3Thread {
                    project: "agent-desktop".into(),
                    prompt: "Implement memory store".into(),
                    host: Some("local".into()),
                    topic: Some("memory".into()),
                },
                "start_t3_thread",
                ExecutionRung::AsyncAgent,
            ),
            (
                CopilotAction::SendT3Thread {
                    thread_id: "thread-001".into(),
                    message: "Please add an FTS5 test".into(),
                    host: None,
                },
                "send_t3_thread",
                ExecutionRung::AsyncAgent,
            ),
            (
                CopilotAction::CheckT3Thread {
                    thread_id: "thread-001".into(),
                    host: Some("peer-a".into()),
                },
                "check_t3_thread",
                ExecutionRung::AsyncAgent,
            ),
            (
                CopilotAction::ListT3Threads {
                    project: Some("agent-desktop".into()),
                    host: None,
                },
                "list_t3_threads",
                ExecutionRung::AsyncAgent,
            ),
            (
                CopilotAction::BoardCommand {
                    args: vec!["list".into(), "--ready".into()],
                },
                "board_command",
                ExecutionRung::Cli,
            ),
            (
                CopilotAction::UpdateProfile {
                    rule: "Prefer Guide Mode over clicking in browsers".into(),
                },
                "update_profile",
                ExecutionRung::Memory,
            ),
            (
                CopilotAction::SavePlaybook {
                    slug: "pr-triage".into(),
                    content: "# PR Triage\nCheck CI before reviewing.".into(),
                },
                "save_playbook",
                ExecutionRung::Memory,
            ),
            (
                CopilotAction::MemorySearch {
                    query: "overlay clamp".into(),
                    app: Some("Xcode".into()),
                    host: Some("local".into()),
                    limit: Some(5),
                },
                "memory_search",
                ExecutionRung::Memory,
            ),
            (
                CopilotAction::Respond {
                    message: "Highlighted the Export button for you.".into(),
                    keep_overlays: true,
                },
                "respond",
                ExecutionRung::DirectReply,
            ),
        ];

        assert_eq!(actions.len(), 13);
        for (action, expected_kind, expected_rung) in actions {
            assert_eq!(action.default_rung(), expected_rung);
            let value = serde_json::to_value(&action).expect("serialize action");
            assert_eq!(value["kind"], expected_kind);
            let decoded: CopilotAction = serde_json::from_value(value).expect("deserialize action");
            assert_eq!(decoded, action);
        }
    }

    #[test]
    fn memory_context_router_and_hud_types_roundtrip() {
        let now = sample_time();

        let thread = TrackedThread {
            thread_id: "t3-demo-1".into(),
            host: "local".into(),
            project: "agent-desktop".into(),
            topic: "copilot scaffold".into(),
            status: "running".into(),
            updated_at: now,
        };
        let bundle = MemoryBundle {
            profile: "Use concise answers.".into(),
            playbooks: vec![LoadedPlaybook {
                slug: "ci-check".into(),
                trigger: "ci failed".into(),
                content: "Inspect failing workflow logs first.".into(),
            }],
            desk_state: DeskState {
                active_threads: vec![thread.clone()],
                recent_actions: vec![ActionLogEntry {
                    timestamp: now,
                    rung: ExecutionRung::Cli,
                    summary: "git status".into(),
                    ok: true,
                }],
                last_host: Some("local".into()),
                last_window: Some("Terminal".into()),
                last_pr: Some("https://github.com/example/repo/pull/1".into()),
                last_file: Some("Cargo.toml".into()),
                updated_at: Some(now),
            },
        };
        let bundle_rt: MemoryBundle =
            serde_json::from_str(&serde_json::to_string(&bundle).expect("serialize memory bundle"))
                .expect("deserialize memory bundle");
        assert_eq!(bundle_rt, bundle);

        let hit = MemorySearchHit {
            record: EpisodicRecord {
                id: 7,
                timestamp: now,
                app: Some("Terminal".into()),
                host: "local".into(),
                summary: "Ran cargo test --workspace".into(),
                thread_id: Some("t3-demo-1".into()),
                pr_url: None,
                board_id: Some("agent-desktop-42".into()),
            },
            rank: -1.25,
        };
        let hit_rt: MemorySearchHit =
            serde_json::from_str(&serde_json::to_string(&hit).expect("serialize search hit"))
                .expect("deserialize search hit");
        assert_eq!(hit_rt, hit);

        let frame = VisualFrameRef {
            id: "frame-001".into(),
            captured_at: now,
            host: "local".into(),
            app: "Browser".into(),
            window_title: "Example Docs".into(),
            image_path: PathBuf::from("/tmp/frame-001.png"),
            snapshot_text: Some("@e1 button \"Submit\"".into()),
            estimated_vision_tokens: 765,
        };
        let frame_rt: VisualFrameRef =
            serde_json::from_str(&serde_json::to_string(&frame).expect("serialize frame"))
                .expect("deserialize frame");
        assert_eq!(frame_rt, frame);

        let budget = TokenBudgetEstimate::from_parts(1_200, 450, 765);
        assert_eq!(budget.total_tokens, 2_415);

        let req = LlmTurnRequest {
            prompt: SlidingPrompt {
                static_prefix: "System prompt".into(),
                dynamic_suffix: "User asked a question".into(),
                image_paths: vec![frame.image_path],
                budget,
            },
            effort: LlmEffort::Low.escalate(),
            timeout_ms: 15_000,
        };
        assert_eq!(req.effort, LlmEffort::Medium);
        assert_eq!(req.effort.escalate(), LlmEffort::High);
        assert_eq!(LlmEffort::High.escalate(), LlmEffort::High);
        let req_rt: LlmTurnRequest =
            serde_json::from_str(&serde_json::to_string(&req).expect("serialize llm request"))
                .expect("deserialize llm request");
        assert_eq!(req_rt, req);

        let resp = LlmTurnResponse {
            thought: Some("Direct reply is enough.".into()),
            rung: ExecutionRung::DirectReply,
            escalate_effort: false,
            action: CopilotAction::Respond {
                message: "Ready.".into(),
                keep_overlays: false,
            },
        };
        let resp_rt: LlmTurnResponse =
            serde_json::from_str(&serde_json::to_string(&resp).expect("serialize llm response"))
                .expect("deserialize llm response");
        assert_eq!(resp_rt, resp);

        let outcome = CopilotTurnOutcome {
            reply: "Ready.".into(),
            steps_executed: 1,
            rungs_used: vec![ExecutionRung::DirectReply],
            escalated: false,
            budget,
            tracked_threads_delta: vec![thread],
        };
        let outcome_rt: CopilotTurnOutcome =
            serde_json::from_str(&serde_json::to_string(&outcome).expect("serialize turn outcome"))
                .expect("deserialize turn outcome");
        assert_eq!(outcome_rt, outcome);

        let hud_cmd = HudCommand::SubmitPrompt {
            text: "Check CI".into(),
            host: Some("local".into()),
        };
        let hud_cmd_rt: HudCommand =
            serde_json::from_str(&serde_json::to_string(&hud_cmd).expect("serialize hud cmd"))
                .expect("deserialize hud cmd");
        assert_eq!(hud_cmd_rt, hud_cmd);

        let hud_status = HudStatus::Thinking {
            rung: Some(ExecutionRung::Cli),
            effort: LlmEffort::Low,
            detail: Some("Inspecting workspace".into()),
        };
        let hud_status_rt: HudStatus = serde_json::from_str(
            &serde_json::to_string(&hud_status).expect("serialize hud status"),
        )
        .expect("deserialize hud status");
        assert_eq!(hud_status_rt, hud_status);
    }

    #[test]
    fn rusqlite_bundled_fts5_virtual_table_works() {
        let conn = rusqlite::Connection::open_in_memory().expect("open in-memory sqlite");
        conn.execute_batch(
            "CREATE VIRTUAL TABLE episodic_fts USING fts5(
                summary,
                app,
                host
            );",
        )
        .expect("create FTS5 virtual table");

        conn.execute(
            "INSERT INTO episodic_fts (summary, app, host) VALUES (?1, ?2, ?3)",
            (
                "Highlighted export dialog using Guide Mode overlay",
                "Keynote",
                "local",
            ),
        )
        .expect("insert first row");
        conn.execute(
            "INSERT INTO episodic_fts (summary, app, host) VALUES (?1, ?2, ?3)",
            (
                "Checked cargo clippy workspace warnings",
                "Terminal",
                "local",
            ),
        )
        .expect("insert second row");

        let mut stmt = conn
            .prepare(
                "SELECT summary, bm25(episodic_fts) AS rank
                 FROM episodic_fts
                 WHERE episodic_fts MATCH ?1
                 ORDER BY rank",
            )
            .expect("prepare FTS5 query");
        let rows: Vec<(String, f64)> = stmt
            .query_map(["guide AND overlay"], |row| Ok((row.get(0)?, row.get(1)?)))
            .expect("execute FTS5 query")
            .collect::<Result<_, _>>()
            .expect("collect FTS5 rows");

        assert_eq!(rows.len(), 1);
        assert!(rows[0].0.contains("Guide Mode overlay"));
        assert!(rows[0].1.is_finite());
    }

    struct StubBackend;

    impl LlmBackend for StubBackend {
        fn complete(
            &self,
            _req: &LlmTurnRequest,
            stop: &AtomicBool,
        ) -> Result<LlmTurnResponse, CopilotError> {
            if stop.load(Ordering::Relaxed) {
                return Err(CopilotError::Cancelled("stop requested".into()));
            }
            Ok(LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::DirectReply,
                escalate_effort: false,
                action: CopilotAction::Respond {
                    message: "ok".into(),
                    keep_overlays: false,
                },
            })
        }
    }

    struct StubCli;

    impl CliRunner for StubCli {
        fn run(
            &self,
            command: &str,
            _cwd: Option<&str>,
            _timeout: Duration,
            _max_bytes: usize,
            _stop: &AtomicBool,
        ) -> Result<CliCommandOutput, CopilotError> {
            Ok(CliCommandOutput {
                exit_code: 0,
                stdout: format!("ran: {command}"),
                stderr: String::new(),
                truncated: false,
                duration_ms: 4,
            })
        }
    }

    struct StubT3;

    impl T3Runner for StubT3 {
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
                thread_id: "thread-new".into(),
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
                title: "demo".into(),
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
            Ok(T3ThreadSummary {
                thread_id: thread_id.into(),
                status: "idle".into(),
                title: "demo".into(),
                last_message: None,
                raw_output: String::new(),
            })
        }

        fn run_board(
            &self,
            args: &[String],
            _stop: &AtomicBool,
        ) -> Result<CliCommandOutput, CopilotError> {
            Ok(CliCommandOutput {
                exit_code: 0,
                stdout: args.join(" "),
                stderr: String::new(),
                truncated: false,
                duration_ms: 2,
            })
        }
    }

    struct StubHud {
        statuses: Mutex<Vec<HudStatus>>,
    }

    impl HudBridge for StubHud {
        fn publish_status(&self, status: HudStatus) -> Result<(), CopilotError> {
            self.statuses.lock().expect("hud status mutex").push(status);
            Ok(())
        }

        fn try_recv_command(&self) -> Result<Option<HudCommand>, CopilotError> {
            Ok(None)
        }
    }

    #[test]
    fn trait_objects_and_clock_reexport_compile_and_run() {
        let stop = AtomicBool::new(false);
        let llm: &dyn LlmBackend = &StubBackend;
        let cli: &dyn CliRunner = &StubCli;
        let t3: &dyn T3Runner = &StubT3;
        let hud: &dyn HudBridge = &StubHud {
            statuses: Mutex::new(Vec::new()),
        };

        let clock = MockClock::new(sample_time());
        assert_eq!(clock.now(), sample_time());

        let req = LlmTurnRequest {
            prompt: SlidingPrompt::default(),
            effort: LlmEffort::Low,
            timeout_ms: 1_000,
        };
        assert!(llm.complete(&req, &stop).is_ok());
        stop.store(true, Ordering::Relaxed);
        assert!(matches!(
            llm.complete(&req, &stop),
            Err(CopilotError::Cancelled(_))
        ));

        let out = cli
            .run("echo hi", None, Duration::from_secs(1), 1024, &stop)
            .expect("stub cli");
        assert_eq!(out.stdout, "ran: echo hi");

        let started = t3
            .start_thread("agent-desktop", "go", None, Some("topic"), &stop)
            .expect("stub t3 start");
        assert_eq!(started.title, "topic");
        assert_eq!(
            t3.run_board(&["list".into()], &stop)
                .expect("stub board")
                .stdout,
            "list"
        );

        hud.publish_status(HudStatus::Idle)
            .expect("publish hud status");
        assert_eq!(hud.try_recv_command().expect("recv hud cmd"), None);
    }
}
