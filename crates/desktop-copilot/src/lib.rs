#![forbid(unsafe_code)]

//! Tier 2 always-on OS collaborator (`desktop-copilot`).
//!
//! This crate owns the warm official `agy acp --stdio` (JSON-RPC 2.0) session
//! manager (`agy_session`), 4-tier persistent memory (`memory`), Layer-3-agnostic
//! `board host` thread runner (`thread_runner`), legacy local `t3`/`board` runner
//! (`t3_runner`), zero-token background thread watcher (`watcher`), and shared
//! domain types and configuration (`types`).

pub mod agy_session;
pub mod dictation_history;
pub mod hub;
pub mod memory;
pub mod notify;
pub mod reminders;
pub mod stt;
pub mod t3_runner;
pub mod thread_runner;
pub mod tts;
pub mod types;
pub mod watcher;

pub use agy_session::{
    AgyStreamSession, DEFAULT_AGY_PERMISSIONS_SETTINGS, DEFAULT_HTTP_MCP_SETTLE_MS,
    DEFAULT_STREAM_TURN_TIMEOUT_MS, PermissionDecision, PermissionPromptHandler, PermissionRequest,
    SessionRecycleReason, SessionUsage, StreamEventCallback, StreamTurnEvent, StreamTurnOptions,
    StreamTurnOutcome, build_agy_acp_args, build_agy_acp_args_with_extra_dirs,
    build_agy_acp_args_with_options, build_agy_stream_args, build_fleet_delta_header,
    build_fleet_handoff_block, build_isolated_settings_json, default_isolated_gemini_dir,
    effective_idle_reset_secs, filter_mcp_config_json, format_tool_activity_line,
    has_enabled_http_mcp_servers, infer_agent_desktop_config_dir, is_auto_allowed_permission,
    materialize_isolated_gemini_dir, materialize_isolated_gemini_dir_with_sandbox_allow,
    resolve_isolated_gemini_dir, sync_isolated_copilot_settings,
};
#[cfg(any(test, feature = "testing"))]
pub use desktop_core::clock::MockClock;
pub use desktop_core::{Clock, SystemClock};
pub use dictation_history::{
    DictationDeliveryStatus, DictationHistoryEntry, DictationHistoryStore, NewDictationEntry,
    default_dictation_history_path, format_dictation_preview, resolve_dictation_history_path,
};
pub use hub::{
    DOC_KEY_PLAYBOOK_PREFIX, DOC_KEY_PROFILE, DOC_KEY_SHARED_CONFIG, DocMergeOutcome,
    FleetContextState, HostPresence, HubDeliveryEvent, HubDelta, HubDoc, HubDocPushRequest,
    HubDocPushResponse, HubHealth, HubNotifyRequest, HubNotifyResponse, HubPushAck, HubPushBatch,
    HubServerHandle, HubSnapshot, HubStore, HubStreamEvent, HubSyncClient, HubSyncHandle,
    HubSyncStatus, HubSyncWorker, QueuedDelivery, bind_hub_http, merge_profile_markdown,
    merge_shared_toml, parse_playbook_doc_key, playbook_doc_key, serve_hub_http, sha256_hex,
    supervise_hub_http, validate_doc_key,
};
pub use memory::{
    MemoryStore, ProfileUpdate, is_excluded_recent_file_path, is_subagent_thread_id,
    is_terminal_thread_status, prune_stale_active_threads,
};
pub use notify::{
    DEFAULT_MACOS_NOTIFY_SOUND, MAX_NOTIFY_BODY_CHARS, MAX_NOTIFY_SUBTITLE_CHARS,
    MAX_NOTIFY_TITLE_CHARS, NotificationRequest, OsNotificationResult, SanitizedNotification,
    build_linux_notify_send_args, build_macos_osascript_args, sanitize_notification,
    send_os_notification, send_os_notification_with_cancel,
};
pub use reminders::{
    ReminderFiredEvent, ReminderNotifier, ReminderScheduler, ReminderSchedulerHandle,
};
pub use stt::{
    AudioInputHandle, AudioInputSource, DefaultSttEngineFactory, InMemoryPcmSource,
    SENSEVOICE_ARCHIVE_URL, SILERO_VAD_URL, STT_TARGET_SAMPLE_RATE, SttController, SttDecoder,
    SttEngineFactory, SttEnginePair, SttModelInspection, SttModelPaths, SttPhase, SttSegment,
    SttStatus, SttTarget, SttTestReport, SttTranscriptEvent, TRAILING_SILENCE_SAMPLES,
    VAD_WINDOW_SAMPLES, VadDetector, VadSegment, VoicePipeline, compute_rms_level,
    decode_wav_bytes_mono_16k, default_audio_input_source, inspect_stt_models,
    is_local_stt_compiled, is_trivial_filler_utterance, read_wav_mono_16k,
    setup_and_verify_stt_models, transcribe_live_mic, transcribe_wav_file,
};
pub use t3_runner::{
    LocalT3Runner, build_t3_interrupt_args, build_t3_list_args, build_t3_send_args,
    build_t3_show_args, build_t3_start_args, parse_t3_thread_list, parse_t3_thread_send,
    parse_t3_thread_show, parse_t3_thread_start, truncate_head_tail,
};
pub use thread_runner::{
    BoardHostThreadRunner, build_board_host_info_args, build_board_host_interrupt_args,
    build_board_host_launch_args, build_board_host_projects_args, build_board_host_read_args,
    build_board_host_send_args, build_board_host_sessions_args, parse_board_host_info,
    parse_board_host_interrupt, parse_board_host_launch, parse_board_host_projects,
    parse_board_host_read, parse_board_host_send, parse_board_host_sessions,
};
pub use tts::{
    AudioOutputSink, ClauseKind, ClauseLanguage, ClauseSplitConfig, ClauseSplitter,
    ClauseVoiceRoute, DualTrackConfig, DualTrackDemuxer, DualTrackFinish, DualTrackMode,
    DualTrackStep, FALLBACK_TRUNCATION_CUE_EN, FALLBACK_TRUNCATION_CUE_ZH, LoadedVoiceRefs,
    NullAudioSink, OMNIVOICE_WORKER_SCRIPT, PreparedClause, RecordedAudioChunk, RecordingAudioSink,
    TTS_VENV_PACKAGES, TtsClauseReport, TtsController, TtsEchoGuard, TtsModelCacheInspection,
    TtsSetupOptions, TtsSetupReport, TtsStatus, TtsTestReport, TtsTurnMetricsSnapshot,
    TtsTurnStream, TtsVenvInspection, TtsWorkerLaunchSpec, VOICE_REFS_FILENAME, VoiceRefConfig,
    VoiceRefEntry, VoiceRefInspection, WorkerReadyInfo, fallback_truncation_cue,
    find_cached_hf_snapshot, hf_repo_cache_dir_name, inspect_tts_model_cache,
    inspect_tts_model_cache_with_legacy, inspect_tts_venv, inspect_voice_refs,
    is_technical_id_token, normalize_spoken_text, prepare_spoken_clause, prepare_tts_hf_cache_dir,
    route_clause_voice, sanitize_for_speech, setup_and_verify_tts,
    setup_and_verify_tts_with_options, split_dual_track_reply, synthesize_and_test_tts,
    tts_venv_python_path,
};
pub use types::{
    ActionLogEntry, BackgroundEventRecord, COPILOT_MODEL_CHOICES, CliCommandOutput, CopilotConfig,
    CopilotConfigPaths, CopilotError, CopilotWatcherConfig, DEFAULT_ALLOWED_MCP_SERVERS,
    DEFAULT_AUTO_RESET_CONTEXT_TOKENS, DEFAULT_CLI_MAX_OUTPUT_BYTES, DEFAULT_CLI_TIMEOUT_SECS,
    DEFAULT_COPILOT_MODEL, DEFAULT_DICTATION_HISTORY_FILENAME,
    DEFAULT_DICTATION_HISTORY_MAX_ENTRIES, DEFAULT_DICTATION_HISTORY_RETENTION_DAYS,
    DEFAULT_DICTATION_HOTKEY, DEFAULT_DICTATION_PASTE_SETTLE_MS, DEFAULT_HOST, DEFAULT_HOTKEY,
    DEFAULT_HUB_CONNECT_TIMEOUT_MS, DEFAULT_HUB_PORT, DEFAULT_HUB_SYNC_INTERVAL_SECS,
    DEFAULT_IDLE_RESET_SECS, DEFAULT_MAX_ACTION_LOG, DEFAULT_REMINDER_TARGET_HOST,
    DEFAULT_SMART_COPILOT_MODEL, DEFAULT_STT_HOTKEY, DEFAULT_STT_IDLE_UNLOAD_SECS,
    DEFAULT_STT_MAX_SPEECH_MS, DEFAULT_STT_MIN_SILENCE_MS, DEFAULT_STT_MIN_SPEECH_MS,
    DEFAULT_STT_PAUSE_GRACE_MS, DEFAULT_STT_PREROLL_MS, DEFAULT_STT_SENSEVOICE_DIR_NAME,
    DEFAULT_STT_SILERO_VAD_FILE_NAME, DEFAULT_STT_THREADS, DEFAULT_STT_VAD_THRESHOLD_PERCENT,
    DEFAULT_TTS_ACK_FALLBACK_DELAY_MS, DEFAULT_TTS_ACK_MAX_AGE_MS, DEFAULT_TTS_IDLE_UNLOAD_SECS,
    DEFAULT_TTS_MAX_ACK_CHARS, DEFAULT_TTS_MAX_FALLBACK_CHARS, DEFAULT_TTS_MIN_CLAUSE_CHARS,
    DEFAULT_TTS_MODEL, DEFAULT_TTS_PROGRESS_COOLDOWN_SECS, DEFAULT_TTS_PYTHON_VERSION,
    DEFAULT_TTS_SAMPLE_RATE, DEFAULT_TTS_STEPS, DEFAULT_TTS_VOICE_DESIGN_INSTRUCT,
    DESKTOP_COPILOT_MODELS_DIR_ENV, DESKTOP_COPILOT_TTS_HF_CACHE_DIR_ENV,
    DESKTOP_DICTATION_HISTORY_PATH_ENV, DeskState, DesktopCallFuture, DesktopTransport,
    DictationConfig, DictationInsertMethod, DoubleTapModifier, EpisodicRecord, ExecutionRung,
    FleetHostMeta, FleetPeerSummary, HF_HUB_CACHE_ENV, HostCapabilities, HostInfo, HostProject,
    HubConfig, HubRole, LEGACY_COCKPIT_MCP_SERVERS, LEGACY_CONFIG_FILENAME, LOCAL_CONFIG_FILENAME,
    LayeredConfigLoad, LlmEffort, LoadedPlaybook, MAX_ACTIVE_THREADS, MAX_ALLOWED_MCP_SERVERS,
    MAX_DICTATION_HISTORY_MAX_ENTRIES, MAX_DICTATION_HISTORY_RETENTION_DAYS,
    MAX_DICTATION_PASTE_SETTLE_MS, MAX_EXTRA_ADD_DIRS, MAX_FLEET_DELTA_CHARS,
    MAX_FLEET_DELTA_EPISODES, MAX_HTTP_MCP_SETTLE_MS, MAX_HUB_CONNECT_TIMEOUT_MS,
    MAX_HUB_SYNC_INTERVAL_SECS, MAX_KNOWN_PROJECTS, MAX_KNOWN_T3_PROJECTS, MAX_RECENT_FILES,
    MAX_SANDBOX_ALLOW_RULES, MAX_STT_THREADS, MAX_TTS_ACK_FALLBACK_DELAY_MS,
    MAX_TTS_ACK_MAX_AGE_MS, MAX_TTS_MAX_FALLBACK_CHARS, MAX_TTS_MIN_CLAUSE_CHARS,
    MAX_TTS_PROGRESS_COOLDOWN_SECS, MAX_TTS_STEPS, MIN_AUTO_RESET_CONTEXT_TOKENS,
    MIN_DICTATION_PASTE_SETTLE_MS, MIN_HUB_CONNECT_TIMEOUT_MS, MIN_HUB_SYNC_INTERVAL_SECS,
    MIN_TTS_ACK_FALLBACK_DELAY_MS, MIN_TTS_ACK_MAX_AGE_MS, MIN_TTS_MAX_FALLBACK_CHARS, McpEnvVar,
    McpServerSpec, MemoryBundle, MemorySearchHit, PruneThreadsReport, ReminderInput,
    ReminderRecord, ReminderStatus, RuntimeIdentity, SHARED_CONFIG_FILENAME, SandboxMode,
    SttConfig, SttInputMode, T3ThreadSummary, TERMINAL_THREAD_RETENTION_SECS, ThreadRunner,
    ThreadSummary, TrackedThread, TtsAckMode, TtsConfig, TtsSpokenMode,
    WAITING_THREAD_STALE_TTL_SECS, default_legacy_hf_hub_cache_dir, default_stt_models_dir,
    default_tts_hf_cache_dir, default_tts_venv_dir, display_model_name, format_dictated_text,
    hotkeys_conflict, is_local_t3_environment_id, load_layered_copilot_config, merge_toml_tables,
    parse_double_tap_modifier_hotkey, resolve_copilot_config_paths, resolve_executable,
    resolve_local_config_write_path, resolve_shared_config_path, resolve_tts_hf_cache_dir,
    split_legacy_copilot_toml, validate_allowlist_dir, validate_sandbox_allow_rule,
    validate_target_host,
};
pub use watcher::{
    DEFAULT_WATCHER_MAX_CONSECUTIVE_ERRORS, DEFAULT_WATCHER_MAX_ERROR_BACKOFF_SECS,
    DEFAULT_WATCHER_OVERLAY_TTL_MS, DEFAULT_WATCHER_POLL_INTERVAL_SECS,
    DEFAULT_WATCHER_WAITING_POLL_INTERVAL_SECS, DEFAULT_WATCHER_WAITING_STALE_TTL_SECS,
    ThreadWatcher, ThreadWatcherHandle, WatcherConfig, WatcherEvent, WatcherNotifier,
    count_active_tracked_threads, format_watcher_notification, is_active_pollable_thread,
    is_attention_status, is_needs_input_status, is_owned_by_local_watcher, is_permanent_poll_error,
    is_permanent_t3_poll_error, is_remote_environment_thread, is_waiting_thread_status,
};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use chrono::{TimeZone, Utc};
    use desktop_proto::{ErrorCode, RpcError};

    use super::*;

    fn sample_time() -> chrono::DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 23, 1, 30, 0)
            .single()
            .expect("valid sample timestamp")
    }

    #[test]
    fn config_defaults_and_validation() {
        let cfg = CopilotConfig::default();
        assert_eq!(cfg.idle_reset_secs, 1_800);
        assert_eq!(DEFAULT_IDLE_RESET_SECS, 1_800);
        assert_eq!(DEFAULT_AUTO_RESET_CONTEXT_TOKENS, 64_000);
        assert!(cfg.isolated_gemini_dir);
        assert_eq!(cfg.allowed_mcp_servers, vec!["desktop", "board"]);
        assert!(!cfg.has_explicit_allowed_mcp_servers());
        assert_eq!(
            cfg.effective_allowed_mcp_servers(false),
            vec!["desktop", "board"]
        );
        assert_eq!(
            cfg.effective_allowed_mcp_servers(true),
            vec!["desktop", "board", "t3-code"]
        );
        assert_eq!(cfg.max_action_log, 10);
        assert_eq!(cfg.default_effort, LlmEffort::Low);
        assert_eq!(cfg.default_host, "local");
        assert_eq!(cfg.hub.connect_timeout_ms, DEFAULT_HUB_CONNECT_TIMEOUT_MS);
        assert_eq!(DEFAULT_HUB_CONNECT_TIMEOUT_MS, 5_000);
        assert_eq!(cfg.hotkey.as_deref(), Some(DEFAULT_HOTKEY));
        assert_eq!(DEFAULT_HOTKEY, "option+space");
        assert_eq!(cfg.stt.hotkey.as_deref(), Some(DEFAULT_STT_HOTKEY));
        assert_eq!(DEFAULT_STT_HOTKEY, "double_option");
        assert!(cfg.stt.filter_filler_utterances);
        assert_eq!(cfg.stt.min_silence_ms, DEFAULT_STT_MIN_SILENCE_MS);
        assert_eq!(DEFAULT_STT_MIN_SILENCE_MS, 750);
        assert_eq!(cfg.stt.pause_grace_ms, DEFAULT_STT_PAUSE_GRACE_MS);
        assert_eq!(DEFAULT_STT_PAUSE_GRACE_MS, 350);
        let mut bad_grace = cfg.stt.clone();
        bad_grace.pause_grace_ms = 5_001;
        assert!(bad_grace.validate().is_err());
        bad_grace.pause_grace_ms = 0;
        bad_grace.validate().expect("zero pause grace is valid");
        assert_eq!(
            parse_double_tap_modifier_hotkey("double_option"),
            Some(DoubleTapModifier::Option)
        );
        assert_eq!(
            parse_double_tap_modifier_hotkey("DOUBLE-ALT"),
            Some(DoubleTapModifier::Option)
        );
        assert_eq!(
            parse_double_tap_modifier_hotkey("option+option"),
            Some(DoubleTapModifier::Option)
        );
        assert_eq!(
            parse_double_tap_modifier_hotkey("double-cmd"),
            Some(DoubleTapModifier::Command)
        );
        assert_eq!(
            parse_double_tap_modifier_hotkey("ctrl+ctrl"),
            Some(DoubleTapModifier::Control)
        );
        assert_eq!(
            parse_double_tap_modifier_hotkey("double_shift"),
            Some(DoubleTapModifier::Shift)
        );
        assert_eq!(parse_double_tap_modifier_hotkey("double_hyper"), None);
        for valid_alias in [
            "double_option",
            "double-alt",
            "option+option",
            "double_command",
            "double_ctrl",
            "shift+shift",
            "option+shift+space",
        ] {
            let stt = SttConfig {
                hotkey: Some(valid_alias.to_string()),
                ..SttConfig::default()
            };
            stt.validate()
                .unwrap_or_else(|err| panic!("expected {valid_alias:?} valid: {err}"));
        }
        let invalid_stt = SttConfig {
            hotkey: Some("double_hyper".to_string()),
            ..SttConfig::default()
        };
        assert!(invalid_stt.validate().is_err());
        assert_eq!(cfg.cli_timeout_secs, 30);
        assert_eq!(cfg.cli_max_output_bytes, 16_384);
        assert!(cfg.profile_path.ends_with("copilot/profile.md"));
        assert!(cfg.playbooks_dir.ends_with("copilot/playbooks"));
        assert!(cfg.desk_state_path.ends_with("copilot/desk_state.json"));
        assert!(cfg.history_db_path.ends_with("copilot/history.db"));
        assert_eq!(cfg.agy_bin.file_name(), Some(std::ffi::OsStr::new("agy")));
        assert!(!cfg.unsafe_skip_permissions);
        assert_eq!(cfg.model, DEFAULT_COPILOT_MODEL);
        assert_eq!(cfg.smart_model, DEFAULT_SMART_COPILOT_MODEL);
        assert_eq!(
            cfg.auto_reset_context_tokens,
            DEFAULT_AUTO_RESET_CONTEXT_TOKENS
        );
        assert_eq!(cfg.http_mcp_settle_ms, DEFAULT_HTTP_MCP_SETTLE_MS);
        assert_eq!(cfg.t3_bin.file_name(), Some(std::ffi::OsStr::new("t3")));
        assert_eq!(
            cfg.board_bin.file_name(),
            Some(std::ffi::OsStr::new("board"))
        );
        assert_eq!(cfg.idle_reset_duration(), Duration::from_secs(1_800));
        assert_eq!(cfg.cli_timeout(), Duration::from_secs(30));
        cfg.validate().expect("default config must be valid");

        let json = serde_json::to_string(&cfg).expect("serialize default config");
        let parsed: CopilotConfig =
            serde_json::from_str(&json).expect("deserialize default config");
        assert_eq!(parsed, cfg);

        // Partial JSON fills defaults and re-roots memory paths when memory_dir is set.
        let partial: CopilotConfig = serde_json::from_str(
            r#"{"memory_dir":"/tmp/isolated-copilot","default_host":"workstation","hotkey":null,"unsafe_skip_permissions":true}"#,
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
        assert!(partial.unsafe_skip_permissions);
        assert_eq!(partial.idle_reset_secs, DEFAULT_IDLE_RESET_SECS);
        assert_eq!(partial.model, DEFAULT_COPILOT_MODEL);
        assert_eq!(partial.smart_model, DEFAULT_SMART_COPILOT_MODEL);
        assert_eq!(
            partial.auto_reset_context_tokens,
            DEFAULT_AUTO_RESET_CONTEXT_TOKENS
        );
        assert_eq!(partial.http_mcp_settle_ms, DEFAULT_HTTP_MCP_SETTLE_MS);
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
        assert!(!custom_profile.unsafe_skip_permissions);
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
        bad.http_mcp_settle_ms = MAX_HTTP_MCP_SETTLE_MS + 1;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.cli_timeout_secs = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.cli_max_output_bytes = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        // extra_add_dirs validation: empty path and > MAX_EXTRA_ADD_DIRS rejected.
        let mut bad = cfg.clone();
        bad.extra_add_dirs = vec![PathBuf::from("/tmp/ok"), PathBuf::from("   ")];
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        // allowed_mcp_servers validation: empty, whitespace, slash, and > MAX_ALLOWED_MCP_SERVERS rejected.
        for invalid in [
            vec![String::new()],
            vec!["  ".to_string()],
            vec!["bad server".to_string()],
            vec!["../evil".to_string()],
            (0..=MAX_ALLOWED_MCP_SERVERS)
                .map(|i| format!("srv-{i}"))
                .collect(),
        ] {
            let mut bad = cfg.clone();
            bad.allowed_mcp_servers = invalid;
            assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));
        }
        let mut empty_allowed = cfg.clone();
        empty_allowed.allowed_mcp_servers = Vec::new();
        empty_allowed
            .validate()
            .expect("empty allowed_mcp_servers is valid");

        let mut bad = cfg;
        bad.extra_add_dirs = (0..=MAX_EXTRA_ADD_DIRS)
            .map(|i| PathBuf::from(format!("/tmp/dir-{i}")))
            .collect();
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        // Partial JSON deserialization supports optional extra_add_dirs.
        let with_extra: CopilotConfig = serde_json::from_str(
            r#"{"memory_dir":"/tmp/isolated-copilot","extra_add_dirs":["/tmp/repo-a","/tmp/repo-b"]}"#,
        )
        .expect("deserialize config with extra_add_dirs");
        assert_eq!(
            with_extra.extra_add_dirs,
            vec![PathBuf::from("/tmp/repo-a"), PathBuf::from("/tmp/repo-b")]
        );
        assert!(!with_extra.watcher.notify_on_settle_default);
        with_extra.validate().expect("valid extra_add_dirs config");

        // Partial JSON deserialization supports optional [watcher] config.
        let with_watcher: CopilotConfig = serde_json::from_str(
            r#"{"memory_dir":"/tmp/isolated-copilot","watcher":{"notify_on_settle_default":true}}"#,
        )
        .expect("deserialize config with watcher");
        assert!(with_watcher.watcher.notify_on_settle_default);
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
    fn memory_and_effort_types_roundtrip() {
        let now = sample_time();

        let thread = TrackedThread {
            thread_id: "t3-demo-1".into(),
            host: "local".into(),
            environment_id: None,
            project: "agent-desktop".into(),
            topic: "copilot v2".into(),
            status: "running".into(),
            updated_at: now,
            pinned: false,
            archived: false,
            notify_on_settle: false,
            wake_prompt: None,
        };
        let bundle = MemoryBundle {
            profile: "Use concise answers.".into(),
            playbooks: vec![LoadedPlaybook {
                slug: "ci-check".into(),
                trigger: "ci failed".into(),
                content: "Inspect failing workflow logs first.".into(),
            }],
            desk_state: DeskState {
                active_threads: vec![thread],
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
                preferred_model: Some("gemini-4-neon".into()),
                known_projects: std::collections::BTreeMap::from([(
                    "agent-desktop".into(),
                    "proj-1".into(),
                )]),
                known_projects_by_host: std::collections::BTreeMap::new(),
                recent_files: vec!["/Users/alice/notes/script.md".into()],
                last_thread_id: Some("t3-demo-1".into()),
                last_hub_seq: None,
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
                uid: None,
                timestamp: now,
                app: Some("Terminal".into()),
                host: "local".into(),
                summary: "Ran cargo test --workspace".into(),
                thread_id: Some("t3-demo-1".into()),
                pr_url: None,
                board_id: Some("agent-desktop-55".into()),
                hub_seq: None,
            },
            rank: -1.25,
        };
        let hit_rt: MemorySearchHit =
            serde_json::from_str(&serde_json::to_string(&hit).expect("serialize search hit"))
                .expect("deserialize search hit");
        assert_eq!(hit_rt, hit);

        assert_eq!(LlmEffort::Low.escalate(), LlmEffort::Medium);
        assert_eq!(LlmEffort::Medium.escalate(), LlmEffort::High);
        assert_eq!(LlmEffort::High.escalate(), LlmEffort::High);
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

    struct StubT3;

    impl ThreadRunner for StubT3 {
        fn list_threads(
            &self,
            _project: Option<&str>,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<Vec<ThreadSummary>, CopilotError> {
            Ok(vec![])
        }

        fn start_thread(
            &self,
            project: &str,
            _prompt: &str,
            _host: Option<&str>,
            topic: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<ThreadSummary, CopilotError> {
            Ok(ThreadSummary {
                thread_id: "thread-new".into(),
                status: "running".into(),
                title: topic.unwrap_or(project).to_string(),
                last_message: None,
                raw_output: String::new(),
                ..ThreadSummary::default()
            })
        }

        fn send_thread(
            &self,
            thread_id: &str,
            message: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<ThreadSummary, CopilotError> {
            Ok(ThreadSummary {
                thread_id: thread_id.into(),
                status: "running".into(),
                title: "demo".into(),
                last_message: Some(message.into()),
                raw_output: String::new(),
                ..ThreadSummary::default()
            })
        }

        fn show_thread(
            &self,
            thread_id: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<ThreadSummary, CopilotError> {
            Ok(ThreadSummary {
                thread_id: thread_id.into(),
                status: "idle".into(),
                title: "demo".into(),
                last_message: None,
                raw_output: String::new(),
                ..ThreadSummary::default()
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

    #[test]
    fn t3_trait_object_and_clock_reexport_compile_and_run() {
        let stop = AtomicBool::new(false);
        let t3: &dyn ThreadRunner = &StubT3;

        let clock = MockClock::new(sample_time());
        assert_eq!(clock.now(), sample_time());

        let started = t3
            .start_thread("agent-desktop", "run tests", None, Some("tests"), &stop)
            .expect("stub t3 start");
        assert_eq!(started.thread_id, "thread-new");
        let board = t3
            .run_board(&["status".into()], &stop)
            .expect("stub board run");
        assert_eq!(board.stdout, "status");
    }

    #[test]
    fn tts_config_defaults_partial_deserialization_and_validation() {
        let cfg = TtsConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.model, DEFAULT_TTS_MODEL);
        assert_eq!(cfg.steps, DEFAULT_TTS_STEPS);
        assert!(cfg.normalize_digits);
        assert_eq!(cfg.idle_unload_secs, DEFAULT_TTS_IDLE_UNLOAD_SECS);
        assert_eq!(cfg.min_clause_chars, DEFAULT_TTS_MIN_CLAUSE_CHARS);
        assert_eq!(cfg.sample_rate, DEFAULT_TTS_SAMPLE_RATE);
        assert_eq!(cfg.venv_dir, None);
        let default_venv = default_tts_venv_dir();
        assert!(
            default_venv.ends_with(".local/share/agent-desktop/tts-venv"),
            "unexpected default_tts_venv_dir: {}",
            default_venv.display()
        );
        assert_eq!(cfg.effective_venv_dir(), default_venv);
        cfg.validate().expect("default TtsConfig must be valid");

        // TOML round-trip for optional `tts.venv_dir` (None omitted, explicit preserved, `~/` expanded).
        let default_toml = toml::to_string(&cfg).expect("serialize default TtsConfig to TOML");
        assert!(
            !default_toml.contains("venv_dir"),
            "None venv_dir should be omitted from TOML: {default_toml}"
        );
        let custom_venv_cfg: TtsConfig = toml::from_str("venv_dir = \"/tmp/custom-tts-venv\"\n")
            .expect("parse explicit venv_dir");
        assert_eq!(
            custom_venv_cfg.venv_dir,
            Some(PathBuf::from("/tmp/custom-tts-venv"))
        );
        assert_eq!(
            custom_venv_cfg.effective_venv_dir(),
            PathBuf::from("/tmp/custom-tts-venv")
        );
        custom_venv_cfg
            .validate()
            .expect("explicit venv_dir should validate");
        let rt_toml = toml::to_string(&custom_venv_cfg).expect("serialize custom TtsConfig");
        let rt_parsed: TtsConfig = toml::from_str(&rt_toml).expect("round-trip custom TtsConfig");
        assert_eq!(rt_parsed, custom_venv_cfg);

        let tilde_venv_cfg: TtsConfig =
            toml::from_str("venv_dir = \"~/custom/tts-venv\"\n").expect("parse tilde venv_dir");
        assert!(
            tilde_venv_cfg
                .effective_venv_dir()
                .ends_with("custom/tts-venv")
        );
        assert!(
            !tilde_venv_cfg
                .effective_venv_dir()
                .to_string_lossy()
                .starts_with('~')
        );

        let mut bad_venv = cfg.clone();
        bad_venv.venv_dir = Some(PathBuf::from("   "));
        assert!(matches!(bad_venv.validate(), Err(CopilotError::Config(_))));

        // Persistent HF cache dir defaults, env precedence, TOML round-trip, and validation.
        assert_eq!(cfg.hf_cache_dir, None);
        let fake_home = PathBuf::from("/tmp/fake-home");
        assert_eq!(
            resolve_tts_hf_cache_dir(None, None, None, &fake_home),
            fake_home.join(".local/share/agent-desktop/models/hf-cache")
        );
        assert_eq!(
            resolve_tts_hf_cache_dir(None, None, Some("/tmp/hf-env"), &fake_home),
            PathBuf::from("/tmp/hf-env")
        );
        assert_eq!(
            resolve_tts_hf_cache_dir(
                None,
                Some("/tmp/custom-env"),
                Some("/tmp/hf-env"),
                &fake_home
            ),
            PathBuf::from("/tmp/custom-env")
        );
        assert_eq!(
            resolve_tts_hf_cache_dir(
                Some(std::path::Path::new("/tmp/config-hf")),
                Some("/tmp/custom-env"),
                Some("/tmp/hf-env"),
                &fake_home
            ),
            PathBuf::from("/tmp/config-hf")
        );
        assert!(
            !default_toml.contains("hf_cache_dir"),
            "None hf_cache_dir should be omitted from TOML: {default_toml}"
        );
        let custom_hf_cfg: TtsConfig = toml::from_str("hf_cache_dir = \"/tmp/custom-hf-cache\"\n")
            .expect("parse explicit hf_cache_dir");
        assert_eq!(
            custom_hf_cfg.hf_cache_dir,
            Some(PathBuf::from("/tmp/custom-hf-cache"))
        );
        assert_eq!(
            custom_hf_cfg.effective_hf_cache_dir(),
            PathBuf::from("/tmp/custom-hf-cache")
        );
        custom_hf_cfg
            .validate()
            .expect("explicit hf_cache_dir should validate");
        let hf_rt_toml = toml::to_string(&custom_hf_cfg).expect("serialize custom hf_cache_dir");
        let hf_rt_parsed: TtsConfig =
            toml::from_str(&hf_rt_toml).expect("round-trip custom hf_cache_dir");
        assert_eq!(hf_rt_parsed, custom_hf_cfg);

        let tilde_hf_cfg: TtsConfig = toml::from_str("hf_cache_dir = \"~/custom/hf-cache\"\n")
            .expect("parse tilde hf_cache_dir");
        assert!(
            tilde_hf_cfg
                .effective_hf_cache_dir()
                .ends_with("custom/hf-cache")
        );
        assert!(
            !tilde_hf_cfg
                .effective_hf_cache_dir()
                .to_string_lossy()
                .starts_with('~')
        );

        let mut bad_hf = cfg.clone();
        bad_hf.hf_cache_dir = Some(PathBuf::from("   "));
        assert!(matches!(bad_hf.validate(), Err(CopilotError::Config(_))));

        let partial: CopilotConfig = serde_json::from_str(r#"{"tts":{"enabled":true,"steps":12}}"#)
            .expect("partial tts config");
        assert!(partial.tts.enabled);
        assert_eq!(partial.tts.steps, 12);
        assert!(partial.tts.normalize_digits);
        assert_eq!(partial.tts.idle_unload_secs, DEFAULT_TTS_IDLE_UNLOAD_SECS);
        partial.validate().expect("partial tts config valid");

        let mut bad = cfg.clone();
        bad.steps = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.steps = MAX_TTS_STEPS + 1;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.idle_unload_secs = 0;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        let mut bad = cfg.clone();
        bad.voice_design_instruct = "   ".into();
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        // Validate TtsSpokenMode serde and max_fallback_chars bounds.
        assert_eq!(cfg.spoken_mode, TtsSpokenMode::Summary);
        assert_eq!(cfg.max_fallback_chars, DEFAULT_TTS_MAX_FALLBACK_CHARS);

        let parsed_verbatim: CopilotConfig =
            serde_json::from_str(r#"{"tts":{"spoken_mode":"verbatim","max_fallback_chars":40}}"#)
                .expect("parse verbatim tts config");
        assert_eq!(parsed_verbatim.tts.spoken_mode, TtsSpokenMode::Verbatim);
        assert_eq!(parsed_verbatim.tts.max_fallback_chars, 40);
        parsed_verbatim.validate().expect("min boundary valid");

        let parsed_summary: CopilotConfig =
            serde_json::from_str(r#"{"tts":{"spoken_mode":"summary","max_fallback_chars":2000}}"#)
                .expect("parse summary tts config");
        assert_eq!(parsed_summary.tts.spoken_mode, TtsSpokenMode::Summary);
        assert_eq!(parsed_summary.tts.max_fallback_chars, 2000);
        parsed_summary.validate().expect("max boundary valid");

        let mut bad_low = cfg.clone();
        bad_low.max_fallback_chars = MIN_TTS_MAX_FALLBACK_CHARS - 1;
        assert!(matches!(bad_low.validate(), Err(CopilotError::Config(_))));

        let mut bad_high = cfg.clone();
        bad_high.max_fallback_chars = MAX_TTS_MAX_FALLBACK_CHARS + 1;
        assert!(matches!(bad_high.validate(), Err(CopilotError::Config(_))));

        // Validate TtsAckMode defaults, serde, and bounds.
        assert_eq!(cfg.ack_mode, TtsAckMode::Auto);
        assert_eq!(cfg.ack_fallback_delay_ms, DEFAULT_TTS_ACK_FALLBACK_DELAY_MS);
        assert_eq!(cfg.ack_max_age_ms, DEFAULT_TTS_ACK_MAX_AGE_MS);
        assert_eq!(
            cfg.progress_cooldown_secs,
            DEFAULT_TTS_PROGRESS_COOLDOWN_SECS
        );

        let parsed_ack: CopilotConfig = serde_json::from_str(
            r#"{"tts":{"ack_mode":"llm_only","ack_fallback_delay_ms":0,"ack_max_age_ms":500,"progress_cooldown_secs":0}}"#,
        )
        .expect("parse ack tts config");
        assert_eq!(parsed_ack.tts.ack_mode, TtsAckMode::LlmOnly);
        assert_eq!(parsed_ack.tts.ack_fallback_delay_ms, 0);
        assert_eq!(parsed_ack.tts.ack_max_age_ms, 500);
        assert_eq!(parsed_ack.tts.progress_cooldown_secs, 0);
        parsed_ack.validate().expect("0 delay and cooldown valid");

        let mut bad_delay = cfg.clone();
        bad_delay.ack_fallback_delay_ms = MIN_TTS_ACK_FALLBACK_DELAY_MS - 1;
        assert!(matches!(bad_delay.validate(), Err(CopilotError::Config(_))));

        let mut bad_delay_hi = cfg.clone();
        bad_delay_hi.ack_fallback_delay_ms = MAX_TTS_ACK_FALLBACK_DELAY_MS + 1;
        assert!(matches!(
            bad_delay_hi.validate(),
            Err(CopilotError::Config(_))
        ));

        let mut bad_age = cfg.clone();
        bad_age.ack_max_age_ms = MIN_TTS_ACK_MAX_AGE_MS - 1;
        assert!(matches!(bad_age.validate(), Err(CopilotError::Config(_))));

        let mut bad_cooldown = cfg;
        bad_cooldown.progress_cooldown_secs = MAX_TTS_PROGRESS_COOLDOWN_SECS + 1;
        assert!(matches!(
            bad_cooldown.validate(),
            Err(CopilotError::Config(_))
        ));
    }

    #[test]
    fn layered_config_merges_shared_and_local_and_local_always_wins() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();

        std::fs::write(
            dir.join(SHARED_CONFIG_FILENAME),
            r#"
model = "gemini-4-neon"
idle_reset_secs = 900

[tts]
spoken_mode = "summary"
ack_mode = "llm_only"
steps = 12
"#,
        )
        .unwrap();

        std::fs::write(
            dir.join(LOCAL_CONFIG_FILENAME),
            r#"
hotkey = "cmd+shift+space"

[tts]
enabled = true
steps = 8

[hub]
role = "spoke"
host_alias = "mac-a"
url = "100.64.0.10"
connect_timeout_ms = 500

[fleet_meta.mac-b]
hostname = "Workstation-B"
t3_environment_id = "env-uuid-b"
board_device = "mac-b-runner"
capabilities = ["always-on", "macos-gui"]
"#,
        )
        .unwrap();

        let loaded = load_layered_copilot_config(Some(dir))
            .expect("load layered config")
            .expect("config present");
        assert_eq!(loaded.loaded_paths.len(), 2);
        assert_eq!(loaded.config.model, "gemini-4-neon");
        assert_eq!(loaded.config.idle_reset_secs, 900);
        assert_eq!(loaded.config.hotkey.as_deref(), Some("cmd+shift+space"));
        // Deep-merged [tts]: shared `ack_mode` kept while local `enabled` and `steps` override!
        assert_eq!(loaded.config.tts.ack_mode, TtsAckMode::LlmOnly);
        assert!(loaded.config.tts.enabled);
        assert_eq!(loaded.config.tts.steps, 8);
        // Hub & fleet_meta parsed and normalized.
        assert_eq!(loaded.config.hub.role, HubRole::Spoke);
        assert_eq!(loaded.config.canonical_host_alias(), Some("mac-a"));
        assert_eq!(
            loaded.config.hub.normalized_url().as_deref(),
            Some("http://100.64.0.10:9488")
        );
        assert_eq!(loaded.config.normalize_host("local"), "mac-a");
        assert_eq!(
            loaded
                .config
                .resolve_host_by_t3_environment_id("env-uuid-b"),
            Some("mac-b")
        );
        loaded.config.validate().expect("layered config valid");

        // Local toggle writes strictly to copilot.local.toml when split files exist.
        assert_eq!(
            resolve_local_config_write_path(Some(dir)),
            dir.join(LOCAL_CONFIG_FILENAME)
        );
    }

    #[test]
    fn dictation_config_defaults_validation_conflicts_and_formatting() {
        let cfg = CopilotConfig::default();
        assert!(cfg.dictation.enabled);
        assert_eq!(
            cfg.dictation.hotkey.as_deref(),
            Some(DEFAULT_DICTATION_HOTKEY)
        );
        assert_eq!(DEFAULT_DICTATION_HOTKEY, "double_control");
        assert_eq!(cfg.dictation.mode, SttInputMode::Hybrid);
        assert_eq!(cfg.dictation.insert_method, DictationInsertMethod::Paste);
        assert!(cfg.dictation.restore_clipboard);
        assert_eq!(
            cfg.dictation.paste_settle_ms,
            DEFAULT_DICTATION_PASTE_SETTLE_MS
        );
        assert!(!cfg.dictation.trailing_space);
        assert_eq!(
            cfg.dictation.history_max_entries,
            DEFAULT_DICTATION_HISTORY_MAX_ENTRIES
        );
        assert_eq!(
            cfg.dictation.history_retention_days,
            DEFAULT_DICTATION_HISTORY_RETENTION_DAYS
        );
        assert_eq!(cfg.dictation.history_path, None);
        cfg.validate()
            .expect("default config with dictation must be valid");

        // Partial TOML / JSON deserialization fills defaults and accepts empty/none hotkey.
        let partial: CopilotConfig = serde_json::from_str(
            r#"{"dictation":{"hotkey":"ctrl+shift+d","mode":"push_to_talk","insert_method":"type","restore_clipboard":false,"paste_settle_ms":250,"trailing_space":true,"history_max_entries":50,"history_retention_days":14}}"#,
        )
        .expect("partial dictation config");
        assert!(partial.dictation.enabled);
        assert_eq!(partial.dictation.hotkey.as_deref(), Some("ctrl+shift+d"));
        assert_eq!(partial.dictation.mode, SttInputMode::PushToTalk);
        assert_eq!(partial.dictation.insert_method, DictationInsertMethod::Type);
        assert!(!partial.dictation.restore_clipboard);
        assert_eq!(partial.dictation.paste_settle_ms, 250);
        assert!(partial.dictation.trailing_space);
        assert_eq!(partial.dictation.history_max_entries, 50);
        assert_eq!(partial.dictation.history_retention_days, 14);
        partial.validate().expect("custom dictation config valid");

        let disabled_hk: CopilotConfig = serde_json::from_str(r#"{"dictation":{"hotkey":"none"}}"#)
            .expect("none hotkey deserializes to None");
        assert_eq!(disabled_hk.dictation.hotkey, None);
        disabled_hk
            .validate()
            .expect("disabled dictation hotkey valid");

        // Bounds checks on paste_settle_ms, history caps, and invalid hotkey syntax.
        let mut bad = CopilotConfig::default();
        bad.dictation.paste_settle_ms = MIN_DICTATION_PASTE_SETTLE_MS - 1;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));
        bad.dictation.paste_settle_ms = MAX_DICTATION_PASTE_SETTLE_MS + 1;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));
        bad.dictation.paste_settle_ms = DEFAULT_DICTATION_PASTE_SETTLE_MS;
        bad.dictation.history_max_entries = MAX_DICTATION_HISTORY_MAX_ENTRIES + 1;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));
        bad.dictation.history_max_entries = DEFAULT_DICTATION_HISTORY_MAX_ENTRIES;
        bad.dictation.history_retention_days = MAX_DICTATION_HISTORY_RETENTION_DAYS + 1;
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));
        bad.dictation.history_retention_days = DEFAULT_DICTATION_HISTORY_RETENTION_DAYS;
        bad.dictation.history_path = Some(PathBuf::from("   "));
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));
        bad.dictation.history_path = None;
        bad.dictation.hotkey = Some("double_hyper".into());
        assert!(matches!(bad.validate(), Err(CopilotError::Config(_))));

        // Conflict checks against Copilot HUD hotkey (Option+Space) and Copilot voice (Double-Option).
        assert!(hotkeys_conflict("option+space", "alt+space"));
        assert!(hotkeys_conflict("double_option", "double-alt"));
        assert!(hotkeys_conflict("double_control", "ctrl+ctrl"));
        assert!(!hotkeys_conflict("double_control", "double_option"));
        assert!(!hotkeys_conflict("double_control", "option+space"));

        let mut conflict_hud = CopilotConfig::default();
        conflict_hud.dictation.hotkey = Some("alt+space".into());
        assert!(matches!(
            conflict_hud.validate(),
            Err(CopilotError::Config(_))
        ));

        let mut conflict_stt = CopilotConfig::default();
        conflict_stt.dictation.hotkey = Some("double-alt".into());
        assert!(matches!(
            conflict_stt.validate(),
            Err(CopilotError::Config(_))
        ));

        // Allowed when Copilot STT is explicitly disabled or dictation itself is disabled.
        conflict_stt.stt.enabled = false;
        conflict_stt
            .validate()
            .expect("no conflict when stt is disabled");

        let mut disabled_dict = CopilotConfig::default();
        disabled_dict.dictation.enabled = false;
        disabled_dict.dictation.hotkey = Some("option+space".into());
        disabled_dict
            .validate()
            .expect("no conflict when dictation is disabled");

        // Text formatting helper.
        assert_eq!(format_dictated_text("   \n\t ", false), None);
        assert_eq!(format_dictated_text("   \n\t ", true), None);
        assert_eq!(
            format_dictated_text("  Hello 世界  ", false),
            Some("Hello 世界".to_string())
        );
        assert_eq!(
            format_dictated_text("  Hello world  ", true),
            Some("Hello world ".to_string())
        );
    }

    #[test]
    fn validate_target_host_accepts_valid_aliases_and_rejects_bad_inputs() {
        assert_eq!(validate_target_host("active").unwrap(), "active");
        assert_eq!(validate_target_host("  ACTIVE ").unwrap(), "active");
        assert_eq!(validate_target_host("mac-a").unwrap(), "mac-a");
        assert_eq!(validate_target_host("  mac_b.01  ").unwrap(), "mac_b.01");
        assert_eq!(validate_target_host("0node").unwrap(), "0node");
        let max_len = "a".repeat(64);
        assert_eq!(validate_target_host(&max_len).unwrap(), max_len);

        let too_long = "a".repeat(65);
        for bad in [
            "",
            "   ",
            "mac a",
            "mac\ta",
            "mac\na",
            "mac\0a",
            "mac/b",
            "../etc",
            "-mac",
            "_mac",
            ".mac",
            "mac:9488",
            too_long.as_str(),
        ] {
            assert!(
                matches!(
                    validate_target_host(bad),
                    Err(CopilotError::InvalidInput(_))
                ),
                "expected {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn split_legacy_copilot_toml_separates_all_shared_and_local_fields_losslessly() {
        let legacy_src = r#"
idle_reset_secs = 900
max_action_log = 20
default_effort = "high"
default_host = "mac-a"
hotkey = "cmd+shift+space"
memory_dir = "/tmp/custom-copilot"
agy_bin = "/usr/local/bin/agy"
t3_bin = "/usr/local/bin/t3"
board_bin = "/usr/local/bin/board"
unsafe_skip_permissions = false
model = "gemini-4-neon"
smart_model = "gemini-4-carbon"
auto_reset_context_tokens = 150000
http_mcp_settle_ms = 1200
cli_timeout_secs = 45
cli_max_output_bytes = 32768
notify_on_thread_events = false
extra_add_dirs = ["/tmp/repo-a"]
isolated_gemini_dir = false
allowed_mcp_servers = ["desktop", "board"]
custom_unknown_top = "keep-me"

[watcher]
notify_on_settle_default = true
unknown_watcher_key = 7

[tts]
enabled = true
model = "mlx-community/OmniVoice-bf16"
steps = 10
normalize_digits = false
idle_unload_secs = 300
voice_dir = "/tmp/voice"
voice_design_instruct = "warm, concise"
uv_bin = "/usr/local/bin/uv"
venv_dir = "/tmp/tts-venv"
hf_cache_dir = "/tmp/tts-hf-cache"
python_version = "3.12"
min_clause_chars = 16
sample_rate = 24000
spoken_mode = "verbatim"
max_fallback_chars = 300
ack_mode = "llm_only"
ack_fallback_delay_ms = 1200
ack_max_age_ms = 2000
progress_cooldown_secs = 5
unknown_tts_key = "preserve"

[stt]
enabled = false
auto_submit = false
filter_filler_utterances = false
hotkey = "double_option"
mode = "toggle"
models_dir = "/tmp/models"
threads = 6
idle_unload_secs = 420
vad_threshold_percent = 35
min_silence_ms = 900
pause_grace_ms = 450
min_speech_ms = 250
max_speech_ms = 12000
preroll_ms = 350

[dictation]
enabled = true
hotkey = "double_control"
mode = "push_to_talk"
insert_method = "type"
restore_clipboard = false
paste_settle_ms = 250
trailing_space = true

[hub]
role = "standalone"
host_alias = "mac-a"

[fleet_meta.mac-a]
hostname = "Workstation-A"
t3_environment_id = "env-a"
"#;

        let legacy: toml::Table = toml::from_str(legacy_src).expect("parse legacy toml");
        let (shared, local) = split_legacy_copilot_toml(&legacy);

        // Shared keys landed in shared, NOT local.
        for k in [
            "model",
            "smart_model",
            "default_effort",
            "idle_reset_secs",
            "auto_reset_context_tokens",
            "notify_on_thread_events",
        ] {
            assert!(shared.contains_key(k), "shared should contain {k}");
            assert!(!local.contains_key(k), "local must not contain {k}");
        }
        // Local + unknown keys landed in local, NOT shared.
        for k in [
            "hotkey",
            "extra_add_dirs",
            "isolated_gemini_dir",
            "allowed_mcp_servers",
            "memory_dir",
            "agy_bin",
            "t3_bin",
            "board_bin",
            "hub",
            "fleet_meta",
            "custom_unknown_top",
        ] {
            assert!(local.contains_key(k), "local should contain {k}");
            assert!(!shared.contains_key(k), "shared must not contain {k}");
        }

        // Section-level spot checks: hardware/paths/enablement stay local, portable UX syncs.
        let tts_shared = shared["tts"].as_table().unwrap();
        let tts_local = local["tts"].as_table().unwrap();
        assert!(tts_shared.contains_key("spoken_mode"));
        assert!(tts_shared.contains_key("ack_fallback_delay_ms"));
        assert!(tts_shared.contains_key("voice_design_instruct"));
        assert!(tts_local.contains_key("enabled"));
        assert!(tts_local.contains_key("steps"));
        assert!(tts_local.contains_key("voice_dir"));
        assert!(tts_local.contains_key("venv_dir"));
        assert!(!tts_shared.contains_key("venv_dir"));
        assert!(tts_local.contains_key("hf_cache_dir"));
        assert!(!tts_shared.contains_key("hf_cache_dir"));
        assert!(tts_local.contains_key("unknown_tts_key"));

        let stt_shared = shared["stt"].as_table().unwrap();
        let stt_local = local["stt"].as_table().unwrap();
        assert!(stt_shared.contains_key("mode"));
        assert!(stt_shared.contains_key("pause_grace_ms"));
        assert!(stt_local.contains_key("enabled"));
        assert!(stt_local.contains_key("hotkey"));
        assert!(stt_local.contains_key("models_dir"));
        assert!(stt_local.contains_key("threads"));

        let dict_shared = shared["dictation"].as_table().unwrap();
        let dict_local = local["dictation"].as_table().unwrap();
        assert!(dict_shared.contains_key("insert_method"));
        assert!(dict_shared.contains_key("trailing_space"));
        assert!(dict_local.contains_key("enabled"));
        assert!(dict_local.contains_key("hotkey"));

        // Lossless merge round-trip: shared + local == exact legacy table!
        let mut remerged = shared.clone();
        merge_toml_tables(&mut remerged, local.clone());
        assert_eq!(remerged, legacy);

        // And both deserialize to the exact same CopilotConfig!
        let cfg_legacy: CopilotConfig = toml::from_str(&toml::to_string(&legacy).unwrap()).unwrap();
        let cfg_remerged: CopilotConfig =
            toml::from_str(&toml::to_string(&remerged).unwrap()).unwrap();
        assert_eq!(cfg_remerged, cfg_legacy);

        // Ensure empty sub-tables are omitted when a section only contains local keys.
        let local_only: toml::Table = toml::from_str("[tts]\nenabled = true\n").unwrap();
        let (s2, l2) = split_legacy_copilot_toml(&local_only);
        assert!(!s2.contains_key("tts"));
        assert!(l2.contains_key("tts"));
    }

    #[test]
    fn sandbox_mode_and_allowlist_rule_validation_and_host_local_split() {
        // 1. Default mode is Auto; legacy unsafe_skip_permissions aliases Bypass.
        let default_cfg = CopilotConfig::default();
        assert_eq!(default_cfg.sandbox_mode, SandboxMode::Auto);
        assert_eq!(default_cfg.effective_sandbox_mode(), SandboxMode::Auto);
        assert_eq!(SandboxMode::Auto.acp_mode(), Some("auto"));
        assert_eq!(SandboxMode::Review.acp_mode(), Some("default"));
        assert_eq!(SandboxMode::Bypass.acp_mode(), None);

        let from_legacy: CopilotConfig =
            toml::from_str("unsafe_skip_permissions = true\n").unwrap();
        assert_eq!(from_legacy.sandbox_mode, SandboxMode::Bypass);
        assert_eq!(from_legacy.effective_sandbox_mode(), SandboxMode::Bypass);
        assert!(from_legacy.unsafe_skip_permissions);

        let from_review: CopilotConfig =
            toml::from_str("sandbox_mode = \"review\"\nsandbox_allow = [\"command(gh)\", \"read_url(api.github.com)\"]\n")
                .unwrap();
        assert_eq!(from_review.sandbox_mode, SandboxMode::Review);
        assert!(!from_review.unsafe_skip_permissions);
        from_review.validate().expect("valid review config");

        // 2. Host-local split keeps sandbox_mode and sandbox_allow strictly in local table.
        let tbl: toml::Table = toml::from_str(
            "model = \"gemini-4-neon\"\nsandbox_mode = \"bypass\"\nsandbox_allow = [\"command(ps)\"]\n",
        )
        .unwrap();
        let (shared, local) = split_legacy_copilot_toml(&tbl);
        assert!(shared.contains_key("model"));
        assert!(!shared.contains_key("sandbox_mode"));
        assert!(!shared.contains_key("sandbox_allow"));
        assert!(local.contains_key("sandbox_mode"));
        assert!(local.contains_key("sandbox_allow"));

        // 3. Valid allowlist rules normalize cleanly.
        assert_eq!(
            validate_sandbox_allow_rule(" command( gh   pr  view ) ").unwrap(),
            "command(gh pr view)"
        );
        assert_eq!(
            validate_sandbox_allow_rule("read_file(/var/log/app)").unwrap(),
            "read_file(/var/log/app)"
        );
        assert_eq!(
            validate_sandbox_allow_rule("write_file(/tmp/build-output)").unwrap(),
            "write_file(/tmp/build-output)"
        );
        assert_eq!(
            validate_sandbox_allow_rule("read_url(API.GitHub.com)").unwrap(),
            "read_url(api.github.com)"
        );
        assert_eq!(
            validate_sandbox_allow_rule("read_url(localhost:8080)").unwrap(),
            "read_url(localhost:8080)"
        );

        // 4. Dangerous/malformed rules are strictly rejected.
        for bad in [
            "",
            "ps",
            "command()",
            "command(*)",
            "command(regex:git.*)",
            "command(REGEX:git.*)",
            "command(FOO=1 sudo)",
            "command(\"sudo\")",
            "command('sudo')",
            "command(sudo ls)",
            "command(rm -rf /tmp/x)",
            "command(sh -c id)",
            "command(bash)",
            "command(launchctl list)",
            "command(ps; id)",
            "command(ps | cat)",
            "read_file(*)",
            "read_file(relative/path)",
            "read_file(/tmp/../etc/passwd)",
            "read_file(/)",
            "write_file(/)",
            "write_file(~/.ssh/config)",
            "write_file(~/.aws/credentials)",
            "write_file(~/.local/state/agent-desktop/agy-copilot-gemini/config/mcp_config.json)",
            "read_url(*)",
            "read_url(https://example.com)",
            "read_url(example.com/path)",
            "read_url(localhost:0)",
            "mcp(*)",
        ] {
            assert!(
                validate_sandbox_allow_rule(bad).is_err(),
                "expected validate_sandbox_allow_rule({bad:?}) to reject"
            );
        }

        // 5. validate_allowlist_dir accepts normal absolute paths and rejects sensitive roots.
        assert_eq!(
            validate_allowlist_dir("/tmp/project-worktree").unwrap(),
            PathBuf::from("/tmp/project-worktree")
        );
        for bad_dir in [
            "",
            "relative/dir",
            "/",
            "/tmp/../etc",
            "~/.ssh",
            "~/.gemini",
            "/tmp/.foo.agy-gemini",
        ] {
            assert!(
                validate_allowlist_dir(bad_dir).is_err(),
                "expected validate_allowlist_dir({bad_dir:?}) to reject"
            );
        }

        // 6. Ancestors of $HOME / isolated gemini dir, and dangling/live symlinks into sensitive roots, are rejected.
        if let Some(home) = dirs::home_dir()
            && let Some(home_parent) = home.parent()
        {
            assert!(validate_allowlist_dir(home_parent.to_str().unwrap()).is_err());
        }
        if let Some(iso_parent) = default_isolated_gemini_dir().parent() {
            assert!(validate_allowlist_dir(iso_parent.to_str().unwrap()).is_err());
        }
        #[cfg(unix)]
        {
            let tmp = tempfile::tempdir().unwrap();
            let iso_dir = tmp.path().join("agy-copilot-gemini");
            std::fs::create_dir_all(&iso_dir).unwrap();
            let sneaky_link = tmp.path().join("innocent-dir");
            std::os::unix::fs::symlink(&iso_dir, &sneaky_link).unwrap();
            assert!(validate_allowlist_dir(sneaky_link.to_str().unwrap()).is_err());
            assert!(
                validate_sandbox_allow_rule(&format!(
                    "write_file({}/settings.json)",
                    sneaky_link.display()
                ))
                .is_err()
            );
            // Dangling symlink targeting a non-existent file inside sensitive ~/.ssh must be rejected.
            if let Some(home) = dirs::home_dir() {
                let dangling = tmp.path().join("dangling-ssh-key");
                std::os::unix::fs::symlink(
                    home.join(".ssh").join("nonexistent_test_key_98765"),
                    &dangling,
                )
                .unwrap();
                assert!(
                    validate_sandbox_allow_rule(&format!("write_file({})", dangling.display()))
                        .is_err()
                );
            }
        }
    }
}
