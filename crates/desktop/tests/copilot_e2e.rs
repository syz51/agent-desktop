use std::collections::{HashMap, VecDeque};
#[cfg(unix)]
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt as _;
#[cfg(unix)]
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{TimeZone, Utc};
use desktop::client::DesktopClient;
use desktop_copilot::{
    AgyStreamSession, BackgroundEventRecord, CliCommandOutput, CopilotConfig, CopilotError,
    DEFAULT_COPILOT_MODEL, EpisodicRecord, LlmEffort, MemoryStore, MockClock, PermissionDecision,
    PermissionPromptHandler, StreamTurnOptions, ThreadRunner, ThreadSummary, ThreadWatcher,
    TrackedThread, WatcherConfig,
};
use desktop_core::mock::MockBackend;
use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock};
use desktop_daemon::server::serve_uds;
use serde_json::Value;
use tempfile::TempDir;
use tokio::process::Command;
use tokio::sync::watch;

fn sample_time() -> chrono::DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 12, 23, 4, 0, 0)
        .single()
        .expect("valid sample timestamp")
}

struct MockT3Runner {
    show_queues: Mutex<HashMap<String, VecDeque<ThreadSummary>>>,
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
            .push_back(ThreadSummary {
                thread_id: thread_id.to_string(),
                status: status.to_string(),
                title: "Copilot v2 Integration".into(),
                last_message: last_message.map(ToString::to_string),
                raw_output: String::new(),
                ..ThreadSummary::default()
            });
    }

    fn show_calls(&self) -> usize {
        self.show_calls.load(Ordering::SeqCst)
    }
}

impl ThreadRunner for MockT3Runner {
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
            thread_id: "t3-e2e-1".into(),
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
            title: "Copilot v2 Integration".into(),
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

#[cfg(unix)]
fn write_fake_agy_acp_script(dir: &Path, args_log: &Path, env_log: &Path) -> PathBuf {
    let path = dir.join("fake-agy-acp.sh");
    let body = format!(
        r###"#!/bin/sh
set -u
PID=$$
printf '%s\n' "$*" >> "{args_log}"
printf 'AGENT_BOARD_HOOKS=%s\n' "${{AGENT_BOARD_HOOKS:-unset}}" >> "{env_log}"
printf 'BOARD_AGENT=%s\n' "${{BOARD_AGENT:-unset}}" >> "{env_log}"
printf 'T3CODE_THREAD_ID=%s\n' "${{T3CODE_THREAD_ID:-unset}}" >> "{env_log}"
printf 'CLAUDE_CODE_SESSION_ID=%s\n' "${{CLAUDE_CODE_SESSION_ID:-unset}}" >> "{env_log}"
printf 'OPENCODE_SESSION_ID=%s\n' "${{OPENCODE_SESSION_ID:-unset}}" >> "{env_log}"
printf 'ANTIGRAVITY_CONVERSATION_ID=%s\n' "${{ANTIGRAVITY_CONVERSATION_ID:-unset}}" >> "{env_log}"

SESSION_ID="acp-e2e-$PID"
MODEL="gemini-4-hydrogen"
EFFORT="low"
TURN=0

extract_id() {{
  printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'
}}

extract_str() {{
  printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"
}}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"

  case "$METHOD" in
    initialize)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}},"agentInfo":{{"name":"antigravity-acp-e2e","version":"1.6.2"}}}}}}\n' "$ID"
      ;;
    session/new)
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"run_command"}},{{"name":"mcp_desktop_overlay"}}]}}}}}}\n' "$SESSION_ID"
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"%s","models":{{}},"modes":{{}},"configOptions":[]}}}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      CFG_ID="$(extract_str "$line" "configId")"
      CFG_VAL="$(extract_str "$line" "value")"
      if [ "$CFG_ID" = "model" ]; then
        MODEL="$CFG_VAL"
      elif [ "$CFG_ID" = "thought_level" ]; then
        EFFORT="$CFG_VAL"
      fi
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"config_option_update","configId":"%s","value":"%s"}}}}}}\n' "$SESSION_ID" "$CFG_ID" "$CFG_VAL"
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"configOptions":[]}}}}\n' "$ID"
      ;;
    session/prompt)
      TURN=$((TURN + 1))
      case "$line" in
        *"E2E_WAIT_CANCEL"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Partial e2e output"}}}}}}}}\n' "$SESSION_ID"
          while IFS= read -r next_line; do
            NEXT_METHOD="$(extract_str "$next_line" "method")"
            if [ "$NEXT_METHOD" = "session/cancel" ]; then
              printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"cancelled","usage":{{"inputTokens":300,"outputTokens":8,"cachedReadTokens":100,"thoughtTokens":2,"totalTokens":308}}}}}}\n' "$ID"
              break
            fi
          done
          ;;
        *"E2E_PERM_AUTO"*)
          printf '{{"jsonrpc":"2.0","id":"e2e-p-auto-%d","method":"session/request_permission","params":{{"sessionId":"%s","toolCall":{{"toolCallId":"tc-auto-%d","name":"mcp_desktop_snapshot","title":"Snapshot active window","kind":"read","args":{{"app":"Terminal"}}}},"options":[{{"optionId":"allow","name":"Allow","kind":"allow_once"}},{{"optionId":"deny","name":"Deny","kind":"reject_once"}}]}}}}\n' "$TURN" "$SESSION_ID" "$TURN"
          IFS= read -r perm_resp
          OPT_ID="$(extract_str "$perm_resp" "optionId")"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"auto_perm=%s"}}}}}}}}\n' "$SESSION_ID" "$OPT_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":200,"outputTokens":6,"cachedReadTokens":50,"thoughtTokens":0,"totalTokens":206}}}}}}\n' "$ID"
          ;;
        *"E2E_PERM_SHELL"*)
          printf '{{"jsonrpc":"2.0","id":400%d,"method":"session/request_permission","params":{{"sessionId":"%s","toolCall":{{"toolCallId":"tc-sh-%d","name":"run_command","title":"Run shell command","kind":"execute","args":{{"CommandLine":"echo hi"}}}},"options":[{{"optionId":"allow","name":"Allow","kind":"allow_once"}},{{"optionId":"deny","name":"Deny","kind":"reject_once"}}]}}}}\n' "$TURN" "$SESSION_ID" "$TURN"
          IFS= read -r perm_resp
          OPT_ID="$(extract_str "$perm_resp" "optionId")"
          if [ -z "$OPT_ID" ]; then
            while IFS= read -r next_line; do
              NEXT_METHOD="$(extract_str "$next_line" "method")"
              if [ "$NEXT_METHOD" = "session/cancel" ]; then
                printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"cancelled","usage":{{"inputTokens":250,"outputTokens":4,"cachedReadTokens":50,"thoughtTokens":0,"totalTokens":254}}}}}}\n' "$ID"
                break
              fi
            done
          else
            printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"shell_perm=%s"}}}}}}}}\n' "$SESSION_ID" "$OPT_ID"
            printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":250,"outputTokens":8,"cachedReadTokens":50,"thoughtTokens":0,"totalTokens":258}}}}}}\n' "$ID"
          fi
          ;;
        *)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-e2e-%d","name":"run_command","title":"Run git status","status":"in_progress","args":{{"CommandLine":"git status -sb"}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-e2e-%d","name":"run_command","status":"completed","rawOutput":"## main"}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Workspace clean on "}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"%s."}}}}}}}}\n' "$SESSION_ID" "$MODEL"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"usage_update","used":7600,"_meta":{{"antigravity":{{"turnUsage":{{"inputTokens":1400,"outputTokens":18,"cachedReadTokens":6200,"thoughtTokens":8,"totalTokens":1418}}}}}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":1400,"outputTokens":18,"cachedReadTokens":6200,"thoughtTokens":8,"totalTokens":1418}}}}}}\n' "$ID"
          ;;
      esac
      ;;
  esac
done
"###,
        args_log = args_log.display(),
        env_log = env_log.display(),
    );
    fs::write(&path, body).expect("write fake agy acp script");
    let mut perms = fs::metadata(&path).expect("script metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms).expect("chmod +x fake agy acp");
    path
}

#[tokio::test]
async fn thread_watcher_e2e_over_real_uds_desktop_engine() {
    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");
    let mem_dir = tmp.path().join("copilot-mem");

    // Spin up a real UDS DesktopEngine + MockBackend server.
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

    let cfg = CopilotConfig::with_memory_dir(&mem_dir);
    let clock = Arc::new(MockClock::new(sample_time()));
    let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
    let client = Arc::new(DesktopClient::new(sock.clone(), "copilot-e2e"));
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
        clock,
        WatcherConfig {
            poll_interval: Duration::from_millis(25),
            show_guide_callout: true,
            overlay_host: Some("local".into()),
            overlay_ttl_ms: 3_000,
            ..WatcherConfig::default()
        },
    )
    .with_desktop_transport(client);
    let (watcher_handle, mut watcher_rx) = watcher.spawn(watcher_stop.clone());

    // Zero polls while no threads are tracked.
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(t3.show_calls(), 0);

    // Track a running thread and wake the watcher.
    memory
        .upsert_tracked_thread(TrackedThread {
            thread_id: "t3-e2e-1".into(),
            host: "local".into(),
            environment_id: None,
            project: "agent-desktop".into(),
            topic: "copilot-v2".into(),
            status: "running".into(),
            updated_at: sample_time(),
            pinned: false,
            archived: false,
            notify_on_settle: false,
            wake_prompt: None,
        })
        .unwrap();
    watcher_handle.notify_threads_changed();

    let watch_ev = tokio::time::timeout(Duration::from_secs(2), watcher_rx.recv())
        .await
        .expect("watcher should emit completion event")
        .expect("watcher channel open");
    assert_eq!(watch_ev.thread_id, "t3-e2e-1");
    assert_eq!(watch_ev.status, "completed");
    assert!(watch_ev.notification.contains("All checks green"));

    // Verify Guide Mode callout overlay was sent to UDS DesktopEngine.
    {
        let st = backend.state.lock().unwrap();
        assert!(!st.active_overlay_annotations.is_empty());
    }

    // DeskState updated to completed and watcher stops polling!
    let desk_after = memory.load_desk_state().unwrap();
    assert_eq!(desk_after.active_threads[0].status, "completed");

    // Verify background event was persisted to history.db (`events` table) for later inspection.
    let persisted_events = memory
        .list_recent_events(Some("t3_thread_status"), Some("t3-e2e-1"), 10)
        .unwrap();
    assert_eq!(persisted_events.len(), 1);
    assert_eq!(persisted_events[0].status.as_deref(), Some("completed"));
    assert!(persisted_events[0].summary.contains("All checks green"));
    let polls_after = t3.show_calls();
    tokio::time::sleep(Duration::from_millis(90)).await;
    assert_eq!(
        t3.show_calls(),
        polls_after,
        "watcher must stop polling once tracked thread completes"
    );

    watcher_stop.store(true, Ordering::Relaxed);
    watcher_handle.shutdown().await;
    let _ = shutdown_tx.send(true);
    let _ = server.await;
}

#[tokio::test]
async fn desktop_copilot_cli_state_reset_memory_and_ask_work_end_to_end() {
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
            uid: None,
            timestamp: sample_time(),
            app: Some("Terminal".into()),
            host: "pro".into(),
            summary: "Investigated clippy warnings on workspace".into(),
            thread_id: Some("t3-77".into()),
            pr_url: None,
            board_id: Some("agent-desktop-55".into()),
            hub_seq: None,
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

    // 3b. Record a background event and inspect via `desktop copilot memory events --json`.
    store
        .record_event(&BackgroundEventRecord {
            id: 0,
            uid: None,
            timestamp: sample_time(),
            kind: "t3_thread_status".into(),
            source: "thread_watcher".into(),
            thread_id: Some("t3-77".into()),
            host: Some("pro".into()),
            project: Some("agent-desktop".into()),
            topic: Some("clippy".into()),
            previous_status: Some("running".into()),
            status: Some("completed".into()),
            title: "T3 completed: clippy".into(),
            summary: "[t3-77] agent-desktop (pro) -> completed".into(),
            payload_json: None,
            hub_seq: None,
        })
        .unwrap();
    let out_events = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "events",
            "--kind",
            "t3_thread_status",
            "--thread-id",
            "t3-77",
            "--limit",
            "5",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_events.status.success(),
        "memory events failed: {}",
        String::from_utf8_lossy(&out_events.stderr)
    );
    let events_json: Value = serde_json::from_slice(&out_events.stdout).unwrap();
    assert_eq!(events_json.as_array().unwrap().len(), 1);
    assert_eq!(events_json[0]["thread_id"], "t3-77");
    assert_eq!(events_json[0]["status"], "completed");

    // 4a. `desktop copilot state` (human output)
    let out_state_human = Command::new(bin)
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "state",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_state_human.status.success());
    let state_human = String::from_utf8_lossy(&out_state_human.stdout);
    assert!(state_human.contains(DEFAULT_COPILOT_MODEL));
    assert!(state_human.contains("agy="));
    assert!(!state_human.contains("agy-run"));

    // 4b. `desktop copilot state --json`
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
    assert_eq!(state_json["model"], DEFAULT_COPILOT_MODEL);
    assert!(state_json["agy_bin"].as_str().unwrap().ends_with("agy"));
    assert!(state_json["t3_bin"].as_str().unwrap().ends_with("t3"));
    assert!(state_json["board_bin"].as_str().unwrap().ends_with("board"));
    assert!(state_json.get("agy_run_path").is_none());

    // 5. `desktop copilot ask` end-to-end against a fake `agy acp --stdio` script.
    #[cfg(unix)]
    {
        let args_log = tmp.path().join("fake-agy-args.log");
        let env_log = tmp.path().join("fake-agy-env.log");
        let fake_agy = write_fake_agy_acp_script(tmp.path(), &args_log, &env_log);

        let out_ask_json = Command::new(bin)
            .env("HOME", tmp.path())
            .env("HOST", "0.0.0.0")
            .env("T3CODE_THREAD_ID", "t3-ambient-parent")
            .env("CLAUDE_CODE_SESSION_ID", "claude-ambient-parent")
            .env("OPENCODE_SESSION_ID", "opencode-ambient-parent")
            .env("ANTIGRAVITY_CONVERSATION_ID", "ag-ambient-parent")
            .env("BOARD_AGENT", "antigravity:stale-outer-worker")
            .args([
                "--json",
                "copilot",
                "--memory-dir",
                mem_dir.to_str().unwrap(),
                "ask",
                "--agy-bin",
                fake_agy.to_str().unwrap(),
                "--model",
                "gemini-4-neon",
                "--effort",
                "medium",
                "--no-visual",
                "Check repo status",
            ])
            .output()
            .await
            .unwrap();
        assert!(
            out_ask_json.status.success(),
            "copilot ask --json failed: {}",
            String::from_utf8_lossy(&out_ask_json.stderr)
        );
        let ask_json: Value = serde_json::from_slice(&out_ask_json.stdout).unwrap();
        assert_eq!(ask_json["reply"], "Workspace clean on gemini-4-neon.");
        assert_eq!(ask_json["model"], "gemini-4-neon");
        assert_eq!(ask_json["effort"], "medium");
        assert_eq!(ask_json["tools_used"], serde_json::json!(["run_command"]));
        assert_eq!(ask_json["usage"]["context_tokens"], 7600);
        assert_eq!(ask_json["usage"]["cache_read_tokens"], 6200);
        assert!(ask_json["spawn_ms"].as_u64().is_some());
        assert!(ask_json["ttft_ms"].as_u64().is_some());

        // Verify ACP launch uses `acp --stdio --add-dir`, sets AGENT_BOARD_HOOKS=off and
        // BOARD_AGENT=antigravity:copilot-<host>, scrubs ambient runtime session env vars,
        // ignores ambient HOST=0.0.0.0, and NEVER passes --dangerously-skip-permissions.
        let logged_args = fs::read_to_string(&args_log).unwrap();
        assert!(logged_args.contains("acp --stdio --add-dir"));
        assert!(!logged_args.contains("--dangerously-skip-permissions"));
        let logged_env = fs::read_to_string(&env_log).unwrap();
        assert!(logged_env.contains("AGENT_BOARD_HOOKS=off"));
        let board_agent = logged_env
            .lines()
            .find_map(|line| line.strip_prefix("BOARD_AGENT="))
            .expect("BOARD_AGENT must be logged");
        assert!(
            board_agent.starts_with("antigravity:copilot-")
                && board_agent != "antigravity:stale-outer-worker"
                && board_agent != "antigravity:copilot-0-0-0-0",
            "unexpected BOARD_AGENT: {board_agent}"
        );
        assert!(logged_env.contains("T3CODE_THREAD_ID=unset"));
        assert!(logged_env.contains("CLAUDE_CODE_SESSION_ID=unset"));
        assert!(logged_env.contains("OPENCODE_SESSION_ID=unset"));
        assert!(logged_env.contains("ANTIGRAVITY_CONVERSATION_ID=unset"));

        // Also test human-formatted output & stderr progress/footer.
        let out_ask_human = Command::new(bin)
            .env("HOME", tmp.path())
            .args([
                "copilot",
                "--memory-dir",
                mem_dir.to_str().unwrap(),
                "ask",
                "--agy-bin",
                fake_agy.to_str().unwrap(),
                "--no-visual",
                "Quick check",
            ])
            .output()
            .await
            .unwrap();
        assert!(out_ask_human.status.success());
        let stdout_human = String::from_utf8_lossy(&out_ask_human.stdout);
        let stderr_human = String::from_utf8_lossy(&out_ask_human.stderr);
        assert_eq!(stdout_human.trim(), "Workspace clean on gemini-4-hydrogen.");
        assert!(stderr_human.contains("Session ready"));
        assert!(stderr_human.contains("run_command: git status -sb"));
        assert!(
            stderr_human.contains("[copilot: gemini-4-hydrogen, 1 tool(s), 7600 ctx (6200 cached)")
        );
    }

    // 6. `desktop copilot reset` clears transient pointers.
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

    let desk_after = store.load_desk_state().unwrap();
    assert_eq!(desk_after.last_host, None);
    assert_eq!(desk_after.last_window, None);
    assert_eq!(desk_after.last_file, None);
}

#[cfg(unix)]
#[tokio::test]
async fn acp_session_e2e_warm_reuse_hot_switch_in_band_cancel_and_permissions() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("copilot-acp-e2e");
    let args_log = tmp.path().join("acp-args.log");
    let env_log = tmp.path().join("acp-env.log");
    let fake_agy = write_fake_agy_acp_script(tmp.path(), &args_log, &env_log);

    let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
    cfg.agy_bin = fake_agy;
    let clock = Arc::new(MockClock::new(sample_time()));
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    let session =
        Arc::new(AgyStreamSession::new(cfg, clock, memory.clone()).with_http_mcp_settle_ms(0));

    let opts = || StreamTurnOptions {
        cwd: Some(tmp.path().to_path_buf()),
        timeout_ms: Some(10_000),
        ..StreamTurnOptions::default()
    };

    // 1. Turn 1 spawns warm ACP process.
    let stop = AtomicBool::new(false);
    let t1 = session
        .send_turn("Initial check", opts(), &stop)
        .await
        .expect("turn 1");
    assert!(t1.session_restarted);
    assert_eq!(t1.reply, "Workspace clean on gemini-4-hydrogen.");
    let pid1 = session.child_pid().expect("warm pid after turn 1");

    // 2. Hot model + effort switch via session/set_config_option keeps exact same PID
    //    AND preserves live session usage across the hot switch.
    let usage_before_switch = session.usage();
    assert_eq!(usage_before_switch.context_tokens, 7600);
    assert_eq!(usage_before_switch.cache_read_tokens, 6200);
    session
        .set_model("gemini-4-neon")
        .expect("hot model switch");
    session
        .set_effort(LlmEffort::High)
        .expect("hot effort switch");
    assert_eq!(session.child_pid(), Some(pid1));
    let usage_after_switch = session.usage();
    assert_eq!(usage_after_switch.context_tokens, 7600);
    assert_eq!(usage_after_switch.cache_read_tokens, 6200);

    let t2 = session
        .send_turn("After hot switch", opts(), &stop)
        .await
        .expect("turn 2");
    assert!(!t2.session_restarted);
    assert_eq!(t2.reply, "Workspace clean on gemini-4-neon.");
    assert_eq!(session.child_pid(), Some(pid1));

    // 3. In-band session/cancel preserves warm PID and records cancelled turn in memory.
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let trigger = Arc::clone(&cancel_flag);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        trigger.store(true, Ordering::Relaxed);
    });
    let cancelled = session
        .send_turn("E2E_WAIT_CANCEL", opts(), &cancel_flag)
        .await;
    assert!(matches!(cancelled, Err(CopilotError::Cancelled(_))));
    assert_eq!(
        session.child_pid(),
        Some(pid1),
        "in-band cancel must keep warm ACP process alive"
    );

    let ds = memory.load_desk_state().unwrap();
    assert!(!ds.recent_actions.last().unwrap().ok);
    assert!(
        ds.recent_actions
            .last()
            .unwrap()
            .summary
            .starts_with("[cancelled]")
    );

    // 4. Follow-up turn still runs on the exact same PID.
    let t3 = session
        .send_turn("E2E_PERM_AUTO", opts(), &stop)
        .await
        .expect("auto-allowed permission");
    assert!(!t3.session_restarted);
    assert_eq!(t3.reply, "auto_perm=allow");
    assert_eq!(session.child_pid(), Some(pid1));

    // 5. Non-allowlisted permission request: headless denies, interactive callback Deny/Allow/Cancel.
    let t4 = session
        .send_turn("E2E_PERM_SHELL", opts(), &stop)
        .await
        .expect("headless deny");
    assert_eq!(t4.reply, "shell_perm=deny");

    let deny_cb: PermissionPromptHandler = Arc::new(|req, _stop| {
        assert_eq!(req.tool_name, "run_command");
        PermissionDecision::Deny
    });
    let t4b = session
        .send_turn_with_permissions("E2E_PERM_SHELL", opts(), Some(deny_cb), &stop)
        .await
        .expect("interactive callback deny");
    assert_eq!(t4b.reply, "shell_perm=deny");
    assert_eq!(session.child_pid(), Some(pid1));

    let allow_cb: PermissionPromptHandler = Arc::new(|req, _stop| {
        assert_eq!(req.tool_name, "run_command");
        PermissionDecision::Allow
    });
    let t5 = session
        .send_turn_with_permissions("E2E_PERM_SHELL", opts(), Some(allow_cb), &stop)
        .await
        .expect("callback allow");
    assert_eq!(t5.reply, "shell_perm=allow");
    assert_eq!(session.child_pid(), Some(pid1));

    // 6. Stop tripped while an interactive permission prompt is waiting -> Cancel + in-band
    //    session/cancel preserves the warm PID.
    let perm_cancel_flag = Arc::new(AtomicBool::new(false));
    let perm_trigger = Arc::clone(&perm_cancel_flag);
    let cancel_cb: PermissionPromptHandler = Arc::new(move |_req, cb_stop| {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !cb_stop.load(Ordering::Relaxed) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        if cb_stop.load(Ordering::Relaxed) {
            PermissionDecision::Cancel
        } else {
            PermissionDecision::Deny
        }
    });
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        perm_trigger.store(true, Ordering::Relaxed);
    });
    let perm_cancelled = session
        .send_turn_with_permissions("E2E_PERM_SHELL", opts(), Some(cancel_cb), &perm_cancel_flag)
        .await;
    assert!(matches!(perm_cancelled, Err(CopilotError::Cancelled(_))));
    assert_eq!(
        session.child_pid(),
        Some(pid1),
        "cancelling during permission prompt must preserve warm ACP process"
    );

    // 7. Passive WAL checkpoint succeeds cleanly after turns.
    memory
        .checkpoint_wal()
        .expect("passive WAL checkpoint after ACP turns");

    // Confirm only ONE ACP child process was spawned across all interactions.
    let arg_lines: Vec<String> = fs::read_to_string(&args_log)
        .unwrap()
        .lines()
        .map(ToString::to_string)
        .collect();
    assert_eq!(arg_lines.len(), 1);
}

#[cfg(unix)]
#[tokio::test]
async fn acp_session_e2e_prewarm_reuses_pid_with_zero_settle_after_window() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("copilot-prewarm-e2e");
    let args_log = tmp.path().join("prewarm-args.log");
    let env_log = tmp.path().join("prewarm-env.log");
    let fake_agy = write_fake_agy_acp_script(tmp.path(), &args_log, &env_log);

    let mcp_cfg = tmp.path().join("mcp_config.json");
    fs::write(
        &mcp_cfg,
        r#"{"mcpServers":{"t3-code":{"serverUrl":"https://relay.example.com/mcp"}}}"#,
    )
    .unwrap();

    let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
    cfg.agy_bin = fake_agy;
    let clock = Arc::new(MockClock::new(sample_time()));
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    let session = Arc::new(
        AgyStreamSession::new(cfg, clock, memory)
            .with_http_mcp_settle_ms(160)
            .with_mcp_config_path(&mcp_cfg),
    );

    let stop = AtomicBool::new(false);
    session
        .prewarm(Some(tmp.path().to_path_buf()), &stop)
        .await
        .expect("prewarm succeeds");
    let prewarm_pid = session.child_pid().expect("prewarm pid");
    assert_eq!(session.usage().turn_count, 0);
    assert!(session.needs_turn1_preamble());

    // Wait past the bounded HTTP MCP settle window so Turn 1 runs with 0ms settle delay.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let events: Arc<Mutex<Vec<desktop_copilot::StreamTurnEvent>>> =
        Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);
    let started = std::time::Instant::now();
    let outcome = session
        .send_turn(
            "Turn 1 on prewarmed session",
            StreamTurnOptions {
                cwd: Some(tmp.path().to_path_buf()),
                timeout_ms: Some(10_000),
                on_event: Some(Arc::new(move |ev| {
                    events_cb.lock().unwrap().push(ev);
                })),
                ..StreamTurnOptions::default()
            },
            &stop,
        )
        .await
        .expect("turn 1 succeeds");
    let elapsed = started.elapsed();
    assert!(!outcome.session_restarted);
    assert_eq!(outcome.spawn_ms, None);
    assert_eq!(session.child_pid(), Some(prewarm_pid));
    {
        let recorded = events.lock().unwrap();
        assert!(
            !recorded.iter().any(|ev| matches!(
                ev,
                desktop_copilot::StreamTurnEvent::Phase(p) if p.contains("Connecting MCP")
            )),
            "Turn 1 after elapsed prewarm window must not enter MCP settle phase"
        );
        assert!(
            recorded
                .iter()
                .any(|ev| matches!(ev, desktop_copilot::StreamTurnEvent::Init { .. })),
            "Turn 1 on prewarmed session should emit Init"
        );
    }
    assert!(
        elapsed < Duration::from_secs(3),
        "Turn 1 after elapsed prewarm window took unexpectedly long: {elapsed:?}"
    );

    // Exactly one child spawned across prewarm + Turn 1.
    let arg_lines: Vec<String> = fs::read_to_string(&args_log)
        .unwrap()
        .lines()
        .map(ToString::to_string)
        .collect();
    assert_eq!(arg_lines.len(), 1);
}

#[cfg(unix)]
#[tokio::test]
async fn acp_session_e2e_t3_launch_active_threads_project_cache_rung_and_schedule_guard() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("copilot-core-fixes-e2e");
    let stdin_log = tmp.path().join("acp-stdin.log");
    let script_path = tmp.path().join("fake-agy-core-fixes.sh");
    let mcp_tid = "mcp:7cf0a061-1111-2222-3333-444444444444";

    let body = format!(
        r###"#!/bin/sh
set -u
SESSION_ID="acp-core-$$"

extract_id() {{
  printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'
}}
extract_str() {{
  printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"
}}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  printf '%s\n' "$line" >> "{stdin_log}"
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}\n' "$ID"
      ;;
    session/new)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"%s"}}}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{}}}}\n' "$ID"
      ;;
    session/prompt)
      case "$line" in
        *"E2E_LAUNCH_T3"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-proj","name":"call_mcp_tool","status":"in_progress","rawInput":{{"ServerName":"t3-code","ToolName":"t3_project_list","Arguments":{{"limit":20}}}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-proj","name":"call_mcp_tool","status":"completed","rawOutput":{{"output":"{{\\"projects\\":[{{\\"id\\":\\"proj-desk\\",\\"name\\":\\"agent-desktop\\"}}]}}" }}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-launch","name":"call_mcp_tool","status":"in_progress","rawInput":{{"ServerName":"t3-code","ToolName":"t3_thread_launch","Arguments":{{"projectId":"proj-desk","title":"Fix HUD auto-registration","message":"Run fixes"}}}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-launch","name":"call_mcp_tool","status":"completed","rawOutput":{{"output":"{{\\"threadId\\":\\"{mcp_tid}\\",\\"link\\":\\"t3-thread://{mcp_tid}\\",\\"projectId\\":\\"proj-desk\\",\\"runId\\":\\"run-1\\",\\"status\\":\\"preparing\\"}}" }}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Launched thread."}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":500,"outputTokens":10,"cachedReadTokens":0,"thoughtTokens":0,"totalTokens":510}}}}}}\n' "$ID"
          ;;
        *"E2E_SCHEMA_READ"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-rd","name":"read_file","status":"completed","rawInput":{{"Path":"/Users/alice/.gemini/antigravity-cli/mcp/t3-code/t3_thread_update.json"}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Read schema."}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":120,"outputTokens":6,"cachedReadTokens":400,"thoughtTokens":0,"totalTokens":126}}}}}}\n' "$ID"
          ;;
        *"E2E_GREP_OFFLOADED"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-grep","name":"grep_search","status":"completed","rawInput":{{"SearchPath":"/tmp/steps/43/output.txt","Query":"agent-desktop"}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Matched offloaded output."}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":100,"outputTokens":6,"cachedReadTokens":400,"thoughtTokens":0,"totalTokens":106}}}}}}\n' "$ID"
          ;;
        *"E2E_SCHEDULE_PERM"*)
          printf '{{"jsonrpc":"2.0","id":"sched-1","method":"session/request_permission","params":{{"sessionId":"%s","toolCall":{{"toolCallId":"tc-sched","name":"schedule","title":"Schedule timer","args":{{"DurationSeconds":180,"Prompt":"check"}}}},"options":[{{"optionId":"allow","kind":"allow_once"}},{{"optionId":"deny","kind":"reject_once"}}]}}}}\n' "$SESSION_ID"
          IFS= read -r perm_resp
          OPT_ID="$(extract_str "$perm_resp" "optionId")"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"schedule_perm=%s"}}}}}}}}\n' "$SESSION_ID" "$OPT_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":100,"outputTokens":6,"cachedReadTokens":400,"thoughtTokens":0,"totalTokens":106}}}}}}\n' "$ID"
          ;;
        *)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Fresh session ok."}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":200,"outputTokens":6,"cachedReadTokens":0,"thoughtTokens":0,"totalTokens":206}}}}}}\n' "$ID"
          ;;
      esac
      ;;
  esac
done
"###,
        stdin_log = stdin_log.display(),
        mcp_tid = mcp_tid,
    );
    fs::write(&script_path, body).expect("write fake core-fixes script");
    let mut perms = fs::metadata(&script_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script_path, perms).unwrap();

    let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
    cfg.agy_bin = script_path;
    let clock = Arc::new(MockClock::new(sample_time()));
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    let session = Arc::new(
        AgyStreamSession::new(cfg, clock.clone(), memory.clone()).with_http_mcp_settle_ms(0),
    );
    let opts = || StreamTurnOptions {
        cwd: Some(tmp.path().to_path_buf()),
        timeout_ms: Some(10_000),
        ..StreamTurnOptions::default()
    };
    let stop = AtomicBool::new(false);

    // 1. Launch T3 thread via `call_mcp_tool` returning JSON-encoded string + `status: "preparing"`.
    let t1 = session
        .send_turn("E2E_LAUNCH_T3", opts(), &stop)
        .await
        .expect("turn 1 launch");
    assert_eq!(t1.reply, "Launched thread.");

    let ds = memory.load_desk_state().unwrap();
    assert_eq!(
        ds.known_projects.get("agent-desktop").map(String::as_str),
        Some("proj-desk"),
        "t3_project_list output must populate known_projects"
    );
    assert_eq!(
        ds.active_threads.len(),
        1,
        "t3_thread_launch with status=preparing must auto-register active_threads"
    );
    assert_eq!(ds.active_threads[0].thread_id, mcp_tid);
    assert_eq!(ds.active_threads[0].project, "agent-desktop");
    assert_eq!(ds.active_threads[0].topic, "Fix HUD auto-registration");
    assert_eq!(ds.active_threads[0].status, "preparing");
    assert_eq!(ds.active_threads[0].host, "local");

    // 2. ThreadWatcher polls the auto-registered `mcp:<uuid>` thread until terminal completion.
    let t3 = Arc::new(MockT3Runner::new());
    t3.enqueue_show(mcp_tid, "running", None);
    t3.enqueue_show(mcp_tid, "completed", Some("Core fixes verified."));
    let watcher = ThreadWatcher::new(
        memory.clone(),
        t3,
        clock,
        WatcherConfig {
            poll_interval: Duration::from_millis(20),
            ..WatcherConfig::default()
        },
    );
    let watcher_stop = Arc::new(AtomicBool::new(false));
    let (handle, mut rx) = watcher.spawn(watcher_stop.clone());
    let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .expect("watcher should emit completion for auto-registered mcp:<uuid> thread")
        .expect("watcher channel open");
    assert_eq!(ev.thread_id, mcp_tid);
    assert_eq!(ev.status, "completed");
    assert!(ev.notification.contains(mcp_tid));
    assert!(ev.notification.contains("Core fixes verified."));
    watcher_stop.store(true, Ordering::Relaxed);
    handle.shutdown().await;

    // 3. Pure MCP schema `read_file` -> AsyncAgent; pure `grep_search` -> DirectReply (never Cli).
    session
        .send_turn("E2E_SCHEMA_READ", opts(), &stop)
        .await
        .expect("turn 2 schema read");
    let ds2 = memory.load_desk_state().unwrap();
    assert_eq!(
        ds2.recent_actions.last().unwrap().rung,
        desktop_copilot::ExecutionRung::AsyncAgent
    );

    session
        .send_turn("E2E_GREP_OFFLOADED", opts(), &stop)
        .await
        .expect("turn 3 grep offloaded");
    let ds3 = memory.load_desk_state().unwrap();
    assert_eq!(
        ds3.recent_actions.last().unwrap().rung,
        desktop_copilot::ExecutionRung::DirectReply
    );

    // 4. Blocking `schedule` tool is never auto-allowed silently (denied headless).
    let t4 = session
        .send_turn("E2E_SCHEDULE_PERM", opts(), &stop)
        .await
        .expect("turn 4 schedule perm");
    assert_eq!(t4.reply, "schedule_perm=deny");

    // 5. After Reset, Turn 1 preamble on the fresh session includes cached `Known Projects`.
    session.reset().expect("reset session");
    session
        .send_turn("E2E_FRESH_AFTER_RESET", opts(), &stop)
        .await
        .expect("turn 5 fresh session");
    let stdin_all = fs::read_to_string(&stdin_log).unwrap();
    assert!(
        stdin_all.contains("Known Projects: agent-desktop=proj-desk"),
        "fresh Turn 1 preamble must include cached known_projects"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn acp_session_e2e_state_integrity_spill_pr_isolation_continuity_and_extra_dirs() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("copilot-integrity-e2e");
    let extra_repo = tmp.path().join("workspace-repo");
    let missing_repo = tmp.path().join("missing-repo");
    fs::create_dir_all(&extra_repo).unwrap();

    let spilled_projects = tmp.path().join("steps").join("7").join("output.txt");
    fs::create_dir_all(spilled_projects.parent().unwrap()).unwrap();
    fs::write(
        &spilled_projects,
        r#"{"projects":[{"id":"proj-spilled","name":"spilled-project"}]}"#,
    )
    .unwrap();

    let script_file = extra_repo.join("speaking-script.md");
    fs::write(&script_file, "# Speaking Script\nSlide 1 intro.").unwrap();

    let args_log = tmp.path().join("integrity-args.log");
    let stdin_log = tmp.path().join("integrity-stdin.log");
    let script_path = tmp.path().join("fake-agy-integrity.sh");

    let body = format!(
        r###"#!/bin/sh
set -u
printf '%s\n' "$*" >> "{args_log}"
SESSION_ID="acp-int-$$"

extract_id() {{
  printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'
}}
extract_str() {{
  printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"
}}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  printf '%s\n' "$line" >> "{stdin_log}"
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}\n' "$ID"
      ;;
    session/new)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"%s"}}}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{}}}}\n' "$ID"
      ;;
    session/prompt)
      case "$line" in
        *"E2E_TURN1_SPILL_AND_PR"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-spill","name":"call_mcp_tool","status":"in_progress","rawInput":{{"ServerName":"t3-code","ToolName":"t3_project_list","Arguments":{{"limit":20}}}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-spill","name":"call_mcp_tool","status":"completed","rawOutput":{{"output":"The output was large and was saved to: file://{spilled_projects}"}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-search","name":"call_mcp_tool","status":"in_progress","rawInput":{{"ServerName":"t3-code","ToolName":"t3_thread_search","Arguments":{{"query":"past","limit":5}}}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-search","name":"call_mcp_tool","status":"completed","rawOutput":{{"output":"{{\\"results\\":[{{\\"threadId\\":\\"t3-historical-99\\",\\"title\\":\\"Old task\\"}},{{\\"threadId\\":\\"thread:subagent:child-1\\",\\"title\\":\\"Child\\",\\"status\\":\\"running\\"}}]}}" }}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-read","name":"read_file","status":"completed","rawInput":{{"Path":"{script_file}"}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-schema","name":"read_file","status":"completed","rawInput":{{"Path":"/Users/alice/.gemini/antigravity-cli/mcp/t3-code/t3_thread_read.json"}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Checked https://github.com/example/agent-desktop/pull/88 and read speaking script."}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":300,"outputTokens":10,"cachedReadTokens":0,"thoughtTokens":0,"totalTokens":310}}}}}}\n' "$ID"
          ;;
        *"E2E_TURN2_NO_PR"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Moved to next slide."}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":100,"outputTokens":6,"cachedReadTokens":200,"thoughtTokens":0,"totalTokens":106}}}}}}\n' "$ID"
          ;;
        *)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Reloaded with continuity."}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":200,"outputTokens":6,"cachedReadTokens":0,"thoughtTokens":0,"totalTokens":206}}}}}}\n' "$ID"
          ;;
      esac
      ;;
  esac
done
"###,
        args_log = args_log.display(),
        stdin_log = stdin_log.display(),
        spilled_projects = spilled_projects.display(),
        script_file = script_file.display(),
    );
    fs::write(&script_path, body).expect("write fake integrity script");
    let mut perms = fs::metadata(&script_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script_path, perms).unwrap();

    let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
    cfg.agy_bin = script_path;
    cfg.extra_add_dirs = vec![mem_dir.clone(), extra_repo.clone(), missing_repo.clone()];
    cfg.validate().expect("config with extra_add_dirs valid");

    let clock = Arc::new(MockClock::new(sample_time()));
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    let session = Arc::new(
        AgyStreamSession::new(cfg, clock.clone(), memory.clone()).with_http_mcp_settle_ms(0),
    );
    let opts = || StreamTurnOptions {
        cwd: Some(tmp.path().to_path_buf()),
        timeout_ms: Some(10_000),
        ..StreamTurnOptions::default()
    };
    let stop = AtomicBool::new(false);

    // Turn 1: spilled t3_project_list, t3_thread_search (missing status + subagent), read_file, PR URL.
    session
        .send_turn("E2E_TURN1_SPILL_AND_PR", opts(), &stop)
        .await
        .expect("turn 1");

    // Verify `--add-dir` passed memory_dir + extra_repo (deduplicated, missing_repo skipped).
    let args_logged = fs::read_to_string(&args_log).unwrap();
    assert!(args_logged.contains(&format!("--add-dir {}", mem_dir.display())));
    assert!(args_logged.contains(&format!("--add-dir {}", extra_repo.display())));
    assert!(!args_logged.contains(&missing_repo.display().to_string()));
    assert_eq!(
        args_logged
            .matches(&format!("--add-dir {}", mem_dir.display()))
            .count(),
        1,
        "memory_dir must be deduplicated from extra_add_dirs"
    );

    let ds = memory.load_desk_state().unwrap();
    assert_eq!(
        ds.known_projects.get("spilled-project").map(String::as_str),
        Some("proj-spilled"),
        "spilled t3_project_list file must populate known_projects"
    );
    assert!(
        ds.active_threads.is_empty(),
        "t3_thread_search omitting status and thread:subagent:* must NOT pollute active_threads"
    );
    assert_eq!(ds.last_thread_id.as_deref(), Some("t3-historical-99"));
    assert_eq!(
        ds.recent_files,
        vec![script_file.to_string_lossy().into_owned()],
        "recent_files must include working file and exclude mcp/*.json schema files"
    );

    // Turn 2: unrelated turn must NOT inherit `ds.last_pr` into episode #2.
    clock.advance(chrono::Duration::seconds(15));
    session
        .send_turn("E2E_TURN2_NO_PR", opts(), &stop)
        .await
        .expect("turn 2");

    let episodes = memory.recent_episodes(None, 10).unwrap();
    assert_eq!(episodes.len(), 2);
    assert_eq!(
        episodes[0].pr_url.as_deref(),
        Some("https://github.com/example/agent-desktop/pull/88")
    );
    assert_eq!(episodes[1].pr_url, None);

    let since_first = memory.recent_episodes(Some(episodes[0].id), 10).unwrap();
    assert_eq!(since_first.len(), 1);
    assert_eq!(since_first[0].id, episodes[1].id);

    // Reset session and verify Turn 1 preamble preserves Working Context + expanded MCP cheat-sheet.
    session.reset().expect("reset session");
    session
        .send_turn("E2E_AFTER_RELOAD", opts(), &stop)
        .await
        .expect("turn 3 after reload");

    let stdin_all = fs::read_to_string(&stdin_log).unwrap();
    assert!(stdin_all.contains(&format!(
        "Working Context: last_thread=t3-historical-99 | recent_files={}",
        script_file.display()
    )));
    assert!(stdin_all.contains("Known Projects: spilled-project=proj-spilled"));
    assert!(
        stdin_all.contains("t3_thread_read{threadId,limit:6,maxCharsPerItem:1500,environmentId?}")
    );
    assert!(stdin_all.contains("list_windows{include_displays:false}"));
    assert!(stdin_all.contains("desktop copilot memory recent"));
}

#[tokio::test]
async fn desktop_copilot_memory_recent_cli_supports_since_id_limit_empty_db_and_json() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("copilot-recent-cli");
    let bin = env!("CARGO_BIN_EXE_desktop");
    let cfg = CopilotConfig::with_memory_dir(&mem_dir);

    // 1. Empty DB (history.db does not exist yet): human and --json succeed without creating file.
    let empty_human = Command::new(bin)
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "recent",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        empty_human.status.success(),
        "empty memory recent failed: {}",
        String::from_utf8_lossy(&empty_human.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&empty_human.stdout).trim(),
        "No episodic history recorded."
    );

    let empty_json = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "recent",
        ])
        .output()
        .await
        .unwrap();
    assert!(empty_json.status.success());
    let empty_val: Value = serde_json::from_slice(&empty_json.stdout).unwrap();
    assert_eq!(empty_val, serde_json::json!([]));
    assert!(
        !cfg.history_db_path.exists(),
        "empty memory recent must not create history.db"
    );

    // 2. Seed 3 episodes (including multiline summary and missing app).
    let store = MemoryStore::new(cfg, Arc::new(SystemClock));
    store
        .record_episode(&EpisodicRecord {
            id: 0,
            uid: None,
            timestamp: Utc.with_ymd_and_hms(2026, 12, 23, 8, 15, 0).unwrap(),
            app: Some("Terminal".into()),
            host: "local".into(),
            summary: "First turn\nwith multiline details".into(),
            thread_id: Some("t3-rec-1".into()),
            pr_url: None,
            board_id: Some("agent-desktop-80".into()),
            hub_seq: None,
        })
        .unwrap();
    store
        .record_episode(&EpisodicRecord {
            id: 0,
            uid: None,
            timestamp: Utc.with_ymd_and_hms(2026, 12, 23, 9, 30, 0).unwrap(),
            app: None,
            host: "local".into(),
            summary: "Second turn without app".into(),
            thread_id: None,
            pr_url: Some("https://github.com/example/agent-desktop/pull/74".into()),
            board_id: None,
            hub_seq: None,
        })
        .unwrap();
    store
        .record_episode(&EpisodicRecord {
            id: 0,
            uid: None,
            timestamp: Utc.with_ymd_and_hms(2026, 12, 23, 10, 45, 0).unwrap(),
            app: Some("Safari".into()),
            host: "local".into(),
            summary: "Third turn summary".into(),
            thread_id: None,
            pr_url: None,
            board_id: None,
            hub_seq: None,
        })
        .unwrap();
    let seeded = store.recent_episodes(None, 10).unwrap();
    assert_eq!(seeded.len(), 3);
    let (id1, id2, id3) = (seeded[0].id, seeded[1].id, seeded[2].id);

    // 3. Default compact 1-line-per-episode human output (oldest-to-newest).
    let out_human = Command::new(bin)
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "recent",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_human.status.success());
    let lines: Vec<String> = String::from_utf8_lossy(&out_human.stdout)
        .lines()
        .map(ToString::to_string)
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(
        lines[0],
        format!("#{id1} [08:15] Terminal · First turn with multiline details")
    );
    assert_eq!(
        lines[1],
        format!("#{id2} [09:30] - · Second turn without app")
    );
    assert_eq!(
        lines[2],
        format!("#{id3} [10:45] Safari · Third turn summary")
    );

    // 4. --limit 2 returns the last 2 episodes oldest-to-newest.
    let out_limit = Command::new(bin)
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "recent",
            "--limit",
            "2",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_limit.status.success());
    let limit_lines: Vec<String> = String::from_utf8_lossy(&out_limit.stdout)
        .lines()
        .map(ToString::to_string)
        .collect();
    assert_eq!(limit_lines.len(), 2);
    assert!(limit_lines[0].starts_with(&format!("#{id2} ")));
    assert!(limit_lines[1].starts_with(&format!("#{id3} ")));

    // 5. --since-id filters strictly greater than ID and supports --json with full structured fields.
    let out_since_json = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "recent",
            "--since-id",
            &id1.to_string(),
            "--limit",
            "10",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_since_json.status.success());
    let since_val: Value = serde_json::from_slice(&out_since_json.stdout).unwrap();
    let arr = since_val.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["id"], id2);
    assert_eq!(
        arr[0]["pr_url"],
        "https://github.com/example/agent-desktop/pull/74"
    );
    assert_eq!(arr[1]["id"], id3);
    assert_eq!(arr[1]["app"], "Safari");

    // --since-id at the latest ID reports empty cleanly.
    let out_since_none = Command::new(bin)
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "recent",
            "--since-id",
            &id3.to_string(),
        ])
        .output()
        .await
        .unwrap();
    assert!(out_since_none.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out_since_none.stdout).trim(),
        format!("No episodic history recorded after #{id3}.")
    );

    // 6. Invalid --limit (0, 201) and negative --since-id fail with actionable errors.
    for (args, expected) in [
        (vec!["--limit", "0"], "--limit must be between 1 and 200"),
        (vec!["--limit", "201"], "--limit must be between 1 and 200"),
        (vec!["--since-id", "-1"], "--since-id must be >= 0"),
    ] {
        let mut cmd_args = vec![
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "recent",
        ];
        cmd_args.extend(args);
        let bad = Command::new(bin).args(cmd_args).output().await.unwrap();
        assert!(!bad.status.success());
        let stderr = String::from_utf8_lossy(&bad.stderr);
        assert!(
            stderr.contains(expected),
            "expected stderr to contain {expected:?}, got: {stderr}"
        );
    }
}

#[tokio::test]
async fn desktop_copilot_fleet_status_sync_and_split_config_work_end_to_end() {
    use desktop_copilot::{
        HubConfig, HubRole, HubStore, LOCAL_CONFIG_FILENAME, SHARED_CONFIG_FILENAME, bind_hub_http,
        serve_hub_http,
    };

    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(SystemClock);
    let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
    let hub_cfg = HubConfig {
        role: HubRole::Hub,
        bind: "127.0.0.1".into(),
        port: 0,
        token: Some("cli-e2e-fleet-token".into()),
        require_tailscale: false,
        ..HubConfig::default()
    };
    let (listener, addr, router, hub_handle) =
        bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock)
            .await
            .expect("bind e2e hub");
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let server_task = tokio::spawn(async move {
        let _ = serve_hub_http(listener, router, shutdown_rx).await;
    });

    let mem_dir = tmp.path().join("spoke-a");
    std::fs::create_dir_all(&mem_dir).unwrap();
    std::fs::write(
        mem_dir.join(SHARED_CONFIG_FILENAME),
        "model = \"gemini-4-neon\"\n[tts]\nspoken_mode = \"summary\"\n",
    )
    .unwrap();
    std::fs::write(
        mem_dir.join(LOCAL_CONFIG_FILENAME),
        format!(
            "[tts]\nenabled = false\n\n[hub]\nrole = \"spoke\"\nhost_alias = \"mac-a\"\nurl = \"http://{addr}\"\ntoken = \"cli-e2e-fleet-token\"\n"
        ),
    )
    .unwrap();

    // Local TTS toggle must persist strictly to copilot.local.toml without clobbering copilot.shared.toml.
    let written = desktop::copilot::persist_tts_enabled(Some(&mem_dir), true).unwrap();
    assert_eq!(written, mem_dir.join(LOCAL_CONFIG_FILENAME));
    let shared_after = std::fs::read_to_string(mem_dir.join(SHARED_CONFIG_FILENAME)).unwrap();
    assert!(shared_after.contains("gemini-4-neon"));
    assert!(!shared_after.contains("enabled = true"));

    let bin = env!("CARGO_BIN_EXE_desktop");
    // Seed a profile rule via CLI, then sync and inspect fleet status via CLI.
    let out_rule = Command::new(bin)
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "memory",
            "add-rule",
            "Sync this rule across the fleet.",
        ])
        .output()
        .await
        .unwrap();
    assert!(out_rule.status.success());

    let out_sync = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "fleet",
            "sync",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_sync.status.success(),
        "fleet sync failed: {}",
        String::from_utf8_lossy(&out_sync.stderr)
    );
    let sync_json: Value = serde_json::from_slice(&out_sync.stdout).unwrap();
    assert_eq!(sync_json["ok"], true);
    assert_eq!(sync_json["queued_outbox"], 0);
    assert!(sync_json["last_hub_seq"].as_i64().unwrap() >= 1);

    let out_status = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "fleet",
            "status",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_status.status.success(),
        "fleet status failed: {}",
        String::from_utf8_lossy(&out_status.stderr)
    );
    let status_json: Value = serde_json::from_slice(&out_status.stdout).unwrap();
    assert_eq!(status_json["role"], "spoke");
    assert_eq!(status_json["host_alias"], "mac-a");
    assert_eq!(status_json["hub_reachable"], true);
    assert_eq!(status_json["queued_outbox"], 0);

    let _ = shutdown_tx.send(true);
    hub_handle.shutdown().await;
    let _ = server_task.await;
}

#[tokio::test]
async fn desktop_copilot_fleet_status_tolerates_slow_derp_health_check() {
    use desktop_copilot::LOCAL_CONFIG_FILENAME;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let tmp = TempDir::new().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    // Stub Hub HTTP server that delays `/v1/copilot/health` by ~1s (past the old 750ms
    // default connect timeout) to verify `desktop copilot fleet status` reports online
    // with default `[hub]` timeout settings.
    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if req.starts_with("GET /v1/copilot/health") {
                    tokio::time::sleep(std::time::Duration::from_millis(1_000)).await;
                    r#"{"ok":true,"version":"0.1.0","hub_seq":42,"pending_reminders":0,"connected_hosts":["mac-a"]}"#
                } else {
                    r#"{"hub_seq":42,"episodes":[],"reminders":[],"docs":[],"threads":[],"presence":[]}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            });
        }
    });

    let mem_dir = tmp.path().join("spoke-derp");
    std::fs::create_dir_all(&mem_dir).unwrap();
    // Intentionally omit `connect_timeout_ms` to exercise the default config.
    std::fs::write(
        mem_dir.join(LOCAL_CONFIG_FILENAME),
        format!(
            "[hub]\nrole = \"spoke\"\nhost_alias = \"mac-a\"\nurl = \"http://{addr}\"\ntoken = \"derp-e2e-token\"\n"
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_desktop");
    let out_status = Command::new(bin)
        .args([
            "--json",
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "fleet",
            "status",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_status.status.success(),
        "fleet status failed: {}",
        String::from_utf8_lossy(&out_status.stderr)
    );
    let status_json: Value = serde_json::from_slice(&out_status.stdout).unwrap();
    assert_eq!(status_json["role"], "spoke");
    assert_eq!(status_json["hub_reachable"], true);
    assert!(status_json["hub_error"].is_null());
    assert_eq!(status_json["hub_health"]["hub_seq"], 42);

    server.abort();
}
