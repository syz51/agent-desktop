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
    CliCommandOutput, CopilotConfig, CopilotError, DEFAULT_COPILOT_MODEL, EpisodicRecord,
    MemoryStore, MockClock, T3Runner, T3ThreadSummary, ThreadWatcher, TrackedThread, WatcherConfig,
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
                title: "Copilot v2 Integration".into(),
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
            title: "Copilot v2 Integration".into(),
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

#[cfg(unix)]
fn write_fake_agy_script(dir: &Path, args_log: &Path) -> PathBuf {
    let path = dir.join("fake-agy.sh");
    let body = format!(
        r###"#!/bin/sh
set -u
printf '%s\n' "$*" >> "{args_log}"
MODEL="gemini-4-hydrogen"
PREV=""
for arg in "$@"; do
  if [ "$PREV" = "--model" ]; then
    MODEL="$arg"
  fi
  PREV="$arg"
done
printf '{{"event":"init","conversation_id":"conv-e2e","init":{{"model":"%s","cwd":"/tmp","tools":["run_command","desktop_overlay"]}}}}\n' "$MODEL"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  printf '{{"event":"step_update","step_update":{{"conversation_id":"conv-e2e","step_index":1,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{{"name":"run_command","parameters":{{"CommandLine":"git status -sb"}}}}}}}}\n'
  printf '{{"event":"step_update","step_update":{{"conversation_id":"conv-e2e","step_index":1,"state":"DONE","step_type":"tool","tool_name":"run_command","duration_seconds":0.18,"tool_info":{{"name":"run_command","parameters":{{"CommandLine":"git status -sb"}},"output":"## main"}}}}}}\n'
  printf '{{"event":"step_update","step_update":{{"conversation_id":"conv-e2e","step_index":2,"state":"ACTIVE","step_type":"agent_response","text_delta":"Workspace clean on "}}}}\n'
  printf '{{"event":"step_update","step_update":{{"conversation_id":"conv-e2e","step_index":2,"state":"DONE","step_type":"agent_response","text_delta":"%s.","duration_seconds":0.32,"usage":{{"input_tokens":1400,"output_tokens":18,"thinking_tokens":8,"cache_read_tokens":6200,"total_tokens":1418}}}}}}\n' "$MODEL"
  printf '{{"event":"result","result":{{"conversation_id":"conv-e2e","status":"SUCCESS","response":"Workspace clean on %s.\\n","duration_seconds":0.55,"num_turns":1,"usage":{{"input_tokens":1400,"output_tokens":18,"thinking_tokens":8,"cache_read_tokens":6200,"total_tokens":1418}}}}}}\n' "$MODEL"
done
"###,
        args_log = args_log.display(),
    );
    fs::write(&path, body).expect("write fake agy script");
    let mut perms = fs::metadata(&path).expect("script metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms).expect("chmod +x fake agy");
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
            project: "agent-desktop".into(),
            topic: "copilot-v2".into(),
            status: "running".into(),
            updated_at: sample_time(),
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
            timestamp: sample_time(),
            app: Some("Terminal".into()),
            host: "pro".into(),
            summary: "Investigated clippy warnings on workspace".into(),
            thread_id: Some("t3-77".into()),
            pr_url: None,
            board_id: Some("agent-desktop-55".into()),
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

    // 5. `desktop copilot ask` end-to-end against a fake `agy` stream-json script.
    #[cfg(unix)]
    {
        let args_log = tmp.path().join("fake-agy-args.log");
        let fake_agy = write_fake_agy_script(tmp.path(), &args_log);

        let out_ask_json = Command::new(bin)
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

        // Verify ToS P0 compliance: default launch uses --settings and NEVER --dangerously-skip-permissions.
        let logged_args = fs::read_to_string(&args_log).unwrap();
        assert!(logged_args.contains("--mode auto"));
        assert!(logged_args.contains("--settings"));
        assert!(!logged_args.contains("--dangerously-skip-permissions"));

        // Also test human-formatted output & stderr progress/footer.
        let out_ask_human = Command::new(bin)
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
