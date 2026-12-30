use std::sync::Arc;
use std::time::Duration;

use desktop::client::DesktopClient;
use desktop_core::mock::MockBackend;
use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock, VisualSample, VisualSource};
use desktop_daemon::remote::{bind_http, serve_http_listener};
use desktop_daemon::server::serve_uds;
use desktop_proto::{ListenConfig, RpcMethod, RpcResult, SessionStartParams};
use serde_json::Value;
use tempfile::TempDir;
use tokio::process::Command;
use tokio::sync::watch;

async fn spawn_local_and_remote(
    tmp: &TempDir,
) -> (
    std::path::PathBuf,
    std::path::PathBuf,
    Arc<MockBackend>,
    Arc<MockBackend>,
    watch::Sender<bool>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    let local_sock = tmp.path().join("local.sock");
    let token_path = tmp.path().join("token");
    std::fs::write(&token_path, "cli-test-fleet-token\n").unwrap();

    let local_backend = Arc::new(MockBackend::new());
    let local_engine = Arc::new(DesktopEngine::new(
        local_backend.clone(),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("local-policy.toml")),
        AuditLog::new(&tmp.path().join("local-state")),
    ));

    let (tx, rx) = watch::channel(false);
    let s_sock = local_sock.clone();
    let uds_task = tokio::spawn(async move { serve_uds(s_sock, local_engine, rx).await });
    for _ in 0..50 {
        if local_sock.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let remote_backend = Arc::new(MockBackend::new());
    let remote_engine = Arc::new(DesktopEngine::new(
        remote_backend.clone(),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("remote-policy.toml")),
        AuditLog::new(&tmp.path().join("remote-state")),
    ));
    let listen = ListenConfig {
        bind: "127.0.0.1".into(),
        port: 0,
        token: None,
        token_file: Some(token_path.display().to_string()),
        require_tailscale: true,
        allow_non_tailscale: false,
    };
    let (listener, peer_addr, router) = bind_http(&listen, remote_engine).await.unwrap();
    let http_rx = tx.subscribe();
    let http_task =
        tokio::spawn(async move { serve_http_listener(listener, router, http_rx).await });

    let fleet_path = tmp.path().join("fleet.toml");
    std::fs::write(
        &fleet_path,
        format!(
            "[hosts.peer]\naddr = \"{peer_addr}\"\ntoken_file = \"{}\"\n",
            token_path.display()
        ),
    )
    .unwrap();

    (
        local_sock,
        fleet_path,
        local_backend,
        remote_backend,
        tx,
        uds_task,
        http_task,
    )
}

#[tokio::test]
async fn cli_wait_and_release_work_on_local_and_remote_hosts() {
    let tmp = TempDir::new().unwrap();
    let (local_sock, fleet_path, local_backend, remote_backend, tx, uds_task, http_task) =
        spawn_local_and_remote(&tmp).await;
    let bin = env!("CARGO_BIN_EXE_desktop");

    // 1. Local `desktop wait exists` matches immediately and exits 0.
    let out = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--json",
            "wait",
            "exists",
            "Save",
            "--role",
            "button",
            "--timeout-ms",
            "1000",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out.status.success(),
        "expected local wait exists to succeed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed["kind"], "wait");
    assert_eq!(parsed["matched"], true);
    assert!(parsed.get("snapshot").is_none());

    // 1b. Local `desktop wait --after snapshot exists Save` attaches snapshot in the same RPC.
    let out_after = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--json",
            "wait",
            "--after",
            "snapshot",
            "exists",
            "Save",
            "--role",
            "button",
            "--timeout-ms",
            "1000",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_after.status.success(),
        "expected local wait --after snapshot to succeed: stderr={}",
        String::from_utf8_lossy(&out_after.stderr)
    );
    let parsed_after: Value = serde_json::from_slice(&out_after.stdout).unwrap();
    assert_eq!(parsed_after["kind"], "wait");
    assert_eq!(parsed_after["matched"], true);
    assert!(
        parsed_after["snapshot"]["snapshot_id"].is_string(),
        "wait --after snapshot must attach snapshot JSON: {parsed_after}"
    );

    // 2. Local `desktop wait visual-change` on static screen times out cleanly (exits non-zero,
    //    stdout still emits valid JSON with matched=false).
    let vis_timeout = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--json",
            "wait",
            "visual-change",
            "--window",
            "101",
            "--timeout-ms",
            "80",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        !vis_timeout.status.success(),
        "expected static visual-change wait timeout to exit non-zero"
    );
    let vis_val: Value = serde_json::from_slice(&vis_timeout.stdout).unwrap();
    assert_eq!(vis_val["kind"], "wait");
    assert_eq!(vis_val["matched"], false);

    // 3. Remote `desktop --host peer wait focused-app` and `window-title` match and exit 0.
    let remote_focus = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--host",
            "peer",
            "wait",
            "focused-app",
            "Notes",
            "--timeout-ms",
            "1000",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        remote_focus.status.success(),
        "remote wait focused-app failed: {}",
        String::from_utf8_lossy(&remote_focus.stderr)
    );
    assert!(
        String::from_utf8_lossy(&remote_focus.stdout).contains("wait: matched"),
        "stdout={}",
        String::from_utf8_lossy(&remote_focus.stdout)
    );

    let remote_title = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--host",
            "peer",
            "wait",
            "window-title",
            "Project Plan",
            "--app",
            "Notes",
            "--timeout-ms",
            "1000",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        remote_title.status.success(),
        "remote wait window-title failed: {}",
        String::from_utf8_lossy(&remote_title.stderr)
    );

    // 4. Local `desktop release` (without `--session`) releases an active lease held by another
    //    client cleanly without triggering a stop cooldown; explicit mismatched `--session` does
    //    not release an unrelated lease.
    let local_holder =
        DesktopClient::new_with_fleet(local_sock.clone(), fleet_path.clone(), "holder");
    let local_sid = match local_holder
        .call(
            Some("local"),
            RpcMethod::SessionStart(SessionStartParams::default()),
        )
        .await
        .unwrap()
    {
        RpcResult::Session { lease, .. } => lease.session_id,
        other => panic!("expected Session, got {other:?}"),
    };

    // Wrong explicit `--session` leaves the active lease intact.
    let rel_wrong = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "release",
            "--session",
            "wrong-session-id",
        ])
        .output()
        .await
        .unwrap();
    assert!(rel_wrong.status.success());
    assert!(String::from_utf8_lossy(&rel_wrong.stdout).contains("No matching active session"));

    // Plain `desktop release` (no `--session`) discovers and releases the active local lease.
    let rel_local = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--json",
            "release",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        rel_local.status.success(),
        "local release failed: {}",
        String::from_utf8_lossy(&rel_local.stderr)
    );
    let rel_val: Value = serde_json::from_slice(&rel_local.stdout).unwrap();
    assert_eq!(rel_val["kind"], "released");
    assert!(
        rel_val["message"]
            .as_str()
            .unwrap()
            .contains("Session released")
    );
    assert!(!local_sid.is_empty());

    // Verify lease is now free immediately (no stop cooldown).
    let status_after_local = local_holder
        .call(Some("local"), RpcMethod::Status)
        .await
        .unwrap();
    let RpcResult::Status(st) = status_after_local else {
        panic!("expected Status");
    };
    assert!(st.active_lease.is_none());

    // 5. Remote `desktop --host peer release` (both with `--session <id>` and without `--session`)
    //    releases a remote lease cleanly.
    let remote_holder =
        DesktopClient::new_with_fleet(local_sock.clone(), fleet_path.clone(), "remote-holder");
    let remote_sid = match remote_holder
        .call(
            Some("peer"),
            RpcMethod::SessionStart(SessionStartParams::default()),
        )
        .await
        .unwrap()
    {
        RpcResult::Session { lease, .. } => lease.session_id,
        other => panic!("expected Session, got {other:?}"),
    };

    let rel_remote = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--host",
            "peer",
            "release",
            "--session",
            &remote_sid,
        ])
        .output()
        .await
        .unwrap();
    assert!(
        rel_remote.status.success(),
        "remote release failed: {}",
        String::from_utf8_lossy(&rel_remote.stderr)
    );
    assert!(
        String::from_utf8_lossy(&rel_remote.stdout).contains("Session released"),
        "stdout={}",
        String::from_utf8_lossy(&rel_remote.stdout)
    );

    let remote_status = remote_holder
        .call(Some("peer"), RpcMethod::Status)
        .await
        .unwrap();
    let RpcResult::Status(rst) = remote_status else {
        panic!("expected Status");
    };
    assert!(rst.active_lease.is_none());

    // Also verify plain remote `desktop --host peer release` (omitting `--session`).
    let _ = remote_holder
        .call(
            Some("peer"),
            RpcMethod::SessionStart(SessionStartParams::default()),
        )
        .await
        .unwrap();
    let rel_remote_auto = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--host",
            "peer",
            "release",
        ])
        .output()
        .await
        .unwrap();
    assert!(rel_remote_auto.status.success());
    assert!(String::from_utf8_lossy(&rel_remote_auto.stdout).contains("Session released"));
    let RpcResult::Status(rst2) = remote_holder
        .call(Some("peer"), RpcMethod::Status)
        .await
        .unwrap()
    else {
        panic!("expected Status");
    };
    assert!(rst2.active_lease.is_none());

    // 6. `desktop wait gone --query` succeeds once the element disappears.
    local_backend.state.lock().unwrap().ref_gone = true;
    let gone_out = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "wait",
            "gone",
            "--query",
            "Save",
            "--timeout-ms",
            "500",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        gone_out.status.success(),
        "wait gone failed: {}",
        String::from_utf8_lossy(&gone_out.stderr)
    );

    // 7. Remote `desktop --host peer wait visual-change --after screenshot` succeeds and attaches screenshot.
    {
        let mut st = remote_backend.state.lock().unwrap();
        st.scripted_visual_samples.push_back(VisualSample {
            sha: Some("mock-jpeg-v1".into()),
            visual_sig: None,
            source: VisualSource::OneShot,
            bounds: None,
        });
        st.scripted_visual_samples.push_back(VisualSample {
            sha: Some("mock-jpeg-v2-changed".into()),
            visual_sig: None,
            source: VisualSource::OneShot,
            bounds: None,
        });
        st.screenshot_bytes = b"mock-jpeg-v2-changed".to_vec();
    }
    let vis_match = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--host",
            "peer",
            "--json",
            "wait",
            "visual-change",
            "--after",
            "screenshot",
            "--timeout-ms",
            "1000",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        vis_match.status.success(),
        "remote visual-change match failed: {}",
        String::from_utf8_lossy(&vis_match.stderr)
    );
    let vis_match_val: Value = serde_json::from_slice(&vis_match.stdout).unwrap();
    assert_eq!(vis_match_val["matched"], true);
    assert!(
        vis_match_val["screenshot"]["hash"].is_string(),
        "remote wait visual-change --after screenshot must return screenshot: {vis_match_val}"
    );
    {
        let st = remote_backend.state.lock().unwrap();
        assert!(
            st.scripted_visual_samples.is_empty(),
            "expected both baseline and changed scripted visual samples to be consumed"
        );
        assert!(
            st.visual_sig_calls >= 2,
            "expected baseline + changed visual signature captures, got {}",
            st.visual_sig_calls
        );
    }

    // 8. Local `desktop resume` resumes a yield-paused session without tearing down the lease.
    let paused_holder =
        DesktopClient::new_with_fleet(local_sock.clone(), fleet_path.clone(), "paused-holder");
    let _ = paused_holder
        .call(
            Some("local"),
            RpcMethod::SessionStart(SessionStartParams::default()),
        )
        .await
        .unwrap();
    assert!(
        local_backend
            .yield_pause
            .on_mouse_move(desktop_proto::Point { x: 200.0, y: 200.0 }, false)
    );
    assert!(local_backend.yield_pause.is_paused());

    let resume_out = Command::new(bin)
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--json",
            "resume",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        resume_out.status.success(),
        "local desktop resume failed: {}",
        String::from_utf8_lossy(&resume_out.stderr)
    );
    let resume_val: Value = serde_json::from_slice(&resume_out.stdout).unwrap();
    assert_eq!(resume_val["kind"], "resumed");
    assert_eq!(resume_val["was_paused"], true);
    assert!(!local_backend.yield_pause.is_paused());

    // Lease is still held by paused-holder after resume.
    let RpcResult::Status(st_after_resume) = paused_holder
        .call(Some("local"), RpcMethod::Status)
        .await
        .unwrap()
    else {
        panic!("expected Status");
    };
    assert!(st_after_resume.active_lease.is_some());

    let _ = tx.send(true);
    let _ = uds_task.await;
    let _ = http_task.await;
}
