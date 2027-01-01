use std::sync::Arc;
use std::time::Duration;

use desktop::client::DesktopClient;
use desktop_core::mock::MockBackend;
use desktop_core::{AuditLog, DesktopEngine, PolicyStore, RawScreenshot, SystemClock};
use desktop_daemon::remote::{bind_http, serve_http_listener};
use desktop_daemon::server::serve_uds;
use desktop_proto::{
    AppInfo, ErrorCode, ImageFormat, ListenConfig, PolicyConfig, PolicyMode, Rect, RpcMethod,
    ScreenState, ScreenshotTarget, SessionStartParams, StreamEvent, StreamParams,
};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::watch;

fn make_raw(luma: u8, bytes: &[u8]) -> RawScreenshot {
    RawScreenshot {
        width: 64,
        height: 64,
        display_bounds: Rect {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
        },
        mime_type: "image/jpeg".into(),
        bytes: bytes.to_vec(),
        visual_sig: Some([luma; 64]),
    }
}

async fn wait_for_socket(sock: &std::path::Path) {
    for _ in 0..80 {
        if sock.exists() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("socket {} never appeared", sock.display());
}

#[tokio::test]
async fn uds_live_stream_change_gating_ui_events_and_idle_disconnect_cleanup() {
    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");
    let backend = Arc::new(MockBackend::new());
    backend.state.lock().unwrap().use_push_stream = true;

    let engine = Arc::new(DesktopEngine::new(
        backend.clone(),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("policy.toml")),
        AuditLog::new(&tmp.path().join("state")),
    ));
    let hub = engine.stream_hub();

    let (tx, rx) = watch::channel(false);
    let server_sock = sock.clone();
    let server_engine = Arc::clone(&engine);
    let uds_task = tokio::spawn(async move { serve_uds(server_sock, server_engine, rx).await });
    wait_for_socket(&sock).await;

    let client = DesktopClient::new(sock.clone(), "stream-tester");

    // 1. Subscribe over UDS with metadata_only = false and heartbeats disabled.
    let mut stream = client
        .subscribe_stream(
            None,
            StreamParams {
                max_fps: 10,
                min_delta: 6,
                include_events: true,
                metadata_only: false,
                heartbeat_ms: Some(0),
                ..StreamParams::default()
            },
        )
        .await
        .unwrap();

    assert_eq!(hub.active_subscribers(), 1);
    assert_eq!(backend.state.lock().unwrap().active_live_streams, 1);

    // 2. Push first frame -> emitted immediately as seq 1 with base64 payload.
    backend.push_live_frame(make_raw(40, b"frame-one"));
    let ev1 = tokio::time::timeout(Duration::from_secs(2), stream.next_event())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match ev1 {
        StreamEvent::Frame(f) => {
            assert_eq!(f.seq, 1);
            assert_eq!(f.visual_delta, None);
            assert_eq!(f.bytes_len, b"frame-one".len());
            assert!(f.data_base64.is_some());
        }
        other => panic!("expected Frame #1, got {other:?}"),
    }

    // 3. Push sub-threshold jitter (delta = 2 < 6) after FPS interval, then a real change (delta = 50).
    tokio::time::sleep(Duration::from_millis(120)).await;
    backend.push_live_frame(make_raw(42, b"frame-jitter"));
    tokio::time::sleep(Duration::from_millis(20)).await;
    backend.push_live_frame(make_raw(90, b"frame-two"));

    let ev2 = tokio::time::timeout(Duration::from_secs(2), stream.next_event())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match ev2 {
        StreamEvent::Frame(f) => {
            assert_eq!(f.seq, 2);
            assert_eq!(f.visual_delta, Some(50));
            assert_eq!(f.bytes_len, b"frame-two".len());
        }
        other => panic!("expected Frame #2 (skipping jitter), got {other:?}"),
    }

    // 4. Trigger lease acquisition, user stop, and focused-window change on a concurrent RPC client.
    let rpc_client = DesktopClient::new(sock.clone(), "actor");
    rpc_client
        .call(None, RpcMethod::SessionStart(SessionStartParams::default()))
        .await
        .unwrap();
    rpc_client.call(None, RpcMethod::Stop).await.unwrap();
    backend.state.lock().unwrap().focused = Some(AppInfo {
        name: "Terminal".into(),
        bundle_id: Some("com.apple.Terminal".into()),
        pid: Some(7777),
        path: None,
        running: true,
    });

    let mut saw_lease_acquired = false;
    let mut saw_stopped = false;
    let mut saw_window_changed = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while !(saw_lease_acquired && saw_stopped && saw_window_changed)
        && tokio::time::Instant::now() < deadline
    {
        if let Ok(Ok(Some(ev))) =
            tokio::time::timeout(Duration::from_millis(500), stream.next_event()).await
        {
            match ev {
                StreamEvent::LeaseChanged {
                    active_lease: Some(_),
                    reason,
                    ..
                } if reason == "acquired" => saw_lease_acquired = true,
                StreamEvent::StoppedByUser { .. } => saw_stopped = true,
                StreamEvent::WindowChanged { app, .. }
                    if app.as_ref().is_some_and(|a| a.name == "Terminal") =>
                {
                    saw_window_changed = true;
                }
                _ => {}
            }
        }
    }
    assert!(saw_lease_acquired, "expected LeaseChanged(acquired) event");
    assert!(saw_stopped, "expected StoppedByUser event");
    assert!(saw_window_changed, "expected WindowChanged(Terminal) event");

    // 5. Drop the UDS stream while NO frames or heartbeats are arriving -> server detects EOF
    // immediately and stops the live capture stream.
    drop(stream);
    tokio::time::timeout(Duration::from_secs(2), async {
        while hub.active_subscribers() > 0 || backend.state.lock().unwrap().active_live_streams > 0
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("dropping UDS EventStream must immediately clean up subscriber and capture stream");
    assert_eq!(backend.state.lock().unwrap().live_stream_stops, 1);

    let _ = tx.send(true);
    let _ = uds_task.await;
}

#[tokio::test]
async fn http_v1_stream_auth_metadata_only_fps_cap_and_disconnect_cleanup() {
    let tmp = TempDir::new().unwrap();
    let local_sock = tmp.path().join("unused.sock");
    let token_path = tmp.path().join("token");
    std::fs::write(&token_path, "stream-fleet-secret\n").unwrap();

    let backend = Arc::new(MockBackend::new());
    backend.state.lock().unwrap().use_push_stream = true;
    let engine = Arc::new(DesktopEngine::new(
        backend.clone(),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("policy.toml")),
        AuditLog::new(&tmp.path().join("state")),
    ));
    let hub = engine.stream_hub();

    let listen = ListenConfig {
        bind: "127.0.0.1".into(),
        port: 0,
        token: None,
        token_file: Some(token_path.display().to_string()),
        require_tailscale: true,
        allow_non_tailscale: false,
    };
    let (listener, addr, router) = bind_http(&listen, Arc::clone(&engine)).await.unwrap();
    let (tx, rx) = watch::channel(false);
    let http_task = tokio::spawn(async move { serve_http_listener(listener, router, rx).await });

    // 1. Auth & validation checks directly over HTTP.
    let http = reqwest::Client::new();
    let stream_url = format!("http://{addr}/v1/stream");
    assert_eq!(
        http.post(&stream_url)
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        http.post(&stream_url)
            .bearer_auth("wrong-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    let bad_fps = http
        .post(&stream_url)
        .bearer_auth("stream-fleet-secret")
        .json(&json!({ "max_fps": 0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_fps.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);

    // Reject streaming when screen is locked (422 with ScreenLocked RpcError).
    backend.state.lock().unwrap().screen_state = Some(ScreenState::ScreenLocked);
    let locked = http
        .post(&stream_url)
        .bearer_auth("stream-fleet-secret")
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(locked.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
    let locked_err: desktop_proto::RpcError = locked.json().await.unwrap();
    assert_eq!(locked_err.code, ErrorCode::ScreenLocked);
    backend.state.lock().unwrap().screen_state = Some(ScreenState::Unlocked);

    // 2. Subscribe via DesktopClient over HTTP `/v1/stream` with metadata_only + max_fps = 5.
    let fleet_path = tmp.path().join("fleet.toml");
    std::fs::write(
        &fleet_path,
        format!(
            "[hosts.pro]\naddr = \"{addr}\"\ntoken_file = \"{}\"\n",
            token_path.display()
        ),
    )
    .unwrap();
    let client = DesktopClient::new_with_fleet(local_sock, fleet_path, "remote-stream");

    let mut remote_stream = client
        .subscribe_stream(
            Some("pro"),
            StreamParams {
                max_fps: 5,
                format: ImageFormat::Jpeg,
                min_delta: 6,
                include_events: true,
                metadata_only: true,
                heartbeat_ms: Some(0),
                ..StreamParams::default()
            },
        )
        .await
        .unwrap();

    assert_eq!(hub.active_subscribers(), 1);
    assert_eq!(backend.state.lock().unwrap().active_live_streams, 1);

    // Push a burst of 3 distinct frames inside 20ms (rate cap is 5 FPS = 200ms).
    backend.push_live_frame(make_raw(10, b"http-f1"));
    let first = tokio::time::timeout(Duration::from_secs(2), remote_stream.next_event())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match first {
        StreamEvent::Frame(f) => {
            assert_eq!(f.seq, 1);
            assert_eq!(f.bytes_len, 0);
            assert!(f.data_base64.is_none());
        }
        other => panic!("expected metadata-only Frame #1, got {other:?}"),
    }

    // Immediate burst: intermediate frame (luma 70) is coalesced into trailing settled frame (luma 190).
    backend.push_live_frame(make_raw(70, b"http-f2-intermediate"));
    tokio::time::sleep(Duration::from_millis(15)).await;
    backend.push_live_frame(make_raw(190, b"http-f3-settled"));

    let second = tokio::time::timeout(Duration::from_secs(2), remote_stream.next_event())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match second {
        StreamEvent::Frame(f) => {
            assert_eq!(f.seq, 2);
            assert_eq!(f.visual_delta, Some(180));
            assert!(f.data_base64.is_none());
        }
        other => panic!("expected trailing settled Frame #2, got {other:?}"),
    }

    // 3. Drop remote HTTP stream while completely idle (heartbeat_ms = 0, NO frames pushed) ->
    // server idle keepalive probe detects TCP FIN and cleans up subscriber + capture stream.
    drop(remote_stream);
    tokio::time::timeout(Duration::from_secs(3), async {
        while hub.active_subscribers() > 0 || backend.state.lock().unwrap().active_live_streams > 0
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect(
        "HTTP idle disconnect must release subscriber and capture stream even with heartbeat_ms=0",
    );

    // 4. PolicyMode::Confirm & confirm_apps must be enforced on subscribe_stream.
    let policy_store = PolicyStore::new(tmp.path().join("policy.toml"));
    policy_store
        .save(&PolicyConfig {
            mode: PolicyMode::Confirm,
            ..PolicyConfig::default()
        })
        .unwrap();
    backend.state.lock().unwrap().confirm_result = false;
    let denied = engine
        .subscribe_stream(StreamParams::default())
        .err()
        .expect("confirm policy should deny when dialog returns false");
    assert_eq!(denied.code, ErrorCode::PolicyDenied);

    policy_store
        .save(&PolicyConfig {
            mode: PolicyMode::Open,
            confirm_apps: vec!["Notes".into()],
            ..PolicyConfig::default()
        })
        .unwrap();
    let app_denied = engine
        .subscribe_stream(StreamParams {
            target: ScreenshotTarget::App {
                app: "Notes".into(),
            },
            ..StreamParams::default()
        })
        .err()
        .expect("confirm_apps should deny when dialog returns false");
    assert_eq!(app_denied.code, ErrorCode::PolicyDenied);

    engine.shutdown_streams();
    let _ = tx.send(true);
    let _ = http_task.await;
}

#[tokio::test]
async fn fallback_polled_stream_and_cli_out_dir_work_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");
    let out_dir = tmp.path().join("frames");

    // Default MockBackend (`use_push_stream = false`) exercises the fallback poller used on Linux
    // and macOS Region targets.
    let backend = Arc::new(MockBackend::new());
    {
        let mut st = backend.state.lock().unwrap();
        st.screenshot_bytes = b"polled-frame-alpha".to_vec();
        st.visual_sig = Some([30u8; 64]);
    }
    let engine = Arc::new(DesktopEngine::new(
        backend.clone(),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("policy.toml")),
        AuditLog::new(&tmp.path().join("state")),
    ));
    let hub = engine.stream_hub();

    let (tx, rx) = watch::channel(false);
    let server_sock = sock.clone();
    let server_engine = Arc::clone(&engine);
    let uds_task = tokio::spawn(async move { serve_uds(server_sock, server_engine, rx).await });
    wait_for_socket(&sock).await;

    // Spawn `desktop stream --target display --fps 10 --format jpeg --out-dir <out_dir> --no-events --max-events 2`.
    let bin = env!("CARGO_BIN_EXE_desktop");
    let sock_for_cmd = sock.clone();
    let out_dir_for_cmd = out_dir.clone();
    let cli_task = tokio::spawn(async move {
        tokio::process::Command::new(bin)
            .args([
                "--socket",
                sock_for_cmd.to_str().unwrap(),
                "stream",
                "--target",
                "display",
                "--fps",
                "10",
                "--format",
                "jpeg",
                "--out-dir",
                out_dir_for_cmd.to_str().unwrap(),
                "--no-events",
                "--heartbeat-ms",
                "0",
                "--max-events",
                "2",
            ])
            .output()
            .await
            .unwrap()
    });

    // Wait for frame #1 to be written, then mutate MockBackend pixels so frame #2 triggers!
    tokio::time::timeout(Duration::from_secs(3), async {
        while !out_dir.join("frame-000001.jpg").exists() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("CLI should write frame-000001.jpg");

    {
        let mut st = backend.state.lock().unwrap();
        st.screenshot_bytes = b"polled-frame-beta".to_vec();
        st.visual_sig = Some([180u8; 64]);
    }

    let output = tokio::time::timeout(Duration::from_secs(4), cli_task)
        .await
        .expect("CLI should exit cleanly after --max-events 2")
        .unwrap();
    assert!(
        output.status.success(),
        "desktop stream failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 2, "expected 2 NDJSON lines, got: {stdout}");

    let v1: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    let v2: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(v1["kind"], "frame");
    assert_eq!(v1["seq"], 1);
    assert!(v1["data_base64"].is_null());
    assert!(v1["file"].as_str().unwrap().ends_with("frame-000001.jpg"));
    assert_eq!(v2["kind"], "frame");
    assert_eq!(v2["seq"], 2);
    assert_eq!(v2["visual_delta"], 150);
    assert!(v2["file"].as_str().unwrap().ends_with("frame-000002.jpg"));

    assert_eq!(
        std::fs::read(out_dir.join("frame-000001.jpg")).unwrap(),
        b"polled-frame-alpha"
    );
    assert_eq!(
        std::fs::read(out_dir.join("frame-000002.jpg")).unwrap(),
        b"polled-frame-beta"
    );

    // Once CLI exits, fallback poller must clean up completely.
    tokio::time::timeout(Duration::from_secs(2), async {
        while hub.active_subscribers() > 0 || hub.active_feed_count() > 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("polled feed should clean up after CLI exits");

    let _ = tx.send(true);
    let _ = uds_task.await;
}

#[tokio::test]
async fn concurrent_isolated_streams_over_uds_and_http_forward_session_id_and_isolate_feeds() {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use desktop_proto::{ActParams, ActionStep, ListWindowsParams, RpcResult};

    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");
    let token_path = tmp.path().join("token");
    std::fs::write(&token_path, "isolated-stream-secret\n").unwrap();

    let backend = Arc::new(MockBackend::new());
    backend.state.lock().unwrap().supports_isolated_outputs = true;

    let engine = Arc::new(DesktopEngine::new(
        backend.clone(),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("policy.toml")),
        AuditLog::new(&tmp.path().join("state")),
    ));
    let hub = engine.stream_hub();

    let (tx, rx) = watch::channel(false);
    let server_sock = sock.clone();
    let uds_engine = Arc::clone(&engine);
    let uds_rx = rx.clone();
    let uds_task = tokio::spawn(async move { serve_uds(server_sock, uds_engine, uds_rx).await });
    wait_for_socket(&sock).await;

    let listen = ListenConfig {
        bind: "127.0.0.1".into(),
        port: 0,
        token: None,
        token_file: Some(token_path.display().to_string()),
        require_tailscale: false,
        allow_non_tailscale: false,
    };
    let (listener, addr, router) = bind_http(&listen, Arc::clone(&engine)).await.unwrap();
    let http_task = tokio::spawn(async move { serve_http_listener(listener, router, rx).await });

    let fleet_path = tmp.path().join("fleet.toml");
    std::fs::write(
        &fleet_path,
        format!(
            "[hosts.peer]\naddr = \"{addr}\"\ntoken_file = \"{}\"\n",
            token_path.display()
        ),
    )
    .unwrap();

    let client_phys = DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "phys");
    let client_a = DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "worker-a");
    let client_b = DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "worker-b");

    // Start isolated session A over UDS and isolated session B over HTTP.
    let RpcResult::Session { lease: lease_a, .. } = client_a
        .call(
            None,
            RpcMethod::SessionStart(SessionStartParams {
                isolated_output: true,
                output_name: Some("AD-e2e-a".into()),
                ..SessionStartParams::default()
            }),
        )
        .await
        .unwrap()
    else {
        panic!("expected isolated Session A");
    };
    let RpcResult::Session { lease: lease_b, .. } = client_b
        .call(
            Some("peer"),
            RpcMethod::SessionStart(SessionStartParams {
                isolated_output: true,
                output_name: Some("AD-e2e-b".into()),
                ..SessionStartParams::default()
            }),
        )
        .await
        .unwrap()
    else {
        panic!("expected isolated Session B");
    };

    // Open distinct apps in A and B so Window and App stream targets are also testable.
    client_a
        .call(
            None,
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::OpenApp {
                    app: "AppA".into(),
                    confirm: false,
                }],
                ..ActParams::default()
            }),
        )
        .await
        .unwrap();
    client_b
        .call(
            Some("peer"),
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::OpenApp {
                    app: "AppB".into(),
                    confirm: false,
                }],
                ..ActParams::default()
            }),
        )
        .await
        .unwrap();

    let RpcResult::Windows {
        windows: wins_a, ..
    } = client_a
        .call(None, RpcMethod::ListWindows(ListWindowsParams::default()))
        .await
        .unwrap()
    else {
        panic!("expected Windows A");
    };
    let RpcResult::Windows {
        windows: wins_b, ..
    } = client_b
        .call(
            Some("peer"),
            RpcMethod::ListWindows(ListWindowsParams::default()),
        )
        .await
        .unwrap()
    else {
        panic!("expected Windows B");
    };
    let win_a = wins_a[0].clone();
    let win_b = wins_b[0].clone();

    let disp_params = StreamParams {
        max_fps: 10,
        include_events: false,
        heartbeat_ms: Some(0),
        ..StreamParams::default()
    };

    // Subscribe concurrently: physical UDS, isolated UDS (A), and isolated HTTP (B).
    let mut s_phys = client_phys
        .subscribe_stream(None, disp_params.clone())
        .await
        .unwrap();
    let mut s_a_disp = client_a
        .subscribe_stream(None, disp_params.clone())
        .await
        .unwrap();
    let mut s_b_disp = client_b
        .subscribe_stream(Some("peer"), disp_params.clone())
        .await
        .unwrap();

    // All 3 Display { index: None } subscribers must have separate feeds in StreamHub.
    assert_eq!(hub.active_subscribers(), 3);
    assert_eq!(hub.active_feed_count(), 3);

    let next_frame = |ev: StreamEvent| match ev {
        StreamEvent::Frame(f) => {
            let bytes = BASE64.decode(f.data_base64.unwrap()).unwrap();
            (bytes, f.display_bounds)
        }
        other => panic!("expected Frame, got {other:?}"),
    };

    let (phys_bytes, phys_bounds) = next_frame(
        tokio::time::timeout(Duration::from_secs(2), s_phys.next_event())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
    );
    let (a_bytes, a_bounds) = next_frame(
        tokio::time::timeout(Duration::from_secs(2), s_a_disp.next_event())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
    );
    let (b_bytes, b_bounds) = next_frame(
        tokio::time::timeout(Duration::from_secs(2), s_b_disp.next_event())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
    );

    assert_eq!(phys_bytes, b"mock-jpeg-v1");
    assert_eq!(phys_bounds.x, 0.0);
    assert_eq!(a_bytes, b"mock-isolated-jpeg:AD-e2e-a");
    assert_eq!(b_bytes, b"mock-isolated-jpeg:AD-e2e-b");
    assert_ne!(a_bounds.x, phys_bounds.x);
    assert_ne!(b_bounds.x, phys_bounds.x);
    assert_ne!(a_bounds.x, b_bounds.x);

    // Also verify Window and App targets over UDS (A) and HTTP (B) stay strictly scoped.
    let mut s_a_win = client_a
        .subscribe_stream(
            None,
            StreamParams {
                target: ScreenshotTarget::Window {
                    window_id: win_a.id,
                },
                max_fps: 10,
                include_events: false,
                heartbeat_ms: Some(0),
                ..StreamParams::default()
            },
        )
        .await
        .unwrap();
    let mut s_b_app = client_b
        .subscribe_stream(
            Some("peer"),
            StreamParams {
                target: ScreenshotTarget::App { app: "AppB".into() },
                max_fps: 10,
                include_events: false,
                heartbeat_ms: Some(0),
                ..StreamParams::default()
            },
        )
        .await
        .unwrap();

    let (a_win_bytes, a_win_bounds) = next_frame(
        tokio::time::timeout(Duration::from_secs(2), s_a_win.next_event())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
    );
    let (b_app_bytes, b_app_bounds) = next_frame(
        tokio::time::timeout(Duration::from_secs(2), s_b_app.next_event())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
    );
    assert_eq!(a_win_bytes, b"mock-isolated-jpeg:AD-e2e-a");
    assert_eq!(a_win_bounds, win_a.bounds);
    assert_eq!(b_app_bytes, b"mock-isolated-jpeg:AD-e2e-b");
    assert_eq!(b_app_bounds, win_b.bounds);

    // Dropping UDS stream connection for A must NOT tear down A's isolated session.
    drop(s_a_disp);
    drop(s_a_win);
    drop(s_b_disp);
    drop(s_b_app);
    drop(s_phys);
    tokio::time::timeout(Duration::from_secs(2), async {
        while hub.active_subscribers() > 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(
        backend
            .state
            .lock()
            .unwrap()
            .active_isolated_outputs
            .contains_key("AD-e2e-a"),
        "dropping UDS EventStream must preserve the client's active isolated session"
    );

    // Backward-compatible raw HTTP POST /v1/stream without session or client headers still works.
    let raw_http = reqwest::Client::new();
    let mut raw_resp = raw_http
        .post(format!("http://{addr}/v1/stream"))
        .bearer_auth("isolated-stream-secret")
        .json(&disp_params)
        .send()
        .await
        .unwrap();
    assert_eq!(raw_resp.status(), reqwest::StatusCode::OK);
    let mut raw_buf = Vec::new();
    let raw_bytes = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let chunk = raw_resp.chunk().await.unwrap().unwrap();
            raw_buf.extend_from_slice(&chunk);
            while let Some(pos) = raw_buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = raw_buf.drain(..=pos).collect();
                let trimmed = String::from_utf8_lossy(&line);
                let trimmed = trimmed.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let ev: StreamEvent = serde_json::from_str(trimmed).unwrap();
                if let StreamEvent::Frame(f) = ev {
                    return BASE64.decode(f.data_base64.unwrap()).unwrap();
                }
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(raw_bytes, b"mock-jpeg-v1");
    drop(raw_resp);

    // After explicit stop, forwarding stale session IDs over UDS and HTTP fails with StoppedByUser.
    assert!(engine.trigger_stop(Some("owner")));
    let stopped_a = client_a
        .subscribe_stream(None, disp_params.clone())
        .await
        .err()
        .expect("stopped UDS isolated session must fail subscribe_stream");
    assert_eq!(stopped_a.code, ErrorCode::StoppedByUser);

    let stopped_b = client_b
        .subscribe_stream(Some("peer"), disp_params.clone())
        .await
        .err()
        .expect("stopped HTTP isolated session must fail subscribe_stream");
    assert_eq!(stopped_b.code, ErrorCode::StoppedByUser);

    // Explicitly setting a stopped session ID on a fresh client also forwards it and fails cleanly.
    let fresh_client = DesktopClient::new_with_fleet(sock, fleet_path, "fresh");
    fresh_client.set_session_id(None, lease_a.session_id).await;
    assert_eq!(
        fresh_client
            .subscribe_stream(None, disp_params.clone())
            .await
            .err()
            .unwrap()
            .code,
        ErrorCode::StoppedByUser
    );
    fresh_client
        .set_session_id(Some("peer"), lease_b.session_id)
        .await;
    assert_eq!(
        fresh_client
            .subscribe_stream(Some("peer"), disp_params)
            .await
            .err()
            .unwrap()
            .code,
        ErrorCode::StoppedByUser
    );

    engine.shutdown_streams();
    let _ = tx.send(true);
    let _ = uds_task.await;
    let _ = http_task.await;
}
