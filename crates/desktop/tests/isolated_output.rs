//! End-to-end Unix domain socket integration tests for per-session dynamic isolated headless
//! outputs: concurrent agent sessions, isolated window/snapshot/screenshot/act workflows, and
//! automatic output cleanup on session_end, client drop (EOF), lease timeout, and engine shutdown.

use std::sync::Arc;
use std::time::Duration;

use desktop::client::DesktopClient;
use desktop::mcp;
use desktop_core::clock::MockClock;
use desktop_core::mock::MockBackend;
use desktop_core::{AuditLog, DesktopEngine, PolicyStore};
use desktop_daemon::server::serve_uds;
use desktop_proto::{
    ActParams, ActionStep, ClickMode, ErrorCode, FindParams, ListWindowsParams, MouseButton,
    PostAction, RpcMethod, RpcResult, ScreenshotParams, SessionStartParams, SnapshotParams, Target,
};
use tempfile::TempDir;
use tokio::sync::watch;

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
async fn concurrent_isolated_sessions_over_uds_isolate_gui_and_clean_up_on_drop_and_timeout() {
    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");

    let clock = Arc::new(MockClock::new(chrono::Utc::now()));
    let backend = Arc::new(MockBackend::with_clock(clock.clone()));
    backend.state.lock().unwrap().supports_isolated_outputs = true;

    let engine = Arc::new(DesktopEngine::new(
        backend.clone(),
        clock.clone(),
        PolicyStore::new(tmp.path().join("policy.toml")),
        AuditLog::new(&tmp.path().join("state")),
    ));

    let (tx, rx) = watch::channel(false);
    let server_sock = sock.clone();
    let server_engine = Arc::clone(&engine);
    let uds_task = tokio::spawn(async move { serve_uds(server_sock, server_engine, rx).await });
    wait_for_socket(&sock).await;

    // 1. Start three concurrent isolated clients + one primary client over real UDS connections.
    let primary = DesktopClient::new(sock.clone(), "primary");
    let worker_a = DesktopClient::new(sock.clone(), "worker-a");
    let worker_b = DesktopClient::new(sock.clone(), "worker-b");
    let worker_c = DesktopClient::new(sock.clone(), "worker-c");

    let (p_res, a_res, b_res, c_res) = tokio::join!(
        primary.call(None, RpcMethod::SessionStart(SessionStartParams::default())),
        worker_a.call(
            None,
            RpcMethod::SessionStart(SessionStartParams {
                isolated_output: true,
                output_name: Some("AD-uds-a".into()),
                ..SessionStartParams::default()
            })
        ),
        worker_b.call(
            None,
            RpcMethod::SessionStart(SessionStartParams {
                isolated_output: true,
                output_name: Some("AD-uds-b".into()),
                ..SessionStartParams::default()
            })
        ),
        worker_c.call(
            None,
            RpcMethod::SessionStart(SessionStartParams {
                isolated_output: true,
                ..SessionStartParams::default()
            })
        ),
    );
    let _p_lease = match p_res.unwrap() {
        RpcResult::Session { lease, .. } => lease,
        other => panic!("expected primary Session, got {other:?}"),
    };
    let a_lease = match a_res.unwrap() {
        RpcResult::Session { lease, .. } => lease,
        other => panic!("expected worker_a Session, got {other:?}"),
    };
    let b_lease = match b_res.unwrap() {
        RpcResult::Session { lease, .. } => lease,
        other => panic!("expected worker_b Session, got {other:?}"),
    };
    let c_lease = match c_res.unwrap() {
        RpcResult::Session { lease, .. } => lease,
        other => panic!("expected worker_c Session, got {other:?}"),
    };
    assert_eq!(a_lease.output_name.as_deref(), Some("AD-uds-a"));
    assert_eq!(b_lease.output_name.as_deref(), Some("AD-uds-b"));
    let c_out = c_lease
        .output_name
        .clone()
        .expect("auto-generated output_name");
    assert!(c_out.starts_with("AD-"));

    // Verify MCP renders output info cleanly.
    let rendered = mcp::render_result(RpcResult::Session {
        lease: a_lease.clone(),
        woke_display: false,
    });
    let text = rendered[0].as_text().unwrap().text.as_str();
    assert!(text.contains("output=AD-uds-a (d0)"), "rendered={text}");

    // 2. Concurrent GUI automation on worker A and worker B produces isolated windows,
    //    distinct screenshots, and non-colliding snapshot/find/act results.
    let (open_a, open_b) = tokio::join!(
        worker_a.call(
            None,
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::OpenApp {
                    app: "Chromium".into(),
                    confirm: false,
                }],
                ..ActParams::default()
            })
        ),
        worker_b.call(
            None,
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::OpenApp {
                    app: "Firefox".into(),
                    confirm: false,
                }],
                ..ActParams::default()
            })
        ),
    );
    open_a.unwrap();
    open_b.unwrap();

    let (wins_a, wins_b, shot_a, shot_b, snap_a, snap_b) = tokio::join!(
        worker_a.call(
            None,
            RpcMethod::ListWindows(ListWindowsParams {
                app: None,
                include_displays: true,
            })
        ),
        worker_b.call(
            None,
            RpcMethod::ListWindows(ListWindowsParams {
                app: None,
                include_displays: true,
            })
        ),
        worker_a.call(None, RpcMethod::Screenshot(ScreenshotParams::default())),
        worker_b.call(None, RpcMethod::Screenshot(ScreenshotParams::default())),
        worker_a.call(None, RpcMethod::Snapshot(SnapshotParams::default())),
        worker_b.call(None, RpcMethod::Snapshot(SnapshotParams::default())),
    );

    match wins_a.unwrap() {
        RpcResult::Windows { displays, windows } => {
            assert_eq!(displays.len(), 1);
            assert_eq!(windows.len(), 1);
            assert_eq!(windows[0].app.name, "Chromium");
        }
        other => panic!("expected Windows A, got {other:?}"),
    }
    match wins_b.unwrap() {
        RpcResult::Windows { displays, windows } => {
            assert_eq!(displays.len(), 1);
            assert_eq!(windows.len(), 1);
            assert_eq!(windows[0].app.name, "Firefox");
        }
        other => panic!("expected Windows B, got {other:?}"),
    }
    let shot_a = match shot_a.unwrap() {
        RpcResult::Screenshot(s) => s,
        other => panic!("expected Screenshot A, got {other:?}"),
    };
    let shot_b = match shot_b.unwrap() {
        RpcResult::Screenshot(s) => s,
        other => panic!("expected Screenshot B, got {other:?}"),
    };
    assert_ne!(shot_a.hash, shot_b.hash);
    assert_ne!(shot_a.display_bounds.x, shot_b.display_bounds.x);

    let snap_a = match snap_a.unwrap() {
        RpcResult::Snapshot(s) => s,
        other => panic!("expected Snapshot A, got {other:?}"),
    };
    let snap_b = match snap_b.unwrap() {
        RpcResult::Snapshot(s) => s,
        other => panic!("expected Snapshot B, got {other:?}"),
    };
    assert_eq!(snap_a.app.name, "Chromium");
    assert_eq!(snap_b.app.name, "Firefox");

    // `find` + `act` work concurrently on each session's own refs.
    let find_a = match worker_a
        .call(
            None,
            RpcMethod::Find(FindParams {
                query: "Save".into(),
                role: Some("button".into()),
                app: None,
                window_id: None,
                limit: 5,
            }),
        )
        .await
        .unwrap()
    {
        RpcResult::Find { matches, .. } => matches,
        other => panic!("expected Find A, got {other:?}"),
    };
    assert_eq!(find_a.len(), 1);
    let act_a = match worker_a
        .call(
            None,
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::Click {
                    target: Target::Ref {
                        ref_id: find_a[0].ref_id.clone(),
                    },
                    button: MouseButton::Left,
                    count: 1,
                    modifiers: vec![],
                    mode: ClickMode::Auto,
                    confirm: false,
                }],
                after: PostAction::Diff,
                ..ActParams::default()
            }),
        )
        .await
        .unwrap()
    {
        RpcResult::Act(r) => r,
        other => panic!("expected Act A, got {other:?}"),
    };
    assert_eq!(act_a.completed, 1);

    // 3. Explicit SessionEnd cleans up worker A's output without touching B or C.
    worker_a.call(None, RpcMethod::SessionEnd).await.unwrap();
    {
        let st = backend.state.lock().unwrap();
        assert!(!st.active_isolated_outputs.contains_key("AD-uds-a"));
        assert!(st.active_isolated_outputs.contains_key("AD-uds-b"));
        assert!(st.active_isolated_outputs.contains_key(&c_out));
    }

    // 4. Dropping worker B's UDS client disconnects the socket and immediately cleans up AD-uds-b.
    drop(worker_b);
    let mut cleaned_on_drop = false;
    for _ in 0..80 {
        if !backend
            .state
            .lock()
            .unwrap()
            .active_isolated_outputs
            .contains_key("AD-uds-b")
        {
            cleaned_on_drop = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        cleaned_on_drop,
        "dropping worker_b UDS client must automatically remove AD-uds-b"
    );

    // 5. Advancing MockClock past lease TTL and reaping cleans up worker C's output and rejects
    //    subsequent calls using worker C's expired session_id.
    clock.advance(chrono::Duration::minutes(11));
    assert!(engine.reap_expired_lease());
    assert!(
        !backend
            .state
            .lock()
            .unwrap()
            .active_isolated_outputs
            .contains_key(&c_out)
    );
    let expired_err = worker_c
        .call(None, RpcMethod::Snapshot(SnapshotParams::default()))
        .await
        .unwrap_err();
    assert_eq!(expired_err.code, ErrorCode::NotFound);

    // 6. Start one more isolated session and verify server shutdown removes it cleanly.
    let worker_d = DesktopClient::new(sock.clone(), "worker-d");
    worker_d
        .call(
            None,
            RpcMethod::SessionStart(SessionStartParams {
                output_name: Some("AD-uds-shutdown".into()),
                ..SessionStartParams::default()
            }),
        )
        .await
        .unwrap();
    assert!(
        backend
            .state
            .lock()
            .unwrap()
            .active_isolated_outputs
            .contains_key("AD-uds-shutdown")
    );

    let _ = tx.send(true);
    uds_task.await.unwrap().unwrap();
    assert!(
        backend
            .state
            .lock()
            .unwrap()
            .active_isolated_outputs
            .is_empty(),
        "server shutdown must clean up all remaining isolated outputs"
    );
}
