//! Combined Tier 1 end-to-end integration test over a real Unix domain socket:
//! exercises live change-gated streaming, Guide Mode overlays, action `dry_run` preview,
//! human-priority physical yield-pause + `desktop resume`, and non-blocking per-step
//! `confirm` (`Allow` / `Cancel` / `Stop`) together on one running `DesktopEngine`.

use std::sync::Arc;
use std::time::Duration;

use desktop::client::DesktopClient;
use desktop_core::mock::{MockBackend, MockConfirmOutcome};
use desktop_core::{
    AuditLog, DesktopEngine, PlatformBackend as _, PolicyStore, RawScreenshot,
    ResolvedOverlayGeometry, SystemClock,
};
use desktop_daemon::server::serve_uds;
use desktop_proto::{
    ActParams, ActionStep, DisplayInfo, ErrorCode, FocusMode, OverlayItem, OverlayParams,
    OverlayStyle, OverlayTarget, Point, PostAction, Rect, RpcMethod, RpcResult, SessionStartParams,
    StreamEvent, StreamParams, Target,
};
use tempfile::TempDir;
use tokio::process::Command;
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
async fn tier1_stream_overlay_dry_run_yield_pause_and_confirm_together_over_uds() {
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

    // 1. Open a live change-gated stream over UDS.
    let stream_client = DesktopClient::new(sock.clone(), "tier1-watcher");
    let mut stream = stream_client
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

    backend.push_live_frame(make_raw(30, b"tier1-frame-1"));
    match tokio::time::timeout(Duration::from_secs(2), stream.next_event())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
    {
        StreamEvent::Frame(f) => {
            assert_eq!(f.seq, 1);
            assert_eq!(f.bytes_len, b"tier1-frame-1".len());
        }
        other => panic!("expected Frame #1, got {other:?}"),
    }

    // 2. Render a Guide Mode overlay targeting `@e3` while streaming is active.
    let actor = DesktopClient::new(sock.clone(), "tier1-actor");
    let ov_res = actor
        .call(
            None,
            RpcMethod::Overlay(OverlayParams {
                clear: false,
                items: vec![OverlayItem {
                    id: Some("guide-save".into()),
                    target: OverlayTarget::Ref {
                        ref_id: "@e3".into(),
                    },
                    style: OverlayStyle::Callout,
                    label: Some("Save here".into()),
                    color: Some("blue".into()),
                    ttl_ms: Some(120_000),
                    sticky: false,
                    dismissible: true,
                }],
            }),
        )
        .await
        .unwrap();
    match ov_res {
        RpcResult::Overlay { active, ids, .. } => {
            assert_eq!(active, 1);
            assert_eq!(ids, vec!["guide-save"]);
        }
        other => panic!("expected Overlay result, got {other:?}"),
    }
    {
        let st = backend.state.lock().unwrap();
        assert_eq!(st.active_overlay_annotations.len(), 1);
        assert_eq!(
            st.active_overlay_annotations[0].geometry,
            ResolvedOverlayGeometry::Rect(Rect {
                x: 340.0,
                y: 120.0,
                width: 80.0,
                height: 28.0,
            })
        );
    }

    // Stream continues delivering real screen changes cleanly while Guide Mode overlay is active.
    tokio::time::sleep(Duration::from_millis(120)).await;
    backend.push_live_frame(make_raw(95, b"tier1-frame-2"));
    match tokio::time::timeout(Duration::from_secs(2), stream.next_event())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
    {
        StreamEvent::Frame(f) => {
            assert_eq!(f.seq, 2);
            assert_eq!(f.visual_delta, Some(65));
        }
        other => panic!("expected Frame #2 while overlay active, got {other:?}"),
    }

    // 3. Action `dry_run` preview resolves steps and renders numbered overlays without mutating
    // desktop state or removing the user's existing Guide Mode overlay.
    let dry_res = actor
        .call(
            None,
            RpcMethod::Act(ActParams {
                steps: vec![
                    ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        button: Default::default(),
                        count: 1,
                        modifiers: vec![],
                        mode: Default::default(),
                        confirm: false,
                    },
                    ActionStep::SetText {
                        ref_id: Some("@e2".into()),
                        query: None,
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: None,
                        text: "preview only".into(),
                        replace: true,
                        submit: false,
                        method: Default::default(),
                        confirm: true,
                    },
                ],
                after: PostAction::None,
                expect_snapshot: None,
                focus_mode: FocusMode::Auto,
                release_after: false,
                dry_run: true,
            }),
        )
        .await
        .unwrap();
    match dry_res {
        RpcResult::Act(act) => {
            assert!(act.dry_run);
            assert_eq!(act.completed, 2);
            assert_eq!(act.total, 2);
            assert!(act.steps[0].preview_bounds.is_some());
            assert!(act.steps[1].preview_bounds.is_some());
        }
        other => panic!("expected Act dry_run result, got {other:?}"),
    }
    {
        let st = backend.state.lock().unwrap();
        assert!(st.actions_log.is_empty(), "dry_run must not execute steps");
        let ids: Vec<&str> = st
            .active_overlay_annotations
            .iter()
            .map(|o| o.id.as_str())
            .collect();
        assert!(
            ids.contains(&"guide-save"),
            "dry_run must preserve Guide Mode overlay: {ids:?}"
        );
        assert!(
            ids.contains(&"dry-run-1") && ids.contains(&"dry-run-2"),
            "dry_run must render numbered preview overlays: {ids:?}"
        );
    }

    // 4. Acquire a control lease, trigger human-priority yield-pause mid-batch, and resume via CLI.
    let session_id = match actor
        .call(None, RpcMethod::SessionStart(SessionStartParams::default()))
        .await
        .unwrap()
    {
        RpcResult::Session { lease, .. } => lease.session_id,
        other => panic!("expected Session result, got {other:?}"),
    };

    // Live stream must observe LeaseChanged(acquired).
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            match stream.next_event().await {
                Ok(Some(StreamEvent::LeaseChanged {
                    active_lease: Some(l),
                    reason,
                    ..
                })) if reason == "acquired" && l.session_id == session_id => break,
                Ok(Some(_)) => {}
                Ok(None) => panic!("UDS stream closed before LeaseChanged(acquired)"),
                Err(err) => panic!("UDS stream error while waiting for LeaseChanged: {err}"),
            }
        }
    })
    .await
    .expect("stream must observe LeaseChanged(acquired)");

    // Simulate physical mouse movement past deadband immediately after step 0 completes.
    backend.state.lock().unwrap().pause_after_click_ref = true;
    let paused_act = match actor
        .call(
            None,
            RpcMethod::Act(ActParams {
                steps: vec![
                    ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        button: Default::default(),
                        count: 1,
                        modifiers: vec![],
                        mode: Default::default(),
                        confirm: false,
                    },
                    ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e2".into(),
                        },
                        button: Default::default(),
                        count: 1,
                        modifiers: vec![],
                        mode: Default::default(),
                        confirm: false,
                    },
                ],
                after: PostAction::None,
                expect_snapshot: None,
                focus_mode: FocusMode::Auto,
                release_after: false,
                dry_run: false,
            }),
        )
        .await
        .unwrap()
    {
        RpcResult::Act(act) => act,
        other => panic!("expected Act result on yield-pause, got {other:?}"),
    };
    assert_eq!(paused_act.completed, 1);
    assert!(paused_act.paused_early);
    assert_eq!(paused_act.paused_step, Some(1));
    assert_eq!(
        paused_act.error.as_ref().map(|e| e.code),
        Some(ErrorCode::PausedByUser)
    );
    assert!(backend.is_paused(), "backend must remain paused");

    // A follow-up act while still paused fails fast with PausedByUser at step 0 without running steps.
    backend.state.lock().unwrap().pause_after_click_ref = false;
    let blocked_act = match actor
        .call(
            None,
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::Click {
                    target: Target::Ref {
                        ref_id: "@e2".into(),
                    },
                    button: Default::default(),
                    count: 1,
                    modifiers: vec![],
                    mode: Default::default(),
                    confirm: false,
                }],
                after: PostAction::None,
                expect_snapshot: None,
                focus_mode: FocusMode::Auto,
                release_after: false,
                dry_run: false,
            }),
        )
        .await
        .unwrap()
    {
        RpcResult::Act(act) => act,
        other => panic!("expected Act result while paused, got {other:?}"),
    };
    assert_eq!(blocked_act.completed, 0);
    assert!(blocked_act.paused_early);
    assert_eq!(blocked_act.paused_step, Some(0));
    assert_eq!(
        blocked_act.error.as_ref().map(|e| e.code),
        Some(ErrorCode::PausedByUser)
    );

    // Resume via the compiled `desktop resume --session <sid>` CLI over UDS (preserving lease).
    let bin = env!("CARGO_BIN_EXE_desktop");
    let resume_out = Command::new(bin)
        .args([
            "--socket",
            sock.to_str().unwrap(),
            "--json",
            "resume",
            "--session",
            &session_id,
        ])
        .output()
        .await
        .unwrap();
    assert!(
        resume_out.status.success(),
        "desktop resume failed: stderr={}",
        String::from_utf8_lossy(&resume_out.stderr)
    );
    let resume_json: serde_json::Value = serde_json::from_slice(&resume_out.stdout).unwrap();
    assert_eq!(resume_json["kind"], "resumed");
    assert_eq!(resume_json["was_paused"], true);
    assert!(!backend.is_paused());

    // 5. Non-blocking per-step `confirm: true`: Allow, Cancel, then Stop (propagating to stream).
    {
        let mut st = backend.state.lock().unwrap();
        st.actions_log.clear();
        st.confirm_step_calls.clear();
        st.scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Allow);
        st.scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Cancel);
        st.scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Stop);
    }

    let confirm_step = || ActParams {
        steps: vec![ActionStep::Click {
            target: Target::Ref {
                ref_id: "@e3".into(),
            },
            button: Default::default(),
            count: 1,
            modifiers: vec![],
            mode: Default::default(),
            confirm: true,
        }],
        after: PostAction::None,
        expect_snapshot: None,
        focus_mode: FocusMode::Auto,
        release_after: false,
        dry_run: false,
    };

    // 5a. Allow: highlights target during prompt, executes step, clears highlight afterwards,
    // and keeps the user's Guide Mode overlay intact.
    let allow_res = match actor
        .call(None, RpcMethod::Act(confirm_step()))
        .await
        .unwrap()
    {
        RpcResult::Act(act) => act,
        other => panic!("expected Act result on Allow, got {other:?}"),
    };
    assert_eq!(allow_res.completed, 1);
    assert_eq!(allow_res.steps[0].confirmed, Some(true));
    {
        let mut st = backend.state.lock().unwrap();
        assert_eq!(
            st.actions_log,
            vec!["click_ref:@e3"],
            "Allow must execute the confirmed step exactly once"
        );
        st.actions_log.clear();
        assert_eq!(st.confirm_step_calls.len(), 1);
        assert!(
            st.confirm_step_calls[0]
                .overlays_during_prompt
                .iter()
                .any(|o| o.id == "confirm-step"),
            "confirm prompt must display confirm-step highlight overlay"
        );
        assert!(
            !st.active_overlay_annotations
                .iter()
                .any(|o| o.id.starts_with("confirm-step")),
            "confirm highlight must be cleared after Allow"
        );
        assert!(
            st.active_overlay_annotations
                .iter()
                .any(|o| o.id == "guide-save"),
            "Guide Mode overlay must survive confirm highlight teardown"
        );
    }

    // 5b. Cancel: aborts with PolicyDenied without executing step, clears highlight, preserves active lease.
    let cancel_res = match actor
        .call(None, RpcMethod::Act(confirm_step()))
        .await
        .unwrap()
    {
        RpcResult::Act(act) => act,
        other => panic!("expected Act result on Cancel, got {other:?}"),
    };
    assert_eq!(cancel_res.completed, 0);
    assert_eq!(cancel_res.steps[0].confirmed, Some(false));
    assert_eq!(
        cancel_res.error.as_ref().map(|e| e.code),
        Some(ErrorCode::PolicyDenied)
    );
    {
        let st = backend.state.lock().unwrap();
        assert!(
            st.actions_log.is_empty(),
            "Cancel must not execute the step"
        );
        assert!(
            !st.active_overlay_annotations
                .iter()
                .any(|o| o.id.starts_with("confirm-step"))
        );
    }
    match actor.call(None, RpcMethod::Status).await.unwrap() {
        RpcResult::Status(st) => {
            assert_eq!(
                st.active_lease.as_ref().map(|l| l.session_id.as_str()),
                Some(session_id.as_str()),
                "Cancel must preserve the active control lease"
            );
        }
        other => panic!("expected Status after Cancel, got {other:?}"),
    }

    // 5c. Stop: aborts with StoppedByUser without executing step, clears highlight, releases lease,
    // and emits StreamEvent::StoppedByUser on the live UDS stream.
    let stop_res = match actor
        .call(None, RpcMethod::Act(confirm_step()))
        .await
        .unwrap()
    {
        RpcResult::Act(act) => act,
        other => panic!("expected Act result on Stop, got {other:?}"),
    };
    assert_eq!(stop_res.completed, 0);
    assert!(stop_res.stopped_early);
    assert_eq!(
        stop_res.error.as_ref().map(|e| e.code),
        Some(ErrorCode::StoppedByUser)
    );
    {
        let st = backend.state.lock().unwrap();
        assert!(st.actions_log.is_empty(), "Stop must not execute the step");
        assert!(
            !st.active_overlay_annotations
                .iter()
                .any(|o| o.id.starts_with("confirm-step"))
        );
        assert!(
            !st.control_active_history.last().copied().unwrap_or(true),
            "Stop must disarm control_active"
        );
    }
    match actor.call(None, RpcMethod::Status).await.unwrap() {
        RpcResult::Status(st) => {
            assert!(
                st.active_lease.is_none(),
                "Stop during confirm pill must release the active control lease"
            );
        }
        other => panic!("expected Status after Stop, got {other:?}"),
    }

    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            match stream.next_event().await {
                Ok(Some(StreamEvent::StoppedByUser {
                    session_id: Some(sid),
                    ..
                })) if sid == session_id => break,
                Ok(Some(_)) => {}
                Ok(None) => panic!("UDS stream closed before StoppedByUser"),
                Err(err) => panic!("UDS stream error while waiting for StoppedByUser: {err}"),
            }
        }
    })
    .await
    .expect("live stream must observe StoppedByUser after Stop during confirm pill");

    // 6. Dropping the UDS stream immediately cleans up subscriber and live capture stream.
    drop(stream);
    tokio::time::timeout(Duration::from_secs(2), async {
        while hub.active_subscribers() > 0 || backend.state.lock().unwrap().active_live_streams > 0
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("dropping UDS stream must immediately clean up subscriber and capture stream");

    let _ = tx.send(true);
    let _ = uds_task.await;
}

#[tokio::test]
async fn uds_act_display_relative_drag_and_move_window_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");
    let backend = Arc::new(MockBackend::new());
    backend
        .state
        .lock()
        .unwrap()
        .extra_displays
        .push(DisplayInfo {
            index: 1,
            id: 2,
            main: false,
            bounds: Rect {
                x: -1728.0,
                y: -1117.0,
                width: 1728.0,
                height: 1117.0,
            },
            pixel_width: 3456,
            pixel_height: 2234,
            scale: 2.0,
        });
    let policy = PolicyStore::new(tmp.path().join("policy.toml"));
    let audit = AuditLog::new(tmp.path());
    let engine = Arc::new(DesktopEngine::new(
        backend.clone(),
        Arc::new(SystemClock),
        policy,
        audit,
    ));
    let (tx, rx) = watch::channel(false);
    let uds_task = tokio::spawn(serve_uds(sock.clone(), engine, rx));
    wait_for_socket(&sock).await;

    let bin = env!("CARGO_BIN_EXE_desktop");
    let steps_json = serde_json::json!([
        {
            "op": "drag",
            "from": { "display": 0, "x": 100.0, "y": 200.0 },
            "to": { "display": 1, "x": 500.0, "y": 300.0 }
        },
        {
            "op": "move_window",
            "window_id": 101,
            "display": 1
        }
    ])
    .to_string();

    let out = Command::new(bin)
        .args([
            "--socket",
            sock.to_str().unwrap(),
            "--json",
            "act",
            &steps_json,
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out.status.success(),
        "desktop act failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed["completed"], 2, "response: {parsed}");
    assert!(parsed["error"].is_null(), "response: {parsed}");
    assert_eq!(parsed["steps"][0]["op"], "drag");
    assert_eq!(parsed["steps"][1]["op"], "move_window");
    assert!(
        parsed["steps"][1]["detail"]
            .as_str()
            .unwrap()
            .contains("display 1"),
        "expected display 1 in detail: {parsed}"
    );

    {
        let st = backend.state.lock().unwrap();
        assert_eq!(
            st.drag_calls,
            vec![(
                Point { x: 100.0, y: 200.0 },
                Point {
                    x: -1228.0,
                    y: -817.0
                },
                FocusMode::Auto,
            )]
        );
        assert_eq!(st.move_window_calls.len(), 1);
        assert_eq!(st.move_window_calls[0].window_id, 101);
        assert_eq!(
            st.move_window_calls[0].position,
            Some(Point {
                x: -1628.0,
                y: -1037.0
            })
        );
    }

    let _ = tx.send(true);
    let _ = uds_task.await;
}
