use std::sync::Arc;

use desktop::client::DesktopClient;
use desktop::mcp::DesktopMcp;
use desktop_core::mock::MockBackend;
use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock};
use desktop_daemon::remote::{bind_http, serve_http_listener};
use desktop_daemon::server::serve_uds;
use desktop_proto::{
    ActParams, ActionStep, ClickMode, ErrorCode, FocusMode, ListenConfig, MouseButton, PostAction,
    RpcMethod, RpcResult, ScreenshotParams, SnapshotParams, Target, TextMethod,
};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::watch;

#[tokio::test]
async fn tailscale_http_fleet_auth_routing_leases_and_list_hosts() {
    let tmp = TempDir::new().unwrap();
    let local_sock = tmp.path().join("local.sock");
    let token_path = tmp.path().join("token");
    std::fs::write(&token_path, "super-secret-fleet-token\n").unwrap();

    // 1. Start local UDS desktopd.
    let local_engine = Arc::new(DesktopEngine::new(
        Arc::new(MockBackend::new()),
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
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // 2. Start remote HTTP peer desktopd on loopback ephemeral port.
    let peer_engine = Arc::new(DesktopEngine::new(
        Arc::new(MockBackend::new()),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("peer-policy.toml")),
        AuditLog::new(&tmp.path().join("peer-state")),
    ));
    let listen = ListenConfig {
        bind: "127.0.0.1".into(),
        port: 0,
        token: None,
        token_file: Some(token_path.display().to_string()),
        require_tailscale: true, // loopback allowed cleanly in tests
        allow_non_tailscale: false,
    };
    let (listener, peer_addr, router) = bind_http(&listen, peer_engine).await.unwrap();
    let http_rx = tx.subscribe();
    let http_task =
        tokio::spawn(async move { serve_http_listener(listener, router, http_rx).await });

    // 3. Verify bearer token auth enforcement directly over HTTP.
    let http = reqwest::Client::new();
    let health_url = format!("http://{peer_addr}/v1/health");
    assert_eq!(
        http.get(&health_url).send().await.unwrap().status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        http.get(&health_url)
            .bearer_auth("wrong-token")
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        http.get(&health_url)
            .bearer_auth("super-secret-fleet-token")
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );

    // 4. Write fleet.toml with one reachable peer and one unreachable/offline peer.
    let fleet_path = tmp.path().join("fleet.toml");
    std::fs::write(
        &fleet_path,
        format!(
            "[hosts.pro]\naddr = \"{peer_addr}\"\ntoken_file = \"{}\"\n\n\
             [hosts.offline]\naddr = \"127.0.0.1:1\"\ntoken = \"x\"\nconnect_timeout_ms = 200\n",
            token_path.display()
        ),
    )
    .unwrap();

    // 5. list_hosts queries local + pro + offline concurrently.
    let client1 = DesktopClient::new_with_fleet(local_sock.clone(), fleet_path.clone(), "agent-1");
    let hosts = client1.list_hosts().await;
    assert_eq!(hosts.len(), 3);
    assert_eq!(hosts[0].alias, "local");
    assert!(hosts[0].reachable);
    let pro = hosts.iter().find(|h| h.alias == "pro").unwrap();
    assert!(pro.reachable);
    assert!(pro.status.is_some());
    let offline = hosts.iter().find(|h| h.alias == "offline").unwrap();
    assert!(!offline.reachable);
    assert!(offline.error.is_some());

    // 6. Remote snapshot, batched act, screenshot + unchanged short-circuit over HTTP.
    let snap = match client1
        .call(Some("pro"), RpcMethod::Snapshot(SnapshotParams::default()))
        .await
        .unwrap()
    {
        RpcResult::Snapshot(s) => s,
        _ => unreachable!(),
    };
    assert_eq!(snap.snapshot_id, "s1");

    let act = match client1
        .call(
            Some("pro"),
            RpcMethod::Act(ActParams {
                steps: vec![
                    ActionStep::SetText {
                        ref_id: Some("@e2".into()),
                        query: None,
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: None,
                        text: "remote fleet".into(),
                        replace: true,
                        submit: false,
                        method: TextMethod::Auto,
                        confirm: false,
                    },
                    ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    },
                ],
                after: PostAction::Snapshot,
                expect_snapshot: Some(snap.snapshot_id),
                focus_mode: FocusMode::Auto,
                release_after: false,
                dry_run: false,
            }),
        )
        .await
        .unwrap()
    {
        RpcResult::Act(r) => r,
        _ => unreachable!(),
    };
    assert_eq!(act.completed, 2);
    assert!(act.snapshot.is_some());

    let shot1 = match client1
        .call(
            Some("pro"),
            RpcMethod::Screenshot(ScreenshotParams::default()),
        )
        .await
        .unwrap()
    {
        RpcResult::Screenshot(s) => s,
        _ => unreachable!(),
    };
    assert!(!shot1.unchanged);
    assert!(shot1.data_base64.is_some());

    let shot2 = match client1
        .call(
            Some("pro"),
            RpcMethod::Screenshot(ScreenshotParams {
                if_changed_since: Some(shot1.hash),
                ..ScreenshotParams::default()
            }),
        )
        .await
        .unwrap()
    {
        RpcResult::Screenshot(s) => s,
        _ => unreachable!(),
    };
    assert!(shot2.unchanged);
    assert!(shot2.data_base64.is_none());

    // 6b. Verify raw binary /v1/screenshot endpoint directly (zero Base64 on the wire!).
    let bin_url = format!("http://{peer_addr}/v1/screenshot");
    let unauth_bin = http
        .post(&bin_url)
        .json(&json!({ "params": {} }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_bin.status(), reqwest::StatusCode::UNAUTHORIZED);

    let bin_shared = http
        .post(&bin_url)
        .bearer_auth("super-secret-fleet-token")
        .header("x-desktop-client-id", "99999")
        .json(&json!({ "params": {} }))
        .send()
        .await
        .unwrap();
    // Non-foreground read-only /v1/screenshot succeeds even while client1 holds the control lease.
    assert_eq!(bin_shared.status(), reqwest::StatusCode::OK);
    assert_eq!(
        bin_shared
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/jpeg")
    );
    assert!(!bin_shared.bytes().await.unwrap().is_empty());

    // Foreground /v1/screenshot mutates window focus -> still 422 with LeaseBusy while leased.
    let bin_fg = http
        .post(&bin_url)
        .bearer_auth("super-secret-fleet-token")
        .header("x-desktop-client-id", "99999")
        .json(&json!({ "params": { "focus_mode": "foreground" } }))
        .send()
        .await
        .unwrap();
    assert_eq!(bin_fg.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
    let fg_err: desktop_proto::RpcError = bin_fg.json().await.unwrap();
    assert_eq!(fg_err.code, ErrorCode::LeaseBusy);

    // CLI `desktop screenshot --host pro --window 101` succeeds while client1 holds the control lease.
    let cli_out_path = tmp.path().join("shared-win.jpg");
    let cli_out = tokio::process::Command::new(env!("CARGO_BIN_EXE_desktop"))
        .args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--host",
            "pro",
            "screenshot",
            "--window",
            "101",
            "-o",
            cli_out_path.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert!(
        cli_out.status.success(),
        "desktop screenshot CLI failed while lease was held: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    assert!(std::fs::metadata(&cli_out_path).unwrap().len() > 0);

    // 7. Second remote client still gets LeaseBusy on Snapshot (proving client1's lease remained intact
    //    across both shared /v1/screenshot and CLI exit /v1/disconnect) until client1 releases.
    let client2 = DesktopClient::new_with_fleet(local_sock.clone(), fleet_path.clone(), "agent-2");
    let busy = client2
        .call(Some("pro"), RpcMethod::Snapshot(SnapshotParams::default()))
        .await
        .unwrap_err();
    assert_eq!(busy.code, ErrorCode::LeaseBusy);

    client1.disconnect_remote("pro").await.unwrap();

    // Now raw binary /v1/screenshot succeeds with raw image bytes + X-Desktop-Meta header.
    let bin_ok = http
        .post(&bin_url)
        .bearer_auth("super-secret-fleet-token")
        .header("x-desktop-client-id", "99999")
        .json(&json!({ "params": {} }))
        .send()
        .await
        .unwrap();
    assert_eq!(bin_ok.status(), reqwest::StatusCode::OK);
    assert_eq!(
        bin_ok
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/jpeg")
    );
    let meta_hdr = bin_ok
        .headers()
        .get("x-desktop-meta")
        .and_then(|v| v.to_str().ok())
        .expect("x-desktop-meta header present")
        .to_string();
    let meta_val: serde_json::Value = serde_json::from_str(&meta_hdr).unwrap();
    assert_eq!(meta_val["unchanged"], json!(false));
    let raw_bytes = bin_ok.bytes().await.unwrap();
    assert!(!raw_bytes.is_empty());

    // Release 99999's lease via /v1/disconnect before MCP tests.
    let _ = http
        .post(format!("http://{peer_addr}/v1/disconnect"))
        .bearer_auth("super-secret-fleet-token")
        .header("x-desktop-client-id", "99999")
        .send()
        .await;

    // Now MCP client can talk to "pro" and list all hosts cleanly.
    let mcp = DesktopMcp::new_with_fleet(local_sock.clone(), fleet_path.clone());
    let list_blocks = mcp.dispatch("list_hosts", json!({})).await.unwrap();
    let list_txt = format!("{:?}", list_blocks[0]);
    assert!(list_txt.contains("pro"));
    assert!(list_txt.contains("offline"));

    // Acquire explicit control leases via MCP on both local UDS and remote "pro", then confirm
    // `desktop screenshot` CLI succeeds on both without LeaseBusy or disturbing MCP's leases.
    mcp.dispatch("session_start", json!({})).await.unwrap();
    mcp.dispatch("session_start", json!({ "host": "pro" }))
        .await
        .unwrap();

    for (extra_args, out_name) in [
        (vec!["screenshot", "--window", "101"], "mcp-local-win.jpg"),
        (
            vec!["--host", "pro", "screenshot", "--window", "101"],
            "mcp-pro-win.jpg",
        ),
    ] {
        let out_path = tmp.path().join(out_name);
        let out = tokio::process::Command::new(env!("CARGO_BIN_EXE_desktop"))
            .args([
                "--socket",
                local_sock.to_str().unwrap(),
                "--fleet",
                fleet_path.to_str().unwrap(),
            ])
            .args(&extra_args)
            .args(["-o", out_path.to_str().unwrap()])
            .output()
            .await
            .unwrap();
        assert!(
            out.status.success(),
            "CLI {extra_args:?} failed while MCP held control lease: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(std::fs::metadata(&out_path).unwrap().len() > 0);
    }

    // MCP still holds its lease on "pro" and can continue using it normally.
    let remote_snap = mcp
        .dispatch("snapshot", json!({ "host": "pro" }))
        .await
        .unwrap();
    assert!(format!("{:?}", remote_snap[0]).contains("@e3 button"));

    let _ = tx.send(true);
    let _ = uds_task.await;
    let _ = http_task.await;
}

#[tokio::test]
async fn remote_rpc_surfaces_serde_decode_error_and_distinguishes_body_read_error() {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    async fn spawn_one_shot_http(raw_response: &'static [u8]) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let _ = sock.write_all(raw_response).await;
                let _ = sock.shutdown().await;
            }
        });
        addr
    }

    let tmp = TempDir::new().unwrap();
    let local_sock = tmp.path().join("unused.sock");

    // Case 1: HTTP 200 with invalid RpcResponse JSON (simulating null f64 from non-finite Rect).
    let valid_snap = desktop_proto::RpcResponse::ok(
        1,
        RpcResult::Snapshot(Box::new(desktop_proto::Snapshot {
            snapshot_id: "s1".into(),
            app: desktop_proto::AppInfo {
                name: "Gemini".into(),
                bundle_id: None,
                pid: None,
                path: None,
                running: true,
            },
            window_id: Some(1),
            window_title: Some("Connected Apps".into()),
            window_bounds: Some(desktop_proto::Rect {
                x: 12345.0,
                y: 0.0,
                width: 10.0,
                height: 10.0,
            }),
            truncated: false,
            total_nodes: 1,
            emitted_nodes: 1,
            elapsed_ms: 1,
            root: desktop_proto::UiNode {
                ref_id: "@e1".into(),
                role: "window".into(),
                subrole: None,
                title: None,
                label: None,
                value: None,
                bounds: None,
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![],
                children: vec![],
            },
        })),
    );
    let bad_json_body = serde_json::to_string(&valid_snap)
        .unwrap()
        .replace("12345.0", "null");
    let bad_http = Box::leak(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            bad_json_body.len(),
            bad_json_body
        )
        .into_bytes()
        .into_boxed_slice(),
    );
    let bad_json_addr = spawn_one_shot_http(bad_http).await;

    // Case 2: HTTP 200 claiming Content-Length: 500 but closing after 10 bytes (body read error).
    let truncated_http: &'static [u8] =
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 500\r\nConnection: close\r\n\r\n{\"ok\":true";
    let truncated_addr = spawn_one_shot_http(truncated_http).await;

    let fleet_path = tmp.path().join("fleet.toml");
    std::fs::write(
        &fleet_path,
        format!(
            "[hosts.badjson]\naddr = \"{bad_json_addr}\"\ntoken = \"tok\"\n\n\
             [hosts.trunc]\naddr = \"{truncated_addr}\"\ntoken = \"tok\"\n"
        ),
    )
    .unwrap();

    let client = DesktopClient::new_with_fleet(local_sock, fleet_path, "test-client");

    let decode_err = client
        .call(Some("badjson"), RpcMethod::Status)
        .await
        .unwrap_err();
    assert_eq!(decode_err.code, ErrorCode::Internal);
    assert!(
        decode_err
            .message
            .contains(&format!("({} bytes)", bad_json_body.len())),
        "expected byte count in error message, got: {}",
        decode_err.message
    );
    assert!(
        decode_err.message.contains("invalid type: null")
            || decode_err.message.contains("expected f64"),
        "expected exact serde_json error detail, got: {}",
        decode_err.message
    );

    let read_err = client
        .call(Some("trunc"), RpcMethod::Status)
        .await
        .unwrap_err();
    assert_eq!(read_err.code, ErrorCode::BackendError);
    assert!(
        read_err.message.contains("read RPC response body"),
        "expected body read error message, got: {}",
        read_err.message
    );
}

#[tokio::test]
async fn non_lease_remote_calls_skip_v1_disconnect_while_lease_calls_cleanup() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use desktop_proto::{
        ListWindowsParams, OverlayItem, OverlayParams, OverlayStyle, OverlayTarget,
        SessionStartParams,
    };
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let tmp = TempDir::new().unwrap();
    let local_sock = tmp.path().join("unused.sock");
    let token_path = tmp.path().join("token");
    std::fs::write(&token_path, "disconnect-count-token\n").unwrap();

    let peer_engine = Arc::new(DesktopEngine::new(
        Arc::new(MockBackend::new()),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("peer-policy.toml")),
        AuditLog::new(&tmp.path().join("peer-state")),
    ));
    let listen = ListenConfig {
        bind: "127.0.0.1".into(),
        port: 0,
        token: None,
        token_file: Some(token_path.display().to_string()),
        require_tailscale: true,
        allow_non_tailscale: false,
    };
    let (listener, real_peer_addr, router) = bind_http(&listen, peer_engine).await.unwrap();
    let (tx, rx) = watch::channel(false);
    let http_task = tokio::spawn(async move { serve_http_listener(listener, router, rx).await });

    // Transparent TCP proxy that counts every HTTP `POST /v1/disconnect` request line.
    let disconnect_hits = Arc::new(AtomicUsize::new(0));
    let proxy_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    let hits_for_proxy = Arc::clone(&disconnect_hits);
    let mut proxy_rx = tx.subscribe();
    let proxy_task = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = proxy_rx.wait_for(|v| *v) => break,
                accepted = proxy_listener.accept() => {
                    let Ok((mut inbound, _)) = accepted else { break; };
                    let hits = Arc::clone(&hits_for_proxy);
                    tokio::spawn(async move {
                        let Ok(mut outbound) = tokio::net::TcpStream::connect(real_peer_addr).await else {
                            return;
                        };
                        let (mut in_r, mut in_w) = inbound.split();
                        let (mut out_r, mut out_w) = outbound.split();
                        let c2s = async {
                            let mut buf = [0u8; 8192];
                            let mut window = Vec::<u8>::new();
                            loop {
                                match in_r.read(&mut buf).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => {
                                        window.extend_from_slice(&buf[..n]);
                                        let needle = b"POST /v1/disconnect ";
                                        let mut search_from = 0usize;
                                        while let Some(pos) = window[search_from..]
                                            .windows(needle.len())
                                            .position(|w| w == needle)
                                        {
                                            hits.fetch_add(1, Ordering::SeqCst);
                                            search_from += pos + needle.len();
                                        }
                                        // Keep only a small tail in case a request line spans reads.
                                        if window.len() > needle.len() {
                                            let drain_to = window.len() - needle.len();
                                            window.drain(..drain_to);
                                        }
                                        if out_w.write_all(&buf[..n]).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                            let _ = out_w.shutdown().await;
                        };
                        let s2c = async {
                            let _ = tokio::io::copy(&mut out_r, &mut in_w).await;
                            let _ = in_w.shutdown().await;
                        };
                        let _ = tokio::join!(c2s, s2c);
                    });
                }
            }
        }
    });

    let fleet_path = tmp.path().join("fleet.toml");
    std::fs::write(
        &fleet_path,
        format!(
            "[hosts.peer]\naddr = \"{proxy_addr}\"\ntoken_file = \"{}\"\n",
            token_path.display()
        ),
    )
    .unwrap();

    // 1. Non-lease remote RPCs must NOT trigger /v1/disconnect on disconnect_all_remotes() or disconnect_remote().
    let client = DesktopClient::new_with_fleet(local_sock.clone(), fleet_path.clone(), "cli-1");
    client.call(Some("peer"), RpcMethod::Status).await.unwrap();
    client
        .call(
            Some("peer"),
            RpcMethod::ListWindows(ListWindowsParams::default()),
        )
        .await
        .unwrap();
    client
        .call(
            Some("peer"),
            RpcMethod::Overlay(OverlayParams {
                items: vec![OverlayItem {
                    id: Some("o1".into()),
                    target: OverlayTarget::Point { x: 10.0, y: 20.0 },
                    style: OverlayStyle::Pointer,
                    label: None,
                    color: None,
                    ttl_ms: None,
                    sticky: false,
                    dismissible: false,
                }],
                clear: true,
            }),
        )
        .await
        .unwrap();
    client
        .call(
            Some("peer"),
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::Sleep {
                    ms: 1,
                    confirm: false,
                }],
                dry_run: true,
                ..ActParams::default()
            }),
        )
        .await
        .unwrap();
    client
        .call(
            Some("peer"),
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::Sleep {
                    ms: 1,
                    confirm: false,
                }],
                release_after: true,
                ..ActParams::default()
            }),
        )
        .await
        .unwrap();
    client
        .call(
            Some("peer"),
            RpcMethod::SessionStart(SessionStartParams::default()),
        )
        .await
        .unwrap();
    client
        .call(Some("peer"), RpcMethod::SessionEnd)
        .await
        .unwrap();

    client.disconnect_all_remotes().await;
    client.disconnect_remote("peer").await.unwrap();
    assert_eq!(
        disconnect_hits.load(Ordering::SeqCst),
        0,
        "non-lease and already-released remote calls must NOT send /v1/disconnect"
    );

    // Verify peer has no leaked lease after dry_run / release_after / session_end.
    let RpcResult::Status(st) = client.call(Some("peer"), RpcMethod::Status).await.unwrap() else {
        panic!("expected Status");
    };
    assert!(st.active_lease.is_none());

    // 2. CLI subprocesses for non-lease commands also trigger ZERO /v1/disconnect calls on exit.
    let bin = env!("CARGO_BIN_EXE_desktop");
    for args in [
        vec!["status"],
        vec!["windows"],
        vec!["overlay", "--clear"],
        vec!["act", "--dry-run", r#"[{"op":"sleep","ms":1}]"#],
        vec!["act", "--release-after", r#"[{"op":"sleep","ms":1}]"#],
    ] {
        let mut cmd = tokio::process::Command::new(bin);
        cmd.args([
            "--socket",
            local_sock.to_str().unwrap(),
            "--fleet",
            fleet_path.to_str().unwrap(),
            "--host",
            "peer",
        ]);
        cmd.args(&args);
        let out = cmd.output().await.unwrap();
        assert!(
            out.status.success(),
            "CLI {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_eq!(
        disconnect_hits.load(Ordering::SeqCst),
        0,
        "non-lease remote CLI commands must NOT send /v1/disconnect on exit"
    );

    // 3. Lease-acquiring calls (Snapshot, Screenshot, Act without release_after) MUST send /v1/disconnect
    //    on cleanup and release the server-side lease cleanly.
    client
        .call(Some("peer"), RpcMethod::Snapshot(SnapshotParams::default()))
        .await
        .unwrap();
    client.disconnect_all_remotes().await;
    assert_eq!(disconnect_hits.load(Ordering::SeqCst), 1);

    client
        .call(
            Some("peer"),
            RpcMethod::Screenshot(ScreenshotParams::default()),
        )
        .await
        .unwrap();
    client.disconnect_remote("peer").await.unwrap();
    assert_eq!(disconnect_hits.load(Ordering::SeqCst), 2);

    client
        .call(
            Some("peer"),
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::Sleep {
                    ms: 1,
                    confirm: false,
                }],
                release_after: false,
                dry_run: false,
                ..ActParams::default()
            }),
        )
        .await
        .unwrap();
    client.disconnect_all_remotes().await;
    assert_eq!(disconnect_hits.load(Ordering::SeqCst), 3);

    let RpcResult::Status(st_final) = client.call(Some("peer"), RpcMethod::Status).await.unwrap()
    else {
        panic!("expected Status");
    };
    assert!(st_final.active_lease.is_none());

    let _ = tx.send(true);
    let _ = proxy_task.await;
    let _ = http_task.await;
}
