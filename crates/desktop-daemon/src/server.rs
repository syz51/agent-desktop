use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result};
use desktop_core::{DesktopEngine, SecretPromptCancel};
use desktop_proto::{
    ErrorCode, RpcError, RpcMethod, RpcPayload, RpcRequest, RpcResponse, RpcResult,
};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;
use zeroize::Zeroize as _;

const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Serve newline-delimited JSON RPC over a `0600` Unix domain socket until `shutdown` fires.
pub async fn serve_uds(
    socket_path: PathBuf,
    engine: Arc<DesktopEngine>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    prepare_socket_path(&socket_path)?;
    let listener = UnixListener::bind(&socket_path)
        .with_context(|| format!("bind Unix socket {}", socket_path.display()))?;
    fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600))
        .with_context(|| format!("chmod 0600 {}", socket_path.display()))?;

    tracing::info!(socket = %socket_path.display(), "desktopd listening on Unix socket");

    let next_client = Arc::new(AtomicU64::new(1));

    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _addr)) => {
                        let client_id = next_client.fetch_add(1, Ordering::Relaxed);
                        let eng = Arc::clone(&engine);
                        let conn_shutdown = shutdown.clone();
                        tokio::spawn(async move {
                            handle_connection(client_id, stream, eng, conn_shutdown).await;
                        });
                    }
                    Err(err) => {
                        tracing::warn!(%err, "failed to accept UDS client");
                    }
                }
            }
        }
    }

    engine.shutdown_streams();
    let _ = fs::remove_file(&socket_path);
    Ok(())
}

fn prepare_socket_path(socket_path: &Path) -> Result<()> {
    if let Some(parent) = socket_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create socket directory {}", parent.display()))?;
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }
    if socket_path.exists() {
        // Check if another live daemon is already bound before removing a stale socket file.
        if std::os::unix::net::UnixStream::connect(socket_path).is_ok() {
            anyhow::bail!(
                "another desktopd instance is already listening at {}",
                socket_path.display()
            );
        }
        fs::remove_file(socket_path)
            .with_context(|| format!("remove stale socket {}", socket_path.display()))?;
    }
    Ok(())
}

async fn handle_connection(
    client_id: u64,
    stream: UnixStream,
    engine: Arc<DesktopEngine>,
    mut shutdown: watch::Receiver<bool>,
) {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line = String::new();

    loop {
        line.clear();
        let read_res = reader.read_line(&mut line).await;
        match read_res {
            Ok(0) => break,
            Ok(n) if n > MAX_LINE_BYTES => {
                let resp = RpcResponse::err(
                    0,
                    RpcError::new(ErrorCode::InvalidInput, "request exceeds 16 MiB limit"),
                );
                let _ = write_response(&mut write_half, resp).await;
                break;
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(client_id, %err, "client read error");
                break;
            }
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        match serde_json::from_str::<RpcRequest>(trimmed) {
            Ok(RpcRequest {
                id,
                method: RpcMethod::Stream(params),
                ..
            }) => {
                let eng = Arc::clone(&engine);
                let sub_res =
                    tokio::task::spawn_blocking(move || eng.subscribe_stream(params)).await;
                let mut sub = match sub_res {
                    Ok(Ok(sub)) => sub,
                    Ok(Err(err)) => {
                        let resp = RpcResponse::err(id, err);
                        if write_response(&mut write_half, resp).await.is_err() {
                            break;
                        }
                        continue;
                    }
                    Err(join_err) => {
                        let resp = RpcResponse::err(
                            id,
                            RpcError::new(ErrorCode::Internal, format!("worker panic: {join_err}")),
                        );
                        if write_response(&mut write_half, resp).await.is_err() {
                            break;
                        }
                        continue;
                    }
                };

                let started = RpcResponse::ok(
                    id,
                    RpcResult::StreamStarted {
                        subscriber_id: sub.subscriber_id(),
                        target: sub.params().target.clone(),
                        max_fps: sub.params().max_fps,
                        format: sub.params().format,
                        metadata_only: sub.params().metadata_only,
                    },
                );
                if write_response(&mut write_half, started).await.is_err() {
                    break;
                }

                // Stream NDJSON `StreamEvent` lines until client disconnects or daemon shuts down.
                let mut peer_buf = String::new();
                loop {
                    peer_buf.clear();
                    tokio::select! {
                        biased;
                        _ = shutdown.changed() => {
                            if *shutdown.borrow() {
                                break;
                            }
                        }
                        read = reader.read_line(&mut peer_buf) => {
                            match read {
                                Ok(0) | Err(_) => break,
                                Ok(_) => {}
                            }
                        }
                        ev = sub.recv() => {
                            let Some(event) = ev else {
                                break;
                            };
                            if write_ndjson_line(&mut write_half, &event).await.is_err() {
                                break;
                            }
                        }
                    }
                }
                drop(sub);
                break;
            }
            Ok(RpcRequest {
                id,
                method: RpcMethod::RequestSecretPrompt(params),
                ..
            }) => {
                // Pre-allocate a request-scoped cancellation token BEFORE spawning the blocking
                // worker so EOF/shutdown cannot race ahead of registration and cannot cancel
                // another client's active prompt that happens to share the same request_id.
                let cancel = Arc::new(SecretPromptCancel::new());
                let worker_cancel = Arc::clone(&cancel);
                let eng = Arc::clone(&engine);
                let mut prompt_task = tokio::task::spawn_blocking(move || {
                    eng.handle_request_secret_prompt_with_cancel(
                        Some(client_id),
                        params,
                        worker_cancel,
                    )
                });

                // Monitor peer EOF using cancel-safe `fill_buf()` without consuming bytes:
                // - `Ok([]) | Err(_)` means true peer disconnect -> cancel this request immediately.
                // - `Ok(non_empty)` means pipelined follow-up bytes are buffered in `reader`; stop
                //   polling `fill_buf()` so the next main-loop iteration parses them intact with
                //   full `MAX_LINE_BYTES` framing enforcement.
                let mut watch_eof = reader.buffer().is_empty();
                let mut client_disconnected = false;

                let res = loop {
                    tokio::select! {
                        biased;
                        res = &mut prompt_task => break res,
                        _ = shutdown.changed() => {
                            if *shutdown.borrow() {
                                cancel.cancel();
                                engine.notify_secret_prompt_waiters();
                                client_disconnected = true;
                                break prompt_task.await;
                            }
                        }
                        peek = reader.fill_buf(), if watch_eof => {
                            match peek {
                                Ok([]) | Err(_) => {
                                    cancel.cancel();
                                    engine.notify_secret_prompt_waiters();
                                    client_disconnected = true;
                                    break prompt_task.await;
                                }
                                Ok(_) => {
                                    watch_eof = false;
                                }
                            }
                        }
                    }
                };

                if client_disconnected {
                    // Drop result immediately (SecretValues::drop zeroizes any in-memory bytes).
                    drop(res);
                    break;
                }

                let response = match res {
                    Ok(Ok(val)) => RpcResponse::ok(id, val),
                    Ok(Err(err)) => RpcResponse::err(id, err),
                    Err(join_err) => RpcResponse::err(
                        id,
                        RpcError::new(ErrorCode::Internal, format!("worker panic: {join_err}")),
                    ),
                };
                if write_response(&mut write_half, response).await.is_err() {
                    break;
                }
            }
            Ok(req) => {
                let id = req.id;
                let eng = Arc::clone(&engine);
                let res = tokio::task::spawn_blocking(move || {
                    eng.handle(
                        Some(client_id),
                        req.session_id.as_deref(),
                        req.caller.as_deref(),
                        req.method,
                    )
                })
                .await;
                let response = match res {
                    Ok(Ok(val)) => RpcResponse::ok(id, val),
                    Ok(Err(err)) => RpcResponse::err(id, err),
                    Err(join_err) => RpcResponse::err(
                        id,
                        RpcError::new(ErrorCode::Internal, format!("worker panic: {join_err}")),
                    ),
                };
                if write_response(&mut write_half, response).await.is_err() {
                    break;
                }
            }
            Err(err) => {
                let response = RpcResponse::err(
                    0,
                    RpcError::with_next(
                        ErrorCode::InvalidInput,
                        format!("invalid RPC JSON: {err}"),
                        "Send a valid RpcRequest JSON object followed by a newline.",
                    ),
                );
                if write_response(&mut write_half, response).await.is_err() {
                    break;
                }
            }
        }
    }

    // Drop any lease held by this client immediately on disconnect.
    let eng = Arc::clone(&engine);
    let _ = tokio::task::spawn_blocking(move || eng.on_client_disconnect(client_id)).await;
}

async fn write_ndjson_line<T: serde::Serialize>(
    writer: &mut tokio::net::unix::OwnedWriteHalf,
    value: &T,
) -> std::io::Result<()> {
    let mut buf = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    buf.push(b'\n');
    writer.write_all(&buf).await?;
    writer.flush().await
}

async fn write_response(
    writer: &mut tokio::net::unix::OwnedWriteHalf,
    response: RpcResponse,
) -> std::io::Result<()> {
    let contains_secret = matches!(
        &response.payload,
        RpcPayload::Ok { result } if matches!(**result, RpcResult::SecretPrompt(_))
    );
    let mut buf = serde_json::to_vec(&response).unwrap_or_else(|_| b"{}".to_vec());
    // Drop `response` immediately so `SecretValues::drop` zeroizes heap secret strings right away.
    drop(response);
    buf.push(b'\n');
    let res = async {
        writer.write_all(&buf).await?;
        writer.flush().await
    }
    .await;
    if contains_secret {
        buf.zeroize();
    }
    res
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use desktop_core::mock::MockBackend;
    use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock};
    use desktop_proto::{RpcMethod, RpcRequest, RpcResponse, RpcResult, SnapshotParams};
    use tempfile::TempDir;
    use tokio::io::BufReader;
    use tokio::net::UnixStream;
    use tokio::sync::watch;

    use super::*;

    async fn send_rpc(stream: &mut UnixStream, req: &RpcRequest) -> RpcResponse {
        let mut line = serde_json::to_vec(req).unwrap();
        line.push(b'\n');
        stream.write_all(&line).await.unwrap();
        stream.flush().await.unwrap();

        let mut reader = BufReader::new(stream);
        let mut resp_line = String::new();
        reader.read_line(&mut resp_line).await.unwrap();
        serde_json::from_str(&resp_line).unwrap()
    }

    #[tokio::test]
    async fn uds_roundtrip_and_disconnect_releases_lease() {
        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("desktopd.sock");
        let backend = Arc::new(MockBackend::new());
        let engine = Arc::new(DesktopEngine::new(
            backend,
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));

        let (tx, rx) = watch::channel(false);
        let server_sock = sock.clone();
        let server_task = tokio::spawn(async move { serve_uds(server_sock, engine, rx).await });

        // Wait briefly for socket creation.
        for _ in 0..50 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // Client 1 connects and takes a snapshot (auto-acquires lease).
        let mut c1 = UnixStream::connect(&sock).await.unwrap();
        let r1 = send_rpc(
            &mut c1,
            &RpcRequest {
                id: 1,
                session_id: None,
                caller: Some("client1".into()),
                method: RpcMethod::Snapshot(SnapshotParams::default()),
            },
        )
        .await;
        assert!(matches!(r1.into_result().unwrap(), RpcResult::Snapshot(_)));

        // Client 2 is blocked by LeaseBusy while client 1 stays connected.
        let mut c2 = UnixStream::connect(&sock).await.unwrap();
        let r2 = send_rpc(
            &mut c2,
            &RpcRequest {
                id: 2,
                session_id: None,
                caller: Some("client2".into()),
                method: RpcMethod::Snapshot(SnapshotParams::default()),
            },
        )
        .await;
        assert_eq!(r2.into_result().unwrap_err().code, ErrorCode::LeaseBusy);

        // Drop client 1 -> server detects EOF and frees lease immediately.
        drop(c1);
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;

        let r3 = send_rpc(
            &mut c2,
            &RpcRequest {
                id: 3,
                session_id: None,
                caller: Some("client2".into()),
                method: RpcMethod::Snapshot(SnapshotParams::default()),
            },
        )
        .await;
        assert!(matches!(r3.into_result().unwrap(), RpcResult::Snapshot(_)));

        let _ = tx.send(true);
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn uds_set_excluded_windows_merges_and_cleans_up_on_disconnect() {
        use desktop_proto::ExcludeWindowsParams;

        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("desktopd.sock");
        let backend = Arc::new(MockBackend::new());
        let engine = Arc::new(DesktopEngine::new(
            backend.clone(),
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));

        let (tx, rx) = watch::channel(false);
        let server_sock = sock.clone();
        let server_task = tokio::spawn(async move { serve_uds(server_sock, engine, rx).await });

        for _ in 0..50 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // Companion HUD client 1 registers window 4242 (no lease acquired).
        let mut hud1 = UnixStream::connect(&sock).await.unwrap();
        let r1 = send_rpc(
            &mut hud1,
            &RpcRequest {
                id: 1,
                session_id: None,
                caller: Some("copilot-hud".into()),
                method: RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
                    window_ids: vec![4242],
                }),
            },
        )
        .await;
        assert_eq!(
            r1.into_result().unwrap(),
            RpcResult::ExcludedWindows { count: 1 }
        );
        assert_eq!(
            backend.state.lock().unwrap().external_excluded_windows,
            vec![4242]
        );

        // Another client can still acquire a snapshot lease normally while HUD 1 is connected.
        let mut agent = UnixStream::connect(&sock).await.unwrap();
        let r_snap = send_rpc(
            &mut agent,
            &RpcRequest {
                id: 2,
                session_id: None,
                caller: Some("agent".into()),
                method: RpcMethod::Snapshot(SnapshotParams::default()),
            },
        )
        .await;
        assert!(matches!(
            r_snap.into_result().unwrap(),
            RpcResult::Snapshot(_)
        ));

        // Companion HUD client 2 registers window 5151 -> union is [4242, 5151].
        let mut hud2 = UnixStream::connect(&sock).await.unwrap();
        let r2 = send_rpc(
            &mut hud2,
            &RpcRequest {
                id: 3,
                session_id: None,
                caller: Some("copilot-hud-2".into()),
                method: RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
                    window_ids: vec![5151],
                }),
            },
        )
        .await;
        assert_eq!(
            r2.into_result().unwrap(),
            RpcResult::ExcludedWindows { count: 2 }
        );
        assert_eq!(
            backend.state.lock().unwrap().external_excluded_windows,
            vec![4242, 5151]
        );

        // Dropping HUD 1 triggers UDS EOF -> on_client_disconnect removes 4242 automatically.
        drop(hud1);
        for _ in 0..50 {
            if backend.state.lock().unwrap().external_excluded_windows == vec![5151] {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(
            backend.state.lock().unwrap().external_excluded_windows,
            vec![5151]
        );

        // Explicit clear on HUD 2 empties the exclusion list immediately.
        let r_clear = send_rpc(
            &mut hud2,
            &RpcRequest {
                id: 4,
                session_id: None,
                caller: Some("copilot-hud-2".into()),
                method: RpcMethod::SetExcludedWindows(ExcludeWindowsParams::default()),
            },
        )
        .await;
        assert_eq!(
            r_clear.into_result().unwrap(),
            RpcResult::ExcludedWindows { count: 0 }
        );
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .external_excluded_windows
                .is_empty()
        );

        drop(hud2);
        drop(agent);
        let _ = tx.send(true);
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn uds_secret_prompt_save_cancel_and_disconnect_over_0600_socket() {
        use desktop_core::mock::MockSecretPromptOutcome;
        use desktop_proto::{
            CancelSecretPromptParams, RequestSecretPromptParams, SecretFieldSpec,
            SecretPromptStatus, SecretValues,
        };

        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("desktopd.sock");
        let audit_path = tmp.path().join("events.jsonl");
        let backend = Arc::new(MockBackend::new());
        let engine = Arc::new(DesktopEngine::new(
            backend.clone(),
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));

        let (tx, rx) = watch::channel(false);
        let server_sock = sock.clone();
        let server_task = tokio::spawn(async move { serve_uds(server_sock, engine, rx).await });

        for _ in 0..50 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // Verify socket permissions are strictly 0600.
        let mode = fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // 1. Multi-field Save over UDS.
        let mut expected = SecretValues::new();
        expected.insert("token".into(), "uds-secret-xyz-999".into());
        expected.insert("org".into(), "acme".into());
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::Save(expected));

        let mut c1 = UnixStream::connect(&sock).await.unwrap();
        let saved = send_rpc(
            &mut c1,
            &RpcRequest {
                id: 1,
                session_id: None,
                caller: Some("agent-board".into()),
                method: RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "uds-sec-1".into(),
                    label: "Registry Credentials".into(),
                    reason: "Push release container".into(),
                    fields: vec![
                        SecretFieldSpec {
                            name: "token".into(),
                            label: "Token".into(),
                            optional: false,
                        },
                        SecretFieldSpec {
                            name: "org".into(),
                            label: "Org".into(),
                            optional: true,
                        },
                    ],
                    url: Some("https://example.com/tokens".into()),
                    agent_id: "antigravity:t3-55".into(),
                    expires_at: chrono::Utc::now() + chrono::Duration::seconds(120),
                }),
            },
        )
        .await;
        match saved.into_result().unwrap() {
            RpcResult::SecretPrompt(r) => {
                assert_eq!(r.request_id, "uds-sec-1");
                assert_eq!(r.status, SecretPromptStatus::Saved);
                let vals = r.values.as_ref().unwrap();
                assert_eq!(vals.get("token"), Some("uds-secret-xyz-999"));
                assert_eq!(vals.get("org"), Some("acme"));
            }
            other => panic!("expected SecretPrompt, got {other:?}"),
        }

        // Audit log must never contain secret bytes.
        if audit_path.exists() {
            let log = fs::read_to_string(&audit_path).unwrap();
            assert!(!log.contains("uds-secret-xyz-999"));
        }

        // 2. Concurrent remote cancel_secret_prompt from a second UDS connection.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::WaitUntilCancelled);
        let sock_for_req = sock.clone();
        let req_task = tokio::spawn(async move {
            let mut stream = UnixStream::connect(&sock_for_req).await.unwrap();
            send_rpc(
                &mut stream,
                &RpcRequest {
                    id: 2,
                    session_id: None,
                    caller: Some("agent-board".into()),
                    method: RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                        request_id: "uds-sec-cancel".into(),
                        label: "Sudo".into(),
                        reason: "Remote cancel test".into(),
                        fields: vec![],
                        url: None,
                        agent_id: "antigravity:t3-56".into(),
                        expires_at: chrono::Utc::now() + chrono::Duration::seconds(120),
                    }),
                },
            )
            .await
        });

        for _ in 0..100 {
            if backend.state.lock().unwrap().secret_prompt_requests.len() == 2 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(
            backend.state.lock().unwrap().secret_prompt_requests.len(),
            2
        );

        let mut c2 = UnixStream::connect(&sock).await.unwrap();
        let cancel_resp = send_rpc(
            &mut c2,
            &RpcRequest {
                id: 3,
                session_id: None,
                caller: Some("agent-board-web".into()),
                method: RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
                    request_id: "uds-sec-cancel".into(),
                }),
            },
        )
        .await;
        assert_eq!(
            cancel_resp.into_result().unwrap(),
            RpcResult::SecretPromptCancelled {
                request_id: "uds-sec-cancel".into(),
                cancelled: true,
            }
        );

        match req_task.await.unwrap().into_result().unwrap() {
            RpcResult::SecretPrompt(r) => {
                assert_eq!(r.request_id, "uds-sec-cancel");
                assert_eq!(r.status, SecretPromptStatus::Cancelled);
                assert!(r.values.is_none());
            }
            other => panic!("expected Cancelled, got {other:?}"),
        }

        // 3. Disconnecting the waiting UDS client immediately cancels the active prompt.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::WaitUntilCancelled);
        let mut c3 = UnixStream::connect(&sock).await.unwrap();
        let req3 = RpcRequest {
            id: 4,
            session_id: None,
            caller: Some("agent-board".into()),
            method: RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                request_id: "uds-sec-eof".into(),
                label: "EOF Test".into(),
                reason: "Client disconnects early".into(),
                fields: vec![],
                url: None,
                agent_id: "antigravity:t3-57".into(),
                expires_at: chrono::Utc::now() + chrono::Duration::seconds(120),
            }),
        };
        let mut line = serde_json::to_vec(&req3).unwrap();
        line.push(b'\n');
        c3.write_all(&line).await.unwrap();
        c3.flush().await.unwrap();

        for _ in 0..100 {
            if backend.state.lock().unwrap().secret_prompt_requests.len() == 3 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        drop(c3);

        // Once EOF cancels uds-sec-eof, cancelling it again reports cancelled: false.
        let mut cleared = false;
        for _ in 0..100 {
            let check = send_rpc(
                &mut c2,
                &RpcRequest {
                    id: 5,
                    session_id: None,
                    caller: Some("probe".into()),
                    method: RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
                        request_id: "uds-sec-eof".into(),
                    }),
                },
            )
            .await;
            if matches!(
                check.into_result().unwrap(),
                RpcResult::SecretPromptCancelled {
                    cancelled: false,
                    ..
                }
            ) {
                cleared = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(cleared, "UDS EOF must cancel active secret prompt promptly");

        // 4. Duplicate request_id from another client that immediately disconnects must NOT
        //    cancel Client A's active prompt, and pipelined follow-up RPCs are preserved intact.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::WaitUntilCancelled);
        let sock_a = sock.clone();
        let task_a = tokio::spawn(async move {
            let mut sa = UnixStream::connect(&sock_a).await.unwrap();
            let req_a = RpcRequest {
                id: 10,
                session_id: None,
                caller: Some("client-a".into()),
                method: RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "uds-sec-owned".into(),
                    label: "Owned".into(),
                    reason: "Must survive duplicate disconnect".into(),
                    fields: vec![],
                    url: None,
                    agent_id: "antigravity:a".into(),
                    expires_at: chrono::Utc::now() + chrono::Duration::seconds(120),
                }),
            };
            let pipelined_status = RpcRequest {
                id: 11,
                session_id: None,
                caller: Some("client-a".into()),
                method: RpcMethod::Status,
            };
            let mut payload = serde_json::to_vec(&req_a).unwrap();
            payload.push(b'\n');
            payload.extend(serde_json::to_vec(&pipelined_status).unwrap());
            payload.push(b'\n');
            sa.write_all(&payload).await.unwrap();
            sa.flush().await.unwrap();

            let mut reader = BufReader::new(sa);
            let mut l1 = String::new();
            let mut l2 = String::new();
            reader.read_line(&mut l1).await.unwrap();
            reader.read_line(&mut l2).await.unwrap();
            (
                serde_json::from_str::<RpcResponse>(&l1).unwrap(),
                serde_json::from_str::<RpcResponse>(&l2).unwrap(),
            )
        });

        for _ in 0..100 {
            if backend.state.lock().unwrap().secret_prompt_requests.len() == 4 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        // Client B sends a duplicate request_id and immediately closes its socket.
        let mut sb = UnixStream::connect(&sock).await.unwrap();
        let dup_req = RpcRequest {
            id: 12,
            session_id: None,
            caller: Some("client-b".into()),
            method: RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                request_id: "uds-sec-owned".into(),
                label: "Dup".into(),
                reason: "Dup disconnect".into(),
                fields: vec![],
                url: None,
                agent_id: "antigravity:b".into(),
                expires_at: chrono::Utc::now() + chrono::Duration::seconds(120),
            }),
        };
        let mut dup_line = serde_json::to_vec(&dup_req).unwrap();
        dup_line.push(b'\n');
        sb.write_all(&dup_line).await.unwrap();
        sb.flush().await.unwrap();
        drop(sb);
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;

        // Client A's prompt must STILL be active (cancelling it explicitly returns cancelled: true).
        let explicit_cancel = send_rpc(
            &mut c2,
            &RpcRequest {
                id: 13,
                session_id: None,
                caller: Some("owner".into()),
                method: RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
                    request_id: "uds-sec-owned".into(),
                }),
            },
        )
        .await;
        assert_eq!(
            explicit_cancel.into_result().unwrap(),
            RpcResult::SecretPromptCancelled {
                request_id: "uds-sec-owned".into(),
                cancelled: true,
            }
        );

        let (resp_prompt, resp_status) = task_a.await.unwrap();
        assert!(matches!(
            resp_prompt.into_result().unwrap(),
            RpcResult::SecretPrompt(r) if r.status == SecretPromptStatus::Cancelled
        ));
        assert!(matches!(
            resp_status.into_result().unwrap(),
            RpcResult::Status(_)
        ));

        drop(c1);
        drop(c2);
        let _ = tx.send(true);
        let _ = server_task.await;
    }
}
