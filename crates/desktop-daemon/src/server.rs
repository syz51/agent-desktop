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
use tokio::io::{AsyncBufRead, AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;
use zeroize::Zeroize as _;

const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq)]
enum ReadLineOutcome {
    Eof,
    Line(usize),
    TooLong,
}

/// Read a single UTF-8 line up to `max_bytes` (including any trailing `\n`).
///
/// Stops immediately with [`ReadLineOutcome::TooLong`] as soon as more than
/// `max_bytes` bytes arrive without a newline so a malformed or runaway client
/// cannot allocate unbounded memory.
async fn read_line_bounded<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    out: &mut String,
    max_bytes: usize,
) -> std::io::Result<ReadLineOutcome> {
    out.clear();
    let mut raw = std::mem::take(out).into_bytes();

    loop {
        let available = match reader.fill_buf().await {
            Ok(buf) => buf,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if available.is_empty() {
            if raw.is_empty() {
                return Ok(ReadLineOutcome::Eof);
            }
            let n = raw.len();
            *out = String::from_utf8(raw).map_err(|err| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("stream did not contain valid UTF-8: {err}"),
                )
            })?;
            return Ok(ReadLineOutcome::Line(n));
        }

        let remaining = max_bytes.saturating_sub(raw.len());
        let check_len = available.len().min(remaining);

        if let Some(pos) = available[..check_len].iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            raw.extend_from_slice(&available[..take]);
            reader.consume(take);
            let n = raw.len();
            *out = String::from_utf8(raw).map_err(|err| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("stream did not contain valid UTF-8: {err}"),
                )
            })?;
            return Ok(ReadLineOutcome::Line(n));
        }

        if available.len() > remaining {
            reader.consume(check_len);
            return Ok(ReadLineOutcome::TooLong);
        }

        let len = available.len();
        raw.extend_from_slice(available);
        reader.consume(len);
    }
}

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
        match read_line_bounded(&mut reader, &mut line, MAX_LINE_BYTES).await {
            Ok(ReadLineOutcome::Eof) => break,
            Ok(ReadLineOutcome::TooLong) => {
                let resp = RpcResponse::err(
                    0,
                    RpcError::new(ErrorCode::InvalidInput, "request exceeds 16 MiB limit"),
                );
                let _ = write_response(&mut write_half, resp).await;
                break;
            }
            Ok(ReadLineOutcome::Line(_)) => {}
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
                session_id,
                method: RpcMethod::Stream(params),
                ..
            }) => {
                let eng = Arc::clone(&engine);
                let sub_res = tokio::task::spawn_blocking(move || {
                    let sid = session_id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    eng.subscribe_stream_for_request(Some(client_id), sid, params)
                })
                .await;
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
                // Drain peer bytes via `fill_buf` + `consume` so unexpected non-newline writes
                // never allocate unbounded memory while preserving prompt EOF detection.
                loop {
                    tokio::select! {
                        biased;
                        _ = shutdown.changed() => {
                            if *shutdown.borrow() {
                                break;
                            }
                        }
                        read = reader.fill_buf() => {
                            match read {
                                Ok([]) | Err(_) => break,
                                Ok(bytes) => {
                                    let len = bytes.len();
                                    reader.consume(len);
                                }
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

    #[tokio::test]
    async fn read_line_bounded_handles_normal_exact_limit_and_eof() {
        // Normal multi-line input with tiny BufReader chunks (including split multi-byte UTF-8).
        let input = "hello\n世界\nlast".as_bytes();
        let mut reader = BufReader::with_capacity(2, std::io::Cursor::new(input));
        let mut out = String::new();

        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 16).await.unwrap(),
            ReadLineOutcome::Line(6)
        );
        assert_eq!(out, "hello\n");

        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 16).await.unwrap(),
            ReadLineOutcome::Line(7)
        );
        assert_eq!(out, "世界\n");

        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 16).await.unwrap(),
            ReadLineOutcome::Line(4)
        );
        assert_eq!(out, "last");

        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 16).await.unwrap(),
            ReadLineOutcome::Eof
        );
        assert!(out.is_empty());

        // Exact limit WITH trailing newline followed by another pipelined line.
        let exact_nl = b"abcd\nxy\n";
        let mut reader = BufReader::with_capacity(3, std::io::Cursor::new(exact_nl.as_slice()));
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 5).await.unwrap(),
            ReadLineOutcome::Line(5)
        );
        assert_eq!(out, "abcd\n");
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 5).await.unwrap(),
            ReadLineOutcome::Line(3)
        );
        assert_eq!(out, "xy\n");
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 5).await.unwrap(),
            ReadLineOutcome::Eof
        );

        // Exact limit WITH trailing newline followed by an oversized pipelined line in the same
        // buffer: first read must still succeed at exact limit without triggering TooLong early.
        let exact_then_over = b"abcd\n123456\n";
        let mut reader =
            BufReader::with_capacity(16, std::io::Cursor::new(exact_then_over.as_slice()));
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 5).await.unwrap(),
            ReadLineOutcome::Line(5)
        );
        assert_eq!(out, "abcd\n");
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 5).await.unwrap(),
            ReadLineOutcome::TooLong
        );
        assert!(out.is_empty());

        // Exact limit WITHOUT trailing newline at EOF.
        let exact_eof = b"abcde";
        let mut reader = BufReader::with_capacity(2, std::io::Cursor::new(exact_eof.as_slice()));
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 5).await.unwrap(),
            ReadLineOutcome::Line(5)
        );
        assert_eq!(out, "abcde");
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 5).await.unwrap(),
            ReadLineOutcome::Eof
        );

        // Invalid UTF-8 within limit returns InvalidData (matching AsyncBufReadExt::read_line).
        let bad_utf8 = [0xff, 0xfe, b'\n'];
        let mut reader = BufReader::new(std::io::Cursor::new(bad_utf8.as_slice()));
        let err = read_line_bounded(&mut reader, &mut out, 16)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn read_line_bounded_rejects_oversized_with_and_without_newline() {
        // 1. Oversized WITH trailing newline (exact limit + '\n' = max_bytes + 1).
        let mut reader = BufReader::with_capacity(3, std::io::Cursor::new(b"abcde\n".as_slice()));
        let mut out = String::new();
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 5).await.unwrap(),
            ReadLineOutcome::TooLong
        );
        assert!(out.is_empty());

        // 2. Oversized WITH trailing newline well past limit.
        let mut long_with_nl = vec![b'a'; 64];
        long_with_nl.push(b'\n');
        let mut reader = BufReader::with_capacity(8, std::io::Cursor::new(long_with_nl));
        assert_eq!(
            read_line_bounded(&mut reader, &mut out, 16).await.unwrap(),
            ReadLineOutcome::TooLong
        );
        assert!(out.is_empty());

        // 3. Oversized WITHOUT trailing newline while writer stays open (no '\n', no EOF).
        // Must return TooLong immediately without waiting for '\n' or EOF.
        let (mut writer, reader_stream) = tokio::io::duplex(64);
        let mut reader = BufReader::with_capacity(4, reader_stream);
        writer.write_all(b"12345678").await.unwrap();
        writer.write_all(b"9").await.unwrap();
        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            read_line_bounded(&mut reader, &mut out, 8),
        )
        .await
        .expect("read_line_bounded must not wait for newline or EOF once cap is exceeded")
        .unwrap();
        assert_eq!(outcome, ReadLineOutcome::TooLong);
        assert!(out.is_empty());
        drop(writer);
    }

    #[tokio::test]
    async fn uds_rejects_oversized_request_without_newline_and_with_newline() {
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

        for _ in 0..50 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // 1. Send MAX_LINE_BYTES + 1 bytes with NO newline and keep write half open.
        // Server must immediately respond with InvalidInput and close the connection.
        let stream = UnixStream::connect(&sock).await.unwrap();
        let (read_half, mut write_half) = stream.into_split();
        let chunk = vec![b'a'; 64 * 1024];
        let mut remaining = MAX_LINE_BYTES;
        while remaining > 0 {
            let n = remaining.min(chunk.len());
            write_half.write_all(&chunk[..n]).await.unwrap();
            remaining -= n;
        }
        write_half.write_all(b"x").await.unwrap();
        write_half.flush().await.unwrap();

        let mut resp_reader = BufReader::new(read_half);
        let mut resp_line = String::new();
        let n = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            resp_reader.read_line(&mut resp_line),
        )
        .await
        .expect("server must reject oversized request without waiting for newline or EOF")
        .unwrap();
        assert!(n > 0);
        let resp: RpcResponse = serde_json::from_str(&resp_line).unwrap();
        let err = resp.into_result().unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert_eq!(err.message, "request exceeds 16 MiB limit");

        // Server must close the connection immediately after sending the error response.
        resp_line.clear();
        let eof = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            resp_reader.read_line(&mut resp_line),
        )
        .await
        .expect("server must close connection after rejecting oversized request")
        .unwrap();
        assert_eq!(eof, 0);
        drop(write_half);

        // 2. Send MAX_LINE_BYTES payload bytes + trailing '\n' (MAX_LINE_BYTES + 1 total).
        let stream = UnixStream::connect(&sock).await.unwrap();
        let (read_half, mut write_half) = stream.into_split();
        let mut remaining = MAX_LINE_BYTES;
        while remaining > 0 {
            let n = remaining.min(chunk.len());
            write_half.write_all(&chunk[..n]).await.unwrap();
            remaining -= n;
        }
        write_half.write_all(b"\n").await.unwrap();
        write_half.flush().await.unwrap();

        let mut resp_reader = BufReader::new(read_half);
        resp_line.clear();
        let n = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            resp_reader.read_line(&mut resp_line),
        )
        .await
        .expect("server must reject oversized newline-terminated request")
        .unwrap();
        assert!(n > 0);
        let resp: RpcResponse = serde_json::from_str(&resp_line).unwrap();
        let err = resp.into_result().unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert_eq!(err.message, "request exceeds 16 MiB limit");

        resp_line.clear();
        assert_eq!(resp_reader.read_line(&mut resp_line).await.unwrap(), 0);
        drop(write_half);

        // 3. Subsequent healthy client still works normally.
        let mut healthy = UnixStream::connect(&sock).await.unwrap();
        let status = send_rpc(
            &mut healthy,
            &RpcRequest {
                id: 1,
                session_id: None,
                caller: Some("healthy".into()),
                method: RpcMethod::Status,
            },
        )
        .await;
        assert!(matches!(
            status.into_result().unwrap(),
            RpcResult::Status(_)
        ));

        drop(healthy);
        let _ = tx.send(true);
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn uds_stream_drains_non_newline_peer_writes_and_detects_eof() {
        use desktop_proto::{StreamEvent, StreamParams};

        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("desktopd.sock");
        let backend = Arc::new(MockBackend::new());
        backend.state.lock().unwrap().use_push_stream = true;
        let engine = Arc::new(DesktopEngine::new(
            backend,
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));
        let hub = engine.stream_hub();

        let (tx, rx) = watch::channel(false);
        let server_sock = sock.clone();
        let server_task = tokio::spawn(async move { serve_uds(server_sock, engine, rx).await });

        for _ in 0..50 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let stream = UnixStream::connect(&sock).await.unwrap();
        let (read_half, mut write_half) = stream.into_split();
        let req = RpcRequest {
            id: 1,
            session_id: None,
            caller: Some("stream-client".into()),
            method: RpcMethod::Stream(StreamParams {
                include_events: true,
                heartbeat_ms: Some(0),
                ..StreamParams::default()
            }),
        };
        let mut req_line = serde_json::to_vec(&req).unwrap();
        req_line.push(b'\n');
        write_half.write_all(&req_line).await.unwrap();
        write_half.flush().await.unwrap();

        let mut resp_reader = BufReader::new(read_half);
        let mut line = String::new();
        resp_reader.read_line(&mut line).await.unwrap();
        let started: RpcResponse = serde_json::from_str(&line).unwrap();
        assert!(matches!(
            started.into_result().unwrap(),
            RpcResult::StreamStarted { .. }
        ));
        assert_eq!(hub.active_subscribers(), 1);

        // Write a large burst of non-newline bytes on the stream connection.
        // The server must drain them without accumulating unbounded memory or dropping the stream.
        let noise = vec![b'x'; 256 * 1024];
        write_half.write_all(&noise).await.unwrap();
        write_half.flush().await.unwrap();

        // Stream must remain healthy and continue delivering events.
        hub.emit_lease_changed(chrono::Utc::now(), None, "peer-noise-check");
        line.clear();
        let n = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            resp_reader.read_line(&mut line),
        )
        .await
        .expect("stream must keep delivering events after draining peer noise")
        .unwrap();
        assert!(n > 0);
        let ev: StreamEvent = serde_json::from_str(&line).unwrap();
        assert!(matches!(ev, StreamEvent::LeaseChanged { .. }));
        assert_eq!(hub.active_subscribers(), 1);

        // Dropping the client socket must promptly trigger EOF teardown of the stream subscriber.
        drop(write_half);
        drop(resp_reader);
        let mut torn_down = false;
        for _ in 0..100 {
            if hub.active_subscribers() == 0 {
                torn_down = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            torn_down,
            "UDS EOF must tear down active stream subscriber promptly"
        );

        let _ = tx.send(true);
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn uds_stream_scopes_by_session_id_and_client_id_and_rejects_expired_or_stopped() {
        use desktop_core::clock::MockClock;
        use desktop_proto::{SessionStartParams, StreamEvent, StreamParams};
        use sha2::{Digest as _, Sha256};

        let short_hash = |bytes: &[u8]| -> String {
            let digest = Sha256::digest(bytes);
            digest[..8].iter().map(|b| format!("{b:02x}")).collect()
        };

        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("desktopd.sock");
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().supports_isolated_outputs = true;

        let engine = Arc::new(DesktopEngine::new(
            backend,
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));

        let (tx, rx) = watch::channel(false);
        let server_sock = sock.clone();
        let server_engine = Arc::clone(&engine);
        let server_task =
            tokio::spawn(async move { serve_uds(server_sock, server_engine, rx).await });

        for _ in 0..50 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // Start isolated session A on control socket A.
        let mut ctrl_a = UnixStream::connect(&sock).await.unwrap();
        let start_a = send_rpc(
            &mut ctrl_a,
            &RpcRequest {
                id: 1,
                session_id: None,
                caller: Some("worker-a".into()),
                method: RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-uds-a".into()),
                    ..SessionStartParams::default()
                }),
            },
        )
        .await;
        let RpcResult::Session { lease: lease_a, .. } = start_a.into_result().unwrap() else {
            panic!("expected Session A");
        };

        // 1. Separate UDS connection resolves isolated session A via explicit req.session_id.
        let stream_a = UnixStream::connect(&sock).await.unwrap();
        let (ra, mut wa) = stream_a.into_split();
        let mut req_a = serde_json::to_vec(&RpcRequest {
            id: 2,
            session_id: Some(lease_a.session_id.clone()),
            caller: Some("worker-a-stream".into()),
            method: RpcMethod::Stream(StreamParams {
                max_fps: 10,
                include_events: false,
                heartbeat_ms: Some(0),
                ..StreamParams::default()
            }),
        })
        .unwrap();
        req_a.push(b'\n');
        wa.write_all(&req_a).await.unwrap();
        wa.flush().await.unwrap();

        let mut reader_a = BufReader::new(ra);
        let mut line = String::new();
        reader_a.read_line(&mut line).await.unwrap();
        let resp_a: RpcResponse = serde_json::from_str(&line).unwrap();
        assert!(matches!(
            resp_a.into_result().unwrap(),
            RpcResult::StreamStarted { .. }
        ));

        line.clear();
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            reader_a.read_line(&mut line),
        )
        .await
        .unwrap()
        .unwrap();
        let ev_a: StreamEvent = serde_json::from_str(&line).unwrap();
        match ev_a {
            StreamEvent::Frame(f) => {
                assert_eq!(f.hash, short_hash(b"mock-isolated-jpeg:AD-uds-a"));
                assert_eq!(f.bytes_len, b"mock-isolated-jpeg:AD-uds-a".len());
            }
            other => panic!("expected Frame from AD-uds-a, got {other:?}"),
        }
        drop((wa, reader_a));

        // 2. Same UDS connection resolves isolated session B via client_id even when session_id is None.
        let mut conn_b = UnixStream::connect(&sock).await.unwrap();
        let start_b = send_rpc(
            &mut conn_b,
            &RpcRequest {
                id: 3,
                session_id: None,
                caller: Some("worker-b".into()),
                method: RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-uds-b".into()),
                    ..SessionStartParams::default()
                }),
            },
        )
        .await;
        assert!(matches!(
            start_b.into_result().unwrap(),
            RpcResult::Session { .. }
        ));

        let (rb, mut wb) = conn_b.into_split();
        let mut req_b = serde_json::to_vec(&RpcRequest {
            id: 4,
            session_id: None,
            caller: Some("worker-b".into()),
            method: RpcMethod::Stream(StreamParams {
                max_fps: 10,
                include_events: false,
                heartbeat_ms: Some(0),
                ..StreamParams::default()
            }),
        })
        .unwrap();
        req_b.push(b'\n');
        wb.write_all(&req_b).await.unwrap();
        wb.flush().await.unwrap();

        let mut reader_b = BufReader::new(rb);
        line.clear();
        reader_b.read_line(&mut line).await.unwrap();
        let resp_b: RpcResponse = serde_json::from_str(&line).unwrap();
        assert!(matches!(
            resp_b.into_result().unwrap(),
            RpcResult::StreamStarted { .. }
        ));

        line.clear();
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            reader_b.read_line(&mut line),
        )
        .await
        .unwrap()
        .unwrap();
        let ev_b: StreamEvent = serde_json::from_str(&line).unwrap();
        match ev_b {
            StreamEvent::Frame(f) => {
                assert_eq!(f.hash, short_hash(b"mock-isolated-jpeg:AD-uds-b"));
                assert_eq!(f.bytes_len, b"mock-isolated-jpeg:AD-uds-b".len());
            }
            other => panic!("expected Frame from AD-uds-b, got {other:?}"),
        }
        drop((wb, reader_b));

        // 3. Expired isolated session A is rejected on UDS Stream with NotFound.
        clock.advance(chrono::Duration::minutes(11));
        let mut stale_conn = UnixStream::connect(&sock).await.unwrap();
        let stale_resp = send_rpc(
            &mut stale_conn,
            &RpcRequest {
                id: 5,
                session_id: Some(lease_a.session_id.clone()),
                caller: Some("worker-a-stale".into()),
                method: RpcMethod::Stream(StreamParams::default()),
            },
        )
        .await;
        assert_eq!(
            stale_resp.into_result().unwrap_err().code,
            ErrorCode::NotFound
        );

        // 4. Stopped isolated session C is rejected on UDS Stream with StoppedByUser.
        let mut ctrl_c = UnixStream::connect(&sock).await.unwrap();
        let start_c = send_rpc(
            &mut ctrl_c,
            &RpcRequest {
                id: 6,
                session_id: None,
                caller: Some("worker-c".into()),
                method: RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-uds-c".into()),
                    ..SessionStartParams::default()
                }),
            },
        )
        .await;
        let RpcResult::Session { lease: lease_c, .. } = start_c.into_result().unwrap() else {
            panic!("expected Session C");
        };
        assert!(engine.trigger_stop(Some("owner")));

        let stopped_resp = send_rpc(
            &mut stale_conn,
            &RpcRequest {
                id: 7,
                session_id: Some(lease_c.session_id),
                caller: Some("worker-c-stopped".into()),
                method: RpcMethod::Stream(StreamParams::default()),
            },
        )
        .await;
        assert_eq!(
            stopped_resp.into_result().unwrap_err().code,
            ErrorCode::StoppedByUser
        );

        drop((ctrl_a, ctrl_c, stale_conn));
        let _ = tx.send(true);
        let _ = server_task.await;
    }
}
