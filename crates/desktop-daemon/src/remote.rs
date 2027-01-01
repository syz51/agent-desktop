use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use axum::body::Body;
use axum::extract::{ConnectInfo, DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use desktop_core::DesktopEngine;
use desktop_proto::{
    ErrorCode, ListenConfig, RpcError, RpcMethod, RpcRequest, RpcResponse, ScreenshotParams,
    StreamParams, resolve_token, validate_bind_ip,
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq as _;
use tokio::net::TcpListener;
use tokio::sync::watch;

use crate::tailscale::{TailscaleWhoisCache, detect_tailscale_ipv4};

const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;
/// High bit set on remote HTTP client IDs so they never collide with local UDS client IDs.
const REMOTE_CLIENT_MASK: u64 = 1u64 << 63;

pub const CLIENT_ID_HEADER: &str = "x-desktop-client-id";
pub const SESSION_ID_HEADER: &str = "x-desktop-session-id";
pub const META_HEADER: &str = "x-desktop-meta";

#[derive(Debug, Deserialize)]
struct BinaryScreenshotRequest {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    caller: Option<String>,
    params: ScreenshotParams,
}

struct RemoteState {
    engine: Arc<DesktopEngine>,
    token_hash: [u8; 32],
    require_tailscale: bool,
    whois: TailscaleWhoisCache,
}

/// Resolve `[listen]` config, bind a Tailscale/loopback TCP socket, and return `(listener, addr, router)`.
pub async fn bind_http(
    listen: &ListenConfig,
    engine: Arc<DesktopEngine>,
) -> Result<(TcpListener, SocketAddr, Router)> {
    let home = dirs::home_dir();
    let token = resolve_token(
        listen.token.as_deref(),
        listen.token_file.as_deref(),
        home.as_deref(),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    let bind_ip: IpAddr = if listen.bind.eq_ignore_ascii_case("tailscale") {
        tokio::task::spawn_blocking(detect_tailscale_ipv4)
            .await
            .context("join Tailscale IPv4 detection task")??
    } else {
        listen
            .bind
            .parse()
            .with_context(|| format!("invalid listen.bind IP {:?}", listen.bind))?
    };

    validate_bind_ip(bind_ip, listen.allow_non_tailscale).map_err(|e| anyhow::anyhow!("{e}"))?;

    let addr = SocketAddr::new(bind_ip, listen.port);
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind desktopd HTTP listener on {addr}"))?;
    let local_addr = listener.local_addr()?;

    let token_hash: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    let state = Arc::new(RemoteState {
        engine,
        token_hash,
        require_tailscale: listen.require_tailscale,
        whois: TailscaleWhoisCache::new(),
    });
    if listen.require_tailscale {
        let prewarm = Arc::clone(&state);
        tokio::task::spawn_blocking(move || prewarm.whois.prewarm_self_user_id());
    }

    let router = Router::new()
        .route("/v1/health", get(handle_health))
        .route("/v1/rpc", post(handle_rpc))
        .route("/v1/screenshot", post(handle_screenshot_binary))
        .route("/v1/stream", post(handle_stream))
        .route("/v1/disconnect", post(handle_disconnect))
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
        .with_state(state);

    Ok((listener, local_addr, router))
}

pub const DEFAULT_HTTP_RETRY_INITIAL: Duration = Duration::from_secs(1);
pub const DEFAULT_HTTP_RETRY_MAX: Duration = Duration::from_secs(30);
/// Minimum duration a listener must serve cleanly before an unexpected exit resets retry backoff.
pub const DEFAULT_HTTP_HEALTHY_RESET: Duration = Duration::from_secs(5);

/// Serve a bound HTTP listener until `shutdown` signals `true` (or its sender drops).
pub async fn serve_http_listener(
    listener: TcpListener,
    router: Router,
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let local_addr = listener.local_addr()?;
    tracing::info!(%local_addr, "desktopd listening for Tailscale fleet RPC");
    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        let _ = shutdown.wait_for(|v| *v).await;
    })
    .await
    .context("serve desktopd HTTP listener")
}

fn validate_static_listen_config(listen: &ListenConfig) -> Result<()> {
    if !listen.bind.eq_ignore_ascii_case("tailscale") {
        let bind_ip: IpAddr = listen
            .bind
            .parse()
            .with_context(|| format!("invalid listen.bind IP {:?}", listen.bind))?;
        validate_bind_ip(bind_ip, listen.allow_non_tailscale)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(())
}

fn is_shutdown(shutdown: &watch::Receiver<bool>) -> bool {
    *shutdown.borrow() || shutdown.has_changed().is_err()
}

async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    let _ = shutdown.wait_for(|v| *v).await;
}

/// Supervise the optional remote Tailscale/loopback HTTP listener, retrying transient startup
/// bind failures (e.g., Tailscale not yet up or port briefly busy during restart) and unexpected
/// listener exits with bounded exponential backoff until `shutdown` becomes `true`.
pub async fn supervise_http_listener(
    listen: ListenConfig,
    engine: Arc<DesktopEngine>,
    shutdown: watch::Receiver<bool>,
) {
    if let Err(err) = validate_static_listen_config(&listen) {
        tracing::warn!(
            err = %format!("{err:#}"),
            "permanent invalid [listen] config; continuing local UDS only without retrying"
        );
        return;
    }
    supervise_http_with(
        DEFAULT_HTTP_RETRY_INITIAL,
        DEFAULT_HTTP_RETRY_MAX,
        DEFAULT_HTTP_HEALTHY_RESET,
        shutdown,
        || {
            let listen = listen.clone();
            let engine = Arc::clone(&engine);
            async move { bind_http(&listen, engine).await }
        },
        |(listener, addr, router), rx| async move {
            tracing::info!(%addr, "bound Tailscale remote listener");
            serve_http_listener(listener, router, rx).await
        },
    )
    .await;
}

async fn supervise_http_with<T, BindFn, BindFut, ServeFn, ServeFut>(
    initial_backoff: Duration,
    max_backoff: Duration,
    healthy_reset: Duration,
    mut shutdown: watch::Receiver<bool>,
    mut bind_fn: BindFn,
    mut serve_fn: ServeFn,
) where
    BindFn: FnMut() -> BindFut,
    BindFut: Future<Output = Result<T>>,
    ServeFn: FnMut(T, watch::Receiver<bool>) -> ServeFut,
    ServeFut: Future<Output = Result<()>>,
{
    let initial = initial_backoff.max(Duration::from_millis(1));
    let cap = max_backoff.max(initial);
    let mut backoff = initial;
    let mut attempt: u32 = 0;

    loop {
        if is_shutdown(&shutdown) {
            return;
        }
        attempt = attempt.saturating_add(1);
        let bind_res = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown) => return,
            res = bind_fn() => res,
        };
        if is_shutdown(&shutdown) {
            return;
        }
        match bind_res {
            Ok(bound) => {
                let served_since = Instant::now();
                let serve_res = serve_fn(bound, shutdown.clone()).await;
                if is_shutdown(&shutdown) {
                    return;
                }
                if served_since.elapsed() >= healthy_reset {
                    backoff = initial;
                    attempt = 0;
                }
                match serve_res {
                    Ok(()) => {
                        tracing::warn!(
                            retry_in_ms = backoff.as_millis() as u64,
                            "remote HTTP listener exited before shutdown; retrying bind"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            err = %format!("{err:#}"),
                            retry_in_ms = backoff.as_millis() as u64,
                            "remote HTTP listener exited with error before shutdown; retrying bind"
                        );
                    }
                }
            }
            Err(err) => {
                tracing::warn!(
                    attempt,
                    retry_in_ms = backoff.as_millis() as u64,
                    err = %format!("{err:#}"),
                    "could not start remote Tailscale listener; continuing local UDS and retrying"
                );
            }
        }

        tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown) => return,
            _ = tokio::time::sleep(backoff) => {}
        }
        backoff = backoff.saturating_mul(2).min(cap);
    }
}

async fn verify_auth(
    state: &Arc<RemoteState>,
    peer: SocketAddr,
    headers: &HeaderMap,
) -> Result<(), (StatusCode, Json<Value>)> {
    let auth = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));

    let Some(provided) = auth else {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing Authorization: Bearer token" })),
        ));
    };

    let provided_hash: [u8; 32] = Sha256::digest(provided.as_bytes()).into();
    if provided_hash.ct_eq(&state.token_hash).unwrap_u8() != 1 {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "invalid bearer token" })),
        ));
    }

    if state.require_tailscale && !state.whois.is_verified_cached(peer.ip()) {
        let whois_state = Arc::clone(state);
        let peer_ip = peer.ip();
        let res = tokio::task::spawn_blocking(move || whois_state.whois.verify_peer(peer_ip))
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("whois worker failed: {e}") })),
                )
            })?;
        if let Err(reason) = res {
            return Err((StatusCode::FORBIDDEN, Json(json!({ "error": reason }))));
        }
    }
    Ok(())
}

fn parse_client_id(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(CLIENT_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|id| id | REMOTE_CLIENT_MASK)
}

fn parse_session_id(headers: &HeaderMap) -> Option<String> {
    headers
        .get(SESSION_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

async fn handle_health(
    State(state): State<Arc<RemoteState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    Ok(Json(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
    })))
}

async fn handle_rpc(
    State(state): State<Arc<RemoteState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<RpcRequest>,
) -> Result<Json<RpcResponse>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    if matches!(
        req.method,
        RpcMethod::SetExcludedWindows(_)
            | RpcMethod::RequestSecretPrompt(_)
            | RpcMethod::CancelSecretPrompt(_)
    ) {
        let (msg, next) = match req.method {
            RpcMethod::SetExcludedWindows(_) => (
                "set_excluded_windows is only supported over the local Unix domain socket",
                "Register local companion HUD window IDs over the local desktopd Unix socket.",
            ),
            _ => (
                "request_secret_prompt and cancel_secret_prompt are only supported over the local 0600 Unix domain socket",
                "Connect to the local desktopd Unix socket; secret prompts never traverse remote HTTP.",
            ),
        };
        return Ok(Json(RpcResponse::err(
            req.id,
            RpcError::with_next(ErrorCode::InvalidInput, msg, next),
        )));
    }
    let client_id = parse_client_id(&headers);
    let id = req.id;
    let engine = Arc::clone(&state.engine);
    let res = tokio::task::spawn_blocking(move || {
        engine.handle(
            client_id,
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
    Ok(Json(response))
}

async fn handle_screenshot_binary(
    State(state): State<Arc<RemoteState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<BinaryScreenshotRequest>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let client_id = parse_client_id(&headers);
    let engine = Arc::clone(&state.engine);
    let res = tokio::task::spawn_blocking(move || {
        engine.capture_screenshot_binary(
            client_id,
            req.session_id.as_deref(),
            req.caller.as_deref(),
            &req.params,
        )
    })
    .await;

    let (meta, bytes_opt) = match res {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) => {
            return Err((
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::to_value(err).unwrap_or_else(|_| json!({"error": "rpc error"}))),
            ));
        }
        Err(join_err) => {
            let err = RpcError::new(ErrorCode::Internal, format!("worker panic: {join_err}"));
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::to_value(err).unwrap_or_else(|_| json!({"error": "panic"}))),
            ));
        }
    };

    let meta_json = serde_json::to_string(&meta).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("encode screenshot meta: {e}") })),
        )
    })?;
    let meta_ascii = escape_non_ascii_json(&meta_json);
    let meta_val = HeaderValue::from_str(&meta_ascii).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("invalid screenshot meta header: {e}") })),
        )
    })?;
    let content_type = HeaderValue::from_str(&meta.mime_type)
        .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));

    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(HeaderName::from_static(META_HEADER), meta_val);
    let body = match bytes_opt {
        Some(bytes) => Body::from(bytes),
        None => {
            resp = resp.header("x-desktop-unchanged", "1");
            Body::empty()
        }
    };
    resp.body(body).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("build binary screenshot response: {e}") })),
        )
    })
}

async fn handle_stream(
    State(state): State<Arc<RemoteState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(params): Json<StreamParams>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let client_id = parse_client_id(&headers);
    let session_id = parse_session_id(&headers);
    let engine = Arc::clone(&state.engine);
    let sub = tokio::task::spawn_blocking(move || {
        engine.subscribe_stream_for_request(client_id, session_id.as_deref(), params)
    })
    .await
    .map_err(|join_err| {
        let err = RpcError::new(ErrorCode::Internal, format!("worker panic: {join_err}"));
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::to_value(err).unwrap_or_else(|_| json!({"error": "panic"}))),
        )
    })?
    .map_err(|err| {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::to_value(err).unwrap_or_else(|_| json!({"error": "rpc error"}))),
        )
    })?;

    // Periodically emit an empty NDJSON keepalive line (`\n`, ignored by NDJSON clients) when
    // completely idle so Hyper detects dropped HTTP/1.1 connections promptly even if the caller
    // disabled JSON heartbeats (`heartbeat_ms = 0`).
    const HTTP_IDLE_PROBE_INTERVAL: Duration = Duration::from_secs(1);
    let ndjson_stream = stream::unfold(sub, |mut sub| async move {
        match tokio::time::timeout(HTTP_IDLE_PROBE_INTERVAL, sub.recv()).await {
            Ok(Some(event)) => {
                let mut line = serde_json::to_vec(&event).unwrap_or_else(|_| b"{}".to_vec());
                line.push(b'\n');
                Some((Ok::<Vec<u8>, std::io::Error>(line), sub))
            }
            Ok(None) => None,
            Err(_) => Some((Ok::<Vec<u8>, std::io::Error>(b"\n".to_vec()), sub)),
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(HeaderName::from_static("x-accel-buffering"), "no")
        .body(Body::from_stream(ndjson_stream))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("build stream response: {e}") })),
            )
        })
}

async fn handle_disconnect(
    State(state): State<Arc<RemoteState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    if let Some(client_id) = parse_client_id(&headers) {
        let engine = Arc::clone(&state.engine);
        let _ = tokio::task::spawn_blocking(move || engine.on_client_disconnect(client_id)).await;
    }
    Ok(Json(json!({ "ok": true })))
}

/// Escape non-ASCII characters as JSON `\uXXXX` sequences so the JSON string is always a valid
/// ASCII HTTP `HeaderValue` regardless of Unicode window titles or app names.
fn escape_non_ascii_json(input: &str) -> String {
    if input.is_ascii() {
        return input.to_string();
    }
    use std::fmt::Write as _;
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf) {
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use desktop_core::mock::MockBackend;
    use desktop_core::{AuditLog, PolicyStore, SystemClock};
    use tempfile::TempDir;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    use super::*;

    #[tokio::test]
    async fn supervise_http_recovers_from_transient_port_conflict_and_serves_health() {
        let tmp = TempDir::new().unwrap();
        // Occupy a loopback port so initial bind_http fails with AddrInUse.
        let blocker = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = blocker.local_addr().unwrap().port();

        let listen = ListenConfig {
            bind: "127.0.0.1".into(),
            port,
            token: Some("retry-test-token".into()),
            token_file: None,
            // Avoid spawning a real host `tailscale status --json` prewarm subprocess in tests.
            require_tailscale: false,
            allow_non_tailscale: false,
        };
        let engine = Arc::new(DesktopEngine::new(
            Arc::new(MockBackend::new()),
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(&tmp.path().join("state")),
        ));

        let (tx, rx) = watch::channel(false);
        let failed_attempts = Arc::new(AtomicUsize::new(0));
        let last_err_chain = Arc::new(std::sync::Mutex::new(String::new()));
        let bound_notify = Arc::new(tokio::sync::Notify::new());

        let fa = Arc::clone(&failed_attempts);
        let lec = Arc::clone(&last_err_chain);
        let bn = Arc::clone(&bound_notify);
        let sup_listen = listen.clone();
        let sup_engine = Arc::clone(&engine);
        let task = tokio::spawn(async move {
            supervise_http_with(
                Duration::from_millis(15),
                Duration::from_millis(60),
                Duration::from_millis(100),
                rx,
                || {
                    let listen = sup_listen.clone();
                    let engine = Arc::clone(&sup_engine);
                    let fa = Arc::clone(&fa);
                    let lec = Arc::clone(&lec);
                    async move {
                        let res = bind_http(&listen, engine).await;
                        if let Err(ref err) = res {
                            fa.fetch_add(1, Ordering::SeqCst);
                            *lec.lock().unwrap() = format!("{err:#}");
                        }
                        res
                    }
                },
                |(listener, _addr, router), rx| {
                    let bn = Arc::clone(&bn);
                    async move {
                        bn.notify_one();
                        serve_http_listener(listener, router, rx).await
                    }
                },
            )
            .await;
        });

        // Wait until at least one bind attempt has failed while blocker holds the port.
        tokio::time::timeout(Duration::from_secs(2), async {
            while failed_attempts.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("expected transient bind failure while port is occupied");

        let chain = last_err_chain.lock().unwrap().clone();
        assert!(
            chain.contains("bind desktopd HTTP listener") && chain.contains(':'),
            "expected full anyhow cause chain with OS error, got: {chain}"
        );

        // Release the port and confirm supervisor binds and serves GET /v1/health cleanly.
        drop(blocker);
        tokio::time::timeout(Duration::from_secs(2), bound_notify.notified())
            .await
            .expect("supervisor should recover and bind once port is free");

        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("recovered HTTP listener should accept TCP connections");
        stream
            .write_all(
                b"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer retry-test-token\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        let resp_text = String::from_utf8_lossy(&resp);
        assert!(
            resp_text.starts_with("HTTP/1.1 200 OK"),
            "expected HTTP 200 OK from recovered /v1/health, got: {resp_text}"
        );

        let _ = tx.send(true);
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("supervisor should shut down cleanly")
            .unwrap();
    }

    #[tokio::test]
    async fn supervise_http_exits_promptly_on_shutdown_while_backing_off_or_binding() {
        // Case 1: shutdown interrupts a 30s backoff sleep immediately.
        let (tx, rx) = watch::channel(false);
        let attempts = Arc::new(AtomicUsize::new(0));
        let att = Arc::clone(&attempts);

        let task = tokio::spawn(async move {
            supervise_http_with(
                Duration::from_secs(30),
                Duration::from_secs(30),
                Duration::from_secs(5),
                rx,
                move || {
                    let att = Arc::clone(&att);
                    async move {
                        att.fetch_add(1, Ordering::SeqCst);
                        Err::<(), _>(anyhow::anyhow!("tailscale interface not ready"))
                    }
                },
                |(), _rx| async { Ok(()) },
            )
            .await;
        });

        tokio::time::timeout(Duration::from_secs(1), async {
            while attempts.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("first bind attempt should run immediately");

        let _ = tx.send(true);
        tokio::time::timeout(Duration::from_millis(500), task)
            .await
            .expect("shutdown must interrupt 30s retry backoff immediately")
            .unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 1);

        // Case 2: shutdown cancels an in-flight slow bind_fn immediately.
        let (tx2, rx2) = watch::channel(false);
        let started = Arc::new(tokio::sync::Notify::new());
        let st = Arc::clone(&started);
        let task2 = tokio::spawn(async move {
            supervise_http_with(
                Duration::from_secs(1),
                Duration::from_secs(30),
                Duration::from_secs(5),
                rx2,
                move || {
                    let st = Arc::clone(&st);
                    async move {
                        st.notify_one();
                        tokio::time::sleep(Duration::from_secs(30)).await;
                        Ok::<(), anyhow::Error>(())
                    }
                },
                |(), _rx| async { Ok(()) },
            )
            .await;
        });

        tokio::time::timeout(Duration::from_secs(1), started.notified())
            .await
            .expect("slow bind should start");
        drop(tx2); // Dropping sender must also trigger immediate clean shutdown.
        tokio::time::timeout(Duration::from_millis(500), task2)
            .await
            .expect("dropping shutdown sender must cancel in-flight bind immediately")
            .unwrap();
    }

    #[tokio::test]
    async fn supervise_http_rebinds_and_backs_off_exponentially_on_repeated_serve_exits() {
        let (tx, rx) = watch::channel(false);
        let timestamps = Arc::new(std::sync::Mutex::new(Vec::<Instant>::new()));
        let done_notify = Arc::new(tokio::sync::Notify::new());

        let ts = Arc::clone(&timestamps);
        let dn = Arc::clone(&done_notify);
        let task = tokio::spawn(async move {
            supervise_http_with(
                Duration::from_millis(20),
                Duration::from_millis(60),
                Duration::from_secs(5),
                rx,
                move || {
                    let ts = Arc::clone(&ts);
                    async move {
                        let mut guard = ts.lock().unwrap();
                        guard.push(Instant::now());
                        Ok(guard.len())
                    }
                },
                move |n, mut rx| {
                    let dn = Arc::clone(&dn);
                    async move {
                        if n < 4 {
                            anyhow::bail!("simulated immediate serve exit #{n}");
                        }
                        dn.notify_one();
                        let _ = rx.wait_for(|v| *v).await;
                        Ok(())
                    }
                },
            )
            .await;
        });

        tokio::time::timeout(Duration::from_secs(2), done_notify.notified())
            .await
            .expect("supervisor should reach 4th bind after repeated immediate serve exits");

        let times = timestamps.lock().unwrap().clone();
        assert_eq!(times.len(), 4);
        let d1 = times[1].duration_since(times[0]);
        let d2 = times[2].duration_since(times[1]);
        let d3 = times[3].duration_since(times[2]);
        // Backoff progression: 20ms -> 40ms -> 60ms (capped). Allow small timer jitter.
        assert!(d1 >= Duration::from_millis(15), "d1 too short: {d1:?}");
        assert!(d2 >= Duration::from_millis(32), "d2 did not double: {d2:?}");
        assert!(
            d3 >= Duration::from_millis(50),
            "d3 did not reach cap: {d3:?}"
        );

        let _ = tx.send(true);
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .expect("supervisor should exit cleanly on shutdown")
            .unwrap();
    }

    #[tokio::test]
    async fn supervise_http_listener_fails_fast_on_permanent_invalid_bind_config() {
        let tmp = TempDir::new().unwrap();
        let engine = Arc::new(DesktopEngine::new(
            Arc::new(MockBackend::new()),
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(&tmp.path().join("state")),
        ));
        let (_tx, rx) = watch::channel(false);
        let bad_listen = ListenConfig {
            bind: "0.0.0.0".into(),
            port: 9487,
            token: Some("tok".into()),
            token_file: None,
            require_tailscale: true,
            allow_non_tailscale: false,
        };
        tokio::time::timeout(
            Duration::from_millis(500),
            supervise_http_listener(bad_listen, engine, rx),
        )
        .await
        .expect("permanent invalid bind IP must fail fast instead of retrying forever");
    }

    #[tokio::test]
    async fn remote_http_rpc_rejects_set_excluded_windows() {
        use desktop_proto::ExcludeWindowsParams;

        let tmp = TempDir::new().unwrap();
        let backend = Arc::new(MockBackend::new());
        let engine = Arc::new(DesktopEngine::new(
            backend.clone(),
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(&tmp.path().join("state")),
        ));
        let token = "test-remote-token";
        let state = Arc::new(RemoteState {
            engine,
            token_hash: Sha256::digest(token.as_bytes()).into(),
            require_tailscale: false,
            whois: TailscaleWhoisCache::new(),
        });

        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );
        headers.insert(
            HeaderName::from_static(CLIENT_ID_HEADER),
            HeaderValue::from_static("42"),
        );

        let resp = handle_rpc(
            State(state),
            ConnectInfo("127.0.0.1:50000".parse().unwrap()),
            headers,
            Json(RpcRequest {
                id: 7,
                session_id: None,
                caller: Some("remote-client".into()),
                method: RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
                    window_ids: vec![999],
                }),
            }),
        )
        .await
        .unwrap()
        .0;

        let err = resp.into_result().unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .external_excluded_windows
                .is_empty()
        );
    }

    #[tokio::test]
    async fn handle_rpc_rejects_secret_prompt_rpcs_over_remote_http() {
        use desktop_core::mock::MockBackend;
        use desktop_core::{AuditLog, PolicyStore, SystemClock};
        use desktop_proto::{CancelSecretPromptParams, RequestSecretPromptParams};
        use tempfile::TempDir;

        let tmp = TempDir::new().unwrap();
        let backend = Arc::new(MockBackend::new());
        let engine = Arc::new(DesktopEngine::new(
            backend.clone(),
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));

        let token = "test-secret-rpc-token";
        let state = Arc::new(RemoteState {
            engine,
            token_hash: Sha256::digest(token.as_bytes()).into(),
            require_tailscale: false,
            whois: TailscaleWhoisCache::new(),
        });

        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );

        let req_resp = handle_rpc(
            State(Arc::clone(&state)),
            ConnectInfo("127.0.0.1:50001".parse().unwrap()),
            headers.clone(),
            Json(RpcRequest {
                id: 8,
                session_id: None,
                caller: Some("remote-client".into()),
                method: RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "remote-sec-1".into(),
                    label: "Secret".into(),
                    reason: "Must fail over HTTP".into(),
                    fields: vec![],
                    url: None,
                    agent_id: "antigravity:remote".into(),
                    expires_at: chrono::Utc::now() + chrono::Duration::seconds(60),
                }),
            }),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(
            req_resp.into_result().unwrap_err().code,
            ErrorCode::InvalidInput
        );
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .secret_prompt_requests
                .is_empty()
        );

        let cancel_resp = handle_rpc(
            State(state),
            ConnectInfo("127.0.0.1:50001".parse().unwrap()),
            headers,
            Json(RpcRequest {
                id: 9,
                session_id: None,
                caller: Some("remote-client".into()),
                method: RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
                    request_id: "remote-sec-1".into(),
                }),
            }),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(
            cancel_resp.into_result().unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[tokio::test]
    async fn http_stream_scopes_by_headers_preserves_body_compat_and_rejects_expired_or_stopped() {
        use desktop_core::clock::MockClock;
        use desktop_proto::{RpcResult, SessionStartParams, StreamEvent};
        use futures_util::StreamExt as _;

        let short_hash = |bytes: &[u8]| -> String {
            let digest = Sha256::digest(bytes);
            digest[..8].iter().map(|b| format!("{b:02x}")).collect()
        };

        let tmp = TempDir::new().unwrap();
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().supports_isolated_outputs = true;

        let engine = Arc::new(DesktopEngine::new(
            backend,
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));

        let token = "test-http-stream-token";
        let state = Arc::new(RemoteState {
            engine: Arc::clone(&engine),
            token_hash: Sha256::digest(token.as_bytes()).into(),
            require_tailscale: false,
            whois: TailscaleWhoisCache::new(),
        });
        let peer: SocketAddr = "127.0.0.1:50010".parse().unwrap();

        let make_headers = |cid: Option<&str>, sid: Option<&str>| {
            let mut h = HeaderMap::new();
            h.insert(
                header::AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
            );
            if let Some(c) = cid {
                h.insert(
                    HeaderName::from_static(CLIENT_ID_HEADER),
                    HeaderValue::from_str(c).unwrap(),
                );
            }
            if let Some(s) = sid {
                h.insert(
                    HeaderName::from_static(SESSION_ID_HEADER),
                    HeaderValue::from_str(s).unwrap(),
                );
            }
            h
        };

        let read_first_frame_hash = |resp: Response| async move {
            let mut data_stream = resp.into_body().into_data_stream();
            let mut buf = Vec::new();
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    let chunk = data_stream.next().await.expect("stream chunk").unwrap();
                    buf.extend_from_slice(&chunk);
                    while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                        let line: Vec<u8> = buf.drain(..=pos).collect();
                        let trimmed = String::from_utf8_lossy(&line);
                        let trimmed = trimmed.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let ev: StreamEvent = serde_json::from_str(trimmed).unwrap();
                        if let StreamEvent::Frame(f) = ev {
                            return (f.hash, f.bytes_len);
                        }
                    }
                }
            })
            .await
            .unwrap()
        };

        // Start isolated session A via handle_rpc with x-desktop-client-id: 101.
        let start_a = handle_rpc(
            State(Arc::clone(&state)),
            ConnectInfo(peer),
            make_headers(Some("101"), None),
            Json(RpcRequest {
                id: 1,
                session_id: None,
                caller: Some("http-worker-a".into()),
                method: RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-http-a".into()),
                    ..SessionStartParams::default()
                }),
            }),
        )
        .await
        .unwrap()
        .0;
        let RpcResult::Session { lease: lease_a, .. } = start_a.into_result().unwrap() else {
            panic!("expected isolated Session A");
        };

        let stream_params = StreamParams {
            max_fps: 10,
            include_events: false,
            heartbeat_ms: Some(0),
            ..StreamParams::default()
        };

        // 1. x-desktop-session-id header routes /v1/stream to AD-http-a (even without client_id).
        let resp_sid = handle_stream(
            State(Arc::clone(&state)),
            ConnectInfo(peer),
            make_headers(None, Some(&lease_a.session_id)),
            Json(stream_params.clone()),
        )
        .await
        .unwrap();
        assert_eq!(resp_sid.status(), StatusCode::OK);
        assert_eq!(
            read_first_frame_hash(resp_sid).await,
            (
                short_hash(b"mock-isolated-jpeg:AD-http-a"),
                b"mock-isolated-jpeg:AD-http-a".len()
            )
        );

        // 2. x-desktop-client-id alone also resolves AD-http-a when session header is omitted.
        let resp_cid = handle_stream(
            State(Arc::clone(&state)),
            ConnectInfo(peer),
            make_headers(Some("101"), None),
            Json(stream_params.clone()),
        )
        .await
        .unwrap();
        assert_eq!(resp_cid.status(), StatusCode::OK);
        assert_eq!(
            read_first_frame_hash(resp_cid).await,
            (
                short_hash(b"mock-isolated-jpeg:AD-http-a"),
                b"mock-isolated-jpeg:AD-http-a".len()
            )
        );

        // 3. Backward-compatible caller with neither header streams physical display with unchanged body.
        let resp_phys = handle_stream(
            State(Arc::clone(&state)),
            ConnectInfo(peer),
            make_headers(None, None),
            Json(stream_params.clone()),
        )
        .await
        .unwrap();
        assert_eq!(resp_phys.status(), StatusCode::OK);
        assert_eq!(
            read_first_frame_hash(resp_phys).await,
            (short_hash(b"mock-jpeg-v1"), b"mock-jpeg-v1".len())
        );

        // 4. Expired isolated session returns 422 NotFound RpcError.
        clock.advance(chrono::Duration::minutes(11));
        let (status, Json(err_val)) = handle_stream(
            State(Arc::clone(&state)),
            ConnectInfo(peer),
            make_headers(Some("101"), Some(&lease_a.session_id)),
            Json(stream_params.clone()),
        )
        .await
        .unwrap_err();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let expired_err: RpcError = serde_json::from_value(err_val).unwrap();
        assert_eq!(expired_err.code, ErrorCode::NotFound);

        // 5. Stopped isolated session returns 422 StoppedByUser RpcError.
        let start_b = handle_rpc(
            State(Arc::clone(&state)),
            ConnectInfo(peer),
            make_headers(Some("102"), None),
            Json(RpcRequest {
                id: 2,
                session_id: None,
                caller: Some("http-worker-b".into()),
                method: RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-http-b".into()),
                    ..SessionStartParams::default()
                }),
            }),
        )
        .await
        .unwrap()
        .0;
        let RpcResult::Session { lease: lease_b, .. } = start_b.into_result().unwrap() else {
            panic!("expected isolated Session B");
        };
        assert!(engine.trigger_stop(Some("owner")));

        let (status, Json(err_val)) = handle_stream(
            State(state),
            ConnectInfo(peer),
            make_headers(Some("102"), Some(&lease_b.session_id)),
            Json(stream_params),
        )
        .await
        .unwrap_err();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let stopped_err: RpcError = serde_json::from_value(err_val).unwrap();
        assert_eq!(stopped_err.code, ErrorCode::StoppedByUser);
    }
}
