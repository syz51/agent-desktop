use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use chrono::{DateTime, Utc};
use desktop_proto::rpc::{MAX_SLEEP_MS, MAX_WAIT_TIMEOUT_MS};
use desktop_proto::{
    ActionStep, DEFAULT_CONNECT_TIMEOUT_MS, DEFAULT_HTTPS_CONNECT_TIMEOUT_MS,
    DEFAULT_QUERY_TARGET_TIMEOUT_MS, ErrorCode, FleetConfig, HostEntryStatus,
    MAX_SECRET_PROMPT_TTL_SECS, PeerHostConfig, RpcError, RpcMethod, RpcRequest, RpcResponse,
    RpcResult, ScreenshotParams, ScreenshotResult, StreamEvent, StreamParams, Target,
    resolve_token,
};
use futures_util::future::join_all;
use rand::RngExt as _;
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::UnixStream;
use tokio::sync::Mutex;

const CLIENT_ID_HEADER: &str = "x-desktop-client-id";
const SESSION_ID_HEADER: &str = "x-desktop-session-id";
const META_HEADER: &str = "x-desktop-meta";
const MAX_STREAM_LINE_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_RPC_TIMEOUT_MS: u64 = 30_000;
const MAX_RPC_TIMEOUT_MS: u64 = 300_000;
const SECRET_PROMPT_TIMEOUT_GRACE_MS: u64 = 15_000;
const LIST_HOSTS_HTTP_READ_MARGIN_MS: u64 = 500;
const LIST_HOSTS_HTTP_MAX_TIMEOUT_MS: u64 = 2_000;
const LIST_HOSTS_HTTPS_READ_MARGIN_MS: u64 = 1_500;
const LIST_HOSTS_HTTPS_MAX_TIMEOUT_MS: u64 = 7_500;
const REMOTE_TIMEOUT_NEXT_HINT: &str = "The remote desktopd may still be finishing this operation. Check `status` or inspect screen state (`snapshot`/`screenshot`) before retrying to avoid duplicate actions.";
const REMOTE_STREAM_TIMEOUT_NEXT_HINT: &str = "Verify the peer machine is awake, Tailscale is connected, and desktopd is responsive (`desktop hosts` or `status`), then retry subscribing to the stream.";
const LOCAL_POST_SEND_MUTATING_NEXT_HINT: &str = "desktopd may have already executed this request. Check `status` or inspect screen state (`snapshot`/`screenshot`) before retrying to avoid duplicate actions.";
const LOCAL_TIMEOUT_MUTATING_NEXT_HINT: &str = "The local desktopd may still be finishing or have already executed this request. The wedged UDS connection was dropped; check `status` or inspect screen state (`snapshot`/`screenshot`) before retrying to avoid duplicate actions.";
const LOCAL_TIMEOUT_READONLY_NEXT_HINT: &str = "The wedged local UDS connection was dropped. You may retry this read-only request, or check/restart desktopd (`launchctl kickstart -k gui/$(id -u)/com.syz.agent-desktop`) if it remains unresponsive.";
const LOCAL_TIMEOUT_PRE_SEND_NEXT_HINT: &str = "No complete request was sent to desktopd before timing out. Check whether desktopd is wedged or overloaded, or restart it (`launchctl kickstart -k gui/$(id -u)/com.syz.agent-desktop`) before retrying.";
const LOCAL_TIMEOUT_LOCK_NEXT_HINT: &str = "Another local desktopd RPC is still in flight on this client. Wait for it to finish, or check/restart desktopd if it is wedged.";

/// Live NDJSON event stream opened over local UDS or authenticated remote HTTP `/v1/stream`.
pub struct EventStream {
    inner: EventStreamInner,
}

enum EventStreamInner {
    Uds {
        reader: BufReader<tokio::net::unix::OwnedReadHalf>,
        _writer: tokio::net::unix::OwnedWriteHalf,
    },
    Http {
        response: reqwest::Response,
        buf: Vec<u8>,
    },
}

impl EventStream {
    /// Read the next [`StreamEvent`], returning `Ok(None)` when the daemon closes the stream.
    pub async fn next_event(&mut self) -> Result<Option<StreamEvent>, RpcError> {
        match &mut self.inner {
            EventStreamInner::Uds { reader, .. } => {
                let mut line = String::new();
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).await.map_err(|err| {
                        RpcError::new(
                            ErrorCode::BackendError,
                            format!("UDS stream read error: {err}"),
                        )
                    })?;
                    if n == 0 {
                        return Ok(None);
                    }
                    if n > MAX_STREAM_LINE_BYTES {
                        return Err(RpcError::new(
                            ErrorCode::BackendError,
                            "stream event exceeds 32 MiB limit",
                        ));
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let ev = serde_json::from_str::<StreamEvent>(trimmed).map_err(|err| {
                        RpcError::new(
                            ErrorCode::Internal,
                            format!("decode UDS stream event: {err}"),
                        )
                    })?;
                    return Ok(Some(ev));
                }
            }
            EventStreamInner::Http { response, buf } => loop {
                if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                    let raw: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&raw);
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let ev = serde_json::from_str::<StreamEvent>(trimmed).map_err(|err| {
                        RpcError::new(
                            ErrorCode::Internal,
                            format!("decode HTTP stream event: {err}"),
                        )
                    })?;
                    return Ok(Some(ev));
                }
                match response.chunk().await {
                    Ok(Some(chunk)) => {
                        if buf.len().saturating_add(chunk.len()) > MAX_STREAM_LINE_BYTES {
                            return Err(RpcError::new(
                                ErrorCode::BackendError,
                                "HTTP stream event exceeds 32 MiB limit",
                            ));
                        }
                        buf.extend_from_slice(&chunk);
                    }
                    Ok(None) => {
                        if !buf.is_empty() {
                            let raw = std::mem::take(buf);
                            let line = String::from_utf8_lossy(&raw);
                            let trimmed = line.trim();
                            if !trimmed.is_empty() {
                                let ev = serde_json::from_str::<StreamEvent>(trimmed).map_err(
                                    |err| {
                                        RpcError::new(
                                            ErrorCode::Internal,
                                            format!("decode trailing HTTP stream event: {err}"),
                                        )
                                    },
                                )?;
                                return Ok(Some(ev));
                            }
                        }
                        return Ok(None);
                    }
                    Err(err) => {
                        return Err(RpcError::new(
                            ErrorCode::BackendError,
                            format!("HTTP stream read error: {err}"),
                        ));
                    }
                }
            },
        }
    }
}

/// Resolve the local `desktopd` socket path without pulling daemon dependencies into `desktop`.
#[must_use]
pub fn default_socket_path() -> PathBuf {
    if let Ok(custom) = std::env::var("DESKTOP_SOCKET")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    #[cfg(target_os = "macos")]
    {
        dirs::data_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join("agent-desktop")
            .join("desktopd.sock")
    }
    #[cfg(not(target_os = "macos"))]
    {
        dirs::runtime_dir()
            .or_else(dirs::state_dir)
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join("agent-desktop")
            .join("desktopd.sock")
    }
}

/// Resolve the private fleet config path (`~/.config/agent-desktop/fleet.toml`).
#[must_use]
pub fn default_fleet_path() -> PathBuf {
    if let Ok(custom) = std::env::var("DESKTOP_FLEET")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".config")
        .join("agent-desktop")
        .join("fleet.toml")
}

struct Conn {
    reader: BufReader<tokio::net::unix::OwnedReadHalf>,
    writer: tokio::net::unix::OwnedWriteHalf,
}

type FileStamp = (SystemTime, u64);
type FleetCache = Option<(Option<FileStamp>, FleetConfig)>;
type TokenCache = HashMap<PathBuf, (FileStamp, String)>;

/// Multi-host RPC client: uses a persistent Unix socket for `"local"` and Tailscale HTTP/JSON-RPC
/// for named fleet peers in `fleet.toml`.
pub struct DesktopClient {
    socket_path: PathBuf,
    fleet_path: PathBuf,
    caller: String,
    remote_client_id: u64,
    conn: Mutex<Option<Conn>>,
    http: reqwest::Client,
    /// Pooled HTTP clients keyed by `connect_timeout_ms` to preserve TCP keep-alive connections.
    http_pool: Mutex<HashMap<u64, reqwest::Client>>,
    /// `(mtime, byte_len)`-keyed cache of `fleet.toml` so repeated remote RPCs avoid disk reads
    /// and TOML parsing while noticing manual edits immediately.
    fleet_cache: Mutex<FleetCache>,
    /// `(mtime, byte_len)`-keyed cache of bearer token files so remote RPCs avoid reading token
    /// files on every call while still reloading on rotation.
    token_cache: Mutex<TokenCache>,
    /// Tracks active session IDs by host (`Some(session_id)` for explicit sessions or
    /// `set_session_id`, `None` for auto-acquired leases).
    sessions: Mutex<HashMap<String, Option<String>>>,
    /// Remote host aliases where THIS client actually acquired/holds a server-side lease and
    /// therefore needs `POST /v1/disconnect` cleanup on exit. Read-only/non-lease remote calls
    /// (`Status`, `ListWindows`, `Overlay`, `Act(dry_run=true)`, `Act(released=true)`, etc.) are
    /// excluded so CLI/MCP exit skips wasted `/v1/disconnect` round-trips.
    remote_leases: Mutex<HashSet<String>>,
    next_id: AtomicU64,
}

impl DesktopClient {
    #[must_use]
    pub fn new(socket_path: PathBuf, caller: impl Into<String>) -> Self {
        Self::new_with_fleet(socket_path, default_fleet_path(), caller)
    }

    #[must_use]
    pub fn new_with_fleet(
        socket_path: PathBuf,
        fleet_path: PathBuf,
        caller: impl Into<String>,
    ) -> Self {
        let remote_client_id = rand::rng().random::<u64>().max(1);
        let http = build_http_client(None).expect("build reqwest client");
        Self {
            socket_path,
            fleet_path,
            caller: caller.into(),
            remote_client_id,
            conn: Mutex::new(None),
            http,
            http_pool: Mutex::new(HashMap::new()),
            fleet_cache: Mutex::new(None),
            token_cache: Mutex::new(HashMap::new()),
            sessions: Mutex::new(HashMap::new()),
            remote_leases: Mutex::new(HashSet::new()),
            next_id: AtomicU64::new(1),
        }
    }

    async fn load_fleet_cached(&self) -> Result<FleetConfig, RpcError> {
        let stamp = match std::fs::metadata(&self.fleet_path) {
            Ok(meta) => meta.modified().ok().map(|t| Some((t, meta.len()))),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Some(None),
            Err(_) => None,
        };
        if let Some(current_stamp) = stamp {
            let guard = self.fleet_cache.lock().await;
            if let Some((cached_stamp, cfg)) = guard.as_ref()
                && *cached_stamp == current_stamp
            {
                return Ok(cfg.clone());
            }
        }
        let cfg = FleetConfig::load_from(&self.fleet_path)?;
        if let Some(current_stamp) = stamp {
            *self.fleet_cache.lock().await = Some((current_stamp, cfg.clone()));
        }
        Ok(cfg)
    }

    async fn resolve_token_cached(&self, peer: &PeerHostConfig) -> Result<String, RpcError> {
        if let Some(inline) = peer
            .token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Ok(inline.to_string());
        }
        let home = dirs::home_dir();
        if let Some(raw_path) = peer
            .token_file
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let expanded = desktop_proto::expand_tilde(raw_path, home.as_deref());
            let stamp = std::fs::metadata(&expanded)
                .ok()
                .and_then(|m| m.modified().ok().map(|t| (t, m.len())));
            if let Some(current_stamp) = stamp {
                let guard = self.token_cache.lock().await;
                if let Some((cached_stamp, tok)) = guard.get(&expanded)
                    && *cached_stamp == current_stamp
                {
                    return Ok(tok.clone());
                }
            }
            let tok = resolve_token(None, Some(raw_path), home.as_deref())?;
            if let Some(current_stamp) = stamp {
                self.token_cache
                    .lock()
                    .await
                    .insert(expanded, (current_stamp, tok.clone()));
            }
            return Ok(tok);
        }
        resolve_token(
            peer.token.as_deref(),
            peer.token_file.as_deref(),
            home.as_deref(),
        )
    }

    async fn pooled_http(&self, connect_ms: u64) -> reqwest::Client {
        let mut pool = self.http_pool.lock().await;
        if let Some(existing) = pool.get(&connect_ms) {
            return existing.clone();
        }
        let built = build_http_client(Some(Duration::from_millis(connect_ms)))
            .unwrap_or_else(|_| self.http.clone());
        pool.insert(connect_ms, built.clone());
        built
    }

    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    #[must_use]
    pub fn fleet_path(&self) -> &Path {
        &self.fleet_path
    }

    /// Pre-populate an explicit session ID for `host` (e.g. `desktop release --session <id>`).
    pub async fn set_session_id(&self, host: Option<&str>, session_id: String) {
        let alias = host
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("local");
        self.sessions
            .lock()
            .await
            .insert(alias.to_string(), Some(session_id));
    }

    pub async fn call(&self, host: Option<&str>, method: RpcMethod) -> Result<RpcResult, RpcError> {
        let alias = host
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("local");
        if alias == "local" {
            self.call_local(method).await
        } else {
            self.call_remote(alias, method, None).await
        }
    }

    /// Open a live NDJSON screen + UI-event push stream on `"local"` (UDS) or a remote Tailscale
    /// peer (`POST /v1/stream`). Dropping the returned [`EventStream`] disconnects immediately.
    pub async fn subscribe_stream(
        &self,
        host: Option<&str>,
        params: StreamParams,
    ) -> Result<EventStream, RpcError> {
        params.validate()?;
        let alias = host
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("local");
        if alias == "local" {
            self.subscribe_local_stream(params).await
        } else {
            self.subscribe_remote_stream(alias, params).await
        }
    }

    async fn subscribe_local_stream(&self, params: StreamParams) -> Result<EventStream, RpcError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let session_id = self
            .sessions
            .lock()
            .await
            .get("local")
            .and_then(Clone::clone);
        let req = RpcRequest {
            id,
            session_id,
            caller: Some(self.caller.clone()),
            method: RpcMethod::Stream(params),
        };
        let timeout = default_rpc_timeout(&req.method);
        let deadline = deadline_for(timeout);
        let mut conn = self.connect_uds_with_deadline(timeout, deadline).await?;
        let resp = send_on_with_deadline(&mut conn, &req, timeout, deadline)
            .await
            .map_err(|err| match err {
                SendOnError::Timeout { post_send, err } => {
                    with_local_timeout_hint(err, post_send, true)
                }
                other => other.into_rpc_error(),
            })?;
        let result = match resp.into_result() {
            Ok(res) => res,
            Err(err) => {
                self.evict_dead_session_on_error("local", req.session_id.as_deref(), &err)
                    .await;
                return Err(err);
            }
        };
        match result {
            RpcResult::StreamStarted { .. } => Ok(EventStream {
                inner: EventStreamInner::Uds {
                    reader: conn.reader,
                    _writer: conn.writer,
                },
            }),
            other => Err(RpcError::new(
                ErrorCode::Internal,
                format!("unexpected response to stream subscribe: {other:?}"),
            )),
        }
    }

    async fn subscribe_remote_stream(
        &self,
        alias: &str,
        params: StreamParams,
    ) -> Result<EventStream, RpcError> {
        let fleet = self.load_fleet_cached().await?;
        let peer = fleet.hosts.get(alias).ok_or_else(|| {
            let known: Vec<&str> = fleet.hosts.keys().map(String::as_str).collect();
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("unknown host {alias:?} (configured peers: {known:?})"),
                format!(
                    "Add [hosts.{alias}] to {} or run `desktop hosts` to see configured peers.",
                    self.fleet_path.display()
                ),
            )
        })?;
        self.subscribe_peer_stream(alias, peer, params, None).await
    }

    async fn subscribe_peer_stream(
        &self,
        alias: &str,
        peer: &PeerHostConfig,
        params: StreamParams,
        handshake_timeout: Option<Duration>,
    ) -> Result<EventStream, RpcError> {
        let token = self.resolve_token_cached(peer).await?;
        let connect_ms = peer.effective_connect_timeout_ms();
        let timeout = handshake_timeout
            .unwrap_or_else(|| default_rpc_timeout(&RpcMethod::Stream(params.clone())));
        let client = self.pooled_http(connect_ms).await;
        let deadline = deadline_for(timeout);
        let url = format!("{}/v1/stream", peer.base_url());
        let session_id = self.sessions.lock().await.get(alias).and_then(Clone::clone);
        let sent_session_id = session_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let mut req_builder = client
            .post(&url)
            .bearer_auth(&token)
            .header(CLIENT_ID_HEADER, self.remote_client_id.to_string());
        if let Some(sid) = sent_session_id {
            req_builder = req_builder.header(SESSION_ID_HEADER, sid);
        }
        // Bound only the initial HTTP handshake and any non-2xx error body read with a shared
        // deadline; never attach reqwest `.timeout(...)` to this request so the post-200 OK live
        // NDJSON `EventStream::next_event` body remains unbounded.
        let resp = match tokio::time::timeout_at(deadline, req_builder.json(&params).send()).await {
            Ok(Ok(resp)) => resp,
            Ok(Err(err)) => {
                return Err(classify_remote_stream_send_error(
                    alias,
                    &peer.base_url(),
                    timeout,
                    &err,
                ));
            }
            Err(_) => {
                return Err(RpcError::with_next(
                    ErrorCode::Timeout,
                    format!(
                        "remote stream subscribe handshake to host {alias:?} at {} timed out after {timeout:?}",
                        peer.base_url()
                    ),
                    REMOTE_STREAM_TIMEOUT_NEXT_HINT,
                ));
            }
        };

        let status = resp.status();
        if status == reqwest::StatusCode::UNAUTHORIZED {
            return Err(RpcError::with_next(
                ErrorCode::PermissionDenied,
                format!("host {alias:?} rejected bearer token (401 Unauthorized)"),
                "Ensure both machines share the same token in ~/.config/agent-desktop/token.",
            ));
        }
        if status == reqwest::StatusCode::FORBIDDEN {
            let body =
                read_remote_stream_error_body(alias, status, resp, timeout, deadline).await?;
            return Err(RpcError::with_next(
                ErrorCode::PermissionDenied,
                format!("host {alias:?} refused Tailscale peer (403 Forbidden): {body}"),
                "Verify both machines belong to the same Tailscale tailnet.",
            ));
        }
        if status == reqwest::StatusCode::UNPROCESSABLE_ENTITY {
            let body =
                read_remote_stream_error_body(alias, status, resp, timeout, deadline).await?;
            if let Ok(rpc_err) = serde_json::from_str::<RpcError>(&body) {
                self.evict_dead_session_on_error(alias, sent_session_id, &rpc_err)
                    .await;
                return Err(rpc_err);
            }
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("host {alias:?} rejected stream request (422): {body}"),
            ));
        }
        if !status.is_success() {
            let body =
                read_remote_stream_error_body(alias, status, resp, timeout, deadline).await?;
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("host {alias:?} returned HTTP {status}: {body}"),
            ));
        }

        Ok(EventStream {
            inner: EventStreamInner::Http {
                response: resp,
                buf: Vec::new(),
            },
        })
    }

    /// Query `"local"` and all peers configured in `fleet.toml` concurrently.
    pub async fn list_hosts(&self) -> Vec<HostEntryStatus> {
        let fleet = self.load_fleet_cached().await.unwrap_or_default();

        let local_fut = async {
            let start = Instant::now();
            let timeout = list_hosts_peer_timeout(None, false);
            match self
                .call_local_with_timeout(RpcMethod::Status, Some(timeout))
                .await
            {
                Ok(RpcResult::Status(st)) => HostEntryStatus {
                    alias: "local".into(),
                    addr: self.socket_path.display().to_string(),
                    reachable: true,
                    latency_ms: start.elapsed().as_millis() as u64,
                    status: Some(st),
                    error: None,
                },
                Ok(_) => HostEntryStatus {
                    alias: "local".into(),
                    addr: self.socket_path.display().to_string(),
                    reachable: false,
                    latency_ms: start.elapsed().as_millis() as u64,
                    status: None,
                    error: Some("unexpected response".into()),
                },
                Err(err) => HostEntryStatus {
                    alias: "local".into(),
                    addr: self.socket_path.display().to_string(),
                    reachable: false,
                    latency_ms: start.elapsed().as_millis() as u64,
                    status: None,
                    error: Some(err.message),
                },
            }
        };

        let peer_futs = fleet.hosts.into_iter().map(|(alias, peer)| async move {
            let start = Instant::now();
            let addr = peer.base_url();
            // Honor configured connect_timeout_ms for fast offline detection while allowing a
            // read margin after TCP/TLS connects (larger for HTTPS / Tailscale Serve peers).
            let timeout = list_hosts_peer_timeout(peer.connect_timeout_ms, peer.is_https());
            match self
                .call_peer(&alias, &peer, RpcMethod::Status, Some(timeout))
                .await
            {
                Ok(RpcResult::Status(st)) => HostEntryStatus {
                    alias,
                    addr,
                    reachable: true,
                    latency_ms: start.elapsed().as_millis() as u64,
                    status: Some(st),
                    error: None,
                },
                Ok(_) => HostEntryStatus {
                    alias,
                    addr,
                    reachable: false,
                    latency_ms: start.elapsed().as_millis() as u64,
                    status: None,
                    error: Some("unexpected response".into()),
                },
                Err(err) => HostEntryStatus {
                    alias,
                    addr,
                    reachable: false,
                    latency_ms: start.elapsed().as_millis() as u64,
                    status: None,
                    error: Some(err.message),
                },
            }
        });

        let (local, mut peers) = tokio::join!(local_fut, join_all(peer_futs));
        let mut all = Vec::with_capacity(1 + peers.len());
        all.push(local);
        all.append(&mut peers);
        all
    }

    /// Notify a remote peer that this client is disconnecting so its lease frees immediately.
    /// No-ops without an HTTP round-trip when this client does not hold a lease on `alias`.
    pub async fn disconnect_remote(&self, alias: &str) -> Result<(), RpcError> {
        if alias.is_empty() || alias == "local" {
            return Ok(());
        }
        let had_lease = self.remote_leases.lock().await.remove(alias);
        if !had_lease {
            return Ok(());
        }
        self.sessions.lock().await.remove(alias);
        let fleet = self.load_fleet_cached().await?;
        let Some(peer) = fleet.hosts.get(alias) else {
            return Ok(());
        };
        let token = self.resolve_token_cached(peer).await?;
        let connect_ms = peer.effective_connect_timeout_ms();
        let client = self.pooled_http(connect_ms).await;
        let disconnect_timeout = Duration::from_millis(connect_ms.clamp(2_000, 5_000));
        let url = format!("{}/v1/disconnect", peer.base_url());
        let _ = client
            .post(url)
            .bearer_auth(token)
            .header(CLIENT_ID_HEADER, self.remote_client_id.to_string())
            .timeout(disconnect_timeout)
            .send()
            .await;
        Ok(())
    }

    /// Release leases on every remote peer where this client holds an active lease (called on CLI/MCP exit).
    pub async fn disconnect_all_remotes(&self) {
        let remotes: Vec<String> = {
            let guard = self.remote_leases.lock().await;
            guard
                .iter()
                .filter(|k| k.as_str() != "local")
                .cloned()
                .collect()
        };
        if remotes.is_empty() {
            return;
        }
        join_all(remotes.into_iter().map(|alias| async move {
            let _ = self.disconnect_remote(&alias).await;
        }))
        .await;
    }

    async fn call_local(&self, method: RpcMethod) -> Result<RpcResult, RpcError> {
        self.call_local_with_timeout(method, None).await
    }

    async fn call_local_with_timeout(
        &self,
        method: RpcMethod,
        total_timeout: Option<Duration>,
    ) -> Result<RpcResult, RpcError> {
        let timeout = total_timeout.unwrap_or_else(|| default_rpc_timeout(&method));
        let deadline = deadline_for(timeout);

        let mut guard = tokio::time::timeout_at(deadline, self.conn.lock())
            .await
            .map_err(|_| {
                RpcError::with_next(
                    ErrorCode::Timeout,
                    format!(
                        "local UDS RPC timed out waiting for an in-flight desktopd request after {timeout:?}"
                    ),
                    LOCAL_TIMEOUT_LOCK_NEXT_HINT,
                )
            })?;

        // Take the UDS connection out of `self.conn` while an RPC is in flight so cancelling
        // or timing out `call_local` drops the socket cleanly instead of leaving an unread
        // response frame on a reused stream. Probe pooled sockets before writing so dead or
        // desynced peers are replaced before any request bytes are sent.
        let (mut conn, reused) = match guard.take() {
            Some(conn) if is_idle_uds_conn_alive(&conn) => (conn, true),
            Some(stale) => {
                drop(stale);
                (
                    self.connect_uds_with_deadline(timeout, deadline).await?,
                    false,
                )
            }
            None => (
                self.connect_uds_with_deadline(timeout, deadline).await?,
                false,
            ),
        };

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let session_id = self
            .sessions
            .lock()
            .await
            .get("local")
            .and_then(Clone::clone);
        let req = RpcRequest {
            id,
            session_id,
            caller: Some(self.caller.clone()),
            method,
        };

        let idempotent = method_is_idempotent_for_uds_retry(&req.method);
        let first_try = send_on_with_deadline(&mut conn, &req, timeout, deadline).await;
        let (conn, resp) = match first_try {
            Ok(resp) if resp.id == req.id => (conn, resp),
            Ok(resp) => {
                drop(conn);
                let mismatch = RpcError::new(
                    ErrorCode::Internal,
                    format!(
                        "mismatched UDS RPC response id (expected {}, got {})",
                        req.id, resp.id
                    ),
                );
                if reused && idempotent {
                    self.retry_on_fresh_uds(&req, idempotent, timeout, deadline)
                        .await?
                } else {
                    return Err(with_mutating_post_send_hint(mismatch, idempotent));
                }
            }
            Err(SendOnError::Encode(err)) => return Err(err),
            Err(SendOnError::Write(err)) => {
                drop(conn);
                if reused {
                    self.retry_on_fresh_uds(&req, idempotent, timeout, deadline)
                        .await?
                } else {
                    return Err(err);
                }
            }
            Err(SendOnError::PostSend(err)) => {
                drop(conn);
                if reused && idempotent {
                    self.retry_on_fresh_uds(&req, idempotent, timeout, deadline)
                        .await?
                } else {
                    return Err(with_mutating_post_send_hint(err, idempotent));
                }
            }
            Err(SendOnError::Timeout { post_send, err }) => {
                drop(conn);
                return Err(with_local_timeout_hint(err, post_send, idempotent));
            }
        };
        *guard = Some(conn);

        let result = match resp.into_result() {
            Ok(res) => res,
            Err(err) => {
                self.evict_dead_session_on_error("local", req.session_id.as_deref(), &err)
                    .await;
                return Err(err);
            }
        };
        self.update_session_cache("local", &result).await;
        Ok(result)
    }

    async fn retry_on_fresh_uds(
        &self,
        req: &RpcRequest,
        idempotent: bool,
        timeout: Duration,
        deadline: tokio::time::Instant,
    ) -> Result<(Conn, RpcResponse), RpcError> {
        let mut conn = self.connect_uds_with_deadline(timeout, deadline).await?;
        let retry = match send_on_with_deadline(&mut conn, req, timeout, deadline).await {
            Ok(resp) => resp,
            Err(SendOnError::PostSend(err)) => {
                return Err(with_mutating_post_send_hint(err, idempotent));
            }
            Err(SendOnError::Timeout { post_send, err }) => {
                return Err(with_local_timeout_hint(err, post_send, idempotent));
            }
            Err(err) => return Err(err.into_rpc_error()),
        };
        if retry.id != req.id {
            let mismatch = RpcError::new(
                ErrorCode::Internal,
                format!(
                    "mismatched UDS RPC response id (expected {}, got {})",
                    req.id, retry.id
                ),
            );
            return Err(with_mutating_post_send_hint(mismatch, idempotent));
        }
        Ok((conn, retry))
    }

    async fn call_remote(
        &self,
        alias: &str,
        method: RpcMethod,
        total_timeout: Option<Duration>,
    ) -> Result<RpcResult, RpcError> {
        let fleet = self.load_fleet_cached().await?;
        let peer = fleet.hosts.get(alias).ok_or_else(|| {
            let known: Vec<&str> = fleet.hosts.keys().map(String::as_str).collect();
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("unknown host {alias:?} (configured peers: {known:?})"),
                format!(
                    "Add [hosts.{alias}] to {} or run `desktop hosts` to see configured peers.",
                    self.fleet_path.display()
                ),
            )
        })?;
        self.call_peer(alias, peer, method, total_timeout).await
    }

    async fn call_peer(
        &self,
        alias: &str,
        peer: &PeerHostConfig,
        method: RpcMethod,
        total_timeout: Option<Duration>,
    ) -> Result<RpcResult, RpcError> {
        let token = self.resolve_token_cached(peer).await?;
        let connect_ms = peer.effective_connect_timeout_ms();
        let timeout = total_timeout.unwrap_or_else(|| default_rpc_timeout(&method));
        let client = self.pooled_http(connect_ms).await;

        // Fast binary screenshot transfer: avoid 33% Base64 wire bloat over Tailscale HTTP.
        if let RpcMethod::Screenshot(ref params) = method {
            match self
                .call_peer_screenshot_binary(&client, alias, peer, &token, params, timeout)
                .await
            {
                Ok(Some(shot)) => {
                    self.sessions
                        .lock()
                        .await
                        .entry(alias.to_string())
                        .or_insert(None);
                    self.remote_leases.lock().await.insert(alias.to_string());
                    return Ok(RpcResult::Screenshot(Box::new(shot)));
                }
                Ok(None) => {
                    // Older daemon without `/v1/screenshot`: fall back seamlessly to `/v1/rpc`.
                }
                Err(err) => return Err(err),
            }
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let session_id = self.sessions.lock().await.get(alias).and_then(Clone::clone);
        let req = RpcRequest {
            id,
            session_id,
            caller: Some(format!("{}@remote", self.caller)),
            method,
        };

        let url = format!("{}/v1/rpc", peer.base_url());
        let may_acquire = method_may_acquire_lease(&req.method);
        let resp = match client
            .post(&url)
            .bearer_auth(&token)
            .header(CLIENT_ID_HEADER, self.remote_client_id.to_string())
            .timeout(timeout)
            .json(&req)
            .send()
            .await
        {
            Ok(resp) => resp,
            Err(err) => {
                // If the request may have reached the daemon (e.g. timed out waiting for a
                // response rather than failing to connect), track `alias` so exit cleans up any
                // server-side lease.
                if may_acquire && is_non_connect_timeout(&err) {
                    self.remote_leases.lock().await.insert(alias.to_string());
                }
                return Err(classify_remote_send_error(
                    alias,
                    &peer.base_url(),
                    timeout,
                    &err,
                ));
            }
        };

        let status = resp.status();
        if status == reqwest::StatusCode::UNAUTHORIZED {
            return Err(RpcError::with_next(
                ErrorCode::PermissionDenied,
                format!("host {alias:?} rejected bearer token (401 Unauthorized)"),
                "Ensure both machines share the same token in ~/.config/agent-desktop/token.",
            ));
        }
        if status == reqwest::StatusCode::FORBIDDEN {
            let body = resp.text().await.unwrap_or_default();
            return Err(RpcError::with_next(
                ErrorCode::PermissionDenied,
                format!("host {alias:?} refused Tailscale peer (403 Forbidden): {body}"),
                "Verify both machines belong to the same Tailscale tailnet.",
            ));
        }
        if !status.is_success() {
            if may_acquire && status.is_server_error() {
                self.remote_leases.lock().await.insert(alias.to_string());
            }
            let body = resp.text().await.unwrap_or_default();
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("host {alias:?} returned HTTP {status}: {body}"),
            ));
        }

        let bytes = match resp.bytes().await {
            Ok(bytes) => bytes,
            Err(err) => {
                if may_acquire {
                    self.remote_leases.lock().await.insert(alias.to_string());
                }
                return Err(classify_remote_body_error(
                    alias,
                    "RPC response body",
                    timeout,
                    &err,
                ));
            }
        };
        let rpc_resp: RpcResponse = match serde_json::from_slice(&bytes) {
            Ok(parsed) => parsed,
            Err(err) => {
                if may_acquire {
                    self.remote_leases.lock().await.insert(alias.to_string());
                }
                return Err(RpcError::new(
                    ErrorCode::Internal,
                    format!(
                        "decode RPC response from {alias:?} ({} bytes): {err}",
                        bytes.len()
                    ),
                ));
            }
        };
        let result = match rpc_resp.into_result() {
            Ok(res) => res,
            Err(err) => {
                let evicted = self
                    .evict_dead_session_on_error(alias, req.session_id.as_deref(), &err)
                    .await;
                if !evicted && may_acquire && error_may_have_acquired_lease(&req.method, err.code) {
                    self.remote_leases.lock().await.insert(alias.to_string());
                }
                return Err(err);
            }
        };
        if remote_call_holds_lease(&req.method, &result) {
            self.sessions
                .lock()
                .await
                .entry(alias.to_string())
                .or_insert(None);
            self.remote_leases.lock().await.insert(alias.to_string());
        }
        self.update_session_cache(alias, &result).await;
        Ok(result)
    }

    async fn call_peer_screenshot_binary(
        &self,
        client: &reqwest::Client,
        alias: &str,
        peer: &PeerHostConfig,
        token: &str,
        params: &ScreenshotParams,
        timeout: Duration,
    ) -> Result<Option<ScreenshotResult>, RpcError> {
        let session_id = self.sessions.lock().await.get(alias).and_then(Clone::clone);
        let body = serde_json::json!({
            "session_id": session_id,
            "caller": format!("{}@remote", self.caller),
            "params": params,
        });
        let url = format!("{}/v1/screenshot", peer.base_url());
        let resp = match client
            .post(&url)
            .bearer_auth(token)
            .header(CLIENT_ID_HEADER, self.remote_client_id.to_string())
            .timeout(timeout)
            .json(&body)
            .send()
            .await
        {
            Ok(resp) => resp,
            Err(err) => {
                if is_non_connect_timeout(&err) {
                    self.remote_leases.lock().await.insert(alias.to_string());
                }
                return Err(classify_remote_send_error(
                    alias,
                    &peer.base_url(),
                    timeout,
                    &err,
                ));
            }
        };

        let status = resp.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if status == reqwest::StatusCode::UNAUTHORIZED {
            return Err(RpcError::with_next(
                ErrorCode::PermissionDenied,
                format!("host {alias:?} rejected bearer token (401 Unauthorized)"),
                "Ensure both machines share the same token in ~/.config/agent-desktop/token.",
            ));
        }
        if status == reqwest::StatusCode::FORBIDDEN {
            let text = resp.text().await.unwrap_or_default();
            return Err(RpcError::with_next(
                ErrorCode::PermissionDenied,
                format!("host {alias:?} refused Tailscale peer (403 Forbidden): {text}"),
                "Verify both machines belong to the same Tailscale tailnet.",
            ));
        }
        if status == reqwest::StatusCode::UNPROCESSABLE_ENTITY {
            let text = resp.text().await.unwrap_or_default();
            if let Ok(rpc_err) = serde_json::from_str::<RpcError>(&text) {
                let evicted = self
                    .evict_dead_session_on_error(alias, session_id.as_deref(), &rpc_err)
                    .await;
                if !evicted
                    && error_may_have_acquired_lease(
                        &RpcMethod::Screenshot(params.clone()),
                        rpc_err.code,
                    )
                {
                    self.remote_leases.lock().await.insert(alias.to_string());
                }
                return Err(rpc_err);
            }
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("host {alias:?} rejected screenshot request (422): {text}"),
            ));
        }
        if !status.is_success() {
            if status.is_server_error() {
                self.remote_leases.lock().await.insert(alias.to_string());
            }
            let text = resp.text().await.unwrap_or_default();
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("host {alias:?} returned HTTP {status}: {text}"),
            ));
        }

        let Some(meta_raw) = resp
            .headers()
            .get(META_HEADER)
            .and_then(|v| v.to_str().ok())
        else {
            self.remote_leases.lock().await.insert(alias.to_string());
            return Err(RpcError::new(
                ErrorCode::Internal,
                format!("host {alias:?} omitted {META_HEADER} header on /v1/screenshot"),
            ));
        };
        let mut meta: ScreenshotResult = match serde_json::from_str(meta_raw) {
            Ok(parsed) => parsed,
            Err(e) => {
                self.remote_leases.lock().await.insert(alias.to_string());
                return Err(RpcError::new(
                    ErrorCode::Internal,
                    format!("decode {META_HEADER} from {alias:?}: {e}"),
                ));
            }
        };
        let bytes = match resp.bytes().await {
            Ok(bytes) => bytes,
            Err(err) => {
                self.remote_leases.lock().await.insert(alias.to_string());
                return Err(classify_remote_body_error(
                    alias,
                    "binary screenshot body",
                    timeout,
                    &err,
                ));
            }
        };
        if !meta.unchanged && !bytes.is_empty() {
            meta.data_base64 = Some(BASE64.encode(&bytes));
        }
        Ok(Some(meta))
    }

    async fn update_session_cache(&self, alias: &str, result: &RpcResult) {
        match result {
            RpcResult::Session { lease, .. } => {
                self.sessions
                    .lock()
                    .await
                    .insert(alias.to_string(), Some(lease.session_id.clone()));
                if alias != "local" {
                    self.remote_leases.lock().await.insert(alias.to_string());
                }
            }
            RpcResult::Released { .. } | RpcResult::Stopped { .. } => {
                self.sessions.lock().await.remove(alias);
                self.remote_leases.lock().await.remove(alias);
            }
            RpcResult::Act(act) if act.released => {
                self.sessions.lock().await.remove(alias);
                self.remote_leases.lock().await.remove(alias);
            }
            _ => {}
        }
    }

    /// Evict `self.sessions[alias]` when a request carrying a cached `session_id` fails with an
    /// error proving that session itself is terminated (stopped by user, expired, or ended).
    ///
    /// Uses compare-and-remove under `self.sessions` so a concurrent newer `session_start` on the
    /// same host alias is never clobbered by a late error from an older session.
    async fn evict_dead_session_on_error(
        &self,
        alias: &str,
        sent_session_id: Option<&str>,
        err: &RpcError,
    ) -> bool {
        let Some(sent_sid) = sent_session_id else {
            return false;
        };
        if !error_evicts_cached_session(sent_sid, err) {
            return false;
        }
        let mut sessions = self.sessions.lock().await;
        let matches = sessions
            .get(alias)
            .and_then(Option::as_deref)
            .is_some_and(|current| current == sent_sid || current.trim() == sent_sid);
        if matches {
            sessions.remove(alias);
            return true;
        }
        false
    }

    async fn connect_uds_with_deadline(
        &self,
        timeout: Duration,
        deadline: tokio::time::Instant,
    ) -> Result<Conn, RpcError> {
        let stream = tokio::time::timeout_at(deadline, UnixStream::connect(&self.socket_path))
            .await
            .map_err(|_| {
                RpcError::with_next(
                    ErrorCode::Timeout,
                    format!(
                        "connecting to desktopd at {} timed out after {timeout:?}",
                        self.socket_path.display()
                    ),
                    LOCAL_TIMEOUT_PRE_SEND_NEXT_HINT,
                )
            })?
            .map_err(|err| {
                RpcError::with_next(
                    ErrorCode::BackendError,
                    format!(
                        "could not connect to desktopd at {}: {err}",
                        self.socket_path.display()
                    ),
                    "Start AgentDesktop.app (or run `desktopd` / `launchctl kickstart -k gui/$(id -u)/com.syz.agent-desktop`).",
                )
            })?;
        let (r, w) = stream.into_split();
        Ok(Conn {
            reader: BufReader::new(r),
            writer: w,
        })
    }
}

fn method_may_acquire_lease(method: &RpcMethod) -> bool {
    match method {
        RpcMethod::SessionStart(_)
        | RpcMethod::Snapshot(_)
        | RpcMethod::Find(_)
        | RpcMethod::Screenshot(_)
        | RpcMethod::ReadText(_)
        | RpcMethod::Menu(_)
        | RpcMethod::Wait(_) => true,
        RpcMethod::Act(params) => !params.dry_run,
        RpcMethod::Status
        | RpcMethod::RequestPermissions
        | RpcMethod::ListWindows(_)
        | RpcMethod::SessionEnd
        | RpcMethod::Overlay(_)
        | RpcMethod::Stop
        | RpcMethod::Resume
        | RpcMethod::PolicyGet
        | RpcMethod::PolicySet(_)
        | RpcMethod::Stream(_)
        | RpcMethod::SetExcludedWindows(_)
        | RpcMethod::RequestSecretPrompt(_)
        | RpcMethod::CancelSecretPrompt(_) => false,
    }
}

fn remote_call_holds_lease(method: &RpcMethod, result: &RpcResult) -> bool {
    match (method, result) {
        (RpcMethod::Act(params), RpcResult::Act(act)) => {
            !params.dry_run && !act.dry_run && !act.released
        }
        (m, _) => method_may_acquire_lease(m),
    }
}

fn error_evicts_cached_session(sent_sid: &str, err: &RpcError) -> bool {
    match err.code {
        ErrorCode::StoppedByUser => true,
        ErrorCode::NotFound => {
            let prefix = format!("isolated session {sent_sid:?} ");
            let Some(rest) = err.message.strip_prefix(&prefix) else {
                return false;
            };
            rest.starts_with("expired")
                || rest.starts_with("has already ended")
                || rest.starts_with("ended")
        }
        _ => false,
    }
}

fn error_may_have_acquired_lease(method: &RpcMethod, code: ErrorCode) -> bool {
    // `InvalidInput`, `LeaseBusy`, and `StoppedByUser` never leave a newly acquired lease owned
    // by this client. For `SessionStart`, `PolicyDenied` / `PermissionDenied` / `ScreenLocked`
    // also fail before acquiring a lease; for other lease-acquiring RPCs (`Snapshot`, `Find`,
    // `ReadText`, `Menu`, `Wait`, `Act`, `Screenshot`), `ensure_active_session` may already have
    // acquired a lease before a post-session policy/backend check fails, so be conservative and
    // clean up on exit.
    if matches!(
        code,
        ErrorCode::InvalidInput | ErrorCode::LeaseBusy | ErrorCode::StoppedByUser
    ) {
        return false;
    }
    if matches!(method, RpcMethod::SessionStart(_))
        && matches!(
            code,
            ErrorCode::PolicyDenied | ErrorCode::PermissionDenied | ErrorCode::ScreenLocked
        )
    {
        return false;
    }
    true
}

fn build_http_client(connect_timeout: Option<Duration>) -> reqwest::Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        // Fleet peers are direct Tailscale/loopback endpoints authenticated by tailscale whois;
        // never route them through ambient HTTP_PROXY/HTTPS_PROXY environment variables.
        .no_proxy()
        .pool_idle_timeout(Duration::from_secs(60))
        .tcp_nodelay(true);
    if let Some(timeout) = connect_timeout {
        builder = builder.connect_timeout(timeout);
    }
    builder.build()
}

fn list_hosts_peer_timeout(connect_timeout_ms: Option<u64>, is_https: bool) -> Duration {
    if is_https {
        let connect_ms = connect_timeout_ms.unwrap_or(DEFAULT_HTTPS_CONNECT_TIMEOUT_MS);
        Duration::from_millis(
            connect_ms
                .saturating_add(LIST_HOSTS_HTTPS_READ_MARGIN_MS)
                .min(LIST_HOSTS_HTTPS_MAX_TIMEOUT_MS),
        )
    } else {
        let connect_ms = connect_timeout_ms.unwrap_or(DEFAULT_CONNECT_TIMEOUT_MS);
        Duration::from_millis(
            connect_ms
                .saturating_add(LIST_HOSTS_HTTP_READ_MARGIN_MS)
                .min(LIST_HOSTS_HTTP_MAX_TIMEOUT_MS),
        )
    }
}

fn target_wait_budget_ms(target: &Target) -> u64 {
    match target {
        Target::Query { timeout_ms, .. } => timeout_ms
            .unwrap_or(DEFAULT_QUERY_TARGET_TIMEOUT_MS)
            .min(MAX_WAIT_TIMEOUT_MS),
        Target::Ref { .. } | Target::Point { .. } => 0,
    }
}

fn step_wait_budget_ms(step: &ActionStep) -> u64 {
    match step {
        ActionStep::Click { target, .. }
        | ActionStep::Hover { target, .. }
        | ActionStep::Scroll { target, .. } => target_wait_budget_ms(target),
        ActionStep::Drag { from, to, .. } => {
            target_wait_budget_ms(from).saturating_add(target_wait_budget_ms(to))
        }
        ActionStep::SetText {
            query: Some(_),
            timeout_ms,
            ..
        } => timeout_ms
            .unwrap_or(DEFAULT_QUERY_TARGET_TIMEOUT_MS)
            .min(MAX_WAIT_TIMEOUT_MS),
        ActionStep::Wait { timeout_ms, .. } => (*timeout_ms).min(MAX_WAIT_TIMEOUT_MS),
        ActionStep::Sleep { ms, .. } => (*ms).min(MAX_SLEEP_MS),
        ActionStep::SetText { query: None, .. }
        | ActionStep::Key { .. }
        | ActionStep::OpenApp { .. }
        | ActionStep::OpenUrl { .. }
        | ActionStep::OpenFile { .. }
        | ActionStep::FocusWindow { .. }
        | ActionStep::MoveWindow { .. }
        | ActionStep::Menu { .. }
        | ActionStep::ReadText { .. }
        | ActionStep::SetClipboard { .. }
        | ActionStep::Overlay { .. }
        | ActionStep::SessionEnd { .. } => 0,
    }
}

/// Compute a method-aware total RPC timeout for local UDS and remote Tailscale RPCs.
///
/// Preserves the 30s baseline for fast RPCs, adds declared `Act` wait/sleep/query budgets,
/// `Wait.timeout_ms`, and `SessionStart.wait_for_lease_ms` up to [`MAX_RPC_TIMEOUT_MS`], and
/// scales `RequestSecretPrompt` to the remaining time until `expires_at` (clamped to
/// [`MAX_SECRET_PROMPT_TTL_SECS`]) plus [`SECRET_PROMPT_TIMEOUT_GRACE_MS`] so long human secret
/// waits are never prematurely truncated at 30s.
fn default_rpc_timeout(method: &RpcMethod) -> Duration {
    default_rpc_timeout_at(method, Utc::now())
}

fn default_rpc_timeout_at(method: &RpcMethod, now: DateTime<Utc>) -> Duration {
    if let RpcMethod::RequestSecretPrompt(params) = method {
        let max_ttl = Duration::from_secs(u64::try_from(MAX_SECRET_PROMPT_TTL_SECS).unwrap_or(0));
        let remaining = (params.expires_at - now)
            .to_std()
            .unwrap_or(Duration::ZERO)
            .min(max_ttl);
        return remaining
            .saturating_add(Duration::from_millis(SECRET_PROMPT_TIMEOUT_GRACE_MS))
            .max(Duration::from_millis(DEFAULT_RPC_TIMEOUT_MS));
    }

    let extra_ms: u64 = match method {
        RpcMethod::Act(params) if !params.dry_run => {
            params.steps.iter().fold(0_u64, |acc, step| {
                acc.saturating_add(step_wait_budget_ms(step))
            })
        }
        RpcMethod::Wait(params) => params.timeout_ms.min(MAX_WAIT_TIMEOUT_MS),
        RpcMethod::SessionStart(params) => params
            .wait_for_lease_ms
            .unwrap_or(0)
            .min(MAX_WAIT_TIMEOUT_MS),
        _ => 0,
    };
    let total_ms = DEFAULT_RPC_TIMEOUT_MS
        .saturating_add(extra_ms)
        .min(MAX_RPC_TIMEOUT_MS);
    Duration::from_millis(total_ms)
}

fn deadline_for(timeout: Duration) -> tokio::time::Instant {
    tokio::time::Instant::now()
        .checked_add(timeout)
        .unwrap_or_else(|| tokio::time::Instant::now() + Duration::from_secs(31_536_000))
}

fn is_non_connect_timeout(err: &reqwest::Error) -> bool {
    err.is_timeout() && !err.is_connect()
}

fn format_reqwest_error(err: &reqwest::Error) -> String {
    use std::error::Error as _;

    let mut out = err.to_string();
    let mut source = err.source();
    while let Some(cause) = source {
        out.push_str(": ");
        out.push_str(&cause.to_string());
        source = cause.source();
    }
    out
}

fn remote_connect_error_next_hint(err: &reqwest::Error) -> &'static str {
    if err.is_connect() && err.is_timeout() {
        "Verify the peer machine is awake, Tailscale is connected, and desktopd is listening; for high-latency HTTPS/DERP peers, raise connect_timeout_ms in fleet.toml."
    } else {
        "Verify the peer machine is awake, Tailscale is connected, and desktopd is listening."
    }
}

fn classify_remote_send_error(
    alias: &str,
    base_url: &str,
    timeout: Duration,
    err: &reqwest::Error,
) -> RpcError {
    let detail = format_reqwest_error(err);
    if is_non_connect_timeout(err) {
        return RpcError::with_next(
            ErrorCode::Timeout,
            format!(
                "remote RPC to host {alias:?} at {base_url} timed out after {timeout:?}: {detail}"
            ),
            REMOTE_TIMEOUT_NEXT_HINT,
        );
    }
    RpcError::with_next(
        ErrorCode::BackendError,
        format!("could not reach host {alias:?} at {base_url}: {detail}"),
        remote_connect_error_next_hint(err),
    )
}

fn classify_remote_stream_send_error(
    alias: &str,
    base_url: &str,
    timeout: Duration,
    err: &reqwest::Error,
) -> RpcError {
    let detail = format_reqwest_error(err);
    if is_non_connect_timeout(err) {
        return RpcError::with_next(
            ErrorCode::Timeout,
            format!(
                "remote stream subscribe handshake to host {alias:?} at {base_url} timed out after {timeout:?}: {detail}"
            ),
            REMOTE_STREAM_TIMEOUT_NEXT_HINT,
        );
    }
    RpcError::with_next(
        ErrorCode::BackendError,
        format!("could not reach host {alias:?} at {base_url}: {detail}"),
        remote_connect_error_next_hint(err),
    )
}

async fn read_remote_stream_error_body(
    alias: &str,
    status: reqwest::StatusCode,
    resp: reqwest::Response,
    timeout: Duration,
    deadline: tokio::time::Instant,
) -> Result<String, RpcError> {
    match tokio::time::timeout_at(deadline, resp.text()).await {
        Ok(Ok(body)) => Ok(body),
        Ok(Err(err)) if is_non_connect_timeout(&err) => Err(RpcError::with_next(
            ErrorCode::Timeout,
            format!(
                "reading HTTP {status} stream error body from host {alias:?} timed out after {timeout:?}: {}",
                format_reqwest_error(&err)
            ),
            REMOTE_STREAM_TIMEOUT_NEXT_HINT,
        )),
        Ok(Err(_)) => Ok(String::new()),
        Err(_) => Err(RpcError::with_next(
            ErrorCode::Timeout,
            format!(
                "reading HTTP {status} stream error body from host {alias:?} timed out after {timeout:?}"
            ),
            REMOTE_STREAM_TIMEOUT_NEXT_HINT,
        )),
    }
}

fn classify_remote_body_error(
    alias: &str,
    body_kind: &str,
    timeout: Duration,
    err: &reqwest::Error,
) -> RpcError {
    let detail = format_reqwest_error(err);
    if is_non_connect_timeout(err) {
        return RpcError::with_next(
            ErrorCode::Timeout,
            format!(
                "reading {body_kind} from host {alias:?} timed out after {timeout:?}: {detail}"
            ),
            REMOTE_TIMEOUT_NEXT_HINT,
        );
    }
    RpcError::new(
        ErrorCode::BackendError,
        format!("read {body_kind} from {alias:?}: {detail}"),
    )
}

/// Probe an idle pooled UDS connection before writing a new request.
///
/// A healthy idle request/response connection must have no buffered unread bytes and must return
/// `WouldBlock` on a non-blocking 1-byte read. EOF (`Ok(0)`), unexpected stray data (`Ok(n)`),
/// or any socket error marks the connection stale/desynced so `call_local` drops and reconnects
/// before sending any bytes.
fn is_idle_uds_conn_alive(conn: &Conn) -> bool {
    if !conn.reader.buffer().is_empty() {
        return false;
    }
    let mut byte = [0u8; 1];
    loop {
        match conn.reader.get_ref().try_read(&mut byte) {
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => return true,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Ok(_) | Err(_) => return false,
        }
    }
}

/// Strictly read-only/idempotent RPCs that are safe to retry once on a fresh UDS socket when a
/// reused pooled connection fails after request bytes were written.
fn method_is_idempotent_for_uds_retry(method: &RpcMethod) -> bool {
    match method {
        RpcMethod::Status
        | RpcMethod::RequestPermissions
        | RpcMethod::ListWindows(_)
        | RpcMethod::Snapshot(_)
        | RpcMethod::Find(_)
        | RpcMethod::Screenshot(_)
        | RpcMethod::ReadText(_)
        | RpcMethod::PolicyGet => true,
        RpcMethod::Act(params) => params.dry_run,
        RpcMethod::SessionStart(_)
        | RpcMethod::SessionEnd
        | RpcMethod::Menu(_)
        | RpcMethod::Wait(_)
        | RpcMethod::Overlay(_)
        | RpcMethod::Stop
        | RpcMethod::Resume
        | RpcMethod::PolicySet(_)
        | RpcMethod::Stream(_)
        | RpcMethod::SetExcludedWindows(_)
        | RpcMethod::RequestSecretPrompt(_)
        | RpcMethod::CancelSecretPrompt(_) => false,
    }
}

fn with_mutating_post_send_hint(mut err: RpcError, idempotent: bool) -> RpcError {
    if !idempotent && err.next.is_none() {
        err.next = Some(LOCAL_POST_SEND_MUTATING_NEXT_HINT.into());
    }
    err
}

fn with_local_timeout_hint(mut err: RpcError, post_send: bool, idempotent: bool) -> RpcError {
    if err.next.is_none() {
        let hint = if !post_send {
            LOCAL_TIMEOUT_PRE_SEND_NEXT_HINT
        } else if idempotent {
            LOCAL_TIMEOUT_READONLY_NEXT_HINT
        } else {
            LOCAL_TIMEOUT_MUTATING_NEXT_HINT
        };
        err.next = Some(hint.into());
    }
    err
}

#[derive(Debug)]
enum SendOnError {
    /// Failed to serialize the request before writing to the socket.
    Encode(RpcError),
    /// Failed while writing/flushing request bytes to the socket (pre-send).
    Write(RpcError),
    /// Failed while reading/decoding the response after request bytes were sent (post-send).
    PostSend(RpcError),
    /// Timed out while writing (`post_send == false`) or waiting for a response (`post_send == true`).
    Timeout { post_send: bool, err: RpcError },
}

impl SendOnError {
    fn into_rpc_error(self) -> RpcError {
        match self {
            Self::Encode(err)
            | Self::Write(err)
            | Self::PostSend(err)
            | Self::Timeout { err, .. } => err,
        }
    }
}

#[cfg(test)]
async fn send_on(conn: &mut Conn, req: &RpcRequest) -> Result<RpcResponse, SendOnError> {
    let timeout = Duration::from_millis(DEFAULT_RPC_TIMEOUT_MS);
    send_on_with_deadline(conn, req, timeout, deadline_for(timeout)).await
}

async fn send_on_with_deadline(
    conn: &mut Conn,
    req: &RpcRequest,
    timeout: Duration,
    deadline: tokio::time::Instant,
) -> Result<RpcResponse, SendOnError> {
    let mut payload = serde_json::to_vec(req).map_err(|e| {
        SendOnError::Encode(RpcError::new(
            ErrorCode::Internal,
            format!("encode request: {e}"),
        ))
    })?;
    payload.push(b'\n');

    tokio::time::timeout_at(deadline, async {
        conn.writer.write_all(&payload).await.map_err(|e| {
            SendOnError::Write(RpcError::new(
                ErrorCode::BackendError,
                format!("socket write: {e}"),
            ))
        })?;
        conn.writer.flush().await.map_err(|e| {
            SendOnError::Write(RpcError::new(
                ErrorCode::BackendError,
                format!("socket flush: {e}"),
            ))
        })?;
        Ok(())
    })
    .await
    .map_err(|_| SendOnError::Timeout {
        post_send: false,
        err: RpcError::new(
            ErrorCode::Timeout,
            format!("writing local UDS RPC request timed out after {timeout:?}"),
        ),
    })??;

    let mut line = String::new();
    let n = tokio::time::timeout_at(deadline, conn.reader.read_line(&mut line))
        .await
        .map_err(|_| SendOnError::Timeout {
            post_send: true,
            err: RpcError::new(
                ErrorCode::Timeout,
                format!("local UDS RPC timed out waiting for desktopd response after {timeout:?}"),
            ),
        })?
        .map_err(|e| {
            SendOnError::PostSend(RpcError::new(
                ErrorCode::BackendError,
                format!("socket read: {e}"),
            ))
        })?;
    if n == 0 {
        return Err(SendOnError::PostSend(RpcError::new(
            ErrorCode::BackendError,
            "desktopd closed the connection",
        )));
    }
    serde_json::from_str(&line).map_err(|e| {
        SendOnError::PostSend(RpcError::new(
            ErrorCode::Internal,
            format!("decode response: {e}"),
        ))
    })
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[tokio::test]
    async fn token_cache_reloads_on_file_rotation() {
        let tmp = TempDir::new().unwrap();
        let token_path = tmp.path().join("token");
        std::fs::write(&token_path, "token-v1\n").unwrap();

        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer = PeerHostConfig {
            addr: "127.0.0.1:9999".into(),
            token: None,
            token_file: Some(format!(" {} ", token_path.display())),
            connect_timeout_ms: None,
        };

        assert_eq!(
            client.resolve_token_cached(&peer).await.unwrap(),
            "token-v1"
        );
        assert_eq!(
            client.token_cache.lock().await.len(),
            1,
            "trimmed token_file path must populate token_cache"
        );
        assert_eq!(
            client.resolve_token_cached(&peer).await.unwrap(),
            "token-v1"
        );

        // Rotating token with a different length invalidates the (mtime, len) cache immediately.
        std::fs::write(&token_path, "token-v2-rotated\n").unwrap();
        assert_eq!(
            client.resolve_token_cached(&peer).await.unwrap(),
            "token-v2-rotated"
        );
    }

    #[tokio::test]
    async fn auto_acquired_session_entry_stays_none_until_explicit_session_result() {
        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );

        client
            .sessions
            .lock()
            .await
            .entry("pro".to_string())
            .or_insert(None);
        assert_eq!(
            client
                .sessions
                .lock()
                .await
                .get("pro")
                .and_then(Clone::clone),
            None,
            "auto-acquired remote host must send session_id: None, not an empty string"
        );

        client
            .update_session_cache(
                "pro",
                &RpcResult::Released {
                    message: "released".into(),
                },
            )
            .await;
        assert!(!client.sessions.lock().await.contains_key("pro"));
        assert!(!client.remote_leases.lock().await.contains("pro"));
    }

    #[test]
    fn remote_lease_classification_excludes_read_only_and_released_calls() {
        use desktop_proto::{
            ActParams, ActResult, ExcludeWindowsParams, ListWindowsParams, OverlayParams,
            PolicyConfig, SnapshotParams,
        };

        assert!(!method_may_acquire_lease(&RpcMethod::Status));
        assert!(!method_may_acquire_lease(&RpcMethod::ListWindows(
            ListWindowsParams::default()
        )));
        assert!(!method_may_acquire_lease(&RpcMethod::Overlay(
            OverlayParams::default()
        )));
        assert!(!method_may_acquire_lease(&RpcMethod::SetExcludedWindows(
            ExcludeWindowsParams::default()
        )));
        assert!(!method_may_acquire_lease(&RpcMethod::PolicyGet));
        assert!(!method_may_acquire_lease(&RpcMethod::PolicySet(
            PolicyConfig::default()
        )));
        assert!(!method_may_acquire_lease(&RpcMethod::Stop));
        assert!(!method_may_acquire_lease(&RpcMethod::SessionEnd));
        assert!(!method_may_acquire_lease(&RpcMethod::Resume));
        assert!(!method_may_acquire_lease(&RpcMethod::Act(ActParams {
            dry_run: true,
            ..ActParams::default()
        })));

        assert!(method_may_acquire_lease(&RpcMethod::Snapshot(
            SnapshotParams::default()
        )));
        assert!(method_may_acquire_lease(&RpcMethod::Act(
            ActParams::default()
        )));

        let released_act = RpcResult::Act(Box::new(ActResult {
            completed: 1,
            total: 1,
            stopped_early: false,
            paused_early: false,
            paused_step: None,
            dry_run: false,
            error: None,
            duration_ms: 1,
            steps: vec![],
            snapshot: None,
            diff: None,
            screenshot: None,
            released: true,
        }));
        assert!(!remote_call_holds_lease(
            &RpcMethod::Act(ActParams {
                release_after: true,
                ..ActParams::default()
            }),
            &released_act
        ));

        let held_act = RpcResult::Act(Box::new(ActResult {
            completed: 1,
            total: 1,
            stopped_early: false,
            paused_early: false,
            paused_step: None,
            dry_run: false,
            error: None,
            duration_ms: 1,
            steps: vec![],
            snapshot: None,
            diff: None,
            screenshot: None,
            released: false,
        }));
        assert!(remote_call_holds_lease(
            &RpcMethod::Act(ActParams::default()),
            &held_act
        ));
    }

    #[test]
    fn list_hosts_peer_timeout_honors_configured_connect_timeout_without_1500ms_floor() {
        assert_eq!(
            list_hosts_peer_timeout(None, false),
            Duration::from_millis(DEFAULT_CONNECT_TIMEOUT_MS + LIST_HOSTS_HTTP_READ_MARGIN_MS)
        );
        assert_eq!(
            list_hosts_peer_timeout(Some(300), false),
            Duration::from_millis(800)
        );
        assert_eq!(
            list_hosts_peer_timeout(Some(5_000), false),
            Duration::from_millis(LIST_HOSTS_HTTP_MAX_TIMEOUT_MS)
        );
        assert_eq!(
            list_hosts_peer_timeout(None, true),
            Duration::from_millis(
                DEFAULT_HTTPS_CONNECT_TIMEOUT_MS + LIST_HOSTS_HTTPS_READ_MARGIN_MS
            )
        );
        assert_eq!(
            list_hosts_peer_timeout(Some(300), true),
            Duration::from_millis(300 + LIST_HOSTS_HTTPS_READ_MARGIN_MS)
        );
        assert_eq!(
            list_hosts_peer_timeout(Some(10_000), true),
            Duration::from_millis(LIST_HOSTS_HTTPS_MAX_TIMEOUT_MS)
        );
    }

    #[test]
    fn default_rpc_timeout_preserves_baseline_for_fast_and_dry_run_rpcs() {
        use desktop_proto::{
            ActParams, FindParams, PostAction, SessionStartParams, SnapshotParams, WaitCondition,
        };

        let baseline = Duration::from_millis(DEFAULT_RPC_TIMEOUT_MS);
        assert_eq!(default_rpc_timeout(&RpcMethod::Status), baseline);
        assert_eq!(
            default_rpc_timeout(&RpcMethod::Snapshot(SnapshotParams::default())),
            baseline
        );
        assert_eq!(
            default_rpc_timeout(&RpcMethod::Screenshot(ScreenshotParams::default())),
            baseline
        );
        assert_eq!(
            default_rpc_timeout(&RpcMethod::Find(FindParams {
                query: "Save".into(),
                role: None,
                app: None,
                window_id: None,
                limit: 10,
            })),
            baseline
        );
        assert_eq!(
            default_rpc_timeout(&RpcMethod::SessionStart(SessionStartParams::default())),
            baseline
        );
        assert_eq!(
            default_rpc_timeout(&RpcMethod::Act(ActParams {
                steps: vec![
                    ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e1".into(),
                        },
                        button: desktop_proto::MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
                        confirm: false,
                    },
                    ActionStep::Key {
                        combo: "return".into(),
                        repeat: 1,
                        confirm: false,
                    },
                    ActionStep::SetText {
                        ref_id: Some("@e2".into()),
                        query: None,
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: None,
                        text: "hello".into(),
                        replace: true,
                        submit: false,
                        method: desktop_proto::TextMethod::Auto,
                        confirm: false,
                    },
                ],
                after: PostAction::None,
                ..ActParams::default()
            })),
            baseline
        );
        assert_eq!(
            default_rpc_timeout(&RpcMethod::Act(ActParams {
                steps: vec![
                    ActionStep::Wait {
                        until: WaitCondition::FocusedApp {
                            app: "Notes".into(),
                        },
                        timeout_ms: MAX_WAIT_TIMEOUT_MS,
                        confirm: false,
                    },
                    ActionStep::Sleep {
                        ms: MAX_SLEEP_MS,
                        confirm: false,
                    },
                ],
                dry_run: true,
                ..ActParams::default()
            })),
            baseline
        );
    }

    #[test]
    fn default_rpc_timeout_scales_for_wait_and_session_start() {
        use desktop_proto::{PostAction, SessionStartParams, WaitCondition, WaitParams};

        assert_eq!(
            default_rpc_timeout(&RpcMethod::Wait(WaitParams {
                condition: WaitCondition::FocusedApp {
                    app: "Notes".into(),
                },
                timeout_ms: 10_000,
                after: PostAction::None,
            })),
            Duration::from_secs(40)
        );
        assert_eq!(
            default_rpc_timeout(&RpcMethod::Wait(WaitParams {
                condition: WaitCondition::FocusedApp {
                    app: "Notes".into(),
                },
                timeout_ms: MAX_WAIT_TIMEOUT_MS + 60_000,
                after: PostAction::None,
            })),
            Duration::from_millis(DEFAULT_RPC_TIMEOUT_MS + MAX_WAIT_TIMEOUT_MS)
        );

        assert_eq!(
            default_rpc_timeout(&RpcMethod::SessionStart(SessionStartParams {
                wait_for_lease_ms: Some(8_000),
                ..SessionStartParams::default()
            })),
            Duration::from_secs(38)
        );
        assert_eq!(
            default_rpc_timeout(&RpcMethod::SessionStart(SessionStartParams {
                wait_for_lease_ms: Some(MAX_WAIT_TIMEOUT_MS + 60_000),
                ..SessionStartParams::default()
            })),
            Duration::from_millis(DEFAULT_RPC_TIMEOUT_MS + MAX_WAIT_TIMEOUT_MS)
        );
    }

    #[test]
    fn default_rpc_timeout_sums_act_step_budgets_and_clamps_to_ceiling() {
        use desktop_proto::{ActParams, ScrollDirection, WaitCondition};

        let multi = RpcMethod::Act(ActParams {
            steps: vec![
                ActionStep::Wait {
                    until: WaitCondition::FocusedApp {
                        app: "Notes".into(),
                    },
                    timeout_ms: 15_000,
                    confirm: false,
                },
                ActionStep::Sleep {
                    ms: 5_000,
                    confirm: false,
                },
                // Over-limit sleep clamps to MAX_SLEEP_MS (5_000 ms).
                ActionStep::Sleep {
                    ms: 20_000,
                    confirm: false,
                },
                ActionStep::Click {
                    target: Target::Query {
                        query: "Save".into(),
                        role: Some("button".into()),
                        app: None,
                        window_id: None,
                        timeout_ms: None, // DEFAULT_QUERY_TARGET_TIMEOUT_MS (3_000 ms)
                    },
                    button: desktop_proto::MouseButton::Left,
                    count: 1,
                    modifiers: vec![],
                    mode: desktop_proto::ClickMode::Auto,
                    confirm: false,
                },
                ActionStep::Hover {
                    target: Target::Query {
                        query: "Menu".into(),
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: Some(7_000),
                    },
                    confirm: false,
                },
                ActionStep::Scroll {
                    target: Target::Query {
                        query: "Feed".into(),
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: Some(4_000),
                    },
                    direction: ScrollDirection::Down,
                    amount: 3,
                    confirm: false,
                },
                ActionStep::Drag {
                    from: Target::Query {
                        query: "Card".into(),
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: None, // 3_000 ms
                    },
                    to: Target::Query {
                        query: "Done".into(),
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: Some(6_000),
                    },
                    modifiers: vec![],
                    confirm: false,
                },
                ActionStep::SetText {
                    ref_id: None,
                    query: Some("Search".into()),
                    role: None,
                    app: None,
                    window_id: None,
                    timeout_ms: None, // 3_000 ms
                    text: "abc".into(),
                    replace: false,
                    submit: false,
                    method: desktop_proto::TextMethod::Auto,
                    confirm: false,
                },
                ActionStep::SetText {
                    ref_id: None,
                    query: Some("Note".into()),
                    role: None,
                    app: None,
                    window_id: None,
                    timeout_ms: Some(9_000),
                    text: "xyz".into(),
                    replace: true,
                    submit: false,
                    method: desktop_proto::TextMethod::Auto,
                    confirm: false,
                },
            ],
            ..ActParams::default()
        });
        // 30_000 + (15 + 5 + 5 + 3 + 7 + 4 + 3 + 6 + 3 + 9) * 1_000 = 90_000 ms
        assert_eq!(default_rpc_timeout(&multi), Duration::from_secs(90));

        let huge = RpcMethod::Act(ActParams {
            steps: (0..25)
                .map(|_| ActionStep::Wait {
                    until: WaitCondition::FocusedApp {
                        app: "Notes".into(),
                    },
                    timeout_ms: MAX_WAIT_TIMEOUT_MS,
                    confirm: false,
                })
                .collect(),
            ..ActParams::default()
        });
        assert_eq!(
            default_rpc_timeout(&huge),
            Duration::from_millis(MAX_RPC_TIMEOUT_MS)
        );
    }

    async fn spawn_stalling_http_server(
        partial_response: Option<String>,
    ) -> (std::net::SocketAddr, tokio::sync::oneshot::Sender<()>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, mut rx) = tokio::sync::oneshot::channel::<()>();

        tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut buf = [0u8; 4096];
            let _ = tokio::time::timeout(Duration::from_millis(200), stream.read(&mut buf)).await;
            if let Some(resp) = partial_response {
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.flush().await;
            }
            let _ = (&mut rx).await;
            drop(stream);
        });

        (addr, tx)
    }

    fn peer_for_addr(addr: std::net::SocketAddr) -> PeerHostConfig {
        PeerHostConfig {
            addr: addr.to_string(),
            token: Some("test-token".into()),
            token_file: None,
            connect_timeout_ms: Some(1_000),
        }
    }

    #[tokio::test]
    async fn call_peer_http_send_timeout_returns_timeout_and_tracks_remote_lease() {
        use desktop_proto::SnapshotParams;

        let (addr, shutdown) = spawn_stalling_http_server(None).await;
        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer = peer_for_addr(addr);

        let err = client
            .call_peer(
                "peer",
                &peer,
                RpcMethod::Snapshot(SnapshotParams::default()),
                Some(Duration::from_millis(100)),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(
            err.message.contains("remote RPC to host"),
            "unexpected send timeout message: {}",
            err.message
        );
        assert_eq!(err.next.as_deref(), Some(REMOTE_TIMEOUT_NEXT_HINT));
        assert!(
            client.remote_leases.lock().await.contains("peer"),
            "may-acquire RPC send timeout must record remote_leases for disconnect cleanup"
        );
        let _ = shutdown.send(());

        // Non-lease RPC timeout returns Timeout without polluting remote_leases.
        let (addr2, shutdown2) = spawn_stalling_http_server(None).await;
        let client2 = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer2 = peer_for_addr(addr2);
        let err2 = client2
            .call_peer(
                "peer",
                &peer2,
                RpcMethod::Status,
                Some(Duration::from_millis(100)),
            )
            .await
            .unwrap_err();
        assert_eq!(err2.code, ErrorCode::Timeout);
        assert!(!client2.remote_leases.lock().await.contains("peer"));
        let _ = shutdown2.send(());
    }

    #[tokio::test]
    async fn call_peer_http_body_read_timeout_returns_timeout_and_tracks_remote_lease() {
        use desktop_proto::SnapshotParams;

        let partial = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n{\"id\":1".to_string();
        let (addr, shutdown) = spawn_stalling_http_server(Some(partial)).await;
        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer = peer_for_addr(addr);

        let err = client
            .call_peer(
                "peer",
                &peer,
                RpcMethod::Snapshot(SnapshotParams::default()),
                Some(Duration::from_millis(250)),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(
            err.message.contains("reading RPC response body"),
            "expected body read timeout, got: {}",
            err.message
        );
        assert_eq!(err.next.as_deref(), Some(REMOTE_TIMEOUT_NEXT_HINT));
        assert!(
            client.remote_leases.lock().await.contains("peer"),
            "body read timeout on may-acquire RPC must record remote_leases"
        );
        let _ = shutdown.send(());
    }

    #[tokio::test]
    async fn call_peer_screenshot_binary_timeouts_return_timeout_and_track_remote_lease() {
        use desktop_proto::Rect;

        let tmp = TempDir::new().unwrap();

        // 1. Send timeout before headers arrive on `/v1/screenshot`.
        let (addr1, shutdown1) = spawn_stalling_http_server(None).await;
        let client1 = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let err1 = client1
            .call_peer(
                "peer",
                &peer_for_addr(addr1),
                RpcMethod::Screenshot(ScreenshotParams::default()),
                Some(Duration::from_millis(100)),
            )
            .await
            .unwrap_err();
        assert_eq!(err1.code, ErrorCode::Timeout);
        assert!(
            err1.message.contains("remote RPC to host"),
            "unexpected screenshot send timeout message: {}",
            err1.message
        );
        assert_eq!(err1.next.as_deref(), Some(REMOTE_TIMEOUT_NEXT_HINT));
        assert!(client1.remote_leases.lock().await.contains("peer"));
        let _ = shutdown1.send(());

        // 2. Body read timeout after 200 OK + valid `x-desktop-meta` header on `/v1/screenshot`.
        let meta = ScreenshotResult {
            snapshot_id: None,
            width: 100,
            height: 100,
            display_bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: 100.0,
            },
            mime_type: "image/jpeg".into(),
            hash: "abc".into(),
            unchanged: false,
            data_base64: None,
            annotated_refs: vec![],
            warnings: vec![],
        };
        let meta_json = serde_json::to_string(&meta).unwrap();
        let partial = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\n{META_HEADER}: {meta_json}\r\nContent-Length: 4096\r\n\r\npartial"
        );
        let (addr2, shutdown2) = spawn_stalling_http_server(Some(partial)).await;
        let client2 = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let err2 = client2
            .call_peer(
                "peer",
                &peer_for_addr(addr2),
                RpcMethod::Screenshot(ScreenshotParams::default()),
                Some(Duration::from_millis(250)),
            )
            .await
            .unwrap_err();
        assert_eq!(err2.code, ErrorCode::Timeout);
        assert!(
            err2.message.contains("reading binary screenshot body"),
            "expected binary screenshot body timeout, got: {}",
            err2.message
        );
        assert_eq!(err2.next.as_deref(), Some(REMOTE_TIMEOUT_NEXT_HINT));
        assert!(client2.remote_leases.lock().await.contains("peer"));
        let _ = shutdown2.send(());
    }

    #[tokio::test]
    async fn call_peer_connect_refused_stays_backend_error_without_lease() {
        use desktop_proto::SnapshotParams;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = listener.local_addr().unwrap();
        drop(listener);

        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer = peer_for_addr(closed_addr);

        for method in [
            RpcMethod::Snapshot(SnapshotParams::default()),
            RpcMethod::Screenshot(ScreenshotParams::default()),
        ] {
            let err = client
                .call_peer("peer", &peer, method, Some(Duration::from_millis(500)))
                .await
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::BackendError);
            assert!(err.message.contains("could not reach host"));
            assert!(
                err.next
                    .as_deref()
                    .is_some_and(|n| n.contains("Verify the peer machine is awake"))
            );
            assert!(!client.remote_leases.lock().await.contains("peer"));
        }
    }

    fn mock_host_status() -> desktop_proto::HostStatus {
        desktop_proto::HostStatus {
            host: "test-host".into(),
            os: "macos".into(),
            version: "0.1.0".into(),
            screen_state: desktop_proto::ScreenState::Unlocked,
            permissions: desktop_proto::PermissionsStatus {
                accessibility: true,
                screen_recording: true,
            },
            policy_mode: desktop_proto::PolicyMode::Open,
            active_lease: None,
            displays: 1,
            isolated_sessions: vec![],
        }
    }

    fn mock_act_result(dry_run: bool) -> desktop_proto::ActResult {
        desktop_proto::ActResult {
            completed: 1,
            total: 1,
            stopped_early: false,
            paused_early: false,
            paused_step: None,
            dry_run,
            error: None,
            duration_ms: 1,
            steps: vec![],
            snapshot: None,
            diff: None,
            screenshot: None,
            released: false,
        }
    }

    fn mock_ok_result_for_method(method: &RpcMethod) -> RpcResult {
        match method {
            RpcMethod::Status | RpcMethod::RequestPermissions => {
                RpcResult::Status(mock_host_status())
            }
            RpcMethod::ListWindows(_) => RpcResult::Windows {
                displays: vec![],
                windows: vec![],
            },
            RpcMethod::Snapshot(_) => RpcResult::Snapshot(Box::new(desktop_proto::Snapshot {
                snapshot_id: "s1".into(),
                app: desktop_proto::AppInfo {
                    name: "Notes".into(),
                    bundle_id: None,
                    pid: None,
                    path: None,
                    running: true,
                },
                window_id: Some(1),
                window_title: Some("Notes".into()),
                window_bounds: Some(desktop_proto::Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 800.0,
                    height: 600.0,
                }),
                truncated: false,
                total_nodes: 1,
                emitted_nodes: 1,
                elapsed_ms: 1,
                root: desktop_proto::UiNode {
                    ref_id: "@e1".into(),
                    role: "window".into(),
                    subrole: None,
                    title: Some("Notes".into()),
                    label: None,
                    value: None,
                    bounds: None,
                    enabled: true,
                    focused: true,
                    selected: false,
                    actions: vec![],
                    children: vec![],
                },
            })),
            RpcMethod::Find(_) => RpcResult::Find {
                snapshot_id: "s1".into(),
                matches: vec![],
            },
            RpcMethod::Screenshot(_) => {
                RpcResult::Screenshot(Box::new(desktop_proto::ScreenshotResult {
                    snapshot_id: None,
                    width: 100,
                    height: 100,
                    display_bounds: desktop_proto::Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 100.0,
                        height: 100.0,
                    },
                    mime_type: "image/jpeg".into(),
                    hash: "h1".into(),
                    unchanged: true,
                    data_base64: None,
                    annotated_refs: vec![],
                    warnings: vec![],
                }))
            }
            RpcMethod::ReadText(_) => RpcResult::ReadText(desktop_proto::ReadTextResult {
                text: "hello".into(),
                source: "value".into(),
            }),
            RpcMethod::PolicyGet => RpcResult::Policy(desktop_proto::PolicyConfig::default()),
            RpcMethod::Act(params) => RpcResult::Act(Box::new(mock_act_result(params.dry_run))),
            _ => RpcResult::Status(mock_host_status()),
        }
    }

    async fn read_uds_request(
        reader: &mut BufReader<tokio::net::unix::OwnedReadHalf>,
    ) -> Option<RpcRequest> {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await.unwrap();
        if n == 0 {
            return None;
        }
        Some(serde_json::from_str(&line).unwrap())
    }

    async fn write_uds_response(writer: &mut tokio::net::unix::OwnedWriteHalf, resp: &RpcResponse) {
        let mut bytes = serde_json::to_vec(resp).unwrap();
        bytes.push(b'\n');
        writer.write_all(&bytes).await.unwrap();
        writer.flush().await.unwrap();
    }

    #[test]
    fn uds_retry_classification_covers_all_methods() {
        use desktop_proto::{
            ActParams, CancelSecretPromptParams, ExcludeWindowsParams, FindParams,
            ListWindowsParams, MenuParams, OverlayParams, PolicyConfig, ReadTextParams,
            RequestSecretPromptParams, SessionStartParams, SnapshotParams, StreamParams,
            WaitCondition, WaitParams,
        };

        assert!(method_is_idempotent_for_uds_retry(&RpcMethod::Status));
        assert!(method_is_idempotent_for_uds_retry(
            &RpcMethod::RequestPermissions
        ));
        assert!(method_is_idempotent_for_uds_retry(&RpcMethod::ListWindows(
            ListWindowsParams::default()
        )));
        assert!(method_is_idempotent_for_uds_retry(&RpcMethod::Snapshot(
            SnapshotParams::default()
        )));
        assert!(method_is_idempotent_for_uds_retry(&RpcMethod::Find(
            FindParams {
                query: "Save".into(),
                role: None,
                app: None,
                window_id: None,
                limit: 10,
            }
        )));
        assert!(method_is_idempotent_for_uds_retry(&RpcMethod::Screenshot(
            ScreenshotParams::default()
        )));
        assert!(method_is_idempotent_for_uds_retry(&RpcMethod::ReadText(
            ReadTextParams::default()
        )));
        assert!(method_is_idempotent_for_uds_retry(&RpcMethod::PolicyGet));
        assert!(method_is_idempotent_for_uds_retry(&RpcMethod::Act(
            ActParams {
                dry_run: true,
                ..ActParams::default()
            }
        )));

        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::Act(
            ActParams {
                dry_run: false,
                ..ActParams::default()
            }
        )));
        assert!(!method_is_idempotent_for_uds_retry(
            &RpcMethod::SessionStart(SessionStartParams::default())
        ));
        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::SessionEnd));
        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::Menu(
            MenuParams {
                app: "Notes".into(),
                path: vec!["File".into(), "New Note".into()],
            }
        )));
        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::Wait(
            WaitParams {
                condition: WaitCondition::FocusedApp {
                    app: "Notes".into(),
                },
                timeout_ms: 1_000,
                after: desktop_proto::PostAction::None,
            }
        )));
        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::Overlay(
            OverlayParams::default()
        )));
        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::Stop));
        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::Resume));
        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::PolicySet(
            PolicyConfig::default()
        )));
        assert!(!method_is_idempotent_for_uds_retry(&RpcMethod::Stream(
            StreamParams::default()
        )));
        assert!(!method_is_idempotent_for_uds_retry(
            &RpcMethod::SetExcludedWindows(ExcludeWindowsParams::default())
        ));
        assert!(!method_is_idempotent_for_uds_retry(
            &RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                request_id: "req-1".into(),
                label: "API key".into(),
                reason: "Needed for test".into(),
                fields: vec![],
                url: None,
                agent_id: "test-agent".into(),
                expires_at: chrono::Utc::now() + chrono::Duration::minutes(5),
            })
        ));
        assert!(!method_is_idempotent_for_uds_retry(
            &RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
                request_id: "req-1".into(),
            })
        ));
    }

    #[tokio::test]
    async fn send_on_distinguishes_pre_send_write_from_post_send_errors() {
        let req = RpcRequest {
            id: 1,
            session_id: None,
            caller: Some("test-agent".into()),
            method: RpcMethod::Status,
        };

        // 1. Peer already closed before write -> SendOnError::Write.
        let (client_stream, server_stream) = UnixStream::pair().unwrap();
        drop(server_stream);
        let (r, w) = client_stream.into_split();
        let mut conn = Conn {
            reader: BufReader::new(r),
            writer: w,
        };
        let err = send_on(&mut conn, &req).await.unwrap_err();
        assert!(
            matches!(err, SendOnError::Write(_)),
            "expected pre-send Write error, got: {err:?}"
        );

        // 2. Peer reads request then closes without replying -> SendOnError::PostSend.
        let (client_stream, server_stream) = UnixStream::pair().unwrap();
        let server = tokio::spawn(async move {
            let (sr, _sw) = server_stream.into_split();
            let mut reader = BufReader::new(sr);
            let received = read_uds_request(&mut reader).await.unwrap();
            assert_eq!(received.id, 1);
            // Drop both halves without writing a response.
        });
        let (r, w) = client_stream.into_split();
        let mut conn = Conn {
            reader: BufReader::new(r),
            writer: w,
        };
        let err = send_on(&mut conn, &req).await.unwrap_err();
        server.await.unwrap();
        assert!(
            matches!(err, SendOnError::PostSend(_)),
            "expected post-send EOF error, got: {err:?}"
        );

        // 3. Peer reads request then replies with malformed JSON -> SendOnError::PostSend.
        let (client_stream, server_stream) = UnixStream::pair().unwrap();
        let server = tokio::spawn(async move {
            let (sr, mut sw) = server_stream.into_split();
            let mut reader = BufReader::new(sr);
            let _ = read_uds_request(&mut reader).await.unwrap();
            sw.write_all(b"not-valid-json\n").await.unwrap();
            sw.flush().await.unwrap();
        });
        let (r, w) = client_stream.into_split();
        let mut conn = Conn {
            reader: BufReader::new(r),
            writer: w,
        };
        let err = send_on(&mut conn, &req).await.unwrap_err();
        server.await.unwrap();
        assert!(
            matches!(err, SendOnError::PostSend(_)),
            "expected post-send decode error, got: {err:?}"
        );
    }

    #[tokio::test]
    async fn call_local_probes_idle_closed_pooled_socket_before_mutating_act() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use desktop_proto::ActParams;
        use tokio::net::UnixListener;

        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("d.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let accepted = Arc::new(AtomicUsize::new(0));
        let act_count = Arc::new(AtomicUsize::new(0));
        let accepted_srv = Arc::clone(&accepted);
        let act_srv = Arc::clone(&act_count);
        let (closed_tx, closed_rx) = tokio::sync::oneshot::channel::<()>();
        let (warm_done_tx, warm_done_rx) = tokio::sync::oneshot::channel::<()>();

        let server = tokio::spawn(async move {
            // Connection 1: serve Status, wait for client to finish warming the pool, then close.
            let (s1, _) = listener.accept().await.unwrap();
            accepted_srv.fetch_add(1, Ordering::SeqCst);
            let (r1, mut w1) = s1.into_split();
            let mut reader1 = BufReader::new(r1);
            let req1 = read_uds_request(&mut reader1).await.unwrap();
            assert!(matches!(req1.method, RpcMethod::Status));
            write_uds_response(
                &mut w1,
                &RpcResponse::ok(req1.id, RpcResult::Status(mock_host_status())),
            )
            .await;
            let _ = warm_done_rx.await;
            drop(reader1);
            drop(w1);
            let _ = closed_tx.send(());

            // Connection 2: receive the mutating Act exactly once and succeed.
            let (s2, _) = listener.accept().await.unwrap();
            accepted_srv.fetch_add(1, Ordering::SeqCst);
            let (r2, mut w2) = s2.into_split();
            let mut reader2 = BufReader::new(r2);
            let req2 = read_uds_request(&mut reader2).await.unwrap();
            assert!(matches!(req2.method, RpcMethod::Act(ref p) if !p.dry_run));
            act_srv.fetch_add(1, Ordering::SeqCst);
            write_uds_response(
                &mut w2,
                &RpcResponse::ok(req2.id, RpcResult::Act(Box::new(mock_act_result(false)))),
            )
            .await;
        });

        let client = DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
        let status = client.call_local(RpcMethod::Status).await.unwrap();
        assert!(matches!(status, RpcResult::Status(_)));
        let _ = warm_done_tx.send(());
        let _ = closed_rx.await;

        let act = client
            .call_local(RpcMethod::Act(ActParams::default()))
            .await
            .unwrap();
        assert!(matches!(act, RpcResult::Act(_)));

        server.await.unwrap();
        assert_eq!(accepted.load(Ordering::SeqCst), 2);
        assert_eq!(act_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn call_local_probes_idle_desynced_pooled_socket_with_stray_bytes_before_mutating_act() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use desktop_proto::ActParams;
        use tokio::net::UnixListener;

        for buffered_with_response in [true, false] {
            let tmp = TempDir::new().unwrap();
            let sock = tmp.path().join("d.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let accepted = Arc::new(AtomicUsize::new(0));
            let act_count = Arc::new(AtomicUsize::new(0));
            let accepted_srv = Arc::clone(&accepted);
            let act_srv = Arc::clone(&act_count);
            let (warm_done_tx, warm_done_rx) = tokio::sync::oneshot::channel::<()>();
            let (stray_written_tx, stray_written_rx) = tokio::sync::oneshot::channel::<()>();

            let server = tokio::spawn(async move {
                let (s1, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r1, mut w1) = s1.into_split();
                let mut reader1 = BufReader::new(r1);
                let req1 = read_uds_request(&mut reader1).await.unwrap();
                let mut bytes = serde_json::to_vec(&RpcResponse::ok(
                    req1.id,
                    RpcResult::Status(mock_host_status()),
                ))
                .unwrap();
                bytes.push(b'\n');
                if buffered_with_response {
                    // Append stray bytes in the same write so they sit inside BufReader::buffer().
                    bytes.extend_from_slice(b"{\"id\":999}\n");
                    w1.write_all(&bytes).await.unwrap();
                    w1.flush().await.unwrap();
                    let _ = stray_written_tx.send(());
                    let _ = warm_done_rx.await;
                } else {
                    w1.write_all(&bytes).await.unwrap();
                    w1.flush().await.unwrap();
                    let _ = warm_done_rx.await;
                    // Write stray unread data while the pooled socket is idle (BufReader buffer empty).
                    w1.write_all(b"!").await.unwrap();
                    w1.flush().await.unwrap();
                    let _ = stray_written_tx.send(());
                }

                // Connection 1 must NOT receive the mutating Act; client must drop it and open conn 2.
                let (s2, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r2, mut w2) = s2.into_split();
                let mut reader2 = BufReader::new(r2);
                let req2 = read_uds_request(&mut reader2).await.unwrap();
                assert!(matches!(req2.method, RpcMethod::Act(ref p) if !p.dry_run));
                act_srv.fetch_add(1, Ordering::SeqCst);
                write_uds_response(
                    &mut w2,
                    &RpcResponse::ok(req2.id, RpcResult::Act(Box::new(mock_act_result(false)))),
                )
                .await;

                // Confirm conn 1 saw EOF with zero additional requests written.
                assert!(read_uds_request(&mut reader1).await.is_none());
            });

            let client = DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
            client.call_local(RpcMethod::Status).await.unwrap();
            let _ = warm_done_tx.send(());
            let _ = stray_written_rx.await;

            let act = client
                .call_local(RpcMethod::Act(ActParams::default()))
                .await
                .unwrap();
            assert!(matches!(act, RpcResult::Act(_)));

            server.await.unwrap();
            assert_eq!(
                accepted.load(Ordering::SeqCst),
                2,
                "buffered_with_response={buffered_with_response}"
            );
            assert_eq!(
                act_count.load(Ordering::SeqCst),
                1,
                "buffered_with_response={buffered_with_response}"
            );
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum PostSendFault {
        CloseAfterRequest,
        MalformedJson,
        MismatchedId,
    }

    #[tokio::test]
    async fn call_local_never_retries_post_send_errors_for_mutating_rpcs() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use desktop_proto::{
            ActParams, MenuParams, PolicyConfig, RequestSecretPromptParams, SessionStartParams,
        };
        use tokio::net::UnixListener;

        let mutating_methods = [
            RpcMethod::Act(ActParams::default()),
            RpcMethod::Menu(MenuParams {
                app: "Notes".into(),
                path: vec!["File".into(), "New Note".into()],
            }),
            RpcMethod::SessionStart(SessionStartParams::default()),
            RpcMethod::PolicySet(PolicyConfig::default()),
            RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                request_id: "req-1".into(),
                label: "Token".into(),
                reason: "Unit test".into(),
                fields: vec![],
                url: None,
                agent_id: "test-agent".into(),
                expires_at: chrono::Utc::now() + chrono::Duration::minutes(5),
            }),
        ];

        for method in mutating_methods {
            for fault in [
                PostSendFault::CloseAfterRequest,
                PostSendFault::MalformedJson,
                PostSendFault::MismatchedId,
            ] {
                let tmp = TempDir::new().unwrap();
                let sock = tmp.path().join("d.sock");
                let listener = UnixListener::bind(&sock).unwrap();

                let accepted = Arc::new(AtomicUsize::new(0));
                let mutating_received = Arc::new(AtomicUsize::new(0));
                let accepted_srv = Arc::clone(&accepted);
                let mutating_srv = Arc::clone(&mutating_received);
                let (done_tx, mut done_rx) = tokio::sync::oneshot::channel::<()>();

                let server = tokio::spawn(async move {
                    let (s1, _) = listener.accept().await.unwrap();
                    accepted_srv.fetch_add(1, Ordering::SeqCst);
                    let (r1, mut w1) = s1.into_split();
                    let mut reader1 = BufReader::new(r1);

                    // Warm pool with Status.
                    let req1 = read_uds_request(&mut reader1).await.unwrap();
                    assert!(matches!(req1.method, RpcMethod::Status));
                    write_uds_response(
                        &mut w1,
                        &RpcResponse::ok(req1.id, RpcResult::Status(mock_host_status())),
                    )
                    .await;

                    // Receive mutating request and trigger post-send failure.
                    let req2 = read_uds_request(&mut reader1).await.unwrap();
                    mutating_srv.fetch_add(1, Ordering::SeqCst);
                    match fault {
                        PostSendFault::CloseAfterRequest => {
                            drop(reader1);
                            drop(w1);
                        }
                        PostSendFault::MalformedJson => {
                            w1.write_all(b"{corrupt-json\n").await.unwrap();
                            w1.flush().await.unwrap();
                        }
                        PostSendFault::MismatchedId => {
                            write_uds_response(
                                &mut w1,
                                &RpcResponse::ok(
                                    req2.id + 999,
                                    RpcResult::Status(mock_host_status()),
                                ),
                            )
                            .await;
                        }
                    }

                    // Keep listener alive until client returns so any buggy retry would be observed.
                    tokio::select! {
                        res = listener.accept() => {
                            if res.is_ok() {
                                accepted_srv.fetch_add(1, Ordering::SeqCst);
                            }
                        }
                        _ = &mut done_rx => {}
                    }
                });

                let client =
                    DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
                client.call_local(RpcMethod::Status).await.unwrap();

                let err = client.call_local(method.clone()).await.unwrap_err();
                let _ = done_tx.send(());
                server.await.unwrap();

                assert_eq!(
                    accepted.load(Ordering::SeqCst),
                    1,
                    "mutating RPC {method:?} must never open a second UDS connection on {fault:?}"
                );
                assert_eq!(
                    mutating_received.load(Ordering::SeqCst),
                    1,
                    "mutating RPC {method:?} must be sent exactly once on {fault:?}"
                );
                assert_eq!(
                    err.next.as_deref(),
                    Some(LOCAL_POST_SEND_MUTATING_NEXT_HINT),
                    "expected post-send guidance hint for {method:?} on {fault:?}"
                );
                assert!(
                    client.conn.lock().await.is_none(),
                    "failed UDS socket must be dropped from pool"
                );
            }
        }
    }

    #[tokio::test]
    async fn call_local_never_retries_on_freshly_opened_uds_socket() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use desktop_proto::ActParams;
        use tokio::net::UnixListener;

        for method in [RpcMethod::Status, RpcMethod::Act(ActParams::default())] {
            for fault in [
                PostSendFault::CloseAfterRequest,
                PostSendFault::MalformedJson,
                PostSendFault::MismatchedId,
            ] {
                let tmp = TempDir::new().unwrap();
                let sock = tmp.path().join("d.sock");
                let listener = UnixListener::bind(&sock).unwrap();

                let accepted = Arc::new(AtomicUsize::new(0));
                let received = Arc::new(AtomicUsize::new(0));
                let accepted_srv = Arc::clone(&accepted);
                let received_srv = Arc::clone(&received);
                let (done_tx, mut done_rx) = tokio::sync::oneshot::channel::<()>();

                let server = tokio::spawn(async move {
                    let (s1, _) = listener.accept().await.unwrap();
                    accepted_srv.fetch_add(1, Ordering::SeqCst);
                    let (r1, mut w1) = s1.into_split();
                    let mut reader1 = BufReader::new(r1);
                    let req = read_uds_request(&mut reader1).await.unwrap();
                    received_srv.fetch_add(1, Ordering::SeqCst);
                    match fault {
                        PostSendFault::CloseAfterRequest => {
                            drop(reader1);
                            drop(w1);
                        }
                        PostSendFault::MalformedJson => {
                            w1.write_all(b"not-json\n").await.unwrap();
                            w1.flush().await.unwrap();
                        }
                        PostSendFault::MismatchedId => {
                            write_uds_response(
                                &mut w1,
                                &RpcResponse::ok(
                                    req.id + 42,
                                    RpcResult::Status(mock_host_status()),
                                ),
                            )
                            .await;
                        }
                    }

                    tokio::select! {
                        res = listener.accept() => {
                            if res.is_ok() {
                                accepted_srv.fetch_add(1, Ordering::SeqCst);
                            }
                        }
                        _ = &mut done_rx => {}
                    }
                });

                let client =
                    DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
                let err = client.call_local(method.clone()).await.unwrap_err();
                let _ = done_tx.send(());
                server.await.unwrap();

                assert_eq!(
                    accepted.load(Ordering::SeqCst),
                    1,
                    "fresh socket must never retry {method:?} on {fault:?}"
                );
                assert_eq!(received.load(Ordering::SeqCst), 1);
                if matches!(method, RpcMethod::Act(_)) {
                    assert_eq!(
                        err.next.as_deref(),
                        Some(LOCAL_POST_SEND_MUTATING_NEXT_HINT)
                    );
                }
                assert!(client.conn.lock().await.is_none());
            }
        }
    }

    #[tokio::test]
    async fn call_local_recovers_stale_pooled_socket_for_read_only_idempotent_rpcs() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use desktop_proto::{
            ActParams, FindParams, ListWindowsParams, ReadTextParams, SnapshotParams,
        };
        use tokio::net::UnixListener;

        let idempotent_cases: Vec<(RpcMethod, PostSendFault)> = vec![
            (RpcMethod::Status, PostSendFault::CloseAfterRequest),
            (RpcMethod::Status, PostSendFault::MismatchedId),
            (
                RpcMethod::ListWindows(ListWindowsParams::default()),
                PostSendFault::CloseAfterRequest,
            ),
            (
                RpcMethod::Snapshot(SnapshotParams::default()),
                PostSendFault::CloseAfterRequest,
            ),
            (
                RpcMethod::Find(FindParams {
                    query: "Save".into(),
                    role: None,
                    app: None,
                    window_id: None,
                    limit: 5,
                }),
                PostSendFault::CloseAfterRequest,
            ),
            (
                RpcMethod::Screenshot(ScreenshotParams::default()),
                PostSendFault::CloseAfterRequest,
            ),
            (
                RpcMethod::ReadText(ReadTextParams::default()),
                PostSendFault::CloseAfterRequest,
            ),
            (RpcMethod::PolicyGet, PostSendFault::CloseAfterRequest),
            (
                RpcMethod::RequestPermissions,
                PostSendFault::CloseAfterRequest,
            ),
            (
                RpcMethod::Act(ActParams {
                    dry_run: true,
                    ..ActParams::default()
                }),
                PostSendFault::CloseAfterRequest,
            ),
        ];

        for (method, fault) in idempotent_cases {
            let tmp = TempDir::new().unwrap();
            let sock = tmp.path().join("d.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let accepted = Arc::new(AtomicUsize::new(0));
            let accepted_srv = Arc::clone(&accepted);

            let server = tokio::spawn(async move {
                // Connection 1: serve warm Status, then fault on the second request.
                let (s1, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r1, mut w1) = s1.into_split();
                let mut reader1 = BufReader::new(r1);
                let req1 = read_uds_request(&mut reader1).await.unwrap();
                write_uds_response(
                    &mut w1,
                    &RpcResponse::ok(req1.id, RpcResult::Status(mock_host_status())),
                )
                .await;

                let req2 = read_uds_request(&mut reader1).await.unwrap();
                match fault {
                    PostSendFault::CloseAfterRequest => {
                        drop(reader1);
                        drop(w1);
                    }
                    PostSendFault::MalformedJson => {
                        w1.write_all(b"bad\n").await.unwrap();
                        w1.flush().await.unwrap();
                    }
                    PostSendFault::MismatchedId => {
                        write_uds_response(
                            &mut w1,
                            &RpcResponse::ok(req2.id + 77, RpcResult::Status(mock_host_status())),
                        )
                        .await;
                    }
                }

                // Connection 2: receive retried idempotent request and reply normally.
                let (s2, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r2, mut w2) = s2.into_split();
                let mut reader2 = BufReader::new(r2);
                let retry_req = read_uds_request(&mut reader2).await.unwrap();
                assert_eq!(retry_req.id, req2.id);
                let ok = mock_ok_result_for_method(&retry_req.method);
                write_uds_response(&mut w2, &RpcResponse::ok(retry_req.id, ok)).await;
            });

            let client = DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
            client.call_local(RpcMethod::Status).await.unwrap();

            let res = client.call_local(method.clone()).await.unwrap();
            server.await.unwrap();

            assert_eq!(
                accepted.load(Ordering::SeqCst),
                2,
                "idempotent RPC {method:?} should recover via reconnect on {fault:?}"
            );
            assert!(
                client.conn.lock().await.is_some(),
                "healthy reconnected socket should stay pooled after {method:?}"
            );
            assert_eq!(res, mock_ok_result_for_method(&method));
        }
    }

    #[tokio::test]
    async fn call_local_retries_pre_send_write_failure_on_reused_socket_for_mutating_act() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use desktop_proto::ActParams;
        use tokio::net::UnixListener;

        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("d.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let accepted = Arc::new(AtomicUsize::new(0));
        let act_count = Arc::new(AtomicUsize::new(0));
        let accepted_srv = Arc::clone(&accepted);
        let act_srv = Arc::clone(&act_count);

        let server = tokio::spawn(async move {
            // Connection 1: serve warm Status and stay open while client shuts down its write
            // half (so the idle read probe sees WouldBlock, while write_all fails with EPIPE).
            let (s1, _) = listener.accept().await.unwrap();
            accepted_srv.fetch_add(1, Ordering::SeqCst);
            let (r1, mut w1) = s1.into_split();
            let mut reader1 = BufReader::new(r1);
            let req1 = read_uds_request(&mut reader1).await.unwrap();
            write_uds_response(
                &mut w1,
                &RpcResponse::ok(req1.id, RpcResult::Status(mock_host_status())),
            )
            .await;

            // Connection 2: receive the mutating Act once and succeed.
            let (s2, _) = listener.accept().await.unwrap();
            accepted_srv.fetch_add(1, Ordering::SeqCst);
            let (r2, mut w2) = s2.into_split();
            let mut reader2 = BufReader::new(r2);
            let req2 = read_uds_request(&mut reader2).await.unwrap();
            assert!(matches!(req2.method, RpcMethod::Act(ref p) if !p.dry_run));
            act_srv.fetch_add(1, Ordering::SeqCst);
            write_uds_response(
                &mut w2,
                &RpcResponse::ok(req2.id, RpcResult::Act(Box::new(mock_act_result(false)))),
            )
            .await;

            // Confirm connection 1 never received any Act bytes before EOF.
            assert!(read_uds_request(&mut reader1).await.is_none());
            drop(w1);
        });

        let client = DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
        client.call_local(RpcMethod::Status).await.unwrap();
        // Shut down only the client's write half so `is_idle_uds_conn_alive` still sees WouldBlock
        // on the read half, deterministically triggering a pre-send `SendOnError::Write` on reuse.
        client
            .conn
            .lock()
            .await
            .as_mut()
            .unwrap()
            .writer
            .shutdown()
            .await
            .unwrap();

        let act = client
            .call_local(RpcMethod::Act(ActParams::default()))
            .await
            .unwrap();
        assert!(matches!(act, RpcResult::Act(_)));

        server.await.unwrap();
        assert_eq!(accepted.load(Ordering::SeqCst), 2);
        assert_eq!(act_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn default_rpc_timeout_scales_request_secret_prompt_to_expires_at_plus_grace() {
        use desktop_proto::RequestSecretPromptParams;

        let now = DateTime::<Utc>::from_timestamp(1_700_000_000, 0).unwrap();
        let make_prompt = |delta: chrono::Duration| {
            RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                request_id: "req-timeout".into(),
                label: "API key".into(),
                reason: "Unit test".into(),
                fields: vec![],
                url: None,
                agent_id: "test-agent".into(),
                expires_at: now + delta,
            })
        };

        let baseline = Duration::from_millis(DEFAULT_RPC_TIMEOUT_MS);
        let grace = Duration::from_millis(SECRET_PROMPT_TIMEOUT_GRACE_MS);

        // Already-expired or short prompts keep at least the standard 30s RPC baseline.
        assert_eq!(
            default_rpc_timeout_at(&make_prompt(chrono::Duration::seconds(-10)), now),
            baseline
        );
        assert_eq!(
            default_rpc_timeout_at(&make_prompt(chrono::Duration::seconds(5)), now),
            baseline
        );

        // Prompts exceeding the baseline scale to remaining time + grace instead of truncating at 30s.
        assert_eq!(
            default_rpc_timeout_at(&make_prompt(chrono::Duration::seconds(45)), now),
            Duration::from_secs(45) + grace
        );

        // Long human wait deadlines also exceed MAX_RPC_TIMEOUT_MS (300s).
        assert_eq!(
            default_rpc_timeout_at(&make_prompt(chrono::Duration::seconds(600)), now),
            Duration::from_secs(600) + grace
        );

        // Excessively far-future deadlines clamp to MAX_SECRET_PROMPT_TTL_SECS + grace.
        assert_eq!(
            default_rpc_timeout_at(&make_prompt(chrono::Duration::hours(48)), now),
            Duration::from_secs(u64::try_from(MAX_SECRET_PROMPT_TTL_SECS).unwrap()) + grace
        );
    }

    #[tokio::test]
    async fn send_on_with_deadline_classifies_write_and_read_timeouts() {
        let req = RpcRequest {
            id: 1,
            session_id: None,
            caller: Some("test-agent".into()),
            method: RpcMethod::Status,
        };

        // 1. Saturated send buffer blocks `write_all` -> pre-send Timeout (`post_send == false`).
        let (client_stream, _server_stream) = UnixStream::pair().unwrap();
        let (r, w) = client_stream.into_split();
        let chunk = [b'x'; 8192];
        loop {
            match w.try_write(&chunk) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(err) => panic!("unexpected try_write error: {err}"),
            }
        }
        let mut conn = Conn {
            reader: BufReader::new(r),
            writer: w,
        };
        let timeout = Duration::from_millis(50);
        let err = send_on_with_deadline(&mut conn, &req, timeout, deadline_for(timeout))
            .await
            .unwrap_err();
        match err {
            SendOnError::Timeout { post_send, err } => {
                assert!(!post_send, "write timeout must be classified pre-send");
                assert_eq!(err.code, ErrorCode::Timeout);
                assert_eq!(
                    with_local_timeout_hint(err, post_send, false)
                        .next
                        .as_deref(),
                    Some(LOCAL_TIMEOUT_PRE_SEND_NEXT_HINT)
                );
            }
            other => panic!("expected pre-send write timeout, got {other:?}"),
        }

        // 2. Server reads request and stalls -> post-send Timeout (`post_send == true`).
        let (client_stream, server_stream) = UnixStream::pair().unwrap();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let (sr, _sw) = server_stream.into_split();
            let mut reader = BufReader::new(sr);
            let received = read_uds_request(&mut reader).await.unwrap();
            assert_eq!(received.id, 1);
            let _ = done_rx.await;
        });
        let (r, w) = client_stream.into_split();
        let mut conn = Conn {
            reader: BufReader::new(r),
            writer: w,
        };
        let timeout = Duration::from_millis(50);
        let err = send_on_with_deadline(&mut conn, &req, timeout, deadline_for(timeout))
            .await
            .unwrap_err();
        let _ = done_tx.send(());
        server.await.unwrap();
        match err {
            SendOnError::Timeout { post_send, err } => {
                assert!(post_send, "read timeout must be classified post-send");
                assert_eq!(err.code, ErrorCode::Timeout);
                assert_eq!(
                    with_local_timeout_hint(err.clone(), post_send, true)
                        .next
                        .as_deref(),
                    Some(LOCAL_TIMEOUT_READONLY_NEXT_HINT)
                );
                assert_eq!(
                    with_local_timeout_hint(err, post_send, false)
                        .next
                        .as_deref(),
                    Some(LOCAL_TIMEOUT_MUTATING_NEXT_HINT)
                );
            }
            other => panic!("expected post-send read timeout, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn call_local_timeout_drops_wedged_socket_distinguishes_mutating_hint_and_recovers() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use desktop_proto::ActParams;
        use tokio::net::UnixListener;

        let cases = [
            (RpcMethod::Status, LOCAL_TIMEOUT_READONLY_NEXT_HINT),
            (
                RpcMethod::Act(ActParams::default()),
                LOCAL_TIMEOUT_MUTATING_NEXT_HINT,
            ),
        ];

        for (stalling_method, expected_hint) in cases {
            let tmp = TempDir::new().unwrap();
            let sock = tmp.path().join("d.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let accepted = Arc::new(AtomicUsize::new(0));
            let accepted_srv = Arc::clone(&accepted);
            let (eof_tx, eof_rx) = tokio::sync::oneshot::channel::<()>();

            let server = tokio::spawn(async move {
                // Connection 1: serve warm Status, then stall on the second request until the
                // client times out and tears down the wedged socket.
                let (s1, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r1, mut w1) = s1.into_split();
                let mut reader1 = BufReader::new(r1);
                let req1 = read_uds_request(&mut reader1).await.unwrap();
                assert!(matches!(req1.method, RpcMethod::Status));
                write_uds_response(
                    &mut w1,
                    &RpcResponse::ok(req1.id, RpcResult::Status(mock_host_status())),
                )
                .await;

                let req2 = read_uds_request(&mut reader1).await.unwrap();
                assert_eq!(req2.id, 2);
                // Do not reply; verify the client drops conn 1 without writing anything else.
                assert!(read_uds_request(&mut reader1).await.is_none());
                let _ = eof_tx.send(());
                drop(w1);

                // Connection 2: recovery call succeeds on a fresh UDS socket.
                let (s2, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r2, mut w2) = s2.into_split();
                let mut reader2 = BufReader::new(r2);
                let req3 = read_uds_request(&mut reader2).await.unwrap();
                assert!(matches!(req3.method, RpcMethod::Status));
                write_uds_response(
                    &mut w2,
                    &RpcResponse::ok(req3.id, RpcResult::Status(mock_host_status())),
                )
                .await;
            });

            let client = DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
            client.call_local(RpcMethod::Status).await.unwrap();
            assert!(client.conn.lock().await.is_some());

            let err = client
                .call_local_with_timeout(stalling_method.clone(), Some(Duration::from_millis(80)))
                .await
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::Timeout);
            assert!(
                err.message.contains("timed out"),
                "unexpected timeout message: {}",
                err.message
            );
            assert_eq!(err.next.as_deref(), Some(expected_hint));
            assert!(
                client.conn.lock().await.is_none(),
                "timed-out UDS socket must be dropped from pool"
            );

            // Confirm the server observed EOF on the dropped wedged socket.
            tokio::time::timeout(Duration::from_secs(2), eof_rx)
                .await
                .expect("server must observe EOF after client timeout")
                .unwrap();

            // Subsequent local call reconnects fresh and succeeds.
            let recovered = client.call_local(RpcMethod::Status).await.unwrap();
            assert!(matches!(recovered, RpcResult::Status(_)));
            assert!(
                client.conn.lock().await.is_some(),
                "recovered fresh UDS socket should be pooled"
            );

            server.await.unwrap();
            assert_eq!(accepted.load(Ordering::SeqCst), 2);
        }
    }

    #[tokio::test]
    async fn call_local_retry_on_fresh_uds_enforces_total_timeout_budget() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        use desktop_proto::ActParams;
        use tokio::net::UnixListener;

        // 1. Idempotent retry path: stale pooled socket fails post-send after 40ms, then fresh
        //    retry socket stalls and hits the shared total timeout deadline cleanly.
        {
            let tmp = TempDir::new().unwrap();
            let sock = tmp.path().join("d.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let accepted = Arc::new(AtomicUsize::new(0));
            let accepted_srv = Arc::clone(&accepted);

            let server = tokio::spawn(async move {
                let (s1, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r1, mut w1) = s1.into_split();
                let mut reader1 = BufReader::new(r1);
                let req1 = read_uds_request(&mut reader1).await.unwrap();
                write_uds_response(
                    &mut w1,
                    &RpcResponse::ok(req1.id, RpcResult::Status(mock_host_status())),
                )
                .await;

                let req2 = read_uds_request(&mut reader1).await.unwrap();
                tokio::time::sleep(Duration::from_millis(40)).await;
                drop(reader1);
                drop(w1);

                // Connection 2: receive retried idempotent Status, then stall until EOF.
                let (s2, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r2, _w2) = s2.into_split();
                let mut reader2 = BufReader::new(r2);
                let retry_req = read_uds_request(&mut reader2).await.unwrap();
                assert_eq!(retry_req.id, req2.id);
                assert!(read_uds_request(&mut reader2).await.is_none());
            });

            let client = DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
            client.call_local(RpcMethod::Status).await.unwrap();

            let err = client
                .call_local_with_timeout(RpcMethod::Status, Some(Duration::from_millis(120)))
                .await
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::Timeout);
            assert_eq!(err.next.as_deref(), Some(LOCAL_TIMEOUT_READONLY_NEXT_HINT));
            assert!(client.conn.lock().await.is_none());

            server.await.unwrap();
            assert_eq!(accepted.load(Ordering::SeqCst), 2);
        }

        // 2. Pre-send write failure on reused socket for mutating Act retries on fresh socket;
        //    if the fresh socket stalls post-send, returns Timeout with mutating post-send hint.
        {
            let tmp = TempDir::new().unwrap();
            let sock = tmp.path().join("d.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let accepted = Arc::new(AtomicUsize::new(0));
            let act_count = Arc::new(AtomicUsize::new(0));
            let accepted_srv = Arc::clone(&accepted);
            let act_srv = Arc::clone(&act_count);

            let server = tokio::spawn(async move {
                let (s1, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r1, mut w1) = s1.into_split();
                let mut reader1 = BufReader::new(r1);
                let req1 = read_uds_request(&mut reader1).await.unwrap();
                write_uds_response(
                    &mut w1,
                    &RpcResponse::ok(req1.id, RpcResult::Status(mock_host_status())),
                )
                .await;

                let (s2, _) = listener.accept().await.unwrap();
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                let (r2, _w2) = s2.into_split();
                let mut reader2 = BufReader::new(r2);
                let req2 = read_uds_request(&mut reader2).await.unwrap();
                assert!(matches!(req2.method, RpcMethod::Act(ref p) if !p.dry_run));
                act_srv.fetch_add(1, Ordering::SeqCst);
                // Stall until client times out and closes conn 2.
                assert!(read_uds_request(&mut reader2).await.is_none());

                assert!(read_uds_request(&mut reader1).await.is_none());
                drop(w1);
            });

            let client = DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
            client.call_local(RpcMethod::Status).await.unwrap();
            client
                .conn
                .lock()
                .await
                .as_mut()
                .unwrap()
                .writer
                .shutdown()
                .await
                .unwrap();

            let err = client
                .call_local_with_timeout(
                    RpcMethod::Act(ActParams::default()),
                    Some(Duration::from_millis(100)),
                )
                .await
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::Timeout);
            assert_eq!(err.next.as_deref(), Some(LOCAL_TIMEOUT_MUTATING_NEXT_HINT));
            assert!(client.conn.lock().await.is_none());

            server.await.unwrap();
            assert_eq!(accepted.load(Ordering::SeqCst), 2);
            assert_eq!(act_count.load(Ordering::SeqCst), 1);
        }
    }

    #[tokio::test]
    async fn list_hosts_bounds_stalling_local_uds_with_peer_timeout_and_recovers() {
        use tokio::net::UnixListener;

        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("d.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let (eof_tx, eof_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            // Connection 1: stall local Status probe until list_hosts times out and drops socket.
            let (s1, _) = listener.accept().await.unwrap();
            let (r1, _w1) = s1.into_split();
            let mut reader1 = BufReader::new(r1);
            let req1 = read_uds_request(&mut reader1).await.unwrap();
            assert!(matches!(req1.method, RpcMethod::Status));
            assert!(read_uds_request(&mut reader1).await.is_none());
            let _ = eof_tx.send(());

            // Connection 2: subsequent list_hosts recovers on a fresh UDS socket.
            let (s2, _) = listener.accept().await.unwrap();
            let (r2, mut w2) = s2.into_split();
            let mut reader2 = BufReader::new(r2);
            let req2 = read_uds_request(&mut reader2).await.unwrap();
            assert!(matches!(req2.method, RpcMethod::Status));
            write_uds_response(
                &mut w2,
                &RpcResponse::ok(req2.id, RpcResult::Status(mock_host_status())),
            )
            .await;
        });

        let client = DesktopClient::new_with_fleet(sock, tmp.path().join("fleet.toml"), "test");
        let expected_timeout = list_hosts_peer_timeout(None, false);

        let start = Instant::now();
        let hosts = client.list_hosts().await;
        let elapsed = start.elapsed();

        assert_eq!(hosts.len(), 1);
        assert_eq!(hosts[0].alias, "local");
        assert!(!hosts[0].reachable);
        assert!(hosts[0].status.is_none());
        assert!(
            hosts[0]
                .error
                .as_deref()
                .is_some_and(|msg| msg.contains("timed out")),
            "expected timeout error from local list_hosts probe, got: {:?}",
            hosts[0].error
        );
        assert!(
            elapsed >= expected_timeout.saturating_sub(Duration::from_millis(50)),
            "list_hosts returned too early ({elapsed:?} vs {expected_timeout:?})"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "list_hosts should respect list_hosts_peer_timeout(None) ({expected_timeout:?}), took {elapsed:?}"
        );
        assert!(client.conn.lock().await.is_none());

        tokio::time::timeout(Duration::from_secs(2), eof_rx)
            .await
            .expect("stalling local socket must see EOF after list_hosts timeout")
            .unwrap();

        let recovered = client.list_hosts().await;
        assert_eq!(recovered.len(), 1);
        assert!(recovered[0].reachable);
        assert!(recovered[0].status.is_some());
        assert!(recovered[0].error.is_none());
        assert!(client.conn.lock().await.is_some());

        server.await.unwrap();
    }

    #[tokio::test]
    async fn call_local_timeout_waiting_for_in_flight_lock_returns_pre_send_timeout() {
        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("d.sock"),
            tmp.path().join("fleet.toml"),
            "test",
        );

        let _held = client.conn.lock().await;
        let err = client
            .call_local_with_timeout(RpcMethod::Status, Some(Duration::from_millis(50)))
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert_eq!(err.next.as_deref(), Some(LOCAL_TIMEOUT_LOCK_NEXT_HINT));
    }

    #[tokio::test]
    async fn subscribe_remote_stream_stalled_headers_returns_timeout() {
        let (addr, shutdown) = spawn_stalling_http_server(None).await;
        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer = peer_for_addr(addr);
        let timeout = Duration::from_millis(100);

        let start = Instant::now();
        assert_eq!(
            default_rpc_timeout(&RpcMethod::Stream(StreamParams::default())),
            Duration::from_millis(DEFAULT_RPC_TIMEOUT_MS)
        );
        let err = match client
            .subscribe_peer_stream("peer", &peer, StreamParams::default(), Some(timeout))
            .await
        {
            Ok(_) => panic!("expected handshake timeout error"),
            Err(err) => err,
        };
        let elapsed = start.elapsed();

        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(
            err.message.contains("remote stream subscribe handshake"),
            "unexpected handshake timeout message: {}",
            err.message
        );
        assert_eq!(err.next.as_deref(), Some(REMOTE_STREAM_TIMEOUT_NEXT_HINT));
        assert!(
            elapsed < Duration::from_secs(2),
            "stalled headers should time out promptly, took {elapsed:?}"
        );
        assert!(
            !client.remote_leases.lock().await.contains("peer"),
            "stream subscribe must not record a remote lease"
        );
        let _ = shutdown.send(());
    }

    #[tokio::test]
    async fn subscribe_remote_stream_stalled_error_body_returns_timeout_within_shared_deadline() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        use tokio::net::TcpListener;

        let cases = [
            (
                "403",
                "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: 4096\r\n\r\nnot-same-tailnet",
            ),
            (
                "422",
                "HTTP/1.1 422 Unprocessable Entity\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n{\"code\":",
            ),
            (
                "500",
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\nContent-Length: 4096\r\n\r\ninternal",
            ),
        ];

        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let header_delay = Duration::from_millis(250);
        let timeout = Duration::from_millis(500);
        // An unshared deadline would take >= header_delay + timeout (750ms); keep 200ms of
        // scheduling slack above `timeout` while staying strictly below the unshared floor.
        let shared_upper_bound = Duration::from_millis(700);

        for (status_label, partial_response) in cases {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let peer = peer_for_addr(addr);
            // Warm the pooled HTTP client before timing starts so cold client/TLS setup never
            // eats into the handshake/body deadline under parallel test load.
            let _ = client
                .pooled_http(peer.effective_connect_timeout_ms())
                .await;

            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            let resp_owned = partial_response.to_string();
            let start = tokio::time::Instant::now();
            let header_at = start + header_delay;

            let server = tokio::spawn(async move {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let mut buf = [0u8; 4096];
                let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
                // Hold response headers until `start + header_delay` (half the total timeout) so
                // connect/accept/read scheduling jitter does not stack on top of the delay while
                // still proving the error-body read shares the same deadline (an unshared deadline
                // would take >= 250ms + 500ms = 750ms).
                tokio::time::sleep_until(header_at).await;
                let _ = stream.write_all(resp_owned.as_bytes()).await;
                let _ = stream.flush().await;
                let _ = rx.await;
                drop(stream);
            });

            let err = match client
                .subscribe_peer_stream("peer", &peer, StreamParams::default(), Some(timeout))
                .await
            {
                Ok(_) => panic!("expected timeout for stalled {status_label} error body"),
                Err(err) => err,
            };
            let elapsed = start.elapsed();

            assert_eq!(
                err.code,
                ErrorCode::Timeout,
                "status {status_label}: expected Timeout"
            );
            assert!(
                err.message.contains("stream error body") && err.message.contains(status_label),
                "status {status_label}: unexpected message: {}",
                err.message
            );
            assert_eq!(err.next.as_deref(), Some(REMOTE_STREAM_TIMEOUT_NEXT_HINT));
            assert!(
                elapsed < shared_upper_bound,
                "status {status_label}: error body read must share handshake deadline ({timeout:?}), took {elapsed:?}"
            );
            let _ = tx.send(());
            let _ = server.await;
        }
    }

    #[tokio::test]
    async fn subscribe_remote_stream_stays_unbounded_after_200_headers() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let handshake_timeout = Duration::from_millis(100);
        let ev1 = StreamEvent::Heartbeat {
            timestamp: DateTime::<Utc>::from_timestamp(1_700_000_001, 0).unwrap(),
            active_subscribers: 1,
            frames_emitted: 7,
        };
        let ev2 = StreamEvent::Heartbeat {
            timestamp: DateTime::<Utc>::from_timestamp(1_700_000_002, 0).unwrap(),
            active_subscribers: 1,
            frames_emitted: 8,
        };
        let line1 = format!("{}\n", serde_json::to_string(&ev1).unwrap());
        let line2 = format!("{}\n", serde_json::to_string(&ev2).unwrap());

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = tokio::time::timeout(Duration::from_millis(200), stream.read(&mut buf)).await;
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            stream.flush().await.unwrap();

            // Wait well past `handshake_timeout` before sending the first NDJSON event.
            tokio::time::sleep(Duration::from_millis(220)).await;
            let chunk1 = format!("{:x}\r\n{}\r\n", line1.len(), line1);
            stream.write_all(chunk1.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();

            // Wait past `handshake_timeout` again before sending the second event and closing.
            tokio::time::sleep(Duration::from_millis(150)).await;
            let chunk2 = format!("{:x}\r\n{}\r\n0\r\n\r\n", line2.len(), line2);
            stream.write_all(chunk2.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();
        });

        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer = peer_for_addr(addr);

        let mut stream = client
            .subscribe_peer_stream(
                "peer",
                &peer,
                StreamParams::default(),
                Some(handshake_timeout),
            )
            .await
            .expect("200 OK headers arrived within handshake timeout");

        let got1 = tokio::time::timeout(Duration::from_secs(2), stream.next_event())
            .await
            .expect("first event must arrive")
            .expect("stream must stay open past handshake timeout")
            .expect("expected first StreamEvent");
        assert_eq!(got1, ev1);

        let got2 = tokio::time::timeout(Duration::from_secs(2), stream.next_event())
            .await
            .expect("second event must arrive")
            .expect("stream must stay open for subsequent events")
            .expect("expected second StreamEvent");
        assert_eq!(got2, ev2);

        let eof = tokio::time::timeout(Duration::from_secs(2), stream.next_event())
            .await
            .expect("EOF must arrive")
            .expect("clean EOF");
        assert!(eof.is_none());

        server.await.unwrap();
    }

    #[tokio::test]
    async fn subscribe_remote_stream_preserves_http_status_and_connect_error_mapping() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        use tokio::net::TcpListener;

        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );

        let rpc_422 = RpcError::with_next(
            ErrorCode::ScreenLocked,
            "screen is locked",
            "Unlock the screen before streaming.",
        );
        let rpc_422_body = serde_json::to_string(&rpc_422).unwrap();

        let status_cases: Vec<(String, ErrorCode, &str)> = vec![
            (
                "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n".into(),
                ErrorCode::PermissionDenied,
                "401 Unauthorized",
            ),
            (
                "HTTP/1.1 403 Forbidden\r\nContent-Length: 10\r\n\r\nwrong-net!".into(),
                ErrorCode::PermissionDenied,
                "wrong-net!",
            ),
            (
                format!(
                    "HTTP/1.1 422 Unprocessable Entity\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    rpc_422_body.len(),
                    rpc_422_body
                ),
                ErrorCode::ScreenLocked,
                "screen is locked",
            ),
            (
                "HTTP/1.1 422 Unprocessable Entity\r\nContent-Length: 10\r\n\r\nbad-params".into(),
                ErrorCode::InvalidInput,
                "bad-params",
            ),
            (
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\n\r\nbusy".into(),
                ErrorCode::BackendError,
                "busy",
            ),
        ];

        for (raw_resp, expected_code, expected_substr) in status_cases {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let _ =
                    tokio::time::timeout(Duration::from_millis(200), stream.read(&mut buf)).await;
                stream.write_all(raw_resp.as_bytes()).await.unwrap();
                stream.flush().await.unwrap();
            });

            let err = match client
                .subscribe_peer_stream(
                    "peer",
                    &peer_for_addr(addr),
                    StreamParams::default(),
                    Some(Duration::from_secs(2)),
                )
                .await
            {
                Ok(_) => panic!("expected HTTP error for {expected_substr}"),
                Err(err) => err,
            };
            server.await.unwrap();

            assert_eq!(err.code, expected_code);
            assert!(
                err.message.contains(expected_substr),
                "expected {:?} in {:?}",
                expected_substr,
                err.message
            );
        }

        // Connection refused stays BackendError (not Timeout).
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = listener.local_addr().unwrap();
        drop(listener);
        let err = match client
            .subscribe_peer_stream(
                "peer",
                &peer_for_addr(closed_addr),
                StreamParams::default(),
                Some(Duration::from_millis(500)),
            )
            .await
        {
            Ok(_) => panic!("expected connect error"),
            Err(err) => err,
        };
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("could not reach host"));
    }

    #[tokio::test]
    async fn call_peer_stalled_tls_handshake_reports_connect_timeout_cause_and_hint() {
        use tokio::net::TcpListener;

        // Accept TCP and hold the socket open without replying to TLS ClientHello so
        // reqwest's connect_timeout fires mid-TLS-handshake (mirroring Tailscale Serve
        // HTTPS timing out under an undersized connect_timeout_ms).
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let Ok((_stream, _)) = listener.accept().await else {
                return;
            };
            let _ = done_rx.await;
        });

        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer = PeerHostConfig {
            addr: format!("https://{addr}"),
            token: Some("test-token".into()),
            token_file: None,
            connect_timeout_ms: Some(150),
        };
        assert!(peer.is_https());
        assert_eq!(peer.effective_connect_timeout_ms(), 150);

        let err = client
            .call_peer(
                "https-peer",
                &peer,
                RpcMethod::Status,
                Some(Duration::from_secs(5)),
            )
            .await
            .unwrap_err();
        let _ = done_tx.send(());
        server.await.unwrap();

        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(
            err.message.contains("could not reach host"),
            "unexpected message: {}",
            err.message
        );
        assert!(
            err.message.to_ascii_lowercase().contains("timed out"),
            "expected nested timeout cause in message, got: {}",
            err.message
        );
        assert!(
            err.next
                .as_deref()
                .is_some_and(|n| n.contains("connect_timeout_ms")),
            "expected connect_timeout_ms hint, got: {:?}",
            err.next
        );
        assert!(!client.remote_leases.lock().await.contains("https-peer"));
        assert!(client.http_pool.lock().await.contains_key(&150));
    }

    #[tokio::test]
    async fn call_peer_connect_refused_surfaces_nested_error_source() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = listener.local_addr().unwrap();
        drop(listener);

        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );
        let peer = PeerHostConfig {
            addr: format!("https://{closed_addr}"),
            token: Some("test-token".into()),
            token_file: None,
            connect_timeout_ms: None,
        };
        assert_eq!(
            peer.effective_connect_timeout_ms(),
            DEFAULT_HTTPS_CONNECT_TIMEOUT_MS
        );

        let err = client
            .call_peer(
                "https-peer",
                &peer,
                RpcMethod::Status,
                Some(Duration::from_secs(2)),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(
            err.message.contains("client error (Connect)")
                || err.message.to_ascii_lowercase().contains("refused"),
            "expected nested connect error source in message, got: {}",
            err.message
        );
        // HTTPS peer with omitted connect_timeout_ms must use the 5000 ms pool, not 750 ms.
        assert!(
            client
                .http_pool
                .lock()
                .await
                .contains_key(&DEFAULT_HTTPS_CONNECT_TIMEOUT_MS)
        );
    }

    #[test]
    fn error_evicts_cached_session_matches_only_terminated_sent_session() {
        let sid = "s-iso-42";

        // StoppedByUser always evicts the sent session.
        assert!(error_evicts_cached_session(
            sid,
            &RpcError::new(ErrorCode::StoppedByUser, "stopped by user")
        ));

        // Expired / ended isolated session errors naming `sid` evict it.
        for msg in [
            format!("isolated session {sid:?} expired and its headless output was cleaned up"),
            format!(
                "isolated session {sid:?} has already ended and its headless output was cleaned up"
            ),
            format!(
                "isolated session {sid:?} ended (lease_expired) and output \"AD-1\" was removed"
            ),
        ] {
            assert!(
                error_evicts_cached_session(sid, &RpcError::new(ErrorCode::NotFound, msg)),
                "expected dead-session NotFound to trigger eviction"
            );
        }

        // NotFound naming a different isolated session must not evict `sid`.
        assert!(!error_evicts_cached_session(
            sid,
            &RpcError::new(
                ErrorCode::NotFound,
                "isolated session \"s-other\" expired and its headless output was cleaned up",
            )
        ));

        // Generic NotFound (window, display, element, or query text echoing an isolated session
        // message) must never evict `sid`.
        for msg in [
            "window w42 not found".to_string(),
            "element @e3 not found".to_string(),
            "display 1 not found (1 active)".to_string(),
            format!(
                "query \"isolated session {sid:?} expired\" did not match any element within 500 ms"
            ),
        ] {
            assert!(
                !error_evicts_cached_session(sid, &RpcError::new(ErrorCode::NotFound, msg)),
                "generic NotFound must preserve cached session"
            );
        }

        // Transient and non-terminal error codes never evict `sid`.
        for code in [
            ErrorCode::LeaseBusy,
            ErrorCode::Timeout,
            ErrorCode::BackendError,
            ErrorCode::PausedByUser,
            ErrorCode::ScreenLocked,
            ErrorCode::PolicyDenied,
            ErrorCode::InvalidInput,
            ErrorCode::StaleRef,
        ] {
            assert!(
                !error_evicts_cached_session(
                    sid,
                    &RpcError::new(
                        code,
                        format!(
                            "isolated session {sid:?} expired and its headless output was cleaned up"
                        ),
                    )
                ),
                "non-terminal error {code:?} must preserve cached session"
            );
        }
    }

    #[tokio::test]
    async fn evict_dead_session_on_error_is_race_safe_and_ignores_unsent_sessions() {
        let tmp = TempDir::new().unwrap();
        let client = DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "test-agent",
        );

        let expired_old = RpcError::new(
            ErrorCode::NotFound,
            "isolated session \"s-old\" expired and its headless output was cleaned up",
        );
        let stopped = RpcError::new(ErrorCode::StoppedByUser, "stopped by user");

        // Request sent without a cached session_id must not touch a newly stored session.
        client.set_session_id(None, "s-new".into()).await;
        assert!(
            !client
                .evict_dead_session_on_error("local", None, &stopped)
                .await
        );
        assert_eq!(
            client
                .sessions
                .lock()
                .await
                .get("local")
                .and_then(Clone::clone)
                .as_deref(),
            Some("s-new")
        );

        // Late error from `s-old` must not evict concurrently installed `s-new`.
        assert!(
            !client
                .evict_dead_session_on_error("local", Some("s-old"), &expired_old)
                .await
        );
        assert!(
            !client
                .evict_dead_session_on_error("local", Some("s-old"), &stopped)
                .await
        );
        assert_eq!(
            client
                .sessions
                .lock()
                .await
                .get("local")
                .and_then(Clone::clone)
                .as_deref(),
            Some("s-new")
        );

        // Matching cached session_id is evicted.
        assert!(
            client
                .evict_dead_session_on_error("local", Some("s-new"), &stopped)
                .await
        );
        assert!(!client.sessions.lock().await.contains_key("local"));
    }

    #[tokio::test]
    async fn dead_isolated_session_evicts_and_recovers_over_uds_and_remote_http() {
        use std::sync::Arc;

        use desktop_core::clock::MockClock;
        use desktop_core::mock::MockBackend;
        use desktop_core::{AuditLog, DesktopEngine, PolicyStore};
        use desktop_daemon::remote::{bind_http, serve_http_listener};
        use desktop_daemon::server::serve_uds;
        use desktop_proto::{
            ListWindowsParams, ListenConfig, ScreenshotParams, SessionStartParams, SnapshotParams,
        };
        use tokio::sync::watch;

        let tmp = TempDir::new().unwrap();
        let sock = tmp.path().join("desktopd.sock");
        let token_path = tmp.path().join("token");
        std::fs::write(&token_path, "evict-test-secret\n").unwrap();

        let clock = Arc::new(MockClock::new(Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().supports_isolated_outputs = true;

        let engine = Arc::new(DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(&tmp.path().join("state")),
        ));

        let (tx, rx) = watch::channel(false);
        let uds_sock = sock.clone();
        let uds_engine = Arc::clone(&engine);
        let uds_rx = rx.clone();
        let uds_task = tokio::spawn(async move { serve_uds(uds_sock, uds_engine, uds_rx).await });
        for _ in 0..80 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(sock.exists(), "UDS socket did not appear");

        let listen = ListenConfig {
            bind: "127.0.0.1".into(),
            port: 0,
            token: None,
            token_file: Some(token_path.display().to_string()),
            require_tailscale: false,
            allow_non_tailscale: false,
        };
        let (listener, addr, router) = bind_http(&listen, Arc::clone(&engine)).await.unwrap();
        let http_task =
            tokio::spawn(async move { serve_http_listener(listener, router, rx).await });

        let fleet_path = tmp.path().join("fleet.toml");
        std::fs::write(
            &fleet_path,
            format!(
                "[hosts.peer]\naddr = \"{addr}\"\ntoken_file = \"{}\"\n",
                token_path.display()
            ),
        )
        .unwrap();

        async fn start_isolated(client: &DesktopClient, host: Option<&str>, name: &str) -> String {
            match client
                .call(
                    host,
                    RpcMethod::SessionStart(SessionStartParams {
                        isolated_output: true,
                        output_name: Some(name.into()),
                        ..SessionStartParams::default()
                    }),
                )
                .await
                .unwrap()
            {
                RpcResult::Session { lease, .. } => lease.session_id,
                other => panic!("expected Session result, got {other:?}"),
            }
        }

        // 1. Generic NotFound (missing window) over UDS and remote HTTP must preserve session_id.
        let local_client =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "local-worker");
        let local_sid = start_isolated(&local_client, None, "AD-evict-local-1").await;
        let missing_local = local_client
            .call(
                None,
                RpcMethod::Snapshot(SnapshotParams {
                    window_id: Some(999_999),
                    ..SnapshotParams::default()
                }),
            )
            .await
            .unwrap_err();
        assert_eq!(missing_local.code, ErrorCode::NotFound);
        assert_eq!(
            local_client
                .sessions
                .lock()
                .await
                .get("local")
                .and_then(Clone::clone)
                .as_deref(),
            Some(local_sid.as_str()),
            "generic NotFound over UDS must preserve cached session_id"
        );

        let remote_client =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "remote-worker");
        let remote_sid = start_isolated(&remote_client, Some("peer"), "AD-evict-remote-1").await;
        let missing_remote = remote_client
            .call(
                Some("peer"),
                RpcMethod::Snapshot(SnapshotParams {
                    window_id: Some(999_999),
                    ..SnapshotParams::default()
                }),
            )
            .await
            .unwrap_err();
        assert_eq!(missing_remote.code, ErrorCode::NotFound);
        assert_eq!(
            remote_client
                .sessions
                .lock()
                .await
                .get("peer")
                .and_then(Clone::clone)
                .as_deref(),
            Some(remote_sid.as_str()),
            "generic NotFound over HTTP must preserve cached session_id"
        );

        // 2. Out-of-band external release over UDS & HTTP: next call fails closed with original
        //    NotFound error AND evicts the dead session_id so the subsequent call recovers.
        let releaser = DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "releaser");
        releaser.set_session_id(None, local_sid.clone()).await;
        releaser.call(None, RpcMethod::SessionEnd).await.unwrap();

        let ended_local = local_client
            .call(None, RpcMethod::ListWindows(ListWindowsParams::default()))
            .await
            .unwrap_err();
        assert_eq!(ended_local.code, ErrorCode::NotFound);
        assert!(ended_local.message.contains(&local_sid));
        assert!(
            !local_client.sessions.lock().await.contains_key("local"),
            "external UDS release must evict stale local session_id"
        );
        local_client
            .call(None, RpcMethod::ListWindows(ListWindowsParams::default()))
            .await
            .expect("subsequent UDS call after eviction must recover");

        releaser
            .set_session_id(Some("peer"), remote_sid.clone())
            .await;
        releaser
            .call(Some("peer"), RpcMethod::SessionEnd)
            .await
            .unwrap();

        let ended_remote = remote_client
            .call(
                Some("peer"),
                RpcMethod::ListWindows(ListWindowsParams::default()),
            )
            .await
            .unwrap_err();
        assert_eq!(ended_remote.code, ErrorCode::NotFound);
        assert!(ended_remote.message.contains(&remote_sid));
        assert!(
            !remote_client.sessions.lock().await.contains_key("peer"),
            "external HTTP release must evict stale peer session_id"
        );
        remote_client
            .call(
                Some("peer"),
                RpcMethod::ListWindows(ListWindowsParams::default()),
            )
            .await
            .expect("subsequent HTTP call after eviction must recover");

        // 3. TTL expiry across UDS call_local, UDS subscribe_local_stream, HTTP binary
        //    /v1/screenshot (422), and HTTP /v1/stream (422) — each returns NotFound, evicts
        //    the dead session_id, and allows the next call to recover.
        let uds_exp_client =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "uds-exp");
        let uds_stream_client =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "uds-stream-exp");
        let http_shot_client =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "http-shot-exp");
        let http_stream_client =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "http-stream-exp");

        let uds_exp_sid = start_isolated(&uds_exp_client, None, "AD-exp-uds-rpc").await;
        let uds_stream_sid = start_isolated(&uds_stream_client, None, "AD-exp-uds-stream").await;
        let http_shot_sid =
            start_isolated(&http_shot_client, Some("peer"), "AD-exp-http-shot").await;
        let http_stream_sid =
            start_isolated(&http_stream_client, Some("peer"), "AD-exp-http-stream").await;

        clock.advance(chrono::Duration::minutes(11));
        assert!(engine.reap_expired_lease());

        // 3a. UDS call_local
        let err = uds_exp_client
            .call(None, RpcMethod::ListWindows(ListWindowsParams::default()))
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.message.contains(&uds_exp_sid));
        assert!(!uds_exp_client.sessions.lock().await.contains_key("local"));
        uds_exp_client
            .call(None, RpcMethod::ListWindows(ListWindowsParams::default()))
            .await
            .expect("UDS call_local should recover after expiry eviction");

        // 3b. UDS subscribe_local_stream
        let err = uds_stream_client
            .subscribe_stream(None, StreamParams::default())
            .await
            .err()
            .expect("expired UDS stream must fail closed");
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.message.contains(&uds_stream_sid));
        assert!(
            !uds_stream_client
                .sessions
                .lock()
                .await
                .contains_key("local")
        );
        let recovered_uds_stream = uds_stream_client
            .subscribe_stream(None, StreamParams::default())
            .await
            .expect("subsequent UDS subscribe_stream after eviction must recover");
        drop(recovered_uds_stream);

        // 3c. Remote HTTP binary /v1/screenshot (HTTP 422 RpcError)
        let err = http_shot_client
            .call(
                Some("peer"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.message.contains(&http_shot_sid));
        assert!(!http_shot_client.sessions.lock().await.contains_key("peer"));
        http_shot_client
            .call(
                Some("peer"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .await
            .expect("subsequent HTTP binary screenshot after eviction must recover");

        // 3d. Remote HTTP /v1/stream (HTTP 422 RpcError)
        let err = http_stream_client
            .subscribe_stream(Some("peer"), StreamParams::default())
            .await
            .err()
            .expect("expired HTTP stream must fail closed");
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.message.contains(&http_stream_sid));
        assert!(
            !http_stream_client
                .sessions
                .lock()
                .await
                .contains_key("peer")
        );
        let recovered_http_stream = http_stream_client
            .subscribe_stream(Some("peer"), StreamParams::default())
            .await
            .expect("subsequent HTTP subscribe_stream after eviction must recover");
        drop(recovered_http_stream);

        // 4. StoppedByUser eviction across UDS (RPC + stream) and HTTP (RPC + screenshot + stream).
        let stop_uds_rpc =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "stop-uds-rpc");
        let stop_uds_stream =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "stop-uds-stream");
        let stop_http_rpc =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "stop-http-rpc");
        let stop_http_shot =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "stop-http-shot");
        let stop_http_stream =
            DesktopClient::new_with_fleet(sock.clone(), fleet_path.clone(), "stop-http-stream");

        let _ = start_isolated(&stop_uds_rpc, None, "AD-stop-uds-rpc").await;
        let _ = start_isolated(&stop_uds_stream, None, "AD-stop-uds-stream").await;
        let _ = start_isolated(&stop_http_rpc, Some("peer"), "AD-stop-http-rpc").await;
        let _ = start_isolated(&stop_http_shot, Some("peer"), "AD-stop-http-shot").await;
        let _ = start_isolated(&stop_http_stream, Some("peer"), "AD-stop-http-stream").await;

        assert!(engine.trigger_stop(Some("owner")));

        let err = stop_uds_rpc
            .call(None, RpcMethod::ListWindows(ListWindowsParams::default()))
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(!stop_uds_rpc.sessions.lock().await.contains_key("local"));

        let err = stop_uds_stream
            .subscribe_stream(None, StreamParams::default())
            .await
            .err()
            .expect("stopped UDS stream must fail");
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(!stop_uds_stream.sessions.lock().await.contains_key("local"));

        let err = stop_http_rpc
            .call(
                Some("peer"),
                RpcMethod::ListWindows(ListWindowsParams::default()),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(!stop_http_rpc.sessions.lock().await.contains_key("peer"));

        let err = stop_http_shot
            .call(
                Some("peer"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(!stop_http_shot.sessions.lock().await.contains_key("peer"));

        let err = stop_http_stream
            .subscribe_stream(Some("peer"), StreamParams::default())
            .await
            .err()
            .expect("stopped HTTP stream must fail");
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(!stop_http_stream.sessions.lock().await.contains_key("peer"));

        // Clear stop latch + cooldown and verify subsequent calls recover without dead session_id.
        clock.advance(chrono::Duration::seconds(10));
        stop_uds_rpc
            .call(None, RpcMethod::ListWindows(ListWindowsParams::default()))
            .await
            .expect("UDS client recovers after StoppedByUser eviction");
        stop_http_rpc
            .call(
                Some("peer"),
                RpcMethod::ListWindows(ListWindowsParams::default()),
            )
            .await
            .expect("HTTP client recovers after StoppedByUser eviction");

        engine.shutdown_streams();
        let _ = tx.send(true);
        let _ = uds_task.await;
        let _ = http_task.await;
    }

    #[tokio::test]
    async fn in_flight_dead_session_error_preserves_concurrent_newer_session_id() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (seen_tx, seen_rx) = tokio::sync::oneshot::channel::<()>();
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
            let _ = seen_tx.send(());
            let _ = reply_rx.await;

            let rpc_resp = RpcResponse::err(
                1,
                RpcError::new(
                    ErrorCode::NotFound,
                    "isolated session \"s-old\" expired and its headless output was cleaned up",
                ),
            );
            let body = serde_json::to_string(&rpc_resp).unwrap();
            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(http_resp.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();
        });

        let tmp = TempDir::new().unwrap();
        let client = Arc::new(DesktopClient::new_with_fleet(
            tmp.path().join("desktopd.sock"),
            tmp.path().join("fleet.toml"),
            "race-test",
        ));
        let peer = peer_for_addr(addr);
        client.set_session_id(Some("peer"), "s-old".into()).await;

        let in_flight_client = Arc::clone(&client);
        let in_flight_peer = peer.clone();
        let call_task = tokio::spawn(async move {
            in_flight_client
                .call_peer(
                    "peer",
                    &in_flight_peer,
                    RpcMethod::ListWindows(desktop_proto::ListWindowsParams::default()),
                    Some(Duration::from_secs(5)),
                )
                .await
        });

        // Wait until the request carrying `s-old` has been sent, then simulate a concurrent
        // `session_start` installing `s-new` before the stale response returns.
        seen_rx.await.unwrap();
        client.set_session_id(Some("peer"), "s-new".into()).await;
        let _ = reply_tx.send(());

        let err = call_task.await.unwrap().unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(
            client
                .sessions
                .lock()
                .await
                .get("peer")
                .and_then(Clone::clone)
                .as_deref(),
            Some("s-new"),
            "stale s-old error must never evict concurrently cached s-new"
        );
        server.await.unwrap();
    }
}
