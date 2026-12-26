use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use desktop_proto::rpc::{MAX_SLEEP_MS, MAX_WAIT_TIMEOUT_MS};
use desktop_proto::{
    ActionStep, DEFAULT_CONNECT_TIMEOUT_MS, DEFAULT_QUERY_TARGET_TIMEOUT_MS, ErrorCode,
    FleetConfig, HostEntryStatus, PeerHostConfig, RpcError, RpcMethod, RpcRequest, RpcResponse,
    RpcResult, ScreenshotParams, ScreenshotResult, StreamEvent, StreamParams, Target,
    resolve_token,
};
use futures_util::future::join_all;
use rand::RngExt as _;
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::UnixStream;
use tokio::sync::Mutex;

const CLIENT_ID_HEADER: &str = "x-desktop-client-id";
const META_HEADER: &str = "x-desktop-meta";
const MAX_STREAM_LINE_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_RPC_TIMEOUT_MS: u64 = 30_000;
const MAX_RPC_TIMEOUT_MS: u64 = 300_000;
const REMOTE_TIMEOUT_NEXT_HINT: &str = "The remote desktopd may still be finishing this operation. Check `status` or inspect screen state (`snapshot`/`screenshot`) before retrying to avoid duplicate actions.";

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
        let http = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(60))
            .tcp_nodelay(true)
            .build()
            .expect("build reqwest client");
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
        let built = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(connect_ms))
            .pool_idle_timeout(Duration::from_secs(60))
            .tcp_nodelay(true)
            .build()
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
        let mut conn = self.connect_uds().await?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = RpcRequest {
            id,
            session_id: None,
            caller: Some(self.caller.clone()),
            method: RpcMethod::Stream(params),
        };
        let resp = send_on(&mut conn, &req).await?;
        match resp.into_result()? {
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
        let token = self.resolve_token_cached(peer).await?;
        let connect_ms = peer
            .connect_timeout_ms
            .unwrap_or(DEFAULT_CONNECT_TIMEOUT_MS);
        let client = self.pooled_http(connect_ms).await;
        let url = format!("{}/v1/stream", peer.base_url());
        let resp = client
            .post(&url)
            .bearer_auth(&token)
            .header(CLIENT_ID_HEADER, self.remote_client_id.to_string())
            .json(&params)
            .send()
            .await
            .map_err(|err| {
                RpcError::with_next(
                    ErrorCode::BackendError,
                    format!(
                        "could not reach host {alias:?} at {}: {err}",
                        peer.base_url()
                    ),
                    "Verify the peer machine is awake, Tailscale is connected, and desktopd is listening.",
                )
            })?;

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
        if status == reqwest::StatusCode::UNPROCESSABLE_ENTITY {
            let body = resp.text().await.unwrap_or_default();
            if let Ok(rpc_err) = serde_json::from_str::<RpcError>(&body) {
                return Err(rpc_err);
            }
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("host {alias:?} rejected stream request (422): {body}"),
            ));
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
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
            match self.call_local(RpcMethod::Status).await {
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
            // small read margin after TCP/TLS connects.
            let timeout = list_hosts_peer_timeout(peer.connect_timeout_ms);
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
        let url = format!("{}/v1/disconnect", peer.base_url());
        let _ = self
            .http
            .post(url)
            .bearer_auth(token)
            .header(CLIENT_ID_HEADER, self.remote_client_id.to_string())
            .timeout(Duration::from_secs(2))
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
        let mut guard = self.conn.lock().await;
        // Take the UDS connection out of `self.conn` while an RPC is in flight so cancelling
        // or timing out `call_local` drops the socket cleanly instead of leaving an unread
        // response frame on a reused stream.
        let mut conn = match guard.take() {
            Some(conn) => conn,
            None => self.connect_uds().await?,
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

        let first_try = send_on(&mut conn, &req).await;
        let resp = match first_try {
            Ok(resp) if resp.id == req.id => resp,
            Ok(_) | Err(_) => {
                conn = self.connect_uds().await?;
                let retry = send_on(&mut conn, &req).await?;
                if retry.id != req.id {
                    return Err(RpcError::new(
                        ErrorCode::Internal,
                        format!(
                            "mismatched UDS RPC response id (expected {}, got {})",
                            req.id, retry.id
                        ),
                    ));
                }
                retry
            }
        };
        *guard = Some(conn);

        let result = resp.into_result()?;
        self.update_session_cache("local", &result).await;
        Ok(result)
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
        let connect_ms = peer
            .connect_timeout_ms
            .unwrap_or(DEFAULT_CONNECT_TIMEOUT_MS);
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
                if may_acquire && error_may_have_acquired_lease(&req.method, err.code) {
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
                if error_may_have_acquired_lease(
                    &RpcMethod::Screenshot(params.clone()),
                    rpc_err.code,
                ) {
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

    async fn connect_uds(&self) -> Result<Conn, RpcError> {
        let stream = UnixStream::connect(&self.socket_path).await.map_err(|err| {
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

fn list_hosts_peer_timeout(connect_timeout_ms: Option<u64>) -> Duration {
    let connect_ms = connect_timeout_ms.unwrap_or(DEFAULT_CONNECT_TIMEOUT_MS);
    Duration::from_millis(connect_ms.saturating_add(500).min(2_000))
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

/// Compute a method-aware total HTTP timeout for remote Tailscale RPCs.
///
/// Preserves the 30s baseline for fast RPCs while adding declared `Act` wait/sleep/query
/// budgets, `Wait.timeout_ms`, and `SessionStart.wait_for_lease_ms` up to [`MAX_RPC_TIMEOUT_MS`].
fn default_rpc_timeout(method: &RpcMethod) -> Duration {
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

fn is_non_connect_timeout(err: &reqwest::Error) -> bool {
    err.is_timeout() && !err.is_connect()
}

fn classify_remote_send_error(
    alias: &str,
    base_url: &str,
    timeout: Duration,
    err: &reqwest::Error,
) -> RpcError {
    if is_non_connect_timeout(err) {
        return RpcError::with_next(
            ErrorCode::Timeout,
            format!(
                "remote RPC to host {alias:?} at {base_url} timed out after {timeout:?}: {err}"
            ),
            REMOTE_TIMEOUT_NEXT_HINT,
        );
    }
    RpcError::with_next(
        ErrorCode::BackendError,
        format!("could not reach host {alias:?} at {base_url}: {err}"),
        "Verify the peer machine is awake, Tailscale is connected, and desktopd is listening.",
    )
}

fn classify_remote_body_error(
    alias: &str,
    body_kind: &str,
    timeout: Duration,
    err: &reqwest::Error,
) -> RpcError {
    if is_non_connect_timeout(err) {
        return RpcError::with_next(
            ErrorCode::Timeout,
            format!("reading {body_kind} from host {alias:?} timed out after {timeout:?}: {err}"),
            REMOTE_TIMEOUT_NEXT_HINT,
        );
    }
    RpcError::new(
        ErrorCode::BackendError,
        format!("read {body_kind} from {alias:?}: {err}"),
    )
}

async fn send_on(conn: &mut Conn, req: &RpcRequest) -> Result<RpcResponse, RpcError> {
    let mut payload = serde_json::to_vec(req)
        .map_err(|e| RpcError::new(ErrorCode::Internal, format!("encode request: {e}")))?;
    payload.push(b'\n');
    conn.writer
        .write_all(&payload)
        .await
        .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("socket write: {e}")))?;
    conn.writer
        .flush()
        .await
        .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("socket flush: {e}")))?;

    let mut line = String::new();
    let n = conn
        .reader
        .read_line(&mut line)
        .await
        .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("socket read: {e}")))?;
    if n == 0 {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "desktopd closed the connection",
        ));
    }
    serde_json::from_str(&line)
        .map_err(|e| RpcError::new(ErrorCode::Internal, format!("decode response: {e}")))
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
            list_hosts_peer_timeout(None),
            Duration::from_millis(DEFAULT_CONNECT_TIMEOUT_MS + 500)
        );
        assert_eq!(
            list_hosts_peer_timeout(Some(300)),
            Duration::from_millis(800)
        );
        assert_eq!(
            list_hosts_peer_timeout(Some(5_000)),
            Duration::from_millis(2_000)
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
}
