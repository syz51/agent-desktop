//! Tailscale-bound Axum HTTP + NDJSON push server and single-owner reminder
//! scheduler for `desktop copilot hub`.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use desktop_core::Clock;
use desktop_core::tailscale::{TailscaleWhoisCache, detect_tailscale_ipv4};
use desktop_proto::{resolve_token, validate_bind_ip};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq as _;
use tokio::net::TcpListener;
use tokio::sync::{Notify, broadcast, watch};

use crate::hub::store::HubStore;
use crate::hub::{
    HubDocPushRequest, HubHealth, HubNotifyRequest, HubNotifyResponse, HubPushBatch, HubStreamEvent,
};
use crate::notify::{NotificationRequest, sanitize_notification};
use crate::types::{CopilotError, DEFAULT_REMINDER_TARGET_HOST, HubConfig, validate_target_host};

const MAX_HUB_HTTP_BODY_BYTES: usize = 8 * 1024 * 1024;
const STREAM_BROADCAST_CAPACITY: usize = 256;
const STREAM_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(30);
const REMINDER_MAX_SLEEP_SLICE: Duration = Duration::from_secs(60);
const WAL_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(15 * 60);

struct HubState {
    store: Arc<HubStore>,
    clock: Arc<dyn Clock>,
    token_hash: [u8; 32],
    require_tailscale: bool,
    whois: TailscaleWhoisCache,
    events_tx: broadcast::Sender<HubStreamEvent>,
    connected_hosts: Mutex<HashMap<String, usize>>,
    reminder_notify: Arc<Notify>,
    shutdown_rx: watch::Receiver<bool>,
}

impl HubState {
    fn is_host_connected(&self, host: &str) -> bool {
        let guard = self
            .connected_hosts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .iter()
            .any(|(k, &count)| count > 0 && k.eq_ignore_ascii_case(host))
    }

    fn connected_host_list(&self) -> Vec<String> {
        let guard = self
            .connected_hosts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hosts: Vec<String> = guard
            .iter()
            .filter(|&(_, &count)| count > 0)
            .map(|(k, _)| k.clone())
            .collect();
        hosts.sort();
        hosts
    }

    fn register_connected_host(&self, host: &str) {
        let mut guard = self
            .connected_hosts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard.entry(host.to_string()).or_insert(0) += 1;
    }

    fn unregister_connected_host(&self, host: &str) {
        let mut guard = self
            .connected_hosts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = guard.get_mut(host) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                guard.remove(host);
                let _ = self.store.mark_host_offline(host);
            }
        }
    }
}

struct ConnectedHostGuard {
    state: Arc<HubState>,
    host: String,
}

impl Drop for ConnectedHostGuard {
    fn drop(&mut self) {
        self.state.unregister_connected_host(&self.host);
    }
}

/// Handle controlling background Hub tasks (single-owner reminder scheduler).
pub struct HubServerHandle {
    reminder_notify: Arc<Notify>,
    shutdown_tx: watch::Sender<bool>,
    reminder_task: Option<tokio::task::JoinHandle<()>>,
}

impl std::fmt::Debug for HubServerHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubServerHandle")
            .field(
                "reminder_running",
                &self
                    .reminder_task
                    .as_ref()
                    .is_some_and(|t| !t.is_finished()),
            )
            .finish()
    }
}

impl HubServerHandle {
    /// Wake the Hub reminder scheduler immediately (e.g. in tests after advancing `MockClock`).
    pub fn notify_reminders_changed(&self) {
        self.reminder_notify.notify_one();
    }

    /// Signal shutdown to the reminder scheduler and all open `/v1/copilot/stream` clients
    /// without consuming `self`.
    pub fn signal_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        self.reminder_notify.notify_one();
    }

    /// Shut down the Hub's background reminder scheduler and stream clients cleanly.
    pub async fn shutdown(mut self) {
        self.signal_shutdown();
        if let Some(task) = self.reminder_task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for HubServerHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        self.reminder_notify.notify_one();
    }
}

/// Bind the Tailscale/loopback Fleet Copilot Hub HTTP + NDJSON listener.
pub async fn bind_hub_http(
    hub_cfg: &HubConfig,
    store: Arc<HubStore>,
    clock: Arc<dyn Clock>,
) -> Result<(TcpListener, SocketAddr, Router, HubServerHandle), CopilotError> {
    let home = dirs::home_dir();
    let token = resolve_token(
        hub_cfg.token.as_deref(),
        hub_cfg.token_file.as_deref(),
        home.as_deref(),
    )
    .map_err(|err| CopilotError::Config(format!("hub bearer token: {err}")))?;

    let bind_ip: IpAddr = if hub_cfg.bind.eq_ignore_ascii_case("tailscale") {
        tokio::task::spawn_blocking(detect_tailscale_ipv4)
            .await
            .map_err(|err| CopilotError::Hub(format!("join tailscale detection: {err}")))?
            .map_err(CopilotError::Hub)?
    } else {
        hub_cfg.bind.parse().map_err(|err| {
            CopilotError::Config(format!("invalid hub.bind {:?}: {err}", hub_cfg.bind))
        })?
    };

    validate_bind_ip(bind_ip, hub_cfg.allow_non_tailscale)
        .map_err(|err| CopilotError::PolicyDenied(err.to_string()))?;

    let addr = SocketAddr::new(bind_ip, hub_cfg.port);
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|err| CopilotError::Hub(format!("bind copilot hub on {addr}: {err}")))?;
    let local_addr = listener
        .local_addr()
        .map_err(|err| CopilotError::Hub(format!("read hub local_addr: {err}")))?;

    let token_hash: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    let (events_tx, _) = broadcast::channel(STREAM_BROADCAST_CAPACITY);
    let reminder_notify = Arc::new(Notify::new());
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let state = Arc::new(HubState {
        store,
        clock,
        token_hash,
        require_tailscale: hub_cfg.require_tailscale,
        whois: TailscaleWhoisCache::new(),
        events_tx,
        connected_hosts: Mutex::new(HashMap::new()),
        reminder_notify: Arc::clone(&reminder_notify),
        shutdown_rx: shutdown_rx.clone(),
    });

    if hub_cfg.require_tailscale {
        let prewarm = Arc::clone(&state);
        tokio::task::spawn_blocking(move || prewarm.whois.prewarm_self_user_id());
    }

    let reminder_task = spawn_hub_reminder_loop(Arc::clone(&state), shutdown_rx);
    let handle = HubServerHandle {
        reminder_notify,
        shutdown_tx,
        reminder_task: Some(reminder_task),
    };

    let router = Router::new()
        .route("/v1/copilot/health", get(handle_health))
        .route("/v1/copilot/snapshot", get(handle_snapshot))
        .route("/v1/copilot/delta", get(handle_delta))
        .route("/v1/copilot/docs", post(handle_push_doc))
        .route("/v1/copilot/push", post(handle_push_batch))
        .route("/v1/copilot/notify", post(handle_notify))
        .route("/v1/copilot/stream", get(handle_stream))
        .layer(DefaultBodyLimit::max(MAX_HUB_HTTP_BODY_BYTES))
        .with_state(state);

    Ok((listener, local_addr, router, handle))
}

/// Serve a bound Hub listener until `shutdown` signals `true`.
pub async fn serve_hub_http(
    listener: TcpListener,
    router: Router,
    mut shutdown: watch::Receiver<bool>,
) -> Result<(), CopilotError> {
    let local_addr = listener
        .local_addr()
        .map_err(|err| CopilotError::Hub(format!("read hub local_addr: {err}")))?;
    tracing::info!(%local_addr, "desktop-copilot hub listening over Tailscale");
    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        let _ = shutdown.wait_for(|v| *v).await;
    })
    .await
    .map_err(|err| CopilotError::Hub(format!("serve copilot hub: {err}")))
}

/// Supervise the Hub HTTP listener with bounded exponential retry if Tailscale is
/// still coming up at boot, shutting down cleanly when `shutdown` becomes `true`.
pub async fn supervise_hub_http(
    hub_cfg: HubConfig,
    store: Arc<HubStore>,
    clock: Arc<dyn Clock>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<(), CopilotError> {
    let mut backoff = Duration::from_secs(1);
    let max_backoff = Duration::from_secs(30);

    loop {
        if *shutdown.borrow() {
            return Ok(());
        }
        match bind_hub_http(&hub_cfg, Arc::clone(&store), Arc::clone(&clock)).await {
            Ok((listener, addr, router, handle)) => {
                tracing::info!(%addr, "bound desktop-copilot hub");
                let started = Instant::now();
                let mut forward_rx = shutdown.clone();
                let handle_shutdown_tx = handle.shutdown_tx.clone();
                let handle_notify = Arc::clone(&handle.reminder_notify);
                let forward_task = tokio::spawn(async move {
                    if forward_rx.wait_for(|v| *v).await.is_ok() {
                        let _ = handle_shutdown_tx.send(true);
                        handle_notify.notify_one();
                    }
                });
                let res = serve_hub_http(listener, router, shutdown.clone()).await;
                forward_task.abort();
                handle.shutdown().await;
                if *shutdown.borrow() {
                    return res;
                }
                if started.elapsed() >= Duration::from_secs(5) {
                    backoff = Duration::from_secs(1);
                }
                if let Err(err) = res {
                    tracing::warn!(%err, "copilot hub listener exited; restarting after backoff");
                }
            }
            Err(err) => {
                tracing::warn!(%err, retry_secs = backoff.as_secs(), "copilot hub bind failed; retrying");
            }
        }
        tokio::select! {
            biased;
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    return Ok(());
                }
            }
            () = tokio::time::sleep(backoff) => {}
        }
        backoff = backoff.saturating_mul(2).min(max_backoff);
    }
}

fn spawn_hub_reminder_loop(
    state: Arc<HubState>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut wal_checkpoint_interval = tokio::time::interval(WAL_CHECKPOINT_INTERVAL);
        wal_checkpoint_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        wal_checkpoint_interval.tick().await;

        loop {
            if *shutdown_rx.borrow() {
                break;
            }
            let now = state.clock.now();
            let store = Arc::clone(&state.store);
            let due_res = tokio::task::spawn_blocking(move || store.claim_due_reminders(now)).await;
            match due_res {
                Ok(Ok(claimed)) => {
                    let connected = state.connected_host_list();
                    for (rec, seq) in claimed {
                        let requested_target = rec
                            .target_host
                            .clone()
                            .unwrap_or_else(|| DEFAULT_REMINDER_TARGET_HOST.to_string());
                        let resolved = state
                            .store
                            .resolve_delivery_target(&requested_target, &connected)
                            .ok()
                            .flatten();
                        match resolved {
                            Some(target_alias) => {
                                let ev = HubStreamEvent::ReminderFired {
                                    reminder: rec,
                                    fired_at: now,
                                    resolved_target: target_alias,
                                    hub_seq: seq,
                                };
                                let _ = state.events_tx.send(ev);
                            }
                            None => {
                                let ev = HubStreamEvent::ReminderFired {
                                    reminder: rec,
                                    fired_at: now,
                                    resolved_target: requested_target.clone(),
                                    hub_seq: seq,
                                };
                                if let Err(err) =
                                    state.store.enqueue_delivery(&requested_target, &ev)
                                {
                                    tracing::warn!(%err, "failed queuing reminder delivery for offline fleet");
                                }
                                let _ = state.events_tx.send(HubStreamEvent::Delta {
                                    hub_seq: seq,
                                    origin_host: "hub".to_string(),
                                });
                            }
                        }
                    }
                }
                Ok(Err(err)) => {
                    tracing::warn!(%err, "hub reminder scheduler claim_due_reminders failed");
                }
                Err(err) => {
                    tracing::warn!(%err, "hub reminder scheduler worker join failed");
                }
            }

            let next_store = Arc::clone(&state.store);
            let next_at =
                tokio::task::spawn_blocking(move || next_store.next_pending_reminder_at())
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .flatten();

            match next_at {
                None => {
                    tokio::select! {
                        () = state.reminder_notify.notified() => {}
                        _ = wal_checkpoint_interval.tick() => {
                            run_passive_wal_checkpoint(&state.store).await;
                        }
                        changed = shutdown_rx.changed() => {
                            if changed.is_err() || *shutdown_rx.borrow() {
                                break;
                            }
                        }
                    }
                }
                Some(fire_at) => {
                    let now = state.clock.now();
                    let wait = match (fire_at - now).to_std() {
                        Ok(dur) => dur.min(REMINDER_MAX_SLEEP_SLICE),
                        Err(_) => Duration::from_millis(50),
                    };
                    let timer = tokio::time::sleep(wait);
                    tokio::pin!(timer);
                    tokio::select! {
                        () = &mut timer => {}
                        () = state.reminder_notify.notified() => {}
                        _ = wal_checkpoint_interval.tick() => {
                            run_passive_wal_checkpoint(&state.store).await;
                        }
                        changed = shutdown_rx.changed() => {
                            if changed.is_err() || *shutdown_rx.borrow() {
                                break;
                            }
                        }
                    }
                }
            }
        }
    })
}

async fn run_passive_wal_checkpoint(store: &Arc<HubStore>) {
    let cp_store = Arc::clone(store);
    match tokio::task::spawn_blocking(move || cp_store.checkpoint_wal_passive()).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            tracing::warn!(%err, "periodic hub WAL passive checkpoint failed");
        }
        Err(err) => {
            tracing::warn!(%err, "periodic hub WAL checkpoint worker join failed");
        }
    }
}

// ---------------------------------------------------------------------------
// Auth & HTTP handlers
// ---------------------------------------------------------------------------

async fn verify_auth(
    state: &Arc<HubState>,
    peer: SocketAddr,
    headers: &HeaderMap,
) -> Result<(), (StatusCode, Json<Value>)> {
    let auth = headers
        .get(header::AUTHORIZATION)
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
            .map_err(|err| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("whois worker failed: {err}") })),
                )
            })?;
        if let Err(reason) = res {
            return Err((StatusCode::FORBIDDEN, Json(json!({ "error": reason }))));
        }
    }
    Ok(())
}

fn hub_err_response(err: CopilotError) -> (StatusCode, Json<Value>) {
    let status = match &err {
        CopilotError::InvalidInput(_) | CopilotError::Config(_) => StatusCode::BAD_REQUEST,
        CopilotError::PolicyDenied(_) => StatusCode::FORBIDDEN,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, Json(json!({ "error": err.to_string() })))
}

async fn handle_health(
    State(state): State<Arc<HubState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Result<Json<HubHealth>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let store = Arc::clone(&state.store);
    let (hub_seq, pending_reminders) = tokio::task::spawn_blocking(move || {
        Ok::<_, CopilotError>((store.current_seq()?, store.pending_reminder_count()?))
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
    })?
    .map_err(hub_err_response)?;

    Ok(Json(HubHealth {
        ok: true,
        version: env!("CARGO_PKG_VERSION").to_string(),
        hub_seq,
        connected_hosts: state.connected_host_list(),
        pending_reminders,
    }))
}

async fn handle_snapshot(
    State(state): State<Arc<HubState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let store = Arc::clone(&state.store);
    let snap = tokio::task::spawn_blocking(move || store.snapshot())
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?
        .map_err(hub_err_response)?;
    Ok(Json(
        serde_json::to_value(snap).unwrap_or_else(|_| json!({})),
    ))
}

#[derive(Debug, Deserialize)]
struct DeltaQuery {
    #[serde(default)]
    since_seq: i64,
}

async fn handle_delta(
    State(state): State<Arc<HubState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(query): Query<DeltaQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let store = Arc::clone(&state.store);
    let since_seq = query.since_seq.max(0);
    let delta = tokio::task::spawn_blocking(move || store.delta(since_seq))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?
        .map_err(hub_err_response)?;
    Ok(Json(
        serde_json::to_value(delta).unwrap_or_else(|_| json!({})),
    ))
}

async fn handle_push_doc(
    State(state): State<Arc<HubState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<HubDocPushRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let origin = req.origin_host.clone();
    let store = Arc::clone(&state.store);
    let resp = tokio::task::spawn_blocking(move || store.push_doc(req))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?
        .map_err(hub_err_response)?;

    let _ = state.events_tx.send(HubStreamEvent::DocUpdated {
        doc_key: resp.doc.doc_key.clone(),
        rev: resp.doc.rev,
        hub_seq: resp.hub_seq,
        origin_host: origin,
    });

    Ok(Json(
        serde_json::to_value(resp).unwrap_or_else(|_| json!({})),
    ))
}

async fn handle_push_batch(
    State(state): State<Arc<HubState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(batch): Json<HubPushBatch>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let origin = batch.origin_host.trim().to_string();
    let had_reminders = !batch.reminders.is_empty();
    let presence_update = batch.presence.clone().map(|mut p| {
        if p.host_alias.trim().is_empty() {
            p.host_alias = origin.clone();
        }
        p.updated_at = state.clock.now();
        p
    });
    let store = Arc::clone(&state.store);
    let ack = tokio::task::spawn_blocking(move || store.apply_push_batch(batch))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?
        .map_err(hub_err_response)?;

    if had_reminders {
        state.reminder_notify.notify_one();
    }
    if ack.presence_changed
        && let Some(pres) = presence_update
    {
        let _ = state.events_tx.send(HubStreamEvent::PresenceUpdated {
            presence: pres.clone(),
        });
        // Only drain queued deliveries when this host actually holds an open `/v1/copilot/stream`
        // subscription; otherwise leave them durably queued until `handle_stream` connects.
        if !pres.screen_locked && state.is_host_connected(&pres.host_alias) {
            let drain_store = Arc::clone(&state.store);
            let alias = pres.host_alias.clone();
            if let Ok(Ok(queued)) = tokio::task::spawn_blocking(move || {
                drain_store.drain_deliveries_for_host(&alias, true)
            })
            .await
            {
                for item in queued {
                    let ev = rewrite_resolved_target(item.event, &pres.host_alias);
                    let _ = state.events_tx.send(ev);
                }
            }
        }
    }
    if ack.mutated {
        let _ = state.events_tx.send(HubStreamEvent::Delta {
            hub_seq: ack.hub_seq,
            origin_host: origin,
        });
    }

    Ok(Json(
        serde_json::to_value(ack).unwrap_or_else(|_| json!({})),
    ))
}

async fn handle_notify(
    State(state): State<Arc<HubState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<HubNotifyRequest>,
) -> Result<Json<HubNotifyResponse>, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let target_host = validate_target_host(&req.target_host).map_err(hub_err_response)?;
    let clean = sanitize_notification(&req.notification).map_err(hub_err_response)?;
    let notification = NotificationRequest {
        title: clean.title,
        body: clean.body,
        subtitle: clean.subtitle,
        sound: clean.sound,
        toast: req.notification.toast,
        badge: req.notification.badge,
    };
    let origin_host = req.origin_host.trim();
    let origin_host = if origin_host.is_empty() {
        "unknown".to_string()
    } else {
        origin_host.to_string()
    };

    let connected = state.connected_host_list();
    let store = Arc::clone(&state.store);
    let target_for_resolve = target_host.clone();
    let resolved = tokio::task::spawn_blocking(move || {
        store.resolve_delivery_target(&target_for_resolve, &connected)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
    })?
    .map_err(hub_err_response)?;

    let sent_at = state.clock.now();
    if let Some(resolved_alias) = resolved
        && state.is_host_connected(&resolved_alias)
    {
        let ev = HubStreamEvent::Notification {
            notification,
            origin_host,
            resolved_target: resolved_alias.clone(),
            sent_at,
        };
        let _ = state.events_tx.send(ev);
        return Ok(Json(HubNotifyResponse {
            delivered: true,
            queued: false,
            resolved_target: Some(resolved_alias),
        }));
    }

    let ev = HubStreamEvent::Notification {
        notification,
        origin_host,
        resolved_target: target_host.clone(),
        sent_at,
    };
    let queue_store = Arc::clone(&state.store);
    let target_for_queue = target_host.clone();
    tokio::task::spawn_blocking(move || queue_store.enqueue_delivery(&target_for_queue, &ev))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?
        .map_err(hub_err_response)?;

    Ok(Json(HubNotifyResponse {
        delivered: false,
        queued: true,
        resolved_target: None,
    }))
}

fn rewrite_resolved_target(event: HubStreamEvent, host_alias: &str) -> HubStreamEvent {
    match event {
        HubStreamEvent::ReminderFired {
            reminder,
            fired_at,
            resolved_target: _,
            hub_seq,
        } => HubStreamEvent::ReminderFired {
            reminder,
            fired_at,
            resolved_target: host_alias.to_string(),
            hub_seq,
        },
        HubStreamEvent::Notification {
            notification,
            origin_host,
            resolved_target: _,
            sent_at,
        } => HubStreamEvent::Notification {
            notification,
            origin_host,
            resolved_target: host_alias.to_string(),
            sent_at,
        },
        other => other,
    }
}

#[derive(Debug, Deserialize)]
struct StreamQuery {
    #[serde(default)]
    host: Option<String>,
    #[serde(default)]
    since_seq: i64,
}

async fn handle_stream(
    State(state): State<Arc<HubState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(query): Query<StreamQuery>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    verify_auth(&state, peer, &headers).await?;
    let host_alias = query
        .host
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_string();
    let since_seq = query.since_seq.max(0);

    let rx = state.events_tx.subscribe();
    state.register_connected_host(&host_alias);
    let guard = ConnectedHostGuard {
        state: Arc::clone(&state),
        host: host_alias.clone(),
    };

    let store = Arc::clone(&state.store);
    let alias_for_init = host_alias.clone();
    let (hub_seq, initial_queued) = tokio::task::spawn_blocking(move || {
        let seq = store.current_seq()?;
        let unlocked = store
            .list_presence()
            .ok()
            .and_then(|list| {
                list.into_iter()
                    .find(|p| p.host_alias.eq_ignore_ascii_case(&alias_for_init))
            })
            .is_none_or(|p| !p.screen_locked);
        let queued = store.drain_deliveries_for_host(&alias_for_init, unlocked)?;
        Ok::<_, CopilotError>((seq, queued))
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
    })?
    .map_err(hub_err_response)?;

    let mut initial_events: Vec<HubStreamEvent> = vec![HubStreamEvent::Hello {
        hub_seq,
        server_version: env!("CARGO_PKG_VERSION").to_string(),
    }];
    if hub_seq > since_seq {
        initial_events.push(HubStreamEvent::Delta {
            hub_seq,
            origin_host: "hub".to_string(),
        });
    }
    for item in initial_queued {
        initial_events.push(rewrite_resolved_target(item.event, &host_alias));
    }

    let initial_iter = initial_events.into_iter();
    let hb_interval = tokio::time::interval(STREAM_HEARTBEAT_INTERVAL);
    let shutdown_rx = state.shutdown_rx.clone();
    let body_stream = stream::unfold(
        (initial_iter, rx, hb_interval, shutdown_rx, guard),
        |(mut init, mut rx, mut hb, mut shutdown, guard)| async move {
            if *shutdown.borrow() {
                return None;
            }
            if let Some(ev) = init.next() {
                return Some((encode_ndjson_chunk(&ev), (init, rx, hb, shutdown, guard)));
            }
            loop {
                tokio::select! {
                    biased;
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            return None;
                        }
                    }
                    recv = rx.recv() => {
                        match recv {
                            Ok(ev) => {
                                if let HubStreamEvent::Notification {
                                    ref resolved_target,
                                    ..
                                } = ev
                                    && !resolved_target.eq_ignore_ascii_case(&guard.host)
                                {
                                    continue;
                                }
                                return Some((encode_ndjson_chunk(&ev), (init, rx, hb, shutdown, guard)));
                            }
                            Err(broadcast::error::RecvError::Lagged(_)) => {
                                let seq = guard.state.store.current_seq().unwrap_or(0);
                                let ev = HubStreamEvent::Delta {
                                    hub_seq: seq,
                                    origin_host: "hub".to_string(),
                                };
                                return Some((encode_ndjson_chunk(&ev), (init, rx, hb, shutdown, guard)));
                            }
                            Err(broadcast::error::RecvError::Closed) => return None,
                        }
                    }
                    _ = hb.tick() => {
                        let seq = guard.state.store.current_seq().unwrap_or(0);
                        let ev = HubStreamEvent::Heartbeat {
                            hub_seq: seq,
                            timestamp: guard.state.clock.now(),
                        };
                        return Some((encode_ndjson_chunk(&ev), (init, rx, hb, shutdown, guard)));
                    }
                }
            }
        },
    );

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from_stream(body_stream))
        .map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("build hub stream response: {err}") })),
            )
        })
}

fn encode_ndjson_chunk(event: &HubStreamEvent) -> Result<Vec<u8>, std::io::Error> {
    let mut line = serde_json::to_vec(event).unwrap_or_else(|_| b"{}".to_vec());
    line.push(b'\n');
    Ok(line)
}
