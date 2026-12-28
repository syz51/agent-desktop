//! Offline-first Fleet Copilot Spoke client (`HubSyncClient`) and background
//! sync worker (`HubSyncWorker`).
//!
//! Latency guarantee:
//! - Interactive HUD turns NEVER block on Hub network I/O; they read/write the
//!   local mirror (`MemoryStore`) first and wake `HubSyncWorker` asynchronously.
//! - Outbound NDJSON stream (`/v1/copilot/stream`) pushes real-time deltas, doc
//!   updates, and Hub-scheduled reminder deliveries with automatic reconnect backoff.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use desktop_core::Clock;
use desktop_proto::resolve_token;
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, mpsc, watch};

use crate::hub::merge::{DocMergeOutcome, merge_profile_markdown, merge_shared_toml, sha256_hex};
use crate::hub::{
    DOC_KEY_PROFILE, DOC_KEY_SHARED_CONFIG, FleetContextState, HostPresence, HubDelta, HubDoc,
    HubDocPushRequest, HubDocPushResponse, HubHealth, HubNotifyRequest, HubNotifyResponse,
    HubPushAck, HubPushBatch, HubSnapshot, HubStreamEvent, parse_playbook_doc_key,
    playbook_doc_key,
};
use crate::memory::{DEFAULT_PROFILE_TEMPLATE, MemoryStore};
use crate::notify::NotificationRequest;
use crate::types::{CopilotConfig, CopilotError, HubRole, ReminderRecord};

const MAX_OUTBOX_BATCH: usize = 100;
const MAX_OUTBOX_FLUSH_ROUNDS: usize = 100;
const MAX_STREAM_LINE_BYTES: usize = 8 * 1024 * 1024;
const DOC_META_KEY_PREFIX: &str = "hub_doc_state:";
/// Minimum keepalive interval (seconds) before re-pushing unchanged spoke presence.
pub const PRESENCE_KEEPALIVE_SECS: i64 = 300;
/// Minimum fallback periodic sync interval (seconds) while the NDJSON stream is connected.
pub const CONNECTED_FALLBACK_MIN_SECS: u64 = 300;

/// Compute the relaxed periodic fallback sync interval (seconds) while the NDJSON stream is healthy.
#[must_use]
pub fn connected_fallback_interval_secs(sync_interval_secs: u64) -> u64 {
    sync_interval_secs.saturating_mul(10).clamp(
        CONNECTED_FALLBACK_MIN_SECS,
        crate::types::MAX_HUB_SYNC_INTERVAL_SECS,
    )
}

/// Live snapshot of spoke-to-hub synchronization health (0 ms lock-free read for CLI/HUD).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubSyncStatus {
    pub role: HubRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_alias: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hub_url: Option<String>,
    pub connected: bool,
    pub last_hub_seq: i64,
    pub queued_outbox: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_sync_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peers_presence: Vec<HostPresence>,
}

/// Real-time fleet events forwarded from `HubSyncWorker` to the local HUD coordinator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HubDeliveryEvent {
    /// One or more synced docs (`profile.md`, `playbooks/*.md`, `copilot.shared.toml`) changed
    /// on the local mirror; HUD should schedule a deferred soft reload when idle.
    DocsUpdated {
        doc_keys: Vec<String>,
        conflict_paths: Vec<PathBuf>,
    },
    /// Hub-scheduled reminder fired and resolved to this host for delivery.
    ReminderFired {
        reminder: ReminderRecord,
        fired_at: DateTime<Utc>,
    },
    /// Hub-routed notification targeted to this host for delivery.
    Notification {
        notification: NotificationRequest,
        origin_host: String,
    },
    /// Tracked thread state changed from another host; HUD should refresh its badge count.
    ThreadsUpdated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SyncedDocMeta {
    rev: i64,
    sha256: String,
    content: String,
}

/// Thin async HTTP + NDJSON client talking to `/v1/copilot/*` on the Fleet Hub.
#[derive(Debug, Clone)]
pub struct HubSyncClient {
    base_url: String,
    token: String,
    http: reqwest::Client,
    stream_http: reqwest::Client,
}

impl HubSyncClient {
    /// Build a `HubSyncClient` from `CopilotConfig::hub`.
    pub fn from_config(cfg: &CopilotConfig) -> Result<Self, CopilotError> {
        let base_url = cfg
            .hub
            .normalized_url()
            .ok_or_else(|| CopilotError::Config("hub.url is required for spoke sync".into()))?;
        let home = dirs::home_dir();
        let token = resolve_token(
            cfg.hub.token.as_deref(),
            cfg.hub.token_file.as_deref(),
            home.as_deref(),
        )
        .map_err(|err| CopilotError::Config(format!("hub spoke bearer token: {err}")))?;
        Self::new(
            base_url,
            token,
            Duration::from_millis(cfg.hub.connect_timeout_ms),
        )
    }

    /// Construct a `HubSyncClient` with explicit base URL, bearer token, and connect timeout.
    pub fn new(
        base_url: String,
        token: String,
        connect_timeout: Duration,
    ) -> Result<Self, CopilotError> {
        let request_timeout =
            Duration::from_secs(10).max(connect_timeout.saturating_add(Duration::from_secs(5)));
        let http = reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .timeout(request_timeout)
            .build()
            .map_err(|err| CopilotError::Hub(format!("build hub http client: {err}")))?;
        let stream_http = reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .build()
            .map_err(|err| CopilotError::Hub(format!("build hub stream client: {err}")))?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            token,
            http,
            stream_http,
        })
    }

    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub async fn health(&self) -> Result<HubHealth, CopilotError> {
        let url = format!("{}/v1/copilot/health", self.base_url);
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&self.token)
            .send()
            .await
            .map_err(|err| CopilotError::Hub(format!("GET {url}: {err}")))?;
        decode_json_response(resp, &url).await
    }

    pub async fn snapshot(&self) -> Result<HubSnapshot, CopilotError> {
        let url = format!("{}/v1/copilot/snapshot", self.base_url);
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&self.token)
            .send()
            .await
            .map_err(|err| CopilotError::Hub(format!("GET {url}: {err}")))?;
        decode_json_response(resp, &url).await
    }

    pub async fn delta(&self, since_seq: i64) -> Result<HubDelta, CopilotError> {
        let url = format!("{}/v1/copilot/delta?since_seq={since_seq}", self.base_url);
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&self.token)
            .send()
            .await
            .map_err(|err| CopilotError::Hub(format!("GET {url}: {err}")))?;
        decode_json_response(resp, &url).await
    }

    pub async fn push_doc(
        &self,
        req: &HubDocPushRequest,
    ) -> Result<HubDocPushResponse, CopilotError> {
        let url = format!("{}/v1/copilot/docs", self.base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&self.token)
            .json(req)
            .send()
            .await
            .map_err(|err| CopilotError::Hub(format!("POST {url}: {err}")))?;
        decode_json_response(resp, &url).await
    }

    pub async fn push_batch(&self, batch: &HubPushBatch) -> Result<HubPushAck, CopilotError> {
        let url = format!("{}/v1/copilot/push", self.base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&self.token)
            .json(batch)
            .send()
            .await
            .map_err(|err| CopilotError::Hub(format!("POST {url}: {err}")))?;
        decode_json_response(resp, &url).await
    }

    pub async fn send_notification(
        &self,
        req: &HubNotifyRequest,
    ) -> Result<HubNotifyResponse, CopilotError> {
        let url = format!("{}/v1/copilot/notify", self.base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&self.token)
            .json(req)
            .send()
            .await
            .map_err(|err| CopilotError::Hub(format!("POST {url}: {err}")))?;
        decode_json_response(resp, &url).await
    }

    pub async fn open_stream(
        &self,
        host_alias: &str,
        since_seq: i64,
    ) -> Result<HubEventStream, CopilotError> {
        let url = format!(
            "{}/v1/copilot/stream?host={}&since_seq={since_seq}",
            self.base_url,
            url_encode_component(host_alias)
        );
        let resp = self
            .stream_http
            .get(&url)
            .bearer_auth(&self.token)
            .send()
            .await
            .map_err(|err| CopilotError::Hub(format!("GET {url}: {err}")))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(CopilotError::Hub(format!(
                "hub stream rejected ({status}): {}",
                body.trim()
            )));
        }
        Ok(HubEventStream {
            response: resp,
            buf: Vec::new(),
        })
    }
}

/// NDJSON stream reader returned by [`HubSyncClient::open_stream`].
pub struct HubEventStream {
    response: reqwest::Response,
    buf: Vec<u8>,
}

impl HubEventStream {
    /// Read the next [`HubStreamEvent`], returning `Ok(None)` when closed cleanly.
    pub async fn next_event(&mut self) -> Result<Option<HubStreamEvent>, CopilotError> {
        loop {
            if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
                let trimmed = String::from_utf8_lossy(&line_bytes);
                let trimmed = trimmed.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let ev: HubStreamEvent = serde_json::from_str(trimmed)
                    .map_err(|err| CopilotError::Hub(format!("decode hub stream event: {err}")))?;
                return Ok(Some(ev));
            }
            match self.response.chunk().await {
                Ok(Some(chunk)) => {
                    if self.buf.len().saturating_add(chunk.len()) > MAX_STREAM_LINE_BYTES {
                        return Err(CopilotError::Hub(
                            "hub stream line exceeds 8 MiB limit".into(),
                        ));
                    }
                    self.buf.extend_from_slice(&chunk);
                }
                Ok(None) => {
                    if self.buf.is_empty() {
                        return Ok(None);
                    }
                    let tail = String::from_utf8_lossy(&self.buf);
                    let trimmed = tail.trim();
                    if trimmed.is_empty() {
                        self.buf.clear();
                        return Ok(None);
                    }
                    let ev: HubStreamEvent = serde_json::from_str(trimmed).map_err(|err| {
                        CopilotError::Hub(format!("decode trailing hub stream event: {err}"))
                    })?;
                    self.buf.clear();
                    return Ok(Some(ev));
                }
                Err(err) => {
                    return Err(CopilotError::Hub(format!("hub stream read error: {err}")));
                }
            }
        }
    }
}

/// Cloneable control & status handle for a running [`HubSyncWorker`].
#[derive(Clone)]
pub struct HubSyncHandle {
    notifier: Arc<Notify>,
    status: Arc<Mutex<HubSyncStatus>>,
    presence_state: Arc<Mutex<LocalPresenceState>>,
    shutdown_tx: watch::Sender<bool>,
}

impl std::fmt::Debug for HubSyncHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubSyncHandle")
            .field("status", &self.status())
            .finish()
    }
}

#[derive(Debug, Clone)]
struct LocalPresenceState {
    screen_locked: bool,
    hud_open: bool,
    last_activity_at: DateTime<Utc>,
}

impl HubSyncHandle {
    /// Wake the background sync worker immediately after a local edit/turn (`0 ms`).
    pub fn notify_local_change(&self) {
        self.notifier.notify_one();
    }

    /// Return the underlying [`Notify`] handle (e.g. to wire into `AgyStreamSession`).
    #[must_use]
    pub fn notifier(&self) -> Arc<Notify> {
        Arc::clone(&self.notifier)
    }

    /// Update this spoke's presence state (e.g. HUD opened, prompt submitted, voice triggered)
    /// and wake the background sync worker to publish it asynchronously.
    pub fn report_presence(&self, screen_locked: bool, hud_open: bool, now: DateTime<Utc>) {
        if let Ok(mut guard) = self.presence_state.lock() {
            guard.screen_locked = screen_locked;
            guard.hud_open = hud_open;
            if !screen_locked {
                guard.last_activity_at = now;
            }
        }
        self.notifier.notify_one();
    }

    /// Read the latest cached [`HubSyncStatus`] without any network I/O (`0 ms`).
    #[must_use]
    pub fn status(&self) -> HubSyncStatus {
        self.status.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Signal the background sync worker to shut down.
    pub fn request_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        self.notifier.notify_one();
    }
}

#[derive(Debug, Clone, Default)]
struct SpokePushCache {
    /// `(screen_locked, hud_open, last_activity_at, pushed_at)` of the last successful presence push.
    last_pushed_presence: Option<(bool, bool, DateTime<Utc>, DateTime<Utc>)>,
    /// SHA-256 signature of the last successfully pushed non-empty tracked threads payload.
    last_pushed_threads_sig: Option<String>,
    /// SHA-256 signature of the last successfully pushed fleet context payload (ignoring `updated_at`).
    last_pushed_fleet_context_sig: Option<String>,
}

/// Background offline-first Fleet Hub synchronization worker for a spoke host.
pub struct HubSyncWorker {
    config: CopilotConfig,
    shared_config_path: PathBuf,
    memory: Arc<MemoryStore>,
    clock: Arc<dyn Clock>,
    client: HubSyncClient,
    notifier: Arc<Notify>,
    status: Arc<Mutex<HubSyncStatus>>,
    presence_state: Arc<Mutex<LocalPresenceState>>,
    push_cache: Mutex<SpokePushCache>,
    stream_connected: AtomicBool,
    bootstrapped: AtomicBool,
}

impl HubSyncWorker {
    /// Construct a new spoke sync worker using `config`, `shared_config_path`
    /// (`copilot.shared.toml`), `memory`, `clock`, and `client`.
    #[must_use]
    pub fn new(
        config: CopilotConfig,
        shared_config_path: PathBuf,
        memory: Arc<MemoryStore>,
        clock: Arc<dyn Clock>,
        client: HubSyncClient,
    ) -> Self {
        let now = clock.now();
        let initial_seq = memory.last_hub_seq().unwrap_or(0);
        let queued = memory.count_unsynced_outbox().unwrap_or(0);
        let status = HubSyncStatus {
            role: config.hub.role,
            host_alias: config.canonical_host_alias().map(ToString::to_string),
            hub_url: Some(client.base_url().to_string()),
            connected: false,
            last_hub_seq: initial_seq,
            queued_outbox: queued,
            last_sync_at: None,
            last_error: None,
            peers_presence: Vec::new(),
        };
        Self {
            config,
            shared_config_path,
            memory,
            clock,
            client,
            notifier: Arc::new(Notify::new()),
            status: Arc::new(Mutex::new(status)),
            presence_state: Arc::new(Mutex::new(LocalPresenceState {
                screen_locked: false,
                hud_open: false,
                last_activity_at: now,
            })),
            push_cache: Mutex::new(SpokePushCache::default()),
            stream_connected: AtomicBool::new(false),
            bootstrapped: AtomicBool::new(initial_seq > 0),
        }
    }

    fn host_alias(&self) -> String {
        self.config
            .canonical_host_alias()
            .map(ToString::to_string)
            .unwrap_or_else(|| self.config.normalize_host(&self.config.default_host))
    }

    fn clear_presence_push_cache(&self) {
        if let Ok(mut cache) = self.push_cache.lock() {
            cache.last_pushed_presence = None;
        }
    }

    fn current_presence(&self, now: DateTime<Utc>) -> HostPresence {
        let alias = self.host_alias();
        let state = self
            .presence_state
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| LocalPresenceState {
                screen_locked: false,
                hud_open: false,
                last_activity_at: now,
            });
        let meta = self.config.fleet_meta.get(&alias).cloned();
        HostPresence {
            host_alias: alias,
            hostname: meta.as_ref().and_then(|m| m.hostname.clone()),
            platform: Some(std::env::consts::OS.to_string()),
            online: true,
            screen_locked: state.screen_locked,
            hud_open: state.hud_open,
            last_activity_at: state.last_activity_at,
            updated_at: now,
            meta,
        }
    }

    /// Execute one full deterministic push + pull sync pass against the Hub.
    ///
    /// Safe to call directly from CLI (`desktop copilot fleet sync`) or tests.
    pub async fn sync_once(&self) -> Result<Vec<HubDeliveryEvent>, CopilotError> {
        self.sync_once_inner(false).await
    }

    async fn sync_once_inner(
        &self,
        force_pull_delta: bool,
    ) -> Result<Vec<HubDeliveryEvent>, CopilotError> {
        match self.sync_once_impl(force_pull_delta).await {
            Ok(deliveries) => Ok(deliveries),
            Err(err) => {
                // Force fresh presence announcement once connectivity returns.
                self.clear_presence_push_cache();
                Err(err)
            }
        }
    }

    async fn sync_once_impl(
        &self,
        force_pull_delta: bool,
    ) -> Result<Vec<HubDeliveryEvent>, CopilotError> {
        let mut deliveries = Vec::new();
        let alias = self.host_alias();
        let mut cur_seq = self.memory.last_hub_seq()?;
        let mut latest_presence: Option<Vec<HostPresence>> = None;

        // 0. Initial bootstrap (`cur_seq <= 0` and not yet bootstrapped): pull Hub's canonical
        //    snapshot BEFORE pushing local docs so a newly joining spoke never overwrites Hub's
        //    canonical docs with `expected_rev = 0`.
        if cur_seq <= 0 && !self.bootstrapped.load(Ordering::Relaxed) {
            let local_desk_empty = self
                .build_desk_push_payload(&alias)
                .map(|p| p.threads.is_empty() && p.fleet_context.is_none())
                .unwrap_or(false);
            let snap = self.client.snapshot().await?;
            let (applied_docs, bootstrap_conflicts) =
                self.apply_bootstrap_docs(&alias, &snap.docs)?;
            if !applied_docs.is_empty() || !bootstrap_conflicts.is_empty() {
                deliveries.push(HubDeliveryEvent::DocsUpdated {
                    doc_keys: applied_docs,
                    conflict_paths: bootstrap_conflicts,
                });
            }
            for ep in &snap.episodes {
                self.memory.upsert_synced_episode(ep)?;
            }
            for ev in &snap.events {
                self.memory.upsert_synced_event(ev)?;
            }
            for rem in &snap.reminders {
                self.memory.upsert_synced_reminder(rem)?;
            }
            if !snap.threads.is_empty() || snap.fleet_context.hub_seq > 0 {
                let threads_changed = self.memory.merge_remote_desk_state(
                    &alias,
                    &snap.threads,
                    Some(&snap.fleet_context),
                )?;
                if threads_changed {
                    deliveries.push(HubDeliveryEvent::ThreadsUpdated);
                }
                if local_desk_empty {
                    self.record_synced_desk_signatures(&alias);
                }
            }
            if snap.hub_seq > cur_seq {
                self.memory.set_last_hub_seq(snap.hub_seq)?;
                cur_seq = snap.hub_seq;
            }
            latest_presence = Some(snap.presence);
            self.bootstrapped.store(true, Ordering::Relaxed);
        }

        // 1. Push any locally edited docs (profile.md, playbooks/*.md, copilot.shared.toml).
        let (doc_conflicts, pushed_doc_updates, pushed_any_doc) =
            self.push_local_doc_changes(&alias).await?;
        if !doc_conflicts.is_empty() || !pushed_doc_updates.is_empty() {
            deliveries.push(HubDeliveryEvent::DocsUpdated {
                doc_keys: pushed_doc_updates,
                conflict_paths: doc_conflicts,
            });
        }

        // 2. Drain local outbox in bounded batches (episodes, events, reminders, ALL non-subagent
        //    threads including remotely-launched peer threads, fleet_context, and presence).
        //    Skip unchanged threads/fleet_context/presence and omit empty `POST /v1/copilot/push`
        //    calls entirely when idle.
        let desk_payload = self.build_desk_push_payload(&alias)?;
        let now = self.clock.now();
        let presence_now = self.current_presence(now);
        let cache_snapshot = self
            .push_cache
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();

        let next_threads_sig = desk_payload.threads_sig;
        let mut threads_pending = match (&next_threads_sig, &cache_snapshot.last_pushed_threads_sig)
        {
            (Some(sig), prev) if prev.as_deref() != Some(sig.as_str()) => {
                Some(desk_payload.threads)
            }
            _ => None,
        };

        let next_ctx_sig = desk_payload.fleet_context_sig;
        let mut ctx_pending = match (&next_ctx_sig, &cache_snapshot.last_pushed_fleet_context_sig) {
            (Some(sig), prev) if prev.as_deref() != Some(sig.as_str()) => {
                desk_payload.fleet_context
            }
            _ => None,
        };

        let should_push_presence = match cache_snapshot.last_pushed_presence {
            None => true,
            Some((prev_locked, prev_hud, prev_activity, pushed_at)) => {
                prev_locked != presence_now.screen_locked
                    || prev_hud != presence_now.hud_open
                    || prev_activity != presence_now.last_activity_at
                    || now < pushed_at
                    || now.signed_duration_since(pushed_at)
                        >= chrono::Duration::seconds(PRESENCE_KEEPALIVE_SECS)
            }
        };
        let next_presence_marker = should_push_presence.then_some((
            presence_now.screen_locked,
            presence_now.hud_open,
            presence_now.last_activity_at,
            now,
        ));
        let mut presence_pending = should_push_presence.then_some(presence_now);
        let mut pushed_mutated = false;

        for _round in 0..MAX_OUTBOX_FLUSH_ROUNDS {
            let episodes = self.memory.unsynced_episodes(MAX_OUTBOX_BATCH)?;
            let events = self.memory.unsynced_events(MAX_OUTBOX_BATCH)?;
            let reminders = self.memory.unsynced_reminders(MAX_OUTBOX_BATCH)?;
            let has_outbox = !episodes.is_empty() || !events.is_empty() || !reminders.is_empty();
            let has_payload = has_outbox
                || threads_pending.is_some()
                || ctx_pending.is_some()
                || presence_pending.is_some();
            if !has_payload {
                break;
            }
            let sent_threads = threads_pending.is_some();
            let sent_ctx = ctx_pending.is_some();
            let sent_presence = presence_pending.is_some();
            let batch = HubPushBatch {
                origin_host: alias.clone(),
                episodes,
                events,
                reminders,
                threads: threads_pending.take().unwrap_or_default(),
                fleet_context: ctx_pending.take(),
                presence: presence_pending.take(),
            };
            let ack = self.client.push_batch(&batch).await?;
            if ack.mutated {
                pushed_mutated = true;
            }
            if (sent_threads || sent_ctx || sent_presence)
                && let Ok(mut cache) = self.push_cache.lock()
            {
                if sent_threads {
                    cache.last_pushed_threads_sig = next_threads_sig.clone();
                }
                if sent_ctx {
                    cache.last_pushed_fleet_context_sig = next_ctx_sig.clone();
                }
                if sent_presence {
                    cache.last_pushed_presence = next_presence_marker;
                }
            }
            let acked_total =
                ack.acked_episodes.len() + ack.acked_events.len() + ack.acked_reminders.len();
            self.memory.mark_episodes_synced(&ack.acked_episodes)?;
            self.memory.mark_events_synced(&ack.acked_events)?;
            self.memory.mark_reminders_synced(&ack.acked_reminders)?;
            if !has_outbox || acked_total == 0 {
                break;
            }
        }

        // 3. Pull incremental remote changes since `cur_seq` when requested, after a mutating
        //    batch/doc push, or while the outbound NDJSON stream is not connected.
        let should_pull_delta = force_pull_delta
            || pushed_any_doc
            || pushed_mutated
            || !self.stream_connected.load(Ordering::Relaxed);
        if should_pull_delta {
            let delta = self.client.delta(cur_seq).await?;
            let new_seq = delta.hub_seq;
            let applied_doc_keys = self.apply_remote_docs(&delta.docs)?;
            if !applied_doc_keys.is_empty() {
                deliveries.push(HubDeliveryEvent::DocsUpdated {
                    doc_keys: applied_doc_keys,
                    conflict_paths: Vec::new(),
                });
            }
            for ep in &delta.episodes {
                self.memory.upsert_synced_episode(ep)?;
            }
            for ev in &delta.events {
                self.memory.upsert_synced_event(ev)?;
            }
            for rem in &delta.reminders {
                self.memory.upsert_synced_reminder(rem)?;
            }
            if !delta.threads.is_empty() || delta.fleet_context.is_some() {
                let threads_changed = self.memory.merge_remote_desk_state(
                    &alias,
                    &delta.threads,
                    delta.fleet_context.as_ref(),
                )?;
                if threads_changed {
                    deliveries.push(HubDeliveryEvent::ThreadsUpdated);
                }
                // Update push signatures after merging remote desk state so we don't echo
                // remote peers' threads/fleet_context back to the Hub on the next sync.
                self.record_synced_desk_signatures(&alias);
            }
            if new_seq > cur_seq {
                self.memory.set_last_hub_seq(new_seq)?;
                cur_seq = new_seq;
            }
            if !delta.presence.is_empty() {
                latest_presence = Some(delta.presence);
            }
        }

        let queued = self.memory.count_unsynced_outbox().unwrap_or(0);
        if let Ok(mut st) = self.status.lock() {
            st.connected = true;
            st.last_hub_seq = cur_seq;
            st.queued_outbox = queued;
            st.last_sync_at = Some(self.clock.now());
            st.last_error = None;
            if let Some(peers) = latest_presence {
                st.peers_presence = peers;
            }
        }
        Ok(deliveries)
    }

    fn build_desk_push_payload(&self, alias: &str) -> Result<DeskPushPayload, CopilotError> {
        let desk = self.memory.load_desk_state()?;
        let threads: Vec<_> = desk
            .active_threads
            .iter()
            .filter(|t| !crate::memory::is_subagent_thread_id(&t.thread_id))
            .map(|t| {
                let mut normalized = t.clone();
                if normalized.host.trim().is_empty()
                    || normalized.host.eq_ignore_ascii_case("local")
                {
                    normalized.host = alias.to_string();
                }
                normalized
            })
            .collect();
        let threads_sig = if threads.is_empty() {
            None
        } else {
            serde_json::to_string(&threads)
                .ok()
                .map(|raw| sha256_hex(&raw))
        };

        let mut known_by_host = desk.known_projects_by_host.clone();
        if !desk.known_projects.is_empty() {
            known_by_host
                .entry(alias.to_string())
                .or_default()
                .extend(desk.known_projects.clone());
        }
        let tagged_files: Vec<String> = desk
            .recent_files
            .iter()
            .map(|p| tag_file_with_host(alias, p))
            .collect();
        let fleet_context = if desk.last_pr.is_some()
            || desk.last_thread_id.is_some()
            || desk.preferred_model.is_some()
            || !tagged_files.is_empty()
            || !desk.recent_actions.is_empty()
            || !known_by_host.is_empty()
        {
            Some(FleetContextState {
                last_pr: desk.last_pr.clone(),
                last_thread_id: desk.last_thread_id.clone(),
                preferred_model: desk.preferred_model.clone(),
                recent_files: tagged_files,
                recent_actions: desk.recent_actions.clone(),
                known_projects_by_host: known_by_host,
                updated_at: desk.updated_at,
                hub_seq: 0,
            })
        } else {
            None
        };
        let fleet_context_sig = fleet_context.as_ref().map(fleet_context_signature);

        Ok(DeskPushPayload {
            threads,
            threads_sig,
            fleet_context,
            fleet_context_sig,
        })
    }

    fn record_synced_desk_signatures(&self, alias: &str) {
        if let Ok(payload) = self.build_desk_push_payload(alias)
            && let Ok(mut cache) = self.push_cache.lock()
        {
            cache.last_pushed_threads_sig = payload.threads_sig;
            cache.last_pushed_fleet_context_sig = payload.fleet_context_sig;
        }
    }

    async fn push_local_doc_changes(
        &self,
        alias: &str,
    ) -> Result<(Vec<PathBuf>, Vec<String>, bool), CopilotError> {
        let mut conflict_paths = Vec::new();
        let mut merged_keys = Vec::new();
        let mut pushed_any = false;

        // Check `profile.md` if it exists on disk.
        if self.config.profile_path.is_file()
            && let Ok(content) = std::fs::read_to_string(&self.config.profile_path)
            && content.trim() != DEFAULT_PROFILE_TEMPLATE.trim()
            && self
                .maybe_push_single_doc(
                    DOC_KEY_PROFILE,
                    &self.config.profile_path,
                    &content,
                    alias,
                    &mut merged_keys,
                    &mut conflict_paths,
                )
                .await?
        {
            pushed_any = true;
        }

        // Check `copilot.shared.toml` if it exists on disk.
        if self.shared_config_path.is_file()
            && let Ok(content) = std::fs::read_to_string(&self.shared_config_path)
            && self
                .maybe_push_single_doc(
                    DOC_KEY_SHARED_CONFIG,
                    &self.shared_config_path,
                    &content,
                    alias,
                    &mut merged_keys,
                    &mut conflict_paths,
                )
                .await?
        {
            pushed_any = true;
        }

        // Check local playbooks (`playbooks/<slug>.md`).
        for slug in self.memory.list_playbooks()? {
            let path = self.config.playbooks_dir.join(format!("{slug}.md"));
            if let Ok(content) = std::fs::read_to_string(&path) {
                let key = playbook_doc_key(&slug);
                if self
                    .maybe_push_single_doc(
                        &key,
                        &path,
                        &content,
                        alias,
                        &mut merged_keys,
                        &mut conflict_paths,
                    )
                    .await?
                {
                    pushed_any = true;
                }
            }
        }

        Ok((conflict_paths, merged_keys, pushed_any))
    }

    async fn maybe_push_single_doc(
        &self,
        doc_key: &str,
        local_path: &Path,
        content: &str,
        alias: &str,
        merged_keys: &mut Vec<String>,
        conflict_paths: &mut Vec<PathBuf>,
    ) -> Result<bool, CopilotError> {
        let sha = sha256_hex(content);
        let prev = self.load_synced_doc_meta(doc_key);
        if prev.as_ref().is_some_and(|m| m.sha256 == sha) {
            return Ok(false);
        }
        let expected_rev = prev.as_ref().map_or(0, |m| m.rev);
        let base_content = prev.map(|m| m.content);
        let resp = self
            .client
            .push_doc(&HubDocPushRequest {
                doc_key: doc_key.to_string(),
                expected_rev,
                base_content,
                content: content.to_string(),
                origin_host: alias.to_string(),
                deleted: false,
            })
            .await?;

        if resp.doc.sha256 != sha {
            // Hub produced a merged document: write merged result back to local mirror.
            self.write_mirrored_doc(doc_key, &resp.doc.content, false)?;
            merged_keys.push(doc_key.to_string());
        }
        if let Some(conflict) = resp.conflict_copy
            && let Ok(cpath) = self
                .memory
                .write_conflict_copy(local_path, alias, &conflict)
        {
            conflict_paths.push(cpath);
        }
        self.save_synced_doc_meta(
            doc_key,
            &SyncedDocMeta {
                rev: resp.doc.rev,
                sha256: resp.doc.sha256,
                content: resp.doc.content,
            },
        )?;
        Ok(true)
    }

    /// Reconcile Hub's canonical docs during initial spoke bootstrap (`last_hub_seq == 0`)
    /// so a newly joining spoke preserves Hub's canonical state while merging local rules or
    /// preserving any divergent local draft as a `.conflict-*.bak` backup.
    fn apply_bootstrap_docs(
        &self,
        alias: &str,
        docs: &[HubDoc],
    ) -> Result<(Vec<String>, Vec<PathBuf>), CopilotError> {
        let mut changed = Vec::new();
        let mut conflict_paths = Vec::new();

        for doc in docs {
            if doc.deleted {
                self.write_mirrored_doc(&doc.doc_key, &doc.content, true)?;
                self.save_synced_doc_meta(
                    &doc.doc_key,
                    &SyncedDocMeta {
                        rev: doc.rev,
                        sha256: doc.sha256.clone(),
                        content: doc.content.clone(),
                    },
                )?;
                changed.push(doc.doc_key.clone());
                continue;
            }

            let local_path = self.local_doc_path(&doc.doc_key);
            let local_existing = local_path
                .as_ref()
                .filter(|p| p.is_file())
                .and_then(|p| std::fs::read_to_string(p).ok());

            // Always record Hub's canonical revision as our synced baseline first so any
            // subsequent push sends `expected_rev = doc.rev` instead of `0`.
            self.save_synced_doc_meta(
                &doc.doc_key,
                &SyncedDocMeta {
                    rev: doc.rev,
                    sha256: doc.sha256.clone(),
                    content: doc.content.clone(),
                },
            )?;

            let Some(local_content) = local_existing else {
                self.write_mirrored_doc(&doc.doc_key, &doc.content, false)?;
                changed.push(doc.doc_key.clone());
                continue;
            };

            if sha256_hex(&local_content) == doc.sha256 {
                continue;
            }

            if doc.doc_key == DOC_KEY_PROFILE {
                if local_content.trim() == DEFAULT_PROFILE_TEMPLATE.trim() {
                    self.write_mirrored_doc(&doc.doc_key, &doc.content, false)?;
                    changed.push(doc.doc_key.clone());
                } else {
                    match merge_profile_markdown(None, &doc.content, &local_content) {
                        DocMergeOutcome::Clean(merged) => {
                            self.write_mirrored_doc(&doc.doc_key, &merged, false)?;
                            changed.push(doc.doc_key.clone());
                        }
                        DocMergeOutcome::ConflictLww { .. } => {
                            // Preserve Hub's canonical profile and back up the joining spoke's draft.
                            if let Some(ref lp) = local_path
                                && let Ok(cp) =
                                    self.memory.write_conflict_copy(lp, alias, &local_content)
                            {
                                conflict_paths.push(cp);
                            }
                            self.write_mirrored_doc(&doc.doc_key, &doc.content, false)?;
                            changed.push(doc.doc_key.clone());
                        }
                    }
                }
            } else if doc.doc_key == DOC_KEY_SHARED_CONFIG {
                // Hub's canonical keys override stale joining spoke keys.
                let merged = merge_shared_toml(&local_content, &doc.content)
                    .unwrap_or_else(|_| doc.content.clone());
                self.write_mirrored_doc(&doc.doc_key, &merged, false)?;
                changed.push(doc.doc_key.clone());
            } else {
                // Playbook: Hub's canonical playbook wins; preserve joining spoke's local draft as `.bak`.
                if let Some(ref lp) = local_path
                    && let Ok(cp) = self.memory.write_conflict_copy(lp, alias, &local_content)
                {
                    conflict_paths.push(cp);
                }
                self.write_mirrored_doc(&doc.doc_key, &doc.content, false)?;
                changed.push(doc.doc_key.clone());
            }
        }

        Ok((changed, conflict_paths))
    }

    fn local_doc_path(&self, doc_key: &str) -> Option<PathBuf> {
        if doc_key == DOC_KEY_PROFILE {
            return Some(self.config.profile_path.clone());
        }
        if doc_key == DOC_KEY_SHARED_CONFIG {
            return Some(self.shared_config_path.clone());
        }
        parse_playbook_doc_key(doc_key)
            .map(|slug| self.config.playbooks_dir.join(format!("{slug}.md")))
    }

    fn apply_remote_docs(&self, docs: &[HubDoc]) -> Result<Vec<String>, CopilotError> {
        let mut changed = Vec::new();
        for doc in docs {
            let prev = self.load_synced_doc_meta(&doc.doc_key);
            if prev
                .as_ref()
                .is_some_and(|m| m.rev >= doc.rev && m.sha256 == doc.sha256)
            {
                continue;
            }
            self.write_mirrored_doc(&doc.doc_key, &doc.content, doc.deleted)?;
            self.save_synced_doc_meta(
                &doc.doc_key,
                &SyncedDocMeta {
                    rev: doc.rev,
                    sha256: doc.sha256.clone(),
                    content: doc.content.clone(),
                },
            )?;
            changed.push(doc.doc_key.clone());
        }
        Ok(changed)
    }

    fn write_mirrored_doc(
        &self,
        doc_key: &str,
        content: &str,
        deleted: bool,
    ) -> Result<(), CopilotError> {
        if doc_key == DOC_KEY_PROFILE {
            if !deleted {
                self.memory.replace_profile_content(content)?;
            }
            return Ok(());
        }
        if doc_key == DOC_KEY_SHARED_CONFIG {
            if deleted {
                let _ = std::fs::remove_file(&self.shared_config_path);
            } else {
                write_private_file(&self.shared_config_path, content)?;
            }
            return Ok(());
        }
        if let Some(slug) = parse_playbook_doc_key(doc_key) {
            if deleted {
                let _ = self.memory.delete_playbook(slug)?;
            } else {
                let _ = self.memory.replace_playbook_content(slug, content)?;
            }
        }
        Ok(())
    }

    fn load_synced_doc_meta(&self, doc_key: &str) -> Option<SyncedDocMeta> {
        let key = format!("{DOC_META_KEY_PREFIX}{doc_key}");
        self.memory
            .get_sync_meta(&key)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str(&raw).ok())
    }

    fn save_synced_doc_meta(
        &self,
        doc_key: &str,
        meta: &SyncedDocMeta,
    ) -> Result<(), CopilotError> {
        let key = format!("{DOC_META_KEY_PREFIX}{doc_key}");
        let raw = serde_json::to_string(meta)
            .map_err(|err| CopilotError::Hub(format!("serialize doc meta: {err}")))?;
        self.memory.set_sync_meta(&key, &raw)
    }

    /// Spawn the background Tokio sync + outbound NDJSON stream worker.
    ///
    /// Returns a cloneable [`HubSyncHandle`] and an unbounded delivery channel for
    /// real-time HUD events (`DocsUpdated`, `ReminderFired`, `ThreadsUpdated`).
    #[must_use]
    pub fn spawn(
        self,
        stop: Arc<AtomicBool>,
    ) -> (HubSyncHandle, mpsc::UnboundedReceiver<HubDeliveryEvent>) {
        let (delivery_tx, delivery_rx) = mpsc::unbounded_channel();
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let handle = HubSyncHandle {
            notifier: Arc::clone(&self.notifier),
            status: Arc::clone(&self.status),
            presence_state: Arc::clone(&self.presence_state),
            shutdown_tx,
        };

        let disconnected_secs = self.config.hub.sync_interval_secs.max(5);
        let disconnected_interval = Duration::from_secs(disconnected_secs);
        let connected_interval =
            Duration::from_secs(connected_fallback_interval_secs(disconnected_secs));
        let alias = self.host_alias();

        tokio::spawn(async move {
            let mut backoff = Duration::from_secs(1);
            let max_backoff = Duration::from_secs(30);
            let mut disconnected_periodic = tokio::time::interval(disconnected_interval);
            disconnected_periodic.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            disconnected_periodic.tick().await;

            // Initial best-effort sync pass (never blocks caller).
            let mut needs_reconnect_sync = !self.run_sync_and_forward(&delivery_tx, true).await;

            loop {
                if stop.load(Ordering::Relaxed) || *shutdown_rx.borrow() {
                    break;
                }

                let cur_seq = self.memory.last_hub_seq().unwrap_or(0);
                match self.client.open_stream(&alias, cur_seq).await {
                    Ok(mut stream) => {
                        backoff = Duration::from_secs(1);
                        self.stream_connected.store(true, Ordering::Relaxed);
                        if let Ok(mut st) = self.status.lock() {
                            st.connected = true;
                            st.last_error = None;
                        }
                        let reconnect_ok = if needs_reconnect_sync {
                            self.clear_presence_push_cache();
                            self.run_sync_and_forward(&delivery_tx, true).await
                        } else {
                            true
                        };
                        if !reconnect_ok {
                            // Reconnect sync failed transiently: drop the stream and retry via
                            // backoff instead of stalling in the 300s+ connected fallback loop.
                            self.stream_connected.store(false, Ordering::Relaxed);
                            self.clear_presence_push_cache();
                            needs_reconnect_sync = true;
                            disconnected_periodic.reset();
                        } else {
                            let mut connected_periodic = tokio::time::interval(connected_interval);
                            connected_periodic
                                .set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                            connected_periodic.tick().await;

                            loop {
                                if stop.load(Ordering::Relaxed) || *shutdown_rx.borrow() {
                                    self.stream_connected.store(false, Ordering::Relaxed);
                                    return;
                                }
                                tokio::select! {
                                    biased;
                                    changed = shutdown_rx.changed() => {
                                        if changed.is_err() || *shutdown_rx.borrow() {
                                            self.stream_connected.store(false, Ordering::Relaxed);
                                            return;
                                        }
                                    }
                                    () = self.notifier.notified() => {
                                        self.run_sync_and_forward(&delivery_tx, false).await;
                                    }
                                    _ = connected_periodic.tick() => {
                                        self.run_sync_and_forward(&delivery_tx, true).await;
                                    }
                                    ev_res = stream.next_event() => {
                                        match ev_res {
                                            Ok(Some(HubStreamEvent::Hello { hub_seq, .. })) => {
                                                if hub_seq > self.memory.last_hub_seq().unwrap_or(0) {
                                                    self.run_sync_and_forward(&delivery_tx, true).await;
                                                }
                                            }
                                            Ok(Some(HubStreamEvent::Delta { hub_seq, origin_host })) => {
                                                let local_seq = self.memory.last_hub_seq().unwrap_or(0);
                                                if hub_seq > local_seq && !origin_host.eq_ignore_ascii_case(&alias) {
                                                    self.run_sync_and_forward(&delivery_tx, true).await;
                                                }
                                            }
                                            Ok(Some(HubStreamEvent::DocUpdated { origin_host, .. })) => {
                                                if !origin_host.eq_ignore_ascii_case(&alias) {
                                                    self.run_sync_and_forward(&delivery_tx, true).await;
                                                }
                                            }
                                            Ok(Some(HubStreamEvent::ReminderFired {
                                                reminder,
                                                fired_at,
                                                resolved_target,
                                                ..
                                            })) => {
                                                let _ = self.memory.upsert_synced_reminder(&reminder);
                                                if resolved_target.eq_ignore_ascii_case(&alias) {
                                                    let _ = delivery_tx.send(HubDeliveryEvent::ReminderFired {
                                                        reminder,
                                                        fired_at,
                                                    });
                                                }
                                            }
                                            Ok(Some(HubStreamEvent::Notification {
                                                notification,
                                                origin_host,
                                                resolved_target,
                                                ..
                                            })) => {
                                                if resolved_target.eq_ignore_ascii_case(&alias) {
                                                    let _ = delivery_tx.send(HubDeliveryEvent::Notification {
                                                        notification,
                                                        origin_host,
                                                    });
                                                }
                                            }
                                            Ok(Some(HubStreamEvent::PresenceUpdated { presence })) => {
                                                if let Ok(mut st) = self.status.lock() {
                                                    if let Some(existing) = st
                                                        .peers_presence
                                                        .iter_mut()
                                                        .find(|p| p.host_alias.eq_ignore_ascii_case(&presence.host_alias))
                                                    {
                                                        *existing = presence;
                                                    } else {
                                                        st.peers_presence.push(presence);
                                                    }
                                                }
                                            }
                                            Ok(Some(HubStreamEvent::Heartbeat { .. })) => {}
                                            Ok(None) => {
                                                tracing::debug!("hub stream closed; reconnecting");
                                                self.stream_connected.store(false, Ordering::Relaxed);
                                                self.clear_presence_push_cache();
                                                needs_reconnect_sync = true;
                                                disconnected_periodic.reset();
                                                break;
                                            }
                                            Err(err) => {
                                                self.stream_connected.store(false, Ordering::Relaxed);
                                                self.clear_presence_push_cache();
                                                needs_reconnect_sync = true;
                                                disconnected_periodic.reset();
                                                self.record_offline_error(&err.to_string());
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(err) => {
                        self.stream_connected.store(false, Ordering::Relaxed);
                        self.clear_presence_push_cache();
                        needs_reconnect_sync = true;
                        self.record_offline_error(&err.to_string());
                    }
                }

                // Offline wait: keep fast `sync_interval_secs` fallback while disconnected,
                // plus instant wakeups on local changes and exponential stream reconnect.
                let timer = tokio::time::sleep(backoff);
                tokio::pin!(timer);
                tokio::select! {
                    biased;
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    () = &mut timer => {}
                    _ = disconnected_periodic.tick() => {
                        self.run_sync_and_forward(&delivery_tx, true).await;
                    }
                    () = self.notifier.notified() => {
                        self.run_sync_and_forward(&delivery_tx, true).await;
                    }
                }
                backoff = backoff.saturating_mul(2).min(max_backoff);
            }
        });

        (handle, delivery_rx)
    }

    async fn run_sync_and_forward(
        &self,
        delivery_tx: &mpsc::UnboundedSender<HubDeliveryEvent>,
        force_pull_delta: bool,
    ) -> bool {
        match self.sync_once_inner(force_pull_delta).await {
            Ok(events) => {
                for ev in events {
                    let _ = delivery_tx.send(ev);
                }
                true
            }
            Err(err) => {
                self.record_offline_error(&err.to_string());
                false
            }
        }
    }

    fn record_offline_error(&self, msg: &str) {
        self.clear_presence_push_cache();
        let queued = self.memory.count_unsynced_outbox().unwrap_or(0);
        if let Ok(mut st) = self.status.lock() {
            st.connected = false;
            st.queued_outbox = queued;
            st.last_error = Some(msg.to_string());
        }
        tracing::debug!(error = %msg, queued, "hub unreachable; continuing offline-first");
    }
}

struct DeskPushPayload {
    threads: Vec<crate::types::TrackedThread>,
    threads_sig: Option<String>,
    fleet_context: Option<FleetContextState>,
    fleet_context_sig: Option<String>,
}

fn fleet_context_signature(ctx: &FleetContextState) -> String {
    let normalized = FleetContextState {
        updated_at: None,
        hub_seq: 0,
        ..ctx.clone()
    };
    sha256_hex(&serde_json::to_string(&normalized).unwrap_or_default())
}

fn tag_file_with_host(alias: &str, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // Preserve already host-tagged entries like `mac-a:/Users/...`.
    if let Some((prefix, rest)) = trimmed.split_once(':')
        && !prefix.is_empty()
        && !prefix.contains('/')
        && (rest.starts_with('/') || rest.starts_with('~'))
    {
        return trimmed.to_string();
    }
    if alias.eq_ignore_ascii_case("local") {
        trimmed.to_string()
    } else {
        format!("{alias}:{trimmed}")
    }
}

fn write_private_file(path: &Path, content: &str) -> Result<(), CopilotError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| {
            CopilotError::Memory(format!("create dir {}: {err}", parent.display()))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, content.as_bytes())
        .map_err(|err| CopilotError::Memory(format!("write {}: {err}", tmp.display())))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        CopilotError::Memory(format!(
            "rename {} -> {}: {err}",
            tmp.display(),
            path.display()
        ))
    })
}

async fn decode_json_response<T: serde::de::DeserializeOwned>(
    resp: reqwest::Response,
    url: &str,
) -> Result<T, CopilotError> {
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(CopilotError::Hub(format!(
            "{url} returned {status}: {}",
            body.trim()
        )));
    }
    resp.json::<T>()
        .await
        .map_err(|err| CopilotError::Hub(format!("decode JSON from {url}: {err}")))
}

fn url_encode_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use chrono::{Duration as ChronoDuration, TimeZone};
    use tempfile::TempDir;

    use super::*;
    use crate::MockClock;
    use crate::hub::server::{bind_hub_http, serve_hub_http};
    use crate::hub::store::HubStore;
    use crate::types::{EpisodicRecord, HubConfig, ReminderInput, SHARED_CONFIG_FILENAME};

    fn t0() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 24, 2, 0, 0)
            .single()
            .expect("valid timestamp")
    }

    async fn wait_until<F, Fut>(timeout: Duration, mut pred: F, on_timeout: impl FnOnce() -> String)
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        tokio::time::timeout(timeout, async {
            loop {
                if pred().await {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{}", on_timeout()));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn two_spokes_sync_docs_episodes_and_single_owner_reminders_over_http_and_stream() {
        let clock = Arc::new(MockClock::new(t0()));
        let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
        let hub_cfg = HubConfig {
            role: HubRole::Hub,
            bind: "127.0.0.1".into(),
            port: 0,
            token: Some("test-fleet-bearer-token-256bit".into()),
            require_tailscale: false,
            allow_non_tailscale: false,
            ..HubConfig::default()
        };
        let (listener, addr, router, hub_handle) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .expect("bind hub");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(async move {
            let _ = serve_hub_http(listener, router, shutdown_rx).await;
        });

        let hub_url = format!("http://{addr}");

        // Configure Spoke A (`mac-a`) and Spoke B (`mac-b`).
        let dir_a = TempDir::new().unwrap();
        let mut cfg_a = CopilotConfig::with_memory_dir(dir_a.path());
        cfg_a.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(hub_url.clone()),
            token: Some("test-fleet-bearer-token-256bit".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_a = Arc::new(MemoryStore::new(cfg_a.clone(), clock.clone()));
        let client_a = HubSyncClient::from_config(&cfg_a).unwrap();
        let worker_a = HubSyncWorker::new(
            cfg_a.clone(),
            dir_a.path().join(SHARED_CONFIG_FILENAME),
            mem_a.clone(),
            clock.clone(),
            client_a,
        );

        let dir_b = TempDir::new().unwrap();
        let mut cfg_b = CopilotConfig::with_memory_dir(dir_b.path());
        cfg_b.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-b".into()),
            url: Some(hub_url.clone()),
            token: Some("test-fleet-bearer-token-256bit".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_b = Arc::new(MemoryStore::new(cfg_b.clone(), clock.clone()));
        let client_b = HubSyncClient::from_config(&cfg_b).unwrap();
        let worker_b = HubSyncWorker::new(
            cfg_b.clone(),
            dir_b.path().join(SHARED_CONFIG_FILENAME),
            mem_b.clone(),
            clock.clone(),
            client_b,
        );

        // Unauthorized token is rejected (401).
        let bad_client = HubSyncClient::new(
            hub_url.clone(),
            "wrong-token".into(),
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(bad_client.health().await.is_err());

        // Spoke A adds a standing rule, a playbook, an episode, and a reminder.
        mem_a
            .append_profile_rule("Prefer Guide Mode overlays over clicking.")
            .unwrap();
        mem_a
            .save_playbook("ci-triage", "# CI Triage\nCheck failing job logs first.\n")
            .unwrap();
        mem_a
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: t0(),
                app: Some("Terminal".into()),
                host: "local".into(),
                summary: "Launched T3 refactor thread on mac-a".into(),
                thread_id: Some("t3-fleet-1".into()),
                pr_url: Some("https://github.com/example/repo/pull/99".into()),
                board_id: None,
                hub_seq: None,
            })
            .unwrap();
        mem_a
            .add_reminder(ReminderInput {
                title: "Check release".into(),
                message: "Verify tag v0.5.0".into(),
                fire_at: t0() + ChronoDuration::seconds(30),
                wake_prompt: Some("Check v0.5.0 CI status".into()),
                target_host: Some("active".into()),
            })
            .unwrap();

        // Spoke A syncs to Hub -> outbox empties.
        worker_a.sync_once().await.expect("spoke A sync");
        assert_eq!(mem_a.count_unsynced_outbox().unwrap(), 0);

        // Spoke B syncs -> immediately receives profile, playbook, episode (FTS5 searchable!), and reminder.
        worker_b.sync_once().await.expect("spoke B sync");
        assert!(
            mem_b
                .load_profile()
                .unwrap()
                .contains("Prefer Guide Mode overlays over clicking.")
        );
        assert_eq!(
            mem_b.list_playbooks().unwrap(),
            vec!["ci-triage".to_string()]
        );
        let hits = mem_b
            .search_episodes("refactor", None, Some("mac-a"), 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.host, "mac-a");
        assert_eq!(mem_b.list_reminders(false, 10).unwrap().len(), 1);

        // Spoke B spawns live stream worker; Hub fires due reminder -> Spoke B receives ReminderFired!
        let stop_b = Arc::new(AtomicBool::new(false));
        let (handle_b, mut rx_b) = worker_b.spawn(stop_b);
        let health_client = HubSyncClient::new(
            hub_url.clone(),
            "test-fleet-bearer-token-256bit".into(),
            Duration::from_secs(5),
        )
        .unwrap();
        wait_until(
            Duration::from_secs(10),
            || async {
                let online_in_store = hub_store
                    .list_presence()
                    .unwrap()
                    .iter()
                    .any(|p| p.host_alias == "mac-b" && p.online);
                online_in_store
                    && health_client
                        .health()
                        .await
                        .is_ok_and(|h| h.connected_hosts.iter().any(|host| host == "mac-b"))
            },
            || {
                format!(
                    "spoke B should register active stream and online presence before reminder fires (status={:?})",
                    handle_b.status()
                )
            },
        )
        .await;

        clock.advance(ChronoDuration::seconds(35));
        hub_handle.notify_reminders_changed();

        let fired = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match rx_b.recv().await {
                    Some(HubDeliveryEvent::ReminderFired { reminder, .. }) => break reminder,
                    Some(_) => continue,
                    None => panic!("delivery channel closed before reminder fired"),
                }
            }
        })
        .await
        .expect("spoke B should receive hub-fired reminder over NDJSON stream");
        assert_eq!(fired.title, "Check release");
        assert_eq!(fired.wake_prompt.as_deref(), Some("Check v0.5.0 CI status"));

        handle_b.request_shutdown();
        let _ = shutdown_tx.send(true);
        hub_handle.shutdown().await;
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn spoke_offline_first_queues_outbox_without_blocking_and_drains_on_hub_recovery() {
        let clock = Arc::new(MockClock::new(t0()));
        let dir = TempDir::new().unwrap();

        // Point spoke at an unreachable loopback port (closed socket).
        let free_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_addr = free_listener.local_addr().unwrap();
        drop(free_listener);

        let mut cfg = CopilotConfig::with_memory_dir(dir.path());
        cfg.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(format!("http://{dead_addr}")),
            token: Some("offline-test-token".into()),
            connect_timeout_ms: 200,
            ..HubConfig::default()
        };
        let mem = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        mem.record_episode(&EpisodicRecord {
            id: 0,
            uid: None,
            timestamp: t0(),
            app: Some("Terminal".into()),
            host: "local".into(),
            summary: "Worked offline on mac-a".into(),
            thread_id: None,
            pr_url: None,
            board_id: None,
            hub_seq: None,
        })
        .unwrap();

        // Local FTS5 search works immediately offline without touching network!
        let local_hits = mem.search_episodes("offline", None, None, 5).unwrap();
        assert_eq!(local_hits.len(), 1);
        assert_eq!(mem.count_unsynced_outbox().unwrap(), 1);

        let client = HubSyncClient::from_config(&cfg).unwrap();
        let worker = HubSyncWorker::new(
            cfg,
            dir.path().join(SHARED_CONFIG_FILENAME),
            mem.clone(),
            clock.clone(),
            client,
        );
        assert!(worker.sync_once().await.is_err());
        assert_eq!(mem.count_unsynced_outbox().unwrap(), 1);

        // Bring Hub online on the same address -> outbox drains cleanly on next sync.
        let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
        let hub_cfg = HubConfig {
            role: HubRole::Hub,
            bind: dead_addr.ip().to_string(),
            port: dead_addr.port(),
            token: Some("offline-test-token".into()),
            require_tailscale: false,
            ..HubConfig::default()
        };
        let (listener, _addr, router, hub_handle) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .unwrap();
        let (tx, rx) = watch::channel(false);
        let server_task = tokio::spawn(async move {
            let _ = serve_hub_http(listener, router, rx).await;
        });

        worker
            .sync_once()
            .await
            .expect("outbox drains once hub is up");
        assert_eq!(mem.count_unsynced_outbox().unwrap(), 0);
        assert_eq!(hub_store.snapshot().unwrap().episodes.len(), 1);

        let _ = tx.send(true);
        hub_handle.shutdown().await;
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn diff_review_regressions_no_ping_pong_bootstrap_protection_remote_threads_and_full_outbox_drain()
     {
        let clock = Arc::new(MockClock::new(t0()));
        let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
        let hub_cfg = HubConfig {
            role: HubRole::Hub,
            bind: "127.0.0.1".into(),
            port: 0,
            token: Some("review-regression-token".into()),
            require_tailscale: false,
            ..HubConfig::default()
        };
        let (listener, addr, router, hub_handle) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(async move {
            let _ = serve_hub_http(listener, router, shutdown_rx).await;
        });
        let hub_url = format!("http://{addr}");

        // Spoke A seeds canonical playbook, shared config, remote-launched thread for mac-b,
        // local recent_file, and a 250-episode offline backlog (> MAX_OUTBOX_BATCH = 100).
        let dir_a = TempDir::new().unwrap();
        let mut cfg_a = CopilotConfig::with_memory_dir(dir_a.path());
        cfg_a.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(hub_url.clone()),
            token: Some("review-regression-token".into()),
            ..HubConfig::default()
        };
        let mem_a = Arc::new(MemoryStore::new(cfg_a.clone(), clock.clone()));
        mem_a
            .save_playbook("deploy", "# Canonical Deploy v2\nRun release script.\n")
            .unwrap();
        std::fs::write(
            dir_a.path().join(SHARED_CONFIG_FILENAME),
            "model = \"gemini-4-neon\"\n",
        )
        .unwrap();
        mem_a
            .record_working_context(&["/Users/alice/src/main.rs".into()], Some("t3-remote-b"))
            .unwrap();
        mem_a
            .upsert_tracked_thread(crate::types::TrackedThread {
                thread_id: "t3-remote-b".into(),
                host: "mac-b".into(),
                environment_id: Some("env-b".into()),
                project: "agent-desktop".into(),
                topic: "Launched from mac-a onto mac-b".into(),
                status: "running".into(),
                updated_at: t0(),
                pinned: false,
                archived: false,
                notify_on_settle: true,
                wake_prompt: None,
            })
            .unwrap();
        for i in 0..250 {
            mem_a
                .record_episode(&EpisodicRecord {
                    id: 0,
                    uid: None,
                    timestamp: t0() + ChronoDuration::seconds(i),
                    app: Some("Terminal".into()),
                    host: "local".into(),
                    summary: format!("Offline backlog item {i}"),
                    thread_id: None,
                    pr_url: None,
                    board_id: None,
                    hub_seq: None,
                })
                .unwrap();
        }
        let worker_a = HubSyncWorker::new(
            cfg_a.clone(),
            dir_a.path().join(SHARED_CONFIG_FILENAME),
            mem_a.clone(),
            clock.clone(),
            HubSyncClient::from_config(&cfg_a).unwrap(),
        );

        // #10: All 250 queued episodes drain completely in ONE `sync_once()` call.
        worker_a.sync_once().await.unwrap();
        assert_eq!(mem_a.count_unsynced_outbox().unwrap(), 0);

        // #8: Spoke A's own local file is NOT duplicated with `mac-a:` prefix in desk_state.
        let ds_a = mem_a.load_desk_state().unwrap();
        assert_eq!(ds_a.recent_files, vec!["/Users/alice/src/main.rs"]);

        // #2: Queue an offline reminder delivery BEFORE Spoke B joins or opens a stream.
        let queued_rem = ReminderRecord {
            id: 99,
            uid: Some("queued-rem-uid".into()),
            created_at: t0(),
            fire_at: t0(),
            title: "Offline Reminder".into(),
            message: "Must survive sync_once before stream opens".into(),
            wake_prompt: None,
            status: crate::types::ReminderStatus::Fired,
            fired_at: Some(t0()),
            origin_host: Some("mac-a".into()),
            target_host: Some("active".into()),
            hub_seq: Some(hub_store.current_seq().unwrap()),
        };
        hub_store
            .enqueue_delivery(
                "active",
                &HubStreamEvent::ReminderFired {
                    reminder: queued_rem,
                    fired_at: t0(),
                    resolved_target: "active".into(),
                    hub_seq: hub_store.current_seq().unwrap(),
                },
            )
            .unwrap();

        // #3: Spoke B joins (`last_hub_seq == 0`) with a STALE local playbook & shared config.
        let dir_b = TempDir::new().unwrap();
        let mut cfg_b = CopilotConfig::with_memory_dir(dir_b.path());
        cfg_b.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-b".into()),
            url: Some(hub_url.clone()),
            token: Some("review-regression-token".into()),
            ..HubConfig::default()
        };
        let mem_b = Arc::new(MemoryStore::new(cfg_b.clone(), clock.clone()));
        mem_b
            .save_playbook("deploy", "# Stale local deploy draft\nOld step.\n")
            .unwrap();
        std::fs::write(
            dir_b.path().join(SHARED_CONFIG_FILENAME),
            "model = \"gemini-4-hydrogen\"\n",
        )
        .unwrap();
        let worker_b = HubSyncWorker::new(
            cfg_b.clone(),
            dir_b.path().join(SHARED_CONFIG_FILENAME),
            mem_b.clone(),
            clock.clone(),
            HubSyncClient::from_config(&cfg_b).unwrap(),
        );
        worker_b.sync_once().await.unwrap();

        // Hub's canonical playbook & shared config MUST win; stale draft saved as `.bak` and NOT in list_playbooks!
        let snap_after_join = hub_store.snapshot().unwrap();
        let canonical_pb = snap_after_join
            .docs
            .iter()
            .find(|d| d.doc_key == "playbooks/deploy.md")
            .unwrap();
        assert!(canonical_pb.content.contains("Canonical Deploy v2"));
        assert_eq!(mem_b.list_playbooks().unwrap(), vec!["deploy".to_string()]);
        let shared_b = std::fs::read_to_string(dir_b.path().join(SHARED_CONFIG_FILENAME)).unwrap();
        assert!(shared_b.contains("gemini-4-neon"));

        // #4: Remote-launched thread (`host = "mac-b"`) synced from `mac-a` to `mac-b`!
        let ds_b = mem_b.load_desk_state().unwrap();
        assert!(
            ds_b.active_threads
                .iter()
                .any(|t| t.thread_id == "t3-remote-b" && t.host == "mac-b")
        );
        // Remote file from mac-a stays tagged `mac-a:...` on mac-b.
        assert_eq!(ds_b.recent_files, vec!["mac-a:/Users/alice/src/main.rs"]);

        // #1: No sync ping-pong! Re-syncing both spokes with no local edits MUST NOT bump hub_seq.
        let seq_before_idle_sync = hub_store.current_seq().unwrap();
        worker_a.sync_once().await.unwrap();
        worker_b.sync_once().await.unwrap();
        assert_eq!(
            hub_store.current_seq().unwrap(),
            seq_before_idle_sync,
            "idle resync must not bump hub_seq or trigger ping-pong Delta storm"
        );

        // #2: Opening `/v1/copilot/stream` on Spoke B STILL delivers the queued offline reminder
        //     even though Spoke B already ran `sync_once()` (POST /v1/copilot/push) earlier!
        let client_b = HubSyncClient::from_config(&cfg_b).unwrap();
        let mut stream_b = client_b
            .open_stream("mac-b", mem_b.last_hub_seq().unwrap())
            .await
            .unwrap();
        let got_rem = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                match stream_b.next_event().await.unwrap() {
                    Some(HubStreamEvent::ReminderFired {
                        reminder,
                        resolved_target,
                        ..
                    }) => break (reminder, resolved_target),
                    Some(_) => continue,
                    None => panic!("stream closed before queued reminder arrived"),
                }
            }
        })
        .await
        .expect("queued offline reminder must survive sync_once and deliver on stream connect");
        assert_eq!(got_rem.0.title, "Offline Reminder");
        assert_eq!(got_rem.1, "mac-b");

        let _ = shutdown_tx.send(true);
        hub_handle.shutdown().await;
        let _ = server_task.await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hub_notify_routes_live_active_explicit_and_offline_queued_deliveries() {
        let clock = Arc::new(MockClock::new(t0()));
        let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
        let hub_cfg = HubConfig {
            role: HubRole::Hub,
            bind: "127.0.0.1".into(),
            port: 0,
            token: Some("notify-route-test-token".into()),
            require_tailscale: false,
            ..HubConfig::default()
        };
        let (listener, addr, router, hub_handle) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(async move {
            let _ = serve_hub_http(listener, router, shutdown_rx).await;
        });
        let hub_url = format!("http://{addr}");

        let client_a = HubSyncClient::new(
            hub_url.clone(),
            "notify-route-test-token".into(),
            Duration::from_secs(5),
        )
        .unwrap();

        // Connect Spoke A (locked) and Spoke B (unlocked, most recently active).
        let dir_a = TempDir::new().unwrap();
        let mut cfg_a = CopilotConfig::with_memory_dir(dir_a.path());
        cfg_a.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(hub_url.clone()),
            token: Some("notify-route-test-token".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_a = Arc::new(MemoryStore::new(cfg_a.clone(), clock.clone()));
        let worker_a = HubSyncWorker::new(
            cfg_a.clone(),
            dir_a.path().join(SHARED_CONFIG_FILENAME),
            mem_a,
            clock.clone(),
            HubSyncClient::from_config(&cfg_a).unwrap(),
        );
        let stop_a = Arc::new(AtomicBool::new(false));
        let (handle_a, mut rx_a) = worker_a.spawn(stop_a);
        handle_a.report_presence(true, false, t0());

        let dir_b = TempDir::new().unwrap();
        let mut cfg_b = CopilotConfig::with_memory_dir(dir_b.path());
        cfg_b.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-b".into()),
            url: Some(hub_url.clone()),
            token: Some("notify-route-test-token".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_b = Arc::new(MemoryStore::new(cfg_b.clone(), clock.clone()));
        let worker_b = HubSyncWorker::new(
            cfg_b.clone(),
            dir_b.path().join(SHARED_CONFIG_FILENAME),
            mem_b,
            clock.clone(),
            HubSyncClient::from_config(&cfg_b).unwrap(),
        );
        let stop_b = Arc::new(AtomicBool::new(false));
        let (handle_b, mut rx_b) = worker_b.spawn(stop_b);
        handle_b.report_presence(false, true, t0() + ChronoDuration::seconds(10));

        wait_until(
            Duration::from_secs(10),
            || async {
                let presence = hub_store.list_presence().unwrap();
                let a_ready = presence
                    .iter()
                    .any(|p| p.host_alias == "mac-a" && p.online && p.screen_locked);
                let b_ready = presence.iter().any(|p| {
                    p.host_alias == "mac-b" && p.online && !p.screen_locked && p.hud_open
                });
                a_ready
                    && b_ready
                    && client_a.health().await.is_ok_and(|h| {
                        h.connected_hosts.iter().any(|host| host == "mac-a")
                            && h.connected_hosts.iter().any(|host| host == "mac-b")
                    })
            },
            || {
                format!(
                    "spokes A and B should register streams and presence before routing notifications (a={:?}, b={:?})",
                    handle_a.status(),
                    handle_b.status()
                )
            },
        )
        .await;

        // 1. Validation: invalid target_host rejected (400).
        let bad_resp = client_a
            .send_notification(&HubNotifyRequest {
                origin_host: "mac-a".into(),
                target_host: "../bad".into(),
                notification: NotificationRequest {
                    title: "Bad".into(),
                    body: "Should fail".into(),
                    subtitle: None,
                    sound: false,
                    toast: false,
                    badge: true,
                },
            })
            .await;
        assert!(bad_resp.is_err());

        // 2. Live `"active"` routing picks unlocked `mac-b` over locked `mac-a`.
        let active_resp = client_a
            .send_notification(&HubNotifyRequest {
                origin_host: "mac-a".into(),
                target_host: "active".into(),
                notification: NotificationRequest {
                    title: "CI Green".into(),
                    body: "PR #106 passed all checks".into(),
                    subtitle: None,
                    sound: true,
                    toast: true,
                    badge: true,
                },
            })
            .await
            .expect("send active notification");
        assert!(active_resp.delivered);
        assert!(!active_resp.queued);
        assert_eq!(active_resp.resolved_target.as_deref(), Some("mac-b"));

        let delivered_b = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match rx_b.recv().await {
                    Some(HubDeliveryEvent::Notification {
                        notification,
                        origin_host,
                    }) => break (notification, origin_host),
                    Some(_) => continue,
                    None => panic!("spoke B channel closed"),
                }
            }
        })
        .await
        .expect("spoke B should receive live HubDeliveryEvent::Notification");
        assert_eq!(delivered_b.0.title, "CI Green");
        assert_eq!(delivered_b.1, "mac-a");

        // Ensure locked non-target `mac-a` did NOT receive `mac-b`'s notification.
        let leaked = tokio::time::timeout(Duration::from_millis(120), async {
            while let Some(ev) = rx_a.recv().await {
                if matches!(ev, HubDeliveryEvent::Notification { .. }) {
                    return true;
                }
            }
            false
        })
        .await
        .unwrap_or(false);
        assert!(
            !leaked,
            "notification targeted to mac-b must not leak to mac-a"
        );

        // 3. Offline explicit host (`mac-c`) is durably queued and drained upon reconnect!
        let queued_resp = client_a
            .send_notification(&HubNotifyRequest {
                origin_host: "mac-a".into(),
                target_host: "mac-c".into(),
                notification: NotificationRequest {
                    title: "Queued Ping".into(),
                    body: "Deliver when mac-c connects".into(),
                    subtitle: Some("Fleet".into()),
                    sound: false,
                    toast: true,
                    badge: true,
                },
            })
            .await
            .expect("queue notification for offline mac-c");
        assert!(!queued_resp.delivered);
        assert!(queued_resp.queued);
        assert_eq!(queued_resp.resolved_target, None);

        // Now Spoke C connects -> receives queued notification immediately!
        let dir_c = TempDir::new().unwrap();
        let mut cfg_c = CopilotConfig::with_memory_dir(dir_c.path());
        cfg_c.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-c".into()),
            url: Some(hub_url),
            token: Some("notify-route-test-token".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_c = Arc::new(MemoryStore::new(cfg_c.clone(), clock.clone()));
        let worker_c = HubSyncWorker::new(
            cfg_c.clone(),
            dir_c.path().join(SHARED_CONFIG_FILENAME),
            mem_c,
            clock,
            HubSyncClient::from_config(&cfg_c).unwrap(),
        );
        let stop_c = Arc::new(AtomicBool::new(false));
        let (handle_c, mut rx_c) = worker_c.spawn(stop_c);

        let drained_c = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match rx_c.recv().await {
                    Some(HubDeliveryEvent::Notification {
                        notification,
                        origin_host,
                    }) => break (notification, origin_host),
                    Some(_) => continue,
                    None => panic!("spoke C channel closed"),
                }
            }
        })
        .await
        .expect("spoke C should receive queued notification on reconnect");
        assert_eq!(drained_c.0.title, "Queued Ping");
        assert_eq!(drained_c.0.subtitle.as_deref(), Some("Fleet"));
        assert_eq!(drained_c.1, "mac-a");

        handle_a.request_shutdown();
        handle_b.request_shutdown();
        handle_c.request_shutdown();
        let _ = shutdown_tx.send(true);
        hub_handle.shutdown().await;
        let _ = server_task.await;
    }

    #[test]
    fn connected_fallback_interval_relaxes_when_stream_connected() {
        assert_eq!(connected_fallback_interval_secs(30), 300);
        assert_eq!(connected_fallback_interval_secs(5), 300);
        assert_eq!(connected_fallback_interval_secs(60), 600);
        assert_eq!(connected_fallback_interval_secs(600), 3_600);
        assert_eq!(connected_fallback_interval_secs(3_600), 3_600);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn spoke_skips_redundant_presence_and_empty_pushes_when_idle_and_re_pushes_on_change_or_keepalive()
     {
        use std::sync::atomic::AtomicUsize;

        let clock = Arc::new(MockClock::new(t0()));
        let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
        let hub_cfg = HubConfig {
            role: HubRole::Hub,
            bind: "127.0.0.1".into(),
            port: 0,
            token: Some("idle-wal-test-token".into()),
            require_tailscale: false,
            ..HubConfig::default()
        };
        let (listener, addr, router, hub_handle) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .unwrap();

        let push_hits = Arc::new(AtomicUsize::new(0));
        let delta_hits = Arc::new(AtomicUsize::new(0));
        let push_hits_mw = Arc::clone(&push_hits);
        let delta_hits_mw = Arc::clone(&delta_hits);
        let counted_router = router.layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                let push_c = Arc::clone(&push_hits_mw);
                let delta_c = Arc::clone(&delta_hits_mw);
                async move {
                    match req.uri().path() {
                        "/v1/copilot/push" => {
                            push_c.fetch_add(1, Ordering::Relaxed);
                        }
                        "/v1/copilot/delta" => {
                            delta_c.fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {}
                    }
                    next.run(req).await
                }
            },
        ));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(async move {
            let _ = serve_hub_http(listener, counted_router, shutdown_rx).await;
        });
        let hub_url = format!("http://{addr}");

        let dir_a = TempDir::new().unwrap();
        let mut cfg_a = CopilotConfig::with_memory_dir(dir_a.path());
        cfg_a.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(hub_url.clone()),
            token: Some("idle-wal-test-token".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_a = Arc::new(MemoryStore::new(cfg_a.clone(), clock.clone()));
        mem_a
            .upsert_tracked_thread(crate::types::TrackedThread {
                thread_id: "t3-idle-1".into(),
                host: "mac-a".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "Idle check".into(),
                status: "running".into(),
                updated_at: t0(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();
        mem_a
            .record_working_context(&["/tmp/example.rs".into()], Some("t3-idle-1"))
            .unwrap();
        let worker_a = HubSyncWorker::new(
            cfg_a.clone(),
            dir_a.path().join(SHARED_CONFIG_FILENAME),
            mem_a.clone(),
            clock.clone(),
            HubSyncClient::from_config(&cfg_a).unwrap(),
        );

        // 1. Initial sync pushes threads, fleet_context, and presence once.
        worker_a.sync_once().await.unwrap();
        assert_eq!(push_hits.load(Ordering::Relaxed), 1);

        // 2. Repeated idle syncs within PRESENCE_KEEPALIVE_SECS send ZERO POST /v1/copilot/push.
        clock.advance(ChronoDuration::seconds(30));
        worker_a.sync_once().await.unwrap();
        clock.advance(ChronoDuration::seconds(30));
        worker_a.sync_once().await.unwrap();
        assert_eq!(
            push_hits.load(Ordering::Relaxed),
            1,
            "idle sync_once must skip empty POST /v1/copilot/push"
        );

        // 3. Presence change (screen_locked: false -> true) pushes immediately.
        {
            let mut st = worker_a.presence_state.lock().unwrap();
            st.screen_locked = true;
        }
        worker_a.sync_once().await.unwrap();
        assert_eq!(push_hits.load(Ordering::Relaxed), 2);
        assert!(hub_store.list_presence().unwrap()[0].screen_locked);

        // 4. Still locked and idle -> skipped again.
        clock.advance(ChronoDuration::seconds(60));
        worker_a.sync_once().await.unwrap();
        assert_eq!(push_hits.load(Ordering::Relaxed), 2);

        // 5. Activity / HUD open change pushes immediately.
        clock.advance(ChronoDuration::seconds(10));
        {
            let mut st = worker_a.presence_state.lock().unwrap();
            st.screen_locked = false;
            st.hud_open = true;
            st.last_activity_at = clock.now();
        }
        worker_a.sync_once().await.unwrap();
        assert_eq!(push_hits.load(Ordering::Relaxed), 3);
        let p = &hub_store.list_presence().unwrap()[0];
        assert!(!p.screen_locked);
        assert!(p.hud_open);

        // 6. Advancing past PRESENCE_KEEPALIVE_SECS re-pushes presence keepalive without
        //    broadcasting a spurious PresenceUpdated event to peer streams.
        let peer_client = HubSyncClient::new(
            hub_url.clone(),
            "idle-wal-test-token".into(),
            Duration::from_secs(5),
        )
        .unwrap();
        let mut peer_stream = peer_client.open_stream("mac-peer", 0).await.unwrap();
        // Consume initial Hello/Delta events.
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Ok(Some(ev)) = peer_stream.next_event().await {
                if matches!(ev, HubStreamEvent::Hello { .. }) {
                    break;
                }
            }
        })
        .await
        .expect("peer stream should emit initial Hello");

        clock.advance(ChronoDuration::seconds(PRESENCE_KEEPALIVE_SECS));
        let keepalive_now = clock.now();
        worker_a.sync_once().await.unwrap();
        assert_eq!(push_hits.load(Ordering::Relaxed), 4);
        assert_eq!(
            hub_store.list_presence().unwrap()[0].updated_at,
            keepalive_now
        );

        let spurious_presence = tokio::time::timeout(Duration::from_millis(120), async {
            while let Ok(Some(ev)) = peer_stream.next_event().await {
                if matches!(ev, HubStreamEvent::PresenceUpdated { .. }) {
                    return true;
                }
            }
            false
        })
        .await
        .unwrap_or(false);
        assert!(
            !spurious_presence,
            "unchanged keepalive presence refresh must not broadcast PresenceUpdated"
        );

        // 7. When spawned with a live NDJSON stream, local presence updates push immediately
        //    WITHOUT triggering unnecessary GET /v1/copilot/delta calls, AND peers receive
        //    PresenceUpdated when state materially changes.
        let stop_a = Arc::new(AtomicBool::new(false));
        let (handle_a, _rx_a) = worker_a.spawn(stop_a);
        wait_until(
            Duration::from_secs(10),
            || async {
                peer_client
                    .health()
                    .await
                    .is_ok_and(|h| h.connected_hosts.iter().any(|host| host == "mac-a"))
            },
            || {
                format!(
                    "spoke A should finish initial sync and register active stream (status={:?})",
                    handle_a.status()
                )
            },
        )
        .await;

        let pushes_before_live = push_hits.load(Ordering::Relaxed);
        let deltas_before_live = delta_hits.load(Ordering::Relaxed);

        clock.advance(ChronoDuration::seconds(1));
        let t_live = clock.now();
        handle_a.report_presence(true, false, t_live);
        wait_until(
            Duration::from_secs(10),
            || async {
                handle_a.status().last_sync_at == Some(t_live)
                    && hub_store
                        .list_presence()
                        .unwrap()
                        .iter()
                        .any(|p| p.host_alias == "mac-a" && p.screen_locked)
            },
            || {
                format!(
                    "connected stream should finish presence push pass (status={:?}, push_hits={}, delta_hits={})",
                    handle_a.status(),
                    push_hits.load(Ordering::Relaxed),
                    delta_hits.load(Ordering::Relaxed)
                )
            },
        )
        .await;
        assert_eq!(
            push_hits.load(Ordering::Relaxed),
            pushes_before_live + 1,
            "connected stream should push presence change immediately"
        );
        assert_eq!(
            delta_hits.load(Ordering::Relaxed),
            deltas_before_live,
            "connected stream should skip redundant GET /v1/copilot/delta on local presence push"
        );

        let saw_material_presence = tokio::time::timeout(Duration::from_secs(10), async {
            while let Ok(Some(ev)) = peer_stream.next_event().await {
                if let HubStreamEvent::PresenceUpdated { presence } = ev
                    && presence.host_alias == "mac-a"
                    && presence.screen_locked
                {
                    return true;
                }
            }
            false
        })
        .await
        .unwrap_or(false);
        assert!(
            saw_material_presence,
            "material screen_locked change must broadcast PresenceUpdated to connected peers"
        );

        // Identical locked presence report triggers no push.
        clock.advance(ChronoDuration::seconds(1));
        let t_noop = clock.now();
        handle_a.report_presence(true, false, t_noop);
        wait_until(
            Duration::from_secs(10),
            || async { handle_a.status().last_sync_at == Some(t_noop) },
            || {
                format!(
                    "worker should complete no-op presence pass (status={:?})",
                    handle_a.status()
                )
            },
        )
        .await;
        assert_eq!(
            push_hits.load(Ordering::Relaxed),
            pushes_before_live + 1,
            "identical presence report must not send redundant push"
        );
        assert_eq!(
            delta_hits.load(Ordering::Relaxed),
            deltas_before_live,
            "identical presence report must not send redundant delta"
        );

        drop(peer_stream);

        handle_a.request_shutdown();
        let _ = shutdown_tx.send(true);
        hub_handle.shutdown().await;
        let _ = server_task.await;
    }

    /// Test-local loopback TCP forwarder holding one fixed `127.0.0.1:0` port while
    /// upstream Hub instances bind independent ephemeral `:0` ports, eliminating
    /// `EADDRINUSE` races across Hub restarts under parallel test load.
    struct SwitchableLoopbackProxy {
        addr: std::net::SocketAddr,
        state_tx: watch::Sender<(u64, Option<std::net::SocketAddr>)>,
        shutdown_tx: watch::Sender<bool>,
        task: Option<tokio::task::JoinHandle<()>>,
    }

    impl SwitchableLoopbackProxy {
        async fn start(initial_target: std::net::SocketAddr) -> Self {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind test loopback proxy");
            let addr = listener.local_addr().expect("read proxy local_addr");
            let (state_tx, state_rx) = watch::channel((0u64, Some(initial_target)));
            let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

            let task = tokio::spawn(async move {
                let mut conns = tokio::task::JoinSet::new();
                loop {
                    tokio::select! {
                        biased;
                        changed = shutdown_rx.changed() => {
                            if changed.is_err() || *shutdown_rx.borrow() {
                                break;
                            }
                        }
                        Some(_) = conns.join_next(), if !conns.is_empty() => {}
                        accepted = listener.accept() => {
                            let Ok((mut inbound, _)) = accepted else {
                                break;
                            };
                            let (my_generation, Some(upstream_addr)) = *state_rx.borrow() else {
                                drop(inbound);
                                continue;
                            };
                            let mut my_state_rx = state_rx.clone();
                            let mut conn_shutdown = shutdown_rx.clone();
                            conns.spawn(async move {
                                let Ok(mut outbound) =
                                    tokio::net::TcpStream::connect(upstream_addr).await
                                else {
                                    return;
                                };
                                tokio::select! {
                                    biased;
                                    _ = conn_shutdown.wait_for(|v| *v) => {}
                                    _ = my_state_rx.wait_for(|(g, _)| *g != my_generation) => {}
                                    _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound) => {}
                                }
                            });
                        }
                    }
                }
                conns.abort_all();
                while conns.join_next().await.is_some() {}
            });

            Self {
                addr,
                state_tx,
                shutdown_tx,
                task: Some(task),
            }
        }

        fn addr(&self) -> std::net::SocketAddr {
            self.addr
        }

        fn pause_new_connections(&self) {
            self.state_tx.send_modify(|(_, target)| *target = None);
        }

        fn switch_target(&self, new_target: std::net::SocketAddr) {
            self.state_tx.send_modify(|(generation, target)| {
                *generation = generation.wrapping_add(1);
                *target = Some(new_target);
            });
        }

        async fn shutdown(mut self) {
            let _ = self.shutdown_tx.send(true);
            if let Some(task) = self.task.take() {
                let _ = task.await;
            }
        }
    }

    impl Drop for SwitchableLoopbackProxy {
        fn drop(&mut self) {
            let _ = self.shutdown_tx.send(true);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn spoke_reconnect_reannounces_online_presence_within_keepalive_window() {
        let clock = Arc::new(MockClock::new(t0()));
        let hub_store = Arc::new(HubStore::open_in_memory(clock.clone()).unwrap());
        let hub_cfg = HubConfig {
            role: HubRole::Hub,
            bind: "127.0.0.1".into(),
            port: 0,
            token: Some("reconnect-presence-token".into()),
            require_tailscale: false,
            ..HubConfig::default()
        };
        let (listener1, addr1, router1, hub_handle1) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .unwrap();
        let (shutdown_tx1, shutdown_rx1) = watch::channel(false);
        let server_task1 = tokio::spawn(async move {
            let _ = serve_hub_http(listener1, router1, shutdown_rx1).await;
        });
        let proxy = SwitchableLoopbackProxy::start(addr1).await;

        let dir_a = TempDir::new().unwrap();
        let mut cfg_a = CopilotConfig::with_memory_dir(dir_a.path());
        cfg_a.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(format!("http://{}", proxy.addr())),
            token: Some("reconnect-presence-token".into()),
            connect_timeout_ms: 5_000,
            ..HubConfig::default()
        };
        let mem_a = Arc::new(MemoryStore::new(cfg_a.clone(), clock.clone()));
        let worker_a = HubSyncWorker::new(
            cfg_a.clone(),
            dir_a.path().join(SHARED_CONFIG_FILENAME),
            mem_a,
            clock.clone(),
            HubSyncClient::from_config(&cfg_a).unwrap(),
        );
        let stop_a = Arc::new(AtomicBool::new(false));
        let (handle_a, _rx_a) = worker_a.spawn(stop_a);

        // Wait until Spoke A has both announced online presence in HubStore AND
        // registered an active `/v1/copilot/stream` connection (`ConnectedHostGuard`)
        // on Hub #1 so shutting down Hub #1 is guaranteed to mark `mac-a` offline.
        let health_client1 = HubSyncClient::new(
            format!("http://{addr1}"),
            "reconnect-presence-token".into(),
            Duration::from_secs(5),
        )
        .unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let online_in_store = hub_store
                    .list_presence()
                    .unwrap()
                    .iter()
                    .any(|p| p.host_alias == "mac-a" && p.online);
                let stream_connected = online_in_store
                    && health_client1
                        .health()
                        .await
                        .is_ok_and(|h| h.connected_hosts.iter().any(|host| host == "mac-a"));
                if stream_connected {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "spoke should announce online and register active stream on initial connect (status={:?})",
                handle_a.status()
            )
        });
        drop(health_client1);

        // Stop routing new connections to Hub #1 before shutting it down so the
        // proxy never dials a recycled ephemeral port after Hub #1 exits, while
        // keeping the active stream open until Hub #1 closes it cleanly.
        proxy.pause_new_connections();

        // Drop Hub #1 -> stream closes and Hub marks mac-a offline (`online = false`).
        let _ = shutdown_tx1.send(true);
        hub_handle1.shutdown().await;
        let _ = server_task1.await;

        // Bounded poll for offline presence as belt-and-suspenders alongside the
        // guaranteed `ConnectedHostGuard` registration above.
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if hub_store
                    .list_presence()
                    .unwrap()
                    .iter()
                    .any(|p| p.host_alias == "mac-a" && !p.online)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("stream drop must mark mac-a offline on Hub");

        // Bring Hub #2 back on an independent ephemeral `:0` port behind the same
        // proxy address with the same HubStore and ZERO clock advance (still well
        // inside PRESENCE_KEEPALIVE_SECS).
        let (listener2, addr2, router2, hub_handle2) =
            bind_hub_http(&hub_cfg, Arc::clone(&hub_store), clock.clone())
                .await
                .unwrap();
        let (shutdown_tx2, shutdown_rx2) = watch::channel(false);
        let server_task2 = tokio::spawn(async move {
            let _ = serve_hub_http(listener2, router2, shutdown_rx2).await;
        });
        proxy.switch_target(addr2);

        // Spoke A reconnects and must immediately re-announce `online = true`.
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if hub_store
                    .list_presence()
                    .unwrap()
                    .iter()
                    .any(|p| p.host_alias == "mac-a" && p.online)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "reconnected spoke must re-announce online=true within keepalive window (status={:?})",
                handle_a.status()
            )
        });

        handle_a.request_shutdown();
        let _ = shutdown_tx2.send(true);
        hub_handle2.shutdown().await;
        let _ = server_task2.await;
        proxy.shutdown().await;
    }

    #[tokio::test]
    async fn default_hub_connect_timeout_survives_slow_tls_handshake_beyond_750ms() {
        // Simulate a DERP-relayed HTTPS peer whose TLS handshake stalls past the
        // legacy 750ms connect timeout (900ms) before closing. Because reqwest's
        // `connect_timeout` covers TCP + TLS handshake, the default config must
        // stay connected until the peer closes after 900ms rather than aborting
        // early with a premature connect timeout.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stall = Duration::from_millis(900);
        let closed = [
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        ];
        let closed_server = [Arc::clone(&closed[0]), Arc::clone(&closed[1])];
        let server = tokio::spawn(async move {
            for flag in closed_server {
                if let Ok((stream, _)) = listener.accept().await {
                    tokio::spawn(async move {
                        let _keep_open = stream;
                        tokio::time::sleep(stall).await;
                        flag.store(true, Ordering::SeqCst);
                    });
                }
            }
        });

        let dir = TempDir::new().unwrap();
        let mut default_cfg = CopilotConfig::with_memory_dir(dir.path());
        default_cfg.hub = HubConfig {
            role: HubRole::Spoke,
            host_alias: Some("mac-a".into()),
            url: Some(format!("https://{addr}")),
            token: Some("derp-timeout-test-token".into()),
            ..HubConfig::default()
        };
        assert_eq!(default_cfg.hub.connect_timeout_ms, 5_000);

        let default_client = HubSyncClient::from_config(&default_cfg).unwrap();
        let err = default_client
            .health()
            .await
            .expect_err("mock TLS listener closes without completing handshake");
        assert!(
            closed[0].load(Ordering::SeqCst),
            "default connect_timeout aborted before 900ms TLS handshake stall completed (err={err})"
        );

        // Contrast: a tight 200ms connect_timeout aborts before the 900ms peer close.
        let mut short_cfg = default_cfg;
        short_cfg.hub.connect_timeout_ms = 200;
        let short_client = HubSyncClient::from_config(&short_cfg).unwrap();
        let short_err = short_client
            .health()
            .await
            .expect_err("200ms connect_timeout must abort before 900ms peer close");
        assert!(
            !closed[1].load(Ordering::SeqCst),
            "200ms connect_timeout did not abort before 900ms peer close (err={short_err})"
        );

        server.abort();
    }
}
