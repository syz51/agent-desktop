//! Fleet-wide Copilot Hub (`desktop copilot hub`) and offline-first spoke sync.
//!
//! Architecture:
//! - **Hub** (`HubStore` + Axum HTTP/NDJSON server over Tailscale with WhoIs + constant-time
//!   SHA-256 bearer auth) holds canonical versioned docs (`profile.md`, `playbooks/<slug>.md`,
//!   `copilot.shared.toml`), episodic history, background events, tracked threads, fleet context,
//!   reminders (single-owner scheduler), and host presence.
//! - **Spokes** (`HubSyncClient` / `HubSyncWorker`) read and write their local mirror
//!   (`~/.config/agent-desktop/copilot/`) first with **0 ms network wait on HUD turns**, flush
//!   unsynced outbox items asynchronously, and subscribe to outbound NDJSON push updates.

pub mod client;
pub mod merge;
pub mod server;
pub mod store;

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::notify::NotificationRequest;
use crate::types::{
    ActionLogEntry, BackgroundEventRecord, EpisodicRecord, FleetHostMeta, ReminderRecord,
    TrackedThread,
};

pub use client::{HubDeliveryEvent, HubSyncClient, HubSyncHandle, HubSyncStatus, HubSyncWorker};
pub use merge::{DocMergeOutcome, merge_profile_markdown, merge_shared_toml, sha256_hex};
pub use server::{HubServerHandle, bind_hub_http, serve_hub_http, supervise_hub_http};
pub use store::HubStore;

/// Well-known document key for `profile.md`.
pub const DOC_KEY_PROFILE: &str = "profile.md";
/// Well-known document key for `copilot.shared.toml`.
pub const DOC_KEY_SHARED_CONFIG: &str = "copilot.shared.toml";
/// Prefix for lazy playbook document keys (`playbooks/<slug>.md`).
pub const DOC_KEY_PLAYBOOK_PREFIX: &str = "playbooks/";

/// Build a canonical playbook document key (`playbooks/<slug>.md`).
#[must_use]
pub fn playbook_doc_key(slug: &str) -> String {
    format!("{DOC_KEY_PLAYBOOK_PREFIX}{slug}.md")
}

/// Extract a playbook slug from a `playbooks/<slug>.md` document key.
#[must_use]
pub fn parse_playbook_doc_key(key: &str) -> Option<&str> {
    let rest = key.strip_prefix(DOC_KEY_PLAYBOOK_PREFIX)?;
    let slug = rest.strip_suffix(".md")?;
    (!slug.is_empty() && !slug.contains('/') && !slug.contains('\\')).then_some(slug)
}

/// Validate a Hub document key (`profile.md`, `copilot.shared.toml`, or `playbooks/<slug>.md`).
pub fn validate_doc_key(key: &str) -> Result<(), crate::types::CopilotError> {
    if key == DOC_KEY_PROFILE || key == DOC_KEY_SHARED_CONFIG {
        return Ok(());
    }
    if let Some(slug) = parse_playbook_doc_key(key)
        && slug.len() <= 128
        && slug
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !slug.starts_with('.')
        && !slug.contains("..")
    {
        return Ok(());
    }
    Err(crate::types::CopilotError::InvalidInput(format!(
        "unsupported hub document key {key:?}"
    )))
}

/// One versioned document stored on the Hub (`profile.md`, `playbooks/<slug>.md`, `copilot.shared.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubDoc {
    pub doc_key: String,
    pub rev: i64,
    pub sha256: String,
    pub content: String,
    pub updated_at: DateTime<Utc>,
    pub origin_host: String,
    #[serde(default)]
    pub deleted: bool,
    pub hub_seq: i64,
}

/// Spoke request to update a versioned document with optimistic concurrency (`expected_rev`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubDocPushRequest {
    pub doc_key: String,
    pub expected_rev: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_content: Option<String>,
    pub content: String,
    pub origin_host: String,
    #[serde(default)]
    pub deleted: bool,
}

/// Hub response to a versioned document update, including any automatic merge or conflict copy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubDocPushResponse {
    pub doc: HubDoc,
    pub merged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conflict_copy: Option<String>,
    pub hub_seq: i64,
}

/// Live presence state reported by a connected fleet spoke.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostPresence {
    pub host_alias: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
    pub online: bool,
    pub screen_locked: bool,
    pub hud_open: bool,
    pub last_activity_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<FleetHostMeta>,
}

/// Fleet-shared working context (excludes host-local `last_window`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetContextState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_pr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_thread_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_model: Option<String>,
    /// Recently touched working files tagged with host (`"<host>:<path>"` or raw path).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_actions: Vec<ActionLogEntry>,
    /// Host-scoped interactive cockpit project name -> project ID maps.
    ///
    /// Serialized under the stable `known_t3_projects_by_host` wire key for
    /// `/v1/copilot` (`sai:9488`) backward compatibility while also accepting
    /// `known_projects_by_host`.
    #[serde(
        default,
        rename = "known_t3_projects_by_host",
        alias = "known_projects_by_host",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub known_projects_by_host: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub hub_seq: i64,
}

/// Idempotent outbox batch pushed from a spoke to the Hub (`POST /v1/copilot/push`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubPushBatch {
    pub origin_host: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub episodes: Vec<EpisodicRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<BackgroundEventRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reminders: Vec<ReminderRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub threads: Vec<TrackedThread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fleet_context: Option<FleetContextState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence: Option<HostPresence>,
}

/// Per-item acknowledgment returned by `POST /v1/copilot/push`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubPushAck {
    pub hub_seq: i64,
    /// `true` iff this batch mutated canonical Hub state (bumps `hub_seq` and broadcasts `Delta`).
    #[serde(default)]
    pub mutated: bool,
    /// `true` iff this batch materially changed the spoke's `hub_presence` state
    /// (new host or changed `online`/`screen_locked`/`hud_open`/`last_activity_at`/host metadata).
    #[serde(default)]
    pub presence_changed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acked_episodes: Vec<(String, i64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acked_events: Vec<(String, i64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acked_reminders: Vec<(String, i64)>,
}

/// Full initial fleet state returned by `GET /v1/copilot/snapshot`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubSnapshot {
    pub hub_seq: i64,
    pub docs: Vec<HubDoc>,
    pub episodes: Vec<EpisodicRecord>,
    pub events: Vec<BackgroundEventRecord>,
    pub reminders: Vec<ReminderRecord>,
    pub threads: Vec<TrackedThread>,
    pub fleet_context: FleetContextState,
    pub presence: Vec<HostPresence>,
}

/// Incremental state changes returned by `GET /v1/copilot/delta?since_seq=<N>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubDelta {
    pub since_seq: i64,
    pub hub_seq: i64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub docs: Vec<HubDoc>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub episodes: Vec<EpisodicRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<BackgroundEventRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reminders: Vec<ReminderRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub threads: Vec<TrackedThread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fleet_context: Option<FleetContextState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub presence: Vec<HostPresence>,
}

/// Health payload returned by `GET /v1/copilot/health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubHealth {
    pub ok: bool,
    pub version: String,
    pub hub_seq: i64,
    pub connected_hosts: Vec<String>,
    pub pending_reminders: usize,
}

/// Request sent to `POST /v1/copilot/notify` to deliver or queue a notification on a target host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubNotifyRequest {
    pub origin_host: String,
    pub target_host: String,
    pub notification: NotificationRequest,
}

/// Response returned by `POST /v1/copilot/notify`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubNotifyResponse {
    pub delivered: bool,
    pub queued: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_target: Option<String>,
}

/// Undelivered reminder/notification queued on Hub while target hosts were asleep/locked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedDelivery {
    pub id: i64,
    pub target_host: String,
    pub event: HubStreamEvent,
    pub created_at: DateTime<Utc>,
}

/// Real-time NDJSON push event streamed from Hub to connected spokes (`GET /v1/copilot/stream`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HubStreamEvent {
    Hello {
        hub_seq: i64,
        server_version: String,
    },
    Delta {
        hub_seq: i64,
        origin_host: String,
    },
    DocUpdated {
        doc_key: String,
        rev: i64,
        hub_seq: i64,
        origin_host: String,
    },
    ReminderFired {
        reminder: ReminderRecord,
        fired_at: DateTime<Utc>,
        resolved_target: String,
        hub_seq: i64,
    },
    Notification {
        notification: NotificationRequest,
        origin_host: String,
        resolved_target: String,
        sent_at: DateTime<Utc>,
    },
    PresenceUpdated {
        presence: HostPresence,
    },
    Heartbeat {
        hub_seq: i64,
        timestamp: DateTime<Utc>,
    },
}
