//! Canonical SQLite-backed store (`hub.db`) for the Fleet Copilot Hub.
//!
//! Guarantees:
//! - Monotonic `hub_seq` incremented inside `IMMEDIATE` transactions on every mutation.
//! - Idempotent upserts keyed by global `uid` (`episodes`, `events`, `reminders`) and
//!   `thread_id` (`threads`).
//! - Optimistic CAS + deterministic merge (`profile.md`, `copilot.shared.toml`) for
//!   versioned docs.
//! - Single-owner atomic `claim_due_reminders(now)` with active-unlocked host resolution
//!   and durable `pending_deliveries` unread queuing when all spokes are locked/offline.

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, SecondsFormat, Utc};
use desktop_core::Clock;
use rusqlite::{Connection, Transaction, TransactionBehavior, params};

use crate::hub::merge::{DocMergeOutcome, merge_profile_markdown, merge_shared_toml, sha256_hex};
use crate::hub::{
    DOC_KEY_PROFILE, DOC_KEY_SHARED_CONFIG, FleetContextState, HostPresence, HubDelta, HubDoc,
    HubDocPushRequest, HubDocPushResponse, HubPushAck, HubPushBatch, HubSnapshot, HubStreamEvent,
    QueuedDelivery, validate_doc_key,
};
use crate::memory::prune_stale_active_threads;
use crate::types::{
    BackgroundEventRecord, CopilotError, DEFAULT_MAX_ACTION_LOG, DEFAULT_REMINDER_TARGET_HOST,
    EpisodicRecord, MAX_KNOWN_T3_PROJECTS, MAX_RECENT_FILES, ReminderRecord, ReminderStatus,
    TrackedThread,
};

const DEFAULT_SNAPSHOT_EPISODE_LIMIT: usize = 200;
const DEFAULT_SNAPSHOT_EVENT_LIMIT: usize = 200;
/// Window (seconds) during which an unchanged spoke presence push skips SQLite writes
/// to avoid idle WAL write amplification.
pub const PRESENCE_WRITE_COALESCE_SECS: i64 = 240;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PresenceWriteDecision {
    /// Identical presence fields and previous write is within `PRESENCE_WRITE_COALESCE_SECS`.
    Skip,
    /// Identical presence fields, but `PRESENCE_WRITE_COALESCE_SECS` elapsed (keepalive refresh).
    RefreshTimestampOnly,
    /// New host or material field change (`online`, `screen_locked`, `hud_open`, `last_activity_at`,
    /// `hostname`, `platform`, or `meta_json`).
    MaterialChange,
}

/// Canonical SQLite WAL store backing `desktop copilot hub`.
pub struct HubStore {
    db_path: PathBuf,
    clock: Arc<dyn Clock>,
    conn: Mutex<Connection>,
}

impl std::fmt::Debug for HubStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubStore")
            .field("db_path", &self.db_path)
            .finish_non_exhaustive()
    }
}

impl HubStore {
    /// Open (or create with `0600` permissions) `hub.db` at `db_path`.
    pub fn open(db_path: impl Into<PathBuf>, clock: Arc<dyn Clock>) -> Result<Self, CopilotError> {
        let db_path = db_path.into();
        let conn = open_and_init_hub_db(&db_path)?;
        Ok(Self {
            db_path,
            clock,
            conn: Mutex::new(conn),
        })
    }

    /// Open an in-memory `HubStore` for unit and integration tests.
    pub fn open_in_memory(clock: Arc<dyn Clock>) -> Result<Self, CopilotError> {
        Self::open(":memory:", clock)
    }

    #[must_use]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Return the current monotonic `hub_seq`.
    pub fn current_seq(&self) -> Result<i64, CopilotError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        read_hub_seq(&conn)
    }

    /// Count currently pending reminders on the Hub.
    pub fn pending_reminder_count(&self) -> Result<usize, CopilotError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        let n: i64 = conn.query_row(
            "SELECT COUNT(*) FROM hub_reminders WHERE status = 'pending'",
            [],
            |r| r.get(0),
        )?;
        Ok(usize::try_from(n.max(0)).unwrap_or(0))
    }

    /// Return earliest pending reminder `fire_at` deadline.
    pub fn next_pending_reminder_at(&self) -> Result<Option<DateTime<Utc>>, CopilotError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        let mut stmt = conn.prepare_cached(
            "SELECT fire_at FROM hub_reminders WHERE status = 'pending' ORDER BY fire_at ASC LIMIT 1",
        )?;
        let mut rows = stmt.query([])?;
        if let Some(row) = rows.next()? {
            let raw: String = row.get(0)?;
            Ok(Some(parse_rfc3339(&raw, "hub_reminders.fire_at")?))
        } else {
            Ok(None)
        }
    }

    /// Apply a versioned document push (`profile.md`, `playbooks/<slug>.md`, `copilot.shared.toml`)
    /// with optimistic concurrency (`expected_rev`) and deterministic merge fallback.
    pub fn push_doc(&self, req: HubDocPushRequest) -> Result<HubDocPushResponse, CopilotError> {
        validate_doc_key(&req.doc_key)?;
        let origin_host = req.origin_host.trim();
        if origin_host.is_empty() {
            return Err(CopilotError::InvalidInput(
                "doc push requires non-empty origin_host".into(),
            ));
        }

        let now = self.clock.now();
        let now_str = format_utc(now);

        let mut conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let existing = load_doc_tx(&tx, &req.doc_key)?;
        let mut merged = false;
        let mut conflict_copy = None;
        let final_content: String;
        let final_deleted: bool;
        let next_rev: i64;

        match existing {
            None => {
                final_content = req.content;
                final_deleted = req.deleted;
                next_rev = 1;
            }
            Some(cur) => {
                let incoming_sha = sha256_hex(&req.content);
                if cur.sha256 == incoming_sha && cur.deleted == req.deleted {
                    // Idempotent no-op push.
                    let seq = read_hub_seq(&tx)?;
                    tx.commit()?;
                    return Ok(HubDocPushResponse {
                        doc: cur,
                        merged: false,
                        conflict_copy: None,
                        hub_seq: seq,
                    });
                }

                if req.expected_rev == cur.rev || req.deleted {
                    final_content = req.content;
                    final_deleted = req.deleted;
                    next_rev = cur.rev + 1;
                } else {
                    // Concurrent modification: apply doc-specific merge policy.
                    merged = true;
                    final_deleted = false;
                    next_rev = cur.rev + 1;
                    if req.doc_key == DOC_KEY_PROFILE {
                        match merge_profile_markdown(
                            req.base_content.as_deref(),
                            &cur.content,
                            &req.content,
                        ) {
                            DocMergeOutcome::Clean(content) => {
                                final_content = content;
                            }
                            DocMergeOutcome::ConflictLww {
                                winner_content,
                                conflict_copy: displaced,
                            } => {
                                final_content = winner_content;
                                conflict_copy = Some(displaced);
                            }
                        }
                    } else if req.doc_key == DOC_KEY_SHARED_CONFIG {
                        match merge_shared_toml(&cur.content, &req.content) {
                            Ok(content) => {
                                final_content = content;
                            }
                            Err(_) => {
                                final_content = req.content;
                                conflict_copy = Some(cur.content);
                            }
                        }
                    } else {
                        // Per-slug playbook conflict: LWW + return displaced copy for `.conflict-*`.
                        final_content = req.content;
                        conflict_copy = Some(cur.content);
                    }
                }
            }
        }

        let seq = bump_hub_seq(&tx)?;
        let sha = sha256_hex(&final_content);
        tx.execute(
            "INSERT INTO hub_docs (doc_key, rev, sha256, content, updated_at, origin_host, deleted, hub_seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(doc_key) DO UPDATE SET
                 rev = excluded.rev,
                 sha256 = excluded.sha256,
                 content = excluded.content,
                 updated_at = excluded.updated_at,
                 origin_host = excluded.origin_host,
                 deleted = excluded.deleted,
                 hub_seq = excluded.hub_seq",
            params![
                req.doc_key,
                next_rev,
                sha,
                final_content,
                now_str,
                origin_host,
                i64::from(final_deleted),
                seq
            ],
        )?;
        tx.commit()?;
        tighten_db_permissions(&self.db_path);

        Ok(HubDocPushResponse {
            doc: HubDoc {
                doc_key: req.doc_key,
                rev: next_rev,
                sha256: sha,
                content: final_content,
                updated_at: now,
                origin_host: origin_host.to_string(),
                deleted: final_deleted,
                hub_seq: seq,
            },
            merged,
            conflict_copy,
            hub_seq: seq,
        })
    }

    /// Apply an idempotent spoke outbox batch inside one atomic transaction.
    pub fn apply_push_batch(&self, batch: HubPushBatch) -> Result<HubPushAck, CopilotError> {
        let origin = batch.origin_host.trim();
        if origin.is_empty() {
            return Err(CopilotError::InvalidInput(
                "hub push batch requires non-empty origin_host".into(),
            ));
        }

        let now = self.clock.now();
        let now_str = format_utc(now);
        let presence = batch.presence.map(|mut pres| {
            if pres.host_alias.trim().is_empty() {
                pres.host_alias = origin.to_string();
            }
            pres.updated_at = now;
            pres
        });

        let mut conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;

        // Fast read-only path: if the batch carries no canonical records and presence is
        // absent or coalesced, skip opening an IMMEDIATE write transaction entirely so
        // idle spokes generate zero WAL frames.
        let has_non_presence_items = !batch.episodes.is_empty()
            || !batch.events.is_empty()
            || !batch.reminders.is_empty()
            || !batch.threads.is_empty()
            || batch.fleet_context.is_some();
        if !has_non_presence_items {
            let decision = match presence.as_ref() {
                None => PresenceWriteDecision::Skip,
                Some(pres) => classify_presence_write(&conn, pres, now)?,
            };
            if decision == PresenceWriteDecision::Skip {
                return Ok(HubPushAck {
                    hub_seq: read_hub_seq(&conn)?,
                    mutated: false,
                    presence_changed: false,
                    ..HubPushAck::default()
                });
            }
        }

        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let mut ack = HubPushAck::default();
        let mut mutated = false;

        for ep in batch.episodes {
            let uid = ep
                .uid
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            let existing_seq: Option<i64> = tx
                .query_row(
                    "SELECT hub_seq FROM hub_episodes WHERE uid = ?1",
                    params![&uid],
                    |r| r.get(0),
                )
                .ok();
            let seq = if let Some(s) = existing_seq {
                s
            } else {
                mutated = true;
                let s = bump_hub_seq(&tx)?;
                let host = if ep.host.trim().is_empty() || ep.host.eq_ignore_ascii_case("local") {
                    origin.to_string()
                } else {
                    ep.host.trim().to_string()
                };
                tx.execute(
                    "INSERT INTO hub_episodes (uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![
                        uid,
                        format_utc(ep.timestamp),
                        ep.app,
                        host,
                        ep.summary,
                        ep.thread_id,
                        ep.pr_url,
                        ep.board_id,
                        s
                    ],
                )?;
                s
            };
            ack.acked_episodes.push((uid, seq));
        }

        for ev in batch.events {
            let uid = ev
                .uid
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            let existing_seq: Option<i64> = tx
                .query_row(
                    "SELECT hub_seq FROM hub_events WHERE uid = ?1",
                    params![&uid],
                    |r| r.get(0),
                )
                .ok();
            let seq = if let Some(s) = existing_seq {
                s
            } else {
                mutated = true;
                let s = bump_hub_seq(&tx)?;
                let host = ev
                    .host
                    .as_deref()
                    .map(str::trim)
                    .filter(|h| !h.is_empty() && !h.eq_ignore_ascii_case("local"))
                    .unwrap_or(origin);
                tx.execute(
                    "INSERT INTO hub_events (
                         uid, timestamp, kind, source, thread_id, host, project, topic,
                         previous_status, status, title, summary, payload_json, hub_seq
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                    params![
                        uid,
                        format_utc(ev.timestamp),
                        ev.kind,
                        ev.source,
                        ev.thread_id,
                        host,
                        ev.project,
                        ev.topic,
                        ev.previous_status,
                        ev.status,
                        ev.title,
                        ev.summary,
                        ev.payload_json,
                        s
                    ],
                )?;
                s
            };
            ack.acked_events.push((uid, seq));
        }

        for rem in batch.reminders {
            let uid = rem
                .uid
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            let existing: Option<(String, i64)> = tx
                .query_row(
                    "SELECT status, hub_seq FROM hub_reminders WHERE uid = ?1",
                    params![&uid],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .ok();
            let seq = match existing {
                None => {
                    mutated = true;
                    let s = bump_hub_seq(&tx)?;
                    let origin_host = rem
                        .origin_host
                        .as_deref()
                        .map(str::trim)
                        .filter(|h| !h.is_empty() && !h.eq_ignore_ascii_case("local"))
                        .unwrap_or(origin);
                    let target_host = match rem.target_host.as_deref() {
                        Some(raw) => {
                            let validated = crate::types::validate_target_host(raw)?;
                            if validated.eq_ignore_ascii_case("local") {
                                origin_host.to_string()
                            } else {
                                validated
                            }
                        }
                        None => DEFAULT_REMINDER_TARGET_HOST.to_string(),
                    };
                    tx.execute(
                        "INSERT INTO hub_reminders (
                             uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                             origin_host, target_host, hub_seq, updated_at
                         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                        params![
                            uid,
                            format_utc(rem.created_at),
                            format_utc(rem.fire_at),
                            rem.title,
                            rem.message,
                            rem.wake_prompt,
                            rem.status.as_str(),
                            rem.fired_at.map(format_utc),
                            origin_host,
                            target_host,
                            s,
                            now_str
                        ],
                    )?;
                    s
                }
                Some((cur_status, cur_seq)) => {
                    // Only allow pending -> cancelled transitions from spoke pushes;
                    // firing is owned exclusively by the Hub scheduler.
                    if cur_status == "pending" && rem.status == ReminderStatus::Cancelled {
                        mutated = true;
                        let s = bump_hub_seq(&tx)?;
                        tx.execute(
                            "UPDATE hub_reminders SET status = 'cancelled', hub_seq = ?2, updated_at = ?3
                             WHERE uid = ?1 AND status = 'pending'",
                            params![&uid, s, now_str],
                        )?;
                        s
                    } else {
                        cur_seq
                    }
                }
            };
            ack.acked_reminders.push((uid, seq));
        }

        for mut th in batch.threads {
            let tid = th.thread_id.trim();
            if tid.is_empty() || crate::memory::is_subagent_thread_id(tid) {
                continue;
            }
            if th.host.trim().is_empty() || th.host.eq_ignore_ascii_case("local") {
                th.host = origin.to_string();
            }
            let existing_updated: Option<String> = tx
                .query_row(
                    "SELECT updated_at FROM hub_threads WHERE thread_id = ?1",
                    params![tid],
                    |r| r.get(0),
                )
                .ok();
            let incoming_ts = format_utc(th.updated_at);
            if existing_updated
                .as_deref()
                .is_some_and(|prev| prev >= incoming_ts.as_str())
            {
                continue;
            }
            mutated = true;
            let s = bump_hub_seq(&tx)?;
            let json = serde_json::to_string(&th)
                .map_err(|err| CopilotError::Hub(format!("serialize tracked thread: {err}")))?;
            tx.execute(
                "INSERT INTO hub_threads (thread_id, host, environment_id, updated_at, payload_json, hub_seq)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(thread_id) DO UPDATE SET
                     host = excluded.host,
                     environment_id = COALESCE(excluded.environment_id, hub_threads.environment_id),
                     updated_at = excluded.updated_at,
                     payload_json = excluded.payload_json,
                     hub_seq = excluded.hub_seq",
                params![tid, th.host, th.environment_id, incoming_ts, json, s],
            )?;
        }

        if let Some(incoming_ctx) = batch.fleet_context {
            let before_ctx = load_fleet_context_tx(&tx)?;
            let mut merged_ctx = before_ctx.clone();
            if let Some(pr) = incoming_ctx.last_pr {
                merged_ctx.last_pr = Some(pr);
            }
            if let Some(tid) = incoming_ctx.last_thread_id {
                merged_ctx.last_thread_id = Some(tid);
            }
            if let Some(model) = incoming_ctx.preferred_model {
                merged_ctx.preferred_model = Some(model);
            }
            for f in incoming_ctx.recent_files.into_iter().rev() {
                merged_ctx.recent_files.retain(|x| x != &f);
                merged_ctx.recent_files.insert(0, f);
            }
            merged_ctx.recent_files.truncate(MAX_RECENT_FILES);
            for act in incoming_ctx.recent_actions {
                if !merged_ctx
                    .recent_actions
                    .iter()
                    .any(|a| a.timestamp == act.timestamp && a.summary == act.summary)
                {
                    merged_ctx.recent_actions.push(act);
                }
            }
            merged_ctx.recent_actions.sort_by_key(|a| a.timestamp);
            if merged_ctx.recent_actions.len() > DEFAULT_MAX_ACTION_LOG {
                let drop_n = merged_ctx.recent_actions.len() - DEFAULT_MAX_ACTION_LOG;
                merged_ctx.recent_actions.drain(0..drop_n);
            }
            for (host_key, projs) in incoming_ctx.known_projects_by_host {
                let entry = merged_ctx
                    .known_projects_by_host
                    .entry(host_key)
                    .or_default();
                for (name, id) in projs {
                    entry.insert(name, id);
                }
                while entry.len() > MAX_KNOWN_T3_PROJECTS {
                    let _ = entry.pop_last();
                }
            }
            let ctx_changed = merged_ctx.last_pr != before_ctx.last_pr
                || merged_ctx.last_thread_id != before_ctx.last_thread_id
                || merged_ctx.preferred_model != before_ctx.preferred_model
                || merged_ctx.recent_files != before_ctx.recent_files
                || merged_ctx.recent_actions != before_ctx.recent_actions
                || merged_ctx.known_projects_by_host != before_ctx.known_projects_by_host;
            if ctx_changed {
                mutated = true;
                let s = bump_hub_seq(&tx)?;
                merged_ctx.updated_at = Some(now);
                merged_ctx.hub_seq = s;
                save_fleet_context_tx(&tx, &merged_ctx)?;
            }
        }

        let mut presence_written = false;
        let mut presence_changed = false;
        if let Some(pres) = presence {
            match classify_presence_write(&tx, &pres, now)? {
                PresenceWriteDecision::Skip => {}
                PresenceWriteDecision::RefreshTimestampOnly => {
                    upsert_presence_tx(&tx, &pres)?;
                    presence_written = true;
                }
                PresenceWriteDecision::MaterialChange => {
                    upsert_presence_tx(&tx, &pres)?;
                    presence_written = true;
                    presence_changed = true;
                }
            }
        }

        ack.hub_seq = read_hub_seq(&tx)?;
        ack.mutated = mutated;
        ack.presence_changed = presence_changed;
        if mutated || presence_written {
            tx.commit()?;
        } else {
            tx.rollback()?;
        }
        if mutated {
            tighten_db_permissions(&self.db_path);
        }
        Ok(ack)
    }

    /// Upsert a spoke's live presence record (online/locked/active), coalescing unchanged
    /// writes within [`PRESENCE_WRITE_COALESCE_SECS`].
    pub fn upsert_presence(&self, mut pres: HostPresence) -> Result<(), CopilotError> {
        let now = self.clock.now();
        pres.updated_at = now;
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        if classify_presence_write(&conn, &pres, now)? == PresenceWriteDecision::Skip {
            return Ok(());
        }
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        upsert_presence_tx(&tx, &pres)?;
        tx.commit()?;
        Ok(())
    }

    /// Run a non-blocking passive SQLite WAL checkpoint (`PRAGMA wal_checkpoint(PASSIVE)`)
    /// so `hub.db-wal` stays small on always-on Hub hosts without stalling readers or writers.
    pub fn checkpoint_wal_passive(&self) -> Result<(), CopilotError> {
        if self.db_path == Path::new(":memory:") {
            return Ok(());
        }
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        let (busy, log, checkpointed): (i64, i64, i64) =
            conn.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?;
        tracing::debug!(
            busy,
            wal_frames = log,
            checkpointed,
            "completed passive hub WAL checkpoint"
        );
        Ok(())
    }

    /// Mark a host offline when its outbound NDJSON stream disconnects.
    pub fn mark_host_offline(&self, host_alias: &str) -> Result<(), CopilotError> {
        let now_str = format_utc(self.clock.now());
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        conn.execute(
            "UPDATE hub_presence SET online = 0, updated_at = ?2 WHERE host_alias = ?1 AND online != 0",
            params![host_alias, now_str],
        )?;
        Ok(())
    }

    /// List all known host presence records ordered by most recent activity first.
    pub fn list_presence(&self) -> Result<Vec<HostPresence>, CopilotError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        load_all_presence(&conn)
    }

    /// Resolve the best delivery target host for `target_host` (`"active"` or explicit alias)
    /// given the set of currently connected stream host aliases.
    pub fn resolve_delivery_target(
        &self,
        target_host: &str,
        connected_hosts: &[String],
    ) -> Result<Option<String>, CopilotError> {
        let presence = self.list_presence()?;
        Ok(select_delivery_target(
            target_host,
            &presence,
            connected_hosts,
        ))
    }

    /// Single-owner atomic claim of all pending reminders with `fire_at <= now`.
    ///
    /// Marks each reminder `fired`, records a canonical `reminder` background event,
    /// bumps `hub_seq`, and returns `(ReminderRecord, hub_seq)` pairs.
    pub fn claim_due_reminders(
        &self,
        now: DateTime<Utc>,
    ) -> Result<Vec<(ReminderRecord, i64)>, CopilotError> {
        let now_str = format_utc(now);
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        let has_due: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM hub_reminders WHERE status = 'pending' AND fire_at <= ?1)",
            params![&now_str],
            |r| r.get(0),
        )?;
        if !has_due {
            return Ok(Vec::new());
        }
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let due = {
            let mut stmt = tx.prepare_cached(
                "SELECT id, uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                        origin_host, target_host, hub_seq
                 FROM hub_reminders
                 WHERE status = 'pending' AND fire_at <= ?1
                 ORDER BY fire_at ASC, id ASC",
            )?;
            let rows = stmt.query_map(params![&now_str], parse_hub_reminder_row)?;
            let mut out = Vec::new();
            for row in rows {
                out.push(decode_hub_reminder_row(row?)?);
            }
            out
        };

        let mut claimed = Vec::with_capacity(due.len());
        for mut rec in due {
            let seq = bump_hub_seq(&tx)?;
            tx.execute(
                "UPDATE hub_reminders
                 SET status = 'fired', fired_at = ?1, hub_seq = ?2, updated_at = ?1
                 WHERE id = ?3 AND status = 'pending'",
                params![&now_str, seq, rec.id],
            )?;
            rec.status = ReminderStatus::Fired;
            rec.fired_at = Some(now);
            rec.hub_seq = Some(seq);

            // Persist a canonical background event for fleet-wide auditability.
            let ev_uid = uuid::Uuid::new_v4().to_string();
            let ev_seq = bump_hub_seq(&tx)?;
            let payload_json = serde_json::to_string(&rec).ok();
            tx.execute(
                "INSERT INTO hub_events (
                     uid, timestamp, kind, source, thread_id, host, project, topic,
                     previous_status, status, title, summary, payload_json, hub_seq
                 ) VALUES (?1, ?2, 'reminder', 'hub_reminder_scheduler', NULL, ?3, NULL, ?4,
                           'pending', 'fired', ?4, ?5, ?6, ?7)",
                params![
                    ev_uid,
                    &now_str,
                    rec.origin_host.as_deref().unwrap_or("hub"),
                    &rec.title,
                    &rec.message,
                    payload_json,
                    ev_seq
                ],
            )?;

            claimed.push((rec, ev_seq));
        }
        tx.commit()?;
        if !claimed.is_empty() {
            tighten_db_permissions(&self.db_path);
        }
        Ok(claimed)
    }

    /// Persist an undelivered stream event for a target host (or `"active"`) when no
    /// eligible unlocked spoke is currently online.
    pub fn enqueue_delivery(
        &self,
        target_host: &str,
        event: &HubStreamEvent,
    ) -> Result<i64, CopilotError> {
        let now_str = format_utc(self.clock.now());
        let payload = serde_json::to_string(event)
            .map_err(|err| CopilotError::Hub(format!("serialize queued delivery: {err}")))?;
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        conn.execute(
            "INSERT INTO hub_pending_deliveries (target_host, payload_json, created_at)
             VALUES (?1, ?2, ?3)",
            params![target_host, payload, now_str],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Atomically drain queued deliveries eligible for `host_alias` (exact match, plus
    /// `"active"` deliveries when `is_unlocked` is `true`).
    pub fn drain_deliveries_for_host(
        &self,
        host_alias: &str,
        is_unlocked: bool,
    ) -> Result<Vec<QueuedDelivery>, CopilotError> {
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        let has_pending: bool = if is_unlocked {
            conn.query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM hub_pending_deliveries
                     WHERE LOWER(target_host) = LOWER(?1) OR target_host = 'active'
                 )",
                params![host_alias],
                |r| r.get(0),
            )?
        } else {
            conn.query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM hub_pending_deliveries
                     WHERE LOWER(target_host) = LOWER(?1)
                 )",
                params![host_alias],
                |r| r.get(0),
            )?
        };
        if !has_pending {
            return Ok(Vec::new());
        }
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let rows: Vec<(i64, String, String, String)> = {
            let mut stmt = if is_unlocked {
                tx.prepare_cached(
                    "SELECT id, target_host, payload_json, created_at
                     FROM hub_pending_deliveries
                     WHERE LOWER(target_host) = LOWER(?1) OR target_host = 'active'
                     ORDER BY id ASC",
                )?
            } else {
                tx.prepare_cached(
                    "SELECT id, target_host, payload_json, created_at
                     FROM hub_pending_deliveries
                     WHERE LOWER(target_host) = LOWER(?1)
                     ORDER BY id ASC",
                )?
            };
            stmt.query_map(params![host_alias], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?
            .collect::<Result<Vec<_>, _>>()?
        };

        let mut out = Vec::with_capacity(rows.len());
        for (id, target_host, payload_json, created_raw) in rows {
            tx.execute(
                "DELETE FROM hub_pending_deliveries WHERE id = ?1",
                params![id],
            )?;
            if let Ok(event) = serde_json::from_str::<HubStreamEvent>(&payload_json) {
                let created_at = parse_rfc3339(&created_raw, "hub_pending_deliveries.created_at")?;
                out.push(QueuedDelivery {
                    id,
                    target_host,
                    event,
                    created_at,
                });
            }
        }
        tx.commit()?;
        Ok(out)
    }

    /// Return a full initial fleet snapshot (`GET /v1/copilot/snapshot`).
    pub fn snapshot(&self) -> Result<HubSnapshot, CopilotError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        let hub_seq = read_hub_seq(&conn)?;
        let docs = load_docs_since(&conn, 0)?;
        let episodes = load_episodes_snapshot(&conn, DEFAULT_SNAPSHOT_EPISODE_LIMIT)?;
        let events = load_events_snapshot(&conn, DEFAULT_SNAPSHOT_EVENT_LIMIT)?;
        let reminders = load_reminders_since(&conn, 0)?;
        let mut threads = load_threads_since(&conn, 0)?;
        prune_stale_active_threads(&mut threads, self.clock.now());
        let fleet_context = load_fleet_context_conn(&conn)?;
        let presence = load_all_presence(&conn)?;

        Ok(HubSnapshot {
            hub_seq,
            docs,
            episodes,
            events,
            reminders,
            threads,
            fleet_context,
            presence,
        })
    }

    /// Return incremental changes strictly after `since_seq` (`GET /v1/copilot/delta`).
    pub fn delta(&self, since_seq: i64) -> Result<HubDelta, CopilotError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CopilotError::Hub("hub db lock poisoned".into()))?;
        let hub_seq = read_hub_seq(&conn)?;
        let docs = load_docs_since(&conn, since_seq)?;
        let episodes = load_episodes_since(&conn, since_seq)?;
        let events = load_events_since(&conn, since_seq)?;
        let reminders = load_reminders_since(&conn, since_seq)?;
        let threads = load_threads_since(&conn, since_seq)?;
        let ctx = load_fleet_context_conn(&conn)?;
        let fleet_context = (ctx.hub_seq > since_seq).then_some(ctx);
        let presence = load_all_presence(&conn)?;

        Ok(HubDelta {
            since_seq,
            hub_seq,
            docs,
            episodes,
            events,
            reminders,
            threads,
            fleet_context,
            presence,
        })
    }
}

/// Pure selection rule for follow-me delivery (`target_host = "active"` or explicit alias):
/// 1. Explicit alias: deliver if connected right now; else `None` (queue for that host).
/// 2. `"active"`: pick the connected, **unlocked** host with the most recent `last_activity_at`;
///    if no presence record exists for a connected host, fall back to the first connected host;
///    if all connected hosts report `screen_locked == true` (or none connected), return `None`
///    so Hub queues the delivery until a Mac unlocks/connects.
#[must_use]
pub fn select_delivery_target(
    target_host: &str,
    presence: &[HostPresence],
    connected_hosts: &[String],
) -> Option<String> {
    let target = target_host.trim();
    if target.is_empty() || target.eq_ignore_ascii_case(DEFAULT_REMINDER_TARGET_HOST) {
        let mut best: Option<(&HostPresence, String)> = None;
        for host in connected_hosts {
            if let Some(p) = presence
                .iter()
                .find(|p| p.host_alias.eq_ignore_ascii_case(host))
            {
                if p.screen_locked {
                    continue;
                }
                let replace = match &best {
                    None => true,
                    Some((cur, _)) => p.last_activity_at > cur.last_activity_at,
                };
                if replace {
                    best = Some((p, host.clone()));
                }
            }
        }
        if let Some((_, chosen)) = best {
            return Some(chosen);
        }
        // Fallback: if a connected host has not posted presence yet (unknown lock state), deliver.
        for host in connected_hosts {
            let has_locked_record = presence
                .iter()
                .any(|p| p.host_alias.eq_ignore_ascii_case(host) && p.screen_locked);
            if !has_locked_record {
                return Some(host.clone());
            }
        }
        None
    } else {
        connected_hosts
            .iter()
            .find(|h| h.eq_ignore_ascii_case(target))
            .cloned()
    }
}

// ---------------------------------------------------------------------------
// SQLite initialization & row codecs
// ---------------------------------------------------------------------------

fn open_and_init_hub_db(path: &Path) -> Result<Connection, CopilotError> {
    let is_memory = path == Path::new(":memory:");
    if !is_memory {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| CopilotError::Hub(format!("create hub db dir: {err}")))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
            }
        }
        if !path.exists() {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                opts.mode(0o600);
            }
            let _ = opts.open(path);
        }
    }

    let conn = Connection::open(path)?;
    conn.pragma_update(None, "busy_timeout", 5_000_i64)?;
    if !is_memory {
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
    }

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS hub_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        INSERT OR IGNORE INTO hub_meta (key, value) VALUES ('hub_seq', '0');

        CREATE TABLE IF NOT EXISTS hub_docs (
            doc_key TEXT PRIMARY KEY,
            rev INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            content TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            origin_host TEXT NOT NULL,
            deleted INTEGER NOT NULL DEFAULT 0,
            hub_seq INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hub_docs_seq ON hub_docs(hub_seq);

        CREATE TABLE IF NOT EXISTS hub_episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT NOT NULL UNIQUE,
            timestamp TEXT NOT NULL,
            app TEXT,
            host TEXT NOT NULL,
            summary TEXT NOT NULL,
            thread_id TEXT,
            pr_url TEXT,
            board_id TEXT,
            hub_seq INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hub_episodes_seq ON hub_episodes(hub_seq);

        CREATE TABLE IF NOT EXISTS hub_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT NOT NULL UNIQUE,
            timestamp TEXT NOT NULL,
            kind TEXT NOT NULL,
            source TEXT NOT NULL,
            thread_id TEXT,
            host TEXT,
            project TEXT,
            topic TEXT,
            previous_status TEXT,
            status TEXT,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            payload_json TEXT,
            hub_seq INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hub_events_seq ON hub_events(hub_seq);

        CREATE TABLE IF NOT EXISTS hub_reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            fire_at TEXT NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            wake_prompt TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            fired_at TEXT,
            origin_host TEXT NOT NULL,
            target_host TEXT NOT NULL DEFAULT 'active',
            hub_seq INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hub_reminders_status_fire ON hub_reminders(status, fire_at);
        CREATE INDEX IF NOT EXISTS idx_hub_reminders_seq ON hub_reminders(hub_seq);

        CREATE TABLE IF NOT EXISTS hub_threads (
            thread_id TEXT PRIMARY KEY,
            host TEXT NOT NULL,
            environment_id TEXT,
            updated_at TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            hub_seq INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hub_threads_seq ON hub_threads(hub_seq);

        CREATE TABLE IF NOT EXISTS hub_presence (
            host_alias TEXT PRIMARY KEY,
            hostname TEXT,
            platform TEXT,
            online INTEGER NOT NULL DEFAULT 0,
            screen_locked INTEGER NOT NULL DEFAULT 0,
            hud_open INTEGER NOT NULL DEFAULT 0,
            last_activity_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            meta_json TEXT
        );

        CREATE TABLE IF NOT EXISTS hub_pending_deliveries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_host TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hub_pending_target ON hub_pending_deliveries(target_host);",
    )?;

    if !is_memory {
        tighten_db_permissions(path);
    }
    Ok(conn)
}

fn tighten_db_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if path == Path::new(":memory:") {
            return;
        }
        let base = path.to_string_lossy();
        for suffix in ["", "-wal", "-shm"] {
            let p = PathBuf::from(format!("{base}{suffix}"));
            if p.exists() {
                let _ = fs::set_permissions(&p, fs::Permissions::from_mode(0o600));
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn read_hub_seq(conn: &Connection) -> Result<i64, CopilotError> {
    let raw: String = conn.query_row(
        "SELECT value FROM hub_meta WHERE key = 'hub_seq'",
        [],
        |r| r.get(0),
    )?;
    raw.trim()
        .parse::<i64>()
        .map_err(|err| CopilotError::Hub(format!("invalid hub_seq {raw:?}: {err}")))
}

fn bump_hub_seq(tx: &Transaction<'_>) -> Result<i64, CopilotError> {
    let next = read_hub_seq(tx)? + 1;
    tx.execute(
        "UPDATE hub_meta SET value = ?1 WHERE key = 'hub_seq'",
        params![next.to_string()],
    )?;
    Ok(next)
}

fn format_utc(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::Nanos, true)
}

fn parse_rfc3339(raw: &str, field: &str) -> Result<DateTime<Utc>, CopilotError> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|err| CopilotError::Hub(format!("invalid timestamp in {field} ({raw:?}): {err}")))
}

fn load_doc_tx(tx: &Transaction<'_>, key: &str) -> Result<Option<HubDoc>, CopilotError> {
    let mut stmt = tx.prepare_cached(
        "SELECT doc_key, rev, sha256, content, updated_at, origin_host, deleted, hub_seq
         FROM hub_docs WHERE doc_key = ?1",
    )?;
    let mut rows = stmt.query(params![key])?;
    if let Some(row) = rows.next()? {
        let updated_raw: String = row.get(4)?;
        let deleted_i: i64 = row.get(6)?;
        Ok(Some(HubDoc {
            doc_key: row.get(0)?,
            rev: row.get(1)?,
            sha256: row.get(2)?,
            content: row.get(3)?,
            updated_at: parse_rfc3339(&updated_raw, "hub_docs.updated_at")?,
            origin_host: row.get(5)?,
            deleted: deleted_i != 0,
            hub_seq: row.get(7)?,
        }))
    } else {
        Ok(None)
    }
}

fn load_docs_since(conn: &Connection, since_seq: i64) -> Result<Vec<HubDoc>, CopilotError> {
    let mut stmt = conn.prepare_cached(
        "SELECT doc_key, rev, sha256, content, updated_at, origin_host, deleted, hub_seq
         FROM hub_docs WHERE hub_seq > ?1 ORDER BY doc_key ASC",
    )?;
    let rows = stmt.query_map(params![since_seq], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, String>(3)?,
            r.get::<_, String>(4)?,
            r.get::<_, String>(5)?,
            r.get::<_, i64>(6)?,
            r.get::<_, i64>(7)?,
        ))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (doc_key, rev, sha256, content, updated_raw, origin_host, deleted_i, hub_seq) = row?;
        out.push(HubDoc {
            doc_key,
            rev,
            sha256,
            content,
            updated_at: parse_rfc3339(&updated_raw, "hub_docs.updated_at")?,
            origin_host,
            deleted: deleted_i != 0,
            hub_seq,
        });
    }
    Ok(out)
}

fn load_episodes_snapshot(
    conn: &Connection,
    limit: usize,
) -> Result<Vec<EpisodicRecord>, CopilotError> {
    let limit_i64 = i64::try_from(limit).unwrap_or(200);
    let mut stmt = conn.prepare_cached(
        "SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
         FROM (
             SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
             FROM hub_episodes ORDER BY hub_seq DESC LIMIT ?1
         ) ORDER BY hub_seq ASC",
    )?;
    collect_hub_episodes(stmt.query_map(params![limit_i64], parse_hub_episode_row)?)
}

fn load_episodes_since(
    conn: &Connection,
    since_seq: i64,
) -> Result<Vec<EpisodicRecord>, CopilotError> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
         FROM hub_episodes WHERE hub_seq > ?1 ORDER BY hub_seq ASC",
    )?;
    collect_hub_episodes(stmt.query_map(params![since_seq], parse_hub_episode_row)?)
}

type RawHubEpisode = (
    i64,
    String,
    String,
    Option<String>,
    String,
    String,
    Option<String>,
    Option<String>,
    Option<String>,
    i64,
);

fn parse_hub_episode_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<RawHubEpisode> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
        r.get(7)?,
        r.get(8)?,
        r.get(9)?,
    ))
}

fn collect_hub_episodes(
    rows: rusqlite::MappedRows<
        '_,
        impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<RawHubEpisode>,
    >,
) -> Result<Vec<EpisodicRecord>, CopilotError> {
    let mut out = Vec::new();
    for row in rows {
        let (id, uid, ts_raw, app, host, summary, thread_id, pr_url, board_id, hub_seq) = row?;
        out.push(EpisodicRecord {
            id,
            uid: Some(uid),
            timestamp: parse_rfc3339(&ts_raw, "hub_episodes.timestamp")?,
            app,
            host,
            summary,
            thread_id,
            pr_url,
            board_id,
            hub_seq: Some(hub_seq),
        });
    }
    Ok(out)
}

fn load_events_snapshot(
    conn: &Connection,
    limit: usize,
) -> Result<Vec<BackgroundEventRecord>, CopilotError> {
    let limit_i64 = i64::try_from(limit).unwrap_or(200);
    let mut stmt = conn.prepare_cached(
        "SELECT id, uid, timestamp, kind, source, thread_id, host, project, topic,
                previous_status, status, title, summary, payload_json, hub_seq
         FROM (
             SELECT id, uid, timestamp, kind, source, thread_id, host, project, topic,
                    previous_status, status, title, summary, payload_json, hub_seq
             FROM hub_events ORDER BY hub_seq DESC LIMIT ?1
         ) ORDER BY hub_seq ASC",
    )?;
    collect_hub_events(stmt.query_map(params![limit_i64], parse_hub_event_row)?)
}

fn load_events_since(
    conn: &Connection,
    since_seq: i64,
) -> Result<Vec<BackgroundEventRecord>, CopilotError> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, uid, timestamp, kind, source, thread_id, host, project, topic,
                previous_status, status, title, summary, payload_json, hub_seq
         FROM hub_events WHERE hub_seq > ?1 ORDER BY hub_seq ASC",
    )?;
    collect_hub_events(stmt.query_map(params![since_seq], parse_hub_event_row)?)
}

type RawHubEvent = (
    i64,
    String,
    String,
    String,
    String,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    String,
    String,
    Option<String>,
    i64,
);

fn parse_hub_event_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<RawHubEvent> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
        r.get(7)?,
        r.get(8)?,
        r.get(9)?,
        r.get(10)?,
        r.get(11)?,
        r.get(12)?,
        r.get(13)?,
        r.get(14)?,
    ))
}

fn collect_hub_events(
    rows: rusqlite::MappedRows<'_, impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<RawHubEvent>>,
) -> Result<Vec<BackgroundEventRecord>, CopilotError> {
    let mut out = Vec::new();
    for row in rows {
        let (
            id,
            uid,
            ts_raw,
            kind,
            source,
            thread_id,
            host,
            project,
            topic,
            previous_status,
            status,
            title,
            summary,
            payload_json,
            hub_seq,
        ) = row?;
        out.push(BackgroundEventRecord {
            id,
            uid: Some(uid),
            timestamp: parse_rfc3339(&ts_raw, "hub_events.timestamp")?,
            kind,
            source,
            thread_id,
            host,
            project,
            topic,
            previous_status,
            status,
            title,
            summary,
            payload_json,
            hub_seq: Some(hub_seq),
        });
    }
    Ok(out)
}

type RawHubReminder = (
    i64,
    String,
    String,
    String,
    String,
    String,
    Option<String>,
    String,
    Option<String>,
    String,
    String,
    i64,
);

fn parse_hub_reminder_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<RawHubReminder> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
        r.get(7)?,
        r.get(8)?,
        r.get(9)?,
        r.get(10)?,
        r.get(11)?,
    ))
}

fn decode_hub_reminder_row(raw: RawHubReminder) -> Result<ReminderRecord, CopilotError> {
    let (
        id,
        uid,
        created_raw,
        fire_raw,
        title,
        message,
        wake_prompt,
        status_raw,
        fired_raw,
        origin_host,
        target_host,
        hub_seq,
    ) = raw;
    let fired_at = match fired_raw {
        Some(ts) => Some(parse_rfc3339(&ts, "hub_reminders.fired_at")?),
        None => None,
    };
    Ok(ReminderRecord {
        id,
        uid: Some(uid),
        created_at: parse_rfc3339(&created_raw, "hub_reminders.created_at")?,
        fire_at: parse_rfc3339(&fire_raw, "hub_reminders.fire_at")?,
        title,
        message,
        wake_prompt,
        status: ReminderStatus::parse(&status_raw)?,
        fired_at,
        origin_host: Some(origin_host),
        target_host: Some(target_host),
        hub_seq: Some(hub_seq),
    })
}

fn load_reminders_since(
    conn: &Connection,
    since_seq: i64,
) -> Result<Vec<ReminderRecord>, CopilotError> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                origin_host, target_host, hub_seq
         FROM hub_reminders WHERE hub_seq > ?1 ORDER BY hub_seq ASC",
    )?;
    let rows = stmt.query_map(params![since_seq], parse_hub_reminder_row)?;
    let mut out = Vec::new();
    for row in rows {
        out.push(decode_hub_reminder_row(row?)?);
    }
    Ok(out)
}

fn load_threads_since(
    conn: &Connection,
    since_seq: i64,
) -> Result<Vec<TrackedThread>, CopilotError> {
    let mut stmt = conn.prepare_cached(
        "SELECT payload_json FROM hub_threads WHERE hub_seq > ?1 ORDER BY updated_at DESC",
    )?;
    let rows = stmt.query_map(params![since_seq], |r| r.get::<_, String>(0))?;
    let mut out = Vec::new();
    for row in rows {
        let json = row?;
        if let Ok(th) = serde_json::from_str::<TrackedThread>(&json) {
            out.push(th);
        }
    }
    Ok(out)
}

fn load_fleet_context_tx(tx: &Transaction<'_>) -> Result<FleetContextState, CopilotError> {
    load_fleet_context_conn(tx)
}

fn load_fleet_context_conn(conn: &Connection) -> Result<FleetContextState, CopilotError> {
    let mut stmt = conn.prepare_cached("SELECT value FROM hub_meta WHERE key = 'fleet_context'")?;
    let mut rows = stmt.query([])?;
    if let Some(row) = rows.next()? {
        let raw: String = row.get(0)?;
        serde_json::from_str(&raw)
            .map_err(|err| CopilotError::Hub(format!("parse hub fleet_context: {err}")))
    } else {
        Ok(FleetContextState::default())
    }
}

fn save_fleet_context_tx(
    tx: &Transaction<'_>,
    ctx: &FleetContextState,
) -> Result<(), CopilotError> {
    let raw = serde_json::to_string(ctx)
        .map_err(|err| CopilotError::Hub(format!("serialize hub fleet_context: {err}")))?;
    tx.execute(
        "INSERT INTO hub_meta (key, value) VALUES ('fleet_context', ?1)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![raw],
    )?;
    Ok(())
}

fn classify_presence_write(
    conn: &Connection,
    pres: &HostPresence,
    now: DateTime<Utc>,
) -> Result<PresenceWriteDecision, CopilotError> {
    let mut stmt = conn.prepare_cached(
        "SELECT hostname, platform, online, screen_locked, hud_open,
                last_activity_at, updated_at, meta_json
         FROM hub_presence
         WHERE host_alias = ?1",
    )?;
    let mut rows = stmt.query(params![&pres.host_alias])?;
    let Some(row) = rows.next()? else {
        return Ok(PresenceWriteDecision::MaterialChange);
    };
    let existing_hostname: Option<String> = row.get(0)?;
    let existing_platform: Option<String> = row.get(1)?;
    let existing_online = row.get::<_, i64>(2)? != 0;
    let existing_locked = row.get::<_, i64>(3)? != 0;
    let existing_hud_open = row.get::<_, i64>(4)? != 0;
    let existing_last_act_raw: String = row.get(5)?;
    let existing_updated_raw: String = row.get(6)?;
    let existing_meta_json: Option<String> = row.get(7)?;

    let existing_last_activity =
        parse_rfc3339(&existing_last_act_raw, "hub_presence.last_activity_at")?;
    let existing_updated_at = parse_rfc3339(&existing_updated_raw, "hub_presence.updated_at")?;

    let incoming_meta_json = pres
        .meta
        .as_ref()
        .and_then(|m| serde_json::to_string(m).ok());
    let effective_hostname = pres.hostname.as_deref().or(existing_hostname.as_deref());
    let effective_platform = pres.platform.as_deref().or(existing_platform.as_deref());
    let effective_meta_json = incoming_meta_json
        .as_deref()
        .or(existing_meta_json.as_deref());

    let state_identical = existing_online == pres.online
        && existing_locked == pres.screen_locked
        && existing_hud_open == pres.hud_open
        && existing_last_activity == pres.last_activity_at
        && existing_hostname.as_deref() == effective_hostname
        && existing_platform.as_deref() == effective_platform
        && existing_meta_json.as_deref() == effective_meta_json;

    if !state_identical {
        return Ok(PresenceWriteDecision::MaterialChange);
    }

    let age = now.signed_duration_since(existing_updated_at);
    if age >= chrono::Duration::zero()
        && age < chrono::Duration::seconds(PRESENCE_WRITE_COALESCE_SECS)
    {
        Ok(PresenceWriteDecision::Skip)
    } else {
        Ok(PresenceWriteDecision::RefreshTimestampOnly)
    }
}

fn upsert_presence_tx(tx: &Transaction<'_>, pres: &HostPresence) -> Result<(), CopilotError> {
    let meta_json = pres
        .meta
        .as_ref()
        .and_then(|m| serde_json::to_string(m).ok());
    tx.execute(
        "INSERT INTO hub_presence (
             host_alias, hostname, platform, online, screen_locked, hud_open,
             last_activity_at, updated_at, meta_json
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
         ON CONFLICT(host_alias) DO UPDATE SET
             hostname = COALESCE(excluded.hostname, hub_presence.hostname),
             platform = COALESCE(excluded.platform, hub_presence.platform),
             online = excluded.online,
             screen_locked = excluded.screen_locked,
             hud_open = excluded.hud_open,
             last_activity_at = excluded.last_activity_at,
             updated_at = excluded.updated_at,
             meta_json = COALESCE(excluded.meta_json, hub_presence.meta_json)",
        params![
            pres.host_alias,
            pres.hostname,
            pres.platform,
            i64::from(pres.online),
            i64::from(pres.screen_locked),
            i64::from(pres.hud_open),
            format_utc(pres.last_activity_at),
            format_utc(pres.updated_at),
            meta_json
        ],
    )?;
    Ok(())
}

fn load_all_presence(conn: &Connection) -> Result<Vec<HostPresence>, CopilotError> {
    let mut stmt = conn.prepare_cached(
        "SELECT host_alias, hostname, platform, online, screen_locked, hud_open,
                last_activity_at, updated_at, meta_json
         FROM hub_presence
         ORDER BY last_activity_at DESC, host_alias ASC",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, Option<String>>(2)?,
            r.get::<_, i64>(3)?,
            r.get::<_, i64>(4)?,
            r.get::<_, i64>(5)?,
            r.get::<_, String>(6)?,
            r.get::<_, String>(7)?,
            r.get::<_, Option<String>>(8)?,
        ))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (
            host_alias,
            hostname,
            platform,
            online_i,
            locked_i,
            hud_i,
            last_act_raw,
            upd_raw,
            meta_json,
        ) = row?;
        let meta = meta_json.and_then(|s| serde_json::from_str(&s).ok());
        out.push(HostPresence {
            host_alias,
            hostname,
            platform,
            online: online_i != 0,
            screen_locked: locked_i != 0,
            hud_open: hud_i != 0,
            last_activity_at: parse_rfc3339(&last_act_raw, "hub_presence.last_activity_at")?,
            updated_at: parse_rfc3339(&upd_raw, "hub_presence.updated_at")?,
            meta,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use chrono::{Duration as ChronoDuration, TimeZone};

    use super::*;
    use crate::MockClock;

    fn t0() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 24, 1, 0, 0)
            .single()
            .expect("valid timestamp")
    }

    #[test]
    fn hub_store_merges_concurrent_profile_edits_and_preserves_playbook_conflicts() {
        let clock = Arc::new(MockClock::new(t0()));
        let store = HubStore::open_in_memory(clock).expect("open hub");

        let r1 = store
            .push_doc(HubDocPushRequest {
                doc_key: DOC_KEY_PROFILE.into(),
                expected_rev: 0,
                base_content: None,
                content: "# Profile\n\n## Standing Rules\n- Rule A\n".into(),
                origin_host: "mac-a".into(),
                deleted: false,
            })
            .expect("initial profile push");
        assert_eq!(r1.doc.rev, 1);
        assert!(!r1.merged);

        let r2 = store
            .push_doc(HubDocPushRequest {
                doc_key: DOC_KEY_PROFILE.into(),
                expected_rev: 1,
                base_content: Some(r1.doc.content.clone()),
                content: "# Profile\n\n## Standing Rules\n- Rule A\n- Rule B\n".into(),
                origin_host: "mac-a".into(),
                deleted: false,
            })
            .expect("mac-a update");
        assert_eq!(r2.doc.rev, 2);

        // mac-b pushes based on stale rev 1 -> clean bullet union merge!
        let r3 = store
            .push_doc(HubDocPushRequest {
                doc_key: DOC_KEY_PROFILE.into(),
                expected_rev: 1,
                base_content: Some(r1.doc.content),
                content: "# Profile\n\n## Standing Rules\n- Rule A\n- Rule C\n".into(),
                origin_host: "mac-b".into(),
                deleted: false,
            })
            .expect("mac-b concurrent push");
        assert_eq!(r3.doc.rev, 3);
        assert!(r3.merged);
        assert!(r3.conflict_copy.is_none());
        assert!(r3.doc.content.contains("- Rule B"));
        assert!(r3.doc.content.contains("- Rule C"));

        // Playbook stale push produces LWW winner + conflict_copy.
        let p1 = store
            .push_doc(HubDocPushRequest {
                doc_key: "playbooks/deploy.md".into(),
                expected_rev: 0,
                base_content: None,
                content: "Step 1: build".into(),
                origin_host: "mac-a".into(),
                deleted: false,
            })
            .expect("playbook v1");
        let _p2 = store
            .push_doc(HubDocPushRequest {
                doc_key: "playbooks/deploy.md".into(),
                expected_rev: 1,
                base_content: Some(p1.doc.content.clone()),
                content: "Step 1: cargo build --release".into(),
                origin_host: "mac-a".into(),
                deleted: false,
            })
            .expect("playbook v2");
        let p3 = store
            .push_doc(HubDocPushRequest {
                doc_key: "playbooks/deploy.md".into(),
                expected_rev: 1,
                base_content: Some(p1.doc.content),
                content: "Step 1: deploy over ssh".into(),
                origin_host: "mac-b".into(),
                deleted: false,
            })
            .expect("playbook conflict");
        assert!(p3.merged);
        assert_eq!(p3.doc.content, "Step 1: deploy over ssh");
        assert_eq!(
            p3.conflict_copy.as_deref(),
            Some("Step 1: cargo build --release")
        );
    }

    #[test]
    fn hub_store_single_owner_reminder_and_follow_me_target_selection() {
        let clock = Arc::new(MockClock::new(t0()));
        let store = HubStore::open_in_memory(clock.clone()).expect("open hub");

        let rem = ReminderRecord {
            id: 0,
            uid: Some("rem-uid-1".into()),
            created_at: t0(),
            fire_at: t0() + ChronoDuration::seconds(60),
            title: "Check PR".into(),
            message: "Verify green CI".into(),
            wake_prompt: Some("Check CI now".into()),
            status: ReminderStatus::Pending,
            fired_at: None,
            origin_host: Some("mac-a".into()),
            target_host: Some("active".into()),
            hub_seq: None,
        };
        let ack = store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                reminders: vec![rem],
                ..HubPushBatch::default()
            })
            .expect("push reminder");
        assert_eq!(ack.acked_reminders.len(), 1);

        // mac-a is locked; mac-b is unlocked and recently active -> follow-me picks mac-b.
        store
            .upsert_presence(HostPresence {
                host_alias: "mac-a".into(),
                hostname: Some("mac-a.local".into()),
                platform: Some("macos".into()),
                online: true,
                screen_locked: true,
                hud_open: false,
                last_activity_at: t0() + ChronoDuration::seconds(50),
                updated_at: t0(),
                meta: None,
            })
            .unwrap();
        store
            .upsert_presence(HostPresence {
                host_alias: "mac-b".into(),
                hostname: Some("mac-b.local".into()),
                platform: Some("macos".into()),
                online: true,
                screen_locked: false,
                hud_open: true,
                last_activity_at: t0() + ChronoDuration::seconds(40),
                updated_at: t0(),
                meta: None,
            })
            .unwrap();

        let target = store
            .resolve_delivery_target("active", &["mac-a".into(), "mac-b".into()])
            .unwrap();
        assert_eq!(target.as_deref(), Some("mac-b"));

        // Claim due reminders once; second claim returns empty.
        clock.advance(ChronoDuration::seconds(65));
        let due = store.claim_due_reminders(clock.now()).unwrap();
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].0.status, ReminderStatus::Fired);

        let due_again = store.claim_due_reminders(clock.now()).unwrap();
        assert!(due_again.is_empty());

        // When no unlocked host is connected, enqueue and drain on next unlock.
        let ev = HubStreamEvent::ReminderFired {
            reminder: due[0].0.clone(),
            fired_at: clock.now(),
            resolved_target: "active".into(),
            hub_seq: due[0].1,
        };
        store.enqueue_delivery("active", &ev).unwrap();
        let locked_drain = store.drain_deliveries_for_host("mac-a", false).unwrap();
        assert!(locked_drain.is_empty());
        let unlocked_drain = store.drain_deliveries_for_host("mac-b", true).unwrap();
        assert_eq!(unlocked_drain.len(), 1);
        assert!(
            store
                .drain_deliveries_for_host("mac-b", true)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn hub_store_scopes_known_projects_per_host_and_dedups_episodes() {
        let clock = Arc::new(MockClock::new(t0()));
        let store = HubStore::open_in_memory(clock).expect("open hub");

        let ep = EpisodicRecord {
            id: 0,
            uid: Some("ep-1".into()),
            timestamp: t0(),
            app: Some("Terminal".into()),
            host: "mac-a".into(),
            summary: "Ran cargo test".into(),
            thread_id: Some("t3-1".into()),
            pr_url: None,
            board_id: None,
            hub_seq: None,
        };
        let mut ctx_a = FleetContextState::default();
        ctx_a.known_projects_by_host.insert(
            "mac-a".into(),
            BTreeMap::from([("agent-desktop".into(), "proj-a1".into())]),
        );
        let ack1 = store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                episodes: vec![ep.clone()],
                fleet_context: Some(ctx_a),
                ..HubPushBatch::default()
            })
            .unwrap();
        let ack2 = store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                episodes: vec![ep],
                ..HubPushBatch::default()
            })
            .unwrap();
        assert_eq!(ack1.acked_episodes, ack2.acked_episodes);

        let mut ctx_b = FleetContextState::default();
        ctx_b.known_projects_by_host.insert(
            "mac-b".into(),
            BTreeMap::from([("agent-desktop".into(), "proj-b9".into())]),
        );
        store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-b".into(),
                fleet_context: Some(ctx_b),
                ..HubPushBatch::default()
            })
            .unwrap();

        let snap = store.snapshot().unwrap();
        assert_eq!(snap.episodes.len(), 1);
        assert_eq!(
            snap.fleet_context.known_projects_by_host["mac-a"]["agent-desktop"],
            "proj-a1"
        );
        assert_eq!(
            snap.fleet_context.known_projects_by_host["mac-b"]["agent-desktop"],
            "proj-b9"
        );

        // Verify sai:9488 `/v1/copilot` wire compatibility: serializes under stable
        // `known_t3_projects_by_host` key while accepting both legacy and generalized aliases.
        let wire_json =
            serde_json::to_string(&snap.fleet_context).expect("serialize fleet_context");
        assert!(
            wire_json.contains("\"known_t3_projects_by_host\""),
            "wire JSON must preserve sai:9488 key: {wire_json}"
        );
        let from_legacy: FleetContextState =
            serde_json::from_str(&wire_json).expect("deserialize legacy key");
        assert_eq!(
            from_legacy.known_projects_by_host,
            snap.fleet_context.known_projects_by_host
        );
        let from_general: FleetContextState = serde_json::from_str(
            r#"{"known_projects_by_host":{"mac-c":{"agent-desktop":"proj-c-1"}}}"#,
        )
        .expect("deserialize generalized alias");
        assert_eq!(
            from_general.known_projects_by_host["mac-c"]["agent-desktop"],
            "proj-c-1"
        );

        // DeskState preserves `known_t3_projects` / `known_t3_projects_by_host` on disk while
        // also deserializing generalized `known_projects` / `known_projects_by_host`.
        let desk_from_general: crate::DeskState = serde_json::from_str(
            r#"{"known_projects":{"agent-desktop":"p-1"},"known_projects_by_host":{"mac-a":{"agent-desktop":"p-1"}}}"#,
        )
        .expect("deserialize DeskState generalized aliases");
        assert_eq!(desk_from_general.known_projects["agent-desktop"], "p-1");
        assert_eq!(
            desk_from_general.known_projects_by_host["mac-a"]["agent-desktop"],
            "p-1"
        );
        let desk_wire = serde_json::to_string(&desk_from_general).expect("serialize DeskState");
        assert!(desk_wire.contains("\"known_t3_projects\""));
        assert!(desk_wire.contains("\"known_t3_projects_by_host\""));
    }

    #[test]
    fn hub_store_validates_reminder_target_host_at_boundary() {
        let clock = Arc::new(MockClock::new(t0()));
        let store = HubStore::open_in_memory(clock).unwrap();

        let bad_rem = ReminderRecord {
            id: 1,
            uid: Some("bad-target-uid".into()),
            created_at: t0(),
            fire_at: t0() + ChronoDuration::seconds(60),
            title: "Bad".into(),
            message: "Invalid target".into(),
            wake_prompt: None,
            status: ReminderStatus::Pending,
            fired_at: None,
            origin_host: Some("mac-a".into()),
            target_host: Some("../escape".into()),
            hub_seq: None,
        };
        let err = store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                reminders: vec![bad_rem],
                ..HubPushBatch::default()
            })
            .expect_err("invalid reminder target_host must be rejected by HubStore");
        assert!(matches!(err, CopilotError::InvalidInput(_)));

        let good_rem = ReminderRecord {
            id: 2,
            uid: Some("good-target-uid".into()),
            created_at: t0(),
            fire_at: t0() + ChronoDuration::seconds(60),
            title: "Good".into(),
            message: "Normalized active".into(),
            wake_prompt: None,
            status: ReminderStatus::Pending,
            fired_at: None,
            origin_host: Some("mac-a".into()),
            target_host: Some("  ACTIVE ".into()),
            hub_seq: None,
        };
        store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                reminders: vec![good_rem],
                ..HubPushBatch::default()
            })
            .expect("valid target_host accepted");
        let snap = store.snapshot().unwrap();
        assert_eq!(snap.reminders.len(), 1);
        assert_eq!(snap.reminders[0].target_host.as_deref(), Some("active"));

        let local_rem = ReminderRecord {
            id: 3,
            uid: Some("local-target-uid".into()),
            created_at: t0(),
            fire_at: t0() + ChronoDuration::seconds(60),
            title: "Local".into(),
            message: "Should resolve to origin host".into(),
            wake_prompt: None,
            status: ReminderStatus::Pending,
            fired_at: None,
            origin_host: Some("mac-a".into()),
            target_host: Some("local".into()),
            hub_seq: None,
        };
        store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                reminders: vec![local_rem],
                ..HubPushBatch::default()
            })
            .expect("local target_host resolves to origin_host");
        let snap2 = store.snapshot().unwrap();
        let resolved = snap2
            .reminders
            .iter()
            .find(|r| r.uid.as_deref() == Some("local-target-uid"))
            .unwrap();
        assert_eq!(resolved.target_host.as_deref(), Some("mac-a"));
    }

    #[test]
    fn hub_store_coalesces_unchanged_presence_writes_and_checkpoints_wal() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db_path = dir.path().join("hub.db");
        let wal_path = PathBuf::from(format!("{}-wal", db_path.display()));
        let clock = Arc::new(MockClock::new(t0()));
        let store = HubStore::open(&db_path, clock.clone()).expect("open file-backed WAL hub");

        let base_pres = HostPresence {
            host_alias: "mac-a".into(),
            hostname: Some("mac-a.local".into()),
            platform: Some("macos".into()),
            online: true,
            screen_locked: true,
            hud_open: false,
            last_activity_at: t0(),
            updated_at: t0(),
            meta: None,
        };

        // 1. First presence write inserts the row and signals a material presence change.
        let ack1 = store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                presence: Some(base_pres.clone()),
                ..HubPushBatch::default()
            })
            .expect("initial presence push");
        assert!(!ack1.mutated);
        assert!(ack1.presence_changed);
        assert_eq!(store.list_presence().unwrap()[0].updated_at, t0());

        // Passive WAL checkpoint succeeds cleanly on a WAL-mode database.
        store
            .checkpoint_wal_passive()
            .expect("passive checkpoint after initial write");
        let wal_len_before = fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0);

        // 2. Repeated identical presence pushes within PRESENCE_WRITE_COALESCE_SECS skip
        //    SQLite writes completely (updated_at unchanged, WAL file does not grow).
        clock.advance(ChronoDuration::seconds(60));
        for _ in 0..5 {
            let ack = store
                .apply_push_batch(HubPushBatch {
                    origin_host: "mac-a".into(),
                    presence: Some(base_pres.clone()),
                    ..HubPushBatch::default()
                })
                .expect("coalesced presence push");
            assert!(!ack.mutated);
            assert!(!ack.presence_changed);
        }
        store
            .upsert_presence(base_pres.clone())
            .expect("coalesced direct upsert_presence");
        assert_eq!(
            store.list_presence().unwrap()[0].updated_at,
            t0(),
            "unchanged presence within coalesce window must not rewrite hub_presence.updated_at"
        );
        let wal_len_after = fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0);
        assert_eq!(
            wal_len_after, wal_len_before,
            "coalesced idle presence pushes must not grow hub.db-wal"
        );

        // 3. Past PRESENCE_WRITE_COALESCE_SECS, identical presence refreshes updated_at
        //    without flagging a material presence_changed broadcast.
        clock.advance(ChronoDuration::seconds(PRESENCE_WRITE_COALESCE_SECS));
        let keepalive_ts = clock.now();
        let ack_keepalive = store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                presence: Some(base_pres.clone()),
                ..HubPushBatch::default()
            })
            .expect("keepalive presence refresh");
        assert!(!ack_keepalive.mutated);
        assert!(!ack_keepalive.presence_changed);
        assert_eq!(store.list_presence().unwrap()[0].updated_at, keepalive_ts);

        // 4. Material state change (screen_locked: true -> false) writes immediately even
        //    1 second after the previous write.
        clock.advance(ChronoDuration::seconds(1));
        let unlock_ts = clock.now();
        let mut unlocked_pres = base_pres;
        unlocked_pres.screen_locked = false;
        let ack_unlock = store
            .apply_push_batch(HubPushBatch {
                origin_host: "mac-a".into(),
                presence: Some(unlocked_pres),
                ..HubPushBatch::default()
            })
            .expect("unlock presence push");
        assert!(!ack_unlock.mutated);
        assert!(ack_unlock.presence_changed);
        let stored = &store.list_presence().unwrap()[0];
        assert!(!stored.screen_locked);
        assert_eq!(stored.updated_at, unlock_ts);

        // 5. Passive WAL checkpoint succeeds cleanly after writes and preserves data.
        store
            .checkpoint_wal_passive()
            .expect("passive checkpoint after updates");
        assert_eq!(store.list_presence().unwrap().len(), 1);
    }
}
