//! Zero-LLM-token background watcher for actively tracked async coding threads
//! (via [`ThreadRunner`]: `board host` across any Layer-3 cockpit, or legacy `t3`).
//!
//! Design guarantees:
//! - **Zero LLM tokens:** polls only via [`ThreadRunner::show_thread`] — never invokes
//!   `agy` or any LLM session.
//! - **Zero idle CPU:** when `DeskState.active_threads` contains no actively
//!   pollable threads, the background loop parks on a [`tokio::sync::Notify`]
//!   with no timer ticks and no polling until notified of a new tracked thread
//!   (or shutdown).
//! - **Transient `waiting` stays pollable:** threads paused in `"waiting"`
//!   (e.g. waiting on background `cargo test`, Playwright, or PR checks) update
//!   `DeskState` silently and continue polling at a reduced cadence until they
//!   reach a terminal state or explicit user-input state (or exceed the stale TTL).
//! - **Remote & permanent-error safety:** owner-scoped mode skips foreign host
//!   threads to avoid duplicate fleet polling, while standalone runners supporting
//!   remote hosts (`BoardHostThreadRunner --device <alias>`) can opt into remote
//!   polling via `WatcherConfig::poll_remote_hosts`; permanent poll failures mark
//!   the thread `"unreachable"` immediately, and transient failures apply bounded
//!   per-thread exponential backoff.
//! - **Concise attention notifications:** when a tracked thread transitions into
//!   a terminal or explicit user-attention state (`done`, `completed`, `idle`,
//!   `failed`, `error`, `blocked`, `needs_input`, `awaiting_approval`,
//!   `permission_required`, `cancelled`, `interrupted`), updates `DeskState`,
//!   emits a [`WatcherEvent`], and optionally renders a non-blocking Guide Mode
//!   callout overlay.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use desktop_core::Clock;
use desktop_proto::{
    OverlayItem, OverlayParams, OverlayStyle, OverlayTarget, RpcMethod, sanitize_text,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, mpsc, watch};

use crate::memory::MemoryStore;
use crate::t3_runner::run_blocking_aware;
use crate::types::{
    BackgroundEventRecord, CopilotError, DesktopTransport, ThreadRunner, ThreadSummary,
    TrackedThread, WAITING_THREAD_STALE_TTL_SECS, is_local_t3_environment_id,
};

/// Default polling interval while at least one tracked T3 thread is actively running.
pub const DEFAULT_WATCHER_POLL_INTERVAL_SECS: u64 = 5;

/// Default reduced polling interval for threads in transient `"waiting"` status.
pub const DEFAULT_WATCHER_WAITING_POLL_INTERVAL_SECS: u64 = 30;

/// Default stale TTL for unchanged `"waiting"` threads before polling stops (24 hours).
pub const DEFAULT_WATCHER_WAITING_STALE_TTL_SECS: u64 = WAITING_THREAD_STALE_TTL_SECS;

/// Default maximum exponential backoff delay (seconds) for transient per-thread poll failures.
pub const DEFAULT_WATCHER_MAX_ERROR_BACKOFF_SECS: u64 = 300;

/// Default maximum consecutive transient poll errors before marking a thread `"unreachable"`.
pub const DEFAULT_WATCHER_MAX_CONSECUTIVE_ERRORS: u32 = 8;

/// Default auto-expire TTL for optional Guide Mode callout overlays (6 seconds).
pub const DEFAULT_WATCHER_OVERLAY_TTL_MS: u64 = 6_000;

/// Configuration for [`ThreadWatcher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatcherConfig {
    /// Interval between `t3 thread show` checks while actively running threads exist.
    pub poll_interval: Duration,
    /// Reduced interval between `t3 thread show` checks for threads in transient `"waiting"` status.
    pub waiting_poll_interval: Duration,
    /// Maximum time a thread may remain unchanged in `"waiting"` status before polling stops
    /// (`Duration::ZERO` disables stale-waiting expiration).
    pub waiting_stale_ttl: Duration,
    /// Maximum per-thread exponential backoff delay on transient `show_thread` errors.
    pub max_error_backoff: Duration,
    /// Consecutive transient `show_thread` errors after which a thread is marked `"unreachable"`
    /// (`0` disables eviction and keeps backing off at `max_error_backoff`).
    pub max_consecutive_errors: u32,
    /// When `true` and a [`DesktopTransport`] is attached, also display a
    /// non-blocking Guide Mode callout overlay upon thread completion/attention.
    pub show_guide_callout: bool,
    /// Optional target host for Guide Mode callout overlays (`None` -> `"local"`).
    pub overlay_host: Option<String>,
    /// Auto-expire TTL (in milliseconds) for Guide Mode callout overlays.
    pub overlay_ttl_ms: u64,
    /// Canonical fleet host alias for this machine (owner-scoped watching: skip foreign host threads).
    pub local_host_alias: Option<String>,
    /// Optional local T3 Code `environment_id` UUID for this machine.
    pub local_environment_id: Option<String>,
    /// When `true` and the attached [`ThreadRunner::supports_remote_hosts`] returns `true`
    /// (e.g. [`crate::BoardHostThreadRunner`] using `board host read --device <alias>`),
    /// also poll tracked threads targeting named remote hosts. Keep `false` on Fleet Hub
    /// spokes so each spoke polls only its own host without duplicating polls.
    pub poll_remote_hosts: bool,
}

impl Default for WatcherConfig {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_secs(DEFAULT_WATCHER_POLL_INTERVAL_SECS),
            waiting_poll_interval: Duration::from_secs(DEFAULT_WATCHER_WAITING_POLL_INTERVAL_SECS),
            waiting_stale_ttl: Duration::from_secs(DEFAULT_WATCHER_WAITING_STALE_TTL_SECS),
            max_error_backoff: Duration::from_secs(DEFAULT_WATCHER_MAX_ERROR_BACKOFF_SECS),
            max_consecutive_errors: DEFAULT_WATCHER_MAX_CONSECUTIVE_ERRORS,
            show_guide_callout: false,
            overlay_host: None,
            overlay_ttl_ms: DEFAULT_WATCHER_OVERLAY_TTL_MS,
            local_host_alias: None,
            local_environment_id: None,
            poll_remote_hosts: false,
        }
    }
}

/// Concise event emitted when a tracked T3 thread reaches a terminal or
/// explicit user-attention status (`done`, `completed`, `idle`, `failed`,
/// `error`, `blocked`, `needs_input`, `awaiting_approval`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatcherEvent {
    pub thread_id: String,
    pub host: String,
    pub project: String,
    pub topic: String,
    pub previous_status: String,
    pub status: String,
    /// Short notification title suitable for HUD toasts.
    pub title: String,
    /// Concise notification body summarizing the thread status and last message.
    pub notification: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_message: Option<String>,
    pub observed_at: DateTime<Utc>,
    /// True if this tracked thread explicitly requested notification on settle/attention.
    #[serde(default)]
    pub notify_on_settle: bool,
    /// Optional follow-up prompt configured on the tracked thread to wake Copilot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wake_prompt: Option<String>,
}

impl WatcherEvent {
    /// Convert this watcher transition into a structured [`BackgroundEventRecord`]
    /// suitable for persistence in `history.db` (`events` table).
    #[must_use]
    pub fn to_background_event(&self) -> BackgroundEventRecord {
        BackgroundEventRecord {
            id: 0,
            uid: None,
            timestamp: self.observed_at,
            kind: "t3_thread_status".to_string(),
            source: "thread_watcher".to_string(),
            thread_id: Some(self.thread_id.clone()),
            host: (!self.host.trim().is_empty()).then(|| self.host.clone()),
            project: (!self.project.trim().is_empty()).then(|| self.project.clone()),
            topic: (!self.topic.trim().is_empty()).then(|| self.topic.clone()),
            previous_status: (!self.previous_status.trim().is_empty())
                .then(|| self.previous_status.clone()),
            status: Some(self.status.clone()),
            title: self.title.clone(),
            summary: self.notification.clone(),
            payload_json: serde_json::to_string(self).ok(),
            hub_seq: None,
        }
    }
}

/// Returns `true` if a T3 thread status explicitly requests user input or approval
/// (distinct from transient `"waiting"` on background tasks or PR checks).
#[must_use]
pub fn is_needs_input_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "blocked"
            | "waiting_for_user"
            | "needs_input"
            | "awaiting_approval"
            | "permission_required"
            | "attention"
    )
}

/// Returns `true` if a T3 thread status represents transient waiting on background
/// work (e.g. `cargo test`, Playwright, subagents, or PR checks) that should
/// remain pollable at a reduced cadence instead of triggering premature settle events.
#[must_use]
pub fn is_waiting_thread_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "waiting" | "waiting_for_children"
    )
}

/// Returns `true` if a T3 thread status represents a terminal state or explicit
/// user-input/approval state that should trigger a settle notification and stop
/// active polling. Transient `"waiting"` returns `false`.
#[must_use]
pub fn is_attention_status(status: &str) -> bool {
    crate::memory::is_terminal_thread_status(status) || is_needs_input_status(status)
}

/// Returns `true` if a tracked thread belongs to a remote linked T3 environment
/// (`environment_id` is present and non-local), which cannot be queried via local
/// `t3 thread show`.
#[must_use]
pub fn is_remote_environment_thread(thread: &TrackedThread) -> bool {
    thread
        .environment_id
        .as_deref()
        .is_some_and(|env| !is_local_t3_environment_id(env))
}

/// Returns `true` if a tracked thread belongs to this host's local T3 instance
/// and should be polled by this machine's [`ThreadWatcher`].
///
/// Prevents duplicate polling across fleet spokes and stops local `t3 thread show`
/// from infinitely failing on remote `environment_id` threads.
#[must_use]
pub fn is_owned_by_local_watcher(thread: &TrackedThread, cfg: &WatcherConfig) -> bool {
    let local_alias = cfg
        .local_host_alias
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let local_env = cfg
        .local_environment_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(thread_env) = thread
        .environment_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !is_local_t3_environment_id(thread_env)
    {
        if let Some(my_env) = local_env {
            return thread_env == my_env;
        }
        if let Some(my_alias) = local_alias {
            return thread.host.trim().eq_ignore_ascii_case(my_alias);
        }
        return false;
    }

    let host = thread.host.trim();
    if host.is_empty() || host.eq_ignore_ascii_case("local") {
        return true;
    }
    match local_alias {
        Some(my_alias) => host.eq_ignore_ascii_case(my_alias),
        None => false,
    }
}

/// Returns `true` if a tracked thread is still active (running or waiting) and
/// pollable via the local `t3` CLI in standalone mode.
#[must_use]
pub fn is_active_pollable_thread(thread: &TrackedThread) -> bool {
    !thread.archived
        && !crate::memory::is_subagent_thread_id(&thread.thread_id)
        && !is_remote_environment_thread(thread)
        && !is_attention_status(&thread.status)
}

/// Count how many tracked threads are still actively in progress (not archived,
/// not ephemeral subagents, and not in a terminal or explicit needs-input state).
/// Includes actively running, transiently waiting, and active remote threads.
#[must_use]
pub fn count_active_tracked_threads(threads: &[TrackedThread]) -> usize {
    threads
        .iter()
        .filter(|t| {
            !t.archived
                && !crate::memory::is_subagent_thread_id(&t.thread_id)
                && !is_attention_status(&t.status)
        })
        .count()
}

/// Returns `true` if a [`ThreadRunner::show_thread`] failure represents a deterministic
/// permanent error (such as a deleted/missing session or environment mismatch)
/// where retrying will never succeed.
#[must_use]
pub fn is_permanent_poll_error(err: &CopilotError) -> bool {
    let msg = match err {
        CopilotError::T3(msg) | CopilotError::Cli(msg) | CopilotError::InvalidInput(msg) => {
            msg.as_str()
        }
        _ => return false,
    };
    let lower = msg.to_ascii_lowercase();
    [
        "is no longer available",
        "thread_not_found",
        "thread not found",
        "session_not_found",
        "session not found",
        "no such thread",
        "no such session",
        "unknown thread",
        "unknown session",
        "thread ids belong to one environment",
        "belongs to a different environment",
        "only targets the local t3 server",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Backwards-compatible alias for [`is_permanent_poll_error`].
#[must_use]
pub fn is_permanent_t3_poll_error(err: &CopilotError) -> bool {
    is_permanent_poll_error(err)
}

/// Returns `true` when a remote poll error indicates that `board host --device`
/// transport is unavailable on the local machine (e.g., older `board` binary).
///
/// Remote threads hitting this error remain unpolled on backoff without being
/// falsely marked `"unreachable"`.
fn is_remote_host_transport_unavailable_error(err: &CopilotError) -> bool {
    let CopilotError::Cli(msg) = err else {
        return false;
    };
    let lower = msg.to_ascii_lowercase();
    lower.contains("board host is unavailable") && lower.contains("board host --device")
}

/// Format a concise HUD toast title and notification body for a watcher event.
#[must_use]
pub fn format_watcher_notification(
    thread: &TrackedThread,
    summary: &ThreadSummary,
) -> (String, String) {
    let status_clean = sanitize_text(summary.status.trim(), 24);
    let topic_raw = if !thread.topic.trim().is_empty() {
        thread.topic.trim()
    } else if !summary.title.trim().is_empty() {
        summary.title.trim()
    } else {
        thread.project.trim()
    };
    let topic_clean = sanitize_text(topic_raw, 48);
    let host_label = match summary.host_kind.as_deref().map(str::trim) {
        Some(k) if !k.is_empty() && !k.eq_ignore_ascii_case("t3") => {
            let clean = sanitize_text(k, 16);
            let mut chars = clean.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => "Session".to_string(),
            }
        }
        _ => "T3".to_string(),
    };
    let title = if topic_clean.is_empty() {
        format!("{host_label} thread {status_clean}")
    } else {
        format!("{host_label} {status_clean}: {topic_clean}")
    };

    let mut body = format!(
        "[{}] {} ({}) -> {}",
        sanitize_text(&thread.thread_id, 48),
        sanitize_text(&thread.project, 32),
        sanitize_text(&thread.host, 24),
        status_clean
    );
    if let Some(last) = summary
        .last_message
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let excerpt = sanitize_text(last, 120);
        if !excerpt.is_empty() {
            body.push_str(" — ");
            body.push_str(&excerpt);
        }
    }
    (title, body)
}

fn overlay_color_for_status(status: &str) -> &'static str {
    match status.trim().to_ascii_lowercase().as_str() {
        "failed" | "error" | "errored" | "unreachable" => "red",
        "blocked"
        | "waiting_for_user"
        | "needs_input"
        | "awaiting_approval"
        | "permission_required"
        | "attention" => "amber",
        _ => "green",
    }
}

#[derive(Debug, Clone, Default)]
struct ThreadPollState {
    waiting_since: Option<DateTime<Utc>>,
    consecutive_errors: u32,
    next_poll_at: Option<DateTime<Utc>>,
    last_seen_updated_at: Option<DateTime<Utc>>,
}

fn duration_to_chrono(dur: Duration) -> chrono::Duration {
    chrono::Duration::from_std(dur).unwrap_or_else(|_| chrono::Duration::seconds(300))
}

/// Cloneable wakeup handle used by copilot runtimes or CLI callers to
/// wake a parked [`ThreadWatcher`] immediately when `DeskState.active_threads`
/// gains a newly tracked or resumed thread.
#[derive(Clone, Default)]
pub struct WatcherNotifier {
    notify: Arc<Notify>,
}

impl fmt::Debug for WatcherNotifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WatcherNotifier").finish_non_exhaustive()
    }
}

impl WatcherNotifier {
    #[must_use]
    pub fn new() -> Self {
        Self {
            notify: Arc::new(Notify::new()),
        }
    }

    /// Wake the watcher (storing a permit if it is currently mid-poll so no
    /// wakeup is ever lost).
    pub fn notify_threads_changed(&self) {
        self.notify.notify_one();
    }

    pub(crate) async fn notified(&self) {
        self.notify.notified().await;
    }
}

/// Zero-token background watcher for tracked async coding threads.
pub struct ThreadWatcher {
    memory: Arc<MemoryStore>,
    runner: Arc<dyn ThreadRunner>,
    clock: Arc<dyn Clock>,
    config: WatcherConfig,
    notifier: WatcherNotifier,
    desktop: Option<Arc<dyn DesktopTransport>>,
    poll_state: Mutex<HashMap<String, ThreadPollState>>,
}

impl fmt::Debug for ThreadWatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadWatcher")
            .field("config", &self.config)
            .field("has_desktop_transport", &self.desktop.is_some())
            .finish_non_exhaustive()
    }
}

impl ThreadWatcher {
    /// Construct a new zero-token thread watcher.
    #[must_use]
    pub fn new(
        memory: Arc<MemoryStore>,
        runner: Arc<dyn ThreadRunner>,
        clock: Arc<dyn Clock>,
        config: WatcherConfig,
    ) -> Self {
        Self {
            memory,
            runner,
            clock,
            config,
            notifier: WatcherNotifier::new(),
            desktop: None,
            poll_state: Mutex::new(HashMap::new()),
        }
    }

    /// Attach a shared [`WatcherNotifier`].
    #[must_use]
    pub fn with_notifier(mut self, notifier: WatcherNotifier) -> Self {
        self.notifier = notifier;
        self
    }

    /// Attach a [`DesktopTransport`] for optional non-blocking Guide Mode
    /// callout overlays when tracked threads finish or block.
    #[must_use]
    pub fn with_desktop_transport(mut self, desktop: Arc<dyn DesktopTransport>) -> Self {
        self.desktop = Some(desktop);
        self
    }

    /// Return a cloneable [`WatcherNotifier`] that wakes this watcher.
    #[must_use]
    pub fn notifier(&self) -> WatcherNotifier {
        self.notifier.clone()
    }

    fn is_stale_waiting_thread(&self, thread: &TrackedThread, now: DateTime<Utc>) -> bool {
        if !is_waiting_thread_status(&thread.status) || self.config.waiting_stale_ttl.is_zero() {
            return false;
        }
        let Ok(ttl) = chrono::Duration::from_std(self.config.waiting_stale_ttl) else {
            return false;
        };
        let waiting_since = self
            .poll_state
            .lock()
            .ok()
            .and_then(|map| map.get(&thread.thread_id).and_then(|st| st.waiting_since))
            .unwrap_or(thread.updated_at);
        now.signed_duration_since(waiting_since) >= ttl
    }

    fn can_poll_remote_host(&self, thread: &TrackedThread) -> bool {
        if !self.config.poll_remote_hosts || !self.runner.supports_remote_hosts() {
            return false;
        }
        let host = thread.host.trim();
        if host.is_empty() || host.eq_ignore_ascii_case("local") {
            return false;
        }
        if let Some(local_alias) = self
            .config
            .local_host_alias
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && host.eq_ignore_ascii_case(local_alias)
        {
            return false;
        }
        true
    }

    /// Read `DeskState` and return actively running or non-stale waiting tracked
    /// threads pollable by this watcher.
    pub fn pollable_threads(&self) -> Result<Vec<TrackedThread>, CopilotError> {
        let state = self.memory.load_desk_state()?;
        let now = self.clock.now();
        Ok(state
            .active_threads
            .into_iter()
            .filter(|t| {
                !t.archived
                    && !crate::memory::is_subagent_thread_id(&t.thread_id)
                    && !is_attention_status(&t.status)
                    && (is_owned_by_local_watcher(t, &self.config) || self.can_poll_remote_host(t))
                    && !self.is_stale_waiting_thread(t, now)
            })
            .collect())
    }

    fn next_sleep_duration(&self, pollable: &[TrackedThread]) -> Duration {
        let base_interval = self.config.poll_interval.max(Duration::from_millis(20));
        if pollable.is_empty() {
            return base_interval;
        }
        let now = self.clock.now();
        let Ok(guard) = self.poll_state.lock() else {
            return base_interval;
        };

        let mut earliest_remaining: Option<Duration> = None;
        for thread in pollable {
            let Some(next_at) = guard.get(&thread.thread_id).and_then(|st| st.next_poll_at) else {
                // At least one thread runs on normal fast cadence.
                return base_interval;
            };
            let remaining = next_at.signed_duration_since(now);
            if remaining <= chrono::Duration::zero() {
                return base_interval;
            }
            if let Ok(std_rem) = remaining.to_std() {
                earliest_remaining = Some(match earliest_remaining {
                    Some(prev) => prev.min(std_rem),
                    None => std_rem,
                });
            }
        }
        earliest_remaining
            .unwrap_or(base_interval)
            .max(base_interval)
    }

    /// Execute a single zero-token poll pass across actively pollable threads.
    ///
    /// Performs zero [`ThreadRunner`] calls when no actively pollable threads are
    /// tracked (or when all waiting/backed-off threads are not yet due). Updates
    /// `DeskState` and emits [`WatcherEvent`]s for any thread that transitioned
    /// into a terminal or explicit needs-input state.
    pub async fn poll_once(&self, stop: &AtomicBool) -> Result<Vec<WatcherEvent>, CopilotError> {
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "watcher poll cancelled before start".into(),
            ));
        }

        let pollable = self.pollable_threads()?;
        if let Ok(mut guard) = self.poll_state.lock() {
            let keep: HashSet<&str> = pollable.iter().map(|t| t.thread_id.as_str()).collect();
            guard.retain(|tid, _| keep.contains(tid.as_str()));
        }
        if pollable.is_empty() {
            return Ok(Vec::new());
        }

        let mut events = Vec::new();
        for thread in pollable {
            if stop.load(Ordering::Relaxed) {
                return Err(CopilotError::Cancelled(
                    "watcher poll cancelled during iteration".into(),
                ));
            }

            let now = self.clock.now();
            if let Ok(mut guard) = self.poll_state.lock()
                && let Some(entry) = guard.get_mut(&thread.thread_id)
            {
                // If DeskState was updated externally (e.g. `t3_thread_send` or `watch_thread`)
                // and the thread is no longer waiting, clear backoff/waiting schedule immediately.
                if entry.last_seen_updated_at != Some(thread.updated_at)
                    && !is_waiting_thread_status(&thread.status)
                {
                    entry.next_poll_at = None;
                    entry.waiting_since = None;
                    entry.consecutive_errors = 0;
                    entry.last_seen_updated_at = Some(thread.updated_at);
                } else if let Some(due_at) = entry.next_poll_at
                    && now < due_at
                {
                    continue;
                }
            }

            let host_opt = if is_owned_by_local_watcher(&thread, &self.config)
                || thread.host.trim().is_empty()
                || thread.host.trim().eq_ignore_ascii_case("local")
            {
                None
            } else {
                Some(thread.host.as_str())
            };
            let summary = match run_blocking_aware(|| {
                self.runner.show_thread(&thread.thread_id, host_opt, stop)
            }) {
                Ok(summary) => summary,
                Err(CopilotError::Cancelled(msg)) => return Err(CopilotError::Cancelled(msg)),
                Err(err) => {
                    let err_now = self.clock.now();
                    if host_opt.is_some() && is_remote_host_transport_unavailable_error(&err) {
                        let delay = self
                            .config
                            .max_error_backoff
                            .max(self.config.poll_interval)
                            .max(Duration::from_millis(20));
                        tracing::debug!(
                            thread_id = %thread.thread_id,
                            host = %thread.host,
                            retry_in_secs = delay.as_secs_f64(),
                            error = %err,
                            "remote thread poll deferred because `board host --device` is unavailable"
                        );
                        if let Ok(mut guard) = self.poll_state.lock() {
                            let entry = guard.entry(thread.thread_id.clone()).or_default();
                            entry.last_seen_updated_at = Some(thread.updated_at);
                            entry.next_poll_at = Some(err_now + duration_to_chrono(delay));
                        }
                        continue;
                    }

                    if is_permanent_poll_error(&err) {
                        tracing::warn!(
                            thread_id = %thread.thread_id,
                            error = %err,
                            "watcher received permanent poll error; marking thread unreachable and stopping polls"
                        );
                        let _ = self
                            .memory
                            .update_thread_status(&thread.thread_id, "unreachable")?;
                        if let Ok(mut guard) = self.poll_state.lock() {
                            guard.remove(&thread.thread_id);
                        }
                        continue;
                    }

                    let (attempts, exceeded, delay) = {
                        let base = if is_waiting_thread_status(&thread.status) {
                            self.config
                                .waiting_poll_interval
                                .max(self.config.poll_interval)
                                .max(Duration::from_millis(20))
                        } else {
                            self.config.poll_interval.max(Duration::from_millis(20))
                        };
                        let cap = self.config.max_error_backoff.max(base);
                        let mut guard = self
                            .poll_state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let entry = guard.entry(thread.thread_id.clone()).or_default();
                        entry.consecutive_errors = entry.consecutive_errors.saturating_add(1);
                        entry.last_seen_updated_at = Some(thread.updated_at);
                        let attempts = entry.consecutive_errors;
                        let exceeded = self.config.max_consecutive_errors > 0
                            && attempts >= self.config.max_consecutive_errors;
                        let shift = attempts.saturating_sub(1).min(16);
                        let factor = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
                        let delay = base.saturating_mul(factor).min(cap);
                        if exceeded {
                            guard.remove(&thread.thread_id);
                        } else {
                            entry.next_poll_at = Some(err_now + duration_to_chrono(delay));
                        }
                        (attempts, exceeded, delay)
                    };

                    if exceeded {
                        tracing::warn!(
                            thread_id = %thread.thread_id,
                            consecutive_errors = attempts,
                            error = %err,
                            "watcher exceeded max consecutive T3 poll errors; marking thread unreachable"
                        );
                        let _ = self
                            .memory
                            .update_thread_status(&thread.thread_id, "unreachable")?;
                    } else {
                        tracing::warn!(
                            thread_id = %thread.thread_id,
                            consecutive_errors = attempts,
                            retry_in_secs = delay.as_secs_f64(),
                            error = %err,
                            "watcher failed to query T3 thread status; backing off"
                        );
                    }
                    continue;
                }
            };

            let obs_now = self.clock.now();
            let new_status = summary.status.trim();
            if new_status.is_empty() {
                if let Ok(mut guard) = self.poll_state.lock() {
                    let entry = guard.entry(thread.thread_id.clone()).or_default();
                    entry.consecutive_errors = 0;
                    entry.last_seen_updated_at = Some(thread.updated_at);
                    if is_waiting_thread_status(&thread.status) {
                        entry.next_poll_at =
                            Some(obs_now + duration_to_chrono(self.config.waiting_poll_interval));
                    } else {
                        entry.next_poll_at = None;
                    }
                }
                continue;
            }

            if is_attention_status(new_status) {
                if is_attention_status(&thread.status) {
                    if let Ok(mut guard) = self.poll_state.lock() {
                        guard.remove(&thread.thread_id);
                    }
                    continue;
                }
                let _ = self
                    .memory
                    .update_thread_status(&thread.thread_id, new_status)?;
                if thread.wake_prompt.is_some()
                    && let Err(err) = self.memory.clear_thread_wake_prompt(&thread.thread_id)
                {
                    tracing::warn!(
                        thread_id = %thread.thread_id,
                        error = %err,
                        "watcher failed clearing consumed wake_prompt on tracked thread"
                    );
                }
                if let Ok(mut guard) = self.poll_state.lock() {
                    guard.remove(&thread.thread_id);
                }
                let (title, notification) = format_watcher_notification(&thread, &summary);
                let event = WatcherEvent {
                    thread_id: thread.thread_id.clone(),
                    host: thread.host.clone(),
                    project: thread.project.clone(),
                    topic: thread.topic.clone(),
                    previous_status: thread.status.clone(),
                    status: new_status.to_string(),
                    title,
                    notification,
                    last_message: summary.last_message.clone(),
                    observed_at: obs_now,
                    notify_on_settle: thread.notify_on_settle,
                    wake_prompt: thread.wake_prompt.clone(),
                };
                if let Err(err) = self.memory.record_event(&event.to_background_event()) {
                    tracing::warn!(
                        thread_id = %thread.thread_id,
                        error = %err,
                        "watcher failed persisting background thread event to history.db"
                    );
                }

                if self.config.show_guide_callout
                    && let Some(desktop) = &self.desktop
                {
                    let overlay_host = self
                        .config
                        .overlay_host
                        .as_deref()
                        .or(Some(thread.host.as_str()));
                    let params = OverlayParams {
                        items: vec![OverlayItem {
                            id: Some(format!("t3-watch-{}", sanitize_text(&thread.thread_id, 48))),
                            target: OverlayTarget::Point { x: 48.0, y: 48.0 },
                            label: Some(sanitize_text(&event.notification, 120)),
                            color: Some(overlay_color_for_status(new_status).to_string()),
                            style: OverlayStyle::Callout,
                            ttl_ms: Some(self.config.overlay_ttl_ms.clamp(1, 300_000)),
                            sticky: false,
                            dismissible: true,
                        }],
                        clear: false,
                    };
                    if let Err(err) = desktop.call(overlay_host, RpcMethod::Overlay(params)).await {
                        tracing::debug!(
                            thread_id = %thread.thread_id,
                            error = %err,
                            "watcher guide callout overlay skipped"
                        );
                    }
                }

                events.push(event);
            } else if is_waiting_thread_status(new_status) {
                // Update DeskState status to `waiting` silently on transitions without
                // firing settle notifications, recording events, or consuming `wake_prompt`.
                // When already `waiting`, preserve `updated_at` so stale TTL ages accurately
                // across watcher restarts.
                let effective_updated_at = if !new_status.eq_ignore_ascii_case(&thread.status) {
                    self.memory
                        .update_thread_status(&thread.thread_id, new_status)?
                        .map(|t| t.updated_at)
                        .unwrap_or(obs_now)
                } else {
                    thread.updated_at
                };
                if let Ok(mut guard) = self.poll_state.lock() {
                    let entry = guard.entry(thread.thread_id.clone()).or_default();
                    entry.consecutive_errors = 0;
                    entry.last_seen_updated_at = Some(effective_updated_at);
                    if entry.waiting_since.is_none() {
                        entry.waiting_since = Some(effective_updated_at);
                    }
                    entry.next_poll_at =
                        Some(obs_now + duration_to_chrono(self.config.waiting_poll_interval));
                }
            } else {
                // Update DeskState status silently for non-terminal transitions
                // (e.g. `preparing -> running`, `waiting -> running`) without
                // emitting WatcherEvents or polluting `history.db::events`.
                let effective_updated_at = if !new_status.eq_ignore_ascii_case(&thread.status) {
                    self.memory
                        .update_thread_status(&thread.thread_id, new_status)?
                        .map(|t| t.updated_at)
                        .unwrap_or(obs_now)
                } else {
                    thread.updated_at
                };
                if let Ok(mut guard) = self.poll_state.lock() {
                    let entry = guard.entry(thread.thread_id.clone()).or_default();
                    entry.consecutive_errors = 0;
                    entry.last_seen_updated_at = Some(effective_updated_at);
                    entry.waiting_since = None;
                    entry.next_poll_at = None;
                }
            }
        }

        Ok(events)
    }

    /// Spawn the background Tokio watcher task.
    ///
    /// Returns a [`ThreadWatcherHandle`] (for waking or shutting down the loop)
    /// and an unbounded receiver delivering [`WatcherEvent`] notifications.
    #[must_use]
    pub fn spawn(
        self,
        stop: Arc<AtomicBool>,
    ) -> (ThreadWatcherHandle, mpsc::UnboundedReceiver<WatcherEvent>) {
        let notifier = self.notifier.clone();
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

        let task = tokio::spawn(async move {
            loop {
                if stop.load(Ordering::Relaxed) || *shutdown_rx.borrow() {
                    break;
                }

                let has_pollable = match self.pollable_threads() {
                    Ok(list) => !list.is_empty(),
                    Err(err) => {
                        tracing::warn!(error = %err, "watcher failed reading desk_state");
                        false
                    }
                };

                if !has_pollable {
                    // Zero-CPU idle park: no timers, no polling, 0 tokens.
                    tokio::select! {
                        () = self.notifier.notified() => {}
                        changed = shutdown_rx.changed() => {
                            if changed.is_err() || *shutdown_rx.borrow() {
                                break;
                            }
                        }
                    }
                    continue;
                }

                match self.poll_once(&stop).await {
                    Ok(events) => {
                        for ev in events {
                            if event_tx.send(ev).is_err() {
                                return;
                            }
                        }
                    }
                    Err(CopilotError::Cancelled(_)) => break,
                    Err(err) => {
                        tracing::warn!(error = %err, "watcher poll_once error");
                    }
                }

                // Immediately re-check whether any active threads remain so we
                // park with zero timer wakeups the moment the last thread finishes.
                let remaining = self.pollable_threads().unwrap_or_default();
                if remaining.is_empty() {
                    continue;
                }

                let sleep_dur = self.next_sleep_duration(&remaining);
                let timer = tokio::time::sleep(sleep_dur);
                tokio::pin!(timer);
                tokio::select! {
                    () = &mut timer => {}
                    () = self.notifier.notified() => {}
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }
        });

        let handle = ThreadWatcherHandle {
            notifier,
            shutdown_tx,
            task: Some(task),
        };
        (handle, event_rx)
    }
}

/// Lifecycle and wakeup handle for a spawned [`ThreadWatcher`] background task.
pub struct ThreadWatcherHandle {
    notifier: WatcherNotifier,
    shutdown_tx: watch::Sender<bool>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl fmt::Debug for ThreadWatcherHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadWatcherHandle")
            .field(
                "running",
                &self.task.as_ref().is_some_and(|t| !t.is_finished()),
            )
            .finish()
    }
}

impl ThreadWatcherHandle {
    /// Wake the watcher immediately after adding or resuming a tracked thread.
    pub fn notify_threads_changed(&self) {
        self.notifier.notify_threads_changed();
    }

    /// Return a cloneable [`WatcherNotifier`] that wakes this watcher.
    #[must_use]
    pub fn notifier(&self) -> WatcherNotifier {
        self.notifier.clone()
    }

    /// Signal the background watcher task to exit without awaiting it.
    pub fn request_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        self.notifier.notify_threads_changed();
    }

    /// Signal shutdown and await clean termination of the background watcher task.
    pub async fn shutdown(mut self) {
        self.request_shutdown();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for ThreadWatcherHandle {
    fn drop(&mut self) {
        self.request_shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    use chrono::{TimeZone, Utc};
    use desktop_proto::{RpcError, RpcResult};
    use tempfile::TempDir;

    use super::*;
    use crate::MockClock;
    use crate::types::{CliCommandOutput, CopilotConfig, DesktopCallFuture};

    fn sample_time() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 23, 2, 15, 0)
            .single()
            .expect("valid sample timestamp")
    }

    enum MockShowResponse {
        Ok(Box<ThreadSummary>),
        Err(String),
    }

    struct MockT3WatcherRunner {
        statuses: Mutex<HashMap<String, Vec<MockShowResponse>>>,
        show_calls: AtomicUsize,
    }

    impl MockT3WatcherRunner {
        fn new() -> Self {
            Self {
                statuses: Mutex::new(HashMap::new()),
                show_calls: AtomicUsize::new(0),
            }
        }

        fn push_status(&self, thread_id: &str, status: &str, last_message: Option<&str>) {
            let mut guard = self.statuses.lock().expect("mock t3 mutex");
            guard
                .entry(thread_id.to_string())
                .or_default()
                .push(MockShowResponse::Ok(Box::new(ThreadSummary {
                    thread_id: thread_id.to_string(),
                    status: status.to_string(),
                    title: format!("Thread {thread_id}"),
                    last_message: last_message.map(ToString::to_string),
                    raw_output: String::new(),
                    ..ThreadSummary::default()
                })));
        }

        fn push_t3_error(&self, thread_id: &str, message: &str) {
            let mut guard = self.statuses.lock().expect("mock t3 mutex");
            guard
                .entry(thread_id.to_string())
                .or_default()
                .push(MockShowResponse::Err(message.to_string()));
        }

        fn show_calls(&self) -> usize {
            self.show_calls.load(Ordering::SeqCst)
        }
    }

    impl ThreadRunner for MockT3WatcherRunner {
        fn list_threads(
            &self,
            _project: Option<&str>,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<Vec<ThreadSummary>, CopilotError> {
            Ok(Vec::new())
        }

        fn start_thread(
            &self,
            _project: &str,
            _prompt: &str,
            _host: Option<&str>,
            _topic: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<ThreadSummary, CopilotError> {
            unreachable!("watcher never starts threads")
        }

        fn send_thread(
            &self,
            _thread_id: &str,
            _message: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<ThreadSummary, CopilotError> {
            unreachable!("watcher never sends messages")
        }

        fn show_thread(
            &self,
            thread_id: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<ThreadSummary, CopilotError> {
            self.show_calls.fetch_add(1, Ordering::SeqCst);
            let mut guard = self.statuses.lock().expect("mock t3 mutex");
            let queue = guard.get_mut(thread_id).expect("thread configured");
            let next = if queue.len() > 1 {
                queue.remove(0)
            } else {
                match &queue[0] {
                    MockShowResponse::Ok(s) => MockShowResponse::Ok(s.clone()),
                    MockShowResponse::Err(e) => MockShowResponse::Err(e.clone()),
                }
            };
            match next {
                MockShowResponse::Ok(summary) => Ok(*summary),
                MockShowResponse::Err(msg) => Err(CopilotError::T3(msg)),
            }
        }

        fn run_board(
            &self,
            _args: &[String],
            _stop: &AtomicBool,
        ) -> Result<CliCommandOutput, CopilotError> {
            unreachable!("watcher never runs board")
        }
    }

    struct RecordingOverlayTransport {
        overlays: Mutex<Vec<OverlayParams>>,
    }

    impl RecordingOverlayTransport {
        fn new() -> Self {
            Self {
                overlays: Mutex::new(Vec::new()),
            }
        }
    }

    impl DesktopTransport for RecordingOverlayTransport {
        fn call<'a>(&'a self, _host: Option<&'a str>, method: RpcMethod) -> DesktopCallFuture<'a> {
            Box::pin(async move {
                match method {
                    RpcMethod::Overlay(params) => {
                        let count = params.items.len();
                        let ids = params.items.iter().filter_map(|i| i.id.clone()).collect();
                        self.overlays.lock().expect("overlay mutex").push(params);
                        Ok(RpcResult::Overlay {
                            active: count,
                            ids,
                            cleared: false,
                        })
                    }
                    other => Err(RpcError::new(
                        desktop_proto::ErrorCode::InvalidInput,
                        format!("unexpected method {other:?}"),
                    )),
                }
            })
        }
    }

    #[tokio::test]
    async fn watcher_does_zero_polls_when_no_threads_are_tracked_and_parks_until_notified() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let stop = Arc::new(AtomicBool::new(false));

        let watcher = ThreadWatcher::new(
            memory.clone(),
            t3.clone(),
            clock.clone(),
            WatcherConfig {
                poll_interval: Duration::from_millis(25),
                ..WatcherConfig::default()
            },
        );
        let (handle, mut rx) = watcher.spawn(stop.clone());

        // Wait several poll intervals while DeskState has 0 active threads.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            t3.show_calls(),
            0,
            "watcher must perform zero polls when active_threads is empty"
        );
        assert!(rx.try_recv().is_err());

        // Now add a running thread that completes on the second check, and notify the watcher.
        t3.push_status("t3-alpha", "running", None);
        t3.push_status(
            "t3-alpha",
            "completed",
            Some("PR #99 opened and checks green."),
        );
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-alpha".into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "engine wiring".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();
        handle.notify_threads_changed();

        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("watcher should emit completion event promptly")
            .expect("channel open");
        assert_eq!(ev.thread_id, "t3-alpha");
        assert_eq!(ev.previous_status, "running");
        assert_eq!(ev.status, "completed");
        assert!(ev.notification.contains("PR #99 opened"));

        // Verify DeskState was updated to "completed" and polling stopped completely afterward.
        let state = memory.load_desk_state().unwrap();
        assert_eq!(state.active_threads.len(), 1);
        assert_eq!(state.active_threads[0].status, "completed");

        // Verify the background event was persisted to history.db (`events` table) for later inspection.
        let persisted = memory
            .list_recent_events(Some("t3_thread_status"), Some("t3-alpha"), 10)
            .expect("list persisted watcher events");
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].previous_status.as_deref(), Some("running"));
        assert_eq!(persisted[0].status.as_deref(), Some("completed"));
        assert!(persisted[0].summary.contains("PR #99 opened"));
        assert!(persisted[0].payload_json.is_some());
        let calls_after_done = t3.show_calls();
        assert!(calls_after_done >= 2);

        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(
            t3.show_calls(),
            calls_after_done,
            "watcher must stop polling once all tracked threads reach terminal/attention state"
        );

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn watcher_poll_once_handles_blocked_failed_and_guide_callout_overlay() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let desktop = Arc::new(RecordingOverlayTransport::new());
        let stop = AtomicBool::new(false);

        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-blocked".into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "ci fix".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();
        t3.push_status(
            "t3-blocked",
            "blocked",
            Some("Needs confirmation on schema"),
        );

        let watcher = ThreadWatcher::new(
            memory.clone(),
            t3.clone(),
            clock,
            WatcherConfig {
                poll_interval: Duration::from_secs(5),
                show_guide_callout: true,
                overlay_host: Some("local".into()),
                overlay_ttl_ms: 4_000,
                ..WatcherConfig::default()
            },
        )
        .with_desktop_transport(desktop.clone());

        let events = watcher.poll_once(&stop).await.unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].thread_id, "t3-blocked");
        assert_eq!(events[0].status, "blocked");
        assert!(events[0].title.contains("blocked"));

        {
            let overlays = desktop.overlays.lock().unwrap();
            assert_eq!(overlays.len(), 1);
            assert_eq!(overlays[0].items.len(), 1);
            assert_eq!(overlays[0].items[0].style, OverlayStyle::Callout);
            assert_eq!(overlays[0].items[0].color.as_deref(), Some("amber"));
            assert!(overlays[0].items[0].dismissible);
        }

        // Subsequent poll_once does 0 T3 calls because thread is already in attention state.
        let calls_before = t3.show_calls();
        let events2 = watcher.poll_once(&stop).await.unwrap();
        assert!(events2.is_empty());
        assert_eq!(t3.show_calls(), calls_before);
    }

    #[test]
    fn attention_status_classification_covers_terminal_needs_input_waiting_and_active_states() {
        for status in [
            "done",
            "completed",
            "complete",
            "idle",
            "failed",
            "error",
            "blocked",
            "needs_input",
            "waiting_for_user",
            "awaiting_approval",
            "permission_required",
            "cancelled",
            "canceled",
            "interrupted",
            "unreachable",
            "COMPLETED",
        ] {
            assert!(is_attention_status(status), "expected attention: {status}");
        }
        for status in [
            "preparing",
            "starting",
            "queued",
            "running",
            "working",
            "in_progress",
            "waiting",
            "waiting_for_children",
        ] {
            assert!(
                !is_attention_status(status),
                "expected active/pollable: {status}"
            );
        }
        assert!(is_waiting_thread_status("waiting"));
        assert!(is_waiting_thread_status("WAITING"));
        assert!(is_waiting_thread_status("waiting_for_children"));
        assert!(!is_waiting_thread_status("waiting_for_user"));
        assert!(is_needs_input_status("needs_input"));
        assert!(is_needs_input_status("awaiting_approval"));
        assert!(is_needs_input_status("permission_required"));
        assert!(!is_needs_input_status("waiting"));
    }

    #[tokio::test]
    async fn watcher_tracks_mcp_uuid_through_preparing_starting_queued_running_to_completed() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let desktop = Arc::new(RecordingOverlayTransport::new());
        let stop = AtomicBool::new(false);

        let mcp_id = "mcp:7cf0a061-1111-2222-3333-444444444444";
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: mcp_id.into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "Fix active_threads registration".into(),
                status: "preparing".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();

        t3.push_status(mcp_id, "starting", None);
        t3.push_status(mcp_id, "queued", None);
        t3.push_status(mcp_id, "running", None);
        t3.push_status(mcp_id, "completed", Some("PR #77 opened and green."));

        let watcher = ThreadWatcher::new(
            memory.clone(),
            t3.clone(),
            clock,
            WatcherConfig {
                poll_interval: Duration::from_secs(5),
                show_guide_callout: true,
                overlay_host: Some("local".into()),
                overlay_ttl_ms: 4_000,
                ..WatcherConfig::default()
            },
        )
        .with_desktop_transport(desktop.clone());

        // preparing -> starting -> queued -> running must update DeskState without premature toast.
        for expected in ["starting", "queued", "running"] {
            let evs = watcher.poll_once(&stop).await.unwrap();
            assert!(
                evs.is_empty(),
                "unexpected early event at status {expected}"
            );
            let st = memory.load_desk_state().unwrap();
            assert_eq!(st.active_threads[0].status, expected);
        }

        // running -> completed emits completion event and valid non-truncated overlay ID.
        let evs = watcher.poll_once(&stop).await.unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].thread_id, mcp_id);
        assert_eq!(evs[0].previous_status, "running");
        assert_eq!(evs[0].status, "completed");
        assert!(
            evs[0].notification.contains(mcp_id),
            "notification must preserve full mcp:<uuid>: {}",
            evs[0].notification
        );

        {
            let overlays = desktop.overlays.lock().unwrap();
            assert_eq!(overlays.len(), 1);
            overlays[0]
                .validate()
                .expect("overlay params for mcp:<uuid> must pass desktop-proto validation");
            assert_eq!(
                overlays[0].items[0].id.as_deref(),
                Some("t3-watch-mcp:7cf0a061-1111-2222-3333-444444444444")
            );
        }

        // Terminal thread stops polling on subsequent passes.
        let calls = t3.show_calls();
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), calls);
    }

    #[tokio::test]
    async fn watcher_filters_non_terminal_transitions_and_persists_only_terminal_events() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let stop = AtomicBool::new(false);

        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-seq".into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "quiet events".into(),
                status: "preparing".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();
        t3.push_status("t3-seq", "starting", None);
        t3.push_status("t3-seq", "running", None);
        t3.push_status("t3-seq", "done", Some("Completed cleanly."));

        let watcher = ThreadWatcher::new(
            memory.clone(),
            t3.clone(),
            clock.clone(),
            WatcherConfig::default(),
        );

        // preparing -> starting -> running silently update DeskState with zero WatcherEvents
        // and zero rows inserted into `history.db::events`.
        for expected in ["starting", "running"] {
            let ev = watcher.poll_once(&stop).await.unwrap();
            assert!(ev.is_empty());
            let ds = memory.load_desk_state().unwrap();
            assert_eq!(ds.active_threads[0].status, expected);
            let recorded = memory
                .list_recent_events(Some("t3_thread_status"), Some("t3-seq"), 10)
                .expect("list persisted events");
            assert!(
                recorded.is_empty(),
                "non-terminal transition to {expected} must not insert history.db::events rows"
            );
        }

        clock.advance(chrono::Duration::seconds(10));
        // running -> done emits 1 WatcherEvent and persists 1 row to `history.db::events`.
        let ev2 = watcher.poll_once(&stop).await.unwrap();
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].previous_status, "running");
        assert_eq!(ev2[0].status, "done");

        let recorded = memory
            .list_recent_events(Some("t3_thread_status"), Some("t3-seq"), 10)
            .expect("list persisted events");
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].previous_status.as_deref(), Some("running"));
        assert_eq!(recorded[0].status.as_deref(), Some("done"));

        // Polling again after terminal state must emit nothing and add no duplicate rows.
        let ev3 = watcher.poll_once(&stop).await.unwrap();
        assert!(ev3.is_empty());
        let recorded_after = memory
            .list_recent_events(Some("t3_thread_status"), Some("t3-seq"), 10)
            .expect("list persisted events after terminal");
        assert_eq!(recorded_after.len(), 1);
    }

    #[tokio::test]
    async fn watcher_ignores_archived_threads_and_consumes_wake_prompt_on_settle() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let stop = AtomicBool::new(false);

        // Archived running thread must never be polled.
        memory
            .watch_thread(
                "t3-archived",
                Some("local"),
                Some("agent-desktop"),
                Some("old task"),
                Some("running"),
                true,
                None,
            )
            .unwrap();
        memory.set_thread_archived("t3-archived", true).unwrap();

        // Watched thread with wake_prompt + notify_on_settle.
        memory
            .watch_thread(
                "t3-wake",
                Some("local"),
                Some("agent-desktop"),
                Some("deploy fix"),
                Some("running"),
                true,
                Some("Summarize the deploy result and notify user."),
            )
            .unwrap();
        t3.push_status("t3-wake", "needs_input", Some("Approve migration?"));

        let watcher =
            ThreadWatcher::new(memory.clone(), t3.clone(), clock, WatcherConfig::default());
        let events = watcher.poll_once(&stop).await.unwrap();
        assert_eq!(t3.show_calls(), 1, "archived thread must not be polled");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].thread_id, "t3-wake");
        assert_eq!(events[0].status, "needs_input");
        assert!(events[0].notify_on_settle);
        assert_eq!(
            events[0].wake_prompt.as_deref(),
            Some("Summarize the deploy result and notify user.")
        );

        // wake_prompt must be cleared in desk_state.json once consumed.
        let ds = memory.load_desk_state().unwrap();
        let wake_entry = ds
            .active_threads
            .iter()
            .find(|t| t.thread_id == "t3-wake")
            .expect("t3-wake present");
        assert_eq!(wake_entry.wake_prompt, None);
        assert_eq!(wake_entry.status, "needs_input");
    }

    #[tokio::test]
    async fn owner_scoped_watcher_polls_only_local_host_and_skips_foreign_env_threads() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let stop = AtomicBool::new(false);

        // Thread owned by this machine (`mac-a`, matching env-a).
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-own".into(),
                host: "mac-a".into(),
                environment_id: Some("env-a".into()),
                project: "agent-desktop".into(),
                topic: "own work".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();
        // Thread owned by peer machine (`mac-b`, foreign env-b) -> MUST be skipped!
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-foreign".into(),
                host: "mac-b".into(),
                environment_id: Some("env-b".into()),
                project: "agent-desktop".into(),
                topic: "peer work".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();

        t3.push_status("t3-own", "completed", Some("Done on mac-a"));
        t3.push_status("t3-foreign", "completed", Some("Should never be polled"));

        let watcher = ThreadWatcher::new(
            memory.clone(),
            t3.clone(),
            clock,
            WatcherConfig {
                local_host_alias: Some("mac-a".into()),
                local_environment_id: Some("env-a".into()),
                ..WatcherConfig::default()
            },
        );

        let pollable = watcher.pollable_threads().unwrap();
        assert_eq!(pollable.len(), 1);
        assert_eq!(pollable[0].thread_id, "t3-own");

        let events = watcher.poll_once(&stop).await.unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].thread_id, "t3-own");
        assert_eq!(t3.show_calls(), 1);
    }

    #[tokio::test]
    async fn watcher_keeps_polling_waiting_thread_at_reduced_cadence_until_terminal_settle() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let stop = AtomicBool::new(false);

        memory
            .watch_thread(
                "t3-wait-settle",
                Some("local"),
                Some("agent-desktop"),
                Some("PR verification"),
                Some("running"),
                true,
                Some("Report final CI result."),
            )
            .unwrap();

        t3.push_status(
            "t3-wait-settle",
            "waiting",
            Some("Waiting on background cargo test"),
        );
        t3.push_status(
            "t3-wait-settle",
            "waiting",
            Some("Still waiting on Playwright"),
        );
        t3.push_status("t3-wait-settle", "running", Some("Resuming after tests"));
        t3.push_status("t3-wait-settle", "completed", Some("PR #204 merged."));

        let watcher = ThreadWatcher::new(
            memory.clone(),
            t3.clone(),
            clock.clone(),
            WatcherConfig {
                poll_interval: Duration::from_secs(5),
                waiting_poll_interval: Duration::from_secs(30),
                waiting_stale_ttl: Duration::from_secs(24 * 60 * 60),
                ..WatcherConfig::default()
            },
        );

        // 1. running -> waiting: updates DeskState silently, NO settle event, wake_prompt kept!
        let evs = watcher.poll_once(&stop).await.unwrap();
        assert!(
            evs.is_empty(),
            "running -> waiting must not fire settle event"
        );
        assert_eq!(t3.show_calls(), 1);
        let ds = memory.load_desk_state().unwrap();
        let entry = &ds.active_threads[0];
        assert_eq!(entry.status, "waiting");
        assert_eq!(
            entry.wake_prompt.as_deref(),
            Some("Report final CI result.")
        );
        assert_eq!(count_active_tracked_threads(&ds.active_threads), 1);
        assert!(
            memory
                .list_recent_events(Some("t3_thread_status"), Some("t3-wait-settle"), 10)
                .unwrap()
                .is_empty()
        );

        // 2. Within waiting_poll_interval (5s, 29s): skipped with 0 show_thread calls.
        clock.advance(chrono::Duration::seconds(5));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 1);
        clock.advance(chrono::Duration::seconds(24));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 1);

        // 3. At 30s: polled again, still waiting -> DeskState updated_at preserved, no event.
        let waiting_entered_at = entry.updated_at;
        clock.advance(chrono::Duration::seconds(1));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 2);
        let ds2 = memory.load_desk_state().unwrap();
        assert_eq!(ds2.active_threads[0].status, "waiting");
        assert_eq!(
            ds2.active_threads[0].updated_at, waiting_entered_at,
            "unchanged waiting poll must preserve waiting entry timestamp for stale TTL"
        );

        // 4. At 60s: resumes running -> DeskState updated silently, returns to fast cadence.
        clock.advance(chrono::Duration::seconds(30));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 3);
        let ds3 = memory.load_desk_state().unwrap();
        assert_eq!(ds3.active_threads[0].status, "running");
        assert_eq!(
            ds3.active_threads[0].wake_prompt.as_deref(),
            Some("Report final CI result.")
        );

        // 5. Immediately pollable on next tick (no waiting delay) -> completed fires settle + consumes wake_prompt!
        clock.advance(chrono::Duration::seconds(5));
        let final_evs = watcher.poll_once(&stop).await.unwrap();
        assert_eq!(t3.show_calls(), 4);
        assert_eq!(final_evs.len(), 1);
        assert_eq!(final_evs[0].previous_status, "running");
        assert_eq!(final_evs[0].status, "completed");
        assert_eq!(
            final_evs[0].wake_prompt.as_deref(),
            Some("Report final CI result.")
        );
        let ds4 = memory.load_desk_state().unwrap();
        assert_eq!(ds4.active_threads[0].status, "completed");
        assert_eq!(ds4.active_threads[0].wake_prompt, None);
        assert_eq!(count_active_tracked_threads(&ds4.active_threads), 0);
    }

    #[tokio::test]
    async fn watcher_stops_polling_waiting_thread_after_stale_ttl() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let stop = AtomicBool::new(false);

        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-stale-wait".into(),
                host: "local".into(),
                project: "agent-desktop".into(),
                topic: "long wait".into(),
                status: "waiting".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
                environment_id: None,
            })
            .unwrap();
        t3.push_status("t3-stale-wait", "waiting", None);

        let watcher = ThreadWatcher::new(
            memory.clone(),
            t3.clone(),
            clock.clone(),
            WatcherConfig {
                waiting_poll_interval: Duration::from_secs(30),
                waiting_stale_ttl: Duration::from_secs(24 * 60 * 60),
                ..WatcherConfig::default()
            },
        );

        // Polled once immediately on first sight.
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 1);

        // Advance past 24h TTL -> excluded from pollable_threads and 0 further calls.
        clock.advance(chrono::Duration::hours(24));
        assert!(watcher.pollable_threads().unwrap().is_empty());
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 1);
    }

    #[tokio::test]
    async fn watcher_skips_remote_environment_threads_and_evicts_permanent_and_excess_transient_errors()
     {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let t3 = Arc::new(MockT3WatcherRunner::new());
        let stop = AtomicBool::new(false);

        // 1. Remote environmentId thread is retained in DeskState and counted active,
        //    but NEVER polled via local `t3 thread show`.
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-remote-1".into(),
                host: "local".into(),
                project: "agent-desktop".into(),
                topic: "remote worker".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
                environment_id: Some("env-uuid-remote-1".into()),
            })
            .unwrap();

        let watcher = ThreadWatcher::new(
            memory.clone(),
            t3.clone(),
            clock.clone(),
            WatcherConfig {
                poll_interval: Duration::from_secs(5),
                max_error_backoff: Duration::from_secs(60),
                max_consecutive_errors: 3,
                ..WatcherConfig::default()
            },
        );

        assert!(watcher.pollable_threads().unwrap().is_empty());
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 0);
        let ds_remote = memory.load_desk_state().unwrap();
        assert_eq!(ds_remote.active_threads.len(), 1);
        assert_eq!(
            ds_remote.active_threads[0].environment_id.as_deref(),
            Some("env-uuid-remote-1")
        );
        assert_eq!(count_active_tracked_threads(&ds_remote.active_threads), 1);

        // 2. Permanent error immediately marks thread `unreachable` and stops polling.
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-gone".into(),
                host: "local".into(),
                project: "agent-desktop".into(),
                topic: "deleted thread".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: true,
                wake_prompt: None,
                environment_id: None,
            })
            .unwrap();
        t3.push_t3_error(
            "t3-gone",
            "t3 exited with code 1: Thread t3-gone is no longer available",
        );

        let evs = watcher.poll_once(&stop).await.unwrap();
        assert!(
            evs.is_empty(),
            "permanent error must not emit fake completion"
        );
        assert_eq!(t3.show_calls(), 1);
        let ds_gone = memory.load_desk_state().unwrap();
        let gone = ds_gone
            .active_threads
            .iter()
            .find(|t| t.thread_id == "t3-gone")
            .unwrap();
        assert_eq!(gone.status, "unreachable");
        // Subsequent poll makes 0 calls for `t3-gone`.
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 1);

        // 3. Transient error applies exponential backoff (5s, 10s) and marks unreachable on 3rd failure.
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-flaky".into(),
                host: "local".into(),
                project: "agent-desktop".into(),
                topic: "flaky daemon".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
                environment_id: None,
            })
            .unwrap();
        t3.push_t3_error("t3-flaky", "t3 command timed out after 30000 ms");

        // Failure #1 -> backoff 5s.
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 2);
        clock.advance(chrono::Duration::seconds(4));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(
            t3.show_calls(),
            2,
            "must respect 5s backoff after 1st error"
        );

        // Failure #2 at +5s -> backoff 10s.
        clock.advance(chrono::Duration::seconds(1));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 3);
        clock.advance(chrono::Duration::seconds(9));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(
            t3.show_calls(),
            3,
            "must respect 10s backoff after 2nd error"
        );

        // Failure #3 at +10s -> hits max_consecutive_errors (3) -> marked unreachable, polling stops.
        clock.advance(chrono::Duration::seconds(1));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(t3.show_calls(), 4);
        let ds_flaky = memory.load_desk_state().unwrap();
        let flaky = ds_flaky
            .active_threads
            .iter()
            .find(|t| t.thread_id == "t3-flaky")
            .unwrap();
        assert_eq!(flaky.status, "unreachable");

        clock.advance(chrono::Duration::seconds(120));
        assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
        assert_eq!(
            t3.show_calls(),
            4,
            "unreachable thread must never be polled again"
        );
    }

    #[test]
    fn permanent_t3_poll_error_classifier_matches_known_deterministic_errors() {
        for msg in [
            "t3 exited with code 1: Thread abc is no longer available",
            "t3 exited with code 1: thread_not_found",
            "Thread ids belong to one environment (expected local)",
            "LocalT3Runner only targets the local T3 server; remote host \"peer-1\" is unsupported",
        ] {
            assert!(
                is_permanent_t3_poll_error(&CopilotError::T3(msg.into())),
                "expected permanent error: {msg}"
            );
        }
        for msg in [
            "board host exited with code 1: session_not_found: missing session",
            "board host read error: no such session",
            "board host exited with code 1: unknown session s-99",
        ] {
            assert!(
                is_permanent_poll_error(&CopilotError::Cli(msg.into())),
                "expected permanent board host error: {msg}"
            );
        }
        for transient in [
            "t3 command timed out after 30000 ms",
            "t3 exited with code 1: connection refused",
        ] {
            assert!(
                !is_permanent_t3_poll_error(&CopilotError::T3(transient.into())),
                "expected transient error: {transient}"
            );
        }
        assert!(!is_permanent_poll_error(&CopilotError::Cli(
            "board host command timed out after 30000 ms".into()
        )));
        assert!(!is_permanent_t3_poll_error(&CopilotError::Cancelled(
            "stopped".into()
        )));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn watcher_operates_through_board_host_runner_for_local_and_remote_device_without_t3() {
        use std::os::unix::fs::PermissionsExt as _;

        let tmp = TempDir::new().unwrap();
        let fake_board = tmp.path().join("fake-board");
        std::fs::write(
            &fake_board,
            r#"#!/bin/sh
set -eu
# board host read [--device <alias>] <session-id> [--messages <n>] --json
shift 2
DEVICE="local"
SESSION_ID=""
while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --messages) shift 2 ;;
    --json) shift ;;
    *) SESSION_ID="$1"; shift ;;
  esac
done
case "$SESSION_ID" in
  orca-local-1)
    printf '{"session_id":"orca-local-1","status":"completed","title":"Local Orca task","host_kind":"orca","messages":[{"role":"assistant","text":"Local done on %s"}]}\n' "$DEVICE"
    ;;
  orca-remote-1)
    printf '{"session_id":"orca-remote-1","status":"completed","title":"Remote Orca task","host_kind":"orca","messages":[{"role":"assistant","text":"Remote done on %s"}]}\n' "$DEVICE"
    ;;
  orca-missing-1)
    printf '{"error":{"code":"session_not_found","message":"session missing"}}\n'
    exit 1
    ;;
  *)
    echo "unexpected session: $SESSION_ID" >&2
    exit 2
    ;;
esac
"#,
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_board).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_board, perms).unwrap();

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.board_bin = fake_board;
        cfg.t3_bin = tmp.path().join("nonexistent-t3");
        cfg.fleet_meta.insert(
            "air".to_string(),
            crate::types::FleetHostMeta {
                board_device: Some("peer-air".to_string()),
                ..Default::default()
            },
        );
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let runner = Arc::new(crate::BoardHostThreadRunner::from_config(&cfg));
        let stop = AtomicBool::new(false);

        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "orca-local-1".into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "Local Orca task".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: true,
                wake_prompt: None,
            })
            .unwrap();
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "orca-remote-1".into(),
                host: "air".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "Remote Orca task".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: true,
                wake_prompt: None,
            })
            .unwrap();
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "orca-missing-1".into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "Missing session".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();

        // Owner-scoped spoke mode (`poll_remote_hosts: false`) skips `air` thread.
        let spoke_watcher = ThreadWatcher::new(
            memory.clone(),
            runner.clone(),
            clock.clone(),
            WatcherConfig {
                poll_remote_hosts: false,
                ..WatcherConfig::default()
            },
        );
        let spoke_ids: Vec<String> = spoke_watcher
            .pollable_threads()
            .unwrap()
            .into_iter()
            .map(|t| t.thread_id)
            .collect();
        assert!(!spoke_ids.contains(&"orca-remote-1".to_string()));
        assert!(spoke_ids.contains(&"orca-local-1".to_string()));

        // Standalone mode (`poll_remote_hosts: true`) polls BOTH local and remote `--device` threads.
        let watcher = ThreadWatcher::new(
            memory.clone(),
            runner,
            clock,
            WatcherConfig {
                poll_remote_hosts: true,
                ..WatcherConfig::default()
            },
        );
        let events = watcher.poll_once(&stop).await.unwrap();
        assert_eq!(events.len(), 2);

        let local_ev = events
            .iter()
            .find(|e| e.thread_id == "orca-local-1")
            .expect("local event");
        assert_eq!(local_ev.status, "completed");
        assert!(local_ev.title.starts_with("Orca completed:"));
        assert_eq!(
            local_ev.last_message.as_deref(),
            Some("Local done on local")
        );

        let remote_ev = events
            .iter()
            .find(|e| e.thread_id == "orca-remote-1")
            .expect("remote event");
        assert_eq!(remote_ev.status, "completed");
        assert_eq!(
            remote_ev.last_message.as_deref(),
            Some("Remote done on peer-air")
        );

        let ds = memory.load_desk_state().unwrap();
        let missing = ds
            .active_threads
            .iter()
            .find(|t| t.thread_id == "orca-missing-1")
            .expect("missing thread present");
        assert_eq!(missing.status, "unreachable");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn watcher_excludes_local_alias_foreign_env_and_never_marks_remote_unreachable_when_board_host_unavailable()
     {
        use std::os::unix::fs::PermissionsExt as _;

        let tmp = TempDir::new().unwrap();
        let old_board = tmp.path().join("old-board");
        std::fs::write(
            &old_board,
            "#!/bin/sh\necho \"error: unrecognized subcommand 'host'\" >&2\nexit 2\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&old_board).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&old_board, perms).unwrap();

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.board_bin = old_board;
        cfg.t3_bin = tmp.path().join("nonexistent-t3");
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let runner = Arc::new(crate::BoardHostThreadRunner::from_config(&cfg));
        let stop = AtomicBool::new(false);

        // 1. Thread tagged with `host = "pro"` (local_host_alias) but foreign `environment_id = "env-air"`
        //    must NOT be treated as a remote `--device` thread.
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-foreign-env-local-alias".into(),
                host: "pro".into(),
                environment_id: Some("env-air".into()),
                project: "agent-desktop".into(),
                topic: "Foreign env under local alias".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();
        // 2. Named remote thread (`host = "air"`) when `board host` is unavailable must stay
        //    `"running"` (never falsely marked `"unreachable"` even across repeated poll attempts).
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "remote-air-1".into(),
                host: "air".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "Remote Air work".into(),
                status: "running".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();

        let watcher = ThreadWatcher::new(
            memory.clone(),
            runner,
            clock.clone(),
            WatcherConfig {
                poll_interval: Duration::from_secs(5),
                max_error_backoff: Duration::from_secs(60),
                max_consecutive_errors: 2,
                local_host_alias: Some("pro".into()),
                local_environment_id: Some("env-pro".into()),
                poll_remote_hosts: true,
                ..WatcherConfig::default()
            },
        );

        let pollable_ids: Vec<String> = watcher
            .pollable_threads()
            .unwrap()
            .into_iter()
            .map(|t| t.thread_id)
            .collect();
        assert_eq!(pollable_ids, vec!["remote-air-1".to_string()]);

        // Repeatedly poll past `max_consecutive_errors` (2) -> remote thread stays `"running"`.
        for _ in 0..4 {
            assert!(watcher.poll_once(&stop).await.unwrap().is_empty());
            clock.advance(chrono::Duration::seconds(61));
        }
        let ds = memory.load_desk_state().unwrap();
        let remote = ds
            .active_threads
            .iter()
            .find(|t| t.thread_id == "remote-air-1")
            .expect("remote thread preserved");
        assert_eq!(remote.status, "running");
    }
}
