//! Zero-LLM-token background watcher for actively tracked async T3 threads.
//!
//! Design guarantees:
//! - **Zero LLM tokens:** polls only via [`T3Runner::show_thread`] — never invokes
//!   `agy` or any LLM session.
//! - **Zero idle CPU:** when `DeskState.active_threads` contains no actively
//!   running threads, the background loop parks on a [`tokio::sync::Notify`]
//!   with no timer ticks and no polling until notified of a new tracked thread
//!   (or shutdown).
//! - **Concise attention notifications:** when a tracked thread transitions into
//!   a terminal or attention state (`done`, `completed`, `idle`, `failed`,
//!   `error`, `blocked`, `waiting`, `cancelled`, `interrupted`), updates
//!   `DeskState`, emits a [`WatcherEvent`], and optionally renders a
//!   non-blocking Guide Mode callout overlay.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
    BackgroundEventRecord, CopilotError, DesktopTransport, T3Runner, T3ThreadSummary, TrackedThread,
};

/// Default polling interval while at least one tracked T3 thread is active.
pub const DEFAULT_WATCHER_POLL_INTERVAL_SECS: u64 = 5;

/// Default auto-expire TTL for optional Guide Mode callout overlays (6 seconds).
pub const DEFAULT_WATCHER_OVERLAY_TTL_MS: u64 = 6_000;

/// Configuration for [`ThreadWatcher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatcherConfig {
    /// Interval between `t3 thread show` checks while active threads exist.
    pub poll_interval: Duration,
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
}

impl Default for WatcherConfig {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_secs(DEFAULT_WATCHER_POLL_INTERVAL_SECS),
            show_guide_callout: false,
            overlay_host: None,
            overlay_ttl_ms: DEFAULT_WATCHER_OVERLAY_TTL_MS,
            local_host_alias: None,
            local_environment_id: None,
        }
    }
}

/// Concise event emitted when a tracked T3 thread reaches a terminal or
/// attention-requiring status (`done`, `completed`, `idle`, `failed`, `error`,
/// `blocked`, `waiting`, etc.).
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

/// Returns `true` if a T3 thread status represents a terminal or user-attention
/// state that should trigger a notification and stop active polling.
#[must_use]
pub fn is_attention_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "done"
            | "completed"
            | "complete"
            | "finished"
            | "idle"
            | "failed"
            | "error"
            | "errored"
            | "blocked"
            | "waiting"
            | "waiting_for_user"
            | "needs_input"
            | "attention"
            | "cancelled"
            | "canceled"
            | "interrupted"
            | "stopped"
    )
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

/// Returns `true` if a tracked thread is still active and needs polling.
#[must_use]
pub fn is_active_pollable_thread(thread: &TrackedThread) -> bool {
    !thread.archived
        && !crate::memory::is_subagent_thread_id(&thread.thread_id)
        && !is_attention_status(&thread.status)
}

/// Count how many tracked threads are still actively running (not yet in a
/// terminal or attention state).
#[must_use]
pub fn count_active_tracked_threads(threads: &[TrackedThread]) -> usize {
    threads
        .iter()
        .filter(|t| is_active_pollable_thread(t))
        .count()
}

/// Format a concise HUD toast title and notification body for a watcher event.
#[must_use]
pub fn format_watcher_notification(
    thread: &TrackedThread,
    summary: &T3ThreadSummary,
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
    let title = if topic_clean.is_empty() {
        format!("T3 thread {status_clean}")
    } else {
        format!("T3 {status_clean}: {topic_clean}")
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
        "failed" | "error" | "errored" => "red",
        "blocked" | "waiting" | "waiting_for_user" | "needs_input" | "attention" => "amber",
        _ => "green",
    }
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

/// Zero-token background watcher for tracked async T3 threads.
pub struct ThreadWatcher {
    memory: Arc<MemoryStore>,
    t3: Arc<dyn T3Runner>,
    clock: Arc<dyn Clock>,
    config: WatcherConfig,
    notifier: WatcherNotifier,
    desktop: Option<Arc<dyn DesktopTransport>>,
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
    /// Construct a new zero-token T3 thread watcher.
    #[must_use]
    pub fn new(
        memory: Arc<MemoryStore>,
        t3: Arc<dyn T3Runner>,
        clock: Arc<dyn Clock>,
        config: WatcherConfig,
    ) -> Self {
        Self {
            memory,
            t3,
            clock,
            config,
            notifier: WatcherNotifier::new(),
            desktop: None,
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

    /// Read `DeskState` and return only actively running (pollable) tracked threads
    /// owned by this machine.
    pub fn pollable_threads(&self) -> Result<Vec<TrackedThread>, CopilotError> {
        let state = self.memory.load_desk_state()?;
        Ok(state
            .active_threads
            .into_iter()
            .filter(|t| is_active_pollable_thread(t) && is_owned_by_local_watcher(t, &self.config))
            .collect())
    }

    /// Execute a single zero-token poll pass across actively tracked threads.
    ///
    /// Performs zero `T3Runner` calls when no actively running threads are
    /// tracked. Updates `DeskState` and emits [`WatcherEvent`]s for any thread
    /// that transitioned into an attention/terminal state.
    pub async fn poll_once(&self, stop: &AtomicBool) -> Result<Vec<WatcherEvent>, CopilotError> {
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "watcher poll cancelled before start".into(),
            ));
        }

        let pollable = self.pollable_threads()?;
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

            let host_opt = if self.config.local_host_alias.is_some()
                || thread.host.trim().is_empty()
                || thread.host.trim().eq_ignore_ascii_case("local")
            {
                None
            } else {
                Some(thread.host.as_str())
            };
            let summary =
                match run_blocking_aware(|| self.t3.show_thread(&thread.thread_id, host_opt, stop))
                {
                    Ok(summary) => summary,
                    Err(CopilotError::Cancelled(msg)) => return Err(CopilotError::Cancelled(msg)),
                    Err(err) => {
                        tracing::warn!(
                            thread_id = %thread.thread_id,
                            error = %err,
                            "watcher failed to query T3 thread status; will retry"
                        );
                        continue;
                    }
                };

            let new_status = summary.status.trim();
            if new_status.is_empty() {
                continue;
            }

            if is_attention_status(new_status) {
                if is_attention_status(&thread.status) {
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
                    observed_at: self.clock.now(),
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
            } else if !new_status.eq_ignore_ascii_case(&thread.status) {
                // Update DeskState status silently for non-terminal transitions
                // (e.g. `preparing -> running`, `starting -> running`) without
                // emitting WatcherEvents or polluting `history.db::events`.
                let _ = self
                    .memory
                    .update_thread_status(&thread.thread_id, new_status)?;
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
            let poll_interval = self.config.poll_interval.max(Duration::from_millis(20));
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
                let still_active = self
                    .pollable_threads()
                    .map(|list| !list.is_empty())
                    .unwrap_or(false);
                if !still_active {
                    continue;
                }

                let timer = tokio::time::sleep(poll_interval);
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

    struct MockT3WatcherRunner {
        statuses: Mutex<HashMap<String, Vec<T3ThreadSummary>>>,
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
                .push(T3ThreadSummary {
                    thread_id: thread_id.to_string(),
                    status: status.to_string(),
                    title: format!("Thread {thread_id}"),
                    last_message: last_message.map(ToString::to_string),
                    raw_output: String::new(),
                });
        }

        fn show_calls(&self) -> usize {
            self.show_calls.load(Ordering::SeqCst)
        }
    }

    impl T3Runner for MockT3WatcherRunner {
        fn list_threads(
            &self,
            _project: Option<&str>,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<Vec<T3ThreadSummary>, CopilotError> {
            Ok(Vec::new())
        }

        fn start_thread(
            &self,
            _project: &str,
            _prompt: &str,
            _host: Option<&str>,
            _topic: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            unreachable!("watcher never starts threads")
        }

        fn send_thread(
            &self,
            _thread_id: &str,
            _message: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            unreachable!("watcher never sends messages")
        }

        fn show_thread(
            &self,
            thread_id: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            self.show_calls.fetch_add(1, Ordering::SeqCst);
            let mut guard = self.statuses.lock().expect("mock t3 mutex");
            let queue = guard.get_mut(thread_id).expect("thread configured");
            if queue.len() > 1 {
                Ok(queue.remove(0))
            } else {
                Ok(queue[0].clone())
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
    fn attention_status_classification_covers_terminal_and_active_states() {
        for status in [
            "done",
            "completed",
            "idle",
            "failed",
            "error",
            "blocked",
            "waiting",
            "cancelled",
            "interrupted",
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
        ] {
            assert!(!is_attention_status(status), "expected active: {status}");
        }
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
}
