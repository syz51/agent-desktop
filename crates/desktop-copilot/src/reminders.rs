//! Zero-polling daemon-backed reminder & timer scheduler for `desktop-copilot`.
//!
//! Design guarantees:
//! - **Non-blocking turns:** reminders live in SQLite (`history.db::reminders`)
//!   and are driven by the HUD daemon's background Tokio loop, never holding
//!   ACP `session/prompt` open.
//! - **Zero idle CPU / zero idle tokens:** when no pending reminders exist,
//!   the scheduler parks on [`ReminderNotifier`] with no timer ticks at all.
//!   When reminders are pending, it sleeps directly until the earliest
//!   `fire_at` deadline (capped at a safe wakeup slice for wall-clock/sleep
//!   changes) and wakes immediately when new reminders are added or cancelled.
//! - **Two delivery modes:**
//!   1. Plain reminder (`wake_prompt: None`): fires a zero-token macOS
//!      notification + HUD unread badge / optional toast.
//!   2. Agent wakeup (`wake_prompt: Some(...)`): also enqueues a non-blocking
//!      follow-up Copilot turn in the HUD daemon once idle.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use chrono::{DateTime, Utc};
use desktop_core::Clock;
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, mpsc, watch};

use crate::memory::MemoryStore;
use crate::types::{BackgroundEventRecord, CopilotError, ReminderRecord};

/// Maximum single sleep slice while waiting for a future reminder deadline so
/// system sleep/clock adjustments are picked up cleanly without polling churn.
const MAX_SLEEP_SLICE: Duration = Duration::from_secs(60);
/// Initial backoff delay after an error or non-advancing due-reminder tick to
/// guarantee the scheduler can never enter a 100% CPU spin loop.
const INITIAL_ERROR_BACKOFF: Duration = Duration::from_millis(250);
/// Maximum backoff delay after repeated errors.
const MAX_ERROR_BACKOFF: Duration = Duration::from_secs(5);

/// Event emitted by [`ReminderScheduler`] whenever a persisted reminder fires.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReminderFiredEvent {
    pub reminder: ReminderRecord,
    pub fired_at: DateTime<Utc>,
}

impl ReminderFiredEvent {
    /// Convert this fired reminder into a [`BackgroundEventRecord`] for `history.db::events`.
    #[must_use]
    pub fn to_background_event(&self) -> BackgroundEventRecord {
        BackgroundEventRecord {
            id: 0,
            uid: None,
            timestamp: self.fired_at,
            kind: "reminder".to_string(),
            source: "reminder_scheduler".to_string(),
            thread_id: None,
            host: self
                .reminder
                .origin_host
                .clone()
                .or_else(|| Some("local".to_string())),
            project: None,
            topic: Some(self.reminder.title.clone()),
            previous_status: Some("pending".to_string()),
            status: Some("fired".to_string()),
            title: self.reminder.title.clone(),
            summary: self.reminder.message.clone(),
            payload_json: serde_json::to_string(&self.reminder).ok(),
            hub_seq: None,
        }
    }
}

/// Cloneable wakeup handle used when reminders are added or cancelled so
/// [`ReminderScheduler`] recomputes its next deadline immediately.
#[derive(Clone, Default)]
pub struct ReminderNotifier {
    notify: Arc<Notify>,
}

impl fmt::Debug for ReminderNotifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReminderNotifier").finish_non_exhaustive()
    }
}

impl ReminderNotifier {
    #[must_use]
    pub fn new() -> Self {
        Self {
            notify: Arc::new(Notify::new()),
        }
    }

    /// Wake the scheduler (storing a permit if it is currently mid-tick).
    pub fn notify_reminders_changed(&self) {
        self.notify.notify_one();
    }

    pub(crate) async fn notified(&self) {
        self.notify.notified().await;
    }
}

/// Zero-polling background scheduler for daemon-backed Copilot reminders.
pub struct ReminderScheduler {
    memory: Arc<MemoryStore>,
    clock: Arc<dyn Clock>,
    notifier: ReminderNotifier,
}

impl fmt::Debug for ReminderScheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReminderScheduler").finish_non_exhaustive()
    }
}

impl ReminderScheduler {
    /// Construct a new reminder scheduler backed by `memory` and `clock`.
    #[must_use]
    pub fn new(memory: Arc<MemoryStore>, clock: Arc<dyn Clock>) -> Self {
        Self {
            memory,
            clock,
            notifier: ReminderNotifier::new(),
        }
    }

    /// Attach a shared [`ReminderNotifier`].
    #[must_use]
    pub fn with_notifier(mut self, notifier: ReminderNotifier) -> Self {
        self.notifier = notifier;
        self
    }

    /// Return a cloneable [`ReminderNotifier`].
    #[must_use]
    pub fn notifier(&self) -> ReminderNotifier {
        self.notifier.clone()
    }

    /// Claim and fire all reminders whose `fire_at <= clock.now()`.
    ///
    /// Persists a `BackgroundEventRecord` (`kind = "reminder"`) for each fired
    /// reminder and returns the resulting [`ReminderFiredEvent`] list.
    pub fn fire_due_once(&self) -> Result<Vec<ReminderFiredEvent>, CopilotError> {
        let now = self.clock.now();
        let due = self.memory.claim_due_reminders(now)?;
        let mut events = Vec::with_capacity(due.len());
        for reminder in due {
            let ev = ReminderFiredEvent {
                reminder,
                fired_at: now,
            };
            if let Err(err) = self.memory.record_event(&ev.to_background_event()) {
                tracing::warn!(
                    reminder_id = ev.reminder.id,
                    error = %err,
                    "failed persisting fired reminder event to history.db"
                );
            }
            events.push(ev);
        }
        Ok(events)
    }

    /// Spawn the zero-polling background Tokio task.
    #[must_use]
    pub fn spawn(
        self,
        stop: Arc<AtomicBool>,
    ) -> (
        ReminderSchedulerHandle,
        mpsc::UnboundedReceiver<ReminderFiredEvent>,
    ) {
        let notifier = self.notifier.clone();
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

        let task = tokio::spawn(async move {
            let mut consecutive_stalls: u32 = 0;
            loop {
                if stop.load(Ordering::Relaxed) || *shutdown_rx.borrow() {
                    break;
                }

                let mut had_error = false;
                let mut fired_any = false;
                match self.fire_due_once() {
                    Ok(events) => {
                        fired_any = !events.is_empty();
                        for ev in events {
                            if event_tx.send(ev).is_err() {
                                return;
                            }
                        }
                    }
                    Err(err) => {
                        had_error = true;
                        tracing::warn!(error = %err, "reminder scheduler fire_due_once failed");
                    }
                }

                let next_fire_at = match self.memory.next_pending_reminder_at() {
                    Ok(ts) => ts,
                    Err(err) => {
                        had_error = true;
                        tracing::warn!(error = %err, "reminder scheduler failed reading next deadline");
                        None
                    }
                };

                if had_error {
                    let shift = consecutive_stalls.min(5);
                    consecutive_stalls = consecutive_stalls.saturating_add(1);
                    let backoff = INITIAL_ERROR_BACKOFF
                        .saturating_mul(1u32 << shift)
                        .min(MAX_ERROR_BACKOFF);
                    let timer = tokio::time::sleep(backoff);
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
                    continue;
                }

                match next_fire_at {
                    None => {
                        consecutive_stalls = 0;
                        // Zero pending reminders: park indefinitely with 0 timers / 0 CPU.
                        tokio::select! {
                            () = self.notifier.notified() => {}
                            changed = shutdown_rx.changed() => {
                                if changed.is_err() || *shutdown_rx.borrow() {
                                    break;
                                }
                            }
                        }
                    }
                    Some(fire_at) => {
                        let now = self.clock.now();
                        let wait = match (fire_at - now).to_std() {
                            Ok(dur) => dur.min(MAX_SLEEP_SLICE),
                            Err(_) => Duration::ZERO,
                        };
                        let sleep_dur = if wait.is_zero() {
                            if fired_any {
                                consecutive_stalls = 0;
                                tokio::task::yield_now().await;
                                continue;
                            }
                            let shift = consecutive_stalls.min(5);
                            consecutive_stalls = consecutive_stalls.saturating_add(1);
                            INITIAL_ERROR_BACKOFF
                                .saturating_mul(1u32 << shift)
                                .min(MAX_ERROR_BACKOFF)
                        } else {
                            consecutive_stalls = 0;
                            wait
                        };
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
                }
            }
        });

        let handle = ReminderSchedulerHandle {
            notifier,
            shutdown_tx,
            task: Some(task),
        };
        (handle, event_rx)
    }
}

/// Lifecycle and wakeup handle for a spawned [`ReminderScheduler`] task.
pub struct ReminderSchedulerHandle {
    notifier: ReminderNotifier,
    shutdown_tx: watch::Sender<bool>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl fmt::Debug for ReminderSchedulerHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReminderSchedulerHandle")
            .field(
                "running",
                &self.task.as_ref().is_some_and(|t| !t.is_finished()),
            )
            .finish()
    }
}

impl ReminderSchedulerHandle {
    /// Wake the scheduler immediately after adding or cancelling a reminder.
    pub fn notify_reminders_changed(&self) {
        self.notifier.notify_reminders_changed();
    }

    /// Return a cloneable [`ReminderNotifier`].
    #[must_use]
    pub fn notifier(&self) -> ReminderNotifier {
        self.notifier.clone()
    }

    /// Signal the background task to stop without awaiting it.
    pub fn request_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        self.notifier.notify_reminders_changed();
    }

    /// Signal shutdown and await clean termination.
    pub async fn shutdown(mut self) {
        self.request_shutdown();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for ReminderSchedulerHandle {
    fn drop(&mut self) {
        self.request_shutdown();
    }
}

#[cfg(test)]
mod tests {
    use chrono::{Duration as ChronoDuration, TimeZone};
    use tempfile::TempDir;

    use super::*;
    use crate::MockClock;
    use crate::types::{CopilotConfig, ReminderInput, ReminderStatus};

    fn sample_time() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 23, 6, 0, 0)
            .single()
            .expect("valid timestamp")
    }

    #[tokio::test]
    async fn reminder_scheduler_parks_when_empty_and_fires_due_reminders_once() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg, clock.clone()));
        let stop = Arc::new(AtomicBool::new(false));

        let scheduler = ReminderScheduler::new(memory.clone(), clock.clone());
        let (handle, mut rx) = scheduler.spawn(stop);

        // No reminders yet -> nothing fires and history.db isn't even created.
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(rx.try_recv().is_err());

        // Add a reminder due in 30 seconds with a wake prompt.
        let added = memory
            .add_reminder(ReminderInput {
                title: "Check PR #71".into(),
                message: "Verify CI green on feat/copilot-empowerment".into(),
                fire_at: sample_time() + ChronoDuration::seconds(30),
                wake_prompt: Some("Check PR #71 CI status and notify me if failing.".into()),
                target_host: None,
            })
            .expect("add reminder");
        assert_eq!(added.status, ReminderStatus::Pending);
        handle.notify_reminders_changed();

        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(
            rx.try_recv().is_err(),
            "future reminder must not fire early"
        );

        // Advance MockClock past fire_at and wake scheduler.
        clock.advance(ChronoDuration::seconds(35));
        handle.notify_reminders_changed();

        let fired = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("reminder should fire promptly")
            .expect("channel open");
        assert_eq!(fired.reminder.id, added.id);
        assert_eq!(fired.reminder.status, ReminderStatus::Fired);
        assert_eq!(
            fired.reminder.wake_prompt.as_deref(),
            Some("Check PR #71 CI status and notify me if failing.")
        );

        // Second wakeup must NOT re-fire the same reminder.
        handle.notify_reminders_changed();
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(rx.try_recv().is_err());

        // Verify event was persisted in history.db::events.
        let events = memory
            .list_recent_events(Some("reminder"), None, 10)
            .expect("list reminder events");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].title, "Check PR #71");

        handle.shutdown().await;
    }
}
