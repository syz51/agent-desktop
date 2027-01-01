use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration as StdDuration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use desktop_proto::{
    AppInfo, ErrorCode, FocusMode, ImageFormat, LeaseInfo, Rect, RpcError, ScreenshotTarget,
    StreamEvent, StreamFrame, StreamParams,
};
use sha2::{Digest, Sha256};
use tokio::sync::{broadcast, watch};

use crate::backend::{
    PlatformBackend, RawScreenshot, SessionOutput, current_session_output,
    enter_session_output_scope,
};
use crate::clock::Clock;
use crate::frame_ring::{FrameKey, max_visual_delta};

/// Live screen frame pushed from a backend's continuous capture stream (e.g. macOS `SCStream`)
/// before image encoding, allowing [`StreamHub`] to apply FPS throttling and 8x8 luma
/// change-gating before paying JPEG/PNG encoding cost.
pub trait PushedFrame: Send + Sync {
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn display_bounds(&self) -> Rect;
    fn visual_sig(&self) -> Option<[u8; 64]>;
    /// Fast content fingerprint used for `metadata_only` frames or change-gating fallback when
    /// `visual_sig` is unavailable.
    fn fingerprint(&self) -> String;
    /// Encode this frame into `format` (invoked only after passing FPS and change-delta gates).
    fn encode(&self, format: ImageFormat) -> Result<Vec<u8>, RpcError>;
}

/// [`PushedFrame`] backed by an already-captured [`RawScreenshot`] (used by polling fallback
/// and unit/integration tests).
pub struct RawScreenshotPushedFrame {
    raw: RawScreenshot,
    format: ImageFormat,
    fingerprint: String,
}

impl RawScreenshotPushedFrame {
    #[must_use]
    pub fn new(raw: RawScreenshot, format: ImageFormat) -> Self {
        let fingerprint = short_sha256(&raw.bytes);
        Self {
            raw,
            format,
            fingerprint,
        }
    }
}

impl PushedFrame for RawScreenshotPushedFrame {
    fn width(&self) -> u32 {
        self.raw.width
    }

    fn height(&self) -> u32 {
        self.raw.height
    }

    fn display_bounds(&self) -> Rect {
        self.raw.display_bounds
    }

    fn visual_sig(&self) -> Option<[u8; 64]> {
        self.raw.visual_sig
    }

    fn fingerprint(&self) -> String {
        self.fingerprint.clone()
    }

    fn encode(&self, format: ImageFormat) -> Result<Vec<u8>, RpcError> {
        if format == self.format {
            return Ok(self.raw.bytes.clone());
        }
        Err(RpcError::new(
            ErrorCode::BackendError,
            format!(
                "pre-encoded frame format {:?} does not match requested {:?}",
                self.format, format
            ),
        ))
    }
}

type FrameWatchPayload = (u64, Option<Arc<dyn PushedFrame>>);
type ErrorWatchPayload = Option<(u64, RpcError)>;

/// Non-blocking, conflating fan-out sink passed to [`PlatformBackend::start_live_stream`].
///
/// Backends (such as macOS ScreenCaptureKit GCD callbacks) push live frames via [`Self::push`]
/// without ever blocking on slow subscribers or unbounded queues.
#[derive(Clone)]
pub struct LiveFrameSink {
    frame_tx: watch::Sender<FrameWatchPayload>,
    error_tx: watch::Sender<ErrorWatchPayload>,
    frame_seq: Arc<AtomicU64>,
    error_seq: Arc<AtomicU64>,
    dead: Arc<AtomicBool>,
}

impl LiveFrameSink {
    #[must_use]
    pub fn new() -> Self {
        let (frame_tx, _) = watch::channel((0u64, None));
        let (error_tx, _) = watch::channel(None);
        Self {
            frame_tx,
            error_tx,
            frame_seq: Arc::new(AtomicU64::new(0)),
            error_seq: Arc::new(AtomicU64::new(0)),
            dead: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Push the latest captured frame to all subscribers watching this sink.
    pub fn push(&self, frame: Arc<dyn PushedFrame>) {
        let seq = self.frame_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.frame_tx.send_replace((seq, Some(frame)));
    }

    /// Notify subscribers of a transient stream capture error (feed remains reusable).
    pub fn notify_error(&self, err: RpcError) {
        let seq = self.error_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.error_tx.send_replace(Some((seq, err)));
    }

    /// Mark this backend stream terminally stopped/failed so new subscribers will not reuse it,
    /// and notify existing subscribers with `err`.
    pub fn mark_closed(&self, err: RpcError) {
        self.dead.store(true, Ordering::Release);
        self.notify_error(err);
    }

    /// Returns `true` if the underlying backend stream terminated via [`Self::mark_closed`].
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn subscribe_frames(&self) -> watch::Receiver<FrameWatchPayload> {
        self.frame_tx.subscribe()
    }

    #[must_use]
    pub fn subscribe_errors(&self) -> watch::Receiver<ErrorWatchPayload> {
        self.error_tx.subscribe()
    }
}

impl Default for LiveFrameSink {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard for a backend-driven live capture stream.
///
/// Dropping this handle detaches its sink and stops the underlying OS capture stream
/// (such as macOS `SCStream`) when no other subscribers or active leases remain.
pub trait LiveStreamHandle: Send + Sync {}

/// Decision produced by [`FrameGate`] when evaluating an incoming or pending frame.
#[derive(Debug, Clone, PartialEq)]
pub enum FrameDecision {
    Emit(StreamFrame),
    DeferUntil(DateTime<Utc>),
    Skip,
    Error(RpcError),
}

/// Prepared frame that passed FPS throttling and change-gating, ready for optional off-thread
/// image encoding before committing to [`FrameGate`].
struct PreparedEmit {
    now: DateTime<Utc>,
    seq: u64,
    frame: Arc<dyn PushedFrame>,
    bounds: Rect,
    visual_delta: Option<u8>,
    fingerprint: String,
    format: ImageFormat,
    metadata_only: bool,
}

enum GatePlan {
    Encode(PreparedEmit),
    DeferUntil(DateTime<Utc>),
    Skip,
    Error(RpcError),
}

fn encode_prepared(prep: &PreparedEmit) -> Result<StreamFrame, RpcError> {
    let (hash, bytes_len, data_base64) = if prep.metadata_only {
        (prep.fingerprint.clone(), 0usize, None)
    } else {
        let bytes = prep.frame.encode(prep.format)?;
        let h = short_sha256(&bytes);
        let len = bytes.len();
        let b64 = BASE64.encode(&bytes);
        (h, len, Some(b64))
    };
    Ok(StreamFrame {
        seq: prep.seq,
        timestamp: prep.now,
        width: prep.frame.width(),
        height: prep.frame.height(),
        display_bounds: prep.bounds,
        mime_type: prep.format.mime_type().into(),
        hash,
        visual_delta: prep.visual_delta,
        bytes_len,
        data_base64,
    })
}

/// Deterministic per-subscriber FPS throttle and change-gating state machine.
///
/// Caps emission strictly at `max_fps` while retaining at most one pending trailing-edge frame
/// so the subscriber always converges to the final settled screen state after a burst.
pub struct FrameGate {
    max_fps: u8,
    min_delta: u8,
    format: ImageFormat,
    metadata_only: bool,
    seq: u64,
    last_emitted_at: Option<DateTime<Utc>>,
    last_sig: Option<[u8; 64]>,
    last_fingerprint: Option<String>,
    last_dims: Option<(u32, u32, Rect)>,
    pending: Option<Arc<dyn PushedFrame>>,
}

impl FrameGate {
    #[must_use]
    pub fn new(params: &StreamParams) -> Self {
        Self {
            max_fps: params.max_fps.max(1),
            min_delta: params.min_delta,
            format: params.format,
            metadata_only: params.metadata_only,
            seq: 0,
            last_emitted_at: None,
            last_sig: None,
            last_fingerprint: None,
            last_dims: None,
            pending: None,
        }
    }

    #[must_use]
    pub fn min_interval(&self) -> ChronoDuration {
        ChronoDuration::microseconds(1_000_000 / i64::from(self.max_fps.max(1)))
    }

    #[must_use]
    pub fn frames_emitted(&self) -> u64 {
        self.seq
    }

    #[must_use]
    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Process a freshly arrived frame at timestamp `now` synchronously (used by deterministic tests).
    pub fn on_frame(&mut self, now: DateTime<Utc>, frame: Arc<dyn PushedFrame>) -> FrameDecision {
        match self.plan_on_frame(now, frame) {
            GatePlan::Encode(prep) => match encode_prepared(&prep) {
                Ok(emitted) => {
                    self.commit_emitted(&prep);
                    FrameDecision::Emit(emitted)
                }
                Err(err) => FrameDecision::Error(err),
            },
            GatePlan::DeferUntil(t) => FrameDecision::DeferUntil(t),
            GatePlan::Skip => FrameDecision::Skip,
            GatePlan::Error(err) => FrameDecision::Error(err),
        }
    }

    /// Evaluate any pending trailing-edge frame at timestamp `now` synchronously.
    pub fn flush_pending(&mut self, now: DateTime<Utc>) -> FrameDecision {
        match self.plan_flush_pending(now) {
            GatePlan::Encode(prep) => match encode_prepared(&prep) {
                Ok(emitted) => {
                    self.commit_emitted(&prep);
                    FrameDecision::Emit(emitted)
                }
                Err(err) => FrameDecision::Error(err),
            },
            GatePlan::DeferUntil(t) => FrameDecision::DeferUntil(t),
            GatePlan::Skip => FrameDecision::Skip,
            GatePlan::Error(err) => FrameDecision::Error(err),
        }
    }

    fn plan_on_frame(&mut self, now: DateTime<Utc>, frame: Arc<dyn PushedFrame>) -> GatePlan {
        if let Some(last_at) = self.last_emitted_at {
            let next_allowed = last_at + self.min_interval();
            if now < next_allowed {
                self.pending = Some(frame);
                return GatePlan::DeferUntil(next_allowed);
            }
        }
        self.pending = None;
        self.prepare_emit(now, frame)
    }

    fn plan_flush_pending(&mut self, now: DateTime<Utc>) -> GatePlan {
        if self.pending.is_none() {
            return GatePlan::Skip;
        }
        if let Some(last_at) = self.last_emitted_at {
            let next_allowed = last_at + self.min_interval();
            if now < next_allowed {
                return GatePlan::DeferUntil(next_allowed);
            }
        }
        let Some(frame) = self.pending.take() else {
            return GatePlan::Skip;
        };
        self.prepare_emit(now, frame)
    }

    fn evaluate_change(&self, frame: &dyn PushedFrame) -> Option<Option<u8>> {
        if self.seq == 0 {
            return Some(None);
        }
        let curr_sig = frame.visual_sig();
        let computed_delta = match (self.last_sig, curr_sig) {
            (Some(prev), Some(curr)) => Some(max_visual_delta(&prev, &curr)),
            _ => None,
        };
        if self.min_delta == 0 {
            return Some(computed_delta);
        }

        let dims_changed = self.last_dims.is_none_or(|(w, h, b)| {
            let nb = frame.display_bounds();
            w != frame.width()
                || h != frame.height()
                || (b.x - nb.x).abs() > 0.5
                || (b.y - nb.y).abs() > 0.5
                || (b.width - nb.width).abs() > 0.5
                || (b.height - nb.height).abs() > 0.5
        });
        if dims_changed {
            return Some(computed_delta);
        }

        if let Some(delta) = computed_delta {
            return (delta >= self.min_delta).then_some(Some(delta));
        }

        let fp = frame.fingerprint();
        if self.last_fingerprint.as_deref() != Some(fp.as_str()) {
            Some(None)
        } else {
            None
        }
    }

    fn prepare_emit(&self, now: DateTime<Utc>, frame: Arc<dyn PushedFrame>) -> GatePlan {
        let bounds = frame.display_bounds();
        if !bounds.is_finite() {
            return GatePlan::Error(RpcError::new(
                ErrorCode::BackendError,
                "live stream frame reported non-finite bounds",
            ));
        }
        let Some(visual_delta) = self.evaluate_change(frame.as_ref()) else {
            return GatePlan::Skip;
        };
        let fingerprint = frame.fingerprint();
        GatePlan::Encode(PreparedEmit {
            now,
            seq: self.seq + 1,
            frame,
            bounds,
            visual_delta,
            fingerprint,
            format: self.format,
            metadata_only: self.metadata_only,
        })
    }

    fn commit_emitted(&mut self, prep: &PreparedEmit) {
        self.seq = prep.seq;
        self.last_emitted_at = Some(prep.now);
        self.last_sig = prep.frame.visual_sig();
        self.last_fingerprint = Some(prep.fingerprint.clone());
        self.last_dims = Some((prep.frame.width(), prep.frame.height(), prep.bounds));
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NativeFeedKey {
    output_name: Option<String>,
    frame_key: FrameKey,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PolledFeedKey {
    output_name: Option<String>,
    frame_key: FrameKey,
    format_tag: u8,
    focus_tag: u8,
}

impl PolledFeedKey {
    fn new(
        output_name: Option<String>,
        frame_key: FrameKey,
        format: ImageFormat,
        focus_mode: FocusMode,
    ) -> Self {
        let format_tag = match format {
            ImageFormat::Jpeg => 0,
            ImageFormat::Png => 1,
        };
        let focus_tag = match focus_mode {
            FocusMode::Auto => 0,
            FocusMode::Background => 1,
            FocusMode::Foreground => 2,
        };
        Self {
            output_name,
            frame_key,
            format_tag,
            focus_tag,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FeedSlotKey {
    Native(NativeFeedKey, u64),
    Polled(PolledFeedKey, u64),
}

struct PolledHandle {
    stop: Arc<AtomicBool>,
    max_fps: Arc<AtomicU8>,
}

impl Drop for PolledHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

enum FeedDriver {
    Native { _handle: Box<dyn LiveStreamHandle> },
    Polled(PolledHandle),
}

struct FeedEntry {
    feed_id: u64,
    sink: LiveFrameSink,
    driver: FeedDriver,
    subscriber_fps: HashMap<u64, u8>,
}

struct WindowWatcher {
    stop: Arc<AtomicBool>,
}

impl Drop for WindowWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

#[derive(Default)]
struct FeedRegistry {
    native: HashMap<NativeFeedKey, FeedEntry>,
    polled: HashMap<PolledFeedKey, FeedEntry>,
    watcher_subscribers: usize,
    watcher: Option<WindowWatcher>,
}

/// Broadcast hub managing live change-gated screen feeds and UI-state events for all connected
/// UDS and HTTP `/v1/stream` subscribers.
pub struct StreamHub {
    backend: Arc<dyn PlatformBackend>,
    clock: Arc<dyn Clock>,
    next_subscriber_id: AtomicU64,
    next_feed_id: AtomicU64,
    active_subscribers: AtomicUsize,
    ui_events_tx: broadcast::Sender<StreamEvent>,
    shutdown_tx: watch::Sender<bool>,
    registry: Mutex<FeedRegistry>,
}

impl StreamHub {
    #[must_use]
    pub fn new(backend: Arc<dyn PlatformBackend>, clock: Arc<dyn Clock>) -> Arc<Self> {
        let (ui_events_tx, _) = broadcast::channel(128);
        let (shutdown_tx, _) = watch::channel(false);
        Arc::new(Self {
            backend,
            clock,
            next_subscriber_id: AtomicU64::new(1),
            next_feed_id: AtomicU64::new(1),
            active_subscribers: AtomicUsize::new(0),
            ui_events_tx,
            shutdown_tx,
            registry: Mutex::new(FeedRegistry::default()),
        })
    }

    #[must_use]
    pub fn active_subscribers(&self) -> usize {
        self.active_subscribers.load(Ordering::Acquire)
    }

    /// Number of currently running target capture feeds (native push + fallback pollers).
    #[must_use]
    pub fn active_feed_count(&self) -> usize {
        let reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        reg.native.len() + reg.polled.len()
    }

    /// Whether the lightweight UI window-change watcher thread is currently active.
    #[must_use]
    pub fn is_window_watcher_active(&self) -> bool {
        let reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        reg.watcher.is_some()
    }

    /// Signal all active subscriptions to close cleanly (e.g. daemon shutdown).
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        let dropped = {
            let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
            let mut entries = Vec::new();
            entries.extend(reg.native.drain().map(|(_, v)| v));
            entries.extend(reg.polled.drain().map(|(_, v)| v));
            let watcher = reg.watcher.take();
            (entries, watcher)
        };
        drop(dropped);
    }

    /// Broadcast a `lease_changed` UI event to all subscribers with `include_events = true`.
    pub fn emit_lease_changed(
        &self,
        timestamp: DateTime<Utc>,
        active_lease: Option<LeaseInfo>,
        reason: impl Into<String>,
    ) {
        if self.ui_events_tx.receiver_count() == 0 {
            return;
        }
        let _ = self.ui_events_tx.send(StreamEvent::LeaseChanged {
            timestamp,
            active_lease,
            reason: reason.into(),
        });
    }

    /// Broadcast a `stopped_by_user` UI event to all subscribers with `include_events = true`.
    pub fn emit_stopped_by_user(
        &self,
        timestamp: DateTime<Utc>,
        session_id: Option<String>,
        reason: impl Into<String>,
    ) {
        if self.ui_events_tx.receiver_count() == 0 {
            return;
        }
        let _ = self.ui_events_tx.send(StreamEvent::StoppedByUser {
            timestamp,
            session_id,
            reason: reason.into(),
        });
    }

    /// Broadcast a `window_changed` UI event to all subscribers with `include_events = true`.
    pub fn emit_window_changed(
        &self,
        timestamp: DateTime<Utc>,
        app: Option<AppInfo>,
        window_id: Option<u32>,
        window_title: Option<String>,
        window_bounds: Option<Rect>,
    ) {
        if self.ui_events_tx.receiver_count() == 0 {
            return;
        }
        let _ = self.ui_events_tx.send(StreamEvent::WindowChanged {
            timestamp,
            app,
            window_id,
            window_title,
            window_bounds,
        });
    }

    /// Mark all live feeds scoped to `output_name` closed and stop any polled capture threads
    /// for that output so removed isolated outputs stop polling immediately and cannot be reused
    /// by future sessions that recreate the same output name.
    pub fn close_output_feeds(&self, output_name: &str, err: RpcError) {
        let reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        for (key, entry) in &reg.native {
            if key.output_name.as_deref() == Some(output_name) && !entry.sink.is_dead() {
                entry.sink.mark_closed(err.clone());
            }
        }
        for (key, entry) in &reg.polled {
            if key.output_name.as_deref() == Some(output_name) && !entry.sink.is_dead() {
                if let FeedDriver::Polled(ref poller) = entry.driver {
                    poller.stop.store(true, Ordering::Release);
                }
                entry.sink.mark_closed(err.clone());
            }
        }
    }

    /// Subscribe to live change-gated frames and optional UI events for `params`, inheriting
    /// the caller thread's active [`SessionOutput`] scope (if any).
    pub fn subscribe(
        self: &Arc<Self>,
        params: StreamParams,
    ) -> Result<StreamSubscription, RpcError> {
        self.subscribe_with_output(params, current_session_output())
    }

    /// Subscribe to live change-gated frames and optional UI events for `params`, explicitly
    /// scoped to `session_output` (or the shared physical display when `None`).
    pub fn subscribe_with_output(
        self: &Arc<Self>,
        params: StreamParams,
        session_output: Option<SessionOutput>,
    ) -> Result<StreamSubscription, RpcError> {
        params.validate()?;
        if *self.shutdown_tx.borrow() {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "desktopd stream hub is shutting down",
            ));
        }

        let subscriber_id = self.next_subscriber_id.fetch_add(1, Ordering::Relaxed);
        let output_name = session_output.as_ref().map(|o| o.name.clone());
        let frame_key = FrameKey::from_target(&params.target);
        let native_key = NativeFeedKey {
            output_name: output_name.clone(),
            frame_key: frame_key.clone(),
        };
        let polled_key =
            PolledFeedKey::new(output_name, frame_key, params.format, params.focus_mode);

        // Fast path: reuse a live, healthy feed for this target without touching FFI.
        // Dead native feeds (e.g. after an external SCStream stop or async start failure) are
        // never reused so re-subscribing immediately starts a fresh stream.
        let existing = {
            let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = reg.native.get_mut(&native_key)
                && !entry.sink.is_dead()
            {
                let fid = entry.feed_id;
                entry.subscriber_fps.insert(subscriber_id, params.max_fps);
                Some((
                    FeedSlotKey::Native(native_key.clone(), fid),
                    entry.sink.subscribe_frames(),
                    entry.sink.subscribe_errors(),
                ))
            } else if let Some(entry) = reg.polled.get_mut(&polled_key)
                && !entry.sink.is_dead()
            {
                let fid = entry.feed_id;
                entry.subscriber_fps.insert(subscriber_id, params.max_fps);
                if let FeedDriver::Polled(ref poller) = entry.driver {
                    poller.max_fps.fetch_max(params.max_fps, Ordering::Relaxed);
                }
                Some((
                    FeedSlotKey::Polled(polled_key.clone(), fid),
                    entry.sink.subscribe_frames(),
                    entry.sink.subscribe_errors(),
                ))
            } else {
                None
            }
        };

        let (feed_key, frame_rx, error_rx) = if let Some(found) = existing {
            found
        } else {
            // Start backend stream outside the registry lock so FFI never blocks other subscribers.
            let sink = LiveFrameSink::new();
            let native_handle = {
                let _output_scope = enter_session_output_scope(session_output.clone());
                self.backend
                    .start_live_stream(&params.target, params.max_fps, sink.clone())?
            };
            let feed_id = self.next_feed_id.fetch_add(1, Ordering::Relaxed);

            let (slot_key, driver) = if let Some(handle) = native_handle {
                (
                    FeedSlotKey::Native(native_key.clone(), feed_id),
                    FeedDriver::Native { _handle: handle },
                )
            } else {
                let poller = spawn_polled_feed(
                    Arc::clone(&self.backend),
                    session_output,
                    params.target.clone(),
                    params.format,
                    params.focus_mode,
                    params.max_fps,
                    sink.clone(),
                );
                (
                    FeedSlotKey::Polled(polled_key.clone(), feed_id),
                    FeedDriver::Polled(poller),
                )
            };

            let mut unused_driver: Option<FeedDriver> = None;
            let mut replaced_dead: Option<FeedEntry> = None;
            let result = {
                let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
                match &slot_key {
                    FeedSlotKey::Native(fk, _) => {
                        if let Some(entry) = reg.native.get_mut(fk)
                            && !entry.sink.is_dead()
                        {
                            let fid = entry.feed_id;
                            unused_driver = Some(driver);
                            entry.subscriber_fps.insert(subscriber_id, params.max_fps);
                            (
                                FeedSlotKey::Native(fk.clone(), fid),
                                entry.sink.subscribe_frames(),
                                entry.sink.subscribe_errors(),
                            )
                        } else {
                            let frx = sink.subscribe_frames();
                            let erx = sink.subscribe_errors();
                            let mut fps_map = HashMap::new();
                            fps_map.insert(subscriber_id, params.max_fps);
                            replaced_dead = reg.native.insert(
                                fk.clone(),
                                FeedEntry {
                                    feed_id,
                                    sink,
                                    driver,
                                    subscriber_fps: fps_map,
                                },
                            );
                            (slot_key, frx, erx)
                        }
                    }
                    FeedSlotKey::Polled(pk, _) => {
                        if let Some(entry) = reg.polled.get_mut(pk)
                            && !entry.sink.is_dead()
                        {
                            let fid = entry.feed_id;
                            unused_driver = Some(driver);
                            entry.subscriber_fps.insert(subscriber_id, params.max_fps);
                            if let FeedDriver::Polled(ref p) = entry.driver {
                                p.max_fps.fetch_max(params.max_fps, Ordering::Relaxed);
                            }
                            (
                                FeedSlotKey::Polled(pk.clone(), fid),
                                entry.sink.subscribe_frames(),
                                entry.sink.subscribe_errors(),
                            )
                        } else {
                            let frx = sink.subscribe_frames();
                            let erx = sink.subscribe_errors();
                            let mut fps_map = HashMap::new();
                            fps_map.insert(subscriber_id, params.max_fps);
                            replaced_dead = reg.polled.insert(
                                pk.clone(),
                                FeedEntry {
                                    feed_id,
                                    sink,
                                    driver,
                                    subscriber_fps: fps_map,
                                },
                            );
                            (slot_key, frx, erx)
                        }
                    }
                }
            };
            drop(unused_driver);
            drop(replaced_dead);
            result
        };

        let ui_events_rx = if params.include_events {
            let ui_rx = self.ui_events_tx.subscribe();
            let needs_watcher = {
                let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
                reg.watcher_subscribers += 1;
                reg.watcher.is_none()
            };
            if needs_watcher {
                // Capture the initial focused window synchronously before returning from
                // `subscribe()` so immediate post-subscribe focus changes are never missed.
                // WindowWatcher observes the global desktop on its own unscoped thread, so
                // capture the baseline unscoped to match it even when an isolated session
                // happens to be the first subscriber.
                let initial = {
                    let _unscoped = enter_session_output_scope(None);
                    observe_focused_window(self.backend.as_ref())
                };
                let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
                if reg.watcher.is_none() && reg.watcher_subscribers > 0 {
                    reg.watcher = Some(spawn_window_watcher(
                        Arc::clone(&self.backend),
                        Arc::clone(&self.clock),
                        self.ui_events_tx.clone(),
                        initial,
                    ));
                }
            }
            Some(ui_rx)
        } else {
            None
        };

        self.active_subscribers.fetch_add(1, Ordering::AcqRel);
        // Seed `last_seen_error_seq` from the current watch value so newly attached subscribers
        // never replay historical transient errors from before they subscribed.
        let initial_error_seq = error_rx.borrow().as_ref().map_or(0, |(seq, _)| *seq);
        let heartbeat_interval = params
            .effective_heartbeat_ms()
            .map(StdDuration::from_millis);
        let gate = FrameGate::new(&params);

        Ok(StreamSubscription {
            subscriber_id,
            hub: Arc::clone(self),
            params,
            feed_key,
            frame_rx,
            error_rx,
            ui_events_rx,
            shutdown_rx: self.shutdown_tx.subscribe(),
            gate,
            last_seen_frame_seq: 0,
            last_seen_error_seq: initial_error_seq,
            pending_deadline: None,
            heartbeat_interval,
            next_heartbeat: heartbeat_interval.map(|d| tokio::time::Instant::now() + d),
        })
    }

    fn unsubscribe(&self, subscriber_id: u64, feed_key: &FeedSlotKey, included_events: bool) {
        self.active_subscribers.fetch_sub(1, Ordering::AcqRel);
        let dropped: (Option<FeedEntry>, Option<WindowWatcher>) = {
            let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
            let removed_feed = match feed_key {
                FeedSlotKey::Native(fk, fid) => {
                    let should_remove = reg.native.get_mut(fk).is_some_and(|entry| {
                        if entry.feed_id != *fid {
                            return false;
                        }
                        entry.subscriber_fps.remove(&subscriber_id);
                        entry.subscriber_fps.is_empty()
                    });
                    if should_remove {
                        reg.native.remove(fk)
                    } else {
                        None
                    }
                }
                FeedSlotKey::Polled(pk, fid) => {
                    let should_remove = reg.polled.get_mut(pk).is_some_and(|entry| {
                        if entry.feed_id != *fid {
                            return false;
                        }
                        entry.subscriber_fps.remove(&subscriber_id);
                        if let FeedDriver::Polled(ref poller) = entry.driver {
                            let new_max = entry.subscriber_fps.values().copied().max().unwrap_or(1);
                            poller.max_fps.store(new_max, Ordering::Relaxed);
                        }
                        entry.subscriber_fps.is_empty()
                    });
                    if should_remove {
                        reg.polled.remove(pk)
                    } else {
                        None
                    }
                }
            };

            let removed_watcher = if included_events {
                reg.watcher_subscribers = reg.watcher_subscribers.saturating_sub(1);
                if reg.watcher_subscribers == 0 {
                    reg.watcher.take()
                } else {
                    None
                }
            } else {
                None
            };
            (removed_feed, removed_watcher)
        };
        // Drop backend stream handle / poller / watcher outside the registry lock.
        drop(dropped);
    }
}

/// Active subscription handle yielding change-gated [`StreamEvent`]s asynchronously.
///
/// Dropping this handle immediately unsubscribes and stops the underlying OS capture stream
/// when no other subscribers remain.
pub struct StreamSubscription {
    subscriber_id: u64,
    hub: Arc<StreamHub>,
    params: StreamParams,
    feed_key: FeedSlotKey,
    frame_rx: watch::Receiver<FrameWatchPayload>,
    error_rx: watch::Receiver<ErrorWatchPayload>,
    ui_events_rx: Option<broadcast::Receiver<StreamEvent>>,
    shutdown_rx: watch::Receiver<bool>,
    gate: FrameGate,
    last_seen_frame_seq: u64,
    last_seen_error_seq: u64,
    pending_deadline: Option<tokio::time::Instant>,
    heartbeat_interval: Option<StdDuration>,
    next_heartbeat: Option<tokio::time::Instant>,
}

impl StreamSubscription {
    #[must_use]
    pub fn subscriber_id(&self) -> u64 {
        self.subscriber_id
    }

    #[must_use]
    pub fn params(&self) -> &StreamParams {
        &self.params
    }

    async fn apply_gate_plan(&mut self, plan: GatePlan) -> Option<StreamEvent> {
        match plan {
            GatePlan::Encode(prep) => {
                // Offload JPEG/PNG encoding, SHA-256, and Base64 onto Tokio's blocking pool so
                // high-FPS image encoding never stalls async RPC/stream worker threads.
                let res = if prep.metadata_only {
                    encode_prepared(&prep)
                } else {
                    let frame = Arc::clone(&prep.frame);
                    let format = prep.format;
                    let seq = prep.seq;
                    let now = prep.now;
                    let bounds = prep.bounds;
                    let visual_delta = prep.visual_delta;
                    let fingerprint = prep.fingerprint.clone();
                    match tokio::task::spawn_blocking(move || {
                        encode_prepared(&PreparedEmit {
                            now,
                            seq,
                            frame,
                            bounds,
                            visual_delta,
                            fingerprint,
                            format,
                            metadata_only: false,
                        })
                    })
                    .await
                    {
                        Ok(r) => r,
                        Err(join_err) => Err(RpcError::new(
                            ErrorCode::Internal,
                            format!("frame encode worker panicked: {join_err}"),
                        )),
                    }
                };
                match res {
                    Ok(frame) => {
                        self.gate.commit_emitted(&prep);
                        self.pending_deadline = None;
                        self.reset_heartbeat();
                        Some(StreamEvent::Frame(frame))
                    }
                    Err(error) => {
                        self.reset_heartbeat();
                        Some(StreamEvent::Error {
                            timestamp: self.hub.clock.now(),
                            error,
                        })
                    }
                }
            }
            GatePlan::DeferUntil(target_utc) => {
                let now = self.hub.clock.now();
                let delay = (target_utc - now)
                    .to_std()
                    .unwrap_or(StdDuration::from_millis(1));
                self.pending_deadline = Some(tokio::time::Instant::now() + delay);
                None
            }
            GatePlan::Skip => None,
            GatePlan::Error(error) => {
                self.reset_heartbeat();
                Some(StreamEvent::Error {
                    timestamp: self.hub.clock.now(),
                    error,
                })
            }
        }
    }

    fn reset_heartbeat(&mut self) {
        if let Some(interval) = self.heartbeat_interval {
            self.next_heartbeat = Some(tokio::time::Instant::now() + interval);
        }
    }

    /// Receive the next [`StreamEvent`], or `None` if the hub shut down cleanly.
    pub async fn recv(&mut self) -> Option<StreamEvent> {
        loop {
            if *self.shutdown_rx.borrow() {
                return None;
            }

            // Deliver any frame already present before the first `changed()` wait (e.g. warm SCStream).
            let unseen_frame = {
                let borrowed = self.frame_rx.borrow();
                if borrowed.0 > self.last_seen_frame_seq {
                    borrowed.1.as_ref().map(|f| (borrowed.0, Arc::clone(f)))
                } else {
                    None
                }
            };
            if let Some((seq, frame)) = unseen_frame {
                self.last_seen_frame_seq = seq;
                let now = self.hub.clock.now();
                let plan = self.gate.plan_on_frame(now, frame);
                if let Some(ev) = self.apply_gate_plan(plan).await {
                    return Some(ev);
                }
                continue;
            }

            let unseen_err = {
                let borrowed = self.error_rx.borrow();
                borrowed
                    .as_ref()
                    .filter(|(seq, _)| *seq > self.last_seen_error_seq)
                    .cloned()
            };
            if let Some((seq, error)) = unseen_err {
                self.last_seen_error_seq = seq;
                self.reset_heartbeat();
                return Some(StreamEvent::Error {
                    timestamp: self.hub.clock.now(),
                    error,
                });
            }

            let pending_deadline = self.pending_deadline;
            let next_heartbeat = self.next_heartbeat;

            tokio::select! {
                biased;

                changed = self.shutdown_rx.changed() => {
                    if changed.is_err() || *self.shutdown_rx.borrow() {
                        return None;
                    }
                }

                ev = async {
                    match self.ui_events_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => {
                    match ev {
                        Ok(event) => {
                            self.reset_heartbeat();
                            return Some(event);
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => {
                            self.ui_events_rx = None;
                        }
                    }
                }

                _ = async {
                    match pending_deadline {
                        Some(dl) => tokio::time::sleep_until(dl).await,
                        None => std::future::pending().await,
                    }
                } => {
                    self.pending_deadline = None;
                    let now = self.hub.clock.now();
                    let plan = self.gate.plan_flush_pending(now);
                    if let Some(ev) = self.apply_gate_plan(plan).await {
                        return Some(ev);
                    }
                }

                res = self.frame_rx.changed() => {
                    if res.is_err() {
                        return None;
                    }
                    let latest = {
                        let borrowed = self.frame_rx.borrow_and_update();
                        borrowed.1.as_ref().map(|f| (borrowed.0, Arc::clone(f)))
                    };
                    if let Some((seq, frame)) = latest
                        && seq > self.last_seen_frame_seq
                    {
                        self.last_seen_frame_seq = seq;
                        let now = self.hub.clock.now();
                        let plan = self.gate.plan_on_frame(now, frame);
                        if let Some(ev) = self.apply_gate_plan(plan).await {
                            return Some(ev);
                        }
                    }
                }

                res = self.error_rx.changed() => {
                    if res.is_err() {
                        return None;
                    }
                    let latest_err = {
                        let borrowed = self.error_rx.borrow_and_update();
                        borrowed.clone()
                    };
                    if let Some((seq, error)) = latest_err
                        && seq > self.last_seen_error_seq
                    {
                        self.last_seen_error_seq = seq;
                        self.reset_heartbeat();
                        return Some(StreamEvent::Error {
                            timestamp: self.hub.clock.now(),
                            error,
                        });
                    }
                }

                _ = async {
                    match next_heartbeat {
                        Some(dl) => tokio::time::sleep_until(dl).await,
                        None => std::future::pending().await,
                    }
                } => {
                    self.reset_heartbeat();
                    return Some(StreamEvent::Heartbeat {
                        timestamp: self.hub.clock.now(),
                        active_subscribers: self.hub.active_subscribers(),
                        frames_emitted: self.gate.frames_emitted(),
                    });
                }
            }
        }
    }
}

impl Drop for StreamSubscription {
    fn drop(&mut self) {
        self.hub.unsubscribe(
            self.subscriber_id,
            &self.feed_key,
            self.params.include_events,
        );
    }
}

fn spawn_polled_feed(
    backend: Arc<dyn PlatformBackend>,
    session_output: Option<SessionOutput>,
    target: ScreenshotTarget,
    format: ImageFormat,
    focus_mode: FocusMode,
    initial_max_fps: u8,
    sink: LiveFrameSink,
) -> PolledHandle {
    let stop = Arc::new(AtomicBool::new(false));
    let max_fps = Arc::new(AtomicU8::new(initial_max_fps.max(1)));
    let stop_thread = Arc::clone(&stop);
    let fps_thread = Arc::clone(&max_fps);

    let _ = std::thread::Builder::new()
        .name("desktop-stream-poller".into())
        .spawn(move || {
            let _output_scope = enter_session_output_scope(session_output);
            let mut last_err_msg: Option<String> = None;
            while !stop_thread.load(Ordering::Acquire) {
                let iter_start = std::time::Instant::now();
                match backend.capture(&target, format, &[], focus_mode, None) {
                    Ok(raw) => {
                        last_err_msg = None;
                        sink.push(Arc::new(RawScreenshotPushedFrame::new(raw, format)));
                    }
                    Err(err) => {
                        if last_err_msg.as_deref() != Some(err.message.as_str()) {
                            last_err_msg = Some(err.message.clone());
                            sink.notify_error(err);
                        }
                        sleep_interruptible(StdDuration::from_millis(250), &stop_thread);
                        continue;
                    }
                }
                let fps = fps_thread.load(Ordering::Relaxed).max(1);
                let target_interval = StdDuration::from_micros(1_000_000 / u64::from(fps));
                let elapsed = iter_start.elapsed();
                if let Some(rem) = target_interval.checked_sub(elapsed) {
                    sleep_interruptible(rem, &stop_thread);
                }
            }
        });

    PolledHandle { stop, max_fps }
}

#[derive(Debug, Clone, PartialEq)]
struct ObservedWindow {
    app: Option<AppInfo>,
    window_id: Option<u32>,
    window_title: Option<String>,
    window_bounds: Option<Rect>,
}

impl ObservedWindow {
    fn identity_changed(&self, other: &Self) -> bool {
        let app_key = |a: &Option<AppInfo>| a.as_ref().map(AppInfo::canonical_key);
        app_key(&self.app) != app_key(&other.app)
            || self.window_id != other.window_id
            || self.window_title != other.window_title
    }
}

fn observe_focused_window(backend: &dyn PlatformBackend) -> ObservedWindow {
    let focused_app = backend.focused_app().ok().flatten();
    let wins = backend.windows(None).ok().unwrap_or_default();
    let focused_win = wins.iter().find(|w| w.focused).or_else(|| {
        focused_app.as_ref().and_then(|app| {
            wins.iter().find(|w| {
                (app.pid.is_some() && w.app.pid == app.pid)
                    || w.app.canonical_key() == app.canonical_key()
            })
        })
    });

    let app = focused_app.or_else(|| focused_win.map(|w| w.app.clone()));
    ObservedWindow {
        app,
        window_id: focused_win.map(|w| w.id),
        window_title: focused_win.map(|w| w.title.clone()),
        window_bounds: focused_win.and_then(|w| w.bounds.is_finite().then_some(w.bounds)),
    }
}

fn spawn_window_watcher(
    backend: Arc<dyn PlatformBackend>,
    clock: Arc<dyn Clock>,
    tx: broadcast::Sender<StreamEvent>,
    initial: ObservedWindow,
) -> WindowWatcher {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);

    let _ = std::thread::Builder::new()
        .name("desktop-window-watcher".into())
        .spawn(move || {
            let mut last = initial;
            while !stop_thread.load(Ordering::Acquire) {
                let pid = last.app.as_ref().and_then(|a| a.pid);
                backend.wait_for_ui_event(pid, StdDuration::from_millis(120));
                if stop_thread.load(Ordering::Acquire) {
                    break;
                }
                let current = observe_focused_window(backend.as_ref());
                if current.identity_changed(&last) {
                    let _ = tx.send(StreamEvent::WindowChanged {
                        timestamp: clock.now(),
                        app: current.app.clone(),
                        window_id: current.window_id,
                        window_title: current.window_title.clone(),
                        window_bounds: current.window_bounds,
                    });
                    last = current;
                }
            }
        });

    WindowWatcher { stop }
}

fn sleep_interruptible(duration: StdDuration, stop: &AtomicBool) {
    let deadline = std::time::Instant::now() + duration;
    while !stop.load(Ordering::Acquire) {
        let now = std::time::Instant::now();
        if now >= deadline {
            break;
        }
        let slice = deadline
            .saturating_duration_since(now)
            .min(StdDuration::from_millis(20));
        std::thread::sleep(slice);
    }
}

fn short_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{MockClock, SystemClock};
    use crate::frame_ring::visual_signature_from_pixels;
    use crate::mock::MockBackend;

    struct CountingFrame {
        width: u32,
        height: u32,
        bounds: Rect,
        sig: Option<[u8; 64]>,
        tag: String,
        encode_calls: Arc<AtomicUsize>,
    }

    impl CountingFrame {
        fn solid(luma: u8, tag: &str, encode_calls: Arc<AtomicUsize>) -> Arc<dyn PushedFrame> {
            let w = 64usize;
            let h = 64usize;
            let px = [luma, luma, luma, 255].repeat(w * h);
            let sig = visual_signature_from_pixels(&px, w, h, w * 4, false);
            Arc::new(Self {
                width: w as u32,
                height: h as u32,
                bounds: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 64.0,
                    height: 64.0,
                },
                sig,
                tag: tag.into(),
                encode_calls,
            })
        }
    }

    impl PushedFrame for CountingFrame {
        fn width(&self) -> u32 {
            self.width
        }

        fn height(&self) -> u32 {
            self.height
        }

        fn display_bounds(&self) -> Rect {
            self.bounds
        }

        fn visual_sig(&self) -> Option<[u8; 64]> {
            self.sig
        }

        fn fingerprint(&self) -> String {
            short_sha256(self.tag.as_bytes())
        }

        fn encode(&self, _format: ImageFormat) -> Result<Vec<u8>, RpcError> {
            self.encode_calls.fetch_add(1, Ordering::AcqRel);
            Ok(format!("img:{}", self.tag).into_bytes())
        }
    }

    #[test]
    fn frame_gate_filters_small_jitter_and_skips_encoding_for_unchanged_or_metadata_only() {
        let t0 = DateTime::parse_from_rfc3339("2026-12-22T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let encodes = Arc::new(AtomicUsize::new(0));
        let mut gate = FrameGate::new(&StreamParams {
            max_fps: 10,
            min_delta: 6,
            metadata_only: false,
            ..StreamParams::default()
        });

        // First frame always emits.
        let f1 = CountingFrame::solid(100, "f1", Arc::clone(&encodes));
        match gate.on_frame(t0, f1) {
            FrameDecision::Emit(ev) => {
                assert_eq!(ev.seq, 1);
                assert_eq!(ev.visual_delta, None);
                assert!(ev.data_base64.is_some());
                assert!(ev.bytes_len > 0);
            }
            other => panic!("expected Emit, got {other:?}"),
        }
        assert_eq!(encodes.load(Ordering::Acquire), 1);

        // Jitter below min_delta (delta = 3 < 6) is skipped WITHOUT encoding!
        let f_jitter = CountingFrame::solid(103, "jitter", Arc::clone(&encodes));
        assert_eq!(
            gate.on_frame(t0 + ChronoDuration::milliseconds(200), f_jitter),
            FrameDecision::Skip
        );
        assert_eq!(
            encodes.load(Ordering::Acquire),
            1,
            "unchanged frame must not trigger image encoding"
        );

        // Real change (delta = 40 >= 6) emits with visual_delta = Some(40).
        let f_changed = CountingFrame::solid(140, "changed", Arc::clone(&encodes));
        match gate.on_frame(t0 + ChronoDuration::milliseconds(400), f_changed) {
            FrameDecision::Emit(ev) => {
                assert_eq!(ev.seq, 2);
                assert_eq!(ev.visual_delta, Some(40));
            }
            other => panic!("expected Emit, got {other:?}"),
        }
        assert_eq!(encodes.load(Ordering::Acquire), 2);

        // metadata_only never calls encode().
        let meta_encodes = Arc::new(AtomicUsize::new(0));
        let mut meta_gate = FrameGate::new(&StreamParams {
            max_fps: 5,
            min_delta: 6,
            metadata_only: true,
            ..StreamParams::default()
        });
        let m1 = CountingFrame::solid(50, "m1", Arc::clone(&meta_encodes));
        match meta_gate.on_frame(t0, m1) {
            FrameDecision::Emit(ev) => {
                assert_eq!(ev.bytes_len, 0);
                assert!(ev.data_base64.is_none());
                assert!(!ev.hash.is_empty());
            }
            other => panic!("expected Emit, got {other:?}"),
        }
        assert_eq!(meta_encodes.load(Ordering::Acquire), 0);
    }

    #[test]
    fn frame_gate_caps_fps_and_flushes_trailing_settled_frame() {
        let t0 = DateTime::parse_from_rfc3339("2026-12-22T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let encodes = Arc::new(AtomicUsize::new(0));
        // 2 FPS => 500 ms minimum interval between emitted frames.
        let mut gate = FrameGate::new(&StreamParams {
            max_fps: 2,
            min_delta: 6,
            ..StreamParams::default()
        });

        assert!(matches!(
            gate.on_frame(t0, CountingFrame::solid(20, "a", Arc::clone(&encodes))),
            FrameDecision::Emit(_)
        ));

        // Burst of changes at +100ms and +250ms: both deferred, only latest retained.
        let d1 = gate.on_frame(
            t0 + ChronoDuration::milliseconds(100),
            CountingFrame::solid(80, "b", Arc::clone(&encodes)),
        );
        assert_eq!(
            d1,
            FrameDecision::DeferUntil(t0 + ChronoDuration::milliseconds(500))
        );
        let d2 = gate.on_frame(
            t0 + ChronoDuration::milliseconds(250),
            CountingFrame::solid(200, "c", Arc::clone(&encodes)),
        );
        assert_eq!(
            d2,
            FrameDecision::DeferUntil(t0 + ChronoDuration::milliseconds(500))
        );
        assert!(gate.has_pending());
        assert_eq!(encodes.load(Ordering::Acquire), 1);

        // Flush before deadline stays deferred.
        assert_eq!(
            gate.flush_pending(t0 + ChronoDuration::milliseconds(400)),
            FrameDecision::DeferUntil(t0 + ChronoDuration::milliseconds(500))
        );

        // Flush at +500ms emits the latest settled frame ("c", luma 200 vs 20 -> delta 180).
        match gate.flush_pending(t0 + ChronoDuration::milliseconds(500)) {
            FrameDecision::Emit(ev) => {
                assert_eq!(ev.seq, 2);
                assert_eq!(ev.visual_delta, Some(180));
            }
            other => panic!("expected trailing Emit, got {other:?}"),
        }
        assert!(!gate.has_pending());
        assert_eq!(encodes.load(Ordering::Acquire), 2);
    }

    #[tokio::test]
    async fn stream_hub_push_fanout_and_disconnect_cleanup() {
        let clock = Arc::new(MockClock::new(Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().use_push_stream = true;

        let hub = StreamHub::new(backend.clone(), clock.clone());
        assert_eq!(hub.active_subscribers(), 0);
        assert_eq!(hub.active_feed_count(), 0);

        let params = StreamParams {
            max_fps: 10,
            min_delta: 6,
            include_events: true,
            heartbeat_ms: Some(0),
            ..StreamParams::default()
        };
        let mut sub1 = hub.subscribe(params.clone()).unwrap();
        let mut sub2 = hub.subscribe(params).unwrap();

        // Both subscribers share ONE native push feed!
        assert_eq!(hub.active_subscribers(), 2);
        assert_eq!(hub.active_feed_count(), 1);
        assert!(hub.is_window_watcher_active());
        assert_eq!(backend.state.lock().unwrap().live_stream_starts, 1);
        assert_eq!(backend.state.lock().unwrap().active_live_streams, 1);

        // Push a frame -> both subscribers receive seq 1.
        backend.push_live_frame(RawScreenshot {
            width: 64,
            height: 64,
            display_bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 64.0,
                height: 64.0,
            },
            mime_type: "image/jpeg".into(),
            bytes: b"frame-1".to_vec(),
            visual_sig: Some([30u8; 64]),
        });
        let ev1 = tokio::time::timeout(StdDuration::from_secs(1), sub1.recv())
            .await
            .unwrap()
            .unwrap();
        let ev2 = tokio::time::timeout(StdDuration::from_secs(1), sub2.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(ev1, StreamEvent::Frame(ref f) if f.seq == 1));
        assert!(matches!(ev2, StreamEvent::Frame(ref f) if f.seq == 1));

        // Drop sub1 -> feed stays alive for sub2.
        drop(sub1);
        assert_eq!(hub.active_subscribers(), 1);
        assert_eq!(hub.active_feed_count(), 1);
        assert_eq!(backend.state.lock().unwrap().active_live_streams, 1);

        // Drop sub2 -> feed and window watcher stop immediately!
        drop(sub2);
        assert_eq!(hub.active_subscribers(), 0);
        assert_eq!(hub.active_feed_count(), 0);
        assert!(!hub.is_window_watcher_active());
        assert_eq!(backend.state.lock().unwrap().active_live_streams, 0);
        assert_eq!(backend.state.lock().unwrap().live_stream_stops, 1);
    }

    #[tokio::test]
    async fn stream_hub_emits_window_changed_and_heartbeat() {
        let backend = Arc::new(MockBackend::new());
        backend.state.lock().unwrap().use_push_stream = true;
        let hub = StreamHub::new(backend.clone(), Arc::new(SystemClock));

        let mut sub = hub
            .subscribe(StreamParams {
                max_fps: 5,
                include_events: true,
                heartbeat_ms: Some(60),
                ..StreamParams::default()
            })
            .unwrap();

        // Trigger a focused app change in MockBackend.
        backend.state.lock().unwrap().focused = Some(AppInfo {
            name: "Safari".into(),
            bundle_id: Some("com.apple.Safari".into()),
            pid: Some(5555),
            path: None,
            running: true,
        });

        let mut saw_window_changed = false;
        let mut saw_heartbeat = false;
        let deadline = tokio::time::Instant::now() + StdDuration::from_secs(2);
        while (!saw_window_changed || !saw_heartbeat) && tokio::time::Instant::now() < deadline {
            if let Ok(Some(ev)) =
                tokio::time::timeout(StdDuration::from_millis(400), sub.recv()).await
            {
                match ev {
                    StreamEvent::WindowChanged { app, .. }
                        if app.as_ref().is_some_and(|a| a.name == "Safari") =>
                    {
                        saw_window_changed = true;
                    }
                    StreamEvent::Heartbeat {
                        active_subscribers, ..
                    } => {
                        assert_eq!(active_subscribers, 1);
                        saw_heartbeat = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(
            saw_window_changed,
            "expected WindowChanged event for Safari"
        );
        assert!(saw_heartbeat, "expected Heartbeat event");
    }

    #[tokio::test]
    async fn dead_native_feed_is_replaced_without_replaying_stale_errors_or_clobbering_new_feed() {
        let clock = Arc::new(MockClock::new(Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().use_push_stream = true;
        let hub = StreamHub::new(backend.clone(), clock.clone());

        let params = StreamParams {
            max_fps: 10,
            include_events: false,
            heartbeat_ms: Some(0),
            ..StreamParams::default()
        };
        let mut sub1 = hub.subscribe(params.clone()).unwrap();
        assert_eq!(backend.state.lock().unwrap().live_stream_starts, 1);

        // Simulate external SCStream stop on feed #1.
        backend.close_live_streams(RpcError::new(
            ErrorCode::BackendError,
            "SCStream stopped externally",
        ));
        let err_ev = tokio::time::timeout(StdDuration::from_secs(1), sub1.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(err_ev, StreamEvent::Error { .. }));

        // Sub2 re-subscribes while dead sub1 is still open -> must start feed #2, NOT reuse dead feed #1!
        let mut sub2 = hub.subscribe(params).unwrap();
        assert_eq!(backend.state.lock().unwrap().live_stream_starts, 2);

        // Dropping dead sub1 must NOT tear down sub2's fresh feed #2!
        drop(sub1);
        assert_eq!(hub.active_subscribers(), 1);
        assert_eq!(hub.active_feed_count(), 1);
        assert_eq!(backend.state.lock().unwrap().active_live_streams, 1);

        // Pushing a frame reaches sub2 with zero stale error replay.
        backend.push_live_frame(RawScreenshot {
            width: 64,
            height: 64,
            display_bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 64.0,
                height: 64.0,
            },
            mime_type: "image/jpeg".into(),
            bytes: b"recovered".to_vec(),
            visual_sig: Some([120u8; 64]),
        });
        let ev2 = tokio::time::timeout(StdDuration::from_secs(1), sub2.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(ev2, StreamEvent::Frame(ref f) if f.seq == 1),
            "expected recovered Frame #1 without stale error replay, got {ev2:?}"
        );
    }

    #[tokio::test]
    async fn stream_hub_separates_polled_feeds_by_output_name_and_captures_inside_session_output_scope()
     {
        let backend = Arc::new(MockBackend::new());
        backend.state.lock().unwrap().supports_isolated_outputs = true;
        let out_a = backend
            .create_session_output("sess-a", Some("AD-worker-a"))
            .unwrap();
        let out_b = backend
            .create_session_output("sess-b", Some("AD-worker-b"))
            .unwrap();

        let hub = StreamHub::new(backend.clone(), Arc::new(SystemClock));
        let params = StreamParams {
            max_fps: 10,
            include_events: false,
            heartbeat_ms: Some(0),
            ..StreamParams::default()
        };

        let mut sub_phys = hub.subscribe_with_output(params.clone(), None).unwrap();
        let mut sub_a1 = hub
            .subscribe_with_output(params.clone(), Some(out_a.clone()))
            .unwrap();
        let mut sub_a2 = hub
            .subscribe_with_output(params.clone(), Some(out_a.clone()))
            .unwrap();
        let mut sub_b = hub
            .subscribe_with_output(params.clone(), Some(out_b.clone()))
            .unwrap();

        // Physical, AD-worker-a (shared by sub_a1 + sub_a2), and AD-worker-b must have 3 separate feeds.
        assert_eq!(hub.active_subscribers(), 4);
        assert_eq!(hub.active_feed_count(), 3);

        let decode_frame = |ev: StreamEvent| match ev {
            StreamEvent::Frame(f) => {
                let raw = BASE64
                    .decode(f.data_base64.expect("frame must include base64"))
                    .unwrap();
                (raw, f.display_bounds)
            }
            other => panic!("expected Frame event, got {other:?}"),
        };

        let (phys_bytes, phys_bounds) = decode_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_phys.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        let (a1_bytes, a1_bounds) = decode_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_a1.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        let (a2_bytes, a2_bounds) = decode_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_a2.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        let (b_bytes, b_bounds) = decode_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_b.recv())
                .await
                .unwrap()
                .unwrap(),
        );

        assert_eq!(phys_bytes, b"mock-jpeg-v1");
        assert_eq!(phys_bounds.x, 0.0);
        assert_eq!(a1_bytes, b"mock-isolated-jpeg:AD-worker-a");
        assert_eq!(a2_bytes, b"mock-isolated-jpeg:AD-worker-a");
        assert_eq!(a1_bounds, out_a.bounds.unwrap());
        assert_eq!(a2_bounds, out_a.bounds.unwrap());
        assert_eq!(b_bytes, b"mock-isolated-jpeg:AD-worker-b");
        assert_eq!(b_bounds, out_b.bounds.unwrap());
        assert_ne!(a1_bounds.x, b_bounds.x);

        // Closing AD-worker-a feeds notifies its subscribers with Error without disrupting sibling feeds.
        hub.close_output_feeds(
            "AD-worker-a",
            RpcError::new(ErrorCode::NotFound, "AD-worker-a removed"),
        );
        let err_a1 = tokio::time::timeout(StdDuration::from_secs(1), sub_a1.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            err_a1,
            StreamEvent::Error { ref error, .. } if error.code == ErrorCode::NotFound
        ));

        // Re-subscribing after recreating AD-worker-a starts a fresh healthy feed without reusing the closed one.
        let mut sub_a_fresh = hub
            .subscribe_with_output(params, Some(out_a.clone()))
            .unwrap();
        let (fresh_bytes, fresh_bounds) = decode_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_a_fresh.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        assert_eq!(fresh_bytes, b"mock-isolated-jpeg:AD-worker-a");
        assert_eq!(fresh_bounds, out_a.bounds.unwrap());

        drop(sub_a1);
        drop(sub_a2);
        drop(sub_a_fresh);
        drop(sub_b);
        drop(sub_phys);
        assert_eq!(hub.active_subscribers(), 0);
        assert_eq!(hub.active_feed_count(), 0);
    }

    #[tokio::test]
    async fn stream_hub_separates_native_push_feeds_by_output_name() {
        let clock = Arc::new(MockClock::new(Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        {
            let mut st = backend.state.lock().unwrap();
            st.use_push_stream = true;
            st.supports_isolated_outputs = true;
        }
        let out_a = backend
            .create_session_output("sess-a", Some("AD-push-a"))
            .unwrap();
        let out_b = backend
            .create_session_output("sess-b", Some("AD-push-b"))
            .unwrap();

        let hub = StreamHub::new(backend.clone(), clock);
        let params = StreamParams {
            max_fps: 10,
            include_events: false,
            heartbeat_ms: Some(0),
            ..StreamParams::default()
        };

        let sub_phys = hub.subscribe_with_output(params.clone(), None).unwrap();
        let sub_a1 = hub
            .subscribe_with_output(params.clone(), Some(out_a.clone()))
            .unwrap();
        let sub_a2 = hub
            .subscribe_with_output(params.clone(), Some(out_a))
            .unwrap();
        let sub_b = hub.subscribe_with_output(params, Some(out_b)).unwrap();

        assert_eq!(hub.active_subscribers(), 4);
        assert_eq!(hub.active_feed_count(), 3);
        assert_eq!(backend.state.lock().unwrap().live_stream_starts, 3);
        assert_eq!(backend.state.lock().unwrap().active_live_streams, 3);

        drop(sub_a1);
        assert_eq!(hub.active_feed_count(), 3);
        drop(sub_a2);
        assert_eq!(hub.active_feed_count(), 2);
        drop(sub_b);
        assert_eq!(hub.active_feed_count(), 1);
        drop(sub_phys);
        assert_eq!(hub.active_feed_count(), 0);
        assert_eq!(backend.state.lock().unwrap().active_live_streams, 0);
    }
}
