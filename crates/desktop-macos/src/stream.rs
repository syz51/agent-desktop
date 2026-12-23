use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use block2::RcBlock;
use desktop_core::{LiveFrameSink, LiveStreamHandle, PushedFrame, visual_signature_from_pixels};
use desktop_proto::{DisplayInfo, ErrorCode, ImageFormat, Rect, RpcError, fit_screenshot_for};
use dispatch2::{DispatchQueue, DispatchQueueAttr, DispatchRetained};
use objc2::rc::Retained;
use objc2::runtime::{NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_core_foundation::CFDictionary;
use objc2_core_media::{CMSampleBuffer, CMTime};
use objc2_core_video::{
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight,
    CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
    CVPixelBufferUnlockBaseAddress,
};
use objc2_foundation::{NSArray, NSError, NSNumber};
use objc2_screen_capture_kit::{
    SCContentFilter, SCDisplay, SCFrameStatus, SCStream, SCStreamConfiguration, SCStreamDelegate,
    SCStreamFrameInfoStatus, SCStreamOutput, SCStreamOutputType, SCWindow,
};

/// FourCC `'BGRA'` (`kCVPixelFormatType_32BGRA`).
const K_CV_PIXEL_FORMAT_32BGRA: u32 = 0x4247_5241;
/// Maximum age of a warm streamed frame before falling back to one-shot `SCScreenshotManager`.
const MAX_STREAM_FRAME_AGE: Duration = Duration::from_millis(250);
/// Minimum delay after a UI mutation before accepting a queued SCStream frame as post-mutation
/// for synchronous `screenshot` grabs (live push subscribers bypass this settle stall).
const POST_MUTATION_SETTLE: Duration = Duration::from_millis(40);
/// Default idle grace keepalive for opportunistic warm `SCStream` captures after a normal client
/// disconnect so back-to-back standalone grabs stay warm without leaving a lingering recording dot.
pub const DEFAULT_WARM_IDLE_GRACE: Duration = Duration::from_secs(15);
/// Hard upper bound for `DESKTOP_WARM_STREAM_IDLE_SECS`.
const MAX_WARM_IDLE_GRACE_SECS: u64 = 300;
const WARM_IDLE_GRACE_ENV: &str = "DESKTOP_WARM_STREAM_IDLE_SECS";

/// Identifies which macOS display or background window an `SCStream` is tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamKey {
    Display(u32),
    Window(u32),
}

/// Latest complete frame pushed by macOS ScreenCaptureKit's `SCStream`.
///
/// Keeps pixels in ScreenCaptureKit's native `32BGRA` format so arrival callbacks perform zero
/// per-pixel RGBA swizzling when frames are unused or encoded directly via CoreGraphics BGRA.
#[derive(Clone)]
pub struct WarmFrame {
    pub width: u32,
    pub height: u32,
    pub display_bounds: Rect,
    /// Tight BGRA8 pixel buffer (`width * height * 4` bytes).
    pub bgra: Vec<u8>,
    pub visual_sig: Option<[u8; 64]>,
    pub mutation_gen: u64,
}

/// Lazy-encoding [`PushedFrame`] backed by a shared [`WarmFrame`].
///
/// Multiple subscribers watching the same target share one `Arc<MacPushedFrame>` and cache
/// ImageIO encoding per [`ImageFormat`], paying zero encoding cost for unchanged or
/// `metadata_only` frames.
struct MacPushedFrame {
    frame: Arc<WarmFrame>,
    jpeg: OnceLock<Result<Vec<u8>, RpcError>>,
    png: OnceLock<Result<Vec<u8>, RpcError>>,
    fingerprint: OnceLock<String>,
}

impl MacPushedFrame {
    fn new(frame: Arc<WarmFrame>) -> Self {
        Self {
            frame,
            jpeg: OnceLock::new(),
            png: OnceLock::new(),
            fingerprint: OnceLock::new(),
        }
    }
}

impl PushedFrame for MacPushedFrame {
    fn width(&self) -> u32 {
        self.frame.width
    }

    fn height(&self) -> u32 {
        self.frame.height
    }

    fn display_bounds(&self) -> Rect {
        self.frame.display_bounds
    }

    fn visual_sig(&self) -> Option<[u8; 64]> {
        self.frame.visual_sig
    }

    fn fingerprint(&self) -> String {
        self.fingerprint
            .get_or_init(|| fast_frame_fingerprint(&self.frame))
            .clone()
    }

    fn encode(&self, format: ImageFormat) -> Result<Vec<u8>, RpcError> {
        let slot = match format {
            ImageFormat::Jpeg => &self.jpeg,
            ImageFormat::Png => &self.png,
        };
        slot.get_or_init(|| {
            crate::capture::encode_bgra_frame(
                &self.frame.bgra,
                self.frame.width,
                self.frame.height,
                self.frame.display_bounds,
                format,
                &[],
                self.frame.visual_sig,
            )
            .map(|shot| shot.bytes)
        })
        .clone()
    }
}

fn fast_frame_fingerprint(frame: &WarmFrame) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut hash, &frame.width.to_le_bytes());
    mix(&mut hash, &frame.height.to_le_bytes());
    if let Some(sig) = &frame.visual_sig {
        mix(&mut hash, sig);
        // Mix 64 evenly-spaced BGRA pixels as well so `metadata_only` hashes reflect fine details.
        let total_px = frame.bgra.len() / 4;
        if total_px > 0 {
            let step = (total_px / 64).max(1);
            let mut idx = 0usize;
            while idx < total_px {
                let off = idx * 4;
                mix(&mut hash, &frame.bgra[off..off + 4]);
                idx += step;
            }
        }
    } else {
        mix(&mut hash, &frame.bgra);
    }
    format!("{hash:016x}")
}

struct LatestFrameEntry {
    frame: Arc<WarmFrame>,
    /// Refreshed in place on `SCFrameStatus::Idle` without cloning the BGRA pixel buffer.
    arrived_at: Instant,
}

struct SharedFrameSlot {
    display_bounds: Rect,
    mutation_gen: Arc<AtomicU64>,
    stopped: Arc<AtomicBool>,
    frame_seq: AtomicU64,
    latest: Mutex<Option<LatestFrameEntry>>,
    frame_cv: Condvar,
    live_sinks: Mutex<HashMap<u64, LiveFrameSink>>,
}

impl SharedFrameSlot {
    fn mark_sinks_closed(&self, err: RpcError) {
        let sinks: Vec<LiveFrameSink> = self
            .live_sinks
            .lock()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default();
        for sink in sinks {
            sink.mark_closed(err.clone());
        }
    }
}

#[derive(Default)]
struct StreamRegistry {
    /// Single opportunistic warm `SCStream` used by synchronous `screenshot` / `wait` during a lease.
    warm: Option<ActiveStream>,
    /// Active `SCStream`s driven by live stream subscribers, keyed by display or window ID.
    live: HashMap<StreamKey, ActiveStream>,
}

impl StreamRegistry {
    fn remove_by_stream_id(&mut self, stream_id: u64) {
        if self.warm.as_ref().is_some_and(|a| a.stream_id == stream_id) {
            self.warm = None;
        }
        self.live.retain(|_, a| a.stream_id != stream_id);
    }

    fn find_active(&self, key: StreamKey) -> Option<&ActiveStream> {
        if let Some(live) = self.live.get(&key)
            && !live.slot.stopped.load(Ordering::SeqCst)
        {
            return Some(live);
        }
        self.warm
            .as_ref()
            .filter(|a| a.key == key && !a.slot.stopped.load(Ordering::SeqCst))
    }
}

struct OutputIvars {
    slot: Arc<SharedFrameSlot>,
    registry: Arc<Mutex<StreamRegistry>>,
    stream_id: u64,
}

/// Extract the ScreenCaptureKit `SCFrameStatus` from a sample buffer's attachment dictionary.
fn sample_frame_status(sample_buffer: &CMSampleBuffer) -> Option<SCFrameStatus> {
    // SAFETY: `sample_buffer` is a valid CMSampleBuffer passed by ScreenCaptureKit; `false` does
    // not mutate the sample buffer.
    let attachments = unsafe { sample_buffer.sample_attachments_array(false) }?;
    if attachments.is_empty() {
        return None;
    }
    // SAFETY: Index 0 is in bounds because `attachments` is non-empty, and ScreenCaptureKit
    // attaches a CFDictionary<SCStreamFrameInfo, id> as element 0.
    let dict_ptr = unsafe { attachments.value_at_index(0) }.cast::<CFDictionary>();
    if dict_ptr.is_null() {
        return None;
    }
    // SAFETY: `SCStreamFrameInfoStatus` is a static Objective-C NSString/CFString key.
    let status_key = unsafe { SCStreamFrameInfoStatus };
    let key_ptr = (status_key as *const objc2_foundation::NSString).cast::<std::ffi::c_void>();
    // SAFETY: `dict_ptr` is a valid CFDictionary borrowed from `attachments` for this call.
    let val_ptr = unsafe { (*dict_ptr).value(key_ptr) };
    if val_ptr.is_null() {
        return None;
    }
    // SAFETY: `SCStreamFrameInfoStatus` value is an `NSNumber` wrapping `SCFrameStatus` (`NSInteger`).
    let status_num = unsafe { &*(val_ptr.cast::<NSNumber>()) };
    Some(SCFrameStatus(status_num.integerValue()))
}

define_class!(
    #[unsafe(super(NSObject))]
    #[name = "AgentDesktopStreamOutput"]
    #[ivars = OutputIvars]
    struct StreamOutputHandler;

    unsafe impl NSObjectProtocol for StreamOutputHandler {}

    unsafe impl SCStreamDelegate for StreamOutputHandler {
        #[allow(non_snake_case)]
        #[unsafe(method(stream:didStopWithError:))]
        unsafe fn stream_didStopWithError(&self, _stream: &SCStream, error: &NSError) {
            let ivars = self.ivars();
            ivars.slot.stopped.store(true, Ordering::SeqCst);
            ivars.slot.frame_cv.notify_all();
            if let Ok(mut guard) = ivars.registry.lock() {
                guard.remove_by_stream_id(ivars.stream_id);
            }
            let msg = error.localizedDescription().to_string();
            ivars.slot.mark_sinks_closed(RpcError::with_next(
                ErrorCode::BackendError,
                format!("macOS ScreenCaptureKit stream stopped: {msg}"),
                "Re-subscribe if the target window reopened or display reconnected.",
            ));
            tracing::debug!(%msg, "warm SCStream stopped externally; cleared active handle");
        }
    }

    unsafe impl SCStreamOutput for StreamOutputHandler {
        #[allow(non_snake_case)]
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        unsafe fn stream_didOutputSampleBuffer_ofType(
            &self,
            _stream: &SCStream,
            sample_buffer: &CMSampleBuffer,
            output_type: SCStreamOutputType,
        ) {
            if output_type != SCStreamOutputType::Screen {
                return;
            }
            let ivars = self.ivars();
            if ivars.slot.stopped.load(Ordering::SeqCst) {
                return;
            }
            match sample_frame_status(sample_buffer) {
                Some(SCFrameStatus::Complete) => {}
                Some(SCFrameStatus::Idle) => {
                    // ScreenCaptureKit explicitly confirmed the target has not changed since the
                    // last complete frame: refresh freshness timestamp so static windows stay
                    // warm instead of expiring and falling back to one-shot captures.
                    let cur_gen = ivars.slot.mutation_gen.load(Ordering::SeqCst);
                    if let Ok(mut guard) = ivars.slot.latest.lock()
                        && let Some(entry) = guard.as_mut()
                        && entry.frame.mutation_gen == cur_gen
                    {
                        entry.arrived_at = Instant::now();
                    }
                    return;
                }
                _ => return,
            }

            // Stamp arrival time and mutation generation BEFORE pixel copy so an in-flight
            // pre-mutation callback can never slip past a concurrent `mark_mutation()` for
            // synchronous `screenshot` grabs.
            let arrived_at = Instant::now();
            let gen_before = ivars.slot.mutation_gen.load(Ordering::SeqCst);

            // SAFETY: `sample_buffer` is a valid CMSampleBuffer delivered by SCStream.
            let Some(image_buf) = (unsafe { sample_buffer.image_buffer() }) else {
                return;
            };
            // CVImageBuffer is toll-free equivalent to CVPixelBuffer for screen capture outputs.
            let pixel_buf = &*image_buf;
            // SAFETY: `pixel_buf` is a retained valid CVPixelBuffer for the duration of this scope.
            let lock_status = unsafe {
                CVPixelBufferLockBaseAddress(pixel_buf, CVPixelBufferLockFlags::ReadOnly)
            };
            if lock_status != 0 {
                return;
            }

            let w = CVPixelBufferGetWidth(pixel_buf);
            let h = CVPixelBufferGetHeight(pixel_buf);
            let bpr = CVPixelBufferGetBytesPerRow(pixel_buf);
            let base = CVPixelBufferGetBaseAddress(pixel_buf);

            let mut frame_for_sinks: Option<Arc<WarmFrame>> = None;
            if !base.is_null() && w > 0 && h > 0 && bpr >= w * 4 {
                // SAFETY: Base address is locked read-only and holds `h * bpr` BGRA8 bytes.
                let src = unsafe { std::slice::from_raw_parts(base.cast::<u8>(), h * bpr) };
                let visual_sig = visual_signature_from_pixels(src, w, h, bpr, true);
                let row_bytes = w * 4;
                // Copy native BGRA rows directly via memcpy (no CPU BGRA->RGBA swizzle).
                let bgra = if bpr == row_bytes {
                    src[..h * row_bytes].to_vec()
                } else {
                    let mut buf = Vec::with_capacity(h * row_bytes);
                    for y in 0..h {
                        buf.extend_from_slice(&src[y * bpr..y * bpr + row_bytes]);
                    }
                    buf
                };

                if !ivars.slot.stopped.load(Ordering::SeqCst) {
                    let frame = Arc::new(WarmFrame {
                        width: w as u32,
                        height: h as u32,
                        display_bounds: ivars.slot.display_bounds,
                        bgra,
                        visual_sig,
                        mutation_gen: gen_before,
                    });
                    // Keep synchronous post-mutation `latest_frame()` grabs gated on `mutation_gen`.
                    if ivars.slot.mutation_gen.load(Ordering::SeqCst) == gen_before
                        && let Ok(mut guard) = ivars.slot.latest.lock()
                    {
                        *guard = Some(LatestFrameEntry {
                            frame: Arc::clone(&frame),
                            arrived_at,
                        });
                        ivars.slot.frame_seq.fetch_add(1, Ordering::AcqRel);
                        ivars.slot.frame_cv.notify_all();
                    }
                    // Live push subscribers always receive complete frames immediately without
                    // post-mutation settle stalls.
                    frame_for_sinks = Some(frame);
                }
            }

            // SAFETY: Matches the successful `CVPixelBufferLockBaseAddress` above.
            unsafe {
                CVPixelBufferUnlockBaseAddress(pixel_buf, CVPixelBufferLockFlags::ReadOnly);
            }

            if let Some(frame) = frame_for_sinks {
                let sinks: Vec<LiveFrameSink> = ivars
                    .slot
                    .live_sinks
                    .lock()
                    .map(|g| g.values().cloned().collect())
                    .unwrap_or_default();
                if !sinks.is_empty() {
                    let pushed: Arc<dyn PushedFrame> = Arc::new(MacPushedFrame::new(frame));
                    for sink in sinks {
                        sink.push(Arc::clone(&pushed));
                    }
                }
            }
        }
    }
);

impl StreamOutputHandler {
    fn new(
        slot: Arc<SharedFrameSlot>,
        registry: Arc<Mutex<StreamRegistry>>,
        stream_id: u64,
    ) -> Retained<Self> {
        let this = Self::alloc().set_ivars(OutputIvars {
            slot,
            registry,
            stream_id,
        });
        // SAFETY: Standard NSObject `init` on freshly allocated class.
        unsafe { msg_send![super(this), init] }
    }
}

struct SendStream(Retained<SCStream>);

// SAFETY: `SCStream` start/stop calls are thread-safe Objective-C methods.
unsafe impl Send for SendStream {}
// SAFETY: `SendStream` is only used to dispatch thread-safe `stopCaptureWithCompletionHandler`.
unsafe impl Sync for SendStream {}

#[derive(Debug, Clone, Copy)]
struct StreamGeometry {
    key: StreamKey,
    width: u32,
    height: u32,
    bounds: Rect,
}

impl StreamGeometry {
    fn from_display(disp_info: &DisplayInfo) -> Self {
        let (width, height) = display_stream_dimensions(disp_info);
        Self {
            key: StreamKey::Display(disp_info.id),
            width,
            height,
            bounds: disp_info.bounds,
        }
    }

    fn matches_for_reuse(
        self,
        requested: Self,
        active_excluded: &[u32],
        required_excluded: &[u32],
    ) -> bool {
        self.key == requested.key
            && self.width == requested.width
            && self.height == requested.height
            && all_excluded(active_excluded, required_excluded)
            && rect_approx_eq(self.bounds, requested.bounds)
    }
}

/// Compute display capture dimensions shared by opportunistic warm streams
/// (`ensure_started_display`) and live push streams (`attach_live_display`).
///
/// Uses the default JPEG 1280px cap (`fit_screenshot_for(..., ImageFormat::Jpeg, None)`),
/// matching window warm streams in `capture.rs` so warm display JPEG grabs skip CPU
/// double-resampling on Retina displays while keeping warm-to-live stream promotion aligned.
#[must_use]
fn display_stream_dimensions(disp_info: &DisplayInfo) -> (u32, u32) {
    fit_screenshot_for(
        disp_info.pixel_width,
        disp_info.pixel_height,
        ImageFormat::Jpeg,
        None,
    )
}

struct ActiveStream {
    stream_id: u64,
    key: StreamKey,
    width: u32,
    height: u32,
    excluded_ids: Vec<u32>,
    stream: Arc<SendStream>,
    _output: Retained<StreamOutputHandler>,
    _queue: DispatchRetained<DispatchQueue>,
    slot: Arc<SharedFrameSlot>,
}

impl ActiveStream {
    fn geometry(&self) -> StreamGeometry {
        StreamGeometry {
            key: self.key,
            width: self.width,
            height: self.height,
            bounds: self.slot.display_bounds,
        }
    }
}

// SAFETY: `ActiveStream` is strictly accessed under `WarmCaptureStream`'s `Mutex`, and all
// ScreenCaptureKit start/stop methods are thread-safe ObjC calls.
unsafe impl Send for ActiveStream {}

/// RAII handle returned by [`WarmCaptureStream::attach_live_display`] /
/// [`WarmCaptureStream::attach_live_window`]. Dropping it detaches the subscriber's sink and
/// stops the underlying `SCStream` immediately if no other live subscribers remain on that target.
pub struct MacLiveStreamHandle {
    registry: Arc<Mutex<StreamRegistry>>,
    key: StreamKey,
    sink_id: u64,
}

impl Drop for MacLiveStreamHandle {
    fn drop(&mut self) {
        let stopped_stream = {
            let Ok(mut reg) = self.registry.lock() else {
                return;
            };
            let should_stop = reg.live.get(&self.key).is_some_and(|active| {
                if let Ok(mut sinks) = active.slot.live_sinks.lock() {
                    sinks.remove(&self.sink_id);
                    sinks.is_empty()
                } else {
                    false
                }
            });
            if should_stop {
                reg.live.remove(&self.key)
            } else {
                None
            }
        };
        if let Some(prev) = stopped_stream {
            prev.slot.stopped.store(true, Ordering::SeqCst);
            prev.slot.frame_cv.notify_all();
            stop_stream_async(&prev.stream.0);
            tracing::debug!(key = ?prev.key, "stopped live SCStream after last subscriber disconnected");
        }
    }
}

impl LiveStreamHandle for MacLiveStreamHandle {}

#[derive(Debug, Default)]
struct IdleTimerState {
    generation: u64,
    deadline: Option<Instant>,
    lease_active: bool,
    shutdown: bool,
}

type IdleExpireFn = Arc<dyn Fn(u64) + Send + Sync>;

/// Race-free condvar-backed idle grace timer that lazily spawns a single lightweight reaper thread
/// when armed and joins it cleanly on drop.
struct WarmIdleTimer {
    grace: Duration,
    state: Arc<(Mutex<IdleTimerState>, Condvar)>,
    on_expire: IdleExpireFn,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl WarmIdleTimer {
    fn new(
        grace: Duration,
        state: Arc<(Mutex<IdleTimerState>, Condvar)>,
        on_expire: IdleExpireFn,
    ) -> Self {
        Self {
            grace,
            state,
            on_expire,
            thread: Mutex::new(None),
        }
    }

    fn grace(&self) -> Duration {
        self.grace
    }

    /// Atomically update `lease_active` under the timer lock; becoming active cancels any pending
    /// idle deadline so an active session's warm stream can never be torn down by an earlier timer.
    fn set_lease_active(&self, active: bool) {
        if let Ok(mut guard) = self.state.0.lock() {
            guard.lease_active = active;
            if active {
                guard.generation = guard.generation.wrapping_add(1);
                guard.deadline = None;
                self.state.1.notify_all();
            }
        }
    }

    fn is_lease_active(&self) -> bool {
        self.state.0.lock().is_ok_and(|guard| guard.lease_active)
    }

    /// Arm (or reset) the idle grace timer ONLY if no session lease is currently active.
    /// Safe to call while holding `registry` (`arm_state_if_idle` only acquires `state.0`); call
    /// [`ensure_thread_started`] after releasing `registry`.
    fn arm_state_if_idle(&self) -> bool {
        if self.grace.is_zero() {
            self.cancel();
            return false;
        }
        let Ok(mut guard) = self.state.0.lock() else {
            return false;
        };
        if guard.shutdown || guard.lease_active {
            return false;
        }
        guard.generation = guard.generation.wrapping_add(1);
        guard.deadline = Some(Instant::now() + self.grace);
        self.state.1.notify_all();
        true
    }

    /// Arm (or reset) the idle grace timer to fire after `self.grace` if idle.
    /// Returns `false` when `self.grace` is zero, shut down, or a lease is currently active.
    #[cfg(test)]
    fn arm(&self) -> bool {
        if !self.arm_state_if_idle() {
            return false;
        }
        self.ensure_thread_started();
        true
    }

    /// Extend an already-armed grace timer on warm frame activity without arming an idle timer
    /// while a control/observe lease is actively held.
    fn touch_if_armed(&self) {
        if self.grace.is_zero() {
            return;
        }
        if let Ok(mut guard) = self.state.0.lock()
            && !guard.shutdown
            && !guard.lease_active
            && guard.deadline.is_some()
        {
            guard.generation = guard.generation.wrapping_add(1);
            guard.deadline = Some(Instant::now() + self.grace);
            self.state.1.notify_all();
        }
    }

    /// Abort any pending idle deadline and bump the generation so any in-flight wakeup is ignored.
    fn cancel(&self) {
        if let Ok(mut guard) = self.state.0.lock() {
            guard.generation = guard.generation.wrapping_add(1);
            guard.deadline = None;
            self.state.1.notify_all();
        }
    }

    fn ensure_thread_started(&self) {
        let Ok(mut slot) = self.thread.lock() else {
            return;
        };
        if slot.is_some() {
            return;
        }
        let state = Arc::clone(&self.state);
        let on_expire = Arc::clone(&self.on_expire);
        if let Ok(handle) = std::thread::Builder::new()
            .name("desktop-warm-idle".into())
            .spawn(move || {
                let Ok(mut guard) = state.0.lock() else {
                    return;
                };
                loop {
                    if guard.shutdown {
                        return;
                    }
                    let Some(deadline) = guard.deadline else {
                        match state.1.wait(guard) {
                            Ok(g) => guard = g,
                            Err(_) => return,
                        }
                        continue;
                    };
                    let now = Instant::now();
                    if now >= deadline {
                        let fired_gen = guard.generation;
                        guard.deadline = None;
                        drop(guard);
                        on_expire(fired_gen);
                        match state.0.lock() {
                            Ok(g) => guard = g,
                            Err(_) => return,
                        }
                    } else {
                        let wait_for = deadline.saturating_duration_since(now);
                        match state.1.wait_timeout(guard, wait_for) {
                            Ok((g, _)) => guard = g,
                            Err(_) => return,
                        }
                    }
                }
            })
        {
            *slot = Some(handle);
        }
    }
}

impl Drop for WarmIdleTimer {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.state.0.lock() {
            guard.shutdown = true;
            guard.deadline = None;
            guard.generation = guard.generation.wrapping_add(1);
            self.state.1.notify_all();
        }
        if let Ok(mut slot) = self.thread.lock()
            && let Some(handle) = slot.take()
        {
            let _ = handle.join();
        }
    }
}

fn parse_idle_grace_secs(raw: Option<&str>) -> Duration {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_WARM_IDLE_GRACE;
    };
    match s.parse::<u64>() {
        Ok(secs) => Duration::from_secs(secs.min(MAX_WARM_IDLE_GRACE_SECS)),
        Err(_) => DEFAULT_WARM_IDLE_GRACE,
    }
}

fn stop_warm_if_generation(
    registry: &Mutex<StreamRegistry>,
    state: &(Mutex<IdleTimerState>, Condvar),
    expected_gen: u64,
) {
    let prev = {
        let Ok(mut reg) = registry.lock() else {
            return;
        };
        let Ok(guard) = state.0.lock() else {
            return;
        };
        if guard.lease_active || guard.generation != expected_gen || guard.deadline.is_some() {
            return;
        }
        reg.warm.take()
    };
    if let Some(prev) = prev {
        prev.slot.stopped.store(true, Ordering::SeqCst);
        prev.slot.frame_cv.notify_all();
        stop_stream_async(&prev.stream.0);
        tracing::debug!(
            key = ?prev.key,
            "stopped opportunistic warm SCStream after idle grace elapsed"
        );
    }
}

/// Persistent 10 FPS `SCStream` capture manager supporting both opportunistic warm grabs during
/// sessions and continuous live change-gated push streaming to `StreamHub` subscribers.
///
/// Keeps the opportunistic warm stream alive for a short configurable idle grace window (default
/// 15s) after normal client disconnects so back-to-back grabs stay sub-15ms, while immediately
/// stopping on explicit `stop`, `session_end`, lease expiry, daemon shutdown, or drop so macOS
/// never shows a lingering idle recording indicator.
pub struct WarmCaptureStream {
    registry: Arc<Mutex<StreamRegistry>>,
    next_stream_id: AtomicU64,
    next_sink_id: AtomicU64,
    mutation_gen: Arc<AtomicU64>,
    last_mutation_at: Mutex<Instant>,
    idle_timer: WarmIdleTimer,
}

impl Default for WarmCaptureStream {
    fn default() -> Self {
        Self::new()
    }
}

fn rect_approx_eq(a: Rect, b: Rect) -> bool {
    (a.x - b.x).abs() <= 0.5
        && (a.y - b.y).abs() <= 0.5
        && (a.width - b.width).abs() <= 0.5
        && (a.height - b.height).abs() <= 0.5
}

impl WarmCaptureStream {
    #[must_use]
    pub fn new() -> Self {
        let env_raw = std::env::var(WARM_IDLE_GRACE_ENV).ok();
        Self::with_idle_grace(parse_idle_grace_secs(env_raw.as_deref()))
    }

    #[must_use]
    pub fn with_idle_grace(idle_grace: Duration) -> Self {
        let registry = Arc::new(Mutex::new(StreamRegistry::default()));
        let timer_state = Arc::new((Mutex::new(IdleTimerState::default()), Condvar::new()));
        let reg_for_cb = Arc::clone(&registry);
        let state_for_cb = Arc::clone(&timer_state);
        let on_expire: IdleExpireFn = Arc::new(move |fired_gen| {
            stop_warm_if_generation(&reg_for_cb, &state_for_cb, fired_gen);
        });
        Self {
            registry,
            next_stream_id: AtomicU64::new(1),
            next_sink_id: AtomicU64::new(1),
            mutation_gen: Arc::new(AtomicU64::new(1)),
            last_mutation_at: Mutex::new(Instant::now()),
            idle_timer: WarmIdleTimer::new(idle_grace, timer_state, on_expire),
        }
    }

    /// Configured idle grace keepalive duration for opportunistic warm streams.
    #[cfg(test)]
    #[must_use]
    pub fn idle_grace(&self) -> Duration {
        self.idle_timer.grace()
    }

    /// Notify whether a session lease is currently active. Becoming active cancels any pending
    /// idle grace teardown atomically so the warm stream remains live for the new session.
    pub fn set_lease_active(&self, active: bool) {
        self.idle_timer.set_lease_active(active);
    }

    /// Schedule the opportunistic warm stream to stop after `idle_grace` unless refreshed by a
    /// subsequent grab or cancelled by a new session/explicit stop. Stops immediately when
    /// `idle_grace` is zero.
    pub fn schedule_warm_idle_stop(&self) {
        let should_start_thread = {
            let Ok(reg) = self.registry.lock() else {
                return;
            };
            if reg.warm.is_none() {
                self.idle_timer.cancel();
                return;
            }
            if self.idle_timer.grace().is_zero() {
                drop(reg);
                self.stop_warm();
                return;
            }
            self.idle_timer.arm_state_if_idle()
        };
        if should_start_thread {
            self.idle_timer.ensure_thread_started();
        }
    }

    /// Record a UI mutation so pre-mutation buffered frames are not served for post-action
    /// synchronous `screenshot` grabs (live stream subscribers continue receiving frames without
    /// settle stalls).
    pub fn mark_mutation(&self) {
        self.mutation_gen.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut guard) = self.last_mutation_at.lock() {
            *guard = Instant::now();
        }
        if let Ok(guard) = self.registry.lock() {
            if let Some(active) = guard.warm.as_ref()
                && let Ok(mut latest) = active.slot.latest.lock()
            {
                *latest = None;
            }
            for active in guard.live.values() {
                if let Ok(mut latest) = active.slot.latest.lock() {
                    *latest = None;
                }
            }
        }
    }

    /// Return a fresh complete frame for `key` captured safely after the last mutation.
    ///
    /// Serves directly from an active live stream on `key` when present, or the opportunistic
    /// warm stream otherwise. Rejects frames whose geometry no longer matches `expected_bounds`,
    /// and for display streams verifies that every ID in `required_excluded_ids` is excluded.
    pub fn latest_frame(
        &self,
        key: StreamKey,
        expected_bounds: Option<Rect>,
        required_excluded_ids: &[u32],
    ) -> Option<WarmFrame> {
        let cur_gen = self.mutation_gen.load(Ordering::SeqCst);
        let last_mut = self
            .last_mutation_at
            .lock()
            .map(|g| *g)
            .unwrap_or_else(|_| Instant::now());
        let guard = self.registry.lock().ok()?;
        let active = guard.find_active(key)?;
        if matches!(key, StreamKey::Display(_))
            && !all_excluded(&active.excluded_ids, required_excluded_ids)
        {
            return None;
        }
        if let Some(exp) = expected_bounds
            && !rect_approx_eq(active.slot.display_bounds, exp)
        {
            return None;
        }
        let (frame, arrived_at) = {
            let latest = active.slot.latest.lock().ok()?;
            let entry = latest.as_ref()?;
            (Arc::clone(&entry.frame), entry.arrived_at)
        };
        let post_settle = arrived_at >= last_mut + POST_MUTATION_SETTLE;
        if frame.mutation_gen == cur_gen
            && post_settle
            && arrived_at.elapsed() <= MAX_STREAM_FRAME_AGE
        {
            self.idle_timer.touch_if_armed();
            Some((*frame).clone())
        } else {
            None
        }
    }

    /// Return only the 8x8 visual signature from the latest fresh frame without cloning pixels.
    pub fn latest_visual_sig(
        &self,
        key: StreamKey,
        expected_bounds: Option<Rect>,
        required_excluded_ids: &[u32],
    ) -> Option<[u8; 64]> {
        let cur_gen = self.mutation_gen.load(Ordering::SeqCst);
        let last_mut = self
            .last_mutation_at
            .lock()
            .map(|g| *g)
            .unwrap_or_else(|_| Instant::now());
        let guard = self.registry.lock().ok()?;
        let active = guard.find_active(key)?;
        if matches!(key, StreamKey::Display(_))
            && !all_excluded(&active.excluded_ids, required_excluded_ids)
        {
            return None;
        }
        if let Some(exp) = expected_bounds
            && !rect_approx_eq(active.slot.display_bounds, exp)
        {
            return None;
        }
        let latest = active.slot.latest.lock().ok()?;
        let entry = latest.as_ref()?;
        let post_settle = entry.arrived_at >= last_mut + POST_MUTATION_SETTLE;
        if entry.frame.mutation_gen == cur_gen
            && post_settle
            && entry.arrived_at.elapsed() <= MAX_STREAM_FRAME_AGE
        {
            self.idle_timer.touch_if_armed();
            entry.frame.visual_sig
        } else {
            None
        }
    }

    /// Block up to `timeout` waiting for the next complete frame on `key` (or fall back to a
    /// brief sleep if no matching stream is running). Returns `true` if a new frame arrived.
    pub fn wait_for_frame(&self, key: StreamKey, timeout: Duration, stop: &AtomicBool) -> bool {
        let slot = {
            let Ok(guard) = self.registry.lock() else {
                std::thread::sleep(timeout.min(Duration::from_millis(40)));
                return false;
            };
            guard.find_active(key).map(|a| Arc::clone(&a.slot))
        };
        let Some(slot) = slot else {
            std::thread::sleep(timeout.min(Duration::from_millis(40)));
            return false;
        };

        let start_seq = slot.frame_seq.load(Ordering::Acquire);
        let deadline = Instant::now() + timeout;
        let Ok(mut guard) = slot.latest.lock() else {
            return false;
        };
        while !stop.load(Ordering::Acquire) && !slot.stopped.load(Ordering::SeqCst) {
            if slot.frame_seq.load(Ordering::Acquire) != start_seq {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let slice = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(40));
            match slot.frame_cv.wait_timeout(guard, slice) {
                Ok((g, _)) => guard = g,
                Err(_) => return false,
            }
        }
        false
    }

    /// Lazily start (or switch target for) the opportunistic warm `SCStream` on a display,
    /// excluding all daemon-owned overlay windows (Stop pill + Guide Mode annotation panels).
    pub fn ensure_started_display(
        &self,
        disp_info: &DisplayInfo,
        sc_display: &SCDisplay,
        excluded_windows: &NSArray<SCWindow>,
        excluded_ids: Vec<u32>,
    ) {
        let geom = StreamGeometry::from_display(disp_info);
        // SAFETY: `sc_display` and `excluded_windows` are valid ScreenCaptureKit/Foundation objects.
        let filter = unsafe {
            SCContentFilter::initWithDisplay_excludingWindows(
                SCContentFilter::alloc(),
                sc_display,
                excluded_windows,
            )
        };
        self.ensure_warm_with_filter(
            geom.key,
            geom.bounds,
            geom.width,
            geom.height,
            true,
            false,
            excluded_ids,
            filter,
        );
    }

    /// Lazily start (or switch target for) a background `desktopIndependentWindow` warm `SCStream`.
    pub fn ensure_started_window(
        &self,
        window_id: u32,
        bounds: Rect,
        w: u32,
        h: u32,
        sc_win: &SCWindow,
    ) {
        let key = StreamKey::Window(window_id);
        // SAFETY: `sc_win` is a valid retained SCWindow from SCShareableContent.
        let filter = unsafe {
            SCContentFilter::initWithDesktopIndependentWindow(SCContentFilter::alloc(), sc_win)
        };
        self.ensure_warm_with_filter(key, bounds, w, h, false, true, Vec::new(), filter);
    }

    /// Attach a live push-stream subscriber to a display, reusing an already-running `SCStream`
    /// if present or starting one immediately, excluding all daemon-owned overlay windows.
    pub fn attach_live_display(
        &self,
        disp_info: &DisplayInfo,
        sc_display: &SCDisplay,
        excluded_windows: &NSArray<SCWindow>,
        excluded_ids: Vec<u32>,
        sink: LiveFrameSink,
    ) -> Result<MacLiveStreamHandle, RpcError> {
        let geom = StreamGeometry::from_display(disp_info);
        // SAFETY: `sc_display` and `excluded_windows` are valid ScreenCaptureKit/Foundation objects.
        let filter = unsafe {
            SCContentFilter::initWithDisplay_excludingWindows(
                SCContentFilter::alloc(),
                sc_display,
                excluded_windows,
            )
        };
        self.attach_live_with_filter(
            geom.key,
            geom.bounds,
            geom.width,
            geom.height,
            true,
            false,
            excluded_ids,
            filter,
            sink,
        )
    }

    /// Attach a live push-stream subscriber to a `desktopIndependentWindow`, reusing an
    /// already-running `SCStream` if present or starting one immediately.
    pub fn attach_live_window(
        &self,
        window_id: u32,
        bounds: Rect,
        w: u32,
        h: u32,
        sc_win: &SCWindow,
        sink: LiveFrameSink,
    ) -> Result<MacLiveStreamHandle, RpcError> {
        let key = StreamKey::Window(window_id);
        // SAFETY: `sc_win` is a valid retained SCWindow from SCShareableContent.
        let filter = unsafe {
            SCContentFilter::initWithDesktopIndependentWindow(SCContentFilter::alloc(), sc_win)
        };
        self.attach_live_with_filter(key, bounds, w, h, false, true, Vec::new(), filter, sink)
    }

    /// Stop an opportunistic warm display `SCStream` if its excluded window IDs no longer cover
    /// `required_excluded_ids`, and return the display IDs of any active *live* display streams
    /// whose content filter needs an in-place update.
    pub fn invalidate_warm_and_list_stale_live_displays(
        &self,
        required_excluded_ids: &[u32],
    ) -> Vec<u32> {
        let (stale_warm, stale_live_displays) = {
            let Ok(mut reg) = self.registry.lock() else {
                return Vec::new();
            };
            let stale_warm = if reg.warm.as_ref().is_some_and(|a| {
                matches!(a.key, StreamKey::Display(_))
                    && !all_excluded(&a.excluded_ids, required_excluded_ids)
            }) {
                reg.warm.take()
            } else {
                None
            };
            let stale_live: Vec<u32> = reg
                .live
                .iter()
                .filter_map(|(key, active)| match *key {
                    StreamKey::Display(display_id)
                        if !active.slot.stopped.load(Ordering::SeqCst)
                            && !all_excluded(&active.excluded_ids, required_excluded_ids) =>
                    {
                        Some(display_id)
                    }
                    _ => None,
                })
                .collect();
            (stale_warm, stale_live)
        };
        if let Some(prev) = stale_warm {
            prev.slot.stopped.store(true, Ordering::SeqCst);
            prev.slot.frame_cv.notify_all();
            stop_stream_async(&prev.stream.0);
            tracing::debug!(
                key = ?prev.key,
                "invalidated warm display SCStream to pick up new overlay exclusions"
            );
        }
        stale_live_displays
    }

    /// Update an active live display `SCStream`'s `SCContentFilter` in place without disconnecting
    /// subscribers so newly shown Stop pills or Guide Mode overlays are excluded immediately.
    pub fn update_live_display_filter(
        &self,
        display_id: u32,
        filter: &SCContentFilter,
        excluded_ids: Vec<u32>,
    ) {
        let Ok(mut reg) = self.registry.lock() else {
            return;
        };
        let Some(active) = reg.live.get_mut(&StreamKey::Display(display_id)) else {
            return;
        };
        if active.slot.stopped.load(Ordering::SeqCst) {
            return;
        }
        let update_block = RcBlock::new(|err: *mut NSError| {
            if !err.is_null() {
                // SAFETY: `err` is a valid NSError passed by ScreenCaptureKit.
                let msg = unsafe { (&*err).localizedDescription().to_string() };
                tracing::debug!(%msg, "SCStream updateContentFilter returned error");
            }
        });
        // SAFETY: `active.stream.0`, `filter`, and `update_block` are valid retained ObjC objects.
        unsafe {
            active
                .stream
                .0
                .updateContentFilter_completionHandler(filter, Some(&update_block));
        }
        active.excluded_ids = excluded_ids;
        if let Ok(mut latest) = active.slot.latest.lock() {
            *latest = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attach_live_with_filter(
        &self,
        key: StreamKey,
        display_bounds: Rect,
        w: u32,
        h: u32,
        shows_cursor: bool,
        scales_to_fit: bool,
        excluded_ids: Vec<u32>,
        filter: Retained<SCContentFilter>,
        sink: LiveFrameSink,
    ) -> Result<MacLiveStreamHandle, RpcError> {
        let sink_id = self.next_sink_id.fetch_add(1, Ordering::Relaxed);

        let requested = StreamGeometry {
            key,
            width: w,
            height: h,
            bounds: display_bounds,
        };

        {
            let mut reg = self
                .registry
                .lock()
                .map_err(|_| RpcError::new(ErrorCode::Internal, "stream registry lock poisoned"))?;

            // 1. Reuse an already-running live stream on this key if geometry and exclusions match.
            if let Some(existing) = reg.live.get(&key)
                && existing.geometry().matches_for_reuse(
                    requested,
                    &existing.excluded_ids,
                    &excluded_ids,
                )
                && !existing.slot.stopped.load(Ordering::SeqCst)
            {
                // Seed any already-warm frame BEFORE inserting `sink` into `live_sinks` so a
                // concurrent ScreenCaptureKit callback can never be overwritten by an older frame.
                if let Ok(latest) = existing.slot.latest.lock()
                    && let Some(entry) = latest.as_ref()
                {
                    sink.push(Arc::new(MacPushedFrame::new(Arc::clone(&entry.frame))));
                }
                if let Ok(mut sinks) = existing.slot.live_sinks.lock() {
                    sinks.insert(sink_id, sink);
                }
            } else if reg.warm.as_ref().is_some_and(|warm| {
                warm.geometry()
                    .matches_for_reuse(requested, &warm.excluded_ids, &excluded_ids)
                    && !warm.slot.stopped.load(Ordering::SeqCst)
            }) {
                // 2. Promote matching opportunistic warm stream into `live` with zero restart,
                // migrating any existing live sinks if a resized stream previously held `key`.
                let promoted = reg.warm.take().expect("checked above");
                if let Ok(latest) = promoted.slot.latest.lock()
                    && let Some(entry) = latest.as_ref()
                {
                    sink.push(Arc::new(MacPushedFrame::new(Arc::clone(&entry.frame))));
                }
                let mut migrated = HashMap::new();
                if let Some(prev) = reg.live.remove(&key) {
                    if let Ok(mut prev_sinks) = prev.slot.live_sinks.lock() {
                        migrated = std::mem::take(&mut *prev_sinks);
                    }
                    prev.slot.stopped.store(true, Ordering::SeqCst);
                    prev.slot.frame_cv.notify_all();
                    stop_stream_async(&prev.stream.0);
                }
                if let Ok(mut sinks) = promoted.slot.live_sinks.lock() {
                    sinks.extend(migrated);
                    sinks.insert(sink_id, sink);
                }
                reg.live.insert(key, promoted);
            } else {
                // 3. Start a fresh live SCStream, migrating any existing sinks on `key` (e.g.
                // after a window/display resize or new overlay exclusion) so no active subscriber
                // is ever orphaned.
                let mut initial_sinks = HashMap::new();
                if let Some(prev) = reg.live.remove(&key) {
                    if let Ok(mut prev_sinks) = prev.slot.live_sinks.lock() {
                        initial_sinks = std::mem::take(&mut *prev_sinks);
                    }
                    prev.slot.stopped.store(true, Ordering::SeqCst);
                    prev.slot.frame_cv.notify_all();
                    stop_stream_async(&prev.stream.0);
                }
                initial_sinks.insert(sink_id, sink);
                let active = self.start_active_stream(
                    key,
                    display_bounds,
                    w,
                    h,
                    shows_cursor,
                    scales_to_fit,
                    excluded_ids,
                    filter,
                    initial_sinks,
                )?;
                reg.live.insert(key, active);
            }
        }

        Ok(MacLiveStreamHandle {
            registry: Arc::clone(&self.registry),
            key,
            sink_id,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_warm_with_filter(
        &self,
        key: StreamKey,
        display_bounds: Rect,
        w: u32,
        h: u32,
        shows_cursor: bool,
        scales_to_fit: bool,
        excluded_ids: Vec<u32>,
        filter: Retained<SCContentFilter>,
    ) {
        let should_start_thread = {
            let mut reg = match self.registry.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            // If no lease is active and idle grace is disabled (0s), do not start or retain an
            // un-reaped opportunistic warm stream (e.g. if a concurrent stop/disconnect raced).
            if !self.idle_timer.is_lease_active() && self.idle_timer.grace().is_zero() {
                return;
            }
            // If a live stream already tracks this target with matching geometry and exclusions, reuse
            // it without starting a duplicate warm stream.
            let requested = StreamGeometry {
                key,
                width: w,
                height: h,
                bounds: display_bounds,
            };
            if let Some(live) = reg.live.get(&key)
                && live
                    .geometry()
                    .matches_for_reuse(requested, &live.excluded_ids, &excluded_ids)
                && !live.slot.stopped.load(Ordering::SeqCst)
            {
                return;
            }
            if let Some(existing) = reg.warm.as_ref()
                && existing.key == key
                && existing.width == w
                && existing.height == h
                && existing.excluded_ids == excluded_ids
                && rect_approx_eq(existing.slot.display_bounds, display_bounds)
                && !existing.slot.stopped.load(Ordering::SeqCst)
            {
                self.idle_timer.arm_state_if_idle()
            } else {
                if let Some(prev) = reg.warm.take() {
                    prev.slot.stopped.store(true, Ordering::SeqCst);
                    prev.slot.frame_cv.notify_all();
                    stop_stream_async(&prev.stream.0);
                }
                if let Ok(active) = self.start_active_stream(
                    key,
                    display_bounds,
                    w,
                    h,
                    shows_cursor,
                    scales_to_fit,
                    excluded_ids,
                    filter,
                    HashMap::new(),
                ) {
                    reg.warm = Some(active);
                    // Arm idle deadline atomically under `state.0` while holding `registry` so a
                    // concurrent `set_lease_active(true)` cannot race with an unsynchronized arm.
                    self.idle_timer.arm_state_if_idle()
                } else {
                    false
                }
            }
        };
        if should_start_thread {
            self.idle_timer.ensure_thread_started();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn start_active_stream(
        &self,
        key: StreamKey,
        display_bounds: Rect,
        w: u32,
        h: u32,
        shows_cursor: bool,
        scales_to_fit: bool,
        excluded_ids: Vec<u32>,
        filter: Retained<SCContentFilter>,
        initial_sinks: HashMap<u64, LiveFrameSink>,
    ) -> Result<ActiveStream, RpcError> {
        // SAFETY: Allocates a default `SCStreamConfiguration` instance.
        let cfg = unsafe { SCStreamConfiguration::new() };
        // SAFETY: Configures standard width/height/cursor/pixel-format/frame-interval properties.
        unsafe {
            cfg.setWidth(w as usize);
            cfg.setHeight(h as usize);
            cfg.setShowsCursor(shows_cursor);
            if scales_to_fit {
                cfg.setScalesToFit(true);
            }
            cfg.setPixelFormat(K_CV_PIXEL_FORMAT_32BGRA);
            cfg.setQueueDepth(2);
            cfg.setMinimumFrameInterval(CMTime::new(1, 10));
        }

        let stream_id = self.next_stream_id.fetch_add(1, Ordering::Relaxed);
        let stopped = Arc::new(AtomicBool::new(false));
        let slot = Arc::new(SharedFrameSlot {
            display_bounds,
            mutation_gen: Arc::clone(&self.mutation_gen),
            stopped: Arc::clone(&stopped),
            frame_seq: AtomicU64::new(0),
            latest: Mutex::new(None),
            frame_cv: Condvar::new(),
            live_sinks: Mutex::new(initial_sinks),
        });
        let output =
            StreamOutputHandler::new(Arc::clone(&slot), Arc::clone(&self.registry), stream_id);
        let delegate_proto: &ProtocolObject<dyn SCStreamDelegate> =
            ProtocolObject::from_ref(&*output);
        // SAFETY: `filter`, `cfg`, and `delegate_proto` are valid retained Objective-C objects.
        let stream = Arc::new(SendStream(unsafe {
            SCStream::initWithFilter_configuration_delegate(
                SCStream::alloc(),
                &filter,
                &cfg,
                Some(delegate_proto),
            )
        }));
        let queue = DispatchQueue::new("com.syz.agent-desktop.stream", DispatchQueueAttr::SERIAL);
        let output_proto: &ProtocolObject<dyn SCStreamOutput> = ProtocolObject::from_ref(&*output);

        // SAFETY: `output_proto` implements `SCStreamOutput` and `queue` is a valid serial GCD queue.
        let add_res = unsafe {
            stream.0.addStreamOutput_type_sampleHandlerQueue_error(
                output_proto,
                SCStreamOutputType::Screen,
                Some(&queue),
            )
        };
        if let Err(err) = add_res {
            tracing::debug!(
                ?err,
                "could not attach SCStreamOutput; staying on one-shot capture"
            );
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("could not attach SCStreamOutput: {err:?}"),
            ));
        }

        let registry_for_cb = Arc::clone(&self.registry);
        let stopped_for_cb = Arc::clone(&stopped);
        let slot_for_cb = Arc::clone(&slot);
        let stream_for_cb = Arc::clone(&stream);
        let start_block = RcBlock::new(move |err: *mut NSError| {
            if !err.is_null() {
                // SAFETY: `err` is a valid NSError passed by ScreenCaptureKit.
                let msg = unsafe { (&*err).localizedDescription().to_string() };
                tracing::debug!(%msg, "SCStream start returned error; clearing active handle");
                stopped_for_cb.store(true, Ordering::SeqCst);
                if let Ok(mut reg) = registry_for_cb.lock() {
                    reg.remove_by_stream_id(stream_id);
                }
                slot_for_cb.mark_sinks_closed(RpcError::with_next(
                    ErrorCode::BackendError,
                    format!("SCStream failed to start: {msg}"),
                    "Ensure Screen Recording is granted and the target display/window is visible.",
                ));
                return;
            }
            // If `stop()` ran while `startCapture` was still in flight, stop immediately now so
            // no orphaned SCStream or macOS recording indicator is ever left running.
            if stopped_for_cb.load(Ordering::SeqCst) {
                stop_stream_async(&stream_for_cb.0);
            }
        });
        // SAFETY: `stream` and `start_block` are valid retained objects.
        unsafe {
            stream
                .0
                .startCaptureWithCompletionHandler(Some(&start_block));
        }

        tracing::debug!(
            ?key,
            w,
            h,
            excluded = excluded_ids.len(),
            "started ScreenCaptureKit SCStream (10 fps)"
        );
        Ok(ActiveStream {
            stream_id,
            key,
            width: w,
            height: h,
            excluded_ids,
            stream,
            _output: output,
            _queue: queue,
            slot,
        })
    }

    /// Stop only the opportunistic warm `SCStream` immediately (aborting any pending idle grace
    /// timer), while keeping any active live stream subscriptions running until their subscribers
    /// disconnect.
    pub fn stop_warm(&self) {
        let prev = self.registry.lock().ok().and_then(|mut reg| {
            self.idle_timer.cancel();
            reg.warm.take()
        });
        if let Some(prev) = prev {
            prev.slot.stopped.store(true, Ordering::SeqCst);
            prev.slot.frame_cv.notify_all();
            stop_stream_async(&prev.stream.0);
            tracing::debug!(key = ?prev.key, "stopped opportunistic warm SCStream");
        }
    }

    /// Stop all active `SCStream`s (both opportunistic warm and live subscriber streams)
    /// immediately and abort any pending idle grace timer.
    pub fn stop(&self) {
        let to_stop: Vec<ActiveStream> = {
            let Ok(mut reg) = self.registry.lock() else {
                self.idle_timer.cancel();
                return;
            };
            self.idle_timer.cancel();
            let mut list = Vec::new();
            if let Some(w) = reg.warm.take() {
                list.push(w);
            }
            list.extend(reg.live.drain().map(|(_, v)| v));
            list
        };
        for prev in to_stop {
            prev.slot.stopped.store(true, Ordering::SeqCst);
            prev.slot.frame_cv.notify_all();
            stop_stream_async(&prev.stream.0);
            tracing::debug!(key = ?prev.key, "stopped SCStream");
        }
    }
}

impl Drop for WarmCaptureStream {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(crate) fn all_excluded(active_excluded: &[u32], required: &[u32]) -> bool {
    required
        .iter()
        .all(|id| active_excluded.binary_search(id).is_ok())
}

fn stop_stream_async(stream: &SCStream) {
    let block = RcBlock::new(|err: *mut NSError| {
        if !err.is_null() {
            // SAFETY: `err` is a valid NSError passed by ScreenCaptureKit.
            let msg = unsafe { (&*err).localizedDescription().to_string() };
            tracing::debug!(%msg, "SCStream stopCaptureWithCompletionHandler returned error");
        }
    });
    // SAFETY: `stream` and `block` are valid retained objects.
    unsafe {
        stream.stopCaptureWithCompletionHandler(Some(&block));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn sample_display(id: u32, pixel_width: u32, pixel_height: u32, scale: f64) -> DisplayInfo {
        DisplayInfo {
            index: 0,
            id,
            main: true,
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: f64::from(pixel_width) / scale,
                height: f64::from(pixel_height) / scale,
            },
            scale,
            pixel_width,
            pixel_height,
        }
    }

    #[test]
    fn display_stream_dimensions_align_to_default_jpeg_cap_and_warm_live_promotion() {
        // 16:10 Retina (e.g. 2880x1800) sizes to 1280x800 (matching fit_screenshot_for JPEG
        // default instead of fit_screenshot's 1356x848) so warm JPEG grabs skip CPU resampling.
        let retina_16_10 = sample_display(1, 2880, 1800, 2.0);
        let dims = display_stream_dimensions(&retina_16_10);
        assert_eq!(dims, (1280, 800));
        assert_eq!(
            dims,
            fit_screenshot_for(2880, 1800, ImageFormat::Jpeg, None)
        );
        assert_eq!(
            fit_screenshot_for(dims.0, dims.1, ImageFormat::Jpeg, None),
            dims,
            "warm display frame dimensions must be idempotent under default JPEG sizing"
        );

        // Larger 16" Retina, tall portrait, and small non-Retina displays all match
        // `fit_screenshot_for(..., ImageFormat::Jpeg, None)`.
        for (pw, ph, scale) in [(3456, 2234, 2.0), (1200, 2400, 2.0), (1024, 768, 1.0)] {
            let disp = sample_display(2, pw, ph, scale);
            assert_eq!(
                display_stream_dimensions(&disp),
                fit_screenshot_for(pw, ph, ImageFormat::Jpeg, None),
                "display {pw}x{ph} must align to default JPEG sizing"
            );
        }

        // Warm display stream (`ensure_started_display`) and live display stream
        // (`attach_live_display`) derive identical StreamGeometry so warm-to-live promotion
        // reuses the running SCStream without restart.
        let warm_geom = StreamGeometry::from_display(&retina_16_10);
        let live_geom = StreamGeometry::from_display(&retina_16_10);
        assert_eq!((warm_geom.width, warm_geom.height), (1280, 800));
        assert!(warm_geom.matches_for_reuse(live_geom, &[10, 20], &[10]));
        assert!(!warm_geom.matches_for_reuse(live_geom, &[10], &[10, 20]));

        // A mismatched legacy 1356x848 warm stream would NOT match the 1280x800 live geometry.
        let legacy_geom = StreamGeometry {
            width: 1356,
            height: 848,
            ..warm_geom
        };
        assert!(!legacy_geom.matches_for_reuse(live_geom, &[], &[]));
    }

    #[test]
    fn all_excluded_checks_sorted_window_id_superset() {
        assert!(all_excluded(&[], &[]));
        assert!(all_excluded(&[10, 20, 30], &[]));
        assert!(all_excluded(&[10, 20, 30], &[10, 30]));
        assert!(!all_excluded(&[10, 20], &[10, 20, 30]));
        assert!(!all_excluded(&[], &[42]));
    }

    #[test]
    fn parse_idle_grace_secs_defaults_clamps_and_allows_zero() {
        assert_eq!(parse_idle_grace_secs(None), DEFAULT_WARM_IDLE_GRACE);
        assert_eq!(parse_idle_grace_secs(Some("")), DEFAULT_WARM_IDLE_GRACE);
        assert_eq!(parse_idle_grace_secs(Some("bad")), DEFAULT_WARM_IDLE_GRACE);
        assert_eq!(parse_idle_grace_secs(Some("0")), Duration::ZERO);
        assert_eq!(parse_idle_grace_secs(Some("20")), Duration::from_secs(20));
        assert_eq!(
            parse_idle_grace_secs(Some("9999")),
            Duration::from_secs(MAX_WARM_IDLE_GRACE_SECS)
        );
        let warm = WarmCaptureStream::with_idle_grace(Duration::from_secs(7));
        assert_eq!(warm.idle_grace(), Duration::from_secs(7));
    }

    #[test]
    fn warm_idle_timer_fires_resets_cancels_and_drops_cleanly() {
        let fired = Arc::new(AtomicUsize::new(0));
        let last_gen = Arc::new(AtomicU64::new(0));
        let state = Arc::new((Mutex::new(IdleTimerState::default()), Condvar::new()));
        let f_cb = Arc::clone(&fired);
        let g_cb = Arc::clone(&last_gen);
        let timer = WarmIdleTimer::new(
            Duration::from_millis(60),
            Arc::clone(&state),
            Arc::new(move |gen_id| {
                g_cb.store(gen_id, Ordering::SeqCst);
                f_cb.fetch_add(1, Ordering::SeqCst);
            }),
        );

        // 1. Arming and refreshing via touch_if_armed defers expiry until after the refreshed grace.
        assert!(timer.arm());
        std::thread::sleep(Duration::from_millis(35));
        assert_eq!(fired.load(Ordering::SeqCst), 0);
        timer.touch_if_armed();
        std::thread::sleep(Duration::from_millis(35));
        assert_eq!(
            fired.load(Ordering::SeqCst),
            0,
            "touch_if_armed should push back idle expiry"
        );
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(
            fired.load(Ordering::SeqCst),
            1,
            "idle timer should fire once after grace elapses"
        );
        assert!(last_gen.load(Ordering::SeqCst) >= 2);

        // 2. Cancelling before expiry aborts teardown completely (simulates stop/session_end/new lease).
        assert!(timer.arm());
        std::thread::sleep(Duration::from_millis(20));
        timer.cancel();
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            fired.load(Ordering::SeqCst),
            1,
            "cancel must abort pending idle grace expiry"
        );

        // 3. Zero-grace timer returns false from arm() so callers stop immediately.
        let zero_timer = WarmIdleTimer::new(
            Duration::ZERO,
            Arc::new((Mutex::new(IdleTimerState::default()), Condvar::new())),
            Arc::new(|_| {}),
        );
        assert!(!zero_timer.arm());

        // 4. Active lease suppresses arming and cancels pending expiry atomically.
        timer.set_lease_active(true);
        assert!(!timer.arm(), "arm must not arm while lease is active");
        timer.set_lease_active(false);

        // 5. Dropping an armed timer aborts and joins the worker thread immediately without firing.
        assert!(timer.arm());
        let drop_start = Instant::now();
        drop(timer);
        assert!(
            drop_start.elapsed() < Duration::from_millis(200),
            "dropping WarmIdleTimer must join promptly"
        );
        assert_eq!(fired.load(Ordering::SeqCst), 1);
    }
}
