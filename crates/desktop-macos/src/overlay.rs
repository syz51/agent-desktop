//! Native macOS live Guide Mode click-through screen overlays.
//!
//! Renders transparent, non-activating, click-through full-display `NSPanel` windows across all
//! active displays using AppKit/CoreGraphics vector drawing (`box`, `circle`, `arrow`, `pointer`,
//! and `callout` badges) with automatic TTL expiry, optional hover/click dismiss buttons for
//! `dismissible` items (in tiny non-activating corner panels so the rest of the screen remains
//! 100% click-through), and full `CGWindowID` registration so ScreenCaptureKit excludes all
//! daemon-owned overlay windows from screenshots and live streams.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use desktop_core::{ResolvedOverlayGeometry, ResolvedOverlayItem};
use desktop_proto::{ErrorCode, OverlayColor, OverlayStyle, Point, Rect, RpcError};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject};
use objc2::{AnyThread, DefinedClass, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSBackingStoreType, NSBezierPath, NSButton, NSColor, NSFont,
    NSFontAttributeName, NSForegroundColorAttributeName, NSLineCapStyle, NSLineJoinStyle, NSPanel,
    NSScreen, NSStringDrawing as _, NSStringDrawingOptions, NSStringNSExtendedStringDrawing as _,
    NSView, NSWindowCollectionBehavior, NSWindowStyleMask,
};
use objc2_foundation::{MainThreadMarker, NSDictionary, NSPoint, NSRect, NSSize, NSString};

use crate::ui::is_synthetic_event;

const OVERLAY_WINDOW_LEVEL: isize = 25; // NSStatusWindowLevel
const DISMISS_BUTTON_LEVEL: isize = 26;
const DISMISS_BUTTON_SIZE: f64 = 20.0;
const BADGE_MARGIN: f64 = 8.0;
const BADGE_GAP: f64 = 6.0;
const DISMISS_BUTTON_MARGIN: f64 = 4.0;
const GEOMETRY_EPS: f64 = 1e-3;
const MAIN_DISPATCH_TIMEOUT: Duration = Duration::from_secs(3);
const FADE_IN_DURATION: Duration = Duration::from_millis(180);
const FADE_OUT_DURATION: Duration = Duration::from_millis(140);
/// Small non-zero starting alpha for newly ordered-front panels so macOS WindowServer and
/// `SCShareableContent(..., onScreenWindowsOnly: true)` immediately see and exclude the window
/// before the first animation tick fires.
const FADE_IN_INITIAL_ALPHA: f64 = 0.02;
const PULSE_PERIOD_SECS: f64 = 1.6;
const ANIMATION_FRAME_INTERVAL: Duration = Duration::from_millis(33);

/// Shared registry of every macOS `CGWindowID` currently visible and owned by Guide Mode overlay
/// panels (both full-display drawing panels and tiny dismiss-button panels).
static OVERLAY_WINDOW_IDS: OnceLock<Mutex<Vec<u32>>> = OnceLock::new();

/// Shared registry of external companion `CGWindowID`s (e.g. a standalone `desktop copilot hud`
/// process) registered with `desktopd` via `RpcMethod::SetExcludedWindows`.
static EXTERNAL_EXCLUDED_WINDOW_IDS: OnceLock<Mutex<Vec<u32>>> = OnceLock::new();

/// Overlay IDs dismissed directly by the user via a dismissible close button, drained by
/// `DesktopEngine` so subsequent overlay RPCs or periodic reaps do not resurrect them.
static DISMISSED_OVERLAY_IDS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

/// Drain any overlay IDs dismissed by clicking a close button since the last drain.
#[must_use]
pub fn take_dismissed_overlay_ids() -> Vec<String> {
    let lock = DISMISSED_OVERLAY_IDS.get_or_init(|| Mutex::new(Vec::new()));
    lock.lock()
        .map(|mut g| std::mem::take(&mut *g))
        .unwrap_or_default()
}

fn record_dismissed_overlay_id(item_id: &str) {
    let lock = DISMISSED_OVERLAY_IDS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = lock.lock()
        && !guard.iter().any(|id| id == item_id)
    {
        guard.push(item_id.to_string());
    }
}

/// Collect every daemon-owned macOS window ID (Stop pill + Guide Mode overlay panels + Copilot
/// HUD panel + externally registered companion windows), sorted and deduplicated, for
/// `SCContentFilter(display:excludingWindows:)` self-exclusion.
#[must_use]
pub fn daemon_owned_window_ids() -> Vec<u32> {
    let mut ids = overlay_window_ids();
    if let Some(stop_id) = crate::ui::stop_panel_window_id() {
        ids.push(stop_id);
    }
    if let Some(hud_id) = crate::hud::hud_panel_window_id() {
        ids.push(hud_id);
    }
    if let Some(voice_pill_id) = crate::hud::hud_voice_pill_window_id() {
        ids.push(voice_pill_id);
    }
    ids.extend(crate::secret_prompt::secret_prompt_window_ids());
    ids.extend(external_excluded_window_ids());
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Return all currently registered external companion `CGWindowID`s (sorted, deduplicated).
#[must_use]
pub fn external_excluded_window_ids() -> Vec<u32> {
    let lock = EXTERNAL_EXCLUDED_WINDOW_IDS.get_or_init(|| Mutex::new(Vec::new()));
    lock.lock().map(|g| g.clone()).unwrap_or_default()
}

/// Replace the set of external companion `CGWindowID`s excluded from ScreenCaptureKit captures
/// and live streams. Invalidates the `SCShareableContent` cache and returns `true` when the
/// normalized set changed.
pub fn set_external_excluded_windows(window_ids: &[u32]) -> bool {
    let mut ids: Vec<u32> = window_ids.iter().copied().filter(|&id| id != 0).collect();
    ids.sort_unstable();
    ids.dedup();
    let lock = EXTERNAL_EXCLUDED_WINDOW_IDS.get_or_init(|| Mutex::new(Vec::new()));
    let changed = if let Ok(mut guard) = lock.lock() {
        if *guard != ids {
            *guard = ids;
            true
        } else {
            false
        }
    } else {
        false
    };
    if changed {
        crate::capture::invalidate_shareable_content_cache();
    }
    changed
}

/// Return all currently active Guide Mode overlay `CGWindowID`s (sorted, deduplicated).
#[must_use]
pub fn overlay_window_ids() -> Vec<u32> {
    let lock = OVERLAY_WINDOW_IDS.get_or_init(|| Mutex::new(Vec::new()));
    lock.lock().map(|g| g.clone()).unwrap_or_default()
}

fn publish_overlay_window_ids(mut ids: Vec<u32>) {
    ids.retain(|&id| id != 0);
    ids.sort_unstable();
    ids.dedup();
    let lock = OVERLAY_WINDOW_IDS.get_or_init(|| Mutex::new(Vec::new()));
    let changed = if let Ok(mut guard) = lock.lock() {
        if *guard != ids {
            *guard = ids;
            true
        } else {
            false
        }
    } else {
        false
    };
    if changed {
        crate::capture::invalidate_shareable_content_cache();
    }
}

#[derive(Debug, Clone)]
struct LiveOverlay {
    item: ResolvedOverlayItem,
    expires_at: Option<Instant>,
}

/// Shared TTL timer scheduler: a single background waiter sleeps on a `Condvar` until the
/// earliest `expires_at` across all live overlays, then triggers a main-thread prune.
struct ExpiryScheduler {
    next_deadline: Mutex<Option<Instant>>,
    cv: Condvar,
}

static EXPIRY_SCHEDULER: OnceLock<Arc<ExpiryScheduler>> = OnceLock::new();

fn schedule_next_expiry(deadline: Option<Instant>) {
    let sched = EXPIRY_SCHEDULER.get_or_init(|| {
        let sched = Arc::new(ExpiryScheduler {
            next_deadline: Mutex::new(None),
            cv: Condvar::new(),
        });
        let thread_sched = Arc::clone(&sched);
        let _ = std::thread::Builder::new()
            .name("desktopd-overlay-ttl".into())
            .spawn(move || expiry_loop(thread_sched));
        sched
    });
    if let Ok(mut guard) = sched.next_deadline.lock() {
        *guard = deadline;
        sched.cv.notify_all();
    }
}

fn expiry_loop(sched: Arc<ExpiryScheduler>) {
    let Ok(mut guard) = sched.next_deadline.lock() else {
        return;
    };
    loop {
        match *guard {
            None => {
                guard = match sched.cv.wait(guard) {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
            }
            Some(deadline) => {
                let now = Instant::now();
                if now >= deadline {
                    *guard = None;
                    drop(guard);
                    DispatchQueue::main().exec_async(|| {
                        if let Some(mtm) = MainThreadMarker::new() {
                            prune_expired_on_main(mtm);
                        }
                    });
                    guard = match sched.next_deadline.lock() {
                        Ok(g) => g,
                        Err(e) => e.into_inner(),
                    };
                } else {
                    let wait_for = deadline.saturating_duration_since(now);
                    guard = match sched.cv.wait_timeout(guard, wait_for) {
                        Ok((g, _)) => g,
                        Err(e) => e.into_inner().0,
                    };
                }
            }
        }
    }
}

/// Lightweight background ticker driving fade-in/fade-out and subtle pulse animations on the
/// main thread at ~30 FPS only while at least one overlay is fading or pulsing (0% CPU when idle).
struct AnimationScheduler {
    active: Mutex<bool>,
    cv: Condvar,
    tick_in_flight: AtomicBool,
}

static ANIMATION_SCHEDULER: OnceLock<Arc<AnimationScheduler>> = OnceLock::new();

fn set_animation_active(active: bool) {
    let sched = if active {
        ANIMATION_SCHEDULER.get_or_init(|| {
            let sched = Arc::new(AnimationScheduler {
                active: Mutex::new(false),
                cv: Condvar::new(),
                tick_in_flight: AtomicBool::new(false),
            });
            let thread_sched = Arc::clone(&sched);
            let _ = std::thread::Builder::new()
                .name("desktopd-overlay-anim".into())
                .spawn(move || animation_loop(thread_sched));
            sched
        })
    } else if let Some(sched) = ANIMATION_SCHEDULER.get() {
        sched
    } else {
        return;
    };

    if let Ok(mut guard) = sched.active.lock()
        && *guard != active
    {
        *guard = active;
        sched.cv.notify_all();
    }
}

fn animation_loop(sched: Arc<AnimationScheduler>) {
    let Ok(mut guard) = sched.active.lock() else {
        return;
    };
    loop {
        while !*guard {
            guard = match sched.cv.wait(guard) {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
        }
        let (next_guard, _) = match sched.cv.wait_timeout(guard, ANIMATION_FRAME_INTERVAL) {
            Ok(res) => res,
            Err(e) => e.into_inner(),
        };
        guard = next_guard;
        if !*guard {
            continue;
        }
        if sched
            .tick_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let sched_clone = Arc::clone(&sched);
            drop(guard);
            DispatchQueue::main().exec_async(move || {
                if let Some(mtm) = MainThreadMarker::new() {
                    tick_animations_on_main(mtm);
                }
                sched_clone.tick_in_flight.store(false, Ordering::Release);
            });
            guard = match sched.active.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
        }
    }
}

/// Whether the given overlay style renders a continuous subtle pulse emphasis.
#[must_use]
pub(crate) const fn style_pulses(style: OverlayStyle) -> bool {
    matches!(style, OverlayStyle::Circle | OverlayStyle::Pointer)
}

/// Cubic ease-out fade-in from `from_alpha` toward `1.0` over `FADE_IN_DURATION`.
/// Returns `(alpha, finished)`.
#[must_use]
pub(crate) fn step_fade_in(from_alpha: f64, elapsed: Duration) -> (f64, bool) {
    let start = from_alpha.clamp(0.0, 1.0);
    let t = (elapsed.as_secs_f64() / FADE_IN_DURATION.as_secs_f64()).clamp(0.0, 1.0);
    let eased = 1.0 - (1.0 - t).powi(3);
    let alpha = (start + (1.0 - start) * eased).clamp(0.0, 1.0);
    (alpha, t >= 1.0)
}

/// Quadratic ease-out fade-out from `from_alpha` toward `0.0` over `FADE_OUT_DURATION`.
/// Returns `(alpha, finished)`.
#[must_use]
pub(crate) fn step_fade_out(from_alpha: f64, elapsed: Duration) -> (f64, bool) {
    let start = from_alpha.clamp(0.0, 1.0);
    let t = (elapsed.as_secs_f64() / FADE_OUT_DURATION.as_secs_f64()).clamp(0.0, 1.0);
    let eased = 1.0 - (1.0 - t).powi(2);
    let alpha = (start * (1.0 - eased)).clamp(0.0, 1.0);
    (alpha, t >= 1.0)
}

/// Smooth periodic pulse wave in `[0.0, 1.0]` with period `PULSE_PERIOD_SECS`.
#[must_use]
pub(crate) fn pulse_wave(elapsed: Duration) -> f64 {
    let phase = (elapsed.as_secs_f64() / PULSE_PERIOD_SECS) * std::f64::consts::TAU;
    (0.5 - 0.5 * phase.cos()).clamp(0.0, 1.0)
}

/// Public entry point called from Tokio/worker threads via `MacOsBackend::set_overlay_annotations`.
///
/// Waits briefly for the main thread to finish updating panels and registering their `CGWindowID`s
/// so any immediately following screenshot is guaranteed to exclude the newly created windows.
pub fn set_overlay_annotations(items: &[ResolvedOverlayItem]) -> Result<(), RpcError> {
    let owned = items.to_vec();
    let (tx, rx) = mpsc::sync_channel::<()>(1);
    DispatchQueue::main().exec_async(move || {
        if let Some(mtm) = MainThreadMarker::new() {
            apply_overlay_annotations_on_main(mtm, owned);
        }
        let _ = tx.send(());
    });
    rx.recv_timeout(MAIN_DISPATCH_TIMEOUT).map_err(|_| {
        RpcError::new(
            ErrorCode::Timeout,
            "timed out applying macOS Guide Mode overlay on main thread",
        )
    })
}

/// Public entry point called from Tokio/worker threads via `MacOsBackend::clear_overlay_annotations`.
///
/// Smoothly fades out visible overlay panels (preserving in-flight fade-outs and keeping fading
/// panels excluded from ScreenCaptureKit until `orderOut` completes). Immediate shutdown / Esc
/// kill-switch paths call [`clear_overlay_annotations_on_main`] directly.
pub fn clear_overlay_annotations() -> Result<(), RpcError> {
    let (tx, rx) = mpsc::sync_channel::<()>(1);
    DispatchQueue::main().exec_async(move || {
        fade_out_overlay_annotations_on_main();
        let _ = tx.send(());
    });
    rx.recv_timeout(MAIN_DISPATCH_TIMEOUT).map_err(|_| {
        RpcError::new(
            ErrorCode::Timeout,
            "timed out clearing macOS Guide Mode overlay on main thread",
        )
    })
}

fn fade_out_overlay_annotations_on_main() {
    let now = Instant::now();
    let any_fading_out = GUIDE_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.items.clear();
        st.pulse_epoch = None;
        st.dismiss_panels.clear();
        let mut visible_window_ids = Vec::with_capacity(st.display_panels.len());
        let mut any_fading = false;
        for dp in &mut st.display_panels {
            dp.has_pulsing_items = false;
            if dp.is_visible {
                if !matches!(dp.fade, PanelFade::FadingOut { .. }) {
                    dp.fade = PanelFade::FadingOut {
                        started_at: now,
                        from_alpha: dp.alpha,
                    };
                }
                visible_window_ids.push(dp.window_id);
                any_fading = true;
            }
        }
        publish_overlay_window_ids(visible_window_ids);
        any_fading
    });
    set_animation_active(any_fading_out);
    schedule_next_expiry(None);
}

/// Clear all active Guide Mode overlay panels directly on the AppKit main thread (also called on shutdown).
pub fn clear_overlay_annotations_on_main() {
    GUIDE_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.items.clear();
        st.pulse_epoch = None;
        for p in &mut st.display_panels {
            p.fade = PanelFade::None;
            p.alpha = 0.0;
            p.is_visible = false;
            p.has_pulsing_items = false;
            p.panel.setAlphaValue(0.0);
            p.panel.orderOut(None);
            p.canvas.clear_items();
        }
        st.dismiss_panels.clear();
        // Publish empty visible IDs so ScreenCaptureKit never treats hidden panels as excluded.
        publish_overlay_window_ids(Vec::new());
    });
    set_animation_active(false);
    schedule_next_expiry(None);
}

fn tick_animations_on_main(_mtm: MainThreadMarker) {
    let now = Instant::now();
    let keep_animating = GUIDE_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut keep_animating = false;
        let mut visibility_changed = false;
        let pulse = st.pulse_epoch.map_or(0.0, |epoch| {
            pulse_wave(now.saturating_duration_since(epoch))
        });

        for dp in &mut st.display_panels {
            match dp.fade {
                PanelFade::FadingIn {
                    started_at,
                    from_alpha,
                } => {
                    let (alpha, done) =
                        step_fade_in(from_alpha, now.saturating_duration_since(started_at));
                    dp.alpha = alpha;
                    dp.panel.setAlphaValue(alpha);
                    if done {
                        dp.fade = PanelFade::None;
                    } else {
                        keep_animating = true;
                    }
                }
                PanelFade::FadingOut {
                    started_at,
                    from_alpha,
                } => {
                    let (alpha, done) =
                        step_fade_out(from_alpha, now.saturating_duration_since(started_at));
                    dp.alpha = alpha;
                    dp.panel.setAlphaValue(alpha);
                    if done {
                        dp.fade = PanelFade::None;
                        dp.is_visible = false;
                        dp.has_pulsing_items = false;
                        dp.panel.orderOut(None);
                        dp.canvas.clear_items();
                        visibility_changed = true;
                    } else {
                        keep_animating = true;
                    }
                }
                PanelFade::None => {}
            }

            if dp.is_visible
                && dp.has_pulsing_items
                && !matches!(dp.fade, PanelFade::FadingOut { .. })
            {
                dp.canvas.set_pulse_phase(pulse);
                keep_animating = true;
            }
        }

        for dismiss in &mut st.dismiss_panels {
            if let PanelFade::FadingIn {
                started_at,
                from_alpha,
            } = dismiss.fade
            {
                let (alpha, done) =
                    step_fade_in(from_alpha, now.saturating_duration_since(started_at));
                dismiss.alpha = alpha;
                dismiss.panel.setAlphaValue(alpha);
                if done {
                    dismiss.fade = PanelFade::None;
                } else {
                    keep_animating = true;
                }
            }
        }

        if visibility_changed {
            let mut visible_ids =
                Vec::with_capacity(st.display_panels.len() + st.dismiss_panels.len());
            for dp in &st.display_panels {
                if dp.is_visible {
                    visible_ids.push(dp.window_id);
                }
            }
            for dismiss in &st.dismiss_panels {
                visible_ids.push(dismiss.window_id);
            }
            publish_overlay_window_ids(visible_ids);
        }

        if !keep_animating {
            st.pulse_epoch = None;
        }
        keep_animating
    });
    set_animation_active(keep_animating);
}

fn apply_overlay_annotations_on_main(mtm: MainThreadMarker, items: Vec<ResolvedOverlayItem>) {
    let now = Instant::now();
    let live: Vec<LiveOverlay> = items
        .into_iter()
        .map(|item| {
            let expires_at = item.ttl_ms.map(|ms| now + Duration::from_millis(ms.max(1)));
            LiveOverlay { item, expires_at }
        })
        .collect();

    GUIDE_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.items = live;
        sync_panels_on_main(mtm, &mut st);
    });
}

fn prune_expired_on_main(mtm: MainThreadMarker) {
    let now = Instant::now();
    GUIDE_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        let before = st.items.len();
        st.items
            .retain(|entry| entry.expires_at.is_none_or(|exp| now < exp));
        if st.items.len() != before {
            sync_panels_on_main(mtm, &mut st);
        } else {
            let next = earliest_expiry(&st.items);
            schedule_next_expiry(next);
        }
    });
}

fn dismiss_item_on_main(mtm: MainThreadMarker, item_id: &str) {
    GUIDE_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        let before = st.items.len();
        st.items.retain(|entry| entry.item.id != item_id);
        if st.items.len() != before {
            record_dismissed_overlay_id(item_id);
            sync_panels_on_main(mtm, &mut st);
        }
    });
}

fn earliest_expiry(items: &[LiveOverlay]) -> Option<Instant> {
    items.iter().filter_map(|e| e.expires_at).min()
}

/// Convert an AppKit bottom-left screen frame into CoreGraphics global top-left coordinates.
#[must_use]
pub(crate) fn appkit_frame_to_cg_rect(frame: Rect, primary_screen_height: f64) -> Rect {
    Rect {
        x: frame.x,
        y: primary_screen_height - (frame.y + frame.height),
        width: frame.width,
        height: frame.height,
    }
}

/// Convert a CoreGraphics global top-left rect into AppKit global bottom-left coordinates.
#[must_use]
pub(crate) fn cg_rect_to_appkit_rect(cg: Rect, primary_screen_height: f64) -> Rect {
    Rect {
        x: cg.x,
        y: primary_screen_height - (cg.y + cg.height),
        width: cg.width,
        height: cg.height,
    }
}

/// Translate a global CoreGraphics rect into a flipped view's local coordinates for a display.
#[must_use]
pub(crate) fn cg_rect_to_view_local(cg: Rect, screen_cg_bounds: Rect) -> Rect {
    Rect {
        x: cg.x - screen_cg_bounds.x,
        y: cg.y - screen_cg_bounds.y,
        width: cg.width,
        height: cg.height,
    }
}

/// Translate a global CoreGraphics point into a flipped view's local coordinates for a display.
#[must_use]
pub(crate) fn cg_point_to_view_local(pt: Point, screen_cg_bounds: Rect) -> Point {
    Point {
        x: pt.x - screen_cg_bounds.x,
        y: pt.y - screen_cg_bounds.y,
    }
}

/// Convert a display's AppKit `frame` and `visibleFrame` into flipped view-local visible bounds
/// (excluding the macOS menu bar/notch and Dock).
#[must_use]
pub(crate) fn visible_frame_to_local_rect(
    appkit_frame: Rect,
    appkit_visible: Rect,
    primary_screen_height: f64,
) -> Rect {
    let screen_cg = appkit_frame_to_cg_rect(appkit_frame, primary_screen_height);
    let visible_cg = appkit_frame_to_cg_rect(appkit_visible, primary_screen_height);
    let raw_local = cg_rect_to_view_local(visible_cg, screen_cg);
    let max_w = screen_cg.width.max(0.0);
    let max_h = screen_cg.height.max(0.0);
    let x0 = raw_local.x.clamp(0.0, max_w);
    let y0 = raw_local.y.clamp(0.0, max_h);
    let x1 = (raw_local.x + raw_local.width).clamp(x0, max_w);
    let y1 = (raw_local.y + raw_local.height).clamp(y0, max_h);
    let width = x1 - x0;
    let height = y1 - y0;
    if width <= 0.0 || height <= 0.0 {
        Rect {
            x: 0.0,
            y: 0.0,
            width: max_w,
            height: max_h,
        }
    } else {
        Rect {
            x: x0,
            y: y0,
            width,
            height,
        }
    }
}

#[must_use]
fn rect_approx_eq(a: Rect, b: Rect, eps: f64) -> bool {
    (a.x - b.x).abs() <= eps
        && (a.y - b.y).abs() <= eps
        && (a.width - b.width).abs() <= eps
        && (a.height - b.height).abs() <= eps
}

fn rect_to_ns_rect(r: Rect) -> NSRect {
    NSRect::new(NSPoint::new(r.x, r.y), NSSize::new(r.width, r.height))
}

fn ns_rect_to_rect(r: NSRect) -> Rect {
    Rect {
        x: r.origin.x,
        y: r.origin.y,
        width: r.size.width,
        height: r.size.height,
    }
}

/// Summary of an existing full-display overlay panel used for in-place reuse planning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ExistingPanelSlot {
    pub appkit_frame: Rect,
    pub is_visible: bool,
}

/// Strategy for reconciling existing full-display overlay panels against the active display set
/// so unchanged monitors reuse their existing `NSPanel` and `CGWindowID` in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PanelReuseOp {
    /// Reuse existing panel at `existing_idx` in place without moving/resizing or churning `CGWindowID`.
    ReuseExact { existing_idx: usize },
    /// Reuse existing panel at `existing_idx` after resizing/repositioning (`CGWindowID` preserved).
    ReuseAndResize { existing_idx: usize },
    /// Allocate a new full-display `NSPanel`.
    CreateNew,
}

/// Match active display AppKit frames against existing panels to maximize in-place reuse.
///
/// Exact frame matches are always paired first (same-index preferred, then reordered displays).
/// Remaining displays reuse visible existing panels before hidden ones so a resolution change on
/// an active monitor preserves its `CGWindowID` without flashing, and any unreferenced existing
/// panels are dropped by the caller.
#[must_use]
pub(crate) fn plan_display_panel_reuse(
    existing: &[ExistingPanelSlot],
    target_frames: &[Rect],
) -> Vec<PanelReuseOp> {
    let mut used = vec![false; existing.len()];
    let mut ops: Vec<Option<PanelReuseOp>> = vec![None; target_frames.len()];

    // Pass 1a: prefer exact same-index frame matches to keep ordering completely stable.
    for (t_idx, t_frame) in target_frames.iter().enumerate() {
        if t_idx < existing.len()
            && !used[t_idx]
            && rect_approx_eq(existing[t_idx].appkit_frame, *t_frame, GEOMETRY_EPS)
        {
            used[t_idx] = true;
            ops[t_idx] = Some(PanelReuseOp::ReuseExact {
                existing_idx: t_idx,
            });
        }
    }

    // Pass 1b: match reordered displays by exact AppKit frame (e.g. when macOS reorders NSScreen).
    for (t_idx, t_frame) in target_frames.iter().enumerate() {
        if ops[t_idx].is_some() {
            continue;
        }
        if let Some(e_idx) = existing.iter().enumerate().position(|(i, slot)| {
            !used[i] && rect_approx_eq(slot.appkit_frame, *t_frame, GEOMETRY_EPS)
        }) {
            used[e_idx] = true;
            ops[t_idx] = Some(PanelReuseOp::ReuseExact {
                existing_idx: e_idx,
            });
        }
    }

    // Pass 2: reuse remaining existing panels with a frame update before creating new windows,
    // preferring currently visible panels so a live display resize keeps its CGWindowID.
    for slot in &mut ops {
        if slot.is_some() {
            continue;
        }
        let candidate = existing
            .iter()
            .enumerate()
            .position(|(i, p)| !used[i] && p.is_visible)
            .or_else(|| used.iter().position(|&u| !u));
        if let Some(e_idx) = candidate {
            used[e_idx] = true;
            *slot = Some(PanelReuseOp::ReuseAndResize {
                existing_idx: e_idx,
            });
        } else {
            *slot = Some(PanelReuseOp::CreateNew);
        }
    }

    ops.into_iter()
        .map(|o| o.unwrap_or(PanelReuseOp::CreateNew))
        .collect()
}

/// Assign an overlay item to a single owning display index so items near multi-display borders
/// never produce duplicate clamped badges or place dismiss buttons on the wrong monitor.
#[must_use]
pub(crate) fn assign_item_to_screen_index(
    item: &ResolvedOverlayItem,
    screen_cg_rects: &[Rect],
) -> Option<usize> {
    if screen_cg_rects.is_empty() {
        return None;
    }
    let anchor = item.geometry.anchor_point();
    if let Some(idx) = screen_cg_rects.iter().position(|r| r.contains(anchor)) {
        return Some(idx);
    }
    if let ResolvedOverlayGeometry::Rect(target) = item.geometry {
        let best_overlap = screen_cg_rects
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                let ix0 = target.x.max(s.x);
                let iy0 = target.y.max(s.y);
                let ix1 = (target.x + target.width).min(s.x + s.width);
                let iy1 = (target.y + target.height).min(s.y + s.height);
                let area = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
                (area > 0.0).then_some((idx, area))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(idx, _)| idx);
        if best_overlap.is_some() {
            return best_overlap;
        }
    }
    // Fallback for off-screen coordinates: pick the display nearest to `anchor`.
    screen_cg_rects
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let dist_sq = |s: &Rect| {
                let dx = if anchor.x < s.x {
                    s.x - anchor.x
                } else if anchor.x > s.x + s.width {
                    anchor.x - (s.x + s.width)
                } else {
                    0.0
                };
                let dy = if anchor.y < s.y {
                    s.y - anchor.y
                } else if anchor.y > s.y + s.height {
                    anchor.y - (s.y + s.height)
                } else {
                    0.0
                };
                dx * dx + dy * dy
            };
            dist_sq(a).total_cmp(&dist_sq(b))
        })
        .map(|(idx, _)| idx)
}

/// Compute allowed `(min_x, max_x, min_y, max_y)` origin bounds for a rect of size `(w, h)`
/// inside `bounds` while respecting `margin` whenever the rect fits.
#[must_use]
fn clamped_origin_range(
    width: f64,
    height: f64,
    bounds: Rect,
    margin: f64,
) -> (f64, f64, f64, f64) {
    let eff_mx = margin.max(0.0).min(((bounds.width - width) * 0.5).max(0.0));
    let eff_my = margin
        .max(0.0)
        .min(((bounds.height - height) * 0.5).max(0.0));
    let min_x = bounds.x + eff_mx;
    let max_x = (bounds.x + bounds.width - eff_mx - width).max(min_x);
    let min_y = bounds.y + eff_my;
    let max_y = (bounds.y + bounds.height - eff_my - height).max(min_y);
    (min_x, max_x, min_y, max_y)
}

/// Strictly clamp `rect` inside `bounds` while keeping at least `margin` padding whenever space allows.
#[must_use]
pub(crate) fn clamp_rect_to_bounds(rect: Rect, bounds: Rect, margin: f64) -> Rect {
    let width = if bounds.width > 0.0 {
        rect.width.min(bounds.width)
    } else {
        rect.width.max(0.0)
    };
    let height = if bounds.height > 0.0 {
        rect.height.min(bounds.height)
    } else {
        rect.height.max(0.0)
    };
    let (min_x, max_x, min_y, max_y) = clamped_origin_range(width, height, bounds, margin);
    Rect {
        x: rect.x.clamp(min_x, max_x),
        y: rect.y.clamp(min_y, max_y),
        width,
        height,
    }
}

#[must_use]
fn rects_collide(a: Rect, b: Rect, gap: f64) -> bool {
    const EPS: f64 = 1e-3;
    a.x + EPS < b.x + b.width + gap
        && a.x + a.width + gap > b.x + EPS
        && a.y + EPS < b.y + b.height + gap
        && a.y + a.height + gap > b.y + EPS
}

#[must_use]
fn rect_overlap_area(a: Rect, b: Rect) -> f64 {
    let ix0 = a.x.max(b.x);
    let iy0 = a.y.max(b.y);
    let ix1 = (a.x + a.width).min(b.x + b.width);
    let iy1 = (a.y + a.height).min(b.y + b.height);
    (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0)
}

fn build_candidate_coords(
    base_coord: f64,
    size: f64,
    min_coord: f64,
    max_coord: f64,
    placed: &[Rect],
    gap: f64,
    horizontal: bool,
) -> Vec<f64> {
    let mut coords = Vec::with_capacity(placed.len() * 3 + 3);
    coords.push(base_coord.clamp(min_coord, max_coord));
    coords.push(min_coord);
    coords.push(max_coord);
    for p in placed {
        let (p_start, p_len) = if horizontal {
            (p.x, p.width)
        } else {
            (p.y, p.height)
        };
        coords.push(p_start.clamp(min_coord, max_coord));
        coords.push((p_start - size - gap).clamp(min_coord, max_coord));
        coords.push((p_start + p_len + gap).clamp(min_coord, max_coord));
    }
    coords.sort_by(f64::total_cmp);
    let mut deduped: Vec<f64> = Vec::with_capacity(coords.len());
    for c in coords {
        if deduped
            .last()
            .is_none_or(|&prev| (c - prev).abs() > GEOMETRY_EPS)
        {
            deduped.push(c);
        }
    }
    deduped.sort_by(|&a, &b| {
        (a - base_coord)
            .abs()
            .total_cmp(&(b - base_coord).abs())
            .then_with(|| a.total_cmp(&b))
    });
    deduped
}

fn find_best_non_overlapping_pos(
    base: Rect,
    placed: &[Rect],
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    gap: f64,
) -> Option<Rect> {
    let xs = build_candidate_coords(base.x, base.width, min_x, max_x, placed, gap, true);
    let ys = build_candidate_coords(base.y, base.height, min_y, max_y, placed, gap, false);

    let mut best: Option<(f64, Rect)> = None;
    for &y in &ys {
        let dy = y - base.y;
        let dy2 = dy * dy;
        if let Some((best_d2, _)) = best
            && dy2 > best_d2
        {
            break;
        }
        for &x in &xs {
            let dx = x - base.x;
            let d2 = dx * dx + dy2;
            if let Some((best_d2, best_rect)) = best {
                if d2 > best_d2 {
                    break;
                }
                if (d2 - best_d2).abs() <= 1e-6
                    && (y > best_rect.y || ((y - best_rect.y).abs() <= 1e-6 && x >= best_rect.x))
                {
                    continue;
                }
            }
            let cand = Rect {
                x,
                y,
                width: base.width,
                height: base.height,
            };
            if !placed.iter().any(|p| rects_collide(cand, *p, gap)) {
                best = Some((d2, cand));
                break;
            }
        }
    }
    best.map(|(_, rect)| rect)
}

fn find_min_overlap_pos(
    base: Rect,
    placed: &[Rect],
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
) -> Rect {
    let xs = build_candidate_coords(base.x, base.width, min_x, max_x, placed, 0.0, true);
    let ys = build_candidate_coords(base.y, base.height, min_y, max_y, placed, 0.0, false);

    let mut best: Option<(f64, f64, Rect)> = None;
    for &y in &ys {
        let dy = y - base.y;
        for &x in &xs {
            let dx = x - base.x;
            let d2 = dx * dx + dy * dy;
            let cand = Rect {
                x,
                y,
                width: base.width,
                height: base.height,
            };
            let overlap: f64 = placed.iter().map(|p| rect_overlap_area(cand, *p)).sum();
            let better = match best {
                None => true,
                Some((best_overlap, best_d2, best_rect)) => {
                    overlap.total_cmp(&best_overlap).then_with(|| {
                        d2.total_cmp(&best_d2)
                            .then_with(|| y.total_cmp(&best_rect.y))
                            .then_with(|| x.total_cmp(&best_rect.x))
                    }) == std::cmp::Ordering::Less
                }
            };
            if better {
                best = Some((overlap, d2, cand));
            }
        }
    }
    best.map_or(base, |(_, _, rect)| rect)
}

/// Deterministically resolve collisions across all overlay label rects on a display via greedy
/// vertical/horizontal nudging while keeping every rect strictly clamped inside `visible_bounds`.
#[must_use]
pub(crate) fn deoverlap_badge_rects(
    desired: &[Rect],
    visible_bounds: Rect,
    margin: f64,
    gap: f64,
) -> Vec<Rect> {
    let gap = gap.max(0.0);
    let mut placed: Vec<Rect> = Vec::with_capacity(desired.len());
    for &raw in desired {
        let base = clamp_rect_to_bounds(raw, visible_bounds, margin);
        if !placed.iter().any(|p| rects_collide(base, *p, gap)) {
            placed.push(base);
            continue;
        }
        let (min_x, max_x, min_y, max_y) =
            clamped_origin_range(base.width, base.height, visible_bounds, margin);
        let chosen = find_best_non_overlapping_pos(base, &placed, min_x, max_x, min_y, max_y, gap)
            .or_else(|| {
                (gap > 0.0)
                    .then(|| {
                        find_best_non_overlapping_pos(
                            base, &placed, min_x, max_x, min_y, max_y, 0.0,
                        )
                    })
                    .flatten()
            })
            .unwrap_or_else(|| find_min_overlap_pos(base, &placed, min_x, max_x, min_y, max_y));
        placed.push(chosen);
    }
    placed
}

/// Compute the final visible-frame-clamped and de-overlapped badge rects for all items owned by a
/// single display, shared identically between `OverlayCanvasView` drawing and `DismissOverlayPanel`
/// placement so dismiss buttons stay aligned with nudged badges.
#[must_use]
pub(crate) fn layout_screen_badges(
    items: &[ResolvedOverlayItem],
    badge_sizes: &[Option<(f64, f64)>],
    screen_cg: Rect,
    visible_local: Rect,
) -> Vec<Option<Rect>> {
    let mut active_indices = Vec::with_capacity(items.len());
    let mut desired = Vec::with_capacity(items.len());
    for (idx, (item, size_opt)) in items.iter().zip(badge_sizes.iter()).enumerate() {
        if let Some(badge_size) = *size_opt {
            active_indices.push(idx);
            desired.push(compute_badge_rect_local(
                item,
                screen_cg,
                visible_local,
                badge_size,
            ));
        }
    }
    let resolved = deoverlap_badge_rects(&desired, visible_local, BADGE_MARGIN, BADGE_GAP);
    let mut out = vec![None; items.len()];
    for (idx, rect) in active_indices.into_iter().zip(resolved) {
        out[idx] = Some(rect);
    }
    out
}

/// Compute the global CoreGraphics bounding rect for a dismiss `×` button from its item's
/// already-resolved (clamped & de-overlapped) view-local badge rect, clamped inside `visible_local`.
#[must_use]
pub(crate) fn compute_dismiss_button_cg_rect_from_badge(
    badge_local: Rect,
    screen_cg: Rect,
    visible_local: Rect,
) -> Rect {
    let raw_btn = Rect {
        x: badge_local.x + badge_local.width - DISMISS_BUTTON_SIZE - 4.0,
        y: badge_local.y + (badge_local.height - DISMISS_BUTTON_SIZE) * 0.5,
        width: DISMISS_BUTTON_SIZE,
        height: DISMISS_BUTTON_SIZE,
    };
    let clamped = clamp_rect_to_bounds(raw_btn, visible_local, DISMISS_BUTTON_MARGIN);
    Rect {
        x: screen_cg.x + clamped.x,
        y: screen_cg.y + clamped.y,
        width: clamped.width,
        height: clamped.height,
    }
}

#[must_use]
pub(crate) fn compute_badge_rect_local(
    item: &ResolvedOverlayItem,
    screen_cg: Rect,
    visible_local: Rect,
    badge_size: (f64, f64),
) -> Rect {
    let (bw, bh) = badge_size;
    let margin = BADGE_MARGIN;
    let visible_top = visible_local.y + margin;
    let visible_right = visible_local.x + visible_local.width - margin;
    let visible_left = visible_local.x + margin;
    let (anchor_x, anchor_top_y, anchor_bottom_y) = match item.geometry {
        ResolvedOverlayGeometry::Rect(r) => {
            let local = cg_rect_to_view_local(r, screen_cg);
            (local.x, local.y, local.y + local.height)
        }
        ResolvedOverlayGeometry::Point(p) => {
            let local = cg_point_to_view_local(p, screen_cg);
            (local.x, local.y - 16.0, local.y + 16.0)
        }
    };

    let (raw_x, raw_y) = match item.style {
        OverlayStyle::Arrow => {
            // Place badge cleanly outside the arrow tail (above when pointing down, below when pointing up).
            let (_, tip_y) = arrow_tip_local(item.geometry, screen_cg);
            let (tail_x, tail_y) = arrow_tail_local(item.geometry, screen_cg, visible_local);
            let badge_y = if tail_y > tip_y {
                tail_y + 6.0
            } else {
                tail_y - bh - 6.0
            };
            (tail_x - bw * 0.35, badge_y)
        }
        OverlayStyle::Pointer => {
            // Prefer right of pointer dot; flip left near the right visible edge so the badge
            // does not cover the target point.
            let right_x = anchor_x + 24.0;
            let x = if right_x + bw <= visible_right {
                right_x
            } else if anchor_x - 24.0 - bw >= visible_left {
                anchor_x - 24.0 - bw
            } else {
                right_x
            };
            (x, anchor_top_y - bh * 0.25)
        }
        OverlayStyle::Callout => {
            // Prefer cleanly above the target; flip below if near the top visible edge/menu bar.
            if anchor_top_y - bh - 12.0 >= visible_top {
                (anchor_x, anchor_top_y - bh - 12.0)
            } else {
                (anchor_x, anchor_bottom_y + 12.0)
            }
        }
        OverlayStyle::Box | OverlayStyle::Circle => {
            if anchor_top_y - bh - 8.0 >= visible_top {
                (anchor_x, anchor_top_y - bh - 8.0)
            } else {
                (anchor_x, anchor_bottom_y + 8.0)
            }
        }
    };

    clamp_rect_to_bounds(
        Rect {
            x: raw_x,
            y: raw_y,
            width: bw,
            height: bh,
        },
        visible_local,
        margin,
    )
}

fn arrow_tip_local(geometry: ResolvedOverlayGeometry, screen_cg: Rect) -> (f64, f64) {
    match geometry {
        ResolvedOverlayGeometry::Rect(r) => {
            let local = cg_rect_to_view_local(r, screen_cg);
            // Point at the top-center of the bounding rect.
            (local.x + local.width * 0.5, (local.y - 4.0).max(4.0))
        }
        ResolvedOverlayGeometry::Point(p) => {
            let local = cg_point_to_view_local(p, screen_cg);
            (local.x, local.y)
        }
    }
}

fn arrow_tail_local(
    geometry: ResolvedOverlayGeometry,
    screen_cg: Rect,
    visible_local: Rect,
) -> (f64, f64) {
    let (tip_x, tip_y) = arrow_tip_local(geometry, screen_cg);
    // Approach from upper-left unless too close to the visible top or left edge.
    let dx = if tip_x > visible_local.x + 80.0 {
        -46.0
    } else {
        46.0
    };
    let dy = if tip_y > visible_local.y + 80.0 {
        -46.0
    } else {
        46.0
    };
    let min_x = visible_local.x + 12.0;
    let max_x = (visible_local.x + visible_local.width - 12.0).max(min_x);
    let min_y = visible_local.y + 12.0;
    let max_y = (visible_local.y + visible_local.height - 12.0).max(min_y);
    (
        (tip_x + dx).clamp(min_x, max_x),
        (tip_y + dy).clamp(min_y, max_y),
    )
}

fn effective_label(item: &ResolvedOverlayItem) -> Option<&str> {
    if let Some(label) = item.label.as_deref()
        && !label.is_empty()
    {
        return Some(label);
    }
    if item.style == OverlayStyle::Callout {
        return Some(item.id.as_str());
    }
    None
}

fn measure_badge_size(item: &ResolvedOverlayItem) -> Option<(f64, f64)> {
    let text = effective_label(item);
    if text.is_none() && !item.dismissible {
        return None;
    }
    let extra_dismiss = if item.dismissible {
        DISMISS_BUTTON_SIZE + 6.0
    } else {
        0.0
    };
    let Some(label) = text else {
        // Dismissible without text: compact square badge holding the close button.
        return Some((DISMISS_BUTTON_SIZE + 8.0, DISMISS_BUTTON_SIZE + 6.0));
    };
    let font_size = if item.style == OverlayStyle::Callout {
        13.0
    } else {
        12.0
    };
    let font = NSFont::boldSystemFontOfSize(font_size);
    let attrs = label_text_attributes(&font, &NSColor::whiteColor());
    let ns_label = NSString::from_str(label);
    // SAFETY: `attrs` is a valid NSDictionary mapping `NSAttributedStringKey` -> ObjC values.
    let text_size = unsafe { ns_label.sizeWithAttributes(Some(&attrs)) };
    let pad_x = if item.style == OverlayStyle::Callout {
        12.0
    } else {
        9.0
    };
    let pad_y = if item.style == OverlayStyle::Callout {
        7.0
    } else {
        5.0
    };
    let w = (text_size.width + pad_x * 2.0 + extra_dismiss).min(420.0);
    let h = (text_size.height + pad_y * 2.0).max(24.0);
    Some((w, h))
}

fn label_text_attributes(
    font: &NSFont,
    color: &NSColor,
) -> Retained<NSDictionary<objc2_foundation::NSAttributedStringKey, AnyObject>> {
    // SAFETY: `NSFontAttributeName` and `NSForegroundColorAttributeName` are static AppKit keys.
    let keys = unsafe { [NSFontAttributeName, NSForegroundColorAttributeName] };
    let font_obj: &AnyObject = font;
    let color_obj: &AnyObject = color;
    let objs = [font_obj, color_obj];
    NSDictionary::from_slices(&keys, &objs)
}

fn ns_color(c: OverlayColor, alpha_scale: f64) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(
        c.r.clamp(0.0, 1.0),
        c.g.clamp(0.0, 1.0),
        c.b.clamp(0.0, 1.0),
        (c.a * alpha_scale).clamp(0.0, 1.0),
    )
}

#[must_use]
fn rects_intersect(a: Rect, b: Rect) -> bool {
    a.width > 0.0
        && a.height > 0.0
        && b.width > 0.0
        && b.height > 0.0
        && a.x <= b.x + b.width
        && a.x + a.width >= b.x
        && a.y <= b.y + b.height
        && a.y + a.height >= b.y
}

#[must_use]
fn expand_rect(r: Rect, pad: f64) -> Rect {
    Rect {
        x: r.x - pad,
        y: r.y - pad,
        width: r.width + pad * 2.0,
        height: r.height + pad * 2.0,
    }
}

/// View-local dirty rect covering the maximum animated pulse extent of a `Circle` or `Pointer`
/// item so 30 FPS pulse ticks invalidate only pulsing regions via `setNeedsDisplayInRect:`.
#[must_use]
pub(crate) fn pulse_dirty_rect_local(item: &ResolvedOverlayItem, screen_cg: Rect) -> Option<Rect> {
    match item.style {
        OverlayStyle::Circle => {
            let base = target_local_rect(item.geometry, screen_cg, 48.0);
            let pad = 7.0;
            let w = (base.width + pad * 2.0).max(44.0);
            let h = (base.height + pad * 2.0).max(44.0);
            let cx = base.x + base.width * 0.5;
            let cy = base.y + base.height * 0.5;
            // Max halo expansion is 10pt per side + stroke width + 4pt safety margin.
            let margin = 16.0;
            Some(Rect {
                x: cx - w * 0.5 - margin,
                y: cy - h * 0.5 - margin,
                width: w + margin * 2.0,
                height: h + margin * 2.0,
            })
        }
        OverlayStyle::Pointer => {
            let center = cg_point_to_view_local(item.geometry.anchor_point(), screen_cg);
            // Max ripple radius is (18 + 3) + 2 + 9 = 32pt + stroke + safety margin.
            let r = 38.0;
            Some(Rect {
                x: center.x - r,
                y: center.y - r,
                width: r * 2.0,
                height: r * 2.0,
            })
        }
        OverlayStyle::Box | OverlayStyle::Arrow | OverlayStyle::Callout => None,
    }
}

/// Conservative view-local bounding rect for an item's non-badge vector graphic, used to skip
/// redrawing untouched static items during partial `drawRect:` pulse passes.
#[must_use]
pub(crate) fn item_graphic_bounds_local(
    item: &ResolvedOverlayItem,
    screen_cg: Rect,
    visible_local: Rect,
) -> Rect {
    match item.style {
        OverlayStyle::Box => expand_rect(target_local_rect(item.geometry, screen_cg, 36.0), 12.0),
        OverlayStyle::Circle | OverlayStyle::Pointer => pulse_dirty_rect_local(item, screen_cg)
            .unwrap_or(Rect {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 0.0,
            }),
        OverlayStyle::Arrow => {
            let (tip_x, tip_y) = arrow_tip_local(item.geometry, screen_cg);
            let (tail_x, tail_y) = arrow_tail_local(item.geometry, screen_cg, visible_local);
            let min_x = tip_x.min(tail_x);
            let min_y = tip_y.min(tail_y);
            let max_x = tip_x.max(tail_x);
            let max_y = tip_y.max(tail_y);
            expand_rect(
                Rect {
                    x: min_x,
                    y: min_y,
                    width: max_x - min_x,
                    height: max_y - min_y,
                },
                24.0,
            )
        }
        OverlayStyle::Callout => match item.geometry {
            ResolvedOverlayGeometry::Rect(r) => {
                expand_rect(cg_rect_to_view_local(r, screen_cg), 8.0)
            }
            ResolvedOverlayGeometry::Point(p) => {
                let pt = cg_point_to_view_local(p, screen_cg);
                Rect {
                    x: pt.x - 12.0,
                    y: pt.y - 12.0,
                    width: 24.0,
                    height: 24.0,
                }
            }
        },
    }
}

#[derive(Debug, Clone)]
struct RenderItem {
    item: ResolvedOverlayItem,
    badge_rect: Option<Rect>,
}

struct CanvasIvars {
    screen_cg: RefCell<Rect>,
    visible_local: RefCell<Rect>,
    items: RefCell<Vec<RenderItem>>,
    pulse_phase: Cell<f64>,
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopGuideCanvasView"]
    #[ivars = CanvasIvars]
    struct OverlayCanvasView;

    impl OverlayCanvasView {
        #[allow(non_snake_case)]
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[allow(non_snake_case)]
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, dirty_rect: NSRect) {
            let dirty = ns_rect_to_rect(dirty_rect);
            let screen_cg = *self.ivars().screen_cg.borrow();
            let visible_local = *self.ivars().visible_local.borrow();
            let pulse = self.ivars().pulse_phase.get();
            let items = self.ivars().items.borrow();
            for entry in items.iter() {
                let graphic_bounds =
                    item_graphic_bounds_local(&entry.item, screen_cg, visible_local);
                if rects_intersect(graphic_bounds, dirty) {
                    draw_overlay_graphic(&entry.item, screen_cg, visible_local, pulse);
                }
                if let Some(badge) = entry.badge_rect
                    && rects_intersect(expand_rect(badge, 3.0), dirty)
                {
                    draw_badge(&entry.item, badge);
                }
            }
        }
    }
);

impl OverlayCanvasView {
    fn new(
        mtm: MainThreadMarker,
        frame: NSRect,
        screen_cg: Rect,
        visible_local: Rect,
    ) -> Retained<Self> {
        let this = mtm.alloc::<Self>().set_ivars(CanvasIvars {
            screen_cg: RefCell::new(screen_cg),
            visible_local: RefCell::new(visible_local),
            items: RefCell::new(Vec::new()),
            pulse_phase: Cell::new(0.0),
        });
        // SAFETY: Standard `NSView initWithFrame:` on a freshly allocated main-thread subclass.
        unsafe { msg_send![super(this), initWithFrame: frame] }
    }

    fn set_state(
        &self,
        screen_cg: Rect,
        visible_local: Rect,
        items: Vec<RenderItem>,
        pulse_phase: f64,
    ) {
        *self.ivars().screen_cg.borrow_mut() = screen_cg;
        *self.ivars().visible_local.borrow_mut() = visible_local;
        *self.ivars().items.borrow_mut() = items;
        self.ivars().pulse_phase.set(pulse_phase);
        self.setNeedsDisplay(true);
    }

    fn set_pulse_phase(&self, pulse_phase: f64) {
        self.ivars().pulse_phase.set(pulse_phase);
        let screen_cg = *self.ivars().screen_cg.borrow();
        let items = self.ivars().items.borrow();
        for entry in items.iter() {
            if let Some(dirty) = pulse_dirty_rect_local(&entry.item, screen_cg) {
                self.setNeedsDisplayInRect(rect_to_ns_rect(dirty));
            }
        }
    }

    fn clear_items(&self) {
        self.ivars().items.borrow_mut().clear();
        self.ivars().pulse_phase.set(0.0);
        self.setNeedsDisplay(true);
    }
}

struct DismissButtonIvars {
    item_id: String,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[name = "AgentDesktopOverlayDismissTarget"]
    #[ivars = DismissButtonIvars]
    struct DismissButtonTarget;

    impl DismissButtonTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(onDismissClicked:))]
        fn on_dismiss_clicked(&self, _sender: Option<&AnyObject>) {
            let Some(mtm) = MainThreadMarker::new() else {
                return;
            };
            // Ignore synthetic clicks stamped with SYNTHETIC_MARK so agents never dismiss their
            // own Guide Mode callouts by accident.
            if let Some(ev) = NSApplication::sharedApplication(mtm).currentEvent()
                && is_synthetic_event(&ev)
            {
                return;
            }
            // Clone item_id and defer dismissal to the next main-queue turn so `self`, the
            // NSButton, and its DismissOverlayPanel are never deallocated while AppKit's action
            // dispatch is still active on the stack.
            let item_id = self.ivars().item_id.clone();
            DispatchQueue::main().exec_async(move || {
                if let Some(mtm) = MainThreadMarker::new() {
                    dismiss_item_on_main(mtm, &item_id);
                }
            });
        }
    }
);

impl DismissButtonTarget {
    fn new(item_id: String) -> Retained<Self> {
        let this = Self::alloc().set_ivars(DismissButtonIvars { item_id });
        // SAFETY: Standard NSObject `init` on a freshly allocated instance.
        unsafe { msg_send![super(this), init] }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum PanelFade {
    None,
    FadingIn {
        started_at: Instant,
        from_alpha: f64,
    },
    FadingOut {
        started_at: Instant,
        from_alpha: f64,
    },
}

struct DisplayOverlayPanel {
    panel: Retained<NSPanel>,
    canvas: Retained<OverlayCanvasView>,
    appkit_frame: Rect,
    window_id: u32,
    is_visible: bool,
    alpha: f64,
    fade: PanelFade,
    has_pulsing_items: bool,
}

impl Drop for DisplayOverlayPanel {
    fn drop(&mut self) {
        self.panel.orderOut(None);
    }
}

struct DismissOverlayPanel {
    item_id: String,
    panel: Retained<NSPanel>,
    _button: Retained<NSButton>,
    _target: Retained<DismissButtonTarget>,
    appkit_frame: Rect,
    window_id: u32,
    alpha: f64,
    fade: PanelFade,
}

impl Drop for DismissOverlayPanel {
    fn drop(&mut self) {
        self.panel.orderOut(None);
    }
}

#[derive(Default)]
struct GuideOverlayState {
    items: Vec<LiveOverlay>,
    display_panels: Vec<DisplayOverlayPanel>,
    dismiss_panels: Vec<DismissOverlayPanel>,
    pulse_epoch: Option<Instant>,
}

thread_local! {
    static GUIDE_STATE: RefCell<GuideOverlayState> = RefCell::new(GuideOverlayState::default());
}

struct ScreenGeometry {
    appkit_frame: Rect,
    screen_cg: Rect,
    visible_local: Rect,
}

fn sync_panels_on_main(mtm: MainThreadMarker, st: &mut GuideOverlayState) {
    let now = Instant::now();
    let screens = NSScreen::screens(mtm);
    let screen_count = screens.count();
    let primary_height = if screen_count > 0 {
        screens.objectAtIndex(0).frame().size.height
    } else {
        900.0
    };

    if screen_count == 0 {
        st.dismiss_panels.clear();
        st.pulse_epoch = None;
        for dp in &mut st.display_panels {
            dp.fade = PanelFade::None;
            dp.alpha = 0.0;
            dp.is_visible = false;
            dp.has_pulsing_items = false;
            dp.panel.setAlphaValue(0.0);
            dp.panel.orderOut(None);
            dp.canvas.clear_items();
        }
        publish_overlay_window_ids(Vec::new());
        set_animation_active(false);
        schedule_next_expiry(None);
        return;
    }

    if st.items.is_empty() {
        st.dismiss_panels.clear();
        st.pulse_epoch = None;
        let mut visible_window_ids = Vec::with_capacity(st.display_panels.len());
        let mut any_fading_out = false;
        for dp in &mut st.display_panels {
            dp.has_pulsing_items = false;
            if dp.is_visible {
                if !matches!(dp.fade, PanelFade::FadingOut { .. }) {
                    dp.fade = PanelFade::FadingOut {
                        started_at: now,
                        from_alpha: dp.alpha,
                    };
                }
                // Keep fading-out panel excluded from ScreenCaptureKit until orderOut completes.
                visible_window_ids.push(dp.window_id);
                any_fading_out = true;
            }
        }
        publish_overlay_window_ids(visible_window_ids);
        set_animation_active(any_fading_out);
        schedule_next_expiry(None);
        return;
    }

    let mut screen_geoms: Vec<ScreenGeometry> = Vec::with_capacity(screen_count);
    let mut screen_cg_rects: Vec<Rect> = Vec::with_capacity(screen_count);
    let mut target_appkit_frames: Vec<Rect> = Vec::with_capacity(screen_count);
    for idx in 0..screen_count {
        let screen = screens.objectAtIndex(idx);
        let appkit_frame = ns_rect_to_rect(screen.frame());
        let appkit_visible = ns_rect_to_rect(screen.visibleFrame());
        let screen_cg = appkit_frame_to_cg_rect(appkit_frame, primary_height);
        let visible_local =
            visible_frame_to_local_rect(appkit_frame, appkit_visible, primary_height);
        target_appkit_frames.push(appkit_frame);
        screen_cg_rects.push(screen_cg);
        screen_geoms.push(ScreenGeometry {
            appkit_frame,
            screen_cg,
            visible_local,
        });
    }

    // Reuse existing full-display NSPanels in place whenever display frames match so CGWindowIDs
    // stay stable and ScreenCaptureKit's SCContentFilter / SCShareableContent cache does not churn.
    let existing_slots: Vec<ExistingPanelSlot> = st
        .display_panels
        .iter()
        .map(|p| ExistingPanelSlot {
            appkit_frame: p.appkit_frame,
            is_visible: p.is_visible,
        })
        .collect();
    let plan_ops = plan_display_panel_reuse(&existing_slots, &target_appkit_frames);
    let mut old_panels: Vec<Option<DisplayOverlayPanel>> =
        st.display_panels.drain(..).map(Some).collect();
    let mut next_panels: Vec<DisplayOverlayPanel> = Vec::with_capacity(screen_count);
    let mut panel_was_resized: Vec<bool> = Vec::with_capacity(screen_count);
    for (op, geom) in plan_ops.into_iter().zip(screen_geoms.iter()) {
        let (panel, resized) = match op {
            PanelReuseOp::ReuseExact { existing_idx } => (
                old_panels[existing_idx].take().unwrap_or_else(|| {
                    create_display_panel(mtm, geom.appkit_frame, geom.screen_cg, geom.visible_local)
                }),
                false,
            ),
            PanelReuseOp::ReuseAndResize { existing_idx } => {
                if let Some(mut dp) = old_panels[existing_idx].take() {
                    let ns_frame = rect_to_ns_rect(geom.appkit_frame);
                    dp.panel.setFrame_display(ns_frame, false);
                    dp.canvas
                        .setFrame(NSRect::new(NSPoint::new(0.0, 0.0), ns_frame.size));
                    dp.appkit_frame = geom.appkit_frame;
                    (dp, true)
                } else {
                    (
                        create_display_panel(
                            mtm,
                            geom.appkit_frame,
                            geom.screen_cg,
                            geom.visible_local,
                        ),
                        false,
                    )
                }
            }
            PanelReuseOp::CreateNew => (
                create_display_panel(mtm, geom.appkit_frame, geom.screen_cg, geom.visible_local),
                false,
            ),
        };
        next_panels.push(panel);
        panel_was_resized.push(resized);
    }
    // Excess panels left in `old_panels` are ordered out cleanly by `DisplayOverlayPanel::drop`.
    drop(old_panels);
    st.display_panels = next_panels;

    let mut per_screen_items: Vec<Vec<ResolvedOverlayItem>> = vec![Vec::new(); screen_count];
    for entry in &st.items {
        if let Some(owner_idx) = assign_item_to_screen_index(&entry.item, &screen_cg_rects) {
            per_screen_items[owner_idx].push(entry.item.clone());
        }
    }

    let has_any_pulsing = st.items.iter().any(|e| style_pulses(e.item.style));
    let current_pulse = if has_any_pulsing {
        let epoch = *st.pulse_epoch.get_or_insert(now);
        pulse_wave(now.saturating_duration_since(epoch))
    } else {
        st.pulse_epoch = None;
        0.0
    };

    let mut visible_window_ids = Vec::with_capacity(screen_count + st.items.len());
    let mut desired_dismiss: Vec<(String, Rect)> = Vec::new();
    let mut any_animating = false;

    for ((dp, was_resized), (geom, screen_items)) in st
        .display_panels
        .iter_mut()
        .zip(panel_was_resized)
        .zip(screen_geoms.into_iter().zip(per_screen_items))
    {
        if screen_items.is_empty() {
            dp.has_pulsing_items = false;
            if dp.is_visible {
                if was_resized {
                    // Panel moved onto a differently sized display frame: hide immediately rather
                    // than fading out stale coordinates drawn for the previous display.
                    dp.fade = PanelFade::None;
                    dp.alpha = 0.0;
                    dp.is_visible = false;
                    dp.panel.setAlphaValue(0.0);
                    dp.panel.orderOut(None);
                    dp.canvas.clear_items();
                } else {
                    if !matches!(dp.fade, PanelFade::FadingOut { .. }) {
                        dp.fade = PanelFade::FadingOut {
                            started_at: now,
                            from_alpha: dp.alpha,
                        };
                    }
                    visible_window_ids.push(dp.window_id);
                    any_animating = true;
                }
            }
            continue;
        }

        let badge_sizes: Vec<Option<(f64, f64)>> =
            screen_items.iter().map(measure_badge_size).collect();
        let badge_rects = layout_screen_badges(
            &screen_items,
            &badge_sizes,
            geom.screen_cg,
            geom.visible_local,
        );

        let has_pulsing = screen_items.iter().any(|item| style_pulses(item.style));
        dp.has_pulsing_items = has_pulsing;
        if has_pulsing {
            any_animating = true;
        }

        for (item, badge_rect) in screen_items.iter().zip(badge_rects.iter()) {
            if item.dismissible
                && let Some(badge_local) = *badge_rect
            {
                let btn_cg = compute_dismiss_button_cg_rect_from_badge(
                    badge_local,
                    geom.screen_cg,
                    geom.visible_local,
                );
                let btn_appkit = cg_rect_to_appkit_rect(btn_cg, primary_height);
                desired_dismiss.push((item.id.clone(), btn_appkit));
            }
        }

        let render_items: Vec<RenderItem> = screen_items
            .into_iter()
            .zip(badge_rects)
            .map(|(item, badge_rect)| RenderItem { item, badge_rect })
            .collect();

        dp.canvas.set_state(
            geom.screen_cg,
            geom.visible_local,
            render_items,
            if has_pulsing { current_pulse } else { 0.0 },
        );

        if !dp.is_visible {
            // Start at a tiny non-zero alpha so ScreenCaptureKit (`onScreenWindowsOnly: true`)
            // sees and excludes this window immediately when `refresh_display_stream_exclusions` runs.
            dp.alpha = FADE_IN_INITIAL_ALPHA;
            dp.fade = PanelFade::FadingIn {
                started_at: now,
                from_alpha: FADE_IN_INITIAL_ALPHA,
            };
            dp.panel.setAlphaValue(FADE_IN_INITIAL_ALPHA);
            dp.panel.orderFrontRegardless();
            if dp.window_id == 0 {
                dp.window_id = u32::try_from(dp.panel.windowNumber()).unwrap_or(0);
            }
            dp.is_visible = true;
            any_animating = true;
        } else if matches!(dp.fade, PanelFade::FadingOut { .. }) {
            let resume_alpha = dp.alpha.max(FADE_IN_INITIAL_ALPHA);
            dp.alpha = resume_alpha;
            dp.panel.setAlphaValue(resume_alpha);
            dp.fade = PanelFade::FadingIn {
                started_at: now,
                from_alpha: resume_alpha,
            };
            any_animating = true;
        } else if matches!(dp.fade, PanelFade::FadingIn { .. }) {
            any_animating = true;
        }

        visible_window_ids.push(dp.window_id);
    }

    // Reconcile dismiss-button panels in place by `item_id` so unchanged dismissible items keep
    // their `CGWindowID` stable across updates.
    let mut old_dismiss = std::mem::take(&mut st.dismiss_panels);
    let mut next_dismiss = Vec::with_capacity(desired_dismiss.len());
    for (item_id, btn_appkit) in desired_dismiss {
        if let Some(pos) = old_dismiss.iter().position(|p| p.item_id == item_id) {
            let mut existing = old_dismiss.swap_remove(pos);
            if !rect_approx_eq(existing.appkit_frame, btn_appkit, GEOMETRY_EPS) {
                existing
                    .panel
                    .setFrame_display(rect_to_ns_rect(btn_appkit), false);
                existing.appkit_frame = btn_appkit;
            }
            if matches!(existing.fade, PanelFade::FadingIn { .. }) {
                any_animating = true;
            }
            visible_window_ids.push(existing.window_id);
            next_dismiss.push(existing);
        } else {
            let dismiss_panel = create_dismiss_panel(mtm, btn_appkit, item_id, now);
            any_animating = true;
            visible_window_ids.push(dismiss_panel.window_id);
            next_dismiss.push(dismiss_panel);
        }
    }
    // Unused dismiss panels in `old_dismiss` are ordered out cleanly on drop.
    drop(old_dismiss);
    st.dismiss_panels = next_dismiss;

    publish_overlay_window_ids(visible_window_ids);
    set_animation_active(any_animating);
    schedule_next_expiry(earliest_expiry(&st.items));
}

fn create_display_panel(
    mtm: MainThreadMarker,
    appkit_frame: Rect,
    screen_cg: Rect,
    visible_local: Rect,
) -> DisplayOverlayPanel {
    let ns_frame = rect_to_ns_rect(appkit_frame);
    let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
    let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
        NSPanel::alloc(mtm),
        ns_frame,
        style,
        NSBackingStoreType::Buffered,
        false,
    );
    panel.setLevel(OVERLAY_WINDOW_LEVEL);
    panel.setFloatingPanel(true);
    panel.setHidesOnDeactivate(false);
    panel.setOpaque(false);
    panel.setHasShadow(false);
    panel.setBackgroundColor(Some(&NSColor::clearColor()));
    panel.setAlphaValue(0.0);
    // Full-display annotation panel is strictly click-through!
    panel.setIgnoresMouseEvents(true);
    panel.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );

    let canvas = OverlayCanvasView::new(
        mtm,
        NSRect::new(NSPoint::new(0.0, 0.0), ns_frame.size),
        screen_cg,
        visible_local,
    );
    panel.setContentView(Some(&canvas));

    let window_id = u32::try_from(panel.windowNumber()).unwrap_or(0);
    DisplayOverlayPanel {
        panel,
        canvas,
        appkit_frame,
        window_id,
        is_visible: false,
        alpha: 0.0,
        fade: PanelFade::None,
        has_pulsing_items: false,
    }
}

fn create_dismiss_panel(
    mtm: MainThreadMarker,
    appkit_rect: Rect,
    item_id: String,
    now: Instant,
) -> DismissOverlayPanel {
    let frame = rect_to_ns_rect(appkit_rect);
    let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
    let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
        NSPanel::alloc(mtm),
        frame,
        style,
        NSBackingStoreType::Buffered,
        false,
    );
    panel.setLevel(DISMISS_BUTTON_LEVEL);
    panel.setFloatingPanel(true);
    panel.setHidesOnDeactivate(false);
    panel.setOpaque(false);
    panel.setHasShadow(false);
    panel.setBackgroundColor(Some(&NSColor::clearColor()));
    // Tiny non-zero initial alpha ensures WindowServer/ScreenCaptureKit (`onScreenWindowsOnly: true`)
    // sees and excludes this dismiss panel immediately when ordered front.
    panel.setAlphaValue(FADE_IN_INITIAL_ALPHA);
    // Only this tiny 20x20 corner panel receives clicks so the rest of the screen stays click-through.
    panel.setIgnoresMouseEvents(false);
    panel.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );

    let target = DismissButtonTarget::new(item_id.clone());
    let target_obj: &AnyObject = &target;
    let title = NSString::from_str("×");
    // SAFETY: `target` implements `onDismissClicked:` and is retained in `DismissOverlayPanel`
    // for the full lifetime of `button`.
    let button = unsafe {
        NSButton::buttonWithTitle_target_action(
            &title,
            Some(target_obj),
            Some(sel!(onDismissClicked:)),
            mtm,
        )
    };
    button.setFrame(NSRect::new(
        NSPoint::new(0.0, 0.0),
        NSSize::new(appkit_rect.width, appkit_rect.height),
    ));
    button.setBordered(false);
    button.setFont(Some(&NSFont::boldSystemFontOfSize(13.0)));
    button.setContentTintColor(Some(&NSColor::whiteColor()));
    if let Some(content) = panel.contentView() {
        content.addSubview(&button);
    }

    panel.orderFrontRegardless();
    let window_id = u32::try_from(panel.windowNumber()).unwrap_or(0);

    DismissOverlayPanel {
        item_id,
        panel,
        _button: button,
        _target: target,
        appkit_frame: appkit_rect,
        window_id,
        alpha: FADE_IN_INITIAL_ALPHA,
        fade: PanelFade::FadingIn {
            started_at: now,
            from_alpha: FADE_IN_INITIAL_ALPHA,
        },
    }
}

fn draw_overlay_graphic(
    item: &ResolvedOverlayItem,
    screen_cg: Rect,
    visible_local: Rect,
    pulse: f64,
) {
    match item.style {
        OverlayStyle::Box => draw_box(item, screen_cg),
        OverlayStyle::Circle => draw_circle(item, screen_cg, pulse),
        OverlayStyle::Arrow => draw_arrow(item, screen_cg, visible_local),
        OverlayStyle::Pointer => draw_pointer(item, screen_cg, pulse),
        OverlayStyle::Callout => draw_callout_anchor(item, screen_cg),
    }
}

fn target_local_rect(
    geometry: ResolvedOverlayGeometry,
    screen_cg: Rect,
    fallback_size: f64,
) -> Rect {
    match geometry {
        ResolvedOverlayGeometry::Rect(r) => cg_rect_to_view_local(r, screen_cg),
        ResolvedOverlayGeometry::Point(p) => {
            let local = cg_point_to_view_local(p, screen_cg);
            Rect {
                x: local.x - fallback_size * 0.5,
                y: local.y - fallback_size * 0.5,
                width: fallback_size,
                height: fallback_size,
            }
        }
    }
}

fn draw_box(item: &ResolvedOverlayItem, screen_cg: Rect) {
    let base = target_local_rect(item.geometry, screen_cg, 36.0);
    let pad = 3.0;
    let r = NSRect::new(
        NSPoint::new(base.x - pad, base.y - pad),
        NSSize::new(base.width + pad * 2.0, base.height + pad * 2.0),
    );
    let path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(r, 8.0, 8.0);
    ns_color(item.color, 0.14).setFill();
    path.fill();

    ns_color(item.color, 0.28).setStroke();
    path.setLineWidth(6.0);
    path.stroke();

    ns_color(item.color, 1.0).setStroke();
    path.setLineWidth(2.5);
    path.stroke();
}

fn draw_circle(item: &ResolvedOverlayItem, screen_cg: Rect, pulse: f64) {
    let pulse = pulse.clamp(0.0, 1.0);
    let base = target_local_rect(item.geometry, screen_cg, 48.0);
    let pad = 7.0;
    let w = (base.width + pad * 2.0).max(44.0);
    let h = (base.height + pad * 2.0).max(44.0);
    let cx = base.x + base.width * 0.5;
    let cy = base.y + base.height * 0.5;

    // Subtle breathing outer halo ring to catch attention on large displays.
    let halo_expand = 2.0 + pulse * 8.0;
    let halo_w = w + halo_expand * 2.0;
    let halo_h = h + halo_expand * 2.0;
    let halo = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
        NSPoint::new(cx - halo_w * 0.5, cy - halo_h * 0.5),
        NSSize::new(halo_w, halo_h),
    ));
    ns_color(item.color, 0.42 * (1.0 - 0.65 * pulse)).setStroke();
    halo.setLineWidth(2.4 - 0.8 * pulse);
    halo.stroke();

    let oval = NSRect::new(NSPoint::new(cx - w * 0.5, cy - h * 0.5), NSSize::new(w, h));
    let path = NSBezierPath::bezierPathWithOvalInRect(oval);
    ns_color(item.color, 0.12 + 0.05 * pulse).setFill();
    path.fill();

    ns_color(item.color, 0.24 + 0.14 * pulse).setStroke();
    path.setLineWidth(6.5);
    path.stroke();

    ns_color(item.color, 1.0).setStroke();
    path.setLineWidth(2.8);
    path.stroke();
}

fn draw_arrow(item: &ResolvedOverlayItem, screen_cg: Rect, visible_local: Rect) {
    let (tip_x, tip_y) = arrow_tip_local(item.geometry, screen_cg);
    let (tail_x, tail_y) = arrow_tail_local(item.geometry, screen_cg, visible_local);
    let dx = tip_x - tail_x;
    let dy = tip_y - tail_y;
    let len = (dx * dx + dy * dy).sqrt().max(1.0);
    let ux = dx / len;
    let uy = dy / len;
    let px = -uy;
    let py = ux;

    let head_len = 15.0;
    let head_half_w = 8.0;
    let shaft_end_x = tip_x - ux * (head_len * 0.7);
    let shaft_end_y = tip_y - uy * (head_len * 0.7);

    // Shaft with dark contrast outline underneath.
    let shaft = NSBezierPath::bezierPath();
    shaft.setLineCapStyle(NSLineCapStyle::Round);
    shaft.setLineJoinStyle(NSLineJoinStyle::Round);
    shaft.moveToPoint(NSPoint::new(tail_x, tail_y));
    shaft.lineToPoint(NSPoint::new(shaft_end_x, shaft_end_y));

    NSColor::colorWithSRGBRed_green_blue_alpha(0.0, 0.0, 0.0, 0.55).setStroke();
    shaft.setLineWidth(6.5);
    shaft.stroke();

    ns_color(item.color, 1.0).setStroke();
    shaft.setLineWidth(3.5);
    shaft.stroke();

    // Filled triangular arrowhead pointing at `(tip_x, tip_y)`.
    let base_x = tip_x - ux * head_len;
    let base_y = tip_y - uy * head_len;
    let head = NSBezierPath::bezierPath();
    head.setLineJoinStyle(NSLineJoinStyle::Round);
    head.moveToPoint(NSPoint::new(tip_x, tip_y));
    head.lineToPoint(NSPoint::new(
        base_x + px * head_half_w,
        base_y + py * head_half_w,
    ));
    head.lineToPoint(NSPoint::new(
        base_x - px * head_half_w,
        base_y - py * head_half_w,
    ));
    head.closePath();

    NSColor::colorWithSRGBRed_green_blue_alpha(0.0, 0.0, 0.0, 0.55).setStroke();
    head.setLineWidth(2.5);
    head.stroke();
    ns_color(item.color, 1.0).setFill();
    head.fill();
}

fn draw_pointer(item: &ResolvedOverlayItem, screen_cg: Rect, pulse: f64) {
    let pulse = pulse.clamp(0.0, 1.0);
    let center = cg_point_to_view_local(item.geometry.anchor_point(), screen_cg);

    // Subtle expanding outer pulse ripple.
    let outer_r = 18.0 + 3.0 * pulse;
    let ripple_r = outer_r + 2.0 + 9.0 * pulse;
    let ripple = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
        NSPoint::new(center.x - ripple_r, center.y - ripple_r),
        NSSize::new(ripple_r * 2.0, ripple_r * 2.0),
    ));
    ns_color(item.color, 0.45 * (1.0 - 0.75 * pulse)).setStroke();
    ripple.setLineWidth(2.0 - 0.7 * pulse);
    ripple.stroke();

    // Outer translucent breathing target ring.
    let outer = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
        NSPoint::new(center.x - outer_r, center.y - outer_r),
        NSSize::new(outer_r * 2.0, outer_r * 2.0),
    ));
    ns_color(item.color, 0.18 + 0.10 * pulse).setFill();
    outer.fill();
    ns_color(item.color, 0.90).setStroke();
    outer.setLineWidth(2.2);
    outer.stroke();

    // Crisp dark-outlined white ring + solid accent center dot anchored on the exact target point.
    let dot_r = 6.0;
    let dot = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
        NSPoint::new(center.x - dot_r, center.y - dot_r),
        NSSize::new(dot_r * 2.0, dot_r * 2.0),
    ));
    NSColor::whiteColor().setStroke();
    dot.setLineWidth(3.0);
    dot.stroke();
    ns_color(item.color, 1.0).setFill();
    dot.fill();
}

fn draw_callout_anchor(item: &ResolvedOverlayItem, screen_cg: Rect) {
    match item.geometry {
        ResolvedOverlayGeometry::Rect(r) => {
            let local = cg_rect_to_view_local(r, screen_cg);
            let frame = NSRect::new(
                NSPoint::new(local.x - 2.0, local.y - 2.0),
                NSSize::new(local.width + 4.0, local.height + 4.0),
            );
            let path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(frame, 6.0, 6.0);
            ns_color(item.color, 0.10).setFill();
            path.fill();
            ns_color(item.color, 0.90).setStroke();
            path.setLineWidth(2.0);
            path.stroke();
        }
        ResolvedOverlayGeometry::Point(p) => {
            let pt = cg_point_to_view_local(p, screen_cg);
            let r = 5.0;
            let dot = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                NSPoint::new(pt.x - r, pt.y - r),
                NSSize::new(r * 2.0, r * 2.0),
            ));
            NSColor::whiteColor().setStroke();
            dot.setLineWidth(2.5);
            dot.stroke();
            ns_color(item.color, 1.0).setFill();
            dot.fill();
        }
    }
}

fn draw_badge(item: &ResolvedOverlayItem, rect: Rect) {
    let ns_rect = NSRect::new(
        NSPoint::new(rect.x, rect.y),
        NSSize::new(rect.width, rect.height),
    );
    let radius = if item.style == OverlayStyle::Callout {
        8.0
    } else {
        6.0
    };
    let bg_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(ns_rect, radius, radius);
    let bg_color = if item.style == OverlayStyle::Callout {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.06, 0.08, 0.12, 0.92)
    } else {
        ns_color(item.color, 0.94)
    };
    bg_color.setFill();
    bg_path.fill();

    if item.style == OverlayStyle::Callout {
        ns_color(item.color, 1.0).setStroke();
        bg_path.setLineWidth(1.8);
        bg_path.stroke();
    } else {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.0, 0.0, 0.0, 0.35).setStroke();
        bg_path.setLineWidth(1.0);
        bg_path.stroke();
    }

    if let Some(label) = effective_label(item) {
        let font_size = if item.style == OverlayStyle::Callout {
            13.0
        } else {
            12.0
        };
        let pad_x = if item.style == OverlayStyle::Callout {
            12.0
        } else {
            9.0
        };
        let font = NSFont::boldSystemFontOfSize(font_size);
        let attrs = label_text_attributes(&font, &NSColor::whiteColor());
        let ns_label = NSString::from_str(label);
        // SAFETY: `attrs` is a valid NSDictionary mapping `NSAttributedStringKey` -> ObjC values.
        let text_size = unsafe { ns_label.sizeWithAttributes(Some(&attrs)) };
        let right_reserve = if item.dismissible {
            pad_x + DISMISS_BUTTON_SIZE + 6.0
        } else {
            pad_x
        };
        let max_text_w = (rect.width - pad_x - right_reserve).max(0.0);
        let text_y = rect.y + (rect.height - text_size.height) * 0.5;
        let text_rect = NSRect::new(
            NSPoint::new(rect.x + pad_x, text_y),
            NSSize::new(max_text_w, text_size.height.min(rect.height)),
        );
        let draw_opts = NSStringDrawingOptions::UsesLineFragmentOrigin
            | NSStringDrawingOptions::TruncatesLastVisibleLine;
        // SAFETY: `attrs` is valid and `drawWithRect:options:attributes:context:` runs inside
        // `drawRect:`, clipping and truncating long labels cleanly within the pill bounds.
        unsafe {
            ns_label.drawWithRect_options_attributes_context(
                text_rect,
                draw_opts,
                Some(&attrs),
                None,
            );
        }
    }

    if item.dismissible {
        // Draw subtle circular hover-pill background under the interactive dismiss panel.
        let bx = rect.x + rect.width - DISMISS_BUTTON_SIZE - 4.0;
        let by = rect.y + (rect.height - DISMISS_BUTTON_SIZE) * 0.5;
        let pill = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
            NSPoint::new(bx, by),
            NSSize::new(DISMISS_BUTTON_SIZE, DISMISS_BUTTON_SIZE),
        ));
        NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.18).setFill();
        pill.fill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appkit_and_cg_coordinate_conversion_handles_multi_display_layouts() {
        let primary_h = 900.0;
        // Primary display (1440x900)
        let primary_appkit = Rect {
            x: 0.0,
            y: 0.0,
            width: 1440.0,
            height: 900.0,
        };
        let primary_cg = appkit_frame_to_cg_rect(primary_appkit, primary_h);
        assert_eq!(
            primary_cg,
            Rect {
                x: 0.0,
                y: 0.0,
                width: 1440.0,
                height: 900.0
            }
        );
        assert_eq!(
            cg_rect_to_appkit_rect(primary_cg, primary_h),
            primary_appkit
        );

        // Secondary display on right, taller (1920x1080) bottom-aligned -> extends above primary (cg y = -180)
        let right_appkit = Rect {
            x: 1440.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let right_cg = appkit_frame_to_cg_rect(right_appkit, primary_h);
        assert_eq!(
            right_cg,
            Rect {
                x: 1440.0,
                y: -180.0,
                width: 1920.0,
                height: 1080.0
            }
        );
        assert_eq!(cg_rect_to_appkit_rect(right_cg, primary_h), right_appkit);

        // A global CG rect at the top-left of the secondary display maps to (10, 20) in view-local flipped coords.
        let target_cg = Rect {
            x: 1450.0,
            y: -160.0,
            width: 100.0,
            height: 40.0,
        };
        let local = cg_rect_to_view_local(target_cg, right_cg);
        assert_eq!(
            local,
            Rect {
                x: 10.0,
                y: 20.0,
                width: 100.0,
                height: 40.0
            }
        );
    }

    #[test]
    fn screen_assignment_picks_single_owning_display_even_near_shared_border() {
        let screens = [
            Rect {
                x: 0.0,
                y: 0.0,
                width: 1440.0,
                height: 900.0,
            },
            Rect {
                x: 1440.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            },
        ];
        // Item on secondary display, only 10 pt from shared border (x = 1450) -> must belong ONLY
        // to screen 1, never duplicating onto screen 0.
        let near_border = ResolvedOverlayItem {
            id: "ov-border".into(),
            geometry: ResolvedOverlayGeometry::Rect(Rect {
                x: 1450.0,
                y: 300.0,
                width: 120.0,
                height: 40.0,
            }),
            style: OverlayStyle::Callout,
            label: Some("Save".into()),
            color: OverlayStyle::Callout.default_color(),
            ttl_ms: Some(5000),
            dismissible: true,
        };
        assert_eq!(assign_item_to_screen_index(&near_border, &screens), Some(1));

        // Item on primary display near right edge (x = 1400) -> belongs ONLY to screen 0.
        let primary_edge = ResolvedOverlayItem {
            id: "ov-primary".into(),
            geometry: ResolvedOverlayGeometry::Point(Point {
                x: 1430.0,
                y: 200.0,
            }),
            style: OverlayStyle::Pointer,
            label: None,
            color: OverlayStyle::Pointer.default_color(),
            ttl_ms: None,
            dismissible: false,
        };
        assert_eq!(
            assign_item_to_screen_index(&primary_edge, &screens),
            Some(0)
        );
    }

    #[test]
    fn overlay_window_id_registry_dedups_and_sorts() {
        publish_overlay_window_ids(vec![0, 42, 17, 42]);
        assert_eq!(overlay_window_ids(), vec![17, 42]);
        publish_overlay_window_ids(vec![]);
        assert!(overlay_window_ids().is_empty());
    }

    fn assert_strictly_inside(inner: Rect, outer: Rect) {
        const EPS: f64 = 1e-6;
        assert!(
            inner.x + EPS >= outer.x,
            "left edge clipped: inner={inner:?} outer={outer:?}"
        );
        assert!(
            inner.y + EPS >= outer.y,
            "top edge clipped: inner={inner:?} outer={outer:?}"
        );
        assert!(
            inner.x + inner.width <= outer.x + outer.width + EPS,
            "right edge clipped: inner={inner:?} outer={outer:?}"
        );
        assert!(
            inner.y + inner.height <= outer.y + outer.height + EPS,
            "bottom edge clipped: inner={inner:?} outer={outer:?}"
        );
    }

    fn assert_no_pairwise_overlap(rects: &[Rect], min_gap: f64) {
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                assert!(
                    !rects_collide(rects[i], rects[j], min_gap),
                    "rects[{i}]={:?} collides with rects[{j}]={:?} (gap={min_gap})",
                    rects[i],
                    rects[j]
                );
            }
        }
    }

    fn make_item(
        id: &str,
        geometry: ResolvedOverlayGeometry,
        style: OverlayStyle,
        label: &str,
        dismissible: bool,
    ) -> ResolvedOverlayItem {
        ResolvedOverlayItem {
            id: id.into(),
            geometry,
            style,
            label: Some(label.into()),
            color: style.default_color(),
            ttl_ms: Some(5000),
            dismissible,
        }
    }

    #[test]
    fn visible_frame_conversion_handles_menu_bar_dock_and_mixed_multi_monitor() {
        // Primary 2560x1440 monitor: 25pt menu bar at top, 70pt Dock at bottom.
        let primary_h = 1440.0;
        let primary_frame = Rect {
            x: 0.0,
            y: 0.0,
            width: 2560.0,
            height: 1440.0,
        };
        let primary_visible = Rect {
            x: 0.0,
            y: 70.0,
            width: 2560.0,
            height: 1345.0,
        };
        assert_eq!(
            visible_frame_to_local_rect(primary_frame, primary_visible, primary_h),
            Rect {
                x: 0.0,
                y: 25.0,
                width: 2560.0,
                height: 1345.0,
            }
        );

        // Secondary 1728x1117 MacBook display on the right, vertically offset (y=100) with 38pt notch/menu bar.
        let right_frame = Rect {
            x: 2560.0,
            y: 100.0,
            width: 1728.0,
            height: 1117.0,
        };
        let right_visible = Rect {
            x: 2560.0,
            y: 100.0,
            width: 1728.0,
            height: 1079.0,
        };
        assert_eq!(
            visible_frame_to_local_rect(right_frame, right_visible, primary_h),
            Rect {
                x: 0.0,
                y: 38.0,
                width: 1728.0,
                height: 1079.0,
            }
        );

        // Secondary 1728x1117 display on the left with a 68pt left Dock + 38pt top menu bar.
        let left_frame = Rect {
            x: -1728.0,
            y: 323.0,
            width: 1728.0,
            height: 1117.0,
        };
        let left_visible = Rect {
            x: -1660.0,
            y: 323.0,
            width: 1660.0,
            height: 1079.0,
        };
        assert_eq!(
            visible_frame_to_local_rect(left_frame, left_visible, primary_h),
            Rect {
                x: 68.0,
                y: 38.0,
                width: 1660.0,
                height: 1079.0,
            }
        );
    }

    #[test]
    fn edge_clamping_keeps_badges_and_dismiss_buttons_inside_all_four_visible_edges() {
        // Test both primary (2560x1440) and offset secondary (1728x1117) monitors with menu bar + Dock insets.
        let primary_h = 1440.0;
        let setups = [
            (
                Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 2560.0,
                    height: 1440.0,
                },
                Rect {
                    x: 64.0,
                    y: 72.0,
                    width: 2496.0,
                    height: 1343.0,
                },
            ),
            (
                Rect {
                    x: 2560.0,
                    y: 100.0,
                    width: 1728.0,
                    height: 1117.0,
                },
                Rect {
                    x: 2560.0,
                    y: 100.0,
                    width: 1728.0,
                    height: 1079.0,
                },
            ),
        ];

        for (appkit_frame, appkit_visible) in setups {
            let screen_cg = appkit_frame_to_cg_rect(appkit_frame, primary_h);
            let visible_cg = appkit_frame_to_cg_rect(appkit_visible, primary_h);
            let visible_local =
                visible_frame_to_local_rect(appkit_frame, appkit_visible, primary_h);

            // Targets placed right against all four outer edges (including under menu bar & Dock).
            let edge_items = vec![
                make_item(
                    "top-edge",
                    ResolvedOverlayGeometry::Rect(Rect {
                        x: screen_cg.x + 200.0,
                        y: screen_cg.y + 4.0,
                        width: 40.0,
                        height: 22.0,
                    }),
                    OverlayStyle::Callout,
                    "Top edge callout",
                    true,
                ),
                make_item(
                    "bottom-edge",
                    ResolvedOverlayGeometry::Rect(Rect {
                        x: screen_cg.x + 400.0,
                        y: screen_cg.y + screen_cg.height - 24.0,
                        width: 40.0,
                        height: 24.0,
                    }),
                    OverlayStyle::Box,
                    "Bottom Dock edge",
                    true,
                ),
                make_item(
                    "left-edge",
                    ResolvedOverlayGeometry::Point(Point {
                        x: screen_cg.x + 2.0,
                        y: screen_cg.y + 300.0,
                    }),
                    OverlayStyle::Arrow,
                    "Left Dock edge",
                    true,
                ),
                make_item(
                    "right-edge",
                    ResolvedOverlayGeometry::Point(Point {
                        x: screen_cg.x + screen_cg.width - 4.0,
                        y: screen_cg.y + 500.0,
                    }),
                    OverlayStyle::Pointer,
                    "Right edge pointer",
                    true,
                ),
            ];
            let sizes = vec![
                Some((180.0, 28.0)),
                Some((160.0, 26.0)),
                Some((150.0, 26.0)),
                Some((170.0, 26.0)),
            ];

            let badges = layout_screen_badges(&edge_items, &sizes, screen_cg, visible_local);
            for badge_opt in badges {
                let badge = badge_opt.expect("every labeled edge item gets a badge rect");
                assert_strictly_inside(badge, visible_local);

                let dismiss_cg =
                    compute_dismiss_button_cg_rect_from_badge(badge, screen_cg, visible_local);
                assert_strictly_inside(dismiss_cg, visible_cg);
            }
        }
    }

    #[test]
    fn deoverlap_resolves_adjacent_horizontal_toolbar_buttons_and_aligns_dismiss_panels() {
        let screen_cg = Rect {
            x: 0.0,
            y: 0.0,
            width: 2560.0,
            height: 1440.0,
        };
        let visible_local = Rect {
            x: 0.0,
            y: 25.0,
            width: 2560.0,
            height: 1345.0,
        };
        // Three adjacent 28x28 toolbar buttons side by side (e.g. @e401/@e402/@e403).
        let items = vec![
            make_item(
                "tb-1",
                ResolvedOverlayGeometry::Rect(Rect {
                    x: 100.0,
                    y: 72.0,
                    width: 28.0,
                    height: 28.0,
                }),
                OverlayStyle::Box,
                "Back",
                true,
            ),
            make_item(
                "tb-2",
                ResolvedOverlayGeometry::Rect(Rect {
                    x: 132.0,
                    y: 72.0,
                    width: 28.0,
                    height: 28.0,
                }),
                OverlayStyle::Box,
                "Forward",
                true,
            ),
            make_item(
                "tb-3",
                ResolvedOverlayGeometry::Rect(Rect {
                    x: 164.0,
                    y: 72.0,
                    width: 28.0,
                    height: 28.0,
                }),
                OverlayStyle::Box,
                "Reload",
                true,
            ),
        ];
        let sizes = vec![Some((84.0, 26.0)), Some((96.0, 26.0)), Some((90.0, 26.0))];

        let run1 = layout_screen_badges(&items, &sizes, screen_cg, visible_local);
        let run2 = layout_screen_badges(&items, &sizes, screen_cg, visible_local);
        assert_eq!(run1, run2, "de-overlap layout must be deterministic");

        let resolved: Vec<Rect> = run1.into_iter().map(Option::unwrap).collect();
        for &r in &resolved {
            assert_strictly_inside(r, visible_local);
        }
        assert_no_pairwise_overlap(&resolved, BADGE_GAP);

        // Verify each dismiss button panel aligns strictly with its item's shifted badge pill.
        for badge in &resolved {
            let btn_cg =
                compute_dismiss_button_cg_rect_from_badge(*badge, screen_cg, visible_local);
            let expected_x = badge.x + badge.width - DISMISS_BUTTON_SIZE - 4.0;
            let expected_y = badge.y + (badge.height - DISMISS_BUTTON_SIZE) * 0.5;
            assert!((btn_cg.x - expected_x).abs() < 1e-6);
            assert!((btn_cg.y - expected_y).abs() < 1e-6);
        }
    }

    #[test]
    fn deoverlap_resolves_adjacent_vertical_targets() {
        let visible_local = Rect {
            x: 0.0,
            y: 25.0,
            width: 1728.0,
            height: 1092.0,
        };
        let desired = vec![
            Rect {
                x: 40.0,
                y: 120.0,
                width: 140.0,
                height: 26.0,
            },
            Rect {
                x: 40.0,
                y: 136.0,
                width: 140.0,
                height: 26.0,
            },
            Rect {
                x: 40.0,
                y: 152.0,
                width: 140.0,
                height: 26.0,
            },
            Rect {
                x: 40.0,
                y: 168.0,
                width: 140.0,
                height: 26.0,
            },
        ];

        let resolved = deoverlap_badge_rects(&desired, visible_local, BADGE_MARGIN, BADGE_GAP);
        assert_eq!(resolved.len(), desired.len());
        for &r in &resolved {
            assert_strictly_inside(r, visible_local);
        }
        assert_no_pairwise_overlap(&resolved, BADGE_GAP);
    }

    #[test]
    fn deoverlap_resolves_clustered_labels_at_screen_corners_with_clamping() {
        let visible_local = Rect {
            x: 0.0,
            y: 38.0,
            width: 1728.0,
            height: 1079.0,
        };
        // 5 identical labels clustered at the top-right corner (blocked by top menu bar and right edge).
        let top_right_cluster = vec![
            Rect {
                x: 1700.0,
                y: 10.0,
                width: 130.0,
                height: 26.0,
            };
            5
        ];
        let resolved_tr =
            deoverlap_badge_rects(&top_right_cluster, visible_local, BADGE_MARGIN, BADGE_GAP);
        for &r in &resolved_tr {
            assert_strictly_inside(r, visible_local);
        }
        assert_no_pairwise_overlap(&resolved_tr, BADGE_GAP);

        // 5 identical labels clustered at the bottom-left corner (blocked by bottom Dock and left edge).
        let bottom_left_cluster = vec![
            Rect {
                x: -20.0,
                y: 1200.0,
                width: 130.0,
                height: 26.0,
            };
            5
        ];
        let resolved_bl =
            deoverlap_badge_rects(&bottom_left_cluster, visible_local, BADGE_MARGIN, BADGE_GAP);
        for &r in &resolved_bl {
            assert_strictly_inside(r, visible_local);
        }
        assert_no_pairwise_overlap(&resolved_bl, BADGE_GAP);
    }

    #[test]
    fn panel_reuse_plan_handles_stable_reordered_resized_added_and_removed_displays() {
        let pro_main = Rect {
            x: 0.0,
            y: 0.0,
            width: 2560.0,
            height: 1440.0,
        };
        let mbp_side = Rect {
            x: 2560.0,
            y: 0.0,
            width: 1728.0,
            height: 1117.0,
        };
        let mbp_scaled = Rect {
            x: 2560.0,
            y: 0.0,
            width: 1496.0,
            height: 967.0,
        };
        let slot = |appkit_frame: Rect, is_visible: bool| ExistingPanelSlot {
            appkit_frame,
            is_visible,
        };

        // 1. Unchanged displays -> exact in-place reuse, zero frame churn.
        assert_eq!(
            plan_display_panel_reuse(
                &[slot(pro_main, true), slot(mbp_side, true)],
                &[pro_main, mbp_side]
            ),
            vec![
                PanelReuseOp::ReuseExact { existing_idx: 0 },
                PanelReuseOp::ReuseExact { existing_idx: 1 },
            ]
        );

        // 2. Reordered NSScreen list -> still exact in-place reuse by matching frame!
        assert_eq!(
            plan_display_panel_reuse(
                &[slot(pro_main, true), slot(mbp_side, true)],
                &[mbp_side, pro_main]
            ),
            vec![
                PanelReuseOp::ReuseExact { existing_idx: 1 },
                PanelReuseOp::ReuseExact { existing_idx: 0 },
            ]
        );

        // 3. Secondary display changes scaled resolution -> primary exact, secondary reused & resized.
        assert_eq!(
            plan_display_panel_reuse(
                &[slot(pro_main, true), slot(mbp_side, true)],
                &[pro_main, mbp_scaled]
            ),
            vec![
                PanelReuseOp::ReuseExact { existing_idx: 0 },
                PanelReuseOp::ReuseAndResize { existing_idx: 1 },
            ]
        );

        // 4. Hidden Monitor A unplugged while visible Monitor B resizes -> reuses visible Monitor B
        //    (index 1) rather than stealing hidden Monitor A (index 0) and dropping Monitor B.
        assert_eq!(
            plan_display_panel_reuse(
                &[slot(pro_main, false), slot(mbp_side, true)],
                &[mbp_scaled]
            ),
            vec![PanelReuseOp::ReuseAndResize { existing_idx: 1 }]
        );

        // 5. Secondary monitor plugged in -> primary exact, new panel created for secondary.
        assert_eq!(
            plan_display_panel_reuse(&[slot(pro_main, true)], &[pro_main, mbp_side]),
            vec![
                PanelReuseOp::ReuseExact { existing_idx: 0 },
                PanelReuseOp::CreateNew,
            ]
        );

        // 6. Primary monitor unplugged -> secondary exact, primary panel left unreferenced (retired).
        assert_eq!(
            plan_display_panel_reuse(&[slot(pro_main, true), slot(mbp_side, true)], &[mbp_side]),
            vec![PanelReuseOp::ReuseExact { existing_idx: 1 }]
        );
    }

    #[test]
    fn fade_and_pulse_animation_curves_and_dirty_rects_are_smooth_and_bounded() {
        // Non-zero initial alpha guarantees ScreenCaptureKit (`onScreenWindowsOnly: true`) sees
        // newly ordered-front panels immediately.
        const {
            assert!(FADE_IN_INITIAL_ALPHA > 0.0 && FADE_IN_INITIAL_ALPHA < 0.1);
        }

        let (a0, done0) = step_fade_in(FADE_IN_INITIAL_ALPHA, Duration::ZERO);
        assert!((a0 - FADE_IN_INITIAL_ALPHA).abs() < 1e-6);
        assert!(!done0);

        let (amid, donemid) = step_fade_in(FADE_IN_INITIAL_ALPHA, Duration::from_millis(90));
        assert!(amid > 0.5 && amid < 1.0);
        assert!(!donemid);

        let (a1, done1) = step_fade_in(FADE_IN_INITIAL_ALPHA, FADE_IN_DURATION);
        assert_eq!(a1, 1.0);
        assert!(done1);

        // Interrupted fade-out resuming smoothly from 0.4 never drops back to 0.0.
        let (aresume, _) = step_fade_in(0.4, Duration::ZERO);
        assert!((aresume - 0.4).abs() < 1e-6);

        let (f0, fdone0) = step_fade_out(1.0, Duration::ZERO);
        assert_eq!(f0, 1.0);
        assert!(!fdone0);
        let (f1, fdone1) = step_fade_out(1.0, FADE_OUT_DURATION);
        assert_eq!(f1, 0.0);
        assert!(fdone1);

        assert!((pulse_wave(Duration::ZERO) - 0.0).abs() < 1e-6);
        assert!((pulse_wave(Duration::from_millis(800)) - 1.0).abs() < 1e-6);
        assert!((pulse_wave(Duration::from_millis(1600)) - 0.0).abs() < 1e-6);

        assert!(style_pulses(OverlayStyle::Circle));
        assert!(style_pulses(OverlayStyle::Pointer));
        assert!(!style_pulses(OverlayStyle::Box));
        assert!(!style_pulses(OverlayStyle::Arrow));
        assert!(!style_pulses(OverlayStyle::Callout));

        // Partial-invalidation dirty rects exist only for pulsing styles and tightly bound their
        // max halo/ripple extent without invalidating the whole display.
        let screen_cg = Rect {
            x: 0.0,
            y: 0.0,
            width: 2560.0,
            height: 1440.0,
        };
        let circle = make_item(
            "c1",
            ResolvedOverlayGeometry::Rect(Rect {
                x: 400.0,
                y: 300.0,
                width: 40.0,
                height: 40.0,
            }),
            OverlayStyle::Circle,
            "Circle",
            false,
        );
        let pointer = make_item(
            "p1",
            ResolvedOverlayGeometry::Point(Point { x: 800.0, y: 500.0 }),
            OverlayStyle::Pointer,
            "Pointer",
            false,
        );
        let static_box = make_item(
            "b1",
            ResolvedOverlayGeometry::Rect(Rect {
                x: 100.0,
                y: 100.0,
                width: 80.0,
                height: 30.0,
            }),
            OverlayStyle::Box,
            "Box",
            false,
        );

        let c_dirty = pulse_dirty_rect_local(&circle, screen_cg).expect("circle pulses");
        assert!(c_dirty.width < 120.0 && c_dirty.height < 120.0);
        assert_strictly_inside(
            Rect {
                x: 400.0,
                y: 300.0,
                width: 40.0,
                height: 40.0,
            },
            c_dirty,
        );
        let p_dirty = pulse_dirty_rect_local(&pointer, screen_cg).expect("pointer pulses");
        assert_eq!(p_dirty.width, 76.0);
        assert_eq!(p_dirty.height, 76.0);
        assert!(pulse_dirty_rect_local(&static_box, screen_cg).is_none());
    }

    #[test]
    fn external_excluded_windows_merge_into_daemon_owned_window_ids_and_clear() {
        let _ = set_external_excluded_windows(&[]);
        assert!(external_excluded_window_ids().is_empty());

        // Setting non-empty IDs filters zeros, sorts/dedups, merges into daemon_owned_window_ids.
        assert!(set_external_excluded_windows(&[77_002, 0, 77_001, 77_002]));
        assert_eq!(external_excluded_window_ids(), vec![77_001, 77_002]);
        let owned = daemon_owned_window_ids();
        assert!(owned.contains(&77_001));
        assert!(owned.contains(&77_002));
        assert!(!owned.contains(&0));

        // Identical normalized input is a no-op.
        assert!(!set_external_excluded_windows(&[77_001, 77_002]));

        // Clearing removes them cleanly.
        assert!(set_external_excluded_windows(&[]));
        assert!(external_excluded_window_ids().is_empty());
        let owned_after = daemon_owned_window_ids();
        assert!(!owned_after.contains(&77_001));
        assert!(!owned_after.contains(&77_002));
        assert!(!set_external_excluded_windows(&[]));
    }
}
