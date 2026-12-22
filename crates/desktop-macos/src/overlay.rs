//! Native macOS live Guide Mode click-through screen overlays.
//!
//! Renders transparent, non-activating, click-through full-display `NSPanel` windows across all
//! active displays using AppKit/CoreGraphics vector drawing (`box`, `circle`, `arrow`, `pointer`,
//! and `callout` badges) with automatic TTL expiry, optional hover/click dismiss buttons for
//! `dismissible` items (in tiny non-activating corner panels so the rest of the screen remains
//! 100% click-through), and full `CGWindowID` registration so ScreenCaptureKit excludes all
//! daemon-owned overlay windows from screenshots and live streams.

use std::cell::RefCell;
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
const MAIN_DISPATCH_TIMEOUT: Duration = Duration::from_secs(3);

/// Shared registry of every macOS `CGWindowID` currently visible and owned by Guide Mode overlay
/// panels (both full-display drawing panels and tiny dismiss-button panels).
static OVERLAY_WINDOW_IDS: OnceLock<Mutex<Vec<u32>>> = OnceLock::new();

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

/// Collect every daemon-owned macOS window ID (Stop pill + Guide Mode overlay panels), sorted
/// and deduplicated, for `SCContentFilter(display:excludingWindows:)` self-exclusion.
#[must_use]
pub fn daemon_owned_window_ids() -> Vec<u32> {
    let mut ids = overlay_window_ids();
    if let Some(stop_id) = crate::ui::stop_panel_window_id() {
        ids.push(stop_id);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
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
pub fn clear_overlay_annotations() -> Result<(), RpcError> {
    let (tx, rx) = mpsc::sync_channel::<()>(1);
    DispatchQueue::main().exec_async(move || {
        clear_overlay_annotations_on_main();
        let _ = tx.send(());
    });
    rx.recv_timeout(MAIN_DISPATCH_TIMEOUT).map_err(|_| {
        RpcError::new(
            ErrorCode::Timeout,
            "timed out clearing macOS Guide Mode overlay on main thread",
        )
    })
}

/// Clear all active Guide Mode overlay panels directly on the AppKit main thread (also called on shutdown).
pub fn clear_overlay_annotations_on_main() {
    GUIDE_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.items.clear();
        for p in &st.display_panels {
            p.panel.orderOut(None);
        }
        st.dismiss_panels.clear();
        // Publish empty visible IDs so ScreenCaptureKit never treats hidden panels as excluded.
        publish_overlay_window_ids(Vec::new());
    });
    schedule_next_expiry(None);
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

/// Compute the view-local bounding rect for a dismiss `×` button on a dismissible item,
/// matching the label badge or callout corner drawn by `OverlayCanvasView`.
#[must_use]
fn compute_dismiss_button_cg_rect(
    item: &ResolvedOverlayItem,
    screen_cg: Rect,
    badge_size: (f64, f64),
) -> Rect {
    let badge_local = compute_badge_rect_local(item, screen_cg, badge_size);
    let btn_local_x = (badge_local.x + badge_local.width - DISMISS_BUTTON_SIZE - 4.0)
        .clamp(4.0, (screen_cg.width - DISMISS_BUTTON_SIZE - 4.0).max(4.0));
    let btn_local_y = (badge_local.y + (badge_local.height - DISMISS_BUTTON_SIZE) * 0.5)
        .clamp(4.0, (screen_cg.height - DISMISS_BUTTON_SIZE - 4.0).max(4.0));
    Rect {
        x: screen_cg.x + btn_local_x,
        y: screen_cg.y + btn_local_y,
        width: DISMISS_BUTTON_SIZE,
        height: DISMISS_BUTTON_SIZE,
    }
}

fn compute_badge_rect_local(
    item: &ResolvedOverlayItem,
    screen_cg: Rect,
    badge_size: (f64, f64),
) -> Rect {
    let (bw, bh) = badge_size;
    let margin = 8.0;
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
            // Place badge near the arrow tail (above-left of target by default).
            let (tail_x, tail_y) = arrow_tail_local(item.geometry, screen_cg);
            (tail_x - bw * 0.35, tail_y - bh - 6.0)
        }
        OverlayStyle::Pointer => (anchor_x + 24.0, anchor_top_y - bh * 0.25),
        OverlayStyle::Callout => {
            // Prefer cleanly above the target; flip below if near the top edge.
            if anchor_top_y - bh - 12.0 >= margin {
                (anchor_x, anchor_top_y - bh - 12.0)
            } else {
                (anchor_x, anchor_bottom_y + 12.0)
            }
        }
        OverlayStyle::Box | OverlayStyle::Circle => {
            if anchor_top_y - bh - 8.0 >= margin {
                (anchor_x, anchor_top_y - bh - 8.0)
            } else {
                (anchor_x, anchor_bottom_y + 8.0)
            }
        }
    };

    let x = raw_x.clamp(margin, (screen_cg.width - bw - margin).max(margin));
    let y = raw_y.clamp(margin, (screen_cg.height - bh - margin).max(margin));
    Rect {
        x,
        y,
        width: bw,
        height: bh,
    }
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

fn arrow_tail_local(geometry: ResolvedOverlayGeometry, screen_cg: Rect) -> (f64, f64) {
    let (tip_x, tip_y) = arrow_tip_local(geometry, screen_cg);
    // Approach from upper-left unless too close to top or left edge.
    let dx = if tip_x > 80.0 { -46.0 } else { 46.0 };
    let dy = if tip_y > 80.0 { -46.0 } else { 46.0 };
    (
        (tip_x + dx).clamp(12.0, (screen_cg.width - 12.0).max(12.0)),
        (tip_y + dy).clamp(12.0, (screen_cg.height - 12.0).max(12.0)),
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

struct CanvasIvars {
    screen_cg: RefCell<Rect>,
    items: RefCell<Vec<ResolvedOverlayItem>>,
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
        fn draw_rect(&self, _dirty_rect: NSRect) {
            let screen_cg = *self.ivars().screen_cg.borrow();
            let items = self.ivars().items.borrow();
            for item in items.iter() {
                draw_overlay_item(item, screen_cg);
            }
        }
    }
);

impl OverlayCanvasView {
    fn new(mtm: MainThreadMarker, frame: NSRect, screen_cg: Rect) -> Retained<Self> {
        let this = mtm.alloc::<Self>().set_ivars(CanvasIvars {
            screen_cg: RefCell::new(screen_cg),
            items: RefCell::new(Vec::new()),
        });
        // SAFETY: Standard `NSView initWithFrame:` on a freshly allocated main-thread subclass.
        unsafe { msg_send![super(this), initWithFrame: frame] }
    }

    fn set_state(&self, screen_cg: Rect, items: Vec<ResolvedOverlayItem>) {
        *self.ivars().screen_cg.borrow_mut() = screen_cg;
        *self.ivars().items.borrow_mut() = items;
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

struct DisplayOverlayPanel {
    panel: Retained<NSPanel>,
    canvas: Retained<OverlayCanvasView>,
    window_id: u32,
}

struct DismissOverlayPanel {
    panel: Retained<NSPanel>,
    _button: Retained<NSButton>,
    _target: Retained<DismissButtonTarget>,
    window_id: u32,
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
}

thread_local! {
    static GUIDE_STATE: RefCell<GuideOverlayState> = RefCell::new(GuideOverlayState::default());
}

fn sync_panels_on_main(mtm: MainThreadMarker, st: &mut GuideOverlayState) {
    let screens = NSScreen::screens(mtm);
    let screen_count = screens.count();
    let primary_height = if screen_count > 0 {
        screens.objectAtIndex(0).frame().size.height
    } else {
        900.0
    };

    // Always rebuild tiny dismiss panels cleanly to match current live dismissible items.
    st.dismiss_panels.clear();

    if st.items.is_empty() || screen_count == 0 {
        for p in &st.display_panels {
            p.panel.orderOut(None);
        }
        // Only visible (on-screen) panels are published for ScreenCaptureKit self-exclusion.
        publish_overlay_window_ids(Vec::new());
        schedule_next_expiry(None);
        return;
    }

    // Ensure we have one full-display click-through panel per active NSScreen.
    while st.display_panels.len() > screen_count {
        if let Some(removed) = st.display_panels.pop() {
            removed.panel.orderOut(None);
        }
    }

    let mut screen_frames: Vec<(NSRect, Rect)> = Vec::with_capacity(screen_count);
    let mut screen_cg_rects: Vec<Rect> = Vec::with_capacity(screen_count);
    for idx in 0..screen_count {
        let screen = screens.objectAtIndex(idx);
        let appkit_frame = screen.frame();
        let screen_cg = appkit_frame_to_cg_rect(
            Rect {
                x: appkit_frame.origin.x,
                y: appkit_frame.origin.y,
                width: appkit_frame.size.width,
                height: appkit_frame.size.height,
            },
            primary_height,
        );
        screen_frames.push((appkit_frame, screen_cg));
        screen_cg_rects.push(screen_cg);
    }

    let mut per_screen_items: Vec<Vec<ResolvedOverlayItem>> = vec![Vec::new(); screen_count];
    for entry in &st.items {
        if let Some(owner_idx) = assign_item_to_screen_index(&entry.item, &screen_cg_rects) {
            per_screen_items[owner_idx].push(entry.item.clone());
        }
    }

    let mut visible_window_ids = Vec::with_capacity(screen_count + st.items.len());

    for (idx, ((appkit_frame, screen_cg), screen_items)) in
        screen_frames.into_iter().zip(per_screen_items).enumerate()
    {
        if idx == st.display_panels.len() {
            st.display_panels
                .push(create_display_panel(mtm, appkit_frame, screen_cg));
        }

        let dp = &mut st.display_panels[idx];
        dp.panel.setFrame_display(appkit_frame, false);
        dp.canvas
            .setFrame(NSRect::new(NSPoint::new(0.0, 0.0), appkit_frame.size));
        dp.canvas.set_state(screen_cg, screen_items.clone());

        if screen_items.is_empty() {
            dp.panel.orderOut(None);
        } else {
            dp.panel.orderFrontRegardless();
            visible_window_ids.push(dp.window_id);
            for item in &screen_items {
                if !item.dismissible {
                    continue;
                }
                if let Some(badge_size) = measure_badge_size(item) {
                    let btn_cg = compute_dismiss_button_cg_rect(item, screen_cg, badge_size);
                    let btn_appkit = cg_rect_to_appkit_rect(btn_cg, primary_height);
                    let dismiss_panel = create_dismiss_panel(mtm, btn_appkit, item.id.clone());
                    visible_window_ids.push(dismiss_panel.window_id);
                    st.dismiss_panels.push(dismiss_panel);
                }
            }
        }
    }

    publish_overlay_window_ids(visible_window_ids);
    schedule_next_expiry(earliest_expiry(&st.items));
}

fn create_display_panel(
    mtm: MainThreadMarker,
    appkit_frame: NSRect,
    screen_cg: Rect,
) -> DisplayOverlayPanel {
    let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
    let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
        NSPanel::alloc(mtm),
        appkit_frame,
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
        NSRect::new(NSPoint::new(0.0, 0.0), appkit_frame.size),
        screen_cg,
    );
    panel.setContentView(Some(&canvas));

    let window_id = u32::try_from(panel.windowNumber()).unwrap_or(0);
    DisplayOverlayPanel {
        panel,
        canvas,
        window_id,
    }
}

fn create_dismiss_panel(
    mtm: MainThreadMarker,
    appkit_rect: Rect,
    item_id: String,
) -> DismissOverlayPanel {
    let frame = NSRect::new(
        NSPoint::new(appkit_rect.x, appkit_rect.y),
        NSSize::new(appkit_rect.width, appkit_rect.height),
    );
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
    // Only this tiny 20x20 corner panel receives clicks so the rest of the screen stays click-through.
    panel.setIgnoresMouseEvents(false);
    panel.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );

    let target = DismissButtonTarget::new(item_id);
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

    let window_id = u32::try_from(panel.windowNumber()).unwrap_or(0);
    panel.orderFrontRegardless();

    DismissOverlayPanel {
        panel,
        _button: button,
        _target: target,
        window_id,
    }
}

fn draw_overlay_item(item: &ResolvedOverlayItem, screen_cg: Rect) {
    match item.style {
        OverlayStyle::Box => draw_box(item, screen_cg),
        OverlayStyle::Circle => draw_circle(item, screen_cg),
        OverlayStyle::Arrow => draw_arrow(item, screen_cg),
        OverlayStyle::Pointer => draw_pointer(item, screen_cg),
        OverlayStyle::Callout => draw_callout_anchor(item, screen_cg),
    }

    if let Some(badge_size) = measure_badge_size(item) {
        let badge_rect = compute_badge_rect_local(item, screen_cg, badge_size);
        draw_badge(item, badge_rect);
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

fn draw_circle(item: &ResolvedOverlayItem, screen_cg: Rect) {
    let base = target_local_rect(item.geometry, screen_cg, 48.0);
    let pad = 7.0;
    let w = (base.width + pad * 2.0).max(44.0);
    let h = (base.height + pad * 2.0).max(44.0);
    let cx = base.x + base.width * 0.5;
    let cy = base.y + base.height * 0.5;
    let oval = NSRect::new(NSPoint::new(cx - w * 0.5, cy - h * 0.5), NSSize::new(w, h));
    let path = NSBezierPath::bezierPathWithOvalInRect(oval);
    ns_color(item.color, 0.12).setFill();
    path.fill();

    ns_color(item.color, 0.28).setStroke();
    path.setLineWidth(6.5);
    path.stroke();

    ns_color(item.color, 1.0).setStroke();
    path.setLineWidth(2.8);
    path.stroke();
}

fn draw_arrow(item: &ResolvedOverlayItem, screen_cg: Rect) {
    let (tip_x, tip_y) = arrow_tip_local(item.geometry, screen_cg);
    let (tail_x, tail_y) = arrow_tail_local(item.geometry, screen_cg);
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

fn draw_pointer(item: &ResolvedOverlayItem, screen_cg: Rect) {
    let center = cg_point_to_view_local(item.geometry.anchor_point(), screen_cg);

    // Outer translucent target ring.
    let outer_r = 19.0;
    let outer = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
        NSPoint::new(center.x - outer_r, center.y - outer_r),
        NSSize::new(outer_r * 2.0, outer_r * 2.0),
    ));
    ns_color(item.color, 0.20).setFill();
    outer.fill();
    ns_color(item.color, 0.90).setStroke();
    outer.setLineWidth(2.2);
    outer.stroke();

    // Subtle dark-outlined white ring + solid accent center dot.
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
}
