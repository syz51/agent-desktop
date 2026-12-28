use std::cell::RefCell;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use block2::RcBlock;
use desktop_core::{EscKillSwitch, YieldPause};
use desktop_proto::{ErrorCode, Point, RpcError, sanitize_text};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject};
use objc2::{AnyThread, DefinedClass, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSAlert, NSAlertFirstButtonReturn, NSAlertStyle, NSApplication, NSApplicationActivationPolicy,
    NSBackingStoreType, NSButton, NSColor, NSEvent, NSEventMask, NSEventType, NSFont, NSPanel,
    NSScreen, NSTextField, NSWindowCollectionBehavior, NSWindowStyleMask,
};
use objc2_foundation::{MainThreadMarker, NSPoint, NSRect, NSSize, NSString};

use crate::ffi::{self, K_CG_EVENT_SOURCE_USER_DATA, SYNTHETIC_MARK};
use crate::input;
use crate::subprocess::{self, SubprocessError};

const PILL_WIDTH: f64 = 440.0;
const PILL_HEIGHT: f64 = 36.0;
const CONFIRM_PILL_WIDTH: f64 = 560.0;
const CONFIRM_PILL_HEIGHT: f64 = 44.0;
const STOP_BTN_WIDTH: f64 = 62.0;
const RESUME_BTN_WIDTH: f64 = 72.0;
const ALLOW_BTN_WIDTH: f64 = 64.0;
const CANCEL_BTN_WIDTH: f64 = 68.0;
const BTN_GAP: f64 = 8.0;
const CONFIRM_PILL_TIMEOUT: Duration = Duration::from_secs(125);
const CONFIRM_STOP_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Decision emitted by the non-blocking floating confirmation pill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfirmOutcome {
    Allow,
    Cancel,
    Stopped,
}

/// First-writer-wins synchronization channel shared between the worker waiting for confirmation
/// and main-thread button / Double-Esc / shutdown handlers.
struct ConfirmSignal {
    outcome: Mutex<Option<ConfirmOutcome>>,
    cv: Condvar,
}

impl ConfirmSignal {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn resolve(&self, decision: ConfirmOutcome) {
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(decision);
            self.cv.notify_all();
        }
    }

    fn wait_with_stop(
        &self,
        stop_flag: &AtomicBool,
        control_active: &AtomicBool,
        timeout: Duration,
    ) -> Result<ConfirmOutcome, RpcError> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(decision) = *guard {
                return Ok(decision);
            }
            if stop_flag.load(Ordering::Acquire) || !control_active.load(Ordering::Acquire) {
                return Ok(ConfirmOutcome::Stopped);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(RpcError::new(
                    ErrorCode::Timeout,
                    "non-blocking confirmation pill timed out",
                ));
            }
            let wait_for = deadline
                .saturating_duration_since(now)
                .min(CONFIRM_STOP_POLL_INTERVAL);
            guard = match self.cv.wait_timeout(guard, wait_for) {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
    }
}

static NEXT_CONFIRM_REQ_ID: AtomicU64 = AtomicU64::new(1);

/// True while the floating pill is prompting for Allow/Cancel confirmation. Suppresses
/// yield-pause triggers so the user can move the mouse to click Allow/Cancel without tripping
/// PausedByUser, while preserving Double-Esc hard stop.
static CONFIRM_MODE_ACTIVE: AtomicBool = AtomicBool::new(false);

type ActiveConfirmSlot = Option<(u64, Arc<ConfirmSignal>)>;

/// Currently active confirmation signal `(req_id, signal)` reachable from both the main thread
/// and shutdown/stop paths so confirmation can never hang.
static ACTIVE_CONFIRM_SIGNAL: OnceLock<Mutex<ActiveConfirmSlot>> = OnceLock::new();

fn active_confirm_slot() -> &'static Mutex<ActiveConfirmSlot> {
    ACTIVE_CONFIRM_SIGNAL.get_or_init(|| Mutex::new(None))
}

fn register_active_confirm(req_id: u64, signal: Arc<ConfirmSignal>) {
    let prev = {
        let mut guard = active_confirm_slot()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.replace((req_id, signal))
    };
    if let Some((_, old_sig)) = prev {
        old_sig.resolve(ConfirmOutcome::Cancel);
    }
}

fn clear_active_confirm(req_id: u64) {
    let mut guard = active_confirm_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|(id, _)| *id == req_id) {
        *guard = None;
    }
}

fn resolve_active_confirm(decision: ConfirmOutcome) {
    let entry = {
        let mut guard = active_confirm_slot()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.take()
    };
    if let Some((_, sig)) = entry {
        sig.resolve(decision);
    }
}

/// Handle allowing Tokio worker threads to safely dispatch AppKit UI updates onto the main thread.
#[derive(Clone)]
pub struct UiHandle {
    kill_switch: Arc<EscKillSwitch>,
    yield_pause: Arc<YieldPause>,
}

struct OverlayButtonIvars {
    kill_switch: Arc<EscKillSwitch>,
    yield_pause: Arc<YieldPause>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[name = "AgentDesktopOverlayButtonTarget"]
    #[ivars = OverlayButtonIvars]
    struct OverlayButtonTarget;

    impl OverlayButtonTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(onStopClicked:))]
        fn on_stop_clicked(&self, _sender: Option<&AnyObject>) {
            // Ignore synthetic agent clicks stamped with `SYNTHETIC_MARK` so an agent clicking
            // near the bottom-right corner never self-aborts its own session.
            if let Some(mtm) = MainThreadMarker::new()
                && let Some(ev) = NSApplication::sharedApplication(mtm).currentEvent()
                && is_synthetic_event(&ev)
            {
                return;
            }
            self.ivars().kill_switch.trigger_stop_button();
            self.ivars().yield_pause.disarm();
            hide_overlay();
            resolve_active_confirm(ConfirmOutcome::Stopped);
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onResumeClicked:))]
        fn on_resume_clicked(&self, _sender: Option<&AnyObject>) {
            // Ignore synthetic agent clicks stamped with `SYNTHETIC_MARK` so an agent can never
            // click its own Resume pill button while the human holds control.
            if let Some(mtm) = MainThreadMarker::new()
                && let Some(ev) = NSApplication::sharedApplication(mtm).currentEvent()
                && is_synthetic_event(&ev)
            {
                return;
            }
            if self.ivars().kill_switch.is_control_active() {
                self.ivars().yield_pause.resume(input::current_cursor_point());
                set_overlay_paused_on_main(false);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onAllowClicked:))]
        fn on_allow_clicked(&self, _sender: Option<&AnyObject>) {
            // Ignore synthetic agent clicks stamped with `SYNTHETIC_MARK` so an agent can never
            // self-approve its own confirmation pill.
            if let Some(mtm) = MainThreadMarker::new()
                && let Some(ev) = NSApplication::sharedApplication(mtm).currentEvent()
                && is_synthetic_event(&ev)
            {
                return;
            }
            // Re-anchor yield-pause to the user's current pointer before re-enabling motion checks
            // so moving the mouse to click Allow never immediately trips PausedByUser on the next step.
            if self.ivars().kill_switch.is_control_active() {
                self.ivars().yield_pause.arm(input::current_cursor_point());
            }
            complete_confirm_on_main(ConfirmOutcome::Allow);
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onCancelClicked:))]
        fn on_cancel_clicked(&self, _sender: Option<&AnyObject>) {
            // Ignore synthetic agent clicks stamped with `SYNTHETIC_MARK`.
            if let Some(mtm) = MainThreadMarker::new()
                && let Some(ev) = NSApplication::sharedApplication(mtm).currentEvent()
                && is_synthetic_event(&ev)
            {
                return;
            }
            if self.ivars().kill_switch.is_control_active() {
                self.ivars().yield_pause.arm(input::current_cursor_point());
            }
            complete_confirm_on_main(ConfirmOutcome::Cancel);
        }
    }
);

impl OverlayButtonTarget {
    fn new(kill_switch: Arc<EscKillSwitch>, yield_pause: Arc<YieldPause>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(OverlayButtonIvars {
            kill_switch,
            yield_pause,
        });
        // SAFETY: Standard NSObject `init` on a freshly allocated instance.
        unsafe { msg_send![super(this), init] }
    }
}

thread_local! {
    static OVERLAY_PANEL: RefCell<Option<OverlayState>> = const { RefCell::new(None) };
}

static STOP_PANEL_WINDOW_ID: AtomicU32 = AtomicU32::new(0);

/// Return the macOS `CGWindowID` of the floating Stop/Confirm pill `NSPanel`, if visible.
#[must_use]
pub fn stop_panel_window_id() -> Option<u32> {
    let id = STOP_PANEL_WINDOW_ID.load(Ordering::Acquire);
    (id != 0).then_some(id)
}

struct ActiveConfirmUi {
    req_id: u64,
    prompt_text: String,
    signal: Arc<ConfirmSignal>,
}

struct OverlayState {
    panel: Retained<NSPanel>,
    label: Retained<NSTextField>,
    allow_button: Retained<NSButton>,
    cancel_button: Retained<NSButton>,
    resume_button: Retained<NSButton>,
    stop_button: Retained<NSButton>,
    /// Retained explicitly because `NSControl.target` is unretained/weak in AppKit.
    _button_target: Retained<OverlayButtonTarget>,
    base_text: String,
    /// Whether the standard running/paused status pill should remain visible outside confirm mode.
    visible: bool,
    paused: bool,
    active_confirm: Option<ActiveConfirmUi>,
}

impl UiHandle {
    #[must_use]
    pub fn new(kill_switch: Arc<EscKillSwitch>, yield_pause: Arc<YieldPause>) -> Self {
        Self {
            kill_switch,
            yield_pause,
        }
    }

    pub fn set_overlay(&self, text: Option<&str>) {
        let owned = text.map(str::to_string);
        let kill_switch = Arc::clone(&self.kill_switch);
        let yield_pause = Arc::clone(&self.yield_pause);
        DispatchQueue::main().exec_async(move || {
            let Some(mtm) = MainThreadMarker::new() else {
                return;
            };
            match owned {
                Some(label_text) => {
                    // Re-check `control_active` on the main queue so a queued show can never
                    // leave the pill visible if double-Esc, Stop, or teardown already ran.
                    if kill_switch.is_control_active() {
                        show_or_update_overlay(mtm, &label_text, kill_switch, yield_pause);
                    } else {
                        hide_overlay();
                    }
                }
                None => hide_overlay(),
            }
        });
    }

    pub fn set_overlay_paused(&self, _paused: bool) {
        let kill_switch = Arc::clone(&self.kill_switch);
        let yield_pause = Arc::clone(&self.yield_pause);
        DispatchQueue::main().exec_async(move || {
            let Some(mtm) = MainThreadMarker::new() else {
                return;
            };
            // Re-read live pause state on the main queue so out-of-order worker dispatches
            // never desynchronize the pill from actual Resume/Pause transitions.
            if kill_switch.is_control_active() {
                set_overlay_paused_on_main_with_mtm(mtm, yield_pause.is_paused());
            } else {
                hide_overlay();
            }
        });
    }

    pub fn confirm_dialog(&self, title: &str, message: &str) -> Result<bool, RpcError> {
        let title = title.to_string();
        let message = message.to_string();
        let (tx, rx) = mpsc::sync_channel::<bool>(1);
        DispatchQueue::main().exec_async(move || {
            let allowed = if let Some(mtm) = MainThreadMarker::new() {
                run_ns_alert(mtm, &title, &message)
            } else {
                false
            };
            let _ = tx.send(allowed);
        });
        rx.recv_timeout(CONFIRM_PILL_TIMEOUT)
            .map_err(|_| RpcError::new(ErrorCode::Timeout, "confirmation dialog timed out"))
    }

    /// Prompt the user for a single risky step using the non-activating floating `NSPanel`
    /// (`Allow | Cancel | Stop`) without stealing focus from the active application.
    ///
    /// Invokes `on_panel_shown` on the calling worker thread once the panel's `CGWindowID` is
    /// published so callers can refresh live `SCStream` window exclusions before blocking.
    /// Waits cleanly on a `Condvar` while also observing `stop_flag` and `control_active` so
    /// Double-Esc, Stop, `desktop stop`, disconnect, or daemon shutdown immediately unblocks
    /// and returns `StoppedByUser`.
    pub fn confirm_step_nonblocking(
        &self,
        _title: &str,
        message: &str,
        target_label: &str,
        on_panel_shown: impl FnOnce(),
    ) -> Result<bool, RpcError> {
        let stop_flag = self.kill_switch.stop_flag();
        let control_active = self.kill_switch.control_active();
        if stop_flag.load(Ordering::Acquire) || !control_active.load(Ordering::Acquire) {
            return Err(stopped_during_confirm_error());
        }

        let req_id = NEXT_CONFIRM_REQ_ID.fetch_add(1, Ordering::Relaxed);
        let signal = Arc::new(ConfirmSignal::new());
        let prompt_text = confirm_overlay_label_text(message, target_label);
        register_active_confirm(req_id, Arc::clone(&signal));

        let (shown_tx, shown_rx) = mpsc::sync_channel::<bool>(1);
        let kill_switch = Arc::clone(&self.kill_switch);
        let yield_pause = Arc::clone(&self.yield_pause);
        let main_signal = Arc::clone(&signal);
        let main_prompt = prompt_text;
        DispatchQueue::main().exec_async(move || {
            let Some(mtm) = MainThreadMarker::new() else {
                main_signal.resolve(ConfirmOutcome::Cancel);
                let _ = shown_tx.send(false);
                return;
            };
            if kill_switch.stop_flag().load(Ordering::Acquire) || !kill_switch.is_control_active() {
                main_signal.resolve(ConfirmOutcome::Stopped);
                let _ = shown_tx.send(false);
                return;
            }
            show_confirm_on_main(
                mtm,
                req_id,
                main_prompt,
                main_signal,
                kill_switch,
                yield_pause,
            );
            let _ = shown_tx.send(true);
        });

        if matches!(shown_rx.recv_timeout(Duration::from_millis(250)), Ok(true)) {
            on_panel_shown();
        }

        let wait_res = signal.wait_with_stop(&stop_flag, &control_active, CONFIRM_PILL_TIMEOUT);
        clear_active_confirm(req_id);

        // Ensure the panel exits confirmation mode on the main thread even on timeout or external
        // stop (for button clicks this is already done and becomes a fast no-op).
        let cleanup_ks = Arc::clone(&self.kill_switch);
        let cleanup_yp = Arc::clone(&self.yield_pause);
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                clear_confirm_if_matching_on_main(mtm, req_id, &cleanup_ks, &cleanup_yp);
            }
        });

        match wait_res? {
            ConfirmOutcome::Allow => Ok(true),
            ConfirmOutcome::Cancel => Ok(false),
            ConfirmOutcome::Stopped => Err(stopped_during_confirm_error()),
        }
    }

    pub fn shutdown(&self) {
        // Latch stop_flag before disarming yield_pause so a paused worker can never slip
        // through a transient window where both flags read false.
        self.kill_switch.stop_flag().store(true, Ordering::Release);
        self.kill_switch.set_control_active(false);
        self.yield_pause.disarm();
        CONFIRM_MODE_ACTIVE.store(false, Ordering::Release);
        resolve_active_confirm(ConfirmOutcome::Stopped);
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                hide_overlay();
                crate::overlay::clear_overlay_annotations_on_main();
                crate::secret_prompt::dismiss_secret_prompt_on_main();
                let app = NSApplication::sharedApplication(mtm);
                app.terminate(None);
            }
        });
    }
}

fn stopped_during_confirm_error() -> RpcError {
    RpcError::with_next(
        ErrorCode::StoppedByUser,
        "stopped by the user during step confirmation (double-Esc, Stop button, or desktop stop)",
        "Pause and check with the user before calling session_start to resume.",
    )
}

/// Start the macOS AppKit runloop on the process main thread.
///
/// Registers a global physical input monitor that only arms while a mutating control lease is
/// active (`kill_switch.is_control_active()`), ignores synthetic agent events stamped with
/// `SYNTHETIC_MARK`:
/// - Physical double-Esc (within 450 ms, non-repeat) triggers an instant hard stop via
///   [`EscKillSwitch`], unblocks any pending confirmation pill, and hides the pill.
/// - Physical mouse movement past `mouse_deadband_px`, physical left/right mouse clicks, and
///   physical non-Esc key presses trigger soft yield-pause via [`YieldPause`] (when enabled in
///   policy and not currently prompting for Allow/Cancel confirmation) and flip the floating pill
///   to `Paused (you have control) · Resume | Stop`.
pub fn run_main_loop(kill_switch: Arc<EscKillSwitch>, yield_pause: Arc<YieldPause>) -> ! {
    let mtm = MainThreadMarker::new().expect("run_main_loop must run on the main thread");
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);

    let monitor_ks = Arc::clone(&kill_switch);
    let monitor_yp = Arc::clone(&yield_pause);
    let monitor_block = RcBlock::new(move |event: NonNull<NSEvent>| {
        // Fast-path when idle or only performing read-only observation: never latch stop or pause.
        if !monitor_ks.is_control_active() {
            return;
        }
        // SAFETY: `event` is a valid NSEvent delivered by AppKit's global monitor.
        let ev = unsafe { event.as_ref() };
        let synthetic = is_synthetic_event(ev);
        match ev.r#type() {
            NSEventType::KeyDown => {
                if synthetic {
                    return;
                }
                if ev.keyCode() == 53 {
                    if ev.isARepeat() {
                        return;
                    }
                    if monitor_ks.on_physical_esc() {
                        monitor_yp.disarm();
                        hide_overlay();
                        resolve_active_confirm(ConfirmOutcome::Stopped);
                    }
                } else {
                    monitor_ks.on_other_physical_key();
                    if !CONFIRM_MODE_ACTIVE.load(Ordering::Acquire)
                        && monitor_yp.on_key_down(false, false)
                    {
                        set_overlay_paused_on_main(true);
                    }
                }
            }
            NSEventType::MouseMoved
            | NSEventType::LeftMouseDragged
            | NSEventType::RightMouseDragged => {
                if !CONFIRM_MODE_ACTIVE.load(Ordering::Acquire)
                    && let Some(pt) = event_cursor_point(ev)
                    && monitor_yp.on_mouse_move(pt, synthetic)
                {
                    set_overlay_paused_on_main(true);
                }
            }
            NSEventType::LeftMouseDown | NSEventType::RightMouseDown
                if !CONFIRM_MODE_ACTIVE.load(Ordering::Acquire)
                    && monitor_yp.on_mouse_down(synthetic) =>
            {
                set_overlay_paused_on_main(true);
            }
            _ => {}
        }
    });

    let mask = NSEventMask::KeyDown
        | NSEventMask::MouseMoved
        | NSEventMask::LeftMouseDragged
        | NSEventMask::RightMouseDragged
        | NSEventMask::LeftMouseDown
        | NSEventMask::RightMouseDown;
    // Keep the monitor retained for the lifetime of the daemon.
    let _monitor = NSEvent::addGlobalMonitorForEventsMatchingMask_handler(mask, &monitor_block);

    app.run();
    std::process::exit(0);
}

pub(crate) fn is_synthetic_event(ev: &NSEvent) -> bool {
    ev.CGEvent()
        .map(|cg| {
            let raw = (&*cg as *const objc2_core_graphics::CGEvent)
                .cast_mut()
                .cast();
            // SAFETY: `raw` is a valid CGEventRef owned by the NSEvent.
            let mark =
                unsafe { ffi::CGEventGetIntegerValueField(raw, K_CG_EVENT_SOURCE_USER_DATA) };
            mark == SYNTHETIC_MARK
        })
        .unwrap_or(false)
}

fn event_cursor_point(ev: &NSEvent) -> Option<Point> {
    ev.CGEvent()
        .map(|cg| {
            let raw = (&*cg as *const objc2_core_graphics::CGEvent)
                .cast_mut()
                .cast();
            // SAFETY: `raw` is a valid CGEventRef owned by the NSEvent.
            let loc = unsafe { ffi::CGEventGetLocation(raw) };
            Point { x: loc.x, y: loc.y }
        })
        .or_else(input::current_cursor_point)
}

fn overlay_label_text(text: &str) -> String {
    format!("{text}  ·  Double-Esc or Stop")
}

fn paused_overlay_label_text() -> &'static str {
    "Paused (you have control)  ·"
}

fn confirm_overlay_label_text(message: &str, target_label: &str) -> String {
    let raw = if !message.trim().is_empty() {
        message
    } else if !target_label.trim().is_empty() {
        target_label
    } else {
        "Allow risky action?"
    };
    format!("Confirm · {}", sanitize_text(raw, 52))
}

fn running_label_width() -> f64 {
    PILL_WIDTH - STOP_BTN_WIDTH - 28.0
}

fn paused_label_width() -> f64 {
    PILL_WIDTH - STOP_BTN_WIDTH - RESUME_BTN_WIDTH - BTN_GAP - 28.0
}

fn confirm_label_width() -> f64 {
    CONFIRM_PILL_WIDTH - STOP_BTN_WIDTH - CANCEL_BTN_WIDTH - ALLOW_BTN_WIDTH - BTN_GAP * 2.0 - 32.0
}

fn pill_frame_for_size(mtm: MainThreadMarker, width: f64, height: f64) -> NSRect {
    let visible = NSScreen::mainScreen(mtm)
        .map(|s| s.visibleFrame())
        .unwrap_or(NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(1440.0, 900.0),
        ));
    NSRect::new(
        NSPoint::new(
            visible.origin.x + visible.size.width - width - 14.0,
            visible.origin.y + 14.0,
        ),
        NSSize::new(width, height),
    )
}

fn publish_stop_panel_window_id(panel: &NSPanel) {
    let win_num = panel.windowNumber();
    if let Ok(wid) = u32::try_from(win_num)
        && wid != 0
        && STOP_PANEL_WINDOW_ID.swap(wid, Ordering::AcqRel) != wid
    {
        crate::capture::invalidate_shareable_content_cache();
    }
}

fn clear_stop_panel_window_id() {
    if STOP_PANEL_WINDOW_ID.swap(0, Ordering::AcqRel) != 0 {
        crate::capture::invalidate_shareable_content_cache();
    }
}

fn apply_overlay_visual_state(mtm: MainThreadMarker, st: &OverlayState) {
    if let Some(confirm) = &st.active_confirm {
        let frame = pill_frame_for_size(mtm, CONFIRM_PILL_WIDTH, CONFIRM_PILL_HEIGHT);
        st.panel.setFrame_display(frame, false);
        let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.20, 0.12, 0.04, 0.95);
        st.panel.setBackgroundColor(Some(&bg));

        let ns_text = NSString::from_str(&confirm.prompt_text);
        st.label.setStringValue(&ns_text);
        st.label.setFrame(NSRect::new(
            NSPoint::new(12.0, 13.0),
            NSSize::new(confirm_label_width(), 18.0),
        ));

        let stop_x = CONFIRM_PILL_WIDTH - STOP_BTN_WIDTH - 10.0;
        let cancel_x = stop_x - BTN_GAP - CANCEL_BTN_WIDTH;
        let allow_x = cancel_x - BTN_GAP - ALLOW_BTN_WIDTH;

        st.allow_button.setFrame(NSRect::new(
            NSPoint::new(allow_x, 10.0),
            NSSize::new(ALLOW_BTN_WIDTH, 24.0),
        ));
        st.cancel_button.setFrame(NSRect::new(
            NSPoint::new(cancel_x, 10.0),
            NSSize::new(CANCEL_BTN_WIDTH, 24.0),
        ));
        st.stop_button.setFrame(NSRect::new(
            NSPoint::new(stop_x, 10.0),
            NSSize::new(STOP_BTN_WIDTH, 24.0),
        ));

        st.allow_button.setHidden(false);
        st.cancel_button.setHidden(false);
        st.resume_button.setHidden(true);
        st.stop_button.setHidden(false);
    } else if st.paused {
        let frame = pill_frame_for_size(mtm, PILL_WIDTH, PILL_HEIGHT);
        st.panel.setFrame_display(frame, false);
        let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.24, 0.16, 0.05, 0.92);
        st.panel.setBackgroundColor(Some(&bg));

        let ns_text = NSString::from_str(paused_overlay_label_text());
        st.label.setStringValue(&ns_text);
        st.label.setFrame(NSRect::new(
            NSPoint::new(12.0, 9.0),
            NSSize::new(paused_label_width(), 18.0),
        ));
        st.resume_button.setFrame(NSRect::new(
            NSPoint::new(
                PILL_WIDTH - STOP_BTN_WIDTH - BTN_GAP - RESUME_BTN_WIDTH - 10.0,
                6.0,
            ),
            NSSize::new(RESUME_BTN_WIDTH, 24.0),
        ));
        st.stop_button.setFrame(NSRect::new(
            NSPoint::new(PILL_WIDTH - STOP_BTN_WIDTH - 10.0, 6.0),
            NSSize::new(STOP_BTN_WIDTH, 24.0),
        ));

        st.allow_button.setHidden(true);
        st.cancel_button.setHidden(true);
        st.resume_button.setHidden(false);
        st.stop_button.setHidden(false);
    } else {
        let frame = pill_frame_for_size(mtm, PILL_WIDTH, PILL_HEIGHT);
        st.panel.setFrame_display(frame, false);
        let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.08, 0.09, 0.11, 0.88);
        st.panel.setBackgroundColor(Some(&bg));

        let ns_text = NSString::from_str(&overlay_label_text(&st.base_text));
        st.label.setStringValue(&ns_text);
        st.label.setFrame(NSRect::new(
            NSPoint::new(12.0, 9.0),
            NSSize::new(running_label_width(), 18.0),
        ));
        st.stop_button.setFrame(NSRect::new(
            NSPoint::new(PILL_WIDTH - STOP_BTN_WIDTH - 10.0, 6.0),
            NSSize::new(STOP_BTN_WIDTH, 24.0),
        ));

        st.allow_button.setHidden(true);
        st.cancel_button.setHidden(true);
        st.resume_button.setHidden(true);
        st.stop_button.setHidden(false);
    }
}

fn create_overlay_state(
    mtm: MainThreadMarker,
    base_text: &str,
    kill_switch: Arc<EscKillSwitch>,
    yield_pause: Arc<YieldPause>,
    visible: bool,
    paused: bool,
) -> OverlayState {
    let frame = pill_frame_for_size(mtm, PILL_WIDTH, PILL_HEIGHT);
    let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
    let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
        NSPanel::alloc(mtm),
        frame,
        style,
        NSBackingStoreType::Buffered,
        false,
    );
    // `NSStatusWindowLevel` = 25.
    panel.setLevel(25);
    panel.setFloatingPanel(true);
    panel.setHidesOnDeactivate(false);
    panel.setOpaque(false);
    panel.setHasShadow(true);
    // Allow mouse clicks on the non-activating pill so Allow, Cancel, Resume, and Stop work
    // without stealing application focus.
    panel.setIgnoresMouseEvents(false);
    panel.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::FullScreenAuxiliary,
    );

    let ns_text = NSString::from_str(&overlay_label_text(base_text));
    let label = NSTextField::labelWithString(&ns_text, mtm);
    label.setTextColor(Some(&NSColor::whiteColor()));
    label.setFont(Some(&NSFont::systemFontOfSize(12.5)));

    let button_target = OverlayButtonTarget::new(kill_switch, yield_pause);
    let target_obj: &AnyObject = &button_target;

    let allow_title = NSString::from_str("Allow");
    // SAFETY: `button_target` is an `AgentDesktopOverlayButtonTarget` implementing
    // `onAllowClicked:` and is retained in `OverlayState` for the lifetime of `allow_button`.
    let allow_button = unsafe {
        NSButton::buttonWithTitle_target_action(
            &allow_title,
            Some(target_obj),
            Some(sel!(onAllowClicked:)),
            mtm,
        )
    };
    allow_button.setFont(Some(&NSFont::systemFontOfSize(12.0)));
    let allow_bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.16, 0.62, 0.34, 1.0);
    allow_button.setBezelColor(Some(&allow_bg));

    let cancel_title = NSString::from_str("Cancel");
    // SAFETY: `button_target` is an `AgentDesktopOverlayButtonTarget` implementing
    // `onCancelClicked:` and is retained in `OverlayState` for the lifetime of `cancel_button`.
    let cancel_button = unsafe {
        NSButton::buttonWithTitle_target_action(
            &cancel_title,
            Some(target_obj),
            Some(sel!(onCancelClicked:)),
            mtm,
        )
    };
    cancel_button.setFont(Some(&NSFont::systemFontOfSize(12.0)));
    let cancel_bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.36, 0.38, 0.42, 1.0);
    cancel_button.setBezelColor(Some(&cancel_bg));

    let resume_title = NSString::from_str("Resume");
    // SAFETY: `button_target` is an `AgentDesktopOverlayButtonTarget` implementing
    // `onResumeClicked:` and is retained in `OverlayState` for the lifetime of `resume_button`.
    let resume_button = unsafe {
        NSButton::buttonWithTitle_target_action(
            &resume_title,
            Some(target_obj),
            Some(sel!(onResumeClicked:)),
            mtm,
        )
    };
    resume_button.setFont(Some(&NSFont::systemFontOfSize(12.0)));
    let resume_bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.16, 0.62, 0.34, 1.0);
    resume_button.setBezelColor(Some(&resume_bg));

    let stop_title = NSString::from_str("Stop");
    // SAFETY: `button_target` is an `AgentDesktopOverlayButtonTarget` implementing
    // `onStopClicked:` and is retained in `OverlayState` for the lifetime of `stop_button`.
    let stop_button = unsafe {
        NSButton::buttonWithTitle_target_action(
            &stop_title,
            Some(target_obj),
            Some(sel!(onStopClicked:)),
            mtm,
        )
    };
    stop_button.setFont(Some(&NSFont::systemFontOfSize(12.0)));
    let stop_bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.85, 0.22, 0.22, 1.0);
    stop_button.setBezelColor(Some(&stop_bg));

    if let Some(content) = panel.contentView() {
        content.addSubview(&label);
        content.addSubview(&allow_button);
        content.addSubview(&cancel_button);
        content.addSubview(&resume_button);
        content.addSubview(&stop_button);
    }

    OverlayState {
        panel,
        label,
        allow_button,
        cancel_button,
        resume_button,
        stop_button,
        _button_target: button_target,
        base_text: base_text.to_string(),
        visible,
        paused,
        active_confirm: None,
    }
}

fn set_overlay_paused_on_main(paused: bool) {
    if let Some(mtm) = MainThreadMarker::new() {
        set_overlay_paused_on_main_with_mtm(mtm, paused);
    }
}

fn set_overlay_paused_on_main_with_mtm(mtm: MainThreadMarker, paused: bool) {
    OVERLAY_PANEL.with(|slot| {
        let mut guard = slot.borrow_mut();
        if let Some(existing) = guard.as_mut() {
            existing.paused = paused;
            if existing.active_confirm.is_none() && existing.visible {
                apply_overlay_visual_state(mtm, existing);
                existing.panel.orderFrontRegardless();
            }
        }
    });
}

fn show_or_update_overlay(
    mtm: MainThreadMarker,
    text: &str,
    kill_switch: Arc<EscKillSwitch>,
    yield_pause: Arc<YieldPause>,
) {
    let is_paused = yield_pause.is_paused();
    OVERLAY_PANEL.with(|slot| {
        let mut guard = slot.borrow_mut();
        if let Some(existing) = guard.as_mut() {
            existing.base_text = text.to_string();
            existing.visible = true;
            existing.paused = is_paused;
            if existing.active_confirm.is_none() {
                apply_overlay_visual_state(mtm, existing);
                existing.panel.orderFrontRegardless();
                publish_stop_panel_window_id(&existing.panel);
            }
            return;
        }

        let state = create_overlay_state(mtm, text, kill_switch, yield_pause, true, is_paused);
        apply_overlay_visual_state(mtm, &state);
        state.panel.orderFrontRegardless();
        publish_stop_panel_window_id(&state.panel);
        *guard = Some(state);
    });
}

fn show_confirm_on_main(
    mtm: MainThreadMarker,
    req_id: u64,
    prompt_text: String,
    signal: Arc<ConfirmSignal>,
    kill_switch: Arc<EscKillSwitch>,
    yield_pause: Arc<YieldPause>,
) {
    let is_paused = yield_pause.is_paused();
    let replaced_prev = OVERLAY_PANEL.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.is_none() {
            *guard = Some(create_overlay_state(
                mtm,
                "agent controls: desktop",
                kill_switch,
                yield_pause,
                false,
                is_paused,
            ));
        }
        let st = guard.as_mut().expect("initialized above");
        let prev = st.active_confirm.replace(ActiveConfirmUi {
            req_id,
            prompt_text,
            signal,
        });
        CONFIRM_MODE_ACTIVE.store(true, Ordering::Release);
        apply_overlay_visual_state(mtm, st);
        st.panel.orderFrontRegardless();
        publish_stop_panel_window_id(&st.panel);
        prev
    });
    if let Some(prev) = replaced_prev {
        prev.signal.resolve(ConfirmOutcome::Cancel);
    }
}

fn restore_post_confirm_visual_state(mtm: MainThreadMarker, st: &OverlayState) {
    if st.visible {
        apply_overlay_visual_state(mtm, st);
        st.panel.orderFrontRegardless();
        publish_stop_panel_window_id(&st.panel);
    } else {
        st.panel.orderOut(None);
        clear_stop_panel_window_id();
    }
}

fn complete_confirm_on_main(decision: ConfirmOutcome) {
    let Some(mtm) = MainThreadMarker::new() else {
        resolve_active_confirm(decision);
        return;
    };
    let taken = OVERLAY_PANEL.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let active = st.active_confirm.take()?;
        CONFIRM_MODE_ACTIVE.store(false, Ordering::Release);
        restore_post_confirm_visual_state(mtm, st);
        Some(active)
    });
    if let Some(active) = taken {
        clear_active_confirm(active.req_id);
        active.signal.resolve(decision);
    }
}

fn clear_confirm_if_matching_on_main(
    mtm: MainThreadMarker,
    req_id: u64,
    kill_switch: &EscKillSwitch,
    yield_pause: &YieldPause,
) {
    OVERLAY_PANEL.with(|slot| {
        let mut guard = slot.borrow_mut();
        if let Some(st) = guard.as_mut()
            && st
                .active_confirm
                .as_ref()
                .is_some_and(|c| c.req_id == req_id)
        {
            st.active_confirm = None;
            if kill_switch.is_control_active() {
                yield_pause.arm(input::current_cursor_point());
            }
            CONFIRM_MODE_ACTIVE.store(false, Ordering::Release);
            restore_post_confirm_visual_state(mtm, st);
        }
    });
}

fn hide_overlay() {
    let cancelled = OVERLAY_PANEL.with(|slot| {
        if let Some(existing) = slot.borrow_mut().as_mut() {
            existing.visible = false;
            existing.paused = false;
            let active = existing.active_confirm.take();
            existing.panel.orderOut(None);
            return active;
        }
        None
    });
    CONFIRM_MODE_ACTIVE.store(false, Ordering::Release);
    clear_stop_panel_window_id();
    if let Some(active) = cancelled {
        clear_active_confirm(active.req_id);
        active.signal.resolve(ConfirmOutcome::Stopped);
    }
    // Also wake any in-flight confirm request registered on a worker thread whose main-queue
    // `show_confirm_on_main` closure has not executed yet.
    resolve_active_confirm(ConfirmOutcome::Stopped);
}

fn run_ns_alert(mtm: MainThreadMarker, title: &str, message: &str) -> bool {
    let alert = NSAlert::new(mtm);
    alert.setAlertStyle(NSAlertStyle::Informational);
    alert.setMessageText(&NSString::from_str(title));
    alert.setInformativeText(&NSString::from_str(message));
    alert.addButtonWithTitle(&NSString::from_str("Allow"));
    alert.addButtonWithTitle(&NSString::from_str("Deny"));
    alert.runModal() == NSAlertFirstButtonReturn
}

fn run_confirm_dialog_command(
    cmd: std::process::Command,
    timeout: Duration,
) -> Result<bool, RpcError> {
    let output = match subprocess::run_command_with_timeout(cmd, timeout) {
        Ok(output) => output,
        Err(SubprocessError::TimedOut { timeout, pid }) => {
            tracing::warn!(
                pid,
                timeout_ms = timeout.as_millis(),
                "osascript confirmation dialog timed out"
            );
            return Err(subprocess::timeout_rpc_error(
                "/usr/bin/osascript",
                timeout,
                "The headless confirmation dialog timed out or could not be shown in a locked/headless session. Run desktopd in GUI mode or retry once the desktop is unlocked.",
            ));
        }
        Err(err) => {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("osascript failed: {err}"),
                "Verify /usr/bin/osascript is available or run desktopd in GUI mode.",
            ));
        }
    };
    Ok(output.status.success() && String::from_utf8_lossy(&output.stdout).trim() == "Allow")
}

/// Fallback dialog when running headless without `run_main_loop` (only reached if Confirm mode is opted in).
pub fn confirm_dialog_fallback(title: &str, message: &str) -> Result<bool, RpcError> {
    let script = "on run argv\ndisplay dialog (item 1 of argv) with title (item 2 of argv) buttons {\"Deny\", \"Allow\"} default button \"Deny\" cancel button \"Deny\" giving up after 120\nreturn button returned of result\nend run";
    let mut cmd = std::process::Command::new("/usr/bin/osascript");
    cmd.args(["-e", script, message, title]);
    run_confirm_dialog_command(cmd, CONFIRM_PILL_TIMEOUT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_labels_and_button_geometry_fit_pill() {
        let running = overlay_label_text("agent controls: desktop");
        assert!(running.contains("Double-Esc or Stop"));

        let paused = paused_overlay_label_text();
        assert!(paused.contains("Paused (you have control)"));
        assert!(paused_label_width() > 200.0);
        assert!(running_label_width() > paused_label_width());

        let confirm = confirm_overlay_label_text("Step 2/3: click @e3 in Notes", "click @e3");
        assert!(confirm.starts_with("Confirm · "));
        assert!(confirm_label_width() > 280.0);
        assert!(
            12.0 + confirm_label_width()
                + 10.0
                + ALLOW_BTN_WIDTH
                + BTN_GAP
                + CANCEL_BTN_WIDTH
                + BTN_GAP
                + STOP_BTN_WIDTH
                + 10.0
                <= CONFIRM_PILL_WIDTH + 0.01
        );

        // Long or control-character-laden prompts are sanitized cleanly.
        let sanitized = confirm_overlay_label_text(
            "Step 1/1: click\n\u{202E}button with a very long title that should truncate cleanly",
            "",
        );
        assert!(!sanitized.contains('\n'));
        assert!(!sanitized.contains('\u{202E}'));
        assert!(sanitized.ends_with('…'));
    }

    #[test]
    fn confirm_signal_wakes_on_allow_cancel_stop_disarm_and_timeout() {
        // Allow resolves cleanly and first-writer wins.
        let sig_allow = Arc::new(ConfirmSignal::new());
        let stop = Arc::new(AtomicBool::new(false));
        let active = Arc::new(AtomicBool::new(true));
        let worker_sig = Arc::clone(&sig_allow);
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            worker_sig.resolve(ConfirmOutcome::Allow);
            worker_sig.resolve(ConfirmOutcome::Cancel); // ignored
        });
        let outcome = sig_allow
            .wait_with_stop(&stop, &active, Duration::from_secs(2))
            .unwrap();
        t.join().unwrap();
        assert_eq!(outcome, ConfirmOutcome::Allow);

        // Cancel resolves cleanly.
        let sig_cancel = Arc::new(ConfirmSignal::new());
        sig_cancel.resolve(ConfirmOutcome::Cancel);
        assert_eq!(
            sig_cancel
                .wait_with_stop(&stop, &active, Duration::from_secs(1))
                .unwrap(),
            ConfirmOutcome::Cancel
        );

        // External stop_flag wakes waiter without hanging.
        let sig_stop = Arc::new(ConfirmSignal::new());
        let stop2 = Arc::new(AtomicBool::new(false));
        let active2 = Arc::new(AtomicBool::new(true));
        let stop_setter = Arc::clone(&stop2);
        let t2 = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            stop_setter.store(true, Ordering::Release);
        });
        let outcome2 = sig_stop
            .wait_with_stop(&stop2, &active2, Duration::from_secs(2))
            .unwrap();
        t2.join().unwrap();
        assert_eq!(outcome2, ConfirmOutcome::Stopped);

        // Disarming control_active (e.g. trigger_stop resetting stop_flag or client disconnect)
        // wakes waiter immediately with Stopped instead of hanging until timeout.
        let sig_disarm = Arc::new(ConfirmSignal::new());
        let stop_disarm = Arc::new(AtomicBool::new(false));
        let active_disarm = Arc::new(AtomicBool::new(true));
        let active_clearer = Arc::clone(&active_disarm);
        let t3 = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            active_clearer.store(false, Ordering::Release);
        });
        let outcome3 = sig_disarm
            .wait_with_stop(&stop_disarm, &active_disarm, Duration::from_secs(2))
            .unwrap();
        t3.join().unwrap();
        assert_eq!(outcome3, ConfirmOutcome::Stopped);

        // Timeout returns ErrorCode::Timeout cleanly.
        let sig_timeout = ConfirmSignal::new();
        let stop3 = AtomicBool::new(false);
        let active3 = AtomicBool::new(true);
        let err = sig_timeout
            .wait_with_stop(&stop3, &active3, Duration::from_millis(30))
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
    }

    #[test]
    fn confirm_dialog_command_handles_allow_deny_and_timeout() {
        let mut allow_cmd = std::process::Command::new("/bin/sh");
        allow_cmd.args(["-c", "printf 'Allow\\n'"]);
        assert!(run_confirm_dialog_command(allow_cmd, Duration::from_secs(2)).unwrap());

        let mut gave_up_cmd = std::process::Command::new("/bin/sh");
        gave_up_cmd.args(["-c", "printf '\\n'"]);
        assert!(!run_confirm_dialog_command(gave_up_cmd, Duration::from_secs(2)).unwrap());

        let mut deny_cmd = std::process::Command::new("/bin/sh");
        deny_cmd.args(["-c", "exit 1"]);
        assert!(!run_confirm_dialog_command(deny_cmd, Duration::from_secs(2)).unwrap());

        let mut stalled_cmd = std::process::Command::new("/bin/sh");
        stalled_cmd.args(["-c", "exec sleep 60"]);
        let start = Instant::now();
        let err = run_confirm_dialog_command(stalled_cmd, Duration::from_millis(120)).unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "timed-out confirm dialog fallback should return promptly"
        );
    }
}
