use std::cell::RefCell;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;

use block2::RcBlock;
use desktop_core::{EscKillSwitch, YieldPause};
use desktop_proto::{ErrorCode, Point, RpcError};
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

const PILL_WIDTH: f64 = 440.0;
const PILL_HEIGHT: f64 = 36.0;
const STOP_BTN_WIDTH: f64 = 62.0;
const RESUME_BTN_WIDTH: f64 = 72.0;
const BTN_GAP: f64 = 8.0;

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

/// Return the macOS `CGWindowID` of the floating Stop pill `NSPanel`, if created.
#[must_use]
pub fn stop_panel_window_id() -> Option<u32> {
    let id = STOP_PANEL_WINDOW_ID.load(Ordering::Acquire);
    (id != 0).then_some(id)
}

struct OverlayState {
    panel: Retained<NSPanel>,
    label: Retained<NSTextField>,
    resume_button: Retained<NSButton>,
    _stop_button: Retained<NSButton>,
    /// Retained explicitly because `NSControl.target` is unretained/weak in AppKit.
    _button_target: Retained<OverlayButtonTarget>,
    base_text: String,
    visible: bool,
    paused: bool,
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
            // Re-read live pause state on the main queue so out-of-order worker dispatches
            // never desynchronize the pill from actual Resume/Pause transitions.
            if kill_switch.is_control_active() {
                set_overlay_paused_on_main(yield_pause.is_paused());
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
        rx.recv_timeout(std::time::Duration::from_secs(125))
            .map_err(|_| RpcError::new(ErrorCode::Timeout, "confirmation dialog timed out"))
    }

    pub fn shutdown(&self) {
        // Latch stop_flag before disarming yield_pause so a paused worker can never slip
        // through a transient window where both flags read false.
        self.kill_switch.stop_flag().store(true, Ordering::Release);
        self.kill_switch.set_control_active(false);
        self.yield_pause.disarm();
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                hide_overlay();
                crate::overlay::clear_overlay_annotations_on_main();
                let app = NSApplication::sharedApplication(mtm);
                app.terminate(None);
            }
        });
    }
}

/// Start the macOS AppKit runloop on the process main thread.
///
/// Registers a global physical input monitor that only arms while a mutating control lease is
/// active (`kill_switch.is_control_active()`), ignores synthetic agent events stamped with
/// `SYNTHETIC_MARK`:
/// - Physical double-Esc (within 450 ms, non-repeat) triggers an instant hard stop via
///   [`EscKillSwitch`] and hides the pill.
/// - Physical mouse movement past `mouse_deadband_px`, physical left/right mouse clicks, and
///   physical non-Esc key presses trigger soft yield-pause via [`YieldPause`] (when enabled in
///   policy) and flip the floating pill to `Paused (you have control) · Resume | Stop`.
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
                    }
                } else {
                    monitor_ks.on_other_physical_key();
                    if monitor_yp.on_key_down(false, false) {
                        set_overlay_paused_on_main(true);
                    }
                }
            }
            NSEventType::MouseMoved
            | NSEventType::LeftMouseDragged
            | NSEventType::RightMouseDragged => {
                if let Some(pt) = event_cursor_point(ev)
                    && monitor_yp.on_mouse_move(pt, synthetic)
                {
                    set_overlay_paused_on_main(true);
                }
            }
            NSEventType::LeftMouseDown | NSEventType::RightMouseDown
                if monitor_yp.on_mouse_down(synthetic) =>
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

fn running_label_width() -> f64 {
    PILL_WIDTH - STOP_BTN_WIDTH - 28.0
}

fn paused_label_width() -> f64 {
    PILL_WIDTH - STOP_BTN_WIDTH - RESUME_BTN_WIDTH - BTN_GAP - 28.0
}

fn apply_overlay_visual_state(st: &OverlayState) {
    if st.paused {
        let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.24, 0.16, 0.05, 0.92);
        st.panel.setBackgroundColor(Some(&bg));
        let ns_text = NSString::from_str(paused_overlay_label_text());
        st.label.setStringValue(&ns_text);
        st.label.setFrame(NSRect::new(
            NSPoint::new(12.0, 9.0),
            NSSize::new(paused_label_width(), 18.0),
        ));
        st.resume_button.setHidden(false);
    } else {
        let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.08, 0.09, 0.11, 0.88);
        st.panel.setBackgroundColor(Some(&bg));
        let ns_text = NSString::from_str(&overlay_label_text(&st.base_text));
        st.label.setStringValue(&ns_text);
        st.label.setFrame(NSRect::new(
            NSPoint::new(12.0, 9.0),
            NSSize::new(running_label_width(), 18.0),
        ));
        st.resume_button.setHidden(true);
    }
}

fn set_overlay_paused_on_main(paused: bool) {
    OVERLAY_PANEL.with(|slot| {
        let mut guard = slot.borrow_mut();
        if let Some(existing) = guard.as_mut()
            && existing.visible
        {
            existing.paused = paused;
            apply_overlay_visual_state(existing);
            existing.panel.orderFrontRegardless();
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
            apply_overlay_visual_state(existing);
            existing.panel.orderFrontRegardless();
            let win_num = existing.panel.windowNumber();
            if let Ok(wid) = u32::try_from(win_num)
                && wid != 0
                && STOP_PANEL_WINDOW_ID.swap(wid, Ordering::AcqRel) != wid
            {
                crate::capture::invalidate_shareable_content_cache();
            }
            return;
        }

        let visible = NSScreen::mainScreen(mtm)
            .map(|s| s.visibleFrame())
            .unwrap_or(NSRect::new(
                NSPoint::new(0.0, 0.0),
                NSSize::new(1440.0, 900.0),
            ));
        let frame = NSRect::new(
            NSPoint::new(
                visible.origin.x + visible.size.width - PILL_WIDTH - 14.0,
                visible.origin.y + 14.0,
            ),
            NSSize::new(PILL_WIDTH, PILL_HEIGHT),
        );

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
        // Allow mouse clicks on the non-activating pill so the Resume and Stop buttons work.
        panel.setIgnoresMouseEvents(false);
        panel.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::Stationary
                | NSWindowCollectionBehavior::FullScreenAuxiliary,
        );

        let ns_text = NSString::from_str(&overlay_label_text(text));
        let label = NSTextField::labelWithString(&ns_text, mtm);
        label.setTextColor(Some(&NSColor::whiteColor()));
        label.setFont(Some(&NSFont::systemFontOfSize(12.5)));

        let button_target = OverlayButtonTarget::new(kill_switch, yield_pause);
        let target_obj: &AnyObject = &button_target;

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
        resume_button.setFrame(NSRect::new(
            NSPoint::new(
                PILL_WIDTH - STOP_BTN_WIDTH - BTN_GAP - RESUME_BTN_WIDTH - 10.0,
                6.0,
            ),
            NSSize::new(RESUME_BTN_WIDTH, 24.0),
        ));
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
        stop_button.setFrame(NSRect::new(
            NSPoint::new(PILL_WIDTH - STOP_BTN_WIDTH - 10.0, 6.0),
            NSSize::new(STOP_BTN_WIDTH, 24.0),
        ));
        stop_button.setFont(Some(&NSFont::systemFontOfSize(12.0)));
        let stop_bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.85, 0.22, 0.22, 1.0);
        stop_button.setBezelColor(Some(&stop_bg));

        if let Some(content) = panel.contentView() {
            content.addSubview(&label);
            content.addSubview(&resume_button);
            content.addSubview(&stop_button);
        }
        let state = OverlayState {
            panel,
            label,
            resume_button,
            _stop_button: stop_button,
            _button_target: button_target,
            base_text: text.to_string(),
            visible: true,
            paused: is_paused,
        };
        apply_overlay_visual_state(&state);
        state.panel.orderFrontRegardless();
        let win_num = state.panel.windowNumber();
        if let Ok(wid) = u32::try_from(win_num)
            && wid != 0
        {
            STOP_PANEL_WINDOW_ID.store(wid, Ordering::Release);
            crate::capture::invalidate_shareable_content_cache();
        }
        *guard = Some(state);
    });
}

fn hide_overlay() {
    OVERLAY_PANEL.with(|slot| {
        if let Some(existing) = slot.borrow_mut().as_mut() {
            existing.visible = false;
            existing.paused = false;
            existing.panel.orderOut(None);
        }
    });
    if STOP_PANEL_WINDOW_ID.swap(0, Ordering::AcqRel) != 0 {
        crate::capture::invalidate_shareable_content_cache();
    }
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

/// Fallback dialog when running headless without `run_main_loop` (only reached if Confirm mode is opted in).
pub fn confirm_dialog_fallback(title: &str, message: &str) -> Result<bool, RpcError> {
    let script = "on run argv\ndisplay dialog (item 1 of argv) with title (item 2 of argv) buttons {\"Deny\", \"Allow\"} default button \"Deny\" cancel button \"Deny\" giving up after 120\nreturn button returned of result\nend run";
    let output = std::process::Command::new("/usr/bin/osascript")
        .args(["-e", script, message, title])
        .output()
        .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("osascript failed: {e}")))?;
    Ok(output.status.success() && String::from_utf8_lossy(&output.stdout).trim() == "Allow")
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
    }
}
