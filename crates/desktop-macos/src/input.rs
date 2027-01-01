use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use desktop_core::{ActionBatchGuard, StepExecInfo};
use desktop_proto::{
    AppInfo, ClickMode, ElementAction, ErrorCode, FocusMode, KeyCode, KeyCombo, Modifiers,
    MouseButton, Point, Rect, RpcError, ScrollDirection, TextMethod,
};
use objc2_app_kit::{NSPasteboard, NSPasteboardTypeString};
use objc2_foundation::NSString;

use crate::ax::{
    AxRefStore, FocusedInputState, FocusedTextTarget, inspect_focused_text_target,
    require_accessibility, set_clipboard,
};
use crate::ffi::{
    self, CGEventRef, CGPoint, CfOwned, K_CG_EVENT_FLAG_MASK_ALTERNATE,
    K_CG_EVENT_FLAG_MASK_COMMAND, K_CG_EVENT_FLAG_MASK_CONTROL, K_CG_EVENT_FLAG_MASK_SECONDARY_FN,
    K_CG_EVENT_FLAG_MASK_SHIFT, K_CG_EVENT_LEFT_MOUSE_DOWN, K_CG_EVENT_LEFT_MOUSE_DRAGGED,
    K_CG_EVENT_LEFT_MOUSE_UP, K_CG_EVENT_MOUSE_MOVED, K_CG_EVENT_OTHER_MOUSE_DOWN,
    K_CG_EVENT_OTHER_MOUSE_UP, K_CG_EVENT_RIGHT_MOUSE_DOWN, K_CG_EVENT_RIGHT_MOUSE_UP,
    K_CG_EVENT_SOURCE_STATE_HID_SYSTEM_STATE, K_CG_EVENT_SOURCE_USER_DATA, K_CG_HID_EVENT_TAP,
    K_CG_MOUSE_BUTTON_CENTER, K_CG_MOUSE_BUTTON_LEFT, K_CG_MOUSE_BUTTON_RIGHT,
    K_CG_MOUSE_EVENT_CLICK_STATE, K_CG_SCROLL_EVENT_UNIT_LINE, SYNTHETIC_MARK,
};
use crate::windows;

fn event_source() -> Result<CfOwned, RpcError> {
    // SAFETY: `CGEventSourceCreate` returns an owned +1 CGEventSourceRef.
    unsafe {
        CfOwned::from_owned(
            ffi::CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_HID_SYSTEM_STATE).cast_const(),
        )
    }
    .ok_or_else(|| RpcError::new(ErrorCode::BackendError, "CGEventSourceCreate failed"))
}

fn modifier_flags(mods: Modifiers) -> u64 {
    let mut f = 0u64;
    if mods.cmd {
        f |= K_CG_EVENT_FLAG_MASK_COMMAND;
    }
    if mods.ctrl {
        f |= K_CG_EVENT_FLAG_MASK_CONTROL;
    }
    if mods.alt {
        f |= K_CG_EVENT_FLAG_MASK_ALTERNATE;
    }
    if mods.shift {
        f |= K_CG_EVENT_FLAG_MASK_SHIFT;
    }
    if mods.fn_key {
        f |= K_CG_EVENT_FLAG_MASK_SECONDARY_FN;
    }
    f
}

fn check_interrupt(stop: &AtomicBool, paused: &AtomicBool) -> Result<(), RpcError> {
    if stop.load(Ordering::Acquire) {
        return Err(RpcError::with_next(
            ErrorCode::StoppedByUser,
            "stopped by the user during action",
            "Pause and check with the user before resuming.",
        ));
    }
    if paused.load(Ordering::Acquire) {
        return Err(RpcError::with_next(
            ErrorCode::PausedByUser,
            "paused by the user during action; session lease is preserved",
            "Wait for the user to finish or click Resume on the pill, then call resume (or retry act after Resume).",
        ));
    }
    Ok(())
}

const PASTE_SETTLE_DELAY: Duration = Duration::from_millis(150);
const WINDOW_RAISE_SETTLE_DELAY: Duration = Duration::from_millis(25);
const STOP_POLL_SLICE: Duration = Duration::from_millis(20);

fn sleep_abortable(stop: &AtomicBool, paused: &AtomicBool, dur: Duration) -> Result<(), RpcError> {
    let deadline = std::time::Instant::now() + dur;
    loop {
        check_interrupt(stop, paused)?;
        let now = std::time::Instant::now();
        if now >= deadline {
            return Ok(());
        }
        std::thread::sleep(deadline.saturating_duration_since(now).min(STOP_POLL_SLICE));
    }
}

fn apply_event_flags(ev: &CfOwned, mods: Modifiers) {
    let flags = modifier_flags(mods);
    // SAFETY: `ev` is a valid retained CGEventRef; setting `flags` unconditionally (including `0`)
    // clears any stale/latched HID modifier flags inherited from the event source.
    unsafe {
        ffi::CGEventSetFlags(ev.as_mut_ptr(), flags);
    }
}

fn post_event_unconditional(ev: CfOwned, mods: Modifiers) {
    apply_event_flags(&ev, mods);
    // SAFETY: `ev` is a valid retained CGEventRef; tagging `SYNTHETIC_MARK` ensures matching
    // release events never trigger yield-pause or the kill-switch.
    unsafe {
        ffi::CGEventSetIntegerValueField(
            ev.as_mut_ptr(),
            K_CG_EVENT_SOURCE_USER_DATA,
            SYNTHETIC_MARK,
        );
        ffi::CGEventPost(K_CG_HID_EVENT_TAP, ev.as_mut_ptr());
    }
}

fn post_event(
    ev: CfOwned,
    mods: Modifiers,
    stop: &AtomicBool,
    paused: &AtomicBool,
) -> Result<(), RpcError> {
    check_interrupt(stop, paused)?;
    post_event_unconditional(ev, mods);
    Ok(())
}

fn current_cursor_location() -> Option<CGPoint> {
    // SAFETY: `CGEventCreate(NULL)` captures the current mouse location.
    let ev = unsafe { CfOwned::from_owned(ffi::CGEventCreate(std::ptr::null_mut()).cast_const()) }?;
    // SAFETY: `ev` is a valid retained CGEventRef.
    Some(unsafe { ffi::CGEventGetLocation(ev.as_mut_ptr()) })
}

pub(crate) fn current_cursor_point() -> Option<Point> {
    current_cursor_location().map(|pt| Point { x: pt.x, y: pt.y })
}

static NEXT_BATCH_FOCUS_ID: AtomicU64 = AtomicU64::new(1);

/// Shared batch-level focus/cursor state held across a multi-step `act` batch so `FocusMode::Auto`
/// borrows and restores the user's frontmost application and cursor position ONCE per batch instead
/// of paying activate/restore sleeps on every step.
pub struct BatchFocusState {
    id: u64,
    focus_mode: FocusMode,
    saved: bool,
    prev_pid: Option<i32>,
    prev_cursor: Option<CGPoint>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
}

pub type BatchFocusHandle = Arc<Mutex<Option<BatchFocusState>>>;

pub fn new_batch_focus_handle() -> BatchFocusHandle {
    Arc::new(Mutex::new(None))
}

pub struct BatchFocusGuard {
    id: u64,
    handle: BatchFocusHandle,
}

pub fn begin_action_batch(
    handle: &BatchFocusHandle,
    focus_mode: FocusMode,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
) -> Option<Box<dyn ActionBatchGuard>> {
    if focus_mode != FocusMode::Auto {
        return None;
    }
    let id = NEXT_BATCH_FOCUS_ID.fetch_add(1, Ordering::Relaxed);
    let mut guard = handle.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(BatchFocusState {
        id,
        focus_mode,
        saved: false,
        prev_pid: None,
        prev_cursor: None,
        stop,
        paused,
    });
    Some(Box::new(BatchFocusGuard {
        id,
        handle: Arc::clone(handle),
    }))
}

fn restore_cursor_and_focus(
    prev_cursor: Option<CGPoint>,
    prev_pid: Option<i32>,
    stop: &AtomicBool,
    paused: &AtomicBool,
) {
    if stop.load(Ordering::Acquire) || paused.load(Ordering::Acquire) {
        return;
    }
    if let Some(pt) = prev_cursor
        && let Ok(src) = event_source()
    {
        // SAFETY: Move pointer back silently without marking a click.
        if let Some(ev) = unsafe {
            CfOwned::from_owned(
                ffi::CGEventCreateMouseEvent(
                    src.as_mut_ptr(),
                    K_CG_EVENT_MOUSE_MOVED,
                    pt,
                    K_CG_MOUSE_BUTTON_LEFT,
                )
                .cast_const(),
            )
        } {
            apply_event_flags(&ev, Modifiers::default());
            // SAFETY: `ev` is a valid retained CGEventRef; tagging `SYNTHETIC_MARK` and
            // posting to `K_CG_HID_EVENT_TAP` restores the cursor without tripping the kill-switch.
            unsafe {
                ffi::CGEventSetIntegerValueField(
                    ev.as_mut_ptr(),
                    K_CG_EVENT_SOURCE_USER_DATA,
                    SYNTHETIC_MARK,
                );
                ffi::CGEventPost(K_CG_HID_EVENT_TAP, ev.as_mut_ptr());
            }
        }
    }
    // Always allow a brief settle window after async CGEventPost before checking/restoring
    // focus so mouse-up/paste/Return finishes delivering to the target app and macOS finishes
    // any implicit click-to-activate before we decide whether focus changed. Re-check
    // stop/paused after sleeping so we never yank focus back if the human took control.
    if let Some(pid) = prev_pid {
        std::thread::sleep(Duration::from_millis(20));
        if !stop.load(Ordering::Acquire)
            && !paused.load(Ordering::Acquire)
            && windows::frontmost_pid() != Some(pid)
        {
            windows::activate_pid(pid);
        }
    }
}

impl ActionBatchGuard for BatchFocusGuard {
    fn flush_restore(&mut self) {
        let to_restore = {
            let mut guard = self.handle.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bs) = guard.as_mut()
                && bs.id == self.id
                && bs.saved
            {
                bs.saved = false;
                Some((
                    bs.prev_cursor.take(),
                    bs.prev_pid.take(),
                    Arc::clone(&bs.stop),
                    Arc::clone(&bs.paused),
                ))
            } else {
                None
            }
        };
        if let Some((cursor, pid, stop, paused)) = to_restore {
            restore_cursor_and_focus(cursor, pid, &stop, &paused);
        }
    }

    fn discard_restore(&mut self) {
        let mut guard = self.handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bs) = guard.as_mut()
            && bs.id == self.id
        {
            bs.saved = false;
            bs.prev_pid = None;
            bs.prev_cursor = None;
        }
    }
}

impl Drop for BatchFocusGuard {
    fn drop(&mut self) {
        let taken = {
            let mut guard = self.handle.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_some_and(|bs| bs.id == self.id) {
                guard.take()
            } else {
                None
            }
        };
        if let Some(state) = taken
            && state.saved
        {
            restore_cursor_and_focus(
                state.prev_cursor,
                state.prev_pid,
                &state.stop,
                &state.paused,
            );
        }
    }
}

/// Temporarily save previous frontmost app + cursor position when `FocusMode::Auto` must
/// briefly borrow focus or pointer, then restore both on drop if they changed (unless stopped or
/// yield-paused by the user, in which case human control wins immediately).
struct FocusRestoreGuard<'a> {
    prev_pid: Option<i32>,
    prev_cursor: Option<CGPoint>,
    stop: &'a AtomicBool,
    paused: &'a AtomicBool,
    active: bool,
}

impl<'a> FocusRestoreGuard<'a> {
    fn enter(
        target_pid: Option<i32>,
        focus_mode: FocusMode,
        stop: &'a AtomicBool,
        paused: &'a AtomicBool,
        batch: Option<&BatchFocusHandle>,
    ) -> Self {
        if focus_mode != FocusMode::Auto {
            if focus_mode == FocusMode::Foreground
                && let Some(pid) = target_pid
                && windows::frontmost_pid() != Some(pid)
            {
                windows::activate_pid(pid);
                std::thread::sleep(Duration::from_millis(30));
            }
            return Self {
                prev_pid: None,
                prev_cursor: None,
                stop,
                paused,
                active: false,
            };
        }

        // If inside a `FocusMode::Auto` action batch, save original focus/cursor lazily once and
        // let `BatchFocusGuard` restore them after the final step instead of bouncing per step.
        if let Some(batch_handle) = batch {
            let mut guard = batch_handle.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bs) = guard.as_mut()
                && bs.focus_mode == FocusMode::Auto
            {
                let cur_pid = windows::frontmost_pid();
                let had_prior_step = bs.saved;
                if !bs.saved {
                    bs.prev_pid = cur_pid;
                    bs.prev_cursor = current_cursor_location();
                    bs.saved = true;
                }
                drop(guard);
                if target_pid.is_some()
                    && target_pid != cur_pid
                    && let Some(pid) = target_pid
                {
                    // Allow any prior step's async CGEventPost (mouse-up / Return) to finish
                    // delivering to the previous app before switching focus to a different PID.
                    if had_prior_step {
                        let _ = sleep_abortable(stop, paused, Duration::from_millis(20));
                    }
                    if !stop.load(Ordering::Acquire) && !paused.load(Ordering::Acquire) {
                        windows::activate_pid(pid);
                        std::thread::sleep(Duration::from_millis(35));
                    }
                }
                return Self {
                    prev_pid: None,
                    prev_cursor: None,
                    stop,
                    paused,
                    active: false,
                };
            }
        }

        let prev_pid = windows::frontmost_pid();
        let prev_cursor = current_cursor_location();
        let needs_switch = target_pid.is_some() && target_pid != prev_pid;
        if needs_switch && let Some(pid) = target_pid {
            windows::activate_pid(pid);
            std::thread::sleep(Duration::from_millis(35));
        }
        Self {
            prev_pid,
            prev_cursor,
            stop,
            paused,
            active: true,
        }
    }
}

impl Drop for FocusRestoreGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        restore_cursor_and_focus(self.prev_cursor, self.prev_pid, self.stop, self.paused);
    }
}

fn raise_ref_window(
    live: &crate::ax::LiveRef,
    stop: &AtomicBool,
    paused: &AtomicBool,
) -> Result<bool, RpcError> {
    let app_query = live
        .app
        .bundle_id
        .as_deref()
        .or_else(|| (!live.app.name.trim().is_empty()).then_some(live.app.name.as_str()));
    raise_ref_window_with(
        live.window_id,
        || check_interrupt(stop, paused),
        || {
            let win = live
                .element
                .element_attr("AXWindow")
                .or_else(|| (live.role == "window").then(|| live.element.clone()))?;
            let raised = win.perform_action("AXRaise").is_ok();
            let mained = win.set_bool_true("AXMain").is_ok();
            Some(raised || mained)
        },
        |wid| crate::ax::raise_window_by_id(wid, app_query),
        || sleep_abortable(stop, paused, WINDOW_RAISE_SETTLE_DELAY),
    )
}

fn raise_ref_window_with<FInterrupt, FRaiseAx, FRaiseById, FSettle>(
    window_id: Option<u32>,
    mut check_interrupt_fn: FInterrupt,
    raise_ax_window: FRaiseAx,
    raise_by_window_id: FRaiseById,
    settle: FSettle,
) -> Result<bool, RpcError>
where
    FInterrupt: FnMut() -> Result<(), RpcError>,
    FRaiseAx: FnOnce() -> Option<bool>,
    FRaiseById: FnOnce(u32) -> bool,
    FSettle: FnOnce() -> Result<(), RpcError>,
{
    check_interrupt_fn()?;
    let raised = match raise_ax_window() {
        Some(true) => true,
        Some(false) | None => window_id.is_some_and(raise_by_window_id),
    };
    if raised {
        settle()?;
    }
    Ok(raised)
}

struct ClickRefHooks<FWrapper, FSemantic, FBounds, FEnter, FRaise, FClick> {
    try_wrapper_press: FWrapper,
    try_semantic_press: FSemantic,
    bounds: FBounds,
    enter_focus: FEnter,
    raise_window: FRaise,
    click_point: FClick,
}

fn click_ref_with<G, FWrapper, FSemantic, FBounds, FEnter, FRaise, FClick>(
    ref_id: &str,
    app_name: &str,
    target_pid: Option<i32>,
    click_mode: ClickMode,
    focus_mode: FocusMode,
    hooks: ClickRefHooks<FWrapper, FSemantic, FBounds, FEnter, FRaise, FClick>,
) -> Result<StepExecInfo, RpcError>
where
    FWrapper: FnOnce() -> bool,
    FSemantic: FnOnce() -> Option<bool>,
    FBounds: FnOnce() -> Option<Rect>,
    FEnter: FnOnce(Option<i32>) -> G,
    FRaise: FnOnce() -> Result<bool, RpcError>,
    FClick: FnOnce(Point) -> Result<StepExecInfo, RpcError>,
{
    // Tier 1a: Under `ClickMode::Auto`, if a wrapper container (e.g. `group "Copy ..."`) wraps a
    // single direct interactive control (like an unlabeled icon `AXButton`), delegate AXPress to
    // that child BEFORE calling AXPress on the container itself (Chromium often advertises a no-op
    // AXPress on wrapper `AXGroup`s).
    if (hooks.try_wrapper_press)() {
        return Ok(StepExecInfo {
            detail: format!(
                "pressed clickable child of {ref_id} in {app_name} via AXPress (background)"
            ),
            used_background: true,
        });
    }

    // Tier 1b: Zero-focus semantic AXPress (fastest, zero cursor warp, works in background).
    if let Some(pressed) = (hooks.try_semantic_press)() {
        if pressed {
            return Ok(StepExecInfo {
                detail: format!("pressed {ref_id} in {app_name} via AXPress (background)"),
                used_background: true,
            });
        }
        if click_mode == ClickMode::Semantic {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("AXPress failed on {ref_id}"),
                "Retry with mode=\"auto\" or mode=\"pointer\".",
            ));
        }
    }

    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            format!("{ref_id} in {app_name} requires foreground pointer input"),
            "Retry with focus_mode=\"auto\" (brief focus-and-restore) or focus_mode=\"foreground\".",
        ));
    }

    let bounds = (hooks.bounds)().ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::StaleRef,
            format!("{ref_id} has no visible bounding box"),
            "Take a fresh snapshot.",
        )
    })?;
    let _guard = (hooks.enter_focus)(target_pid);
    (hooks.raise_window)()?;
    let info = (hooks.click_point)(bounds.center())?;
    Ok(StepExecInfo {
        detail: format!("clicked {ref_id} in {app_name} ({})", info.detail),
        used_background: false,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn click_ref(
    refs: &AxRefStore,
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    ref_id: &str,
    button: MouseButton,
    count: u8,
    mods: Modifiers,
    click_mode: ClickMode,
    focus_mode: FocusMode,
) -> Result<StepExecInfo, RpcError> {
    require_accessibility()?;
    check_interrupt(stop, paused)?;
    let live = refs.get(ref_id)?;
    let can_delegate_wrapper = click_mode == ClickMode::Auto
        && button == MouseButton::Left
        && count == 1
        && mods.is_empty()
        && desktop_core::tree::is_label_inheriting_wrapper_role(&live.role);
    // Under `ClickMode::Auto`, skip semantic AXPress on `text`/`heading` leaves (Chromium attaches
    // no-op AXPress to static text inside React dropdowns) so pointer click dispatches cleanly.
    let skip_text_semantic = should_skip_direct_semantic_press(click_mode, &live.role);
    let can_semantic = click_mode != ClickMode::Pointer
        && !skip_text_semantic
        && button == MouseButton::Left
        && count == 1
        && mods.is_empty()
        && live.actions.contains(&ElementAction::Press);

    click_ref_with(
        ref_id,
        &live.app.name,
        live.app.pid.map(|p| p as i32),
        click_mode,
        focus_mode,
        ClickRefHooks {
            try_wrapper_press: || {
                can_delegate_wrapper
                    && find_single_clickable_child(&live.element)
                        .is_some_and(|child_btn| child_btn.perform_action("AXPress").is_ok())
            },
            try_semantic_press: || {
                can_semantic.then(|| live.element.perform_action("AXPress").is_ok())
            },
            bounds: || live.element.bounds(),
            enter_focus: |pid| FocusRestoreGuard::enter(pid, focus_mode, stop, paused, batch),
            raise_window: || raise_ref_window(&live, stop, paused),
            click_point: |pt| click_point_raw(stop, paused, pt, button, count, mods),
        },
    )
}

fn should_skip_direct_semantic_press(click_mode: ClickMode, role: &str) -> bool {
    click_mode == ClickMode::Auto && matches!(role, "text" | "heading")
}

fn find_single_clickable_child(container: &crate::ax::AxElement) -> Option<crate::ax::AxElement> {
    find_single_clickable_child_with(
        container,
        |el| el.string_attr("AXRole").unwrap_or_default(),
        |el| {
            el.string_attr("AXTitle")
                .is_some_and(|s| !s.trim().is_empty())
                || el
                    .string_attr("AXDescription")
                    .is_some_and(|s| !s.trim().is_empty())
        },
        |el| el.bool_attr("AXEnabled").unwrap_or(true),
        |el| el.element_array_attr("AXChildren"),
    )
}

/// Only delegate a wrapper container's `AXPress` when it wraps a single **unlabeled, enabled**
/// clickable control (e.g., `<div aria-label="Copy ..."><button><svg/></button></div>`).
/// Never hijack clicks on rows/cards whose child has its own distinct label (such as a `"Delete"`
/// or `"Close"` button inside a selectable list item) or when the child is disabled.
fn find_single_clickable_child_with<N, R, L, E, C>(
    container: &N,
    mut role_of: R,
    mut has_own_label: L,
    mut is_enabled: E,
    mut children_of: C,
) -> Option<N>
where
    R: FnMut(&N) -> String,
    L: FnMut(&N) -> bool,
    E: FnMut(&N) -> bool,
    C: FnMut(&N) -> Vec<N>,
{
    let mut found: Option<N> = None;
    for child in children_of(container) {
        let raw_role = role_of(&child);
        if is_delegatable_clickable_ax_role(&raw_role) {
            // Any labeled or disabled interactive child means the container is NOT a pure
            // label-forwarding wrapper around a single unlabeled icon button.
            if has_own_label(&child) || !is_enabled(&child) || found.is_some() {
                return None;
            }
            found = Some(child);
        } else if raw_role == "AXGroup" {
            // Unwrap at most one intermediate anonymous wrapper group
            // (e.g. `<div aria-label="Copy"><span><button/></span></div>`).
            if has_own_label(&child) {
                continue;
            }
            for grandchild in children_of(&child) {
                let grand_role = role_of(&grandchild);
                if is_delegatable_clickable_ax_role(&grand_role) {
                    if has_own_label(&grandchild) || !is_enabled(&grandchild) || found.is_some() {
                        return None;
                    }
                    found = Some(grandchild);
                }
            }
        }
    }
    found
}

fn is_delegatable_clickable_ax_role(raw_role: &str) -> bool {
    matches!(
        raw_role,
        "AXButton" | "AXLink" | "AXCheckBox" | "AXRadioButton" | "AXPopUpButton" | "AXMenuButton"
    )
}

#[allow(clippy::too_many_arguments)]
pub fn click_point(
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    point: Point,
    button: MouseButton,
    count: u8,
    mods: Modifiers,
    focus_mode: FocusMode,
) -> Result<StepExecInfo, RpcError> {
    require_accessibility()?;
    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            "raw coordinate clicks require foreground HID pointer input on macOS",
            "Target an @eN ref from snapshot for background AXPress, or use focus_mode=\"auto\".",
        ));
    }
    let _guard = FocusRestoreGuard::enter(None, focus_mode, stop, paused, batch);
    click_point_raw(stop, paused, point, button, count, mods)
}

fn click_point_raw(
    stop: &AtomicBool,
    paused: &AtomicBool,
    point: Point,
    button: MouseButton,
    count: u8,
    mods: Modifiers,
) -> Result<StepExecInfo, RpcError> {
    let src = event_source()?;
    let pt = CGPoint {
        x: point.x,
        y: point.y,
    };
    let (down_ty, up_ty, btn) = match button {
        MouseButton::Left => (
            K_CG_EVENT_LEFT_MOUSE_DOWN,
            K_CG_EVENT_LEFT_MOUSE_UP,
            K_CG_MOUSE_BUTTON_LEFT,
        ),
        MouseButton::Right => (
            K_CG_EVENT_RIGHT_MOUSE_DOWN,
            K_CG_EVENT_RIGHT_MOUSE_UP,
            K_CG_MOUSE_BUTTON_RIGHT,
        ),
        MouseButton::Middle => (
            K_CG_EVENT_OTHER_MOUSE_DOWN,
            K_CG_EVENT_OTHER_MOUSE_UP,
            K_CG_MOUSE_BUTTON_CENTER,
        ),
    };

    let mv = make_mouse(&src, K_CG_EVENT_MOUSE_MOVED, pt, btn)?;
    post_event(mv, Modifiers::default(), stop, paused)?;
    sleep_abortable(stop, paused, Duration::from_millis(20))?;

    for click_state in 1..=count.max(1) {
        let down_ev = make_mouse(&src, down_ty, pt, btn)?;
        let up_ev = make_mouse(&src, up_ty, pt, btn)?;
        // SAFETY: Sets clickState (1, 2, 3) for single/double/triple clicks on valid CGEvents.
        unsafe {
            ffi::CGEventSetIntegerValueField(
                down_ev.as_mut_ptr(),
                K_CG_MOUSE_EVENT_CLICK_STATE,
                i64::from(click_state),
            );
            ffi::CGEventSetIntegerValueField(
                up_ev.as_mut_ptr(),
                K_CG_MOUSE_EVENT_CLICK_STATE,
                i64::from(click_state),
            );
        }
        post_event(down_ev, mods, stop, paused)?;
        // Once mouse-down is posted, always post its matching mouse-up so the button is never
        // left stuck down if stop/yield-pause fires mid-click.
        post_event_unconditional(up_ev, mods);
        if click_state < count {
            sleep_abortable(stop, paused, Duration::from_millis(25))?;
        }
    }

    Ok(StepExecInfo {
        detail: format!("clicked ({:.0}, {:.0})", point.x, point.y),
        used_background: false,
    })
}

pub fn hover_point(
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    point: Point,
    focus_mode: FocusMode,
) -> Result<StepExecInfo, RpcError> {
    require_accessibility()?;
    hover_point_with(stop, paused, batch, point, focus_mode, |pt| {
        let src = event_source()?;
        let ev = make_mouse(
            &src,
            K_CG_EVENT_MOUSE_MOVED,
            CGPoint { x: pt.x, y: pt.y },
            K_CG_MOUSE_BUTTON_LEFT,
        )?;
        post_event(ev, Modifiers::default(), stop, paused)
    })
}

fn hover_point_with<FPostMove>(
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    point: Point,
    focus_mode: FocusMode,
    post_move: FPostMove,
) -> Result<StepExecInfo, RpcError>
where
    FPostMove: FnOnce(Point) -> Result<(), RpcError>,
{
    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            "hover requires physical pointer movement on macOS",
            "Retry with focus_mode=\"auto\" or focus_mode=\"foreground\".",
        ));
    }
    let _guard = FocusRestoreGuard::enter(None, focus_mode, stop, paused, batch);
    post_move(point)?;
    Ok(StepExecInfo {
        detail: format!("hovered ({:.0}, {:.0})", point.x, point.y),
        used_background: false,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn drag(
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    from: Point,
    to: Point,
    mods: Modifiers,
    focus_mode: FocusMode,
) -> Result<StepExecInfo, RpcError> {
    require_accessibility()?;
    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            "drag requires foreground pointer input",
            "Use focus_mode=\"auto\" or \"foreground\".",
        ));
    }
    let _guard = FocusRestoreGuard::enter(None, focus_mode, stop, paused, batch);
    let src = event_source()?;
    let p1 = CGPoint {
        x: from.x,
        y: from.y,
    };
    let p2 = CGPoint { x: to.x, y: to.y };

    post_event(
        make_mouse(&src, K_CG_EVENT_MOUSE_MOVED, p1, K_CG_MOUSE_BUTTON_LEFT)?,
        Modifiers::default(),
        stop,
        paused,
    )?;
    sleep_abortable(stop, paused, Duration::from_millis(25))?;
    post_event(
        make_mouse(&src, K_CG_EVENT_LEFT_MOUSE_DOWN, p1, K_CG_MOUSE_BUTTON_LEFT)?,
        mods,
        stop,
        paused,
    )?;

    let steps = 12;
    let mut last_pt = p1;
    let drag_res: Result<(), RpcError> = (|| {
        for step in 1..=steps {
            let t = f64::from(step) / f64::from(steps);
            let cur = CGPoint {
                x: p1.x + (p2.x - p1.x) * t,
                y: p1.y + (p2.y - p1.y) * t,
            };
            post_event(
                make_mouse(
                    &src,
                    K_CG_EVENT_LEFT_MOUSE_DRAGGED,
                    cur,
                    K_CG_MOUSE_BUTTON_LEFT,
                )?,
                mods,
                stop,
                paused,
            )?;
            last_pt = cur;
            sleep_abortable(stop, paused, Duration::from_millis(12))?;
        }
        Ok(())
    })();

    // Always release the left mouse button once mouse-down has been posted so interrupting
    // mid-drag on yield-pause or stop never leaves the button stuck pressed.
    if let Ok(up_ev) = make_mouse(
        &src,
        K_CG_EVENT_LEFT_MOUSE_UP,
        last_pt,
        K_CG_MOUSE_BUTTON_LEFT,
    ) {
        post_event_unconditional(up_ev, mods);
    }
    drag_res?;
    Ok(StepExecInfo {
        detail: format!(
            "dragged ({:.0},{:.0}) -> ({:.0},{:.0})",
            from.x, from.y, to.x, to.y
        ),
        used_background: false,
    })
}

fn is_scroll_target_occluded(
    top: Option<&windows::HitTestWindow>,
    target_pid: Option<u32>,
    target_window_id: Option<u32>,
) -> bool {
    top.is_some_and(|top| {
        top.app.pid != target_pid
            || matches!(
                (top.window_id, target_window_id),
                (Some(top_wid), Some(target_wid)) if top_wid != target_wid
            )
    })
}

struct ScrollRefHooks<FAx, FBounds, FTop, FEnter, FRaise, FScroll> {
    try_ax_scroll: FAx,
    bounds: FBounds,
    window_at_point: FTop,
    enter_focus: FEnter,
    raise_window: FRaise,
    scroll_point: FScroll,
}

fn scroll_ref_with<G, FAx, FBounds, FTop, FEnter, FRaise, FScroll>(
    ref_id: &str,
    live_app: &AppInfo,
    live_window_id: Option<u32>,
    direction: ScrollDirection,
    focus_mode: FocusMode,
    hooks: ScrollRefHooks<FAx, FBounds, FTop, FEnter, FRaise, FScroll>,
) -> Result<StepExecInfo, RpcError>
where
    FAx: FnOnce() -> bool,
    FBounds: FnOnce() -> Option<Rect>,
    FTop: FnOnce(Point) -> Option<windows::HitTestWindow>,
    FEnter: FnOnce(Option<i32>) -> G,
    FRaise: FnOnce() -> Result<bool, RpcError>,
    FScroll: FnOnce(Point) -> Result<StepExecInfo, RpcError>,
{
    // Tier 1: Zero-focus, zero-cursor background AX scroll via ancestor AXScrollArea scrollbar.
    if (hooks.try_ax_scroll)() {
        return Ok(StepExecInfo {
            detail: format!(
                "scrolled {ref_id} {direction:?} in {} via AXScrollBar (background)",
                live_app.name
            ),
            used_background: true,
        });
    }

    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            format!(
                "{ref_id} in {} does not expose a writable AXScrollBar for background scrolling",
                live_app.name
            ),
            "Retry with focus_mode=\"auto\" (cursor-restoring scroll) or focus_mode=\"foreground\".",
        ));
    }

    let bounds = (hooks.bounds)().ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::StaleRef,
            format!("{ref_id} has no visible bounding box"),
            "Take a fresh snapshot.",
        )
    })?;
    let center = bounds.center();
    // macOS delivers wheel events to unfocused visible windows without activating them; only
    // temporarily activate `live.app.pid` and raise `live`'s window if another window (from
    // another app OR a same-PID sibling window) currently occludes `center`, or if Foreground
    // mode was requested.
    let top = (hooks.window_at_point)(center);
    let occluded = is_scroll_target_occluded(top.as_ref(), live_app.pid, live_window_id);
    let needs_raise = occluded || focus_mode == FocusMode::Foreground;
    let target_pid = if needs_raise {
        live_app.pid.map(|p| p as i32)
    } else {
        None
    };
    let _guard = (hooks.enter_focus)(target_pid);
    if needs_raise {
        (hooks.raise_window)()?;
    }
    (hooks.scroll_point)(center)
}

#[allow(clippy::too_many_arguments)]
pub fn scroll_ref(
    refs: &AxRefStore,
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    ref_id: &str,
    direction: ScrollDirection,
    amount: u32,
    focus_mode: FocusMode,
) -> Result<StepExecInfo, RpcError> {
    require_accessibility()?;
    check_interrupt(stop, paused)?;
    let live = refs.get(ref_id)?;
    scroll_ref_with(
        ref_id,
        &live.app,
        live.window_id,
        direction,
        focus_mode,
        ScrollRefHooks {
            try_ax_scroll: || try_ax_scroll(&live.element, direction, amount),
            bounds: || live.element.bounds(),
            window_at_point: |pt| windows::window_at_point(pt).ok().flatten(),
            enter_focus: |pid| FocusRestoreGuard::enter(pid, focus_mode, stop, paused, batch),
            raise_window: || raise_ref_window(&live, stop, paused),
            scroll_point: |pt| scroll_point_raw(stop, paused, pt, direction, amount),
        },
    )
}

/// Try adjusting an element's own or nearest ancestor `AXScrollArea`'s `AXVerticalScrollBar` /
/// `AXHorizontalScrollBar` value directly via Accessibility without moving the cursor or focusing.
fn try_ax_scroll(el: &crate::ax::AxElement, direction: ScrollDirection, amount: u32) -> bool {
    let bar_attr = match direction {
        ScrollDirection::Up | ScrollDirection::Down => "AXVerticalScrollBar",
        ScrollDirection::Left | ScrollDirection::Right => "AXHorizontalScrollBar",
    };
    let sign = match direction {
        ScrollDirection::Up | ScrollDirection::Left => -1.0,
        ScrollDirection::Down | ScrollDirection::Right => 1.0,
    };
    let delta = (f64::from(amount.clamp(1, 50)) * 0.05).clamp(0.02, 0.5);

    let mut cur = Some(el.clone());
    let mut had_writable_at_boundary = false;
    for _ in 0..16 {
        let Some(node) = cur else { break };
        let role = node.string_attr("AXRole").unwrap_or_default();
        let bar = if role == "AXScrollBar" {
            Some(node.clone())
        } else {
            node.element_attr(bar_attr)
        };
        if let Some(sb) = bar
            && let Some(val) = sb.f64_attr("AXValue")
        {
            let next = (val + sign * delta).clamp(0.0, 1.0);
            if (next - val).abs() > 1e-4 {
                if sb.set_f64_attr("AXValue", next).is_ok() {
                    return true;
                }
            } else if sb.set_f64_attr("AXValue", val).is_ok() {
                // Already at the 0.0/1.0 boundary of this writable scroll area; keep checking
                // outer containers in case a parent can still scroll, otherwise treat as handled.
                had_writable_at_boundary = true;
            }
        }
        cur = node.element_attr("AXParent");
    }
    had_writable_at_boundary
}

#[allow(clippy::too_many_arguments)]
pub fn scroll(
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    point: Point,
    direction: ScrollDirection,
    amount: u32,
    focus_mode: FocusMode,
) -> Result<StepExecInfo, RpcError> {
    require_accessibility()?;
    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            "raw coordinate scroll requires physical pointer input on macOS",
            "Target an @eN ref for background AX scrolling, or use focus_mode=\"auto\".",
        ));
    }
    let _guard = FocusRestoreGuard::enter(None, focus_mode, stop, paused, batch);
    scroll_point_raw(stop, paused, point, direction, amount)
}

fn scroll_point_raw(
    stop: &AtomicBool,
    paused: &AtomicBool,
    point: Point,
    direction: ScrollDirection,
    amount: u32,
) -> Result<StepExecInfo, RpcError> {
    let src = event_source()?;
    let pt = CGPoint {
        x: point.x,
        y: point.y,
    };
    post_event(
        make_mouse(&src, K_CG_EVENT_MOUSE_MOVED, pt, K_CG_MOUSE_BUTTON_LEFT)?,
        Modifiers::default(),
        stop,
        paused,
    )?;
    sleep_abortable(stop, paused, Duration::from_millis(15))?;
    let amt = amount as i32;
    let (dx, dy) = match direction {
        ScrollDirection::Up => (0, amt),
        ScrollDirection::Down => (0, -amt),
        ScrollDirection::Left => (amt, 0),
        ScrollDirection::Right => (-amt, 0),
    };
    // SAFETY: Creates a line-unit scroll wheel CGEvent.
    let ev = unsafe {
        CfOwned::from_owned(
            ffi::CGEventCreateScrollWheelEvent2(
                src.as_mut_ptr(),
                K_CG_SCROLL_EVENT_UNIT_LINE,
                2,
                dy,
                dx,
                0,
            )
            .cast_const(),
        )
    }
    .ok_or_else(|| RpcError::new(ErrorCode::BackendError, "scroll event creation failed"))?;
    post_event(ev, Modifiers::default(), stop, paused)?;
    Ok(StepExecInfo {
        detail: format!("scrolled {direction:?} by {amount}"),
        used_background: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_ax_set_text_with<FSet, FConfirm, FReturn>(
    rid: &str,
    char_count: usize,
    submit: bool,
    method: TextMethod,
    focus_mode: FocusMode,
    is_web_engine: bool,
    supports_ax_confirm: bool,
    set_ax_value: FSet,
    perform_ax_confirm: FConfirm,
    submit_via_return: FReturn,
) -> Result<Option<StepExecInfo>, RpcError>
where
    FSet: FnOnce() -> Result<(), crate::ffi::AXError>,
    FConfirm: FnOnce() -> Result<(), crate::ffi::AXError>,
    FReturn: FnOnce() -> Result<(), RpcError>,
{
    // If submit cannot use AXConfirm (Chromium/Electron/CEF controls do not reliably submit on
    // AXConfirm, or the control does not advertise AXConfirm), fail closed before mutating
    // `AXValue` whenever foreground Return fallback is disallowed by `FocusMode::Background` or
    // `TextMethod::Ax`.
    let can_try_ax_confirm = !is_web_engine && supports_ax_confirm;
    if submit && !can_try_ax_confirm {
        if focus_mode == FocusMode::Background {
            return Err(RpcError::with_next(
                ErrorCode::RequiresFocus,
                format!(
                    "submitting {rid} requires foreground Return input because AXConfirm is unavailable"
                ),
                "Retry with focus_mode=\"auto\" or focus_mode=\"foreground\", or pass submit=false.",
            ));
        }
        if method == TextMethod::Ax {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("AXConfirm submit is unavailable on {rid} under method=\"ax\""),
                "Retry with method=\"auto\" to allow Return key submission, or pass submit=false.",
            ));
        }
    }

    if set_ax_value().is_err() {
        if method == TextMethod::Ax {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("AXSetValue not supported on {rid}"),
                "Retry with method=\"auto\" or \"paste\".",
            ));
        }
        return Ok(None);
    }

    if !submit {
        return Ok(Some(StepExecInfo {
            detail: format!("set {char_count} chars on {rid} via AXSetValue (background)"),
            used_background: true,
        }));
    }

    if can_try_ax_confirm && perform_ax_confirm().is_ok() {
        return Ok(Some(StepExecInfo {
            detail: format!(
                "set {char_count} chars on {rid} via AXSetValue + AXConfirm (background)"
            ),
            used_background: true,
        }));
    }

    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            format!(
                "set {rid} via AXSetValue, but AXConfirm failed and submitting requires foreground Return input"
            ),
            "Retry with focus_mode=\"auto\" or focus_mode=\"foreground\", or pass submit=false.",
        ));
    }

    if method == TextMethod::Ax {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            format!("set {rid} via AXSetValue, but AXConfirm failed under method=\"ax\""),
            "Retry with method=\"auto\" to allow Return key submission, or pass submit=false.",
        ));
    }

    submit_via_return()?;
    Ok(Some(StepExecInfo {
        detail: format!("set {char_count} chars on {rid} via AXSetValue + Return"),
        used_background: false,
    }))
}

struct FocusRefForKeyHooks<FEnter, FRaise, FSetFocus, FIsFocused, FBounds, FClick, FSleep> {
    enter_focus: FEnter,
    raise_window: FRaise,
    set_ax_focused: FSetFocus,
    is_ax_focused: FIsFocused,
    bounds: FBounds,
    click_point: FClick,
    sleep_after_click: FSleep,
}

fn focus_ref_for_key_input_with<G, FEnter, FRaise, FSetFocus, FIsFocused, FBounds, FClick, FSleep>(
    target_pid: Option<i32>,
    has_ref: bool,
    hooks: FocusRefForKeyHooks<FEnter, FRaise, FSetFocus, FIsFocused, FBounds, FClick, FSleep>,
) -> Result<G, RpcError>
where
    FEnter: FnOnce(Option<i32>) -> G,
    FRaise: FnOnce() -> Result<bool, RpcError>,
    FSetFocus: FnMut(),
    FIsFocused: FnOnce() -> bool,
    FBounds: FnOnce() -> Option<Rect>,
    FClick: FnOnce(Point) -> Result<StepExecInfo, RpcError>,
    FSleep: FnOnce() -> Result<(), RpcError>,
{
    let mut set_ax_focused = hooks.set_ax_focused;
    if has_ref {
        set_ax_focused();
    }
    let guard = (hooks.enter_focus)(target_pid);
    if has_ref {
        (hooks.raise_window)()?;
        set_ax_focused();
        if !(hooks.is_ax_focused)()
            && let Some(bounds) = (hooks.bounds)().filter(|r| !r.is_empty())
        {
            (hooks.click_point)(bounds.center())?;
            (hooks.sleep_after_click)()?;
        }
    }
    Ok(guard)
}

fn focus_ref_for_key_input<'a>(
    target_live: Option<&crate::ax::LiveRef>,
    focus_mode: FocusMode,
    stop: &'a AtomicBool,
    paused: &'a AtomicBool,
    batch: Option<&BatchFocusHandle>,
) -> Result<FocusRestoreGuard<'a>, RpcError> {
    let target_pid = target_live.and_then(|live| live.app.pid.map(|p| p as i32));
    focus_ref_for_key_input_with(
        target_pid,
        target_live.is_some(),
        FocusRefForKeyHooks {
            enter_focus: |pid| FocusRestoreGuard::enter(pid, focus_mode, stop, paused, batch),
            raise_window: || match target_live {
                Some(live) => raise_ref_window(live, stop, paused),
                None => Ok(false),
            },
            set_ax_focused: || {
                if let Some(live) = target_live {
                    let _ = live.element.set_bool_true("AXFocused");
                }
            },
            is_ax_focused: || {
                target_live
                    .and_then(|live| live.element.bool_attr("AXFocused"))
                    .unwrap_or(false)
            },
            bounds: || target_live.and_then(|live| live.element.bounds()),
            click_point: |pt| {
                click_point_raw(stop, paused, pt, MouseButton::Left, 1, Modifiers::default())
            },
            sleep_after_click: || sleep_abortable(stop, paused, Duration::from_millis(20)),
        },
    )
}

struct PointerSetTextHooks<FFocus, FSelectAll, FEnterText, FSubmit> {
    focus_target: FFocus,
    select_all: FSelectAll,
    enter_text: FEnterText,
    submit_return: FSubmit,
}

fn run_pointer_set_text_with<G, FFocus, FSelectAll, FEnterText, FSubmit>(
    char_count: usize,
    replace: bool,
    submit: bool,
    hooks: PointerSetTextHooks<FFocus, FSelectAll, FEnterText, FSubmit>,
) -> Result<StepExecInfo, RpcError>
where
    FFocus: FnOnce() -> Result<G, RpcError>,
    FSelectAll: FnOnce() -> Result<(), RpcError>,
    FEnterText: FnOnce() -> Result<&'static str, RpcError>,
    FSubmit: FnOnce() -> Result<(), RpcError>,
{
    let _guard = (hooks.focus_target)()?;
    if replace {
        (hooks.select_all)()?;
    }
    let used_method = (hooks.enter_text)()?;
    if submit {
        (hooks.submit_return)()?;
    }
    Ok(StepExecInfo {
        detail: format!("entered {char_count} chars via {used_method}"),
        used_background: false,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn set_text(
    refs: &AxRefStore,
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    ref_id: Option<&str>,
    text: &str,
    replace: bool,
    submit: bool,
    method: TextMethod,
    focus_mode: FocusMode,
) -> Result<StepExecInfo, RpcError> {
    require_accessibility()?;
    check_interrupt(stop, paused)?;

    // Tier 1: Direct zero-focus AXSetValue (<5 ms, works in background).
    if matches!(method, TextMethod::Auto | TextMethod::Ax)
        && let Some(rid) = ref_id
    {
        let live = refs.get(rid)?;
        let current = live.element.string_attr("AXValue").unwrap_or_default();
        let target_val = if replace || current.is_empty() {
            text.to_string()
        } else {
            format!("{current}{text}")
        };
        let is_web_engine = submit && crate::ax::is_web_engine_app(&live.app);
        let supports_ax_confirm = live.actions.contains(&ElementAction::Confirm);
        if let Some(info) = try_ax_set_text_with(
            rid,
            text.chars().count(),
            submit,
            method,
            focus_mode,
            is_web_engine,
            supports_ax_confirm,
            || live.element.set_string_attr("AXValue", &target_val),
            || live.element.perform_action("AXConfirm"),
            || {
                check_interrupt(stop, paused)?;
                let _guard = focus_ref_for_key_input(Some(&live), focus_mode, stop, paused, batch)?;
                sleep_abortable(stop, paused, Duration::from_millis(15))?;
                press_key_raw(
                    stop,
                    paused,
                    KeyCombo {
                        key: KeyCode::Return,
                        modifiers: Modifiers::default(),
                    },
                    1,
                )
            },
        )? {
            return Ok(info);
        }
    }

    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            "control does not support background AXSetValue",
            "Retry with focus_mode=\"auto\" (brief focus-and-restore) or focus_mode=\"foreground\".",
        ));
    }

    let target_live = ref_id.map(|rid| refs.get(rid)).transpose()?;
    let is_short_ascii =
        text.len() <= 16 && text.is_ascii() && !text.contains('\n') && !text.contains('\r');

    run_pointer_set_text_with(
        text.chars().count(),
        replace,
        submit,
        PointerSetTextHooks {
            focus_target: || {
                focus_ref_for_key_input(target_live.as_ref(), focus_mode, stop, paused, batch)
            },
            select_all: || {
                press_key_raw(
                    stop,
                    paused,
                    KeyCombo {
                        key: KeyCode::A,
                        modifiers: Modifiers {
                            cmd: true,
                            ..Modifiers::default()
                        },
                    },
                    1,
                )?;
                sleep_abortable(stop, paused, Duration::from_millis(15))
            },
            enter_text: || match method {
                TextMethod::Type => {
                    type_unicode_chunks(stop, paused, text)?;
                    Ok("type")
                }
                TextMethod::Paste => {
                    paste_with_clipboard_restore(stop, paused, text)?;
                    Ok("paste")
                }
                TextMethod::Auto | TextMethod::Ax => {
                    if is_short_ascii {
                        type_unicode_chunks(stop, paused, text)?;
                        Ok("type")
                    } else {
                        paste_with_clipboard_restore(stop, paused, text)?;
                        Ok("paste")
                    }
                }
            },
            submit_return: || {
                sleep_abortable(stop, paused, Duration::from_millis(15))?;
                press_key_raw(
                    stop,
                    paused,
                    KeyCombo {
                        key: KeyCode::Return,
                        modifiers: Modifiers::default(),
                    },
                    1,
                )
            },
        },
    )
}

/// Strategy for inserting dictated text directly at the currently focused cursor on macOS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextInsertMethod {
    /// Save plain-text clipboard, write text, send synthetic `Cmd+V`, wait `settle_ms`, and
    /// optionally restore the previous clipboard contents if unchanged.
    Paste {
        restore_clipboard: bool,
        settle_ms: u64,
    },
    /// Inject chunked Unicode `CGEvent` keystrokes directly without touching the clipboard.
    Type,
}

/// Outcome classification for standalone dictation delivery at the focused cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictationInsertOutcomeKind {
    /// Text was inserted into the focused target via `Paste` or `Type`.
    Inserted,
    /// No editable text input was focused; skipped synthetic `Cmd+V`/typing and kept the dictated
    /// text on `NSPasteboard` without restoring the previous clipboard.
    KeptOnClipboard,
    /// Direct cursor insertion failed (e.g. Accessibility unavailable or pasteboard failure).
    Failed,
}

/// Structured result of delivering standalone dictated text, preserving target metadata and
/// clipboard-recovery state across inserted, unfocused-fallback, and failure paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictationInsertOutcome {
    pub kind: DictationInsertOutcomeKind,
    pub detail: String,
    pub target: FocusedTextTarget,
    /// True when the dictated text remains on the system clipboard for immediate `Cmd+V` recovery.
    pub on_clipboard: bool,
    /// Underlying error string when [`Self::kind`] is [`DictationInsertOutcomeKind::Failed`].
    pub error: Option<String>,
}

/// Deliver standalone dictated `text` safely:
/// - Inspects the focused macOS application, window, and UI element editability first.
/// - When [`FocusedInputState::NotEditable`] is detected (e.g. Finder desktop, button, list,
///   read-only web page body), avoids pasting/typing into nothing and instead places `text` onto
///   the clipboard without restoring the previous clipboard (`KeptOnClipboard`).
/// - When [`FocusedInputState::Editable`] or [`FocusedInputState::Unknown`] (e.g. custom GPU
///   terminals/editors or unhydrated Electron views), inserts via `method` and falls back to
///   keeping `text` on the clipboard if direct insertion fails.
#[must_use]
pub fn insert_dictated_text_at_cursor(
    text: &str,
    method: TextInsertMethod,
) -> DictationInsertOutcome {
    if text.is_empty() {
        return DictationInsertOutcome {
            kind: DictationInsertOutcomeKind::Inserted,
            detail: "empty".to_string(),
            target: FocusedTextTarget::default(),
            on_clipboard: false,
            error: None,
        };
    }
    let target = inspect_focused_text_target();
    deliver_dictation_with(text, method, target, insert_text_at_cursor, set_clipboard)
}

fn deliver_dictation_with<FInsert, FClipboard>(
    text: &str,
    method: TextInsertMethod,
    target: FocusedTextTarget,
    mut insert_fn: FInsert,
    mut clipboard_fn: FClipboard,
) -> DictationInsertOutcome
where
    FInsert: FnMut(&str, TextInsertMethod) -> Result<String, RpcError>,
    FClipboard: FnMut(&str) -> Result<(), RpcError>,
{
    if text.is_empty() {
        return DictationInsertOutcome {
            kind: DictationInsertOutcomeKind::Inserted,
            detail: "empty".to_string(),
            target,
            on_clipboard: false,
            error: None,
        };
    }

    if target.input_state == FocusedInputState::NotEditable {
        let chars = text.chars().count();
        let role_desc = target
            .focused_role
            .as_deref()
            .unwrap_or("no focused element");
        return match clipboard_fn(text) {
            Ok(()) => DictationInsertOutcome {
                kind: DictationInsertOutcomeKind::KeptOnClipboard,
                detail: format!(
                    "no text input focused ({role_desc}); kept {chars} chars on clipboard"
                ),
                target,
                on_clipboard: true,
                error: None,
            },
            Err(err) => DictationInsertOutcome {
                kind: DictationInsertOutcomeKind::Failed,
                detail: format!("no text input focused ({role_desc}) and clipboard write failed"),
                target,
                on_clipboard: false,
                error: Some(err.to_string()),
            },
        };
    }

    match insert_fn(text, method) {
        Ok(detail) => {
            let on_clipboard = matches!(
                method,
                TextInsertMethod::Paste {
                    restore_clipboard: false,
                    ..
                }
            );
            DictationInsertOutcome {
                kind: DictationInsertOutcomeKind::Inserted,
                detail,
                target,
                on_clipboard,
                error: None,
            }
        }
        Err(err) => {
            let copied = clipboard_fn(text).is_ok();
            let detail = if copied {
                "direct insert failed; kept on clipboard".to_string()
            } else {
                "direct insert failed".to_string()
            };
            DictationInsertOutcome {
                kind: DictationInsertOutcomeKind::Failed,
                detail,
                target,
                on_clipboard: copied,
                error: Some(err.to_string()),
            }
        }
    }
}

/// Insert `text` directly at the current cursor position in whatever macOS application currently
/// holds keyboard focus, without stealing focus or moving the pointer.
///
/// All posted `CGEvent`s are tagged with [`SYNTHETIC_MARK`] and explicitly reset modifier flags
/// so global hotkey monitors, double-tap triggers, and kill-switches ignore them.
pub fn insert_text_at_cursor(text: &str, method: TextInsertMethod) -> Result<String, RpcError> {
    if text.is_empty() {
        return Ok("empty".to_string());
    }
    require_accessibility()?;
    let stop = AtomicBool::new(false);
    let paused = AtomicBool::new(false);
    match method {
        TextInsertMethod::Paste {
            restore_clipboard,
            settle_ms,
        } => {
            let settle = Duration::from_millis(settle_ms.clamp(50, 1_500));
            paste_with_clipboard_restore_opts(&stop, &paused, text, restore_clipboard, settle)?;
            Ok(format!("pasted {} chars", text.chars().count()))
        }
        TextInsertMethod::Type => {
            type_unicode_chunks(&stop, &paused, text)?;
            Ok(format!("typed {} chars", text.chars().count()))
        }
    }
}

/// Fastest bulk text entry: save current NSPasteboard string, paste via Cmd+V, restore original.
fn paste_with_clipboard_restore(
    stop: &AtomicBool,
    paused: &AtomicBool,
    text: &str,
) -> Result<(), RpcError> {
    paste_with_clipboard_restore_opts(stop, paused, text, true, PASTE_SETTLE_DELAY)
}

fn paste_with_clipboard_restore_opts(
    stop: &AtomicBool,
    paused: &AtomicBool,
    text: &str,
    restore_clipboard: bool,
    settle_delay: Duration,
) -> Result<(), RpcError> {
    let pb = NSPasteboard::generalPasteboard();
    // SAFETY: `NSPasteboardTypeString` is a static AppKit constant.
    let saved = if restore_clipboard {
        unsafe { pb.stringForType(NSPasteboardTypeString) }.map(|s| s.to_string())
    } else {
        None
    };
    let _ = pb.clearContents();
    let ns_text = NSString::from_str(text);
    // SAFETY: `NSPasteboardTypeString` is valid and `ns_text` is a retained NSString.
    let ok = unsafe { pb.setString_forType(&ns_text, NSPasteboardTypeString) };
    if !ok {
        if restore_clipboard && let Some(prev) = saved {
            let ns_prev = NSString::from_str(&prev);
            // SAFETY: `NSPasteboardTypeString` is a static AppKit constant and `ns_prev` is retained.
            unsafe {
                let _ = pb.setString_forType(&ns_prev, NSPasteboardTypeString);
            }
        }
        return type_unicode_chunks(stop, paused, text);
    }
    let after_write_count = pb.changeCount();

    let paste_res = press_key_raw(
        stop,
        paused,
        KeyCombo {
            key: KeyCode::V,
            modifiers: Modifiers {
                cmd: true,
                ..Modifiers::default()
            },
        },
        1,
    );
    // Chromium/Electron browsers read NSPasteboard asynchronously after Cmd+V; wait in short
    // stop/pause-aware slices so the target consumes the pasted text before we restore the clipboard.
    let settle_res = if paste_res.is_ok() && restore_clipboard {
        sleep_abortable(stop, paused, settle_delay)
    } else {
        Ok(())
    };

    // Only restore if requested and nothing else modified the clipboard in the meantime.
    if restore_clipboard && pb.changeCount() == after_write_count {
        let _ = pb.clearContents();
        if let Some(prev) = saved {
            let ns_prev = NSString::from_str(&prev);
            // SAFETY: `NSPasteboardTypeString` is a static AppKit constant and `ns_prev` is retained.
            unsafe {
                let _ = pb.setString_forType(&ns_prev, NSPasteboardTypeString);
            }
        }
    }
    paste_res.and(settle_res)
}

fn type_unicode_chunks(stop: &AtomicBool, paused: &AtomicBool, text: &str) -> Result<(), RpcError> {
    let src = event_source()?;
    for (line_idx, line) in text.split('\n').enumerate() {
        if line_idx > 0 {
            press_key_raw(
                stop,
                paused,
                KeyCombo {
                    key: KeyCode::Return,
                    modifiers: Modifiers::default(),
                },
                1,
            )?;
        }
        // Chunk by whole Unicode scalar values, <= 16 UTF-16 code units per event so surrogate
        // pairs never split across CGEvents.
        let mut chunk: Vec<u16> = Vec::with_capacity(16);
        let flush = |buf: &mut Vec<u16>| -> Result<(), RpcError> {
            if buf.is_empty() {
                return Ok(());
            }
            let down_ev = make_key(&src, 0, true)?;
            let up_ev = make_key(&src, 0, false)?;
            // SAFETY: `buf` is valid UTF-16 for `buf.len()` code units.
            unsafe {
                ffi::CGEventKeyboardSetUnicodeString(down_ev.as_mut_ptr(), buf.len(), buf.as_ptr());
                ffi::CGEventKeyboardSetUnicodeString(up_ev.as_mut_ptr(), buf.len(), buf.as_ptr());
            }
            post_event(down_ev, Modifiers::default(), stop, paused)?;
            post_event_unconditional(up_ev, Modifiers::default());
            buf.clear();
            sleep_abortable(stop, paused, Duration::from_millis(6))?;
            Ok(())
        };

        for ch in line.chars() {
            let mut tmp = [0u16; 2];
            let units = ch.encode_utf16(&mut tmp);
            if chunk.len() + units.len() > 16 {
                flush(&mut chunk)?;
            }
            chunk.extend_from_slice(units);
        }
        flush(&mut chunk)?;
    }
    Ok(())
}

pub fn press_key_combo(
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    combo: KeyCombo,
    repeat: u8,
    focus_mode: FocusMode,
) -> Result<StepExecInfo, RpcError> {
    require_accessibility()?;
    press_key_combo_with(
        stop,
        paused,
        batch,
        combo,
        repeat,
        focus_mode,
        KeyComboHooks {
            frontmost_pid: windows::frontmost_pid,
            post_to_pid: |pid| {
                let src = event_source()?;
                let code = combo.key.macos_keycode();
                for _ in 0..repeat.max(1) {
                    check_interrupt(stop, paused)?;
                    for down in [true, false] {
                        let ev = make_key(&src, code, down)?;
                        apply_event_flags(&ev, combo.modifiers);
                        // SAFETY: `ev` is a valid retained CGEventRef; tag `SYNTHETIC_MARK` and post to `pid`.
                        unsafe {
                            ffi::CGEventSetIntegerValueField(
                                ev.as_mut_ptr(),
                                K_CG_EVENT_SOURCE_USER_DATA,
                                SYNTHETIC_MARK,
                            );
                            ffi::CGEventPostToPid(pid, ev.as_mut_ptr());
                        }
                    }
                }
                Ok(())
            },
            post_raw: || press_key_raw(stop, paused, combo, repeat),
        },
    )
}

struct KeyComboHooks<FPid, FPostPid, FPostRaw> {
    frontmost_pid: FPid,
    post_to_pid: FPostPid,
    post_raw: FPostRaw,
}

fn press_key_combo_with<FPid, FPostPid, FPostRaw>(
    stop: &AtomicBool,
    paused: &AtomicBool,
    batch: Option<&BatchFocusHandle>,
    combo: KeyCombo,
    repeat: u8,
    focus_mode: FocusMode,
    hooks: KeyComboHooks<FPid, FPostPid, FPostRaw>,
) -> Result<StepExecInfo, RpcError>
where
    FPid: FnOnce() -> Option<i32>,
    FPostPid: FnOnce(i32) -> Result<(), RpcError>,
    FPostRaw: FnOnce() -> Result<(), RpcError>,
{
    if focus_mode == FocusMode::Background {
        // Attempt `CGEventPostToPid` to focused app if a valid positive PID is known, otherwise
        // fail closed with RequiresFocus.
        let Some(pid) = (hooks.frontmost_pid)().filter(|&pid| pid > 0) else {
            return Err(RpcError::with_next(
                ErrorCode::RequiresFocus,
                "cannot post background key event without an active target application PID",
                "Retry with focus_mode=\"auto\" or focus_mode=\"foreground\", or focus an app first.",
            ));
        };
        (hooks.post_to_pid)(pid)?;
        return Ok(StepExecInfo {
            detail: format!("posted {:?} x{repeat} to pid {pid}", combo.key),
            used_background: true,
        });
    }
    let _guard = FocusRestoreGuard::enter(None, focus_mode, stop, paused, batch);
    (hooks.post_raw)()?;
    Ok(StepExecInfo {
        detail: format!("pressed {:?} x{repeat}", combo.key),
        used_background: false,
    })
}

fn press_key_raw(
    stop: &AtomicBool,
    paused: &AtomicBool,
    combo: KeyCombo,
    repeat: u8,
) -> Result<(), RpcError> {
    let src = event_source()?;
    let code = combo.key.macos_keycode();
    for i in 0..repeat.max(1) {
        let down_ev = make_key(&src, code, true)?;
        let up_ev = make_key(&src, code, false)?;
        post_event(down_ev, combo.modifiers, stop, paused)?;
        // Always post the matching key-up once key-down succeeded so a key is never left stuck.
        post_event_unconditional(up_ev, combo.modifiers);
        if i + 1 < repeat {
            sleep_abortable(stop, paused, Duration::from_millis(15))?;
        }
    }
    Ok(())
}

fn make_mouse(
    src: &CfOwned,
    event_type: u32,
    point: CGPoint,
    button: u32,
) -> Result<CfOwned, RpcError> {
    // SAFETY: `src` is a valid CGEventSourceRef.
    unsafe {
        CfOwned::from_owned(
            ffi::CGEventCreateMouseEvent(src.as_mut_ptr(), event_type, point, button).cast_const(),
        )
    }
    .ok_or_else(|| RpcError::new(ErrorCode::BackendError, "CGEventCreateMouseEvent failed"))
}

fn make_key(src: &CfOwned, code: u16, down: bool) -> Result<CfOwned, RpcError> {
    // SAFETY: `src` is a valid CGEventSourceRef.
    unsafe {
        CfOwned::from_owned(
            ffi::CGEventCreateKeyboardEvent(src.as_mut_ptr(), code, down).cast_const(),
        )
    }
    .ok_or_else(|| RpcError::new(ErrorCode::BackendError, "CGEventCreateKeyboardEvent failed"))
}

#[allow(dead_code)]
fn _keep_cgeventref(_: Option<CGEventRef>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_hover_and_raw_scroll_refuse_pointer_movement() {
        let stop = AtomicBool::new(false);
        let paused = AtomicBool::new(false);
        let pt = Point { x: 100.0, y: 100.0 };

        let hover_err = hover_point(&stop, &paused, None, pt, FocusMode::Background).unwrap_err();
        assert!(matches!(
            hover_err.code,
            ErrorCode::RequiresFocus | ErrorCode::PermissionDenied
        ));

        let scroll_err = scroll(
            &stop,
            &paused,
            None,
            pt,
            ScrollDirection::Down,
            3,
            FocusMode::Background,
        )
        .unwrap_err();
        assert!(matches!(
            scroll_err.code,
            ErrorCode::RequiresFocus | ErrorCode::PermissionDenied
        ));
    }

    #[test]
    fn apply_event_flags_clears_latched_modifiers_when_unmodified() {
        let src = event_source().expect("CGEventSourceCreate");
        let ev = make_key(&src, KeyCode::Return.macos_keycode(), true).expect("make_key");

        // Simulate stale Command + Shift flags on the CGEvent.
        apply_event_flags(
            &ev,
            Modifiers {
                cmd: true,
                shift: true,
                ..Modifiers::default()
            },
        );
        // SAFETY: `ev` is a valid retained CGEventRef.
        let set_flags = unsafe { ffi::CGEventGetFlags(ev.as_mut_ptr()) };
        assert_ne!(set_flags & K_CG_EVENT_FLAG_MASK_COMMAND, 0);
        assert_ne!(set_flags & K_CG_EVENT_FLAG_MASK_SHIFT, 0);

        // Applying default (unmodified) modifiers must explicitly clear modifier bits to 0.
        apply_event_flags(&ev, Modifiers::default());
        // SAFETY: `ev` is a valid retained CGEventRef.
        let cleared_flags = unsafe { ffi::CGEventGetFlags(ev.as_mut_ptr()) };
        assert_eq!(
            cleared_flags
                & (K_CG_EVENT_FLAG_MASK_COMMAND
                    | K_CG_EVENT_FLAG_MASK_CONTROL
                    | K_CG_EVENT_FLAG_MASK_ALTERNATE
                    | K_CG_EVENT_FLAG_MASK_SHIFT
                    | K_CG_EVENT_FLAG_MASK_SECONDARY_FN),
            0,
            "unmodified events must clear stale modifier bits"
        );
    }

    #[test]
    fn sleep_abortable_returns_stopped_or_paused_with_stop_precedence() {
        let stop = AtomicBool::new(true);
        let paused = AtomicBool::new(true);
        let start = std::time::Instant::now();
        let err = sleep_abortable(&stop, &paused, PASTE_SETTLE_DELAY).unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(
            start.elapsed() < Duration::from_millis(50),
            "abortable paste settle must exit immediately when stop is latched"
        );

        stop.store(false, Ordering::Release);
        let start = std::time::Instant::now();
        let err = sleep_abortable(&stop, &paused, PASTE_SETTLE_DELAY).unwrap_err();
        assert_eq!(err.code, ErrorCode::PausedByUser);
        assert!(
            start.elapsed() < Duration::from_millis(50),
            "abortable paste settle must exit immediately when yield-paused"
        );
    }

    #[test]
    fn background_press_key_combo_requires_focus_when_frontmost_pid_is_none() {
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let combo = KeyCombo {
            key: KeyCode::Return,
            modifiers: Modifiers::default(),
        };

        // Background + missing or non-positive PID must fail closed with RequiresFocus and never
        // post global HID or invoke CGEventPostToPid.
        for bad_pid in [None, Some(0), Some(-1)] {
            let mut posted_pid = None;
            let mut posted_raw = false;
            let err = press_key_combo_with(
                &stop,
                &paused,
                None,
                combo,
                1,
                FocusMode::Background,
                KeyComboHooks {
                    frontmost_pid: || bad_pid,
                    post_to_pid: |pid| {
                        posted_pid = Some(pid);
                        Ok(())
                    },
                    post_raw: || {
                        posted_raw = true;
                        Ok(())
                    },
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequiresFocus);
            assert_eq!(posted_pid, None);
            assert!(!posted_raw);
        }

        // Background + known positive frontmost PID posts directly to that PID without raw HID.
        let mut posted_pid = None;
        let mut posted_raw = false;
        let info = press_key_combo_with(
            &stop,
            &paused,
            None,
            combo,
            2,
            FocusMode::Background,
            KeyComboHooks {
                frontmost_pid: || Some(4242),
                post_to_pid: |pid| {
                    posted_pid = Some(pid);
                    Ok(())
                },
                post_raw: || {
                    posted_raw = true;
                    Ok(())
                },
            },
        )
        .unwrap();
        assert!(info.used_background);
        assert_eq!(posted_pid, Some(4242));
        assert!(!posted_raw);

        // Auto / Foreground modes use raw global HID and do not query frontmost_pid via the
        // background hook. Scope Auto in a batch and discard_restore so the unit test never
        // emits live cursor-restore HID events.
        let handle = new_batch_focus_handle();
        let mut batch_guard = begin_action_batch(
            &handle,
            FocusMode::Auto,
            Arc::clone(&stop),
            Arc::clone(&paused),
        )
        .unwrap();
        let mut pid_queried = false;
        let auto_info = press_key_combo_with(
            &stop,
            &paused,
            Some(&handle),
            combo,
            1,
            FocusMode::Auto,
            KeyComboHooks {
                frontmost_pid: || {
                    pid_queried = true;
                    None
                },
                post_to_pid: |_| unreachable!("auto mode should not use background post_to_pid"),
                post_raw: || {
                    posted_raw = true;
                    Ok(())
                },
            },
        )
        .unwrap();
        assert!(!auto_info.used_background);
        assert!(!pid_queried);
        assert!(posted_raw);
        batch_guard.discard_restore();
    }

    #[test]
    fn auto_hover_point_captures_batch_focus_without_clobbering_background_or_foreground() {
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let handle = new_batch_focus_handle();
        let mut batch_guard = begin_action_batch(
            &handle,
            FocusMode::Auto,
            Arc::clone(&stop),
            Arc::clone(&paused),
        )
        .expect("Auto batch guard");
        let pt = Point { x: 120.0, y: 240.0 };

        // Background mode fails closed before touching batch focus or posting pointer movement.
        let mut moved = false;
        let bg_err = hover_point_with(
            &stop,
            &paused,
            Some(&handle),
            pt,
            FocusMode::Background,
            |_| {
                moved = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(bg_err.code, ErrorCode::RequiresFocus);
        assert!(!moved);
        assert!(
            !handle.lock().unwrap().as_ref().unwrap().saved,
            "Background hover must not capture Auto batch focus"
        );

        // Foreground mode moves the pointer without capturing Auto batch focus.
        let mut moved_pt = None;
        let fg_info = hover_point_with(
            &stop,
            &paused,
            Some(&handle),
            pt,
            FocusMode::Foreground,
            |p| {
                moved_pt = Some(p);
                Ok(())
            },
        )
        .unwrap();
        assert!(!fg_info.used_background);
        assert_eq!(moved_pt, Some(pt));
        assert!(
            !handle.lock().unwrap().as_ref().unwrap().saved,
            "Foreground hover must not capture Auto batch focus"
        );

        // Auto mode captures batch focus/cursor BEFORE posting the hover move.
        let mut saved_before_move = false;
        let auto_info =
            hover_point_with(&stop, &paused, Some(&handle), pt, FocusMode::Auto, |_| {
                saved_before_move = handle.lock().unwrap().as_ref().unwrap().saved;
                Ok(())
            })
            .unwrap();
        assert!(!auto_info.used_background);
        assert!(
            saved_before_move,
            "Auto hover must capture BatchFocusState before posting MOUSE_MOVED"
        );
        {
            let st = handle.lock().unwrap();
            let bs = st.as_ref().unwrap();
            assert!(bs.saved);
            if current_cursor_location().is_some() {
                assert!(bs.prev_cursor.is_some());
            }
            if windows::frontmost_pid().is_some() {
                assert!(bs.prev_pid.is_some());
            }
        }

        // Subsequent Auto hover preserves previously captured prev_pid / prev_cursor.
        {
            let mut st = handle.lock().unwrap();
            let bs = st.as_mut().unwrap();
            bs.prev_pid = Some(77777);
            bs.prev_cursor = Some(CGPoint { x: 11.0, y: 22.0 });
        }
        hover_point_with(
            &stop,
            &paused,
            Some(&handle),
            Point { x: 300.0, y: 400.0 },
            FocusMode::Auto,
            |_| Ok(()),
        )
        .unwrap();
        {
            let st = handle.lock().unwrap();
            let bs = st.as_ref().unwrap();
            assert_eq!(bs.prev_pid, Some(77777));
            let saved_pt = bs.prev_cursor.expect("saved cursor preserved");
            assert_eq!((saved_pt.x, saved_pt.y), (11.0, 22.0));
        }

        batch_guard.discard_restore();
    }

    #[test]
    fn auto_press_key_combo_captures_batch_focus_without_clobbering_background_or_foreground() {
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let handle = new_batch_focus_handle();
        let mut batch_guard = begin_action_batch(
            &handle,
            FocusMode::Auto,
            Arc::clone(&stop),
            Arc::clone(&paused),
        )
        .expect("Auto batch guard");
        let combo = KeyCombo {
            key: KeyCode::Tab,
            modifiers: Modifiers {
                cmd: true,
                ..Modifiers::default()
            },
        };

        // Background mode uses CGEventPostToPid and leaves Auto batch state untouched.
        let mut posted_pid = None;
        let bg_info = press_key_combo_with(
            &stop,
            &paused,
            Some(&handle),
            combo,
            1,
            FocusMode::Background,
            KeyComboHooks {
                frontmost_pid: || Some(4242),
                post_to_pid: |pid| {
                    posted_pid = Some(pid);
                    Ok(())
                },
                post_raw: || unreachable!("background key must not post raw HID"),
            },
        )
        .unwrap();
        assert!(bg_info.used_background);
        assert_eq!(posted_pid, Some(4242));
        assert!(
            !handle.lock().unwrap().as_ref().unwrap().saved,
            "Background key must not capture Auto batch focus"
        );

        // Foreground mode posts raw HID without capturing Auto batch focus.
        let mut fg_posted_raw = false;
        let fg_info = press_key_combo_with(
            &stop,
            &paused,
            Some(&handle),
            combo,
            1,
            FocusMode::Foreground,
            KeyComboHooks {
                frontmost_pid: || unreachable!("foreground key must not query background PID"),
                post_to_pid: |_| unreachable!("foreground key must not use CGEventPostToPid"),
                post_raw: || {
                    fg_posted_raw = true;
                    Ok(())
                },
            },
        )
        .unwrap();
        assert!(!fg_info.used_background);
        assert!(fg_posted_raw);
        assert!(
            !handle.lock().unwrap().as_ref().unwrap().saved,
            "Foreground key must not capture Auto batch focus"
        );

        // Auto mode captures batch focus/cursor BEFORE posting a focus-changing key combo.
        let mut saved_before_key = false;
        let auto_info = press_key_combo_with(
            &stop,
            &paused,
            Some(&handle),
            combo,
            1,
            FocusMode::Auto,
            KeyComboHooks {
                frontmost_pid: || {
                    unreachable!("auto key must not use background frontmost_pid hook")
                },
                post_to_pid: |_| unreachable!("auto key must not use CGEventPostToPid"),
                post_raw: || {
                    saved_before_key = handle.lock().unwrap().as_ref().unwrap().saved;
                    Ok(())
                },
            },
        )
        .unwrap();
        assert!(!auto_info.used_background);
        assert!(
            saved_before_key,
            "Auto key must capture BatchFocusState before posting key combo"
        );
        {
            let st = handle.lock().unwrap();
            let bs = st.as_ref().unwrap();
            assert!(bs.saved);
            if current_cursor_location().is_some() {
                assert!(bs.prev_cursor.is_some());
            }
            if windows::frontmost_pid().is_some() {
                assert!(bs.prev_pid.is_some());
            }
        }

        // Subsequent Auto key step preserves previously captured prev_pid / prev_cursor.
        {
            let mut st = handle.lock().unwrap();
            let bs = st.as_mut().unwrap();
            bs.prev_pid = Some(88888);
            bs.prev_cursor = Some(CGPoint { x: 33.0, y: 44.0 });
        }
        press_key_combo_with(
            &stop,
            &paused,
            Some(&handle),
            combo,
            1,
            FocusMode::Auto,
            KeyComboHooks {
                frontmost_pid: || {
                    unreachable!("auto key must not use background frontmost_pid hook")
                },
                post_to_pid: |_| unreachable!("auto key must not use CGEventPostToPid"),
                post_raw: || Ok(()),
            },
        )
        .unwrap();
        {
            let st = handle.lock().unwrap();
            let bs = st.as_ref().unwrap();
            assert_eq!(bs.prev_pid, Some(88888));
            let saved_pt = bs.prev_cursor.expect("saved cursor preserved");
            assert_eq!((saved_pt.x, saved_pt.y), (33.0, 44.0));
        }

        batch_guard.discard_restore();
    }

    #[test]
    fn ax_set_text_submit_falls_back_to_return_on_web_engine_and_confirm_failure() {
        // 1. Web-engine (Chromium/Helium) omnibox skips AXConfirm and falls back to Return in Auto/Foreground.
        for mode in [FocusMode::Auto, FocusMode::Foreground] {
            let mut set_called = false;
            let mut confirm_called = false;
            let mut return_called = false;
            let info = try_ax_set_text_with(
                "@e5",
                19,
                true,
                TextMethod::Auto,
                mode,
                true,
                true,
                || {
                    set_called = true;
                    Ok(())
                },
                || {
                    confirm_called = true;
                    Ok(())
                },
                || {
                    return_called = true;
                    Ok(())
                },
            )
            .unwrap()
            .expect("should handle via Tier 1 + Return");
            assert!(set_called);
            assert!(
                !confirm_called,
                "web-engine controls must not rely on AXConfirm for submit"
            );
            assert!(return_called);
            assert!(!info.used_background);
            assert!(info.detail.contains("Return"));
        }

        // 2. Web-engine + submit + FocusMode::Background fails closed with RequiresFocus before mutating AXValue.
        let mut set_called = false;
        let mut return_called = false;
        let bg_web_err = try_ax_set_text_with(
            "@e5",
            19,
            true,
            TextMethod::Auto,
            FocusMode::Background,
            true,
            true,
            || {
                set_called = true;
                Ok(())
            },
            || unreachable!("AXConfirm should not run for web-engine apps"),
            || {
                return_called = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(bg_web_err.code, ErrorCode::RequiresFocus);
        assert!(!set_called);
        assert!(!return_called);

        // 3. Native app without advertised AXConfirm + Background fails BEFORE mutating AXValue.
        let mut set_called = false;
        let bg_no_confirm_err = try_ax_set_text_with(
            "@e2",
            5,
            true,
            TextMethod::Auto,
            FocusMode::Background,
            false,
            false,
            || {
                set_called = true;
                Ok(())
            },
            || unreachable!("AXConfirm should not run when unsupported"),
            || unreachable!("Return should not run in Background"),
        )
        .unwrap_err();
        assert_eq!(bg_no_confirm_err.code, ErrorCode::RequiresFocus);
        assert!(!set_called);

        // 4. method="ax" + submit refuses HID Return fallback on web-engine and on AXConfirm failure.
        let mut set_called = false;
        let ax_only_web_err = try_ax_set_text_with(
            "@e5",
            19,
            true,
            TextMethod::Ax,
            FocusMode::Auto,
            true,
            true,
            || {
                set_called = true;
                Ok(())
            },
            || unreachable!("AXConfirm should not run on web-engine"),
            || unreachable!("method=ax must not invoke HID Return"),
        )
        .unwrap_err();
        assert_eq!(ax_only_web_err.code, ErrorCode::BackendError);
        assert!(!set_called);

        let ax_only_confirm_fail = try_ax_set_text_with(
            "@e2",
            5,
            true,
            TextMethod::Ax,
            FocusMode::Auto,
            false,
            true,
            || Ok(()),
            || Err(-25206),
            || unreachable!("method=ax must not fall back to HID Return"),
        )
        .unwrap_err();
        assert_eq!(ax_only_confirm_fail.code, ErrorCode::BackendError);

        // 5. Native app where AXConfirm fails falls back to Return in Auto mode, instead of silently succeeding.
        let mut confirm_called = false;
        let mut return_called = false;
        let native_fallback = try_ax_set_text_with(
            "@e2",
            5,
            true,
            TextMethod::Auto,
            FocusMode::Auto,
            false,
            true,
            || Ok(()),
            || {
                confirm_called = true;
                Err(-25206) // kAXErrorActionUnsupported
            },
            || {
                return_called = true;
                Ok(())
            },
        )
        .unwrap()
        .expect("should fall back to Return");
        assert!(confirm_called);
        assert!(return_called);
        assert!(!native_fallback.used_background);

        // 6. Native app where advertised AXConfirm fails in FocusMode::Background returns RequiresFocus.
        let mut return_called = false;
        let bg_native_err = try_ax_set_text_with(
            "@e2",
            5,
            true,
            TextMethod::Auto,
            FocusMode::Background,
            false,
            true,
            || Ok(()),
            || Err(-25206),
            || {
                return_called = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(bg_native_err.code, ErrorCode::RequiresFocus);
        assert!(!return_called);

        // 7. Native app where AXConfirm succeeds stays in background without sending Return.
        let mut return_called = false;
        let native_ok = try_ax_set_text_with(
            "@e2",
            5,
            true,
            TextMethod::Auto,
            FocusMode::Background,
            false,
            true,
            || Ok(()),
            || Ok(()),
            || {
                return_called = true;
                Ok(())
            },
        )
        .unwrap()
        .expect("should succeed in background");
        assert!(native_ok.used_background);
        assert!(!return_called);
        assert!(native_ok.detail.contains("AXConfirm"));

        // 8. submit=false on web-engine still works completely in background via AXSetValue.
        let no_submit = try_ax_set_text_with(
            "@e5",
            10,
            false,
            TextMethod::Auto,
            FocusMode::Background,
            true,
            false,
            || Ok(()),
            || unreachable!("AXConfirm should not run when submit=false"),
            || unreachable!("Return should not run when submit=false"),
        )
        .unwrap()
        .expect("should succeed in background");
        assert!(no_submit.used_background);

        // 9. Return error propagates cleanly.
        let return_err = try_ax_set_text_with(
            "@e5",
            10,
            true,
            TextMethod::Auto,
            FocusMode::Auto,
            true,
            false,
            || Ok(()),
            || Ok(()),
            || Err(RpcError::new(ErrorCode::StoppedByUser, "stopped")),
        )
        .unwrap_err();
        assert_eq!(return_err.code, ErrorCode::StoppedByUser);
    }

    #[test]
    fn insert_text_at_cursor_short_circuits_empty_text() {
        let res = insert_text_at_cursor(
            "",
            TextInsertMethod::Paste {
                restore_clipboard: true,
                settle_ms: 180,
            },
        )
        .expect("empty text should succeed without touching clipboard or HID");
        assert_eq!(res, "empty");

        let res_type =
            insert_text_at_cursor("", TextInsertMethod::Type).expect("empty type should succeed");
        assert_eq!(res_type, "empty");
    }

    #[test]
    fn deliver_dictation_handles_editable_unfocused_unknown_and_failed_paths() {
        let paste_restore = TextInsertMethod::Paste {
            restore_clipboard: true,
            settle_ms: 180,
        };
        let paste_keep = TextInsertMethod::Paste {
            restore_clipboard: false,
            settle_ms: 180,
        };

        // 1. Editable target inserts normally and respects restore_clipboard.
        let mut insert_called = false;
        let mut clip_called = false;
        let editable_target = FocusedTextTarget {
            app_name: Some("Notes".into()),
            bundle_id: Some("com.apple.Notes".into()),
            window_title: Some("Draft".into()),
            input_state: FocusedInputState::Editable,
            focused_role: Some("AXTextArea".into()),
        };
        let ok = deliver_dictation_with(
            "hello",
            paste_restore,
            editable_target.clone(),
            |text, _| {
                insert_called = true;
                Ok(format!("pasted {} chars", text.chars().count()))
            },
            |_| {
                clip_called = true;
                Ok(())
            },
        );
        assert!(insert_called);
        assert!(!clip_called);
        assert_eq!(ok.kind, DictationInsertOutcomeKind::Inserted);
        assert!(!ok.on_clipboard);
        assert_eq!(ok.target.app_name.as_deref(), Some("Notes"));

        // 1b. Paste with restore_clipboard=false reports on_clipboard=true.
        let ok_keep = deliver_dictation_with(
            "hello",
            paste_keep,
            editable_target.clone(),
            |_, _| Ok("pasted 5 chars".into()),
            |_| Ok(()),
        );
        assert_eq!(ok_keep.kind, DictationInsertOutcomeKind::Inserted);
        assert!(ok_keep.on_clipboard);

        // 2. NotEditable skips insertion and keeps text on clipboard without restoring.
        let mut insert_called = false;
        let mut copied_text = None;
        let unfocused = FocusedTextTarget {
            app_name: Some("Finder".into()),
            bundle_id: Some("com.apple.finder".into()),
            window_title: None,
            input_state: FocusedInputState::NotEditable,
            focused_role: Some("AXDesktop".into()),
        };
        let fallback = deliver_dictation_with(
            "don't lose this",
            paste_restore,
            unfocused,
            |_, _| {
                insert_called = true;
                Ok("should not run".into())
            },
            |text| {
                copied_text = Some(text.to_string());
                Ok(())
            },
        );
        assert!(!insert_called, "must not paste/type when NotEditable");
        assert_eq!(copied_text.as_deref(), Some("don't lose this"));
        assert_eq!(fallback.kind, DictationInsertOutcomeKind::KeptOnClipboard);
        assert!(fallback.on_clipboard);
        assert!(fallback.error.is_none());

        // 3. Unknown target (e.g. Ghostty / unhydrated Electron) still attempts insertion.
        let mut insert_called = false;
        let unknown = FocusedTextTarget {
            app_name: Some("Ghostty".into()),
            bundle_id: Some("com.mitchellh.ghostty".into()),
            window_title: Some("zsh".into()),
            input_state: FocusedInputState::Unknown,
            focused_role: Some("AXWindow".into()),
        };
        let unknown_res = deliver_dictation_with(
            "cargo test",
            paste_restore,
            unknown,
            |_, _| {
                insert_called = true;
                Ok("pasted 10 chars".into())
            },
            |_| Ok(()),
        );
        assert!(insert_called);
        assert_eq!(unknown_res.kind, DictationInsertOutcomeKind::Inserted);

        // 4. Failed direct insertion falls back to best-effort clipboard copy so text isn't lost.
        let mut fallback_clip = None;
        let failed = deliver_dictation_with(
            "important thought",
            paste_restore,
            editable_target,
            |_, _| Err(RpcError::new(ErrorCode::PermissionDenied, "no AX")),
            |text| {
                fallback_clip = Some(text.to_string());
                Ok(())
            },
        );
        assert_eq!(fallback_clip.as_deref(), Some("important thought"));
        assert_eq!(failed.kind, DictationInsertOutcomeKind::Failed);
        assert!(failed.on_clipboard);
        assert!(failed.error.as_deref().unwrap().contains("no AX"));
    }

    #[test]
    fn begin_action_batch_scopes_auto_focus_state_and_clears_on_drop() {
        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));

        assert!(
            begin_action_batch(
                &handle,
                FocusMode::Background,
                Arc::clone(&stop),
                Arc::clone(&paused),
            )
            .is_none()
        );
        assert!(
            begin_action_batch(
                &handle,
                FocusMode::Foreground,
                Arc::clone(&stop),
                Arc::clone(&paused),
            )
            .is_none()
        );
        assert!(handle.lock().unwrap().is_none());

        {
            let _guard = begin_action_batch(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&paused),
            )
            .expect("Auto focus mode should create a batch focus guard");
            assert!(handle.lock().unwrap().is_some());
            assert!(!handle.lock().unwrap().as_ref().unwrap().saved);
        }

        assert!(
            handle.lock().unwrap().is_none(),
            "dropping BatchFocusGuard must clear active batch state"
        );

        // Verify per-batch token prevents an older unwinding guard from clobbering a newer batch,
        // and discard_restore clears saved state without clearing the active batch slot.
        let guard_old = begin_action_batch(
            &handle,
            FocusMode::Auto,
            Arc::clone(&stop),
            Arc::clone(&paused),
        )
        .unwrap();
        let mut guard_new = begin_action_batch(
            &handle,
            FocusMode::Auto,
            Arc::clone(&stop),
            Arc::clone(&paused),
        )
        .unwrap();
        {
            let mut st = handle.lock().unwrap();
            let bs = st.as_mut().unwrap();
            bs.saved = true;
            bs.prev_pid = Some(999999);
        }
        drop(guard_old);
        assert!(
            handle
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|bs| bs.saved && bs.prev_pid == Some(999999)),
            "stale BatchFocusGuard::drop must not clobber a newer batch"
        );
        guard_new.discard_restore();
        assert!(
            handle
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|bs| !bs.saved && bs.prev_pid.is_none()),
            "discard_restore must clear saved focus state"
        );
        drop(guard_new);
        assert!(handle.lock().unwrap().is_none());
    }

    #[test]
    fn smart_click_skips_text_semantic_press_and_delegates_single_clickable_child() {
        assert!(should_skip_direct_semantic_press(ClickMode::Auto, "text"));
        assert!(should_skip_direct_semantic_press(
            ClickMode::Auto,
            "heading"
        ));
        assert!(!should_skip_direct_semantic_press(
            ClickMode::Auto,
            "button"
        ));
        assert!(!should_skip_direct_semantic_press(
            ClickMode::Semantic,
            "text"
        ));

        #[derive(Clone, Debug, PartialEq, Eq)]
        struct FakeEl {
            id: &'static str,
            role: &'static str,
            labeled: bool,
            enabled: bool,
            children: Vec<FakeEl>,
        }

        // Single direct unlabeled enabled button inside wrapper group -> delegated.
        let single = FakeEl {
            id: "wrapper",
            role: "AXGroup",
            labeled: true,
            enabled: true,
            children: vec![
                FakeEl {
                    id: "icon",
                    role: "AXImage",
                    labeled: false,
                    enabled: true,
                    children: vec![],
                },
                FakeEl {
                    id: "btn",
                    role: "AXButton",
                    labeled: false,
                    enabled: true,
                    children: vec![],
                },
            ],
        };
        assert_eq!(
            find_single_clickable_child_with(
                &single,
                |n| n.role.into(),
                |n| n.labeled,
                |n| n.enabled,
                |n| n.children.clone()
            )
            .map(|n| n.id),
            Some("btn")
        );

        // Single unlabeled button nested inside one anonymous decorative AXGroup -> delegated.
        let nested = FakeEl {
            id: "wrapper",
            role: "AXGroup",
            labeled: true,
            enabled: true,
            children: vec![FakeEl {
                id: "span",
                role: "AXGroup",
                labeled: false,
                enabled: true,
                children: vec![FakeEl {
                    id: "btn-nested",
                    role: "AXButton",
                    labeled: false,
                    enabled: true,
                    children: vec![],
                }],
            }],
        };
        assert_eq!(
            find_single_clickable_child_with(
                &nested,
                |n| n.role.into(),
                |n| n.labeled,
                |n| n.enabled,
                |n| n.children.clone()
            )
            .map(|n| n.id),
            Some("btn-nested")
        );

        // List item containing a single DISTINCTLY LABELED child (e.g. button "Delete") -> MUST NOT delegate!
        let row_with_delete = FakeEl {
            id: "listitem",
            role: "AXRow",
            labeled: true,
            enabled: true,
            children: vec![FakeEl {
                id: "delete-btn",
                role: "AXButton",
                labeled: true,
                enabled: true,
                children: vec![],
            }],
        };
        assert_eq!(
            find_single_clickable_child_with(
                &row_with_delete,
                |n| n.role.into(),
                |n| n.labeled,
                |n| n.enabled,
                |n| n.children.clone()
            ),
            None
        );

        // Disabled unlabeled button -> MUST NOT delegate!
        let disabled_btn = FakeEl {
            id: "wrapper",
            role: "AXGroup",
            labeled: true,
            enabled: true,
            children: vec![FakeEl {
                id: "btn-disabled",
                role: "AXButton",
                labeled: false,
                enabled: false,
                children: vec![],
            }],
        };
        assert_eq!(
            find_single_clickable_child_with(
                &disabled_btn,
                |n| n.role.into(),
                |n| n.labeled,
                |n| n.enabled,
                |n| n.children.clone()
            ),
            None
        );

        // Multiple clickable controls inside container -> ambiguous, returns None.
        let multi = FakeEl {
            id: "row",
            role: "AXRow",
            labeled: true,
            enabled: true,
            children: vec![
                FakeEl {
                    id: "b1",
                    role: "AXButton",
                    labeled: false,
                    enabled: true,
                    children: vec![],
                },
                FakeEl {
                    id: "b2",
                    role: "AXLink",
                    labeled: false,
                    enabled: true,
                    children: vec![],
                },
            ],
        };
        assert_eq!(
            find_single_clickable_child_with(
                &multi,
                |n| n.role.into(),
                |n| n.labeled,
                |n| n.enabled,
                |n| n.children.clone()
            ),
            None
        );
    }

    fn mock_app(name: &str, bundle_id: &str, pid: u32) -> AppInfo {
        AppInfo {
            name: name.into(),
            bundle_id: Some(bundle_id.into()),
            pid: Some(pid),
            path: None,
            running: true,
        }
    }

    #[test]
    fn raise_ref_window_prefers_ax_window_falls_back_to_window_id_and_respects_interrupts() {
        // 1. Direct AXWindow raise succeeds -> skips window_id fallback and settles once.
        let mut by_id_called = false;
        let mut settled = false;
        let raised = raise_ref_window_with(
            Some(101),
            || Ok(()),
            || Some(true),
            |_| {
                by_id_called = true;
                true
            },
            || {
                settled = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(raised);
        assert!(!by_id_called);
        assert!(settled);

        // 2. Missing AXWindow (None) or failed AXRaise+AXMain (Some(false)) falls back to window_id.
        for ax_res in [None, Some(false)] {
            let mut fallback_wid = None;
            let mut settled = false;
            let raised = raise_ref_window_with(
                Some(202),
                || Ok(()),
                || ax_res,
                |wid| {
                    fallback_wid = Some(wid);
                    true
                },
                || {
                    settled = true;
                    Ok(())
                },
            )
            .unwrap();
            assert!(raised);
            assert_eq!(fallback_wid, Some(202));
            assert!(settled);
        }

        // 3. When neither AXWindow nor window_id can raise, returns Ok(false) without settling.
        let mut settled = false;
        let not_raised = raise_ref_window_with(
            Some(303),
            || Ok(()),
            || None,
            |_| false,
            || {
                settled = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(!not_raised);
        assert!(!settled);

        // 4. Pre-raise interrupt aborts before touching AXWindow or window_id.
        let err = raise_ref_window_with(
            Some(404),
            || Err(RpcError::new(ErrorCode::StoppedByUser, "stopped")),
            || unreachable!("interrupt must short-circuit before AXWindow"),
            |_| unreachable!("interrupt must short-circuit before window_id lookup"),
            || unreachable!("interrupt must short-circuit before settle"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 5. Post-raise settle interrupt propagates PausedByUser.
        let err = raise_ref_window_with(
            Some(505),
            || Ok(()),
            || Some(true),
            |_| unreachable!("AXWindow succeeded"),
            || Err(RpcError::new(ErrorCode::PausedByUser, "paused")),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::PausedByUser);
    }

    #[test]
    fn click_ref_raises_target_window_only_on_pointer_fallback() {
        let rect = Rect {
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 40.0,
        };

        // 1. Background wrapper AXPress succeeds -> never activates app, raises window, or clicks.
        let info = click_ref_with(
            "@e1",
            "Chrome",
            Some(40),
            ClickMode::Auto,
            FocusMode::Auto,
            ClickRefHooks {
                try_wrapper_press: || true,
                try_semantic_press: || unreachable!("wrapper press already succeeded"),
                bounds: || unreachable!("background press must not query bounds"),
                enter_focus: |_| unreachable!("background press must not enter focus"),
                raise_window: || unreachable!("background press must not raise window"),
                click_point: |_| unreachable!("background press must not click pointer"),
            },
        )
        .unwrap();
        assert!(info.used_background);

        // 2. Background direct AXPress succeeds -> never activates app, raises window, or clicks.
        let info = click_ref_with(
            "@e2",
            "Chrome",
            Some(40),
            ClickMode::Auto,
            FocusMode::Auto,
            ClickRefHooks {
                try_wrapper_press: || false,
                try_semantic_press: || Some(true),
                bounds: || unreachable!("background press must not query bounds"),
                enter_focus: |_| unreachable!("background press must not enter focus"),
                raise_window: || unreachable!("background press must not raise window"),
                click_point: |_| unreachable!("background press must not click pointer"),
            },
        )
        .unwrap();
        assert!(info.used_background);

        // 3. Pointer fallback activates app -> raises target window -> clicks bounds center.
        let events = std::cell::RefCell::new(Vec::<String>::new());
        let info = click_ref_with(
            "@e3",
            "Chrome",
            Some(40),
            ClickMode::Pointer,
            FocusMode::Auto,
            ClickRefHooks {
                try_wrapper_press: || false,
                try_semantic_press: || None,
                bounds: || Some(rect),
                enter_focus: |pid| {
                    events.borrow_mut().push(format!("enter:{pid:?}"));
                },
                raise_window: || {
                    events.borrow_mut().push("raise".into());
                    Ok(true)
                },
                click_point: |pt: Point| {
                    events
                        .borrow_mut()
                        .push(format!("click:{:.0},{:.0}", pt.x, pt.y));
                    Ok(StepExecInfo {
                        detail: "clicked".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert!(!info.used_background);
        assert_eq!(
            *events.borrow(),
            vec!["enter:Some(40)", "raise", "click:140,220"]
        );

        // 4. StoppedByUser during raise_window aborts before pointer click.
        let err = click_ref_with(
            "@e3",
            "Chrome",
            Some(40),
            ClickMode::Pointer,
            FocusMode::Auto,
            ClickRefHooks {
                try_wrapper_press: || false,
                try_semantic_press: || None,
                bounds: || Some(rect),
                enter_focus: |_| {},
                raise_window: || Err(RpcError::new(ErrorCode::StoppedByUser, "stopped")),
                click_point: |_| unreachable!("click_point must not run after raise error"),
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 5. FocusMode::Background fails closed without entering focus or raising.
        let err = click_ref_with(
            "@e3",
            "Chrome",
            Some(40),
            ClickMode::Pointer,
            FocusMode::Background,
            ClickRefHooks {
                try_wrapper_press: || false,
                try_semantic_press: || None,
                bounds: || unreachable!("background mode fails before reading bounds"),
                enter_focus: |_| unreachable!("background mode must not enter focus"),
                raise_window: || unreachable!("background mode must not raise window"),
                click_point: |_| unreachable!("background mode must not click"),
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::RequiresFocus);
    }

    #[test]
    fn scroll_ref_detects_same_pid_sibling_occlusion_and_raises_only_when_needed() {
        let chrome = mock_app("Google Chrome", "com.google.Chrome", 40);
        let finder = mock_app("Finder", "com.apple.finder", 50);
        let rect = Rect {
            x: 200.0,
            y: 300.0,
            width: 400.0,
            height: 200.0,
        };

        // Direct occlusion helper truth table.
        let same_window = windows::HitTestWindow {
            app: chrome.clone(),
            window_id: Some(101),
        };
        let sibling_window = windows::HitTestWindow {
            app: chrome.clone(),
            window_id: Some(202),
        };
        let same_pid_unknown_wid = windows::HitTestWindow {
            app: chrome.clone(),
            window_id: None,
        };
        let other_app = windows::HitTestWindow {
            app: finder,
            window_id: Some(303),
        };
        assert!(!is_scroll_target_occluded(
            Some(&same_window),
            Some(40),
            Some(101)
        ));
        assert!(is_scroll_target_occluded(
            Some(&sibling_window),
            Some(40),
            Some(101)
        ));
        assert!(is_scroll_target_occluded(
            Some(&other_app),
            Some(40),
            Some(101)
        ));
        assert!(!is_scroll_target_occluded(
            Some(&same_pid_unknown_wid),
            Some(40),
            Some(101)
        ));
        assert!(!is_scroll_target_occluded(
            Some(&sibling_window),
            Some(40),
            None
        ));
        assert!(!is_scroll_target_occluded(None, Some(40), Some(101)));

        // 1. Background AXScrollBar succeeds -> never hit-tests, activates, raises, or scrolls pointer.
        let bg = scroll_ref_with(
            "@e4",
            &chrome,
            Some(101),
            ScrollDirection::Down,
            FocusMode::Auto,
            ScrollRefHooks {
                try_ax_scroll: || true,
                bounds: || unreachable!("background AX scroll must not query bounds"),
                window_at_point: |_| unreachable!("background AX scroll must not hit-test"),
                enter_focus: |_| unreachable!("background AX scroll must not enter focus"),
                raise_window: || unreachable!("background AX scroll must not raise window"),
                scroll_point: |_| unreachable!("background AX scroll must not post wheel event"),
            },
        )
        .unwrap();
        assert!(bg.used_background);

        // 2. Auto mode + unoccluded same window -> enters focus with target_pid=None and skips raise.
        let events = std::cell::RefCell::new(Vec::<String>::new());
        let unoccluded = scroll_ref_with(
            "@e4",
            &chrome,
            Some(101),
            ScrollDirection::Down,
            FocusMode::Auto,
            ScrollRefHooks {
                try_ax_scroll: || false,
                bounds: || Some(rect),
                window_at_point: |_| Some(same_window.clone()),
                enter_focus: |pid| {
                    events.borrow_mut().push(format!("enter:{pid:?}"));
                },
                raise_window: || unreachable!("unoccluded Auto scroll must not raise window"),
                scroll_point: |pt: Point| {
                    events
                        .borrow_mut()
                        .push(format!("scroll:{:.0},{:.0}", pt.x, pt.y));
                    Ok(StepExecInfo {
                        detail: "scrolled".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert!(!unoccluded.used_background);
        assert_eq!(*events.borrow(), vec!["enter:None", "scroll:400,400"]);

        // 3. Auto mode + same-PID sibling window on top -> treated as occluded: activates PID + raises window before scrolling.
        let events = std::cell::RefCell::new(Vec::<String>::new());
        scroll_ref_with(
            "@e4",
            &chrome,
            Some(101),
            ScrollDirection::Down,
            FocusMode::Auto,
            ScrollRefHooks {
                try_ax_scroll: || false,
                bounds: || Some(rect),
                window_at_point: |_| Some(sibling_window.clone()),
                enter_focus: |pid| {
                    events.borrow_mut().push(format!("enter:{pid:?}"));
                },
                raise_window: || {
                    events.borrow_mut().push("raise".into());
                    Ok(true)
                },
                scroll_point: |pt: Point| {
                    events
                        .borrow_mut()
                        .push(format!("scroll:{:.0},{:.0}", pt.x, pt.y));
                    Ok(StepExecInfo {
                        detail: "scrolled".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert_eq!(
            *events.borrow(),
            vec!["enter:Some(40)", "raise", "scroll:400,400"]
        );

        // 4. Foreground mode + unoccluded window -> activates PID and raises target window before scrolling.
        let events = std::cell::RefCell::new(Vec::<String>::new());
        scroll_ref_with(
            "@e4",
            &chrome,
            Some(101),
            ScrollDirection::Up,
            FocusMode::Foreground,
            ScrollRefHooks {
                try_ax_scroll: || false,
                bounds: || Some(rect),
                window_at_point: |_| Some(same_window),
                enter_focus: |pid| {
                    events.borrow_mut().push(format!("enter:{pid:?}"));
                },
                raise_window: || {
                    events.borrow_mut().push("raise".into());
                    Ok(true)
                },
                scroll_point: |pt: Point| {
                    events
                        .borrow_mut()
                        .push(format!("scroll:{:.0},{:.0}", pt.x, pt.y));
                    Ok(StepExecInfo {
                        detail: "scrolled".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert_eq!(
            *events.borrow(),
            vec!["enter:Some(40)", "raise", "scroll:400,400"]
        );

        // 5. StoppedByUser during raise aborts before wheel scroll.
        let err = scroll_ref_with(
            "@e4",
            &chrome,
            Some(101),
            ScrollDirection::Down,
            FocusMode::Auto,
            ScrollRefHooks {
                try_ax_scroll: || false,
                bounds: || Some(rect),
                window_at_point: |_| Some(sibling_window),
                enter_focus: |_| {},
                raise_window: || Err(RpcError::new(ErrorCode::StoppedByUser, "stopped")),
                scroll_point: |_| unreachable!("scroll must not run after raise error"),
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
    }

    #[test]
    fn set_text_pointer_fallback_raises_target_window_and_propagates_click_errors() {
        let rect = Rect {
            x: 50.0,
            y: 60.0,
            width: 300.0,
            height: 30.0,
        };

        // 1. Happy path with unfocused ref: enter_focus -> raise_window -> AXFocused -> click -> Cmd+A -> type -> Return.
        let events = std::cell::RefCell::new(Vec::<String>::new());
        let info = run_pointer_set_text_with(
            5,
            true,
            true,
            PointerSetTextHooks {
                focus_target: || {
                    focus_ref_for_key_input_with(
                        Some(40),
                        true,
                        FocusRefForKeyHooks {
                            enter_focus: |pid| {
                                events.borrow_mut().push(format!("enter:{pid:?}"));
                            },
                            raise_window: || {
                                events.borrow_mut().push("raise".into());
                                Ok(true)
                            },
                            set_ax_focused: || {
                                events.borrow_mut().push("set_focused".into());
                            },
                            is_ax_focused: || false,
                            bounds: || Some(rect),
                            click_point: |pt: Point| {
                                events
                                    .borrow_mut()
                                    .push(format!("click:{:.0},{:.0}", pt.x, pt.y));
                                Ok(StepExecInfo {
                                    detail: "clicked".into(),
                                    used_background: false,
                                })
                            },
                            sleep_after_click: || {
                                events.borrow_mut().push("sleep_click".into());
                                Ok(())
                            },
                        },
                    )
                },
                select_all: || {
                    events.borrow_mut().push("cmd_a".into());
                    Ok(())
                },
                enter_text: || {
                    events.borrow_mut().push("enter_text".into());
                    Ok("type")
                },
                submit_return: || {
                    events.borrow_mut().push("return".into());
                    Ok(())
                },
            },
        )
        .unwrap();
        assert!(!info.used_background);
        assert_eq!(info.detail, "entered 5 chars via type");
        assert_eq!(
            *events.borrow(),
            vec![
                "set_focused",
                "enter:Some(40)",
                "raise",
                "set_focused",
                "click:200,75",
                "sleep_click",
                "cmd_a",
                "enter_text",
                "return",
            ]
        );

        // 2. Propagates StoppedByUser / PausedByUser / BackendError from click_point_raw without
        // continuing to Cmd+A, text entry, or Return.
        for code in [
            ErrorCode::StoppedByUser,
            ErrorCode::PausedByUser,
            ErrorCode::BackendError,
        ] {
            let err = run_pointer_set_text_with(
                5,
                true,
                true,
                PointerSetTextHooks {
                    focus_target: || {
                        focus_ref_for_key_input_with(
                            Some(40),
                            true,
                            FocusRefForKeyHooks {
                                enter_focus: |_| {},
                                raise_window: || Ok(true),
                                set_ax_focused: || {},
                                is_ax_focused: || false,
                                bounds: || Some(rect),
                                click_point: |_| Err(RpcError::new(code, "click failed")),
                                sleep_after_click: || {
                                    unreachable!("sleep_after_click must not run after click error")
                                },
                            },
                        )
                    },
                    select_all: || unreachable!("Cmd+A must not run after click error"),
                    enter_text: || unreachable!("text entry must not run after click error"),
                    submit_return: || unreachable!("Return must not run after click error"),
                },
            )
            .unwrap_err();
            assert_eq!(err.code, code);
        }

        // 3. When AXFocused becomes true after raising the window, pointer click is skipped while
        // the window was still raised before Cmd+A / typing.
        let events = std::cell::RefCell::new(Vec::<String>::new());
        run_pointer_set_text_with(
            3,
            true,
            false,
            PointerSetTextHooks {
                focus_target: || {
                    focus_ref_for_key_input_with(
                        Some(40),
                        true,
                        FocusRefForKeyHooks {
                            enter_focus: |pid| {
                                events.borrow_mut().push(format!("enter:{pid:?}"));
                            },
                            raise_window: || {
                                events.borrow_mut().push("raise".into());
                                Ok(true)
                            },
                            set_ax_focused: || {},
                            is_ax_focused: || true,
                            bounds: || unreachable!("focused control should not query bounds"),
                            click_point: |_| unreachable!("focused control should not click"),
                            sleep_after_click: || unreachable!("no click sleep"),
                        },
                    )
                },
                select_all: || {
                    events.borrow_mut().push("cmd_a".into());
                    Ok(())
                },
                enter_text: || {
                    events.borrow_mut().push("enter_text".into());
                    Ok("type")
                },
                submit_return: || unreachable!("submit=false"),
            },
        )
        .unwrap();
        assert_eq!(
            *events.borrow(),
            vec!["enter:Some(40)", "raise", "cmd_a", "enter_text"]
        );

        // 4. When no ref_id is provided (has_ref = false), enter_focus(None) runs without raising.
        let mut entered = None;
        run_pointer_set_text_with(
            2,
            false,
            false,
            PointerSetTextHooks {
                focus_target: || {
                    focus_ref_for_key_input_with(
                        None,
                        false,
                        FocusRefForKeyHooks {
                            enter_focus: |pid| {
                                entered = Some(pid);
                            },
                            raise_window: || unreachable!("no ref means no window raise"),
                            set_ax_focused: || unreachable!("no ref means no AXFocused"),
                            is_ax_focused: || unreachable!("no ref"),
                            bounds: || unreachable!("no ref"),
                            click_point: |_| unreachable!("no ref"),
                            sleep_after_click: || unreachable!("no ref"),
                        },
                    )
                },
                select_all: || unreachable!("replace=false"),
                enter_text: || Ok("type"),
                submit_return: || unreachable!("submit=false"),
            },
        )
        .unwrap();
        assert_eq!(entered, Some(None));

        // 5. Tier 1 submit=true Return fallback raises the owning window before sending Return,
        // while background AXSetValue + AXConfirm never enters focus or raises.
        let events = std::cell::RefCell::new(Vec::<String>::new());
        let return_res = try_ax_set_text_with(
            "@e5",
            4,
            true,
            TextMethod::Auto,
            FocusMode::Auto,
            true,
            false,
            || Ok(()),
            || unreachable!("web-engine skips AXConfirm"),
            || {
                focus_ref_for_key_input_with(
                    Some(40),
                    true,
                    FocusRefForKeyHooks {
                        enter_focus: |pid| {
                            events.borrow_mut().push(format!("enter:{pid:?}"));
                        },
                        raise_window: || {
                            events.borrow_mut().push("raise".into());
                            Ok(true)
                        },
                        set_ax_focused: || {},
                        is_ax_focused: || true,
                        bounds: || unreachable!("already focused"),
                        click_point: |_| unreachable!("already focused"),
                        sleep_after_click: || unreachable!("already focused"),
                    },
                )?;
                events.borrow_mut().push("return".into());
                Ok(())
            },
        )
        .unwrap()
        .expect("should submit via Return");
        assert!(!return_res.used_background);
        assert_eq!(*events.borrow(), vec!["enter:Some(40)", "raise", "return"]);
    }
}
