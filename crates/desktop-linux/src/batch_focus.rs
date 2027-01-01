use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;
use std::time::Duration;

use desktop_core::{ActionBatchGuard, current_session_output};
use desktop_proto::{FocusMode, Point};

use crate::hyprland;
use crate::session::SessionKind;
use crate::x11::X11Session;
use crate::{run_cached_action, run_cached_read};

/// Brief settle window after cursor restoration before checking/restoring window focus,
/// matching macOS so async XTest/compositor events finish delivering before focus returns.
const DEFAULT_RESTORE_SETTLE: Duration = Duration::from_millis(20);

static NEXT_BATCH_FOCUS_ID: AtomicU64 = AtomicU64::new(1);

/// Display backend selected for batch-scoped `FocusMode::Auto` focus/cursor borrow-and-restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchFocusPlatform {
    X11,
    Hyprland,
}

/// Decide whether `begin_action_batch` should install a `BatchFocusGuard` for this session and
/// `focus_mode`.
///
/// Only interactive X11 and Hyprland Wayland sessions under `FocusMode::Auto` borrow and restore
/// owner focus/cursor; `FocusMode::Foreground`, `FocusMode::Background`, `SessionKind::HeadlessXvfb`,
/// and non-Hyprland Wayland sessions return `None`.
#[must_use]
pub fn select_batch_focus_platform(
    session: &SessionKind,
    focus_mode: FocusMode,
    is_hyprland: bool,
) -> Option<BatchFocusPlatform> {
    if focus_mode != FocusMode::Auto {
        return None;
    }
    match session {
        SessionKind::X11 { .. } => Some(BatchFocusPlatform::X11),
        SessionKind::Wayland { .. } if is_hyprland => Some(BatchFocusPlatform::Hyprland),
        SessionKind::Wayland { .. } | SessionKind::HeadlessXvfb { .. } => None,
    }
}

/// Prior focused window captured before the first HID or focus-borrowing step in a batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SavedFocusWindow {
    X11(u32),
    Hyprland(String),
}

impl SavedFocusWindow {
    #[must_use]
    pub fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::X11(a), Self::X11(b)) => a == b,
            (Self::Hyprland(a), Self::Hyprland(b)) => a.eq_ignore_ascii_case(b),
            _ => false,
        }
    }
}

/// Lazily captured owner cursor coordinates and active window for a `FocusMode::Auto` batch.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CapturedFocusState {
    pub cursor: Option<Point>,
    pub window: Option<SavedFocusWindow>,
}

impl CapturedFocusState {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cursor.is_none() && self.window.is_none()
    }
}

/// Platform operations backing batch-scoped focus/cursor borrow-and-restore.
pub trait BatchFocusOps: Send + Sync {
    /// Capture current pointer coordinates and active window before the first focus-borrowing step.
    fn capture(&self) -> CapturedFocusState;

    /// Restore previously captured pointer coordinates (best-effort).
    fn restore_cursor(&self, point: Point);

    /// Query the currently focused window so restoration is skipped when focus did not change.
    fn active_window(&self) -> Option<SavedFocusWindow>;

    /// Return `true` if `window` still exists and can be refocused.
    fn window_exists(&self, window: &SavedFocusWindow) -> bool;

    /// Restore focus to `window` (best-effort).
    fn focus_window(&self, window: &SavedFocusWindow);

    /// Optional settle pause between cursor restore and window focus restoration.
    fn settle_delay(&self) -> Duration {
        DEFAULT_RESTORE_SETTLE
    }

    /// Run the entire restore sequence under any platform serialization lock (e.g. Hyprland's
    /// `seat_lock`) so cursor/focus restoration never races against a sibling isolated session's
    /// in-flight HID step.
    ///
    /// Note: [`Self::capture`] must NOT acquire `seat_lock` because HID callers already hold
    /// `seat_lock` when calling [`capture_if_needed`].
    fn run_with_restore_lock(&self, f: &mut dyn FnMut()) {
        f();
    }
}

/// Live X11 implementation of [`BatchFocusOps`] reusing `LinuxBackend`'s cached `X11Session`.
pub(crate) struct X11BatchFocusOps {
    display: String,
    x11_session: Arc<Mutex<Option<X11Session>>>,
}

impl X11BatchFocusOps {
    pub(crate) fn new(display: String, x11_session: Arc<Mutex<Option<X11Session>>>) -> Self {
        Self {
            display,
            x11_session,
        }
    }
}

impl BatchFocusOps for X11BatchFocusOps {
    fn capture(&self) -> CapturedFocusState {
        run_cached_read(
            &self.x11_session,
            || X11Session::connect(&self.display, None),
            X11Session::is_alive,
            |conn| {
                let cursor = Some(conn.query_pointer()?);
                let window = conn.active_window_id().map(SavedFocusWindow::X11);
                Ok(CapturedFocusState { cursor, window })
            },
        )
        .unwrap_or_default()
    }

    fn restore_cursor(&self, point: Point) {
        if !point.x.is_finite() || !point.y.is_finite() {
            return;
        }
        let _ = run_cached_action(
            &self.x11_session,
            || X11Session::connect(&self.display, None),
            X11Session::is_alive,
            |conn| conn.warp_pointer(point),
        );
    }

    fn active_window(&self) -> Option<SavedFocusWindow> {
        run_cached_read(
            &self.x11_session,
            || X11Session::connect(&self.display, None),
            X11Session::is_alive,
            |conn| Ok(conn.active_window_id().map(SavedFocusWindow::X11)),
        )
        .ok()
        .flatten()
    }

    fn window_exists(&self, window: &SavedFocusWindow) -> bool {
        let SavedFocusWindow::X11(wid) = *window else {
            return false;
        };
        run_cached_read(
            &self.x11_session,
            || X11Session::connect(&self.display, None),
            X11Session::is_alive,
            |conn| Ok(conn.window_exists(wid)),
        )
        .unwrap_or(false)
    }

    fn focus_window(&self, window: &SavedFocusWindow) {
        let SavedFocusWindow::X11(wid) = *window else {
            return;
        };
        let _ = run_cached_action(
            &self.x11_session,
            || X11Session::connect(&self.display, None),
            X11Session::is_alive,
            |conn| conn.focus_window_raw(wid),
        );
    }
}

/// Live Hyprland Wayland implementation of [`BatchFocusOps`].
///
/// Serializes cursor/focus restore against `LinuxBackend::seat_lock` so concurrent isolated
/// sessions never have an in-flight HID step interleaved with a sibling batch's restore, while
/// leaving [`Self::capture`] lock-free because HID callers already hold `seat_lock` when capturing.
pub(crate) struct HyprlandBatchFocusOps {
    seat_lock: Arc<Mutex<()>>,
}

impl HyprlandBatchFocusOps {
    pub(crate) fn new(seat_lock: Arc<Mutex<()>>) -> Self {
        Self { seat_lock }
    }
}

impl BatchFocusOps for HyprlandBatchFocusOps {
    fn capture(&self) -> CapturedFocusState {
        let cursor = hyprland::cursor_position().ok();
        let window = hyprland::active_window_address().map(SavedFocusWindow::Hyprland);
        CapturedFocusState { cursor, window }
    }

    fn restore_cursor(&self, point: Point) {
        if !point.x.is_finite() || !point.y.is_finite() {
            return;
        }
        let _ = hyprland::move_cursor(point);
    }

    fn active_window(&self) -> Option<SavedFocusWindow> {
        hyprland::active_window_address().map(SavedFocusWindow::Hyprland)
    }

    fn window_exists(&self, window: &SavedFocusWindow) -> bool {
        let SavedFocusWindow::Hyprland(addr) = window else {
            return false;
        };
        hyprland::window_address_exists(addr)
    }

    fn focus_window(&self, window: &SavedFocusWindow) {
        let SavedFocusWindow::Hyprland(addr) = window else {
            return;
        };
        let _ = hyprland::focus_window_address(addr);
    }

    fn run_with_restore_lock(&self, f: &mut dyn FnMut()) {
        let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
        f();
    }
}

/// Scope key isolating active `FocusMode::Auto` action batches per execution thread and session
/// output so concurrent isolated workers never overwrite each other's captured focus/cursor state.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BatchFocusScopeKey {
    thread_id: ThreadId,
    output_name: Option<String>,
}

impl BatchFocusScopeKey {
    fn current() -> Self {
        Self {
            thread_id: std::thread::current().id(),
            output_name: current_session_output().map(|o| o.name),
        }
    }
}

/// Active batch-scoped `FocusMode::Auto` state held for the duration of a single `act` batch.
pub struct BatchFocusState {
    id: u64,
    focus_mode: FocusMode,
    saved: bool,
    captured: Option<CapturedFocusState>,
    stop: Arc<AtomicBool>,
    ops: Arc<dyn BatchFocusOps>,
}

/// Thread-safe handle storing active `FocusMode::Auto` batch focus state scoped per
/// `(ThreadId, current_session_output)` so concurrent workers cannot clobber each other.
#[derive(Clone, Default)]
pub struct BatchFocusHandle(Arc<Mutex<HashMap<BatchFocusScopeKey, BatchFocusState>>>);

impl BatchFocusHandle {
    #[must_use]
    pub fn has_active_batch_for_current_scope(&self) -> bool {
        let key = BatchFocusScopeKey::current();
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&key)
    }

    #[must_use]
    pub fn active_batch_count(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    #[cfg(test)]
    pub(crate) fn is_current_scope_saved(&self) -> bool {
        let key = BatchFocusScopeKey::current();
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .is_some_and(|bs| bs.saved)
    }
}

#[must_use]
pub fn new_batch_focus_handle() -> BatchFocusHandle {
    BatchFocusHandle::default()
}

/// RAII guard returned by `LinuxBackend::begin_action_batch` for interactive `FocusMode::Auto`
/// batches.
pub struct BatchFocusGuard {
    id: u64,
    scope_key: BatchFocusScopeKey,
    handle: BatchFocusHandle,
}

/// Begin a `FocusMode::Auto` batch using the supplied [`BatchFocusOps`] backend.
pub fn begin_action_batch_with_ops(
    handle: &BatchFocusHandle,
    focus_mode: FocusMode,
    stop: Arc<AtomicBool>,
    ops: Arc<dyn BatchFocusOps>,
) -> Option<Box<dyn ActionBatchGuard>> {
    if focus_mode != FocusMode::Auto {
        return None;
    }
    let scope_key = BatchFocusScopeKey::current();
    let id = NEXT_BATCH_FOCUS_ID.fetch_add(1, Ordering::Relaxed);
    let mut guard = handle.0.lock().unwrap_or_else(|e| e.into_inner());
    guard.insert(
        scope_key.clone(),
        BatchFocusState {
            id,
            focus_mode,
            saved: false,
            captured: None,
            stop,
            ops,
        },
    );
    Some(Box::new(BatchFocusGuard {
        id,
        scope_key,
        handle: handle.clone(),
    }))
}

/// Lazily capture prior cursor coordinates and active window once before the first HID or
/// focus-borrowing step in an active `FocusMode::Auto` batch.
pub fn capture_if_needed(handle: &BatchFocusHandle, focus_mode: FocusMode) {
    if focus_mode != FocusMode::Auto {
        return;
    }
    let scope_key = BatchFocusScopeKey::current();
    let (batch_id, ops, stop) = {
        let guard = handle.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(bs) = guard.get(&scope_key) else {
            return;
        };
        if bs.focus_mode != FocusMode::Auto || bs.saved || bs.stop.load(Ordering::Acquire) {
            return;
        }
        (bs.id, Arc::clone(&bs.ops), Arc::clone(&bs.stop))
    };

    // Perform IPC / subprocess queries outside the batch mutex to avoid lock contention or
    // lock-order inversion with the persistent X11 session mutex.
    if stop.load(Ordering::Acquire) {
        return;
    }
    let captured = ops.capture();

    let mut guard = handle.0.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bs) = guard.get_mut(&scope_key)
        && bs.id == batch_id
        && !bs.saved
    {
        bs.captured = Some(captured);
        bs.saved = true;
    }
}

fn restore_captured_state(
    ops: &dyn BatchFocusOps,
    captured: CapturedFocusState,
    stop: &AtomicBool,
) {
    if captured.is_empty() || stop.load(Ordering::Acquire) {
        return;
    }
    ops.run_with_restore_lock(&mut || {
        if stop.load(Ordering::Acquire) {
            return;
        }
        if let Some(pt) = captured.cursor {
            ops.restore_cursor(pt);
        }
        if let Some(ref prev_win) = captured.window {
            let settle = ops.settle_delay();
            if !settle.is_zero() {
                std::thread::sleep(settle);
            }
            if stop.load(Ordering::Acquire) {
                return;
            }
            if ops
                .active_window()
                .as_ref()
                .is_some_and(|cur| cur.matches(prev_win))
            {
                return;
            }
            if !ops.window_exists(prev_win) {
                return;
            }
            if stop.load(Ordering::Acquire) {
                return;
            }
            ops.focus_window(prev_win);
        }
    });
}

impl ActionBatchGuard for BatchFocusGuard {
    fn flush_restore(&mut self) {
        let to_restore = {
            let mut guard = self.handle.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bs) = guard.get_mut(&self.scope_key)
                && bs.id == self.id
                && bs.saved
            {
                bs.saved = false;
                bs.captured
                    .take()
                    .map(|captured| (Arc::clone(&bs.ops), captured, Arc::clone(&bs.stop)))
            } else {
                None
            }
        };
        if let Some((ops, captured, stop)) = to_restore {
            restore_captured_state(ops.as_ref(), captured, &stop);
        }
    }

    fn discard_restore(&mut self) {
        let mut guard = self.handle.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bs) = guard.get_mut(&self.scope_key)
            && bs.id == self.id
        {
            bs.saved = false;
            bs.captured = None;
        }
    }
}

impl Drop for BatchFocusGuard {
    fn drop(&mut self) {
        let taken = {
            let mut guard = self.handle.0.lock().unwrap_or_else(|e| e.into_inner());
            if guard
                .get(&self.scope_key)
                .is_some_and(|bs| bs.id == self.id)
            {
                guard.remove(&self.scope_key)
            } else {
                None
            }
        };
        if let Some(state) = taken
            && state.saved
            && let Some(captured) = state.captured
        {
            restore_captured_state(state.ops.as_ref(), captured, &state.stop);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq)]
    pub(crate) enum FakeEvent {
        Capture,
        RestoreCursor(Point),
        ActiveWindow,
        WindowExists(SavedFocusWindow),
        FocusWindow(SavedFocusWindow),
    }

    #[derive(Default)]
    pub(crate) struct FakeOpsState {
        pub next_capture: CapturedFocusState,
        pub current_active: Option<SavedFocusWindow>,
        pub existing_windows: Vec<SavedFocusWindow>,
        pub events: Vec<FakeEvent>,
        pub stop_on_cursor_restore: Option<Arc<AtomicBool>>,
    }

    pub(crate) struct FakeBatchFocusOps {
        pub state: Mutex<FakeOpsState>,
    }

    impl FakeBatchFocusOps {
        pub(crate) fn new(
            cursor: Option<Point>,
            captured_window: Option<SavedFocusWindow>,
            current_active: Option<SavedFocusWindow>,
            existing_windows: Vec<SavedFocusWindow>,
        ) -> Arc<Self> {
            Arc::new(Self {
                state: Mutex::new(FakeOpsState {
                    next_capture: CapturedFocusState {
                        cursor,
                        window: captured_window,
                    },
                    current_active,
                    existing_windows,
                    events: Vec::new(),
                    stop_on_cursor_restore: None,
                }),
            })
        }

        pub(crate) fn events(&self) -> Vec<FakeEvent> {
            self.state.lock().unwrap().events.clone()
        }
    }

    impl BatchFocusOps for FakeBatchFocusOps {
        fn capture(&self) -> CapturedFocusState {
            let mut st = self.state.lock().unwrap();
            st.events.push(FakeEvent::Capture);
            st.next_capture.clone()
        }

        fn restore_cursor(&self, point: Point) {
            let mut st = self.state.lock().unwrap();
            st.events.push(FakeEvent::RestoreCursor(point));
            if let Some(stop) = st.stop_on_cursor_restore.as_ref() {
                stop.store(true, Ordering::Release);
            }
        }

        fn active_window(&self) -> Option<SavedFocusWindow> {
            let mut st = self.state.lock().unwrap();
            st.events.push(FakeEvent::ActiveWindow);
            st.current_active.clone()
        }

        fn window_exists(&self, window: &SavedFocusWindow) -> bool {
            let mut st = self.state.lock().unwrap();
            st.events.push(FakeEvent::WindowExists(window.clone()));
            st.existing_windows.iter().any(|w| w.matches(window))
        }

        fn focus_window(&self, window: &SavedFocusWindow) {
            let mut st = self.state.lock().unwrap();
            st.events.push(FakeEvent::FocusWindow(window.clone()));
            st.current_active = Some(window.clone());
        }

        fn settle_delay(&self) -> Duration {
            Duration::ZERO
        }
    }

    #[test]
    fn select_platform_gates_session_kind_and_focus_mode() {
        let x11 = SessionKind::X11 {
            display: ":0".into(),
        };
        let wayland = SessionKind::Wayland {
            wayland_display: "wayland-1".into(),
            xwayland_display: Some(":0".into()),
        };
        let xvfb = SessionKind::HeadlessXvfb {
            display: ":99".into(),
        };

        assert_eq!(
            select_batch_focus_platform(&x11, FocusMode::Auto, false),
            Some(BatchFocusPlatform::X11)
        );
        assert_eq!(
            select_batch_focus_platform(&wayland, FocusMode::Auto, true),
            Some(BatchFocusPlatform::Hyprland)
        );
        assert_eq!(
            select_batch_focus_platform(&wayland, FocusMode::Auto, false),
            None
        );
        assert_eq!(
            select_batch_focus_platform(&xvfb, FocusMode::Auto, false),
            None
        );
        assert_eq!(
            select_batch_focus_platform(&xvfb, FocusMode::Auto, true),
            None
        );

        for mode in [FocusMode::Foreground, FocusMode::Background] {
            for session in [&x11, &wayland, &xvfb] {
                assert_eq!(select_batch_focus_platform(session, mode, false), None);
                assert_eq!(select_batch_focus_platform(session, mode, true), None);
            }
        }
    }

    #[test]
    fn lazy_capture_runs_once_and_restores_once_on_drop() {
        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let pt = Point { x: 120.0, y: 340.0 };
        let prev = SavedFocusWindow::X11(42);
        let other = SavedFocusWindow::X11(99);
        let ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(prev.clone()),
            Some(other),
            vec![prev.clone()],
        );

        {
            let _guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .expect("Auto mode should return a batch guard");

            // No capture before the first HID/focus-borrowing step.
            assert!(ops.events().is_empty());

            // First step triggers capture; subsequent steps reuse the saved state.
            capture_if_needed(&handle, FocusMode::Auto);
            capture_if_needed(&handle, FocusMode::Auto);
            capture_if_needed(&handle, FocusMode::Auto);
            assert_eq!(ops.events(), vec![FakeEvent::Capture]);
        }

        assert!(
            !handle.has_active_batch_for_current_scope(),
            "dropping BatchFocusGuard must clear the active batch slot"
        );
        assert_eq!(
            ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev.clone()),
                FakeEvent::FocusWindow(prev),
            ]
        );
    }

    #[test]
    fn no_capture_means_no_restore_on_flush_or_drop() {
        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let ops = FakeBatchFocusOps::new(
            Some(Point { x: 10.0, y: 20.0 }),
            Some(SavedFocusWindow::X11(7)),
            Some(SavedFocusWindow::X11(8)),
            vec![SavedFocusWindow::X11(7)],
        );

        {
            let mut guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            guard.flush_restore();
        }

        assert!(ops.events().is_empty());
    }

    #[test]
    fn flush_restore_restores_once_and_drop_does_not_repeat_unless_recaptured() {
        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let pt1 = Point { x: 50.0, y: 60.0 };
        let pt2 = Point { x: 500.0, y: 600.0 };
        let w1 = SavedFocusWindow::Hyprland("0x55d6df410f00".into());
        let w2 = SavedFocusWindow::Hyprland("0x55d6df3af7e0".into());
        let ops = FakeBatchFocusOps::new(
            Some(pt1),
            Some(w1.clone()),
            Some(w2.clone()),
            vec![w1.clone(), w2.clone()],
        );

        {
            let mut guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();

            capture_if_needed(&handle, FocusMode::Auto);
            guard.flush_restore();
            let after_first_flush = ops.events().len();
            assert_eq!(
                ops.events(),
                vec![
                    FakeEvent::Capture,
                    FakeEvent::RestoreCursor(pt1),
                    FakeEvent::ActiveWindow,
                    FakeEvent::WindowExists(w1.clone()),
                    FakeEvent::FocusWindow(w1.clone()),
                ]
            );

            // Second flush without another HID step is a no-op.
            guard.flush_restore();
            assert_eq!(ops.events().len(), after_first_flush);
        }

        // Drop after flush_restore with no further steps does not restore again.
        assert_eq!(
            ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt1),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(w1.clone()),
                FakeEvent::FocusWindow(w1.clone()),
            ]
        );

        // If a new HID step runs AFTER flush_restore in the same batch, it lazily captures again.
        ops.state.lock().unwrap().events.clear();
        ops.state.lock().unwrap().current_active = Some(w2.clone());
        {
            let mut guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            guard.flush_restore();

            {
                let mut st = ops.state.lock().unwrap();
                st.next_capture = CapturedFocusState {
                    cursor: Some(pt2),
                    window: Some(w2.clone()),
                };
                st.current_active = Some(w1.clone());
            }
            capture_if_needed(&handle, FocusMode::Auto);
        }
        assert_eq!(
            ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt1),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(w1.clone()),
                FakeEvent::FocusWindow(w1),
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt2),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(w2.clone()),
                FakeEvent::FocusWindow(w2),
            ]
        );
    }

    #[test]
    fn discard_restore_suppresses_flush_and_drop() {
        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let ops = FakeBatchFocusOps::new(
            Some(Point { x: 12.0, y: 34.0 }),
            Some(SavedFocusWindow::X11(10)),
            Some(SavedFocusWindow::X11(20)),
            vec![SavedFocusWindow::X11(10)],
        );

        {
            let mut guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            guard.discard_restore();
            guard.flush_restore();
        }

        assert_eq!(ops.events(), vec![FakeEvent::Capture]);
    }

    #[test]
    fn stop_flag_suppresses_capture_and_restore() {
        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let pt = Point { x: 80.0, y: 90.0 };
        let prev = SavedFocusWindow::X11(11);
        let ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(prev.clone()),
            Some(SavedFocusWindow::X11(22)),
            vec![prev.clone()],
        );

        // 1. Triggering stop_flag before Drop suppresses both cursor and window restore.
        {
            let _guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            stop.store(true, Ordering::Release);
        }
        assert_eq!(ops.events(), vec![FakeEvent::Capture]);

        // 2. Capture is skipped when stop_flag is already set.
        ops.state.lock().unwrap().events.clear();
        {
            let _guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
        }
        assert!(ops.events().is_empty());

        // 3. Stop triggered mid-restore (after cursor move) suppresses focus_window.
        stop.store(false, Ordering::Release);
        ops.state.lock().unwrap().stop_on_cursor_restore = Some(Arc::clone(&stop));
        {
            let _guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
        }
        assert_eq!(
            ops.events(),
            vec![FakeEvent::Capture, FakeEvent::RestoreCursor(pt)]
        );
    }

    #[test]
    fn closed_or_already_focused_prior_window_skips_focus_while_restoring_cursor() {
        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let pt = Point { x: 200.0, y: 300.0 };
        let prev = SavedFocusWindow::X11(55);

        // 1. Prior window closed during batch: cursor restores, focus_window is skipped.
        let closed_ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(prev.clone()),
            Some(SavedFocusWindow::X11(66)),
            vec![],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&closed_ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
        }
        assert_eq!(
            closed_ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev),
            ]
        );

        // 2. Prior Hyprland window is already focused (case-insensitive address match): skip focus.
        let hypr_prev = SavedFocusWindow::Hyprland("0x55d6df410f00".into());
        let hypr_same = SavedFocusWindow::Hyprland("0x55D6DF410F00".into());
        let same_ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(hypr_prev.clone()),
            Some(hypr_same),
            vec![hypr_prev],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&same_ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
        }
        assert_eq!(
            same_ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt),
                FakeEvent::ActiveWindow,
            ]
        );

        // 3. Cursor-only capture (no window focused initially): restore cursor only.
        let cursor_only_ops = FakeBatchFocusOps::new(Some(pt), None, None, vec![]);
        {
            let _guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&cursor_only_ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
        }
        assert_eq!(
            cursor_only_ops.events(),
            vec![FakeEvent::Capture, FakeEvent::RestoreCursor(pt)]
        );
    }

    #[test]
    fn stale_guard_cannot_clobber_newer_batch() {
        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let pt = Point { x: 1.0, y: 2.0 };
        let w = SavedFocusWindow::X11(101);
        let ops_old = FakeBatchFocusOps::new(
            Some(pt),
            Some(SavedFocusWindow::X11(1)),
            Some(SavedFocusWindow::X11(2)),
            vec![SavedFocusWindow::X11(1)],
        );
        let ops_new = FakeBatchFocusOps::new(
            Some(pt),
            Some(w.clone()),
            Some(SavedFocusWindow::X11(202)),
            vec![w.clone()],
        );

        let mut guard_old = begin_action_batch_with_ops(
            &handle,
            FocusMode::Auto,
            Arc::clone(&stop),
            Arc::clone(&ops_old) as Arc<dyn BatchFocusOps>,
        )
        .unwrap();
        let guard_new = begin_action_batch_with_ops(
            &handle,
            FocusMode::Auto,
            Arc::clone(&stop),
            Arc::clone(&ops_new) as Arc<dyn BatchFocusOps>,
        )
        .unwrap();

        capture_if_needed(&handle, FocusMode::Auto);
        guard_old.discard_restore();
        guard_old.flush_restore();
        drop(guard_old);

        assert!(
            handle.is_current_scope_saved(),
            "stale guard must not clear or discard newer batch state"
        );
        assert!(ops_old.events().is_empty());

        drop(guard_new);
        assert!(!handle.has_active_batch_for_current_scope());
        assert_eq!(
            ops_new.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(w.clone()),
                FakeEvent::FocusWindow(w),
            ]
        );
    }

    #[test]
    fn concurrent_isolated_batches_never_clobber_and_serialize_restore_with_seat_lock() {
        use desktop_core::{SessionOutput, enter_session_output_scope};
        use std::sync::Barrier;

        struct SeatLockedFakeOps {
            inner: Arc<FakeBatchFocusOps>,
            seat_lock: Arc<Mutex<()>>,
            restore_observed_lock_uncontended: AtomicBool,
            timeline: Arc<Mutex<Vec<String>>>,
            label: &'static str,
        }

        impl BatchFocusOps for SeatLockedFakeOps {
            fn capture(&self) -> CapturedFocusState {
                self.timeline
                    .lock()
                    .unwrap()
                    .push(format!("{}:capture", self.label));
                self.inner.capture()
            }

            fn restore_cursor(&self, point: Point) {
                self.timeline
                    .lock()
                    .unwrap()
                    .push(format!("{}:restore_cursor", self.label));
                self.inner.restore_cursor(point);
            }

            fn active_window(&self) -> Option<SavedFocusWindow> {
                self.inner.active_window()
            }

            fn window_exists(&self, window: &SavedFocusWindow) -> bool {
                self.inner.window_exists(window)
            }

            fn focus_window(&self, window: &SavedFocusWindow) {
                self.timeline
                    .lock()
                    .unwrap()
                    .push(format!("{}:focus_window", self.label));
                self.inner.focus_window(window);
            }

            fn settle_delay(&self) -> Duration {
                Duration::ZERO
            }

            fn run_with_restore_lock(&self, f: &mut dyn FnMut()) {
                let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
                self.restore_observed_lock_uncontended
                    .store(true, Ordering::Release);
                self.timeline
                    .lock()
                    .unwrap()
                    .push(format!("{}:restore_start", self.label));
                f();
                self.timeline
                    .lock()
                    .unwrap()
                    .push(format!("{}:restore_end", self.label));
            }
        }

        let make_output = |name: &str| SessionOutput {
            name: name.to_string(),
            monitor_id: Some(1),
            display_index: Some(0),
            workspace_id: Some(1),
            workspace_name: Some("1".into()),
            bounds: None,
        };

        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let seat_lock = Arc::new(Mutex::new(()));
        let timeline = Arc::new(Mutex::new(Vec::new()));

        let pt_a = Point { x: 111.0, y: 222.0 };
        let win_a = SavedFocusWindow::Hyprland("0xaaa1".into());
        let ops_a_inner = FakeBatchFocusOps::new(
            Some(pt_a),
            Some(win_a.clone()),
            Some(SavedFocusWindow::Hyprland("0xother".into())),
            vec![win_a.clone()],
        );
        let ops_a = Arc::new(SeatLockedFakeOps {
            inner: Arc::clone(&ops_a_inner),
            seat_lock: Arc::clone(&seat_lock),
            restore_observed_lock_uncontended: AtomicBool::new(false),
            timeline: Arc::clone(&timeline),
            label: "A",
        });

        let pt_b = Point { x: 333.0, y: 444.0 };
        let win_b = SavedFocusWindow::Hyprland("0xbbb2".into());
        let ops_b_inner = FakeBatchFocusOps::new(
            Some(pt_b),
            Some(win_b.clone()),
            Some(SavedFocusWindow::Hyprland("0xother".into())),
            vec![win_b.clone()],
        );
        let ops_b = Arc::new(SeatLockedFakeOps {
            inner: Arc::clone(&ops_b_inner),
            seat_lock: Arc::clone(&seat_lock),
            restore_observed_lock_uncontended: AtomicBool::new(false),
            timeline: Arc::clone(&timeline),
            label: "B",
        });

        let both_begun = Arc::new(Barrier::new(2));
        let both_captured = Arc::new(Barrier::new(2));
        let b_holding_seat = Arc::new(Barrier::new(2));

        let handle_a = handle.clone();
        let stop_a = Arc::clone(&stop);
        let ops_a_thread = Arc::clone(&ops_a);
        let seat_a = Arc::clone(&seat_lock);
        let both_begun_a = Arc::clone(&both_begun);
        let both_captured_a = Arc::clone(&both_captured);
        let b_holding_seat_a = Arc::clone(&b_holding_seat);

        let thread_a = std::thread::spawn(move || {
            let _scope = enter_session_output_scope(Some(make_output("AD-worker-a")));
            let guard = begin_action_batch_with_ops(
                &handle_a,
                FocusMode::Auto,
                stop_a,
                ops_a_thread as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            both_begun_a.wait();
            // Simulate HID step capturing while holding seat_lock (must NOT deadlock).
            {
                let _seat = seat_a.lock().unwrap();
                capture_if_needed(&handle_a, FocusMode::Auto);
            }
            both_captured_a.wait();
            // Wait until Worker B is holding seat_lock for its in-flight HID step, then drop A's
            // guard: A's restore must block until B releases seat_lock.
            b_holding_seat_a.wait();
            drop(guard);
        });

        let handle_b = handle.clone();
        let stop_b = Arc::clone(&stop);
        let ops_b_thread = Arc::clone(&ops_b);
        let seat_b = Arc::clone(&seat_lock);
        let timeline_b = Arc::clone(&timeline);

        let thread_b = std::thread::spawn(move || {
            let _scope = enter_session_output_scope(Some(make_output("AD-worker-b")));
            let guard = begin_action_batch_with_ops(
                &handle_b,
                FocusMode::Auto,
                stop_b,
                ops_b_thread as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            both_begun.wait();
            {
                let _seat = seat_b.lock().unwrap();
                capture_if_needed(&handle_b, FocusMode::Auto);
            }
            both_captured.wait();
            {
                let _seat = seat_b.lock().unwrap();
                timeline_b.lock().unwrap().push("B:hid_start".into());
                b_holding_seat.wait();
                // Hold seat_lock briefly while Worker A is trying to restore on drop.
                std::thread::sleep(Duration::from_millis(30));
                timeline_b.lock().unwrap().push("B:hid_end".into());
            }
            drop(guard);
        });

        thread_a.join().unwrap();
        thread_b.join().unwrap();

        assert_eq!(handle.active_batch_count(), 0);
        assert!(
            ops_a
                .restore_observed_lock_uncontended
                .load(Ordering::Acquire)
        );
        assert!(
            ops_b
                .restore_observed_lock_uncontended
                .load(Ordering::Acquire)
        );
        assert_eq!(
            ops_a_inner.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt_a),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(win_a.clone()),
                FakeEvent::FocusWindow(win_a),
            ]
        );
        assert_eq!(
            ops_b_inner.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt_b),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(win_b.clone()),
                FakeEvent::FocusWindow(win_b),
            ]
        );

        // Verify A's restore did NOT interleave between B:hid_start and B:hid_end, and that
        // neither restore interleaved with the other.
        let events = timeline.lock().unwrap().clone();
        let b_hid_start = events.iter().position(|e| e == "B:hid_start").unwrap();
        let b_hid_end = events.iter().position(|e| e == "B:hid_end").unwrap();
        let a_restore_start = events.iter().position(|e| e == "A:restore_start").unwrap();
        let a_restore_end = events.iter().position(|e| e == "A:restore_end").unwrap();
        let b_restore_start = events.iter().position(|e| e == "B:restore_start").unwrap();
        let b_restore_end = events.iter().position(|e| e == "B:restore_end").unwrap();
        assert!(
            b_hid_start < b_hid_end && a_restore_start > b_hid_end,
            "Worker A restore must wait for Worker B's in-flight HID seat_lock; timeline={events:?}"
        );
        assert!(
            a_restore_end < b_restore_start || b_restore_end < a_restore_start,
            "Worker A and Worker B restores must not interleave; timeline={events:?}"
        );
    }

    #[test]
    fn hyprland_batch_focus_ops_run_with_restore_lock_serializes_with_seat_lock() {
        let seat_lock = Arc::new(Mutex::new(()));
        let ops = HyprlandBatchFocusOps::new(Arc::clone(&seat_lock));
        let held = seat_lock.lock().unwrap();
        let entered = Arc::new(AtomicBool::new(false));
        let entered_clone = Arc::clone(&entered);

        let worker = std::thread::spawn(move || {
            ops.run_with_restore_lock(&mut || {
                entered_clone.store(true, Ordering::Release);
            });
        });

        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !entered.load(Ordering::Acquire),
            "HyprlandBatchFocusOps restore must wait while seat_lock is held"
        );
        drop(held);
        worker.join().unwrap();
        assert!(entered.load(Ordering::Acquire));
    }
}
