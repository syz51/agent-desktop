use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;
use std::time::Duration;

use desktop_core::{ActionBatchGuard, current_session_output};
use desktop_proto::{FocusMode, Point, RpcError};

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

/// Snapshot provider returning currently active daemon-owned isolated Hyprland output names.
pub(crate) type ExcludedOutputsFn = Arc<dyn Fn() -> HashSet<String> + Send + Sync>;

type CursorPositionFn = Arc<dyn Fn() -> Result<Point, RpcError> + Send + Sync>;
type MoveCursorFn = Arc<dyn Fn(Point) -> Result<(), RpcError> + Send + Sync>;
type ActiveWindowAddressFn = Arc<dyn Fn() -> Option<String> + Send + Sync>;
type MonitorsFn = Arc<dyn Fn() -> Result<Vec<hyprland::HyprMonitor>, RpcError> + Send + Sync>;
type ClientsFn = Arc<dyn Fn() -> Result<Vec<hyprland::HyprClient>, RpcError> + Send + Sync>;
type FocusWindowAddressFn = Arc<dyn Fn(&str) -> Result<(), RpcError> + Send + Sync>;

struct HyprlandFocusHooks {
    cursor_position: CursorPositionFn,
    move_cursor: MoveCursorFn,
    active_window_address: ActiveWindowAddressFn,
    monitors: MonitorsFn,
    clients: ClientsFn,
    focus_window_address: FocusWindowAddressFn,
    settle_delay: Duration,
}

/// Live Hyprland Wayland implementation of [`BatchFocusOps`].
///
/// Serializes cursor/focus restore against `LinuxBackend::seat_lock` so concurrent isolated
/// sessions never have an in-flight HID step interleaved with a sibling batch's restore, while
/// leaving [`Self::capture`] lock-free because HID callers already hold `seat_lock` when capturing.
///
/// Filters active daemon-owned isolated outputs (from `LinuxBackend::hypr_outputs`, matched
/// case-insensitively) during both capture and restore so overlapping batches never capture or
/// restore the user's pointer or focus onto a headless isolated output, while preserving physical
/// monitors and user-managed non-daemon `HEADLESS-*` outputs.
pub(crate) struct HyprlandBatchFocusOps {
    seat_lock: Arc<Mutex<()>>,
    excluded_outputs: ExcludedOutputsFn,
    hooks: HyprlandFocusHooks,
}

impl HyprlandBatchFocusOps {
    pub(crate) fn new(seat_lock: Arc<Mutex<()>>, excluded_outputs: ExcludedOutputsFn) -> Self {
        Self {
            seat_lock,
            excluded_outputs,
            hooks: HyprlandFocusHooks {
                cursor_position: Arc::new(hyprland::cursor_position),
                move_cursor: Arc::new(hyprland::move_cursor),
                active_window_address: Arc::new(hyprland::active_window_address),
                monitors: Arc::new(hyprland::monitors),
                clients: Arc::new(hyprland::clients),
                focus_window_address: Arc::new(hyprland::focus_window_address),
                settle_delay: DEFAULT_RESTORE_SETTLE,
            },
        }
    }

    #[cfg(test)]
    fn with_hooks(
        seat_lock: Arc<Mutex<()>>,
        excluded_outputs: ExcludedOutputsFn,
        hooks: HyprlandFocusHooks,
    ) -> Self {
        Self {
            seat_lock,
            excluded_outputs,
            hooks,
        }
    }
}

impl BatchFocusOps for HyprlandBatchFocusOps {
    fn capture(&self) -> CapturedFocusState {
        let raw_cursor = (self.hooks.cursor_position)()
            .ok()
            .filter(|pt| pt.x.is_finite() && pt.y.is_finite());
        let raw_window = (self.hooks.active_window_address)()
            .filter(|addr| hyprland::is_valid_hypr_address(addr));
        if raw_cursor.is_none() && raw_window.is_none() {
            return CapturedFocusState::default();
        }
        let excluded = (self.excluded_outputs)();
        if excluded.is_empty() {
            return CapturedFocusState {
                cursor: raw_cursor,
                window: raw_window.map(SavedFocusWindow::Hyprland),
            };
        }
        let Ok(mons) = (self.hooks.monitors)() else {
            return CapturedFocusState::default();
        };
        let cursor =
            raw_cursor.filter(|pt| !hyprland::point_on_excluded_output(*pt, &mons, &excluded));
        let window = raw_window.and_then(|addr| {
            let clients = (self.hooks.clients)().ok()?;
            hyprland::window_address_exists_excluding(&clients, &mons, &addr, &excluded)
                .then_some(SavedFocusWindow::Hyprland(addr))
        });
        CapturedFocusState { cursor, window }
    }

    fn restore_cursor(&self, point: Point) {
        if !point.x.is_finite() || !point.y.is_finite() {
            return;
        }
        let excluded = (self.excluded_outputs)();
        if !excluded.is_empty() {
            let Ok(mons) = (self.hooks.monitors)() else {
                return;
            };
            if hyprland::point_on_excluded_output(point, &mons, &excluded) {
                return;
            }
        }
        let _ = (self.hooks.move_cursor)(point);
    }

    fn active_window(&self) -> Option<SavedFocusWindow> {
        (self.hooks.active_window_address)().map(SavedFocusWindow::Hyprland)
    }

    fn window_exists(&self, window: &SavedFocusWindow) -> bool {
        let SavedFocusWindow::Hyprland(addr) = window else {
            return false;
        };
        if !hyprland::is_valid_hypr_address(addr) {
            return false;
        }
        let excluded = (self.excluded_outputs)();
        let Ok(clients) = (self.hooks.clients)() else {
            return false;
        };
        if excluded.is_empty() {
            return hyprland::window_address_exists_in_clients(&clients, addr);
        }
        let Ok(mons) = (self.hooks.monitors)() else {
            return false;
        };
        hyprland::window_address_exists_excluding(&clients, &mons, addr, &excluded)
    }

    fn focus_window(&self, window: &SavedFocusWindow) {
        let SavedFocusWindow::Hyprland(addr) = window else {
            return;
        };
        if !hyprland::is_valid_hypr_address(addr) {
            return;
        }
        let excluded = (self.excluded_outputs)();
        if !excluded.is_empty() {
            let (Ok(mons), Ok(clients)) = ((self.hooks.monitors)(), (self.hooks.clients)()) else {
                return;
            };
            if !hyprland::window_address_exists_excluding(&clients, &mons, addr, &excluded) {
                return;
            }
        }
        let _ = (self.hooks.focus_window_address)(addr);
    }

    fn settle_delay(&self) -> Duration {
        self.hooks.settle_delay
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
    restoring: bool,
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
            restoring: false,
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

fn inherit_missing_from_active_batches(
    batches: &HashMap<BatchFocusScopeKey, BatchFocusState>,
    self_batch_id: u64,
    captured: &mut CapturedFocusState,
) {
    if captured.cursor.is_some() && captured.window.is_some() {
        return;
    }
    let mut saved_batches: Vec<(u64, &CapturedFocusState)> = batches
        .values()
        .filter(|bs| bs.id != self_batch_id && bs.saved)
        .filter_map(|bs| bs.captured.as_ref().map(|c| (bs.id, c)))
        .collect();
    saved_batches.sort_unstable_by_key(|(id, _)| *id);
    for (_, existing) in saved_batches {
        if captured.cursor.is_none() && existing.cursor.is_some() {
            captured.cursor = existing.cursor;
        }
        if captured.window.is_none() && existing.window.is_some() {
            captured.window = existing.window.clone();
        }
        if captured.cursor.is_some() && captured.window.is_some() {
            break;
        }
    }
}

/// Lazily capture prior cursor coordinates and active window once before the first HID or
/// focus-borrowing step in an active `FocusMode::Auto` batch.
///
/// When either the captured cursor or active window is `None` (for example because global focus
/// was transiently on a daemon-owned isolated output owned by a sibling batch), inherits the
/// missing field from the earliest already-saved active batch in `handle` (ordered by
/// `BatchFocusState::id`) so later-finishing batches still restore the user's physical desktop.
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
        if bs.focus_mode != FocusMode::Auto
            || bs.saved
            || bs.restoring
            || bs.stop.load(Ordering::Acquire)
        {
            return;
        }
        (bs.id, Arc::clone(&bs.ops), Arc::clone(&bs.stop))
    };

    // Perform IPC / subprocess queries outside the batch mutex to avoid lock contention or
    // lock-order inversion with the persistent X11 session mutex.
    if stop.load(Ordering::Acquire) {
        return;
    }
    let mut captured = ops.capture();

    let mut guard = handle.0.lock().unwrap_or_else(|e| e.into_inner());
    let still_pending = guard
        .get(&scope_key)
        .is_some_and(|bs| bs.id == batch_id && !bs.saved && !bs.restoring);
    if !still_pending {
        return;
    }
    inherit_missing_from_active_batches(&guard, batch_id, &mut captured);
    if let Some(bs) = guard.get_mut(&scope_key)
        && bs.id == batch_id
        && !bs.saved
        && !bs.restoring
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
                && !bs.restoring
                && let Some(captured) = bs.captured.clone()
            {
                bs.restoring = true;
                Some((Arc::clone(&bs.ops), captured, Arc::clone(&bs.stop)))
            } else {
                None
            }
        };
        if let Some((ops, captured, stop)) = to_restore {
            struct FlushCleanup<'a> {
                handle: &'a BatchFocusHandle,
                scope_key: &'a BatchFocusScopeKey,
                id: u64,
            }
            impl Drop for FlushCleanup<'_> {
                fn drop(&mut self) {
                    let mut guard = self.handle.0.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(bs) = guard.get_mut(self.scope_key)
                        && bs.id == self.id
                    {
                        bs.saved = false;
                        bs.restoring = false;
                        bs.captured = None;
                    }
                }
            }
            let _cleanup = FlushCleanup {
                handle: &self.handle,
                scope_key: &self.scope_key,
                id: self.id,
            };
            restore_captured_state(ops.as_ref(), captured, &stop);
        }
    }

    fn discard_restore(&mut self) {
        let mut guard = self.handle.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bs) = guard.get_mut(&self.scope_key)
            && bs.id == self.id
        {
            bs.saved = false;
            bs.restoring = false;
            bs.captured = None;
        }
    }
}

impl Drop for BatchFocusGuard {
    fn drop(&mut self) {
        let to_restore = {
            let mut guard = self.handle.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bs) = guard.get_mut(&self.scope_key)
                && bs.id == self.id
            {
                if bs.saved
                    && !bs.restoring
                    && let Some(captured) = bs.captured.clone()
                {
                    bs.restoring = true;
                    Some((Arc::clone(&bs.ops), captured, Arc::clone(&bs.stop)))
                } else {
                    guard.remove(&self.scope_key);
                    None
                }
            } else {
                None
            }
        };
        if let Some((ops, captured, stop)) = to_restore {
            struct DropCleanup<'a> {
                handle: &'a BatchFocusHandle,
                scope_key: &'a BatchFocusScopeKey,
                id: u64,
            }
            impl Drop for DropCleanup<'_> {
                fn drop(&mut self) {
                    let mut guard = self.handle.0.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.get(self.scope_key).is_some_and(|bs| bs.id == self.id) {
                        guard.remove(self.scope_key);
                    }
                }
            }
            let _cleanup = DropCleanup {
                handle: &self.handle,
                scope_key: &self.scope_key,
                id: self.id,
            };
            restore_captured_state(ops.as_ref(), captured, &stop);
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
        let ops = HyprlandBatchFocusOps::new(Arc::clone(&seat_lock), Arc::new(HashSet::new));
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

    struct MockHyprlandWorld {
        cursor: Point,
        active_window: Option<String>,
        monitors: Result<Vec<hyprland::HyprMonitor>, RpcError>,
        clients: Result<Vec<hyprland::HyprClient>, RpcError>,
        moved_cursors: Vec<Point>,
        focused_windows: Vec<String>,
    }

    fn sample_monitors() -> Vec<hyprland::HyprMonitor> {
        hyprland::parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "eDP-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "focused": true,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 1, "name": "1" }
              },
              {
                "id": 1,
                "name": "HEADLESS-1",
                "width": 1920,
                "height": 1080,
                "x": 1920,
                "y": 0,
                "focused": false,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" }
              },
              {
                "id": 2,
                "name": "AD-a1b2c3d4",
                "width": 1920,
                "height": 1080,
                "x": 3840,
                "y": 0,
                "focused": false,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" }
              },
              {
                "id": 3,
                "name": "AD-b9c8d7e6",
                "width": 1920,
                "height": 1080,
                "x": 5760,
                "y": 0,
                "focused": false,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 4, "name": "4" }
              }
            ]"#,
        )
        .unwrap()
    }

    fn sample_clients() -> Vec<hyprland::HyprClient> {
        hyprland::parse_clients_json(
            r#"[
              {
                "address": "0x1001",
                "mapped": true,
                "hidden": false,
                "at": [100, 100],
                "size": [800, 600],
                "workspace": { "id": 1, "name": "1" },
                "monitor": 0,
                "class": "editor",
                "title": "Physical Editor",
                "pid": 100
              },
              {
                "address": "0x1002",
                "mapped": true,
                "hidden": false,
                "at": [2000, 100],
                "size": [800, 600],
                "workspace": { "id": 2, "name": "2" },
                "monitor": 1,
                "class": "browser",
                "title": "User Headless Browser",
                "pid": 101
              },
              {
                "address": "0x2001",
                "mapped": true,
                "hidden": false,
                "at": [3900, 100],
                "size": [800, 600],
                "workspace": { "id": 3, "name": "3" },
                "monitor": 2,
                "class": "term-a",
                "title": "Isolated A",
                "pid": 201
              },
              {
                "address": "0x3001",
                "mapped": true,
                "hidden": false,
                "at": [5800, 100],
                "size": [800, 600],
                "workspace": { "id": 4, "name": "4" },
                "monitor": 3,
                "class": "term-b",
                "title": "Isolated B",
                "pid": 301
              }
            ]"#,
        )
        .unwrap()
    }

    fn make_mock_hyprland_ops(
        seat_lock: Arc<Mutex<()>>,
        excluded_outputs: ExcludedOutputsFn,
        world: Arc<Mutex<MockHyprlandWorld>>,
    ) -> Arc<HyprlandBatchFocusOps> {
        let w_cur = Arc::clone(&world);
        let w_move = Arc::clone(&world);
        let w_active = Arc::clone(&world);
        let w_mons = Arc::clone(&world);
        let w_clients = Arc::clone(&world);
        let w_focus = Arc::clone(&world);
        Arc::new(HyprlandBatchFocusOps::with_hooks(
            seat_lock,
            excluded_outputs,
            HyprlandFocusHooks {
                cursor_position: Arc::new(move || Ok(w_cur.lock().unwrap().cursor)),
                move_cursor: Arc::new(move |pt| {
                    let mut st = w_move.lock().unwrap();
                    st.cursor = pt;
                    st.moved_cursors.push(pt);
                    Ok(())
                }),
                active_window_address: Arc::new(move || {
                    w_active.lock().unwrap().active_window.clone()
                }),
                monitors: Arc::new(move || w_mons.lock().unwrap().monitors.clone()),
                clients: Arc::new(move || w_clients.lock().unwrap().clients.clone()),
                focus_window_address: Arc::new(move |addr| {
                    let mut st = w_focus.lock().unwrap();
                    st.active_window = Some(addr.to_string());
                    st.focused_windows.push(addr.to_string());
                    Ok(())
                }),
                settle_delay: Duration::ZERO,
            },
        ))
    }

    #[test]
    fn hyprland_capture_filters_isolated_outputs_case_insensitively_and_preserves_user_headless() {
        let registry = hyprland::HyprlandOutputRegistry::with_remover(Arc::new(|_| Ok(())));
        // Register with mismatched case to verify case-insensitive filtering.
        registry.register("ad-a1b2c3d4");

        let world = Arc::new(Mutex::new(MockHyprlandWorld {
            cursor: Point {
                x: 4000.0,
                y: 500.0,
            },
            active_window: Some("0x2001".into()),
            monitors: Ok(sample_monitors()),
            clients: Ok(sample_clients()),
            moved_cursors: Vec::new(),
            focused_windows: Vec::new(),
        }));
        let ops = make_mock_hyprland_ops(
            Arc::new(Mutex::new(())),
            registry.snapshot_names_fn(),
            Arc::clone(&world),
        );

        // 1. Cursor and active window on active daemon-owned isolated output AD-a1b2c3d4 -> dropped.
        assert_eq!(ops.capture(), CapturedFocusState::default());

        // 2. Physical monitor eDP-1 cursor and window -> preserved.
        {
            let mut st = world.lock().unwrap();
            st.cursor = Point { x: 500.0, y: 400.0 };
            st.active_window = Some("0x1001".into());
        }
        assert_eq!(
            ops.capture(),
            CapturedFocusState {
                cursor: Some(Point { x: 500.0, y: 400.0 }),
                window: Some(SavedFocusWindow::Hyprland("0x1001".into())),
            }
        );

        // 3. User-managed non-daemon HEADLESS-1 cursor and window -> preserved.
        {
            let mut st = world.lock().unwrap();
            st.cursor = Point {
                x: 2200.0,
                y: 300.0,
            };
            st.active_window = Some("0x1002".into());
        }
        assert_eq!(
            ops.capture(),
            CapturedFocusState {
                cursor: Some(Point {
                    x: 2200.0,
                    y: 300.0
                }),
                window: Some(SavedFocusWindow::Hyprland("0x1002".into())),
            }
        );

        // 4. Fractional coordinate at HEADLESS-1 right edge that rounds onto AD-a1b2c3d4 -> dropped,
        //    while non-isolated window is still kept.
        {
            let mut st = world.lock().unwrap();
            st.cursor = Point {
                x: 3839.6,
                y: 300.0,
            };
            st.active_window = Some("0x1002".into());
        }
        assert_eq!(
            ops.capture(),
            CapturedFocusState {
                cursor: None,
                window: Some(SavedFocusWindow::Hyprland("0x1002".into())),
            }
        );

        // 5. Mixed: cursor on eDP-1, active window on isolated AD-a1b2c3d4 -> keep cursor, drop window.
        {
            let mut st = world.lock().unwrap();
            st.cursor = Point { x: 300.0, y: 200.0 };
            st.active_window = Some("0x2001".into());
        }
        assert_eq!(
            ops.capture(),
            CapturedFocusState {
                cursor: Some(Point { x: 300.0, y: 200.0 }),
                window: None,
            }
        );

        // 6. Fail-closed: if monitors query fails while isolated outputs exist, drop both fields.
        {
            let mut st = world.lock().unwrap();
            st.cursor = Point { x: 300.0, y: 200.0 };
            st.active_window = Some("0x1001".into());
            st.monitors = Err(RpcError::new(
                desktop_proto::ErrorCode::BackendError,
                "hyprctl monitors failed",
            ));
        }
        assert_eq!(ops.capture(), CapturedFocusState::default());

        // 7. Fail-closed for window only when clients query fails while monitors succeed.
        {
            let mut st = world.lock().unwrap();
            st.monitors = Ok(sample_monitors());
            st.clients = Err(RpcError::new(
                desktop_proto::ErrorCode::BackendError,
                "hyprctl clients failed",
            ));
        }
        assert_eq!(
            ops.capture(),
            CapturedFocusState {
                cursor: Some(Point { x: 300.0, y: 200.0 }),
                window: None,
            }
        );

        // 8. Once the last daemon-owned isolated output is removed from the registry, capture
        //    takes the fast path without requiring monitors/clients queries.
        registry.remove("ad-a1b2c3d4").unwrap();
        {
            let mut st = world.lock().unwrap();
            st.monitors = Err(RpcError::new(
                desktop_proto::ErrorCode::BackendError,
                "monitors should not be queried when excluded set is empty",
            ));
            st.clients = Err(RpcError::new(
                desktop_proto::ErrorCode::BackendError,
                "clients should not be queried when excluded set is empty",
            ));
        }
        assert_eq!(
            ops.capture(),
            CapturedFocusState {
                cursor: Some(Point { x: 300.0, y: 200.0 }),
                window: Some(SavedFocusWindow::Hyprland("0x1001".into())),
            }
        );
    }

    #[test]
    fn hyprland_restore_guard_refuses_isolated_outputs_and_preserves_physical_and_user_headless() {
        let registry = hyprland::HyprlandOutputRegistry::with_remover(Arc::new(|_| Ok(())));
        registry.register("AD-A1B2C3D4");

        let world = Arc::new(Mutex::new(MockHyprlandWorld {
            cursor: Point {
                x: 5000.0,
                y: 500.0,
            },
            active_window: Some("0x2001".into()),
            monitors: Ok(sample_monitors()),
            clients: Ok(sample_clients()),
            moved_cursors: Vec::new(),
            focused_windows: Vec::new(),
        }));
        let ops = make_mock_hyprland_ops(
            Arc::new(Mutex::new(())),
            registry.snapshot_names_fn(),
            Arc::clone(&world),
        );

        let isolated_win = SavedFocusWindow::Hyprland("0x2001".into());
        let physical_win = SavedFocusWindow::Hyprland("0x1001".into());
        let user_headless_win = SavedFocusWindow::Hyprland("0x1002".into());

        // Isolated cursor/window restores are refused.
        ops.restore_cursor(Point {
            x: 4200.0,
            y: 300.0,
        });
        ops.restore_cursor(Point {
            x: 3839.6,
            y: 300.0,
        });
        assert!(!ops.window_exists(&isolated_win));
        ops.focus_window(&isolated_win);
        {
            let st = world.lock().unwrap();
            assert!(
                st.moved_cursors.is_empty(),
                "restore_cursor must refuse coordinates on or rounding onto an isolated output"
            );
            assert!(
                st.focused_windows.is_empty(),
                "focus_window must refuse windows on an active isolated output"
            );
        }

        // Physical and user-managed HEADLESS-1 restores succeed.
        assert!(ops.window_exists(&physical_win));
        assert!(ops.window_exists(&user_headless_win));
        ops.restore_cursor(Point { x: 500.0, y: 400.0 });
        ops.focus_window(&physical_win);
        ops.restore_cursor(Point {
            x: 2200.0,
            y: 300.0,
        });
        ops.focus_window(&user_headless_win);
        {
            let st = world.lock().unwrap();
            assert_eq!(
                st.moved_cursors,
                vec![
                    Point { x: 500.0, y: 400.0 },
                    Point {
                        x: 2200.0,
                        y: 300.0
                    },
                ]
            );
            assert_eq!(st.focused_windows, vec!["0x1001", "0x1002"]);
        }

        // Fail-closed when monitors query fails while isolated outputs exist.
        {
            let mut st = world.lock().unwrap();
            st.moved_cursors.clear();
            st.focused_windows.clear();
            st.monitors = Err(RpcError::new(
                desktop_proto::ErrorCode::BackendError,
                "hyprctl monitors failed",
            ));
        }
        ops.restore_cursor(Point { x: 500.0, y: 400.0 });
        assert!(!ops.window_exists(&physical_win));
        ops.focus_window(&physical_win);
        {
            let st = world.lock().unwrap();
            assert!(st.moved_cursors.is_empty());
            assert!(st.focused_windows.is_empty());
        }

        // Window moved onto an active isolated output before batch end must not be refocused.
        {
            let mut st = world.lock().unwrap();
            st.monitors = Ok(sample_monitors());
            let mut moved_clients = sample_clients();
            moved_clients[0].monitor = 2; // 0x1001 moved onto AD-a1b2c3d4
            st.clients = Ok(moved_clients);
        }
        assert!(!ops.window_exists(&physical_win));
        ops.focus_window(&physical_win);
        assert!(world.lock().unwrap().focused_windows.is_empty());
    }

    #[test]
    fn overlapping_isolated_hyprland_batches_inherit_baseline_and_restore_user_desktop() {
        use desktop_core::{SessionOutput, enter_session_output_scope};

        let registry = hyprland::HyprlandOutputRegistry::with_remover(Arc::new(|_| Ok(())));
        registry.register("AD-a1b2c3d4");
        registry.register("AD-b9c8d7e6");

        let user_cursor = Point { x: 400.0, y: 300.0 };
        let world = Arc::new(Mutex::new(MockHyprlandWorld {
            cursor: user_cursor,
            active_window: Some("0x1001".into()),
            monitors: Ok(sample_monitors()),
            clients: Ok(sample_clients()),
            moved_cursors: Vec::new(),
            focused_windows: Vec::new(),
        }));
        let seat_lock = Arc::new(Mutex::new(()));
        let ops_a = make_mock_hyprland_ops(
            Arc::clone(&seat_lock),
            registry.snapshot_names_fn(),
            Arc::clone(&world),
        );
        let ops_b = make_mock_hyprland_ops(
            Arc::clone(&seat_lock),
            registry.snapshot_names_fn(),
            Arc::clone(&world),
        );

        let handle = new_batch_focus_handle();
        let stop = Arc::new(AtomicBool::new(false));
        let make_output = |name: &str, id: i64| SessionOutput {
            name: name.to_string(),
            monitor_id: Some(id),
            display_index: Some(0),
            workspace_id: Some(id + 1),
            workspace_name: Some((id + 1).to_string()),
            bounds: None,
        };

        // 1. Session A starts and captures the user's physical desktop (eDP-1: 400,300 & 0x1001).
        let guard_a = {
            let _scope = enter_session_output_scope(Some(make_output("AD-a1b2c3d4", 2)));
            let guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                ops_a as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            guard
        };

        // Session A performs a HID step moving global pointer/focus onto AD-a1b2c3d4.
        {
            let mut st = world.lock().unwrap();
            st.cursor = Point {
                x: 4000.0,
                y: 200.0,
            };
            st.active_window = Some("0x2001".into());
        }

        // 2. Overlapping Session B starts on AD-b9c8d7e6 while global focus is on AD-a1b2c3d4.
        //    Its raw capture is filtered to (None, None) and inherits A's baseline!
        let guard_b = {
            let _scope = enter_session_output_scope(Some(make_output("AD-b9c8d7e6", 3)));
            let guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                ops_b as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            guard
        };

        // Session B moves global focus onto AD-b9c8d7e6.
        {
            let mut st = world.lock().unwrap();
            st.cursor = Point {
                x: 6000.0,
                y: 250.0,
            };
            st.active_window = Some("0x3001".into());
        }

        // 3. Session A finishes first -> restores user's physical cursor and window.
        drop(guard_a);
        {
            let st = world.lock().unwrap();
            assert_eq!(st.cursor, user_cursor);
            assert_eq!(st.active_window.as_deref(), Some("0x1001"));
        }

        // 4. Session B runs another HID step on AD-b9c8d7e6 after A already finished.
        {
            let mut st = world.lock().unwrap();
            st.cursor = Point {
                x: 6100.0,
                y: 260.0,
            };
            st.active_window = Some("0x3001".into());
        }

        // 5. Session B finishes -> restores user's physical cursor and window (never AD-a1b2c3d4!).
        drop(guard_b);
        {
            let st = world.lock().unwrap();
            assert_eq!(st.cursor, user_cursor);
            assert_eq!(st.active_window.as_deref(), Some("0x1001"));
            assert_eq!(st.moved_cursors, vec![user_cursor, user_cursor]);
            assert_eq!(st.focused_windows, vec!["0x1001", "0x1001"]);
        }
    }

    #[test]
    fn capture_if_needed_inherits_missing_fields_from_earliest_saved_batch_by_id() {
        use desktop_core::{SessionOutput, enter_session_output_scope};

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
        let pt_a = Point { x: 10.0, y: 20.0 };
        let win_a = SavedFocusWindow::Hyprland("0xaaa1".into());
        let pt_b = Point { x: 30.0, y: 40.0 };
        let win_b = SavedFocusWindow::Hyprland("0xbbb2".into());
        let win_d = SavedFocusWindow::Hyprland("0xddd4".into());

        // Batch A (earliest id): cursor + window.
        let ops_a = FakeBatchFocusOps::new(
            Some(pt_a),
            Some(win_a.clone()),
            Some(SavedFocusWindow::Hyprland("0x9999".into())),
            vec![win_a.clone()],
        );
        let guard_a = {
            let _scope = enter_session_output_scope(Some(make_output("AD-first")));
            let g = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops_a) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            g
        };

        // Batch B (later id): different cursor + window.
        let ops_b = FakeBatchFocusOps::new(
            Some(pt_b),
            Some(win_b.clone()),
            Some(SavedFocusWindow::Hyprland("0x9999".into())),
            vec![win_b.clone()],
        );
        let guard_b = {
            let _scope = enter_session_output_scope(Some(make_output("AD-second")));
            let g = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops_b) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            g
        };

        // Batch C (unscoped): captures (None, None) -> must inherit (pt_a, win_a) from earliest A.
        let ops_c = FakeBatchFocusOps::new(
            None,
            None,
            Some(SavedFocusWindow::Hyprland("0x9999".into())),
            vec![win_a.clone(), win_b.clone()],
        );
        let guard_c = {
            let _scope = enter_session_output_scope(None);
            let g = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops_c) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            g
        };

        // Batch D: captures (None, Some(win_d)) -> inherits pt_a from A while preserving win_d.
        let ops_d = FakeBatchFocusOps::new(
            None,
            Some(win_d.clone()),
            Some(SavedFocusWindow::Hyprland("0x9999".into())),
            vec![win_a.clone(), win_d.clone()],
        );
        let guard_d = {
            let _scope = enter_session_output_scope(Some(make_output("AD-fourth")));
            let g = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops_d) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            g
        };

        // Batch E: captures (Some(pt_e), None) -> preserves pt_e while inheriting win_a from A.
        let pt_e = Point { x: 55.0, y: 66.0 };
        let ops_e = FakeBatchFocusOps::new(
            Some(pt_e),
            None,
            Some(SavedFocusWindow::Hyprland("0x9999".into())),
            vec![win_a.clone()],
        );
        let guard_e = {
            let _scope = enter_session_output_scope(Some(make_output("AD-fifth")));
            let g = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops_e) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            g
        };

        drop(guard_a);
        drop(guard_b);
        drop(guard_c);
        drop(guard_d);
        drop(guard_e);

        assert_eq!(
            ops_c.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt_a),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(win_a.clone()),
                FakeEvent::FocusWindow(win_a.clone()),
            ]
        );
        assert_eq!(
            ops_d.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt_a),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(win_d.clone()),
                FakeEvent::FocusWindow(win_d),
            ]
        );
        assert_eq!(
            ops_e.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt_e),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(win_a.clone()),
                FakeEvent::FocusWindow(win_a),
            ]
        );

        // Fallback across multiple saved batches: earliest saved batch has cursor only,
        // second-earliest has cursor + window -> third batch inherits cursor from #1 and
        // window from #2.
        let pt_1 = Point { x: 11.0, y: 12.0 };
        let pt_2 = Point { x: 21.0, y: 22.0 };
        let win_2 = SavedFocusWindow::Hyprland("0x2222".into());
        let ops_1 = FakeBatchFocusOps::new(Some(pt_1), None, None, vec![]);
        let ops_2 = FakeBatchFocusOps::new(
            Some(pt_2),
            Some(win_2.clone()),
            Some(SavedFocusWindow::Hyprland("0x9999".into())),
            vec![win_2.clone()],
        );
        let ops_3 = FakeBatchFocusOps::new(
            None,
            None,
            Some(SavedFocusWindow::Hyprland("0x9999".into())),
            vec![win_2.clone()],
        );
        let g1 = {
            let _scope = enter_session_output_scope(Some(make_output("AD-f1")));
            let g = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops_1) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            g
        };
        let g2 = {
            let _scope = enter_session_output_scope(Some(make_output("AD-f2")));
            let g = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops_2) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            g
        };
        let g3 = {
            let _scope = enter_session_output_scope(Some(make_output("AD-f3")));
            let g = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                Arc::clone(&ops_3) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle, FocusMode::Auto);
            g
        };
        drop(g1);
        drop(g2);
        drop(g3);
        assert_eq!(
            ops_3.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt_1),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(win_2.clone()),
                FakeEvent::FocusWindow(win_2),
            ]
        );
    }

    #[test]
    fn capture_if_needed_inherits_from_batch_waiting_on_restore_lock() {
        use desktop_core::{SessionOutput, enter_session_output_scope};
        use std::sync::Barrier;

        struct BlockingRestoreOps {
            inner: Arc<FakeBatchFocusOps>,
            seat_lock: Arc<Mutex<()>>,
            entering_restore: Option<Arc<Barrier>>,
        }

        impl BatchFocusOps for BlockingRestoreOps {
            fn capture(&self) -> CapturedFocusState {
                self.inner.capture()
            }

            fn restore_cursor(&self, point: Point) {
                self.inner.restore_cursor(point);
            }

            fn active_window(&self) -> Option<SavedFocusWindow> {
                self.inner.active_window()
            }

            fn window_exists(&self, window: &SavedFocusWindow) -> bool {
                self.inner.window_exists(window)
            }

            fn focus_window(&self, window: &SavedFocusWindow) {
                self.inner.focus_window(window);
            }

            fn settle_delay(&self) -> Duration {
                Duration::ZERO
            }

            fn run_with_restore_lock(&self, f: &mut dyn FnMut()) {
                if let Some(barrier) = self.entering_restore.as_ref() {
                    barrier.wait();
                }
                let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
                f();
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
        let a_captured = Arc::new(Barrier::new(2));
        let a_waiting_on_seat = Arc::new(Barrier::new(2));

        let pt_a = Point { x: 77.0, y: 88.0 };
        let win_a = SavedFocusWindow::Hyprland("0x1001".into());
        let ops_a_inner = FakeBatchFocusOps::new(
            Some(pt_a),
            Some(win_a.clone()),
            Some(SavedFocusWindow::Hyprland("0x2001".into())),
            vec![win_a.clone()],
        );
        let ops_a = Arc::new(BlockingRestoreOps {
            inner: Arc::clone(&ops_a_inner),
            seat_lock: Arc::clone(&seat_lock),
            entering_restore: Some(Arc::clone(&a_waiting_on_seat)),
        });

        let handle_a = handle.clone();
        let stop_a = Arc::clone(&stop);
        let a_captured_t = Arc::clone(&a_captured);
        let thread_a = std::thread::spawn(move || {
            let _scope = enter_session_output_scope(Some(make_output("AD-a")));
            let guard = begin_action_batch_with_ops(
                &handle_a,
                FocusMode::Auto,
                stop_a,
                ops_a as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            capture_if_needed(&handle_a, FocusMode::Auto);
            a_captured_t.wait();
            // Drop enters restore_captured_state, hits barrier, and blocks on seat_lock held by B.
            drop(guard);
        });

        let ops_b_inner = FakeBatchFocusOps::new(
            None,
            None,
            Some(SavedFocusWindow::Hyprland("0x3001".into())),
            vec![win_a.clone()],
        );
        let ops_b = Arc::new(BlockingRestoreOps {
            inner: Arc::clone(&ops_b_inner),
            seat_lock: Arc::clone(&seat_lock),
            entering_restore: None,
        });

        a_captured.wait();
        let guard_b = {
            let _scope = enter_session_output_scope(Some(make_output("AD-b")));
            let guard = begin_action_batch_with_ops(
                &handle,
                FocusMode::Auto,
                Arc::clone(&stop),
                ops_b as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            // Hold seat_lock so Batch A blocks in drop() before acquiring seat_lock.
            let _seat = seat_lock.lock().unwrap();
            a_waiting_on_seat.wait();
            // Batch B captures (None, None) while A is mid-drop waiting on seat_lock.
            capture_if_needed(&handle, FocusMode::Auto);
            guard
        };

        thread_a.join().unwrap();
        drop(guard_b);

        assert_eq!(
            ops_b_inner.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt_a),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(win_a.clone()),
                FakeEvent::FocusWindow(win_a),
            ]
        );
    }
}
