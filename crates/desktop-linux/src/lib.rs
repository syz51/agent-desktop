#![forbid(unsafe_code)]

pub mod atspi;
pub mod batch_focus;
pub mod hyprland;
pub mod image_encode;
pub mod session;
pub(crate) mod subprocess;
pub mod wayland;
pub mod x11;
pub mod xdg;
pub mod xvfb;

use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use desktop_core::{
    ActionBatchGuard, AnnotateBox, FastFindResult, PlatformBackend, RawFrame, RawScreenshot,
    ResolvedRef, SessionOutput, StepExecInfo, VisualSample, current_session_output,
};
use desktop_proto::{
    AppInfo, ClickMode, DisplayInfo, ElementAction, ErrorCode, FindParams, FocusMode, ImageFormat,
    KeyCode, KeyCombo, Modifiers, MouseButton, PermissionsStatus, Point, ReadTextMode,
    ReadTextResult, Rect, RpcError, ScreenState, ScreenshotTarget, ScrollDirection, Snapshot,
    SnapshotParams, TextMethod, WindowInfo,
};

use crate::atspi::{AtSpiSnapshotResult, LinuxRefStore};
use crate::batch_focus::{
    BatchFocusHandle, BatchFocusOps, BatchFocusPlatform, HyprlandBatchFocusOps, X11BatchFocusOps,
    begin_action_batch_with_ops, capture_if_needed, new_batch_focus_handle,
    select_batch_focus_platform,
};
use crate::session::{SessionKind, command_exists, detect_session, local_host_name};
use crate::subprocess::{
    ChildReaper, DEFAULT_MAX_OUTPUT_BYTES, OutputMode, SubprocessError, run_command_with_timeout,
    spawn_with_etxtbsy_retry, timeout_rpc_error,
};
use crate::x11::X11Session;
use crate::xvfb::{ManagedXvfb, XvfbConfig};

/// Zenity's `--timeout` duration (seconds), matching macOS `CONFIRM_PILL_TIMEOUT` (120s).
const ZENITY_CONFIRM_TIMEOUT_SECS: u64 = 120;

/// Wall-clock subprocess timeout slightly longer than `--timeout` so zenity normally exits with
/// code 5 first, while a wedged zenity process is still killed and reaped cleanly.
const ZENITY_SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(ZENITY_CONFIRM_TIMEOUT_SECS + 5);

/// Brief abortable settle delay after raising/focusing an unfocused target window before
/// refreshing live AT-SPI2 bounds and dispatching pointer/keyboard fallback input.
const REF_FOCUS_SETTLE_DELAY: Duration = Duration::from_millis(40);

/// Brief abortable settle delay after spawning a newly launched application process.
const OPEN_APP_SETTLE_DELAY: Duration = Duration::from_millis(120);

/// Abortable settle delay after clicking a target element to focus it before HID text entry.
const HID_CLICK_FOCUS_SETTLE: Duration = Duration::from_millis(30);

/// Abortable settle delay after `Ctrl+A` before replacing text via HID input.
const HID_SELECT_ALL_SETTLE: Duration = Duration::from_millis(15);

/// Configuration for starting [`LinuxBackend`].
#[derive(Debug, Clone, Default)]
pub struct LinuxConfig {
    /// Explicit X11 display override (e.g. `":0"` or `":99"`).
    pub display: Option<String>,
    /// Launch a private daemon-owned headless `Xvfb` display (24/7 server/VPS mode).
    pub xvfb: bool,
    /// Virtual screen geometry when `xvfb` is true.
    pub xvfb_config: XvfbConfig,
}

/// Pure-Rust Linux implementation of [`PlatformBackend`].
///
/// Supports:
/// - Interactive X11 sessions (`x11rb` RandR + EWMH + ZPixmap + XTest)
/// - Managed 24/7 headless `Xvfb` sessions (`desktopd --xvfb`, secured with `0600` Xauthority)
/// - Semantic accessibility & zero-focus actions via AT-SPI2 over D-Bus (`zbus`)
/// - Wayland sessions via `grim` / XDG Screenshot portal + `wl-clipboard` / `ydotool` / `wtype`
pub struct LinuxBackend {
    session: SessionKind,
    /// Persistent X11 connection (dropped before `managed_xvfb` shuts down its child process).
    /// Keeping a connection open avoids triggering X11 server reset on servers without `-noreset`
    /// (such as `xvfb-run` or minimal headless sessions with no other clients).
    x11_session: Arc<Mutex<Option<X11Session>>>,
    managed_xvfb: Option<ManagedXvfb>,
    /// RAII registry of dynamically created Hyprland headless outputs (removed on Drop).
    hypr_outputs: hyprland::HyprlandOutputRegistry,
    /// Serializes physical seat HID operations across concurrent isolated Hyprland sessions
    /// without blocking semantic AT-SPI2 or capture calls.
    seat_lock: Arc<Mutex<()>>,
    stop_flag: Arc<AtomicBool>,
    batch_focus: BatchFocusHandle,
    refs: LinuxRefStore,
    reaper: ChildReaper,
}

struct OpenAppHooks<FWindows, FFocus, FExists, FSpawn, FSettle> {
    list_windows: FWindows,
    focus_window: FFocus,
    exists: FExists,
    spawn: FSpawn,
    settle: FSettle,
}

struct PointerGuardHooks<FOutputBounds, FMonitors> {
    output_bounds: FOutputBounds,
    monitors: FMonitors,
}

struct IsolatedKeyboardFocusHooks<FWindows, FGlobalFocused, FFocus, FSettle, FExcludedActive> {
    list_output_windows: FWindows,
    global_focused_window_id: FGlobalFocused,
    focus_window_on_output: FFocus,
    settle: FSettle,
    active_window_excluded_output: FExcludedActive,
}

struct MoveWindowHooks<FForOutput, FExcluding, FX11> {
    move_on_output: FForOutput,
    move_excluding: FExcluding,
    x11_move: FX11,
}

struct ReadTextRequest<'a> {
    ref_id: Option<&'a str>,
    window_id: Option<u32>,
    mode: ReadTextMode,
    redact_passwords: bool,
}

struct ReadTextHooks<FClipboard, FRefText, FWindows, FFocusedWindow, FWindowText> {
    read_clipboard: FClipboard,
    read_ref_text: FRefText,
    list_windows: FWindows,
    focused_window: FFocusedWindow,
    read_window_text: FWindowText,
}

impl LinuxBackend {
    /// Connect to an existing X11/Wayland session or launch a managed headless `Xvfb` server.
    pub fn connect(config: LinuxConfig) -> Result<Self, RpcError> {
        Self::connect_with(
            config,
            detect_session,
            hyprland::is_hyprland,
            hyprland::sweep_orphaned_headless_outputs,
        )
    }

    fn connect_with<FDetect, FIsHypr, FSweep>(
        config: LinuxConfig,
        detect: FDetect,
        is_hyprland: FIsHypr,
        sweep_orphans: FSweep,
    ) -> Result<Self, RpcError>
    where
        FDetect: FnOnce(Option<&str>) -> Option<SessionKind>,
        FIsHypr: FnOnce() -> bool,
        FSweep: FnOnce() -> Result<Vec<String>, RpcError>,
    {
        let (session, managed_xvfb) = if config.xvfb {
            let xvfb = ManagedXvfb::start(&config.xvfb_config)?;
            let display = xvfb.display().to_string();
            (SessionKind::HeadlessXvfb { display }, Some(xvfb))
        } else if let Some(detected) = detect(config.display.as_deref()) {
            (detected, None)
        } else {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                "no DISPLAY or WAYLAND_DISPLAY found in environment",
                "Run inside a graphical session, pass --display :0, or start headless with `desktopd --xvfb`.",
            ));
        };

        // Verify X11 connectivity up-front when running in X11 or Xvfb mode, and keep the
        // session alive so the X server never sees a 1 -> 0 client drop between calls.
        let initial_x11 = if let Some(dpy) = session.x11_display()
            && !session.is_wayland()
        {
            let cookie = managed_xvfb.as_ref().map(|x| x.cookie().as_slice());
            Some(X11Session::connect(dpy, cookie)?)
        } else {
            None
        };

        // Best-effort cleanup of orphaned daemon-created AD-* headless outputs left behind if a
        // previous desktopd process exited ungracefully (SIGKILL, OOM kill, crash).
        if session.is_wayland() && is_hyprland() {
            match sweep_orphans() {
                Ok(removed) if !removed.is_empty() => {
                    tracing::info!(
                        count = removed.len(),
                        outputs = ?removed,
                        "swept orphaned Hyprland headless outputs on startup"
                    );
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "best-effort startup sweep of orphaned Hyprland headless outputs failed"
                    );
                }
            }
        }

        tracing::info!(session = ?session, "initialized LinuxBackend");
        Ok(Self {
            session,
            x11_session: Arc::new(Mutex::new(initial_x11)),
            managed_xvfb,
            hypr_outputs: hyprland::HyprlandOutputRegistry::new(),
            seat_lock: Arc::new(Mutex::new(())),
            stop_flag: Arc::new(AtomicBool::new(false)),
            batch_focus: new_batch_focus_handle(),
            refs: LinuxRefStore::new(),
            reaper: ChildReaper::new(),
        })
    }

    fn begin_action_batch_for(
        &self,
        focus_mode: FocusMode,
        is_hyprland: bool,
    ) -> Option<Box<dyn ActionBatchGuard>> {
        let ops: Arc<dyn BatchFocusOps> =
            match select_batch_focus_platform(&self.session, focus_mode, is_hyprland)? {
                BatchFocusPlatform::X11 => {
                    let display = self.session.x11_display()?.to_string();
                    Arc::new(X11BatchFocusOps::new(
                        display,
                        Arc::clone(&self.x11_session),
                    ))
                }
                BatchFocusPlatform::Hyprland => Arc::new(HyprlandBatchFocusOps::new(
                    Arc::clone(&self.seat_lock),
                    self.hypr_outputs.snapshot_names_fn(),
                )),
            };
        begin_action_batch_with_ops(
            &self.batch_focus,
            focus_mode,
            Arc::clone(&self.stop_flag),
            ops,
        )
    }

    fn capture_batch_focus_if_needed(&self, focus_mode: FocusMode) {
        capture_if_needed(&self.batch_focus, focus_mode);
    }

    #[must_use]
    pub fn session_kind(&self) -> &SessionKind {
        &self.session
    }

    fn xauth_cookie(&self) -> Option<&[u8]> {
        self.managed_xvfb.as_ref().map(|x| x.cookie().as_slice())
    }

    fn xauth_path(&self) -> Option<&Path> {
        self.managed_xvfb.as_ref().map(ManagedXvfb::xauth_path)
    }

    fn ensure_hid_allowed_in_focus_mode(
        &self,
        op: &str,
        focus_mode: FocusMode,
    ) -> Result<(), RpcError> {
        ensure_hid_allowed_in_focus_mode(&self.session, op, focus_mode)
    }

    fn global_focused_window_id_with<FX11, FHypr>(
        &self,
        is_hyprland: bool,
        x11_active: FX11,
        hypr_global_focused: FHypr,
    ) -> Option<u32>
    where
        FX11: FnOnce() -> Option<u32>,
        FHypr: FnOnce() -> Option<u32>,
    {
        if !self.session.is_wayland() {
            return x11_active();
        }
        if is_hyprland {
            // Always query true global Hyprland focus (never the per-output fallback window
            // from `focused_window_for_output`) so `focus_target_window_if_needed` raises and
            // focuses unfocused windows on an isolated output before ref HID fallback or submit.
            return hypr_global_focused();
        }
        x11_active()
    }

    fn focused_window_id(&self) -> Option<u32> {
        self.global_focused_window_id_with(
            hyprland::is_hyprland(),
            || {
                self.with_x11_read(|conn, _| Ok(conn.active_window_id()))
                    .ok()
                    .flatten()
            },
            hyprland::focused_window_id,
        )
    }

    fn focused_window_with<FForOutput, FExcluding, FX11>(
        &self,
        is_hyprland: bool,
        focused_for_output: FForOutput,
        focused_excluding: FExcluding,
        x11_focused: FX11,
    ) -> Result<Option<WindowInfo>, RpcError>
    where
        FForOutput: FnOnce(&SessionOutput) -> Result<Option<WindowInfo>, RpcError>,
        FExcluding: FnOnce(&HashSet<String>) -> Result<Option<WindowInfo>, RpcError>,
        FX11: FnOnce() -> Result<Option<WindowInfo>, RpcError>,
    {
        if !self.session.is_wayland() {
            return x11_focused();
        }
        if is_hyprland {
            if let Some(out) = current_session_output() {
                return focused_for_output(&out);
            }
            let excluded = self.hypr_outputs.snapshot_names();
            return focused_excluding(&excluded);
        }
        if let Ok(focused) = x11_focused() {
            return Ok(focused);
        }
        Ok(None)
    }

    fn focused_window(&self) -> Result<Option<WindowInfo>, RpcError> {
        self.focused_window_with(
            hyprland::is_hyprland(),
            hyprland::focused_window_for_output,
            hyprland::focused_window_excluding,
            || self.with_x11_read(|conn, _| conn.focused_window()),
        )
    }

    fn focus_window_unlocked_with<FForOutput, FExcluding, FX11>(
        &self,
        window_id: u32,
        is_hyprland: bool,
        focus_on_output: FForOutput,
        focus_excluding: FExcluding,
        x11_focus: FX11,
    ) -> Result<WindowInfo, RpcError>
    where
        FForOutput: FnOnce(u32, &SessionOutput) -> Result<WindowInfo, RpcError>,
        FExcluding: FnOnce(u32, &HashSet<String>) -> Result<WindowInfo, RpcError>,
        FX11: FnOnce(u32) -> Result<WindowInfo, RpcError>,
    {
        if self.session.is_wayland() && is_hyprland {
            if let Some(out) = current_session_output() {
                return focus_on_output(window_id, &out);
            }
            let excluded = self.hypr_outputs.snapshot_names();
            return focus_excluding(window_id, &excluded);
        }
        x11_focus(window_id)
    }

    fn focus_window_unlocked(&self, window_id: u32) -> Result<WindowInfo, RpcError> {
        self.focus_window_unlocked_with(
            window_id,
            hyprland::is_hyprland(),
            hyprland::focus_window_on_output,
            hyprland::focus_window_excluding,
            |wid| self.with_x11_action(|conn, _| conn.focus_window(wid)),
        )
    }

    fn confine_isolated_point_with<FBounds, FMonitors>(
        &self,
        op: &str,
        point: Point,
        is_hyprland: bool,
        hooks: PointerGuardHooks<FBounds, FMonitors>,
    ) -> Result<Point, RpcError>
    where
        FBounds: FnOnce(&SessionOutput) -> Result<Rect, RpcError>,
        FMonitors: FnOnce() -> Result<Vec<hyprland::HyprMonitor>, RpcError>,
    {
        if !(self.session.is_wayland() && is_hyprland) {
            return Ok(point);
        }
        if let Some(out) = current_session_output() {
            let bounds = (hooks.output_bounds)(&out)?;
            return hyprland::confine_point_to_output_bounds(op, point, &out, bounds);
        }
        let excluded = self.hypr_outputs.snapshot_names();
        if excluded.is_empty() {
            return Ok(point);
        }
        let mons = (hooks.monitors)()?;
        hyprland::reject_point_on_excluded_monitors(op, point, &mons, &excluded)
    }

    fn confine_isolated_point_pair_with<FBounds, FMonitors>(
        &self,
        op_a: &str,
        a: Point,
        op_b: &str,
        b: Point,
        is_hyprland: bool,
        hooks: PointerGuardHooks<FBounds, FMonitors>,
    ) -> Result<(Point, Point), RpcError>
    where
        FBounds: FnOnce(&SessionOutput) -> Result<Rect, RpcError>,
        FMonitors: FnOnce() -> Result<Vec<hyprland::HyprMonitor>, RpcError>,
    {
        if !(self.session.is_wayland() && is_hyprland) {
            return Ok((a, b));
        }
        if let Some(out) = current_session_output() {
            let bounds = (hooks.output_bounds)(&out)?;
            let a = hyprland::confine_point_to_output_bounds(op_a, a, &out, bounds)?;
            let b = hyprland::confine_point_to_output_bounds(op_b, b, &out, bounds)?;
            return Ok((a, b));
        }
        let excluded = self.hypr_outputs.snapshot_names();
        if excluded.is_empty() {
            return Ok((a, b));
        }
        let mons = (hooks.monitors)()?;
        let a = hyprland::reject_point_on_excluded_monitors(op_a, a, &mons, &excluded)?;
        let b = hyprland::reject_point_on_excluded_monitors(op_b, b, &mons, &excluded)?;
        Ok((a, b))
    }

    fn ensure_isolated_keyboard_focus_with<
        FWindows,
        FGlobalFocused,
        FFocus,
        FSettle,
        FExcludedActive,
    >(
        &self,
        op: &str,
        focus_mode: FocusMode,
        is_hyprland: bool,
        hooks: IsolatedKeyboardFocusHooks<
            FWindows,
            FGlobalFocused,
            FFocus,
            FSettle,
            FExcludedActive,
        >,
    ) -> Result<(), RpcError>
    where
        FWindows: FnOnce(&SessionOutput) -> Result<Vec<WindowInfo>, RpcError>,
        FGlobalFocused: FnOnce() -> Option<u32>,
        FFocus: FnOnce(u32, &SessionOutput) -> Result<WindowInfo, RpcError>,
        FSettle: FnOnce(Duration) -> Result<(), RpcError>,
        FExcludedActive: FnOnce(&HashSet<String>) -> Result<Option<String>, RpcError>,
    {
        if !(self.session.is_wayland() && is_hyprland) {
            return Ok(());
        }
        let Some(out) = current_session_output() else {
            let excluded = self.hypr_outputs.snapshot_names();
            if excluded.is_empty() {
                return Ok(());
            }
            check_stop_flag(&self.stop_flag)?;
            if let Some(output_name) = (hooks.active_window_excluded_output)(&excluded)? {
                return Err(RpcError::with_next(
                    ErrorCode::RequiresFocus,
                    format!(
                        "cannot dispatch unscoped {op} while Hyprland's globally active window is on active isolated output {output_name:?}"
                    ),
                    "Focus a non-isolated window first with focus_window (from list_windows), or pass an @eN ref to target a specific control.",
                ));
            }
            return Ok(());
        };
        check_stop_flag(&self.stop_flag)?;
        let wins = (hooks.list_output_windows)(&out)?;
        let Some(target) = hyprland::select_focused_window_on_output(&wins) else {
            return Err(RpcError::with_next(
                ErrorCode::NotFound,
                format!("no window is open on session output {:?}", out.name),
                "Launch an application in this isolated session with act(open_app) or call list_windows.",
            ));
        };
        let global_focused = (hooks.global_focused_window_id)();
        if global_focused.is_some_and(|fid| wins.iter().any(|w| w.id == fid)) {
            return Ok(());
        }
        self.capture_batch_focus_if_needed(focus_mode);
        (hooks.focus_window_on_output)(target.id, &out)?;
        (hooks.settle)(REF_FOCUS_SETTLE_DELAY)?;
        check_stop_flag(&self.stop_flag)
    }

    fn click_point_with<FBounds, FMonitors, FDispatch>(
        &self,
        point: Point,
        focus_mode: FocusMode,
        is_hyprland: bool,
        pointer_hooks: PointerGuardHooks<FBounds, FMonitors>,
        dispatch: FDispatch,
    ) -> Result<StepExecInfo, RpcError>
    where
        FBounds: FnOnce(&SessionOutput) -> Result<Rect, RpcError>,
        FMonitors: FnOnce() -> Result<Vec<hyprland::HyprMonitor>, RpcError>,
        FDispatch: FnOnce(Point) -> Result<StepExecInfo, RpcError>,
    {
        self.ensure_hid_allowed_in_focus_mode("click", focus_mode)?;
        check_stop_flag(&self.stop_flag)?;
        let point = self.confine_isolated_point_with("click", point, is_hyprland, pointer_hooks)?;
        self.capture_batch_focus_if_needed(focus_mode);
        dispatch(point)
    }

    fn hover_point_with<FBounds, FMonitors, FDispatch>(
        &self,
        point: Point,
        focus_mode: FocusMode,
        is_hyprland: bool,
        pointer_hooks: PointerGuardHooks<FBounds, FMonitors>,
        dispatch: FDispatch,
    ) -> Result<StepExecInfo, RpcError>
    where
        FBounds: FnOnce(&SessionOutput) -> Result<Rect, RpcError>,
        FMonitors: FnOnce() -> Result<Vec<hyprland::HyprMonitor>, RpcError>,
        FDispatch: FnOnce(Point) -> Result<StepExecInfo, RpcError>,
    {
        self.ensure_hid_allowed_in_focus_mode("hover", focus_mode)?;
        check_stop_flag(&self.stop_flag)?;
        let point = self.confine_isolated_point_with("hover", point, is_hyprland, pointer_hooks)?;
        self.capture_batch_focus_if_needed(focus_mode);
        dispatch(point)
    }

    fn drag_with<FBounds, FMonitors, FDispatch>(
        &self,
        from: Point,
        to: Point,
        focus_mode: FocusMode,
        is_hyprland: bool,
        pointer_hooks: PointerGuardHooks<FBounds, FMonitors>,
        dispatch: FDispatch,
    ) -> Result<StepExecInfo, RpcError>
    where
        FBounds: FnOnce(&SessionOutput) -> Result<Rect, RpcError>,
        FMonitors: FnOnce() -> Result<Vec<hyprland::HyprMonitor>, RpcError>,
        FDispatch: FnOnce(Point, Point) -> Result<StepExecInfo, RpcError>,
    {
        self.ensure_hid_allowed_in_focus_mode("drag", focus_mode)?;
        check_stop_flag(&self.stop_flag)?;
        let (from, to) = self.confine_isolated_point_pair_with(
            "drag (from)",
            from,
            "drag (to)",
            to,
            is_hyprland,
            pointer_hooks,
        )?;
        self.capture_batch_focus_if_needed(focus_mode);
        dispatch(from, to)
    }

    fn scroll_with<FBounds, FMonitors, FDispatch>(
        &self,
        point: Point,
        focus_mode: FocusMode,
        is_hyprland: bool,
        pointer_hooks: PointerGuardHooks<FBounds, FMonitors>,
        dispatch: FDispatch,
    ) -> Result<StepExecInfo, RpcError>
    where
        FBounds: FnOnce(&SessionOutput) -> Result<Rect, RpcError>,
        FMonitors: FnOnce() -> Result<Vec<hyprland::HyprMonitor>, RpcError>,
        FDispatch: FnOnce(Point) -> Result<StepExecInfo, RpcError>,
    {
        self.ensure_hid_allowed_in_focus_mode("scroll", focus_mode)?;
        check_stop_flag(&self.stop_flag)?;
        let point =
            self.confine_isolated_point_with("scroll", point, is_hyprland, pointer_hooks)?;
        self.capture_batch_focus_if_needed(focus_mode);
        dispatch(point)
    }

    fn click_point_unlocked(
        &self,
        point: Point,
        button: MouseButton,
        count: u8,
        mods: Modifiers,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.click_point_with(
            point,
            focus_mode,
            hyprland::is_hyprland(),
            PointerGuardHooks {
                output_bounds: hyprland::output_logical_bounds,
                monitors: hyprland::monitors,
            },
            |pt| {
                if self.session.is_wayland() {
                    return wayland::wayland_click_point(&self.stop_flag, pt, button, count, mods);
                }
                self.with_x11_action(|conn, _| {
                    conn.click_point(&self.stop_flag, pt, button, count, mods)
                })
            },
        )
    }

    fn scroll_unlocked(
        &self,
        point: Point,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.scroll_with(
            point,
            focus_mode,
            hyprland::is_hyprland(),
            PointerGuardHooks {
                output_bounds: hyprland::output_logical_bounds,
                monitors: hyprland::monitors,
            },
            |pt| {
                if self.session.is_wayland() {
                    return wayland::wayland_scroll(&self.stop_flag, pt, direction, amount);
                }
                self.with_x11_action(|conn, _| conn.scroll(&self.stop_flag, pt, direction, amount))
            },
        )
    }

    fn require_x11_display(&self) -> Result<&str, RpcError> {
        self.session.x11_display().ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::BackendError,
                "no X11/XWayland DISPLAY is active in this Wayland session",
                "Enable XWayland, use AT-SPI2 semantic actions, or run `desktopd --xvfb`.",
            )
        })
    }

    /// Run an idempotent X11 query on the persistent connection, proactively reconnecting if the
    /// cached connection has died (even for queries that would otherwise mask I/O errors) and
    /// retrying once if it drops mid-call.
    fn with_x11_read<T>(
        &self,
        mut op: impl FnMut(&X11Session, &str) -> Result<T, RpcError>,
    ) -> Result<T, RpcError> {
        let dpy = self.require_x11_display()?;
        let cookie = self.xauth_cookie();
        run_cached_read(
            &self.x11_session,
            || X11Session::connect(dpy, cookie),
            X11Session::is_alive,
            |conn| op(conn, dpy),
        )
    }

    /// Run a mutating X11 action on the persistent connection without retrying side effects.
    /// Proactively replaces a dead cached connection before running the action, and clears the
    /// cache if the connection dies during the call so the next call reconnects.
    fn with_x11_action<T>(
        &self,
        op: impl FnOnce(&X11Session, &str) -> Result<T, RpcError>,
    ) -> Result<T, RpcError> {
        let dpy = self.require_x11_display()?;
        let cookie = self.xauth_cookie();
        run_cached_action(
            &self.x11_session,
            || X11Session::connect(dpy, cookie),
            X11Session::is_alive,
            |conn| op(conn, dpy),
        )
    }

    fn launch_env_display(&self) -> Option<&str> {
        self.session.x11_display()
    }

    fn spawn_detached(&self, mut cmd: Command) -> std::io::Result<u32> {
        if let Some(dpy) = self.launch_env_display() {
            cmd.env("DISPLAY", dpy);
        }
        if let Some(auth) = self.xauth_path() {
            cmd.env("XAUTHORITY", auth);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let child = spawn_with_etxtbsy_retry(&mut cmd)?;
        let pid = child.id();
        self.reaper.register(child);
        Ok(pid)
    }

    fn open_app_with<'a, FWindows, FFocus, FExists, FSpawn, FSettle>(
        &self,
        app: &'a str,
        focus_mode: FocusMode,
        hooks: OpenAppHooks<FWindows, FFocus, FExists, FSpawn, FSettle>,
    ) -> Result<AppInfo, RpcError>
    where
        FWindows: FnOnce(&'a str) -> Result<Vec<WindowInfo>, RpcError>,
        FFocus: FnOnce(u32) -> Result<WindowInfo, RpcError>,
        FExists: FnMut(&str) -> bool,
        FSpawn: FnOnce(Command) -> std::io::Result<u32>,
        FSettle: FnOnce(Duration) -> Result<(), RpcError>,
    {
        let trimmed = app.trim();
        if trimmed.is_empty() {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                "app name cannot be empty",
            ));
        }
        // If a window for this app already exists, only raise/focus it in Foreground mode.
        if let Ok(wins) = (hooks.list_windows)(trimmed)
            && let Some(first) = wins.first()
        {
            if focus_mode == FocusMode::Foreground {
                let _ = (hooks.focus_window)(first.id);
            }
            return Ok(first.app.clone());
        }

        if focus_mode == FocusMode::Background
            && !matches!(self.session, SessionKind::HeadlessXvfb { .. })
        {
            return Err(RpcError::with_next(
                ErrorCode::RequiresFocus,
                format!(
                    "launching new app {trimmed:?} on an interactive Linux session may steal foreground focus"
                ),
                "Use focus_mode=\"auto\" or \"foreground\", or run desktopd with --xvfb.",
            ));
        }

        let cmd = build_open_app_command(trimmed, hooks.exists)?;
        check_stop_flag(&self.stop_flag)?;
        self.capture_batch_focus_if_needed(focus_mode);
        let pid = (hooks.spawn)(cmd).map_err(|e| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("failed to launch {trimmed:?}: {e}"),
            )
        })?;

        (hooks.settle)(OPEN_APP_SETTLE_DELAY)?;
        Ok(AppInfo {
            name: trimmed.to_string(),
            bundle_id: Some(trimmed.to_string()),
            pid: Some(pid),
            path: None,
            running: true,
        })
    }

    fn key_with_isolated_focus<
        FWindows,
        FGlobalFocused,
        FFocus,
        FSettle,
        FExcludedActive,
        FDispatch,
    >(
        &self,
        focus_mode: FocusMode,
        is_hyprland: bool,
        hooks: IsolatedKeyboardFocusHooks<
            FWindows,
            FGlobalFocused,
            FFocus,
            FSettle,
            FExcludedActive,
        >,
        dispatch: FDispatch,
    ) -> Result<StepExecInfo, RpcError>
    where
        FWindows: FnOnce(&SessionOutput) -> Result<Vec<WindowInfo>, RpcError>,
        FGlobalFocused: FnOnce() -> Option<u32>,
        FFocus: FnOnce(u32, &SessionOutput) -> Result<WindowInfo, RpcError>,
        FSettle: FnOnce(Duration) -> Result<(), RpcError>,
        FExcludedActive: FnOnce(&HashSet<String>) -> Result<Option<String>, RpcError>,
        FDispatch: FnOnce() -> Result<StepExecInfo, RpcError>,
    {
        let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_hid_allowed_in_focus_mode("key", focus_mode)?;
        self.ensure_isolated_keyboard_focus_with("key", focus_mode, is_hyprland, hooks)?;
        self.capture_batch_focus_if_needed(focus_mode);
        dispatch()
    }

    #[cfg(test)]
    fn key_with<FDispatch>(
        &self,
        focus_mode: FocusMode,
        dispatch: FDispatch,
    ) -> Result<StepExecInfo, RpcError>
    where
        FDispatch: FnOnce() -> Result<StepExecInfo, RpcError>,
    {
        self.key_with_isolated_focus(
            focus_mode,
            false,
            IsolatedKeyboardFocusHooks {
                list_output_windows: |_: &SessionOutput| Ok(Vec::new()),
                global_focused_window_id: || None,
                focus_window_on_output: |_: u32, _: &SessionOutput| {
                    unreachable!("non-Hyprland test helper")
                },
                settle: |_| Ok(()),
                active_window_excluded_output: |_: &HashSet<String>| Ok(None),
            },
            dispatch,
        )
    }

    fn run_set_text_submit_with<FBounds, FMonitors, FRun>(
        &self,
        focus_bounds: Rect,
        focus_mode: FocusMode,
        is_hyprland: bool,
        pointer_hooks: PointerGuardHooks<FBounds, FMonitors>,
        run: FRun,
    ) -> Result<(), RpcError>
    where
        FBounds: FnOnce(&SessionOutput) -> Result<Rect, RpcError>,
        FMonitors: FnOnce() -> Result<Vec<hyprland::HyprMonitor>, RpcError>,
        FRun: FnOnce(Point) -> Result<(), RpcError>,
    {
        let click_pt = self.confine_isolated_point_with(
            "set_text",
            focus_bounds.center(),
            is_hyprland,
            pointer_hooks,
        )?;
        self.capture_batch_focus_if_needed(focus_mode);
        run(click_pt)
    }

    fn run_set_text_hid_with<
        FWindows,
        FGlobalFocused,
        FFocus,
        FSettle,
        FExcludedActive,
        FBounds,
        FMonitors,
        FRun,
    >(
        &self,
        focus_bounds: Option<Rect>,
        focus_mode: FocusMode,
        is_hyprland: bool,
        kb_hooks: IsolatedKeyboardFocusHooks<
            FWindows,
            FGlobalFocused,
            FFocus,
            FSettle,
            FExcludedActive,
        >,
        pointer_hooks: PointerGuardHooks<FBounds, FMonitors>,
        run: FRun,
    ) -> Result<StepExecInfo, RpcError>
    where
        FWindows: FnOnce(&SessionOutput) -> Result<Vec<WindowInfo>, RpcError>,
        FGlobalFocused: FnOnce() -> Option<u32>,
        FFocus: FnOnce(u32, &SessionOutput) -> Result<WindowInfo, RpcError>,
        FSettle: FnOnce(Duration) -> Result<(), RpcError>,
        FExcludedActive: FnOnce(&HashSet<String>) -> Result<Option<String>, RpcError>,
        FBounds: FnOnce(&SessionOutput) -> Result<Rect, RpcError>,
        FMonitors: FnOnce() -> Result<Vec<hyprland::HyprMonitor>, RpcError>,
        FRun: FnOnce(Option<Point>) -> Result<StepExecInfo, RpcError>,
    {
        if focus_bounds.is_none() {
            self.ensure_isolated_keyboard_focus_with(
                "set_text",
                focus_mode,
                is_hyprland,
                kb_hooks,
            )?;
        }
        let confined_click_pt = match focus_bounds {
            Some(bounds) => Some(self.confine_isolated_point_with(
                "set_text",
                bounds.center(),
                is_hyprland,
                pointer_hooks,
            )?),
            None => None,
        };
        self.capture_batch_focus_if_needed(focus_mode);
        run(confined_click_pt)
    }

    fn open_url_with(&self, launcher: &str, url: &str, background: bool) -> Result<(), RpcError> {
        let trimmed = desktop_proto::validate_open_url(url)?;
        if self.session.is_wayland()
            && hyprland::is_hyprland()
            && let Some(out) = current_session_output()
        {
            if !command_exists(launcher) {
                return Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    format!("{launcher} not found on PATH"),
                    "Install xdg-utils or launch a browser explicitly with open_app.",
                ));
            }
            hyprland::launch_on_output_workspace(&out, launcher, &[trimmed])?;
            return Ok(());
        }
        ensure_open_url_allowed_in_focus_mode(&self.session, background)?;
        if !command_exists(launcher) {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("{launcher} not found on PATH"),
                "Install xdg-utils or launch a browser explicitly with open_app.",
            ));
        }
        let mut cmd = Command::new(launcher);
        cmd.arg(trimmed);
        self.spawn_detached(cmd).map_err(|e| {
            RpcError::with_next(
                ErrorCode::BackendError,
                format!("failed to spawn {launcher}: {e}"),
                "Ensure xdg-open and a default browser are installed.",
            )
        })?;
        Ok(())
    }
}

pub(crate) fn run_cached_read<S, T>(
    cache: &Mutex<Option<S>>,
    mut connect: impl FnMut() -> Result<S, RpcError>,
    is_alive: impl Fn(&S) -> bool,
    mut op: impl FnMut(&S) -> Result<T, RpcError>,
) -> Result<T, RpcError> {
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|conn| !is_alive(conn)) {
        *guard = None;
    }
    let had_cached = guard.is_some();
    if guard.is_none() {
        *guard = Some(connect()?);
    }
    let (first_err, dead) = {
        let conn = guard.as_ref().expect("cached session initialized above");
        match op(conn) {
            Ok(val) => return Ok(val),
            Err(err) => (err, !is_alive(conn)),
        }
    };
    if !dead {
        return Err(first_err);
    }

    *guard = None;
    if !had_cached {
        return Err(first_err);
    }
    let fresh = match connect() {
        Ok(conn) => conn,
        Err(_) => return Err(first_err),
    };
    let result = op(&fresh);
    if result.is_ok() || is_alive(&fresh) {
        *guard = Some(fresh);
    }
    result
}

pub(crate) fn run_cached_action<S, T>(
    cache: &Mutex<Option<S>>,
    mut connect: impl FnMut() -> Result<S, RpcError>,
    is_alive: impl Fn(&S) -> bool,
    op: impl FnOnce(&S) -> Result<T, RpcError>,
) -> Result<T, RpcError> {
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|conn| !is_alive(conn)) {
        *guard = None;
    }
    if guard.is_none() {
        *guard = Some(connect()?);
    }
    let result = {
        let conn = guard.as_ref().expect("cached session initialized above");
        op(conn)
    };
    if result.is_err() && guard.as_ref().is_some_and(|conn| !is_alive(conn)) {
        *guard = None;
    }
    result
}

pub(crate) fn app_at_point_in_windows(windows: &[WindowInfo], point: Point) -> Option<AppInfo> {
    windows
        .iter()
        .find(|w| w.on_screen && !w.minimized && w.bounds.contains(point))
        .map(|w| w.app.clone())
}

fn select_target_window<'a>(
    wins: &'a [WindowInfo],
    window_id: Option<u32>,
    app: Option<&str>,
    root_ref_window_id: Option<u32>,
) -> Option<&'a WindowInfo> {
    if let Some(wid) = window_id {
        return wins.iter().find(|w| w.id == wid);
    }
    if let Some(q) = app {
        return desktop_proto::best_matching_window(wins, q).or_else(|| {
            let mut best: Option<(desktop_proto::AppMatchRank, bool, &'a WindowInfo)> = None;
            for w in wins {
                let rank = atspi::match_atspi_app_name(&w.app.name, q).or_else(|| {
                    w.app
                        .bundle_id
                        .as_deref()
                        .and_then(|bid| atspi::match_atspi_app_name(bid, q))
                });
                let Some(rank) = rank else {
                    continue;
                };
                let is_normal_layer = w.layer == 0;
                let better = match best {
                    None => true,
                    Some((best_rank, best_normal, _)) => {
                        (rank, is_normal_layer) > (best_rank, best_normal)
                    }
                };
                if better {
                    best = Some((rank, is_normal_layer, w));
                }
            }
            best.map(|(_, _, w)| w)
        });
    }
    if let Some(wid) = root_ref_window_id {
        return wins.iter().find(|w| w.id == wid);
    }
    wins.iter().find(|w| w.focused).or_else(|| wins.first())
}

fn select_snapshot_window<'a>(
    wins: &'a [WindowInfo],
    params: &SnapshotParams,
    root_ref_window_id: Option<u32>,
) -> Option<&'a WindowInfo> {
    select_target_window(
        wins,
        params.window_id,
        params.app.as_deref(),
        root_ref_window_id,
    )
}

fn display_scale_for_window(displays: &[DisplayInfo], win: Option<&WindowInfo>) -> Option<f64> {
    let win = win?;
    let display = win
        .display_index
        .and_then(|idx| {
            displays
                .iter()
                .find(|d| d.index == idx)
                .or_else(|| displays.get(idx as usize))
        })
        .or_else(|| {
            let center = win.bounds.center();
            displays.iter().find(|d| d.bounds.contains(center))
        })
        .or_else(|| displays.iter().find(|d| d.main))
        .or_else(|| displays.first())?;
    (display.scale.is_finite() && display.scale > 0.0).then_some(display.scale)
}

struct AxWindowContext {
    active_output: Option<SessionOutput>,
    has_excluded_outputs: bool,
    windows: Vec<WindowInfo>,
    displays: Vec<DisplayInfo>,
}

impl LinuxBackend {
    fn resolve_wayland_capture_plan_with<FForOutput, FExcluding>(
        &self,
        target: &ScreenshotTarget,
        focus_mode: FocusMode,
        is_hyprland: bool,
        plan_for_output: FForOutput,
        plan_excluding: FExcluding,
    ) -> Result<Option<hyprland::GrimCapturePlan>, RpcError>
    where
        FForOutput: FnOnce(
            &ScreenshotTarget,
            FocusMode,
            &SessionOutput,
        ) -> Result<hyprland::GrimCapturePlan, RpcError>,
        FExcluding: FnOnce(
            &ScreenshotTarget,
            FocusMode,
            &HashSet<String>,
        ) -> Result<hyprland::GrimCapturePlan, RpcError>,
    {
        if !is_hyprland {
            return Ok(None);
        }
        if let Some(out) = current_session_output() {
            return plan_for_output(target, focus_mode, &out).map(Some);
        }
        let excluded = self.hypr_outputs.snapshot_names();
        plan_excluding(target, focus_mode, &excluded).map(Some)
    }

    fn resolve_wayland_capture_plan(
        &self,
        target: &ScreenshotTarget,
        focus_mode: FocusMode,
    ) -> Result<Option<hyprland::GrimCapturePlan>, RpcError> {
        self.resolve_wayland_capture_plan_with(
            target,
            focus_mode,
            hyprland::is_hyprland(),
            hyprland::resolve_grim_capture_plan_for_output,
            hyprland::resolve_grim_capture_plan_for_mode_excluding,
        )
    }

    fn resolve_ax_windows_and_displays_with<FForOutput, FExcluding, FFallback>(
        &self,
        is_hyprland: bool,
        for_output: FForOutput,
        excluding: FExcluding,
        fallback: FFallback,
    ) -> Result<AxWindowContext, RpcError>
    where
        FForOutput: FnOnce(&SessionOutput) -> Result<(Vec<WindowInfo>, Vec<DisplayInfo>), RpcError>,
        FExcluding:
            FnOnce(&HashSet<String>) -> Result<(Vec<WindowInfo>, Vec<DisplayInfo>), RpcError>,
        FFallback: FnOnce() -> (Vec<WindowInfo>, Vec<DisplayInfo>),
    {
        let wayland_session = self.session.is_wayland();
        let active_output = if wayland_session && is_hyprland {
            current_session_output()
        } else {
            None
        };
        if let Some(out) = active_output {
            let (windows, displays) = for_output(&out)?;
            return Ok(AxWindowContext {
                active_output: Some(out),
                has_excluded_outputs: false,
                windows,
                displays,
            });
        }
        if wayland_session && is_hyprland {
            let excluded = self.hypr_outputs.snapshot_names();
            let has_excluded_outputs = !excluded.is_empty();
            let (windows, displays) = if has_excluded_outputs {
                excluding(&excluded)?
            } else {
                excluding(&excluded).unwrap_or_default()
            };
            return Ok(AxWindowContext {
                active_output: None,
                has_excluded_outputs,
                windows,
                displays,
            });
        }
        let (windows, displays) = fallback();
        Ok(AxWindowContext {
            active_output: None,
            has_excluded_outputs: false,
            windows,
            displays,
        })
    }

    fn resolve_ax_windows_and_displays(&self) -> Result<AxWindowContext, RpcError> {
        let wayland_session = self.session.is_wayland();
        self.resolve_ax_windows_and_displays_with(
            hyprland::is_hyprland(),
            |out| hyprland::windows_and_displays_for_output(out, None),
            |excluded| hyprland::windows_and_displays_excluding(None, excluded),
            || {
                let wins = self.windows(None).unwrap_or_default();
                let displays = if wayland_session {
                    self.displays().unwrap_or_default()
                } else {
                    Vec::new()
                };
                (wins, displays)
            },
        )
    }

    fn capture_raw_linux_frame(
        &self,
        target: &ScreenshotTarget,
        focus_mode: FocusMode,
    ) -> Result<image_encode::LinuxRawFrame, RpcError> {
        if self.session.is_wayland() {
            let plan = self.resolve_wayland_capture_plan(target, focus_mode)?;
            return wayland::capture_wayland_raw_with_plan(target, plan.as_ref());
        }
        self.with_x11_read(|conn, _| conn.capture_raw(target, focus_mode))
    }

    fn snapshot_inner(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
        store_refs: bool,
    ) -> Result<Snapshot, RpcError> {
        let wayland_session = self.session.is_wayland();
        let AxWindowContext {
            active_output,
            has_excluded_outputs,
            windows: wins,
            displays,
        } = self.resolve_ax_windows_and_displays()?;
        let root_ref_window_id = params
            .root_ref
            .as_deref()
            .and_then(|r| self.refs.get(r).ok())
            .and_then(|e| e.window_id);
        let fallback_win = select_snapshot_window(&wins, params, root_ref_window_id);
        // Never allow an isolated session with no matching window on its own output to wander
        // into another session's AT-SPI2 application on the shared accessibility bus.
        if let Some(ref out) = active_output
            && fallback_win.is_none()
            && params.root_ref.is_none()
        {
            if params.window_id.is_some() || params.app.is_some() {
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("no matching window found on session output {:?}", out.name),
                    "Launch an application in this isolated session with act(open_app) or call list_windows.",
                ));
            }
            return Ok(if store_refs {
                atspi::fallback_window_snapshot(&self.refs, &wins, params)
            } else {
                atspi::fallback_window_snapshot_ephemeral(&self.refs, &wins, params)
            });
        }
        // Never allow an unscoped Hyprland session with active isolated outputs to wander onto
        // an isolated session's AT-SPI2 application when no visible non-isolated window matches.
        if has_excluded_outputs && fallback_win.is_none() && params.root_ref.is_none() {
            if params.window_id.is_some() || params.app.is_some() {
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    "no matching window found among non-isolated Hyprland windows",
                    "Call list_windows to inspect currently open windows (windows on active isolated session outputs are excluded from unscoped sessions).",
                ));
            }
            return Ok(if store_refs {
                atspi::fallback_window_snapshot(&self.refs, &wins, params)
            } else {
                atspi::fallback_window_snapshot_ephemeral(&self.refs, &wins, params)
            });
        }
        let monitor_scale = if wayland_session {
            display_scale_for_window(&displays, fallback_win)
        } else {
            None
        };

        // Propagate real caller errors (`StaleRef`, explicit app `NotFound`); only fall back when
        // AT-SPI2 itself is unavailable (e.g. minimal Xvfb container without at-spi2-core).
        let res = if store_refs {
            atspi::take_atspi_snapshot(
                &self.refs,
                params,
                fallback_win,
                monitor_scale,
                redact_passwords,
                wayland_session,
            )?
        } else {
            atspi::take_atspi_snapshot_ephemeral(
                &self.refs,
                params,
                fallback_win,
                monitor_scale,
                redact_passwords,
                wayland_session,
            )?
        };
        match res {
            AtSpiSnapshotResult::Snapshot(snap) => Ok(*snap),
            AtSpiSnapshotResult::Unavailable => {
                if store_refs {
                    Ok(atspi::fallback_window_snapshot(&self.refs, &wins, params))
                } else {
                    Ok(atspi::fallback_window_snapshot_ephemeral(
                        &self.refs, &wins, params,
                    ))
                }
            }
        }
    }

    fn find_elements_with<F>(
        &self,
        params: &FindParams,
        redact_passwords: bool,
        finder: F,
    ) -> Result<Option<FastFindResult>, RpcError>
    where
        F: FnOnce(
            &LinuxRefStore,
            &FindParams,
            Option<&WindowInfo>,
            Option<f64>,
            bool,
            bool,
        ) -> Result<Option<FastFindResult>, RpcError>,
    {
        let wayland_session = self.session.is_wayland();
        let AxWindowContext {
            active_output,
            has_excluded_outputs,
            windows: wins,
            displays,
        } = self.resolve_ax_windows_and_displays()?;
        let fallback_win =
            select_target_window(&wins, params.window_id, params.app.as_deref(), None);
        if let Some(ref out) = active_output
            && fallback_win.is_none()
        {
            if params.window_id.is_some() || params.app.is_some() {
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("no matching window found on session output {:?}", out.name),
                    "Launch an application in this isolated session with act(open_app) or call list_windows.",
                ));
            }
            return Ok(None);
        }
        if has_excluded_outputs && fallback_win.is_none() {
            if params.window_id.is_some() || params.app.is_some() {
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    "no matching window found among non-isolated Hyprland windows",
                    "Call list_windows to inspect currently open windows (windows on active isolated session outputs are excluded from unscoped sessions).",
                ));
            }
            return Ok(None);
        }
        let monitor_scale = if wayland_session {
            display_scale_for_window(&displays, fallback_win)
        } else {
            None
        };

        finder(
            &self.refs,
            params,
            fallback_win,
            monitor_scale,
            redact_passwords,
            wayland_session,
        )
    }

    fn menu_with<FWindows, FInvoke>(
        &self,
        app: &str,
        path: &[String],
        is_hyprland: bool,
        list_windows: FWindows,
        invoke: FInvoke,
    ) -> Result<String, RpcError>
    where
        FWindows: FnOnce() -> Result<Vec<WindowInfo>, RpcError>,
        FInvoke: FnOnce(&str, Option<&WindowInfo>, &[String]) -> Result<String, RpcError>,
    {
        let isolated_output = if self.session.is_wayland() && is_hyprland {
            current_session_output()
        } else {
            None
        };
        let has_excluded_outputs = self.session.is_wayland()
            && is_hyprland
            && isolated_output.is_none()
            && !self.hypr_outputs.is_empty();
        let wins = if isolated_output.is_some() || has_excluded_outputs {
            list_windows()?
        } else {
            list_windows().unwrap_or_default()
        };
        let win_hint = select_target_window(&wins, None, Some(app), None);
        if let Some(out) = isolated_output
            && win_hint.is_none()
        {
            return Err(RpcError::with_next(
                ErrorCode::NotFound,
                format!("no window for app {app:?} on session output {:?}", out.name),
                "Launch the application in this isolated session or call list_windows.",
            ));
        }
        if has_excluded_outputs && win_hint.is_none() {
            return Err(RpcError::with_next(
                ErrorCode::NotFound,
                format!("no window for app {app:?} found among non-isolated Hyprland windows"),
                "Call list_windows to inspect currently open windows (windows on active isolated session outputs are excluded from unscoped sessions).",
            ));
        }
        invoke(app, win_hint, path)
    }

    fn isolated_hyprland_output(&self, is_hyprland: bool) -> Option<SessionOutput> {
        if self.session.is_wayland() && is_hyprland {
            current_session_output()
        } else {
            None
        }
    }

    fn has_excluded_hyprland_outputs(&self, is_hyprland: bool) -> bool {
        self.session.is_wayland()
            && is_hyprland
            && current_session_output().is_none()
            && !self.hypr_outputs.is_empty()
    }

    fn screen_state_with<FScoped, FExcluding, FX11>(
        &self,
        is_hyprland: bool,
        hypr_screen_state: FScoped,
        hypr_screen_state_excluding: FExcluding,
        x11_screen_state: FX11,
    ) -> ScreenState
    where
        FScoped: FnOnce() -> ScreenState,
        FExcluding: FnOnce(&HashSet<String>) -> ScreenState,
        FX11: FnOnce() -> ScreenState,
    {
        match &self.session {
            SessionKind::HeadlessXvfb { .. } => ScreenState::Unlocked,
            SessionKind::Wayland { .. } => {
                if is_hyprland {
                    if current_session_output().is_some() {
                        hypr_screen_state()
                    } else {
                        let excluded = self.hypr_outputs.snapshot_names();
                        hypr_screen_state_excluding(&excluded)
                    }
                } else {
                    ScreenState::Unlocked
                }
            }
            SessionKind::X11 { .. } => x11_screen_state(),
        }
    }

    fn displays_with<FForOutput, FExcluding, FX11>(
        &self,
        is_hyprland: bool,
        displays_for_output: FForOutput,
        displays_excluding: FExcluding,
        x11_displays: FX11,
    ) -> Result<Vec<DisplayInfo>, RpcError>
    where
        FForOutput: FnOnce(&SessionOutput) -> Result<Vec<DisplayInfo>, RpcError>,
        FExcluding: FnOnce(&HashSet<String>) -> Result<Vec<DisplayInfo>, RpcError>,
        FX11: FnOnce() -> Result<Vec<DisplayInfo>, RpcError>,
    {
        if !self.session.is_wayland() {
            return x11_displays();
        }
        if is_hyprland {
            if let Some(out) = current_session_output() {
                return displays_for_output(&out);
            }
            let excluded = self.hypr_outputs.snapshot_names();
            match displays_excluding(&excluded) {
                Ok(displays) => return Ok(displays),
                Err(err) if !excluded.is_empty() => return Err(err),
                Err(_) => {}
            }
        }
        if let Ok(displays) = x11_displays() {
            return Ok(displays);
        }
        // Pure Wayland fallback: report logical primary display until portal/output query runs.
        Ok(vec![DisplayInfo {
            index: 0,
            id: 0,
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            },
            pixel_width: 1920,
            pixel_height: 1080,
            scale: 1.0,
            main: true,
        }])
    }

    fn windows_with<FForOutput, FExcluding, FX11>(
        &self,
        app_filter: Option<&str>,
        is_hyprland: bool,
        windows_for_output: FForOutput,
        windows_excluding: FExcluding,
        x11_windows: FX11,
    ) -> Result<Vec<WindowInfo>, RpcError>
    where
        FForOutput: FnOnce(&SessionOutput, Option<&str>) -> Result<Vec<WindowInfo>, RpcError>,
        FExcluding: FnOnce(Option<&str>, &HashSet<String>) -> Result<Vec<WindowInfo>, RpcError>,
        FX11: FnOnce(Option<&str>) -> Result<Vec<WindowInfo>, RpcError>,
    {
        if !self.session.is_wayland() {
            return x11_windows(app_filter);
        }
        if is_hyprland {
            if let Some(out) = current_session_output() {
                return windows_for_output(&out, app_filter);
            }
            let excluded = self.hypr_outputs.snapshot_names();
            return windows_excluding(app_filter, &excluded);
        }
        if let Ok(wins) = x11_windows(app_filter) {
            return Ok(wins);
        }
        Ok(Vec::new())
    }

    fn move_window_with<FForOutput, FExcluding, FX11>(
        &self,
        window_id: u32,
        position: Option<Point>,
        size: Option<(f64, f64)>,
        focus_mode: FocusMode,
        is_hyprland: bool,
        hooks: MoveWindowHooks<FForOutput, FExcluding, FX11>,
    ) -> Result<(WindowInfo, bool), RpcError>
    where
        FForOutput: FnOnce(
            u32,
            &SessionOutput,
            Option<Point>,
            Option<(f64, f64)>,
            FocusMode,
        ) -> Result<(WindowInfo, bool), RpcError>,
        FExcluding: FnOnce(
            u32,
            Option<Point>,
            Option<(f64, f64)>,
            FocusMode,
            &HashSet<String>,
        ) -> Result<(WindowInfo, bool), RpcError>,
        FX11: FnOnce(
            u32,
            Option<Point>,
            Option<(f64, f64)>,
            FocusMode,
        ) -> Result<(WindowInfo, bool), RpcError>,
    {
        if self.session.is_wayland() && is_hyprland {
            if let Some(out) = current_session_output() {
                return (hooks.move_on_output)(window_id, &out, position, size, focus_mode);
            }
            let excluded = self.hypr_outputs.snapshot_names();
            return (hooks.move_excluding)(window_id, position, size, focus_mode, &excluded);
        }
        (hooks.x11_move)(window_id, position, size, focus_mode)
    }
}

impl PlatformBackend for LinuxBackend {
    fn os_name(&self) -> &'static str {
        "linux"
    }

    fn is_macos(&self) -> bool {
        false
    }

    fn host_name(&self) -> String {
        local_host_name()
    }

    fn permissions(&self) -> PermissionsStatus {
        let screen_ok = match &self.session {
            SessionKind::X11 { .. } | SessionKind::HeadlessXvfb { .. } => {
                self.with_x11_read(|_, _| Ok(())).is_ok()
            }
            SessionKind::Wayland { .. } => {
                let caps = wayland::WaylandCapabilities::probe();
                caps.has_grim
                    || self.session.x11_display().is_some()
                    || wayland::is_screenshot_portal_available()
            }
        };
        // On Linux there is no TCC gate; accessibility is AT-SPI2 if running, or X11 window fallback.
        let ax_ok = atspi::is_atspi_available() || screen_ok;
        PermissionsStatus {
            accessibility: ax_ok,
            screen_recording: screen_ok,
        }
    }

    fn screen_state(&self) -> ScreenState {
        self.screen_state_with(
            hyprland::is_hyprland(),
            hyprland::screen_state,
            hyprland::screen_state_excluding,
            || {
                self.with_x11_read(|conn, _| Ok(conn.screen_state()))
                    .unwrap_or(ScreenState::Unlocked)
            },
        )
    }

    fn wake_display(&self) -> Result<bool, RpcError> {
        if !self.session.is_wayland() {
            return self.with_x11_read(|conn, _| conn.wake_display());
        }
        if hyprland::is_hyprland() {
            return hyprland::wake_display();
        }
        if let Ok(woke) = self.with_x11_read(|conn, _| conn.wake_display()) {
            return Ok(woke);
        }
        Ok(false)
    }

    fn set_display_awake(&self, _active: bool) {
        // Headless Xvfb never sleeps; desktop DPMS keep-awake is handled via wake_display.
    }

    fn create_session_output(
        &self,
        session_id: &str,
        requested_name: Option<&str>,
    ) -> Result<SessionOutput, RpcError> {
        if !(self.session.is_wayland() && hyprland::is_hyprland()) {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                "per-session isolated headless outputs require a live Linux Hyprland session",
                "Run desktopd inside Hyprland on Linux, or omit isolated_output to use the active display.",
            ));
        }
        let name = match requested_name {
            Some(raw) => desktop_proto::validate_output_name(raw)?,
            None => hyprland::default_session_output_name(session_id),
        };
        let mon = hyprland::create_headless_output(&name)?;
        let bounds = mon.logical_bounds();
        self.hypr_outputs.register(mon.name.clone());
        Ok(SessionOutput {
            name: mon.name,
            monitor_id: Some(mon.id),
            display_index: Some(0),
            workspace_id: (mon.active_workspace.id > 0).then_some(mon.active_workspace.id),
            workspace_name: (!mon.active_workspace.name.is_empty())
                .then_some(mon.active_workspace.name),
            bounds: Some(bounds),
        })
    }

    fn remove_session_output(&self, output: &SessionOutput) -> Result<(), RpcError> {
        self.refs.remove_scope(&output.name);
        self.hypr_outputs.remove(&output.name)
    }

    fn set_overlay(&self, _text: Option<&str>) {
        // Headless/Linux daemon does not require a floating overlay window.
    }

    fn confirm_dialog(&self, title: &str, message: &str) -> Result<bool, RpcError> {
        if command_exists("zenity") {
            return run_zenity_confirm_with(
                OsStr::new("zenity"),
                title,
                message,
                self.launch_env_display(),
                self.xauth_path(),
                ZENITY_CONFIRM_TIMEOUT_SECS,
                ZENITY_SUBPROCESS_TIMEOUT,
            );
        }
        Err(RpcError::with_next(
            ErrorCode::BackendError,
            "interactive confirm dialog requires zenity on Linux",
            "Install zenity or keep policy mode set to Open (the owner-first default).",
        ))
    }

    fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop_flag)
    }

    fn displays(&self) -> Result<Vec<DisplayInfo>, RpcError> {
        self.displays_with(
            hyprland::is_hyprland(),
            hyprland::displays_for_output,
            hyprland::displays_excluding,
            || self.with_x11_read(|conn, _| conn.displays()),
        )
    }

    fn windows(&self, app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError> {
        self.windows_with(
            app_filter,
            hyprland::is_hyprland(),
            hyprland::windows_for_output,
            hyprland::windows_excluding,
            |filter| self.with_x11_read(|conn, _| conn.windows(filter)),
        )
    }

    fn focused_app(&self) -> Result<Option<AppInfo>, RpcError> {
        Ok(self.focused_window()?.map(|w| w.app))
    }

    fn app_at_point(&self, point: Point) -> Result<Option<AppInfo>, RpcError> {
        let wins = self.windows(None)?;
        Ok(app_at_point_in_windows(&wins, point))
    }

    fn find_app(&self, query: &str) -> Result<Option<AppInfo>, RpcError> {
        let wins = self.windows(Some(query))?;
        if let Some(w) = wins.into_iter().next() {
            return Ok(Some(w.app));
        }
        let bin = query.trim();
        if !bin.is_empty() && command_exists(bin) {
            return Ok(Some(AppInfo {
                name: bin.to_string(),
                bundle_id: Some(bin.to_string()),
                pid: None,
                path: Some(bin.to_string()),
                running: false,
            }));
        }
        Ok(None)
    }

    fn open_app(&self, app: &str, focus_mode: FocusMode) -> Result<AppInfo, RpcError> {
        if self.session.is_wayland()
            && hyprland::is_hyprland()
            && let Some(out) = current_session_output()
        {
            let trimmed = app.trim();
            if trimmed.is_empty() {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    "app name cannot be empty",
                ));
            }
            if let Ok(wins) = self.windows(Some(trimmed))
                && let Some(first) = wins.first()
            {
                if focus_mode == FocusMode::Foreground {
                    let _ = self.focus_window(first.id);
                }
                return Ok(first.app.clone());
            }
            let (prog, args): (&str, &[&str]) = if command_exists(trimmed) {
                (trimmed, &[])
            } else if command_exists("gtk-launch") {
                ("gtk-launch", &["--", trimmed])
            } else {
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("application executable {trimmed:?} not found on PATH"),
                    "Pass a binary name on PATH (e.g. firefox, chromium, xterm) or full path.",
                ));
            };
            check_stop_flag(&self.stop_flag)?;
            hyprland::launch_on_output_workspace(&out, prog, args)?;
            wayland::sleep_abortable(&self.stop_flag, OPEN_APP_SETTLE_DELAY)?;
            return Ok(AppInfo {
                name: trimmed.to_string(),
                bundle_id: Some(trimmed.to_string()),
                pid: None,
                path: None,
                running: true,
            });
        }
        self.open_app_with(
            app,
            focus_mode,
            OpenAppHooks {
                list_windows: |query| self.windows(Some(query)),
                focus_window: |wid| self.focus_window(wid),
                exists: command_exists,
                spawn: |cmd| self.spawn_detached(cmd),
                settle: |dur| wayland::sleep_abortable(&self.stop_flag, dur),
            },
        )
    }

    fn default_url_app(&self, url: &str) -> Result<Option<AppInfo>, RpcError> {
        Ok(xdg::default_url_app(url))
    }

    fn open_url(&self, url: &str, background: bool) -> Result<(), RpcError> {
        self.open_url_with("xdg-open", url, background)
    }

    fn default_file_app(&self, path: &str) -> Result<Option<AppInfo>, RpcError> {
        Ok(xdg::default_file_app(path))
    }

    fn open_file(
        &self,
        path: &str,
        app: Option<&str>,
        reveal: bool,
        background: bool,
    ) -> Result<(), RpcError> {
        let resolved = xdg::expand_open_file_path(path)?;
        let isolated_output = if self.session.is_wayland() && hyprland::is_hyprland() {
            current_session_output()
        } else {
            None
        };
        if isolated_output.is_none() {
            ensure_open_url_allowed_in_focus_mode(&self.session, background)?;
        }
        if !resolved.exists() {
            return Err(RpcError::with_next(
                ErrorCode::NotFound,
                format!("file or directory not found: {}", resolved.display()),
                "Verify the path exists on this host before calling open_file.",
            ));
        }
        let target = if reveal {
            resolved
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or(resolved)
        } else {
            resolved
        };
        if let Some(out) = isolated_output {
            let target_str = target.to_string_lossy();
            if let Some(explicit_app) = app.map(str::trim).filter(|s| !s.is_empty())
                && !reveal
            {
                if !command_exists(explicit_app) {
                    return Err(RpcError::with_next(
                        ErrorCode::NotFound,
                        format!("application executable {explicit_app:?} not found on PATH"),
                        "Pass an executable on PATH or omit `app` to use xdg-open.",
                    ));
                }
                hyprland::launch_on_output_workspace(&out, explicit_app, &["--", &target_str])?;
            } else {
                if !command_exists("xdg-open") {
                    return Err(RpcError::with_next(
                        ErrorCode::BackendError,
                        "xdg-open not found on PATH",
                        "Install xdg-utils or pass an explicit `app` binary.",
                    ));
                }
                hyprland::launch_on_output_workspace(&out, "xdg-open", &[&target_str])?;
            }
            return Ok(());
        }
        let cmd = if let Some(explicit_app) = app.map(str::trim).filter(|s| !s.is_empty())
            && !reveal
        {
            if !command_exists(explicit_app) {
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("application executable {explicit_app:?} not found on PATH"),
                    "Pass an executable on PATH or omit `app` to use xdg-open.",
                ));
            }
            let mut c = Command::new(explicit_app);
            c.arg("--").arg(&target);
            c
        } else {
            if !command_exists("xdg-open") {
                return Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    "xdg-open not found on PATH",
                    "Install xdg-utils or pass an explicit `app` binary.",
                ));
            }
            let mut c = Command::new("xdg-open");
            c.arg(&target);
            c
        };
        self.spawn_detached(cmd).map_err(|e| {
            RpcError::with_next(
                ErrorCode::BackendError,
                format!("failed to launch file opener: {e}"),
                "Ensure xdg-open or the requested application is installed.",
            )
        })?;
        Ok(())
    }

    fn focus_window(&self, window_id: u32) -> Result<WindowInfo, RpcError> {
        let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.focus_window_unlocked(window_id)
    }

    fn move_window(
        &self,
        window_id: u32,
        position: Option<Point>,
        size: Option<(f64, f64)>,
        focus_mode: FocusMode,
    ) -> Result<(WindowInfo, bool), RpcError> {
        let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.capture_batch_focus_if_needed(focus_mode);
        self.move_window_with(
            window_id,
            position,
            size,
            focus_mode,
            hyprland::is_hyprland(),
            MoveWindowHooks {
                move_on_output: hyprland::move_window_on_output,
                move_excluding: hyprland::move_window_excluding,
                x11_move: |wid, pos, sz, fm| {
                    self.with_x11_action(|conn, _| conn.move_window(wid, pos, sz, fm))
                },
            },
        )
    }

    fn begin_action_batch(&self, focus_mode: FocusMode) -> Option<Box<dyn ActionBatchGuard>> {
        self.begin_action_batch_for(focus_mode, hyprland::is_hyprland())
    }

    fn snapshot(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
    ) -> Result<Snapshot, RpcError> {
        self.snapshot_inner(params, redact_passwords, true)
    }

    fn snapshot_ephemeral(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
    ) -> Result<Snapshot, RpcError> {
        self.snapshot_inner(params, redact_passwords, false)
    }

    fn alias_snapshot_refs(&self, snapshot_id: &str, aliases: &[(String, String)]) {
        self.refs.alias_snapshot_refs(snapshot_id, aliases);
    }

    fn find_elements(
        &self,
        params: &FindParams,
        redact_passwords: bool,
    ) -> Result<Option<FastFindResult>, RpcError> {
        self.find_elements_with(params, redact_passwords, atspi::find_atspi_elements)
    }

    fn resolve_ref(&self, ref_id: &str) -> Result<ResolvedRef, RpcError> {
        atspi::resolve_ref(&self.refs, ref_id)
    }

    fn capture(
        &self,
        target: &ScreenshotTarget,
        format: ImageFormat,
        annotate: &[AnnotateBox],
        focus_mode: FocusMode,
        max_width: Option<u32>,
    ) -> Result<RawScreenshot, RpcError> {
        if self.session.is_wayland() {
            let plan = self.resolve_wayland_capture_plan(target, focus_mode)?;
            return wayland::capture_wayland_with_plan(
                target,
                plan.as_ref(),
                format,
                annotate,
                max_width,
            );
        }
        self.with_x11_read(|conn, _| conn.capture(target, format, annotate, focus_mode, max_width))
    }

    fn capture_raw_frame(
        &self,
        target: &ScreenshotTarget,
        _format: ImageFormat,
        focus_mode: FocusMode,
        _max_width: Option<u32>,
    ) -> Result<Option<Box<dyn RawFrame>>, RpcError> {
        if focus_mode == FocusMode::Foreground {
            return Ok(None);
        }
        self.capture_raw_linux_frame(target, focus_mode)
            .map(|frame| Some(Box::new(frame) as Box<dyn RawFrame>))
    }

    fn capture_visual_signature(
        &self,
        target: &ScreenshotTarget,
    ) -> Result<VisualSample, RpcError> {
        self.capture_raw_linux_frame(target, FocusMode::Background)
            .map(image_encode::LinuxRawFrame::into_visual_sample)
    }

    fn click_ref(
        &self,
        ref_id: &str,
        button: MouseButton,
        count: u8,
        mods: Modifiers,
        click_mode: ClickMode,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let seat_guard = std::cell::RefCell::new(None);
        let acquire_seat = || {
            let mut slot = seat_guard.borrow_mut();
            if slot.is_none() {
                *slot = Some(self.seat_lock.lock().unwrap_or_else(|e| e.into_inner()));
            }
        };
        click_ref_with(
            &self.refs,
            &self.stop_flag,
            ref_id,
            button,
            count,
            mods,
            click_mode,
            focus_mode,
            atspi::do_action,
            || {
                acquire_seat();
                self.focused_window_id()
            },
            |wid| {
                acquire_seat();
                self.capture_batch_focus_if_needed(focus_mode);
                self.focus_window_unlocked(wid).map(|_| ())
            },
            |dur| wayland::sleep_abortable(&self.stop_flag, dur),
            atspi::resolve_entry,
            |pt| {
                acquire_seat();
                self.click_point_unlocked(pt, button, count, mods, focus_mode)
            },
        )
    }

    fn click_point(
        &self,
        point: Point,
        button: MouseButton,
        count: u8,
        mods: Modifiers,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.click_point_unlocked(point, button, count, mods, focus_mode)
    }

    fn hover_point(&self, point: Point, focus_mode: FocusMode) -> Result<StepExecInfo, RpcError> {
        let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.hover_point_with(
            point,
            focus_mode,
            hyprland::is_hyprland(),
            PointerGuardHooks {
                output_bounds: hyprland::output_logical_bounds,
                monitors: hyprland::monitors,
            },
            |pt| {
                if self.session.is_wayland() {
                    return wayland::wayland_hover_point(&self.stop_flag, pt);
                }
                self.with_x11_action(|conn, _| conn.hover_point(&self.stop_flag, pt))
            },
        )
    }

    fn drag(
        &self,
        from: Point,
        to: Point,
        mods: Modifiers,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.drag_with(
            from,
            to,
            focus_mode,
            hyprland::is_hyprland(),
            PointerGuardHooks {
                output_bounds: hyprland::output_logical_bounds,
                monitors: hyprland::monitors,
            },
            |from_pt, to_pt| {
                if self.session.is_wayland() {
                    return wayland::wayland_drag(&self.stop_flag, from_pt, to_pt, mods);
                }
                self.with_x11_action(|conn, _| conn.drag(&self.stop_flag, from_pt, to_pt, mods))
            },
        )
    }

    fn scroll(
        &self,
        point: Point,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let _seat = self.seat_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.scroll_unlocked(point, direction, amount, focus_mode)
    }

    fn scroll_ref(
        &self,
        ref_id: &str,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let seat_guard = std::cell::RefCell::new(None);
        let acquire_seat = || {
            let mut slot = seat_guard.borrow_mut();
            if slot.is_none() {
                *slot = Some(self.seat_lock.lock().unwrap_or_else(|e| e.into_inner()));
            }
        };
        scroll_ref_with(
            &self.session,
            &self.refs,
            &self.stop_flag,
            ref_id,
            focus_mode,
            ScrollRefHooks {
                focused_window_id: || {
                    acquire_seat();
                    self.focused_window_id()
                },
                focus_window: |wid| {
                    acquire_seat();
                    self.capture_batch_focus_if_needed(focus_mode);
                    self.focus_window_unlocked(wid).map(|_| ())
                },
                settle: |dur| wayland::sleep_abortable(&self.stop_flag, dur),
                resolve_entry: atspi::resolve_entry,
                scroll_point: |pt| {
                    acquire_seat();
                    self.scroll_unlocked(pt, direction, amount, focus_mode)
                },
            },
        )
    }

    fn set_text(
        &self,
        ref_id: Option<&str>,
        text: &str,
        replace: bool,
        submit: bool,
        method: TextMethod,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let seat_guard = std::cell::RefCell::new(None);
        let acquire_seat = || {
            let mut slot = seat_guard.borrow_mut();
            if slot.is_none() {
                *slot = Some(self.seat_lock.lock().unwrap_or_else(|e| e.into_inner()));
            }
        };
        set_text_with(
            &self.session,
            &self.refs,
            &self.stop_flag,
            ref_id,
            text,
            replace,
            submit,
            method,
            focus_mode,
            atspi::set_editable_text,
            || {
                acquire_seat();
                self.focused_window_id()
            },
            |wid| {
                acquire_seat();
                self.capture_batch_focus_if_needed(focus_mode);
                self.focus_window_unlocked(wid).map(|_| ())
            },
            |dur| wayland::sleep_abortable(&self.stop_flag, dur),
            atspi::resolve_entry,
            |focus_bounds| {
                acquire_seat();
                self.run_set_text_submit_with(
                    focus_bounds,
                    focus_mode,
                    hyprland::is_hyprland(),
                    PointerGuardHooks {
                        output_bounds: hyprland::output_logical_bounds,
                        monitors: hyprland::monitors,
                    },
                    |click_pt| {
                        if self.session.is_wayland() {
                            return run_hid_submit_sequence(
                                &self.stop_flag,
                                focus_bounds,
                                |_| {
                                    wayland::wayland_click_point(
                                        &self.stop_flag,
                                        click_pt,
                                        MouseButton::Left,
                                        1,
                                        Modifiers::default(),
                                    )
                                    .map(|_| ())
                                },
                                |combo| {
                                    wayland::wayland_key_combo(&self.stop_flag, combo, 1)
                                        .map(|_| ())
                                },
                                |dur| wayland::sleep_abortable(&self.stop_flag, dur),
                            );
                        }

                        self.with_x11_action(|conn, _| {
                            run_hid_submit_sequence(
                                &self.stop_flag,
                                focus_bounds,
                                |pt| {
                                    conn.click_point(
                                        &self.stop_flag,
                                        pt,
                                        MouseButton::Left,
                                        1,
                                        Modifiers::default(),
                                    )
                                    .map(|_| ())
                                },
                                |combo| conn.press_key_combo(&self.stop_flag, combo, 1).map(|_| ()),
                                |dur| wayland::sleep_abortable(&self.stop_flag, dur),
                            )
                        })
                    },
                )
            },
            |focus_bounds| {
                acquire_seat();
                self.run_set_text_hid_with(
                    focus_bounds,
                    focus_mode,
                    hyprland::is_hyprland(),
                    IsolatedKeyboardFocusHooks {
                        list_output_windows: |out: &SessionOutput| {
                            hyprland::windows_for_output(out, None)
                        },
                        global_focused_window_id: hyprland::focused_window_id,
                        focus_window_on_output: hyprland::focus_window_on_output,
                        settle: |dur| wayland::sleep_abortable(&self.stop_flag, dur),
                        active_window_excluded_output: hyprland::active_window_excluded_output,
                    },
                    PointerGuardHooks {
                        output_bounds: hyprland::output_logical_bounds,
                        monitors: hyprland::monitors,
                    },
                    |confined_click_pt| {
                        if self.session.is_wayland() {
                            return run_hid_text_sequence(
                                &self.stop_flag,
                                focus_bounds,
                                replace,
                                submit,
                                |pt| {
                                    let target_pt = confined_click_pt.unwrap_or(pt);
                                    wayland::wayland_click_point(
                                        &self.stop_flag,
                                        target_pt,
                                        MouseButton::Left,
                                        1,
                                        Modifiers::default(),
                                    )?;
                                    Ok(())
                                },
                                |combo| {
                                    wayland::wayland_key_combo(&self.stop_flag, combo, 1)
                                        .map(|_| ())
                                },
                                |dur| wayland::sleep_abortable(&self.stop_flag, dur),
                                || wayland::wayland_enter_text(&self.stop_flag, text, method),
                            );
                        }

                        let xauth = self.xauth_path();
                        self.with_x11_action(|conn, dpy| {
                            run_hid_text_sequence(
                                &self.stop_flag,
                                focus_bounds,
                                replace,
                                submit,
                                |pt| {
                                    conn.click_point(
                                        &self.stop_flag,
                                        pt,
                                        MouseButton::Left,
                                        1,
                                        Modifiers::default(),
                                    )
                                    .map(|_| ())
                                },
                                |combo| conn.press_key_combo(&self.stop_flag, combo, 1).map(|_| ()),
                                |dur| wayland::sleep_abortable(&self.stop_flag, dur),
                                || {
                                    x11_enter_text_with(
                                        &self.stop_flag,
                                        text,
                                        method,
                                        || conn.type_text(&self.stop_flag, text),
                                        || {
                                            conn.paste_text_via_clipboard(
                                                &self.stop_flag,
                                                dpy,
                                                xauth,
                                                text,
                                            )
                                        },
                                    )
                                },
                            )
                        })
                    },
                )
            },
        )
    }

    fn key(
        &self,
        combo: KeyCombo,
        repeat: u8,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.key_with_isolated_focus(
            focus_mode,
            hyprland::is_hyprland(),
            IsolatedKeyboardFocusHooks {
                list_output_windows: |out: &SessionOutput| hyprland::windows_for_output(out, None),
                global_focused_window_id: hyprland::focused_window_id,
                focus_window_on_output: hyprland::focus_window_on_output,
                settle: |dur| wayland::sleep_abortable(&self.stop_flag, dur),
                active_window_excluded_output: hyprland::active_window_excluded_output,
            },
            || {
                if self.session.is_wayland() {
                    return wayland::wayland_key_combo(&self.stop_flag, combo, repeat);
                }
                self.with_x11_action(|conn, _| conn.press_key_combo(&self.stop_flag, combo, repeat))
            },
        )
    }

    fn menu(&self, app: &str, path: &[String]) -> Result<String, RpcError> {
        self.menu_with(
            app,
            path,
            hyprland::is_hyprland(),
            || self.windows(None),
            atspi::invoke_menu_for_window,
        )
    }

    fn read_text(
        &self,
        ref_id: Option<&str>,
        window_id: Option<u32>,
        mode: ReadTextMode,
        redact_passwords: bool,
    ) -> Result<ReadTextResult, RpcError> {
        let is_hypr = hyprland::is_hyprland();
        let isolated_output = self.isolated_hyprland_output(is_hypr);
        let has_excluded_outputs = self.has_excluded_hyprland_outputs(is_hypr);
        read_text_with_excluded(
            &self.refs,
            isolated_output.as_ref(),
            has_excluded_outputs,
            ReadTextRequest {
                ref_id,
                window_id,
                mode,
                redact_passwords,
            },
            ReadTextHooks {
                read_clipboard: || {
                    if self.session.is_wayland()
                        && wayland::WaylandCapabilities::probe().has_wl_clipboard
                    {
                        wayland::read_wayland_clipboard()
                    } else if let Some(dpy) = self.session.x11_display() {
                        x11::read_x11_clipboard(dpy, self.xauth_path())
                    } else {
                        wayland::read_wayland_clipboard()
                    }
                },
                read_ref_text: atspi::read_atspi_text,
                list_windows: || self.windows(None),
                focused_window: || self.focused_window(),
                read_window_text: atspi::read_atspi_window_text,
            },
        )
    }

    fn set_clipboard(&self, text: &str) -> Result<(), RpcError> {
        if self.session.is_wayland() && wayland::WaylandCapabilities::probe().has_wl_clipboard {
            wayland::write_wayland_clipboard(text)
        } else if let Some(dpy) = self.session.x11_display() {
            x11::write_x11_clipboard(dpy, self.xauth_path(), text)
        } else {
            wayland::write_wayland_clipboard(text)
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn read_text_with<FClipboard, FRefText, FWindows, FFocusedWindow, FWindowText>(
    refs: &LinuxRefStore,
    isolated_output: Option<&SessionOutput>,
    ref_id: Option<&str>,
    window_id: Option<u32>,
    mode: ReadTextMode,
    redact_passwords: bool,
    read_clipboard: FClipboard,
    read_ref_text: FRefText,
    list_windows: FWindows,
    focused_window: FFocusedWindow,
    read_window_text: FWindowText,
) -> Result<ReadTextResult, RpcError>
where
    FClipboard: FnOnce() -> Result<String, RpcError>,
    FRefText: FnOnce(&atspi::AtSpiRefEntry, ReadTextMode, bool) -> Result<ReadTextResult, RpcError>,
    FWindows: FnOnce() -> Result<Vec<WindowInfo>, RpcError>,
    FFocusedWindow: FnOnce() -> Result<Option<WindowInfo>, RpcError>,
    FWindowText:
        FnOnce(Option<&WindowInfo>, ReadTextMode, bool, &str) -> Result<ReadTextResult, RpcError>,
{
    read_text_with_excluded(
        refs,
        isolated_output,
        false,
        ReadTextRequest {
            ref_id,
            window_id,
            mode,
            redact_passwords,
        },
        ReadTextHooks {
            read_clipboard,
            read_ref_text,
            list_windows,
            focused_window,
            read_window_text,
        },
    )
}

fn read_text_with_excluded<FClipboard, FRefText, FWindows, FFocusedWindow, FWindowText>(
    refs: &LinuxRefStore,
    isolated_output: Option<&SessionOutput>,
    has_excluded_outputs: bool,
    req: ReadTextRequest<'_>,
    hooks: ReadTextHooks<FClipboard, FRefText, FWindows, FFocusedWindow, FWindowText>,
) -> Result<ReadTextResult, RpcError>
where
    FClipboard: FnOnce() -> Result<String, RpcError>,
    FRefText: FnOnce(&atspi::AtSpiRefEntry, ReadTextMode, bool) -> Result<ReadTextResult, RpcError>,
    FWindows: FnOnce() -> Result<Vec<WindowInfo>, RpcError>,
    FFocusedWindow: FnOnce() -> Result<Option<WindowInfo>, RpcError>,
    FWindowText:
        FnOnce(Option<&WindowInfo>, ReadTextMode, bool, &str) -> Result<ReadTextResult, RpcError>,
{
    if req.mode == ReadTextMode::Clipboard {
        let raw = (hooks.read_clipboard)()?;
        return Ok(ReadTextResult {
            text: raw,
            source: "clipboard".into(),
        });
    }

    if let Some(rid) = req.ref_id {
        let entry = refs.get(rid)?;
        return (hooks.read_ref_text)(&entry, req.mode, req.redact_passwords);
    }

    if let Some(wid) = req.window_id {
        let win = (hooks.list_windows)()?
            .into_iter()
            .find(|w| w.id == wid)
            .ok_or_else(|| {
                if let Some(out) = isolated_output {
                    RpcError::with_next(
                        ErrorCode::NotFound,
                        format!("window w{wid} not found on session output {:?}", out.name),
                        "Launch an application in this isolated session with act(open_app) or call list_windows.",
                    )
                } else {
                    RpcError::with_next(
                        ErrorCode::NotFound,
                        format!("window w{wid} not found"),
                        "Call list_windows to inspect currently open window IDs.",
                    )
                }
            })?;
        let source = format!("w{wid}");
        return (hooks.read_window_text)(Some(&win), req.mode, req.redact_passwords, &source);
    }

    let win = (hooks.focused_window)()?;
    // Never allow an isolated session with no open window on its own output to wander
    // into another session's AT-SPI2 application on the shared accessibility bus.
    if let Some(out) = isolated_output
        && win.is_none()
    {
        return Err(RpcError::with_next(
            ErrorCode::NotFound,
            format!("no window is open on session output {:?}", out.name),
            "Launch an application in this isolated session with act(open_app) or call list_windows.",
        ));
    }
    if has_excluded_outputs && win.is_none() {
        return Err(RpcError::with_next(
            ErrorCode::NotFound,
            "no focused non-isolated window found",
            "Focus a visible window, pass window_id or ref_id, or use mode=\"clipboard\".",
        ));
    }
    (hooks.read_window_text)(win.as_ref(), req.mode, req.redact_passwords, "focused")
}

fn build_gtk_launch_command(app: &str) -> Command {
    let mut cmd = Command::new("gtk-launch");
    cmd.arg("--").arg(app);
    cmd
}

fn build_open_app_command(
    app: &str,
    mut exists: impl FnMut(&str) -> bool,
) -> Result<Command, RpcError> {
    if exists(app) {
        Ok(Command::new(app))
    } else if exists("gtk-launch") {
        Ok(build_gtk_launch_command(app))
    } else {
        Err(RpcError::with_next(
            ErrorCode::NotFound,
            format!("application executable {app:?} not found on PATH"),
            "Pass a binary name on PATH (e.g. firefox, chromium, xterm) or full path.",
        ))
    }
}

fn build_zenity_confirm_args(title: &str, message: &str, timeout_secs: u64) -> [String; 5] {
    [
        "--question".to_string(),
        "--no-markup".to_string(),
        format!("--timeout={timeout_secs}"),
        format!("--title={title}"),
        format!("--text={message}"),
    ]
}

fn map_zenity_confirm_status(
    status: ExitStatus,
    stderr: &[u8],
    timeout_secs: u64,
) -> Result<bool, RpcError> {
    match status.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        Some(5) => Err(RpcError::with_next(
            ErrorCode::Timeout,
            format!("confirmation dialog timed out after {timeout_secs}s"),
            "Respond to the zenity confirmation dialog on the desktop, or set policy mode to Open if running headless/unattended.",
        )),
        other => {
            let detail = String::from_utf8_lossy(stderr).trim().to_string();
            let reason = match (other, detail.is_empty()) {
                (Some(code), true) => format!("zenity exited with unexpected status {code}"),
                (Some(code), false) => {
                    format!("zenity exited with unexpected status {code}: {detail}")
                }
                (None, true) => "zenity terminated by signal".to_string(),
                (None, false) => format!("zenity terminated by signal: {detail}"),
            };
            Err(RpcError::with_next(
                ErrorCode::BackendError,
                reason,
                "Verify DISPLAY/XAUTHORITY and zenity work in this graphical session, or set policy mode to Open if running headless.",
            ))
        }
    }
}

fn run_zenity_confirm_inner(
    bin: &OsStr,
    title: &str,
    message: &str,
    display: Option<&str>,
    xauth: Option<&Path>,
    dialog_timeout_secs: u64,
    subprocess_timeout: Duration,
) -> (Result<bool, RpcError>, Option<u32>) {
    let mut cmd = Command::new(bin);
    cmd.args(build_zenity_confirm_args(
        title,
        message,
        dialog_timeout_secs,
    ));
    if let Some(dpy) = display {
        cmd.env("DISPLAY", dpy);
    }
    if let Some(auth) = xauth {
        cmd.env("XAUTHORITY", auth);
    }
    match run_command_with_timeout(
        cmd,
        None,
        OutputMode::Capture {
            max_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        },
        subprocess_timeout,
    ) {
        Ok(out) => (
            map_zenity_confirm_status(out.status, &out.stderr, dialog_timeout_secs),
            None,
        ),
        Err(SubprocessError::TimedOut { timeout, pid }) => (
            Err(timeout_rpc_error(
                "zenity confirmation dialog",
                timeout,
                "Respond to the zenity confirmation dialog on the desktop, or set policy mode to Open if running headless/unattended.",
            )),
            Some(pid),
        ),
        Err(err) => (
            Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("zenity failed: {err}"),
                "Ensure zenity is installed and executable, or set policy mode to Open if running headless.",
            )),
            None,
        ),
    }
}

fn run_zenity_confirm_with(
    bin: &OsStr,
    title: &str,
    message: &str,
    display: Option<&str>,
    xauth: Option<&Path>,
    dialog_timeout_secs: u64,
    subprocess_timeout: Duration,
) -> Result<bool, RpcError> {
    run_zenity_confirm_inner(
        bin,
        title,
        message,
        display,
        xauth,
        dialog_timeout_secs,
        subprocess_timeout,
    )
    .0
}

fn ensure_hid_allowed_in_focus_mode(
    session: &SessionKind,
    op: &str,
    focus_mode: FocusMode,
) -> Result<(), RpcError> {
    if focus_mode == FocusMode::Background && !matches!(session, SessionKind::HeadlessXvfb { .. }) {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            format!("{op} requires physical input on an interactive Linux session"),
            "Use focus_mode=\"auto\" or \"foreground\", or run desktopd with --xvfb.",
        ));
    }
    Ok(())
}

fn ensure_open_url_allowed_in_focus_mode(
    session: &SessionKind,
    background: bool,
) -> Result<(), RpcError> {
    if background && !matches!(session, SessionKind::HeadlessXvfb { .. }) {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            "opening a URL with xdg-open on an interactive Linux session may steal foreground focus",
            "Use focus_mode=\"auto\" or \"foreground\", or run desktopd with --xvfb.",
        ));
    }
    Ok(())
}

pub(crate) fn check_stop_flag(stop: &AtomicBool) -> Result<(), RpcError> {
    if stop.load(Ordering::Acquire) {
        return Err(RpcError::new(
            ErrorCode::StoppedByUser,
            "action aborted by user stop signal",
        ));
    }
    Ok(())
}

fn focus_target_window_if_needed<FFocused, FFocus, FSettle>(
    window_id: Option<u32>,
    focus_mode: FocusMode,
    stop: &AtomicBool,
    focused_window_id: FFocused,
    focus_window: FFocus,
    settle: FSettle,
) -> Result<(), RpcError>
where
    FFocused: FnOnce() -> Option<u32>,
    FFocus: FnOnce(u32) -> Result<(), RpcError>,
    FSettle: FnOnce(Duration) -> Result<(), RpcError>,
{
    if focus_mode == FocusMode::Background {
        return Ok(());
    }
    let Some(wid) = window_id else {
        return Ok(());
    };
    check_stop_flag(stop)?;
    if focused_window_id() == Some(wid) {
        return Ok(());
    }
    match focus_window(wid) {
        Ok(()) => settle(REF_FOCUS_SETTLE_DELAY),
        Err(err) if err.code == ErrorCode::StoppedByUser => Err(err),
        Err(err) if current_session_output().is_some() => Err(err),
        Err(err) => {
            tracing::debug!(
                window_id = wid,
                error = %err,
                "best-effort window focus before ref HID fallback failed"
            );
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn click_ref_with<FAction, FFocused, FFocus, FSettle, FResolve, FClick>(
    refs: &LinuxRefStore,
    stop: &AtomicBool,
    ref_id: &str,
    button: MouseButton,
    count: u8,
    mods: Modifiers,
    click_mode: ClickMode,
    focus_mode: FocusMode,
    do_action: FAction,
    focused_window_id: FFocused,
    focus_window: FFocus,
    settle: FSettle,
    resolve_entry: FResolve,
    click_point: FClick,
) -> Result<StepExecInfo, RpcError>
where
    FAction: FnOnce(&atspi::AtSpiRefEntry) -> Result<bool, RpcError>,
    FFocused: FnOnce() -> Option<u32>,
    FFocus: FnOnce(u32) -> Result<(), RpcError>,
    FSettle: FnOnce(Duration) -> Result<(), RpcError>,
    FResolve: FnOnce(&str, atspi::AtSpiRefEntry) -> Result<ResolvedRef, RpcError>,
    FClick: FnOnce(Point) -> Result<StepExecInfo, RpcError>,
{
    let entry = refs.get(ref_id)?;
    let try_semantic = click_mode != ClickMode::Pointer
        && button == MouseButton::Left
        && count <= 1
        && mods.is_empty()
        && focus_mode != FocusMode::Foreground
        && !entry.bus_name.is_empty()
        && !entry.object_path.is_empty()
        && entry.actions.contains(&ElementAction::Press);

    if try_semantic {
        match do_action(&entry) {
            Ok(true) => {
                return Ok(StepExecInfo {
                    detail: format!("AT-SPI DoAction on {ref_id}"),
                    used_background: true,
                });
            }
            Ok(false) => {}
            Err(err) if matches!(err.code, ErrorCode::Timeout | ErrorCode::StoppedByUser) => {
                return Err(err);
            }
            Err(err) => {
                tracing::debug!(
                    ref_id,
                    code = ?err.code,
                    error = %err,
                    "AT-SPI DoAction failed; falling back"
                );
            }
        }
    }

    if click_mode == ClickMode::Semantic || focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            format!("element {ref_id} does not support background AT-SPI Action"),
            "Use focus_mode=\"auto\" or click_mode=\"pointer\" to click its bounds.",
        ));
    }

    focus_target_window_if_needed(
        entry.window_id,
        focus_mode,
        stop,
        focused_window_id,
        focus_window,
        settle,
    )?;

    let resolved = resolve_entry(ref_id, entry)?;
    let bounds = resolved.bounds.filter(|r| !r.is_empty()).ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::NotFound,
            format!("element {ref_id} has no bounding box to click"),
            "Take a screenshot and click explicit coordinates or pick a bounded element.",
        )
    })?;
    click_point(bounds.center())
}

struct ScrollRefHooks<FFocused, FFocus, FSettle, FResolve, FScroll> {
    focused_window_id: FFocused,
    focus_window: FFocus,
    settle: FSettle,
    resolve_entry: FResolve,
    scroll_point: FScroll,
}

fn scroll_ref_with<'a, FFocused, FFocus, FSettle, FResolve, FScroll>(
    session: &SessionKind,
    refs: &LinuxRefStore,
    stop: &AtomicBool,
    ref_id: &'a str,
    focus_mode: FocusMode,
    hooks: ScrollRefHooks<FFocused, FFocus, FSettle, FResolve, FScroll>,
) -> Result<StepExecInfo, RpcError>
where
    FFocused: FnOnce() -> Option<u32>,
    FFocus: FnOnce(u32) -> Result<(), RpcError>,
    FSettle: FnOnce(Duration) -> Result<(), RpcError>,
    FResolve: FnOnce(&'a str, atspi::AtSpiRefEntry) -> Result<ResolvedRef, RpcError>,
    FScroll: FnOnce(Point) -> Result<StepExecInfo, RpcError>,
{
    let entry = refs.get(ref_id)?;
    ensure_hid_allowed_in_focus_mode(session, "scroll", focus_mode)?;
    check_stop_flag(stop)?;
    focus_target_window_if_needed(
        entry.window_id,
        focus_mode,
        stop,
        hooks.focused_window_id,
        hooks.focus_window,
        hooks.settle,
    )?;
    let resolved = (hooks.resolve_entry)(ref_id, entry)?;
    let bounds = resolved.bounds.filter(|b| !b.is_empty()).ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::StaleRef,
            format!("{ref_id} has no visible bounding box"),
            "Take a fresh snapshot or scroll an explicit coordinate.",
        )
    })?;
    (hooks.scroll_point)(bounds.center())
}

struct FocusResolveHooks<FFocused, FFocus, FSettle, FResolve> {
    focused_window_id: FFocused,
    focus_window: FFocus,
    settle: FSettle,
    resolve_entry: FResolve,
}

fn focus_and_resolve_ref_bounds<FFocused, FFocus, FSettle, FResolve>(
    rid: &str,
    entry: atspi::AtSpiRefEntry,
    focus_mode: FocusMode,
    stop: &AtomicBool,
    for_submit: bool,
    hooks: FocusResolveHooks<FFocused, FFocus, FSettle, FResolve>,
) -> Result<Rect, RpcError>
where
    FFocused: FnOnce() -> Option<u32>,
    FFocus: FnOnce(u32) -> Result<(), RpcError>,
    FSettle: FnOnce(Duration) -> Result<(), RpcError>,
    FResolve: FnOnce(&str, atspi::AtSpiRefEntry) -> Result<ResolvedRef, RpcError>,
{
    focus_target_window_if_needed(
        entry.window_id,
        focus_mode,
        stop,
        hooks.focused_window_id,
        hooks.focus_window,
        hooks.settle,
    )?;
    let resolved = (hooks.resolve_entry)(rid, entry)?;
    resolved.bounds.filter(|r| !r.is_empty()).ok_or_else(|| {
        if for_submit {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!(
                    "set {rid} via AT-SPI SetTextContents, but element {rid} has no visible bounding box to focus for Return submission"
                ),
                "Take a fresh snapshot, pick a bounded element, or pass submit=false and send Return separately.",
            )
        } else {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("element {rid} has no visible bounding box to focus for text entry"),
                "Take a fresh snapshot, pick a bounded element, or omit ref_id to type into the currently focused control.",
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn set_text_with<FEditable, FFocused, FFocus, FSettle, FResolve, FSubmit, FHid>(
    session: &SessionKind,
    refs: &LinuxRefStore,
    stop: &AtomicBool,
    ref_id: Option<&str>,
    text: &str,
    replace: bool,
    submit: bool,
    method: TextMethod,
    focus_mode: FocusMode,
    set_editable_text: FEditable,
    focused_window_id: FFocused,
    focus_window: FFocus,
    settle: FSettle,
    resolve_entry: FResolve,
    submit_return: FSubmit,
    run_hid: FHid,
) -> Result<StepExecInfo, RpcError>
where
    FEditable: FnOnce(&atspi::AtSpiRefEntry, &str, bool) -> Result<bool, RpcError>,
    FFocused: FnOnce() -> Option<u32>,
    FFocus: FnOnce(u32) -> Result<(), RpcError>,
    FSettle: FnOnce(Duration) -> Result<(), RpcError>,
    FResolve: FnOnce(&str, atspi::AtSpiRefEntry) -> Result<ResolvedRef, RpcError>,
    FSubmit: FnOnce(Rect) -> Result<(), RpcError>,
    FHid: FnOnce(Option<Rect>) -> Result<StepExecInfo, RpcError>,
{
    // Tier 1: Background AT-SPI2 EditableText.SetTextContents (zero focus steal!).
    let mut resolved_entry = None;
    if let Some(rid) = ref_id
        && matches!(method, TextMethod::Auto | TextMethod::Ax)
    {
        let entry = refs.get(rid)?;
        // AT-SPI2 has no semantic confirm/submit action, so submit=true always requires HID Return.
        // Fail closed before mutating text whenever Return input is disallowed.
        if submit {
            if focus_mode == FocusMode::Background
                && !matches!(session, SessionKind::HeadlessXvfb { .. })
            {
                return Err(RpcError::with_next(
                    ErrorCode::RequiresFocus,
                    format!(
                        "submitting {rid} requires physical Return input on an interactive Linux session"
                    ),
                    "Retry with focus_mode=\"auto\" or focus_mode=\"foreground\", run desktopd with --xvfb, or pass submit=false.",
                ));
            }
            if method == TextMethod::Ax {
                return Err(RpcError::with_next(
                    ErrorCode::RequiresFocus,
                    format!(
                        "submitting {rid} requires Return key input which is unavailable under method=\"ax\""
                    ),
                    "Retry with method=\"auto\" to allow Return key submission, or pass submit=false.",
                ));
            }
        }
        let try_editable = !entry.bus_name.is_empty()
            && !entry.object_path.is_empty()
            && entry.actions.contains(&ElementAction::SetValue);
        if try_editable {
            check_stop_flag(stop)?;
            match set_editable_text(&entry, text, replace) {
                Ok(true) => {
                    if !submit {
                        return Ok(StepExecInfo {
                            detail: format!(
                                "AT-SPI SetTextContents on {rid} ({} chars)",
                                text.chars().count()
                            ),
                            used_background: true,
                        });
                    }
                    check_stop_flag(stop)?;
                    let bounds = focus_and_resolve_ref_bounds(
                        rid,
                        entry,
                        focus_mode,
                        stop,
                        true,
                        FocusResolveHooks {
                            focused_window_id,
                            focus_window,
                            settle,
                            resolve_entry,
                        },
                    )?;
                    submit_return(bounds)?;
                    return Ok(StepExecInfo {
                        detail: format!(
                            "AT-SPI SetTextContents + Return on {rid} ({} chars)",
                            text.chars().count()
                        ),
                        used_background: false,
                    });
                }
                Ok(false) => {}
                Err(err) if matches!(err.code, ErrorCode::Timeout | ErrorCode::StoppedByUser) => {
                    return Err(err);
                }
                Err(err) => {
                    tracing::debug!(
                        ref_id = rid,
                        code = ?err.code,
                        error = %err,
                        "AT-SPI SetTextContents failed; falling back"
                    );
                }
            }
        }
        if method == TextMethod::Ax {
            return Err(RpcError::with_next(
                ErrorCode::RequiresFocus,
                format!("background AT-SPI text entry unavailable for {rid}"),
                "Use focus_mode=\"auto\" or method=\"auto\" to fall back to clipboard paste / XTest.",
            ));
        }
        resolved_entry = Some(entry);
    } else if method == TextMethod::Ax {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "method=\"ax\" requires a target ref_id on Linux",
            "Pass ref_id from snapshot or use method=\"auto\", \"type\", or \"paste\".",
        ));
    }

    ensure_hid_allowed_in_focus_mode(session, "text entry", focus_mode)?;

    // Resolve ref_id for all HID methods (Auto fallback, Type, and Paste) so we focus the
    // target window and control rather than typing into whichever widget happens to hold focus.
    let focus_bounds = if let Some(rid) = ref_id {
        let entry = match resolved_entry {
            Some(entry) => entry,
            None => refs.get(rid)?,
        };
        Some(focus_and_resolve_ref_bounds(
            rid,
            entry,
            focus_mode,
            stop,
            false,
            FocusResolveHooks {
                focused_window_id,
                focus_window,
                settle,
                resolve_entry,
            },
        )?)
    } else {
        None
    };

    run_hid(focus_bounds)
}

fn x11_enter_text_with<FType, FPaste>(
    stop: &AtomicBool,
    text: &str,
    method: TextMethod,
    type_text: FType,
    paste_text: FPaste,
) -> Result<StepExecInfo, RpcError>
where
    FType: FnOnce() -> Result<usize, RpcError>,
    FPaste: FnOnce() -> Result<(), RpcError>,
{
    check_stop_flag(stop)?;
    let is_short_single_line_ascii =
        text.len() <= 16 && text.is_ascii() && !text.contains('\n') && !text.contains('\r');
    let detail = match method {
        TextMethod::Type => {
            let n = type_text()?;
            format!("xtest typed {n} chars")
        }
        TextMethod::Paste => {
            paste_text()?;
            format!("clipboard pasted {} chars", text.chars().count())
        }
        TextMethod::Auto | TextMethod::Ax => {
            if is_short_single_line_ascii {
                let n = type_text()?;
                format!("xtest typed {n} chars")
            } else {
                match paste_text() {
                    Ok(()) => format!("clipboard pasted {} chars", text.chars().count()),
                    Err(err) if err.code == ErrorCode::StoppedByUser => return Err(err),
                    Err(_) => {
                        check_stop_flag(stop)?;
                        let n = type_text()?;
                        format!("xtest typed {n} chars")
                    }
                }
            }
        }
    };
    Ok(StepExecInfo {
        detail,
        used_background: false,
    })
}

fn run_hid_submit_sequence<FClick, FKey, FSettle>(
    stop: &AtomicBool,
    focus_bounds: Rect,
    click_focus: FClick,
    send_key: FKey,
    settle: FSettle,
) -> Result<(), RpcError>
where
    FClick: FnOnce(Point) -> Result<(), RpcError>,
    FKey: FnOnce(KeyCombo) -> Result<(), RpcError>,
    FSettle: FnOnce(Duration) -> Result<(), RpcError>,
{
    check_stop_flag(stop)?;
    click_focus(focus_bounds.center())?;
    settle(HID_CLICK_FOCUS_SETTLE)?;
    check_stop_flag(stop)?;
    send_key(KeyCombo {
        key: KeyCode::Return,
        modifiers: Modifiers::default(),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_hid_text_sequence<FClick, FKey, FSettle, FEnter>(
    stop: &AtomicBool,
    focus_bounds: Option<Rect>,
    replace: bool,
    submit: bool,
    click_focus: FClick,
    mut send_key: FKey,
    mut settle: FSettle,
    enter_text: FEnter,
) -> Result<StepExecInfo, RpcError>
where
    FClick: FnOnce(Point) -> Result<(), RpcError>,
    FKey: FnMut(KeyCombo) -> Result<(), RpcError>,
    FSettle: FnMut(Duration) -> Result<(), RpcError>,
    FEnter: FnOnce() -> Result<StepExecInfo, RpcError>,
{
    check_stop_flag(stop)?;
    if let Some(bounds) = focus_bounds {
        click_focus(bounds.center())?;
        settle(HID_CLICK_FOCUS_SETTLE)?;
        check_stop_flag(stop)?;
    }
    if replace {
        send_key(KeyCombo {
            key: KeyCode::A,
            modifiers: Modifiers {
                ctrl: true,
                ..Modifiers::default()
            },
        })?;
        settle(HID_SELECT_ALL_SETTLE)?;
        check_stop_flag(stop)?;
    }
    let info = enter_text()?;
    if submit {
        check_stop_flag(stop)?;
        send_key(KeyCombo {
            key: KeyCode::Return,
            modifiers: Modifiers::default(),
        })?;
    }
    Ok(info)
}

#[cfg(test)]
mod x11_cache_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;

    struct FakeConn {
        id: usize,
        alive: Arc<AtomicBool>,
    }

    #[test]
    fn cached_read_reuses_live_conn_proactively_replaces_stale_and_retries_mid_call_drop() {
        let cache = Mutex::new(None);
        let connects = AtomicUsize::new(0);
        let first_alive = Arc::new(AtomicBool::new(true));
        let second_alive = Arc::new(AtomicBool::new(true));
        let third_alive = Arc::new(AtomicBool::new(true));

        let make_conn = || {
            let id = connects.fetch_add(1, Ordering::SeqCst) + 1;
            let alive = match id {
                1 => Arc::clone(&first_alive),
                2 => Arc::clone(&second_alive),
                _ => Arc::clone(&third_alive),
            };
            Ok(FakeConn { id, alive })
        };

        // Initial connect + reuse on healthy connection (no second connect).
        let id1 = run_cached_read(
            &cache,
            make_conn,
            |c| c.alive.load(Ordering::SeqCst),
            |c| Ok(c.id),
        )
        .unwrap();
        let id2 = run_cached_read(
            &cache,
            make_conn,
            |c| c.alive.load(Ordering::SeqCst),
            |c| Ok(c.id),
        )
        .unwrap();
        assert_eq!((id1, id2), (1, 1));
        assert_eq!(connects.load(Ordering::SeqCst), 1);

        // Application error on a healthy connection must neither reconnect nor retry.
        let mut app_err_calls = 0usize;
        let err = run_cached_read::<FakeConn, ()>(
            &cache,
            make_conn,
            |c| c.alive.load(Ordering::SeqCst),
            |_| {
                app_err_calls += 1;
                Err(RpcError::new(ErrorCode::NotFound, "missing window"))
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(app_err_calls, 1);
        assert_eq!(connects.load(Ordering::SeqCst), 1);

        // Stale cached connection is proactively replaced BEFORE running `op`, so queries that
        // never return `Err` (like displays/windows/screen_state) still recover cleanly.
        first_alive.store(false, Ordering::SeqCst);
        let id3 = run_cached_read(
            &cache,
            make_conn,
            |c| c.alive.load(Ordering::SeqCst),
            |c| Ok(c.id),
        )
        .unwrap();
        assert_eq!(id3, 2);
        assert_eq!(connects.load(Ordering::SeqCst), 2);

        // Connection that dies mid-call triggers a single reconnect and retries the read.
        let mut op_calls = 0usize;
        let id4 = run_cached_read(
            &cache,
            make_conn,
            |c| c.alive.load(Ordering::SeqCst),
            |c| {
                op_calls += 1;
                if c.id == 2 {
                    c.alive.store(false, Ordering::SeqCst);
                    Err(RpcError::new(ErrorCode::BackendError, "connection reset"))
                } else {
                    Ok(c.id)
                }
            },
        )
        .unwrap();
        assert_eq!(id4, 3);
        assert_eq!(op_calls, 2);
        assert_eq!(connects.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn cached_action_replaces_stale_conn_and_evicts_mid_call_drop_without_retrying() {
        let first_alive = Arc::new(AtomicBool::new(false));
        let second_alive = Arc::new(AtomicBool::new(true));
        let third_alive = Arc::new(AtomicBool::new(true));
        let cache = Mutex::new(Some(FakeConn {
            id: 1,
            alive: Arc::clone(&first_alive),
        }));
        let connects = AtomicUsize::new(1);

        let make_conn = || {
            let id = connects.fetch_add(1, Ordering::SeqCst) + 1;
            let alive = match id {
                2 => Arc::clone(&second_alive),
                _ => Arc::clone(&third_alive),
            };
            Ok(FakeConn { id, alive })
        };

        // Pre-call health check replaces stale connection #1 with #2 before running action.
        let id = run_cached_action(
            &cache,
            make_conn,
            |c| c.alive.load(Ordering::SeqCst),
            |c| Ok(c.id),
        )
        .unwrap();
        assert_eq!(id, 2);
        assert_eq!(connects.load(Ordering::SeqCst), 2);

        // Mid-call drop evicts cached connection #2 without re-executing the mutating action.
        let mut action_calls = 0usize;
        let err = run_cached_action::<FakeConn, ()>(
            &cache,
            make_conn,
            |c| c.alive.load(Ordering::SeqCst),
            |c| {
                action_calls += 1;
                c.alive.store(false, Ordering::SeqCst);
                Err(RpcError::new(ErrorCode::BackendError, "broken pipe"))
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert_eq!(action_calls, 1);
        assert!(cache.lock().unwrap().is_none());

        // Subsequent action reconnects cleanly to #3.
        let next_id = run_cached_action(
            &cache,
            make_conn,
            |c| c.alive.load(Ordering::SeqCst),
            |c| Ok(c.id),
        )
        .unwrap();
        assert_eq!(next_id, 3);
        assert_eq!(connects.load(Ordering::SeqCst), 3);
    }

    fn backend_with_session(session: SessionKind) -> LinuxBackend {
        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        entries.insert(
            "@e1".into(),
            atspi::AtSpiRefEntry {
                ref_id: "@e1".into(),
                bus_name: String::new(),
                object_path: String::new(),
                app: AppInfo {
                    name: "TestApp".into(),
                    bundle_id: None,
                    pid: Some(100),
                    path: None,
                    running: true,
                },
                window_id: Some(1),
                bounds: Some(Rect {
                    x: 10.0,
                    y: 20.0,
                    width: 100.0,
                    height: 30.0,
                }),
                actions: vec![],
                is_password: false,
                wayland_transform: None,
            },
        );
        refs.insert("s1", entries);
        LinuxBackend {
            session,
            x11_session: Arc::new(Mutex::new(None)),
            managed_xvfb: None,
            hypr_outputs: hyprland::HyprlandOutputRegistry::new(),
            seat_lock: Arc::new(Mutex::new(())),
            stop_flag: Arc::new(AtomicBool::new(false)),
            batch_focus: new_batch_focus_handle(),
            refs,
            reaper: ChildReaper::new(),
        }
    }

    #[test]
    fn resolve_ref_returns_fallback_entry_and_rejects_unknown_ref() {
        let backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        let resolved = backend.resolve_ref("@e1").unwrap();
        assert_eq!(resolved.ref_id, "@e1");
        assert_eq!(resolved.app.name, "TestApp");
        assert_eq!(resolved.window_id, Some(1));
        assert_eq!(
            resolved.bounds,
            Some(Rect {
                x: 10.0,
                y: 20.0,
                width: 100.0,
                height: 30.0,
            })
        );

        let err = backend.resolve_ref("@e999").unwrap_err();
        assert_eq!(err.code, ErrorCode::StaleRef);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
    }

    #[test]
    fn background_focus_mode_rejects_hid_on_interactive_sessions_and_allows_headless_xvfb() {
        let interactive_sessions = [
            SessionKind::X11 {
                display: ":99998".into(),
            },
            SessionKind::Wayland {
                wayland_display: "wayland-test-0".into(),
                xwayland_display: None,
            },
            SessionKind::Wayland {
                wayland_display: "wayland-test-0".into(),
                xwayland_display: Some(":99998".into()),
            },
        ];
        let pt = Point { x: 10.0, y: 20.0 };
        let combo = KeyCombo {
            key: KeyCode::A,
            modifiers: Modifiers::default(),
        };

        for session in &interactive_sessions {
            let backend = backend_with_session(session.clone());

            assert_eq!(
                backend
                    .click_point(
                        pt,
                        MouseButton::Left,
                        1,
                        Modifiers::default(),
                        FocusMode::Background
                    )
                    .unwrap_err()
                    .code,
                ErrorCode::RequiresFocus
            );
            assert_eq!(
                backend
                    .hover_point(pt, FocusMode::Background)
                    .unwrap_err()
                    .code,
                ErrorCode::RequiresFocus
            );
            assert_eq!(
                backend
                    .drag(pt, pt, Modifiers::default(), FocusMode::Background)
                    .unwrap_err()
                    .code,
                ErrorCode::RequiresFocus
            );
            assert_eq!(
                backend
                    .scroll(pt, ScrollDirection::Down, 3, FocusMode::Background)
                    .unwrap_err()
                    .code,
                ErrorCode::RequiresFocus
            );
            assert_eq!(
                backend
                    .scroll_ref("@e1", ScrollDirection::Down, 3, FocusMode::Background)
                    .unwrap_err()
                    .code,
                ErrorCode::RequiresFocus
            );
            assert_eq!(
                backend
                    .key(combo, 1, FocusMode::Background)
                    .unwrap_err()
                    .code,
                ErrorCode::RequiresFocus
            );

            for (ref_id, method) in [
                (None, TextMethod::Auto),
                (None, TextMethod::Type),
                (None, TextMethod::Paste),
                (Some("@e1"), TextMethod::Auto),
                (Some("@e1"), TextMethod::Ax),
                (Some("@e1"), TextMethod::Type),
                (Some("@e1"), TextMethod::Paste),
            ] {
                assert_eq!(
                    backend
                        .set_text(ref_id, "hello", false, false, method, FocusMode::Background)
                        .unwrap_err()
                        .code,
                    ErrorCode::RequiresFocus,
                    "session={session:?} ref_id={ref_id:?} method={method:?}"
                );
            }
            assert_eq!(
                backend
                    .set_text(
                        None,
                        "hello",
                        false,
                        false,
                        TextMethod::Ax,
                        FocusMode::Background
                    )
                    .unwrap_err()
                    .code,
                ErrorCode::InvalidInput,
                "ref-less method=ax must reject before HID fallback"
            );
        }

        // HeadlessXvfb is an isolated virtual desktop: FocusMode::Background must pass the HID guard.
        let xvfb = SessionKind::HeadlessXvfb {
            display: ":99998".into(),
        };
        for op in ["click", "hover", "drag", "scroll", "key", "text entry"] {
            assert!(
                ensure_hid_allowed_in_focus_mode(&xvfb, op, FocusMode::Background).is_ok(),
                "HeadlessXvfb must allow background {op}"
            );
        }
        // Calling through the trait on an unconnected HeadlessXvfb display reaches X11 connect
        // (BackendError) rather than failing the FocusMode::Background guard (RequiresFocus),
        // while explicit method=ax still rejects when AT-SPI is unavailable or ref_id is None.
        let xvfb_backend = backend_with_session(xvfb);
        assert_eq!(xvfb_backend.screen_state(), ScreenState::Unlocked);
        assert_eq!(
            xvfb_backend
                .click_point(
                    pt,
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    FocusMode::Background
                )
                .unwrap_err()
                .code,
            ErrorCode::BackendError
        );
        assert_eq!(
            xvfb_backend
                .scroll_ref("@e1", ScrollDirection::Down, 3, FocusMode::Background)
                .unwrap_err()
                .code,
            ErrorCode::BackendError
        );
        assert_eq!(
            xvfb_backend
                .key(combo, 1, FocusMode::Background)
                .unwrap_err()
                .code,
            ErrorCode::BackendError
        );
        assert_eq!(
            xvfb_backend
                .set_text(
                    None,
                    "hello",
                    false,
                    false,
                    TextMethod::Type,
                    FocusMode::Background
                )
                .unwrap_err()
                .code,
            ErrorCode::BackendError
        );
        assert_eq!(
            xvfb_backend
                .set_text(
                    Some("@e1"),
                    "hello",
                    false,
                    false,
                    TextMethod::Auto,
                    FocusMode::Background
                )
                .unwrap_err()
                .code,
            ErrorCode::BackendError
        );
        assert_eq!(
            xvfb_backend
                .set_text(
                    Some("@e1"),
                    "hello",
                    false,
                    false,
                    TextMethod::Ax,
                    FocusMode::Background
                )
                .unwrap_err()
                .code,
            ErrorCode::RequiresFocus
        );
        assert_eq!(
            xvfb_backend
                .set_text(
                    None,
                    "hello",
                    false,
                    false,
                    TextMethod::Ax,
                    FocusMode::Background
                )
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn set_text_resolves_ref_id_for_type_and_paste_and_propagates_hid_errors() {
        let make_entry = |ref_id: &str, bounds: Option<Rect>| atspi::AtSpiRefEntry {
            ref_id: ref_id.into(),
            bus_name: String::new(),
            object_path: String::new(),
            app: AppInfo {
                name: "TestApp".into(),
                bundle_id: None,
                pid: Some(100),
                path: None,
                running: true,
            },
            window_id: Some(1),
            bounds,
            actions: vec![],
            is_password: false,
            wayland_transform: None,
        };

        // 1. Stale/unknown ref_id must fail with StaleRef, and unbounded/empty/NaN ref_id must
        //    fail closed with NotFound instead of silently typing into an unrelated focused widget.
        for session in [
            SessionKind::X11 {
                display: ":99998".into(),
            },
            SessionKind::Wayland {
                wayland_display: "wayland-test-0".into(),
                xwayland_display: None,
            },
            SessionKind::HeadlessXvfb {
                display: ":99998".into(),
            },
        ] {
            let backend = backend_with_session(session.clone());
            let mut extra = std::collections::HashMap::new();
            extra.insert("@unbounded".into(), make_entry("@unbounded", None));
            extra.insert(
                "@empty".into(),
                make_entry(
                    "@empty",
                    Some(Rect {
                        x: 10.0,
                        y: 20.0,
                        width: 0.0,
                        height: 30.0,
                    }),
                ),
            );
            extra.insert(
                "@nan".into(),
                make_entry(
                    "@nan",
                    Some(Rect {
                        x: f64::NAN,
                        y: 20.0,
                        width: 100.0,
                        height: 30.0,
                    }),
                ),
            );
            backend.refs.insert("s2", extra);

            for method in [TextMethod::Auto, TextMethod::Type, TextMethod::Paste] {
                let stale_err = backend
                    .set_text(
                        Some("@stale"),
                        "hello",
                        false,
                        false,
                        method,
                        FocusMode::Auto,
                    )
                    .unwrap_err();
                assert_eq!(
                    stale_err.code,
                    ErrorCode::StaleRef,
                    "session={session:?} method={method:?} must validate ref_id before HID entry"
                );

                for bad_ref in ["@unbounded", "@empty", "@nan"] {
                    let bounds_err = backend
                        .set_text(Some(bad_ref), "hello", true, true, method, FocusMode::Auto)
                        .unwrap_err();
                    assert_eq!(
                        bounds_err.code,
                        ErrorCode::NotFound,
                        "session={session:?} method={method:?} ref={bad_ref} must fail closed without valid bounds"
                    );
                }
            }
        }

        // 2. Pure Wayland LinuxBackend::set_text honors stop_flag immediately before running tools.
        let wayland_backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        });
        wayland_backend.stop_flag.store(true, Ordering::Release);
        let stopped_err = wayland_backend
            .set_text(
                Some("@e1"),
                "hello",
                true,
                true,
                TextMethod::Type,
                FocusMode::Auto,
            )
            .unwrap_err();
        assert_eq!(stopped_err.code, ErrorCode::StoppedByUser);

        // 3. Full HID sequence clicks target center, sends Ctrl+A, enters text, then sends Return.
        let stop = AtomicBool::new(false);
        let rect = Rect {
            x: 10.0,
            y: 20.0,
            width: 100.0,
            height: 30.0,
        };
        let events = std::cell::RefCell::new(Vec::new());
        let info = run_hid_text_sequence(
            &stop,
            Some(rect),
            true,
            true,
            |pt| {
                events
                    .borrow_mut()
                    .push(format!("click({:.0},{:.0})", pt.x, pt.y));
                Ok(())
            },
            |combo| {
                events.borrow_mut().push(format!(
                    "key({:?},ctrl={})",
                    combo.key, combo.modifiers.ctrl
                ));
                Ok(())
            },
            |dur| {
                events
                    .borrow_mut()
                    .push(format!("sleep({}ms)", dur.as_millis()));
                Ok(())
            },
            || {
                events.borrow_mut().push("enter".into());
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert_eq!(info.detail, "typed");
        assert_eq!(
            events.into_inner(),
            vec![
                "click(60,35)",
                "sleep(30ms)",
                "key(A,ctrl=true)",
                "sleep(15ms)",
                "enter",
                "key(Return,ctrl=false)"
            ]
        );

        // 4. Latching stop mid-sequence (after focus click) aborts in abortable click settle
        //    before Ctrl+A / text / Return.
        let mid_stop = AtomicBool::new(false);
        let err = run_hid_text_sequence(
            &mid_stop,
            Some(rect),
            true,
            true,
            |_| {
                mid_stop.store(true, Ordering::Release);
                Ok(())
            },
            |_| unreachable!("must abort before Ctrl+A when stop is latched after click"),
            |dur| wayland::sleep_abortable(&mid_stop, dur),
            || unreachable!("must abort before text entry when stop is latched"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 4b. Latching stop after Ctrl+A aborts in abortable select-all settle before text entry.
        let replace_stop = AtomicBool::new(false);
        let err = run_hid_text_sequence(
            &replace_stop,
            None,
            true,
            true,
            |_| unreachable!("no focus bounds"),
            |combo| {
                assert_eq!(combo.key, KeyCode::A);
                replace_stop.store(true, Ordering::Release);
                Ok(())
            },
            |dur| wayland::sleep_abortable(&replace_stop, dur),
            || unreachable!("must abort before text entry when stop is latched after Ctrl+A"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 5. Error during focus click aborts before settle, Ctrl+A, text entry, or Return.
        let mut entered = false;
        let err = run_hid_text_sequence(
            &stop,
            Some(rect),
            true,
            true,
            |_| Err(RpcError::new(ErrorCode::StoppedByUser, "stopped on click")),
            |_| unreachable!("must not send keys after focus click failure"),
            |_| unreachable!("must not sleep after focus click failure"),
            || {
                entered = true;
                Ok(StepExecInfo {
                    detail: String::new(),
                    used_background: false,
                })
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(!entered);

        // 6. Error during replace (Ctrl+A) propagates and prevents settle, text entry, and Return.
        let mut entered_after_replace_err = false;
        let err = run_hid_text_sequence(
            &stop,
            Some(rect),
            true,
            true,
            |_| Ok(()),
            |combo| {
                assert_eq!(combo.key, KeyCode::A);
                Err(RpcError::new(ErrorCode::StoppedByUser, "stopped on Ctrl+A"))
            },
            |dur| {
                assert_eq!(dur, HID_CLICK_FOCUS_SETTLE);
                Ok(())
            },
            || {
                entered_after_replace_err = true;
                Ok(StepExecInfo {
                    detail: String::new(),
                    used_background: false,
                })
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(!entered_after_replace_err);

        // 7. Error during submit (Return) propagates instead of returning Ok.
        let err = run_hid_text_sequence(
            &stop,
            None,
            false,
            true,
            |_| unreachable!("no focus bounds"),
            |combo| {
                assert_eq!(combo.key, KeyCode::Return);
                Err(RpcError::new(ErrorCode::BackendError, "wtype missing"))
            },
            |_| unreachable!("no settle when focus_bounds is None and replace is false"),
            || {
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
    }

    #[test]
    fn x11_enter_text_with_routes_multiline_short_ascii_and_propagates_stopped_by_user() {
        let stop = AtomicBool::new(false);

        // 0. Pre-latched stop aborts immediately before type or paste.
        let stopped = AtomicBool::new(true);
        let err = x11_enter_text_with(
            &stopped,
            "hi",
            TextMethod::Auto,
            || unreachable!("must not type when stop is latched"),
            || unreachable!("must not paste when stop is latched"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 1. Explicit Type never invokes paste, even for long/non-ASCII/multiline text.
        let info = x11_enter_text_with(
            &stop,
            "line1\nline2",
            TextMethod::Type,
            || Ok(11),
            || unreachable!("Type must not paste"),
        )
        .unwrap();
        assert_eq!(info.detail, "xtest typed 11 chars");
        assert!(!info.used_background);

        // 2. Explicit Paste invokes paste and propagates errors without falling back to type.
        let info = x11_enter_text_with(
            &stop,
            "hi",
            TextMethod::Paste,
            || unreachable!("Paste must not type"),
            || Ok(()),
        )
        .unwrap();
        assert_eq!(info.detail, "clipboard pasted 2 chars");

        let err = x11_enter_text_with(
            &stop,
            "hi",
            TextMethod::Paste,
            || unreachable!("Paste must not fall back to type"),
            || Err(RpcError::new(ErrorCode::BackendError, "xclip missing")),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);

        // 3. Auto uses XTest typing for short single-line ASCII (up to 16 bytes, no \n or \r).
        for short_text in ["hello world", "0123456789abcdef"] {
            let info = x11_enter_text_with(
                &stop,
                short_text,
                TextMethod::Auto,
                || Ok(short_text.len()),
                || unreachable!("short single-line ASCII Auto should type"),
            )
            .unwrap();
            assert_eq!(
                info.detail,
                format!("xtest typed {} chars", short_text.len())
            );
        }

        // 4. Auto routes short multiline ASCII (\n, \r, \r\n), Unicode, and >16-byte ASCII
        //    through clipboard paste first (avoiding accidental XK_Return form submits).
        for text in [
            "a\nb",
            "a\rb",
            "a\r\nb",
            "café",
            "more than sixteen ascii chars",
        ] {
            for method in [TextMethod::Auto, TextMethod::Ax] {
                let pasted = x11_enter_text_with(
                    &stop,
                    text,
                    method,
                    || unreachable!("paste succeeded; should not type"),
                    || Ok(()),
                )
                .unwrap();
                assert_eq!(
                    pasted.detail,
                    format!("clipboard pasted {} chars", text.chars().count())
                );

                // Non-stop paste failure falls back to XTest typing.
                let fallback = x11_enter_text_with(
                    &stop,
                    text,
                    method,
                    || Ok(text.chars().count()),
                    || Err(RpcError::new(ErrorCode::BackendError, "xclip missing")),
                )
                .unwrap();
                assert_eq!(
                    fallback.detail,
                    format!("xtest typed {} chars", text.chars().count())
                );

                // StoppedByUser from paste propagates immediately without falling back to type.
                let stopped_err = x11_enter_text_with(
                    &stop,
                    text,
                    method,
                    || unreachable!("must not fall back to type_text after StoppedByUser"),
                    || Err(RpcError::new(ErrorCode::StoppedByUser, "stopped")),
                )
                .unwrap_err();
                assert_eq!(stopped_err.code, ErrorCode::StoppedByUser);

                // Concurrent stop latched during a failing paste aborts before fallback type.
                let concurrent_stop = AtomicBool::new(false);
                let concurrent_err = x11_enter_text_with(
                    &concurrent_stop,
                    text,
                    method,
                    || unreachable!("must not fall back to type_text after concurrent stop"),
                    || {
                        concurrent_stop.store(true, Ordering::Release);
                        Err(RpcError::new(ErrorCode::BackendError, "xclip failed"))
                    },
                )
                .unwrap_err();
                assert_eq!(concurrent_err.code, ErrorCode::StoppedByUser);
            }
        }
    }

    fn make_test_ref_entry(
        ref_id: &str,
        bus_name: &str,
        object_path: &str,
        bounds: Option<Rect>,
        wayland_transform: Option<atspi::WaylandAtSpiTransform>,
    ) -> atspi::AtSpiRefEntry {
        atspi::AtSpiRefEntry {
            ref_id: ref_id.into(),
            bus_name: bus_name.into(),
            object_path: object_path.into(),
            app: AppInfo {
                name: "TestApp".into(),
                bundle_id: None,
                pid: Some(100),
                path: None,
                running: true,
            },
            window_id: Some(1),
            bounds,
            actions: vec![],
            is_password: false,
            wayland_transform,
        }
    }

    #[test]
    fn click_ref_refreshes_live_bounds_propagates_stale_and_timeout_and_preserves_fallback_refs() {
        const ENABLED: u32 = 1u32 << atspi::ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << atspi::ATSPI_STATE_SENSITIVE_BIT;
        const DEFUNCT: u32 = 1u32 << atspi::ATSPI_STATE_DEFUNCT_BIT;

        let cached = Rect {
            x: 10.0,
            y: 20.0,
            width: 80.0,
            height: 30.0,
        };
        let moved = Rect {
            x: 200.0,
            y: 310.0,
            width: 100.0,
            height: 30.0,
        };
        let wayland_cached = Rect {
            x: 22.0,
            y: 80.0,
            width: 30.0,
            height: 28.0,
        };
        let wayland_live_local = Rect {
            x: 40.0,
            y: 62.0,
            width: 36.0,
            height: 28.0,
        };

        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        let mut e1 = make_test_ref_entry(
            "@e1",
            ":1.42",
            "/org/a11y/atspi/accessible/1",
            Some(cached),
            None,
        );
        e1.actions = vec![ElementAction::Press];
        entries.insert("@e1".into(), e1);
        entries.insert(
            "@e2".into(),
            make_test_ref_entry(
                "@e2",
                ":1.42",
                "/org/a11y/atspi/accessible/2",
                Some(wayland_cached),
                Some(atspi::WaylandAtSpiTransform::window_local(12.0, 38.0)),
            ),
        );
        entries.insert(
            "@fallback".into(),
            make_test_ref_entry("@fallback", "", "", Some(cached), None),
        );
        refs.insert("s1", entries);

        // 1. AT-SPI2 ref moves after snapshot: both Auto fallback (do_action -> Ok(false)) and
        //    explicit Pointer mode refresh live GetExtents(0) bounds and click the moved center.
        let stop = AtomicBool::new(false);
        for mode in [ClickMode::Auto, ClickMode::Pointer] {
            let mut action_called = false;
            let mut clicked_pt = None;
            let info = click_ref_with(
                &refs,
                &stop,
                "@e1",
                MouseButton::Left,
                1,
                Modifiers::default(),
                mode,
                FocusMode::Auto,
                |_| {
                    action_called = true;
                    Ok(false)
                },
                || Some(1),
                |_| unreachable!("already focused"),
                |_| unreachable!("already focused"),
                |rid, entry| {
                    atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                        rid,
                        entry,
                        atspi::ATSPI_CALL_TIMEOUT,
                        || async { Some(vec![ENABLED | SENSITIVE, 0]) },
                        || async { Some(moved) },
                    ))
                },
                |pt| {
                    clicked_pt = Some(pt);
                    Ok(StepExecInfo {
                        detail: "clicked".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
            assert!(!info.used_background);
            assert_eq!(action_called, mode == ClickMode::Auto);
            assert_eq!(clicked_pt, Some(moved.center()));
        }

        // 2. Wayland AT-SPI2 ref re-applies window_local_offset to live GetExtents(0), and falls
        //    back to cached bounds without double-applying offset when live extents are absent.
        let mut clicked_pt = None;
        click_ref_with(
            &refs,
            &stop,
            "@e2",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    atspi::ATSPI_CALL_TIMEOUT,
                    || async { Some(vec![ENABLED | SENSITIVE, 0]) },
                    || async { Some(wayland_live_local) },
                ))
            },
            |pt| {
                clicked_pt = Some(pt);
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert_eq!(clicked_pt, Some(Point { x: 70.0, y: 114.0 }));

        // 2b. 2x HiDPI Wayland AT-SPI2 ref divides live raw physical GetExtents(0) by monitor
        //     scale (2.0) and adds logical window origin before dispatching pointer clicks.
        let hidpi_refs = LinuxRefStore::new();
        let mut hidpi_entries = std::collections::HashMap::new();
        hidpi_entries.insert(
            "@e9".into(),
            make_test_ref_entry(
                "@e9",
                ":1.42",
                "/org/a11y/atspi/accessible/9",
                Some(Rect {
                    x: 112.0,
                    y: 88.0,
                    width: 80.0,
                    height: 30.0,
                }),
                Some(atspi::WaylandAtSpiTransform {
                    scale: 2.0,
                    offset: (12.0, 38.0),
                    window_local: true,
                }),
            ),
        );
        hidpi_refs.insert("s_hidpi", hidpi_entries);
        let mut hidpi_clicked_pt = None;
        click_ref_with(
            &hidpi_refs,
            &stop,
            "@e9",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    atspi::ATSPI_CALL_TIMEOUT,
                    || async { Some(vec![ENABLED | SENSITIVE, 0]) },
                    || async {
                        // Raw 2x physical bounds for logical (100, 50, 80, 30) inside window at (12, 38).
                        Some(Rect {
                            x: 200.0,
                            y: 100.0,
                            width: 160.0,
                            height: 60.0,
                        })
                    },
                ))
            },
            |pt| {
                hidpi_clicked_pt = Some(pt);
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        // Logical rect = (112, 88, 80, 30) => center = (152, 103) (NOT raw 2x (280, 130)).
        assert_eq!(hidpi_clicked_pt, Some(Point { x: 152.0, y: 103.0 }));

        let mut clicked_pt = None;
        click_ref_with(
            &refs,
            &stop,
            "@e2",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    atspi::ATSPI_CALL_TIMEOUT,
                    || async { Some(vec![ENABLED | SENSITIVE, 0]) },
                    || async { None },
                ))
            },
            |pt| {
                clicked_pt = Some(pt);
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert_eq!(clicked_pt, Some(wayland_cached.center()));

        // 3. Defunct or vanished AT-SPI2 ref propagates StaleRef without clicking stale bounds.
        for states in [None, Some(vec![DEFUNCT, 0])] {
            let err = click_ref_with(
                &refs,
                &stop,
                "@e1",
                MouseButton::Left,
                1,
                Modifiers::default(),
                ClickMode::Auto,
                FocusMode::Auto,
                |_| Ok(false),
                || Some(1),
                |_| unreachable!("already focused"),
                |_| unreachable!("already focused"),
                |rid, entry| {
                    atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                        rid,
                        entry,
                        atspi::ATSPI_CALL_TIMEOUT,
                        || async move { states },
                        || async { Some(moved) },
                    ))
                },
                |_| unreachable!("stale ref must not invoke click_point"),
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::StaleRef);
            assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        }

        // 4. Stalled GetState or GetExtents propagates Timeout without clicking stale bounds.
        let short = Duration::from_millis(30);
        let err = click_ref_with(
            &refs,
            &stop,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    short,
                    std::future::pending::<Option<Vec<u32>>>,
                    || async { Some(moved) },
                ))
            },
            |_| unreachable!("timed-out GetState must not invoke click_point"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));

        let err = click_ref_with(
            &refs,
            &stop,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    short,
                    || async { Some(vec![ENABLED, 0]) },
                    std::future::pending::<Option<Rect>>,
                ))
            },
            |_| unreachable!("timed-out GetExtents must not invoke click_point"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));

        // 5. Successful background DoAction skips live bounds probing and pointer click.
        let info = click_ref_with(
            &refs,
            &stop,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Auto,
            FocusMode::Auto,
            |_| Ok(true),
            || unreachable!("semantic DoAction success must not query focused window"),
            |_| unreachable!("semantic DoAction success must not focus window"),
            |_| unreachable!("semantic DoAction success must not sleep"),
            |_, _| unreachable!("semantic DoAction success must not probe live bounds"),
            |_| unreachable!("semantic DoAction success must not click pointer"),
        )
        .unwrap();
        assert!(info.used_background);

        // 6. Fallback non-AT-SPI2 ref uses real atspi::resolve_entry without D-Bus probes.
        let mut fallback_pt = None;
        click_ref_with(
            &refs,
            &stop,
            "@fallback",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Auto,
            FocusMode::Auto,
            |_| unreachable!("fallback ref has no AT-SPI handle"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            atspi::resolve_entry,
            |pt| {
                fallback_pt = Some(pt);
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert_eq!(fallback_pt, Some(cached.center()));

        // 7. LinuxBackend::click_ref handles fallback refs, unknown refs, invalid bounds, and
        //    semantic/background focus guards without requiring an AT-SPI2 bus.
        let backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "@unbounded".into(),
            make_test_ref_entry("@unbounded", "", "", None, None),
        );
        extra.insert(
            "@empty".into(),
            make_test_ref_entry(
                "@empty",
                "",
                "",
                Some(Rect {
                    x: 10.0,
                    y: 20.0,
                    width: 0.0,
                    height: 30.0,
                }),
                None,
            ),
        );
        extra.insert(
            "@nan".into(),
            make_test_ref_entry(
                "@nan",
                "",
                "",
                Some(Rect {
                    x: f64::NAN,
                    y: 20.0,
                    width: 100.0,
                    height: 30.0,
                }),
                None,
            ),
        );
        backend.refs.insert("s2", extra);

        assert_eq!(
            backend
                .click_ref(
                    "@stale",
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    ClickMode::Auto,
                    FocusMode::Auto,
                )
                .unwrap_err()
                .code,
            ErrorCode::StaleRef
        );
        for bad_ref in ["@unbounded", "@empty", "@nan"] {
            assert_eq!(
                backend
                    .click_ref(
                        bad_ref,
                        MouseButton::Left,
                        1,
                        Modifiers::default(),
                        ClickMode::Auto,
                        FocusMode::Auto,
                    )
                    .unwrap_err()
                    .code,
                ErrorCode::NotFound,
                "fallback ref {bad_ref} without valid bounds must fail closed"
            );
        }
        assert_eq!(
            backend
                .click_ref(
                    "@e1",
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    ClickMode::Semantic,
                    FocusMode::Auto,
                )
                .unwrap_err()
                .code,
            ErrorCode::RequiresFocus
        );
        assert_eq!(
            backend
                .click_ref(
                    "@e1",
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    ClickMode::Auto,
                    FocusMode::Background,
                )
                .unwrap_err()
                .code,
            ErrorCode::RequiresFocus
        );
        // Bounded fallback ref reaches X11 click_point (BackendError on unreachable display).
        assert_eq!(
            backend
                .click_ref(
                    "@e1",
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    ClickMode::Auto,
                    FocusMode::Auto,
                )
                .unwrap_err()
                .code,
            ErrorCode::BackendError
        );
    }

    #[test]
    fn set_text_refreshes_live_bounds_propagates_stale_and_timeout_and_preserves_fallback_refs() {
        const ENABLED: u32 = 1u32 << atspi::ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << atspi::ATSPI_STATE_SENSITIVE_BIT;
        const DEFUNCT: u32 = 1u32 << atspi::ATSPI_STATE_DEFUNCT_BIT;

        let session = SessionKind::X11 {
            display: ":99998".into(),
        };
        let cached = Rect {
            x: 10.0,
            y: 20.0,
            width: 80.0,
            height: 30.0,
        };
        let moved = Rect {
            x: 200.0,
            y: 310.0,
            width: 100.0,
            height: 30.0,
        };
        let wayland_cached = Rect {
            x: 22.0,
            y: 80.0,
            width: 30.0,
            height: 28.0,
        };
        let wayland_live_local = Rect {
            x: 40.0,
            y: 62.0,
            width: 36.0,
            height: 28.0,
        };

        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        let mut e1 = make_test_ref_entry(
            "@e1",
            ":1.42",
            "/org/a11y/atspi/accessible/1",
            Some(cached),
            None,
        );
        e1.actions = vec![ElementAction::SetValue];
        entries.insert("@e1".into(), e1);
        entries.insert(
            "@e2".into(),
            make_test_ref_entry(
                "@e2",
                ":1.42",
                "/org/a11y/atspi/accessible/2",
                Some(wayland_cached),
                Some(atspi::WaylandAtSpiTransform::window_local(12.0, 38.0)),
            ),
        );
        entries.insert(
            "@fallback".into(),
            make_test_ref_entry("@fallback", "", "", Some(cached), None),
        );
        refs.insert("s1", entries);

        // 1. AT-SPI2 ref moves after snapshot: Auto fallback (SetTextContents -> Ok(false) for
        //    replace=true, replace=false, and submit=true), Type, and Paste all refresh live
        //    bounds for HID focus.
        let stop = AtomicBool::new(false);
        for (method, replace, submit, expect_editable_attempt) in [
            (TextMethod::Auto, true, false, true),
            (TextMethod::Auto, false, false, true),
            (TextMethod::Auto, true, true, true),
            (TextMethod::Type, true, false, false),
            (TextMethod::Paste, true, false, false),
        ] {
            let mut editable_called = false;
            let mut editable_replace = None;
            let mut focus_click_pt = None;
            let info = set_text_with(
                &session,
                &refs,
                &stop,
                Some("@e1"),
                "hello",
                replace,
                submit,
                method,
                FocusMode::Auto,
                |_, _, rep| {
                    editable_called = true;
                    editable_replace = Some(rep);
                    Ok(false)
                },
                || Some(1),
                |_| unreachable!("already focused"),
                |_| unreachable!("already focused"),
                |rid, entry| {
                    atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                        rid,
                        entry,
                        atspi::ATSPI_CALL_TIMEOUT,
                        || async { Some(vec![ENABLED | SENSITIVE, 0]) },
                        || async { Some(moved) },
                    ))
                },
                |_| {
                    unreachable!(
                        "Ok(false) SetTextContents must fall back to HID, not submit_return"
                    )
                },
                |focus_bounds| {
                    run_hid_text_sequence(
                        &stop,
                        focus_bounds,
                        replace,
                        submit,
                        |pt| {
                            focus_click_pt = Some(pt);
                            Ok(())
                        },
                        |_| Ok(()),
                        |_| Ok(()),
                        || {
                            Ok(StepExecInfo {
                                detail: "typed".into(),
                                used_background: false,
                            })
                        },
                    )
                },
            )
            .unwrap();
            assert!(!info.used_background);
            assert_eq!(editable_called, expect_editable_attempt);
            if expect_editable_attempt {
                assert_eq!(editable_replace, Some(replace));
            }
            assert_eq!(
                focus_click_pt,
                Some(moved.center()),
                "method={method:?} replace={replace} submit={submit} must focus moved live center"
            );
        }

        // 2. Wayland AT-SPI2 ref re-applies window_local_offset to live GetExtents(0), and falls
        //    back to cached bounds without double-applying offset when live extents are absent.
        let mut focused_bounds = None;
        set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e2"),
            "hello",
            true,
            false,
            TextMethod::Type,
            FocusMode::Auto,
            |_, _, _| unreachable!("type method skips SetTextContents"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    atspi::ATSPI_CALL_TIMEOUT,
                    || async { Some(vec![ENABLED | SENSITIVE, 0]) },
                    || async { Some(wayland_live_local) },
                ))
            },
            |_| unreachable!("type method skips submit_return"),
            |focus_bounds| {
                focused_bounds = focus_bounds;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert_eq!(
            focused_bounds.map(|r| r.center()),
            Some(Point { x: 70.0, y: 114.0 })
        );

        let mut focused_bounds = None;
        set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e2"),
            "hello",
            true,
            false,
            TextMethod::Type,
            FocusMode::Auto,
            |_, _, _| unreachable!("type method skips SetTextContents"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    atspi::ATSPI_CALL_TIMEOUT,
                    || async { Some(vec![ENABLED | SENSITIVE, 0]) },
                    || async { None },
                ))
            },
            |_| unreachable!("type method skips submit_return"),
            |focus_bounds| {
                focused_bounds = focus_bounds;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert_eq!(focused_bounds, Some(wayland_cached));

        // 3. Defunct or vanished AT-SPI2 ref propagates StaleRef without running HID focus/text.
        for states in [None, Some(vec![DEFUNCT, 0])] {
            let err = set_text_with(
                &session,
                &refs,
                &stop,
                Some("@e1"),
                "hello",
                true,
                false,
                TextMethod::Auto,
                FocusMode::Auto,
                |_, _, _| Ok(false),
                || Some(1),
                |_| unreachable!("already focused"),
                |_| unreachable!("already focused"),
                |rid, entry| {
                    atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                        rid,
                        entry,
                        atspi::ATSPI_CALL_TIMEOUT,
                        || async move { states },
                        || async { Some(moved) },
                    ))
                },
                |_| unreachable!("stale ref must not invoke submit_return"),
                |_| unreachable!("stale ref must not invoke HID text entry"),
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::StaleRef);
            assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        }

        // 4. Stalled GetState or GetExtents propagates Timeout without running HID focus/text.
        let short = Duration::from_millis(30);
        let err = set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Paste,
            FocusMode::Auto,
            |_, _, _| unreachable!("paste method skips SetTextContents"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    short,
                    std::future::pending::<Option<Vec<u32>>>,
                    || async { Some(moved) },
                ))
            },
            |_| unreachable!("timed-out GetState must not invoke submit_return"),
            |_| unreachable!("timed-out GetState must not invoke HID text entry"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));

        let err = set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Paste,
            FocusMode::Auto,
            |_, _, _| unreachable!("paste method skips SetTextContents"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                atspi::block_on_dbus(atspi::resolve_atspi_entry_with(
                    rid,
                    entry,
                    short,
                    || async { Some(vec![ENABLED, 0]) },
                    std::future::pending::<Option<Rect>>,
                ))
            },
            |_| unreachable!("timed-out GetExtents must not invoke submit_return"),
            |_| unreachable!("timed-out GetExtents must not invoke HID text entry"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));

        // 5. Successful background SetTextContents skips live bounds probing and HID entry.
        let info = set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, _| Ok(true),
            || unreachable!("background SetTextContents success must not query focused window"),
            |_| unreachable!("background SetTextContents success must not focus window"),
            |_| unreachable!("background SetTextContents success must not sleep"),
            |_, _| unreachable!("background SetTextContents success must not probe live bounds"),
            |_| unreachable!("background SetTextContents success must not invoke submit_return"),
            |_| unreachable!("background SetTextContents success must not invoke HID entry"),
        )
        .unwrap();
        assert!(info.used_background);

        // 6. Fallback non-AT-SPI2 ref uses real atspi::resolve_entry without D-Bus probes, and
        //    ref_id=None skips ref resolution cleanly.
        let mut fallback_bounds = None;
        set_text_with(
            &session,
            &refs,
            &stop,
            Some("@fallback"),
            "hello",
            true,
            false,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, _| unreachable!("fallback ref has no AT-SPI handle"),
            || Some(1),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            atspi::resolve_entry,
            |_| unreachable!("fallback ref must not invoke submit_return"),
            |focus_bounds| {
                fallback_bounds = focus_bounds;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert_eq!(fallback_bounds, Some(cached));

        let mut none_bounds = Some(cached);
        set_text_with(
            &session,
            &refs,
            &stop,
            None,
            "hello",
            false,
            false,
            TextMethod::Type,
            FocusMode::Auto,
            |_, _, _| unreachable!("ref-less set_text skips SetTextContents"),
            || unreachable!("ref-less set_text must not query focused window"),
            |_| unreachable!("ref-less set_text must not focus window"),
            |_| unreachable!("ref-less set_text must not sleep"),
            |_, _| unreachable!("ref-less set_text must not resolve refs"),
            |_| unreachable!("ref-less set_text must not invoke submit_return"),
            |focus_bounds| {
                none_bounds = focus_bounds;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert_eq!(none_bounds, None);
    }

    #[test]
    fn click_ref_with_focuses_unfocused_window_before_resolve_and_skips_when_not_needed() {
        let stop = AtomicBool::new(false);
        let bounds = Rect {
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 40.0,
        };
        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        let mut win7 = make_test_ref_entry(
            "@e1",
            ":1.42",
            "/org/a11y/atspi/accessible/1",
            Some(bounds),
            None,
        );
        win7.window_id = Some(7);
        win7.actions = vec![ElementAction::Press];
        let mut no_win = make_test_ref_entry(
            "@nowin",
            ":1.42",
            "/org/a11y/atspi/accessible/2",
            Some(bounds),
            None,
        );
        no_win.window_id = None;
        entries.insert("@e1".into(), win7);
        entries.insert("@nowin".into(), no_win);
        refs.insert("s_focus", entries);

        let resolve_ok = |rid: &str, entry: atspi::AtSpiRefEntry| {
            Ok(ResolvedRef {
                ref_id: rid.to_string(),
                app: entry.app,
                window_id: entry.window_id,
                bounds: Some(bounds),
                actions: entry.actions,
            })
        };

        // 1. Unfocused window_id is focused and settled BEFORE live bounds resolution and pointer
        //    click under both FocusMode::Auto and FocusMode::Foreground (whether another window or
        //    no window is currently focused).
        for (focus_mode, click_mode, current_focused, expect_do_action) in [
            (FocusMode::Auto, ClickMode::Auto, Some(99), true),
            (FocusMode::Auto, ClickMode::Pointer, None, false),
            (FocusMode::Foreground, ClickMode::Auto, Some(99), false),
            (FocusMode::Foreground, ClickMode::Pointer, None, false),
        ] {
            let events = std::cell::RefCell::new(Vec::new());
            let info = click_ref_with(
                &refs,
                &stop,
                "@e1",
                MouseButton::Left,
                1,
                Modifiers::default(),
                click_mode,
                focus_mode,
                |_| {
                    events.borrow_mut().push("do_action".to_string());
                    Ok(false)
                },
                || {
                    events.borrow_mut().push("focused_check".to_string());
                    current_focused
                },
                |wid| {
                    events.borrow_mut().push(format!("focus({wid})"));
                    Ok(())
                },
                |dur| {
                    assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                    events.borrow_mut().push("settle".to_string());
                    Ok(())
                },
                |rid, entry| {
                    events.borrow_mut().push("resolve".to_string());
                    resolve_ok(rid, entry)
                },
                |pt| {
                    events
                        .borrow_mut()
                        .push(format!("click({:.0},{:.0})", pt.x, pt.y));
                    Ok(StepExecInfo {
                        detail: "clicked".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
            assert!(!info.used_background);
            let mut expected = Vec::new();
            if expect_do_action {
                expected.push("do_action".to_string());
            }
            expected.extend([
                "focused_check".to_string(),
                "focus(7)".to_string(),
                "settle".to_string(),
                "resolve".to_string(),
                "click(140,220)".to_string(),
            ]);
            assert_eq!(
                events.into_inner(),
                expected,
                "focus_mode={focus_mode:?} click_mode={click_mode:?} current_focused={current_focused:?}"
            );
        }

        // 2. Already-focused window_id skips focus_window and settle sleep completely.
        let mut clicked = false;
        click_ref_with(
            &refs,
            &stop,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Auto,
            FocusMode::Auto,
            |_| Ok(false),
            || Some(7),
            |_| unreachable!("already-focused window must not call focus_window"),
            |_| unreachable!("already-focused window must not sleep"),
            resolve_ok,
            |_| {
                clicked = true;
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(clicked);

        // 2b. Ref without window_id skips focused_window_id, focus_window, and settle sleep.
        let mut clicked_no_win = false;
        click_ref_with(
            &refs,
            &stop,
            "@nowin",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || unreachable!("None window_id must not query focused window"),
            |_| unreachable!("None window_id must not call focus_window"),
            |_| unreachable!("None window_id must not sleep"),
            resolve_ok,
            |_| {
                clicked_no_win = true;
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(clicked_no_win);

        // 3. Semantic AT-SPI DoAction success skips focus query, focus_window, settle, and click.
        let info = click_ref_with(
            &refs,
            &stop,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Auto,
            FocusMode::Auto,
            |_| Ok(true),
            || unreachable!("semantic DoAction must not query focused window"),
            |_| unreachable!("semantic DoAction must not call focus_window"),
            |_| unreachable!("semantic DoAction must not sleep"),
            |_, _| unreachable!("semantic DoAction must not resolve bounds"),
            |_| unreachable!("semantic DoAction must not click pointer"),
        )
        .unwrap();
        assert!(info.used_background);

        // 4. FocusMode::Background and ClickMode::Semantic reject with RequiresFocus without
        //    touching focus or settle sleep.
        for (click_mode, focus_mode) in [
            (ClickMode::Auto, FocusMode::Background),
            (ClickMode::Pointer, FocusMode::Background),
            (ClickMode::Semantic, FocusMode::Auto),
            (ClickMode::Semantic, FocusMode::Foreground),
        ] {
            let err = click_ref_with(
                &refs,
                &stop,
                "@e1",
                MouseButton::Left,
                1,
                Modifiers::default(),
                click_mode,
                focus_mode,
                |_| Ok(false),
                || unreachable!("RequiresFocus rejection must not query focused window"),
                |_| unreachable!("RequiresFocus rejection must not call focus_window"),
                |_| unreachable!("RequiresFocus rejection must not sleep"),
                |_, _| unreachable!("RequiresFocus rejection must not resolve bounds"),
                |_| unreachable!("RequiresFocus rejection must not click pointer"),
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequiresFocus);
        }

        // 5. Latched stop_flag and settle abort return StoppedByUser before resolve/click;
        //    non-stop focus_window errors fall through without sleeping.
        let stopped = AtomicBool::new(true);
        let err = click_ref_with(
            &refs,
            &stopped,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || unreachable!("stop_flag must abort before querying focused window"),
            |_| unreachable!("stop_flag must abort before focus_window"),
            |_| unreachable!("stop_flag must abort before settle"),
            |_, _| unreachable!("stop_flag must abort before resolve"),
            |_| unreachable!("stop_flag must abort before click"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        let err = click_ref_with(
            &refs,
            &stop,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || Some(99),
            |_| Ok(()),
            |_| Err(RpcError::new(ErrorCode::StoppedByUser, "aborted")),
            |_, _| unreachable!("settle abort must stop before resolve"),
            |_| unreachable!("settle abort must stop before click"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        let mut clicked_after_focus_err = false;
        click_ref_with(
            &refs,
            &stop,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| unreachable!("pointer mode skips DoAction"),
            || None,
            |_| Err(RpcError::new(ErrorCode::BackendError, "no X11 display")),
            |_| unreachable!("failed best-effort focus_window must not sleep"),
            resolve_ok,
            |_| {
                clicked_after_focus_err = true;
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(clicked_after_focus_err);
    }

    #[test]
    fn set_text_with_focuses_unfocused_window_before_resolve_and_skips_when_not_needed() {
        let session = SessionKind::X11 {
            display: ":99998".into(),
        };
        let xvfb = SessionKind::HeadlessXvfb {
            display: ":99998".into(),
        };
        let stop = AtomicBool::new(false);
        let bounds = Rect {
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 40.0,
        };
        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        let mut win7 = make_test_ref_entry(
            "@e1",
            ":1.42",
            "/org/a11y/atspi/accessible/1",
            Some(bounds),
            None,
        );
        win7.window_id = Some(7);
        win7.actions = vec![ElementAction::SetValue];
        let mut no_win = make_test_ref_entry(
            "@nowin",
            ":1.42",
            "/org/a11y/atspi/accessible/2",
            Some(bounds),
            None,
        );
        no_win.window_id = None;
        entries.insert("@e1".into(), win7);
        entries.insert("@nowin".into(), no_win);
        refs.insert("s_focus_text", entries);

        let resolve_ok = |rid: &str, entry: atspi::AtSpiRefEntry| {
            Ok(ResolvedRef {
                ref_id: rid.to_string(),
                app: entry.app,
                window_id: entry.window_id,
                bounds: Some(bounds),
                actions: entry.actions,
            })
        };

        // 1. Unfocused window_id is focused and settled BEFORE live bounds resolution and HID
        //    entry under both FocusMode::Auto and FocusMode::Foreground.
        for (method, focus_mode, current_focused, expect_editable) in [
            (TextMethod::Auto, FocusMode::Auto, Some(99), true),
            (TextMethod::Auto, FocusMode::Foreground, None, true),
            (TextMethod::Type, FocusMode::Auto, Some(99), false),
            (TextMethod::Paste, FocusMode::Foreground, None, false),
        ] {
            let events = std::cell::RefCell::new(Vec::new());
            let info = set_text_with(
                &session,
                &refs,
                &stop,
                Some("@e1"),
                "hello",
                true,
                false,
                method,
                focus_mode,
                |_, _, _| {
                    events.borrow_mut().push("set_editable_text".to_string());
                    Ok(false)
                },
                || {
                    events.borrow_mut().push("focused_check".to_string());
                    current_focused
                },
                |wid| {
                    events.borrow_mut().push(format!("focus({wid})"));
                    Ok(())
                },
                |dur| {
                    assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                    events.borrow_mut().push("settle".to_string());
                    Ok(())
                },
                |rid, entry| {
                    events.borrow_mut().push("resolve".to_string());
                    resolve_ok(rid, entry)
                },
                |_| unreachable!("submit=false must not invoke submit_return"),
                |focus_bounds| {
                    let center = focus_bounds.expect("bounds").center();
                    events
                        .borrow_mut()
                        .push(format!("hid({:.0},{:.0})", center.x, center.y));
                    Ok(StepExecInfo {
                        detail: "typed".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
            assert!(!info.used_background);
            let mut expected = Vec::new();
            if expect_editable {
                expected.push("set_editable_text".to_string());
            }
            expected.extend([
                "focused_check".to_string(),
                "focus(7)".to_string(),
                "settle".to_string(),
                "resolve".to_string(),
                "hid(140,220)".to_string(),
            ]);
            assert_eq!(
                events.into_inner(),
                expected,
                "method={method:?} focus_mode={focus_mode:?} current_focused={current_focused:?}"
            );
        }

        // 2. Already-focused window_id skips focus_window and settle sleep completely.
        let mut hid_called = false;
        set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, _| Ok(false),
            || Some(7),
            |_| unreachable!("already-focused window must not call focus_window"),
            |_| unreachable!("already-focused window must not sleep"),
            resolve_ok,
            |_| unreachable!("submit=false must not invoke submit_return"),
            |focus_bounds| {
                assert_eq!(focus_bounds, Some(bounds));
                hid_called = true;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(hid_called);

        // 2b. Ref with window_id=None skips focused_window_id, focus_window, and settle sleep.
        let mut hid_no_win = false;
        set_text_with(
            &session,
            &refs,
            &stop,
            Some("@nowin"),
            "hello",
            true,
            false,
            TextMethod::Type,
            FocusMode::Auto,
            |_, _, _| unreachable!("type skips SetTextContents"),
            || unreachable!("None window_id must not query focused window"),
            |_| unreachable!("None window_id must not call focus_window"),
            |_| unreachable!("None window_id must not sleep"),
            resolve_ok,
            |_| unreachable!("submit=false must not invoke submit_return"),
            |_| {
                hid_no_win = true;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(hid_no_win);

        // 3. Semantic AT-SPI SetTextContents success skips focus query, focus_window, settle,
        //    bounds resolve, and HID dispatch.
        let info = set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, _| Ok(true),
            || unreachable!("semantic SetTextContents must not query focused window"),
            |_| unreachable!("semantic SetTextContents must not call focus_window"),
            |_| unreachable!("semantic SetTextContents must not sleep"),
            |_, _| unreachable!("semantic SetTextContents must not resolve bounds"),
            |_| unreachable!("semantic SetTextContents with submit=false must not submit_return"),
            |_| unreachable!("semantic SetTextContents must not run HID"),
        )
        .unwrap();
        assert!(info.used_background);

        // 4. FocusMode::Background on interactive X11/Wayland rejects with RequiresFocus without
        //    touching focus or settle sleep, and TextMethod::Ax also rejects without touching focus.
        for interactive in [
            session.clone(),
            SessionKind::Wayland {
                wayland_display: "wayland-test-0".into(),
                xwayland_display: None,
            },
        ] {
            for method in [TextMethod::Auto, TextMethod::Type, TextMethod::Paste] {
                let err = set_text_with(
                    &interactive,
                    &refs,
                    &stop,
                    Some("@e1"),
                    "hello",
                    true,
                    false,
                    method,
                    FocusMode::Background,
                    |_, _, _| Ok(false),
                    || unreachable!("Background RequiresFocus must not query focused window"),
                    |_| unreachable!("Background RequiresFocus must not call focus_window"),
                    |_| unreachable!("Background RequiresFocus must not sleep"),
                    |_, _| unreachable!("Background RequiresFocus must not resolve bounds"),
                    |_| unreachable!("Background RequiresFocus must not submit_return"),
                    |_| unreachable!("Background RequiresFocus must not run HID"),
                )
                .unwrap_err();
                assert_eq!(err.code, ErrorCode::RequiresFocus);
            }
        }
        let err = set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Ax,
            FocusMode::Auto,
            |_, _, _| Ok(false),
            || unreachable!("method=ax failure must not query focused window"),
            |_| unreachable!("method=ax failure must not call focus_window"),
            |_| unreachable!("method=ax failure must not sleep"),
            |_, _| unreachable!("method=ax failure must not resolve bounds"),
            |_| unreachable!("method=ax failure must not submit_return"),
            |_| unreachable!("method=ax failure must not run HID"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::RequiresFocus);

        // 4b. HeadlessXvfb under FocusMode::Background still avoids extra focus/settle calls.
        let mut xvfb_hid = false;
        set_text_with(
            &xvfb,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Type,
            FocusMode::Background,
            |_, _, _| unreachable!("type skips SetTextContents"),
            || unreachable!("FocusMode::Background must not query focused window"),
            |_| unreachable!("FocusMode::Background must not call focus_window"),
            |_| unreachable!("FocusMode::Background must not sleep"),
            resolve_ok,
            |_| unreachable!("submit=false must not invoke submit_return"),
            |_| {
                xvfb_hid = true;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(xvfb_hid);

        // 5. Latched stop_flag / settle abort return StoppedByUser before resolve/HID, and
        //    non-stop focus_window errors skip settle and still proceed to resolve+HID.
        let stopped = AtomicBool::new(true);
        let err = set_text_with(
            &session,
            &refs,
            &stopped,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Type,
            FocusMode::Auto,
            |_, _, _| unreachable!("type skips SetTextContents"),
            || unreachable!("stop_flag must abort before querying focused window"),
            |_| unreachable!("stop_flag must abort before focus_window"),
            |_| unreachable!("stop_flag must abort before settle"),
            |_, _| unreachable!("stop_flag must abort before resolve"),
            |_| unreachable!("stop_flag must abort before submit_return"),
            |_| unreachable!("stop_flag must abort before HID"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        let err = set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Type,
            FocusMode::Auto,
            |_, _, _| unreachable!("type skips SetTextContents"),
            || Some(99),
            |_| Ok(()),
            |_| Err(RpcError::new(ErrorCode::StoppedByUser, "aborted")),
            |_, _| unreachable!("settle abort must stop before resolve"),
            |_| unreachable!("settle abort must stop before submit_return"),
            |_| unreachable!("settle abort must stop before HID"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        let mut hid_after_focus_err = false;
        set_text_with(
            &session,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            false,
            TextMethod::Paste,
            FocusMode::Auto,
            |_, _, _| unreachable!("paste skips SetTextContents"),
            || None,
            |_| Err(RpcError::new(ErrorCode::BackendError, "no X11 display")),
            |_| unreachable!("failed best-effort focus_window must not sleep"),
            resolve_ok,
            |_| unreachable!("submit=false must not invoke submit_return"),
            |_| {
                hid_after_focus_err = true;
                Ok(StepExecInfo {
                    detail: "pasted".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(hid_after_focus_err);
    }

    #[test]
    fn click_ref_with_gates_do_action_on_press_and_propagates_timeout_and_stop() {
        let stop = AtomicBool::new(false);
        let bounds = Rect {
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 40.0,
        };
        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        let mut pressable = make_test_ref_entry(
            "@press",
            ":1.42",
            "/org/a11y/atspi/accessible/1",
            Some(bounds),
            None,
        );
        pressable.window_id = Some(7);
        pressable.actions = vec![ElementAction::Press];

        let mut no_actions = make_test_ref_entry(
            "@no_actions",
            ":1.42",
            "/org/a11y/atspi/accessible/2",
            Some(bounds),
            None,
        );
        no_actions.window_id = Some(7);

        let mut editable_only = make_test_ref_entry(
            "@editable_only",
            ":1.42",
            "/org/a11y/atspi/accessible/3",
            Some(bounds),
            None,
        );
        editable_only.window_id = Some(7);
        editable_only.actions = vec![ElementAction::SetValue];

        entries.insert("@press".into(), pressable);
        entries.insert("@no_actions".into(), no_actions);
        entries.insert("@editable_only".into(), editable_only);
        refs.insert("s_gate_click", entries);

        let resolve_ok = |rid: &str, entry: atspi::AtSpiRefEntry| {
            Ok(ResolvedRef {
                ref_id: rid.to_string(),
                app: entry.app,
                window_id: entry.window_id,
                bounds: Some(bounds),
                actions: entry.actions,
            })
        };

        // 1. Refs without ElementAction::Press skip do_action completely across Auto,
        //    Semantic, and Background modes.
        for rid in ["@no_actions", "@editable_only"] {
            let mut clicked = None;
            let info = click_ref_with(
                &refs,
                &stop,
                rid,
                MouseButton::Left,
                1,
                Modifiers::default(),
                ClickMode::Auto,
                FocusMode::Auto,
                |_| unreachable!("ref {rid} lacks ElementAction::Press and must skip DoAction"),
                || Some(7),
                |_| unreachable!("already focused"),
                |_| unreachable!("already focused"),
                resolve_ok,
                |pt| {
                    clicked = Some(pt);
                    Ok(StepExecInfo {
                        detail: "clicked".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
            assert!(!info.used_background);
            assert_eq!(clicked, Some(bounds.center()));

            for (click_mode, focus_mode) in [
                (ClickMode::Semantic, FocusMode::Auto),
                (ClickMode::Auto, FocusMode::Background),
            ] {
                let err = click_ref_with(
                    &refs,
                    &stop,
                    rid,
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    click_mode,
                    focus_mode,
                    |_| unreachable!("ref {rid} lacks ElementAction::Press and must skip DoAction"),
                    || unreachable!("RequiresFocus must not query focused window"),
                    |_| unreachable!("RequiresFocus must not focus window"),
                    |_| unreachable!("RequiresFocus must not settle"),
                    |_, _| unreachable!("RequiresFocus must not resolve bounds"),
                    |_| unreachable!("RequiresFocus must not click pointer"),
                )
                .unwrap_err();
                assert_eq!(err.code, ErrorCode::RequiresFocus);
            }
        }

        // 2. Timeout and StoppedByUser from do_action propagate immediately across Background,
        //    Semantic, and Auto modes without falling through to RequiresFocus or pointer fallback.
        for (expected_code, make_err) in [
            (
                ErrorCode::Timeout,
                (|| {
                    RpcError::with_next(
                        ErrorCode::Timeout,
                        "Action.DoAction timed out",
                        "check if hung",
                    )
                }) as fn() -> RpcError,
            ),
            (
                ErrorCode::StoppedByUser,
                (|| RpcError::new(ErrorCode::StoppedByUser, "aborted")) as fn() -> RpcError,
            ),
        ] {
            for (click_mode, focus_mode) in [
                (ClickMode::Auto, FocusMode::Background),
                (ClickMode::Semantic, FocusMode::Auto),
                (ClickMode::Semantic, FocusMode::Background),
                (ClickMode::Auto, FocusMode::Auto),
            ] {
                let err = click_ref_with(
                    &refs,
                    &stop,
                    "@press",
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    click_mode,
                    focus_mode,
                    |_| Err(make_err()),
                    || unreachable!("{expected_code:?} must not query focused window"),
                    |_| unreachable!("{expected_code:?} must not focus window"),
                    |_| unreachable!("{expected_code:?} must not settle"),
                    |_, _| unreachable!("{expected_code:?} must not resolve bounds"),
                    |_| unreachable!("{expected_code:?} must not click pointer"),
                )
                .unwrap_err();
                assert_eq!(
                    err.code, expected_code,
                    "click_mode={click_mode:?} focus_mode={focus_mode:?}"
                );
                if expected_code == ErrorCode::Timeout {
                    assert_eq!(err.next.as_deref(), Some("check if hung"));
                }
            }
        }

        // 3. Non-timeout BackendError still falls back to pointer click under Auto/Auto, and to
        //    RequiresFocus under Semantic or Background modes.
        let mut clicked_after_err = false;
        let info = click_ref_with(
            &refs,
            &stop,
            "@press",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Auto,
            FocusMode::Auto,
            |_| Err(RpcError::new(ErrorCode::BackendError, "DoAction failed")),
            || Some(7),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            resolve_ok,
            |_| {
                clicked_after_err = true;
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(!info.used_background);
        assert!(clicked_after_err);

        for (click_mode, focus_mode) in [
            (ClickMode::Semantic, FocusMode::Auto),
            (ClickMode::Auto, FocusMode::Background),
        ] {
            let err = click_ref_with(
                &refs,
                &stop,
                "@press",
                MouseButton::Left,
                1,
                Modifiers::default(),
                click_mode,
                focus_mode,
                |_| Err(RpcError::new(ErrorCode::BackendError, "DoAction failed")),
                || unreachable!("RequiresFocus must not query focused window"),
                |_| unreachable!("RequiresFocus must not focus window"),
                |_| unreachable!("RequiresFocus must not settle"),
                |_, _| unreachable!("RequiresFocus must not resolve bounds"),
                |_| unreachable!("RequiresFocus must not click pointer"),
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequiresFocus);
        }
    }

    #[test]
    fn set_text_with_gates_editable_text_on_set_value_and_propagates_timeout_and_stop() {
        let session = SessionKind::X11 {
            display: ":99998".into(),
        };
        let stop = AtomicBool::new(false);
        let bounds = Rect {
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 40.0,
        };
        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        let mut editable = make_test_ref_entry(
            "@editable",
            ":1.42",
            "/org/a11y/atspi/accessible/1",
            Some(bounds),
            None,
        );
        editable.window_id = Some(7);
        editable.actions = vec![ElementAction::SetValue];

        let mut no_actions = make_test_ref_entry(
            "@no_actions",
            ":1.42",
            "/org/a11y/atspi/accessible/2",
            Some(bounds),
            None,
        );
        no_actions.window_id = Some(7);

        let mut press_only = make_test_ref_entry(
            "@press_only",
            ":1.42",
            "/org/a11y/atspi/accessible/3",
            Some(bounds),
            None,
        );
        press_only.window_id = Some(7);
        press_only.actions = vec![ElementAction::Press];

        entries.insert("@editable".into(), editable);
        entries.insert("@no_actions".into(), no_actions);
        entries.insert("@press_only".into(), press_only);
        refs.insert("s_gate_text", entries);

        let resolve_ok = |rid: &str, entry: atspi::AtSpiRefEntry| {
            Ok(ResolvedRef {
                ref_id: rid.to_string(),
                app: entry.app,
                window_id: entry.window_id,
                bounds: Some(bounds),
                actions: entry.actions,
            })
        };

        // 1. Refs without ElementAction::SetValue skip set_editable_text completely across Auto,
        //    Ax, and Background modes.
        for rid in ["@no_actions", "@press_only"] {
            let mut hid_bounds = None;
            let info = set_text_with(
                &session,
                &refs,
                &stop,
                Some(rid),
                "hello",
                true,
                false,
                TextMethod::Auto,
                FocusMode::Auto,
                |_, _, _| {
                    unreachable!(
                        "ref {rid} lacks ElementAction::SetValue and must skip SetTextContents"
                    )
                },
                || Some(7),
                |_| unreachable!("already focused"),
                |_| unreachable!("already focused"),
                resolve_ok,
                |_| unreachable!("submit=false must not invoke submit_return"),
                |focus_bounds| {
                    hid_bounds = focus_bounds;
                    Ok(StepExecInfo {
                        detail: "typed".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
            assert!(!info.used_background);
            assert_eq!(hid_bounds, Some(bounds));

            for (method, focus_mode) in [
                (TextMethod::Ax, FocusMode::Auto),
                (TextMethod::Auto, FocusMode::Background),
            ] {
                let err = set_text_with(
                    &session,
                    &refs,
                    &stop,
                    Some(rid),
                    "hello",
                    true,
                    false,
                    method,
                    focus_mode,
                    |_, _, _| {
                        unreachable!(
                            "ref {rid} lacks ElementAction::SetValue and must skip SetTextContents"
                        )
                    },
                    || unreachable!("RequiresFocus must not query focused window"),
                    |_| unreachable!("RequiresFocus must not focus window"),
                    |_| unreachable!("RequiresFocus must not settle"),
                    |_, _| unreachable!("RequiresFocus must not resolve bounds"),
                    |_| unreachable!("RequiresFocus must not invoke submit_return"),
                    |_| unreachable!("RequiresFocus must not run HID"),
                )
                .unwrap_err();
                assert_eq!(err.code, ErrorCode::RequiresFocus);
            }
        }

        // 2. Timeout and StoppedByUser from set_editable_text propagate immediately across
        //    Background, Ax, Auto, and Foreground modes without falling through to RequiresFocus
        //    or HID fallback.
        for (expected_code, make_err) in [
            (
                ErrorCode::Timeout,
                (|| {
                    RpcError::with_next(
                        ErrorCode::Timeout,
                        "EditableText.SetTextContents timed out",
                        "check if hung",
                    )
                }) as fn() -> RpcError,
            ),
            (
                ErrorCode::StoppedByUser,
                (|| RpcError::new(ErrorCode::StoppedByUser, "aborted")) as fn() -> RpcError,
            ),
        ] {
            for (method, focus_mode) in [
                (TextMethod::Auto, FocusMode::Background),
                (TextMethod::Ax, FocusMode::Auto),
                (TextMethod::Ax, FocusMode::Background),
                (TextMethod::Auto, FocusMode::Auto),
                (TextMethod::Auto, FocusMode::Foreground),
            ] {
                let err = set_text_with(
                    &session,
                    &refs,
                    &stop,
                    Some("@editable"),
                    "hello",
                    true,
                    false,
                    method,
                    focus_mode,
                    |_, _, _| Err(make_err()),
                    || unreachable!("{expected_code:?} must not query focused window"),
                    |_| unreachable!("{expected_code:?} must not focus window"),
                    |_| unreachable!("{expected_code:?} must not settle"),
                    |_, _| unreachable!("{expected_code:?} must not resolve bounds"),
                    |_| unreachable!("{expected_code:?} must not invoke submit_return"),
                    |_| unreachable!("{expected_code:?} must not run HID"),
                )
                .unwrap_err();
                assert_eq!(
                    err.code, expected_code,
                    "method={method:?} focus_mode={focus_mode:?}"
                );
                if expected_code == ErrorCode::Timeout {
                    assert_eq!(err.next.as_deref(), Some("check if hung"));
                }
            }
        }

        // 3. Non-timeout BackendError still falls back to HID under Auto/Auto, and to
        //    RequiresFocus under Ax or Background modes.
        let mut hid_after_err = false;
        let info = set_text_with(
            &session,
            &refs,
            &stop,
            Some("@editable"),
            "hello",
            true,
            false,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, _| {
                Err(RpcError::new(
                    ErrorCode::BackendError,
                    "SetTextContents failed",
                ))
            },
            || Some(7),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            resolve_ok,
            |_| unreachable!("submit=false must not invoke submit_return"),
            |_| {
                hid_after_err = true;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(!info.used_background);
        assert!(hid_after_err);

        for (method, focus_mode) in [
            (TextMethod::Ax, FocusMode::Auto),
            (TextMethod::Auto, FocusMode::Background),
        ] {
            let err = set_text_with(
                &session,
                &refs,
                &stop,
                Some("@editable"),
                "hello",
                true,
                false,
                method,
                focus_mode,
                |_, _, _| {
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        "SetTextContents failed",
                    ))
                },
                || unreachable!("RequiresFocus must not query focused window"),
                |_| unreachable!("RequiresFocus must not focus window"),
                |_| unreachable!("RequiresFocus must not settle"),
                |_, _| unreachable!("RequiresFocus must not resolve bounds"),
                |_| unreachable!("RequiresFocus must not invoke submit_return"),
                |_| unreachable!("RequiresFocus must not run HID"),
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequiresFocus);
        }
    }

    #[test]
    fn set_text_with_supports_background_append_and_fail_closed_semantic_submit() {
        let x11 = SessionKind::X11 {
            display: ":99998".into(),
        };
        let wayland = SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        };
        let xvfb = SessionKind::HeadlessXvfb {
            display: ":99998".into(),
        };
        let stop = AtomicBool::new(false);
        let bounds = Rect {
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 40.0,
        };
        let moved = Rect {
            x: 300.0,
            y: 400.0,
            width: 120.0,
            height: 40.0,
        };
        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        let mut editable = make_test_ref_entry(
            "@e1",
            ":1.42",
            "/org/a11y/atspi/accessible/1",
            Some(bounds),
            None,
        );
        editable.window_id = Some(7);
        editable.actions = vec![ElementAction::SetValue];
        entries.insert("@e1".into(), editable);
        refs.insert("s_append_submit", entries);

        let resolve_moved = |rid: &str, entry: atspi::AtSpiRefEntry| {
            Ok(ResolvedRef {
                ref_id: rid.to_string(),
                app: entry.app,
                window_id: entry.window_id,
                bounds: Some(moved),
                actions: entry.actions,
            })
        };

        // 1. replace=false, submit=false succeeds in zero-focus background mode and method="ax"
        //    across X11, Wayland, and HeadlessXvfb without querying/focusing windows, resolving
        //    bounds, submitting Return, or invoking HID.
        for (sess, method, focus_mode) in [
            (&x11, TextMethod::Auto, FocusMode::Background),
            (&wayland, TextMethod::Auto, FocusMode::Background),
            (&x11, TextMethod::Ax, FocusMode::Background),
            (&x11, TextMethod::Ax, FocusMode::Auto),
            (&xvfb, TextMethod::Ax, FocusMode::Background),
            (&x11, TextMethod::Auto, FocusMode::Auto),
        ] {
            let mut seen_replace = None;
            let info = set_text_with(
                sess,
                &refs,
                &stop,
                Some("@e1"),
                " appended",
                false,
                false,
                method,
                focus_mode,
                |_, txt, replace| {
                    assert_eq!(txt, " appended");
                    seen_replace = Some(replace);
                    Ok(true)
                },
                || unreachable!("background append must not query focused window"),
                |_| unreachable!("background append must not focus window"),
                |_| unreachable!("background append must not settle"),
                |_, _| unreachable!("background append must not resolve bounds"),
                |_| unreachable!("submit=false must not submit_return"),
                |_| unreachable!("background append must not run HID"),
            )
            .unwrap();
            assert!(info.used_background);
            assert_eq!(seen_replace, Some(false));
        }

        // 2. replace=false when Text.GetText is unavailable (set_editable_text -> Ok(false)):
        //    returns RequiresFocus under Background/Ax, and falls back to HID under Auto/Auto.
        for (method, focus_mode) in [
            (TextMethod::Auto, FocusMode::Background),
            (TextMethod::Ax, FocusMode::Auto),
            (TextMethod::Ax, FocusMode::Background),
        ] {
            let err = set_text_with(
                &x11,
                &refs,
                &stop,
                Some("@e1"),
                " appended",
                false,
                false,
                method,
                focus_mode,
                |_, _, replace| {
                    assert!(!replace);
                    Ok(false)
                },
                || unreachable!("RequiresFocus must not query focused window"),
                |_| unreachable!("RequiresFocus must not focus window"),
                |_| unreachable!("RequiresFocus must not settle"),
                |_, _| unreachable!("RequiresFocus must not resolve bounds"),
                |_| unreachable!("RequiresFocus must not submit_return"),
                |_| unreachable!("RequiresFocus must not run HID"),
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequiresFocus);
        }

        let mut hid_fallback_bounds = None;
        let info = set_text_with(
            &x11,
            &refs,
            &stop,
            Some("@e1"),
            " appended",
            false,
            false,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, replace| {
                assert!(!replace);
                Ok(false)
            },
            || Some(7),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            resolve_moved,
            |_| unreachable!("submit=false must not submit_return"),
            |focus_bounds| {
                hid_fallback_bounds = focus_bounds;
                Ok(StepExecInfo {
                    detail: "typed".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(!info.used_background);
        assert_eq!(hid_fallback_bounds, Some(moved));

        // 3. submit=true fails closed BEFORE calling set_editable_text (never mutates text!)
        //    under interactive FocusMode::Background (X11/Wayland) and under TextMethod::Ax
        //    (including HeadlessXvfb and Auto/Foreground modes).
        for (sess, method, focus_mode, replace) in [
            (&x11, TextMethod::Auto, FocusMode::Background, true),
            (&x11, TextMethod::Auto, FocusMode::Background, false),
            (&wayland, TextMethod::Auto, FocusMode::Background, true),
            (&wayland, TextMethod::Auto, FocusMode::Background, false),
            (&x11, TextMethod::Ax, FocusMode::Background, true),
            (&x11, TextMethod::Ax, FocusMode::Auto, true),
            (&x11, TextMethod::Ax, FocusMode::Foreground, false),
            (&wayland, TextMethod::Ax, FocusMode::Auto, true),
            (&xvfb, TextMethod::Ax, FocusMode::Background, true),
            (&xvfb, TextMethod::Ax, FocusMode::Auto, false),
        ] {
            let err = set_text_with(
                sess,
                &refs,
                &stop,
                Some("@e1"),
                "hello",
                replace,
                true,
                method,
                focus_mode,
                |_, _, _| unreachable!("submit=true must fail closed before mutating text"),
                || unreachable!("fail-closed submit must not query focused window"),
                |_| unreachable!("fail-closed submit must not focus window"),
                |_| unreachable!("fail-closed submit must not settle"),
                |_, _| unreachable!("fail-closed submit must not resolve bounds"),
                |_| unreachable!("fail-closed submit must not submit_return"),
                |_| unreachable!("fail-closed submit must not run HID"),
            )
            .unwrap_err();
            assert_eq!(
                err.code,
                ErrorCode::RequiresFocus,
                "sess={sess:?} method={method:?} focus_mode={focus_mode:?} replace={replace}"
            );
            assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        }

        // 4. submit=true under TextMethod::Auto with interactive Auto/Foreground writes via
        //    SetTextContents first, then focuses window (capturing Auto batch focus), resolves
        //    live bounds, clicks center, and sends Return WITHOUT Ctrl+A or clipboard/typing.
        for (sess, focus_mode, replace) in [
            (&x11, FocusMode::Auto, true),
            (&x11, FocusMode::Auto, false),
            (&wayland, FocusMode::Foreground, true),
            (&wayland, FocusMode::Foreground, false),
        ] {
            let events = std::cell::RefCell::new(Vec::new());
            let info = set_text_with(
                sess,
                &refs,
                &stop,
                Some("@e1"),
                "hello\n世界",
                replace,
                true,
                TextMethod::Auto,
                focus_mode,
                |_, txt, rep| {
                    assert_eq!(txt, "hello\n世界");
                    assert_eq!(rep, replace);
                    events.borrow_mut().push(format!("set_editable({rep})"));
                    Ok(true)
                },
                || {
                    events.borrow_mut().push("focused_check".to_string());
                    Some(99)
                },
                |wid| {
                    events.borrow_mut().push(format!("focus({wid})"));
                    Ok(())
                },
                |dur| {
                    assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                    events.borrow_mut().push("settle".to_string());
                    Ok(())
                },
                |rid, entry| {
                    events.borrow_mut().push("resolve".to_string());
                    resolve_moved(rid, entry)
                },
                |focus_bounds| {
                    run_hid_submit_sequence(
                        &stop,
                        focus_bounds,
                        |pt| {
                            events
                                .borrow_mut()
                                .push(format!("click({:.0},{:.0})", pt.x, pt.y));
                            Ok(())
                        },
                        |combo| {
                            assert_eq!(combo.key, KeyCode::Return);
                            assert!(combo.modifiers.is_empty());
                            events.borrow_mut().push("key(Return)".to_string());
                            Ok(())
                        },
                        |dur| {
                            assert_eq!(dur, HID_CLICK_FOCUS_SETTLE);
                            Ok(())
                        },
                    )
                },
                |_| unreachable!("SetTextContents+Return must not invoke full HID paste/typing"),
            )
            .unwrap();
            assert!(!info.used_background);
            assert!(info.detail.contains("AT-SPI SetTextContents + Return"));
            assert_eq!(
                events.into_inner(),
                vec![
                    format!("set_editable({replace})"),
                    "focused_check".to_string(),
                    "focus(7)".to_string(),
                    "settle".to_string(),
                    "resolve".to_string(),
                    "click(360,420)".to_string(),
                    "key(Return)".to_string(),
                ],
                "sess={sess:?} focus_mode={focus_mode:?} replace={replace}"
            );
        }

        // 5. HeadlessXvfb under TextMethod::Auto + FocusMode::Background allows SetTextContents
        //    + Return (skipping window focus/settle while still resolving live bounds and sending
        //    click + Return without Ctrl+A or clipboard/typing).
        let events = std::cell::RefCell::new(Vec::new());
        let info = set_text_with(
            &xvfb,
            &refs,
            &stop,
            Some("@e1"),
            "xvfb submit",
            false,
            true,
            TextMethod::Auto,
            FocusMode::Background,
            |_, _, rep| {
                assert!(!rep);
                events.borrow_mut().push("set_editable(false)".to_string());
                Ok(true)
            },
            || unreachable!("FocusMode::Background must not query focused window"),
            |_| unreachable!("FocusMode::Background must not focus window"),
            |_| unreachable!("FocusMode::Background must not settle"),
            |rid, entry| {
                events.borrow_mut().push("resolve".to_string());
                resolve_moved(rid, entry)
            },
            |focus_bounds| {
                run_hid_submit_sequence(
                    &stop,
                    focus_bounds,
                    |pt| {
                        events
                            .borrow_mut()
                            .push(format!("click({:.0},{:.0})", pt.x, pt.y));
                        Ok(())
                    },
                    |combo| {
                        assert_eq!(combo.key, KeyCode::Return);
                        events.borrow_mut().push("key(Return)".to_string());
                        Ok(())
                    },
                    |dur| {
                        assert_eq!(dur, HID_CLICK_FOCUS_SETTLE);
                        Ok(())
                    },
                )
            },
            |_| unreachable!("SetTextContents+Return must not invoke full HID paste/typing"),
        )
        .unwrap();
        assert!(!info.used_background);
        assert_eq!(
            events.into_inner(),
            vec![
                "set_editable(false)".to_string(),
                "resolve".to_string(),
                "click(360,420)".to_string(),
                "key(Return)".to_string(),
            ]
        );

        // 6. Auto batch focus capture: SetTextContents+Return captures Auto batch focus both when
        //    borrowing window focus and when the window is already focused (via submit_return),
        //    while zero-focus append and fail-closed submit do NOT capture batch focus.
        use crate::batch_focus::SavedFocusWindow;
        use crate::batch_focus::tests::{FakeBatchFocusOps, FakeEvent};

        let pt = Point { x: 10.0, y: 20.0 };
        let prev = SavedFocusWindow::X11(42);
        let other = SavedFocusWindow::X11(7);
        for (already_focused, label) in [
            (false, "submit borrows window focus"),
            (
                true,
                "submit borrows click+Return focus on already-focused window",
            ),
        ] {
            let backend = backend_with_session(x11.clone());
            let ops = FakeBatchFocusOps::new(
                Some(pt),
                Some(prev.clone()),
                Some(other.clone()),
                vec![prev.clone()],
            );
            {
                let _guard = begin_action_batch_with_ops(
                    &backend.batch_focus,
                    FocusMode::Auto,
                    Arc::clone(&backend.stop_flag),
                    Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
                )
                .unwrap();

                // Zero-focus append does not capture batch focus.
                set_text_with(
                    &x11,
                    &refs,
                    &backend.stop_flag,
                    Some("@e1"),
                    "bg",
                    false,
                    false,
                    TextMethod::Auto,
                    FocusMode::Auto,
                    |_, _, _| Ok(true),
                    || unreachable!(),
                    |_| unreachable!(),
                    |_| unreachable!(),
                    |_, _| unreachable!(),
                    |_| unreachable!(),
                    |_| unreachable!(),
                )
                .unwrap();
                assert!(
                    ops.events().is_empty(),
                    "{label}: bg append must not capture"
                );

                // Semantic SetTextContents + Return captures batch focus exactly once.
                set_text_with(
                    &x11,
                    &refs,
                    &backend.stop_flag,
                    Some("@e1"),
                    "go",
                    true,
                    true,
                    TextMethod::Auto,
                    FocusMode::Auto,
                    |_, _, _| Ok(true),
                    || if already_focused { Some(7) } else { Some(42) },
                    |_| {
                        backend.capture_batch_focus_if_needed(FocusMode::Auto);
                        Ok(())
                    },
                    |_| Ok(()),
                    resolve_moved,
                    |_| {
                        backend.capture_batch_focus_if_needed(FocusMode::Auto);
                        Ok(())
                    },
                    |_| unreachable!(),
                )
                .unwrap();
                assert_eq!(
                    ops.events(),
                    vec![FakeEvent::Capture],
                    "{label}: SetTextContents+Return must capture batch focus once"
                );
            }
            assert_eq!(
                ops.events(),
                vec![
                    FakeEvent::Capture,
                    FakeEvent::RestoreCursor(pt),
                    FakeEvent::ActiveWindow,
                    FakeEvent::WindowExists(prev.clone()),
                    FakeEvent::FocusWindow(prev.clone()),
                ],
                "{label}: Drop must restore prior focus and cursor"
            );
        }

        // 7. Timeout / StoppedByUser during replace=false or submit=true propagate without HID,
        //    and errors during submit focus/resolve/return after SetTextContents succeeded never
        //    fall back to run_hid (avoiding double text entry).
        for (code, replace, submit) in [
            (ErrorCode::Timeout, false, false),
            (ErrorCode::StoppedByUser, false, false),
            (ErrorCode::Timeout, true, true),
            (ErrorCode::StoppedByUser, false, true),
        ] {
            let err = set_text_with(
                &x11,
                &refs,
                &stop,
                Some("@e1"),
                "hello",
                replace,
                submit,
                TextMethod::Auto,
                FocusMode::Auto,
                |_, _, _| Err(RpcError::new(code, "atspi error")),
                || unreachable!("{code:?} must not query focused window"),
                |_| unreachable!("{code:?} must not focus window"),
                |_| unreachable!("{code:?} must not settle"),
                |_, _| unreachable!("{code:?} must not resolve bounds"),
                |_| unreachable!("{code:?} must not submit_return"),
                |_| unreachable!("{code:?} must not run HID"),
            )
            .unwrap_err();
            assert_eq!(err.code, code);
        }

        let err = set_text_with(
            &x11,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            true,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, _| Ok(true),
            || Some(7),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |_, _| Err(RpcError::new(ErrorCode::StaleRef, "ref vanished")),
            |_| unreachable!("StaleRef must stop before submit_return"),
            |_| unreachable!("post-SetTextContents error must not fall back to HID"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StaleRef);

        // Missing/empty bounds after SetTextContents+submit returns NotFound without running HID.
        let err = set_text_with(
            &x11,
            &refs,
            &stop,
            Some("@e1"),
            "hello",
            true,
            true,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, _| Ok(true),
            || Some(7),
            |_| unreachable!("already focused"),
            |_| unreachable!("already focused"),
            |rid, entry| {
                Ok(ResolvedRef {
                    ref_id: rid.to_string(),
                    app: entry.app,
                    window_id: entry.window_id,
                    bounds: None,
                    actions: entry.actions,
                })
            },
            |_| unreachable!("missing bounds must stop before submit_return"),
            |_| unreachable!("post-SetTextContents error must not fall back to HID"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);

        // Latched stop_flag aborts before SetTextContents mutates text.
        let stopped = AtomicBool::new(true);
        let err = set_text_with(
            &x11,
            &refs,
            &stopped,
            Some("@e1"),
            "hello",
            false,
            false,
            TextMethod::Auto,
            FocusMode::Auto,
            |_, _, _| unreachable!("stop_flag must abort before SetTextContents"),
            || unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
            |_, _| unreachable!(),
            |_| unreachable!(),
            |_| unreachable!(),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // run_hid_submit_sequence aborts between click and Return when stop_flag flips.
        let mid_stop = AtomicBool::new(false);
        let err = run_hid_submit_sequence(
            &mid_stop,
            moved,
            |pt| {
                assert_eq!(pt, moved.center());
                mid_stop.store(true, Ordering::SeqCst);
                Ok(())
            },
            |_| unreachable!("stop_flag flipped during click must abort before Return"),
            |_| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // run_hid_submit_sequence also propagates settle aborts before sending Return.
        let err = run_hid_submit_sequence(
            &stop,
            moved,
            |_| Ok(()),
            |_| unreachable!("settle abort must stop before Return"),
            |_| Err(RpcError::new(ErrorCode::StoppedByUser, "aborted")),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
    }

    #[test]
    fn scroll_ref_with_focuses_unfocused_window_refreshes_bounds_and_handles_guards() {
        let session = SessionKind::X11 {
            display: ":99998".into(),
        };
        let xvfb = SessionKind::HeadlessXvfb {
            display: ":99998".into(),
        };
        let stop = AtomicBool::new(false);
        let stale_bounds = Rect {
            x: 10.0,
            y: 20.0,
            width: 40.0,
            height: 20.0,
        };
        let live_bounds = Rect {
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 40.0,
        };
        let refs = LinuxRefStore::new();
        let mut entries = std::collections::HashMap::new();
        let mut win7 = make_test_ref_entry(
            "@e1",
            ":1.42",
            "/org/a11y/atspi/accessible/1",
            Some(stale_bounds),
            None,
        );
        win7.window_id = Some(7);
        let mut no_win = make_test_ref_entry(
            "@nowin",
            ":1.42",
            "/org/a11y/atspi/accessible/2",
            Some(stale_bounds),
            None,
        );
        no_win.window_id = None;
        entries.insert("@e1".into(), win7);
        entries.insert("@nowin".into(), no_win);
        refs.insert("s_focus_scroll", entries);

        let resolve_ok = |rid: &str, entry: atspi::AtSpiRefEntry| {
            Ok(ResolvedRef {
                ref_id: rid.to_string(),
                app: entry.app,
                window_id: entry.window_id,
                bounds: Some(live_bounds),
                actions: entry.actions,
            })
        };

        // 1. Unfocused window_id is focused and settled BEFORE live bounds resolution and pointer
        //    scroll under both FocusMode::Auto and FocusMode::Foreground, using refreshed center.
        for (focus_mode, current_focused) in [
            (FocusMode::Auto, Some(99)),
            (FocusMode::Auto, None),
            (FocusMode::Foreground, Some(99)),
            (FocusMode::Foreground, None),
        ] {
            let events = std::cell::RefCell::new(Vec::new());
            let info = scroll_ref_with(
                &session,
                &refs,
                &stop,
                "@e1",
                focus_mode,
                ScrollRefHooks {
                    focused_window_id: || {
                        events.borrow_mut().push("focused_check".to_string());
                        current_focused
                    },
                    focus_window: |wid| {
                        events.borrow_mut().push(format!("focus({wid})"));
                        Ok(())
                    },
                    settle: |dur| {
                        assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                        events.borrow_mut().push("settle".to_string());
                        Ok(())
                    },
                    resolve_entry: |rid, entry| {
                        events.borrow_mut().push("resolve".to_string());
                        resolve_ok(rid, entry)
                    },
                    scroll_point: |pt: Point| {
                        events
                            .borrow_mut()
                            .push(format!("scroll({:.0},{:.0})", pt.x, pt.y));
                        Ok(StepExecInfo {
                            detail: "scrolled".into(),
                            used_background: false,
                        })
                    },
                },
            )
            .unwrap();
            assert!(!info.used_background);
            assert_eq!(
                events.into_inner(),
                vec![
                    "focused_check",
                    "focus(7)",
                    "settle",
                    "resolve",
                    "scroll(140,220)",
                ],
                "focus_mode={focus_mode:?} current_focused={current_focused:?}"
            );
        }

        // 2. Already-focused window_id skips focus_window and settle sleep completely.
        let mut scrolled_pt = None;
        scroll_ref_with(
            &session,
            &refs,
            &stop,
            "@e1",
            FocusMode::Auto,
            ScrollRefHooks {
                focused_window_id: || Some(7),
                focus_window: |_| unreachable!("already-focused window must not call focus_window"),
                settle: |_| unreachable!("already-focused window must not sleep"),
                resolve_entry: resolve_ok,
                scroll_point: |pt| {
                    scrolled_pt = Some(pt);
                    Ok(StepExecInfo {
                        detail: "scrolled".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert_eq!(scrolled_pt, Some(live_bounds.center()));

        // 2b. Ref with window_id=None skips focused_window_id, focus_window, and settle sleep.
        let mut scrolled_no_win = false;
        scroll_ref_with(
            &session,
            &refs,
            &stop,
            "@nowin",
            FocusMode::Auto,
            ScrollRefHooks {
                focused_window_id: || unreachable!("None window_id must not query focused window"),
                focus_window: |_| unreachable!("None window_id must not call focus_window"),
                settle: |_| unreachable!("None window_id must not sleep"),
                resolve_entry: resolve_ok,
                scroll_point: |pt| {
                    assert_eq!(pt, live_bounds.center());
                    scrolled_no_win = true;
                    Ok(StepExecInfo {
                        detail: "scrolled".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert!(scrolled_no_win);

        // 3. FocusMode::Background on interactive X11/Wayland rejects with RequiresFocus before
        //    touching focus, settle sleep, D-Bus resolve, or pointer scroll.
        for interactive in [
            session.clone(),
            SessionKind::Wayland {
                wayland_display: "wayland-test-0".into(),
                xwayland_display: None,
            },
            SessionKind::Wayland {
                wayland_display: "wayland-test-0".into(),
                xwayland_display: Some(":99998".into()),
            },
        ] {
            let err = scroll_ref_with(
                &interactive,
                &refs,
                &stop,
                "@e1",
                FocusMode::Background,
                ScrollRefHooks {
                    focused_window_id: || {
                        unreachable!("Background RequiresFocus must not query focused window")
                    },
                    focus_window: |_| {
                        unreachable!("Background RequiresFocus must not call focus_window")
                    },
                    settle: |_| unreachable!("Background RequiresFocus must not sleep"),
                    resolve_entry: |_, _| {
                        unreachable!("Background RequiresFocus must not resolve bounds")
                    },
                    scroll_point: |_| {
                        unreachable!("Background RequiresFocus must not scroll pointer")
                    },
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequiresFocus);
        }

        // 3b. HeadlessXvfb under FocusMode::Background is allowed and skips focus/settle calls.
        let mut xvfb_scrolled = false;
        scroll_ref_with(
            &xvfb,
            &refs,
            &stop,
            "@e1",
            FocusMode::Background,
            ScrollRefHooks {
                focused_window_id: || {
                    unreachable!("FocusMode::Background must not query focused window")
                },
                focus_window: |_| unreachable!("FocusMode::Background must not call focus_window"),
                settle: |_| unreachable!("FocusMode::Background must not sleep"),
                resolve_entry: resolve_ok,
                scroll_point: |pt| {
                    assert_eq!(pt, live_bounds.center());
                    xvfb_scrolled = true;
                    Ok(StepExecInfo {
                        detail: "scrolled".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert!(xvfb_scrolled);

        // 4. Latched stop_flag (with or without window_id), focus_window StoppedByUser, and settle
        //    StoppedByUser abort before resolve/scroll; non-stop focus_window errors skip settle
        //    and proceed to resolve+scroll.
        let stopped = AtomicBool::new(true);
        for rid in ["@e1", "@nowin"] {
            let err = scroll_ref_with(
                &session,
                &refs,
                &stopped,
                rid,
                FocusMode::Auto,
                ScrollRefHooks {
                    focused_window_id: || {
                        unreachable!("stop_flag must abort before querying focused window")
                    },
                    focus_window: |_| unreachable!("stop_flag must abort before focus_window"),
                    settle: |_| unreachable!("stop_flag must abort before settle"),
                    resolve_entry: |_, _| unreachable!("stop_flag must abort before resolve"),
                    scroll_point: |_| unreachable!("stop_flag must abort before scroll"),
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::StoppedByUser);
        }

        let err = scroll_ref_with(
            &session,
            &refs,
            &stop,
            "@e1",
            FocusMode::Auto,
            ScrollRefHooks {
                focused_window_id: || Some(99),
                focus_window: |_| Err(RpcError::new(ErrorCode::StoppedByUser, "aborted")),
                settle: |_| unreachable!("StoppedByUser focus must not sleep"),
                resolve_entry: |_, _| unreachable!("StoppedByUser focus must stop before resolve"),
                scroll_point: |_| unreachable!("StoppedByUser focus must stop before scroll"),
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        let err = scroll_ref_with(
            &session,
            &refs,
            &stop,
            "@e1",
            FocusMode::Auto,
            ScrollRefHooks {
                focused_window_id: || Some(99),
                focus_window: |_| Ok(()),
                settle: |_| Err(RpcError::new(ErrorCode::StoppedByUser, "aborted")),
                resolve_entry: |_, _| unreachable!("settle abort must stop before resolve"),
                scroll_point: |_| unreachable!("settle abort must stop before scroll"),
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        let mut scrolled_after_focus_err = false;
        scroll_ref_with(
            &session,
            &refs,
            &stop,
            "@e1",
            FocusMode::Auto,
            ScrollRefHooks {
                focused_window_id: || None,
                focus_window: |_| Err(RpcError::new(ErrorCode::BackendError, "no X11 display")),
                settle: |_| unreachable!("failed best-effort focus_window must not sleep"),
                resolve_entry: resolve_ok,
                scroll_point: |pt| {
                    assert_eq!(pt, live_bounds.center());
                    scrolled_after_focus_err = true;
                    Ok(StepExecInfo {
                        detail: "scrolled".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert!(scrolled_after_focus_err);

        // 5. Unknown ref_id, missing bounds, and empty bounds return StaleRef without scrolling;
        //    resolve_entry errors propagate without scrolling.
        let err = scroll_ref_with(
            &session,
            &refs,
            &stop,
            "@missing",
            FocusMode::Auto,
            ScrollRefHooks {
                focused_window_id: || unreachable!("unknown ref must fail before focus"),
                focus_window: |_| unreachable!("unknown ref must fail before focus_window"),
                settle: |_| unreachable!("unknown ref must fail before settle"),
                resolve_entry: |_, _| unreachable!("unknown ref must fail before resolve"),
                scroll_point: |_| unreachable!("unknown ref must fail before scroll"),
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StaleRef);

        for empty_bounds in [
            None,
            Some(Rect {
                x: 10.0,
                y: 20.0,
                width: 0.0,
                height: 40.0,
            }),
            Some(Rect {
                x: 10.0,
                y: 20.0,
                width: 80.0,
                height: 0.0,
            }),
        ] {
            let err = scroll_ref_with(
                &session,
                &refs,
                &stop,
                "@e1",
                FocusMode::Auto,
                ScrollRefHooks {
                    focused_window_id: || Some(7),
                    focus_window: |_| {
                        unreachable!("already-focused window must not call focus_window")
                    },
                    settle: |_| unreachable!("already-focused window must not sleep"),
                    resolve_entry: |rid: &str, entry: atspi::AtSpiRefEntry| {
                        Ok(ResolvedRef {
                            ref_id: rid.to_string(),
                            app: entry.app,
                            window_id: entry.window_id,
                            bounds: empty_bounds,
                            actions: entry.actions,
                        })
                    },
                    scroll_point: |_| unreachable!("empty/missing bounds must not scroll"),
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::StaleRef);
            assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        }

        let err = scroll_ref_with(
            &session,
            &refs,
            &stop,
            "@e1",
            FocusMode::Auto,
            ScrollRefHooks {
                focused_window_id: || Some(7),
                focus_window: |_| unreachable!("already-focused window must not call focus_window"),
                settle: |_| unreachable!("already-focused window must not sleep"),
                resolve_entry: |_, _| {
                    Err(RpcError::new(
                        ErrorCode::Timeout,
                        "at-spi resolve timed out",
                    ))
                },
                scroll_point: |_| unreachable!("resolve error must not scroll"),
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
    }

    #[test]
    fn open_url_focus_mode_guard_blocks_background_on_interactive_sessions_only() {
        let interactive_x11 = SessionKind::X11 {
            display: ":0".into(),
        };
        let interactive_wayland = SessionKind::Wayland {
            wayland_display: "wayland-0".into(),
            xwayland_display: Some(":0".into()),
        };
        let headless = SessionKind::HeadlessXvfb {
            display: ":99".into(),
        };

        assert_eq!(
            ensure_open_url_allowed_in_focus_mode(&interactive_x11, true)
                .unwrap_err()
                .code,
            ErrorCode::RequiresFocus
        );
        assert_eq!(
            ensure_open_url_allowed_in_focus_mode(&interactive_wayland, true)
                .unwrap_err()
                .code,
            ErrorCode::RequiresFocus
        );
        assert!(ensure_open_url_allowed_in_focus_mode(&interactive_x11, false).is_ok());
        assert!(ensure_open_url_allowed_in_focus_mode(&interactive_wayland, false).is_ok());
        assert!(ensure_open_url_allowed_in_focus_mode(&headless, true).is_ok());
    }

    #[test]
    fn zenity_confirm_args_include_no_markup_timeout_and_bind_special_chars() {
        assert_eq!(ZENITY_CONFIRM_TIMEOUT_SECS, 120);
        assert!(
            ZENITY_SUBPROCESS_TIMEOUT > Duration::from_secs(ZENITY_CONFIRM_TIMEOUT_SECS),
            "subprocess timeout must exceed zenity --timeout"
        );

        let title = "--help <Agent & Desktop>";
        let message = "-n Open https://example.com/search?a=1&b=2&tag=<script>alert(1)</script>";
        let args = build_zenity_confirm_args(title, message, ZENITY_CONFIRM_TIMEOUT_SECS);
        assert_eq!(
            args,
            [
                "--question",
                "--no-markup",
                "--timeout=120",
                "--title=--help <Agent & Desktop>",
                "--text=-n Open https://example.com/search?a=1&b=2&tag=<script>alert(1)</script>",
            ]
        );
    }

    #[cfg(unix)]
    fn write_executable_script(
        dir: &std::path::Path,
        name: &str,
        body: &str,
    ) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let path = dir.join(name);
        std::fs::write(&path, body).expect("write test script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod test script");
        path
    }

    #[cfg(unix)]
    #[test]
    fn zenity_confirm_maps_exit_codes_forwards_args_and_env_and_handles_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let args_file = dir.path().join("args.txt");
        let env_file = dir.path().join("env.txt");
        let xauth_path = dir.path().join("xauth.cookie");

        let stub_allow = write_executable_script(
            dir.path(),
            "zenity-allow",
            &format!(
                "#!/bin/sh\n: > '{args}'\nfor a in \"$@\"; do printf '%s\\n' \"$a\" >> '{args}'; done\nprintf '%s|%s' \"$DISPLAY\" \"$XAUTHORITY\" > '{env}'\nexit 0\n",
                args = args_file.display(),
                env = env_file.display(),
            ),
        );
        let stub_deny = write_executable_script(dir.path(), "zenity-deny", "#!/bin/sh\nexit 1\n");
        let stub_timeout =
            write_executable_script(dir.path(), "zenity-timeout", "#!/bin/sh\nexit 5\n");
        let stub_error = write_executable_script(
            dir.path(),
            "zenity-error",
            "#!/bin/sh\necho 'cannot open display: :99' >&2\nexit 255\n",
        );
        let stub_signal =
            write_executable_script(dir.path(), "zenity-signal", "#!/bin/sh\nkill -TERM $$\n");

        let title = "--confirm <Allow & Run>";
        let message = "-x Visit https://example.com/?x=1&y=2 <now>";
        let allowed = run_zenity_confirm_with(
            stub_allow.as_os_str(),
            title,
            message,
            Some(":99"),
            Some(&xauth_path),
            ZENITY_CONFIRM_TIMEOUT_SECS,
            Duration::from_secs(3),
        )
        .expect("exit 0 should return Ok(true)");
        assert!(allowed);

        let recorded_args: Vec<String> = std::fs::read_to_string(&args_file)
            .expect("read recorded args")
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(
            recorded_args,
            vec![
                "--question",
                "--no-markup",
                "--timeout=120",
                "--title=--confirm <Allow & Run>",
                "--text=-x Visit https://example.com/?x=1&y=2 <now>",
            ]
        );
        assert_eq!(
            std::fs::read_to_string(&env_file).expect("read recorded env"),
            format!(":99|{}", xauth_path.display())
        );

        // Exit code 1: user declined or closed dialog.
        let denied = run_zenity_confirm_with(
            stub_deny.as_os_str(),
            title,
            message,
            None,
            None,
            ZENITY_CONFIRM_TIMEOUT_SECS,
            Duration::from_secs(3),
        )
        .expect("exit 1 should return Ok(false)");
        assert!(!denied);

        // Exit code 5: zenity --timeout fired.
        let timed_out = run_zenity_confirm_with(
            stub_timeout.as_os_str(),
            title,
            message,
            None,
            None,
            ZENITY_CONFIRM_TIMEOUT_SECS,
            Duration::from_secs(3),
        )
        .expect_err("exit 5 should map to Timeout");
        assert_eq!(timed_out.code, ErrorCode::Timeout);
        assert!(timed_out.next.is_some());

        // Unexpected exit code (e.g. 255 / GTK display error): BackendError with stderr detail.
        let unexpected = run_zenity_confirm_with(
            stub_error.as_os_str(),
            title,
            message,
            None,
            None,
            ZENITY_CONFIRM_TIMEOUT_SECS,
            Duration::from_secs(3),
        )
        .expect_err("exit 255 should map to BackendError");
        assert_eq!(unexpected.code, ErrorCode::BackendError);
        assert!(
            unexpected.message.contains("cannot open display: :99"),
            "unexpected error should include stderr: {}",
            unexpected.message
        );
        assert!(unexpected.next.is_some());

        // Signal termination: BackendError with actionable Next hint.
        let signaled = run_zenity_confirm_with(
            stub_signal.as_os_str(),
            title,
            message,
            None,
            None,
            ZENITY_CONFIRM_TIMEOUT_SECS,
            Duration::from_secs(3),
        )
        .expect_err("signal termination should map to BackendError");
        assert_eq!(signaled.code, ErrorCode::BackendError);
        assert!(signaled.message.contains("terminated by signal"));
        assert!(signaled.next.is_some());

        // Missing executable: BackendError with actionable Next hint.
        let missing_bin = dir.path().join("does-not-exist-zenity");
        let spawn_err = run_zenity_confirm_with(
            missing_bin.as_os_str(),
            title,
            message,
            None,
            None,
            ZENITY_CONFIRM_TIMEOUT_SECS,
            Duration::from_secs(3),
        )
        .expect_err("missing binary should fail with BackendError");
        assert_eq!(spawn_err.code, ErrorCode::BackendError);
        assert!(spawn_err.next.is_some());
    }

    #[cfg(unix)]
    #[test]
    fn zenity_confirm_subprocess_timeout_kills_and_reaps_wedged_process() {
        let dir = tempfile::tempdir().expect("tempdir");
        let stub_wedged =
            write_executable_script(dir.path(), "zenity-wedged", "#!/bin/sh\nexec sleep 60\n");

        let start = std::time::Instant::now();
        let (res, timed_out_pid) = run_zenity_confirm_inner(
            stub_wedged.as_os_str(),
            "Confirm",
            "Proceed?",
            None,
            None,
            ZENITY_CONFIRM_TIMEOUT_SECS,
            Duration::from_millis(150),
        );
        let elapsed = start.elapsed();

        let err = res.expect_err("wedged zenity must time out");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());
        assert!(
            elapsed < Duration::from_secs(3),
            "bounded subprocess timeout should return promptly, took {elapsed:?}"
        );

        let pid = timed_out_pid.expect("timeout should report killed child pid");
        let pid_str = pid.to_string();
        let ps = Command::new("ps")
            .args(["-o", "stat=", "-p", &pid_str])
            .output()
            .expect("run ps");
        let stat = String::from_utf8_lossy(&ps.stdout);
        assert!(
            !ps.status.success() || stat.trim().is_empty(),
            "wedged zenity pid {pid_str} should be killed and reaped, ps stat={stat:?}"
        );
    }

    #[test]
    fn open_app_gtk_launch_args_include_double_dash_for_normal_and_leading_dash_names() {
        for app in ["org.mozilla.firefox", "--version", "-h", "--foo=bar"] {
            let cmd = build_open_app_command(app, |bin| bin == "gtk-launch")
                .expect("gtk-launch fallback should build command");
            assert_eq!(cmd.get_program(), OsStr::new("gtk-launch"));
            let args: Vec<&OsStr> = cmd.get_args().collect();
            assert_eq!(args, vec![OsStr::new("--"), OsStr::new(app)]);
        }

        let direct = build_open_app_command("firefox", |bin| bin == "firefox")
            .expect("direct binary should build command");
        assert_eq!(direct.get_program(), OsStr::new("firefox"));
        assert!(direct.get_args().next().is_none());

        let missing = build_open_app_command("nonexistent-app", |_| false)
            .expect_err("missing binary and gtk-launch should return NotFound");
        assert_eq!(missing.code, ErrorCode::NotFound);
    }

    #[cfg(unix)]
    fn wait_for_reaped(backend: &LinuxBackend, pid: u32, timeout: Duration) {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let state = crate::subprocess::process_state_for_test(pid);
            if backend.reaper.pending_count() == 0 && state.is_none() {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "child pid {pid} should be reaped (pending={}, state={state:?})",
                backend.reaper.pending_count()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[cfg(unix)]
    fn wait_for_pid_file(path: &Path, timeout: Duration) -> u32 {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if let Ok(contents) = std::fs::read_to_string(path)
                && let Ok(pid) = contents.trim().parse::<u32>()
            {
                return pid;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for pid file {}",
                path.display()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[cfg(unix)]
    #[test]
    fn open_app_open_url_and_open_file_reap_exited_children() {
        let dir = tempfile::tempdir().expect("tempdir");
        let backend = backend_with_session(SessionKind::HeadlessXvfb {
            display: ":99998".into(),
        });

        // 1. open_app: child outlives open_app's 120ms wait, then exits and is reaped in background.
        let fake_app =
            write_executable_script(dir.path(), "fake-app", "#!/bin/sh\nsleep 0.2\nexit 0\n");
        let app_info = backend
            .open_app(fake_app.to_str().expect("utf8 path"), FocusMode::Auto)
            .expect("open_app should launch executable");
        let app_pid = app_info.pid.expect("open_app should return child pid");
        wait_for_reaped(&backend, app_pid, Duration::from_secs(3));

        // 2. open_url (via open_url_with): child exits shortly after spawn and is reaped.
        let url_pid_file = dir.path().join("url.pid");
        let url_args_file = dir.path().join("url.args");
        let fake_xdg_open = write_executable_script(
            dir.path(),
            "fake-xdg-open",
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{args}'\nprintf '%s\\n' \"$$\" > '{pid}.tmp' && mv '{pid}.tmp' '{pid}'\nsleep 0.05\nexit 0\n",
                args = url_args_file.display(),
                pid = url_pid_file.display(),
            ),
        );
        backend
            .open_url_with(
                fake_xdg_open.to_str().expect("utf8 path"),
                "https://example.com/reaper-test",
                false,
            )
            .expect("open_url_with should launch stub");
        let url_pid = wait_for_pid_file(&url_pid_file, Duration::from_secs(3));
        wait_for_reaped(&backend, url_pid, Duration::from_secs(3));
        assert_eq!(
            std::fs::read_to_string(&url_args_file)
                .expect("read url args")
                .trim(),
            "https://example.com/reaper-test"
        );

        // 3. open_file: explicit opener child exits shortly after spawn and is reaped.
        let target_file = dir.path().join("sample.txt");
        std::fs::write(&target_file, "hello").expect("write target file");
        let file_pid_file = dir.path().join("file.pid");
        let file_args_file = dir.path().join("file.args");
        let fake_opener = write_executable_script(
            dir.path(),
            "fake-opener",
            &format!(
                "#!/bin/sh\n: > '{args}'\nfor a in \"$@\"; do printf '%s\\n' \"$a\" >> '{args}'; done\nprintf '%s\\n' \"$$\" > '{pid}.tmp' && mv '{pid}.tmp' '{pid}'\nsleep 0.05\nexit 0\n",
                args = file_args_file.display(),
                pid = file_pid_file.display(),
            ),
        );
        backend
            .open_file(
                target_file.to_str().expect("utf8 path"),
                Some(fake_opener.to_str().expect("utf8 path")),
                false,
                false,
            )
            .expect("open_file should launch explicit opener");
        let file_pid = wait_for_pid_file(&file_pid_file, Duration::from_secs(3));
        wait_for_reaped(&backend, file_pid, Duration::from_secs(3));
        let recorded_file_args: Vec<String> = std::fs::read_to_string(&file_args_file)
            .expect("read file args")
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(
            recorded_file_args,
            vec!["--".to_string(), target_file.display().to_string()]
        );

        // Single shared reaper thread across all three launches.
        assert_eq!(backend.reaper.worker_spawn_count(), 1);
    }

    #[test]
    fn select_snapshot_window_matches_app_separators_root_ref_and_avoids_unrelated_fallback() {
        let alacritty = WindowInfo {
            id: 1,
            title: "Terminal".into(),
            app: AppInfo {
                name: "Alacritty".into(),
                bundle_id: Some("Alacritty".into()),
                pid: Some(100),
                path: None,
                running: true,
            },
            bounds: Rect {
                x: 12.0,
                y: 38.0,
                width: 900.0,
                height: 1000.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: true,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };
        let chrome = WindowInfo {
            id: 2,
            title: "Example - Google Chrome".into(),
            app: AppInfo {
                name: "google-chrome".into(),
                bundle_id: Some("google-chrome".into()),
                pid: Some(200),
                path: None,
                running: true,
            },
            bounds: Rect {
                x: 924.0,
                y: 38.0,
                width: 984.0,
                height: 1000.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: false,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };
        let wins = [alacritty, chrome];

        // Exact and separator-normalized app queries resolve Chrome rather than focused Alacritty.
        let by_class = select_snapshot_window(
            &wins,
            &SnapshotParams {
                app: Some("google-chrome".into()),
                ..SnapshotParams::default()
            },
            None,
        );
        assert_eq!(by_class.map(|w| w.id), Some(2));

        let by_spaced = select_snapshot_window(
            &wins,
            &SnapshotParams {
                app: Some("Google Chrome".into()),
                ..SnapshotParams::default()
            },
            None,
        );
        assert_eq!(by_spaced.map(|w| w.id), Some(2));

        // Explicit missing app or window_id must not fall back to an unrelated focused window.
        let missing_app = select_snapshot_window(
            &wins,
            &SnapshotParams {
                app: Some("Firefox".into()),
                ..SnapshotParams::default()
            },
            None,
        );
        assert!(missing_app.is_none());

        let missing_wid = select_snapshot_window(
            &wins,
            &SnapshotParams {
                window_id: Some(999),
                ..SnapshotParams::default()
            },
            None,
        );
        assert!(missing_wid.is_none());

        // Subtree snapshot (`root_ref`) resolves its stored window_id even when another window is focused.
        let by_root_ref = select_snapshot_window(
            &wins,
            &SnapshotParams {
                root_ref: Some("@e5".into()),
                ..SnapshotParams::default()
            },
            Some(2),
        );
        assert_eq!(by_root_ref.map(|w| w.id), Some(2));

        // Untargeted snapshot selects the focused window.
        let untargeted = select_snapshot_window(&wins, &SnapshotParams::default(), None);
        assert_eq!(untargeted.map(|w| w.id), Some(1));
    }

    #[test]
    fn begin_action_batch_gates_session_kind_and_focus_mode_on_linux_backend() {
        let x11_backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        assert!(
            x11_backend
                .begin_action_batch(FocusMode::Foreground)
                .is_none()
        );
        assert!(
            x11_backend
                .begin_action_batch(FocusMode::Background)
                .is_none()
        );
        {
            let guard = x11_backend.begin_action_batch(FocusMode::Auto);
            assert!(
                guard.is_some(),
                "interactive X11 Auto batch must return a BatchFocusGuard"
            );
            assert!(x11_backend.batch_focus.has_active_batch_for_current_scope());
        }
        assert!(!x11_backend.batch_focus.has_active_batch_for_current_scope());

        let xvfb_backend = backend_with_session(SessionKind::HeadlessXvfb {
            display: ":99998".into(),
        });
        for mode in [
            FocusMode::Auto,
            FocusMode::Foreground,
            FocusMode::Background,
        ] {
            assert!(
                xvfb_backend.begin_action_batch(mode).is_none(),
                "HeadlessXvfb must never return a BatchFocusGuard for {mode:?}"
            );
            assert!(
                xvfb_backend.begin_action_batch_for(mode, true).is_none(),
                "HeadlessXvfb must ignore Hyprland flag for {mode:?}"
            );
        }

        let wayland_backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: Some(":99998".into()),
        });
        assert!(
            wayland_backend
                .begin_action_batch_for(FocusMode::Auto, false)
                .is_none()
        );
        assert!(
            wayland_backend
                .begin_action_batch_for(FocusMode::Foreground, true)
                .is_none()
        );
        assert!(
            wayland_backend
                .begin_action_batch_for(FocusMode::Background, true)
                .is_none()
        );
        {
            let guard = wayland_backend.begin_action_batch_for(FocusMode::Auto, true);
            assert!(
                guard.is_some(),
                "Hyprland Wayland Auto batch must return a BatchFocusGuard"
            );
            assert!(
                wayland_backend
                    .batch_focus
                    .has_active_batch_for_current_scope()
            );
        }
        assert!(
            !wayland_backend
                .batch_focus
                .has_active_batch_for_current_scope()
        );
    }

    #[test]
    fn linux_backend_hid_and_move_window_steps_lazily_capture_once_and_restore_on_drop() {
        use crate::batch_focus::SavedFocusWindow;
        use crate::batch_focus::tests::{FakeBatchFocusOps, FakeEvent};

        let pt = Point { x: 150.0, y: 250.0 };
        let prev = SavedFocusWindow::X11(1001);
        let other = SavedFocusWindow::X11(2002);

        // Each focus/cursor-borrowing method (including ref pointer/HID fallback pre-focusing an
        // unfocused target window) must lazily capture before execution.
        type StepInvoke = fn(&LinuxBackend);
        let step_cases: [(&str, StepInvoke); 10] = [
            ("click_point", |b| {
                let _ = b.click_point(
                    Point { x: 10.0, y: 20.0 },
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    FocusMode::Auto,
                );
            }),
            ("click_ref_unfocused_window", |b| {
                let _ = b.click_ref(
                    "@e1",
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    ClickMode::Pointer,
                    FocusMode::Auto,
                );
            }),
            ("hover_point", |b| {
                let _ = b.hover_point(Point { x: 10.0, y: 20.0 }, FocusMode::Auto);
            }),
            ("drag", |b| {
                let _ = b.drag(
                    Point { x: 10.0, y: 20.0 },
                    Point { x: 30.0, y: 40.0 },
                    Modifiers::default(),
                    FocusMode::Auto,
                );
            }),
            ("scroll", |b| {
                let _ = b.scroll(
                    Point { x: 10.0, y: 20.0 },
                    ScrollDirection::Down,
                    2,
                    FocusMode::Auto,
                );
            }),
            ("scroll_ref_unfocused_window", |b| {
                let _ = b.scroll_ref("@e1", ScrollDirection::Down, 2, FocusMode::Auto);
            }),
            ("set_text_hid", |b| {
                let _ = b.set_text(None, "hi", false, false, TextMethod::Type, FocusMode::Auto);
            }),
            ("set_text_ref_unfocused_window", |b| {
                let _ = b.set_text(
                    Some("@e1"),
                    "hi",
                    false,
                    false,
                    TextMethod::Type,
                    FocusMode::Auto,
                );
            }),
            ("key", |b| {
                let _ = b.key(
                    KeyCombo {
                        key: KeyCode::A,
                        modifiers: Modifiers::default(),
                    },
                    1,
                    FocusMode::Auto,
                );
            }),
            ("move_window", |b| {
                let _ = b.move_window(42, Some(Point { x: 50.0, y: 60.0 }), None, FocusMode::Auto);
            }),
        ];

        for (label, invoke) in step_cases {
            let backend = backend_with_session(SessionKind::X11 {
                display: ":99998".into(),
            });
            let ops = FakeBatchFocusOps::new(
                Some(pt),
                Some(prev.clone()),
                Some(other.clone()),
                vec![prev.clone()],
            );
            {
                let _guard = begin_action_batch_with_ops(
                    &backend.batch_focus,
                    FocusMode::Auto,
                    Arc::clone(&backend.stop_flag),
                    Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
                )
                .unwrap();

                // Background-rejected HID calls must NOT trigger capture.
                assert_eq!(
                    backend
                        .click_point(
                            Point { x: 1.0, y: 2.0 },
                            MouseButton::Left,
                            1,
                            Modifiers::default(),
                            FocusMode::Background
                        )
                        .unwrap_err()
                        .code,
                    ErrorCode::RequiresFocus
                );
                assert_eq!(
                    backend
                        .scroll_ref("@e1", ScrollDirection::Down, 2, FocusMode::Background)
                        .unwrap_err()
                        .code,
                    ErrorCode::RequiresFocus
                );
                assert_eq!(
                    backend
                        .key(
                            KeyCombo {
                                key: KeyCode::A,
                                modifiers: Modifiers::default(),
                            },
                            1,
                            FocusMode::Background,
                        )
                        .unwrap_err()
                        .code,
                    ErrorCode::RequiresFocus
                );
                assert!(
                    ops.events().is_empty(),
                    "{label}: rejected Background call must not capture"
                );

                // First Auto call captures once; a second Auto call must not re-capture.
                invoke(&backend);
                invoke(&backend);
                assert_eq!(
                    ops.events(),
                    vec![FakeEvent::Capture],
                    "{label}: should lazily capture exactly once"
                );
            }

            assert_eq!(
                ops.events(),
                vec![
                    FakeEvent::Capture,
                    FakeEvent::RestoreCursor(pt),
                    FakeEvent::ActiveWindow,
                    FakeEvent::WindowExists(prev.clone()),
                    FakeEvent::FocusWindow(prev.clone()),
                ],
                "{label}: Drop should restore cursor and prior window once"
            );
        }

        // Verify scroll_ref captures batch focus BEFORE focus_window even when resolve_entry
        // returns empty bounds (StaleRef) so self.scroll is never reached.
        let backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        let mut empty_entries = std::collections::HashMap::new();
        let mut empty_ref = make_test_ref_entry("@empty", "", "", None, None);
        empty_ref.window_id = Some(1);
        empty_entries.insert("@empty".into(), empty_ref);
        backend.refs.insert("s_empty", empty_entries);
        let ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(prev.clone()),
            Some(other.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            let err = backend
                .scroll_ref("@empty", ScrollDirection::Down, 2, FocusMode::Auto)
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::StaleRef);
            assert_eq!(
                ops.events(),
                vec![FakeEvent::Capture],
                "scroll_ref must capture batch focus before focus_window even if bounds are empty"
            );
        }
        assert_eq!(
            ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev.clone()),
                FakeEvent::FocusWindow(prev.clone()),
            ],
            "Drop should restore cursor and prior window after scroll_ref pre-focus"
        );
    }

    #[test]
    fn key_with_captures_batch_focus_before_dispatch_in_auto_only() {
        use crate::batch_focus::SavedFocusWindow;
        use crate::batch_focus::tests::{FakeBatchFocusOps, FakeEvent};

        let pt = Point { x: 120.0, y: 240.0 };
        let prev = SavedFocusWindow::X11(1001);
        let other = SavedFocusWindow::X11(2002);

        let backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        let ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(prev.clone()),
            Some(other.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();

            // Background mode on interactive X11 is rejected before capture or dispatch.
            let mut dispatched = false;
            let err = backend
                .key_with(FocusMode::Background, || {
                    dispatched = true;
                    Ok(StepExecInfo {
                        detail: "unexpected".into(),
                        used_background: false,
                    })
                })
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequiresFocus);
            assert!(!dispatched);
            assert!(ops.events().is_empty());

            // Foreground mode dispatches without capturing Auto batch focus.
            let fg_res = backend
                .key_with(FocusMode::Foreground, || {
                    assert!(
                        ops.events().is_empty(),
                        "Foreground key must not capture Auto batch focus"
                    );
                    Ok(StepExecInfo {
                        detail: "fg key".into(),
                        used_background: false,
                    })
                })
                .unwrap();
            assert_eq!(fg_res.detail, "fg key");
            assert!(ops.events().is_empty());

            // Auto mode captures BEFORE dispatch executes, and only once across repeated calls.
            let auto_res = backend
                .key_with(FocusMode::Auto, || {
                    assert_eq!(
                        ops.events(),
                        vec![FakeEvent::Capture],
                        "Auto key must capture batch focus before dispatching the key combo"
                    );
                    Ok(StepExecInfo {
                        detail: "auto key 1".into(),
                        used_background: false,
                    })
                })
                .unwrap();
            assert_eq!(auto_res.detail, "auto key 1");

            let auto_res2 = backend
                .key_with(FocusMode::Auto, || {
                    Ok(StepExecInfo {
                        detail: "auto key 2".into(),
                        used_background: false,
                    })
                })
                .unwrap();
            assert_eq!(auto_res2.detail, "auto key 2");
            assert_eq!(ops.events(), vec![FakeEvent::Capture]);
        }

        assert_eq!(
            ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev.clone()),
                FakeEvent::FocusWindow(prev.clone()),
            ]
        );

        // HeadlessXvfb allows Background key dispatch without capturing batch focus.
        let xvfb_backend = backend_with_session(SessionKind::HeadlessXvfb {
            display: ":99998".into(),
        });
        let xvfb_res = xvfb_backend
            .key_with(FocusMode::Background, || {
                Ok(StepExecInfo {
                    detail: "xvfb bg key".into(),
                    used_background: false,
                })
            })
            .unwrap();
        assert_eq!(xvfb_res.detail, "xvfb bg key");
    }

    #[test]
    fn open_app_with_captures_batch_focus_for_new_auto_launch_and_honors_stop_flag() {
        use crate::batch_focus::SavedFocusWindow;
        use crate::batch_focus::tests::{FakeBatchFocusOps, FakeEvent};
        use std::time::Instant;

        let pt = Point { x: 80.0, y: 160.0 };
        let prev = SavedFocusWindow::X11(1001);
        let other = SavedFocusWindow::X11(2002);
        let existing_win = WindowInfo {
            id: 77,
            title: "Firefox".into(),
            app: AppInfo {
                name: "firefox".into(),
                bundle_id: Some("firefox".into()),
                pid: Some(500),
                path: None,
                running: true,
            },
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: false,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };

        // 1. Already-running app (Auto & Foreground), Background rejection, NotFound, and
        //    Foreground new launch must NOT capture Auto batch focus.
        let backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        let ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(prev.clone()),
            Some(other.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();

            // Already running in Auto: no focus_window, no capture, no spawn, no settle.
            let existing_auto = backend
                .open_app_with(
                    "firefox",
                    FocusMode::Auto,
                    OpenAppHooks {
                        list_windows: |_| Ok(vec![existing_win.clone()]),
                        focus_window: |_| unreachable!("Auto must not focus already-running app"),
                        exists: |_: &str| unreachable!("already-running app must not probe PATH"),
                        spawn: |_| unreachable!("already-running app must not spawn"),
                        settle: |_| unreachable!("already-running app must not settle"),
                    },
                )
                .unwrap();
            assert_eq!(existing_auto.pid, Some(500));
            assert!(ops.events().is_empty());

            // Already running in Foreground: raises existing window, still no Auto capture.
            let mut focused_wid = None;
            let existing_fg = backend
                .open_app_with(
                    "firefox",
                    FocusMode::Foreground,
                    OpenAppHooks {
                        list_windows: |_| Ok(vec![existing_win.clone()]),
                        focus_window: |wid| {
                            focused_wid = Some(wid);
                            Ok(existing_win.clone())
                        },
                        exists: |_: &str| unreachable!(),
                        spawn: |_| unreachable!(),
                        settle: |_| unreachable!(),
                    },
                )
                .unwrap();
            assert_eq!(focused_wid, Some(77));
            assert_eq!(existing_fg.pid, Some(500));
            assert!(ops.events().is_empty());

            // Background rejection for new process on interactive X11: no PATH probe, no capture.
            let bg_err = backend
                .open_app_with(
                    "xterm",
                    FocusMode::Background,
                    OpenAppHooks {
                        list_windows: |_| Ok(Vec::new()),
                        focus_window: |_| unreachable!(),
                        exists: |_: &str| {
                            unreachable!("Background rejection must happen before PATH lookup")
                        },
                        spawn: |_| unreachable!(),
                        settle: |_| unreachable!(),
                    },
                )
                .unwrap_err();
            assert_eq!(bg_err.code, ErrorCode::RequiresFocus);
            assert!(ops.events().is_empty());

            // NotFound executable in Auto: fails before capture or spawn.
            let nf_err = backend
                .open_app_with(
                    "missing-bin",
                    FocusMode::Auto,
                    OpenAppHooks {
                        list_windows: |_| Ok(Vec::new()),
                        focus_window: |_| unreachable!(),
                        exists: |_: &str| false,
                        spawn: |_| unreachable!("NotFound must not spawn"),
                        settle: |_| unreachable!("NotFound must not settle"),
                    },
                )
                .unwrap_err();
            assert_eq!(nf_err.code, ErrorCode::NotFound);
            assert!(ops.events().is_empty());

            // New process in Foreground: spawns and settles without capturing Auto batch focus.
            let mut fg_settled = None;
            let fg_launched = backend
                .open_app_with(
                    "xterm",
                    FocusMode::Foreground,
                    OpenAppHooks {
                        list_windows: |_| Ok(Vec::new()),
                        focus_window: |_| unreachable!(),
                        exists: |bin: &str| bin == "xterm",
                        spawn: |_| {
                            assert!(ops.events().is_empty());
                            Ok(9001)
                        },
                        settle: |dur| {
                            fg_settled = Some(dur);
                            Ok(())
                        },
                    },
                )
                .unwrap();
            assert_eq!(fg_launched.pid, Some(9001));
            assert_eq!(fg_settled, Some(OPEN_APP_SETTLE_DELAY));
            assert!(ops.events().is_empty());
        }
        assert!(
            ops.events().is_empty(),
            "Drop must not restore when no Auto focus-borrowing launch occurred"
        );

        // 2. New process launch in FocusMode::Auto captures BEFORE spawn_detached and restores on Drop.
        let backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        let ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(prev.clone()),
            Some(other.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();

            let mut settled_dur = None;
            let launched = backend
                .open_app_with(
                    "xterm",
                    FocusMode::Auto,
                    OpenAppHooks {
                        list_windows: |_| Ok(Vec::new()),
                        focus_window: |_| unreachable!(),
                        exists: |bin: &str| bin == "xterm",
                        spawn: |cmd: Command| {
                            assert_eq!(cmd.get_program(), OsStr::new("xterm"));
                            assert_eq!(
                                ops.events(),
                                vec![FakeEvent::Capture],
                                "Auto open_app must capture batch focus before spawning the new process"
                            );
                            Ok(4242)
                        },
                        settle: |dur| {
                            settled_dur = Some(dur);
                            Ok(())
                        },
                    },
                )
                .unwrap();
            assert_eq!(launched.name, "xterm");
            assert_eq!(launched.pid, Some(4242));
            assert!(launched.running);
            assert_eq!(settled_dur, Some(OPEN_APP_SETTLE_DELAY));
            assert_eq!(ops.events(), vec![FakeEvent::Capture]);
        }
        assert_eq!(
            ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev.clone()),
                FakeEvent::FocusWindow(prev.clone()),
            ]
        );

        // 3. Stop flag latched before launch aborts without capturing or spawning.
        let backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        backend.stop_flag.store(true, Ordering::Release);
        let ops = FakeBatchFocusOps::new(
            Some(pt),
            Some(prev.clone()),
            Some(other.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            let err = backend
                .open_app_with(
                    "xterm",
                    FocusMode::Auto,
                    OpenAppHooks {
                        list_windows: |_| Ok(Vec::new()),
                        focus_window: |_| unreachable!(),
                        exists: |bin: &str| bin == "xterm",
                        spawn: |_| unreachable!("pre-latched stop_flag must abort before spawn"),
                        settle: |_| unreachable!(),
                    },
                )
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::StoppedByUser);
            assert!(ops.events().is_empty());
        }

        // 4. Stop flag latched during post-launch settle aborts sleep_abortable promptly.
        let backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        let stop_for_spawn = Arc::clone(&backend.stop_flag);
        let started = Instant::now();
        let err = backend
            .open_app_with(
                "xterm",
                FocusMode::Auto,
                OpenAppHooks {
                    list_windows: |_| Ok(Vec::new()),
                    focus_window: |_| unreachable!(),
                    exists: |bin: &str| bin == "xterm",
                    spawn: |_| {
                        stop_for_spawn.store(true, Ordering::Release);
                        Ok(5151)
                    },
                    settle: |dur| wayland::sleep_abortable(&backend.stop_flag, dur),
                },
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(
            started.elapsed() < OPEN_APP_SETTLE_DELAY,
            "post-launch settle sleep must abort immediately when stop_flag is latched"
        );
    }

    #[test]
    fn find_elements_with_returns_none_when_atspi_unavailable_without_evicting_refs() {
        let x11_backend = backend_with_session(SessionKind::X11 {
            display: ":99998".into(),
        });
        let mut seeded = std::collections::HashMap::new();
        seeded.insert("@e1".into(), make_test_ref_entry("@e1", "", "", None, None));
        x11_backend.refs.insert("snap_seed", seeded);

        let params = FindParams {
            query: "Save".into(),
            role: Some("button".into()),
            app: None,
            window_id: None,
            limit: 1,
        };
        let mut saw_wayland = None;
        let mut saw_redact = None;
        let res = x11_backend
            .find_elements_with(
                &params,
                true,
                |_store, _params, _win, _scale, redact, wayland| {
                    saw_redact = Some(redact);
                    saw_wayland = Some(wayland);
                    Ok(None)
                },
            )
            .unwrap();
        assert!(res.is_none());
        assert_eq!(saw_wayland, Some(false));
        assert_eq!(saw_redact, Some(true));
        // Caller-held ref remains intact when AT-SPI2 is unavailable.
        assert!(x11_backend.refs.get("@e1").is_ok());

        let wayland_backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        });
        let mut wayland_flag = None;
        let res = wayland_backend
            .find_elements_with(
                &params,
                false,
                |_store, _params, _win, _scale, redact, wayland| {
                    assert!(!redact);
                    wayland_flag = Some(wayland);
                    Ok(None)
                },
            )
            .unwrap();
        assert!(res.is_none());
        assert_eq!(wayland_flag, Some(true));
    }

    #[test]
    fn menu_with_passes_output_scoped_window_hint_and_rejects_missing_app_on_isolated_output() {
        use desktop_core::{SessionOutput, enter_session_output_scope};

        let backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        });
        let out_b = SessionOutput {
            name: "AD-worker-b".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: None,
        };
        let worker_b_win = WindowInfo {
            id: 202,
            title: "Worker B - Chromium".into(),
            app: AppInfo {
                name: "Chromium".into(),
                bundle_id: Some("chromium".into()),
                pid: Some(2002),
                path: None,
                running: true,
            },
            bounds: Rect {
                x: 3840.0,
                y: 0.0,
                width: 1200.0,
                height: 800.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: true,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };
        let menu_path = vec!["File".into(), "New Tab".into()];

        let _scope = enter_session_output_scope(Some(out_b));

        // 1. Passes the matched output-scoped WindowInfo (with PID 2002) into the menu invoker.
        let res = backend
            .menu_with(
                "Chromium",
                &menu_path,
                true,
                || Ok(vec![worker_b_win.clone()]),
                |app, hint, path| {
                    assert_eq!(app, "Chromium");
                    assert_eq!(path, menu_path.as_slice());
                    let hint = hint.expect("output-scoped window hint must be forwarded");
                    assert_eq!(hint.id, 202);
                    assert_eq!(hint.app.pid, Some(2002));
                    Ok("invoked".into())
                },
            )
            .unwrap();
        assert_eq!(res, "invoked");

        // 2. Rejects when no window for the requested app exists on the isolated output.
        let err = backend
            .menu_with(
                "Firefox",
                &menu_path,
                true,
                || Ok(vec![worker_b_win]),
                |_, _, _| unreachable!("missing app on isolated output must not invoke AT-SPI2"),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.message.contains("AD-worker-b"));
    }

    #[test]
    fn isolated_output_ref_hid_focuses_unfocused_window_using_global_hyprland_focus() {
        use crate::batch_focus::SavedFocusWindow;
        use crate::batch_focus::tests::{FakeBatchFocusOps, FakeEvent};
        use desktop_core::{SessionOutput, enter_session_output_scope};

        let out_b = SessionOutput {
            name: "AD-worker-b".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: Some(Rect {
                x: 3840.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
        };
        let bounds = Rect {
            x: 3900.0,
            y: 120.0,
            width: 160.0,
            height: 40.0,
        };
        let wid_owner = 101;
        let wid_worker_b = 202;

        let backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        });
        let mut entries = std::collections::HashMap::new();
        let mut ref_entry = make_test_ref_entry(
            "@e1",
            ":1.99",
            "/org/a11y/atspi/accessible/1",
            Some(bounds),
            None,
        );
        ref_entry.window_id = Some(wid_worker_b);
        ref_entry.actions = vec![ElementAction::SetValue];
        entries.insert("@e1".into(), ref_entry);

        let _scope = enter_session_output_scope(Some(out_b));
        backend.refs.insert("s_iso", entries);

        // Even while inside an isolated output scope, `global_focused_window_id_with` returns the
        // true global Hyprland focus (owner window or None), never an output-local fallback.
        assert_eq!(
            backend.global_focused_window_id_with(
                true,
                || unreachable!("Hyprland path must not query X11"),
                || Some(wid_owner),
            ),
            Some(wid_owner)
        );
        assert_eq!(
            backend.global_focused_window_id_with(
                true,
                || unreachable!("Hyprland path must not query X11"),
                || None,
            ),
            None
        );

        let resolve_ok = |rid: &str, entry: atspi::AtSpiRefEntry| {
            Ok(ResolvedRef {
                ref_id: rid.to_string(),
                app: entry.app,
                window_id: entry.window_id,
                bounds: Some(bounds),
                actions: entry.actions,
            })
        };

        let owner_pt = Point { x: 400.0, y: 300.0 };
        let prev = SavedFocusWindow::Hyprland("0x101".into());
        let worker_addr = SavedFocusWindow::Hyprland("0x202".into());

        // 1. click_ref HID fallback: global focus on owner forces focus_window(wid_worker_b)
        //    with batch-focus capture + settle before click.
        let ops = FakeBatchFocusOps::new(
            Some(owner_pt),
            Some(prev.clone()),
            Some(worker_addr.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            let events = std::cell::RefCell::new(Vec::<String>::new());
            click_ref_with(
                &backend.refs,
                &backend.stop_flag,
                "@e1",
                MouseButton::Left,
                1,
                Modifiers::default(),
                ClickMode::Pointer,
                FocusMode::Auto,
                |_| Ok(false),
                || {
                    backend.global_focused_window_id_with(
                        true,
                        || unreachable!(),
                        || Some(wid_owner),
                    )
                },
                |wid| {
                    backend.capture_batch_focus_if_needed(FocusMode::Auto);
                    assert_eq!(ops.events(), vec![FakeEvent::Capture]);
                    events.borrow_mut().push(format!("focus({wid})"));
                    Ok(())
                },
                |dur| {
                    assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                    events.borrow_mut().push("settle".into());
                    Ok(())
                },
                resolve_ok,
                |pt| {
                    events
                        .borrow_mut()
                        .push(format!("click({:.0},{:.0})", pt.x, pt.y));
                    Ok(StepExecInfo {
                        detail: "clicked".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
            assert_eq!(
                events.into_inner(),
                vec!["focus(202)", "settle", "click(3980,140)"]
            );
        }
        assert_eq!(
            ops.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(owner_pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev.clone()),
                FakeEvent::FocusWindow(prev.clone()),
            ]
        );

        // 2. scroll_ref: global focus on owner forces focus_window(wid_worker_b) + settle before scroll.
        let events = std::cell::RefCell::new(Vec::<String>::new());
        scroll_ref_with(
            &backend.session,
            &backend.refs,
            &backend.stop_flag,
            "@e1",
            FocusMode::Auto,
            ScrollRefHooks {
                focused_window_id: || {
                    backend.global_focused_window_id_with(true, || unreachable!(), || None)
                },
                focus_window: |wid| {
                    events.borrow_mut().push(format!("focus({wid})"));
                    Ok(())
                },
                settle: |dur| {
                    assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                    events.borrow_mut().push("settle".into());
                    Ok(())
                },
                resolve_entry: resolve_ok,
                scroll_point: |pt: Point| {
                    events
                        .borrow_mut()
                        .push(format!("scroll({:.0},{:.0})", pt.x, pt.y));
                    Ok(StepExecInfo {
                        detail: "scrolled".into(),
                        used_background: false,
                    })
                },
            },
        )
        .unwrap();
        assert_eq!(
            events.into_inner(),
            vec!["focus(202)", "settle", "scroll(3980,140)"]
        );

        // 3. set_text: both AT-SPI SetTextContents + submit=true Return submission AND HID fallback
        //    focus wid_worker_b when global focus is on owner, and skip when global focus == wid_worker_b.
        for (label, editable_ok, submit) in [
            ("semantic_submit", true, true),
            ("hid_fallback", false, false),
        ] {
            let events = std::cell::RefCell::new(Vec::<String>::new());
            set_text_with(
                &backend.session,
                &backend.refs,
                &backend.stop_flag,
                Some("@e1"),
                "hello",
                true,
                submit,
                TextMethod::Auto,
                FocusMode::Auto,
                |_, _, _| Ok(editable_ok),
                || {
                    backend.global_focused_window_id_with(
                        true,
                        || unreachable!(),
                        || Some(wid_owner),
                    )
                },
                |wid| {
                    events.borrow_mut().push(format!("focus({wid})"));
                    Ok(())
                },
                |dur| {
                    assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                    events.borrow_mut().push("settle".into());
                    Ok(())
                },
                resolve_ok,
                |_| {
                    events.borrow_mut().push("submit_return".into());
                    Ok(())
                },
                |_| {
                    events.borrow_mut().push("hid_text".into());
                    Ok(StepExecInfo {
                        detail: "typed".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
            let expected_tail = if editable_ok {
                "submit_return"
            } else {
                "hid_text"
            };
            assert_eq!(
                events.into_inner(),
                vec!["focus(202)", "settle", expected_tail],
                "case {label}"
            );
        }

        // 4. When global focus is already on wid_worker_b, redundant focus & settle are skipped.
        let mut clicked = false;
        click_ref_with(
            &backend.refs,
            &backend.stop_flag,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| Ok(false),
            || {
                backend.global_focused_window_id_with(
                    true,
                    || unreachable!(),
                    || Some(wid_worker_b),
                )
            },
            |_| unreachable!("already globally focused window must not call focus_window"),
            |_| unreachable!("already globally focused window must not sleep"),
            resolve_ok,
            |_| {
                clicked = true;
                Ok(StepExecInfo {
                    detail: "clicked".into(),
                    used_background: false,
                })
            },
        )
        .unwrap();
        assert!(clicked);

        // 5. Inside an isolated output, focus_window errors fail closed instead of leaking HID input.
        let err = click_ref_with(
            &backend.refs,
            &backend.stop_flag,
            "@e1",
            MouseButton::Left,
            1,
            Modifiers::default(),
            ClickMode::Pointer,
            FocusMode::Auto,
            |_| Ok(false),
            || Some(wid_owner),
            |_| {
                Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    "window w202 is not on session output \"AD-worker-b\"",
                    "Call list_windows inside this isolated session.",
                ))
            },
            |_| unreachable!("failed focus must not settle"),
            |_, _| unreachable!("failed isolated focus must fail closed before resolve"),
            |_| unreachable!("failed isolated focus must fail closed before click"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
    }

    #[test]
    fn isolated_key_and_untargeted_set_text_focus_output_under_seat_lock_and_reject_empty_output() {
        use crate::batch_focus::SavedFocusWindow;
        use crate::batch_focus::tests::{FakeBatchFocusOps, FakeEvent};
        use desktop_core::{SessionOutput, enter_session_output_scope};

        let out_b = SessionOutput {
            name: "AD-worker-b".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: Some(Rect {
                x: 3840.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
        };
        let mk_win = |id: u32, focused: bool| WindowInfo {
            id,
            title: format!("Worker B Win {id}"),
            app: AppInfo {
                name: "chromium".into(),
                bundle_id: Some("chromium".into()),
                pid: Some(2002),
                path: None,
                running: true,
            },
            bounds: Rect {
                x: 3850.0,
                y: 20.0,
                width: 1200.0,
                height: 800.0,
            },
            layer: 0,
            alpha: 1.0,
            focused,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };
        let wid_owner = 101;
        let wid_b1 = 202;
        let wid_b2 = 203;
        let owner_pt = Point { x: 200.0, y: 150.0 };
        let prev = SavedFocusWindow::Hyprland("0x101".into());
        let worker_addr = SavedFocusWindow::Hyprland("0x202".into());

        let backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        });
        let _scope = enter_session_output_scope(Some(out_b));

        // 1. Isolated key on an empty output returns NotFound without capturing batch focus or dispatching.
        let ops_empty = FakeBatchFocusOps::new(
            Some(owner_pt),
            Some(prev.clone()),
            Some(worker_addr.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops_empty) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            let err = backend
                .key_with_isolated_focus(
                    FocusMode::Auto,
                    true,
                    IsolatedKeyboardFocusHooks {
                        list_output_windows: |out: &SessionOutput| {
                            assert_eq!(out.name, "AD-worker-b");
                            assert!(
                                backend.seat_lock.try_lock().is_err(),
                                "seat_lock must be held during isolated key check"
                            );
                            Ok(Vec::new())
                        },
                        global_focused_window_id: || {
                            unreachable!("empty output must fail before querying global focus")
                        },
                        focus_window_on_output: |_: u32, _: &SessionOutput| {
                            unreachable!("empty output must not focus any window")
                        },
                        settle: |_| unreachable!("empty output must not settle"),
                        active_window_excluded_output: |_: &HashSet<String>| {
                            unreachable!("scoped session must not check unscoped excluded active")
                        },
                    },
                    || unreachable!("empty output must not dispatch key"),
                )
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::NotFound);
            assert!(err.message.contains("AD-worker-b"));
            assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
            assert!(
                ops_empty.events().is_empty(),
                "NotFound must not capture batch focus"
            );
        }
        assert!(ops_empty.events().is_empty());

        // 2. Isolated key when global focus is on owner: captures batch focus BEFORE focusing
        //    output window under seat_lock, settles, dispatches, and restores owner on Drop.
        let ops_key = FakeBatchFocusOps::new(
            Some(owner_pt),
            Some(prev.clone()),
            Some(worker_addr.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops_key) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            let events = std::cell::RefCell::new(Vec::<String>::new());
            let info = backend
                .key_with_isolated_focus(
                    FocusMode::Auto,
                    true,
                    IsolatedKeyboardFocusHooks {
                        list_output_windows: |_: &SessionOutput| Ok(vec![mk_win(wid_b1, false)]),
                        global_focused_window_id: || Some(wid_owner),
                        focus_window_on_output: |wid: u32, out: &SessionOutput| {
                            assert_eq!(wid, wid_b1);
                            assert_eq!(out.name, "AD-worker-b");
                            assert!(
                                backend.seat_lock.try_lock().is_err(),
                                "focus_window_on_output must run under seat_lock"
                            );
                            assert_eq!(
                                ops_key.events(),
                                vec![FakeEvent::Capture],
                                "batch focus must be captured before focusing isolated window"
                            );
                            events.borrow_mut().push(format!("focus({wid})"));
                            Ok(mk_win(wid, true))
                        },
                        settle: |dur| {
                            assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                            events.borrow_mut().push("settle".into());
                            Ok(())
                        },
                        active_window_excluded_output: |_: &HashSet<String>| {
                            unreachable!("scoped session must not check unscoped excluded active")
                        },
                    },
                    || {
                        assert!(
                            backend.seat_lock.try_lock().is_err(),
                            "key dispatch must run under seat_lock"
                        );
                        events.borrow_mut().push("dispatch_key".into());
                        Ok(StepExecInfo {
                            detail: "key sent".into(),
                            used_background: false,
                        })
                    },
                )
                .unwrap();
            assert_eq!(info.detail, "key sent");
            assert_eq!(
                events.into_inner(),
                vec!["focus(202)", "settle", "dispatch_key"]
            );

            // Second key when global focus is already on another window of the same isolated
            // output skips focus_window_on_output and settle.
            let mut dispatched_second = false;
            backend
                .key_with_isolated_focus(
                    FocusMode::Auto,
                    true,
                    IsolatedKeyboardFocusHooks {
                        list_output_windows: |_: &SessionOutput| {
                            Ok(vec![mk_win(wid_b1, false), mk_win(wid_b2, true)])
                        },
                        global_focused_window_id: || Some(wid_b2),
                        focus_window_on_output: |_: u32, _: &SessionOutput| {
                            unreachable!("already focused on output must skip refocus")
                        },
                        settle: |_| unreachable!("already focused on output must skip settle"),
                        active_window_excluded_output: |_: &HashSet<String>| {
                            unreachable!("scoped session must not check unscoped excluded active")
                        },
                    },
                    || {
                        dispatched_second = true;
                        Ok(StepExecInfo {
                            detail: "key 2".into(),
                            used_background: false,
                        })
                    },
                )
                .unwrap();
            assert!(dispatched_second);
        }
        assert_eq!(
            ops_key.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(owner_pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev.clone()),
                FakeEvent::FocusWindow(prev.clone()),
            ]
        );

        // 3. Isolated set_text(ref_id=None): returns NotFound when output has no windows, and
        //    focuses output window under seat_lock with batch-focus capture when global focus is
        //    elsewhere.
        let ops_text = FakeBatchFocusOps::new(
            Some(owner_pt),
            Some(prev.clone()),
            Some(worker_addr),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops_text) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();

            // 3a. Empty isolated output -> NotFound before batch-focus capture or text entry.
            {
                let seat_empty = std::cell::RefCell::new(None);
                let err = set_text_with(
                    &backend.session,
                    &backend.refs,
                    &backend.stop_flag,
                    None,
                    "hello",
                    false,
                    false,
                    TextMethod::Type,
                    FocusMode::Auto,
                    |_, _, _| unreachable!(),
                    || unreachable!(),
                    |_| unreachable!(),
                    |_| unreachable!(),
                    |_, _| unreachable!(),
                    |_| unreachable!(),
                    |focus_bounds| {
                        *seat_empty.borrow_mut() =
                            Some(backend.seat_lock.lock().unwrap_or_else(|e| e.into_inner()));
                        backend.run_set_text_hid_with(
                            focus_bounds,
                            FocusMode::Auto,
                            true,
                            IsolatedKeyboardFocusHooks {
                                list_output_windows: |_: &SessionOutput| Ok(Vec::new()),
                                global_focused_window_id: || unreachable!(),
                                focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                                settle: |_| unreachable!(),
                                active_window_excluded_output: |_: &HashSet<String>| unreachable!(),
                            },
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| unreachable!(),
                                monitors: || unreachable!(),
                            },
                            |_| unreachable!("empty output must not enter text"),
                        )
                    },
                )
                .unwrap_err();
                assert_eq!(err.code, ErrorCode::NotFound);
                assert!(err.message.contains("AD-worker-b"));
                assert!(ops_text.events().is_empty());
            }

            // 3b. Global focus on owner -> acquires seat_lock, captures batch focus, focuses
            //     isolated window, settles, then runs text entry.
            {
                let events = std::cell::RefCell::new(Vec::<String>::new());
                let seat_text = std::cell::RefCell::new(None);
                let info = set_text_with(
                    &backend.session,
                    &backend.refs,
                    &backend.stop_flag,
                    None,
                    "hello",
                    false,
                    false,
                    TextMethod::Type,
                    FocusMode::Auto,
                    |_, _, _| unreachable!(),
                    || unreachable!(),
                    |_| unreachable!(),
                    |_| unreachable!(),
                    |_, _| unreachable!(),
                    |_| unreachable!(),
                    |focus_bounds| {
                        assert!(focus_bounds.is_none());
                        *seat_text.borrow_mut() =
                            Some(backend.seat_lock.lock().unwrap_or_else(|e| e.into_inner()));
                        backend.run_set_text_hid_with(
                            focus_bounds,
                            FocusMode::Auto,
                            true,
                            IsolatedKeyboardFocusHooks {
                                list_output_windows: |_: &SessionOutput| {
                                    Ok(vec![mk_win(wid_b1, false)])
                                },
                                global_focused_window_id: || Some(wid_owner),
                                focus_window_on_output: |wid: u32, out: &SessionOutput| {
                                    assert_eq!(wid, wid_b1);
                                    assert_eq!(out.name, "AD-worker-b");
                                    assert!(
                                        backend.seat_lock.try_lock().is_err(),
                                        "set_text(ref_id=None) focus must run under seat_lock"
                                    );
                                    assert_eq!(
                                        ops_text.events(),
                                        vec![FakeEvent::Capture],
                                        "batch focus must capture before focusing isolated window"
                                    );
                                    events.borrow_mut().push(format!("focus({wid})"));
                                    Ok(mk_win(wid, true))
                                },
                                settle: |dur| {
                                    assert_eq!(dur, REF_FOCUS_SETTLE_DELAY);
                                    events.borrow_mut().push("settle".into());
                                    Ok(())
                                },
                                active_window_excluded_output: |_: &HashSet<String>| {
                                    unreachable!(
                                        "scoped session must not check unscoped excluded active"
                                    )
                                },
                            },
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| {
                                    unreachable!("ref_id=None has no pointer click bounds")
                                },
                                monitors: || {
                                    unreachable!("scoped session must not query unscoped monitors")
                                },
                            },
                            |click_pt| {
                                assert!(click_pt.is_none());
                                assert!(
                                    backend.seat_lock.try_lock().is_err(),
                                    "set_text(ref_id=None) dispatch must run under seat_lock"
                                );
                                events.borrow_mut().push("enter_text".into());
                                Ok(StepExecInfo {
                                    detail: "typed".into(),
                                    used_background: false,
                                })
                            },
                        )
                    },
                )
                .unwrap();
                assert_eq!(info.detail, "typed");
                assert_eq!(
                    events.into_inner(),
                    vec!["focus(202)", "settle", "enter_text"]
                );
            }
        }
        assert_eq!(
            ops_text.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(owner_pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev.clone()),
                FakeEvent::FocusWindow(prev),
            ]
        );
    }

    #[test]
    fn isolated_pointer_actions_reject_out_of_bounds_coordinates_with_bounds_hint() {
        use crate::batch_focus::SavedFocusWindow;
        use crate::batch_focus::tests::{FakeBatchFocusOps, FakeEvent};
        use desktop_core::{SessionOutput, enter_session_output_scope};

        let live_bounds = Rect {
            x: 3840.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let out_b = SessionOutput {
            name: "AD-worker-b".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: Some(live_bounds),
        };
        let owner_pt = Point { x: 500.0, y: 400.0 };
        let sibling_pt = Point {
            x: 2000.0,
            y: 400.0,
        };
        let edge_oob_pt = Point {
            x: 5760.0,
            y: 400.0,
        };
        let inside_a = Point {
            x: 4000.0,
            y: 300.0,
        };
        let inside_b = Point {
            x: 5759.6,
            y: 1079.6,
        };

        let backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        });
        let prev = SavedFocusWindow::Hyprland("0x101".into());
        let other = SavedFocusWindow::Hyprland("0x202".into());

        // 1. Out-of-bounds coordinates are rejected across click, hover, drag (from & to), and
        //    scroll with InvalidInput + actionable bounds hint, WITHOUT capturing batch focus.
        let _scope = enter_session_output_scope(Some(out_b));
        let ops_oob = FakeBatchFocusOps::new(
            Some(owner_pt),
            Some(prev.clone()),
            Some(other.clone()),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops_oob) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();

            let check_oob_err = |label: &str, err: RpcError| {
                assert_eq!(err.code, ErrorCode::InvalidInput, "{label}: {err}");
                assert!(
                    err.message.contains("AD-worker-b"),
                    "{label}: missing output name in {}",
                    err.message
                );
                assert!(
                    err.message.contains("[3840, 5760) x [0, 1080)"),
                    "{label}: missing bounds in {}",
                    err.message
                );
                let next = err.next.as_deref().unwrap_or_default();
                assert!(
                    next.contains("[3840, 5760) x [0, 1080)"),
                    "{label}: missing bounds in next hint: {next}"
                );
            };

            for pt in [owner_pt, sibling_pt, edge_oob_pt] {
                check_oob_err(
                    "click_point",
                    backend
                        .click_point_with(
                            pt,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| Ok(live_bounds),
                                monitors: || unreachable!("scoped session must not query monitors"),
                            },
                            |_| unreachable!("out-of-bounds click must not dispatch"),
                        )
                        .unwrap_err(),
                );
                check_oob_err(
                    "hover_point",
                    backend
                        .hover_point_with(
                            pt,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| Ok(live_bounds),
                                monitors: || unreachable!("scoped session must not query monitors"),
                            },
                            |_| unreachable!("out-of-bounds hover must not dispatch"),
                        )
                        .unwrap_err(),
                );
                check_oob_err(
                    "scroll",
                    backend
                        .scroll_with(
                            pt,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| Ok(live_bounds),
                                monitors: || unreachable!("scoped session must not query monitors"),
                            },
                            |_| unreachable!("out-of-bounds scroll must not dispatch"),
                        )
                        .unwrap_err(),
                );
            }

            // Drag validates both `from` and `to` before capturing or dispatching.
            let drag_from_err = backend
                .drag_with(
                    owner_pt,
                    inside_a,
                    FocusMode::Auto,
                    true,
                    PointerGuardHooks {
                        output_bounds: |_: &SessionOutput| Ok(live_bounds),
                        monitors: || unreachable!("scoped session must not query monitors"),
                    },
                    |_, _| unreachable!("out-of-bounds drag(from) must not dispatch"),
                )
                .unwrap_err();
            check_oob_err("drag(from)", drag_from_err);

            let drag_to_err = backend
                .drag_with(
                    inside_a,
                    sibling_pt,
                    FocusMode::Auto,
                    true,
                    PointerGuardHooks {
                        output_bounds: |_: &SessionOutput| Ok(live_bounds),
                        monitors: || unreachable!("scoped session must not query monitors"),
                    },
                    |_, _| unreachable!("out-of-bounds drag(to) must not dispatch"),
                )
                .unwrap_err();
            check_oob_err("drag(to)", drag_to_err);

            assert!(
                ops_oob.events().is_empty(),
                "rejected out-of-bounds pointer calls must not capture batch focus"
            );
        }
        assert!(ops_oob.events().is_empty());

        // 2. In-bounds coordinates succeed, capture batch focus, clamp fractional edge rounding,
        //    and forward confined points to dispatch.
        let ops_ok = FakeBatchFocusOps::new(
            Some(owner_pt),
            Some(prev.clone()),
            Some(other),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops_ok) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();

            let mut saw_click = None;
            backend
                .click_point_with(
                    inside_b,
                    FocusMode::Auto,
                    true,
                    PointerGuardHooks {
                        output_bounds: |_: &SessionOutput| Ok(live_bounds),
                        monitors: || unreachable!("scoped session must not query monitors"),
                    },
                    |pt| {
                        assert_eq!(ops_ok.events(), vec![FakeEvent::Capture]);
                        saw_click = Some(pt);
                        Ok(StepExecInfo {
                            detail: "clicked".into(),
                            used_background: false,
                        })
                    },
                )
                .unwrap();
            assert_eq!(
                saw_click,
                Some(Point {
                    x: 5759.0,
                    y: 1079.0
                })
            );

            let mut saw_hover = None;
            backend
                .hover_point_with(
                    inside_a,
                    FocusMode::Auto,
                    true,
                    PointerGuardHooks {
                        output_bounds: |_: &SessionOutput| Ok(live_bounds),
                        monitors: || unreachable!("scoped session must not query monitors"),
                    },
                    |pt| {
                        saw_hover = Some(pt);
                        Ok(StepExecInfo {
                            detail: "hovered".into(),
                            used_background: false,
                        })
                    },
                )
                .unwrap();
            assert_eq!(saw_hover, Some(inside_a));

            let mut saw_drag = None;
            backend
                .drag_with(
                    inside_a,
                    inside_b,
                    FocusMode::Auto,
                    true,
                    PointerGuardHooks {
                        output_bounds: |_: &SessionOutput| Ok(live_bounds),
                        monitors: || unreachable!("scoped session must not query monitors"),
                    },
                    |from, to| {
                        saw_drag = Some((from, to));
                        Ok(StepExecInfo {
                            detail: "dragged".into(),
                            used_background: false,
                        })
                    },
                )
                .unwrap();
            assert_eq!(
                saw_drag,
                Some((
                    inside_a,
                    Point {
                        x: 5759.0,
                        y: 1079.0
                    }
                ))
            );

            let mut saw_scroll = None;
            backend
                .scroll_with(
                    inside_a,
                    FocusMode::Auto,
                    true,
                    PointerGuardHooks {
                        output_bounds: |_: &SessionOutput| Ok(live_bounds),
                        monitors: || unreachable!("scoped session must not query monitors"),
                    },
                    |pt| {
                        saw_scroll = Some(pt);
                        Ok(StepExecInfo {
                            detail: "scrolled".into(),
                            used_background: false,
                        })
                    },
                )
                .unwrap();
            assert_eq!(saw_scroll, Some(inside_a));
        }
        assert_eq!(
            ops_ok.events(),
            vec![
                FakeEvent::Capture,
                FakeEvent::RestoreCursor(owner_pt),
                FakeEvent::ActiveWindow,
                FakeEvent::WindowExists(prev.clone()),
                FakeEvent::FocusWindow(prev),
            ]
        );

        // 3. Outside an isolated session scope with no active isolated outputs, coordinates pass
        //    through without any output or monitor lookup.
        drop(_scope);
        let mut saw_unscoped = None;
        backend
            .click_point_with(
                owner_pt,
                FocusMode::Auto,
                true,
                PointerGuardHooks {
                    output_bounds: |_: &SessionOutput| {
                        unreachable!("non-isolated session must not query isolated output bounds")
                    },
                    monitors: || {
                        unreachable!("empty hypr_outputs must not query monitors (zero overhead)")
                    },
                },
                |pt| {
                    saw_unscoped = Some(pt);
                    Ok(StepExecInfo {
                        detail: "clicked".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        assert_eq!(saw_unscoped, Some(owner_pt));
    }

    #[test]
    fn connect_sweeps_orphaned_hyprland_outputs_best_effort_without_failing_startup() {
        let wayland_session = || {
            Some(SessionKind::Wayland {
                wayland_display: "wayland-1".into(),
                xwayland_display: None,
            })
        };

        // 1. Wayland + Hyprland invokes the orphan sweep once and succeeds.
        let swept = std::cell::Cell::new(0usize);
        let backend = LinuxBackend::connect_with(
            LinuxConfig::default(),
            |_| wayland_session(),
            || true,
            || {
                swept.set(swept.get() + 1);
                Ok(vec!["AD-a1b2c3d4".into()])
            },
        )
        .expect("connect should succeed after sweeping orphaned outputs");
        assert_eq!(swept.get(), 1);
        assert!(backend.session_kind().is_wayland());

        // 2. Sweep errors (hyprctl failure or timeout) are logged best-effort without failing startup.
        for err in [
            RpcError::new(ErrorCode::BackendError, "hyprctl exited with status 1"),
            RpcError::new(ErrorCode::Timeout, "hyprctl timed out"),
        ] {
            let called = std::cell::Cell::new(0usize);
            let backend = LinuxBackend::connect_with(
                LinuxConfig::default(),
                |_| wayland_session(),
                || true,
                || {
                    called.set(called.get() + 1);
                    Err(err.clone())
                },
            )
            .expect("connect must not fail when hyprctl orphan sweep errors");
            assert_eq!(called.get(), 1);
            assert!(backend.session_kind().is_wayland());
        }

        // 3. Non-Hyprland Wayland sessions never invoke the Hyprland orphan sweep.
        let backend = LinuxBackend::connect_with(
            LinuxConfig::default(),
            |_| wayland_session(),
            || false,
            || panic!("orphan sweep must not run outside Hyprland"),
        )
        .expect("connect should succeed on non-Hyprland Wayland");
        assert!(backend.session_kind().is_wayland());
    }

    #[test]
    fn read_text_with_dispatches_clipboard_ref_window_focused_and_errors() {
        let refs = LinuxRefStore::new();
        let make_win = |id: u32, title: &str, focused: bool| WindowInfo {
            id,
            title: title.into(),
            app: AppInfo {
                name: "Editor".into(),
                bundle_id: Some("editor".into()),
                pid: Some(42),
                path: None,
                running: true,
            },
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            layer: 0,
            alpha: 1.0,
            focused,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };

        let mut entries = std::collections::HashMap::new();
        entries.insert(
            "@e1".into(),
            atspi::AtSpiRefEntry {
                ref_id: "@e1".into(),
                bus_name: ":1.42".into(),
                object_path: "/org/a11y/atspi/accessible/1".into(),
                app: make_win(10, "Notes", true).app,
                window_id: Some(10),
                bounds: None,
                actions: Vec::new(),
                is_password: true,
                wayland_transform: None,
            },
        );
        entries.insert(
            "@e2".into(),
            atspi::AtSpiRefEntry {
                ref_id: "@e2".into(),
                bus_name: String::new(),
                object_path: String::new(),
                app: make_win(10, "Notes", true).app,
                window_id: Some(10),
                bounds: None,
                actions: Vec::new(),
                is_password: false,
                wayland_transform: None,
            },
        );
        refs.insert("snap-1", entries);

        // 1. Clipboard mode stays unchanged and ignores ref_id/window_id.
        let clip = read_text_with(
            &refs,
            None,
            Some("@missing"),
            Some(999),
            ReadTextMode::Clipboard,
            true,
            || Ok("copied".into()),
            |_, _, _| unreachable!("clipboard mode must not call read_ref_text"),
            || unreachable!("clipboard mode must not list windows"),
            || unreachable!("clipboard mode must not query focused window"),
            |_, _, _, _| unreachable!("clipboard mode must not call read_window_text"),
        )
        .unwrap();
        assert_eq!(clip.text, "copied");
        assert_eq!(clip.source, "clipboard");

        // 2. ref_id takes precedence over window_id and redacts password refs offline.
        let pw_ref = read_text_with(
            &refs,
            None,
            Some("@e1"),
            Some(10),
            ReadTextMode::Value,
            true,
            || unreachable!(),
            atspi::read_atspi_text,
            || unreachable!(),
            || unreachable!(),
            |_, _, _, _| unreachable!(),
        )
        .unwrap();
        assert_eq!(pw_ref.text, "<redacted>");
        assert_eq!(pw_ref.source, "atspi:redacted");

        // Non-AT-SPI2 fallback ref returns actionable BackendError with Next hint.
        let no_handle = read_text_with(
            &refs,
            None,
            Some("@e2"),
            None,
            ReadTextMode::Value,
            true,
            || unreachable!(),
            atspi::read_atspi_text,
            || unreachable!(),
            || unreachable!(),
            |_, _, _, _| unreachable!(),
        )
        .unwrap_err();
        assert_eq!(no_handle.code, ErrorCode::BackendError);
        assert!(no_handle.next.as_deref().is_some_and(|n| !n.is_empty()));

        // Unknown/stale ref returns StaleRef.
        let stale = read_text_with(
            &refs,
            None,
            Some("@e999"),
            None,
            ReadTextMode::Value,
            true,
            || unreachable!(),
            |_, _, _| unreachable!(),
            || unreachable!(),
            || unreachable!(),
            |_, _, _, _| unreachable!(),
        )
        .unwrap_err();
        assert_eq!(stale.code, ErrorCode::StaleRef);

        // 3. ref_id=None + window_id=Some(wid) resolves the matching WindowInfo and source w{wid}.
        let win_res = read_text_with(
            &refs,
            None,
            None,
            Some(42),
            ReadTextMode::Value,
            true,
            || unreachable!(),
            |_, _, _| unreachable!(),
            || {
                Ok(vec![
                    make_win(10, "Other", true),
                    make_win(42, "Target", false),
                ])
            },
            || unreachable!("explicit window_id must not query focused_window"),
            |win, mode, redact, source| {
                let win = win.expect("window_id path must pass resolved WindowInfo");
                assert_eq!(win.id, 42);
                assert_eq!(win.title, "Target");
                assert_eq!(mode, ReadTextMode::Value);
                assert!(redact);
                assert_eq!(source, "w42");
                Ok(ReadTextResult {
                    text: "window text".into(),
                    source: source.into(),
                })
            },
        )
        .unwrap();
        assert_eq!(win_res.text, "window text");
        assert_eq!(win_res.source, "w42");

        // 4. Missing window_id returns actionable NotFound with Next hint before touching AT-SPI2.
        let missing_win = read_text_with(
            &refs,
            None,
            None,
            Some(777),
            ReadTextMode::Selection,
            true,
            || unreachable!(),
            |_, _, _| unreachable!(),
            || Ok(vec![make_win(10, "Other", true)]),
            || unreachable!(),
            |_, _, _, _| unreachable!("missing window must fail before AT-SPI2 read"),
        )
        .unwrap_err();
        assert_eq!(missing_win.code, ErrorCode::NotFound);
        assert!(missing_win.message.contains("w777"));
        assert!(missing_win.next.as_deref().is_some_and(|n| !n.is_empty()));

        // 5. ref_id=None + window_id=None uses focused_window (Some on X11/Hyprland, None on
        //    pure Wayland) and returns source "focused".
        let focused_res = read_text_with(
            &refs,
            None,
            None,
            None,
            ReadTextMode::Selection,
            false,
            || unreachable!(),
            |_, _, _| unreachable!(),
            || unreachable!("focused path must not list all windows"),
            || Ok(Some(make_win(10, "Active", true))),
            |win, mode, redact, source| {
                assert_eq!(win.map(|w| w.id), Some(10));
                assert_eq!(mode, ReadTextMode::Selection);
                assert!(!redact);
                assert_eq!(source, "focused");
                Ok(ReadTextResult {
                    text: "selected".into(),
                    source: source.into(),
                })
            },
        )
        .unwrap();
        assert_eq!(focused_res.text, "selected");
        assert_eq!(focused_res.source, "focused");

        // Pure Wayland / no-WM-focus still delegates win=None to AT-SPI2 with source "focused".
        let wayland_focused = read_text_with(
            &refs,
            None,
            None,
            None,
            ReadTextMode::Value,
            true,
            || unreachable!(),
            |_, _, _| unreachable!(),
            || unreachable!(),
            || Ok(None),
            |win, _, _, source| {
                assert!(win.is_none());
                assert_eq!(source, "focused");
                Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    "AT-SPI2 accessibility bus unavailable",
                    "Use mode=\"clipboard\" or ensure at-spi2-core is running.",
                ))
            },
        )
        .unwrap_err();
        assert_eq!(wayland_focused.code, ErrorCode::BackendError);
        assert!(
            wayland_focused
                .next
                .as_deref()
                .is_some_and(|n| !n.is_empty())
        );
    }

    #[test]
    fn read_text_with_scopes_isolated_hyprland_output() {
        use desktop_core::{SessionOutput, enter_session_output_scope};

        let refs = LinuxRefStore::new();
        let out_b = SessionOutput {
            name: "AD-worker-b".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: None,
        };
        let wayland_backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        });
        let x11_backend = backend_with_session(SessionKind::X11 {
            display: ":0".into(),
        });

        // Verify active isolated output gating on Wayland + Hyprland only.
        assert!(wayland_backend.isolated_hyprland_output(true).is_none());
        {
            let _scope = enter_session_output_scope(Some(out_b.clone()));
            assert_eq!(
                wayland_backend
                    .isolated_hyprland_output(true)
                    .map(|o| o.name),
                Some("AD-worker-b".into())
            );
            assert!(wayland_backend.isolated_hyprland_output(false).is_none());
            assert!(x11_backend.isolated_hyprland_output(true).is_none());
        }

        let worker_b_win = WindowInfo {
            id: 202,
            title: "Worker B - Notes".into(),
            app: AppInfo {
                name: "Editor".into(),
                bundle_id: Some("editor".into()),
                pid: Some(2002),
                path: None,
                running: true,
            },
            bounds: Rect {
                x: 3840.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: true,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };
        let mut entries = std::collections::HashMap::new();
        entries.insert(
            "@e1".into(),
            atspi::AtSpiRefEntry {
                ref_id: "@e1".into(),
                bus_name: ":1.202".into(),
                object_path: "/org/a11y/atspi/accessible/1".into(),
                app: worker_b_win.app.clone(),
                window_id: Some(202),
                bounds: None,
                actions: Vec::new(),
                is_password: true,
                wayland_transform: None,
            },
        );
        refs.insert("snap-isolated", entries);

        // 1. Empty isolated output rejects Value and Selection without calling AT-SPI2.
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            let err = read_text_with(
                &refs,
                Some(&out_b),
                None,
                None,
                mode,
                true,
                || unreachable!(),
                |_, _, _| unreachable!(),
                || unreachable!(),
                || Ok(None),
                |_, _, _, _| {
                    unreachable!("empty isolated output must never call read_window_text / AT-SPI2")
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::NotFound);
            assert!(
                err.message.contains("AD-worker-b"),
                "expected session output name in error: {}",
                err.message
            );
            assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        }

        // 2. Isolated output with an open window forwards Some(&win) for Value and Selection.
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            let res = read_text_with(
                &refs,
                Some(&out_b),
                None,
                None,
                mode,
                true,
                || unreachable!(),
                |_, _, _| unreachable!(),
                || unreachable!(),
                || Ok(Some(worker_b_win.clone())),
                |win, got_mode, redact, source| {
                    let win = win.expect("isolated output window must be passed to AT-SPI2");
                    assert_eq!(win.id, 202);
                    assert_eq!(win.app.pid, Some(2002));
                    assert_eq!(got_mode, mode);
                    assert!(redact);
                    assert_eq!(source, "focused");
                    Ok(ReadTextResult {
                        text: "worker-b text".into(),
                        source: source.into(),
                    })
                },
            )
            .unwrap();
            assert_eq!(res.text, "worker-b text");
            assert_eq!(res.source, "focused");
        }

        // 3. Explicit foreign window_id not present on the isolated output fails with NotFound
        //    naming both the window ID and the session output, without calling AT-SPI2.
        let foreign_err = read_text_with(
            &refs,
            Some(&out_b),
            None,
            Some(999),
            ReadTextMode::Value,
            true,
            || unreachable!(),
            |_, _, _| unreachable!(),
            || Ok(vec![worker_b_win.clone()]),
            || unreachable!(),
            |_, _, _, _| unreachable!("foreign window_id must fail before AT-SPI2 read"),
        )
        .unwrap_err();
        assert_eq!(foreign_err.code, ErrorCode::NotFound);
        assert!(foreign_err.message.contains("w999"));
        assert!(foreign_err.message.contains("AD-worker-b"));
        assert!(foreign_err.next.as_deref().is_some_and(|n| !n.is_empty()));

        // 4. Explicit owned window_id on the isolated output forwards Some(&win).
        let owned_res = read_text_with(
            &refs,
            Some(&out_b),
            None,
            Some(202),
            ReadTextMode::Selection,
            false,
            || unreachable!(),
            |_, _, _| unreachable!(),
            || Ok(vec![worker_b_win]),
            || unreachable!(),
            |win, got_mode, redact, source| {
                assert_eq!(win.map(|w| w.id), Some(202));
                assert_eq!(got_mode, ReadTextMode::Selection);
                assert!(!redact);
                assert_eq!(source, "w202");
                Ok(ReadTextResult {
                    text: "owned selection".into(),
                    source: source.into(),
                })
            },
        )
        .unwrap();
        assert_eq!(owned_res.text, "owned selection");
        assert_eq!(owned_res.source, "w202");

        // 5. Clipboard and explicit ref_id paths stay unchanged inside an isolated output.
        let clip = read_text_with(
            &refs,
            Some(&out_b),
            None,
            None,
            ReadTextMode::Clipboard,
            true,
            || Ok("isolated clip".into()),
            |_, _, _| unreachable!(),
            || unreachable!(),
            || unreachable!(),
            |_, _, _, _| unreachable!(),
        )
        .unwrap();
        assert_eq!(clip.text, "isolated clip");
        assert_eq!(clip.source, "clipboard");

        let ref_res = read_text_with(
            &refs,
            Some(&out_b),
            Some("@e1"),
            None,
            ReadTextMode::Value,
            true,
            || unreachable!(),
            atspi::read_atspi_text,
            || unreachable!(),
            || unreachable!(),
            |_, _, _, _| unreachable!(),
        )
        .unwrap();
        assert_eq!(ref_res.text, "<redacted>");
        assert_eq!(ref_res.source, "atspi:redacted");
    }

    #[test]
    fn unscoped_hyprland_paths_consult_hypr_outputs_registry_and_preserve_scoped_sessions() {
        let mut backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-0".into(),
            xwayland_display: Some(":0".into()),
        });
        backend.hypr_outputs = hyprland::HyprlandOutputRegistry::with_remover(Arc::new(|_| Ok(())));
        backend.hypr_outputs.register("AD-a1b2c3d4");

        let mons = hyprland::parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "eDP-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "focused": false,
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
                "focused": true,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" }
              }
            ]"#,
        )
        .unwrap();
        let clients = hyprland::parse_clients_json(
            r#"[
              {
                "address": "0x11110001",
                "mapped": true,
                "hidden": false,
                "at": [10, 20],
                "size": [800, 600],
                "workspace": { "id": 1, "name": "1" },
                "monitor": 0,
                "class": "foot",
                "initialClass": "foot",
                "title": "Physical Term",
                "pid": 0,
                "focusHistoryID": 1
              },
              {
                "address": "0x22220002",
                "mapped": true,
                "hidden": false,
                "at": [1950, 20],
                "size": [800, 600],
                "workspace": { "id": 2, "name": "2" },
                "monitor": 1,
                "class": "firefox",
                "initialClass": "firefox",
                "title": "User Headless Browser",
                "pid": 0,
                "focusHistoryID": 2
              },
              {
                "address": "0x33330003",
                "mapped": true,
                "hidden": false,
                "at": [3860, 20],
                "size": [800, 600],
                "workspace": { "id": 3, "name": "3" },
                "monitor": 2,
                "class": "isolated-app",
                "initialClass": "isolated-app",
                "title": "Isolated Worker App",
                "pid": 0,
                "focusHistoryID": 0
              }
            ]"#,
        )
        .unwrap();
        let iso_wid = hyprland::window_id_from_address("0x33330003");
        let headless_wid = hyprland::window_id_from_address("0x22220002");

        // 1. displays_with: unscoped excludes AD-a1b2c3d4 and preserves eDP-1 + HEADLESS-1.
        let displays = backend
            .displays_with(
                true,
                |_| panic!("unscoped displays must not use displays_for_output"),
                |excluded| {
                    assert!(excluded.contains("AD-a1b2c3d4"));
                    Ok(hyprland::displays_from_monitors_excluding(&mons, excluded))
                },
                || panic!("must not fall back to X11 when Hyprland succeeds"),
            )
            .unwrap();
        assert_eq!(displays.len(), 2);
        assert_eq!(displays[0].id, 0);
        assert_eq!(displays[1].id, 1);

        // When all Hyprland monitors are excluded, displays_with propagates the error rather
        // than leaking an XWayland display or synthetic fallback.
        let disp_err = backend
            .displays_with(
                true,
                |_| unreachable!(),
                |excluded| {
                    assert!(excluded.contains("AD-a1b2c3d4"));
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        "Hyprland reported no enabled non-isolated monitors",
                    ))
                },
                || panic!("must not fall back to X11 when active isolated outputs exist"),
            )
            .unwrap_err();
        assert_eq!(disp_err.code, ErrorCode::BackendError);

        // 2. screen_state_with: unscoped evaluates DPMS excluding AD-a1b2c3d4, keeps lock global.
        let asleep_mons = hyprland::parse_monitors_json(
            r#"[
              { "id": 0, "name": "eDP-1", "dpmsStatus": false, "solitaryBlockedBy": [] },
              { "id": 1, "name": "AD-a1b2c3d4", "dpmsStatus": true, "solitaryBlockedBy": [] }
            ]"#,
        )
        .unwrap();
        assert_eq!(
            backend.screen_state_with(
                true,
                || panic!("unscoped screen_state must use excluding path"),
                |excluded| {
                    assert!(excluded.contains("AD-a1b2c3d4"));
                    hyprland::screen_state_from_monitors_excluding(&asleep_mons, excluded)
                },
                || panic!("must not query X11"),
            ),
            ScreenState::DisplayAsleep
        );

        let locked_mons = hyprland::parse_monitors_json(
            r#"[
              { "id": 0, "name": "eDP-1", "dpmsStatus": false, "solitaryBlockedBy": [] },
              { "id": 1, "name": "AD-a1b2c3d4", "dpmsStatus": true, "solitaryBlockedBy": ["LOCK"] }
            ]"#,
        )
        .unwrap();
        assert_eq!(
            backend.screen_state_with(
                true,
                || unreachable!(),
                |excluded| hyprland::screen_state_from_monitors_excluding(&locked_mons, excluded),
                || unreachable!(),
            ),
            ScreenState::ScreenLocked
        );

        // 3. windows_with & focused_window_with exclude isolated windows and preserve HEADLESS-1.
        let wins = backend
            .windows_with(
                None,
                true,
                |_, _| panic!("unscoped windows must not use windows_for_output"),
                |filter, excluded| {
                    assert!(excluded.contains("AD-a1b2c3d4"));
                    Ok(hyprland::windows_from_clients_excluding(
                        &clients,
                        &mons,
                        Some("0x33330003"),
                        filter,
                        excluded,
                    )
                    .0)
                },
                |_| unreachable!(),
            )
            .unwrap();
        assert_eq!(wins.len(), 2);
        assert!(!wins.iter().any(|w| w.id == iso_wid));
        assert!(wins.iter().any(|w| w.id == headless_wid));

        let focused = backend
            .focused_window_with(
                true,
                |_| panic!("unscoped focused_window must not use focused_window_for_output"),
                |excluded| {
                    assert!(excluded.contains("AD-a1b2c3d4"));
                    let (w, _) = hyprland::windows_from_clients_excluding(
                        &clients,
                        &mons,
                        Some("0x33330003"),
                        None,
                        excluded,
                    );
                    Ok(w.into_iter().find(|win| win.focused))
                },
                || unreachable!(),
            )
            .unwrap();
        assert!(focused.is_none());

        // 4. resolve_ax_windows_and_displays_with (used by snapshot_inner & find_elements_with).
        let ax_ctx = backend
            .resolve_ax_windows_and_displays_with(
                true,
                |_| panic!("unscoped AX query must not use for_output"),
                |excluded| {
                    assert!(excluded.contains("AD-a1b2c3d4"));
                    let (w, _) = hyprland::windows_from_clients_excluding(
                        &clients,
                        &mons,
                        Some("0x33330003"),
                        None,
                        excluded,
                    );
                    let d = hyprland::displays_from_monitors_excluding(&mons, excluded);
                    Ok((w, d))
                },
                || unreachable!(),
            )
            .unwrap();
        assert!(ax_ctx.active_output.is_none());
        assert!(ax_ctx.has_excluded_outputs);
        assert_eq!(ax_ctx.windows.len(), 2);
        assert!(!ax_ctx.windows.iter().any(|w| w.id == iso_wid));
        assert_eq!(ax_ctx.displays.len(), 2);

        // 5. resolve_wayland_capture_plan_with (used by capture & capture_raw_linux_frame).
        let plan = backend
            .resolve_wayland_capture_plan_with(
                &ScreenshotTarget::Display { index: None },
                FocusMode::Auto,
                true,
                |_, _, _| panic!("unscoped capture must not use plan_for_output"),
                |target, _fm, excluded| {
                    assert!(excluded.contains("AD-a1b2c3d4"));
                    let (w, _) = hyprland::windows_from_clients_excluding(
                        &clients,
                        &mons,
                        Some("0x33330003"),
                        None,
                        excluded,
                    );
                    hyprland::plan_grim_capture_excluding(target, &mons, &w, excluded)
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(plan.output.as_deref(), Some("eDP-1"));

        let iso_shot_err = backend
            .resolve_wayland_capture_plan_with(
                &ScreenshotTarget::Window { window_id: iso_wid },
                FocusMode::Auto,
                true,
                |_, _, _| unreachable!(),
                |target, _fm, excluded| {
                    let (w, _) = hyprland::windows_from_clients_excluding(
                        &clients,
                        &mons,
                        Some("0x33330003"),
                        None,
                        excluded,
                    );
                    hyprland::plan_grim_capture_excluding(target, &mons, &w, excluded)
                },
            )
            .unwrap_err();
        assert_eq!(iso_shot_err.code, ErrorCode::NotFound);

        // 6. focus_window_unlocked_with & move_window_with pass excluded set from hypr_outputs.
        let focus_err = backend
            .focus_window_unlocked_with(
                iso_wid,
                true,
                |_, _| unreachable!(),
                |wid, excluded| {
                    assert_eq!(wid, iso_wid);
                    assert!(excluded.contains("AD-a1b2c3d4"));
                    Err(RpcError::with_next(
                        ErrorCode::NotFound,
                        format!("window w{wid} not found"),
                        "Call list_windows.",
                    ))
                },
                |_| unreachable!(),
            )
            .unwrap_err();
        assert_eq!(focus_err.code, ErrorCode::NotFound);

        let move_err = backend
            .move_window_with(
                iso_wid,
                Some(Point { x: 100.0, y: 100.0 }),
                None,
                FocusMode::Auto,
                true,
                MoveWindowHooks {
                    move_on_output: |_, _: &SessionOutput, _, _, _| unreachable!(),
                    move_excluding: |wid, _, _, _, excluded: &HashSet<String>| {
                        assert_eq!(wid, iso_wid);
                        assert!(excluded.contains("AD-a1b2c3d4"));
                        Err(RpcError::with_next(
                            ErrorCode::NotFound,
                            format!("window w{wid} not found"),
                            "Call list_windows.",
                        ))
                    },
                    x11_move: |_, _, _, _| unreachable!(),
                },
            )
            .unwrap_err();
        assert_eq!(move_err.code, ErrorCode::NotFound);

        // 7. menu_with & read_text_with_excluded block AT-SPI fallback when isolated outputs exist.
        let menu_err = backend
            .menu_with(
                "isolated-app",
                &["File".into()],
                true,
                || Ok(wins.clone()),
                |_, _, _| panic!("menu must not invoke AT-SPI for excluded isolated app"),
            )
            .unwrap_err();
        assert_eq!(menu_err.code, ErrorCode::NotFound);

        let read_err = read_text_with_excluded(
            &backend.refs,
            None,
            backend.has_excluded_hyprland_outputs(true),
            ReadTextRequest {
                ref_id: None,
                window_id: None,
                mode: ReadTextMode::Value,
                redact_passwords: true,
            },
            ReadTextHooks {
                read_clipboard: || unreachable!(),
                read_ref_text: |_: &atspi::AtSpiRefEntry, _, _| unreachable!(),
                list_windows: || unreachable!(),
                focused_window: || Ok(None),
                read_window_text: |_: Option<&WindowInfo>, _, _, _: &str| {
                    panic!("read_text must not fall back to shared AT-SPI focused window")
                },
            },
        )
        .unwrap_err();
        assert_eq!(read_err.code, ErrorCode::NotFound);

        // 8. Scoped isolated sessions (current_session_output().is_some()) stay completely intact.
        let scoped_out = SessionOutput {
            name: "AD-a1b2c3d4".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(3),
            workspace_name: Some("3".into()),
            bounds: Some(Rect {
                x: 3840.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
        };
        let _scope = desktop_core::enter_session_output_scope(Some(scoped_out));
        assert!(!backend.has_excluded_hyprland_outputs(true));
        assert_eq!(
            backend.screen_state_with(
                true,
                || hyprland::screen_state_from_monitors(&asleep_mons),
                |_| panic!("scoped session must not use excluding screen_state"),
                || unreachable!(),
            ),
            ScreenState::Unlocked
        );
        let scoped_displays = backend
            .displays_with(
                true,
                |out| hyprland::displays_from_monitors_for_output(&mons, out),
                |_| panic!("scoped session must not use displays_excluding"),
                || unreachable!(),
            )
            .unwrap();
        assert_eq!(scoped_displays.len(), 1);
        assert_eq!(scoped_displays[0].id, 2);

        let scoped_wins = backend
            .windows_with(
                None,
                true,
                |out, filter| {
                    Ok(hyprland::windows_from_clients_for_output(
                        &clients,
                        &mons,
                        out,
                        Some("0x33330003"),
                        filter,
                    )?
                    .0)
                },
                |_, _| panic!("scoped session must not use windows_excluding"),
                |_| unreachable!(),
            )
            .unwrap();
        assert_eq!(scoped_wins.len(), 1);
        assert_eq!(scoped_wins[0].id, iso_wid);

        let scoped_focused = backend
            .focused_window_with(
                true,
                |out| {
                    let (w, _) = hyprland::windows_from_clients_for_output(
                        &clients,
                        &mons,
                        out,
                        Some("0x33330003"),
                        None,
                    )?;
                    Ok(hyprland::select_focused_window_on_output(&w))
                },
                |_| panic!("scoped session must not use focused_window_excluding"),
                || unreachable!(),
            )
            .unwrap();
        assert_eq!(scoped_focused.map(|w| w.id), Some(iso_wid));

        let scoped_ax = backend
            .resolve_ax_windows_and_displays_with(
                true,
                |out| {
                    let (w, _) = hyprland::windows_from_clients_for_output(
                        &clients,
                        &mons,
                        out,
                        Some("0x33330003"),
                        None,
                    )?;
                    let d = hyprland::displays_from_monitors_for_output(&mons, out)?;
                    Ok((w, d))
                },
                |_| panic!("scoped session must not use excluding AX query"),
                || unreachable!(),
            )
            .unwrap();
        assert_eq!(
            scoped_ax.active_output.map(|o| o.name),
            Some("AD-a1b2c3d4".into())
        );
        assert!(!scoped_ax.has_excluded_outputs);
        assert_eq!(scoped_ax.windows.len(), 1);
        assert_eq!(scoped_ax.displays.len(), 1);

        let scoped_plan = backend
            .resolve_wayland_capture_plan_with(
                &ScreenshotTarget::Display { index: None },
                FocusMode::Auto,
                true,
                |target, _fm, out| {
                    let mon = hyprland::resolve_session_monitor(&mons, out)?.clone();
                    hyprland::plan_grim_capture(target, &[mon], &[])
                },
                |_, _, _| panic!("scoped session must not use excluding capture plan"),
            )
            .unwrap()
            .unwrap();
        assert_eq!(scoped_plan.output.as_deref(), Some("AD-a1b2c3d4"));
    }

    #[test]
    fn unscoped_hyprland_pointer_and_keyboard_guards_reject_isolated_outputs_and_preserve_scoped() {
        use crate::batch_focus::SavedFocusWindow;
        use crate::batch_focus::tests::{FakeBatchFocusOps, FakeEvent};
        use desktop_core::{SessionOutput, enter_session_output_scope};

        let mons = hyprland::parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "eDP-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "scale": 1.0,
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
                "scale": 1.0,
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
                "scale": 1.0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" }
              }
            ]"#,
        )
        .unwrap();
        let clients = hyprland::parse_clients_json(
            r#"[
              {
                "address": "0x11110001",
                "mapped": true,
                "hidden": false,
                "at": [100, 100],
                "size": [800, 600],
                "workspace": { "id": 1, "name": "1" },
                "monitor": 0,
                "class": "foot",
                "initialClass": "foot",
                "title": "Physical Window",
                "pid": 0,
                "focusHistoryID": 2
              },
              {
                "address": "0x22220002",
                "mapped": true,
                "hidden": false,
                "at": [2000, 100],
                "size": [800, 600],
                "workspace": { "id": 2, "name": "2" },
                "monitor": 1,
                "class": "firefox",
                "initialClass": "firefox",
                "title": "User Headless Window",
                "pid": 0,
                "focusHistoryID": 1
              },
              {
                "address": "0x33330003",
                "mapped": true,
                "hidden": false,
                "at": [3900, 100],
                "size": [800, 600],
                "workspace": { "id": 3, "name": "3" },
                "monitor": 2,
                "class": "secret",
                "initialClass": "secret",
                "title": "Isolated Window",
                "pid": 0,
                "focusHistoryID": 0
              }
            ]"#,
        )
        .unwrap();

        let backend = backend_with_session(SessionKind::Wayland {
            wayland_display: "wayland-test-0".into(),
            xwayland_display: None,
        });

        let physical_pt = Point { x: 400.0, y: 300.0 };
        let headless_pt = Point {
            x: 2400.0,
            y: 300.0,
        };
        let isolated_pt = Point {
            x: 4200.0,
            y: 300.0,
        };
        let rounded_edge_pt = Point {
            x: 3839.5,
            y: 300.0,
        };
        let isolated_bounds = Rect {
            x: 4100.0,
            y: 250.0,
            width: 200.0,
            height: 100.0,
        };
        let rounded_edge_bounds = Rect {
            x: 3839.0,
            y: 250.0,
            width: 1.0,
            height: 100.0,
        };
        let headless_bounds = Rect {
            x: 2300.0,
            y: 250.0,
            width: 200.0,
            height: 100.0,
        };

        // 1. Zero-overhead fast path when hypr_outputs is empty: neither monitors nor
        //    active_window_excluded_output hooks are invoked.
        let mut dispatched_empty = 0usize;
        backend
            .click_point_with(
                isolated_pt,
                FocusMode::Auto,
                true,
                PointerGuardHooks {
                    output_bounds: |_: &SessionOutput| unreachable!(),
                    monitors: || panic!("empty hypr_outputs must not query monitors"),
                },
                |pt| {
                    assert_eq!(pt, isolated_pt);
                    dispatched_empty += 1;
                    Ok(StepExecInfo {
                        detail: "ok".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        backend
            .key_with_isolated_focus(
                FocusMode::Auto,
                true,
                IsolatedKeyboardFocusHooks {
                    list_output_windows: |_: &SessionOutput| unreachable!(),
                    global_focused_window_id: || unreachable!(),
                    focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                    settle: |_| unreachable!(),
                    active_window_excluded_output: |_: &HashSet<String>| {
                        panic!("empty hypr_outputs must not query active window")
                    },
                },
                || {
                    dispatched_empty += 1;
                    Ok(StepExecInfo {
                        detail: "key".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        backend
            .run_set_text_hid_with(
                None,
                FocusMode::Auto,
                true,
                IsolatedKeyboardFocusHooks {
                    list_output_windows: |_: &SessionOutput| unreachable!(),
                    global_focused_window_id: || unreachable!(),
                    focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                    settle: |_| unreachable!(),
                    active_window_excluded_output: |_: &HashSet<String>| {
                        panic!("empty hypr_outputs must not query active window")
                    },
                },
                PointerGuardHooks {
                    output_bounds: |_: &SessionOutput| unreachable!(),
                    monitors: || panic!("empty hypr_outputs must not query monitors"),
                },
                |pt| {
                    assert!(pt.is_none());
                    dispatched_empty += 1;
                    Ok(StepExecInfo {
                        detail: "text".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        assert_eq!(dispatched_empty, 3);

        // Register an active daemon-owned isolated output.
        let mut backend = backend;
        backend.hypr_outputs = hyprland::HyprlandOutputRegistry::with_remover(Arc::new(|_| Ok(())));
        backend.hypr_outputs.register("AD-a1b2c3d4");

        let prev = SavedFocusWindow::Hyprland("0x11110001".into());
        let iso_addr = SavedFocusWindow::Hyprland("0x33330003".into());
        let ops_reject = FakeBatchFocusOps::new(
            Some(physical_pt),
            Some(prev.clone()),
            Some(iso_addr.clone()),
            vec![prev.clone()],
        );

        // 2. Unscoped pointer actions reject raw & rounded-edge coordinates inside AD-a1b2c3d4
        //    with InvalidInput + actionable next hint, WITHOUT capturing batch focus or dispatching.
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops_reject) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();

            let assert_pointer_rejected = |label: &str, err: RpcError| {
                assert_eq!(err.code, ErrorCode::InvalidInput, "{label}: {err}");
                assert!(
                    err.message.contains("AD-a1b2c3d4"),
                    "{label}: missing output name in {}",
                    err.message
                );
                assert!(
                    err.next
                        .as_deref()
                        .is_some_and(|n| n.contains("list_windows(include_displays=true)")),
                    "{label}: missing actionable next hint: {:?}",
                    err.next
                );
            };

            for pt in [isolated_pt, rounded_edge_pt] {
                assert_pointer_rejected(
                    "click",
                    backend
                        .click_point_with(
                            pt,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| unreachable!(),
                                monitors: || Ok(mons.clone()),
                            },
                            |_| panic!("rejected unscoped click must not dispatch"),
                        )
                        .unwrap_err(),
                );
                assert_pointer_rejected(
                    "hover",
                    backend
                        .hover_point_with(
                            pt,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| unreachable!(),
                                monitors: || Ok(mons.clone()),
                            },
                            |_| panic!("rejected unscoped hover must not dispatch"),
                        )
                        .unwrap_err(),
                );
                assert_pointer_rejected(
                    "scroll",
                    backend
                        .scroll_with(
                            pt,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| unreachable!(),
                                monitors: || Ok(mons.clone()),
                            },
                            |_| panic!("rejected unscoped scroll must not dispatch"),
                        )
                        .unwrap_err(),
                );
                assert_pointer_rejected(
                    "drag(from)",
                    backend
                        .drag_with(
                            pt,
                            physical_pt,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| unreachable!(),
                                monitors: || Ok(mons.clone()),
                            },
                            |_, _| panic!("rejected unscoped drag(from) must not dispatch"),
                        )
                        .unwrap_err(),
                );
                assert_pointer_rejected(
                    "drag(to)",
                    backend
                        .drag_with(
                            physical_pt,
                            pt,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| unreachable!(),
                                monitors: || Ok(mons.clone()),
                            },
                            |_, _| panic!("rejected unscoped drag(to) must not dispatch"),
                        )
                        .unwrap_err(),
                );
            }

            // set_text focus-click (both HID text fallback and AT-SPI submit-only) rejects
            // bounds whose center (raw or rounded integer) lands inside AD-a1b2c3d4.
            for bad_bounds in [isolated_bounds, rounded_edge_bounds] {
                assert_pointer_rejected(
                    "set_text(hid focus-click)",
                    backend
                        .run_set_text_hid_with(
                            Some(bad_bounds),
                            FocusMode::Auto,
                            true,
                            IsolatedKeyboardFocusHooks {
                                list_output_windows: |_: &SessionOutput| unreachable!(),
                                global_focused_window_id: || unreachable!(),
                                focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                                settle: |_| unreachable!(),
                                active_window_excluded_output: |_: &HashSet<String>| unreachable!(),
                            },
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| unreachable!(),
                                monitors: || Ok(mons.clone()),
                            },
                            |_| panic!("rejected set_text focus-click must not dispatch"),
                        )
                        .unwrap_err(),
                );
                assert_pointer_rejected(
                    "set_text(submit focus-click)",
                    backend
                        .run_set_text_submit_with(
                            bad_bounds,
                            FocusMode::Auto,
                            true,
                            PointerGuardHooks {
                                output_bounds: |_: &SessionOutput| unreachable!(),
                                monitors: || Ok(mons.clone()),
                            },
                            |_| panic!("rejected set_text submit focus-click must not dispatch"),
                        )
                        .unwrap_err(),
                );
            }

            // 3. Unscoped key and ref-less set_text reject with RequiresFocus + actionable next
            //    hint when Hyprland's globally active window resides on AD-a1b2c3d4.
            let key_err = backend
                .key_with_isolated_focus(
                    FocusMode::Auto,
                    true,
                    IsolatedKeyboardFocusHooks {
                        list_output_windows: |_: &SessionOutput| unreachable!(),
                        global_focused_window_id: || unreachable!(),
                        focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                        settle: |_| unreachable!(),
                        active_window_excluded_output: |excluded: &HashSet<String>| {
                            assert!(excluded.contains("AD-a1b2c3d4"));
                            assert!(
                                backend.seat_lock.try_lock().is_err(),
                                "seat_lock must be held during unscoped key check"
                            );
                            Ok(hyprland::active_window_excluded_output_from_clients(
                                &clients,
                                &mons,
                                Some("0x33330003"),
                                excluded,
                            ))
                        },
                    },
                    || panic!("rejected unscoped key must not dispatch"),
                )
                .unwrap_err();
            assert_eq!(key_err.code, ErrorCode::RequiresFocus);
            assert!(key_err.message.contains("AD-a1b2c3d4"));
            assert!(
                key_err
                    .next
                    .as_deref()
                    .is_some_and(|n| n.contains("focus_window"))
            );

            let text_err = backend
                .run_set_text_hid_with(
                    None,
                    FocusMode::Auto,
                    true,
                    IsolatedKeyboardFocusHooks {
                        list_output_windows: |_: &SessionOutput| unreachable!(),
                        global_focused_window_id: || unreachable!(),
                        focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                        settle: |_| unreachable!(),
                        active_window_excluded_output: |excluded: &HashSet<String>| {
                            assert!(excluded.contains("AD-a1b2c3d4"));
                            Ok(hyprland::active_window_excluded_output_from_clients(
                                &clients,
                                &mons,
                                Some("0x33330003"),
                                excluded,
                            ))
                        },
                    },
                    PointerGuardHooks {
                        output_bounds: |_: &SessionOutput| unreachable!(),
                        monitors: || unreachable!(),
                    },
                    |_| panic!("rejected ref-less set_text must not dispatch"),
                )
                .unwrap_err();
            assert_eq!(text_err.code, ErrorCode::RequiresFocus);
            assert!(text_err.message.contains("AD-a1b2c3d4"));
            assert!(
                text_err
                    .next
                    .as_deref()
                    .is_some_and(|n| n.contains("focus_window"))
            );

            assert!(
                ops_reject.events().is_empty(),
                "rejected unscoped pointer/keyboard actions must not capture batch focus"
            );
        }
        assert!(ops_reject.events().is_empty());

        // 4. Physical eDP-1 and user-managed HEADLESS-1 remain fully usable for unscoped
        //    pointer, set_text focus-click, key, and ref-less set_text actions.
        let mut ok_events = Vec::new();
        backend
            .click_point_with(
                headless_pt,
                FocusMode::Auto,
                true,
                PointerGuardHooks {
                    output_bounds: |_: &SessionOutput| unreachable!(),
                    monitors: || Ok(mons.clone()),
                },
                |pt| {
                    assert_eq!(pt, headless_pt);
                    ok_events.push("click_headless");
                    Ok(StepExecInfo {
                        detail: "ok".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        backend
            .drag_with(
                physical_pt,
                headless_pt,
                FocusMode::Auto,
                true,
                PointerGuardHooks {
                    output_bounds: |_: &SessionOutput| unreachable!(),
                    monitors: || Ok(mons.clone()),
                },
                |from, to| {
                    assert_eq!((from, to), (physical_pt, headless_pt));
                    ok_events.push("drag_phys_to_headless");
                    Ok(StepExecInfo {
                        detail: "ok".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        backend
            .run_set_text_submit_with(
                headless_bounds,
                FocusMode::Auto,
                true,
                PointerGuardHooks {
                    output_bounds: |_: &SessionOutput| unreachable!(),
                    monitors: || Ok(mons.clone()),
                },
                |pt| {
                    assert_eq!(pt, headless_bounds.center());
                    ok_events.push("submit_headless");
                    Ok(())
                },
            )
            .unwrap();
        backend
            .key_with_isolated_focus(
                FocusMode::Auto,
                true,
                IsolatedKeyboardFocusHooks {
                    list_output_windows: |_: &SessionOutput| unreachable!(),
                    global_focused_window_id: || unreachable!(),
                    focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                    settle: |_| unreachable!(),
                    active_window_excluded_output: |excluded: &HashSet<String>| {
                        Ok(hyprland::active_window_excluded_output_from_clients(
                            &clients,
                            &mons,
                            Some("0x22220002"),
                            excluded,
                        ))
                    },
                },
                || {
                    ok_events.push("key_headless");
                    Ok(StepExecInfo {
                        detail: "key".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        backend
            .run_set_text_hid_with(
                None,
                FocusMode::Auto,
                true,
                IsolatedKeyboardFocusHooks {
                    list_output_windows: |_: &SessionOutput| unreachable!(),
                    global_focused_window_id: || unreachable!(),
                    focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                    settle: |_| unreachable!(),
                    active_window_excluded_output: |excluded: &HashSet<String>| {
                        Ok(hyprland::active_window_excluded_output_from_clients(
                            &clients,
                            &mons,
                            Some("0x11110001"),
                            excluded,
                        ))
                    },
                },
                PointerGuardHooks {
                    output_bounds: |_: &SessionOutput| unreachable!(),
                    monitors: || unreachable!(),
                },
                |pt| {
                    assert!(pt.is_none());
                    ok_events.push("text_physical");
                    Ok(StepExecInfo {
                        detail: "text".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        assert_eq!(
            ok_events,
            vec![
                "click_headless",
                "drag_phys_to_headless",
                "submit_headless",
                "key_headless",
                "text_physical",
            ]
        );

        // 5. Scoped isolated session targeting AD-a1b2c3d4 remains unchanged even while
        //    AD-a1b2c3d4 is registered in backend.hypr_outputs.
        let scoped_bounds = Rect {
            x: 3840.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let scoped_out = SessionOutput {
            name: "AD-a1b2c3d4".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(3),
            workspace_name: Some("3".into()),
            bounds: Some(scoped_bounds),
        };
        let _scope = enter_session_output_scope(Some(scoped_out));
        let iso_wid = hyprland::window_id_from_address("0x33330003");
        let (iso_wins, _) = hyprland::windows_from_clients_for_output(
            &clients,
            &mons,
            &current_session_output().unwrap(),
            Some("0x33330003"),
            None,
        )
        .unwrap();

        let mut scoped_events = Vec::new();
        backend
            .click_point_with(
                isolated_pt,
                FocusMode::Auto,
                true,
                PointerGuardHooks {
                    output_bounds: |_: &SessionOutput| Ok(scoped_bounds),
                    monitors: || panic!("scoped click must not query unscoped monitors"),
                },
                |pt| {
                    assert_eq!(pt, isolated_pt);
                    scoped_events.push("scoped_click");
                    Ok(StepExecInfo {
                        detail: "ok".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        backend
            .key_with_isolated_focus(
                FocusMode::Auto,
                true,
                IsolatedKeyboardFocusHooks {
                    list_output_windows: |_: &SessionOutput| Ok(iso_wins.clone()),
                    global_focused_window_id: || Some(iso_wid),
                    focus_window_on_output: |_: u32, _: &SessionOutput| unreachable!(),
                    settle: |_| unreachable!(),
                    active_window_excluded_output: |_: &HashSet<String>| {
                        panic!("scoped key must not invoke unscoped excluded active check")
                    },
                },
                || {
                    scoped_events.push("scoped_key");
                    Ok(StepExecInfo {
                        detail: "ok".into(),
                        used_background: false,
                    })
                },
            )
            .unwrap();
        assert_eq!(scoped_events, vec!["scoped_click", "scoped_key"]);

        let ops_ok = FakeBatchFocusOps::new(
            Some(physical_pt),
            Some(prev.clone()),
            Some(iso_addr),
            vec![prev.clone()],
        );
        {
            let _guard = begin_action_batch_with_ops(
                &backend.batch_focus,
                FocusMode::Auto,
                Arc::clone(&backend.stop_flag),
                Arc::clone(&ops_ok) as Arc<dyn BatchFocusOps>,
            )
            .unwrap();
            backend
                .run_set_text_submit_with(
                    isolated_bounds,
                    FocusMode::Auto,
                    true,
                    PointerGuardHooks {
                        output_bounds: |_: &SessionOutput| Ok(scoped_bounds),
                        monitors: || panic!("scoped submit must not query unscoped monitors"),
                    },
                    |pt| {
                        assert_eq!(pt, isolated_bounds.center());
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(ops_ok.events()[0], FakeEvent::Capture);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod linux_live_tests {
    use std::sync::{Arc, Mutex};

    use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock};
    use desktop_proto::{
        ActParams, ActionStep, FocusMode, ImageFormat, PostAction, RpcMethod, RpcResult,
        ScreenshotParams, ScreenshotTarget, SnapshotParams, Target,
    };

    use super::*;

    /// Serialize live X11/Xvfb tests so concurrent runs never contend for host X11/Xvfb resources.
    static LIVE_X11_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Runs live against `$DISPLAY` (e.g. under `xvfb-run` in CI) and also tests managed `-auth` Xvfb!
    #[test]
    fn live_x11_capture_input_and_engine_roundtrip() {
        let _guard = LIVE_X11_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = if std::env::var("DISPLAY")
            .ok()
            .filter(|s| !s.is_empty())
            .is_some()
        {
            LinuxConfig::default()
        } else if session::command_exists("Xvfb") {
            LinuxConfig {
                xvfb: true,
                xvfb_config: XvfbConfig {
                    width: 1024,
                    height: 768,
                    depth: 24,
                    start_wm: false,
                    display_hint: None,
                },
                ..LinuxConfig::default()
            }
        } else {
            return;
        };

        let backend = Arc::new(LinuxBackend::connect(cfg).expect("connect LinuxBackend"));
        assert_eq!(backend.os_name(), "linux");
        assert!(!backend.is_macos());
        assert!(!backend.host_name().is_empty());

        let perms = backend.permissions();
        assert!(perms.screen_recording, "X11 capture should be ready");

        let displays = backend.displays().expect("query displays");
        assert!(!displays.is_empty());
        assert!(displays[0].pixel_width >= 320);

        let jpeg = backend
            .capture(
                &ScreenshotTarget::Display { index: Some(0) },
                ImageFormat::Jpeg,
                &[],
                FocusMode::Auto,
                None,
            )
            .expect("capture JPEG");
        assert_eq!(&jpeg.bytes[..3], &[0xFF, 0xD8, 0xFF]);

        let ann_png = backend
            .capture(
                &ScreenshotTarget::Display { index: Some(0) },
                ImageFormat::Png,
                &[AnnotateBox {
                    ref_id: "@e1".into(),
                    bounds: Rect {
                        x: 20.0,
                        y: 20.0,
                        width: 120.0,
                        height: 60.0,
                    },
                }],
                FocusMode::Auto,
                None,
            )
            .expect("capture annotated PNG");
        assert_eq!(
            &ann_png.bytes[..8],
            &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
        );

        let tmp = tempfile::tempdir().unwrap();
        let engine = DesktopEngine::new(
            backend,
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let st = engine
            .handle(Some(1), None, Some("test"), RpcMethod::Status)
            .unwrap();
        assert!(matches!(st, RpcResult::Status(s) if s.os == "linux"));

        let snap = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        assert!(matches!(snap, RpcResult::Snapshot(_)));

        let found = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Find(FindParams {
                    query: "desktop".into(),
                    role: None,
                    app: None,
                    window_id: None,
                    limit: 5,
                }),
            )
            .unwrap();
        assert!(matches!(found, RpcResult::Find { .. }));

        let shot = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    annotate: true,
                    format: ImageFormat::Jpeg,
                    if_changed_since: None,
                    focus_mode: FocusMode::Auto,
                    max_width: None,
                }),
            )
            .unwrap();
        assert!(matches!(shot, RpcResult::Screenshot(s) if s.data_base64.is_some()));

        let act = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Hover {
                            target: Target::Point {
                                x: 100.0,
                                y: 100.0,
                                display: None,
                            },
                            confirm: false,
                        },
                        ActionStep::Key {
                            combo: "Shift+a".into(),
                            repeat: 1,
                            confirm: false,
                        },
                    ],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert!(matches!(act, RpcResult::Act(r) if r.steps.len() == 2));
        engine.on_client_disconnect(1);
    }

    #[test]
    fn live_managed_authenticated_xvfb_boots_and_captures() {
        let _guard = LIVE_X11_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !session::command_exists("Xvfb") {
            return;
        }
        let backend = LinuxBackend::connect(LinuxConfig {
            xvfb: true,
            xvfb_config: XvfbConfig {
                width: 800,
                height: 600,
                depth: 24,
                start_wm: false,
                display_hint: Some(120),
            },
            ..LinuxConfig::default()
        })
        .expect("start authenticated managed Xvfb");

        if let Ok(active) = std::env::var("DISPLAY")
            && let Some(active_num) = xvfb::parse_display_number(&active)
            && let Some(managed_dpy) = backend.session_kind().x11_display()
        {
            assert_ne!(
                xvfb::parse_display_number(managed_dpy),
                Some(active_num),
                "managed Xvfb display {managed_dpy} must not collide with active DISPLAY {active}"
            );
        }

        let displays = backend.displays().unwrap();
        assert_eq!(displays[0].pixel_width, 800);
        assert_eq!(displays[0].pixel_height, 600);

        let shot = backend
            .capture(
                &ScreenshotTarget::Display { index: Some(0) },
                ImageFormat::Png,
                &[],
                FocusMode::Auto,
                None,
            )
            .unwrap();
        assert_eq!(shot.width, 800);
        assert_eq!(shot.height, 600);
    }

    #[test]
    fn display_scale_for_window_resolves_by_index_center_and_main_fallback() {
        let displays = vec![
            DisplayInfo {
                index: 0,
                id: 0,
                bounds: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1440.0,
                    height: 900.0,
                },
                pixel_width: 2880,
                pixel_height: 1800,
                scale: 2.0,
                main: true,
            },
            DisplayInfo {
                index: 1,
                id: 1,
                bounds: Rect {
                    x: 1440.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
                pixel_width: 1920,
                pixel_height: 1080,
                scale: 1.0,
                main: false,
            },
        ];

        let mk_win = |display_index, x, y| WindowInfo {
            id: 1,
            title: "Chrome".into(),
            app: AppInfo {
                name: "google-chrome".into(),
                bundle_id: Some("google-chrome".into()),
                pid: Some(42),
                path: None,
                running: true,
            },
            bounds: Rect {
                x,
                y,
                width: 800.0,
                height: 600.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: true,
            minimized: false,
            on_screen: true,
            display_index,
        };

        assert_eq!(
            display_scale_for_window(&displays, Some(&mk_win(Some(0), 12.0, 38.0))),
            Some(2.0)
        );
        assert_eq!(
            display_scale_for_window(&displays, Some(&mk_win(Some(1), 1500.0, 40.0))),
            Some(1.0)
        );
        // Falls back to display containing window center when display_index is absent.
        assert_eq!(
            display_scale_for_window(&displays, Some(&mk_win(None, 1500.0, 40.0))),
            Some(1.0)
        );
        assert_eq!(
            display_scale_for_window(&displays, Some(&mk_win(None, 100.0, 50.0))),
            Some(2.0)
        );
        // Falls back to main display when window center lies outside known display rects.
        assert_eq!(
            display_scale_for_window(&displays, Some(&mk_win(None, -5000.0, -5000.0))),
            Some(2.0)
        );
        assert_eq!(display_scale_for_window(&displays, None), None);
        assert_eq!(
            display_scale_for_window(&[], Some(&mk_win(Some(0), 0.0, 0.0))),
            None
        );
    }
}
