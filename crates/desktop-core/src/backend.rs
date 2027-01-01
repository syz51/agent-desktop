use std::cell::RefCell;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};

/// UTC timestamp type used by `PlatformBackend` and `Clock`.
pub type Timestamp = DateTime<Utc>;

use desktop_proto::{
    AppInfo, ClickMode, DisplayInfo, ElementAction, ErrorCode, FindMatch, FindParams, FocusMode,
    ImageFormat, KeyCombo, Modifiers, MouseButton, OverlayColor, OverlayStyle, PermissionsStatus,
    Point, ReadTextMode, ReadTextResult, Rect, RequestSecretPromptParams, RpcError, ScreenState,
    ScreenshotTarget, ScrollDirection, SecretPromptResult, Snapshot, SnapshotParams, TextMethod,
    WindowInfo,
};

use crate::stream_hub::{LiveFrameSink, LiveStreamHandle};

/// Capture engine that produced a [`VisualSample`], kept consistent across a single
/// `wait(visual_change)` call so renderer differences between a live stream and one-shot
/// captures (such as macOS `SCStream` vs `SCScreenshotManager` window titlebars) never trigger
/// false-positive visual diffs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VisualSource {
    #[default]
    OneShot,
    Stream,
}

/// Lightweight visual sample used by `wait(visual_change)` to avoid full JPEG encoding and hashing
/// when a backend can produce an 8x8 luma signature directly from raw pixels or a warm stream.
#[derive(Debug, Clone)]
pub struct VisualSample {
    /// Short SHA-256 hex digest of raw/encoded bytes (used only as fallback when `visual_sig` is absent).
    pub sha: Option<String>,
    /// 8x8 area-averaged luma thumbnail computed directly from screen pixels.
    pub visual_sig: Option<[u8; 64]>,
    /// Capture source used to produce this sample so callers do not compare across engines.
    pub source: VisualSource,
    /// Optional live target geometry (display/window/region bounds) so window moves or resizes
    /// are detected immediately even when a warm stream falls back to one-shot capture.
    pub bounds: Option<Rect>,
}

#[derive(Debug, Clone)]
pub struct AnnotateBox {
    pub ref_id: String,
    pub bounds: Rect,
}

/// Concrete screen-space geometry for a resolved Guide Mode overlay item (global display points).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResolvedOverlayGeometry {
    Rect(Rect),
    Point(Point),
}

impl ResolvedOverlayGeometry {
    #[must_use]
    pub fn anchor_point(&self) -> Point {
        match *self {
            Self::Rect(r) => r.center(),
            Self::Point(p) => p,
        }
    }

    #[must_use]
    pub fn bounds(&self) -> Rect {
        match *self {
            Self::Rect(r) => r,
            Self::Point(p) => Rect {
                x: p.x,
                y: p.y,
                width: 0.0,
                height: 0.0,
            },
        }
    }
}

/// Validated, ref-resolved Guide Mode screen annotation ready for platform rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedOverlayItem {
    pub id: String,
    pub geometry: ResolvedOverlayGeometry,
    pub style: OverlayStyle,
    pub label: Option<String>,
    pub color: OverlayColor,
    /// Remaining lifetime in milliseconds from when this snapshot was dispatched to the backend.
    pub ttl_ms: Option<u64>,
    pub dismissible: bool,
}

#[derive(Debug, Clone)]
pub struct RawScreenshot {
    pub width: u32,
    pub height: u32,
    pub display_bounds: Rect,
    pub mime_type: String,
    pub bytes: Vec<u8>,
    /// Optional 8x8 area-averaged luma thumbnail computed from raw pixels before encoding.
    pub visual_sig: Option<[u8; 64]>,
}

/// Backend-specific captured raw frame awaiting optional Set-of-Marks annotation and image
/// encoding. Returned by [`PlatformBackend::capture_raw_frame`] so [`crate::DesktopEngine`] can
/// overlap raw frame capture concurrently with Accessibility tree snapshots on cold non-foreground
/// annotated screenshots via `std::thread::scope`.
pub trait RawFrame: Send {
    fn finalize(
        self: Box<Self>,
        format: ImageFormat,
        annotate: &[AnnotateBox],
        max_width: Option<u32>,
    ) -> Result<RawScreenshot, RpcError>;
}

#[derive(Debug, Clone)]
pub struct ResolvedRef {
    pub ref_id: String,
    pub app: AppInfo,
    pub window_id: Option<u32>,
    pub bounds: Option<Rect>,
    pub actions: Vec<ElementAction>,
}

/// An on-screen `layer > 0` system or floating overlay window (such as a macOS Notification
/// Center banner or `UserNotificationCenter` alert) that is omitted by single-window captures
/// and can silently intercept physical pointer clicks aimed at windows underneath.
#[derive(Debug, Clone, PartialEq)]
pub struct OccludingOverlay {
    pub app: AppInfo,
    pub layer: i32,
    pub bounds: Rect,
    /// `true` when the OS window server only exposes a full-display container rect (e.g., macOS
    /// `com.apple.notificationcenterui` reporting `[0,0 1920x1080]` while the visible banner
    /// occupies a smaller sub-region such as the top-right corner).
    pub container_bounds: bool,
}

/// RAII guard returned by [`PlatformBackend::begin_action_batch`] to scope `FocusMode::Auto`
/// focus/cursor borrow-and-restore across a multi-step `act` batch.
pub trait ActionBatchGuard: Send {
    /// Immediately perform any pending focus/cursor restore (e.g. before `Wait(FocusedApp)`).
    fn flush_restore(&mut self);
    /// Discard any pending focus/cursor restore without restoring (e.g. when a later step in the
    /// batch explicitly focuses a different window/app via `FocusWindow` or foreground `OpenUrl`).
    fn discard_restore(&mut self);
}

#[derive(Debug, Clone)]
pub struct StepExecInfo {
    pub detail: String,
    pub used_background: bool,
}

/// Result of a backend-accelerated early-exit `find` walk.
#[derive(Debug, Clone)]
pub struct FastFindResult {
    pub snapshot_id: String,
    pub app: AppInfo,
    pub window_id: Option<u32>,
    pub matches: Vec<FindMatch>,
    pub truncated: bool,
    pub total_nodes: usize,
    pub emitted_nodes: usize,
}

/// Cooperative cancellation token shared between [`crate::DesktopEngine`] and
/// [`PlatformBackend::prompt_secret`] so `cancel_secret_prompt`, UDS client disconnect, or
/// daemon shutdown immediately dismisses an open native secret card.
pub struct SecretPromptCancel {
    state: Mutex<SecretPromptCancelState>,
    cv: Condvar,
}

struct SecretPromptCancelState {
    cancelled: bool,
    on_cancel: Option<Box<dyn FnOnce() + Send>>,
}

impl Default for SecretPromptCancel {
    fn default() -> Self {
        Self::new()
    }
}

impl SecretPromptCancel {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(SecretPromptCancelState {
                cancelled: false,
                on_cancel: None,
            }),
            cv: Condvar::new(),
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancelled
    }

    /// Register a one-shot callback invoked when cancellation triggers. If already cancelled,
    /// invokes `callback` immediately on the calling thread.
    pub fn set_on_cancel(&self, callback: impl FnOnce() + Send + 'static) {
        let immediate = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.cancelled {
                Some(callback)
            } else {
                st.on_cancel = Some(Box::new(callback));
                None
            }
        };
        if let Some(cb) = immediate {
            cb();
        }
    }

    /// Trigger cancellation once, wake any waiters, and invoke any registered dismiss callback.
    /// Returns `true` if this call performed the transition to cancelled.
    pub fn cancel(&self) -> bool {
        let (was_active, cb) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.cancelled {
                (false, None)
            } else {
                st.cancelled = true;
                let cb = st.on_cancel.take();
                self.cv.notify_all();
                (true, cb)
            }
        };
        if let Some(cb) = cb {
            cb();
        }
        was_active
    }

    /// Block until cancelled or `timeout` elapses. Returns `true` iff cancelled.
    #[must_use]
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !st.cancelled {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let wait_for = deadline.saturating_duration_since(now);
            st = match self.cv.wait_timeout(st, wait_for) {
                Ok((guard, _)) => guard,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
        true
    }
}

/// Metadata for a dynamically created per-session isolated virtual output
/// (e.g. Linux/Hyprland `hyprctl output create headless <name>`).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionOutput {
    /// Compositor output name (e.g. `"AD-a1b2c3d4"`).
    pub name: String,
    /// Compositor monitor numeric ID (Hyprland `monitor.id`), if available.
    pub monitor_id: Option<i64>,
    /// Session-scoped display index (`Some(0)` within the isolated session).
    pub display_index: Option<u32>,
    /// Initial workspace ID assigned to this output by the compositor, if available.
    pub workspace_id: Option<i64>,
    /// Initial workspace name assigned to this output by the compositor, if available.
    pub workspace_name: Option<String>,
    /// Logical coordinate bounds of this output in global compositor space.
    pub bounds: Option<Rect>,
}

std::thread_local! {
    static CURRENT_SESSION_OUTPUT: RefCell<Option<SessionOutput>> = const { RefCell::new(None) };
}

/// Return the per-session isolated virtual output bound to the current RPC execution thread, if any.
#[must_use]
pub fn current_session_output() -> Option<SessionOutput> {
    CURRENT_SESSION_OUTPUT.with(|cell| cell.borrow().clone())
}

/// RAII guard restoring the previous thread-local [`SessionOutput`] binding on drop.
pub struct SessionOutputScopeGuard {
    prev: Option<SessionOutput>,
}

impl Drop for SessionOutputScopeGuard {
    fn drop(&mut self) {
        CURRENT_SESSION_OUTPUT.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

/// Bind `output` as the active per-session isolated output for the current thread until the
/// returned [`SessionOutputScopeGuard`] is dropped.
#[must_use]
pub fn enter_session_output_scope(output: Option<SessionOutput>) -> SessionOutputScopeGuard {
    let prev = CURRENT_SESSION_OUTPUT.with(|cell| cell.replace(output));
    SessionOutputScopeGuard { prev }
}

/// Platform abstraction implemented by `desktop-macos`, `desktop-linux`, and `MockBackend`.
pub trait PlatformBackend: Send + Sync {
    fn os_name(&self) -> &'static str;
    fn is_macos(&self) -> bool;
    fn host_name(&self) -> String;

    fn permissions(&self) -> PermissionsStatus;
    /// Prompt macOS TCC to register/request Accessibility and Screen Recording for this daemon.
    fn request_permissions(&self) -> PermissionsStatus {
        self.permissions()
    }
    fn screen_state(&self) -> ScreenState;
    /// Wake an unlocked sleeping display. Returns `true` if a wake activity was sent.
    fn wake_display(&self) -> Result<bool, RpcError>;
    /// Hold or release a `PreventUserIdleDisplaySleep` assertion during an active session.
    fn set_display_awake(&self, active: bool);
    /// Release or stop any opportunistic warm capture stream (e.g. macOS `WarmCaptureStream`).
    ///
    /// When `immediate` is `false` (normal client disconnect), backends may keep the warm stream
    /// alive for a short bounded idle grace window so back-to-back captures stay warm without cold
    /// re-initialization. When `immediate` is `true` (explicit `stop`, `session_end`,
    /// `stopped_by_user`, `lease_expired`, or daemon shutdown), backends must abort any idle grace
    /// timer and stop the warm stream immediately.
    fn release_warm_stream(&self, _immediate: bool) {}
    /// Invalidate any backend-side warm capture/window caches after a mutating UI action.
    fn invalidate_caches(&self) {}
    /// Create a dedicated per-session isolated virtual output (e.g. Linux/Hyprland
    /// `hyprctl output create headless <name>`).
    fn create_session_output(
        &self,
        _session_id: &str,
        _requested_name: Option<&str>,
    ) -> Result<SessionOutput, RpcError> {
        Err(RpcError::with_next(
            ErrorCode::BackendError,
            "per-session isolated headless outputs are only supported on Linux Hyprland sessions",
            "Omit isolated_output on macOS/X11/Xvfb, or run desktopd inside Hyprland on Linux.",
        ))
    }
    /// Remove a previously created per-session isolated virtual output (e.g. Linux/Hyprland
    /// `hyprctl output remove <name>`). Implementations should be idempotent when the output is
    /// already gone.
    fn remove_session_output(&self, _output: &SessionOutput) -> Result<(), RpcError> {
        Ok(())
    }

    /// Show, update, or hide the floating status + Stop pill.
    fn set_overlay(&self, text: Option<&str>);
    /// Render live Guide Mode click-through screen annotations (box, circle, arrow, pointer, callout).
    /// Defaults to a no-op so backends without native overlay panels compile cleanly.
    fn set_overlay_annotations(&self, _items: &[ResolvedOverlayItem]) -> Result<(), RpcError> {
        Ok(())
    }
    /// Clear all live Guide Mode click-through screen annotations.
    /// Defaults to a no-op so backends without native overlay panels compile cleanly.
    fn clear_overlay_annotations(&self) -> Result<(), RpcError> {
        Ok(())
    }
    /// Drain overlay IDs dismissed directly by the user (e.g. clicking a callout close button)
    /// so engine state stays synchronized and does not resurrect dismissed items.
    fn take_dismissed_overlay_ids(&self) -> Vec<String> {
        Vec::new()
    }
    /// Update the sorted, deduplicated set of external companion window IDs (e.g. a standalone
    /// `desktop copilot hud` panel) excluded from screen captures and live display streams.
    /// Defaults to a no-op on platforms/backends without external window exclusion.
    fn set_external_excluded_windows(&self, _window_ids: &[u32]) {}
    /// Notify the backend whether an active mutating/control lease is currently held.
    ///
    /// Backends with global physical kill-switches (e.g. macOS double-Esc monitor) must only
    /// arm the kill-switch while `active` is `true`, so normal user Esc presses when idle or
    /// during read-only observation never latch `stop_flag`.
    fn set_control_active(&self, _active: bool) {}
    /// Update human-priority physical yield-pause policy settings (`yield_on_mouse_move` and
    /// `mouse_deadband_px`) on the backend.
    fn configure_yield_pause(&self, _enabled: bool, _deadband_px: f64) {}
    /// Returns `true` when active HID control has yielded to physical mouse/keyboard input.
    fn is_paused(&self) -> bool {
        false
    }
    /// Returns the physical input trigger that paused active control, if currently paused.
    fn pause_reason(&self) -> Option<crate::kill_switch::PauseReason> {
        None
    }
    /// Resume a yield-paused control session without releasing the lease.
    /// Returns `true` if control transitioned from paused back to running.
    fn resume_control(&self) -> bool {
        false
    }
    /// Flip the floating status pill between normal running mode and paused Resume/Stop mode.
    fn set_overlay_paused(&self, _paused: bool) {}
    /// Show a native Allow/Deny confirmation dialog (only used if user opts into Confirm policy).
    fn confirm_dialog(&self, title: &str, message: &str) -> Result<bool, RpcError>;
    /// Request non-blocking user confirmation for a single risky action step without stealing
    /// application focus (macOS floating Allow/Cancel pill; defaults cleanly to `confirm_dialog`
    /// on Linux and other backends).
    ///
    /// Returns `Ok(true)` when allowed, `Ok(false)` when cancelled/denied, or
    /// `Err(RpcError { code: ErrorCode::StoppedByUser, .. })` when aborted via Double-Esc or Stop.
    fn confirm_step_nonblocking(
        &self,
        title: &str,
        message: &str,
        target_label: &str,
    ) -> Result<bool, RpcError> {
        let full_message = if target_label.is_empty() {
            message.to_string()
        } else {
            format!("{message}\n\nTarget: {target_label}")
        };
        self.confirm_dialog(title, &full_message)
    }
    /// Show a capture-proof native floating secret-entry card and block until the user saves,
    /// declines, the `cancel` token fires, or `timeout` elapses.
    ///
    /// Implementations MUST exclude the card window from ScreenCaptureKit / screen capture,
    /// NEVER log or persist secret bytes, and clear UI text fields immediately on exit.
    fn prompt_secret(
        &self,
        _params: &RequestSecretPromptParams,
        _timeout: Duration,
        _cancel: Arc<SecretPromptCancel>,
    ) -> Result<SecretPromptResult, RpcError> {
        Err(RpcError::with_next(
            ErrorCode::BackendError,
            "native secret prompt card is not supported on this backend",
            "Run desktopd on macOS with GUI enabled, or use the agent-board Tailscale Web UI fallback.",
        ))
    }
    /// Shared in-process kill switch set immediately by physical double-Esc, Stop button, or `desktop stop`.
    fn stop_flag(&self) -> Arc<AtomicBool>;
    /// Optional timestamp recorded when the physical kill-switch latched `stop_flag`.
    /// Consuming this lets the engine measure the explicit-stop cooldown from when the user
    /// actually pressed double-Esc or clicked Stop rather than when a later RPC lazily reaps it.
    fn take_stop_triggered_at(&self) -> Option<Timestamp> {
        None
    }

    fn displays(&self) -> Result<Vec<DisplayInfo>, RpcError>;
    fn windows(&self, app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError>;
    fn focused_app(&self) -> Result<Option<AppInfo>, RpcError>;
    fn app_at_point(&self, point: Point) -> Result<Option<AppInfo>, RpcError>;
    /// Inspect on-screen `layer > 0` system/floating overlay windows intersecting `rect` that are
    /// omitted from single-window captures and may occlude physical pointer clicks.
    ///
    /// Implementations skip daemon/companion windows, non-interactive click-through backdrops
    /// (such as macOS Dock, WindowManager, Wallpaper, OSDUIHelper), and windows belonging to
    /// `exclude_pid` when known.
    fn occluding_overlays_in_rect(
        &self,
        _rect: Rect,
        _exclude_pid: Option<u32>,
    ) -> Vec<OccludingOverlay> {
        Vec::new()
    }
    /// Inspect on-screen `layer > 0` system/floating overlay windows whose bounds contain `point`.
    fn occluding_overlays_at_point(
        &self,
        point: Point,
        exclude_pid: Option<u32>,
    ) -> Vec<OccludingOverlay> {
        if !point.x.is_finite() || !point.y.is_finite() {
            return Vec::new();
        }
        self.occluding_overlays_in_rect(
            Rect {
                x: point.x,
                y: point.y,
                width: 1.0,
                height: 1.0,
            },
            exclude_pid,
        )
        .into_iter()
        .filter(|o| o.bounds.contains(point))
        .collect()
    }
    fn find_app(&self, query: &str) -> Result<Option<AppInfo>, RpcError>;
    fn open_app(&self, app: &str, focus_mode: FocusMode) -> Result<AppInfo, RpcError>;
    /// Resolve the OS default application that handles `url`, if discoverable, for policy checks.
    fn default_url_app(&self, _url: &str) -> Result<Option<AppInfo>, RpcError> {
        Ok(None)
    }
    /// Open an already-validated `http://` or `https://` URL in the OS default browser.
    fn open_url(&self, url: &str, background: bool) -> Result<(), RpcError> {
        let _ = (url, background);
        Err(RpcError::with_next(
            ErrorCode::BackendError,
            "open_url is not supported on this backend",
            "Use open_app on a browser or upgrade desktopd on the target host.",
        ))
    }
    /// Resolve the OS default application that opens a local file path, if discoverable.
    fn default_file_app(&self, _path: &str) -> Result<Option<AppInfo>, RpcError> {
        Ok(None)
    }
    /// Open an already-validated local file or directory without moving the cursor.
    fn open_file(
        &self,
        path: &str,
        app: Option<&str>,
        reveal: bool,
        background: bool,
    ) -> Result<(), RpcError> {
        let _ = (path, app, reveal, background);
        Err(RpcError::with_next(
            ErrorCode::BackendError,
            "open_file is not supported on this backend",
            "Upgrade desktopd on the target host.",
        ))
    }
    fn focus_window(&self, window_id: u32) -> Result<WindowInfo, RpcError>;
    /// Move and/or resize a window to explicit global display points and optional `(width, height)`.
    /// Returns `(updated_window_info, used_background)`.
    fn move_window(
        &self,
        window_id: u32,
        position: Option<Point>,
        size: Option<(f64, f64)>,
        focus_mode: FocusMode,
    ) -> Result<(WindowInfo, bool), RpcError> {
        let _ = (window_id, position, size, focus_mode);
        Err(RpcError::with_next(
            ErrorCode::BackendError,
            "move_window is not supported on this backend",
            "Upgrade desktopd on the target host.",
        ))
    }

    fn snapshot(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
    ) -> Result<Snapshot, RpcError>;

    /// Take an internal snapshot (e.g. for `WaitCondition::Settled` structural fingerprinting)
    /// without inserting refs into the backend's `SnapshotRefLru`, so polling never evicts
    /// caller-held `@eN` refs. Backends that do not override this fall back to [`Self::snapshot`].
    fn snapshot_ephemeral(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
    ) -> Result<Snapshot, RpcError> {
        self.snapshot(params, redact_passwords)
    }

    /// Alias prior unchanged `(old_ref_id, new_ref_id)` pairs into `snapshot_id`'s
    /// `SnapshotRefLru` slot so `PostAction::Diff` keeps unchanged `@eN` refs valid even after
    /// the original baseline snapshot ages out of the bounded LRU window.
    fn alias_snapshot_refs(&self, _snapshot_id: &str, _aliases: &[(String, String)]) {}

    /// Optional backend-accelerated early-exit element search for `find`.
    ///
    /// Returning `Ok(None)` falls back cleanly to `snapshot` + `find_in_snapshot`.
    fn find_elements(
        &self,
        _params: &FindParams,
        _redact_passwords: bool,
    ) -> Result<Option<FastFindResult>, RpcError> {
        Ok(None)
    }

    /// Optional RAII guard held across an `act` batch so `FocusMode::Auto` saves and restores
    /// the frontmost app and cursor position once per batch instead of once per step.
    fn begin_action_batch(&self, _focus_mode: FocusMode) -> Option<Box<dyn ActionBatchGuard>> {
        None
    }

    fn resolve_ref(&self, ref_id: &str) -> Result<ResolvedRef, RpcError>;

    fn capture(
        &self,
        target: &ScreenshotTarget,
        format: ImageFormat,
        annotate: &[AnnotateBox],
        focus_mode: FocusMode,
        max_width: Option<u32>,
    ) -> Result<RawScreenshot, RpcError>;

    /// Grab an unannotated, unencoded raw frame for `target` without drawing Set-of-Marks boxes
    /// yet. Backends returning `Ok(Some(frame))` allow [`crate::DesktopEngine`] to overlap pixel
    /// capture concurrently with Accessibility tree traversal on non-foreground annotated
    /// screenshots.
    ///
    /// Defaults to `Ok(None)`, falling back to sequential `snapshot` -> `capture`.
    fn capture_raw_frame(
        &self,
        _target: &ScreenshotTarget,
        _format: ImageFormat,
        _focus_mode: FocusMode,
        _max_width: Option<u32>,
    ) -> Result<Option<Box<dyn RawFrame>>, RpcError> {
        Ok(None)
    }

    /// Capture only the lightweight 8x8 visual signature (avoiding JPEG encoding when possible)
    /// for `wait(visual_change)` polling.
    fn capture_visual_signature(
        &self,
        target: &ScreenshotTarget,
    ) -> Result<VisualSample, RpcError> {
        let raw = self.capture(target, ImageFormat::Jpeg, &[], FocusMode::Background, None)?;
        let sha = if raw.visual_sig.is_none() {
            let digest = Sha256::digest(&raw.bytes);
            let mut hex = String::with_capacity(16);
            for b in &digest[..8] {
                use std::fmt::Write as _;
                let _ = write!(hex, "{b:02x}");
            }
            Some(hex)
        } else {
            None
        };
        Ok(VisualSample {
            sha,
            visual_sig: raw.visual_sig,
            source: VisualSource::OneShot,
            bounds: raw.display_bounds.is_finite().then_some(raw.display_bounds),
        })
    }

    /// Capture a lightweight visual signature while preferring `preferred` source (when specified)
    /// so `wait(visual_change)` polls stay on the same capture engine as the baseline sample.
    fn capture_visual_signature_for_source(
        &self,
        target: &ScreenshotTarget,
        preferred: Option<VisualSource>,
    ) -> Result<VisualSample, RpcError> {
        let _ = preferred;
        self.capture_visual_signature(target)
    }

    /// Block up to `timeout` waiting for an OS UI/accessibility event on `pid` (if known),
    /// returning early as soon as a relevant notification fires.
    fn wait_for_ui_event(&self, _pid: Option<u32>, timeout: Duration) {
        std::thread::sleep(timeout.min(Duration::from_millis(40)));
    }

    /// Block up to `timeout` waiting for a new frame on `target` (e.g. from a warm `SCStream`),
    /// falling back to a short sleep when no live stream is active.
    fn wait_for_visual_frame(&self, _target: &ScreenshotTarget, timeout: Duration) {
        std::thread::sleep(timeout.min(Duration::from_millis(40)));
    }

    /// Start a continuous backend-driven push stream (e.g. macOS `SCStream`) delivering live
    /// frames into `sink`. Backends returning `Ok(None)` fall back cleanly to change-gated
    /// polling inside [`crate::StreamHub`].
    fn start_live_stream(
        &self,
        _target: &ScreenshotTarget,
        _max_fps: u8,
        _sink: LiveFrameSink,
    ) -> Result<Option<Box<dyn LiveStreamHandle>>, RpcError> {
        Ok(None)
    }

    fn click_ref(
        &self,
        ref_id: &str,
        button: MouseButton,
        count: u8,
        mods: Modifiers,
        click_mode: ClickMode,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError>;

    fn click_point(
        &self,
        point: Point,
        button: MouseButton,
        count: u8,
        mods: Modifiers,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError>;

    fn hover_point(&self, point: Point, focus_mode: FocusMode) -> Result<StepExecInfo, RpcError>;

    fn drag(
        &self,
        from: Point,
        to: Point,
        mods: Modifiers,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError>;

    fn scroll(
        &self,
        point: Point,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError>;

    /// Scroll a semantic `@eN` target, preferring zero-cursor background AX scrolling when
    /// supported and falling back to pointer scrolling at the element's live center.
    fn scroll_ref(
        &self,
        ref_id: &str,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let resolved = self.resolve_ref(ref_id)?;
        let bounds = resolved.bounds.filter(|b| !b.is_empty()).ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                format!("{ref_id} has no visible bounding box"),
                "Take a fresh snapshot or scroll an explicit coordinate.",
            )
        })?;
        self.scroll(bounds.center(), direction, amount, focus_mode)
    }

    fn set_text(
        &self,
        ref_id: Option<&str>,
        text: &str,
        replace: bool,
        submit: bool,
        method: TextMethod,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError>;

    fn key(
        &self,
        combo: KeyCombo,
        repeat: u8,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError>;

    fn menu(&self, app: &str, path: &[String]) -> Result<String, RpcError>;

    fn read_text(
        &self,
        ref_id: Option<&str>,
        window_id: Option<u32>,
        mode: ReadTextMode,
        redact_passwords: bool,
    ) -> Result<ReadTextResult, RpcError>;

    /// Write plain UTF-8 text directly to the system clipboard without stealing focus or moving the cursor.
    fn set_clipboard(&self, text: &str) -> Result<(), RpcError> {
        let _ = text;
        Err(RpcError::with_next(
            ErrorCode::BackendError,
            "set_clipboard is not supported on this backend",
            "Upgrade desktopd on the target host.",
        ))
    }
}
