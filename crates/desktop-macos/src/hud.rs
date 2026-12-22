//! Native macOS Menu-Bar item, global hotkey, and floating Spotlight-style Copilot HUD.
//!
//! Provides a self-contained AppKit UI surface (`NSStatusBar` + floating borderless `NSPanel`)
//! driven over `std::sync::mpsc` and [`HudHandle`] so callers (such as `desktop copilot hud` or a
//! co-hosted daemon) can bridge an async Tokio runtime with the macOS main thread without
//! introducing any dependency from `desktop-macos` onto higher-level copilot crates.
//!
//! All HUD panels publish their `CGWindowID` via [`hud_panel_window_id`] and are automatically
//! included in [`crate::overlay::daemon_owned_window_ids`] so ScreenCaptureKit screenshots and
//! warm live streams never capture the HUD itself.

use std::cell::{Cell, RefCell};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use block2::RcBlock;
use desktop_proto::{Point, Rect, sanitize_text};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject, NSObjectProtocol, ProtocolObject, Sel};
use objc2::{DefinedClass, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSAppearance, NSAppearanceCustomization as _, NSAppearanceNameDarkAqua, NSApplication,
    NSApplicationActivationOptions, NSApplicationActivationPolicy, NSBackingStoreType,
    NSBezierPath, NSBorderType, NSButton, NSColor, NSControl, NSControlTextEditingDelegate,
    NSEvent, NSEventMask, NSEventModifierFlags, NSEventType, NSFocusRingType, NSFont, NSMenu,
    NSMenuItem, NSPanel, NSRunningApplication, NSScreen, NSScrollView, NSStatusBar, NSStatusItem,
    NSTextField, NSTextFieldDelegate, NSTextView, NSVariableStatusItemLength, NSView,
    NSWindowCollectionBehavior, NSWindowDelegate, NSWindowStyleMask, NSWorkspace,
};
use objc2_foundation::{MainThreadMarker, NSNotification, NSPoint, NSRect, NSSize, NSString};

use crate::ui::is_synthetic_event;

/// macOS virtual key code for Space (`kVK_Space`).
pub const KEY_CODE_SPACE: u16 = 49;
/// macOS virtual key code for Escape (`kVK_Escape`).
const KEY_CODE_ESCAPE: u16 = 53;

const DEFAULT_PANEL_WIDTH: f64 = 640.0;
const MIN_PANEL_WIDTH: f64 = 420.0;
const MAX_PANEL_WIDTH: f64 = 960.0;
const MIN_PANEL_HEIGHT: f64 = 130.0;
const MAX_PANEL_HEIGHT: f64 = 240.0;
const SCREEN_MARGIN: f64 = 16.0;
/// Fraction down from the top of `visibleFrame` for the HUD panel's top edge, placing the panel
/// squarely in the upper third of the active display.
const UPPER_THIRD_TOP_FRACTION: f64 = 0.18;

const PANEL_CORNER_RADIUS: f64 = 14.0;
const INPUT_WELL_CORNER_RADIUS: f64 = 8.0;
const H_PADDING: f64 = 14.0;
const TOP_BAR_Y: f64 = 10.0;
const TOP_BAR_HEIGHT: f64 = 24.0;
const INPUT_WELL_Y: f64 = 40.0;
const INPUT_WELL_HEIGHT: f64 = 36.0;
const RESPONSE_TOP_Y: f64 = 84.0;
const BOTTOM_PADDING: f64 = 12.0;
const RESET_BTN_WIDTH: f64 = 58.0;
const STOP_BTN_WIDTH: f64 = 52.0;
const BADGE_WIDTH: f64 = 82.0;
const BTN_GAP: f64 = 6.0;

/// Status window level (`NSStatusWindowLevel` = 25) so the HUD floats above normal windows.
const HUD_WINDOW_LEVEL: isize = 25;
/// Default duration before a non-blocking background toast auto-hides when the HUD was closed.
const TOAST_AUTO_HIDE_DURATION: Duration = Duration::from_secs(5);

/// Configurable global hotkey descriptor for toggling the Copilot HUD.
///
/// Defaults to `Option+Space` (`key_code = 49`, `option = true`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HudHotkey {
    /// macOS virtual key code (`49` = Space).
    pub key_code: u16,
    pub command: bool,
    pub option: bool,
    pub control: bool,
    pub shift: bool,
}

impl Default for HudHotkey {
    fn default() -> Self {
        Self {
            key_code: KEY_CODE_SPACE,
            command: false,
            option: true,
            control: false,
            shift: false,
        }
    }
}

/// Platform-neutral modifier state extracted from `NSEventModifierFlags` for unit-testable matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct HudModifiers {
    pub command: bool,
    pub option: bool,
    pub control: bool,
    pub shift: bool,
}

impl HudModifiers {
    fn from_ns_flags(flags: NSEventModifierFlags) -> Self {
        let masked = flags & NSEventModifierFlags::DeviceIndependentFlagsMask;
        Self {
            command: masked.contains(NSEventModifierFlags::Command),
            option: masked.contains(NSEventModifierFlags::Option),
            control: masked.contains(NSEventModifierFlags::Control),
            shift: masked.contains(NSEventModifierFlags::Shift),
        }
    }

    const fn has_primary_modifiers(self) -> bool {
        self.command || self.option || self.control
    }
}

impl HudHotkey {
    /// Format a compact human-readable macOS shortcut label (e.g. `"⌥Space"`, `"⌘⇧Space"`).
    #[must_use]
    pub fn display_shortcut(&self) -> String {
        let mut out = String::new();
        if self.control {
            out.push('⌃');
        }
        if self.option {
            out.push('⌥');
        }
        if self.shift {
            out.push('⇧');
        }
        if self.command {
            out.push('⌘');
        }
        match self.key_code {
            KEY_CODE_SPACE => out.push_str("Space"),
            KEY_CODE_ESCAPE => out.push_str("Esc"),
            36 => out.push_str("Return"),
            48 => out.push_str("Tab"),
            other => {
                use std::fmt::Write as _;
                let _ = write!(out, "Key({other})");
            }
        }
        out
    }

    #[must_use]
    pub(crate) const fn matches_event(
        &self,
        key_code: u16,
        mods: HudModifiers,
        is_repeat: bool,
        synthetic: bool,
    ) -> bool {
        if synthetic || is_repeat {
            return false;
        }
        self.key_code == key_code
            && self.command == mods.command
            && self.option == mods.option
            && self.control == mods.control
            && self.shift == mods.shift
    }
}

/// Configuration for the native macOS Menu-Bar + Floating Copilot HUD.
#[derive(Debug, Clone, PartialEq)]
pub struct HudConfig {
    /// Compact title rendered in the macOS menu bar (e.g. `"◈"` or `"AD"`).
    pub menu_bar_title: String,
    /// Global hotkey to summon/hide the HUD from any application (default: `Option+Space`).
    pub hotkey: HudHotkey,
    /// Preferred floating panel width in logical points (default: `640.0`).
    pub panel_width: f64,
    /// Placeholder text shown inside the command input field.
    pub input_placeholder: String,
    /// Short readiness suffix shown in the idle status bar (e.g. `"Air/Pro ready"`).
    pub ready_hint: String,
    /// Whether the floating HUD panel starts visible on launch (default: `false`).
    pub start_visible: bool,
}

impl Default for HudConfig {
    fn default() -> Self {
        Self {
            menu_bar_title: "◈".to_string(),
            hotkey: HudHotkey::default(),
            panel_width: DEFAULT_PANEL_WIDTH,
            input_placeholder: "Ask or steer Air/Pro... (Enter to send, Esc to hide)".to_string(),
            ready_hint: "Air/Pro ready".to_string(),
            start_visible: false,
        }
    }
}

/// User-initiated command emitted by the HUD onto an `mpsc::Sender<HudCommand>` channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HudCommand {
    /// User pressed Enter in the HUD input field with non-empty text.
    Submit(String),
    /// User triggered Reset (HUD button or menu bar item).
    ResetContext,
    /// User triggered Stop (HUD button or menu bar item).
    StopActiveTurn,
    /// User triggered Quit from the menu bar.
    ///
    /// Receivers should shut down gracefully and call [`HudHandle::shutdown`]. If the command
    /// receiver has already been dropped, the HUD tears itself down and terminates automatically.
    Quit,
}

/// Status snapshot pushed from the Copilot runtime via [`HudHandle::set_status`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HudStatusUpdate {
    /// True while a Copilot turn is actively running.
    pub working: bool,
    /// Optional explicit phase text (defaults to `"Working..."` when `working`, else `"Idle"`).
    pub phase_label: Option<String>,
    /// Optional active rung / host readiness label (e.g. `"Air/Pro ready"`, `"Gemini 4 Neon"`).
    pub rung_hint: Option<String>,
    /// Estimated token count in the active Copilot session context.
    pub token_count: u64,
    /// Number of active async T3 threads currently tracked by the Copilot.
    pub tracked_threads: usize,
    /// Optional response text to display in the compact scrollable response area.
    /// `None` preserves existing text; `Some("")` clears it.
    pub reply_text: Option<String>,
}

/// Thread-safe handle allowing Tokio / background worker threads to safely dispatch HUD updates
/// onto the macOS AppKit main queue without blocking.
#[derive(Clone)]
pub struct HudHandle {
    shutdown_requested: Arc<AtomicBool>,
}

impl Default for HudHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl HudHandle {
    /// Create a new thread-safe HUD handle.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shutdown_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Update the HUD status header, tracked-thread badge, menu-bar status item, and optional
    /// compact response text.
    pub fn set_status(&self, status: HudStatusUpdate) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                apply_status_update_on_main(mtm, status);
            }
        });
    }

    /// Display a brief non-blocking notice on the HUD (for example, when an async T3 thread
    /// finishes). If the HUD was hidden, it floats briefly without stealing focus from the user's
    /// active app and auto-hides after a few seconds unless the user interacts with it.
    pub fn show_toast(&self, title: &str, body: &str) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        let title = title.to_string();
        let body = body.to_string();
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                show_toast_on_main(mtm, &title, &body);
            }
        });
    }

    /// Toggle HUD panel visibility from any thread.
    pub fn toggle(&self) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                toggle_hud_on_main(mtm);
            }
        });
    }

    /// Summon and focus the HUD input box on the display containing the mouse cursor.
    pub fn show(&self) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                show_hud_on_main(mtm);
            }
        });
    }

    /// Hide the HUD panel without clearing session state and restore focus to the prior app.
    pub fn hide(&self) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                hide_hud_on_main(mtm, true);
            }
        });
    }

    /// Cleanly hide the HUD, unregister monitors and menu-bar status item, and terminate the
    /// AppKit runloop.
    pub fn shutdown(&self) {
        self.shutdown_requested.store(true, Ordering::Release);
        cancel_toast_auto_hide();
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                teardown_hud_on_main(mtm);
                NSApplication::sharedApplication(mtm).terminate(None);
            }
        });
    }
}

/// Currently visible HUD panel `CGWindowID` (`0` when hidden).
static HUD_PANEL_WINDOW_ID: AtomicU32 = AtomicU32::new(0);

type ExclusionRefreshHook = Arc<dyn Fn() + Send + Sync>;
type HudWindowIdHook = Arc<dyn Fn(Option<u32>) + Send + Sync>;

/// Optional callback invoked when `HUD_PANEL_WINDOW_ID` changes so a co-hosted `MacOsBackend` can
/// refresh live `SCStream` exclusion filters off the main thread.
static EXCLUSION_REFRESH_HOOK: OnceLock<Mutex<Option<ExclusionRefreshHook>>> = OnceLock::new();

/// Optional callback invoked whenever the HUD panel's visible `CGWindowID` changes (`Some(wid)`
/// when shown, `None` when hidden), allowing standalone HUD processes (such as
/// `desktop copilot hud`) to register/unregister their window ID with a separate `desktopd`.
static HUD_WINDOW_ID_HOOK: OnceLock<Mutex<Option<HudWindowIdHook>>> = OnceLock::new();

pub(crate) fn set_exclusion_refresh_hook(hook: impl Fn() + Send + Sync + 'static) {
    let lock = EXCLUSION_REFRESH_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(Arc::new(hook));
    }
}

/// Register a non-blocking callback invoked whenever the Copilot HUD panel shows (`Some(wid)`)
/// or hides (`None`). Invoked on the AppKit main thread, so implementations must never block.
pub fn set_hud_window_id_hook(hook: impl Fn(Option<u32>) + Send + Sync + 'static) {
    let lock = HUD_WINDOW_ID_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(Arc::new(hook));
    }
}

/// Clear any previously registered HUD window ID callback.
pub fn clear_hud_window_id_hook() {
    if let Some(lock) = HUD_WINDOW_ID_HOOK.get()
        && let Ok(mut guard) = lock.lock()
    {
        *guard = None;
    }
}

fn notify_exclusion_refresh_hook() {
    let hook = EXCLUSION_REFRESH_HOOK
        .get()
        .and_then(|lock| lock.lock().ok())
        .and_then(|guard| guard.as_ref().map(Arc::clone));
    if let Some(hook) = hook {
        hook();
    }
}

fn notify_hud_window_id_hook(window_id: Option<u32>) {
    let hook = HUD_WINDOW_ID_HOOK
        .get()
        .and_then(|lock| lock.lock().ok())
        .and_then(|guard| guard.as_ref().map(Arc::clone));
    if let Some(hook) = hook {
        hook(window_id);
    }
}

/// Return the macOS `CGWindowID` of the floating Copilot HUD `NSPanel`, if visible.
///
/// Included automatically by [`crate::overlay::daemon_owned_window_ids`] so ScreenCaptureKit
/// captures and live streams exclude the HUD panel.
#[must_use]
pub fn hud_panel_window_id() -> Option<u32> {
    let id = HUD_PANEL_WINDOW_ID.load(Ordering::Acquire);
    (id != 0).then_some(id)
}

fn publish_hud_panel_window_id(panel: &NSPanel) {
    let win_num = panel.windowNumber();
    if let Ok(wid) = u32::try_from(win_num) {
        publish_hud_window_id_raw(wid);
    }
}

fn publish_hud_window_id_raw(wid: u32) {
    if wid != 0 && HUD_PANEL_WINDOW_ID.swap(wid, Ordering::AcqRel) != wid {
        crate::capture::invalidate_shareable_content_cache();
        notify_exclusion_refresh_hook();
        notify_hud_window_id_hook(Some(wid));
    }
}

fn clear_hud_panel_window_id() {
    if HUD_PANEL_WINDOW_ID.swap(0, Ordering::AcqRel) != 0 {
        crate::capture::invalidate_shareable_content_cache();
        notify_exclusion_refresh_hook();
        notify_hud_window_id_hook(None);
    }
}

/// Pair of AppKit screen geometry rectangles (`frame` and `visibleFrame`) in bottom-left points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ScreenRectPair {
    pub frame: Rect,
    pub visible_frame: Rect,
}

#[must_use]
pub(crate) fn is_bare_escape_key(
    key_code: u16,
    mods: HudModifiers,
    is_repeat: bool,
    synthetic: bool,
) -> bool {
    !synthetic && !is_repeat && key_code == KEY_CODE_ESCAPE && !mods.has_primary_modifiers()
}

/// Compute the AppKit bottom-left frame for the floating HUD panel centered horizontally in the
/// upper third of the display containing `mouse_location` (multi-monitor aware).
///
/// Falls back to `fallback_visible` (e.g. `NSScreen::mainScreen`) when the cursor is outside all
/// reported displays, then to `screens[0]`, then to a sensible 1440×900 default.
#[must_use]
pub(crate) fn compute_hud_frame_appkit(
    screens: &[ScreenRectPair],
    mouse_location: Point,
    fallback_visible: Option<Rect>,
    panel_width: f64,
    panel_height: f64,
) -> Rect {
    let visible = screens
        .iter()
        .find(|s| rect_contains_inclusive(s.frame, mouse_location))
        .map(|s| s.visible_frame)
        .or(fallback_visible)
        .or_else(|| screens.first().map(|s| s.visible_frame))
        .unwrap_or(Rect {
            x: 0.0,
            y: 0.0,
            width: 1440.0,
            height: 900.0,
        });

    let max_w = (visible.width - SCREEN_MARGIN * 2.0).max(240.0);
    let max_h = (visible.height - SCREEN_MARGIN * 2.0).max(MIN_PANEL_HEIGHT);
    let width = panel_width
        .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH)
        .min(max_w);
    let height = panel_height
        .clamp(MIN_PANEL_HEIGHT, MAX_PANEL_HEIGHT)
        .min(max_h);

    let min_x = visible.x + SCREEN_MARGIN;
    let max_x = (visible.x + visible.width - SCREEN_MARGIN - width).max(min_x);
    let x = (visible.x + (visible.width - width) * 0.5).clamp(min_x, max_x);

    // In AppKit coordinates, the top of `visible_frame` is `visible.y + visible.height`.
    let desired_top = visible.y + visible.height - (visible.height * UPPER_THIRD_TOP_FRACTION);
    let min_y = visible.y + SCREEN_MARGIN;
    let max_y = (visible.y + visible.height - SCREEN_MARGIN - height).max(min_y);
    let y = (desired_top - height).clamp(min_y, max_y);

    Rect {
        x,
        y,
        width,
        height,
    }
}

#[must_use]
fn rect_contains_inclusive(r: Rect, p: Point) -> bool {
    p.x >= r.x && p.x <= r.x + r.width && p.y >= r.y && p.y <= r.y + r.height
}

/// Compute adaptive HUD panel height (`130..=240` pt) based on the compact response text length
/// and line count so short replies stay compact and longer replies expand up to ~6 visible lines.
#[must_use]
pub(crate) fn hud_panel_height_for_text(text: &str, panel_width: f64) -> f64 {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return MIN_PANEL_HEIGHT;
    }
    let usable_width = (panel_width - H_PADDING * 2.0 - 20.0).max(200.0);
    // Conservative ~7.2 pt average glyph advance at 12.5 pt system font.
    let chars_per_line = (usable_width / 7.2).floor().max(24.0) as usize;
    let mut visual_lines = 0usize;
    for raw_line in trimmed.lines() {
        let len = raw_line.chars().count();
        visual_lines += len.max(1).div_ceil(chars_per_line);
        if visual_lines >= 6 {
            break;
        }
    }
    let visible_lines = visual_lines.clamp(2, 6) as f64;
    let response_height = visible_lines * 18.0 + 18.0;
    (RESPONSE_TOP_Y + response_height + BOTTOM_PADDING).clamp(MIN_PANEL_HEIGHT, MAX_PANEL_HEIGHT)
}

/// Format a token count compactly for the HUD header and menu bar.
#[must_use]
pub(crate) fn format_token_count(tokens: u64) -> String {
    if tokens == 1 {
        "1 token".to_string()
    } else if tokens < 1_000 {
        format!("{tokens} tokens")
    } else if tokens < 1_000_000 {
        format!("{:.1}k tokens", tokens as f64 / 1_000.0)
    } else {
        format!("{:.2}M tokens", tokens as f64 / 1_000_000.0)
    }
}

/// Format the top status bar string displayed inside the floating HUD.
#[must_use]
pub(crate) fn format_hud_status_header(
    status: &HudStatusUpdate,
    default_ready_hint: &str,
) -> String {
    let phase = status
        .phase_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_text(s, 36))
        .unwrap_or_else(|| {
            if status.working {
                "Working...".to_string()
            } else {
                "Idle".to_string()
            }
        });

    let tokens = format_token_count(status.token_count);
    let hint = status
        .rung_hint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let trimmed = default_ready_hint.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        })
        .map(|s| sanitize_text(s, 28));

    match hint {
        Some(h) => format!("{phase} · {tokens} · {h}"),
        None => format!("{phase} · {tokens}"),
    }
}

/// Format the compact tracked T3 thread badge (`None` when zero threads are tracked).
#[must_use]
pub(crate) fn format_tracked_threads_badge(tracked_threads: usize) -> Option<String> {
    match tracked_threads {
        0 => None,
        1 => Some("1 thread".to_string()),
        n => Some(format!("{n} threads")),
    }
}

/// Format the live informational status line shown inside the `NSStatusBar` dropdown menu.
#[must_use]
pub(crate) fn format_menu_status_line(status: &HudStatusUpdate) -> String {
    let phase = status
        .phase_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_text(s, 32))
        .unwrap_or_else(|| {
            if status.working {
                "Working...".to_string()
            } else {
                "Idle".to_string()
            }
        });
    let tokens = format_token_count(status.token_count);
    match status.tracked_threads {
        0 => format!("{phase} · {tokens}"),
        1 => format!("{phase} · {tokens} · Tracking 1 thread"),
        n => format!("{phase} · {tokens} · Tracking {n} threads"),
    }
}

/// Sanitize and format a non-blocking toast title + body for display in the compact response area.
#[must_use]
pub(crate) fn format_toast_text(title: &str, body: &str) -> String {
    let clean_title = sanitize_text(title.trim(), 72);
    let clean_body_lines: Vec<String> = body
        .lines()
        .map(|line| sanitize_text(line.trim(), 160))
        .filter(|line| !line.is_empty())
        .take(5)
        .collect();
    let clean_body = clean_body_lines.join("\n");
    match (clean_title.is_empty(), clean_body.is_empty()) {
        (true, true) => String::new(),
        (false, true) => clean_title,
        (true, false) => clean_body,
        (false, false) => format!("{clean_title}\n{clean_body}"),
    }
}

/// Sanitize a multi-line reply string while preserving intentional newlines (capped to prevent
/// unbounded text growth in the compact HUD view).
#[must_use]
fn sanitize_multiline_reply(text: &str) -> String {
    text.lines()
        .take(40)
        .map(|line| sanitize_text(line.trim_end(), 220))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

// ---------------------------------------------------------------------------
// Toast auto-hide background scheduler (single reusable waiter thread)
// ---------------------------------------------------------------------------

struct ToastAutoHideState {
    deadline: Option<(u64, Instant)>,
}

struct ToastScheduler {
    state: Mutex<ToastAutoHideState>,
    cv: Condvar,
}

static TOAST_GEN: AtomicU64 = AtomicU64::new(1);
static TOAST_SCHEDULER: OnceLock<Arc<ToastScheduler>> = OnceLock::new();

fn schedule_toast_auto_hide(generation: u64, delay: Duration) {
    let sched = TOAST_SCHEDULER.get_or_init(|| {
        let sched = Arc::new(ToastScheduler {
            state: Mutex::new(ToastAutoHideState { deadline: None }),
            cv: Condvar::new(),
        });
        let worker_sched = Arc::clone(&sched);
        let _ = std::thread::Builder::new()
            .name("desktop-hud-toast".into())
            .spawn(move || toast_auto_hide_loop(worker_sched));
        sched
    });
    if let Ok(mut guard) = sched.state.lock() {
        guard.deadline = Some((generation, Instant::now() + delay));
        sched.cv.notify_all();
    }
}

fn cancel_toast_auto_hide() {
    TOAST_GEN.fetch_add(1, Ordering::AcqRel);
    if let Some(sched) = TOAST_SCHEDULER.get()
        && let Ok(mut guard) = sched.state.lock()
    {
        guard.deadline = None;
        sched.cv.notify_all();
    }
}

fn toast_auto_hide_loop(sched: Arc<ToastScheduler>) {
    let Ok(mut guard) = sched.state.lock() else {
        return;
    };
    loop {
        match guard.deadline {
            None => {
                guard = match sched.cv.wait(guard) {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
            }
            Some((generation, deadline)) => {
                let now = Instant::now();
                if now >= deadline {
                    guard.deadline = None;
                    drop(guard);
                    DispatchQueue::main().exec_async(move || {
                        if let Some(mtm) = MainThreadMarker::new() {
                            auto_hide_toast_if_matching_on_main(mtm, generation);
                        }
                    });
                    guard = match sched.state.lock() {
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

// ---------------------------------------------------------------------------
// AppKit subclasses & delegates
// ---------------------------------------------------------------------------

define_class!(
    #[unsafe(super(NSPanel))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudPanel"]
    struct HudPanel;

    impl HudPanel {
        #[allow(non_snake_case)]
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key_window(&self) -> bool {
            true
        }

        #[allow(non_snake_case)]
        #[unsafe(method(canBecomeMainWindow))]
        fn can_become_main_window(&self) -> bool {
            false
        }
    }
);

impl HudPanel {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let style = NSWindowStyleMask::Borderless;
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: `initWithContentRect:styleMask:backing:defer:` is the designated `NSWindow` /
        // `NSPanel` initializer on a freshly allocated `HudPanel`.
        unsafe {
            msg_send![
                super(this),
                initWithContentRect: frame,
                styleMask: style,
                backing: NSBackingStoreType::Buffered,
                defer: false
            ]
        }
    }
}

struct BackdropIvars {
    has_response: Cell<bool>,
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudBackdropView"]
    #[ivars = BackdropIvars]
    struct HudBackdropView;

    impl HudBackdropView {
        #[allow(non_snake_case)]
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[allow(non_snake_case)]
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty_rect: NSRect) {
            let bounds = self.bounds();
            let card_rect = NSRect::new(
                NSPoint::new(bounds.origin.x + 0.5, bounds.origin.y + 0.5),
                NSSize::new(
                    (bounds.size.width - 1.0).max(1.0),
                    (bounds.size.height - 1.0).max(1.0),
                ),
            );
            let card = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                card_rect,
                PANEL_CORNER_RADIUS,
                PANEL_CORNER_RADIUS,
            );
            let bg = NSColor::colorWithSRGBRed_green_blue_alpha(0.08, 0.09, 0.12, 0.94);
            bg.setFill();
            card.fill();

            let border = NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.15);
            border.setStroke();
            card.setLineWidth(1.0);
            card.stroke();

            // Subtle translucent input well behind the single-line command input field.
            let well_rect = NSRect::new(
                NSPoint::new(H_PADDING, INPUT_WELL_Y),
                NSSize::new(
                    (bounds.size.width - H_PADDING * 2.0).max(40.0),
                    INPUT_WELL_HEIGHT,
                ),
            );
            let well = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                well_rect,
                INPUT_WELL_CORNER_RADIUS,
                INPUT_WELL_CORNER_RADIUS,
            );
            let well_bg = NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.07);
            well_bg.setFill();
            well.fill();

            let well_border = NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.12);
            well_border.setStroke();
            well.setLineWidth(1.0);
            well.stroke();

            if self.ivars().has_response.get() {
                let divider = NSBezierPath::bezierPath();
                let y = RESPONSE_TOP_Y - 4.0;
                divider.moveToPoint(NSPoint::new(H_PADDING, y));
                divider.lineToPoint(NSPoint::new(bounds.size.width - H_PADDING, y));
                let div_color = NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.09);
                div_color.setStroke();
                divider.setLineWidth(1.0);
                divider.stroke();
            }
        }
    }
);

impl HudBackdropView {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(BackdropIvars {
            has_response: Cell::new(false),
        });
        // SAFETY: `initWithFrame:` is the designated `NSView` initializer on a freshly allocated
        // `HudBackdropView` whose ivars have been initialized above.
        unsafe { msg_send![super(this), initWithFrame: frame] }
    }

    fn set_has_response(&self, has_response: bool) {
        if self.ivars().has_response.replace(has_response) != has_response {
            self.setNeedsDisplay(true);
        }
    }
}

struct HudActionTargetIvars {
    command_tx: mpsc::Sender<HudCommand>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudActionTarget"]
    #[ivars = HudActionTargetIvars]
    struct HudActionTarget;

    unsafe impl NSObjectProtocol for HudActionTarget {}

    unsafe impl NSWindowDelegate for HudActionTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(windowDidBecomeKey:))]
        fn window_did_become_key(&self, _notification: &NSNotification) {
            // If the user clicked a non-activating toast notice to type a follow-up, promote it
            // to an interactive HUD session so the background toast timer does not hide it.
            promote_toast_to_interactive_on_main();
        }

        #[allow(non_snake_case)]
        #[unsafe(method(windowDidResignKey:))]
        fn window_did_resign_key(&self, _notification: &NSNotification) {
            if let Some(mtm) = MainThreadMarker::new() {
                // User clicked outside or switched apps; hide without stealing focus back.
                on_window_resigned_key_on_main(mtm);
            }
        }
    }

    unsafe impl NSControlTextEditingDelegate for HudActionTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(control:textView:doCommandBySelector:))]
        unsafe fn control_text_view_do_command_by_selector(
            &self,
            _control: &NSControl,
            _text_view: &NSTextView,
            command_selector: Sel,
        ) -> bool {
            if command_selector == sel!(insertNewline:) {
                if let Some(mtm) = MainThreadMarker::new() {
                    submit_input_on_main(mtm);
                }
                true
            } else if command_selector == sel!(cancelOperation:) {
                if let Some(mtm) = MainThreadMarker::new() {
                    hide_hud_on_main(mtm, true);
                }
                true
            } else {
                false
            }
        }
    }

    unsafe impl NSTextFieldDelegate for HudActionTarget {}

    impl HudActionTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(onToggleHud:))]
        fn on_toggle_hud(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                toggle_hud_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onResetClicked:))]
        fn on_reset_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            let _ = self.ivars().command_tx.send(HudCommand::ResetContext);
            if let Some(mtm) = MainThreadMarker::new() {
                apply_local_reset_feedback_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onStopClicked:))]
        fn on_stop_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            let _ = self.ivars().command_tx.send(HudCommand::StopActiveTurn);
            if let Some(mtm) = MainThreadMarker::new() {
                apply_local_stop_feedback_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onQuitClicked:))]
        fn on_quit_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            let delivered = self.ivars().command_tx.send(HudCommand::Quit).is_ok();
            cancel_toast_auto_hide();
            // Defer state teardown/hide to the next main-queue turn so `&self` (retained by
            // `HudState._target`) and the active `NSMenu` finish unwinding action dispatch first.
            // When the command receiver is alive, let it shut down cleanly and call
            // `HudHandle::shutdown()`; only terminate immediately if the receiver is already gone.
            DispatchQueue::main().exec_async(move || {
                if let Some(mtm) = MainThreadMarker::new() {
                    if delivered {
                        hide_hud_on_main(mtm, false);
                    } else {
                        teardown_hud_on_main(mtm);
                        NSApplication::sharedApplication(mtm).terminate(None);
                    }
                }
            });
        }
    }
);

impl HudActionTarget {
    fn new(mtm: MainThreadMarker, command_tx: mpsc::Sender<HudCommand>) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(HudActionTargetIvars { command_tx });
        // SAFETY: Standard `NSObject::init` on a freshly allocated main-thread instance.
        unsafe { msg_send![super(this), init] }
    }
}

fn is_current_event_synthetic() -> bool {
    MainThreadMarker::new()
        .and_then(|mtm| NSApplication::sharedApplication(mtm).currentEvent())
        .is_some_and(|ev| is_synthetic_event(&ev))
}

// ---------------------------------------------------------------------------
// Main-thread HUD state
// ---------------------------------------------------------------------------

struct HudState {
    config: HudConfig,
    command_tx: mpsc::Sender<HudCommand>,
    panel: Retained<HudPanel>,
    backdrop: Retained<HudBackdropView>,
    status_label: Retained<NSTextField>,
    thread_badge: Retained<NSTextField>,
    reset_button: Retained<NSButton>,
    stop_button: Retained<NSButton>,
    input_field: Retained<NSTextField>,
    response_scroll: Retained<NSScrollView>,
    response_view: Retained<NSTextView>,
    status_item: Retained<NSStatusItem>,
    _menu: Retained<NSMenu>,
    menu_status_item: Retained<NSMenuItem>,
    /// Retained explicitly because AppKit targets and delegates are weak/unretained.
    _target: Retained<HudActionTarget>,
    global_monitor: Option<Retained<AnyObject>>,
    local_monitor: Option<Retained<AnyObject>>,
    previous_app: Option<Retained<NSRunningApplication>>,
    status: HudStatusUpdate,
    response_text: String,
    visible: bool,
    /// True when the panel was revealed non-activating by `show_toast` while otherwise hidden.
    toast_only_visible: bool,
    active_toast_gen: u64,
}

thread_local! {
    static HUD_STATE: RefCell<Option<HudState>> = const { RefCell::new(None) };
}

/// Install the Menu-Bar item, global/local hotkey monitors, and floating Spotlight-style HUD
/// onto the active macOS AppKit main thread.
///
/// Can be called directly before `NSApplication::run()` if co-hosting the HUD inside an existing
/// AppKit runloop, or via [`run_hud_main_loop`] for a standalone HUD process.
pub fn install_hud_on_main(
    mtm: MainThreadMarker,
    config: HudConfig,
    command_tx: mpsc::Sender<HudCommand>,
) {
    teardown_hud_on_main(mtm);

    let panel_width = config.panel_width.clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
    let initial_frame = current_hud_frame_on_main(mtm, panel_width, MIN_PANEL_HEIGHT);
    let panel = HudPanel::new(mtm, rect_to_ns_rect(initial_frame));
    panel.setLevel(HUD_WINDOW_LEVEL);
    panel.setFloatingPanel(true);
    panel.setHidesOnDeactivate(false);
    panel.setOpaque(false);
    panel.setBackgroundColor(Some(&NSColor::clearColor()));
    panel.setHasShadow(true);
    panel.setIgnoresMouseEvents(false);
    panel.setCollectionBehavior(
        NSWindowCollectionBehavior::MoveToActiveSpace
            | NSWindowCollectionBehavior::FullScreenAuxiliary,
    );
    // SAFETY: `NSAppearanceNameDarkAqua` is a valid constant AppKit appearance name.
    let dark_name = unsafe { NSAppearanceNameDarkAqua };
    if let Some(dark) = NSAppearance::appearanceNamed(dark_name) {
        panel.setAppearance(Some(&dark));
    }

    let content_rect = NSRect::new(
        NSPoint::new(0.0, 0.0),
        NSSize::new(initial_frame.width, initial_frame.height),
    );
    let backdrop = HudBackdropView::new(mtm, content_rect);
    panel.setContentView(Some(&backdrop));

    let target = HudActionTarget::new(mtm, command_tx.clone());
    let target_obj: &AnyObject = &target;
    let window_delegate: &ProtocolObject<dyn NSWindowDelegate> = ProtocolObject::from_ref(&*target);
    panel.setDelegate(Some(window_delegate));

    let initial_status = HudStatusUpdate::default();
    let initial_header = format_hud_status_header(&initial_status, &config.ready_hint);

    let status_label = NSTextField::labelWithString(&NSString::from_str(&initial_header), mtm);
    status_label.setTextColor(Some(&NSColor::colorWithSRGBRed_green_blue_alpha(
        0.78, 0.82, 0.88, 1.0,
    )));
    status_label.setFont(Some(&NSFont::systemFontOfSize(12.0)));

    let thread_badge = NSTextField::labelWithString(&NSString::from_str(""), mtm);
    thread_badge.setTextColor(Some(&NSColor::colorWithSRGBRed_green_blue_alpha(
        0.48, 0.78, 1.0, 1.0,
    )));
    thread_badge.setFont(Some(&NSFont::systemFontOfSize(11.5)));
    thread_badge.setHidden(true);

    let reset_title = NSString::from_str("Reset");
    // SAFETY: `target` implements `onResetClicked:` and is retained in `HudState` for the
    // lifetime of `reset_button`.
    let reset_button = unsafe {
        NSButton::buttonWithTitle_target_action(
            &reset_title,
            Some(target_obj),
            Some(sel!(onResetClicked:)),
            mtm,
        )
    };
    reset_button.setFont(Some(&NSFont::systemFontOfSize(11.5)));
    reset_button.setBezelColor(Some(&NSColor::colorWithSRGBRed_green_blue_alpha(
        0.26, 0.29, 0.35, 1.0,
    )));

    let stop_title = NSString::from_str("Stop");
    // SAFETY: `target` implements `onStopClicked:` and is retained in `HudState` for the
    // lifetime of `stop_button`.
    let stop_button = unsafe {
        NSButton::buttonWithTitle_target_action(
            &stop_title,
            Some(target_obj),
            Some(sel!(onStopClicked:)),
            mtm,
        )
    };
    stop_button.setFont(Some(&NSFont::systemFontOfSize(11.5)));
    stop_button.setBezelColor(Some(&NSColor::colorWithSRGBRed_green_blue_alpha(
        0.78, 0.22, 0.24, 1.0,
    )));

    let input_field = NSTextField::initWithFrame(
        NSTextField::alloc(mtm),
        NSRect::new(
            NSPoint::new(H_PADDING + 10.0, INPUT_WELL_Y + 7.0),
            NSSize::new(
                (initial_frame.width - H_PADDING * 2.0 - 20.0).max(100.0),
                22.0,
            ),
        ),
    );
    input_field.setEditable(true);
    input_field.setSelectable(true);
    input_field.setBordered(false);
    input_field.setBezeled(false);
    input_field.setDrawsBackground(false);
    input_field.setFocusRingType(NSFocusRingType::None);
    input_field.setUsesSingleLineMode(true);
    input_field.setFont(Some(&NSFont::systemFontOfSize(14.5)));
    input_field.setTextColor(Some(&NSColor::whiteColor()));
    input_field.setPlaceholderString(Some(&NSString::from_str(&config.input_placeholder)));
    let tf_delegate: &ProtocolObject<dyn NSTextFieldDelegate> = ProtocolObject::from_ref(&*target);
    // SAFETY: `target` conforms to `NSTextFieldDelegate` and is retained in `HudState` until
    // `teardown_hud_on_main` clears the delegate.
    unsafe { input_field.setDelegate(Some(tf_delegate)) };

    let scroll_frame = NSRect::new(
        NSPoint::new(H_PADDING, RESPONSE_TOP_Y),
        NSSize::new(
            (initial_frame.width - H_PADDING * 2.0).max(100.0),
            (initial_frame.height - RESPONSE_TOP_Y - BOTTOM_PADDING).max(24.0),
        ),
    );
    let response_scroll = NSScrollView::initWithFrame(NSScrollView::alloc(mtm), scroll_frame);
    response_scroll.setHasVerticalScroller(true);
    response_scroll.setHasHorizontalScroller(false);
    response_scroll.setDrawsBackground(false);
    response_scroll.setBorderType(NSBorderType::NoBorder);

    let text_frame = NSRect::new(NSPoint::new(0.0, 0.0), scroll_frame.size);
    let response_view = NSTextView::initWithFrame(NSTextView::alloc(mtm), text_frame);
    response_view.setEditable(false);
    response_view.setSelectable(true);
    response_view.setRichText(false);
    response_view.setDrawsBackground(false);
    response_view.setFont(Some(&NSFont::systemFontOfSize(12.5)));
    response_view.setTextColor(Some(&NSColor::colorWithSRGBRed_green_blue_alpha(
        0.88, 0.90, 0.94, 1.0,
    )));
    response_view.setHorizontallyResizable(false);
    response_view.setVerticallyResizable(true);
    response_view.setMinSize(NSSize::new(0.0, 24.0));
    response_view.setMaxSize(NSSize::new(f64::MAX, f64::MAX));
    response_view.setTextContainerInset(NSSize::new(2.0, 2.0));
    // SAFETY: `response_view` owns its default `NSTextContainer` after `initWithFrame:`.
    if let Some(container) = unsafe { response_view.textContainer() } {
        container.setWidthTracksTextView(true);
        container.setContainerSize(NSSize::new(scroll_frame.size.width, f64::MAX));
    }
    response_scroll.setDocumentView(Some(&response_view));

    backdrop.addSubview(&status_label);
    backdrop.addSubview(&thread_badge);
    backdrop.addSubview(&reset_button);
    backdrop.addSubview(&stop_button);
    backdrop.addSubview(&input_field);
    backdrop.addSubview(&response_scroll);

    // Build native macOS Menu-Bar item (`NSStatusBar`) + dropdown `NSMenu`.
    let status_bar = NSStatusBar::systemStatusBar();
    let status_item = status_bar.statusItemWithLength(NSVariableStatusItemLength);
    let bar_title = if config.menu_bar_title.trim().is_empty() {
        "◈"
    } else {
        config.menu_bar_title.trim()
    };
    if let Some(button) = status_item.button(mtm) {
        button.setTitle(&NSString::from_str(bar_title));
        let tip = format!(
            "Agent Desktop Copilot ({})",
            config.hotkey.display_shortcut()
        );
        button.setToolTip(Some(&NSString::from_str(&tip)));
    }

    let menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("Copilot"));
    menu.setAutoenablesItems(false);

    let toggle_label = format!("Toggle Copilot ({})", config.hotkey.display_shortcut());
    let toggle_item = make_menu_item(
        mtm,
        &toggle_label,
        Some(sel!(onToggleHud:)),
        Some(target_obj),
    );
    menu.addItem(&toggle_item);

    let menu_status_title = format_menu_status_line(&initial_status);
    let menu_status_item = make_menu_item(mtm, &menu_status_title, None, None);
    menu_status_item.setEnabled(false);
    menu.addItem(&menu_status_item);

    menu.addItem(&NSMenuItem::separatorItem(mtm));

    let reset_item = make_menu_item(
        mtm,
        "Reset Context",
        Some(sel!(onResetClicked:)),
        Some(target_obj),
    );
    menu.addItem(&reset_item);

    let stop_item = make_menu_item(
        mtm,
        "Stop Active Turn",
        Some(sel!(onStopClicked:)),
        Some(target_obj),
    );
    menu.addItem(&stop_item);

    menu.addItem(&NSMenuItem::separatorItem(mtm));

    let quit_item = make_menu_item(mtm, "Quit", Some(sel!(onQuitClicked:)), Some(target_obj));
    menu.addItem(&quit_item);

    status_item.setMenu(Some(&menu));

    // Register global + local `KeyDown` monitors for the configured toggle hotkey.
    let hotkey = config.hotkey;
    let global_block = RcBlock::new(move |event: NonNull<NSEvent>| {
        // SAFETY: `event` is a valid `NSEvent` reference delivered by AppKit's global monitor.
        let ev = unsafe { event.as_ref() };
        if ev.r#type() != NSEventType::KeyDown {
            return;
        }
        let mods = HudModifiers::from_ns_flags(ev.modifierFlags());
        if hotkey.matches_event(ev.keyCode(), mods, ev.isARepeat(), is_synthetic_event(ev))
            && let Some(mtm) = MainThreadMarker::new()
        {
            toggle_hud_on_main(mtm);
        }
    });
    let global_monitor =
        NSEvent::addGlobalMonitorForEventsMatchingMask_handler(NSEventMask::KeyDown, &global_block);

    let local_block = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
        // SAFETY: `event` is a valid `NSEvent` reference delivered by AppKit's local monitor.
        let ev = unsafe { event.as_ref() };
        if ev.r#type() != NSEventType::KeyDown {
            return event.as_ptr();
        }
        let mods = HudModifiers::from_ns_flags(ev.modifierFlags());
        let repeat = ev.isARepeat();
        let synthetic = is_synthetic_event(ev);
        if hotkey.matches_event(ev.keyCode(), mods, repeat, synthetic) {
            if let Some(mtm) = MainThreadMarker::new() {
                toggle_hud_on_main(mtm);
            }
            return ptr::null_mut();
        }
        if is_bare_escape_key(ev.keyCode(), mods, repeat, synthetic)
            && is_hud_visible_on_main()
            && let Some(mtm) = MainThreadMarker::new()
        {
            hide_hud_on_main(mtm, true);
            return ptr::null_mut();
        }
        event.as_ptr()
    });
    // SAFETY: `local_block` returns either the original valid `NSEvent` pointer or `null` to
    // consume the handled shortcut, matching AppKit's local monitor contract.
    let local_monitor = unsafe {
        NSEvent::addLocalMonitorForEventsMatchingMask_handler(NSEventMask::KeyDown, &local_block)
    };

    let start_visible = config.start_visible;
    let mut state = HudState {
        config,
        command_tx,
        panel,
        backdrop,
        status_label,
        thread_badge,
        reset_button,
        stop_button,
        input_field,
        response_scroll,
        response_view,
        status_item,
        _menu: menu,
        menu_status_item,
        _target: target,
        global_monitor,
        local_monitor,
        previous_app: None,
        status: initial_status,
        response_text: String::new(),
        visible: false,
        toast_only_visible: false,
        active_toast_gen: 0,
    };
    layout_hud_subviews(&mut state, initial_frame.width, initial_frame.height);

    HUD_STATE.with(|slot| {
        *slot.borrow_mut() = Some(state);
    });

    tracing::info!(
        shortcut = %hotkey.display_shortcut(),
        "installed macOS Copilot menu bar and floating HUD"
    );

    if start_visible {
        show_hud_on_main(mtm);
    }
}

/// Start the macOS AppKit runloop on the process main thread with the Copilot Menu-Bar item,
/// global hotkey monitor, and floating Spotlight-style HUD installed.
///
/// Must be called on the main thread (typically after spawning a background Tokio runtime holding
/// a [`HudHandle`] and the matching `mpsc::Receiver<HudCommand>`).
pub fn run_hud_main_loop(config: HudConfig, command_tx: mpsc::Sender<HudCommand>) -> ! {
    let mtm = MainThreadMarker::new().expect("run_hud_main_loop must run on the main thread");
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    install_edit_menu_if_missing(mtm, &app);

    install_hud_on_main(mtm, config, command_tx);

    app.run();
    std::process::exit(0);
}

/// Install a minimal main menu with a standard Edit submenu so `⌘C`, `⌘V`, `⌘X`, `⌘A`, `⌘Z`, and
/// `⇧⌘Z` route through the responder chain inside `input_field` and `response_view`.
fn install_edit_menu_if_missing(mtm: MainThreadMarker, app: &NSApplication) {
    if app.mainMenu().is_some() {
        return;
    }
    let main_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("MainMenu"));

    let app_item = make_menu_item_with_key(mtm, "", None, None, "");
    let app_submenu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("Copilot"));
    app_item.setSubmenu(Some(&app_submenu));
    main_menu.addItem(&app_item);

    let edit_item = make_menu_item_with_key(mtm, "Edit", None, None, "");
    let edit_submenu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("Edit"));
    edit_submenu.addItem(&make_menu_item_with_key(
        mtm,
        "Undo",
        Some(sel!(undo:)),
        None,
        "z",
    ));
    edit_submenu.addItem(&make_menu_item_with_key(
        mtm,
        "Redo",
        Some(sel!(redo:)),
        None,
        "Z",
    ));
    edit_submenu.addItem(&NSMenuItem::separatorItem(mtm));
    edit_submenu.addItem(&make_menu_item_with_key(
        mtm,
        "Cut",
        Some(sel!(cut:)),
        None,
        "x",
    ));
    edit_submenu.addItem(&make_menu_item_with_key(
        mtm,
        "Copy",
        Some(sel!(copy:)),
        None,
        "c",
    ));
    edit_submenu.addItem(&make_menu_item_with_key(
        mtm,
        "Paste",
        Some(sel!(paste:)),
        None,
        "v",
    ));
    edit_submenu.addItem(&make_menu_item_with_key(
        mtm,
        "Select All",
        Some(sel!(selectAll:)),
        None,
        "a",
    ));
    edit_item.setSubmenu(Some(&edit_submenu));
    main_menu.addItem(&edit_item);

    app.setMainMenu(Some(&main_menu));
}

fn make_menu_item(
    mtm: MainThreadMarker,
    title: &str,
    action: Option<Sel>,
    target: Option<&AnyObject>,
) -> Retained<NSMenuItem> {
    make_menu_item_with_key(mtm, title, action, target, "")
}

fn make_menu_item_with_key(
    mtm: MainThreadMarker,
    title: &str,
    action: Option<Sel>,
    target: Option<&AnyObject>,
    key_equiv: &str,
) -> Retained<NSMenuItem> {
    let ns_title = NSString::from_str(title);
    let ns_key = NSString::from_str(key_equiv);
    // SAFETY: `action` is either `None`, a standard responder-chain selector (when `target` is
    // `None`), or a valid selector implemented by `HudActionTarget` (retained in `HudState`).
    let item = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            &ns_title,
            action,
            &ns_key,
        )
    };
    if let Some(target_obj) = target {
        // SAFETY: `target_obj` is `HudActionTarget`, retained in `HudState` for the menu lifetime.
        unsafe { item.setTarget(Some(target_obj)) };
    }
    item
}

fn current_hud_frame_on_main(mtm: MainThreadMarker, panel_width: f64, panel_height: f64) -> Rect {
    let screens: Vec<ScreenRectPair> = NSScreen::screens(mtm)
        .iter()
        .map(|s| ScreenRectPair {
            frame: ns_rect_to_rect(s.frame()),
            visible_frame: ns_rect_to_rect(s.visibleFrame()),
        })
        .collect();
    let fallback_visible = NSScreen::mainScreen(mtm).map(|s| ns_rect_to_rect(s.visibleFrame()));
    let mouse_ns = NSEvent::mouseLocation();
    let mouse = Point {
        x: mouse_ns.x,
        y: mouse_ns.y,
    };
    compute_hud_frame_appkit(&screens, mouse, fallback_visible, panel_width, panel_height)
}

fn layout_hud_subviews(st: &mut HudState, width: f64, height: f64) {
    let has_response = !st.response_text.trim().is_empty();
    st.backdrop.set_has_response(has_response);
    st.backdrop.setFrame(NSRect::new(
        NSPoint::new(0.0, 0.0),
        NSSize::new(width, height),
    ));

    let stop_x = width - H_PADDING - STOP_BTN_WIDTH;
    let reset_x = stop_x - BTN_GAP - RESET_BTN_WIDTH;
    st.stop_button.setFrame(NSRect::new(
        NSPoint::new(stop_x, TOP_BAR_Y),
        NSSize::new(STOP_BTN_WIDTH, TOP_BAR_HEIGHT),
    ));
    st.reset_button.setFrame(NSRect::new(
        NSPoint::new(reset_x, TOP_BAR_Y),
        NSSize::new(RESET_BTN_WIDTH, TOP_BAR_HEIGHT),
    ));

    let badge_text = format_tracked_threads_badge(st.status.tracked_threads);
    let status_right_edge = if let Some(badge) = badge_text {
        let badge_x = reset_x - BTN_GAP - BADGE_WIDTH;
        st.thread_badge.setStringValue(&NSString::from_str(&badge));
        st.thread_badge.setFrame(NSRect::new(
            NSPoint::new(badge_x, TOP_BAR_Y + 4.0),
            NSSize::new(BADGE_WIDTH, 16.0),
        ));
        st.thread_badge.setHidden(false);
        badge_x - 8.0
    } else {
        st.thread_badge.setHidden(true);
        reset_x - 8.0
    };

    let status_width = (status_right_edge - H_PADDING).max(120.0);
    st.status_label.setFrame(NSRect::new(
        NSPoint::new(H_PADDING, TOP_BAR_Y + 4.0),
        NSSize::new(status_width, 17.0),
    ));

    st.input_field.setFrame(NSRect::new(
        NSPoint::new(H_PADDING + 10.0, INPUT_WELL_Y + 7.0),
        NSSize::new((width - H_PADDING * 2.0 - 20.0).max(120.0), 22.0),
    ));

    let scroll_w = (width - H_PADDING * 2.0).max(120.0);
    let scroll_h = (height - RESPONSE_TOP_Y - BOTTOM_PADDING).max(24.0);
    st.response_scroll.setFrame(NSRect::new(
        NSPoint::new(H_PADDING, RESPONSE_TOP_Y),
        NSSize::new(scroll_w, scroll_h),
    ));
    st.response_view.setMinSize(NSSize::new(0.0, scroll_h));
    st.response_view.setMaxSize(NSSize::new(scroll_w, f64::MAX));
    let current_doc_h = st.response_view.frame().size.height.max(scroll_h);
    st.response_view
        .setFrameSize(NSSize::new(scroll_w, current_doc_h));
    // SAFETY: `response_view` retains its text container for its entire lifetime.
    if let Some(container) = unsafe { st.response_view.textContainer() } {
        container.setContainerSize(NSSize::new(scroll_w, f64::MAX));
    }
    // Re-fit vertically so multi-line replies longer than `scroll_h` remain scrollable.
    st.response_view.sizeToFit();
}

fn refresh_hud_visuals_on_main(mtm: MainThreadMarker, st: &mut HudState) {
    let header = format_hud_status_header(&st.status, &st.config.ready_hint);
    st.status_label.setStringValue(&NSString::from_str(&header));

    let menu_line = format_menu_status_line(&st.status);
    st.menu_status_item
        .setTitle(&NSString::from_str(&menu_line));

    let display_body = if st.response_text.trim().is_empty() {
        "Ready. Type a command and press Enter, or Esc to hide."
    } else {
        st.response_text.as_str()
    };
    st.response_view
        .setString(&NSString::from_str(display_body));
    let body_color = if st.response_text.trim().is_empty() {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.55, 0.59, 0.66, 1.0)
    } else {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.90, 0.92, 0.96, 1.0)
    };
    st.response_view.setTextColor(Some(&body_color));

    let target_w = st
        .config
        .panel_width
        .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
    let target_h = hud_panel_height_for_text(&st.response_text, target_w);

    if st.visible {
        // Keep the top edge anchored in place while adapting height smoothly downward, clamped
        // within the active display's vertical margins.
        let cur = ns_rect_to_rect(st.panel.frame());
        let top_edge = cur.y + cur.height;
        let min_y = visible_bottom_floor_for_panel_on_main(mtm, cur);
        let new_y = (top_edge - target_h).max(min_y);
        let new_frame = Rect {
            x: cur.x,
            y: new_y,
            width: cur.width,
            height: target_h,
        };
        st.panel.setFrame_display(rect_to_ns_rect(new_frame), true);
        layout_hud_subviews(st, new_frame.width, new_frame.height);
    } else {
        let frame = current_hud_frame_on_main(mtm, target_w, target_h);
        st.panel.setFrame_display(rect_to_ns_rect(frame), false);
        layout_hud_subviews(st, frame.width, frame.height);
    }
}

fn is_hud_visible_on_main() -> bool {
    HUD_STATE.with(|slot| slot.borrow().as_ref().is_some_and(|st| st.visible))
}

fn toggle_hud_on_main(mtm: MainThreadMarker) {
    let should_hide = HUD_STATE.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|st| st.visible && !st.toast_only_visible)
    });
    if should_hide {
        hide_hud_on_main(mtm, true);
    } else {
        show_hud_on_main(mtm);
    }
}

fn show_hud_on_main(mtm: MainThreadMarker) {
    cancel_toast_auto_hide();
    let app = NSApplication::sharedApplication(mtm);
    let own_pid = i32::try_from(std::process::id()).unwrap_or(-1);
    let frontmost = NSWorkspace::sharedWorkspace()
        .frontmostApplication()
        .filter(|running| running.processIdentifier() != own_pid);

    // Mutate state and clone retained AppKit handles before dropping `HUD_STATE`'s `RefCell`
    // borrow, because `makeKeyAndOrderFront` / `activate` can synchronously invoke
    // `NSWindowDelegate` callbacks (`windowDidBecomeKey:`).
    let handles = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        if let Some(prev) = frontmost {
            st.previous_app = Some(prev);
        }
        let target_w = st
            .config
            .panel_width
            .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
        let target_h = hud_panel_height_for_text(&st.response_text, target_w);
        let frame = current_hud_frame_on_main(mtm, target_w, target_h);
        st.panel.setFrame_display(rect_to_ns_rect(frame), false);
        layout_hud_subviews(st, frame.width, frame.height);
        st.visible = true;
        st.toast_only_visible = false;
        Some((st.panel.clone(), st.input_field.clone()))
    });

    if let Some((panel, input_field)) = handles {
        // Activate our Accessory app cleanly (no Dock icon, no menu bar takeover) so the HUD
        // input box receives keyboard input immediately from any frontmost app.
        #[allow(deprecated)]
        app.activateIgnoringOtherApps(true);
        panel.makeKeyAndOrderFront(None);
        panel.makeFirstResponder(Some(&input_field));
        publish_hud_panel_window_id(&panel);
    }
}

fn hide_hud_on_main(mtm: MainThreadMarker, restore_previous_app: bool) {
    cancel_toast_auto_hide();
    // Release `HUD_STATE`'s `RefCell` borrow before calling `orderOut(None)`, because AppKit
    // synchronously dispatches `windowDidResignKey:` while ordering out a key panel.
    let detached = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        st.visible = false;
        st.toast_only_visible = false;
        Some((st.panel.clone(), st.previous_app.take()))
    });

    let Some((panel, prev_app)) = detached else {
        clear_hud_panel_window_id();
        return;
    };
    panel.orderOut(None);
    clear_hud_panel_window_id();

    if restore_previous_app
        && let Some(prev) = prev_app
        && !prev.isTerminated()
    {
        let app = NSApplication::sharedApplication(mtm);
        app.yieldActivationToApplication(&prev);
        prev.activateWithOptions(NSApplicationActivationOptions::empty());
    }
}

fn visible_bottom_floor_for_panel_on_main(mtm: MainThreadMarker, panel_rect: Rect) -> f64 {
    let center = Point {
        x: panel_rect.x + panel_rect.width * 0.5,
        y: panel_rect.y + panel_rect.height * 0.5,
    };
    let visible = NSScreen::screens(mtm)
        .iter()
        .map(|s| ScreenRectPair {
            frame: ns_rect_to_rect(s.frame()),
            visible_frame: ns_rect_to_rect(s.visibleFrame()),
        })
        .find(|s| rect_contains_inclusive(s.frame, center))
        .map(|s| s.visible_frame)
        .or_else(|| NSScreen::mainScreen(mtm).map(|s| ns_rect_to_rect(s.visibleFrame())));
    visible.map_or(SCREEN_MARGIN, |v| v.y + SCREEN_MARGIN)
}

fn promote_toast_to_interactive_on_main() {
    let promoted = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return false;
        };
        if st.toast_only_visible {
            st.toast_only_visible = false;
            true
        } else {
            false
        }
    });
    if promoted {
        cancel_toast_auto_hide();
    }
}

fn on_window_resigned_key_on_main(mtm: MainThreadMarker) {
    let should_hide = HUD_STATE.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|st| st.visible && !st.toast_only_visible)
    });
    if should_hide {
        hide_hud_on_main(mtm, false);
    }
}

fn submit_input_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let raw = st.input_field.stringValue().to_string();
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        st.input_field.setStringValue(&NSString::from_str(""));
        st.status.working = true;
        st.status.phase_label = Some("Working...".to_string());
        let _ = st.command_tx.send(HudCommand::Submit(trimmed));
        refresh_hud_visuals_on_main(mtm, st);
    });
}

fn apply_local_reset_feedback_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.status.working = false;
        st.status.phase_label = None;
        st.status.token_count = 0;
        st.response_text.clear();
        st.input_field.setStringValue(&NSString::from_str(""));
        refresh_hud_visuals_on_main(mtm, st);
    });
}

fn apply_local_stop_feedback_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.status.working = false;
        st.status.phase_label = Some("Stopped".to_string());
        refresh_hud_visuals_on_main(mtm, st);
    });
}

fn apply_status_update_on_main(mtm: MainThreadMarker, mut update: HudStatusUpdate) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if let Some(reply) = update.reply_text.take() {
            st.response_text = sanitize_multiline_reply(&reply);
        }
        st.status = update;
        refresh_hud_visuals_on_main(mtm, st);
    });
}

fn show_toast_on_main(mtm: MainThreadMarker, title: &str, body: &str) {
    let formatted = format_toast_text(title, body);
    if formatted.is_empty() {
        return;
    }
    let next_gen = TOAST_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    let panel_to_order_front = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        st.response_text = formatted;
        let was_interactive = st.visible && !st.toast_only_visible;
        if !was_interactive {
            let target_w = st
                .config
                .panel_width
                .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
            let target_h = hud_panel_height_for_text(&st.response_text, target_w);
            let frame = current_hud_frame_on_main(mtm, target_w, target_h);
            st.panel.setFrame_display(rect_to_ns_rect(frame), false);
            st.visible = true;
            st.toast_only_visible = true;
            st.active_toast_gen = next_gen;
            refresh_hud_visuals_on_main(mtm, st);
            Some(st.panel.clone())
        } else {
            refresh_hud_visuals_on_main(mtm, st);
            None
        }
    });
    if let Some(panel) = panel_to_order_front {
        // Non-activating order-front outside `HUD_STATE` borrow so async T3 completion toasts
        // never steal keyboard focus or risk re-entrant `RefCell` borrows.
        panel.orderFrontRegardless();
        publish_hud_panel_window_id(&panel);
        schedule_toast_auto_hide(next_gen, TOAST_AUTO_HIDE_DURATION);
    }
}

fn auto_hide_toast_if_matching_on_main(mtm: MainThreadMarker, generation: u64) {
    let should_hide = HUD_STATE.with(|slot| {
        slot.borrow().as_ref().is_some_and(|st| {
            st.visible && st.toast_only_visible && st.active_toast_gen == generation
        })
    });
    if should_hide {
        hide_hud_on_main(mtm, false);
    }
}

fn teardown_hud_on_main(_mtm: MainThreadMarker) {
    cancel_toast_auto_hide();
    // Take `HudState` out of the `RefCell` before calling AppKit teardown methods so any
    // synchronous delegate notification (`windowDidResignKey:`) sees `None` cleanly.
    let taken = HUD_STATE.with(|slot| slot.borrow_mut().take());
    if let Some(st) = taken {
        if let Some(ref mon) = st.global_monitor {
            // SAFETY: `mon` was returned by `addGlobalMonitorForEventsMatchingMask_handler`.
            unsafe { NSEvent::removeMonitor(mon) };
        }
        if let Some(ref mon) = st.local_monitor {
            // SAFETY: `mon` was returned by `addLocalMonitorForEventsMatchingMask_handler`.
            unsafe { NSEvent::removeMonitor(mon) };
        }
        st.panel.setDelegate(None);
        // SAFETY: Clearing weak/unretained delegate and control targets before dropping `_target`.
        unsafe {
            st.input_field.setDelegate(None);
            st.reset_button.setTarget(None);
            st.stop_button.setTarget(None);
        }
        st.status_item.setMenu(None);
        st.panel.orderOut(None);
        NSStatusBar::systemStatusBar().removeStatusItem(&st.status_item);
    }
    clear_hud_panel_window_id();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_frame_centers_in_upper_third_of_mouse_display_across_multi_monitor() {
        let primary = ScreenRectPair {
            frame: Rect {
                x: 0.0,
                y: 0.0,
                width: 1512.0,
                height: 982.0,
            },
            visible_frame: Rect {
                x: 0.0,
                y: 70.0, // Dock at bottom
                width: 1512.0,
                height: 874.0, // Menu bar / notch at top
            },
        };
        let secondary_left = ScreenRectPair {
            frame: Rect {
                x: -2560.0,
                y: 0.0,
                width: 2560.0,
                height: 1440.0,
            },
            visible_frame: Rect {
                x: -2560.0,
                y: 0.0,
                width: 2560.0,
                height: 1415.0,
            },
        };
        let screens = [primary, secondary_left];

        // Mouse on primary screen (even in the menu bar area outside visible_frame).
        let primary_rect = compute_hud_frame_appkit(
            &screens,
            Point { x: 600.0, y: 970.0 },
            Some(primary.visible_frame),
            640.0,
            160.0,
        );
        assert!((primary_rect.width - 640.0).abs() < 1e-6);
        assert!((primary_rect.height - 160.0).abs() < 1e-6);
        let expected_x = (1512.0 - 640.0) * 0.5;
        assert!((primary_rect.x - expected_x).abs() < 1e-6);
        // Center Y must sit inside the upper third of visible_frame (AppKit Y increases upward).
        let primary_center_y = primary_rect.y + primary_rect.height * 0.5;
        let primary_top = primary.visible_frame.y + primary.visible_frame.height;
        let primary_upper_third_floor =
            primary.visible_frame.y + primary.visible_frame.height * (2.0 / 3.0);
        assert!(primary_center_y > primary_upper_third_floor && primary_center_y < primary_top);

        // Mouse on secondary left monitor with negative X origin.
        let secondary_rect = compute_hud_frame_appkit(
            &screens,
            Point {
                x: -1200.0,
                y: 700.0,
            },
            Some(primary.visible_frame),
            640.0,
            180.0,
        );
        let expected_sec_x = -2560.0 + (2560.0 - 640.0) * 0.5;
        assert!((secondary_rect.x - expected_sec_x).abs() < 1e-6);
        assert!(secondary_rect.y >= secondary_left.visible_frame.y + SCREEN_MARGIN);
        let sec_center_y = secondary_rect.y + secondary_rect.height * 0.5;
        let sec_upper_third_floor =
            secondary_left.visible_frame.y + secondary_left.visible_frame.height * (2.0 / 3.0);
        assert!(sec_center_y > sec_upper_third_floor);

        // Mouse outside all screens falls back to mainScreen visible_frame.
        let fallback_rect = compute_hud_frame_appkit(
            &screens,
            Point {
                x: 9999.0,
                y: 9999.0,
            },
            Some(secondary_left.visible_frame),
            640.0,
            130.0,
        );
        assert!((fallback_rect.x - expected_sec_x).abs() < 1e-6);

        // Tiny display clamps width and height safely within visible_frame margins.
        let tiny = ScreenRectPair {
            frame: Rect {
                x: 0.0,
                y: 0.0,
                width: 500.0,
                height: 300.0,
            },
            visible_frame: Rect {
                x: 0.0,
                y: 0.0,
                width: 500.0,
                height: 280.0,
            },
        };
        let clamped =
            compute_hud_frame_appkit(&[tiny], Point { x: 100.0, y: 100.0 }, None, 640.0, 240.0);
        assert!(clamped.width <= 500.0 - SCREEN_MARGIN * 2.0 + 1e-6);
        assert!(clamped.x >= SCREEN_MARGIN - 1e-6);
        assert!(clamped.y >= SCREEN_MARGIN - 1e-6);
        assert!(clamped.y + clamped.height <= 280.0 - SCREEN_MARGIN + 1e-6);
    }

    #[test]
    fn hotkey_matching_enforces_modifiers_and_ignores_repeats_and_synthetic() {
        let default_key = HudHotkey::default();
        assert_eq!(default_key.display_shortcut(), "⌥Space");

        let opt_only = HudModifiers {
            option: true,
            ..Default::default()
        };
        assert!(default_key.matches_event(KEY_CODE_SPACE, opt_only, false, false));

        // Synthetic agent key events stamped with SYNTHETIC_MARK must never toggle the HUD.
        assert!(!default_key.matches_event(KEY_CODE_SPACE, opt_only, false, true));
        // Key repeats must not flicker-toggle the HUD.
        assert!(!default_key.matches_event(KEY_CODE_SPACE, opt_only, true, false));
        // Missing or extra modifiers must not match.
        assert!(!default_key.matches_event(KEY_CODE_SPACE, HudModifiers::default(), false, false));
        assert!(!default_key.matches_event(
            KEY_CODE_SPACE,
            HudModifiers {
                option: true,
                command: true,
                ..Default::default()
            },
            false,
            false
        ));
        assert!(!default_key.matches_event(
            KEY_CODE_SPACE,
            HudModifiers {
                option: true,
                shift: true,
                ..Default::default()
            },
            false,
            false
        ));
        // Wrong key code must not match.
        assert!(!default_key.matches_event(36, opt_only, false, false));

        // Configurable multi-modifier shortcut works identically.
        let custom = HudHotkey {
            key_code: KEY_CODE_SPACE,
            command: true,
            option: false,
            control: false,
            shift: true,
        };
        assert_eq!(custom.display_shortcut(), "⇧⌘Space");
        assert!(custom.matches_event(
            KEY_CODE_SPACE,
            HudModifiers {
                command: true,
                shift: true,
                ..Default::default()
            },
            false,
            false
        ));
        assert!(!custom.matches_event(KEY_CODE_SPACE, opt_only, false, false));

        // Bare Esc helper ignores modified, repeated, and synthetic Esc.
        assert!(is_bare_escape_key(
            KEY_CODE_ESCAPE,
            HudModifiers::default(),
            false,
            false
        ));
        assert!(!is_bare_escape_key(KEY_CODE_ESCAPE, opt_only, false, false));
        assert!(!is_bare_escape_key(
            KEY_CODE_ESCAPE,
            HudModifiers::default(),
            true,
            false
        ));
        assert!(!is_bare_escape_key(
            KEY_CODE_ESCAPE,
            HudModifiers::default(),
            false,
            true
        ));
    }

    #[test]
    fn status_header_menu_line_and_adaptive_height_format_cleanly() {
        let idle = HudStatusUpdate::default();
        assert_eq!(
            format_hud_status_header(&idle, "Air/Pro ready"),
            "Idle · 0 tokens · Air/Pro ready"
        );
        assert_eq!(format_menu_status_line(&idle), "Idle · 0 tokens");
        assert_eq!(format_tracked_threads_badge(0), None);
        assert_eq!(format_tracked_threads_badge(1).as_deref(), Some("1 thread"));
        assert_eq!(
            format_tracked_threads_badge(3).as_deref(),
            Some("3 threads")
        );

        let working = HudStatusUpdate {
            working: true,
            phase_label: None,
            rung_hint: Some("Gemini 4 Neon".to_string()),
            token_count: 1_250,
            tracked_threads: 2,
            reply_text: Some("Checking build on Pro...".to_string()),
        };
        assert_eq!(
            format_hud_status_header(&working, "Air/Pro ready"),
            "Working... · 1.2k tokens · Gemini 4 Neon"
        );
        assert_eq!(
            format_menu_status_line(&working),
            "Working... · 1.2k tokens · Tracking 2 threads"
        );

        // Control chars & newlines in phase/rung are sanitized out of single-line headers.
        let noisy = HudStatusUpdate {
            working: true,
            phase_label: Some("Escalating\n\u{202E}now".to_string()),
            rung_hint: Some("T3\tPro".to_string()),
            token_count: 1_500_000,
            tracked_threads: 1,
            reply_text: None,
        };
        let header = format_hud_status_header(&noisy, "");
        assert!(!header.contains('\n'));
        assert!(!header.contains('\u{202E}'));
        assert!(header.contains("1.50M tokens"));

        // Adaptive panel height grows monotonically within [130, 240].
        let empty_h = hud_panel_height_for_text("", 640.0);
        let short_h = hud_panel_height_for_text("Done on Pro.", 640.0);
        let multi_h = hud_panel_height_for_text(
            "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6\nLine 7",
            640.0,
        );
        assert!((empty_h - MIN_PANEL_HEIGHT).abs() < 1e-6);
        assert!(short_h > empty_h);
        assert!(multi_h >= short_h);
        assert!(multi_h <= MAX_PANEL_HEIGHT);

        // Toast formatting joins sanitized title and body cleanly.
        assert_eq!(
            format_toast_text("T3 Thread Finished", "PR #41 checks passed."),
            "T3 Thread Finished\nPR #41 checks passed."
        );
    }

    #[test]
    fn hud_window_id_registers_into_daemon_owned_window_ids() {
        let hook_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hook_hits_clone = Arc::clone(&hook_hits);
        set_exclusion_refresh_hook(move || {
            hook_hits_clone.fetch_add(1, Ordering::Relaxed);
        });

        let wid_events = Arc::new(Mutex::new(Vec::new()));
        let wid_events_clone = Arc::clone(&wid_events);
        set_hud_window_id_hook(move |wid| {
            wid_events_clone.lock().unwrap().push(wid);
        });

        assert_eq!(hud_panel_window_id(), None);
        publish_hud_window_id_raw(98_765);
        assert_eq!(hud_panel_window_id(), Some(98_765));
        assert!(crate::overlay::daemon_owned_window_ids().contains(&98_765));

        // Publishing the same ID again is a no-op and does not fire hooks again.
        publish_hud_window_id_raw(98_765);
        assert_eq!(hook_hits.load(Ordering::Relaxed), 1);

        clear_hud_panel_window_id();
        assert_eq!(hud_panel_window_id(), None);
        assert!(!crate::overlay::daemon_owned_window_ids().contains(&98_765));
        assert_eq!(hook_hits.load(Ordering::Relaxed), 2);
        assert_eq!(*wid_events.lock().unwrap(), vec![Some(98_765), None]);

        // Clearing an already-cleared ID is a no-op and does not fire hooks again.
        clear_hud_panel_window_id();
        assert_eq!(hook_hits.load(Ordering::Relaxed), 2);
        assert_eq!(*wid_events.lock().unwrap(), vec![Some(98_765), None]);

        clear_hud_window_id_hook();
    }
}
