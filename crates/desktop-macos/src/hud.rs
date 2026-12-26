//! Native macOS Menu-Bar item, global hotkey, and floating Spotlight/Raycast-style Copilot HUD.
//!
//! Provides a self-contained AppKit UI surface (`NSStatusBar` + frosted-glass draggable
//! borderless `NSPanel`) driven over `std::sync::mpsc` and [`HudHandle`] so callers (such as
//! `desktop copilot hud` or a co-hosted daemon) can bridge an async Tokio runtime with the macOS
//! main thread without introducing any dependency from `desktop-macos` onto higher-level copilot
//! crates.
//!
//! All HUD panels publish their `CGWindowID` via [`hud_panel_window_id`] and are automatically
//! included in [`crate::overlay::daemon_owned_window_ids`] so ScreenCaptureKit screenshots and
//! warm live streams never capture the HUD itself.

use std::cell::{Cell, RefCell};
use std::collections::hash_map::DefaultHasher;
use std::ffi::OsString;
use std::hash::{Hash, Hasher};
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::process::CommandExt as _;
use std::path::PathBuf;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use block2::RcBlock;
use desktop_proto::{Point, Rect, sanitize_text};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, NSObject, NSObjectProtocol, ProtocolObject, Sel};
use objc2::{AnyThread, DefinedClass, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSAppearance, NSAppearanceCustomization as _, NSAppearanceNameDarkAqua, NSApplication,
    NSApplicationActivationOptions, NSApplicationActivationPolicy, NSBackingStoreType,
    NSBezierPath, NSBorderType, NSButton, NSColor, NSControlSize, NSControlStateValueOff,
    NSControlStateValueOn, NSEvent, NSEventMask, NSEventModifierFlags, NSEventType,
    NSFocusRingType, NSFont, NSFontAttributeName, NSFontDescriptorSymbolicTraits,
    NSFontWeightMedium, NSFontWeightRegular, NSFontWeightSemibold, NSForegroundColorAttributeName,
    NSGraphicsContext, NSLayoutManager, NSLineBreakMode, NSLinkAttributeName, NSMenu, NSMenuItem,
    NSMutableParagraphStyle, NSPanel, NSParagraphStyleAttributeName, NSPasteboard,
    NSPasteboardTypeString, NSProgressIndicator, NSProgressIndicatorStyle, NSRunningApplication,
    NSScreen, NSScrollView, NSStatusBar, NSStatusItem, NSStrikethroughColorAttributeName,
    NSStrikethroughStyleAttributeName, NSTextAlignment, NSTextDelegate, NSTextField, NSTextTab,
    NSTextView, NSTextViewDelegate, NSUnderlineColorAttributeName, NSUnderlineStyle,
    NSUnderlineStyleAttributeName, NSVariableStatusItemLength, NSView, NSVisualEffectBlendingMode,
    NSVisualEffectMaterial, NSVisualEffectState, NSVisualEffectView, NSWindowCollectionBehavior,
    NSWindowDelegate, NSWindowStyleMask, NSWorkspace, NSWorkspaceApplicationKey,
    NSWorkspaceDidActivateApplicationNotification,
};
use objc2_foundation::{
    MainThreadMarker, NSArray, NSAttributedString, NSAttributedStringKey, NSDictionary,
    NSMutableAttributedString, NSNotFound, NSNotification, NSNumber, NSPoint, NSRange, NSRect,
    NSSize, NSString, NSURL,
};

use crate::hud_markdown::{
    InlineSpan, ListMarker, MarkdownBlock, SafeLinkTarget, count_fenced_code_blocks,
    parse_markdown, path_requires_reveal_only, validate_link_url,
};
use crate::ui::is_synthetic_event;

/// macOS virtual key code for Space (`kVK_Space`).
pub const KEY_CODE_SPACE: u16 = 49;
/// macOS virtual key code for Return (`kVK_Return`).
const KEY_CODE_RETURN: u16 = 36;
/// macOS virtual key code for Escape (`kVK_Escape`).
const KEY_CODE_ESCAPE: u16 = 53;
/// macOS virtual key code for Keypad Enter (`kVK_ANSI_KeypadEnter`).
const KEY_CODE_KP_ENTER: u16 = 76;
/// macOS virtual key code for ANSI Period (`kVK_ANSI_Period`, used for `Cmd+.`).
const KEY_CODE_PERIOD: u16 = 47;

/// Canonical model slug for fast Gemini 4 Hydrogen turns.
pub const MODEL_HYDROGEN_SLUG: &str = "gemini-4-hydrogen";
/// Canonical model slug for Gemini Helium turns.
pub const MODEL_HELIUM_SLUG: &str = "gemini-helium";
/// Canonical model slug for deep Gemini 4 Neon turns.
pub const MODEL_NEON_SLUG: &str = "gemini-4-neon";

/// Menu-bar item title for soft session reset (recycles `agy acp`, reloads MCPs & memory).
pub const MENU_RESET_SESSION_LABEL: &str = "Reset Session (Reload MCPs & Memory)";
/// Menu-bar item title for hard self-restart of the Copilot HUD process.
pub const MENU_RESTART_HUD_LABEL: &str = "Restart Copilot HUD";

const DEFAULT_PANEL_WIDTH: f64 = 680.0;
const MIN_PANEL_WIDTH: f64 = 540.0;
const MAX_PANEL_WIDTH: f64 = 960.0;

/// Single-row Spotlight/Raycast frosted command bar height when idle and empty.
const COLLAPSED_PANEL_HEIGHT: f64 = 60.0;
const COMMAND_BAR_HEIGHT: f64 = 60.0;
const MIN_INPUT_HEIGHT: f64 = 36.0;
const MAX_INPUT_HEIGHT: f64 = 120.0;
const INPUT_V_MARGIN: f64 = 12.0;
const INPUT_TEXT_INSET_X: f64 = 8.0;
const INPUT_TEXT_INSET_Y: f64 = 7.0;
const INPUT_FONT_SIZE: f64 = 14.5;
const MIN_EXPANDED_HEIGHT: f64 = 176.0;
const MAX_EXPANDED_HEIGHT: f64 = 560.0;
const FOOTER_HEIGHT: f64 = 32.0;
const PERMISSION_BAR_HEIGHT_SINGLE: f64 = 48.0;
const PERMISSION_BAR_HEIGHT_WITH_DETAIL: f64 = 62.0;
const PERMISSION_ALLOW_BTN_WIDTH: f64 = 64.0;
const PERMISSION_DENY_BTN_WIDTH: f64 = 60.0;
const PERMISSION_BTN_HEIGHT: f64 = 26.0;
const PERMISSION_BTN_GAP: f64 = 6.0;

const SCREEN_MARGIN: f64 = 16.0;
/// Fraction down from the top of `visibleFrame` for the HUD panel's top edge, placing the panel
/// squarely in the upper third of the active display.
const UPPER_THIRD_TOP_FRACTION: f64 = 0.16;

const PANEL_CORNER_RADIUS: f64 = 16.0;
const BAR_LEFT_INSET: f64 = 16.0;
const BAR_RIGHT_INSET: f64 = 16.0;
const INPUT_LEFT_X: f64 = 46.0;
const BODY_H_INSET: f64 = 12.0;
const BODY_TEXT_INSET_X: f64 = 10.0;
const BODY_TEXT_INSET_Y: f64 = 10.0;

const STOP_BTN_WIDTH: f64 = 72.0;
const STOP_BTN_HEIGHT: f64 = 26.0;
const BAR_MIC_BTN_WIDTH: f64 = 72.0;
const BAR_TTS_BTN_WIDTH: f64 = 66.0;
const BAR_TTS_BTN_HEIGHT: f64 = 24.0;
/// Dimensions and screen placement for the floating non-activating voice capture pill shown when
/// voice input is active while the main Copilot HUD is hidden.
const VOICE_PILL_WIDTH: f64 = 248.0;
const VOICE_PILL_HEIGHT: f64 = 44.0;
const VOICE_PILL_CORNER_RADIUS: f64 = 22.0;
const VOICE_PILL_TOP_INSET: f64 = 18.0;
/// Window level above normal HUD panels so the active voice pill remains unobstructed.
const VOICE_PILL_WINDOW_LEVEL: isize = HUD_WINDOW_LEVEL + 1;
/// Animation cadence for the live voice indicator beacon & 5-bar waveform (active only while
/// `stt_phase != Idle`, returning to 0% idle CPU immediately on Idle).
const VOICE_PULSE_INTERVAL: Duration = Duration::from_millis(100);
/// Perceptual RMS threshold above which the indicator promotes from "Listening" to "Speaking".
const VOICE_SPEAKING_RMS_THRESHOLD: f32 = 0.12;
/// Number of 100 ms pulse ticks (500 ms) to hold the "Speaking" label after speech energy drops
/// so natural inter-syllable gaps never flicker between "Speaking" and "Listening".
const VOICE_SPEAKING_HOLD_TICKS: u8 = 5;
/// Tap-vs-hold threshold for hybrid voice activation (`< 350 ms` = tap-to-toggle, `>= 350 ms` = PTT).
const VOICE_TAP_THRESHOLD: Duration = Duration::from_millis(350);
/// Maximum hold time for the first modifier tap of a double-tap gesture (e.g. `⌥⌥`).
const VOICE_DOUBLE_TAP_MAX_FIRST_HOLD: Duration = Duration::from_millis(300);
/// Maximum gap between first modifier release and second modifier press for a double-tap gesture.
const VOICE_DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(380);
/// Maximum hold time for a single clean bare modifier tap while actively capturing to trigger
/// manual early-send (immediately ending and flushing the utterance without waiting for VAD).
const VOICE_EARLY_SEND_MAX_HOLD: Duration = Duration::from_millis(600);
const MIN_SHORTCUT_HINT_WIDTH: f64 = 46.0;
const MAX_SHORTCUT_HINT_WIDTH: f64 = 128.0;
const FOOTER_BTN_HEIGHT: f64 = 22.0;
const FOOTER_BTN_GAP: f64 = 4.0;
const FOOTER_RESET_WIDTH: f64 = 50.0;
const FOOTER_COPY_WIDTH: f64 = 54.0;
const FOOTER_PIN_WIDTH: f64 = 56.0;
const FOOTER_MODEL_WIDTH: f64 = 82.0;

const MAX_ACTIVITY_LINES: usize = 12;
const MAX_ACTIVITY_LINE_CHARS: usize = 160;
const MAX_REPLY_LINES: usize = 200;
const MAX_REPLY_CHARS: usize = 16_000;
const MAX_TRANSCRIPT_TURNS: usize = 8;

/// Smoked dark frosted-glass backing painted over `NSVisualEffectView` (`HUDWindow`, `DarkAqua`).
///
/// Leaves ~24% live behind-window blur visible while guaranteeing WCAG AA/AAA text and control
/// contrast even when floating directly over pure white slides (PowerPoint, Helium, light pages).
pub(crate) const HUD_SURFACE_SCRIM_RGBA: (f64, f64, f64, f64) = (0.07, 0.08, 0.11, 0.76);
/// Crisp 1pt dark outer border so the rounded card edge separates cleanly from bright white backgrounds.
const HUD_OUTER_BORDER_RGBA: (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.48);
/// Subtle 1pt inner specular bevel so the glass card stays defined over dark windows and desktops.
const HUD_INNER_RIM_RGBA: (f64, f64, f64, f64) = (1.0, 1.0, 1.0, 0.16);
/// Internal hairline divider color between the command bar, body, and footer.
const HUD_DIVIDER_RGBA: (f64, f64, f64, f64) = (1.0, 1.0, 1.0, 0.13);

pub(crate) const HUD_PRIMARY_TEXT_RGBA: (f64, f64, f64, f64) = (0.97, 0.98, 1.0, 0.98);
pub(crate) const HUD_CONTROL_TEXT_RGBA: (f64, f64, f64, f64) = (0.90, 0.93, 0.98, 0.96);
pub(crate) const HUD_SECONDARY_TEXT_RGBA: (f64, f64, f64, f64) = (0.84, 0.88, 0.95, 0.92);
pub(crate) const HUD_PLACEHOLDER_RGBA: (f64, f64, f64, f64) = (0.88, 0.91, 0.97, 0.78);
pub(crate) const HUD_SHORTCUT_HINT_RGBA: (f64, f64, f64, f64) = (0.88, 0.91, 0.97, 0.78);
pub(crate) const HUD_USER_LABEL_RGBA: (f64, f64, f64, f64) = (0.70, 0.90, 1.0, 0.98);
pub(crate) const HUD_USER_LABEL_MUTED_RGBA: (f64, f64, f64, f64) = (0.70, 0.90, 1.0, 0.88);
pub(crate) const HUD_ARCHIVED_PROMPT_RGBA: (f64, f64, f64, f64) = (0.90, 0.93, 0.98, 0.88);
pub(crate) const HUD_ARCHIVED_REPLY_RGBA: (f64, f64, f64, f64) = (0.84, 0.88, 0.95, 0.90);
pub(crate) const HUD_EARLIER_LABEL_RGBA: (f64, f64, f64, f64) = (0.84, 0.88, 0.95, 0.82);
pub(crate) const HUD_NOTICE_RGBA: (f64, f64, f64, f64) = (0.86, 0.90, 0.97, 0.94);
pub(crate) const HUD_ACTIVITY_SUCCESS_RGBA: (f64, f64, f64, f64) = (0.58, 0.96, 0.74, 0.98);
pub(crate) const HUD_ACTIVITY_ERROR_RGBA: (f64, f64, f64, f64) = (1.0, 0.74, 0.64, 0.98);
pub(crate) const HUD_ACTIVITY_ACTIVE_RGBA: (f64, f64, f64, f64) = (0.70, 0.90, 1.0, 0.98);
pub(crate) const HUD_STOP_DENY_TEXT_RGBA: (f64, f64, f64, f64) = (1.0, 0.84, 0.85, 1.0);
pub(crate) const HUD_VOICE_LISTENING_TEXT_RGBA: (f64, f64, f64, f64) = (1.0, 1.0, 1.0, 1.0);
pub(crate) const HUD_VOICE_PILL_BG_RGBA: (f64, f64, f64, f64) = (0.06, 0.07, 0.10, 0.92);
pub(crate) const HUD_VOICE_PLACEHOLDER_RGBA: (f64, f64, f64, f64) = (1.0, 0.88, 0.90, 0.96);
const HUD_VOICE_BORDER_CRIMSON_RGBA: (f64, f64, f64, f64) = (1.0, 0.30, 0.36, 0.92);
const HUD_VOICE_BORDER_BLUE_RGBA: (f64, f64, f64, f64) = (0.38, 0.76, 1.0, 0.88);
pub(crate) const HUD_ALLOW_TEXT_RGBA: (f64, f64, f64, f64) = (0.76, 1.0, 0.86, 1.0);
pub(crate) const HUD_PINNED_TEXT_RGBA: (f64, f64, f64, f64) = (0.74, 0.91, 1.0, 1.0);
pub(crate) const HUD_COPIED_TEXT_RGBA: (f64, f64, f64, f64) = (0.74, 0.99, 0.85, 1.0);
pub(crate) const HUD_PERMISSION_STRIP_RGBA: (f64, f64, f64, f64) = (0.88, 0.58, 0.14, 0.18);
pub(crate) const HUD_PERMISSION_TITLE_RGBA: (f64, f64, f64, f64) = (1.0, 0.97, 0.90, 0.98);
pub(crate) const HUD_PERMISSION_DETAIL_RGBA: (f64, f64, f64, f64) = (0.95, 0.91, 0.82, 0.94);
const HUD_BRAND_ICON_RGBA: (f64, f64, f64, f64) = (1.0, 1.0, 1.0, 0.94);
const HUD_CARET_RGBA: (f64, f64, f64, f64) = (1.0, 1.0, 1.0, 0.96);

fn srgb_color((r, g, b, a): (f64, f64, f64, f64)) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(r, g, b, a)
}

/// Status window level (`NSStatusWindowLevel` = 25) so the HUD floats above normal windows.
const HUD_WINDOW_LEVEL: isize = 25;
/// Default duration before a non-blocking background toast auto-hides when the HUD was closed.
const TOAST_AUTO_HIDE_DURATION: Duration = Duration::from_secs(5);
/// Duration to display `"Copied"` confirmation on the footer Copy button before reverting.
const COPY_FEEDBACK_DURATION: Duration = Duration::from_millis(1500);
/// Cadence for updating the live elapsed turn timer while a Copilot turn is active.
const WORKING_TICK_INTERVAL: Duration = Duration::from_secs(1);

/// Active global HUD hotkey interception mechanism on macOS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudHotkeySwallowMode {
    /// Active `CGEventTap` on the main runloop: swallows physical hotkey presses globally
    /// while passing synthetic `desktopd` (`SYNTHETIC_MARK`) keystrokes through untouched.
    EventTap,
    /// Carbon `RegisterEventHotKey` fallback (works without Accessibility TCC; swallows globally).
    Carbon,
    /// Observe-only `NSEvent` monitor fallback.
    ObserveOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HotkeyTapAction {
    PassThrough,
    SwallowOnly,
    SwallowAndToggle,
    SwallowAndVoiceDown,
    SwallowAndDictationDown,
}

/// Pure decision logic for the active `CGEventTap` callback across HUD toggle, optional
/// `KeyCombo` Copilot voice trigger, and optional `KeyCombo` standalone dictation trigger:
/// - Synthetic events stamped with [`SYNTHETIC_MARK`] ALWAYS pass through untouched.
/// - Matching physical key-down events are swallowed and dispatch the matching action (or
///   swallowed without re-triggering on key repeat so holding PTT never leaks characters).
/// - All non-matching keys pass through untouched.
#[must_use]
fn decide_hotkey_tap_action_multi(
    hud_hotkey: HudHotkey,
    voice_combo: Option<HudHotkey>,
    dictation_combo: Option<HudHotkey>,
    key_code: u16,
    cg_flags: u64,
    is_repeat: bool,
    user_data: i64,
) -> HotkeyTapAction {
    if user_data == crate::ffi::SYNTHETIC_MARK {
        return HotkeyTapAction::PassThrough;
    }
    let mods = HudModifiers::from_cg_flags(cg_flags);
    if hud_hotkey.matches_event(key_code, mods, false, false) {
        return if is_repeat {
            HotkeyTapAction::SwallowOnly
        } else {
            HotkeyTapAction::SwallowAndToggle
        };
    }
    if let Some(dk) = dictation_combo
        && dk.matches_event(key_code, mods, false, false)
    {
        return if is_repeat {
            HotkeyTapAction::SwallowOnly
        } else {
            HotkeyTapAction::SwallowAndDictationDown
        };
    }
    if let Some(vk) = voice_combo
        && vk.matches_event(key_code, mods, false, false)
    {
        return if is_repeat {
            HotkeyTapAction::SwallowOnly
        } else {
            HotkeyTapAction::SwallowAndVoiceDown
        };
    }
    HotkeyTapAction::PassThrough
}

#[cfg(test)]
#[must_use]
fn decide_hotkey_tap_action(
    hotkey: HudHotkey,
    key_code: u16,
    cg_flags: u64,
    is_repeat: bool,
    user_data: i64,
) -> HotkeyTapAction {
    decide_hotkey_tap_action_multi(hotkey, None, None, key_code, cg_flags, is_repeat, user_data)
}

/// Configurable global hotkey descriptor for toggling the Copilot HUD.
///
/// Defaults to `Option+Space` (`key_code = 49`, `option = true`), intercepted and swallowed
/// globally via an active `CGEventTap` (preserving `SYNTHETIC_MARK` pass-through) with Carbon
/// `RegisterEventHotKey` and `NSEvent` fallbacks so foreground apps do not receive `\u{00A0}`
/// or emit `NSBeep`.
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

/// Modifier key usable as a bare double-tap global voice trigger (default: `Option` / `Alt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HudModifierKey {
    #[default]
    Option,
    Command,
    Control,
    Shift,
}

impl HudModifierKey {
    /// Compact macOS glyph for single-tap early-send display (e.g. `"⌥"`).
    #[must_use]
    pub const fn single_tap_label(self) -> &'static str {
        match self {
            Self::Option => "⌥",
            Self::Command => "⌘",
            Self::Control => "⌃",
            Self::Shift => "⇧",
        }
    }

    /// Compact macOS glyph for double-tap display (e.g. `"⌥⌥"`).
    #[must_use]
    pub const fn double_tap_label(self) -> &'static str {
        match self {
            Self::Option => "⌥⌥",
            Self::Command => "⌘⌘",
            Self::Control => "⌃⌃",
            Self::Shift => "⇧⇧",
        }
    }
}

/// Global background trigger for local voice input (`[stt].hotkey`).
///
/// Defaults to double-tap Option (`⌥⌥`), which never types a character or causes an
/// unhandled-key `NSBeep` in foreground apps. Also supports standard modifier+key chords.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudVoiceTrigger {
    /// Press and release a single bare modifier twice quickly (e.g. double-tap `Option` / `⌥⌥`).
    DoubleTapModifier(HudModifierKey),
    /// Standard modifier + key combination (e.g. `Option+Shift+Space`).
    KeyCombo(HudHotkey),
}

impl Default for HudVoiceTrigger {
    fn default() -> Self {
        Self::default_voice()
    }
}

impl HudVoiceTrigger {
    /// Default global background voice input trigger for Copilot HUD: double-tap `Option` (`⌥⌥`).
    #[must_use]
    pub const fn default_voice() -> Self {
        Self::DoubleTapModifier(HudModifierKey::Option)
    }

    /// Default global trigger for standalone system-wide dictation: double-tap `Control` (`⌃⌃`),
    /// non-conflicting with Copilot HUD (`⌥Space`) and Copilot Voice (`⌥⌥`).
    #[must_use]
    pub const fn default_dictation() -> Self {
        Self::DoubleTapModifier(HudModifierKey::Control)
    }

    /// Format a compact human-readable macOS shortcut label (e.g. `"⌥⌥"`, `"⌃⌃"`, `"⌥⇧Space"`).
    #[must_use]
    pub fn display_shortcut(&self) -> String {
        match self {
            Self::DoubleTapModifier(mod_key) => mod_key.double_tap_label().to_string(),
            Self::KeyCombo(combo) => combo.display_shortcut(),
        }
    }

    /// Format the compact macOS shortcut label used to stop/send an active capture early
    /// (single bare tap `"⌥"` for double-tap modifier triggers, or the configured key combo).
    #[must_use]
    pub fn stop_display_shortcut(&self) -> String {
        match self {
            Self::DoubleTapModifier(mod_key) => mod_key.single_tap_label().to_string(),
            Self::KeyCombo(combo) => combo.display_shortcut(),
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

    const fn from_cg_flags(flags: u64) -> Self {
        Self {
            command: (flags & crate::ffi::K_CG_EVENT_FLAG_MASK_COMMAND) != 0,
            option: (flags & crate::ffi::K_CG_EVENT_FLAG_MASK_ALTERNATE) != 0,
            control: (flags & crate::ffi::K_CG_EVENT_FLAG_MASK_CONTROL) != 0,
            shift: (flags & crate::ffi::K_CG_EVENT_FLAG_MASK_SHIFT) != 0,
        }
    }

    const fn has_primary_modifiers(self) -> bool {
        self.command || self.option || self.control
    }

    pub(crate) const fn is_set(self, key: HudModifierKey) -> bool {
        match key {
            HudModifierKey::Option => self.option,
            HudModifierKey::Command => self.command,
            HudModifierKey::Control => self.control,
            HudModifierKey::Shift => self.shift,
        }
    }

    pub(crate) const fn only(self, key: HudModifierKey) -> bool {
        match key {
            HudModifierKey::Option => self.option && !self.command && !self.control && !self.shift,
            HudModifierKey::Command => self.command && !self.option && !self.control && !self.shift,
            HudModifierKey::Control => self.control && !self.command && !self.option && !self.shift,
            HudModifierKey::Shift => self.shift && !self.command && !self.option && !self.control,
        }
    }

    pub(crate) const fn any_other_than(self, key: HudModifierKey) -> bool {
        match key {
            HudModifierKey::Option => self.command || self.control || self.shift,
            HudModifierKey::Command => self.option || self.control || self.shift,
            HudModifierKey::Control => self.command || self.option || self.shift,
            HudModifierKey::Shift => self.command || self.option || self.control,
        }
    }
}

impl HudHotkey {
    /// Convert modifier flags to macOS Carbon `RegisterEventHotKey` modifier bitmask.
    #[must_use]
    pub const fn carbon_modifiers(self) -> u32 {
        let mut mask = 0u32;
        if self.command {
            mask |= crate::ffi::K_CARBON_CMD_KEY;
        }
        if self.shift {
            mask |= crate::ffi::K_CARBON_SHIFT_KEY;
        }
        if self.option {
            mask |= crate::ffi::K_CARBON_OPTION_KEY;
        }
        if self.control {
            mask |= crate::ffi::K_CARBON_CONTROL_KEY;
        }
        mask
    }

    /// True if all modifiers required by this hotkey are currently held.
    #[must_use]
    pub(crate) const fn required_modifiers_held(&self, mods: HudModifiers) -> bool {
        (!self.command || mods.command)
            && (!self.option || mods.option)
            && (!self.control || mods.control)
            && (!self.shift || mods.shift)
    }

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
            0 => out.push('A'),
            1 => out.push('S'),
            2 => out.push('D'),
            3 => out.push('F'),
            4 => out.push('H'),
            5 => out.push('G'),
            6 => out.push('Z'),
            7 => out.push('X'),
            8 => out.push('C'),
            9 => out.push('V'),
            11 => out.push('B'),
            12 => out.push('Q'),
            13 => out.push('W'),
            14 => out.push('E'),
            15 => out.push('R'),
            16 => out.push('Y'),
            17 => out.push('T'),
            18 => out.push('1'),
            19 => out.push('2'),
            20 => out.push('3'),
            21 => out.push('4'),
            22 => out.push('6'),
            23 => out.push('5'),
            25 => out.push('9'),
            26 => out.push('7'),
            28 => out.push('8'),
            29 => out.push('0'),
            31 => out.push('O'),
            32 => out.push('U'),
            34 => out.push('I'),
            35 => out.push('P'),
            37 => out.push('L'),
            38 => out.push('J'),
            40 => out.push('K'),
            45 => out.push('N'),
            46 => out.push('M'),
            96 => out.push_str("F5"),
            97 => out.push_str("F6"),
            98 => out.push_str("F7"),
            99 => out.push_str("F3"),
            100 => out.push_str("F8"),
            101 => out.push_str("F9"),
            103 => out.push_str("F11"),
            109 => out.push_str("F10"),
            111 => out.push_str("F12"),
            118 => out.push_str("F4"),
            120 => out.push_str("F2"),
            122 => out.push_str("F1"),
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

/// Live speech-to-text phase rendered in the HUD command bar, floating pill, and menu bar icon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HudSttPhase {
    #[default]
    Idle,
    Loading,
    Listening,
    Transcribing,
}

impl HudSttPhase {
    /// True while voice capture is opening or actively streaming from the microphone.
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Loading | Self::Listening)
    }
}

/// Destination owning the active speech-to-text session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HudSttTarget {
    /// Copilot HUD voice prompt (routes transcript to Copilot conversation).
    #[default]
    Copilot,
    /// Standalone system-wide dictation (inserts transcript directly at cursor in focused app).
    Dictation,
}

/// Activation gesture mode for the global background voice hotkey.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HudVoiceMode {
    /// Short tap (`< 350 ms`) toggles listening until pause or second tap; holding (`>= 350 ms`)
    /// acts as push-to-talk and transcribes on release.
    #[default]
    Hybrid,
    /// Press once to start listening until pause or second press.
    Toggle,
    /// Hold hotkey while speaking; release to finalize and transcribe.
    PushToTalk,
}

/// Configuration for the native macOS Menu-Bar + Floating Copilot HUD.
#[derive(Debug, Clone, PartialEq)]
pub struct HudConfig {
    /// Compact title rendered in the macOS menu bar (e.g. `"◈"` or `"AD"`).
    pub menu_bar_title: String,
    /// Global hotkey to summon/hide the HUD from any application (default: `Option+Space`).
    pub hotkey: HudHotkey,
    /// Optional global background trigger for local voice input (default: double-tap `Option` / `⌥⌥`).
    /// Works even while the HUD is hidden/unfocused without stealing foreground focus.
    pub voice_hotkey: Option<HudVoiceTrigger>,
    /// Gesture mode for `voice_hotkey` (`Hybrid`, `Toggle`, or `PushToTalk`).
    pub voice_mode: HudVoiceMode,
    /// Whether local STT voice input controls are shown in the HUD and menu bar (default: `true`).
    pub stt_enabled: bool,
    /// Optional dedicated global trigger for standalone system-wide dictation (default: double-tap
    /// `Control` / `⌃⌃`), non-conflicting with `hotkey` (`⌥Space`) and `voice_hotkey` (`⌥⌥`).
    pub dictation_hotkey: Option<HudVoiceTrigger>,
    /// Gesture mode for `dictation_hotkey` (`Hybrid`, `Toggle`, or `PushToTalk`).
    pub dictation_mode: HudVoiceMode,
    /// Whether standalone system-wide dictation is enabled (default: `true`).
    pub dictation_enabled: bool,
    /// Preferred floating panel width in logical points (default: `680.0`).
    pub panel_width: f64,
    /// Placeholder text shown inside the command input field.
    pub input_placeholder: String,
    /// Short readiness suffix shown in legacy status summaries (e.g. `"Air/Pro ready"`).
    pub ready_hint: String,
    /// Whether the floating HUD panel starts visible on launch (default: `false`).
    pub start_visible: bool,
    /// Initial Speak / Mute TTS state displayed by the HUD bar toggle (default: `false`).
    pub tts_enabled: bool,
    /// Whether Copilot is running in unsandboxed `sandbox_mode = "bypass"` (shows a subtle
    /// warning badge in the HUD footer & menu bar status line; default: `false`).
    pub sandbox_bypass: bool,
}

impl Default for HudConfig {
    fn default() -> Self {
        Self {
            menu_bar_title: "◈".to_string(),
            hotkey: HudHotkey::default(),
            voice_hotkey: Some(HudVoiceTrigger::default_voice()),
            voice_mode: HudVoiceMode::Hybrid,
            stt_enabled: true,
            dictation_hotkey: Some(HudVoiceTrigger::default_dictation()),
            dictation_mode: HudVoiceMode::Hybrid,
            dictation_enabled: true,
            panel_width: DEFAULT_PANEL_WIDTH,
            input_placeholder: "Ask Copilot…".to_string(),
            ready_hint: "Air/Pro ready".to_string(),
            start_visible: false,
            tts_enabled: false,
            sandbox_bypass: false,
        }
    }
}

/// User-initiated command emitted by the HUD onto an `mpsc::Sender<HudCommand>` channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HudCommand {
    /// User pressed Enter in the HUD input field with non-empty text.
    Submit(String),
    /// User selected a different Copilot model via the HUD model switcher or menu bar
    /// (e.g. `"gemini-4-hydrogen"` or `"gemini-4-neon"`).
    SelectModel(String),
    /// User triggered Reset (HUD button or menu bar item).
    ResetContext,
    /// User toggled local TTS talk-back (`true` = Speak, `false` = Mute).
    SetTtsEnabled(bool),
    /// User pressed `Esc` or triggered instant TTS audio barge-in without necessarily stopping a turn.
    BargeInTts,
    /// User activated Copilot HUD voice input via the Mic pill, menu bar, or Copilot voice hotkey.
    StartVoiceInput { auto_stop_on_pause: bool },
    /// User activated standalone system-wide dictation via the dedicated dictation hotkey or menu bar.
    StartDictation { auto_stop_on_pause: bool },
    /// Hybrid hotkey quick-tap released (`< 350 ms`): upgrade active recording to auto-stop on pause.
    SetVoiceAutoStop(bool),
    /// User released push-to-talk or tapped again to finalize and transcribe active voice capture.
    StopVoiceInput,
    /// User cancelled active voice capture (`Esc` / Option-click) and discarded buffered audio.
    CancelVoiceInput,
    /// User triggered Stop (HUD button or menu bar item).
    StopActiveTurn,
    /// User clicked "Clear History" in the "Recent Dictations" menu-bar submenu.
    ClearDictationHistory,
    /// User triggered hard self-restart of the Copilot HUD from the menu bar.
    ///
    /// Receivers should cleanly drain any active turn/prewarm/overlays, terminate child
    /// `agy acp` processes, and invoke [`HudHandle::shutdown_with`] with an exit code or
    /// `exec` replacement action.
    RestartHud,
    /// User triggered Quit from the menu bar.
    ///
    /// Receivers should shut down gracefully and call [`HudHandle::shutdown`]. If the command
    /// receiver has already been dropped, the HUD tears itself down and terminates automatically.
    Quit,
}

/// Final process action executed on the AppKit main thread after HUD teardown completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HudShutdownAction {
    /// Normal clean exit (`NSApplication::terminate`, exit status 0).
    Terminate,
    /// Exit with a specific status code (for example, non-zero so a LaunchAgent with
    /// `KeepAlive.SuccessfulExit = false` respawns cleanly).
    ExitCode(i32),
    /// Replace the current process image via `exec` after AppKit teardown completes (used
    /// for manual non-LaunchAgent self-restarts), falling back to `fallback_exit_code` if
    /// `exec` fails.
    Exec {
        program: PathBuf,
        args: Vec<OsString>,
        fallback_exit_code: i32,
    },
}

/// Compact dictation history item rendered in the macOS menu-bar "Recent Dictations" submenu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HudDictationHistoryItem {
    /// Entry identifier for display/logging.
    pub id: u64,
    /// Compact menu-item label (e.g. `"[clipboard] Notes · Hello world…"`).
    pub label: String,
    /// Full dictated text copied to `NSPasteboard` when clicked.
    pub text: String,
}

const MAX_HUD_DICTATION_HISTORY_MENU_ITEMS: usize = 10;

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

/// Rich incremental/streaming update pushed from the Copilot runtime via
/// [`HudHandle::push_live_update`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HudLiveUpdate {
    /// True while a Copilot turn is actively running (shows native spinner + Stop pill).
    pub working: bool,
    /// Optional explicit phase text (e.g. `"Thinking · Step 2"`). `None` preserves the current
    /// phase while `working` stays unchanged, and resets to the default on working transitions.
    pub phase_label: Option<String>,
    /// Optional short human model label displayed in the model chip (e.g. `"Hydrogen"`, `"Neon"`).
    pub model_label: Option<String>,
    /// Optional canonical model slug (e.g. `"gemini-4-hydrogen"`, `"gemini-4-neon"`).
    pub model_slug: Option<String>,
    /// Optional real active context window token count (`None` preserves existing value).
    pub context_tokens: Option<u64>,
    /// Optional real cached prompt token count (`None` preserves existing value).
    pub cached_tokens: Option<u64>,
    /// Optional active tracked T3 thread count (`None` preserves existing value).
    pub tracked_threads: Option<usize>,
    /// Optional live step trace lines (`None` preserves, `Some(vec![])` clears).
    pub activity_lines: Option<Vec<String>>,
    /// Optional full reply replacement (`None` preserves, `Some("")` clears).
    pub reply_text: Option<String>,
    /// Optional streaming text delta appended to the current reply without replacing it.
    pub append_reply_delta: Option<String>,
    /// Optional transient pre-tool spoken acknowledgement rendered above `activity_lines`
    /// only while `working && response_text.is_empty()` (`None` preserves, `Some("")` clears).
    pub ephemeral_ack: Option<String>,
}

/// Pending tool-approval request displayed in the HUD's inline Allow / Deny strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HudPermissionRequest {
    pub id: String,
    pub tool_name: String,
    pub title: String,
    pub detail: Option<String>,
}

/// Snapshot of the application that held focus immediately before the HUD was summoned
/// (or when the user switched away from a pinned HUD), enabling accurate pre-HUD window
/// context even while `AgentDesktop` holds keyboard focus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HudPreviousApp {
    pub name: String,
    pub bundle_id: Option<String>,
    pub pid: i32,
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

    /// Return metadata for the application that was frontmost immediately before the HUD
    /// took focus, if captured.
    #[must_use]
    pub fn previous_app(&self) -> Option<HudPreviousApp> {
        last_previous_app()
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

    /// Push a rich incremental or streaming update (live spinner, step trace, streaming reply
    /// deltas, real context/cached token counts, and model indicator) to the HUD.
    pub fn push_live_update(&self, update: HudLiveUpdate) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                apply_live_update_on_main(mtm, update);
            }
        });
    }

    /// Set a subtle idle status hint (for example `"Ignored filler"`) only when the HUD is not
    /// actively running a turn, without revealing a hidden HUD, stealing focus, or clearing any
    /// active `notice_banner` toast. Safe to call from any thread.
    pub fn set_idle_phase_hint(&self, label: impl Into<String>) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        let label = label.into();
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                set_idle_phase_hint_on_main(mtm, &label);
            }
        });
    }

    /// Update the live step counter displayed in the HUD status footer while a turn is active
    /// (e.g. `"Working · 12s · step 4"`). Safe to call from any thread.
    pub fn set_turn_step_count(&self, step_count: usize) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                set_turn_step_count_on_main(mtm, step_count);
            }
        });
    }

    /// Update the Speak / Mute / Speaking visual state of the Copilot HUD bar toggle and
    /// menu-bar item without disrupting the body scroll position. Safe to call from any thread.
    pub fn set_tts_state(&self, enabled: bool, speaking: bool) {
        self.set_tts_runtime_state(enabled, false, speaking);
    }

    /// Update the Speak / Loading / Speaking / Muted visual state of the Copilot HUD bar toggle
    /// and menu-bar item without disrupting the body scroll position. Safe to call from any thread.
    pub fn set_tts_runtime_state(&self, enabled: bool, loading: bool, speaking: bool) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                set_tts_state_on_main(mtm, enabled, loading, speaking);
            }
        });
    }

    /// Update whether the HUD displays the unsandboxed `Sandbox bypass` warning badge in the
    /// footer and menu-bar status line (for example after a soft reload switches `sandbox_mode`).
    /// Safe to call from any thread.
    pub fn set_sandbox_bypass(&self, bypass: bool) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                set_sandbox_bypass_on_main(mtm, bypass);
            }
        });
    }

    /// Update the live local STT mic pill, RMS meter, and menu-bar indicator for Copilot voice
    /// without stealing focus or disrupting body scroll position. Safe to call from any thread.
    pub fn set_stt_state(&self, phase: HudSttPhase, rms_level: f32) {
        self.set_stt_state_with_target(phase, rms_level, HudSttTarget::Copilot);
    }

    /// Update the live local STT indicator state with an explicit [`HudSttTarget`] (`Copilot` vs
    /// standalone `Dictation`). Safe to call from any thread.
    pub fn set_stt_state_with_target(
        &self,
        phase: HudSttPhase,
        rms_level: f32,
        target: HudSttTarget,
    ) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                set_stt_state_on_main(mtm, phase, rms_level, target);
            }
        });
    }

    /// Populate the HUD composer text field (for example when `[stt].auto_submit = false`),
    /// optionally summoning and focusing the HUD so the user can review or edit before sending.
    pub fn set_input_text(&self, text: impl Into<String>, focus_hud: bool) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        let text = text.into();
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                set_input_text_on_main(mtm, &text, focus_hud);
            }
        });
    }

    /// Show an inline Allow / Deny permission prompt strip inside the floating HUD.
    ///
    /// Ensures the HUD panel is visible and expanded (non-disruptively if it was hidden).
    /// `on_decision` is guaranteed to be invoked at most once (`true` = Allow, `false` = Deny);
    /// if a newer prompt replaces this one, or if [`Self::clear_permission_prompt`] /
    /// [`Self::shutdown`] runs before the user decides, `on_decision(false)` is invoked cleanly.
    /// Callbacks run on the AppKit main thread (or caller thread if already shut down) and must
    /// not block (for example, send onto an `mpsc` or `oneshot` channel).
    pub fn show_permission_prompt<F>(&self, req: HudPermissionRequest, on_decision: F)
    where
        F: FnOnce(bool) + Send + 'static,
    {
        let cb: PermissionDecisionCallback = Box::new(on_decision);
        if self.shutdown_requested.load(Ordering::Acquire) {
            cb(false);
            return;
        }
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                show_permission_prompt_on_main(mtm, req, cb);
            } else {
                cb(false);
            }
        });
    }

    /// Dismiss any active inline permission prompt strip and resolve its pending callback with
    /// `false` (Deny) if it has not already been decided.
    pub fn clear_permission_prompt(&self) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                clear_permission_prompt_on_main(mtm);
            }
        });
    }

    /// Archive any prior HUD turn into the rolling transcript and start a labeled
    /// background wakeup turn without stealing focus or revealing a hidden HUD.
    pub fn begin_background_turn(&self, label: &str) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        let label = label.to_string();
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                begin_background_turn_on_main(mtm, label);
            }
        });
    }

    /// Increment the subtle menu-bar unread notification badge (`◈•1`, `◈•2`, ...) when the
    /// HUD is hidden without stealing focus or disrupting chat state. Automatically cleared when
    /// the user opens the HUD.
    pub fn increment_unread_badge(&self) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                increment_unread_badge_on_main(mtm);
            }
        });
    }

    /// Clear any active menu-bar unread notification badge.
    pub fn clear_unread_badge(&self) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(|| {
            if let Some(mtm) = MainThreadMarker::new() {
                clear_unread_badge_on_main(mtm);
            }
        });
    }

    /// Display a brief non-blocking user-facing notice on the HUD (for example, a failed model
    /// switch). Background `ThreadWatcher` events stay persisted in `history.db` and do not call
    /// this method. If the HUD was hidden, it floats briefly without stealing focus from the
    /// user's active app and auto-hides after a few seconds unless the user interacts with it.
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

    /// Update the macOS menu-bar "Recent Dictations" recovery submenu (newest first, up to 10
    /// items). Safe to call from any thread.
    pub fn set_dictation_history(&self, items: Vec<HudDictationHistoryItem>) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                set_dictation_history_on_main(mtm, items);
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

    /// Summon and focus the HUD input box on the display containing the mouse cursor (or at the
    /// user's remembered dragged position).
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
    /// AppKit runloop with exit status `0`.
    pub fn shutdown(&self) {
        self.shutdown_with(HudShutdownAction::Terminate);
    }

    /// Cleanly hide the HUD, unregister monitors and menu-bar status item, and execute the
    /// requested [`HudShutdownAction`] on the AppKit main thread.
    pub fn shutdown_with(&self, action: HudShutdownAction) {
        if self.shutdown_requested.swap(true, Ordering::AcqRel) {
            return;
        }
        cancel_all_hud_timers();
        DispatchQueue::main().exec_async(move || {
            if let Some(mtm) = MainThreadMarker::new() {
                teardown_hud_on_main(mtm);
                match action {
                    HudShutdownAction::Terminate => {
                        NSApplication::sharedApplication(mtm).terminate(None);
                    }
                    HudShutdownAction::ExitCode(code) => {
                        std::process::exit(code);
                    }
                    HudShutdownAction::Exec {
                        program,
                        args,
                        fallback_exit_code,
                    } => {
                        let err = std::process::Command::new(&program).args(&args).exec();
                        tracing::error!(
                            program = %program.display(),
                            error = %err,
                            "failed to exec replacement HUD process; exiting with restart code"
                        );
                        std::process::exit(fallback_exit_code);
                    }
                }
            }
        });
    }
}

/// Currently visible HUD panel `CGWindowID` (`0` when hidden).
static HUD_PANEL_WINDOW_ID: AtomicU32 = AtomicU32::new(0);
static HUD_VOICE_PILL_WINDOW_ID: AtomicU32 = AtomicU32::new(0);

/// Latched once a `Quit` or `RestartHud` command has been delivered to the coordinator
/// so a second menu click while draining an active turn never force-terminates with exit 0.
static EXIT_COMMAND_DELIVERED: AtomicBool = AtomicBool::new(false);

pub(crate) const fn should_force_terminate_on_undelivered_exit(
    delivered: bool,
    exit_already_delivered: bool,
) -> bool {
    !delivered && !exit_already_delivered
}

/// Last non-HUD frontmost application captured before the HUD took focus.
static LAST_PREVIOUS_APP: OnceLock<Mutex<Option<HudPreviousApp>>> = OnceLock::new();

fn set_last_previous_app(app: Option<HudPreviousApp>) {
    let lock = LAST_PREVIOUS_APP.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = app;
    }
}

fn last_previous_app() -> Option<HudPreviousApp> {
    LAST_PREVIOUS_APP
        .get()
        .and_then(|lock| lock.lock().ok())
        .and_then(|guard| guard.clone())
}

pub(crate) fn is_agent_desktop_app_identity(
    pid: i32,
    own_pid: i32,
    name: &str,
    bundle_id: Option<&str>,
) -> bool {
    (own_pid > 0 && pid == own_pid)
        || bundle_id
            .map(str::trim)
            .is_some_and(|b| b.eq_ignore_ascii_case("com.syz.agent-desktop"))
        || name.trim().eq_ignore_ascii_case("AgentDesktop")
}

fn capture_previous_app_metadata(running: &NSRunningApplication) -> Option<HudPreviousApp> {
    let own_pid = i32::try_from(std::process::id()).unwrap_or(-1);
    let pid = running.processIdentifier();
    let name = running
        .localizedName()
        .map(|s| s.to_string())
        .unwrap_or_default();
    let bundle_id = running
        .bundleIdentifier()
        .map(|s| s.to_string())
        .filter(|s| !s.trim().is_empty());
    if is_agent_desktop_app_identity(pid, own_pid, &name, bundle_id.as_deref()) {
        return None;
    }
    if name.trim().is_empty() && bundle_id.is_none() {
        return None;
    }
    Some(HudPreviousApp {
        name,
        bundle_id,
        pid,
    })
}

type ExclusionRefreshHook = Arc<dyn Fn() + Send + Sync>;
type HudWindowIdHook = Arc<dyn Fn(Option<u32>) + Send + Sync>;
type HudWindowIdsHook = Arc<dyn Fn(Vec<u32>) + Send + Sync>;

/// Optional callback invoked when `HUD_PANEL_WINDOW_ID` changes so a co-hosted `MacOsBackend` can
/// refresh live `SCStream` exclusion filters off the main thread.
static EXCLUSION_REFRESH_HOOK: OnceLock<Mutex<Option<ExclusionRefreshHook>>> = OnceLock::new();

/// Optional callback invoked whenever the HUD panel's visible `CGWindowID` changes (`Some(wid)`
/// when shown, `None` when hidden), allowing standalone HUD processes (such as
/// `desktop copilot hud`) to register/unregister their window ID with a separate `desktopd`.
static HUD_WINDOW_ID_HOOK: OnceLock<Mutex<Option<HudWindowIdHook>>> = OnceLock::new();

/// Optional multi-window callback invoked whenever the set of visible HUD-owned `CGWindowID`s
/// changes (main HUD panel and/or floating Voice/Dictation pill, which can both be visible at
/// once during standalone dictation while the Copilot HUD is open).
static HUD_WINDOW_IDS_HOOK: OnceLock<Mutex<Option<HudWindowIdsHook>>> = OnceLock::new();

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

/// Register a non-blocking callback invoked whenever the full list of visible HUD-owned
/// `CGWindowID`s changes (including both the Copilot HUD panel and the floating Voice/Dictation
/// pill when shown simultaneously). Invoked on the AppKit main thread, so it must never block.
pub fn set_hud_window_ids_hook(hook: impl Fn(Vec<u32>) + Send + Sync + 'static) {
    let lock = HUD_WINDOW_IDS_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(Arc::new(hook));
    }
}

/// Clear any previously registered multi-window HUD IDs callback.
pub fn clear_hud_window_ids_hook() {
    if let Some(lock) = HUD_WINDOW_IDS_HOOK.get()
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

fn notify_hud_window_id_hooks() {
    let active_ids = active_excluded_hud_window_ids();
    let single_hook = HUD_WINDOW_ID_HOOK
        .get()
        .and_then(|lock| lock.lock().ok())
        .and_then(|guard| guard.as_ref().map(Arc::clone));
    if let Some(hook) = single_hook {
        hook(active_ids.first().copied());
    }
    let multi_hook = HUD_WINDOW_IDS_HOOK
        .get()
        .and_then(|lock| lock.lock().ok())
        .and_then(|guard| guard.as_ref().map(Arc::clone));
    if let Some(hook) = multi_hook {
        hook(active_ids);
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

/// Return the macOS `CGWindowID` of the floating non-activating Voice/Dictation Pill `NSPanel`,
/// if currently visible.
#[must_use]
pub fn hud_voice_pill_window_id() -> Option<u32> {
    let id = HUD_VOICE_PILL_WINDOW_ID.load(Ordering::Acquire);
    (id != 0).then_some(id)
}

/// Return all currently visible HUD-owned `CGWindowID`s (Copilot HUD panel and/or floating
/// Voice/Dictation pill), deduplicated for ScreenCaptureKit `SetExcludedWindows` sync.
#[must_use]
pub fn active_excluded_hud_window_ids() -> Vec<u32> {
    let mut ids = Vec::with_capacity(2);
    if let Some(wid) = hud_panel_window_id() {
        ids.push(wid);
    }
    if let Some(wid) = hud_voice_pill_window_id()
        && !ids.contains(&wid)
    {
        ids.push(wid);
    }
    ids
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
        notify_hud_window_id_hooks();
    }
}

fn clear_hud_panel_window_id() {
    if HUD_PANEL_WINDOW_ID.swap(0, Ordering::AcqRel) != 0 {
        crate::capture::invalidate_shareable_content_cache();
        notify_exclusion_refresh_hook();
        notify_hud_window_id_hooks();
    }
}

fn publish_voice_pill_window_id(panel: &NSPanel) {
    let win_num = panel.windowNumber();
    if let Ok(wid) = u32::try_from(win_num) {
        publish_voice_pill_window_id_raw(wid);
    }
}

fn publish_voice_pill_window_id_raw(wid: u32) {
    if wid != 0 && HUD_VOICE_PILL_WINDOW_ID.swap(wid, Ordering::AcqRel) != wid {
        crate::capture::invalidate_shareable_content_cache();
        notify_exclusion_refresh_hook();
        notify_hud_window_id_hooks();
    }
}

fn clear_voice_pill_window_id() {
    if HUD_VOICE_PILL_WINDOW_ID.swap(0, Ordering::AcqRel) != 0 {
        crate::capture::invalidate_shareable_content_cache();
        notify_exclusion_refresh_hook();
        notify_hud_window_id_hooks();
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust geometry, view model, and formatting helpers (unit-testable)
// ---------------------------------------------------------------------------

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

#[must_use]
pub(crate) fn is_bare_return_key(
    key_code: u16,
    mods: HudModifiers,
    is_repeat: bool,
    synthetic: bool,
) -> bool {
    !synthetic
        && !is_repeat
        && (key_code == KEY_CODE_RETURN || key_code == KEY_CODE_KP_ENTER)
        && !mods.has_primary_modifiers()
        && !mods.shift
}

#[must_use]
pub(crate) fn is_cmd_period_key(
    key_code: u16,
    mods: HudModifiers,
    is_repeat: bool,
    synthetic: bool,
) -> bool {
    !synthetic
        && !is_repeat
        && key_code == KEY_CODE_PERIOD
        && mods.command
        && !mods.option
        && !mods.control
        && !mods.shift
}

/// Action taken when the user presses bare `Esc` while the HUD panel is the key window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalEscapeAction {
    /// Deny an active inline permission prompt (and silence active TTS if speaking).
    DenyPermission { barge_in_tts: bool },
    /// Cancel active voice capture without closing the HUD.
    CancelStt,
    /// Stop active TTS playback without closing the HUD so the user can keep reading.
    StopTtsOnly,
    /// Dismiss/hide the HUD panel (even when pinned).
    HideHud,
}

#[must_use]
pub(crate) const fn resolve_local_escape_action_with_stt(
    has_permission: bool,
    stt_active: bool,
    tts_speaking: bool,
) -> LocalEscapeAction {
    if has_permission {
        LocalEscapeAction::DenyPermission {
            barge_in_tts: tts_speaking,
        }
    } else if stt_active {
        LocalEscapeAction::CancelStt
    } else if tts_speaking {
        LocalEscapeAction::StopTtsOnly
    } else {
        LocalEscapeAction::HideHud
    }
}

/// Visual label for the command-bar Mic pill (`bar_mic_button`), including a live 4-step
/// multi-bar perceptual RMS meter while actively listening.
#[must_use]
pub(crate) fn mic_pill_label(phase: HudSttPhase, rms_level: f32) -> &'static str {
    match phase {
        HudSttPhase::Idle => "Mic",
        HudSttPhase::Loading => "Mic…",
        HudSttPhase::Transcribing => "STT…",
        HudSttPhase::Listening => {
            if rms_level < 0.08 {
                "● ▁▃▁"
            } else if rms_level < 0.25 {
                "● ▃▅▃"
            } else if rms_level < 0.55 {
                "● ▅▇▅"
            } else {
                "● ▇█▇"
            }
        }
    }
}

/// Primary status label shown on the floating Voice Pill while STT is active for Copilot voice.
#[cfg(test)]
#[must_use]
pub(crate) const fn voice_pill_status_label(phase: HudSttPhase, speaking: bool) -> &'static str {
    voice_pill_status_label_for_target(phase, speaking, HudSttTarget::Copilot)
}

/// Primary status label shown on the floating Voice Pill, distinguishing Copilot voice vs
/// standalone system-wide dictation at a glance.
#[must_use]
pub(crate) const fn voice_pill_status_label_for_target(
    phase: HudSttPhase,
    speaking: bool,
    target: HudSttTarget,
) -> &'static str {
    match (target, phase) {
        (_, HudSttPhase::Idle) => "",
        (HudSttTarget::Copilot, HudSttPhase::Loading) => "Loading mic…",
        (HudSttTarget::Dictation, HudSttPhase::Loading) => "Loading…",
        (HudSttTarget::Copilot, HudSttPhase::Listening) => {
            if speaking {
                "Speaking"
            } else {
                "Listening"
            }
        }
        (HudSttTarget::Dictation, HudSttPhase::Listening) => {
            if speaking {
                "Dictating…"
            } else {
                "Dictating"
            }
        }
        (_, HudSttPhase::Transcribing) => "Transcribing…",
    }
}

/// Context-aware composer placeholder text shown inside the visible HUD while voice capture is
/// active (falls back to `default_placeholder` when idle, and reflects the configured voice
/// trigger when speaking).
#[must_use]
pub(crate) fn voice_composer_placeholder(
    phase: HudSttPhase,
    speaking: bool,
    default_placeholder: &str,
    voice_hotkey: Option<HudVoiceTrigger>,
) -> String {
    match phase {
        HudSttPhase::Idle => default_placeholder.to_string(),
        HudSttPhase::Loading => "Loading local voice model…".to_string(),
        HudSttPhase::Listening => {
            if speaking {
                match voice_hotkey {
                    Some(vk) => {
                        format!(
                            "Speaking… (click Mic or {} to send)",
                            vk.stop_display_shortcut()
                        )
                    }
                    None => "Speaking… (click Mic to send)".to_string(),
                }
            } else {
                "Listening… speak now (Esc to cancel)".to_string()
            }
        }
        HudSttPhase::Transcribing => "Transcribing voice…".to_string(),
    }
}

/// Whether the floating top-center Voice Pill should be visible on screen for Copilot voice.
///
/// Mutually exclusive with the main HUD panel: when the HUD itself is open, the HUD glows
/// prominently instead of duplicating a second floating indicator.
#[cfg(test)]
#[must_use]
pub(crate) const fn should_show_floating_voice_pill(
    stt_phase: HudSttPhase,
    hud_visible: bool,
) -> bool {
    should_show_floating_voice_pill_for_target(stt_phase, hud_visible, HudSttTarget::Copilot)
}

/// Whether the floating top-center Voice Pill should be visible for a given [`HudSttTarget`].
///
/// - For `Copilot`: shown only when the main HUD is hidden (when HUD is visible, the HUD itself
///   shows the active crimson border and Mic pill).
/// - For `Dictation`: ALWAYS shown whenever dictation is active (even if the Copilot HUD happens
///   to be open/pinned on screen) so dictation feedback stays clearly decoupled from Copilot HUD.
#[must_use]
pub(crate) const fn should_show_floating_voice_pill_for_target(
    stt_phase: HudSttPhase,
    hud_visible: bool,
    target: HudSttTarget,
) -> bool {
    if matches!(stt_phase, HudSttPhase::Idle) {
        return false;
    }
    match target {
        HudSttTarget::Copilot => !hud_visible,
        HudSttTarget::Dictation => true,
    }
}

/// Mutual-exclusion guard ensuring Copilot voice triggers and standalone dictation triggers never
/// interfere with each other while the other mode owns the microphone.
#[must_use]
pub(crate) const fn can_trigger_voice_for_target(
    current_phase: HudSttPhase,
    current_target: HudSttTarget,
    trigger_target: HudSttTarget,
) -> bool {
    matches!(current_phase, HudSttPhase::Idle)
        || matches!(
            (current_target, trigger_target),
            (HudSttTarget::Copilot, HudSttTarget::Copilot)
                | (HudSttTarget::Dictation, HudSttTarget::Dictation)
        )
}

/// Map a generic [`VoiceHotkeyMachine`] command to the appropriate [`HudSttTarget`].
///
/// Standalone [`HudSttTarget::Dictation`] never enables silence/pause auto-stop in hands-free
/// mode: `StartVoiceInput` always maps to `StartDictation { auto_stop_on_pause: false }`, and
/// hybrid quick-release `SetVoiceAutoStop(_)` upgrades are suppressed (`None`) so hands-free
/// dictation stays open across pauses until explicitly stopped (single modifier tap, hotkey,
/// pill click, or `Esc`).
#[must_use]
pub(crate) fn map_voice_cmd_for_target(
    cmd: HudCommand,
    target: HudSttTarget,
) -> Option<HudCommand> {
    match (target, cmd) {
        (HudSttTarget::Dictation, HudCommand::StartVoiceInput { .. }) => {
            Some(HudCommand::StartDictation {
                auto_stop_on_pause: false,
            })
        }
        (HudSttTarget::Dictation, HudCommand::SetVoiceAutoStop(_)) => None,
        (_, other) => Some(other),
    }
}

/// Compute normalized heights (`0.16..=1.0`) for the 5-bar live audio waveform rendered inside
/// the floating Voice Pill.
#[must_use]
pub(crate) fn compute_voice_waveform_bars(
    phase: HudSttPhase,
    rms_level: f32,
    pulse_step: u8,
) -> [f64; 5] {
    const MIN_BAR: f64 = 0.16;
    const CENTER_WEIGHTS: [f64; 5] = [0.56, 0.84, 1.0, 0.84, 0.56];
    let t = f64::from(pulse_step) * 0.65;
    match phase {
        HudSttPhase::Idle => [MIN_BAR; 5],
        HudSttPhase::Loading | HudSttPhase::Transcribing => {
            let mut bars = [MIN_BAR; 5];
            for (idx, bar) in bars.iter_mut().enumerate() {
                let wave = ((t - (idx as f64) * 0.9).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                *bar = (0.22 + wave * 0.52).clamp(MIN_BAR, 0.82);
            }
            bars
        }
        HudSttPhase::Listening => {
            let energy = f64::from(rms_level.clamp(0.0, 1.0));
            let mut bars = [MIN_BAR; 5];
            for (idx, bar) in bars.iter_mut().enumerate() {
                let ripple = ((t + (idx as f64) * 1.15).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                // Gentle breathing baseline when silent; vivid center-weighted surge when speaking.
                let idle_breath = 0.18 + ripple * 0.14 * CENTER_WEIGHTS[idx];
                let speech_boost = energy * (0.68 + 0.32 * ripple) * CENTER_WEIGHTS[idx];
                *bar = (idle_breath + speech_boost).clamp(MIN_BAR, 1.0);
            }
            bars
        }
    }
}

/// Resolve clicking the command-bar Mic pill (`bar_mic_button`):
/// - Idle: start listening with pause auto-stop.
/// - Loading / Listening: left-click stops & transcribes; Option-click cancels & discards.
/// - Transcribing: ignore until decode finishes.
#[must_use]
pub(crate) const fn resolve_bar_mic_click_action(
    phase: HudSttPhase,
    option_held: bool,
) -> Option<HudCommand> {
    match phase {
        HudSttPhase::Idle => Some(HudCommand::StartVoiceInput {
            auto_stop_on_pause: true,
        }),
        HudSttPhase::Loading | HudSttPhase::Listening => {
            if option_held {
                Some(HudCommand::CancelVoiceInput)
            } else {
                Some(HudCommand::StopVoiceInput)
            }
        }
        HudSttPhase::Transcribing => None,
    }
}

/// Resolve clicking the command-bar Copilot Mic pill while respecting mutual exclusion if
/// standalone dictation currently owns the microphone.
#[must_use]
pub(crate) const fn resolve_bar_mic_click_action_with_target(
    phase: HudSttPhase,
    target: HudSttTarget,
    option_held: bool,
) -> Option<HudCommand> {
    if !can_trigger_voice_for_target(phase, target, HudSttTarget::Copilot) {
        return None;
    }
    resolve_bar_mic_click_action(phase, option_held)
}

/// Resolve clicking the floating top-center Voice Pill (stops & finishes active capture for
/// whichever target owns the pill; Option-click cancels & discards).
#[must_use]
pub(crate) const fn resolve_voice_pill_click_action(
    phase: HudSttPhase,
    option_held: bool,
) -> Option<HudCommand> {
    match phase {
        HudSttPhase::Loading | HudSttPhase::Listening => {
            if option_held {
                Some(HudCommand::CancelVoiceInput)
            } else {
                Some(HudCommand::StopVoiceInput)
            }
        }
        HudSttPhase::Idle | HudSttPhase::Transcribing => None,
    }
}

/// Resolve clicking the Menu Bar "Dictate" item (starts standalone dictation when idle, stops it
/// when active, and ignores clicks while Copilot voice owns the mic or while transcribing).
#[must_use]
pub(crate) const fn resolve_dictation_toggle_action(
    phase: HudSttPhase,
    target: HudSttTarget,
) -> Option<HudCommand> {
    if !can_trigger_voice_for_target(phase, target, HudSttTarget::Dictation) {
        return None;
    }
    match phase {
        HudSttPhase::Idle => Some(HudCommand::StartDictation {
            auto_stop_on_pause: false,
        }),
        HudSttPhase::Loading | HudSttPhase::Listening => Some(HudCommand::StopVoiceInput),
        HudSttPhase::Transcribing => None,
    }
}

/// Pure-Rust state machine implementing hybrid tap-to-toggle (`< 350 ms`) + hold push-to-talk
/// (`>= 350 ms`), explicit `Toggle` / `PushToTalk` modes, clean double-tap bare modifier
/// recognition (e.g. `⌥⌥` with strict interruption guards against `Option+key` and `⌃⌥Space` chords),
/// and single-tap early-send (`⌥`) while actively capturing in hands-free/auto-send mode.
#[derive(Debug, Default)]
pub(crate) struct VoiceHotkeyMachine {
    pressed_at: Option<Instant>,
    key_down_active: bool,
    /// True when the active `key_down_active` press originated from a `DoubleTapModifier`
    /// second-press (so an immediate chorded key/mouse/modifier event cancels it cleanly).
    double_tap_second_active: bool,
    /// Logical state of the target modifier key on the last `FlagsChanged` event.
    modifier_was_down: bool,
    /// Timestamp when a clean bare first tap of the target modifier went down.
    first_tap_down_at: Option<Instant>,
    /// Set when any non-modifier key, mouse click, or other modifier interrupts the first tap.
    first_tap_interrupted: bool,
    /// Timestamp when a clean short first tap released, arming the double-tap window.
    last_clean_tap_up_at: Option<Instant>,
    /// Set once a single-tap early-send emits [`HudCommand::StopVoiceInput`] during the active
    /// capture so a habitual double-tap (`⌥⌥`) never emits a duplicate stop before `stt_phase`
    /// transitions out of `Loading`/`Listening`.
    early_send_emitted: bool,
}

impl VoiceHotkeyMachine {
    pub(crate) fn on_key_down(
        &mut self,
        mode: HudVoiceMode,
        stt_phase: HudSttPhase,
        now: Instant,
    ) -> Option<HudCommand> {
        match stt_phase {
            HudSttPhase::Loading | HudSttPhase::Listening => {
                // Second press while already recording stops and transcribes immediately.
                self.pressed_at = None;
                self.key_down_active = false;
                self.double_tap_second_active = false;
                Some(HudCommand::StopVoiceInput)
            }
            HudSttPhase::Transcribing => None,
            HudSttPhase::Idle => {
                self.key_down_active = true;
                self.early_send_emitted = false;
                match mode {
                    HudVoiceMode::Toggle => {
                        self.pressed_at = None;
                        Some(HudCommand::StartVoiceInput {
                            auto_stop_on_pause: true,
                        })
                    }
                    HudVoiceMode::PushToTalk | HudVoiceMode::Hybrid => {
                        self.pressed_at = Some(now);
                        Some(HudCommand::StartVoiceInput {
                            auto_stop_on_pause: false,
                        })
                    }
                }
            }
        }
    }

    pub(crate) fn on_release(&mut self, mode: HudVoiceMode, now: Instant) -> Option<HudCommand> {
        if !self.key_down_active {
            return None;
        }
        self.key_down_active = false;
        self.double_tap_second_active = false;
        let down_at = self.pressed_at.take()?;
        match mode {
            HudVoiceMode::Toggle => None,
            HudVoiceMode::PushToTalk => Some(HudCommand::StopVoiceInput),
            HudVoiceMode::Hybrid => {
                if now.saturating_duration_since(down_at) < VOICE_TAP_THRESHOLD {
                    Some(HudCommand::SetVoiceAutoStop(true))
                } else {
                    Some(HudCommand::StopVoiceInput)
                }
            }
        }
    }

    /// Notify the machine whenever any non-modifier `KeyDown` or mouse button press occurs so
    /// chorded gestures like `Option+Left`, `Option+Click`, or `Control+Option+Space` never arm
    /// a double-tap modifier trigger or single-tap early-send — and cancel a just-started
    /// double-tap press immediately if the user turned the second modifier press into a chord.
    pub(crate) fn on_chording_interruption(&mut self) -> Option<HudCommand> {
        if self.first_tap_down_at.is_some() {
            self.first_tap_interrupted = true;
        }
        self.last_clean_tap_up_at = None;
        if self.double_tap_second_active {
            self.double_tap_second_active = false;
            self.key_down_active = false;
            self.pressed_at = None;
            return Some(HudCommand::CancelVoiceInput);
        }
        None
    }

    /// Process a `FlagsChanged` event for a `HudVoiceTrigger::DoubleTapModifier(target)` trigger.
    ///
    /// - While `Idle`: requires a clean bare double-tap (e.g. `⌥⌥`) to start capture.
    /// - While actively capturing (`Loading | Listening`) in hands-free/auto-send mode
    ///   (`!key_down_active`): a single clean bare tap (`<= VOICE_EARLY_SEND_MAX_HOLD`, with no
    ///   chording key/mouse/modifier) immediately emits [`HudCommand::StopVoiceInput`] on release
    ///   to end and flush the utterance early without waiting for VAD silence timeout.
    pub(crate) fn on_double_tap_flags_changed(
        &mut self,
        target: HudModifierKey,
        mods: HudModifiers,
        mode: HudVoiceMode,
        stt_phase: HudSttPhase,
        now: Instant,
    ) -> Option<HudCommand> {
        if !stt_phase.is_active() {
            self.early_send_emitted = false;
        }
        let is_down = mods.is_set(target);
        let other_held = mods.any_other_than(target);
        let was_down = self.modifier_was_down;
        self.modifier_was_down = is_down;

        if other_held {
            if self.first_tap_down_at.is_some() {
                self.first_tap_interrupted = true;
            }
            self.last_clean_tap_up_at = None;
            if self.double_tap_second_active {
                self.double_tap_second_active = false;
                self.key_down_active = false;
                self.pressed_at = None;
                return Some(HudCommand::CancelVoiceInput);
            }
            if self.key_down_active && !is_down {
                return self.on_release(mode, now);
            }
            return None;
        }

        if is_down && !was_down && mods.only(target) {
            // Clean rising edge of target modifier alone.
            if stt_phase.is_active() {
                // Wait for clean bare release before early-sending so `Option+Space`,
                // `Option-click`, and `Option+<key>` chords while speaking never misfire.
                self.last_clean_tap_up_at = None;
                if !self.key_down_active && !self.early_send_emitted {
                    self.first_tap_down_at = Some(now);
                    self.first_tap_interrupted = false;
                }
                return None;
            }
            if matches!(stt_phase, HudSttPhase::Transcribing) {
                self.last_clean_tap_up_at = None;
                self.first_tap_down_at = None;
                self.first_tap_interrupted = false;
                return None;
            }
            if let Some(prev_up) = self.last_clean_tap_up_at.take()
                && now.saturating_duration_since(prev_up) <= VOICE_DOUBLE_TAP_WINDOW
            {
                self.first_tap_down_at = None;
                self.first_tap_interrupted = false;
                let cmd = self.on_key_down(mode, stt_phase, now);
                if matches!(cmd, Some(HudCommand::StartVoiceInput { .. })) {
                    self.double_tap_second_active = true;
                }
                return cmd;
            }
            self.first_tap_down_at = Some(now);
            self.first_tap_interrupted = false;
            return None;
        }

        if !is_down && was_down {
            // Falling edge of target modifier.
            if self.key_down_active {
                self.first_tap_down_at = None;
                self.first_tap_interrupted = false;
                return self.on_release(mode, now);
            }
            if let Some(down_at) = self.first_tap_down_at.take() {
                let interrupted = self.first_tap_interrupted;
                self.first_tap_interrupted = false;
                if stt_phase.is_active() {
                    self.last_clean_tap_up_at = None;
                    if !self.early_send_emitted
                        && !interrupted
                        && now.saturating_duration_since(down_at) <= VOICE_EARLY_SEND_MAX_HOLD
                    {
                        self.early_send_emitted = true;
                        return Some(HudCommand::StopVoiceInput);
                    }
                } else if matches!(stt_phase, HudSttPhase::Idle) {
                    let clean = !interrupted
                        && now.saturating_duration_since(down_at)
                            <= VOICE_DOUBLE_TAP_MAX_FIRST_HOLD;
                    self.last_clean_tap_up_at = clean.then_some(now);
                } else {
                    self.last_clean_tap_up_at = None;
                }
            }
        }

        None
    }

    #[must_use]
    pub(crate) const fn is_key_down_active(&self) -> bool {
        self.key_down_active
    }

    /// Synchronize tracked modifier edge state when this machine is gated out (e.g. while the
    /// other STT mode owns the microphone) so releasing a held modifier never leaves
    /// `modifier_was_down` stale and wedges the next double-tap gesture.
    pub(crate) fn sync_modifier_ignored(&mut self, target: HudModifierKey, mods: HudModifiers) {
        self.modifier_was_down = mods.is_set(target);
        self.reset();
    }

    pub(crate) fn reset(&mut self) {
        self.pressed_at = None;
        self.key_down_active = false;
        self.double_tap_second_active = false;
        self.first_tap_down_at = None;
        self.first_tap_interrupted = false;
        self.last_clean_tap_up_at = None;
        self.early_send_emitted = false;
    }
}

/// Resolve clicking the command-bar TTS pill (`bar_tts_button`):
/// - While actively speaking/synthesizing: left-click stops the current utterance
///   (`BargeInTts`, keeping `tts_enabled = true`); Option-click mutes persistently.
/// - While idle/loading/muted: toggles `tts_enabled`.
#[must_use]
pub(crate) const fn resolve_bar_tts_click_action(
    tts_enabled: bool,
    tts_speaking: bool,
    option_held: bool,
) -> HudCommand {
    if tts_enabled && tts_speaking {
        if option_held {
            HudCommand::SetTtsEnabled(false)
        } else {
            HudCommand::BargeInTts
        }
    } else {
        HudCommand::SetTtsEnabled(!tts_enabled)
    }
}

/// Visual label for the command-bar TTS pill.
///
/// While the OmniVoice worker is loading: prioritizes `"Loading…"` so queued clauses
/// waiting on cold startup never flip the pill to `"■ Stop"` during dead silence.
/// While actively speaking/synthesizing: shows `"■ Stop"` when idle (`stop_button` is hidden),
/// and `"■ Voice"` while a turn is also running (`stop_button` is shown right beside it) so
/// users never see two identical crimson `"■ Stop"` pills side by side.
#[must_use]
pub(crate) const fn tts_pill_label(
    tts_enabled: bool,
    tts_loading: bool,
    tts_speaking: bool,
    working: bool,
) -> &'static str {
    if tts_enabled && tts_loading {
        "Loading…"
    } else if tts_enabled && tts_speaking {
        if working { "■ Voice" } else { "■ Stop" }
    } else if tts_enabled {
        "Speak"
    } else {
        "Muted"
    }
}

/// Resolve `Cmd+.` inside the HUD: silence active TTS first, otherwise stop an active turn.
#[must_use]
pub(crate) const fn resolve_cmd_period_action(
    tts_speaking: bool,
    working: bool,
) -> Option<HudCommand> {
    if tts_speaking {
        Some(HudCommand::BargeInTts)
    } else if working {
        Some(HudCommand::StopActiveTurn)
    } else {
        None
    }
}

/// Whether clicking outside / losing key focus should auto-hide the HUD panel.
///
/// Pinned panels stay visible when switching apps; bare `Esc` still dismisses them explicitly.
#[must_use]
pub(crate) const fn should_auto_hide_on_resign_key(
    visible: bool,
    toast_only_visible: bool,
    pinned: bool,
) -> bool {
    visible && !toast_only_visible && !pinned
}

/// Whether clicking outside / losing key focus should auto-hide the HUD panel while taking an
/// active inline permission prompt into account (an active approval prompt stays visible so the
/// user can inspect another window before clicking Allow or Deny).
#[must_use]
pub(crate) const fn should_auto_hide_on_resign_key_with_permission(
    visible: bool,
    toast_only_visible: bool,
    pinned: bool,
    has_permission: bool,
) -> bool {
    should_auto_hide_on_resign_key(visible, toast_only_visible, pinned) && !has_permission
}

/// Whether toggling the HUD via hotkey/menu should hide it (rather than show/focus it).
///
/// While a permission prompt is active, toggling always summons and focuses the HUD so an
/// unresolved approval callback is never stranded off-screen.
#[must_use]
pub(crate) const fn should_toggle_hide_hud(
    visible: bool,
    toast_only_visible: bool,
    has_permission: bool,
) -> bool {
    visible && !toast_only_visible && !has_permission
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
    let max_h = (visible.height - SCREEN_MARGIN * 2.0).max(COLLAPSED_PANEL_HEIGHT);
    let width = panel_width
        .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH)
        .min(max_w);
    let height = panel_height
        .clamp(COLLAPSED_PANEL_HEIGHT, MAX_EXPANDED_HEIGHT)
        .min(max_h);

    let min_x = visible.x + SCREEN_MARGIN;
    let max_x = (visible.x + visible.width - SCREEN_MARGIN - width).max(min_x);
    let x = (visible.x + (visible.width - width) * 0.5)
        .round()
        .clamp(min_x, max_x);

    // In AppKit coordinates, the top of `visible_frame` is `visible.y + visible.height`.
    let desired_top = visible.y + visible.height - (visible.height * UPPER_THIRD_TOP_FRACTION);
    let min_y = visible.y + SCREEN_MARGIN;
    let max_y = (visible.y + visible.height - SCREEN_MARGIN - height).max(min_y);
    let y = (desired_top - height).round().clamp(min_y, max_y);

    Rect {
        x,
        y,
        width,
        height,
    }
}

/// Compute the AppKit bottom-left frame for the floating top-center Voice Pill on the active
/// display containing `mouse_location` (multi-monitor aware).
#[must_use]
pub(crate) fn compute_voice_pill_frame_appkit(
    screens: &[ScreenRectPair],
    mouse_location: Point,
    fallback_visible: Option<Rect>,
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

    let width = VOICE_PILL_WIDTH.min((visible.width - SCREEN_MARGIN * 2.0).max(160.0));
    let height = VOICE_PILL_HEIGHT.min((visible.height - SCREEN_MARGIN * 2.0).max(32.0));
    let min_x = visible.x + SCREEN_MARGIN;
    let max_x = (visible.x + visible.width - SCREEN_MARGIN - width).max(min_x);
    let x = (visible.x + (visible.width - width) * 0.5)
        .round()
        .clamp(min_x, max_x);

    let min_y = visible.y + SCREEN_MARGIN;
    let max_y = (visible.y + visible.height - SCREEN_MARGIN - height).max(min_y);
    let desired_y = visible.y + visible.height - VOICE_PILL_TOP_INSET - height;
    let y = desired_y.round().clamp(min_y, max_y);

    Rect {
        x,
        y,
        width,
        height,
    }
}

/// Compute the AppKit bottom-left frame for the HUD panel, honoring a user-dragged top-left
/// anchor (`saved_top_left`) when present and clamping cleanly inside visible display bounds if
/// monitors were unplugged or rearranged.
#[must_use]
pub(crate) fn compute_hud_frame_with_saved_origin(
    screens: &[ScreenRectPair],
    mouse_location: Point,
    fallback_visible: Option<Rect>,
    saved_top_left: Option<Point>,
    panel_width: f64,
    panel_height: f64,
) -> Rect {
    let Some(top_left) = saved_top_left else {
        return compute_hud_frame_appkit(
            screens,
            mouse_location,
            fallback_visible,
            panel_width,
            panel_height,
        );
    };

    let nominal_w = panel_width.clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
    let anchor_probe = Point {
        x: top_left.x + nominal_w * 0.5,
        y: top_left.y - 1.0,
    };
    let visible = screens
        .iter()
        .find(|s| rect_contains_inclusive(s.frame, anchor_probe))
        .or_else(|| {
            screens
                .iter()
                .find(|s| rect_contains_inclusive(s.frame, top_left))
        })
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
    let max_h = (visible.height - SCREEN_MARGIN * 2.0).max(COLLAPSED_PANEL_HEIGHT);
    let width = nominal_w.min(max_w);
    let height = panel_height
        .clamp(COLLAPSED_PANEL_HEIGHT, MAX_EXPANDED_HEIGHT)
        .min(max_h);

    let min_x = visible.x + SCREEN_MARGIN;
    let max_x = (visible.x + visible.width - SCREEN_MARGIN - width).max(min_x);
    let x = top_left.x.clamp(min_x, max_x);

    let min_y = visible.y + SCREEN_MARGIN;
    let max_y = (visible.y + visible.height - SCREEN_MARGIN - height).max(min_y);
    let y = (top_left.y - height).clamp(min_y, max_y);

    Rect {
        x,
        y,
        width,
        height,
    }
}

/// Resize an already-visible HUD panel downward from its current top edge while clamping both
/// height and vertical bounds cleanly inside the owning display's `visibleFrame`.
#[must_use]
pub(crate) fn compute_visible_resize_frame(
    screens: &[ScreenRectPair],
    fallback_visible: Option<Rect>,
    current_frame: Rect,
    target_height: f64,
) -> Rect {
    let center = Point {
        x: current_frame.x + current_frame.width * 0.5,
        y: current_frame.y + current_frame.height * 0.5,
    };
    let visible = screens
        .iter()
        .find(|s| rect_contains_inclusive(s.frame, center))
        .map(|s| s.visible_frame)
        .or(fallback_visible)
        .or_else(|| screens.first().map(|s| s.visible_frame))
        .unwrap_or(Rect {
            x: 0.0,
            y: 0.0,
            width: 1440.0,
            height: 900.0,
        });

    let max_h = (visible.height - SCREEN_MARGIN * 2.0).max(COLLAPSED_PANEL_HEIGHT);
    let height = target_height
        .clamp(COLLAPSED_PANEL_HEIGHT, MAX_EXPANDED_HEIGHT)
        .min(max_h);

    let top_edge = current_frame.y + current_frame.height;
    let min_y = visible.y + SCREEN_MARGIN;
    let max_y = (visible.y + visible.height - SCREEN_MARGIN - height).max(min_y);
    let new_y = (top_edge - height).clamp(min_y, max_y);

    Rect {
        x: current_frame.x,
        y: new_y,
        width: current_frame.width,
        height,
    }
}

/// Compute a right-aligned width for the command bar shortcut hint label so longer custom
/// multi-modifier shortcuts (e.g. `"⌃⌥⇧⌘Space"` or `"⌥Key(123)"`) never clip.
#[must_use]
pub(crate) fn shortcut_hint_width_for_label(label: &str) -> f64 {
    (label.chars().count() as f64 * 7.8 + 8.0)
        .clamp(MIN_SHORTCUT_HINT_WIDTH, MAX_SHORTCUT_HINT_WIDTH)
}

#[must_use]
fn rect_contains_inclusive(r: Rect, p: Point) -> bool {
    p.x >= r.x && p.x <= r.x + r.width && p.y >= r.y && p.y <= r.y + r.height
}

/// Sanitized display copy rendered inside the inline Allow / Deny permission strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HudPermissionDisplay {
    pub title_line: String,
    pub detail_line: Option<String>,
}

/// Sanitize a [`HudPermissionRequest`] into a single-line headline (`Allow "<title>"?`) and an
/// optional muted 1-line detail string.
#[must_use]
pub(crate) fn format_permission_prompt_copy(req: &HudPermissionRequest) -> HudPermissionDisplay {
    let clean_title = sanitize_text(req.title.trim(), 96);
    let clean_tool = sanitize_text(req.tool_name.trim(), 64);
    let headline_subject = if !clean_title.is_empty() {
        clean_title
    } else if !clean_tool.is_empty() {
        clean_tool
    } else {
        "this action".to_string()
    };
    let detail_line = req
        .detail
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_text(s, 140))
        .filter(|s| !s.is_empty());

    HudPermissionDisplay {
        title_line: format!("Allow \"{headline_subject}\"?"),
        detail_line,
    }
}

type PermissionDecisionCallback = Box<dyn FnOnce(bool) + Send>;

/// Single-slot owner for the pending permission decision callback, guaranteeing at-most-once
/// resolution via [`Option::take`].
#[derive(Default)]
pub(crate) struct PendingPermissionSlot {
    request: Option<HudPermissionRequest>,
    on_decision: Option<PermissionDecisionCallback>,
}

impl PendingPermissionSlot {
    /// Store a new permission request and callback, returning any superseded callback so the
    /// caller can resolve it with `false` outside any `RefCell` borrow.
    pub(crate) fn replace(
        &mut self,
        req: HudPermissionRequest,
        on_decision: PermissionDecisionCallback,
    ) -> Option<PermissionDecisionCallback> {
        let prev = self.on_decision.take();
        self.request = Some(req);
        self.on_decision = Some(on_decision);
        prev
    }

    /// Resolve and remove the active permission request, returning its callback (if any) together
    /// with the chosen decision so the caller can invoke it outside any `RefCell` borrow.
    pub(crate) fn resolve(&mut self, allow: bool) -> Option<(PermissionDecisionCallback, bool)> {
        self.request = None;
        self.on_decision.take().map(|cb| (cb, allow))
    }

    /// Clear any active permission request, returning its pending callback (if any) so the caller
    /// can resolve it with `false` outside any `RefCell` borrow.
    pub(crate) fn clear(&mut self) -> Option<PermissionDecisionCallback> {
        self.request = None;
        self.on_decision.take()
    }

    #[must_use]
    pub(crate) fn is_active(&self) -> bool {
        self.request.is_some()
    }
}

impl Drop for PendingPermissionSlot {
    fn drop(&mut self) {
        if let Some(cb) = self.on_decision.take() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(false)));
        }
    }
}

/// Height reserved for the inline permission prompt strip (`0.0` when inactive).
#[must_use]
pub(crate) const fn permission_bar_height(has_permission: bool, has_detail: bool) -> f64 {
    if !has_permission {
        0.0
    } else if has_detail {
        PERMISSION_BAR_HEIGHT_WITH_DETAIL
    } else {
        PERMISSION_BAR_HEIGHT_SINGLE
    }
}

/// Computed top-left flipped layout regions inside an expanded HUD card (`HudChromeView`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HudExpandedLayout {
    pub permission_bar_top: f64,
    pub permission_bar_height: f64,
    pub body_top: f64,
    pub body_height: f64,
    pub footer_top: f64,
}

/// Clamp a measured composer text height into the comfortable multi-line range
/// (`MIN_INPUT_HEIGHT..=MAX_INPUT_HEIGHT`, ~1 to ~5 visible lines before scrolling).
#[must_use]
pub(crate) fn compute_input_height(content_height: f64) -> f64 {
    if !content_height.is_finite() {
        return MIN_INPUT_HEIGHT;
    }
    content_height.clamp(MIN_INPUT_HEIGHT, MAX_INPUT_HEIGHT)
}

/// Compute the dynamic top command bar height hosting the auto-growing composer
/// (`60.0pt` for a single line, growing smoothly up to `144.0pt` for 5 lines).
#[must_use]
pub(crate) fn compute_command_bar_height(input_height: f64) -> f64 {
    let clamped_input = compute_input_height(input_height);
    (clamped_input + INPUT_V_MARGIN * 2.0)
        .clamp(COMMAND_BAR_HEIGHT, MAX_INPUT_HEIGHT + INPUT_V_MARGIN * 2.0)
}

/// Compute non-overlapping vertical regions for an expanded HUD card (dynamic command bar ->
/// optional permission strip -> scrollable body -> 32pt footer).
#[must_use]
pub(crate) fn compute_expanded_layout(
    height: f64,
    command_bar_height: f64,
    has_permission: bool,
    has_permission_detail: bool,
) -> HudExpandedLayout {
    let bar_h =
        command_bar_height.clamp(COMMAND_BAR_HEIGHT, MAX_INPUT_HEIGHT + INPUT_V_MARGIN * 2.0);
    let perm_h = permission_bar_height(has_permission, has_permission_detail);
    let permission_bar_top = bar_h + 1.0;
    let body_top = if perm_h > 0.0 {
        bar_h + perm_h + 1.0
    } else {
        bar_h + 1.0
    };
    let footer_top = (height - FOOTER_HEIGHT).max(body_top);
    let body_height = (footer_top - body_top - 1.0).max(0.0);
    HudExpandedLayout {
        permission_bar_top,
        permission_bar_height: perm_h,
        body_top,
        body_height,
        footer_top,
    }
}

/// Format the live working status string with elapsed seconds and optional step count
/// (e.g. `"Working · 12s · step 4"`, `"Working · 4s"`, or `"Waiting for approval · 12s"`).
#[must_use]
pub fn format_working_status(elapsed_secs: u64, step_count: usize, phase: Option<&str>) -> String {
    let base = phase
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_text(s, 40))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Working".to_string());
    if step_count > 0 {
        format!("{base} · {elapsed_secs}s · step {step_count}")
    } else {
        format!("{base} · {elapsed_secs}s")
    }
}

/// Whether the HUD should expand below the 60pt single-row command bar, including when an inline
/// permission prompt is active.
#[must_use]
pub(crate) fn should_expand_hud_with_permission(
    working: bool,
    activity_lines: &[String],
    response_text: &str,
    has_permission: bool,
) -> bool {
    working || has_permission || !activity_lines.is_empty() || !response_text.trim().is_empty()
}

/// Compute adaptive HUD panel height:
/// - `60.0pt` single-row Spotlight command bar when idle with no activity or reply
/// - `176.0..=560.0pt` expanded view when working, showing live step trace, or showing a reply
#[cfg(test)]
#[must_use]
pub(crate) fn hud_panel_height_for_state(
    working: bool,
    activity_lines: &[String],
    response_text: &str,
    panel_width: f64,
) -> f64 {
    hud_panel_height_for_state_with_permission(
        working,
        activity_lines,
        response_text,
        false,
        false,
        panel_width,
    )
}

/// Compute adaptive HUD panel height including an optional inline Allow / Deny permission strip
/// and dynamic multi-line composer height, clamped cleanly to `MIN_EXPANDED_HEIGHT..=MAX_EXPANDED_HEIGHT`.
#[cfg(test)]
#[must_use]
pub(crate) fn hud_panel_height_for_state_with_permission(
    working: bool,
    activity_lines: &[String],
    response_text: &str,
    has_permission: bool,
    has_permission_detail: bool,
    panel_width: f64,
) -> f64 {
    hud_panel_height_for_full_state(
        working,
        &[],
        None,
        None,
        activity_lines,
        response_text,
        None,
        has_permission,
        has_permission_detail,
        MIN_INPUT_HEIGHT,
        panel_width,
    )
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn hud_panel_height_for_full_state(
    working: bool,
    transcript: &[HudTurn],
    current_prompt: Option<&str>,
    ephemeral_ack: Option<&str>,
    activity_lines: &[String],
    response_text: &str,
    notice_banner: Option<&str>,
    has_permission: bool,
    has_permission_detail: bool,
    input_height: f64,
    panel_width: f64,
) -> f64 {
    let bar_h = compute_command_bar_height(input_height);
    let has_prompt = current_prompt.is_some_and(|p| !p.trim().is_empty());
    let has_notice = notice_banner.is_some_and(|n| !n.trim().is_empty());
    let expanded =
        should_expand_hud_with_permission(working, activity_lines, response_text, has_permission)
            || !transcript.is_empty()
            || has_prompt
            || has_notice;
    if !expanded {
        return bar_h;
    }

    let usable_width = (panel_width - (BODY_H_INSET + BODY_TEXT_INSET_X) * 2.0 - 16.0).max(200.0);
    let body_chars_per_line = (usable_width / 7.4).floor().max(24.0) as usize;

    let mut content_h = 0.0;
    let has_activity = !activity_lines.is_empty();
    let trimmed_reply = response_text.trim();
    let has_reply = !trimmed_reply.is_empty();
    let active_ack = if working && !has_reply {
        ephemeral_ack.map(str::trim).filter(|s| !s.is_empty())
    } else {
        None
    };

    for turn in transcript {
        if let Some(prompt) = turn
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let lines = prompt.chars().count().max(1).div_ceil(body_chars_per_line);
            content_h += lines.min(4) as f64 * 19.0 + 6.0;
        }
        let reply = turn.reply.trim();
        if !reply.is_empty() {
            let mut visual_lines = 0usize;
            for raw_line in reply.lines() {
                visual_lines += raw_line
                    .chars()
                    .count()
                    .max(1)
                    .div_ceil(body_chars_per_line);
                if visual_lines >= 12 {
                    break;
                }
            }
            content_h += visual_lines.max(1) as f64 * 20.5 + 12.0;
        }
    }

    if let Some(prompt) = current_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        let mut visual_lines = 0usize;
        for raw_line in prompt.lines() {
            visual_lines += raw_line
                .chars()
                .count()
                .max(1)
                .div_ceil(body_chars_per_line);
            if visual_lines >= 6 {
                break;
            }
        }
        content_h += visual_lines.max(1) as f64 * 19.5 + 10.0;
    }

    if let Some(ack) = active_ack {
        let ack_lines = ack
            .chars()
            .count()
            .max(1)
            .div_ceil(body_chars_per_line)
            .clamp(1, 3);
        content_h += ack_lines as f64 * 19.0 + if has_activity { 8.0 } else { 4.0 };
    }

    if has_activity {
        let mono_chars_per_line = (usable_width / 7.0).floor().max(24.0) as usize;
        let mut activity_visual_lines = 0usize;
        for line in activity_lines {
            let len = line.chars().count();
            activity_visual_lines += len.max(1).div_ceil(mono_chars_per_line);
        }
        content_h += activity_visual_lines as f64 * 17.5;
    }

    if has_activity && has_reply {
        content_h += 12.0;
    }

    if has_reply {
        let mut reply_visual_lines = 0usize;
        for raw_line in trimmed_reply.lines() {
            let len = raw_line.chars().count();
            reply_visual_lines += len.max(1).div_ceil(body_chars_per_line);
            if reply_visual_lines >= 24 {
                break;
            }
        }
        let code_block_overhead = count_fenced_code_blocks(trimmed_reply) as f64 * 32.0;
        content_h += reply_visual_lines.max(1) as f64 * 20.5 + code_block_overhead;
    } else if active_ack.is_none() && !has_activity && working {
        // Working placeholder ("Thinking…") before the first step or token arrives.
        content_h += 24.0;
    }

    if let Some(notice) = notice_banner.map(str::trim).filter(|s| !s.is_empty()) {
        let lines = notice.lines().count().clamp(1, 4);
        content_h += lines as f64 * 18.0 + 10.0;
    }

    let has_current_section = has_prompt || has_activity || has_reply || working;
    if !transcript.is_empty() && has_current_section {
        // Subtle "Earlier" section label + vertical breathing room above archived turns.
        content_h += 24.0;
    }

    let perm_h = permission_bar_height(has_permission, has_permission_detail);
    let body_padding = if content_h > 0.0 {
        BODY_TEXT_INSET_Y * 2.0
    } else {
        0.0
    };
    let min_h = MIN_EXPANDED_HEIGHT.max(bar_h + perm_h + FOOTER_HEIGHT + 72.0);
    let total = bar_h + perm_h + body_padding + content_h + FOOTER_HEIGHT + 8.0;
    total.clamp(min_h.min(MAX_EXPANDED_HEIGHT), MAX_EXPANDED_HEIGHT)
}

/// Compute adaptive HUD panel height from reply text alone (collapses to `60.0pt` when empty).
#[cfg(test)]
#[must_use]
pub(crate) fn hud_panel_height_for_text(text: &str, panel_width: f64) -> f64 {
    hud_panel_height_for_state(false, &[], text, panel_width)
}

fn matches_model_family(slug: &str, canonical: &str) -> bool {
    let lowered = slug.trim().to_ascii_lowercase();
    lowered == canonical
        || lowered
            .strip_prefix(canonical)
            .is_some_and(|rest| rest.starts_with('-'))
}

/// Cycle through the primary Copilot models (`gemini-4-hydrogen` -> `gemini-helium` -> `gemini-4-neon`).
#[must_use]
pub(crate) fn next_model_in_cycle(current_slug: &str) -> (&'static str, &'static str) {
    if matches_model_family(current_slug, MODEL_HYDROGEN_SLUG) {
        (MODEL_HELIUM_SLUG, "Helium")
    } else if matches_model_family(current_slug, MODEL_HELIUM_SLUG) {
        (MODEL_NEON_SLUG, "Neon")
    } else {
        (MODEL_HYDROGEN_SLUG, "Hydrogen")
    }
}

/// Derive a crisp short chip label from a model slug and optional explicit label.
#[must_use]
pub(crate) fn short_model_label(slug: &str, explicit_label: Option<&str>) -> String {
    if let Some(label) = explicit_label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_text(s, 16))
        && !label.is_empty()
    {
        return label;
    }
    let lowered = slug.trim().to_ascii_lowercase();
    if lowered.contains("hydrogen") {
        "Hydrogen".to_string()
    } else if lowered.contains("helium") {
        "Helium".to_string()
    } else if lowered.contains("neon") {
        "Neon".to_string()
    } else {
        let stripped = lowered
            .strip_prefix("gemini-4-")
            .or_else(|| lowered.strip_prefix("gemini-"))
            .unwrap_or(lowered.as_str());
        let clean = sanitize_text(stripped, 16);
        if clean.is_empty() {
            "Hydrogen".to_string()
        } else {
            let mut chars = clean.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                None => "Hydrogen".to_string(),
            }
        }
    }
}

/// Format the dynamic macOS menu-bar title (`◈` when idle, `◈🎙` while listening for Copilot
/// voice, `◈✎` while dictating, `◈…` while loading/transcribing, `◈·` while working, `◈•N` when
/// unread notifications are waiting while idle).
#[must_use]
pub(crate) fn format_menu_bar_title_with_target(
    base_title: &str,
    working: bool,
    unread_notifications: usize,
    stt_phase: HudSttPhase,
    stt_target: HudSttTarget,
) -> String {
    let base = base_title.trim();
    let glyph = if base.is_empty() { "◈" } else { base };
    match stt_phase {
        HudSttPhase::Listening => match stt_target {
            HudSttTarget::Copilot => format!("{glyph}🎙"),
            HudSttTarget::Dictation => format!("{glyph}✎"),
        },
        HudSttPhase::Loading | HudSttPhase::Transcribing => format!("{glyph}…"),
        HudSttPhase::Idle => {
            if working {
                format!("{glyph}·")
            } else if unread_notifications > 0 {
                if unread_notifications > 9 {
                    format!("{glyph}•9+")
                } else {
                    format!("{glyph}•{unread_notifications}")
                }
            } else {
                glyph.to_string()
            }
        }
    }
}

/// Format the dynamic macOS menu-bar title (`◈` when idle, `◈🎙` while listening for voice,
/// `◈·` while working, `◈•N` when unread notifications are waiting while idle).
#[must_use]
pub(crate) fn format_menu_bar_title_with_voice(
    base_title: &str,
    working: bool,
    unread_notifications: usize,
    stt_phase: HudSttPhase,
) -> String {
    format_menu_bar_title_with_target(
        base_title,
        working,
        unread_notifications,
        stt_phase,
        HudSttTarget::Copilot,
    )
}

/// Format the dynamic macOS menu-bar title (`◈` when idle, `◈·` while working,
/// `◈•N` when unread notifications are waiting while idle).
#[must_use]
pub(crate) fn format_menu_bar_title_with_badge(
    base_title: &str,
    working: bool,
    unread_notifications: usize,
) -> String {
    format_menu_bar_title_with_voice(base_title, working, unread_notifications, HudSttPhase::Idle)
}

/// Format the dynamic macOS menu-bar title (`◈` when idle, `◈·` while working).
#[must_use]
pub(crate) fn format_menu_bar_title(base_title: &str, working: bool) -> String {
    format_menu_bar_title_with_badge(base_title, working, 0)
}

/// Format a token count compactly as a bare number (`0`, `420`, `17.7k`, `1.50M`).
#[must_use]
pub(crate) fn format_compact_tokens(tokens: u64) -> String {
    if tokens < 1_000 {
        tokens.to_string()
    } else if tokens < 1_000_000 {
        format!("{:.1}k", tokens as f64 / 1_000.0)
    } else {
        format!("{:.2}M", tokens as f64 / 1_000_000.0)
    }
}

/// Format a token count compactly for legacy status headers.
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

/// Compact archived conversation turn retained in the scrollable HUD transcript until `Reset`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct HudTurn {
    pub prompt: Option<String>,
    pub reply: String,
}

/// Pure-Rust view model backing the native macOS HUD, shared by `HudHandle::set_status`,
/// `HudHandle::push_live_update`, and unit tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HudViewModel {
    pub working: bool,
    pub phase_label: Option<String>,
    pub turn_elapsed_secs: Option<u64>,
    pub turn_step_count: usize,
    pub pending_permission: Option<HudPermissionDisplay>,
    pub model_slug: String,
    pub model_label: String,
    pub context_tokens: u64,
    pub cached_tokens: u64,
    pub tracked_threads: usize,
    pub unread_notifications: usize,
    pub transcript: Vec<HudTurn>,
    pub current_prompt: Option<String>,
    pub ephemeral_ack: Option<String>,
    pub activity_lines: Vec<String>,
    pub response_text: String,
    /// Optional quiet notice banner set by explicit `show_toast` calls without touching
    /// `transcript`, `activity_lines`, or `response_text`.
    pub notice_banner: Option<String>,
    pub pinned: bool,
    pub tts_enabled: bool,
    pub tts_loading: bool,
    pub tts_speaking: bool,
    pub sandbox_bypass: bool,
    pub stt_phase: HudSttPhase,
    pub stt_target: HudSttTarget,
    /// Quantized normalized mic RMS amplitude (`0..=100` -> `0.0..=1.0`).
    pub stt_rms_pct: u8,
}

impl Default for HudViewModel {
    fn default() -> Self {
        Self {
            working: false,
            phase_label: None,
            turn_elapsed_secs: None,
            turn_step_count: 0,
            pending_permission: None,
            model_slug: MODEL_HYDROGEN_SLUG.to_string(),
            model_label: "Hydrogen".to_string(),
            context_tokens: 0,
            cached_tokens: 0,
            tracked_threads: 0,
            unread_notifications: 0,
            transcript: Vec::new(),
            current_prompt: None,
            ephemeral_ack: None,
            activity_lines: Vec::new(),
            response_text: String::new(),
            notice_banner: None,
            pinned: false,
            tts_enabled: false,
            tts_loading: false,
            tts_speaking: false,
            sandbox_bypass: false,
            stt_phase: HudSttPhase::Idle,
            stt_target: HudSttTarget::Copilot,
            stt_rms_pct: 0,
        }
    }
}

impl HudViewModel {
    pub(crate) fn has_pending_permission(&self) -> bool {
        self.pending_permission.is_some()
    }

    pub(crate) fn has_pending_permission_detail(&self) -> bool {
        self.pending_permission
            .as_ref()
            .is_some_and(|p| p.detail_line.is_some())
    }

    pub(crate) fn is_expanded(&self) -> bool {
        should_expand_hud_with_permission(
            self.working,
            &self.activity_lines,
            &self.response_text,
            self.has_pending_permission(),
        ) || !self.transcript.is_empty()
            || self
                .current_prompt
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty())
            || self
                .notice_banner
                .as_deref()
                .is_some_and(|n| !n.trim().is_empty())
    }

    pub(crate) fn target_panel_height(&self, panel_width: f64, input_height: f64) -> f64 {
        hud_panel_height_for_full_state(
            self.working,
            &self.transcript,
            self.current_prompt.as_deref(),
            self.ephemeral_ack.as_deref(),
            &self.activity_lines,
            &self.response_text,
            self.notice_banner.as_deref(),
            self.has_pending_permission(),
            self.has_pending_permission_detail(),
            input_height,
            panel_width,
        )
    }

    /// Archive any prior completed exchange into the bounded rolling transcript and start a new
    /// user turn with the given prompt.
    pub(crate) fn begin_user_turn(&mut self, prompt: String) {
        let prev_reply = self.response_text.trim().to_string();
        let prev_prompt = self
            .current_prompt
            .take()
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty());
        if !prev_reply.is_empty() || prev_prompt.is_some() {
            self.transcript.push(HudTurn {
                prompt: prev_prompt,
                reply: prev_reply,
            });
            if self.transcript.len() > MAX_TRANSCRIPT_TURNS {
                let excess = self.transcript.len() - MAX_TRANSCRIPT_TURNS;
                self.transcript.drain(0..excess);
            }
        }
        let cleaned_prompt = sanitize_multiline_reply(&prompt);
        self.current_prompt = (!cleaned_prompt.is_empty()).then_some(cleaned_prompt);
        self.working = true;
        self.phase_label = Some("Thinking…".to_string());
        self.ephemeral_ack = None;
        self.activity_lines.clear();
        self.response_text.clear();
        self.notice_banner = None;
    }

    /// Stable hash of all fields rendered into `body_view` so metadata-only updates (such as
    /// background `tracked_threads` badge refreshes) can skip rewriting `NSTextStorage` and
    /// preserve the user's scroll position.
    #[must_use]
    pub(crate) fn body_content_signature(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.transcript.hash(&mut hasher);
        self.current_prompt.hash(&mut hasher);
        let active_ack = if self.working && self.response_text.trim_end().is_empty() {
            self.ephemeral_ack.as_deref()
        } else {
            None
        };
        active_ack.hash(&mut hasher);
        self.activity_lines.hash(&mut hasher);
        self.response_text.hash(&mut hasher);
        self.notice_banner.hash(&mut hasher);
        // Only the working placeholder text depends on working/phase_label when reply & activity are empty.
        let show_placeholder = self.working
            && active_ack.is_none()
            && self.activity_lines.is_empty()
            && self.response_text.trim_end().is_empty();
        show_placeholder.hash(&mut hasher);
        if show_placeholder {
            self.phase_label.hash(&mut hasher);
        }
        hasher.finish()
    }

    pub(crate) fn apply_live_update(&mut self, update: HudLiveUpdate) {
        let clears_notice = update.working
            || update.phase_label.is_some()
            || update.model_slug.is_some()
            || update.model_label.is_some()
            || update.activity_lines.is_some()
            || update.reply_text.is_some()
            || update.append_reply_delta.is_some()
            || update.ephemeral_ack.is_some();
        if clears_notice {
            self.notice_banner = None;
        }

        let working_changed = self.working != update.working;
        self.working = update.working;

        match update.phase_label {
            Some(phase) => {
                let trimmed = phase.trim();
                self.phase_label = (!trimmed.is_empty()).then(|| sanitize_text(trimmed, 48));
            }
            None if working_changed => {
                self.phase_label = None;
            }
            None => {}
        }

        let explicit_label = update.model_label.as_deref();
        if let Some(slug) = update.model_slug {
            let trimmed = slug.trim();
            if !trimmed.is_empty() {
                self.model_slug = sanitize_text(trimmed, 48);
                self.model_label = short_model_label(&self.model_slug, explicit_label);
            }
        } else if explicit_label.is_some() {
            self.model_label = short_model_label(&self.model_slug, explicit_label);
        }

        if let Some(ctx) = update.context_tokens {
            self.context_tokens = ctx;
        }
        if let Some(cached) = update.cached_tokens {
            self.cached_tokens = cached;
        }
        if let Some(threads) = update.tracked_threads {
            self.tracked_threads = threads;
        }
        if let Some(lines) = update.activity_lines {
            self.activity_lines = sanitize_activity_lines(&lines);
        }
        if let Some(reply) = update.reply_text {
            self.response_text = sanitize_multiline_reply(&reply);
        }
        if let Some(delta) = update.append_reply_delta {
            append_sanitized_reply_delta(&mut self.response_text, &delta);
        }
        if let Some(ack) = update.ephemeral_ack {
            let trimmed = ack.trim();
            self.ephemeral_ack = (!trimmed.is_empty()).then(|| sanitize_text(trimmed, 120));
        }
        if !self.working || !self.response_text.trim_end().is_empty() {
            self.ephemeral_ack = None;
        }
    }

    /// Update `phase_label` with a subtle status hint only when idle (`!self.working`),
    /// intentionally preserving any active `notice_banner` toast.
    pub(crate) fn apply_idle_phase_hint(&mut self, label: &str) -> bool {
        if self.working {
            return false;
        }
        let trimmed = label.trim();
        if trimmed.is_empty() {
            return false;
        }
        self.phase_label = Some(sanitize_text(trimmed, 48));
        true
    }

    pub(crate) fn apply_status_update(&mut self, status: HudStatusUpdate) {
        let clearing_reply = status
            .reply_text
            .as_deref()
            .is_some_and(|text| text.trim().is_empty());
        let phase = status
            .phase_label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| sanitize_text(s, 48));
        self.working = status.working;
        self.phase_label = phase;
        self.context_tokens = status.token_count;
        self.cached_tokens = 0;
        self.tracked_threads = status.tracked_threads;
        if let Some(reply) = status.reply_text {
            self.response_text = sanitize_multiline_reply(&reply);
        }
        if !self.working || !self.response_text.trim_end().is_empty() {
            self.ephemeral_ack = None;
        }
        if !status.working && clearing_reply {
            self.transcript.clear();
            self.current_prompt = None;
            self.ephemeral_ack = None;
            self.activity_lines.clear();
            self.notice_banner = None;
        }
    }

    pub(crate) fn apply_local_reset(&mut self) {
        self.working = false;
        self.phase_label = None;
        self.turn_elapsed_secs = None;
        self.turn_step_count = 0;
        self.pending_permission = None;
        self.context_tokens = 0;
        self.cached_tokens = 0;
        self.transcript.clear();
        self.current_prompt = None;
        self.ephemeral_ack = None;
        self.activity_lines.clear();
        self.response_text.clear();
        self.notice_banner = None;
    }

    pub(crate) fn select_model(&mut self, slug: &str, label: &str) {
        self.model_slug = slug.to_string();
        self.model_label = label.to_string();
        self.notice_banner = None;
    }

    pub(crate) fn cycle_model(&mut self) -> (&'static str, &'static str) {
        let (slug, label) = next_model_in_cycle(&self.model_slug);
        self.select_model(slug, label);
        (slug, label)
    }

    /// Record a non-blocking notice in `notice_banner` without ever overwriting or polluting
    /// the user's chat transcript (`transcript`, `activity_lines`, or `response_text`).
    pub(crate) fn apply_toast(&mut self, title: &str, body: &str) -> bool {
        let formatted = format_toast_text(title, body);
        if formatted.is_empty() {
            return false;
        }
        self.notice_banner = Some(formatted);
        true
    }

    /// Return the best text to copy when the user clicks the footer `Copy` button.
    #[must_use]
    pub(crate) fn copyable_text(&self) -> Option<String> {
        let reply = self.response_text.trim();
        if !reply.is_empty() {
            return Some(reply.to_string());
        }
        if !self.activity_lines.is_empty() {
            return Some(self.activity_lines.join("\n"));
        }
        None
    }
}

fn format_vm_phase_prefix(vm: &HudViewModel, default_working: &str) -> String {
    if vm.pending_permission.is_some() {
        return match vm.turn_elapsed_secs {
            Some(elapsed) => format_working_status(elapsed, 0, Some("Waiting for approval")),
            None => "Waiting for approval".to_string(),
        };
    }

    if vm.working {
        if let Some(elapsed) = vm.turn_elapsed_secs {
            return format_working_status(elapsed, vm.turn_step_count, vm.phase_label.as_deref());
        }
        if vm.turn_step_count > 0 {
            return format_working_status(0, vm.turn_step_count, vm.phase_label.as_deref());
        }
    }

    vm.phase_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_text(s, 40))
        .unwrap_or_else(|| {
            if vm.working {
                default_working.to_string()
            } else {
                "Idle".to_string()
            }
        })
}

/// Format the compact 11.5pt footer status string:
/// - While working with live timer: `Working · 12s · step 4 · 17.7k ctx`
/// - While waiting for approval: `Waiting for approval · 12s · 17.7k ctx`
/// - While idle: `Idle · 19.9k ctx (15.6k cached) · 0 tok/s`
/// - Appends `· N thread(s)` when `tracked_threads > 0`
#[must_use]
pub(crate) fn format_footer_status(vm: &HudViewModel) -> String {
    let phase = format_vm_phase_prefix(vm, "Thinking…");

    let ctx_str = format_compact_tokens(vm.context_tokens);
    let token_part = if vm.cached_tokens > 0 {
        format!(
            "{ctx_str} ctx ({} cached)",
            format_compact_tokens(vm.cached_tokens)
        )
    } else {
        format!("{ctx_str} ctx")
    };

    let mut out = format!("{phase} · {token_part}");
    if !vm.working && vm.pending_permission.is_none() {
        out.push_str(" · 0 tok/s");
    }
    if let Some(badge) = format_tracked_threads_badge(vm.tracked_threads) {
        out.push_str(" · ");
        out.push_str(&badge);
    }
    if vm.sandbox_bypass {
        out.push_str(" · ⚠ Bypass");
    }
    out
}

/// Format the live informational status line shown inside the `NSStatusBar` dropdown menu.
#[must_use]
pub(crate) fn format_menu_status_from_model(vm: &HudViewModel) -> String {
    let phase = format_vm_phase_prefix(vm, "Working…");
    let ctx = format_compact_tokens(vm.context_tokens);
    let mut out = format!("{phase} · {ctx} ctx · {}", vm.model_label);
    if let Some(badge) = format_tracked_threads_badge(vm.tracked_threads) {
        out.push_str(" · ");
        out.push_str(&badge);
    }
    if vm.sandbox_bypass {
        out.push_str(" · ⚠ Bypass");
    }
    out
}

/// Format the legacy top status bar string (kept for existing tests and diagnostics).
#[cfg_attr(not(test), allow(dead_code))]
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

/// Format the legacy menu-bar status line from a [`HudStatusUpdate`].
#[cfg_attr(not(test), allow(dead_code))]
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

/// Sanitize and format a non-blocking toast title + body for display in the HUD body.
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

/// Sanitize and bound activity trace lines (keeps the latest `MAX_ACTIVITY_LINES` non-empty entries).
#[must_use]
pub(crate) fn sanitize_activity_lines(lines: &[String]) -> Vec<String> {
    let cleaned: Vec<String> = lines
        .iter()
        .map(|line| sanitize_text(line.trim(), MAX_ACTIVITY_LINE_CHARS))
        .filter(|line| !line.is_empty())
        .collect();
    if cleaned.len() > MAX_ACTIVITY_LINES {
        cleaned[cleaned.len() - MAX_ACTIVITY_LINES..].to_vec()
    } else {
        cleaned
    }
}

/// Sanitize a multi-line reply string while preserving indentation, internal spacing, and
/// intentional newlines consistently with streaming deltas (capped to prevent unbounded growth).
#[must_use]
fn sanitize_multiline_reply(text: &str) -> String {
    let joined = text
        .lines()
        .take(MAX_REPLY_LINES)
        .map(|line| sanitize_stream_chunk(line.trim_end()))
        .collect::<Vec<_>>()
        .join("\n");
    let trimmed = joined.trim_matches(|c| c == '\n' || c == '\r');
    truncate_to_max_chars(trimmed, MAX_REPLY_CHARS)
}

/// Append a streaming token delta without stripping meaningful leading/trailing spaces or newlines.
pub(crate) fn append_sanitized_reply_delta(buf: &mut String, delta: &str) {
    if delta.is_empty() {
        return;
    }
    let cleaned = sanitize_stream_chunk(delta);
    if cleaned.is_empty() {
        return;
    }
    let current_chars = buf.chars().count();
    if current_chars >= MAX_REPLY_CHARS {
        return;
    }
    let remaining = MAX_REPLY_CHARS - current_chars;
    for ch in cleaned.chars().take(remaining) {
        buf.push(ch);
    }
}

/// Strip dangerous control/bidi characters from a streaming chunk while keeping `\n`, `\t`, and spaces.
#[must_use]
fn sanitize_stream_chunk(chunk: &str) -> String {
    let mut out = String::with_capacity(chunk.len());
    for ch in chunk.chars() {
        if ch == '\r' {
            continue;
        }
        if ch == '\n' || ch == '\t' {
            out.push(ch);
            continue;
        }
        if ch.is_control() || is_bidi_or_format_char(ch) {
            continue;
        }
        out.push(ch);
    }
    out
}

const fn is_bidi_or_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{200E}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

fn truncate_to_max_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_string(),
        None => s.to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActivityTone {
    Success,
    Error,
    Active,
    Neutral,
}

fn classify_activity_line(line: &str) -> ActivityTone {
    let trimmed = line.trim_start();
    if trimmed.starts_with('✓') || trimmed.starts_with('✔') {
        ActivityTone::Success
    } else if trimmed.starts_with('✗')
        || trimmed.starts_with('✕')
        || trimmed.starts_with('✖')
        || trimmed.starts_with('!')
    {
        ActivityTone::Error
    } else if trimmed
        .chars()
        .next()
        .is_some_and(|c| matches!(c, '⠋'..='⠏' | '•' | '…' | '◉'))
        || trimmed.starts_with("Working")
        || trimmed.starts_with("Thinking")
    {
        ActivityTone::Active
    } else {
        ActivityTone::Neutral
    }
}

/// Ordered visual sections rendered top-to-bottom inside the HUD scrollable body.
///
/// The active/latest turn is always pinned at the top (with the latest reply directly beneath
/// the active prompt and above any completed step trace), followed by archived prior turns in
/// reverse-chronological order (newest archived first, oldest at the bottom).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HudBodySection<'a> {
    Notice(&'a str),
    CurrentPrompt(&'a str),
    CurrentReply(&'a str),
    EphemeralAck(&'a str),
    WorkingHint(&'a str),
    ActivityLines(&'a [String]),
    EarlierDivider,
    ArchivedTurn {
        prompt: Option<&'a str>,
        reply: &'a str,
    },
}

#[must_use]
pub(crate) fn plan_body_sections(vm: &HudViewModel) -> Vec<HudBodySection<'_>> {
    let mut sections = Vec::new();

    if let Some(notice) = vm
        .notice_banner
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sections.push(HudBodySection::Notice(notice));
    }

    let current_prompt = vm
        .current_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let has_activity = !vm.activity_lines.is_empty();
    let trimmed_reply = vm.response_text.trim_end();
    let has_reply = !trimmed_reply.is_empty();
    let ephemeral_ack = if vm.working && !has_reply {
        vm.ephemeral_ack
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    let has_working_hint = vm.working && !has_activity && !has_reply && ephemeral_ack.is_none();
    let has_current_section = current_prompt.is_some()
        || has_activity
        || has_reply
        || ephemeral_ack.is_some()
        || has_working_hint;

    // 1. Active / latest turn pinned at the top so the newest response is immediately visible.
    if let Some(prompt) = current_prompt {
        sections.push(HudBodySection::CurrentPrompt(prompt));
    }
    if has_reply {
        sections.push(HudBodySection::CurrentReply(trimmed_reply));
    } else if let Some(ack) = ephemeral_ack {
        sections.push(HudBodySection::EphemeralAck(ack));
    } else if has_working_hint {
        let hint_text = vm
            .phase_label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Thinking…");
        sections.push(HudBodySection::WorkingHint(hint_text));
    }
    if has_activity {
        sections.push(HudBodySection::ActivityLines(&vm.activity_lines));
    }

    // 2. Prior turns below in reverse-chronological order (most recent previous turn first).
    let archived: Vec<(Option<&str>, &str)> = vm
        .transcript
        .iter()
        .rev()
        .filter_map(|turn| {
            let prompt = turn
                .prompt
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let reply = turn.reply.trim_end();
            (prompt.is_some() || !reply.is_empty()).then_some((prompt, reply))
        })
        .collect();

    if !archived.is_empty() {
        if has_current_section {
            sections.push(HudBodySection::EarlierDivider);
        }
        for (prompt, reply) in archived {
            sections.push(HudBodySection::ArchivedTurn { prompt, reply });
        }
    }

    sections
}

/// Whether a live update should snap the HUD body scroll view back to the top so the latest
/// turn or reply is immediately visible without fighting manual scrolling during mid-stream
/// deltas or quiet metadata-only refreshes.
#[must_use]
pub(crate) const fn should_scroll_body_to_top_on_live_update(
    was_working: bool,
    had_reply: bool,
    update_working: bool,
    has_reply_replacement: bool,
    has_reply_now: bool,
    has_activity_update: bool,
) -> bool {
    (!was_working && update_working)
        || has_reply_replacement
        || (!had_reply && has_reply_now)
        || (!had_reply && !has_reply_now && has_activity_update)
}

#[cfg(test)]
fn srgb_channel_to_linear(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
fn relative_luminance_srgb(rgb: (f64, f64, f64)) -> f64 {
    0.2126 * srgb_channel_to_linear(rgb.0)
        + 0.7152 * srgb_channel_to_linear(rgb.1)
        + 0.0722 * srgb_channel_to_linear(rgb.2)
}

#[cfg(test)]
fn composite_rgba_over_rgb(fg: (f64, f64, f64, f64), bg: (f64, f64, f64)) -> (f64, f64, f64) {
    let a = fg.3.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    (
        fg.0 * a + bg.0 * inv,
        fg.1 * a + bg.1 * inv,
        fg.2 * a + bg.2 * inv,
    )
}

/// Compute the WCAG 2.1 contrast ratio of `fg` painted over `scrim` (and any optional stacked
/// intermediate surface fills such as a pill or permission-strip tint) over an opaque `backdrop`
/// (e.g. pure white `(1.0, 1.0, 1.0)` for bright slides or pure black `(0.0, 0.0, 0.0)`).
#[cfg(test)]
pub(crate) fn composited_contrast_ratio_over_layers(
    fg: (f64, f64, f64, f64),
    layers: &[(f64, f64, f64, f64)],
    backdrop: (f64, f64, f64),
) -> f64 {
    let surface = layers
        .iter()
        .fold(backdrop, |bg, &layer| composite_rgba_over_rgb(layer, bg));
    let blended_fg = composite_rgba_over_rgb(fg, surface);
    let l1 = relative_luminance_srgb(blended_fg);
    let l2 = relative_luminance_srgb(surface);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

#[cfg(test)]
pub(crate) fn composited_contrast_ratio_over_backdrop(
    fg: (f64, f64, f64, f64),
    scrim: (f64, f64, f64, f64),
    backdrop: (f64, f64, f64),
) -> f64 {
    composited_contrast_ratio_over_layers(fg, &[scrim], backdrop)
}

// ---------------------------------------------------------------------------
// Single reusable background scheduler for toast auto-hide, Copy reset & 1 Hz turn timer
// ---------------------------------------------------------------------------

struct HudTimerState {
    toast_deadline: Option<(u64, Instant)>,
    copy_reset_deadline: Option<(u64, Instant)>,
    code_copy_reset_deadline: Option<(u64, Instant)>,
    working_tick_deadline: Option<(u64, Instant)>,
    voice_pulse_deadline: Option<(u64, Instant)>,
}

struct HudTimerScheduler {
    state: Mutex<HudTimerState>,
    cv: Condvar,
}

static TOAST_GEN: AtomicU64 = AtomicU64::new(1);
static COPY_GEN: AtomicU64 = AtomicU64::new(1);
static CODE_COPY_GEN: AtomicU64 = AtomicU64::new(1);
static WORKING_TICK_GEN: AtomicU64 = AtomicU64::new(1);
static VOICE_PULSE_GEN: AtomicU64 = AtomicU64::new(1);
static HUD_TIMER_SCHEDULER: OnceLock<Arc<HudTimerScheduler>> = OnceLock::new();

fn hud_timer_scheduler() -> &'static Arc<HudTimerScheduler> {
    HUD_TIMER_SCHEDULER.get_or_init(|| {
        let sched = Arc::new(HudTimerScheduler {
            state: Mutex::new(HudTimerState {
                toast_deadline: None,
                copy_reset_deadline: None,
                code_copy_reset_deadline: None,
                working_tick_deadline: None,
                voice_pulse_deadline: None,
            }),
            cv: Condvar::new(),
        });
        let worker_sched = Arc::clone(&sched);
        let _ = std::thread::Builder::new()
            .name("desktop-hud-timer".into())
            .spawn(move || hud_timer_loop(worker_sched));
        sched
    })
}

fn schedule_toast_auto_hide(generation: u64, delay: Duration) {
    let sched = hud_timer_scheduler();
    if let Ok(mut guard) = sched.state.lock() {
        guard.toast_deadline = Some((generation, Instant::now() + delay));
        sched.cv.notify_all();
    }
}

fn cancel_toast_auto_hide() {
    TOAST_GEN.fetch_add(1, Ordering::AcqRel);
    if let Some(sched) = HUD_TIMER_SCHEDULER.get()
        && let Ok(mut guard) = sched.state.lock()
    {
        guard.toast_deadline = None;
        sched.cv.notify_all();
    }
}

fn schedule_copy_label_reset(generation: u64, delay: Duration) {
    let sched = hud_timer_scheduler();
    if let Ok(mut guard) = sched.state.lock() {
        guard.copy_reset_deadline = Some((generation, Instant::now() + delay));
        sched.cv.notify_all();
    }
}

fn schedule_code_copy_label_reset(generation: u64, delay: Duration) {
    let sched = hud_timer_scheduler();
    if let Ok(mut guard) = sched.state.lock() {
        guard.code_copy_reset_deadline = Some((generation, Instant::now() + delay));
        sched.cv.notify_all();
    }
}

fn schedule_working_tick_at(generation: u64, deadline: Instant) {
    let sched = hud_timer_scheduler();
    if let Ok(mut guard) = sched.state.lock() {
        guard.working_tick_deadline = Some((generation, deadline));
        sched.cv.notify_all();
    }
}

fn cancel_working_tick() {
    WORKING_TICK_GEN.fetch_add(1, Ordering::AcqRel);
    if let Some(sched) = HUD_TIMER_SCHEDULER.get()
        && let Ok(mut guard) = sched.state.lock()
    {
        guard.working_tick_deadline = None;
        sched.cv.notify_all();
    }
}

fn schedule_voice_pulse_at(generation: u64, deadline: Instant) {
    let sched = hud_timer_scheduler();
    if let Ok(mut guard) = sched.state.lock() {
        guard.voice_pulse_deadline = Some((generation, deadline));
        sched.cv.notify_all();
    }
}

fn cancel_voice_pulse() {
    VOICE_PULSE_GEN.fetch_add(1, Ordering::AcqRel);
    if let Some(sched) = HUD_TIMER_SCHEDULER.get()
        && let Ok(mut guard) = sched.state.lock()
    {
        guard.voice_pulse_deadline = None;
        sched.cv.notify_all();
    }
}

fn cancel_all_hud_timers() {
    TOAST_GEN.fetch_add(1, Ordering::AcqRel);
    COPY_GEN.fetch_add(1, Ordering::AcqRel);
    CODE_COPY_GEN.fetch_add(1, Ordering::AcqRel);
    WORKING_TICK_GEN.fetch_add(1, Ordering::AcqRel);
    VOICE_PULSE_GEN.fetch_add(1, Ordering::AcqRel);
    if let Some(sched) = HUD_TIMER_SCHEDULER.get()
        && let Ok(mut guard) = sched.state.lock()
    {
        guard.toast_deadline = None;
        guard.copy_reset_deadline = None;
        guard.code_copy_reset_deadline = None;
        guard.working_tick_deadline = None;
        guard.voice_pulse_deadline = None;
        sched.cv.notify_all();
    }
}

fn hud_timer_loop(sched: Arc<HudTimerScheduler>) {
    let Ok(mut guard) = sched.state.lock() else {
        return;
    };
    loop {
        let now = Instant::now();
        let mut fired_toast = None;
        let mut fired_copy = None;
        let mut fired_code_copy = None;
        let mut fired_working_tick = None;
        let mut fired_voice_pulse = None;

        if let Some((generation, deadline)) = guard.toast_deadline
            && now >= deadline
        {
            guard.toast_deadline = None;
            fired_toast = Some(generation);
        }
        if let Some((generation, deadline)) = guard.copy_reset_deadline
            && now >= deadline
        {
            guard.copy_reset_deadline = None;
            fired_copy = Some(generation);
        }
        if let Some((generation, deadline)) = guard.code_copy_reset_deadline
            && now >= deadline
        {
            guard.code_copy_reset_deadline = None;
            fired_code_copy = Some(generation);
        }
        if let Some((generation, deadline)) = guard.working_tick_deadline
            && now >= deadline
        {
            guard.working_tick_deadline = None;
            fired_working_tick = Some(generation);
        }
        if let Some((generation, deadline)) = guard.voice_pulse_deadline
            && now >= deadline
        {
            guard.voice_pulse_deadline = None;
            fired_voice_pulse = Some(generation);
        }

        if fired_toast.is_some()
            || fired_copy.is_some()
            || fired_code_copy.is_some()
            || fired_working_tick.is_some()
            || fired_voice_pulse.is_some()
        {
            drop(guard);
            if let Some(generation) = fired_toast {
                DispatchQueue::main().exec_async(move || {
                    if let Some(mtm) = MainThreadMarker::new() {
                        auto_hide_toast_if_matching_on_main(mtm, generation);
                    }
                });
            }
            if let Some(generation) = fired_copy {
                DispatchQueue::main().exec_async(move || {
                    if let Some(mtm) = MainThreadMarker::new() {
                        reset_copy_button_if_matching_on_main(mtm, generation);
                    }
                });
            }
            if let Some(generation) = fired_code_copy {
                DispatchQueue::main().exec_async(move || {
                    if let Some(mtm) = MainThreadMarker::new() {
                        reset_code_copy_button_if_matching_on_main(mtm, generation);
                    }
                });
            }
            if let Some(generation) = fired_working_tick {
                DispatchQueue::main().exec_async(move || {
                    if let Some(mtm) = MainThreadMarker::new() {
                        on_working_tick_on_main(mtm, generation);
                    }
                });
            }
            if let Some(generation) = fired_voice_pulse {
                DispatchQueue::main().exec_async(move || {
                    if let Some(mtm) = MainThreadMarker::new() {
                        on_voice_pulse_tick_on_main(mtm, generation);
                    }
                });
            }
            guard = match sched.state.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            continue;
        }

        let next_deadline = [
            guard.toast_deadline.map(|(_, d)| d),
            guard.copy_reset_deadline.map(|(_, d)| d),
            guard.code_copy_reset_deadline.map(|(_, d)| d),
            guard.working_tick_deadline.map(|(_, d)| d),
            guard.voice_pulse_deadline.map(|(_, d)| d),
        ]
        .into_iter()
        .flatten()
        .min();

        match next_deadline {
            None => {
                guard = match sched.cv.wait(guard) {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
            }
            Some(deadline) => {
                let wait_for = deadline.saturating_duration_since(Instant::now());
                guard = match sched.cv.wait_timeout(guard, wait_for) {
                    Ok((g, _)) => g,
                    Err(e) => e.into_inner().0,
                };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AppKit subclasses & delegates
// ---------------------------------------------------------------------------

thread_local! {
    /// Guard flag set during programmatic `setFrame` calls so `windowDidMove:` only records
    /// actual user drags and never re-enters `HUD_STATE`.
    static PROGRAMMATIC_MOVE: Cell<bool> = const { Cell::new(false) };
}

struct ProgrammaticMoveGuard {
    prev: bool,
}

impl ProgrammaticMoveGuard {
    fn enter() -> Self {
        let prev = PROGRAMMATIC_MOVE.with(|flag| flag.replace(true));
        Self { prev }
    }
}

impl Drop for ProgrammaticMoveGuard {
    fn drop(&mut self) {
        PROGRAMMATIC_MOVE.with(|flag| flag.set(self.prev));
    }
}

fn set_panel_frame_programmatic(panel: &HudPanel, frame: Rect, display: bool) {
    let _guard = ProgrammaticMoveGuard::enter();
    panel.setFrame_display(rect_to_ns_rect(frame), display);
    panel.invalidateShadow();
}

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

define_class!(
    #[unsafe(super(NSPanel))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudVoicePanel"]
    struct HudVoicePanel;

    impl HudVoicePanel {
        #[allow(non_snake_case)]
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key_window(&self) -> bool {
            false
        }

        #[allow(non_snake_case)]
        #[unsafe(method(canBecomeMainWindow))]
        fn can_become_main_window(&self) -> bool {
            false
        }
    }
);

impl HudVoicePanel {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: `initWithContentRect:styleMask:backing:defer:` is the designated `NSWindow` /
        // `NSPanel` initializer on a freshly allocated `HudVoicePanel`.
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

struct VoicePillIvars {
    stt_phase: Cell<HudSttPhase>,
    stt_target: Cell<HudSttTarget>,
    rms_pct: Cell<u8>,
    pulse_step: Cell<u8>,
    speaking: Cell<bool>,
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudVoicePillView"]
    #[ivars = VoicePillIvars]
    struct HudVoicePillView;

    impl HudVoicePillView {
        #[allow(non_snake_case)]
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[allow(non_snake_case)]
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[allow(non_snake_case)]
        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &NSEvent) {
            if is_synthetic_event(event) {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                click_voice_pill_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty_rect: NSRect) {
            let bounds = self.bounds();
            let phase = self.ivars().stt_phase.get();
            let target = self.ivars().stt_target.get();
            let is_dictation = matches!(target, HudSttTarget::Dictation);
            let rms = f32::from(self.ivars().rms_pct.get()) / 100.0;
            let pulse_step = self.ivars().pulse_step.get();
            let speaking = self.ivars().speaking.get();
            let radius = (bounds.size.height * 0.5).min(VOICE_PILL_CORNER_RADIUS);

            // High-contrast smoked dark capsule backing.
            let pill_bg =
                NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(bounds, radius, radius);
            srgb_color(HUD_VOICE_PILL_BG_RGBA).setFill();
            pill_bg.fill();

            let pulse_wave = ((f64::from(pulse_step) * 0.45).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
            let is_listening = matches!(phase, HudSttPhase::Listening);

            // Subtle inner glow wash reacting dynamically to speech energy while listening.
            // Copilot voice uses crimson; standalone system dictation uses emerald/teal so the
            // user can distinguish the two modes instantaneously.
            let wash_rect = NSRect::new(
                NSPoint::new(bounds.origin.x + 1.5, bounds.origin.y + 1.5),
                NSSize::new(
                    (bounds.size.width - 3.0).max(1.0),
                    (bounds.size.height - 3.0).max(1.0),
                ),
            );
            let wash_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                wash_rect,
                (radius - 1.5).max(1.0),
                (radius - 1.5).max(1.0),
            );
            if is_listening {
                let wash_alpha = 0.14 + f64::from(rms) * 0.16 + pulse_wave * 0.06;
                if is_dictation {
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.12, 0.80, 0.56, wash_alpha)
                        .setFill();
                } else {
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.95, 0.16, 0.24, wash_alpha)
                        .setFill();
                }
                wash_path.fill();
            } else if !matches!(phase, HudSttPhase::Idle) {
                let wash_alpha = 0.12 + pulse_wave * 0.08;
                NSColor::colorWithSRGBRed_green_blue_alpha(0.18, 0.52, 0.96, wash_alpha).setFill();
                wash_path.fill();
            }

            // Crisp glowing outer border ring.
            let border_rect = NSRect::new(
                NSPoint::new(bounds.origin.x + 1.25, bounds.origin.y + 1.25),
                NSSize::new(
                    (bounds.size.width - 2.5).max(1.0),
                    (bounds.size.height - 2.5).max(1.0),
                ),
            );
            let border_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                border_rect,
                (radius - 1.25).max(1.0),
                (radius - 1.25).max(1.0),
            );
            if is_listening {
                let border_alpha = if speaking {
                    0.96
                } else {
                    0.78 + pulse_wave * 0.18
                };
                if is_dictation {
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.22, 0.88, 0.62, border_alpha)
                        .setStroke();
                } else {
                    NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 0.32, 0.38, border_alpha)
                        .setStroke();
                }
            } else {
                let (r, g, b, a) = HUD_VOICE_BORDER_BLUE_RGBA;
                NSColor::colorWithSRGBRed_green_blue_alpha(r, g, b, a).setStroke();
            }
            border_path.setLineWidth(2.2);
            border_path.stroke();

            // Left glowing beacon dot with RMS-reactive halo ring.
            let center_y = bounds.size.height * 0.5;
            let dot_cx = 22.0;
            let halo_radius = if is_listening {
                7.5 + f64::from(rms) * 4.5 + pulse_wave * 1.8
            } else {
                7.0 + pulse_wave * 2.2
            };
            let halo_rect = NSRect::new(
                NSPoint::new(dot_cx - halo_radius, center_y - halo_radius),
                NSSize::new(halo_radius * 2.0, halo_radius * 2.0),
            );
            let halo = NSBezierPath::bezierPathWithOvalInRect(halo_rect);
            if is_listening {
                let halo_alpha = 0.24 + f64::from(rms) * 0.28 + pulse_wave * 0.10;
                if is_dictation {
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.18, 0.86, 0.60, halo_alpha)
                        .setFill();
                } else {
                    NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 0.26, 0.34, halo_alpha)
                        .setFill();
                }
            } else {
                let halo_alpha = 0.22 + pulse_wave * 0.14;
                NSColor::colorWithSRGBRed_green_blue_alpha(0.36, 0.74, 1.0, halo_alpha).setFill();
            }
            halo.fill();

            let core_r = 5.0;
            let core_rect = NSRect::new(
                NSPoint::new(dot_cx - core_r, center_y - core_r),
                NSSize::new(core_r * 2.0, core_r * 2.0),
            );
            let core = NSBezierPath::bezierPathWithOvalInRect(core_rect);
            if is_listening {
                if is_dictation {
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.24, 0.90, 0.64, 1.0).setFill();
                } else {
                    NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 0.30, 0.36, 1.0).setFill();
                }
            } else {
                NSColor::colorWithSRGBRed_green_blue_alpha(0.46, 0.82, 1.0, 1.0).setFill();
            }
            core.fill();

            // 5-bar live reactive capsule waveform right next to the beacon dot.
            let bars = compute_voice_waveform_bars(phase, rms, pulse_step);
            let bar_w = 3.5;
            let bar_gap = 3.5;
            let max_bar_h = 22.0;
            let bars_start_x = 40.0;
            for (idx, level) in bars.iter().enumerate() {
                let bar_h = (max_bar_h * level).max(3.5);
                let x = bars_start_x + (idx as f64) * (bar_w + bar_gap);
                let y = center_y - bar_h * 0.5;
                let rect = NSRect::new(NSPoint::new(x, y), NSSize::new(bar_w, bar_h));
                let capsule =
                    NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(rect, 1.75, 1.75);
                if is_listening {
                    if speaking {
                        if is_dictation {
                            NSColor::colorWithSRGBRed_green_blue_alpha(0.86, 1.0, 0.94, 0.98)
                                .setFill();
                        } else {
                            NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 0.92, 0.93, 0.98)
                                .setFill();
                        }
                    } else if is_dictation {
                        NSColor::colorWithSRGBRed_green_blue_alpha(0.36, 0.92, 0.70, 0.95)
                            .setFill();
                    } else {
                        NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 0.52, 0.56, 0.95)
                            .setFill();
                    }
                } else {
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.62, 0.88, 1.0, 0.95).setFill();
                }
                capsule.fill();
            }
        }
    }
);

impl HudVoicePillView {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(VoicePillIvars {
            stt_phase: Cell::new(HudSttPhase::Idle),
            stt_target: Cell::new(HudSttTarget::Copilot),
            rms_pct: Cell::new(0),
            pulse_step: Cell::new(0),
            speaking: Cell::new(false),
        });
        // SAFETY: `initWithFrame:` is the designated `NSView` initializer on a freshly allocated
        // `HudVoicePillView` whose ivars have been initialized above.
        unsafe { msg_send![super(this), initWithFrame: frame] }
    }

    fn set_voice_state(
        &self,
        phase: HudSttPhase,
        target: HudSttTarget,
        rms_pct: u8,
        pulse_step: u8,
        speaking: bool,
    ) {
        let changed = self.ivars().stt_phase.replace(phase) != phase
            || self.ivars().stt_target.replace(target) != target
            || self.ivars().rms_pct.replace(rms_pct) != rms_pct
            || self.ivars().pulse_step.replace(pulse_step) != pulse_step
            || self.ivars().speaking.replace(speaking) != speaking;
        if changed {
            self.setNeedsDisplay(true);
        }
    }
}

define_class!(
    #[unsafe(super(NSTextView))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudComposerTextView"]
    struct HudComposerTextView;

    impl HudComposerTextView {
        #[allow(non_snake_case)]
        #[unsafe(method(mouseDownCanMoveWindow))]
        fn mouse_down_can_move_window(&self) -> bool {
            false
        }
    }
);

impl HudComposerTextView {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: `initWithFrame:` is a designated `NSTextView` initializer that creates its
        // default `NSTextStorage`, `NSLayoutManager`, and `NSTextContainer` on the main thread.
        unsafe { msg_send![super(this), initWithFrame: frame] }
    }
}

/// UTF-16 code-unit range matching `NSString` / `NSTextStorage` indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Utf16Range {
    location: usize,
    length: usize,
}

impl Utf16Range {
    const fn to_ns_range(self) -> NSRange {
        NSRange::new(self.location, self.length)
    }

    const fn is_within(self, total_utf16: usize) -> bool {
        self.length > 0 && self.location.saturating_add(self.length) <= total_utf16
    }
}

#[derive(Debug, Clone)]
struct CodeBlockDecoration {
    header_range: Utf16Range,
    full_range: Utf16Range,
    code: String,
    muted: bool,
}

#[derive(Debug, Clone, Copy)]
struct BlockquoteDecoration {
    range: Utf16Range,
    muted: bool,
}

#[derive(Debug, Clone, Default)]
struct BodyDecorations {
    inline_codes: Vec<Utf16Range>,
    code_blocks: Vec<CodeBlockDecoration>,
    blockquotes: Vec<BlockquoteDecoration>,
    rules: Vec<Utf16Range>,
}

/// Geometry pair for a fenced code block card and its top header band in `HudBodyTextView`
/// coordinates.
#[derive(Debug, Clone, Copy)]
struct CodeBlockCardGeometry {
    card_rect: NSRect,
    header_rect: NSRect,
}

fn compute_code_block_card_geometry(
    layout_manager: &NSLayoutManager,
    origin: NSPoint,
    view_width: f64,
    storage_len: usize,
    cb: &CodeBlockDecoration,
) -> Option<CodeBlockCardGeometry> {
    if !cb.header_range.is_within(storage_len) || !cb.full_range.is_within(storage_len) {
        return None;
    }
    let total_glyphs = layout_manager.numberOfGlyphs();
    if total_glyphs == 0 {
        return None;
    }
    // SAFETY: `cb.header_range` and `cb.full_range` were verified to lie within `storage_len`,
    // and passing `null_mut()` for `actualCharacterRange` is valid per AppKit documentation.
    let header_glyphs = unsafe {
        layout_manager.glyphRangeForCharacterRange_actualCharacterRange(
            cb.header_range.to_ns_range(),
            ptr::null_mut(),
        )
    };
    let full_glyphs = unsafe {
        layout_manager.glyphRangeForCharacterRange_actualCharacterRange(
            cb.full_range.to_ns_range(),
            ptr::null_mut(),
        )
    };
    if header_glyphs.length == 0
        || full_glyphs.length == 0
        || header_glyphs.location >= total_glyphs
    {
        return None;
    }
    let last_glyph = full_glyphs
        .location
        .saturating_add(full_glyphs.length)
        .saturating_sub(1);
    if last_glyph >= total_glyphs {
        return None;
    }

    // SAFETY: `header_glyphs.location` and `last_glyph` are strictly `< total_glyphs`, and
    // passing `null_mut()` for `effectiveGlyphRange` is valid per AppKit documentation.
    let header_used = unsafe {
        layout_manager.lineFragmentUsedRectForGlyphAtIndex_effectiveRange(
            header_glyphs.location,
            ptr::null_mut(),
        )
    };
    let last_used = unsafe {
        layout_manager
            .lineFragmentUsedRectForGlyphAtIndex_effectiveRange(last_glyph, ptr::null_mut())
    };

    let card_x = origin.x + 1.0;
    let card_w = (view_width - origin.x * 2.0 - 2.0).max(80.0);
    // Center the header band around the language label's natural line box so the language tag
    // on the left and the Copy button on the right share the exact same vertical centerline.
    let header_h = (header_used.size.height + 12.0).max(26.0);
    let header_mid_y = origin.y + header_used.origin.y + header_used.size.height * 0.5;
    let card_top = (header_mid_y - header_h * 0.5).max(origin.y);
    let card_bottom = (origin.y + last_used.origin.y + last_used.size.height + 9.0)
        .max(card_top + header_h + 18.0);

    Some(CodeBlockCardGeometry {
        card_rect: NSRect::new(
            NSPoint::new(card_x, card_top),
            NSSize::new(card_w, (card_bottom - card_top).max(24.0)),
        ),
        header_rect: NSRect::new(
            NSPoint::new(card_x, card_top),
            NSSize::new(card_w, header_h),
        ),
    })
}

struct BodyTextViewIvars {
    decorations: RefCell<BodyDecorations>,
}

define_class!(
    #[unsafe(super(NSTextView))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudBodyTextView"]
    #[ivars = BodyTextViewIvars]
    struct HudBodyTextView;

    impl HudBodyTextView {
        #[allow(non_snake_case)]
        #[unsafe(method(mouseDownCanMoveWindow))]
        fn mouse_down_can_move_window(&self) -> bool {
            false
        }

        #[allow(non_snake_case)]
        #[unsafe(method(drawViewBackgroundInRect:))]
        fn draw_view_background_in_rect(&self, rect: NSRect) {
            // SAFETY: Invoking superclass `NSTextView::drawViewBackgroundInRect:` preserves
            // default transparent background handling before painting frosted Markdown cards.
            unsafe {
                let _: () = msg_send![super(self), drawViewBackgroundInRect: rect];
            }

            // SAFETY: `HudBodyTextView` owns its `NSTextStorage`, `NSLayoutManager`, and
            // `NSTextContainer` for its entire lifetime on the AppKit main thread.
            let (Some(storage), Some(layout_manager), Some(container)) = (
                unsafe { self.textStorage() },
                unsafe { self.layoutManager() },
                unsafe { self.textContainer() },
            ) else {
                return;
            };
            let storage_len = storage.length();
            let total_glyphs = layout_manager.numberOfGlyphs();
            if storage_len == 0 || total_glyphs == 0 {
                return;
            }

            let origin = self.textContainerOrigin();
            let view_width = self.bounds().size.width;
            let Ok(decorations) = self.ivars().decorations.try_borrow() else {
                return;
            };

            // 1. Fenced code block frosted container cards + subtle top header band.
            for cb in &decorations.code_blocks {
                let Some(geom) = compute_code_block_card_geometry(
                    &layout_manager,
                    origin,
                    view_width,
                    storage_len,
                    cb,
                ) else {
                    continue;
                };

                let card_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                    geom.card_rect,
                    8.0,
                    8.0,
                );
                let fill_alpha = if cb.muted { 0.36 } else { 0.50 };
                NSColor::colorWithSRGBRed_green_blue_alpha(0.03, 0.04, 0.07, fill_alpha).setFill();
                card_path.fill();

                NSGraphicsContext::saveGraphicsState_class();
                card_path.addClip();
                let header_alpha = if cb.muted { 0.035 } else { 0.055 };
                NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, header_alpha).setFill();
                NSBezierPath::fillRect(geom.header_rect);

                let div_y = geom.header_rect.origin.y + geom.header_rect.size.height - 0.5;
                let header_div = NSBezierPath::bezierPath();
                header_div.moveToPoint(NSPoint::new(geom.card_rect.origin.x, div_y));
                header_div.lineToPoint(NSPoint::new(
                    geom.card_rect.origin.x + geom.card_rect.size.width,
                    div_y,
                ));
                NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.10).setStroke();
                header_div.setLineWidth(0.75);
                header_div.stroke();
                NSGraphicsContext::restoreGraphicsState_class();

                let border_rect = NSRect::new(
                    NSPoint::new(geom.card_rect.origin.x + 0.5, geom.card_rect.origin.y + 0.5),
                    NSSize::new(
                        (geom.card_rect.size.width - 1.0).max(1.0),
                        (geom.card_rect.size.height - 1.0).max(1.0),
                    ),
                );
                let border_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                    border_rect,
                    7.5,
                    7.5,
                );
                let border_alpha = if cb.muted { 0.10 } else { 0.14 };
                NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, border_alpha).setStroke();
                border_path.setLineWidth(1.0);
                border_path.stroke();
            }

            // 2. Blockquote vertical accent bars.
            for bq in &decorations.blockquotes {
                if !bq.range.is_within(storage_len) {
                    continue;
                }
                // SAFETY: `bq.range` lies within `storage_len`.
                let glyphs = unsafe {
                    layout_manager.glyphRangeForCharacterRange_actualCharacterRange(
                        bq.range.to_ns_range(),
                        ptr::null_mut(),
                    )
                };
                if glyphs.length == 0 || glyphs.location >= total_glyphs {
                    continue;
                }
                let last_glyph = glyphs
                    .location
                    .saturating_add(glyphs.length)
                    .saturating_sub(1);
                if last_glyph >= total_glyphs {
                    continue;
                }
                // SAFETY: Both glyph indices are strictly `< total_glyphs`.
                let first_used = unsafe {
                    layout_manager.lineFragmentUsedRectForGlyphAtIndex_effectiveRange(
                        glyphs.location,
                        ptr::null_mut(),
                    )
                };
                let last_used = unsafe {
                    layout_manager.lineFragmentUsedRectForGlyphAtIndex_effectiveRange(
                        last_glyph,
                        ptr::null_mut(),
                    )
                };
                let top = origin.y + first_used.origin.y + 1.0;
                let bottom = origin.y + last_used.origin.y + last_used.size.height - 1.0;
                if bottom > top + 2.0 {
                    let bar_rect = NSRect::new(
                        NSPoint::new(origin.x + 3.0, top),
                        NSSize::new(2.5, bottom - top),
                    );
                    let bar = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                        bar_rect,
                        1.25,
                        1.25,
                    );
                    let alpha = if bq.muted { 0.30 } else { 0.52 };
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.48, 0.78, 1.0, alpha).setFill();
                    bar.fill();
                }
            }

            // 3. Horizontal rules.
            for rule in &decorations.rules {
                if !rule.is_within(storage_len) {
                    continue;
                }
                // SAFETY: `rule` lies within `storage_len`.
                let glyphs = unsafe {
                    layout_manager.glyphRangeForCharacterRange_actualCharacterRange(
                        rule.to_ns_range(),
                        ptr::null_mut(),
                    )
                };
                if glyphs.length == 0 || glyphs.location >= total_glyphs {
                    continue;
                }
                // SAFETY: `glyphs.location < total_glyphs`.
                let line_rect = unsafe {
                    layout_manager.lineFragmentRectForGlyphAtIndex_effectiveRange(
                        glyphs.location,
                        ptr::null_mut(),
                    )
                };
                let y = (origin.y + line_rect.origin.y + line_rect.size.height * 0.5).round() + 0.5;
                let hr = NSBezierPath::bezierPath();
                hr.moveToPoint(NSPoint::new(origin.x + 2.0, y));
                hr.lineToPoint(NSPoint::new((view_width - origin.x - 2.0).max(origin.x + 12.0), y));
                NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.14).setStroke();
                hr.setLineWidth(1.0);
                hr.stroke();
            }

            // 4. Inline code chips: subtle frosted pill background per visual line segment.
            let unselected = NSRange::new(NSNotFound as usize, 0);
            for ic in &decorations.inline_codes {
                if !ic.is_within(storage_len) {
                    continue;
                }
                // SAFETY: `ic` lies within `storage_len`.
                let glyphs = unsafe {
                    layout_manager.glyphRangeForCharacterRange_actualCharacterRange(
                        ic.to_ns_range(),
                        ptr::null_mut(),
                    )
                };
                if glyphs.length == 0 || glyphs.location >= total_glyphs {
                    continue;
                }
                let draw_pill = RcBlock::new(move |enclosing: NSRect, _stop: NonNull<Bool>| {
                    if enclosing.size.width <= 0.5 || enclosing.size.height <= 0.5 {
                        return;
                    }
                    let pill_x = (origin.x + enclosing.origin.x - 1.5).max(origin.x);
                    let max_w = (view_width - origin.x - pill_x).max(4.0);
                    let pill_w = (enclosing.size.width + 3.0).min(max_w);
                    let pill_rect = NSRect::new(
                        NSPoint::new(pill_x, origin.y + enclosing.origin.y - 0.5),
                        NSSize::new(pill_w, enclosing.size.height + 1.0),
                    );
                    let pill = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                        pill_rect,
                        4.0,
                        4.0,
                    );
                    NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.11).setFill();
                    pill.fill();
                    NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 0.16).setStroke();
                    pill.setLineWidth(0.75);
                    pill.stroke();
                });
                layout_manager
                    .enumerateEnclosingRectsForGlyphRange_withinSelectedGlyphRange_inTextContainer_usingBlock(
                        glyphs,
                        unselected,
                        &container,
                        &draw_pill,
                    );
            }
        }
    }
);

impl HudBodyTextView {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(BodyTextViewIvars {
            decorations: RefCell::new(BodyDecorations::default()),
        });
        // SAFETY: `initWithFrame:` is a designated `NSTextView` initializer creating its
        // default `NSTextStorage`, `NSLayoutManager`, and `NSTextContainer` on the main thread.
        unsafe { msg_send![super(this), initWithFrame: frame] }
    }

    fn set_decorations(&self, decorations: BodyDecorations) {
        *self.ivars().decorations.borrow_mut() = decorations;
        NSView::setNeedsDisplay(self, true);
    }

    fn code_blocks(&self) -> Vec<CodeBlockDecoration> {
        self.ivars().decorations.borrow().code_blocks.clone()
    }

    fn inline_code_count(&self) -> usize {
        self.ivars().decorations.borrow().inline_codes.len()
    }
}

struct ChromeIvars {
    expanded: Cell<bool>,
    command_bar_height: Cell<f64>,
    permission_bar_height: Cell<f64>,
    stt_phase: Cell<HudSttPhase>,
    stt_rms_pct: Cell<u8>,
    voice_pulse_step: Cell<u8>,
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudChromeView"]
    #[ivars = ChromeIvars]
    struct HudChromeView;

    impl HudChromeView {
        #[allow(non_snake_case)]
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[allow(non_snake_case)]
        #[unsafe(method(mouseDownCanMoveWindow))]
        fn mouse_down_can_move_window(&self) -> bool {
            true
        }

        #[allow(non_snake_case)]
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty_rect: NSRect) {
            let bounds = self.bounds();
            let bar_h = self.ivars().command_bar_height.get().max(COMMAND_BAR_HEIGHT);

            // Calibrated smoked dark frosted-glass backing over NSVisualEffectView so text and
            // controls stay crisp over bright white slides (PowerPoint, Helium) while retaining
            // live behind-window translucency.
            let card_bg = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                bounds,
                PANEL_CORNER_RADIUS,
                PANEL_CORNER_RADIUS,
            );
            srgb_color(HUD_SURFACE_SCRIM_RGBA).setFill();
            card_bg.fill();

            let stt_phase = self.ivars().stt_phase.get();
            let stt_rms = f64::from(self.ivars().stt_rms_pct.get()) / 100.0;
            let pulse_wave = ((f64::from(self.ivars().voice_pulse_step.get()) * 0.45).sin() * 0.5
                + 0.5)
                .clamp(0.0, 1.0);

            // Prominent command-bar edge tint while voice input is live so the active state is
            // unmistakable even at a glance.
            if matches!(stt_phase, HudSttPhase::Listening) {
                let header_rect = NSRect::new(
                    NSPoint::new(1.5, 1.5),
                    NSSize::new(
                        (bounds.size.width - 3.0).max(1.0),
                        (bar_h - 1.5).min(bounds.size.height - 3.0).max(1.0),
                    ),
                );
                let header_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                    header_rect,
                    (PANEL_CORNER_RADIUS - 1.5).max(1.0),
                    (PANEL_CORNER_RADIUS - 1.5).max(1.0),
                );
                let glow_alpha = 0.13 + stt_rms * 0.14 + pulse_wave * 0.05;
                NSColor::colorWithSRGBRed_green_blue_alpha(0.95, 0.16, 0.24, glow_alpha).setFill();
                header_path.fill();
            } else if matches!(stt_phase, HudSttPhase::Loading | HudSttPhase::Transcribing) {
                let header_rect = NSRect::new(
                    NSPoint::new(1.5, 1.5),
                    NSSize::new(
                        (bounds.size.width - 3.0).max(1.0),
                        (bar_h - 1.5).min(bounds.size.height - 3.0).max(1.0),
                    ),
                );
                let header_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                    header_rect,
                    (PANEL_CORNER_RADIUS - 1.5).max(1.0),
                    (PANEL_CORNER_RADIUS - 1.5).max(1.0),
                );
                let glow_alpha = 0.10 + pulse_wave * 0.06;
                NSColor::colorWithSRGBRed_green_blue_alpha(0.18, 0.52, 0.96, glow_alpha).setFill();
                header_path.fill();
            }

            // Dual-rim border: crisp dark outer edge separates the card cleanly from pure white
            // backgrounds, paired with a high-contrast crimson/blue glow while voice is active
            // or a subtle bright inner bevel when idle.
            let outer_border_rect = NSRect::new(
                NSPoint::new(bounds.origin.x + 0.5, bounds.origin.y + 0.5),
                NSSize::new(
                    (bounds.size.width - 1.0).max(1.0),
                    (bounds.size.height - 1.0).max(1.0),
                ),
            );
            let outer_border = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                outer_border_rect,
                PANEL_CORNER_RADIUS - 0.5,
                PANEL_CORNER_RADIUS - 0.5,
            );
            srgb_color(HUD_OUTER_BORDER_RGBA).setStroke();
            outer_border.setLineWidth(1.0);
            outer_border.stroke();

            let inner_rim_inset = if matches!(stt_phase, HudSttPhase::Idle) {
                1.5
            } else {
                2.0
            };
            let inner_rim_rect = NSRect::new(
                NSPoint::new(
                    bounds.origin.x + inner_rim_inset,
                    bounds.origin.y + inner_rim_inset,
                ),
                NSSize::new(
                    (bounds.size.width - inner_rim_inset * 2.0).max(1.0),
                    (bounds.size.height - inner_rim_inset * 2.0).max(1.0),
                ),
            );
            let inner_rim = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                inner_rim_rect,
                (PANEL_CORNER_RADIUS - inner_rim_inset).max(1.0),
                (PANEL_CORNER_RADIUS - inner_rim_inset).max(1.0),
            );
            match stt_phase {
                HudSttPhase::Listening => {
                    let (r, g, b, _) = HUD_VOICE_BORDER_CRIMSON_RGBA;
                    let alpha = (0.76 + stt_rms * 0.18 + pulse_wave * 0.06).clamp(0.74, 1.0);
                    NSColor::colorWithSRGBRed_green_blue_alpha(r, g, b, alpha).setStroke();
                    inner_rim.setLineWidth(2.5);
                }
                HudSttPhase::Loading | HudSttPhase::Transcribing => {
                    let (r, g, b, _) = HUD_VOICE_BORDER_BLUE_RGBA;
                    let alpha = (0.74 + pulse_wave * 0.18).clamp(0.72, 0.96);
                    NSColor::colorWithSRGBRed_green_blue_alpha(r, g, b, alpha).setStroke();
                    inner_rim.setLineWidth(2.0);
                }
                HudSttPhase::Idle => {
                    srgb_color(HUD_INNER_RIM_RGBA).setStroke();
                    inner_rim.setLineWidth(1.0);
                }
            }
            inner_rim.stroke();

            if self.ivars().expanded.get() {
                // Hairline divider separating the dynamic command bar from the expanded body.
                let top_div = NSBezierPath::bezierPath();
                top_div.moveToPoint(NSPoint::new(1.0, bar_h + 0.5));
                top_div.lineToPoint(NSPoint::new((bounds.size.width - 1.0).max(1.0), bar_h + 0.5));
                srgb_color(HUD_DIVIDER_RGBA).setStroke();
                top_div.setLineWidth(1.0);
                top_div.stroke();

                let perm_h = self.ivars().permission_bar_height.get();
                if perm_h > 0.0 {
                    // Warm amber-tinted approval strip right below the command bar.
                    let strip_rect = NSRect::new(
                        NSPoint::new(1.0, bar_h + 1.0),
                        NSSize::new((bounds.size.width - 2.0).max(1.0), (perm_h - 1.0).max(1.0)),
                    );
                    srgb_color(HUD_PERMISSION_STRIP_RGBA).setFill();
                    NSBezierPath::fillRect(strip_rect);

                    // Amber status indicator dot aligned on the left of the prompt strip.
                    let dot_size = 8.0;
                    let dot_rect = NSRect::new(
                        NSPoint::new(
                            BAR_LEFT_INSET + 2.0,
                            bar_h + 1.0 + (perm_h - dot_size) * 0.5,
                        ),
                        NSSize::new(dot_size, dot_size),
                    );
                    let dot = NSBezierPath::bezierPathWithOvalInRect(dot_rect);
                    NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 0.78, 0.28, 0.98).setFill();
                    dot.fill();

                    // Warm amber hairline separating the permission bar from the activity/reply body.
                    let perm_div = NSBezierPath::bezierPath();
                    let perm_div_y = bar_h + perm_h + 0.5;
                    perm_div.moveToPoint(NSPoint::new(1.0, perm_div_y));
                    perm_div.lineToPoint(NSPoint::new(
                        (bounds.size.width - 1.0).max(1.0),
                        perm_div_y,
                    ));
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.98, 0.74, 0.28, 0.32).setStroke();
                    perm_div.setLineWidth(1.0);
                    perm_div.stroke();
                }

                // Hairline divider above the 32pt footer bar.
                let footer_y = (bounds.size.height - FOOTER_HEIGHT).max(bar_h + 1.0);
                let footer_div = NSBezierPath::bezierPath();
                footer_div.moveToPoint(NSPoint::new(1.0, footer_y + 0.5));
                footer_div.lineToPoint(NSPoint::new(
                    (bounds.size.width - 1.0).max(1.0),
                    footer_y + 0.5,
                ));
                srgb_color(HUD_DIVIDER_RGBA).setStroke();
                footer_div.setLineWidth(1.0);
                footer_div.stroke();
            }
        }
    }
);

impl HudChromeView {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(ChromeIvars {
            expanded: Cell::new(false),
            command_bar_height: Cell::new(COMMAND_BAR_HEIGHT),
            permission_bar_height: Cell::new(0.0),
            stt_phase: Cell::new(HudSttPhase::Idle),
            stt_rms_pct: Cell::new(0),
            voice_pulse_step: Cell::new(0),
        });
        // SAFETY: `initWithFrame:` is the designated `NSView` initializer on a freshly allocated
        // `HudChromeView` whose ivars have been initialized above.
        unsafe { msg_send![super(this), initWithFrame: frame] }
    }

    fn set_chrome_state(
        &self,
        expanded: bool,
        command_bar_height: f64,
        permission_bar_height: f64,
    ) {
        let exp_changed = self.ivars().expanded.replace(expanded) != expanded;
        let prev_bar = self.ivars().command_bar_height.replace(command_bar_height);
        let prev_perm = self
            .ivars()
            .permission_bar_height
            .replace(permission_bar_height);
        if exp_changed
            || (prev_bar - command_bar_height).abs() > 0.25
            || (prev_perm - permission_bar_height).abs() > 0.25
        {
            self.setNeedsDisplay(true);
        }
    }

    fn set_voice_state(&self, stt_phase: HudSttPhase, stt_rms_pct: u8, voice_pulse_step: u8) {
        let changed = self.ivars().stt_phase.replace(stt_phase) != stt_phase
            || self.ivars().stt_rms_pct.replace(stt_rms_pct) != stt_rms_pct
            || self.ivars().voice_pulse_step.replace(voice_pulse_step) != voice_pulse_step;
        if changed {
            self.setNeedsDisplay(true);
        }
    }
}

#[derive(Clone, Copy)]
struct PillStyle {
    fill: (f64, f64, f64, f64),
    highlight_fill: (f64, f64, f64, f64),
    border: (f64, f64, f64, f64),
    radius: f64,
}

impl PillStyle {
    const fn ghost() -> Self {
        Self {
            fill: (1.0, 1.0, 1.0, 0.0),
            highlight_fill: (1.0, 1.0, 1.0, 0.18),
            border: (1.0, 1.0, 1.0, 0.0),
            radius: 6.0,
        }
    }

    const fn transparent_capsule() -> Self {
        Self {
            fill: (0.0, 0.0, 0.0, 0.0),
            highlight_fill: (1.0, 1.0, 1.0, 0.08),
            border: (0.0, 0.0, 0.0, 0.0),
            radius: VOICE_PILL_CORNER_RADIUS,
        }
    }

    const fn subtle_chip() -> Self {
        Self {
            fill: (1.0, 1.0, 1.0, 0.12),
            highlight_fill: (1.0, 1.0, 1.0, 0.22),
            border: (1.0, 1.0, 1.0, 0.22),
            radius: 7.0,
        }
    }

    const fn stop_crimson() -> Self {
        Self {
            fill: (0.76, 0.16, 0.20, 0.30),
            highlight_fill: (0.76, 0.16, 0.20, 0.42),
            border: (1.0, 0.48, 0.50, 0.54),
            radius: 7.0,
        }
    }

    /// High-contrast solid crimson pill used for active voice listening so users immediately see
    /// the microphone is live against both light and dark backdrops.
    const fn listening_crimson() -> Self {
        Self {
            fill: (0.78, 0.11, 0.19, 0.94),
            highlight_fill: (0.88, 0.16, 0.24, 0.98),
            border: (1.0, 0.62, 0.66, 0.96),
            radius: 7.0,
        }
    }

    const fn pinned_blue() -> Self {
        Self {
            fill: (0.18, 0.48, 0.92, 0.28),
            highlight_fill: (0.18, 0.48, 0.92, 0.40),
            border: (0.48, 0.80, 1.0, 0.50),
            radius: 6.0,
        }
    }

    const fn copied_emerald() -> Self {
        Self {
            fill: (0.16, 0.68, 0.44, 0.26),
            highlight_fill: (0.16, 0.68, 0.44, 0.38),
            border: (0.44, 0.92, 0.68, 0.48),
            radius: 6.0,
        }
    }

    const fn allow_emerald() -> Self {
        Self {
            fill: (0.14, 0.66, 0.38, 0.30),
            highlight_fill: (0.14, 0.66, 0.38, 0.44),
            border: (0.40, 0.92, 0.64, 0.58),
            radius: 7.0,
        }
    }
}

struct PillButtonIvars {
    style: Cell<PillStyle>,
}

define_class!(
    #[unsafe(super(NSButton))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopHudPillButton"]
    #[ivars = PillButtonIvars]
    struct HudPillButton;

    impl HudPillButton {
        #[allow(non_snake_case)]
        #[unsafe(method(mouseDownCanMoveWindow))]
        fn mouse_down_can_move_window(&self) -> bool {
            false
        }

        #[allow(non_snake_case)]
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[allow(non_snake_case)]
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, dirty_rect: NSRect) {
            let bounds = self.bounds();
            let style = self.ivars().style.get();
            let (fr, fg, fb, fa) = if self.isHighlighted() {
                style.highlight_fill
            } else {
                style.fill
            };
            let pill_rect = NSRect::new(
                NSPoint::new(bounds.origin.x + 0.5, bounds.origin.y + 0.5),
                NSSize::new(
                    (bounds.size.width - 1.0).max(1.0),
                    (bounds.size.height - 1.0).max(1.0),
                ),
            );
            let pill = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                pill_rect,
                style.radius,
                style.radius,
            );
            if fa > 0.001 {
                NSColor::colorWithSRGBRed_green_blue_alpha(fr, fg, fb, fa).setFill();
                pill.fill();
            }
            let (br, bg, bb, ba) = style.border;
            if ba > 0.001 {
                NSColor::colorWithSRGBRed_green_blue_alpha(br, bg, bb, ba).setStroke();
                pill.setLineWidth(1.0);
                pill.stroke();
            }
            // SAFETY: Invoking superclass `NSButton::drawRect:` renders the centered attributed
            // label over our custom frosted pill background.
            unsafe {
                let _: () = msg_send![super(self), drawRect: dirty_rect];
            }
        }
    }
);

impl HudPillButton {
    fn new(
        mtm: MainThreadMarker,
        title: &str,
        font_size: f64,
        text_color: &NSColor,
        style: PillStyle,
        target: &AnyObject,
        action: Sel,
    ) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(PillButtonIvars {
            style: Cell::new(style),
        });
        let frame = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(60.0, 24.0));
        // SAFETY: `initWithFrame:` is the designated `NSButton` / `NSControl` initializer on a
        // freshly allocated `HudPillButton` whose ivars have been initialized above.
        let button: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        button.setBordered(false);
        button.setFocusRingType(NSFocusRingType::None);
        // SAFETY: `target` is `HudActionTarget` implementing `action`, retained in `HudState` for
        // the full lifetime of the button until `teardown_hud_on_main` clears targets.
        unsafe {
            button.setTarget(Some(target));
            button.setAction(Some(action));
        }
        button.set_styled_title(title, font_size, text_color);
        button
    }

    fn set_pill_style(&self, style: PillStyle) {
        self.ivars().style.set(style);
        NSView::setNeedsDisplay(self, true);
    }

    fn set_styled_title(&self, title: &str, font_size: f64, color: &NSColor) {
        // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
        let font = NSFont::systemFontOfSize_weight(font_size, unsafe { NSFontWeightMedium });
        let para = NSMutableParagraphStyle::new();
        para.setAlignment(NSTextAlignment::Center);
        para.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
        let attr = make_attributed_string(title, &font, color, Some(&para));
        self.setAttributedTitle(&attr);
    }
}

fn make_attributed_string(
    text: &str,
    font: &NSFont,
    color: &NSColor,
    paragraph: Option<&NSMutableParagraphStyle>,
) -> Retained<NSAttributedString> {
    let ns_text = NSString::from_str(text);
    // SAFETY: `NSFontAttributeName`, `NSForegroundColorAttributeName`, and
    // `NSParagraphStyleAttributeName` are valid constant AppKit attributed-string keys.
    let (font_key, color_key, para_key) = unsafe {
        (
            NSFontAttributeName,
            NSForegroundColorAttributeName,
            NSParagraphStyleAttributeName,
        )
    };
    let font_obj: &AnyObject = font;
    let color_obj: &AnyObject = color;
    let dict: Retained<NSDictionary<NSAttributedStringKey, AnyObject>> =
        if let Some(para) = paragraph {
            let para_obj: &AnyObject = para;
            NSDictionary::from_slices(
                &[font_key, color_key, para_key],
                &[font_obj, color_obj, para_obj],
            )
        } else {
            NSDictionary::from_slices(&[font_key, color_key], &[font_obj, color_obj])
        };
    // SAFETY: `dict` maps valid `NSAttributedStringKey` constants to matching AppKit objects
    // (`NSFont`, `NSColor`, `NSParagraphStyle`).
    unsafe {
        NSAttributedString::initWithString_attributes(
            NSAttributedString::alloc(),
            &ns_text,
            Some(&dict),
        )
    }
}

fn make_composer_typing_attributes() -> Retained<NSDictionary<NSAttributedStringKey, AnyObject>> {
    let font = NSFont::systemFontOfSize(INPUT_FONT_SIZE);
    let color = srgb_color(HUD_PRIMARY_TEXT_RGBA);
    let para = NSMutableParagraphStyle::new();
    para.setLineSpacing(2.5);
    // SAFETY: `NSFontAttributeName`, `NSForegroundColorAttributeName`, and
    // `NSParagraphStyleAttributeName` are valid constant AppKit attributed-string keys.
    let (font_key, color_key, para_key) = unsafe {
        (
            NSFontAttributeName,
            NSForegroundColorAttributeName,
            NSParagraphStyleAttributeName,
        )
    };
    let font_obj: &AnyObject = &font;
    let color_obj: &AnyObject = &color;
    let para_obj: &AnyObject = &para;
    NSDictionary::from_slices(
        &[font_key, color_key, para_key],
        &[font_obj, color_obj, para_obj],
    )
}

fn append_user_prompt_block(
    out: &NSMutableAttributedString,
    prompt: &str,
    muted: bool,
    has_following: bool,
) {
    // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
    let label_font = NSFont::systemFontOfSize_weight(11.0, unsafe { NSFontWeightMedium });
    let label_color = if muted {
        srgb_color(HUD_USER_LABEL_MUTED_RGBA)
    } else {
        srgb_color(HUD_USER_LABEL_RGBA)
    };
    let text_font = NSFont::systemFontOfSize(13.0);
    let text_color = if muted {
        srgb_color(HUD_ARCHIVED_PROMPT_RGBA)
    } else {
        srgb_color(HUD_PRIMARY_TEXT_RGBA)
    };

    let para = NSMutableParagraphStyle::new();
    para.setLineSpacing(3.0);
    para.setParagraphSpacing(if has_following { 8.0 } else { 2.0 });

    let prefix = make_attributed_string("You  ", &label_font, &label_color, Some(&para));
    out.appendAttributedString(&prefix);
    let suffix = if has_following { "\n" } else { "" };
    let body = make_attributed_string(
        &format!("{prompt}{suffix}"),
        &text_font,
        &text_color,
        Some(&para),
    );
    out.appendAttributedString(&body);
}

fn make_body_link_attributes() -> Retained<NSDictionary<NSAttributedStringKey, AnyObject>> {
    let color = NSColor::colorWithSRGBRed_green_blue_alpha(0.48, 0.82, 1.0, 1.0);
    let underline_color = NSColor::colorWithSRGBRed_green_blue_alpha(0.48, 0.82, 1.0, 0.45);
    let underline_style = NSNumber::numberWithInteger(NSUnderlineStyle::Single.0);
    // SAFETY: AppKit attributed-string key constants are valid static pointers.
    let (color_key, ul_key, ul_color_key) = unsafe {
        (
            NSForegroundColorAttributeName,
            NSUnderlineStyleAttributeName,
            NSUnderlineColorAttributeName,
        )
    };
    let color_obj: &AnyObject = &color;
    let ul_obj: &AnyObject = &underline_style;
    let ul_color_obj: &AnyObject = &underline_color;
    NSDictionary::from_slices(
        &[color_key, ul_key, ul_color_key],
        &[color_obj, ul_obj, ul_color_obj],
    )
}

fn styled_system_font(
    size: f64,
    bold: bool,
    italic: bool,
    semibold_base: bool,
) -> Retained<NSFont> {
    if !bold && !italic {
        if semibold_base {
            // SAFETY: `NSFontWeightSemibold` is a valid AppKit font weight constant.
            return NSFont::systemFontOfSize_weight(size, unsafe { NSFontWeightSemibold });
        }
        return NSFont::systemFontOfSize(size);
    }
    if bold && !italic {
        return NSFont::boldSystemFontOfSize(size);
    }
    let base = if semibold_base {
        // SAFETY: `NSFontWeightSemibold` is a valid AppKit font weight constant.
        NSFont::systemFontOfSize_weight(size, unsafe { NSFontWeightSemibold })
    } else {
        NSFont::systemFontOfSize(size)
    };
    let mut traits = NSFontDescriptorSymbolicTraits::empty();
    if bold || semibold_base {
        traits |= NSFontDescriptorSymbolicTraits::TraitBold;
    }
    if italic {
        traits |= NSFontDescriptorSymbolicTraits::TraitItalic;
    }
    let desc = base
        .fontDescriptor()
        .fontDescriptorWithSymbolicTraits(traits);
    NSFont::fontWithDescriptor_size(&desc, size).unwrap_or(base)
}

#[allow(clippy::too_many_arguments)]
fn append_markdown_spans(
    out: &NSMutableAttributedString,
    decorations: &mut BodyDecorations,
    spans: &[InlineSpan],
    base_size: f64,
    base_color: &NSColor,
    para: &NSMutableParagraphStyle,
    semibold_base: bool,
    muted: bool,
) {
    // SAFETY: AppKit attributed-string key constants are valid static pointers.
    let (
        font_key,
        color_key,
        para_key,
        strike_key,
        strike_color_key,
        link_key,
        ul_key,
        ul_color_key,
    ) = unsafe {
        (
            NSFontAttributeName,
            NSForegroundColorAttributeName,
            NSParagraphStyleAttributeName,
            NSStrikethroughStyleAttributeName,
            NSStrikethroughColorAttributeName,
            NSLinkAttributeName,
            NSUnderlineStyleAttributeName,
            NSUnderlineColorAttributeName,
        )
    };

    let strike_style = NSNumber::numberWithInteger(NSUnderlineStyle::Single.0);
    let strike_color = NSColor::colorWithSRGBRed_green_blue_alpha(0.74, 0.78, 0.86, 0.65);
    let link_color = if muted {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.46, 0.74, 0.96, 0.88)
    } else {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.48, 0.82, 1.0, 1.0)
    };
    let link_ul_color = if muted {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.46, 0.74, 0.96, 0.36)
    } else {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.48, 0.82, 1.0, 0.45)
    };
    let ul_style = NSNumber::numberWithInteger(NSUnderlineStyle::Single.0);
    let code_text_color = if muted {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.84, 0.89, 0.96, 0.86)
    } else {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.93, 0.97, 1.0, 0.98)
    };
    let strike_text_color = NSColor::colorWithSRGBRed_green_blue_alpha(
        0.74,
        0.78,
        0.86,
        if muted { 0.60 } else { 0.72 },
    );

    for span in spans {
        if span.text.is_empty() {
            continue;
        }
        let font = if span.code {
            let code_size = (base_size - 1.5).clamp(11.0, 13.5);
            // SAFETY: `NSFontWeightRegular` / `NSFontWeightMedium` are valid AppKit constants.
            let weight = unsafe {
                if span.bold || semibold_base {
                    NSFontWeightMedium
                } else {
                    NSFontWeightRegular
                }
            };
            NSFont::monospacedSystemFontOfSize_weight(code_size, weight)
        } else {
            styled_system_font(base_size, span.bold, span.italic, semibold_base)
        };

        let effective_color: &NSColor = if span.link_url.is_some() {
            &link_color
        } else if span.strikethrough {
            &strike_text_color
        } else if span.code {
            &code_text_color
        } else {
            base_color
        };

        let link_ns = span.link_url.as_deref().map(NSString::from_str);
        let mut keys: Vec<&NSAttributedStringKey> = vec![font_key, color_key, para_key];
        let mut vals: Vec<&AnyObject> = vec![&*font, effective_color, para];

        if span.strikethrough {
            keys.push(strike_key);
            vals.push(&*strike_style);
            keys.push(strike_color_key);
            vals.push(&*strike_color);
        }
        if let Some(ref url_ns) = link_ns {
            keys.push(link_key);
            vals.push(&**url_ns);
            keys.push(ul_key);
            vals.push(&*ul_style);
            keys.push(ul_color_key);
            vals.push(&*link_ul_color);
        }

        let dict = NSDictionary::from_slices(&keys, &vals);
        let ns_text = NSString::from_str(&span.text);
        // SAFETY: `dict` maps valid AppKit `NSAttributedStringKey` constants to matching objects.
        let attr = unsafe {
            NSAttributedString::initWithString_attributes(
                NSAttributedString::alloc(),
                &ns_text,
                Some(&dict),
            )
        };

        let start = out.length();
        out.appendAttributedString(&attr);
        let end = out.length();
        if span.code && end > start {
            decorations.inline_codes.push(Utf16Range {
                location: start,
                length: end - start,
            });
        }
    }
}

fn append_markdown_body(
    out: &NSMutableAttributedString,
    decorations: &mut BodyDecorations,
    markdown: &str,
    muted: bool,
    has_following: bool,
) {
    let blocks = parse_markdown(markdown);
    if blocks.is_empty() {
        return;
    }

    let body_size = if muted { 13.0 } else { 13.5 };
    let body_color = if muted {
        srgb_color(HUD_ARCHIVED_REPLY_RGBA)
    } else {
        srgb_color(HUD_PRIMARY_TEXT_RGBA)
    };
    let trailing_spacing = if has_following { 11.0 } else { 2.0 };
    let block_count = blocks.len();

    for (idx, block) in blocks.iter().enumerate() {
        let is_first = idx == 0;
        let is_last = idx + 1 == block_count;
        let append_newline = !is_last || has_following;
        let next_is_list = matches!(blocks.get(idx + 1), Some(MarkdownBlock::ListItem { .. }));

        match block {
            MarkdownBlock::Heading { level, spans } => {
                let heading_size = match (level, muted) {
                    (1, false) => 15.5,
                    (1, true) => 14.5,
                    (2, false) => 14.5,
                    (2, true) => 13.5,
                    (3, false) => 13.5,
                    (3, true) => 13.0,
                    (_, false) => 13.0,
                    (_, true) => 12.5,
                };
                let heading_color = if *level <= 3 {
                    if muted {
                        NSColor::colorWithSRGBRed_green_blue_alpha(0.88, 0.91, 0.96, 0.90)
                    } else {
                        NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 1.0, 1.0, 1.0)
                    }
                } else if muted {
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.80, 0.84, 0.92, 0.86)
                } else {
                    NSColor::colorWithSRGBRed_green_blue_alpha(0.88, 0.92, 0.98, 0.96)
                };

                let para = NSMutableParagraphStyle::new();
                para.setLineSpacing(3.0);
                para.setParagraphSpacingBefore(if is_first { 2.0 } else { 9.0 });
                para.setParagraphSpacing(if is_last { trailing_spacing } else { 4.5 });

                append_markdown_spans(
                    out,
                    decorations,
                    spans,
                    heading_size,
                    &heading_color,
                    &para,
                    true,
                    muted,
                );
                if append_newline {
                    let nl_font = styled_system_font(heading_size, false, false, true);
                    let nl = make_attributed_string("\n", &nl_font, &heading_color, Some(&para));
                    out.appendAttributedString(&nl);
                }
            }

            MarkdownBlock::Paragraph { spans } => {
                let para = NSMutableParagraphStyle::new();
                para.setLineSpacing(4.0);
                para.setParagraphSpacing(if is_last { trailing_spacing } else { 7.0 });

                append_markdown_spans(
                    out,
                    decorations,
                    spans,
                    body_size,
                    &body_color,
                    &para,
                    false,
                    muted,
                );
                if append_newline {
                    let nl_font = NSFont::systemFontOfSize(body_size);
                    let nl = make_attributed_string("\n", &nl_font, &body_color, Some(&para));
                    out.appendAttributedString(&nl);
                }
            }

            MarkdownBlock::ListItem {
                marker,
                depth,
                spans,
            } => {
                let base_indent = 6.0 + (*depth as f64) * 16.0;
                let text_indent = match marker {
                    ListMarker::Ordered(n) if *n >= 10 => base_indent + 26.0,
                    ListMarker::Ordered(_) => base_indent + 20.0,
                    ListMarker::Bullet | ListMarker::Checkbox { .. } => base_indent + 16.0,
                };
                let para = NSMutableParagraphStyle::new();
                para.setLineSpacing(3.5);
                para.setFirstLineHeadIndent(base_indent);
                para.setHeadIndent(text_indent);
                para.setParagraphSpacing(if is_last {
                    trailing_spacing
                } else if next_is_list {
                    3.0
                } else {
                    7.5
                });
                let empty_opts: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::new();
                // SAFETY: `empty_opts` is a valid empty dictionary for `NSTextTab`.
                let tab = unsafe {
                    NSTextTab::initWithTextAlignment_location_options(
                        NSTextTab::alloc(),
                        NSTextAlignment::Left,
                        text_indent,
                        &empty_opts,
                    )
                };
                let tabs = NSArray::from_retained_slice(&[tab]);
                para.setTabStops(Some(&tabs));

                let (marker_str, marker_color) = match marker {
                    ListMarker::Bullet => {
                        let glyph = match depth % 3 {
                            0 => "•\t",
                            1 => "◦\t",
                            _ => "▪\t",
                        };
                        let color = NSColor::colorWithSRGBRed_green_blue_alpha(
                            0.60,
                            0.78,
                            0.98,
                            if muted { 0.72 } else { 0.90 },
                        );
                        (glyph.to_string(), color)
                    }
                    ListMarker::Ordered(n) => {
                        let color = NSColor::colorWithSRGBRed_green_blue_alpha(
                            0.64,
                            0.80,
                            0.98,
                            if muted { 0.72 } else { 0.88 },
                        );
                        (format!("{n}.\t"), color)
                    }
                    ListMarker::Checkbox { checked } => {
                        if *checked {
                            (
                                "☑\t".to_string(),
                                NSColor::colorWithSRGBRed_green_blue_alpha(
                                    0.42,
                                    0.90,
                                    0.64,
                                    if muted { 0.75 } else { 0.95 },
                                ),
                            )
                        } else {
                            (
                                "☐\t".to_string(),
                                NSColor::colorWithSRGBRed_green_blue_alpha(
                                    0.70,
                                    0.76,
                                    0.86,
                                    if muted { 0.65 } else { 0.82 },
                                ),
                            )
                        }
                    }
                };
                // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
                let marker_font =
                    NSFont::systemFontOfSize_weight(body_size, unsafe { NSFontWeightMedium });
                let marker_attr =
                    make_attributed_string(&marker_str, &marker_font, &marker_color, Some(&para));
                out.appendAttributedString(&marker_attr);

                append_markdown_spans(
                    out,
                    decorations,
                    spans,
                    body_size,
                    &body_color,
                    &para,
                    false,
                    muted,
                );
                if append_newline {
                    let nl_font = NSFont::systemFontOfSize(body_size);
                    let nl = make_attributed_string("\n", &nl_font, &body_color, Some(&para));
                    out.appendAttributedString(&nl);
                }
            }

            MarkdownBlock::Blockquote { spans } => {
                let para = NSMutableParagraphStyle::new();
                para.setLineSpacing(3.5);
                para.setFirstLineHeadIndent(14.0);
                para.setHeadIndent(14.0);
                para.setParagraphSpacingBefore(if is_first { 2.0 } else { 4.0 });
                para.setParagraphSpacing(if is_last { trailing_spacing } else { 7.5 });

                let quote_color = NSColor::colorWithSRGBRed_green_blue_alpha(
                    0.82,
                    0.87,
                    0.96,
                    if muted { 0.74 } else { 0.90 },
                );
                let start = out.length();
                append_markdown_spans(
                    out,
                    decorations,
                    spans,
                    body_size - 0.5,
                    &quote_color,
                    &para,
                    false,
                    muted,
                );
                let end = out.length();
                if end > start {
                    decorations.blockquotes.push(BlockquoteDecoration {
                        range: Utf16Range {
                            location: start,
                            length: end - start,
                        },
                        muted,
                    });
                }
                if append_newline {
                    let nl_font = NSFont::systemFontOfSize(body_size - 0.5);
                    let nl = make_attributed_string("\n", &nl_font, &quote_color, Some(&para));
                    out.appendAttributedString(&nl);
                }
            }

            MarkdownBlock::HorizontalRule => {
                let para = NSMutableParagraphStyle::new();
                para.setMinimumLineHeight(10.0);
                para.setMaximumLineHeight(10.0);
                para.setParagraphSpacingBefore(4.0);
                para.setParagraphSpacing(if is_last { trailing_spacing } else { 6.0 });
                let tiny_font = NSFont::systemFontOfSize(6.0);
                let clear = NSColor::clearColor();
                let start = out.length();
                let placeholder = make_attributed_string(" ", &tiny_font, &clear, Some(&para));
                out.appendAttributedString(&placeholder);
                let end = out.length();
                if end > start {
                    decorations.rules.push(Utf16Range {
                        location: start,
                        length: end - start,
                    });
                }
                if append_newline {
                    let nl = make_attributed_string("\n", &tiny_font, &clear, Some(&para));
                    out.appendAttributedString(&nl);
                }
            }

            MarkdownBlock::CodeBlock { language, code, .. } => {
                let full_start = out.length();

                // Header band paragraph: muted language label on left; Copy button overlaid on right.
                let lang_label = language
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("code");
                // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
                let header_font =
                    NSFont::systemFontOfSize_weight(10.5, unsafe { NSFontWeightMedium });
                let header_color = NSColor::colorWithSRGBRed_green_blue_alpha(
                    0.74,
                    0.80,
                    0.90,
                    if muted { 0.64 } else { 0.82 },
                );
                let header_para = NSMutableParagraphStyle::new();
                header_para.setFirstLineHeadIndent(11.0);
                header_para.setHeadIndent(11.0);
                header_para.setTailIndent(-66.0);
                header_para.setParagraphSpacingBefore(if is_first { 8.0 } else { 14.0 });
                header_para.setParagraphSpacing(13.0);

                let header_attr = make_attributed_string(
                    lang_label,
                    &header_font,
                    &header_color,
                    Some(&header_para),
                );
                out.appendAttributedString(&header_attr);
                let header_end = out.length();
                let header_nl =
                    make_attributed_string("\n", &header_font, &header_color, Some(&header_para));
                out.appendAttributedString(&header_nl);

                // Monospace code lines with crisp wrapping inside the frosted card.
                let code_size = if muted { 11.5 } else { 12.0 };
                // SAFETY: `NSFontWeightRegular` is a valid AppKit font weight constant.
                let code_font = NSFont::monospacedSystemFontOfSize_weight(code_size, unsafe {
                    NSFontWeightRegular
                });
                let code_color = NSColor::colorWithSRGBRed_green_blue_alpha(
                    0.92,
                    0.96,
                    1.0,
                    if muted { 0.78 } else { 0.96 },
                );
                let code_mid_para = NSMutableParagraphStyle::new();
                code_mid_para.setFirstLineHeadIndent(11.0);
                code_mid_para.setHeadIndent(11.0);
                code_mid_para.setTailIndent(-11.0);
                code_mid_para.setLineSpacing(2.5);
                code_mid_para.setLineBreakMode(NSLineBreakMode::ByCharWrapping);

                let code_end_para = NSMutableParagraphStyle::new();
                code_end_para.setFirstLineHeadIndent(11.0);
                code_end_para.setHeadIndent(11.0);
                code_end_para.setTailIndent(-11.0);
                code_end_para.setLineSpacing(2.5);
                code_end_para.setLineBreakMode(NSLineBreakMode::ByCharWrapping);
                code_end_para.setParagraphSpacing(if is_last {
                    trailing_spacing.max(10.0)
                } else {
                    14.0
                });

                let display_code = if code.is_empty() { " " } else { code.as_str() };
                let lines: Vec<&str> = display_code.split('\n').collect();
                let last_line_idx = lines.len().saturating_sub(1);
                for (line_idx, raw_line) in lines.iter().enumerate() {
                    let is_last_line = line_idx == last_line_idx;
                    let para = if is_last_line {
                        &code_end_para
                    } else {
                        &code_mid_para
                    };
                    let line_text = if raw_line.is_empty() { " " } else { *raw_line };
                    let suffix = if !is_last_line { "\n" } else { "" };
                    let chunk = format!("{line_text}{suffix}");
                    let attr = make_attributed_string(&chunk, &code_font, &code_color, Some(para));
                    out.appendAttributedString(&attr);
                }

                let full_end = out.length();
                if header_end > full_start && full_end > full_start {
                    decorations.code_blocks.push(CodeBlockDecoration {
                        header_range: Utf16Range {
                            location: full_start,
                            length: header_end - full_start,
                        },
                        full_range: Utf16Range {
                            location: full_start,
                            length: full_end - full_start,
                        },
                        code: code.clone(),
                        muted,
                    });
                }

                if append_newline {
                    let nl =
                        make_attributed_string("\n", &code_font, &code_color, Some(&code_end_para));
                    out.appendAttributedString(&nl);
                }
            }
        }
    }
}

fn build_body_attributed_string(
    vm: &HudViewModel,
) -> (Retained<NSMutableAttributedString>, BodyDecorations) {
    let out = NSMutableAttributedString::initWithString(
        NSMutableAttributedString::alloc(),
        &NSString::from_str(""),
    );
    let mut decorations = BodyDecorations::default();

    let sections = plan_body_sections(vm);
    let last_section_idx = sections.len().saturating_sub(1);

    for (sec_idx, section) in sections.iter().enumerate() {
        let has_more = sec_idx < last_section_idx;
        match *section {
            HudBodySection::Notice(notice) => {
                let notice_font = NSFont::systemFontOfSize(12.0);
                let notice_color = srgb_color(HUD_NOTICE_RGBA);
                let para = NSMutableParagraphStyle::new();
                para.setLineSpacing(3.0);
                if has_more {
                    para.setParagraphSpacing(10.0);
                }
                let suffix = if has_more { "\n" } else { "" };
                let attr = make_attributed_string(
                    &format!("{notice}{suffix}"),
                    &notice_font,
                    &notice_color,
                    Some(&para),
                );
                out.appendAttributedString(&attr);
            }
            HudBodySection::CurrentPrompt(prompt) => {
                append_user_prompt_block(&out, prompt, false, has_more);
            }
            HudBodySection::CurrentReply(reply) => {
                append_markdown_body(&out, &mut decorations, reply, false, has_more);
            }
            HudBodySection::EphemeralAck(ack) => {
                let ack_font = NSFont::systemFontOfSize(12.5);
                let ack_color = srgb_color(HUD_SECONDARY_TEXT_RGBA);
                let para = NSMutableParagraphStyle::new();
                para.setLineSpacing(3.0);
                if has_more {
                    para.setParagraphSpacing(6.0);
                }
                let suffix = if has_more { "\n" } else { "" };
                let attr = make_attributed_string(
                    &format!("{ack}{suffix}"),
                    &ack_font,
                    &ack_color,
                    Some(&para),
                );
                out.appendAttributedString(&attr);
            }
            HudBodySection::WorkingHint(hint_text) => {
                let hint_font = NSFont::systemFontOfSize(13.0);
                let hint_color = srgb_color(HUD_SECONDARY_TEXT_RGBA);
                let para = NSMutableParagraphStyle::new();
                para.setLineSpacing(3.5);
                if has_more {
                    para.setParagraphSpacing(10.0);
                }
                let suffix = if has_more { "\n" } else { "" };
                let attr = make_attributed_string(
                    &format!("{hint_text}{suffix}"),
                    &hint_font,
                    &hint_color,
                    Some(&para),
                );
                out.appendAttributedString(&attr);
            }
            HudBodySection::ActivityLines(lines) => {
                // SAFETY: `NSFontWeightRegular` is a valid AppKit font weight constant.
                let mono_font =
                    NSFont::monospacedSystemFontOfSize_weight(11.5, unsafe { NSFontWeightRegular });
                let last_idx = lines.len().saturating_sub(1);

                for (idx, line) in lines.iter().enumerate() {
                    let color = match classify_activity_line(line) {
                        ActivityTone::Success => srgb_color(HUD_ACTIVITY_SUCCESS_RGBA),
                        ActivityTone::Error => srgb_color(HUD_ACTIVITY_ERROR_RGBA),
                        ActivityTone::Active => srgb_color(HUD_ACTIVITY_ACTIVE_RGBA),
                        ActivityTone::Neutral => srgb_color(HUD_SECONDARY_TEXT_RGBA),
                    };
                    let para = NSMutableParagraphStyle::new();
                    para.setLineSpacing(2.5);
                    if idx == last_idx && has_more {
                        para.setParagraphSpacing(10.0);
                    } else {
                        para.setParagraphSpacing(2.0);
                    }
                    let suffix = if idx < last_idx || has_more { "\n" } else { "" };
                    let chunk = format!("{line}{suffix}");
                    let attr = make_attributed_string(&chunk, &mono_font, &color, Some(&para));
                    out.appendAttributedString(&attr);
                }
            }
            HudBodySection::EarlierDivider => {
                // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
                let label_font =
                    NSFont::systemFontOfSize_weight(10.5, unsafe { NSFontWeightMedium });
                let label_color = srgb_color(HUD_EARLIER_LABEL_RGBA);
                let para = NSMutableParagraphStyle::new();
                para.setParagraphSpacingBefore(6.0);
                para.setParagraphSpacing(6.0);
                let suffix = if has_more { "\n" } else { "" };
                let attr = make_attributed_string(
                    &format!("── Earlier ──{suffix}"),
                    &label_font,
                    &label_color,
                    Some(&para),
                );
                out.appendAttributedString(&attr);
            }
            HudBodySection::ArchivedTurn { prompt, reply } => {
                let has_turn_reply = !reply.is_empty();
                if let Some(prompt_text) = prompt {
                    append_user_prompt_block(&out, prompt_text, true, has_turn_reply || has_more);
                }
                if has_turn_reply {
                    append_markdown_body(&out, &mut decorations, reply, true, has_more);
                }
            }
        }
    }

    (out, decorations)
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
                // User clicked outside or switched apps; hide unless pinned.
                on_window_resigned_key_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(windowDidMove:))]
        fn window_did_move(&self, _notification: &NSNotification) {
            if PROGRAMMATIC_MOVE.with(Cell::get) {
                return;
            }
            record_user_drag_position_on_main();
        }
    }

    unsafe impl NSTextDelegate for HudActionTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(textDidChange:))]
        fn text_did_change(&self, _notification: &NSNotification) {
            if let Some(mtm) = MainThreadMarker::new() {
                on_composer_text_changed_on_main(mtm);
            }
        }
    }

    unsafe impl NSTextViewDelegate for HudActionTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(textView:doCommandBySelector:))]
        unsafe fn text_view_do_command_by_selector(
            &self,
            text_view: &NSTextView,
            command_selector: Sel,
        ) -> bool {
            if !text_view.isEditable() {
                false
            } else if command_selector == sel!(insertNewline:) {
                let mods = MainThreadMarker::new()
                    .and_then(|mtm| NSApplication::sharedApplication(mtm).currentEvent())
                    .map(|ev| HudModifiers::from_ns_flags(ev.modifierFlags()))
                    .unwrap_or_default();
                if mods.shift || mods.option {
                    // Shift+Return / Option+Return inserts a newline into the multi-line composer.
                    false
                } else {
                    if !is_current_event_synthetic()
                        && let Some(mtm) = MainThreadMarker::new()
                    {
                        if has_active_permission_prompt_on_main() && is_input_field_empty_on_main()
                        {
                            resolve_permission_prompt_on_main(mtm, true);
                        } else {
                            submit_input_on_main(mtm);
                        }
                    }
                    true
                }
            } else if command_selector == sel!(cancelOperation:) {
                if !is_current_event_synthetic()
                    && let Some(mtm) = MainThreadMarker::new()
                {
                    if has_active_permission_prompt_on_main() {
                        // Resolve pending approval as Deny rather than leaving the agent hung.
                        resolve_permission_prompt_on_main(mtm, false);
                    } else {
                        // Explicit Esc always dismisses the HUD even when pinned.
                        hide_hud_on_main(mtm, true);
                    }
                }
                true
            } else {
                false
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(textView:clickedOnLink:atIndex:))]
        unsafe fn text_view_clicked_on_link_at_index(
            &self,
            _text_view: &NSTextView,
            link: &AnyObject,
            _char_index: usize,
        ) -> bool {
            if !is_current_event_synthetic() {
                open_clicked_link_on_main(link);
            }
            // Always return `true` so AppKit never falls back to its unchecked default opener.
            true
        }
    }

    impl HudActionTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(onWorkspaceDidActivateApp:))]
        fn on_workspace_did_activate_app(&self, notification: &NSNotification) {
            // Prefer the activated NSRunningApplication carried in the notification payload
            // (which stays accurate even during rapid Space/app switches), falling back to
            // `NSWorkspace.frontmostApplication()`.
            let activated = notification.userInfo().and_then(|info| {
                // SAFETY: `NSWorkspaceApplicationKey` is a valid constant `NSWorkspace` userInfo key.
                let key = unsafe { NSWorkspaceApplicationKey };
                info.objectForKey(key)
                    .and_then(|obj| obj.downcast::<NSRunningApplication>().ok())
            });
            if let Some(app) = activated {
                if let Some(meta) = capture_previous_app_metadata(&app) {
                    set_last_previous_app(Some(meta));
                }
                return;
            }
            record_frontmost_non_hud_app_on_main();
        }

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
        #[unsafe(method(onCycleModel:))]
        fn on_cycle_model(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                cycle_model_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onSelectHydrogen:))]
        fn on_select_hydrogen(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                select_model_on_main(mtm, MODEL_HYDROGEN_SLUG, "Hydrogen");
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onSelectHelium:))]
        fn on_select_helium(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                select_model_on_main(mtm, MODEL_HELIUM_SLUG, "Helium");
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onSelectNeon:))]
        fn on_select_neon(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                select_model_on_main(mtm, MODEL_NEON_SLUG, "Neon");
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onTogglePin:))]
        fn on_toggle_pin(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                toggle_pin_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onToggleTts:))]
        fn on_toggle_tts(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                toggle_tts_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onBarTtsClicked:))]
        fn on_bar_tts_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                click_bar_tts_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onStopTtsClicked:))]
        fn on_stop_tts_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            emit_barge_in_tts_on_main();
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onBarMicClicked:))]
        fn on_bar_mic_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                click_bar_mic_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onVoicePillClicked:))]
        fn on_voice_pill_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                click_voice_pill_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onToggleVoiceInput:))]
        fn on_toggle_voice_input(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            toggle_voice_input_on_main();
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onToggleDictation:))]
        fn on_toggle_dictation(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            toggle_dictation_on_main();
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onCopyDictationItem:))]
        fn on_copy_dictation_item(&self, sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            let Some(sender) = sender else {
                return;
            };
            let Some(item) = sender.downcast_ref::<NSMenuItem>() else {
                return;
            };
            let Ok(idx) = usize::try_from(item.tag()) else {
                return;
            };
            if let Some(mtm) = MainThreadMarker::new() {
                copy_dictation_history_item_on_main(mtm, idx);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onClearDictationHistory:))]
        fn on_clear_dictation_history(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            let _ = self
                .ivars()
                .command_tx
                .send(HudCommand::ClearDictationHistory);
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onCenterWindow:))]
        fn on_center_window(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                center_window_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onCopyClicked:))]
        fn on_copy_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                copy_reply_on_main(mtm);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onCopyCodeBlockClicked:))]
        fn on_copy_code_block_clicked(&self, sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            let Some(sender) = sender else {
                return;
            };
            let Some(button) = sender.downcast_ref::<NSButton>() else {
                return;
            };
            let Ok(idx) = usize::try_from(button.tag()) else {
                return;
            };
            if let Some(mtm) = MainThreadMarker::new() {
                copy_code_block_on_main(mtm, idx);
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
        #[unsafe(method(onPermissionAllowClicked:))]
        fn on_permission_allow_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                resolve_permission_prompt_on_main(mtm, true);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onPermissionDenyClicked:))]
        fn on_permission_deny_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(mtm) = MainThreadMarker::new() {
                resolve_permission_prompt_on_main(mtm, false);
            }
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onRestartHudClicked:))]
        fn on_restart_hud_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if EXIT_COMMAND_DELIVERED.load(Ordering::Acquire) {
                return;
            }
            let delivered = self.ivars().command_tx.send(HudCommand::RestartHud).is_ok();
            let already_delivered = if delivered {
                EXIT_COMMAND_DELIVERED.swap(true, Ordering::AcqRel)
            } else {
                EXIT_COMMAND_DELIVERED.load(Ordering::Acquire)
            };
            cancel_all_hud_timers();
            let force_terminate =
                should_force_terminate_on_undelivered_exit(delivered, already_delivered);
            DispatchQueue::main().exec_async(move || {
                if let Some(mtm) = MainThreadMarker::new() {
                    if force_terminate {
                        teardown_hud_on_main(mtm);
                        NSApplication::sharedApplication(mtm).terminate(None);
                    } else {
                        clear_permission_prompt_on_main(mtm);
                        hide_hud_on_main(mtm, false);
                    }
                }
            });
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onQuitClicked:))]
        fn on_quit_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if EXIT_COMMAND_DELIVERED.load(Ordering::Acquire) {
                return;
            }
            let delivered = self.ivars().command_tx.send(HudCommand::Quit).is_ok();
            let already_delivered = if delivered {
                EXIT_COMMAND_DELIVERED.swap(true, Ordering::AcqRel)
            } else {
                EXIT_COMMAND_DELIVERED.load(Ordering::Acquire)
            };
            cancel_all_hud_timers();
            let force_terminate =
                should_force_terminate_on_undelivered_exit(delivered, already_delivered);
            // Defer state teardown/hide to the next main-queue turn so `&self` (retained by
            // `HudState._target`) and the active `NSMenu` finish unwinding action dispatch first.
            // When the command receiver is alive (or an exit/restart drain is already underway),
            // let it shut down cleanly and invoke `HudHandle::shutdown_with`; only terminate
            // immediately if the receiver was already dead before any exit command was delivered.
            DispatchQueue::main().exec_async(move || {
                if let Some(mtm) = MainThreadMarker::new() {
                    if force_terminate {
                        teardown_hud_on_main(mtm);
                        NSApplication::sharedApplication(mtm).terminate(None);
                    } else {
                        clear_permission_prompt_on_main(mtm);
                        hide_hud_on_main(mtm, false);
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

fn is_current_event_option_held() -> bool {
    MainThreadMarker::new()
        .and_then(|mtm| NSApplication::sharedApplication(mtm).currentEvent())
        .is_some_and(|ev| HudModifiers::from_ns_flags(ev.modifierFlags()).option)
}

// ---------------------------------------------------------------------------
// Main-thread HUD state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HudLayoutSignature {
    expanded: bool,
    working: bool,
    has_permission: bool,
    has_permission_detail: bool,
    width_px: i64,
    height_px: i64,
    input_height_px: i64,
    model_label_len: usize,
}

struct HudState {
    config: HudConfig,
    command_tx: mpsc::Sender<HudCommand>,
    panel: Retained<HudPanel>,
    effect_view: Retained<NSVisualEffectView>,
    chrome: Retained<HudChromeView>,
    voice_pill_panel: Retained<HudVoicePanel>,
    voice_pill_view: Retained<HudVoicePillView>,
    voice_pill_label: Retained<NSTextField>,
    voice_pill_hint: Retained<NSTextField>,
    voice_pill_hit_button: Retained<HudPillButton>,
    voice_pill_visible: bool,
    active_voice_pulse_gen: u64,
    voice_pulse_step: u8,
    voice_speaking_hold_ticks: u8,
    voice_speaking_active: bool,
    brand_icon: Retained<NSTextField>,
    spinner: Retained<NSProgressIndicator>,
    input_placeholder: Retained<NSTextField>,
    input_scroll: Retained<NSScrollView>,
    input_view: Retained<HudComposerTextView>,
    input_height: f64,
    bar_model_button: Retained<HudPillButton>,
    bar_tts_button: Retained<HudPillButton>,
    bar_mic_button: Retained<HudPillButton>,
    shortcut_hint: Retained<NSTextField>,
    stop_button: Retained<HudPillButton>,
    permission_title_label: Retained<NSTextField>,
    permission_detail_label: Retained<NSTextField>,
    permission_allow_button: Retained<HudPillButton>,
    permission_deny_button: Retained<HudPillButton>,
    body_scroll: Retained<NSScrollView>,
    body_view: Retained<HudBodyTextView>,
    code_copy_buttons: Vec<Retained<HudPillButton>>,
    copied_code_block: Option<(usize, u64, u64)>,
    measured_body_height: Option<f64>,
    measured_body_width_px: Option<i64>,
    footer_status: Retained<NSTextField>,
    footer_model_button: Retained<HudPillButton>,
    pin_button: Retained<HudPillButton>,
    copy_button: Retained<HudPillButton>,
    reset_button: Retained<HudPillButton>,
    status_item: Retained<NSStatusItem>,
    _menu: Retained<NSMenu>,
    menu_status_item: Retained<NSMenuItem>,
    menu_hydrogen_item: Retained<NSMenuItem>,
    menu_helium_item: Retained<NSMenuItem>,
    menu_neon_item: Retained<NSMenuItem>,
    menu_tts_item: Retained<NSMenuItem>,
    menu_stop_tts_item: Retained<NSMenuItem>,
    menu_voice_item: Retained<NSMenuItem>,
    menu_dictation_item: Retained<NSMenuItem>,
    menu_dictation_history_item: Retained<NSMenuItem>,
    menu_dictation_history_submenu: Retained<NSMenu>,
    dictation_history_items: Vec<HudDictationHistoryItem>,
    menu_pin_item: Retained<NSMenuItem>,
    /// Retained explicitly because AppKit targets and delegates are weak/unretained.
    _target: Retained<HudActionTarget>,
    /// Active global hotkey swallow guard (`CGEventTap` primary, Carbon `RegisterEventHotKey`
    /// fallback); `None` falls back to the observe-only `NSEvent` monitors.
    hotkey_swallow: Option<GlobalHotkeySwallow>,
    global_monitor: Option<Retained<AnyObject>>,
    local_monitor: Option<Retained<AnyObject>>,
    previous_app: Option<Retained<NSRunningApplication>>,
    vm: HudViewModel,
    voice_hotkey_machine: VoiceHotkeyMachine,
    dictation_hotkey_machine: VoiceHotkeyMachine,
    last_body_signature: Option<u64>,
    last_layout_signature: Option<HudLayoutSignature>,
    /// Remembered top-left panel corner in AppKit coordinates after the user drags the panel.
    saved_top_left: Option<Point>,
    visible: bool,
    /// True when the panel was revealed non-activating by `show_toast` while otherwise hidden.
    toast_only_visible: bool,
    active_toast_gen: u64,
    active_copy_gen: u64,
    copy_feedback_active: bool,
    turn_started_at: Option<Instant>,
    active_working_tick_gen: u64,
    step_count_preset: bool,
    permission_slot: PendingPermissionSlot,
}

thread_local! {
    static HUD_STATE: RefCell<Option<HudState>> = const { RefCell::new(None) };
}

fn record_frontmost_non_hud_app_on_main() {
    let own_pid = i32::try_from(std::process::id()).unwrap_or(-1);
    if let Some(frontmost) = NSWorkspace::sharedWorkspace()
        .frontmostApplication()
        .filter(|running| running.processIdentifier() != own_pid)
        && let Some(meta) = capture_previous_app_metadata(&frontmost)
    {
        set_last_previous_app(Some(meta));
    }
}

/// Install the Menu-Bar item, global/local hotkey monitors, and floating Spotlight/Raycast HUD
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
    EXIT_COMMAND_DELIVERED.store(false, Ordering::Release);

    let panel_width = config.panel_width.clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
    let initial_frame = current_hud_frame_on_main(mtm, None, panel_width, COLLAPSED_PANEL_HEIGHT);
    let panel = HudPanel::new(mtm, rect_to_ns_rect(initial_frame));
    panel.setLevel(HUD_WINDOW_LEVEL);
    panel.setFloatingPanel(true);
    panel.setHidesOnDeactivate(false);
    panel.setOpaque(false);
    panel.setBackgroundColor(Some(&NSColor::clearColor()));
    panel.setHasShadow(true);
    panel.setIgnoresMouseEvents(false);
    panel.setMovable(true);
    panel.setMovableByWindowBackground(true);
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
    let effect_view =
        NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), content_rect);
    effect_view.setMaterial(NSVisualEffectMaterial::HUDWindow);
    effect_view.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
    effect_view.setState(NSVisualEffectState::Active);
    effect_view.setWantsLayer(true);
    panel.setContentView(Some(&effect_view));
    // SAFETY: `setWantsLayer(true)` guarantees `effect_view` has a backing `CALayer` on the
    // main thread; `layer`, `setCornerRadius:`, and `setMasksToBounds:` are standard
    // `NSView` / `CALayer` Objective-C selectors matching `(CALayer *)layer`,
    // `(void)setCornerRadius:(CGFloat)`, and `(void)setMasksToBounds:(BOOL)`.
    unsafe {
        let layer: Option<Retained<AnyObject>> = msg_send![&effect_view, layer];
        if let Some(layer) = layer {
            let _: () = msg_send![&layer, setCornerRadius: PANEL_CORNER_RADIUS];
            let _: () = msg_send![&layer, setMasksToBounds: true];
        }
    }

    let chrome = HudChromeView::new(mtm, content_rect);
    effect_view.addSubview(&chrome);

    // Floating non-activating top-center Voice Pill shown whenever voice capture is active while
    // the main HUD panel is hidden (0% idle CPU and hidden until voice starts).
    let voice_pill_rect = current_voice_pill_frame_on_main(mtm);
    let voice_pill_panel = HudVoicePanel::new(mtm, rect_to_ns_rect(voice_pill_rect));
    voice_pill_panel.setLevel(VOICE_PILL_WINDOW_LEVEL);
    voice_pill_panel.setFloatingPanel(true);
    voice_pill_panel.setHidesOnDeactivate(false);
    voice_pill_panel.setOpaque(false);
    voice_pill_panel.setBackgroundColor(Some(&NSColor::clearColor()));
    voice_pill_panel.setHasShadow(true);
    voice_pill_panel.setIgnoresMouseEvents(false);
    voice_pill_panel.setMovable(false);
    voice_pill_panel.setCollectionBehavior(
        NSWindowCollectionBehavior::MoveToActiveSpace
            | NSWindowCollectionBehavior::FullScreenAuxiliary,
    );
    if let Some(dark) = NSAppearance::appearanceNamed(dark_name) {
        voice_pill_panel.setAppearance(Some(&dark));
    }
    let voice_pill_bounds = NSRect::new(
        NSPoint::new(0.0, 0.0),
        NSSize::new(voice_pill_rect.width, voice_pill_rect.height),
    );
    let voice_pill_view = HudVoicePillView::new(mtm, voice_pill_bounds);
    voice_pill_view.setToolTip(Some(&NSString::from_str(
        "Voice capture active · Click to stop & send · Option-click or Esc to cancel",
    )));
    let voice_pill_label = NSTextField::labelWithString(&NSString::from_str("Listening"), mtm);
    // SAFETY: `NSFontWeightSemibold` is a valid AppKit font weight constant.
    voice_pill_label.setFont(Some(&NSFont::systemFontOfSize_weight(13.5, unsafe {
        NSFontWeightSemibold
    })));
    voice_pill_label.setTextColor(Some(&srgb_color(HUD_VOICE_LISTENING_TEXT_RGBA)));
    voice_pill_label.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    voice_pill_label.setMaximumNumberOfLines(1);
    voice_pill_label.setFrame(NSRect::new(
        NSPoint::new(82.0, 12.0),
        NSSize::new((voice_pill_rect.width - 134.0).max(80.0), 20.0),
    ));
    voice_pill_view.addSubview(&voice_pill_label);

    let voice_pill_hint = NSTextField::labelWithString(&NSString::from_str("Esc"), mtm);
    // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
    voice_pill_hint.setFont(Some(&NSFont::systemFontOfSize_weight(11.0, unsafe {
        NSFontWeightMedium
    })));
    voice_pill_hint.setTextColor(Some(&srgb_color(HUD_SHORTCUT_HINT_RGBA)));
    voice_pill_hint.setAlignment(NSTextAlignment::Right);
    voice_pill_hint.setLineBreakMode(NSLineBreakMode::ByClipping);
    voice_pill_hint.setMaximumNumberOfLines(1);
    voice_pill_hint.setFrame(NSRect::new(
        NSPoint::new((voice_pill_rect.width - 48.0).max(160.0), 14.0),
        NSSize::new(34.0, 16.0),
    ));
    voice_pill_view.addSubview(&voice_pill_hint);
    voice_pill_panel.setContentView(Some(&voice_pill_view));

    let target = HudActionTarget::new(mtm, command_tx.clone());
    let target_obj: &AnyObject = &target;
    let window_delegate: &ProtocolObject<dyn NSWindowDelegate> = ProtocolObject::from_ref(&*target);
    panel.setDelegate(Some(window_delegate));

    // Continuously track non-HUD app activations so pinned HUDs and promoted toasts always
    // know the user's true active application.
    record_frontmost_non_hud_app_on_main();
    // SAFETY: `target_obj` implements `onWorkspaceDidActivateApp:`, is retained in `HudState`
    // for the HUD's lifetime, and is explicitly removed from `notificationCenter` in
    // `teardown_hud_on_main`.
    unsafe {
        NSWorkspace::sharedWorkspace()
            .notificationCenter()
            .addObserver_selector_name_object(
                target_obj,
                sel!(onWorkspaceDidActivateApp:),
                Some(NSWorkspaceDidActivateApplicationNotification),
                None,
            );
    }

    let initial_vm = HudViewModel {
        tts_enabled: config.tts_enabled,
        sandbox_bypass: config.sandbox_bypass,
        ..HudViewModel::default()
    };

    // Command bar left slot: crisp `◈` icon when idle, real native spinning indicator when busy.
    let brand_icon = NSTextField::labelWithString(&NSString::from_str("◈"), mtm);
    brand_icon.setFont(Some(&NSFont::systemFontOfSize(18.0)));
    brand_icon.setTextColor(Some(&srgb_color(HUD_BRAND_ICON_RGBA)));
    brand_icon.setAlignment(NSTextAlignment::Center);

    let spinner = NSProgressIndicator::initWithFrame(
        NSProgressIndicator::alloc(mtm),
        NSRect::new(NSPoint::new(20.0, 22.0), NSSize::new(16.0, 16.0)),
    );
    spinner.setStyle(NSProgressIndicatorStyle::Spinning);
    spinner.setControlSize(NSControlSize::Small);
    spinner.setIndeterminate(true);
    spinner.setDisplayedWhenStopped(false);
    spinner.setHidden(true);

    // Command bar center: multi-line auto-growing plain-text composer (`HudComposerTextView`
    // inside `NSScrollView`) with crisp high-contrast white text, bright insertion caret, and a
    // legible placeholder overlay behind the transparent scroll view.
    let placeholder_text = if config.input_placeholder.trim().is_empty() {
        "Ask Copilot…"
    } else {
        config.input_placeholder.as_str()
    };
    let input_placeholder =
        NSTextField::labelWithString(&NSString::from_str(placeholder_text), mtm);
    let input_font = NSFont::systemFontOfSize(INPUT_FONT_SIZE);
    input_placeholder.setFont(Some(&input_font));
    input_placeholder.setTextColor(Some(&srgb_color(HUD_PLACEHOLDER_RGBA)));
    input_placeholder.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    input_placeholder.setMaximumNumberOfLines(1);

    let input_scroll = NSScrollView::initWithFrame(
        NSScrollView::alloc(mtm),
        NSRect::new(
            NSPoint::new(INPUT_LEFT_X, INPUT_V_MARGIN),
            NSSize::new(380.0, MIN_INPUT_HEIGHT),
        ),
    );
    input_scroll.setHasVerticalScroller(true);
    input_scroll.setHasHorizontalScroller(false);
    input_scroll.setAutohidesScrollers(true);
    input_scroll.setDrawsBackground(false);
    input_scroll.setBorderType(NSBorderType::NoBorder);

    let input_view = HudComposerTextView::new(
        mtm,
        NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(380.0, MIN_INPUT_HEIGHT)),
    );
    input_view.setEditable(true);
    input_view.setSelectable(true);
    input_view.setRichText(false);
    input_view.setImportsGraphics(false);
    input_view.setAllowsUndo(true);
    input_view.setDrawsBackground(false);
    input_view.setHorizontallyResizable(false);
    input_view.setVerticallyResizable(true);
    input_view.setMinSize(NSSize::new(0.0, MIN_INPUT_HEIGHT));
    input_view.setMaxSize(NSSize::new(f64::MAX, f64::MAX));
    input_view.setTextContainerInset(NSSize::new(INPUT_TEXT_INSET_X, INPUT_TEXT_INSET_Y));
    input_view.setFont(Some(&input_font));
    input_view.setTextColor(Some(&srgb_color(HUD_PRIMARY_TEXT_RGBA)));
    input_view.setInsertionPointColor(Some(&srgb_color(HUD_CARET_RGBA)));
    let typing_attrs = make_composer_typing_attributes();
    // SAFETY: `typing_attrs` maps valid AppKit `NSAttributedStringKey` constants to matching
    // `NSFont`, `NSColor`, and `NSParagraphStyle` values.
    unsafe { input_view.setTypingAttributes(&typing_attrs) };
    // SAFETY: `input_view` owns its default `NSTextContainer` after `initWithFrame:`.
    if let Some(container) = unsafe { input_view.textContainer() } {
        container.setWidthTracksTextView(true);
        container.setContainerSize(NSSize::new(360.0, f64::MAX));
    }
    let tv_delegate: &ProtocolObject<dyn NSTextViewDelegate> = ProtocolObject::from_ref(&*target);
    input_view.setDelegate(Some(tv_delegate));
    input_scroll.setDocumentView(Some(&input_view));

    // Command bar right slot: model pill + subtle shortcut hint when idle; Stop pill when working.
    let bar_model_color = srgb_color(HUD_CONTROL_TEXT_RGBA);
    let bar_model_button = HudPillButton::new(
        mtm,
        &initial_vm.model_label,
        11.5,
        &bar_model_color,
        PillStyle::subtle_chip(),
        target_obj,
        sel!(onCycleModel:),
    );
    bar_model_button.setToolTip(Some(&NSString::from_str("Switch Copilot model")));

    let bar_tts_button = HudPillButton::new(
        mtm,
        if initial_vm.tts_enabled {
            "Speak"
        } else {
            "Muted"
        },
        11.5,
        &bar_model_color,
        if initial_vm.tts_enabled {
            PillStyle::pinned_blue()
        } else {
            PillStyle::ghost()
        },
        target_obj,
        sel!(onBarTtsClicked:),
    );
    bar_tts_button.setToolTip(Some(&NSString::from_str(
        "Toggle local OmniVoice spoken replies (Speak / Mute)",
    )));

    let bar_mic_button = HudPillButton::new(
        mtm,
        "Mic",
        11.5,
        &bar_model_color,
        PillStyle::ghost(),
        target_obj,
        sel!(onBarMicClicked:),
    );
    let voice_tip = match config.voice_hotkey {
        Some(vk) => format!(
            "Local voice input ({}) · Tap to toggle or hold to talk · Option-click to cancel",
            vk.display_shortcut()
        ),
        None => "Local voice input · Click to speak · Option-click to cancel".to_string(),
    };
    bar_mic_button.setToolTip(Some(&NSString::from_str(&voice_tip)));
    bar_mic_button.setHidden(!config.stt_enabled);

    // Full-bounds transparent button covering the floating Voice Pill above its text labels so
    // first-mouse clicks anywhere on the non-activating pill stop/send (or Option-click cancel)
    // without stealing application focus.
    let voice_pill_hit_button = HudPillButton::new(
        mtm,
        "",
        11.0,
        &bar_model_color,
        PillStyle::transparent_capsule(),
        target_obj,
        sel!(onVoicePillClicked:),
    );
    voice_pill_hit_button.setFrame(voice_pill_bounds);
    voice_pill_hit_button.setToolTip(Some(&NSString::from_str(
        "Voice capture active · Click to stop & send · Option-click or Esc to cancel",
    )));
    voice_pill_view.addSubview(&voice_pill_hit_button);

    let shortcut_hint =
        NSTextField::labelWithString(&NSString::from_str(&config.hotkey.display_shortcut()), mtm);
    // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
    shortcut_hint.setFont(Some(&NSFont::systemFontOfSize_weight(11.5, unsafe {
        NSFontWeightMedium
    })));
    shortcut_hint.setTextColor(Some(&srgb_color(HUD_SHORTCUT_HINT_RGBA)));
    shortcut_hint.setAlignment(NSTextAlignment::Right);
    shortcut_hint.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    shortcut_hint.setMaximumNumberOfLines(1);

    let stop_color = srgb_color(HUD_STOP_DENY_TEXT_RGBA);
    let stop_button = HudPillButton::new(
        mtm,
        "■ Stop",
        12.0,
        &stop_color,
        PillStyle::stop_crimson(),
        target_obj,
        sel!(onStopClicked:),
    );
    stop_button.setHidden(true);

    // Inline amber-tinted permission approval strip (hidden unless a prompt is active).
    let permission_title_label = NSTextField::labelWithString(&NSString::from_str(""), mtm);
    // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
    permission_title_label.setFont(Some(&NSFont::systemFontOfSize_weight(13.0, unsafe {
        NSFontWeightMedium
    })));
    permission_title_label.setTextColor(Some(&srgb_color(HUD_PERMISSION_TITLE_RGBA)));
    permission_title_label.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    permission_title_label.setMaximumNumberOfLines(1);
    permission_title_label.setHidden(true);

    let permission_detail_label = NSTextField::labelWithString(&NSString::from_str(""), mtm);
    // SAFETY: `NSFontWeightRegular` is a valid AppKit font weight constant.
    permission_detail_label.setFont(Some(&NSFont::systemFontOfSize_weight(11.5, unsafe {
        NSFontWeightRegular
    })));
    permission_detail_label.setTextColor(Some(&srgb_color(HUD_PERMISSION_DETAIL_RGBA)));
    permission_detail_label.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    permission_detail_label.setMaximumNumberOfLines(1);
    permission_detail_label.setHidden(true);

    let allow_color = srgb_color(HUD_ALLOW_TEXT_RGBA);
    let permission_allow_button = HudPillButton::new(
        mtm,
        "Allow",
        12.0,
        &allow_color,
        PillStyle::allow_emerald(),
        target_obj,
        sel!(onPermissionAllowClicked:),
    );
    permission_allow_button.setToolTip(Some(&NSString::from_str("Allow tool request (Return)")));
    permission_allow_button.setHidden(true);

    let deny_color = srgb_color(HUD_STOP_DENY_TEXT_RGBA);
    let permission_deny_button = HudPillButton::new(
        mtm,
        "Deny",
        12.0,
        &deny_color,
        PillStyle::stop_crimson(),
        target_obj,
        sel!(onPermissionDenyClicked:),
    );
    permission_deny_button.setToolTip(Some(&NSString::from_str("Deny tool request (Esc)")));
    permission_deny_button.setHidden(true);

    // Expanded scrollable body (live step trace + streaming reply).
    let body_scroll = NSScrollView::initWithFrame(
        NSScrollView::alloc(mtm),
        NSRect::new(
            NSPoint::new(BODY_H_INSET, COMMAND_BAR_HEIGHT + 1.0),
            NSSize::new(400.0, 80.0),
        ),
    );
    body_scroll.setHasVerticalScroller(true);
    body_scroll.setHasHorizontalScroller(false);
    body_scroll.setDrawsBackground(false);
    body_scroll.setBorderType(NSBorderType::NoBorder);
    body_scroll.setHidden(true);

    let body_view = HudBodyTextView::new(
        mtm,
        NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(400.0, 80.0)),
    );
    body_view.setEditable(false);
    body_view.setSelectable(true);
    body_view.setRichText(true);
    body_view.setDrawsBackground(false);
    body_view.setHorizontallyResizable(false);
    body_view.setVerticallyResizable(true);
    body_view.setMinSize(NSSize::new(0.0, 24.0));
    body_view.setMaxSize(NSSize::new(f64::MAX, f64::MAX));
    body_view.setTextContainerInset(NSSize::new(BODY_TEXT_INSET_X, BODY_TEXT_INSET_Y));
    let link_attrs = make_body_link_attributes();
    // SAFETY: `link_attrs` maps valid AppKit `NSAttributedStringKey` constants to matching objects.
    unsafe { body_view.setLinkTextAttributes(Some(&link_attrs)) };
    body_view.setDelegate(Some(tv_delegate));
    // SAFETY: `body_view` owns its default `NSTextContainer` after `initWithFrame:`.
    if let Some(container) = unsafe { body_view.textContainer() } {
        container.setWidthTracksTextView(true);
        container.setContainerSize(NSSize::new(400.0, f64::MAX));
    }
    body_scroll.setDocumentView(Some(&body_view));

    // Expanded 32pt footer bar: muted real token status on left + borderless ghost buttons on right.
    let footer_status =
        NSTextField::labelWithString(&NSString::from_str(&format_footer_status(&initial_vm)), mtm);
    // SAFETY: `NSFontWeightRegular` is a valid AppKit font weight constant.
    footer_status.setFont(Some(&NSFont::monospacedDigitSystemFontOfSize_weight(
        11.5,
        unsafe { NSFontWeightRegular },
    )));
    footer_status.setTextColor(Some(&srgb_color(HUD_SECONDARY_TEXT_RGBA)));
    footer_status.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    footer_status.setMaximumNumberOfLines(1);
    footer_status.setHidden(true);

    let ghost_text_color = srgb_color(HUD_CONTROL_TEXT_RGBA);
    let footer_model_button = HudPillButton::new(
        mtm,
        &format!("{} ▾", initial_vm.model_label),
        11.5,
        &ghost_text_color,
        PillStyle::ghost(),
        target_obj,
        sel!(onCycleModel:),
    );
    footer_model_button.setHidden(true);

    let pin_button = HudPillButton::new(
        mtm,
        "Pin",
        11.5,
        &ghost_text_color,
        PillStyle::ghost(),
        target_obj,
        sel!(onTogglePin:),
    );
    pin_button.setToolTip(Some(&NSString::from_str(
        "Keep floating window visible when switching apps",
    )));
    pin_button.setHidden(true);

    let copy_button = HudPillButton::new(
        mtm,
        "Copy",
        11.5,
        &ghost_text_color,
        PillStyle::ghost(),
        target_obj,
        sel!(onCopyClicked:),
    );
    copy_button.setHidden(true);

    let reset_button = HudPillButton::new(
        mtm,
        "Reset",
        11.5,
        &ghost_text_color,
        PillStyle::ghost(),
        target_obj,
        sel!(onResetClicked:),
    );
    reset_button.setHidden(true);

    chrome.addSubview(&brand_icon);
    chrome.addSubview(&spinner);
    chrome.addSubview(&input_placeholder);
    chrome.addSubview(&input_scroll);
    chrome.addSubview(&bar_model_button);
    chrome.addSubview(&bar_tts_button);
    chrome.addSubview(&bar_mic_button);
    chrome.addSubview(&shortcut_hint);
    chrome.addSubview(&stop_button);
    chrome.addSubview(&permission_title_label);
    chrome.addSubview(&permission_detail_label);
    chrome.addSubview(&permission_allow_button);
    chrome.addSubview(&permission_deny_button);
    chrome.addSubview(&body_scroll);
    chrome.addSubview(&footer_status);
    chrome.addSubview(&footer_model_button);
    chrome.addSubview(&pin_button);
    chrome.addSubview(&copy_button);
    chrome.addSubview(&reset_button);

    // Build native macOS Menu-Bar item (`NSStatusBar`) + polished dropdown `NSMenu`.
    let status_bar = NSStatusBar::systemStatusBar();
    let status_item = status_bar.statusItemWithLength(NSVariableStatusItemLength);
    let bar_title = format_menu_bar_title(&config.menu_bar_title, false);
    if let Some(button) = status_item.button(mtm) {
        button.setTitle(&NSString::from_str(&bar_title));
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

    let menu_status_title = format_menu_status_from_model(&initial_vm);
    let menu_status_item = make_menu_item(mtm, &menu_status_title, None, None);
    menu_status_item.setEnabled(false);
    menu.addItem(&menu_status_item);

    menu.addItem(&NSMenuItem::separatorItem(mtm));

    let menu_hydrogen_item = make_menu_item(
        mtm,
        "Model: Hydrogen (Fast)",
        Some(sel!(onSelectHydrogen:)),
        Some(target_obj),
    );
    menu_hydrogen_item.setState(NSControlStateValueOn);
    menu.addItem(&menu_hydrogen_item);

    let menu_helium_item = make_menu_item(
        mtm,
        "Model: Helium (Fast)",
        Some(sel!(onSelectHelium:)),
        Some(target_obj),
    );
    menu_helium_item.setState(NSControlStateValueOff);
    menu.addItem(&menu_helium_item);

    let menu_neon_item = make_menu_item(
        mtm,
        "Model: Neon (Smart)",
        Some(sel!(onSelectNeon:)),
        Some(target_obj),
    );
    menu_neon_item.setState(NSControlStateValueOff);
    menu.addItem(&menu_neon_item);

    let menu_tts_item = make_menu_item(
        mtm,
        "Speak Replies (Local TTS)",
        Some(sel!(onToggleTts:)),
        Some(target_obj),
    );
    menu_tts_item.setState(if initial_vm.tts_enabled {
        NSControlStateValueOn
    } else {
        NSControlStateValueOff
    });
    menu.addItem(&menu_tts_item);

    let menu_stop_tts_item = make_menu_item(
        mtm,
        "Stop Speaking",
        Some(sel!(onStopTtsClicked:)),
        Some(target_obj),
    );
    menu_stop_tts_item.setEnabled(false);
    menu.addItem(&menu_stop_tts_item);

    let voice_menu_title = match config.voice_hotkey {
        Some(vk) => format!("Voice Input ({})", vk.display_shortcut()),
        None => "Voice Input".to_string(),
    };
    let menu_voice_item = make_menu_item(
        mtm,
        &voice_menu_title,
        Some(sel!(onToggleVoiceInput:)),
        Some(target_obj),
    );
    menu_voice_item.setEnabled(config.stt_enabled);
    menu.addItem(&menu_voice_item);

    let dictation_menu_title = match config.dictation_hotkey {
        Some(dk) => format!("Dictate ({})", dk.display_shortcut()),
        None => "Dictate".to_string(),
    };
    let menu_dictation_item = make_menu_item(
        mtm,
        &dictation_menu_title,
        Some(sel!(onToggleDictation:)),
        Some(target_obj),
    );
    menu_dictation_item.setEnabled(config.dictation_enabled);
    menu.addItem(&menu_dictation_item);

    let menu_dictation_history_item = make_menu_item(mtm, "Recent Dictations", None, None);
    let menu_dictation_history_submenu =
        NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("Recent Dictations"));
    menu_dictation_history_submenu.setAutoenablesItems(false);
    populate_dictation_history_submenu(mtm, &menu_dictation_history_submenu, &[], target_obj);
    menu_dictation_history_item.setSubmenu(Some(&menu_dictation_history_submenu));
    menu_dictation_history_item.setEnabled(true);
    menu.addItem(&menu_dictation_history_item);

    let menu_pin_item = make_menu_item(
        mtm,
        "Pin Floating Window",
        Some(sel!(onTogglePin:)),
        Some(target_obj),
    );
    menu_pin_item.setState(NSControlStateValueOff);
    menu.addItem(&menu_pin_item);

    let center_item = make_menu_item(
        mtm,
        "Center Window",
        Some(sel!(onCenterWindow:)),
        Some(target_obj),
    );
    menu.addItem(&center_item);

    menu.addItem(&NSMenuItem::separatorItem(mtm));

    let reset_item = make_menu_item(
        mtm,
        MENU_RESET_SESSION_LABEL,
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

    let restart_item = make_menu_item(
        mtm,
        MENU_RESTART_HUD_LABEL,
        Some(sel!(onRestartHudClicked:)),
        Some(target_obj),
    );
    menu.addItem(&restart_item);

    let quit_item = make_menu_item(mtm, "Quit", Some(sel!(onQuitClicked:)), Some(target_obj));
    menu.addItem(&quit_item);

    status_item.setMenu(Some(&menu));

    // Install a global hotkey swallow mechanism (`CGEventTap` primary so `SYNTHETIC_MARK`
    // passes through untouched; Carbon `RegisterEventHotKey` fallback when Accessibility TCC is
    // unavailable) so physical `Option+Space` (and any KeyCombo voice/dictation trigger) presses
    // never leak characters or `NSBeep` into foreground apps. Falls back gracefully to observe-only
    // `NSEvent` monitors if both fail.
    let hotkey = config.hotkey;
    let voice_hotkey = if config.stt_enabled {
        config.voice_hotkey
    } else {
        None
    };
    let voice_mode = config.voice_mode;
    let dictation_hotkey = if config.dictation_enabled {
        config.dictation_hotkey
    } else {
        None
    };
    let dictation_mode = config.dictation_mode;
    let voice_combo_for_tap = match voice_hotkey {
        Some(HudVoiceTrigger::KeyCombo(vk)) => Some(vk),
        _ => None,
    };
    let dictation_combo_for_tap = match dictation_hotkey {
        Some(HudVoiceTrigger::KeyCombo(dk)) => Some(dk),
        _ => None,
    };
    let hotkey_swallow = GlobalHotkeySwallow::install(
        hotkey,
        voice_combo_for_tap,
        voice_mode,
        dictation_combo_for_tap,
        dictation_mode,
    );
    let hotkey_swallow_mode = hotkey_swallow
        .as_ref()
        .map_or(HudHotkeySwallowMode::ObserveOnly, GlobalHotkeySwallow::mode);
    let swallow_active = hotkey_swallow.is_some();
    let event_tap_active = matches!(hotkey_swallow_mode, HudHotkeySwallowMode::EventTap);

    // Register global + local monitors for background voice/dictation triggers, Esc barge-in/cancel,
    // and fallback HUD toggle when global hotkey swallowing is unavailable.
    // Global voice and dictation events operate strictly in the background without stealing focus.
    let monitor_mask = NSEventMask::KeyDown
        | NSEventMask::KeyUp
        | NSEventMask::FlagsChanged
        | NSEventMask::LeftMouseDown
        | NSEventMask::RightMouseDown
        | NSEventMask::OtherMouseDown;
    let global_block = RcBlock::new(move |event: NonNull<NSEvent>| {
        // SAFETY: `event` is a valid `NSEvent` reference delivered by AppKit's global monitor.
        let ev = unsafe { event.as_ref() };
        let ev_type = ev.r#type();
        let mods = HudModifiers::from_ns_flags(ev.modifierFlags());
        let synthetic = is_synthetic_event(ev);
        if synthetic {
            return;
        }
        match ev_type {
            NSEventType::LeftMouseDown
            | NSEventType::RightMouseDown
            | NSEventType::OtherMouseDown => {
                handle_voice_chording_interruption_on_main();
            }
            NSEventType::KeyDown => {
                handle_voice_chording_interruption_on_main();
                let repeat = ev.isARepeat();
                let key_code = ev.keyCode();
                if !event_tap_active
                    && let Some(HudVoiceTrigger::KeyCombo(dk)) = dictation_hotkey
                    && dk.matches_event(key_code, mods, repeat, synthetic)
                {
                    handle_dictation_hotkey_down_on_main(dictation_mode);
                    return;
                }
                if !event_tap_active
                    && let Some(HudVoiceTrigger::KeyCombo(vk)) = voice_hotkey
                    && vk.matches_event(key_code, mods, repeat, synthetic)
                {
                    handle_voice_hotkey_down_on_main(voice_mode);
                    return;
                }
                if !swallow_active
                    && hotkey.matches_event(key_code, mods, repeat, synthetic)
                    && let Some(mtm) = MainThreadMarker::new()
                {
                    toggle_hud_on_main(mtm);
                } else if is_bare_escape_key(key_code, mods, repeat, synthetic) {
                    if is_stt_active_on_main() {
                        emit_cancel_voice_input_on_main();
                    } else if is_tts_speaking_on_main() {
                        emit_barge_in_tts_on_main();
                    }
                }
            }
            NSEventType::KeyUp => {
                if let Some(HudVoiceTrigger::KeyCombo(dk)) = dictation_hotkey
                    && ev.keyCode() == dk.key_code
                {
                    handle_dictation_hotkey_release_on_main(dictation_mode);
                }
                if let Some(HudVoiceTrigger::KeyCombo(vk)) = voice_hotkey
                    && ev.keyCode() == vk.key_code
                {
                    handle_voice_hotkey_release_on_main(voice_mode);
                }
            }
            NSEventType::FlagsChanged => {
                match dictation_hotkey {
                    Some(HudVoiceTrigger::DoubleTapModifier(mod_key)) => {
                        handle_dictation_double_tap_flags_on_main(mod_key, mods, dictation_mode);
                    }
                    Some(HudVoiceTrigger::KeyCombo(dk)) if !dk.required_modifiers_held(mods) => {
                        handle_dictation_hotkey_release_on_main(dictation_mode);
                    }
                    _ => {}
                }
                match voice_hotkey {
                    Some(HudVoiceTrigger::DoubleTapModifier(mod_key)) => {
                        handle_voice_double_tap_flags_on_main(mod_key, mods, voice_mode);
                    }
                    Some(HudVoiceTrigger::KeyCombo(vk)) if !vk.required_modifiers_held(mods) => {
                        handle_voice_hotkey_release_on_main(voice_mode);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    });
    let global_monitor =
        NSEvent::addGlobalMonitorForEventsMatchingMask_handler(monitor_mask, &global_block);

    let local_block = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
        // SAFETY: `event` is a valid `NSEvent` reference delivered by AppKit's local monitor.
        let ev = unsafe { event.as_ref() };
        let ev_type = ev.r#type();
        let mods = HudModifiers::from_ns_flags(ev.modifierFlags());
        let synthetic = is_synthetic_event(ev);
        if synthetic {
            return event.as_ptr();
        }
        match ev_type {
            NSEventType::LeftMouseDown
            | NSEventType::RightMouseDown
            | NSEventType::OtherMouseDown => {
                handle_voice_chording_interruption_on_main();
                return event.as_ptr();
            }
            NSEventType::KeyUp => {
                if let Some(HudVoiceTrigger::KeyCombo(dk)) = dictation_hotkey
                    && ev.keyCode() == dk.key_code
                    && handle_dictation_hotkey_release_on_main(dictation_mode)
                {
                    return ptr::null_mut();
                }
                if let Some(HudVoiceTrigger::KeyCombo(vk)) = voice_hotkey
                    && ev.keyCode() == vk.key_code
                    && handle_voice_hotkey_release_on_main(voice_mode)
                {
                    return ptr::null_mut();
                }
                return event.as_ptr();
            }
            NSEventType::FlagsChanged => {
                match dictation_hotkey {
                    Some(HudVoiceTrigger::DoubleTapModifier(mod_key)) => {
                        handle_dictation_double_tap_flags_on_main(mod_key, mods, dictation_mode);
                    }
                    Some(HudVoiceTrigger::KeyCombo(dk)) if !dk.required_modifiers_held(mods) => {
                        handle_dictation_hotkey_release_on_main(dictation_mode);
                    }
                    _ => {}
                }
                match voice_hotkey {
                    Some(HudVoiceTrigger::DoubleTapModifier(mod_key)) => {
                        handle_voice_double_tap_flags_on_main(mod_key, mods, voice_mode);
                    }
                    Some(HudVoiceTrigger::KeyCombo(vk)) if !vk.required_modifiers_held(mods) => {
                        handle_voice_hotkey_release_on_main(voice_mode);
                    }
                    _ => {}
                }
                return event.as_ptr();
            }
            NSEventType::KeyDown => {
                handle_voice_chording_interruption_on_main();
            }
            _ => return event.as_ptr(),
        }
        let repeat = ev.isARepeat();
        let key_code = ev.keyCode();
        if let Some(HudVoiceTrigger::KeyCombo(dk)) = dictation_hotkey
            && dk.matches_event(key_code, mods, false, synthetic)
        {
            if !repeat && !event_tap_active {
                handle_dictation_hotkey_down_on_main(dictation_mode);
            }
            return ptr::null_mut();
        }
        if let Some(HudVoiceTrigger::KeyCombo(vk)) = voice_hotkey
            && vk.matches_event(key_code, mods, false, synthetic)
        {
            if !repeat && !event_tap_active {
                handle_voice_hotkey_down_on_main(voice_mode);
            }
            return ptr::null_mut();
        }
        if hotkey.matches_event(key_code, mods, repeat, synthetic) {
            if !swallow_active && let Some(mtm) = MainThreadMarker::new() {
                toggle_hud_on_main(mtm);
            }
            return ptr::null_mut();
        }
        if is_bare_escape_key(key_code, mods, repeat, synthetic) {
            if is_hud_key_window_on_main()
                && let Some(mtm) = MainThreadMarker::new()
            {
                match resolve_local_escape_action_with_stt(
                    has_active_permission_prompt_on_main(),
                    is_stt_active_on_main(),
                    is_tts_speaking_on_main(),
                ) {
                    LocalEscapeAction::DenyPermission { barge_in_tts } => {
                        if barge_in_tts {
                            emit_barge_in_tts_on_main();
                        }
                        // Resolve active permission prompt as Deny rather than leaving the agent hung.
                        resolve_permission_prompt_on_main(mtm, false);
                    }
                    LocalEscapeAction::CancelStt => {
                        // First Esc cancels active voice capture cleanly without hiding the HUD.
                        emit_cancel_voice_input_on_main();
                    }
                    LocalEscapeAction::StopTtsOnly => {
                        // First Esc silences active TTS without closing the HUD so the user can keep reading.
                        emit_barge_in_tts_on_main();
                    }
                    LocalEscapeAction::HideHud => {
                        // Explicit Esc always dismisses the HUD even when pinned.
                        hide_hud_on_main(mtm, true);
                    }
                }
                return ptr::null_mut();
            }
            if is_stt_active_on_main() {
                emit_cancel_voice_input_on_main();
                return ptr::null_mut();
            }
        }
        if is_cmd_period_key(key_code, mods, repeat, synthetic)
            && is_hud_key_window_on_main()
            && let Some(action) =
                resolve_cmd_period_action(is_tts_speaking_on_main(), is_working_on_main())
        {
            match action {
                HudCommand::BargeInTts => emit_barge_in_tts_on_main(),
                HudCommand::StopActiveTurn => {
                    if let Some(mtm) = MainThreadMarker::new() {
                        emit_stop_active_turn_on_main(mtm);
                    }
                }
                _ => {}
            }
            return ptr::null_mut();
        }
        if is_bare_return_key(key_code, mods, repeat, synthetic)
            && is_hud_key_window_on_main()
            && has_active_permission_prompt_on_main()
            && is_input_field_empty_on_main()
            && let Some(mtm) = MainThreadMarker::new()
        {
            resolve_permission_prompt_on_main(mtm, true);
            return ptr::null_mut();
        }
        event.as_ptr()
    });
    // SAFETY: `local_block` returns either the original valid `NSEvent` pointer or `null` to
    // consume the handled shortcut, matching AppKit's local monitor contract.
    let local_monitor = unsafe {
        NSEvent::addLocalMonitorForEventsMatchingMask_handler(monitor_mask, &local_block)
    };

    let start_visible = config.start_visible;
    let mut state = HudState {
        config,
        command_tx,
        panel,
        effect_view,
        chrome,
        voice_pill_panel,
        voice_pill_view,
        voice_pill_label,
        voice_pill_hint,
        voice_pill_hit_button,
        voice_pill_visible: false,
        active_voice_pulse_gen: 0,
        voice_pulse_step: 0,
        voice_speaking_hold_ticks: 0,
        voice_speaking_active: false,
        brand_icon,
        spinner,
        input_placeholder,
        input_scroll,
        input_view,
        input_height: MIN_INPUT_HEIGHT,
        bar_model_button,
        bar_tts_button,
        bar_mic_button,
        shortcut_hint,
        stop_button,
        permission_title_label,
        permission_detail_label,
        permission_allow_button,
        permission_deny_button,
        body_scroll,
        body_view,
        code_copy_buttons: Vec::new(),
        copied_code_block: None,
        measured_body_height: None,
        measured_body_width_px: None,
        footer_status,
        footer_model_button,
        pin_button,
        copy_button,
        reset_button,
        status_item,
        _menu: menu,
        menu_status_item,
        menu_hydrogen_item,
        menu_helium_item,
        menu_neon_item,
        menu_tts_item,
        menu_stop_tts_item,
        menu_voice_item,
        menu_dictation_item,
        menu_dictation_history_item,
        menu_dictation_history_submenu,
        dictation_history_items: Vec::new(),
        menu_pin_item,
        _target: target,
        hotkey_swallow,
        global_monitor,
        local_monitor,
        previous_app: None,
        vm: initial_vm,
        voice_hotkey_machine: VoiceHotkeyMachine::default(),
        dictation_hotkey_machine: VoiceHotkeyMachine::default(),
        last_body_signature: None,
        last_layout_signature: None,
        saved_top_left: None,
        visible: false,
        toast_only_visible: false,
        active_toast_gen: 0,
        active_copy_gen: 0,
        copy_feedback_active: false,
        turn_started_at: None,
        active_working_tick_gen: 0,
        step_count_preset: false,
        permission_slot: PendingPermissionSlot::default(),
    };
    layout_hud_subviews(mtm, &mut state, initial_frame.width, initial_frame.height);

    HUD_STATE.with(|slot| {
        *slot.borrow_mut() = Some(state);
    });

    tracing::info!(
        shortcut = %hotkey.display_shortcut(),
        hotkey_swallow = ?hotkey_swallow_mode,
        "installed macOS Spotlight frosted-glass Copilot HUD"
    );

    if start_visible {
        show_hud_on_main(mtm);
    }
}

/// Inspect which global hotkey swallowing mechanism is active for the installed HUD.
///
/// Intended for diagnostics and live AppKit smoke tests (`hud_live_smoke`).
#[must_use]
pub fn hud_hotkey_swallow_mode(_mtm: MainThreadMarker) -> HudHotkeySwallowMode {
    HUD_STATE.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|st| st.hotkey_swallow.as_ref())
            .map_or(HudHotkeySwallowMode::ObserveOnly, GlobalHotkeySwallow::mode)
    })
}

/// Summary of rendered Markdown decorations currently active in `body_view`.
///
/// Intended for live AppKit integration checks (`hud_live_smoke`) and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HudBodyMarkdownStats {
    pub inline_code_count: usize,
    pub code_block_count: usize,
    pub visible_code_copy_buttons: usize,
    pub link_run_count: usize,
}

/// Inspect active Markdown decorations and clickable link runs in the live HUD body view.
#[must_use]
pub fn hud_body_markdown_stats(_mtm: MainThreadMarker) -> HudBodyMarkdownStats {
    HUD_STATE.with(|slot| {
        let guard = slot.borrow();
        let Some(st) = guard.as_ref() else {
            return HudBodyMarkdownStats {
                inline_code_count: 0,
                code_block_count: 0,
                visible_code_copy_buttons: 0,
                link_run_count: 0,
            };
        };
        let inline_code_count = st.body_view.inline_code_count();
        let code_block_count = st.body_view.code_blocks().len();
        let visible_code_copy_buttons = st
            .code_copy_buttons
            .iter()
            .filter(|b| !b.isHidden())
            .count();

        let mut link_run_count = 0usize;
        // SAFETY: `body_view` owns its `NSTextStorage` on the main thread; `NSLinkAttributeName`
        // is a valid constant key and `attribute:atIndex:effectiveRange:` is queried strictly
        // within `0..len`.
        if let Some(storage) = unsafe { st.body_view.textStorage() } {
            let len = storage.length();
            let link_key = unsafe { NSLinkAttributeName };
            let mut idx = 0usize;
            while idx < len {
                let mut eff = NSRange::new(0, 0);
                let val: Option<Retained<AnyObject>> = unsafe {
                    msg_send![
                        &storage,
                        attribute: link_key,
                        atIndex: idx,
                        effectiveRange: &mut eff
                    ]
                };
                if val.is_some() {
                    link_run_count += 1;
                }
                let step = eff.length.max(1);
                idx = idx.saturating_add(step);
            }
        }

        HudBodyMarkdownStats {
            inline_code_count,
            code_block_count,
            visible_code_copy_buttons,
            link_run_count,
        }
    })
}

/// Return the ordered non-separator item titles currently installed in the HUD menu-bar dropdown.
///
/// Intended for live AppKit integration checks (`hud_live_smoke`) and diagnostics.
#[must_use]
pub fn hud_menu_item_titles(_mtm: MainThreadMarker) -> Vec<String> {
    HUD_STATE.with(|slot| {
        let guard = slot.borrow();
        let Some(st) = guard.as_ref() else {
            return Vec::new();
        };
        st._menu
            .itemArray()
            .iter()
            .filter(|item| !item.isSeparatorItem())
            .map(|item| item.title().to_string())
            .collect()
    })
}

/// Start the macOS AppKit runloop on the process main thread with the Copilot Menu-Bar item,
/// global hotkey monitor, and floating Spotlight/Raycast-style HUD installed.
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
/// `⇧⌘Z` route through the responder chain inside `input_field` and `body_view`.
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

fn current_voice_pill_frame_on_main(mtm: MainThreadMarker) -> Rect {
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
    compute_voice_pill_frame_appkit(&screens, mouse, fallback_visible)
}

fn current_hud_frame_on_main(
    mtm: MainThreadMarker,
    saved_top_left: Option<Point>,
    panel_width: f64,
    panel_height: f64,
) -> Rect {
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
    compute_hud_frame_with_saved_origin(
        &screens,
        mouse,
        fallback_visible,
        saved_top_left,
        panel_width,
        panel_height,
    )
}

#[cfg(test)]
pub(crate) fn compute_composer_width(
    panel_width: f64,
    working: bool,
    model_label: &str,
    shortcut_label: &str,
) -> f64 {
    compute_composer_width_for_controls(panel_width, working, model_label, shortcut_label, true)
}

pub(crate) fn compute_composer_width_for_controls(
    panel_width: f64,
    working: bool,
    model_label: &str,
    shortcut_label: &str,
    stt_enabled: bool,
) -> f64 {
    let mic_reserve = if stt_enabled {
        8.0 + BAR_MIC_BTN_WIDTH
    } else {
        0.0
    };
    let right_controls_left = if working {
        let stop_x = panel_width - BAR_RIGHT_INSET - STOP_BTN_WIDTH;
        let tts_x = stop_x - 8.0 - BAR_TTS_BTN_WIDTH;
        tts_x - mic_reserve - 10.0
    } else {
        let hint_w = shortcut_hint_width_for_label(shortcut_label);
        let hint_x = panel_width - BAR_RIGHT_INSET - hint_w;
        let chip_w = (model_label.chars().count() as f64 * 7.0 + 20.0).clamp(58.0, 108.0);
        let chip_x = hint_x - 8.0 - chip_w;
        let tts_x = chip_x - 8.0 - BAR_TTS_BTN_WIDTH;
        tts_x - mic_reserve - 10.0
    };
    (right_controls_left - INPUT_LEFT_X).max(80.0)
}

fn measure_composer_height(input_view: &HudComposerTextView, content_width: f64) -> f64 {
    if input_view.string().is_empty() {
        return MIN_INPUT_HEIGHT;
    }
    compute_input_height(measure_text_view_content_height(
        input_view,
        content_width,
        INPUT_TEXT_INSET_X,
        INPUT_TEXT_INSET_Y,
        MIN_INPUT_HEIGHT,
    ))
}

fn measure_text_view_content_height(
    text_view: &NSTextView,
    content_width: f64,
    inset_x: f64,
    inset_y: f64,
    min_height: f64,
) -> f64 {
    let text_w = (content_width - inset_x * 2.0).max(80.0);
    // SAFETY: `text_view` owns its default `NSTextContainer` and `NSLayoutManager` on the
    // main thread for its entire lifetime.
    if let (Some(container), Some(layout_manager)) =
        (unsafe { text_view.textContainer() }, unsafe {
            text_view.layoutManager()
        })
    {
        container.setContainerSize(NSSize::new(text_w, f64::MAX));
        layout_manager.ensureLayoutForTextContainer(&container);
        let used = layout_manager.usedRectForTextContainer(&container);
        (used.size.height + inset_y * 2.0 + 2.0).max(min_height)
    } else {
        min_height
    }
}

fn clear_composer_on_main(st: &mut HudState) {
    st.input_view.setString(&NSString::from_str(""));
    let typing_attrs = make_composer_typing_attributes();
    // SAFETY: `typing_attrs` maps valid AppKit attributed-string keys to matching objects.
    unsafe { st.input_view.setTypingAttributes(&typing_attrs) };
    st.input_placeholder.setHidden(false);
    st.input_height = MIN_INPUT_HEIGHT;
}

fn on_composer_text_changed_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let is_empty = st.input_view.string().is_empty();
        st.input_placeholder.setHidden(!is_empty);
        if is_empty {
            let typing_attrs = make_composer_typing_attributes();
            // SAFETY: `typing_attrs` maps valid AppKit attributed-string keys to matching objects.
            unsafe { st.input_view.setTypingAttributes(&typing_attrs) };
        }

        let scroll_w = st.input_scroll.contentSize().width.max(120.0);
        let new_input_h = measure_composer_height(&st.input_view, scroll_w);
        let height_changed = (st.input_height - new_input_h).abs() > 0.5;
        st.input_height = new_input_h;

        if height_changed {
            let target_w = st
                .config
                .panel_width
                .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
            let target_h = effective_panel_height_on_main(st, target_w);
            if st.visible {
                let cur = ns_rect_to_rect(st.panel.frame());
                let new_frame = visible_resize_frame_on_main(mtm, cur, target_h);
                set_panel_frame_programmatic(&st.panel, new_frame, true);
                layout_hud_subviews(mtm, st, new_frame.width, new_frame.height);
                st.panel.invalidateShadow();
            } else {
                let frame = current_hud_frame_on_main(mtm, st.saved_top_left, target_w, target_h);
                set_panel_frame_programmatic(&st.panel, frame, false);
                layout_hud_subviews(mtm, st, frame.width, frame.height);
            }
        } else {
            let content_size = st.input_scroll.contentSize();
            let content_w = content_size.width.max(100.0);
            let content_h = content_size.height.max(MIN_INPUT_HEIGHT);
            let doc_h = measure_text_view_content_height(
                &st.input_view,
                content_w,
                INPUT_TEXT_INSET_X,
                INPUT_TEXT_INSET_Y,
                content_h,
            );
            st.input_view.setFrameSize(NSSize::new(content_w, doc_h));
        }

        let sel = st.input_view.selectedRange();
        st.input_view.scrollRangeToVisible(sel);
    });
}

fn layout_hud_subviews(mtm: MainThreadMarker, st: &mut HudState, width: f64, height: f64) {
    let expanded = st.vm.is_expanded();
    let working = st.vm.working;
    let has_permission = st.vm.has_pending_permission();
    let has_permission_detail = st.vm.has_pending_permission_detail();
    let input_h = compute_input_height(st.input_height);
    let bar_h = compute_command_bar_height(input_h);
    let expanded_layout =
        compute_expanded_layout(height, bar_h, has_permission, has_permission_detail);

    let full_rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(width, height));
    st.effect_view.setFrame(full_rect);
    st.chrome.setFrame(full_rect);

    // Command bar left slot (`x = 16`), aligned with the top composer line.
    st.brand_icon.setFrame(NSRect::new(
        NSPoint::new(BAR_LEFT_INSET, 17.0),
        NSSize::new(22.0, 26.0),
    ));
    st.spinner.setFrame(NSRect::new(
        NSPoint::new(BAR_LEFT_INSET + 2.0, 22.0),
        NSSize::new(16.0, 16.0),
    ));

    // Command bar right slot, anchored cleanly to the top row while composer grows downward.
    let right_controls_left = if working {
        let stop_x = width - BAR_RIGHT_INSET - STOP_BTN_WIDTH;
        st.stop_button.setFrame(NSRect::new(
            NSPoint::new(stop_x, (COMMAND_BAR_HEIGHT - STOP_BTN_HEIGHT) * 0.5),
            NSSize::new(STOP_BTN_WIDTH, STOP_BTN_HEIGHT),
        ));
        st.stop_button.setHidden(false);
        st.bar_model_button.setHidden(true);
        st.shortcut_hint.setHidden(true);

        let tts_x = stop_x - 8.0 - BAR_TTS_BTN_WIDTH;
        st.bar_tts_button.setFrame(NSRect::new(
            NSPoint::new(tts_x, (COMMAND_BAR_HEIGHT - BAR_TTS_BTN_HEIGHT) * 0.5),
            NSSize::new(BAR_TTS_BTN_WIDTH, BAR_TTS_BTN_HEIGHT),
        ));
        st.bar_tts_button.setHidden(false);
        if st.config.stt_enabled {
            let mic_x = tts_x - 8.0 - BAR_MIC_BTN_WIDTH;
            st.bar_mic_button.setFrame(NSRect::new(
                NSPoint::new(mic_x, (COMMAND_BAR_HEIGHT - BAR_TTS_BTN_HEIGHT) * 0.5),
                NSSize::new(BAR_MIC_BTN_WIDTH, BAR_TTS_BTN_HEIGHT),
            ));
            st.bar_mic_button.setHidden(false);
            mic_x - 10.0
        } else {
            st.bar_mic_button.setHidden(true);
            tts_x - 10.0
        }
    } else {
        st.stop_button.setHidden(true);
        let shortcut_label = st.config.hotkey.display_shortcut();
        let hint_w = shortcut_hint_width_for_label(&shortcut_label);
        let hint_x = width - BAR_RIGHT_INSET - hint_w;
        st.shortcut_hint.setFrame(NSRect::new(
            NSPoint::new(hint_x, 22.0),
            NSSize::new(hint_w, 16.0),
        ));
        st.shortcut_hint.setHidden(false);

        let chip_w = (st.vm.model_label.chars().count() as f64 * 7.0 + 20.0).clamp(58.0, 108.0);
        let chip_x = hint_x - 8.0 - chip_w;
        st.bar_model_button.setFrame(NSRect::new(
            NSPoint::new(chip_x, 18.0),
            NSSize::new(chip_w, 24.0),
        ));
        st.bar_model_button.setHidden(false);

        let tts_x = chip_x - 8.0 - BAR_TTS_BTN_WIDTH;
        st.bar_tts_button.setFrame(NSRect::new(
            NSPoint::new(tts_x, (COMMAND_BAR_HEIGHT - BAR_TTS_BTN_HEIGHT) * 0.5),
            NSSize::new(BAR_TTS_BTN_WIDTH, BAR_TTS_BTN_HEIGHT),
        ));
        st.bar_tts_button.setHidden(false);
        if st.config.stt_enabled {
            let mic_x = tts_x - 8.0 - BAR_MIC_BTN_WIDTH;
            st.bar_mic_button.setFrame(NSRect::new(
                NSPoint::new(mic_x, (COMMAND_BAR_HEIGHT - BAR_TTS_BTN_HEIGHT) * 0.5),
                NSSize::new(BAR_MIC_BTN_WIDTH, BAR_TTS_BTN_HEIGHT),
            ));
            st.bar_mic_button.setHidden(false);
            mic_x - 10.0
        } else {
            st.bar_mic_button.setHidden(true);
            tts_x - 10.0
        }
    };

    // Multi-line auto-growing composer scroll view derived directly from the placed
    // right-slot control origin so the composer never overlaps the model pill or Stop button.
    let input_w = (right_controls_left - INPUT_LEFT_X).max(80.0);
    let input_frame = NSRect::new(
        NSPoint::new(INPUT_LEFT_X, INPUT_V_MARGIN),
        NSSize::new(input_w, input_h),
    );
    st.chrome.set_chrome_state(
        expanded,
        bar_h,
        if expanded {
            expanded_layout.permission_bar_height
        } else {
            0.0
        },
    );

    st.input_scroll.setFrame(input_frame);
    let input_content = st.input_scroll.contentSize();
    let input_content_w = input_content.width.max(120.0);
    let input_content_h = input_content.height.max(MIN_INPUT_HEIGHT);
    st.input_view.setMinSize(NSSize::new(0.0, input_content_h));
    st.input_view
        .setMaxSize(NSSize::new(input_content_w, f64::MAX));
    let input_doc_h = measure_text_view_content_height(
        &st.input_view,
        input_content_w,
        INPUT_TEXT_INSET_X,
        INPUT_TEXT_INSET_Y,
        input_content_h,
    );
    st.input_view
        .setFrameSize(NSSize::new(input_content_w, input_doc_h));

    let placeholder_empty = st.input_view.string().is_empty();
    st.input_placeholder.setHidden(!placeholder_empty);
    st.input_placeholder.setFrame(NSRect::new(
        NSPoint::new(
            INPUT_LEFT_X + INPUT_TEXT_INSET_X + 5.0,
            INPUT_V_MARGIN + INPUT_TEXT_INSET_Y - 1.0,
        ),
        NSSize::new((input_w - INPUT_TEXT_INSET_X * 2.0 - 10.0).max(60.0), 22.0),
    ));

    // Inline permission approval strip (visible only when expanded && has_permission).
    let show_permission_strip = expanded && has_permission;
    st.permission_title_label.setHidden(!show_permission_strip);
    st.permission_allow_button.setHidden(!show_permission_strip);
    st.permission_deny_button.setHidden(!show_permission_strip);
    st.permission_detail_label
        .setHidden(!(show_permission_strip && has_permission_detail));

    if show_permission_strip {
        let perm_top = expanded_layout.permission_bar_top;
        let perm_h = expanded_layout.permission_bar_height;
        let allow_x = width - BAR_RIGHT_INSET - PERMISSION_ALLOW_BTN_WIDTH;
        let deny_x = allow_x - PERMISSION_BTN_GAP - PERMISSION_DENY_BTN_WIDTH;
        let btn_y = perm_top + (perm_h - PERMISSION_BTN_HEIGHT) * 0.5;

        st.permission_allow_button.setFrame(NSRect::new(
            NSPoint::new(allow_x, btn_y),
            NSSize::new(PERMISSION_ALLOW_BTN_WIDTH, PERMISSION_BTN_HEIGHT),
        ));
        st.permission_deny_button.setFrame(NSRect::new(
            NSPoint::new(deny_x, btn_y),
            NSSize::new(PERMISSION_DENY_BTN_WIDTH, PERMISSION_BTN_HEIGHT),
        ));

        let text_x = BAR_LEFT_INSET + 18.0;
        let text_w = (deny_x - 12.0 - text_x).max(120.0);
        if has_permission_detail {
            st.permission_title_label.setFrame(NSRect::new(
                NSPoint::new(text_x, perm_top + 11.0),
                NSSize::new(text_w, 18.0),
            ));
            st.permission_detail_label.setFrame(NSRect::new(
                NSPoint::new(text_x, perm_top + 32.0),
                NSSize::new(text_w, 16.0),
            ));
        } else {
            st.permission_title_label.setFrame(NSRect::new(
                NSPoint::new(text_x, perm_top + (perm_h - 18.0) * 0.5),
                NSSize::new(text_w, 18.0),
            ));
        }
    }

    // Expanded body & 32pt footer bar.
    let show_body = expanded && expanded_layout.body_height >= 8.0;
    st.body_scroll.setHidden(!show_body);
    st.footer_status.setHidden(!expanded);
    st.footer_model_button.setHidden(!expanded);
    st.pin_button.setHidden(!expanded);
    st.copy_button.setHidden(!expanded);
    st.reset_button.setHidden(!expanded);

    if expanded {
        let footer_top = expanded_layout.footer_top;
        if show_body {
            let scroll_w = (width - BODY_H_INSET * 2.0).max(120.0);
            let scroll_h = expanded_layout.body_height;
            st.body_scroll.setFrame(NSRect::new(
                NSPoint::new(BODY_H_INSET, expanded_layout.body_top),
                NSSize::new(scroll_w, scroll_h),
            ));
            let content_size = st.body_scroll.contentSize();
            let content_w = content_size.width.max(100.0);
            let content_h = content_size.height.max(8.0);
            st.body_view.setMinSize(NSSize::new(0.0, content_h));
            st.body_view.setMaxSize(NSSize::new(content_w, f64::MAX));
            let doc_h = measure_text_view_content_height(
                &st.body_view,
                content_w,
                BODY_TEXT_INSET_X,
                BODY_TEXT_INSET_Y,
                content_h,
            );
            st.body_view.setFrameSize(NSSize::new(content_w, doc_h));
            sync_code_block_copy_buttons_on_main(mtm, st);
        } else {
            for btn in &st.code_copy_buttons {
                btn.setHidden(true);
            }
        }

        let btn_y = footer_top + (FOOTER_HEIGHT - FOOTER_BTN_HEIGHT) * 0.5;
        let reset_x = width - 12.0 - FOOTER_RESET_WIDTH;
        let copy_x = reset_x - FOOTER_BTN_GAP - FOOTER_COPY_WIDTH;
        let pin_x = copy_x - FOOTER_BTN_GAP - FOOTER_PIN_WIDTH;
        let model_x = pin_x - FOOTER_BTN_GAP - FOOTER_MODEL_WIDTH;

        st.reset_button.setFrame(NSRect::new(
            NSPoint::new(reset_x, btn_y),
            NSSize::new(FOOTER_RESET_WIDTH, FOOTER_BTN_HEIGHT),
        ));
        st.copy_button.setFrame(NSRect::new(
            NSPoint::new(copy_x, btn_y),
            NSSize::new(FOOTER_COPY_WIDTH, FOOTER_BTN_HEIGHT),
        ));
        st.pin_button.setFrame(NSRect::new(
            NSPoint::new(pin_x, btn_y),
            NSSize::new(FOOTER_PIN_WIDTH, FOOTER_BTN_HEIGHT),
        ));
        st.footer_model_button.setFrame(NSRect::new(
            NSPoint::new(model_x, btn_y),
            NSSize::new(FOOTER_MODEL_WIDTH, FOOTER_BTN_HEIGHT),
        ));

        let status_w = (model_x - 24.0).max(80.0);
        st.footer_status.setFrame(NSRect::new(
            NSPoint::new(16.0, footer_top + 8.0),
            NSSize::new(status_w, 16.0),
        ));
    }

    st.last_layout_signature = Some(HudLayoutSignature {
        expanded,
        working,
        has_permission,
        has_permission_detail,
        width_px: width.round() as i64,
        height_px: height.round() as i64,
        input_height_px: input_h.round() as i64,
        model_label_len: st.vm.model_label.chars().count(),
    });
}

fn update_pin_visuals(st: &HudState) {
    if st.vm.pinned {
        let active_blue = srgb_color(HUD_PINNED_TEXT_RGBA);
        st.pin_button.set_pill_style(PillStyle::pinned_blue());
        st.pin_button.set_styled_title("Pinned", 11.5, &active_blue);
        st.menu_pin_item.setState(NSControlStateValueOn);
    } else {
        let muted = srgb_color(HUD_CONTROL_TEXT_RGBA);
        st.pin_button.set_pill_style(PillStyle::ghost());
        st.pin_button.set_styled_title("Pin", 11.5, &muted);
        st.menu_pin_item.setState(NSControlStateValueOff);
    }
}

fn update_tts_visuals(st: &HudState) {
    let title = tts_pill_label(
        st.vm.tts_enabled,
        st.vm.tts_loading,
        st.vm.tts_speaking,
        st.vm.working,
    );
    if st.vm.tts_enabled && st.vm.tts_loading {
        let active_blue = srgb_color(HUD_PINNED_TEXT_RGBA);
        st.bar_tts_button.set_pill_style(PillStyle::pinned_blue());
        st.bar_tts_button
            .set_styled_title(title, 11.0, &active_blue);
        st.bar_tts_button.setToolTip(Some(&NSString::from_str(
            "Loading local OmniVoice TTS · Click to mute",
        )));
        st.menu_tts_item.setState(NSControlStateValueOn);
        st.menu_stop_tts_item.setEnabled(false);
    } else if st.vm.tts_enabled && st.vm.tts_speaking {
        if st.vm.working {
            // Distinct emerald accent beside crimson turn-`■ Stop` button while both are visible.
            let emerald = srgb_color(HUD_COPIED_TEXT_RGBA);
            st.bar_tts_button
                .set_pill_style(PillStyle::copied_emerald());
            st.bar_tts_button.set_styled_title(title, 11.5, &emerald);
        } else {
            let crimson_text = srgb_color(HUD_STOP_DENY_TEXT_RGBA);
            st.bar_tts_button.set_pill_style(PillStyle::stop_crimson());
            st.bar_tts_button
                .set_styled_title(title, 11.5, &crimson_text);
        }
        st.bar_tts_button.setToolTip(Some(&NSString::from_str(
            "Stop speaking (Esc / ⌘.) · Option-click to mute",
        )));
        st.menu_tts_item.setState(NSControlStateValueOn);
        st.menu_stop_tts_item.setEnabled(true);
    } else if st.vm.tts_enabled {
        let active_blue = srgb_color(HUD_PINNED_TEXT_RGBA);
        st.bar_tts_button.set_pill_style(PillStyle::pinned_blue());
        st.bar_tts_button
            .set_styled_title(title, 11.5, &active_blue);
        st.bar_tts_button.setToolTip(Some(&NSString::from_str(
            "Toggle local OmniVoice spoken replies (Speak / Mute)",
        )));
        st.menu_tts_item.setState(NSControlStateValueOn);
        st.menu_stop_tts_item.setEnabled(false);
    } else {
        let muted = srgb_color(HUD_CONTROL_TEXT_RGBA);
        st.bar_tts_button.set_pill_style(PillStyle::ghost());
        st.bar_tts_button.set_styled_title(title, 11.5, &muted);
        st.bar_tts_button.setToolTip(Some(&NSString::from_str(
            "Toggle local OmniVoice spoken replies (Speak / Mute)",
        )));
        st.menu_tts_item.setState(NSControlStateValueOff);
        st.menu_stop_tts_item.setEnabled(false);
    }
}

fn is_voice_speaking_now(st: &HudState) -> bool {
    let rms = f32::from(st.vm.stt_rms_pct) / 100.0;
    matches!(st.vm.stt_phase, HudSttPhase::Listening)
        && (rms >= VOICE_SPEAKING_RMS_THRESHOLD || st.voice_speaking_hold_ticks > 0)
}

fn update_voice_placeholder_and_pill_labels(st: &HudState, speaking: bool) {
    let pill_status =
        voice_pill_status_label_for_target(st.vm.stt_phase, speaking, st.vm.stt_target);
    st.voice_pill_label
        .setStringValue(&NSString::from_str(pill_status));
    let hint_text = match st.vm.stt_phase {
        HudSttPhase::Listening | HudSttPhase::Loading => "Esc",
        HudSttPhase::Transcribing | HudSttPhase::Idle => "",
    };
    st.voice_pill_hint
        .setStringValue(&NSString::from_str(hint_text));

    let pill_tip = match st.vm.stt_target {
        HudSttTarget::Dictation => {
            "System dictation active · Click to stop & insert · Option-click or Esc to cancel"
        }
        HudSttTarget::Copilot => {
            "Voice capture active · Click to stop & send · Option-click or Esc to cancel"
        }
    };
    let ns_pill_tip = NSString::from_str(pill_tip);
    st.voice_pill_view.setToolTip(Some(&ns_pill_tip));
    st.voice_pill_hit_button.setToolTip(Some(&ns_pill_tip));

    let default_placeholder = if st.config.input_placeholder.trim().is_empty() {
        "Ask Copilot…"
    } else {
        st.config.input_placeholder.as_str()
    };
    // Dictation is decoupled from the Copilot HUD conversation flow, so keep the Copilot HUD
    // composer placeholder untouched while dictating.
    let copilot_phase = match st.vm.stt_target {
        HudSttTarget::Copilot => st.vm.stt_phase,
        HudSttTarget::Dictation => HudSttPhase::Idle,
    };
    let active_placeholder = voice_composer_placeholder(
        copilot_phase,
        speaking,
        default_placeholder,
        st.config.voice_hotkey,
    );
    st.input_placeholder
        .setStringValue(&NSString::from_str(&active_placeholder));
    let placeholder_color = match copilot_phase {
        HudSttPhase::Listening => srgb_color(HUD_VOICE_PLACEHOLDER_RGBA),
        HudSttPhase::Loading | HudSttPhase::Transcribing => srgb_color(HUD_PINNED_TEXT_RGBA),
        HudSttPhase::Idle => srgb_color(HUD_PLACEHOLDER_RGBA),
    };
    st.input_placeholder.setTextColor(Some(&placeholder_color));
}

fn update_visible_voice_surface(st: &HudState, speaking: bool) {
    let copilot_phase = match st.vm.stt_target {
        HudSttTarget::Copilot => st.vm.stt_phase,
        HudSttTarget::Dictation => HudSttPhase::Idle,
    };
    if st.visible || matches!(copilot_phase, HudSttPhase::Idle) {
        st.chrome
            .set_voice_state(copilot_phase, st.vm.stt_rms_pct, st.voice_pulse_step);
    }
    if st.voice_pill_visible || matches!(st.vm.stt_phase, HudSttPhase::Idle) {
        st.voice_pill_view.set_voice_state(
            st.vm.stt_phase,
            st.vm.stt_target,
            st.vm.stt_rms_pct,
            st.voice_pulse_step,
            speaking,
        );
    }
}

fn update_mic_visuals(mtm: MainThreadMarker, st: &mut HudState) {
    let rms = f32::from(st.vm.stt_rms_pct) / 100.0;
    let speaking = is_voice_speaking_now(st);
    st.voice_speaking_active = speaking;
    let copilot_phase = match st.vm.stt_target {
        HudSttTarget::Copilot => st.vm.stt_phase,
        HudSttTarget::Dictation => HudSttPhase::Idle,
    };
    let dictation_phase = match st.vm.stt_target {
        HudSttTarget::Dictation => st.vm.stt_phase,
        HudSttTarget::Copilot => HudSttPhase::Idle,
    };
    let title = mic_pill_label(copilot_phase, rms);
    match copilot_phase {
        HudSttPhase::Listening => {
            let white = srgb_color(HUD_VOICE_LISTENING_TEXT_RGBA);
            st.bar_mic_button
                .set_pill_style(PillStyle::listening_crimson());
            st.bar_mic_button.set_styled_title(title, 11.5, &white);
            let tip = match st.config.voice_hotkey {
                Some(vk) => format!(
                    "Listening · Press {} or click to send · Option-click or Esc to cancel",
                    vk.stop_display_shortcut()
                ),
                None => {
                    "Listening · Click to stop & send · Option-click or Esc to cancel".to_string()
                }
            };
            st.bar_mic_button
                .setToolTip(Some(&NSString::from_str(&tip)));
            st.menu_voice_item
                .setTitle(&NSString::from_str("Stop Voice Input"));
            st.menu_voice_item.setState(NSControlStateValueOn);
        }
        HudSttPhase::Loading => {
            let active_blue = srgb_color(HUD_PINNED_TEXT_RGBA);
            st.bar_mic_button.set_pill_style(PillStyle::pinned_blue());
            st.bar_mic_button
                .set_styled_title(title, 11.0, &active_blue);
            st.bar_mic_button.setToolTip(Some(&NSString::from_str(
                "Loading local SenseVoice + Silero VAD · Click to stop · Esc to cancel",
            )));
            st.menu_voice_item
                .setTitle(&NSString::from_str("Stop Voice Input"));
            st.menu_voice_item.setState(NSControlStateValueOn);
        }
        HudSttPhase::Transcribing => {
            let active_blue = srgb_color(HUD_PINNED_TEXT_RGBA);
            st.bar_mic_button.set_pill_style(PillStyle::pinned_blue());
            st.bar_mic_button
                .set_styled_title(title, 11.0, &active_blue);
            st.bar_mic_button
                .setToolTip(Some(&NSString::from_str("Transcribing local voice input…")));
            st.menu_voice_item
                .setTitle(&NSString::from_str("Transcribing Voice…"));
            st.menu_voice_item.setState(NSControlStateValueOn);
        }
        HudSttPhase::Idle => {
            let muted = srgb_color(HUD_CONTROL_TEXT_RGBA);
            st.bar_mic_button.set_pill_style(PillStyle::ghost());
            st.bar_mic_button.set_styled_title(title, 11.5, &muted);
            let tip = match st.config.voice_hotkey {
                Some(vk) => format!(
                    "Local voice input ({}) · Tap to toggle or hold to talk",
                    vk.display_shortcut()
                ),
                None => "Local voice input · Click to speak".to_string(),
            };
            st.bar_mic_button
                .setToolTip(Some(&NSString::from_str(&tip)));
            let menu_label = match st.config.voice_hotkey {
                Some(vk) => format!("Voice Input ({})", vk.display_shortcut()),
                None => "Voice Input".to_string(),
            };
            st.menu_voice_item
                .setTitle(&NSString::from_str(&menu_label));
            st.menu_voice_item.setState(NSControlStateValueOff);
        }
    }

    match dictation_phase {
        HudSttPhase::Loading | HudSttPhase::Listening => {
            st.menu_dictation_item
                .setTitle(&NSString::from_str("Stop Dictation"));
            st.menu_dictation_item.setState(NSControlStateValueOn);
        }
        HudSttPhase::Transcribing => {
            st.menu_dictation_item
                .setTitle(&NSString::from_str("Transcribing Dictation…"));
            st.menu_dictation_item.setState(NSControlStateValueOn);
        }
        HudSttPhase::Idle => {
            let dict_label = match st.config.dictation_hotkey {
                Some(dk) => format!("Dictate ({})", dk.display_shortcut()),
                None => "Dictate".to_string(),
            };
            st.menu_dictation_item
                .setTitle(&NSString::from_str(&dict_label));
            st.menu_dictation_item.setState(NSControlStateValueOff);
        }
    }

    update_visible_voice_surface(st, speaking);
    update_voice_placeholder_and_pill_labels(st, speaking);

    if let Some(button) = st.status_item.button(mtm) {
        let bar_title = format_menu_bar_title_with_target(
            &st.config.menu_bar_title,
            st.vm.working,
            st.vm.unread_notifications,
            st.vm.stt_phase,
            st.vm.stt_target,
        );
        button.setTitle(&NSString::from_str(&bar_title));
    }
}

fn sync_voice_pill_visibility_on_main(mtm: MainThreadMarker) {
    enum VoicePillAction {
        None,
        Show(Retained<HudVoicePanel>, Rect),
        Hide(Retained<HudVoicePanel>),
    }

    let action = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return VoicePillAction::None;
        };
        let want_visible = should_show_floating_voice_pill_for_target(
            st.vm.stt_phase,
            st.visible,
            st.vm.stt_target,
        );
        let speaking = is_voice_speaking_now(st);
        if want_visible && !st.voice_pill_visible {
            st.voice_pill_visible = true;
            let frame = current_voice_pill_frame_on_main(mtm);
            let bounds = NSRect::new(
                NSPoint::new(0.0, 0.0),
                NSSize::new(frame.width, frame.height),
            );
            st.voice_pill_view.setFrame(bounds);
            st.voice_pill_hit_button.setFrame(bounds);
            st.voice_pill_label.setFrame(NSRect::new(
                NSPoint::new(82.0, 12.0),
                NSSize::new((frame.width - 134.0).max(80.0), 20.0),
            ));
            st.voice_pill_hint.setFrame(NSRect::new(
                NSPoint::new((frame.width - 48.0).max(160.0), 14.0),
                NSSize::new(34.0, 16.0),
            ));
            st.voice_pill_view.set_voice_state(
                st.vm.stt_phase,
                st.vm.stt_target,
                st.vm.stt_rms_pct,
                st.voice_pulse_step,
                speaking,
            );
            update_voice_placeholder_and_pill_labels(st, speaking);
            VoicePillAction::Show(st.voice_pill_panel.clone(), frame)
        } else if !want_visible && st.voice_pill_visible {
            st.voice_pill_visible = false;
            if st.visible {
                let copilot_phase = match st.vm.stt_target {
                    HudSttTarget::Copilot => st.vm.stt_phase,
                    HudSttTarget::Dictation => HudSttPhase::Idle,
                };
                if matches!(copilot_phase, HudSttPhase::Listening) {
                    let rms = f32::from(st.vm.stt_rms_pct) / 100.0;
                    let title = mic_pill_label(copilot_phase, rms);
                    let white = srgb_color(HUD_VOICE_LISTENING_TEXT_RGBA);
                    st.bar_mic_button.set_styled_title(title, 11.5, &white);
                }
                st.chrome
                    .set_voice_state(copilot_phase, st.vm.stt_rms_pct, st.voice_pulse_step);
            }
            VoicePillAction::Hide(st.voice_pill_panel.clone())
        } else {
            VoicePillAction::None
        }
    });

    match action {
        VoicePillAction::None => {}
        VoicePillAction::Show(panel, frame) => {
            panel.setFrame_display(rect_to_ns_rect(frame), true);
            panel.orderFrontRegardless();
            panel.invalidateShadow();
            publish_voice_pill_window_id(&panel);
        }
        VoicePillAction::Hide(panel) => {
            panel.orderOut(None);
            clear_voice_pill_window_id();
        }
    }
}

fn start_voice_pulse_on_main(st: &mut HudState) {
    if st.active_voice_pulse_gen != 0 {
        return;
    }
    let next_gen = VOICE_PULSE_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    st.active_voice_pulse_gen = next_gen;
    schedule_voice_pulse_at(next_gen, Instant::now() + VOICE_PULSE_INTERVAL);
}

fn stop_voice_pulse_on_main(st: &mut HudState) {
    if st.active_voice_pulse_gen == 0
        && st.voice_pulse_step == 0
        && st.voice_speaking_hold_ticks == 0
        && !st.voice_speaking_active
    {
        return;
    }
    cancel_voice_pulse();
    st.active_voice_pulse_gen = 0;
    st.voice_pulse_step = 0;
    st.voice_speaking_hold_ticks = 0;
    st.voice_speaking_active = false;
}

fn on_voice_pulse_tick_on_main(_mtm: MainThreadMarker, generation: u64) {
    let next_schedule = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        if st.vm.stt_phase == HudSttPhase::Idle || st.active_voice_pulse_gen != generation {
            return None;
        }
        st.voice_pulse_step = st.voice_pulse_step.wrapping_add(1);
        let rms = f32::from(st.vm.stt_rms_pct) / 100.0;
        if matches!(st.vm.stt_phase, HudSttPhase::Listening) && rms >= VOICE_SPEAKING_RMS_THRESHOLD
        {
            st.voice_speaking_hold_ticks = VOICE_SPEAKING_HOLD_TICKS;
        } else {
            st.voice_speaking_hold_ticks = st.voice_speaking_hold_ticks.saturating_sub(1);
        }
        let speaking = is_voice_speaking_now(st);
        update_visible_voice_surface(st, speaking);
        if speaking != st.voice_speaking_active {
            st.voice_speaking_active = speaking;
            update_voice_placeholder_and_pill_labels(st, speaking);
        }
        Some((generation, Instant::now() + VOICE_PULSE_INTERVAL))
    });
    if let Some((tick_gen, deadline)) = next_schedule {
        schedule_voice_pulse_at(tick_gen, deadline);
    }
}

fn update_copy_visuals(st: &HudState) {
    if st.copy_feedback_active {
        let emerald = srgb_color(HUD_COPIED_TEXT_RGBA);
        st.copy_button.set_pill_style(PillStyle::copied_emerald());
        st.copy_button.set_styled_title("Copied", 11.5, &emerald);
    } else {
        let muted = srgb_color(HUD_CONTROL_TEXT_RGBA);
        st.copy_button.set_pill_style(PillStyle::ghost());
        st.copy_button.set_styled_title("Copy", 11.5, &muted);
    }
}

fn update_model_visuals(st: &HudState) {
    let bar_color = srgb_color(HUD_CONTROL_TEXT_RGBA);
    st.bar_model_button
        .set_styled_title(&st.vm.model_label, 11.5, &bar_color);

    let footer_color = srgb_color(HUD_CONTROL_TEXT_RGBA);
    st.footer_model_button.set_styled_title(
        &format!("{} ▾", st.vm.model_label),
        11.5,
        &footer_color,
    );

    let is_hydrogen = matches_model_family(&st.vm.model_slug, MODEL_HYDROGEN_SLUG);
    let is_helium = matches_model_family(&st.vm.model_slug, MODEL_HELIUM_SLUG);
    let is_neon = matches_model_family(&st.vm.model_slug, MODEL_NEON_SLUG);
    st.menu_hydrogen_item.setState(if is_hydrogen {
        NSControlStateValueOn
    } else {
        NSControlStateValueOff
    });
    st.menu_helium_item.setState(if is_helium {
        NSControlStateValueOn
    } else {
        NSControlStateValueOff
    });
    st.menu_neon_item.setState(if is_neon {
        NSControlStateValueOn
    } else {
        NSControlStateValueOff
    });
}

fn update_status_labels(st: &HudState) {
    let menu_line = format_menu_status_from_model(&st.vm);
    st.menu_status_item
        .setTitle(&NSString::from_str(&menu_line));
    let footer_text = format_footer_status(&st.vm);
    st.footer_status
        .setStringValue(&NSString::from_str(&footer_text));
}

fn update_permission_visuals(st: &HudState) {
    if let Some(ref perm) = st.vm.pending_permission {
        st.permission_title_label
            .setStringValue(&NSString::from_str(&perm.title_line));
        let detail_text = perm.detail_line.as_deref().unwrap_or("");
        st.permission_detail_label
            .setStringValue(&NSString::from_str(detail_text));
    } else {
        st.permission_title_label
            .setStringValue(&NSString::from_str(""));
        st.permission_detail_label
            .setStringValue(&NSString::from_str(""));
    }
}

fn start_working_timer_on_main(st: &mut HudState, reset_step_count: bool) {
    let now = Instant::now();
    let next_gen = WORKING_TICK_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    st.turn_started_at = Some(now);
    st.active_working_tick_gen = next_gen;
    st.vm.turn_elapsed_secs = Some(0);
    if reset_step_count {
        st.vm.turn_step_count = 0;
    }
    st.step_count_preset = false;
    schedule_working_tick_at(next_gen, now + WORKING_TICK_INTERVAL);
}

fn stop_working_timer_on_main(st: &mut HudState) {
    cancel_working_tick();
    st.turn_started_at = None;
    st.active_working_tick_gen = 0;
    st.vm.turn_elapsed_secs = None;
    st.vm.turn_step_count = 0;
    st.step_count_preset = false;
}

fn sync_working_timer_on_main(st: &mut HudState, was_working: bool, force_restart: bool) {
    if st.vm.working {
        if !was_working || force_restart || st.turn_started_at.is_none() {
            let reset_steps = force_restart || !st.step_count_preset;
            start_working_timer_on_main(st, reset_steps);
        } else if let Some(started_at) = st.turn_started_at {
            st.vm.turn_elapsed_secs = Some(started_at.elapsed().as_secs());
        }
    } else if was_working
        || st.turn_started_at.is_some()
        || st.active_working_tick_gen != 0
        || st.step_count_preset
        || st.vm.turn_step_count != 0
    {
        stop_working_timer_on_main(st);
    }
}

fn on_working_tick_on_main(_mtm: MainThreadMarker, generation: u64) {
    let next_schedule = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        if !st.vm.working || st.active_working_tick_gen != generation {
            return None;
        }
        let started_at = st.turn_started_at?;
        let elapsed_secs = started_at.elapsed().as_secs();
        st.vm.turn_elapsed_secs = Some(elapsed_secs);
        update_status_labels(st);
        let next_second = elapsed_secs.saturating_add(1);
        Some((generation, started_at + Duration::from_secs(next_second)))
    });
    if let Some((tick_gen, deadline)) = next_schedule {
        schedule_working_tick_at(tick_gen, deadline);
    }
}

fn set_turn_step_count_on_main(_mtm: MainThreadMarker, step_count: usize) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.vm.turn_step_count = step_count;
        if st.vm.working {
            if let Some(started_at) = st.turn_started_at {
                st.vm.turn_elapsed_secs = Some(started_at.elapsed().as_secs());
            }
            update_status_labels(st);
        } else {
            st.step_count_preset = true;
        }
    });
}

fn set_sandbox_bypass_on_main(_mtm: MainThreadMarker, bypass: bool) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if st.vm.sandbox_bypass != bypass {
            st.vm.sandbox_bypass = bypass;
            update_status_labels(st);
        }
    });
}

fn has_active_permission_prompt_on_main() -> bool {
    HUD_STATE.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|st| st.permission_slot.is_active())
    })
}

fn is_input_field_empty_on_main() -> bool {
    HUD_STATE.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_none_or(|st| st.input_view.string().to_string().trim().is_empty())
    })
}

fn show_permission_prompt_on_main(
    mtm: MainThreadMarker,
    req: HudPermissionRequest,
    on_decision: PermissionDecisionCallback,
) {
    cancel_toast_auto_hide();
    let display = format_permission_prompt_copy(&req);
    let mut pending_cb = Some(on_decision);
    let outcome = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let cb = pending_cb.take()?;
        let superseded = st.permission_slot.replace(req, cb);
        st.vm.pending_permission = Some(display);
        if st.vm.working
            && let Some(started_at) = st.turn_started_at
        {
            st.vm.turn_elapsed_secs = Some(started_at.elapsed().as_secs());
        }
        let was_visible = st.visible;
        st.visible = true;
        st.toast_only_visible = false;
        if !was_visible {
            let target_w = st
                .config
                .panel_width
                .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
            let target_h = effective_panel_height_on_main(st, target_w);
            let frame = current_hud_frame_on_main(mtm, st.saved_top_left, target_w, target_h);
            set_panel_frame_programmatic(&st.panel, frame, false);
        }
        refresh_hud_visuals_on_main(mtm, st, false);
        Some((st.panel.clone(), was_visible, superseded))
    });

    if let Some((panel, was_visible, superseded)) = outcome {
        if let Some(prev_cb) = superseded {
            prev_cb(false);
        }
        // Order the panel front outside `HUD_STATE`'s `RefCell` borrow so any synchronous
        // delegate callbacks cannot re-enter `HUD_STATE`. Non-disruptively reveal if hidden.
        let _guard = ProgrammaticMoveGuard::enter();
        if was_visible {
            panel.orderFront(None);
        } else {
            panel.orderFrontRegardless();
        }
        panel.invalidateShadow();
        publish_hud_panel_window_id(&panel);
        sync_voice_pill_visibility_on_main(mtm);
    } else if let Some(cb) = pending_cb {
        // HUD is not installed or already torn down; deny cleanly rather than hanging caller.
        cb(false);
    }
}

fn resolve_permission_prompt_on_main(mtm: MainThreadMarker, allow: bool) {
    let resolved = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let had_prompt = st.permission_slot.is_active() || st.vm.pending_permission.is_some();
        let resolved = st.permission_slot.resolve(allow);
        st.vm.pending_permission = None;
        if had_prompt {
            st.vm.ephemeral_ack = None;
            if st.vm.working
                && let Some(started_at) = st.turn_started_at
            {
                st.vm.turn_elapsed_secs = Some(started_at.elapsed().as_secs());
            }
            refresh_hud_visuals_on_main(mtm, st, false);
        }
        resolved
    });
    if let Some((cb, decision)) = resolved {
        cb(decision);
    }
}

fn clear_permission_prompt_on_main(mtm: MainThreadMarker) {
    resolve_permission_prompt_on_main(mtm, false);
}

fn hash_code_text(code: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    code.hash(&mut hasher);
    hasher.finish()
}

fn effective_panel_height_on_main(st: &HudState, effective_w: f64) -> f64 {
    let mut target_h = st.vm.target_panel_height(effective_w, st.input_height);
    if st.vm.is_expanded()
        && let Some(measured_body_h) = st.measured_body_height
    {
        let bar_h = compute_command_bar_height(st.input_height);
        let perm_h = permission_bar_height(
            st.vm.has_pending_permission(),
            st.vm.has_pending_permission_detail(),
        );
        let min_h = MIN_EXPANDED_HEIGHT.max(bar_h + perm_h + FOOTER_HEIGHT + 72.0);
        let measured_total = (bar_h + perm_h + measured_body_h + FOOTER_HEIGHT + 6.0)
            .clamp(min_h.min(MAX_EXPANDED_HEIGHT), MAX_EXPANDED_HEIGHT);
        target_h = target_h.max(measured_total);
    }
    target_h
}

fn refresh_hud_visuals_on_main(mtm: MainThreadMarker, st: &mut HudState, scroll_to_top: bool) {
    // Update menu bar busy glyph (`◈`, `◈🎙`, `◈✎`, `◈·`, `◈•N`) and dropdown live status line.
    if let Some(button) = st.status_item.button(mtm) {
        let bar_title = format_menu_bar_title_with_target(
            &st.config.menu_bar_title,
            st.vm.working,
            st.vm.unread_notifications,
            st.vm.stt_phase,
            st.vm.stt_target,
        );
        button.setTitle(&NSString::from_str(&bar_title));
    }

    // Toggle brand icon vs real native spinning NSProgressIndicator.
    if st.vm.working {
        st.brand_icon.setHidden(true);
        st.spinner.setHidden(false);
        // SAFETY: Passing `None` as sender to `startAnimation:` is valid per AppKit documentation.
        unsafe { st.spinner.startAnimation(None) };
    } else {
        // SAFETY: Passing `None` as sender to `stopAnimation:` is valid per AppKit documentation.
        unsafe { st.spinner.stopAnimation(None) };
        st.spinner.setHidden(true);
        st.brand_icon.setHidden(false);
    }

    update_model_visuals(st);
    update_tts_visuals(st);
    update_mic_visuals(mtm, st);
    update_pin_visuals(st);
    update_copy_visuals(st);
    update_permission_visuals(st);
    update_status_labels(st);

    // Only rewrite `body_view`'s `NSTextStorage` when the rendered body content actually changed,
    // so quiet metadata-only updates (like background `tracked_threads` badge refreshes) never
    // reset the user's scroll position or disrupt reading/typing.
    let body_sig = st.vm.body_content_signature();
    let body_changed = st.last_body_signature != Some(body_sig);
    let written_utf16_len = if body_changed {
        let (attr_body, decorations) = build_body_attributed_string(&st.vm);
        if let Some((copied_idx, _, copied_hash)) = st.copied_code_block
            && decorations
                .code_blocks
                .get(copied_idx)
                .map(|cb| hash_code_text(&cb.code))
                != Some(copied_hash)
        {
            st.copied_code_block = None;
        }
        st.body_view.set_decorations(decorations);
        st.measured_body_height = None;
        // SAFETY: `body_view` owns its `NSTextStorage` for its entire lifetime on the main thread.
        let len = if let Some(storage) = unsafe { st.body_view.textStorage() } {
            storage.setAttributedString(&attr_body);
            attr_body.length()
        } else {
            let fallback_ns = NSString::from_str(&st.vm.response_text);
            st.body_view.setString(&fallback_ns);
            fallback_ns.length()
        };
        st.last_body_signature = Some(body_sig);
        len
    } else {
        st.body_view.string().length()
    };

    let target_w = st
        .config
        .panel_width
        .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
    let model_label_len = st.vm.model_label.chars().count();
    let cur_frame = st.visible.then(|| ns_rect_to_rect(st.panel.frame()));
    let effective_w = cur_frame.map_or(target_w, |f| f.width);
    // Only re-measure composer height when empty or when a layout change (`working`,
    // `model_label`, or panel width) alters the composer's wrap width. Quiet metadata-only
    // updates (e.g. background `tracked_threads` badge refreshes) skip re-measuring so they
    // never mutate `textContainer` or bounce height when classic scrollbars are enabled.
    if st.input_view.string().is_empty() {
        st.input_height = MIN_INPUT_HEIGHT;
    } else {
        let composer_width_changed = st.last_layout_signature.is_none_or(|sig| {
            sig.working != st.vm.working
                || sig.model_label_len != model_label_len
                || sig.width_px != effective_w.round() as i64
        });
        if composer_width_changed {
            let shortcut_label = st.config.hotkey.display_shortcut();
            let outer_w = compute_composer_width_for_controls(
                effective_w,
                st.vm.working,
                &st.vm.model_label,
                &shortcut_label,
                st.config.stt_enabled,
            );
            let scroller_inset =
                (st.input_scroll.frame().size.width - st.input_scroll.contentSize().width).max(0.0);
            let content_w = (outer_w - scroller_inset).max(80.0);
            st.input_height = measure_composer_height(&st.input_view, content_w);
        }
    }
    let effective_w_px = effective_w.round() as i64;
    if !st.vm.is_expanded() || written_utf16_len == 0 {
        st.measured_body_height = None;
        st.measured_body_width_px = None;
    } else if body_changed
        || st.measured_body_height.is_none()
        || st.measured_body_width_px != Some(effective_w_px)
    {
        let scroller_inset =
            (st.body_scroll.frame().size.width - st.body_scroll.contentSize().width).max(0.0);
        let body_content_w = (effective_w - BODY_H_INSET * 2.0 - scroller_inset).max(100.0);
        st.measured_body_height = Some(measure_text_view_content_height(
            &st.body_view,
            body_content_w,
            BODY_TEXT_INSET_X,
            BODY_TEXT_INSET_Y,
            24.0,
        ));
        st.measured_body_width_px = Some(effective_w_px);
    }
    let target_h = effective_panel_height_on_main(st, effective_w);

    if let Some(cur) = cur_frame {
        let new_frame = visible_resize_frame_on_main(mtm, cur, target_h);
        let desired_layout_sig = HudLayoutSignature {
            expanded: st.vm.is_expanded(),
            working: st.vm.working,
            has_permission: st.vm.has_pending_permission(),
            has_permission_detail: st.vm.has_pending_permission_detail(),
            width_px: new_frame.width.round() as i64,
            height_px: new_frame.height.round() as i64,
            input_height_px: compute_input_height(st.input_height).round() as i64,
            model_label_len,
        };
        let frame_changed = (cur.height - new_frame.height).abs() > 0.5
            || (cur.width - new_frame.width).abs() > 0.5
            || (cur.y - new_frame.y).abs() > 0.5;
        let layout_changed = st.last_layout_signature != Some(desired_layout_sig);
        if frame_changed {
            set_panel_frame_programmatic(&st.panel, new_frame, true);
        }
        if frame_changed || layout_changed || body_changed {
            layout_hud_subviews(mtm, st, new_frame.width, new_frame.height);
        }
        if frame_changed {
            st.panel.invalidateShadow();
        }
    } else {
        let frame = current_hud_frame_on_main(mtm, st.saved_top_left, target_w, target_h);
        set_panel_frame_programmatic(&st.panel, frame, false);
        layout_hud_subviews(mtm, st, frame.width, frame.height);
    }

    // Keep the active/latest reply immediately visible at the top whenever a new turn starts,
    // a reply arrives, a toast appears, or the HUD is summoned from hidden. Quiet metadata-only
    // refreshes and mid-stream deltas pass `scroll_to_top = false` so manual scrolling is preserved.
    if scroll_to_top && st.vm.is_expanded() && written_utf16_len > 0 {
        st.body_view.scrollPoint(NSPoint::new(0.0, 0.0));
    }
}

fn is_hud_key_window_on_main() -> bool {
    HUD_STATE.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|st| st.visible && st.panel.isKeyWindow())
    })
}

fn toggle_hud_on_main(mtm: MainThreadMarker) {
    let should_hide = HUD_STATE.with(|slot| {
        slot.borrow().as_ref().is_some_and(|st| {
            should_toggle_hide_hud(
                st.visible,
                st.toast_only_visible,
                st.vm.has_pending_permission(),
            )
        })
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
    if let Some(ref prev) = frontmost
        && let Some(meta) = capture_previous_app_metadata(prev)
    {
        set_last_previous_app(Some(meta));
    }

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
        let target_h = effective_panel_height_on_main(st, target_w);
        let frame = current_hud_frame_on_main(mtm, st.saved_top_left, target_w, target_h);
        set_panel_frame_programmatic(&st.panel, frame, false);
        let was_visible = st.visible;
        st.visible = true;
        st.toast_only_visible = false;
        st.vm.unread_notifications = 0;
        refresh_hud_visuals_on_main(mtm, st, !was_visible);
        Some((st.panel.clone(), st.input_view.clone()))
    });

    if let Some((panel, input_view)) = handles {
        // Activate our Accessory app cleanly (no Dock icon, no menu bar takeover) so the HUD
        // composer receives keyboard input immediately from any frontmost app. Guard against
        // AppKit Spaces/constrain moves during order-front being misrecorded as a user drag.
        let _guard = ProgrammaticMoveGuard::enter();
        #[allow(deprecated)]
        app.activateIgnoringOtherApps(true);
        panel.makeKeyAndOrderFront(None);
        panel.invalidateShadow();
        panel.makeFirstResponder(Some(&input_view));
        publish_hud_panel_window_id(&panel);
    }
    sync_voice_pill_visibility_on_main(mtm);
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
        if st.vm.notice_banner.take().is_some() {
            st.last_body_signature = None;
        }
        Some((st.panel.clone(), st.previous_app.take()))
    });

    let Some((panel, prev_app)) = detached else {
        clear_hud_panel_window_id();
        return;
    };
    panel.orderOut(None);
    clear_hud_panel_window_id();
    sync_voice_pill_visibility_on_main(mtm);

    if restore_previous_app
        && let Some(prev) = prev_app
        && !prev.isTerminated()
    {
        let app = NSApplication::sharedApplication(mtm);
        app.yieldActivationToApplication(&prev);
        prev.activateWithOptions(NSApplicationActivationOptions::empty());
    }
}

fn visible_resize_frame_on_main(
    mtm: MainThreadMarker,
    current_frame: Rect,
    target_height: f64,
) -> Rect {
    let screens: Vec<ScreenRectPair> = NSScreen::screens(mtm)
        .iter()
        .map(|s| ScreenRectPair {
            frame: ns_rect_to_rect(s.frame()),
            visible_frame: ns_rect_to_rect(s.visibleFrame()),
        })
        .collect();
    let fallback_visible = NSScreen::mainScreen(mtm).map(|s| ns_rect_to_rect(s.visibleFrame()));
    compute_visible_resize_frame(&screens, fallback_visible, current_frame, target_height)
}

fn record_user_drag_position_on_main() {
    // Only persist `windowDidMove:` when the user is actively dragging with the primary mouse
    // button held down, ignoring macOS Spaces transitions, display reconfigurations, or system
    // frame constraints.
    if (NSEvent::pressedMouseButtons() & 1) == 0 {
        return;
    }
    HUD_STATE.with(|slot| {
        let Ok(mut guard) = slot.try_borrow_mut() else {
            return;
        };
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.visible {
            return;
        }
        let frame = ns_rect_to_rect(st.panel.frame());
        st.saved_top_left = Some(Point {
            x: frame.x,
            y: frame.y + frame.height,
        });
    });
}

fn center_window_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.saved_top_left = None;
        let target_w = st
            .config
            .panel_width
            .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
        let target_h = effective_panel_height_on_main(st, target_w);
        let frame = current_hud_frame_on_main(mtm, None, target_w, target_h);
        set_panel_frame_programmatic(&st.panel, frame, st.visible);
        layout_hud_subviews(mtm, st, frame.width, frame.height);
    });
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
    let own_pid = i32::try_from(std::process::id()).unwrap_or(-1);
    if let Some(frontmost) = NSWorkspace::sharedWorkspace()
        .frontmostApplication()
        .filter(|running| running.processIdentifier() != own_pid)
        && let Some(meta) = capture_previous_app_metadata(&frontmost)
    {
        set_last_previous_app(Some(meta));
    }
    let should_hide = HUD_STATE.with(|slot| {
        slot.borrow().as_ref().is_some_and(|st| {
            should_auto_hide_on_resign_key_with_permission(
                st.visible,
                st.toast_only_visible,
                st.vm.pinned,
                st.vm.has_pending_permission(),
            )
        })
    });
    if should_hide {
        hide_hud_on_main(mtm, false);
    }
}

fn submit_input_on_main(mtm: MainThreadMarker) {
    let pending_cb = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let raw = st.input_view.string().to_string();
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() {
            return None;
        }
        let cb = st.permission_slot.clear();
        st.vm.pending_permission = None;
        let was_working = st.vm.working;
        clear_composer_on_main(st);
        st.vm.begin_user_turn(trimmed.clone());
        sync_working_timer_on_main(st, was_working, true);
        let _ = st.command_tx.send(HudCommand::Submit(trimmed));
        refresh_hud_visuals_on_main(mtm, st, true);
        cb
    });
    if let Some(cb) = pending_cb {
        cb(false);
    }
}

fn cycle_model_on_main(mtm: MainThreadMarker) {
    let pending_cb = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let cb = st.permission_slot.clear();
        st.vm.pending_permission = None;
        let (slug, _label) = st.vm.cycle_model();
        let _ = st
            .command_tx
            .send(HudCommand::SelectModel(slug.to_string()));
        refresh_hud_visuals_on_main(mtm, st, false);
        cb
    });
    if let Some(cb) = pending_cb {
        cb(false);
    }
}

fn select_model_on_main(mtm: MainThreadMarker, slug: &str, label: &str) {
    let pending_cb = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let cb = st.permission_slot.clear();
        st.vm.pending_permission = None;
        st.vm.select_model(slug, label);
        let _ = st
            .command_tx
            .send(HudCommand::SelectModel(slug.to_string()));
        refresh_hud_visuals_on_main(mtm, st, false);
        cb
    });
    if let Some(cb) = pending_cb {
        cb(false);
    }
}

fn toggle_pin_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.vm.pinned = !st.vm.pinned;
        refresh_hud_visuals_on_main(mtm, st, false);
    });
}

fn toggle_tts_on_main(_mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.vm.tts_enabled = !st.vm.tts_enabled;
        if !st.vm.tts_enabled {
            st.vm.tts_loading = false;
            st.vm.tts_speaking = false;
        }
        update_tts_visuals(st);
        let _ = st
            .command_tx
            .send(HudCommand::SetTtsEnabled(st.vm.tts_enabled));
    });
}

fn click_bar_tts_on_main(_mtm: MainThreadMarker) {
    let option_held = is_current_event_option_held();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let cmd = resolve_bar_tts_click_action(
            st.vm.tts_enabled,
            st.vm.tts_speaking && !st.vm.tts_loading,
            option_held,
        );
        match cmd {
            HudCommand::BargeInTts => {
                st.vm.tts_speaking = false;
            }
            HudCommand::SetTtsEnabled(enabled) => {
                st.vm.tts_enabled = enabled;
                if !enabled {
                    st.vm.tts_loading = false;
                    st.vm.tts_speaking = false;
                }
            }
            _ => {}
        }
        update_tts_visuals(st);
        let _ = st.command_tx.send(cmd);
    });
}

fn set_tts_state_on_main(_mtm: MainThreadMarker, enabled: bool, loading: bool, speaking: bool) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.vm.tts_enabled = enabled;
        st.vm.tts_loading = enabled && loading;
        st.vm.tts_speaking = enabled && speaking;
        update_tts_visuals(st);
    });
}

fn is_tts_speaking_on_main() -> bool {
    HUD_STATE.with(|slot| slot.borrow().as_ref().is_some_and(|st| st.vm.tts_speaking))
}

fn is_stt_active_on_main() -> bool {
    HUD_STATE.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|st| st.vm.stt_phase.is_active())
    })
}

fn set_stt_state_on_main(
    mtm: MainThreadMarker,
    phase: HudSttPhase,
    rms_level: f32,
    target: HudSttTarget,
) {
    let state_changed = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return false;
        };
        let clamped_pct = (rms_level.clamp(0.0, 1.0) * 100.0).round() as u8;
        let effective_target = if matches!(phase, HudSttPhase::Idle) {
            HudSttTarget::Copilot
        } else {
            target
        };
        if st.vm.stt_phase == phase
            && st.vm.stt_target == effective_target
            && st.vm.stt_rms_pct == clamped_pct
        {
            return false;
        }
        let prev_phase = st.vm.stt_phase;
        let prev_target = st.vm.stt_target;
        st.vm.stt_phase = phase;
        st.vm.stt_target = effective_target;
        st.vm.stt_rms_pct = clamped_pct;
        if phase == HudSttPhase::Idle {
            st.voice_hotkey_machine.reset();
            st.dictation_hotkey_machine.reset();
            stop_voice_pulse_on_main(st);
        } else {
            if matches!(phase, HudSttPhase::Listening) && rms_level >= VOICE_SPEAKING_RMS_THRESHOLD
            {
                st.voice_speaking_hold_ticks = VOICE_SPEAKING_HOLD_TICKS;
            } else if !matches!(phase, HudSttPhase::Listening) {
                st.voice_speaking_hold_ticks = 0;
            }
            start_voice_pulse_on_main(st);
        }
        if prev_phase != phase || prev_target != effective_target {
            update_mic_visuals(mtm, st);
            true
        } else {
            // Same phase & target (RMS-only tick): update meter & visible surface without
            // resetting tooltips or redundantly re-applying menu/status bar strings.
            let speaking = is_voice_speaking_now(st);
            if st.visible
                && matches!(phase, HudSttPhase::Listening)
                && matches!(effective_target, HudSttTarget::Copilot)
            {
                let title = mic_pill_label(phase, rms_level);
                let white = srgb_color(HUD_VOICE_LISTENING_TEXT_RGBA);
                st.bar_mic_button.set_styled_title(title, 11.5, &white);
            }
            update_visible_voice_surface(st, speaking);
            if speaking != st.voice_speaking_active {
                st.voice_speaking_active = speaking;
                update_voice_placeholder_and_pill_labels(st, speaking);
            }
            false
        }
    });
    if state_changed {
        sync_voice_pill_visibility_on_main(mtm);
    }
}

fn set_input_text_on_main(mtm: MainThreadMarker, text: &str, focus_hud: bool) {
    let resized = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return false;
        };
        st.input_view.setString(&NSString::from_str(text));
        let typing_attrs = make_composer_typing_attributes();
        // SAFETY: `typing_attrs` maps valid AppKit attributed-string keys to matching objects.
        unsafe { st.input_view.setTypingAttributes(&typing_attrs) };
        st.input_placeholder.setHidden(!text.is_empty());
        let scroll_w = st.input_scroll.contentSize().width.max(120.0);
        st.input_height = measure_composer_height(&st.input_view, scroll_w);
        true
    });
    if resized {
        if focus_hud {
            show_hud_on_main(mtm);
        } else {
            on_composer_text_changed_on_main(mtm);
        }
    }
}

fn click_bar_mic_on_main(_mtm: MainThreadMarker) {
    let option_held = is_current_event_option_held();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.config.stt_enabled {
            return;
        }
        if let Some(cmd) =
            resolve_bar_mic_click_action_with_target(st.vm.stt_phase, st.vm.stt_target, option_held)
        {
            if matches!(cmd, HudCommand::CancelVoiceInput) {
                st.voice_hotkey_machine.reset();
            }
            let _ = st.command_tx.send(cmd);
        }
    });
}

fn click_voice_pill_on_main(_mtm: MainThreadMarker) {
    let option_held = is_current_event_option_held();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if let Some(cmd) = resolve_voice_pill_click_action(st.vm.stt_phase, option_held) {
            if matches!(cmd, HudCommand::CancelVoiceInput) {
                st.voice_hotkey_machine.reset();
                st.dictation_hotkey_machine.reset();
            }
            let _ = st.command_tx.send(cmd);
        }
    });
}

fn toggle_voice_input_on_main() {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.config.stt_enabled {
            return;
        }
        if let Some(cmd) =
            resolve_bar_mic_click_action_with_target(st.vm.stt_phase, st.vm.stt_target, false)
        {
            let _ = st.command_tx.send(cmd);
        }
    });
}

fn toggle_dictation_on_main() {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.config.dictation_enabled {
            return;
        }
        if let Some(cmd) = resolve_dictation_toggle_action(st.vm.stt_phase, st.vm.stt_target) {
            let _ = st.command_tx.send(cmd);
        }
    });
}

/// Heap-allocated context passed via `userInfo` to [`event_tap_hotkey_callback`].
/// Owned exclusively by [`EventTapHotKeyGuard`] on the macOS main thread.
struct EventTapHotKeyContext {
    hotkey: HudHotkey,
    voice_combo: Option<HudHotkey>,
    voice_mode: HudVoiceMode,
    dictation_combo: Option<HudHotkey>,
    dictation_mode: HudVoiceMode,
    tap: Cell<crate::ffi::CFMachPortRef>,
}

/// RAII guard owning an active `CGEventTap` (`kCGSessionEventTap`) attached to the main runloop.
///
/// Swallows matching physical `KeyDown` (and key-repeat) events globally while letting synthetic
/// `desktopd` events stamped with [`crate::ffi::SYNTHETIC_MARK`] pass through untouched.
/// Must be constructed and dropped on the macOS main thread.
struct EventTapHotKeyGuard {
    tap: crate::ffi::CFMachPortRef,
    source: crate::ffi::CFRunLoopSourceRef,
    run_loop: crate::ffi::CFRunLoopRef,
    ctx: *mut EventTapHotKeyContext,
}

impl EventTapHotKeyGuard {
    fn install(
        hotkey: HudHotkey,
        voice_combo: Option<HudHotkey>,
        voice_mode: HudVoiceMode,
        dictation_combo: Option<HudHotkey>,
        dictation_mode: HudVoiceMode,
    ) -> Option<Self> {
        use crate::ffi::{
            CFMachPortCreateRunLoopSource, CFMachPortInvalidate, CFRelease, CFRunLoopAddSource,
            CFRunLoopGetCurrent, CGEventTapCreate, CGEventTapEnable, K_CG_EVENT_KEY_DOWN,
            K_CG_EVENT_TAP_OPTION_DEFAULT, K_CG_HEAD_INSERT_EVENT_TAP, K_CG_SESSION_EVENT_TAP,
            kCFRunLoopCommonModes,
        };

        let ctx = Box::into_raw(Box::new(EventTapHotKeyContext {
            hotkey,
            voice_combo,
            voice_mode,
            dictation_combo,
            dictation_mode,
            tap: Cell::new(ptr::null_mut()),
        }));
        let mask = 1u64 << K_CG_EVENT_KEY_DOWN;
        // SAFETY: `event_tap_hotkey_callback` matches `CGEventTapCallBack`, `ctx` remains valid
        // until `EventTapHotKeyGuard::drop` disables, detaches, and invalidates the tap.
        let tap = unsafe {
            CGEventTapCreate(
                K_CG_SESSION_EVENT_TAP,
                K_CG_HEAD_INSERT_EVENT_TAP,
                K_CG_EVENT_TAP_OPTION_DEFAULT,
                mask,
                event_tap_hotkey_callback,
                ctx.cast(),
            )
        };
        if tap.is_null() {
            // SAFETY: `CGEventTapCreate` failed, so no callback holds `ctx`; reclaim allocation.
            unsafe { drop(Box::from_raw(ctx)) };
            return None;
        }
        // SAFETY: `ctx` is uniquely owned here before the tap is attached to the runloop.
        unsafe { (*ctx).tap.set(tap) };

        // SAFETY: `tap` is a live `CFMachPortRef` returned by `CGEventTapCreate`.
        let source = unsafe { CFMachPortCreateRunLoopSource(ptr::null(), tap, 0) };
        if source.is_null() {
            // SAFETY: Clean up `tap` and `ctx` on runloop-source creation failure.
            unsafe {
                CFMachPortInvalidate(tap);
                CFRelease(tap.cast());
                drop(Box::from_raw(ctx));
            }
            return None;
        }

        // SAFETY: Called on the macOS main thread (`install_hud_on_main`); `kCFRunLoopCommonModes`
        // is a valid CoreFoundation mode constant.
        let run_loop = unsafe { CFRunLoopGetCurrent() };
        // SAFETY: `run_loop`, `source`, and `tap` are valid non-null CF objects on the main thread.
        unsafe {
            CFRunLoopAddSource(run_loop, source, kCFRunLoopCommonModes);
            CGEventTapEnable(tap, true);
        }
        Some(Self {
            tap,
            source,
            run_loop,
            ctx,
        })
    }
}

impl Drop for EventTapHotKeyGuard {
    fn drop(&mut self) {
        use crate::ffi::{
            CFMachPortInvalidate, CFRelease, CFRunLoopRemoveSource, CGEventTapEnable,
            kCFRunLoopCommonModes,
        };

        // SAFETY: `tap`, `source`, `run_loop`, and `ctx` were created in `install` on the main
        // thread. Disabling, detaching from the runloop, invalidating, and releasing the tap
        // guarantees `event_tap_hotkey_callback` can never run after `ctx` is freed.
        unsafe {
            CGEventTapEnable(self.tap, false);
            CFRunLoopRemoveSource(self.run_loop, self.source, kCFRunLoopCommonModes);
            CFMachPortInvalidate(self.tap);
            CFRelease(self.source.cast());
            CFRelease(self.tap.cast());
            drop(Box::from_raw(self.ctx));
        }
    }
}

/// Active `CGEventTap` callback invoked on the main runloop for global `KeyDown` events.
///
/// # Safety
/// Invoked solely by CoreGraphics on the main runloop while [`EventTapHotKeyGuard`] is alive.
unsafe extern "C" fn event_tap_hotkey_callback(
    _proxy: crate::ffi::CGEventTapProxy,
    event_type: u32,
    event: crate::ffi::CGEventRef,
    user_info: *mut std::ffi::c_void,
) -> crate::ffi::CGEventRef {
    use crate::ffi::{
        CGEventGetFlags, CGEventGetIntegerValueField, CGEventTapEnable, K_CG_EVENT_KEY_DOWN,
        K_CG_EVENT_SOURCE_USER_DATA, K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT,
        K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT, K_CG_KEYBOARD_EVENT_AUTOREPEAT,
        K_CG_KEYBOARD_EVENT_KEYCODE,
    };

    if user_info.is_null() {
        return event;
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `user_info` is the live `EventTapHotKeyContext` owned by `EventTapHotKeyGuard`
        // on the main thread; read-only access + main-thread `Cell` read is sound.
        let ctx = unsafe { &*(user_info as *const EventTapHotKeyContext) };
        if event_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT
            || event_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
        {
            let tap = ctx.tap.get();
            if !tap.is_null() {
                // SAFETY: `tap` is the live `CFMachPortRef` for this event tap.
                unsafe { CGEventTapEnable(tap, true) };
            }
            return event;
        }
        if event_type != K_CG_EVENT_KEY_DOWN || event.is_null() {
            return event;
        }

        // SAFETY: `event` is a valid non-null `CGEventRef` delivered to the tap callback.
        let (raw_key_code, raw_repeat, flags, user_data) = unsafe {
            (
                CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE),
                CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_AUTOREPEAT),
                CGEventGetFlags(event),
                CGEventGetIntegerValueField(event, K_CG_EVENT_SOURCE_USER_DATA),
            )
        };
        let Ok(key_code) = u16::try_from(raw_key_code) else {
            return event;
        };

        match decide_hotkey_tap_action_multi(
            ctx.hotkey,
            ctx.voice_combo,
            ctx.dictation_combo,
            key_code,
            flags,
            raw_repeat != 0,
            user_data,
        ) {
            HotkeyTapAction::PassThrough => event,
            HotkeyTapAction::SwallowOnly => ptr::null_mut(),
            HotkeyTapAction::SwallowAndToggle => {
                // Because the tap swallows Space before AppKit monitors observe it, notify the
                // double-tap voice/dictation trigger machines so `Option+Space` never arms them.
                handle_voice_chording_interruption_on_main();
                if let Some(mtm) = MainThreadMarker::new() {
                    toggle_hud_on_main(mtm);
                }
                ptr::null_mut()
            }
            HotkeyTapAction::SwallowAndVoiceDown => {
                handle_voice_chording_interruption_on_main();
                handle_voice_hotkey_down_on_main(ctx.voice_mode);
                ptr::null_mut()
            }
            HotkeyTapAction::SwallowAndDictationDown => {
                handle_voice_chording_interruption_on_main();
                handle_dictation_hotkey_down_on_main(ctx.dictation_mode);
                ptr::null_mut()
            }
        }
    }));

    result.unwrap_or(event)
}

/// Active global hotkey swallow guard: prefers `CGEventTap` (so `SYNTHETIC_MARK` passes through)
/// and falls back to Carbon `RegisterEventHotKey` when Accessibility TCC is unavailable.
enum GlobalHotkeySwallow {
    EventTap { _guard: EventTapHotKeyGuard },
    Carbon { _guard: CarbonHotKeyGuard },
}

impl GlobalHotkeySwallow {
    fn install(
        hotkey: HudHotkey,
        voice_combo: Option<HudHotkey>,
        voice_mode: HudVoiceMode,
        dictation_combo: Option<HudHotkey>,
        dictation_mode: HudVoiceMode,
    ) -> Option<Self> {
        if let Some(guard) = EventTapHotKeyGuard::install(
            hotkey,
            voice_combo,
            voice_mode,
            dictation_combo,
            dictation_mode,
        ) {
            return Some(Self::EventTap { _guard: guard });
        }
        match CarbonHotKeyGuard::register(hotkey) {
            Ok(guard) => {
                tracing::info!(
                    shortcut = %hotkey.display_shortcut(),
                    "CGEventTap unavailable; using Carbon RegisterEventHotKey to swallow HUD hotkey"
                );
                Some(Self::Carbon { _guard: guard })
            }
            Err(status) => {
                tracing::warn!(
                    status,
                    shortcut = %hotkey.display_shortcut(),
                    "CGEventTap and Carbon RegisterEventHotKey unavailable; falling back to observe-only NSEvent monitor"
                );
                None
            }
        }
    }

    const fn mode(&self) -> HudHotkeySwallowMode {
        match self {
            Self::EventTap { .. } => HudHotkeySwallowMode::EventTap,
            Self::Carbon { .. } => HudHotkeySwallowMode::Carbon,
        }
    }
}

/// Four-character Carbon signature (`'ADHK'`) tagging our registered Copilot HUD hotkey.
const HUD_CARBON_HOTKEY_SIGNATURE: u32 = u32::from_be_bytes(*b"ADHK");
/// Numeric Carbon hotkey ID within [`HUD_CARBON_HOTKEY_SIGNATURE`].
const HUD_CARBON_HOTKEY_ID: u32 = 1;

/// RAII guard owning a Carbon HIToolbox `RegisterEventHotKey` + `InstallEventHandler`
/// registration on the application event target.
///
/// Unlike `NSEvent::addGlobalMonitorForEventsMatchingMask_handler` (which is observe-only),
/// Carbon `RegisterEventHotKey` intercepts and consumes the hotkey globally before it reaches
/// foreground apps, preventing `Option+Space` from inserting `\u{00A0}` or causing `NSBeep()`.
/// Must be constructed and dropped on the macOS main thread.
struct CarbonHotKeyGuard {
    handler_ref: crate::ffi::EventHandlerRef,
    hotkey_ref: crate::ffi::EventHotKeyRef,
}

impl CarbonHotKeyGuard {
    fn register(hotkey: HudHotkey) -> Result<Self, crate::ffi::OSStatus> {
        use crate::ffi::{
            CARBON_NO_ERR, EventHotKeyID, EventTypeSpec, GetApplicationEventTarget,
            InstallEventHandler, K_EVENT_CLASS_KEYBOARD, K_EVENT_HOT_KEY_PRESSED,
            RegisterEventHotKey, RemoveEventHandler,
        };

        // SAFETY: `GetApplicationEventTarget` is a Carbon HIToolbox main-thread query returning
        // the process-wide `EventTargetRef` (null only if the HIToolbox runtime is unavailable).
        let target = unsafe { GetApplicationEventTarget() };
        if target.is_null() {
            return Err(-1);
        }

        let spec = EventTypeSpec {
            event_class: K_EVENT_CLASS_KEYBOARD,
            event_kind: K_EVENT_HOT_KEY_PRESSED,
        };
        let mut handler_ref: crate::ffi::EventHandlerRef = ptr::null_mut();
        // SAFETY: `target` is non-null, `carbon_hotkey_handler` has the exact Carbon
        // `EventHandlerProcPtr` ABI, `&spec` points to 1 valid `EventTypeSpec`, and
        // `&mut handler_ref` receives the owned handler reference on success.
        let install_status = unsafe {
            InstallEventHandler(
                target,
                carbon_hotkey_handler,
                1,
                &spec,
                ptr::null_mut(),
                &mut handler_ref,
            )
        };
        if install_status != CARBON_NO_ERR || handler_ref.is_null() {
            return Err(if install_status == CARBON_NO_ERR {
                -1
            } else {
                install_status
            });
        }

        let hk_id = EventHotKeyID {
            signature: HUD_CARBON_HOTKEY_SIGNATURE,
            id: HUD_CARBON_HOTKEY_ID,
        };
        let mut hotkey_ref: crate::ffi::EventHotKeyRef = ptr::null_mut();
        // SAFETY: `target` is valid, `hk_id` is passed by value, and `&mut hotkey_ref` receives
        // the owned registration handle on `CARBON_NO_ERR`.
        let reg_status = unsafe {
            RegisterEventHotKey(
                u32::from(hotkey.key_code),
                hotkey.carbon_modifiers(),
                hk_id,
                target,
                0,
                &mut hotkey_ref,
            )
        };
        if reg_status != CARBON_NO_ERR || hotkey_ref.is_null() {
            // SAFETY: `handler_ref` was returned by `InstallEventHandler` above and has not yet
            // been removed.
            unsafe {
                let _ = RemoveEventHandler(handler_ref);
            }
            return Err(if reg_status == CARBON_NO_ERR {
                -1
            } else {
                reg_status
            });
        }

        Ok(Self {
            handler_ref,
            hotkey_ref,
        })
    }
}

impl Drop for CarbonHotKeyGuard {
    fn drop(&mut self) {
        // SAFETY: `hotkey_ref` and `handler_ref` are valid handles returned by
        // `RegisterEventHotKey` / `InstallEventHandler` and are released exactly once on drop.
        unsafe {
            if !self.hotkey_ref.is_null() {
                let _ = crate::ffi::UnregisterEventHotKey(self.hotkey_ref);
                self.hotkey_ref = ptr::null_mut();
            }
            if !self.handler_ref.is_null() {
                let _ = crate::ffi::RemoveEventHandler(self.handler_ref);
                self.handler_ref = ptr::null_mut();
            }
        }
    }
}

/// Carbon HIToolbox callback invoked on the main thread when our registered global HUD toggle
/// hotkey is pressed.
///
/// # Safety
/// Invoked solely by macOS Carbon's application event dispatcher with a valid `event` handle.
unsafe extern "C" fn carbon_hotkey_handler(
    _next_handler: crate::ffi::EventHandlerCallRef,
    event: crate::ffi::EventRef,
    _user_data: *mut std::ffi::c_void,
) -> crate::ffi::OSStatus {
    use crate::ffi::{
        CARBON_EVENT_NOT_HANDLED_ERR, CARBON_NO_ERR, EventHotKeyID, GetEventParameter,
        K_EVENT_PARAM_DIRECT_OBJECT, TYPE_EVENT_HOT_KEY_ID,
    };

    if event.is_null() {
        return CARBON_EVENT_NOT_HANDLED_ERR;
    }

    let mut hk_id = EventHotKeyID {
        signature: 0,
        id: 0,
    };
    // SAFETY: `event` is non-null per Carbon dispatcher contract and `&mut hk_id` has exact
    // size `size_of::<EventHotKeyID>()` matching `TYPE_EVENT_HOT_KEY_ID`.
    let status = unsafe {
        GetEventParameter(
            event,
            K_EVENT_PARAM_DIRECT_OBJECT,
            TYPE_EVENT_HOT_KEY_ID,
            ptr::null_mut(),
            std::mem::size_of::<EventHotKeyID>(),
            ptr::null_mut(),
            (&mut hk_id as *mut EventHotKeyID).cast(),
        )
    };
    if status != CARBON_NO_ERR
        || hk_id.signature != HUD_CARBON_HOTKEY_SIGNATURE
        || hk_id.id != HUD_CARBON_HOTKEY_ID
    {
        return CARBON_EVENT_NOT_HANDLED_ERR;
    }

    // Never unwind across the C FFI boundary.
    let _ = std::panic::catch_unwind(|| {
        // Because Carbon swallows the Space keyDown before AppKit monitors observe it,
        // explicitly notify the double-tap voice trigger machine so `Option+Space` never
        // arms or collides with `⌥⌥` double-Option voice capture.
        handle_voice_chording_interruption_on_main();
        if let Some(mtm) = MainThreadMarker::new() {
            toggle_hud_on_main(mtm);
        }
    });
    CARBON_NO_ERR
}

fn handle_voice_chording_interruption_on_main() {
    HUD_STATE.with(|slot| {
        if let Some(st) = slot.borrow_mut().as_mut() {
            let voice_cancel = st.voice_hotkey_machine.on_chording_interruption();
            let dictation_cancel = st.dictation_hotkey_machine.on_chording_interruption();
            if let Some(cmd) = voice_cancel.or(dictation_cancel) {
                let _ = st.command_tx.send(cmd);
            }
        }
    });
}

fn handle_voice_double_tap_flags_on_main(
    mod_key: HudModifierKey,
    mods: HudModifiers,
    mode: HudVoiceMode,
) {
    let now = Instant::now();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.config.stt_enabled
            || !can_trigger_voice_for_target(
                st.vm.stt_phase,
                st.vm.stt_target,
                HudSttTarget::Copilot,
            )
        {
            st.voice_hotkey_machine.sync_modifier_ignored(mod_key, mods);
            return;
        }
        if let Some(cmd) = st
            .voice_hotkey_machine
            .on_double_tap_flags_changed(mod_key, mods, mode, st.vm.stt_phase, now)
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Copilot))
        {
            let _ = st.command_tx.send(cmd);
        }
    });
}

fn handle_dictation_double_tap_flags_on_main(
    mod_key: HudModifierKey,
    mods: HudModifiers,
    mode: HudVoiceMode,
) {
    let now = Instant::now();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.config.dictation_enabled
            || !can_trigger_voice_for_target(
                st.vm.stt_phase,
                st.vm.stt_target,
                HudSttTarget::Dictation,
            )
        {
            st.dictation_hotkey_machine
                .sync_modifier_ignored(mod_key, mods);
            return;
        }
        if let Some(cmd) = st
            .dictation_hotkey_machine
            .on_double_tap_flags_changed(mod_key, mods, mode, st.vm.stt_phase, now)
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation))
        {
            let _ = st.command_tx.send(cmd);
        }
    });
}

fn handle_voice_hotkey_down_on_main(mode: HudVoiceMode) {
    let now = Instant::now();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.config.stt_enabled
            || !can_trigger_voice_for_target(
                st.vm.stt_phase,
                st.vm.stt_target,
                HudSttTarget::Copilot,
            )
        {
            return;
        }
        if let Some(cmd) = st
            .voice_hotkey_machine
            .on_key_down(mode, st.vm.stt_phase, now)
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Copilot))
        {
            let _ = st.command_tx.send(cmd);
        }
    });
}

fn handle_voice_hotkey_release_on_main(mode: HudVoiceMode) -> bool {
    let now = Instant::now();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return false;
        };
        if !st.voice_hotkey_machine.is_key_down_active() {
            return false;
        }
        if let Some(cmd) = st.voice_hotkey_machine.on_release(mode, now) {
            let _ = st.command_tx.send(cmd);
        }
        true
    })
}

fn handle_dictation_hotkey_down_on_main(mode: HudVoiceMode) {
    let now = Instant::now();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if !st.config.dictation_enabled
            || !can_trigger_voice_for_target(
                st.vm.stt_phase,
                st.vm.stt_target,
                HudSttTarget::Dictation,
            )
        {
            return;
        }
        if let Some(cmd) = st
            .dictation_hotkey_machine
            .on_key_down(mode, st.vm.stt_phase, now)
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation))
        {
            let _ = st.command_tx.send(cmd);
        }
    });
}

fn handle_dictation_hotkey_release_on_main(mode: HudVoiceMode) -> bool {
    let now = Instant::now();
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return false;
        };
        if !st.dictation_hotkey_machine.is_key_down_active() {
            return false;
        }
        if let Some(cmd) = st
            .dictation_hotkey_machine
            .on_release(mode, now)
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation))
        {
            let _ = st.command_tx.send(cmd);
        }
        true
    })
}

fn emit_cancel_voice_input_on_main() {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.voice_hotkey_machine.reset();
        st.dictation_hotkey_machine.reset();
        let _ = st.command_tx.send(HudCommand::CancelVoiceInput);
    });
}

fn is_working_on_main() -> bool {
    HUD_STATE.with(|slot| slot.borrow().as_ref().is_some_and(|st| st.vm.working))
}

fn emit_barge_in_tts_on_main() {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if st.vm.tts_speaking {
            st.vm.tts_speaking = false;
            update_tts_visuals(st);
        }
        let _ = st.command_tx.send(HudCommand::BargeInTts);
    });
}

fn emit_stop_active_turn_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        if let Some(st) = slot.borrow().as_ref() {
            let _ = st.command_tx.send(HudCommand::StopActiveTurn);
        }
    });
    apply_local_stop_feedback_on_main(mtm);
}

fn copy_reply_on_main(_mtm: MainThreadMarker) {
    let copied_gen = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let text = st.vm.copyable_text()?;
        let pasteboard = NSPasteboard::generalPasteboard();
        pasteboard.clearContents();
        let ns_str = NSString::from_str(&text);
        // SAFETY: `NSPasteboardTypeString` is a valid constant AppKit pasteboard type.
        let ok = pasteboard.setString_forType(&ns_str, unsafe { NSPasteboardTypeString });
        if !ok {
            return None;
        }
        let next_gen = COPY_GEN.fetch_add(1, Ordering::AcqRel) + 1;
        st.active_copy_gen = next_gen;
        st.copy_feedback_active = true;
        update_copy_visuals(st);
        Some(next_gen)
    });

    if let Some(generation) = copied_gen {
        schedule_copy_label_reset(generation, COPY_FEEDBACK_DURATION);
    }
}

fn reset_copy_button_if_matching_on_main(_mtm: MainThreadMarker, generation: u64) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if st.copy_feedback_active && st.active_copy_gen == generation {
            st.copy_feedback_active = false;
            update_copy_visuals(st);
        }
    });
}

fn update_code_copy_button_visual(button: &HudPillButton, copied: bool) {
    if copied {
        let emerald = NSColor::colorWithSRGBRed_green_blue_alpha(0.45, 0.90, 0.65, 1.0);
        button.set_pill_style(PillStyle::copied_emerald());
        button.set_styled_title("Copied", 10.5, &emerald);
    } else {
        let muted = NSColor::colorWithSRGBRed_green_blue_alpha(0.84, 0.89, 0.96, 0.90);
        button.set_pill_style(PillStyle::subtle_chip());
        button.set_styled_title("Copy", 10.5, &muted);
    }
}

fn sync_code_block_copy_buttons_on_main(mtm: MainThreadMarker, st: &mut HudState) {
    let code_blocks = st.body_view.code_blocks();
    if code_blocks.is_empty() {
        for btn in &st.code_copy_buttons {
            btn.setHidden(true);
        }
        return;
    }

    // SAFETY: `body_view` owns its `NSTextStorage`, `NSLayoutManager`, and `NSTextContainer`
    // on the main thread for its entire lifetime.
    let (Some(storage), Some(layout_manager), Some(container)) = (
        unsafe { st.body_view.textStorage() },
        unsafe { st.body_view.layoutManager() },
        unsafe { st.body_view.textContainer() },
    ) else {
        for btn in &st.code_copy_buttons {
            btn.setHidden(true);
        }
        return;
    };
    layout_manager.ensureLayoutForTextContainer(&container);
    let storage_len = storage.length();
    let origin = st.body_view.textContainerOrigin();
    let view_width = st.body_view.bounds().size.width;

    // Grow button pool lazily to match the number of visible fenced code blocks.
    let target_obj: &AnyObject = &st._target;
    let default_color = NSColor::colorWithSRGBRed_green_blue_alpha(0.84, 0.89, 0.96, 0.90);
    while st.code_copy_buttons.len() < code_blocks.len() {
        let btn = HudPillButton::new(
            mtm,
            "Copy",
            10.5,
            &default_color,
            PillStyle::subtle_chip(),
            target_obj,
            sel!(onCopyCodeBlockClicked:),
        );
        btn.setToolTip(Some(&NSString::from_str("Copy code block")));
        st.body_view.addSubview(&btn);
        st.code_copy_buttons.push(btn);
    }

    for (idx, cb) in code_blocks.iter().enumerate() {
        let btn = &st.code_copy_buttons[idx];
        let Some(geom) =
            compute_code_block_card_geometry(&layout_manager, origin, view_width, storage_len, cb)
        else {
            btn.setHidden(true);
            continue;
        };
        let is_copied = st
            .copied_code_block
            .is_some_and(|(copied_idx, _, copied_hash)| {
                copied_idx == idx && copied_hash == hash_code_text(&cb.code)
            });
        let btn_w = if is_copied { 52.0 } else { 44.0 };
        let btn_h = 18.0;
        let btn_x = (geom.card_rect.origin.x + geom.card_rect.size.width - 7.0 - btn_w)
            .max(geom.card_rect.origin.x + 8.0);
        let btn_y = geom.header_rect.origin.y + (geom.header_rect.size.height - btn_h) * 0.5;
        btn.setTag(idx as isize);
        btn.setFrame(NSRect::new(
            NSPoint::new(btn_x, btn_y),
            NSSize::new(btn_w, btn_h),
        ));
        update_code_copy_button_visual(btn, is_copied);
        btn.setHidden(false);
    }

    for btn in &st.code_copy_buttons[code_blocks.len()..] {
        btn.setHidden(true);
    }
}

fn copy_code_block_on_main(mtm: MainThreadMarker, idx: usize) {
    let copied_gen = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let code_blocks = st.body_view.code_blocks();
        let cb = code_blocks.get(idx)?;
        let pasteboard = NSPasteboard::generalPasteboard();
        pasteboard.clearContents();
        let ns_str = NSString::from_str(&cb.code);
        // SAFETY: `NSPasteboardTypeString` is a valid constant AppKit pasteboard type.
        let ok = pasteboard.setString_forType(&ns_str, unsafe { NSPasteboardTypeString });
        if !ok {
            return None;
        }
        let next_gen = CODE_COPY_GEN.fetch_add(1, Ordering::AcqRel) + 1;
        st.copied_code_block = Some((idx, next_gen, hash_code_text(&cb.code)));
        sync_code_block_copy_buttons_on_main(mtm, st);
        Some(next_gen)
    });

    if let Some(generation) = copied_gen {
        schedule_code_copy_label_reset(generation, COPY_FEEDBACK_DURATION);
    }
}

fn reset_code_copy_button_if_matching_on_main(mtm: MainThreadMarker, generation: u64) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if st
            .copied_code_block
            .is_some_and(|(_, active_gen, _)| active_gen == generation)
        {
            st.copied_code_block = None;
            sync_code_block_copy_buttons_on_main(mtm, st);
        }
    });
}

fn open_clicked_link_on_main(link: &AnyObject) {
    let raw_url = if let Some(ns_str) = link.downcast_ref::<NSString>() {
        ns_str.to_string()
    } else if let Some(ns_url) = link.downcast_ref::<NSURL>() {
        ns_url
            .absoluteString()
            .map(|s| s.to_string())
            .unwrap_or_default()
    } else {
        return;
    };

    let Some(target) = validate_link_url(&raw_url) else {
        tracing::warn!(url = %raw_url, "blocked unsafe or invalid HUD Markdown link");
        return;
    };

    let workspace = NSWorkspace::sharedWorkspace();
    match target {
        SafeLinkTarget::WebUrl(url) => {
            if let Some(ns_url) = NSURL::URLWithString(&NSString::from_str(&url)) {
                let opened = workspace.openURL(&ns_url);
                if !opened {
                    tracing::warn!(url = %url, "NSWorkspace failed to open web link");
                }
            }
        }
        SafeLinkTarget::LocalFile { path, reveal_only } => {
            let Ok(canonical) = std::fs::canonicalize(&path) else {
                tracing::warn!(path = %path.display(), "clicked HUD file link does not exist");
                return;
            };
            let is_exec_or_unknown = match std::fs::metadata(&canonical) {
                Ok(meta) => meta.is_file() && (meta.permissions().mode() & 0o111) != 0,
                Err(_) => true,
            };
            let must_reveal =
                reveal_only || path_requires_reveal_only(&canonical) || is_exec_or_unknown;
            let Some(path_str) = canonical.to_str() else {
                return;
            };
            let file_url = NSURL::fileURLWithPath(&NSString::from_str(path_str));
            if must_reveal {
                let urls = NSArray::from_retained_slice(&[file_url]);
                workspace.activateFileViewerSelectingURLs(&urls);
            } else {
                let opened = workspace.openURL(&file_url);
                if !opened {
                    tracing::warn!(path = %canonical.display(), "NSWorkspace failed to open local file link");
                }
            }
        }
    }
}

fn apply_local_reset_feedback_on_main(mtm: MainThreadMarker) {
    let pending_cb = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let cb = st.permission_slot.clear();
        st.vm.apply_local_reset();
        stop_working_timer_on_main(st);
        st.copy_feedback_active = false;
        st.copied_code_block = None;
        clear_composer_on_main(st);
        refresh_hud_visuals_on_main(mtm, st, false);
        cb
    });
    if let Some(cb) = pending_cb {
        cb(false);
    }
}

fn apply_local_stop_feedback_on_main(mtm: MainThreadMarker) {
    let pending_cb = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        let cb = st.permission_slot.clear();
        st.vm.pending_permission = None;
        st.vm.working = false;
        st.vm.phase_label = Some("Stopped".to_string());
        stop_working_timer_on_main(st);
        refresh_hud_visuals_on_main(mtm, st, false);
        cb
    });
    if let Some(cb) = pending_cb {
        cb(false);
    }
}

fn apply_status_update_on_main(mtm: MainThreadMarker, update: HudStatusUpdate) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let was_working = st.vm.working;
        let scroll_to_top = update.reply_text.is_some() || (!was_working && update.working);
        st.vm.apply_status_update(update);
        sync_working_timer_on_main(st, was_working, false);
        refresh_hud_visuals_on_main(mtm, st, scroll_to_top);
    });
}

fn apply_live_update_on_main(mtm: MainThreadMarker, update: HudLiveUpdate) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let was_working = st.vm.working;
        let had_reply = !st.vm.response_text.trim_end().is_empty();
        let update_working = update.working;
        let has_reply_replacement = update
            .reply_text
            .as_deref()
            .is_some_and(|r| !r.trim_end().is_empty());
        let has_activity_update = update
            .activity_lines
            .as_ref()
            .is_some_and(|lines| !lines.is_empty());
        st.vm.apply_live_update(update);
        let has_reply_now = !st.vm.response_text.trim_end().is_empty();
        let scroll_to_top = should_scroll_body_to_top_on_live_update(
            was_working,
            had_reply,
            update_working,
            has_reply_replacement,
            has_reply_now,
            has_activity_update,
        );
        sync_working_timer_on_main(st, was_working, false);
        refresh_hud_visuals_on_main(mtm, st, scroll_to_top);
    });
}

fn set_idle_phase_hint_on_main(mtm: MainThreadMarker, label: &str) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if st.vm.apply_idle_phase_hint(label) {
            refresh_hud_visuals_on_main(mtm, st, false);
        }
    });
}

fn begin_background_turn_on_main(mtm: MainThreadMarker, label: String) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let was_working = st.vm.working;
        st.vm.begin_user_turn(label);
        st.step_count_preset = false;
        sync_working_timer_on_main(st, was_working, true);
        refresh_hud_visuals_on_main(mtm, st, true);
    });
}

fn increment_unread_badge_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let interactively_open = st.visible && !st.toast_only_visible;
        if interactively_open {
            return;
        }
        st.vm.unread_notifications = st.vm.unread_notifications.saturating_add(1);
        if let Some(button) = st.status_item.button(mtm) {
            let bar_title = format_menu_bar_title_with_target(
                &st.config.menu_bar_title,
                st.vm.working,
                st.vm.unread_notifications,
                st.vm.stt_phase,
                st.vm.stt_target,
            );
            button.setTitle(&NSString::from_str(&bar_title));
        }
    });
}

fn clear_unread_badge_on_main(mtm: MainThreadMarker) {
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if st.vm.unread_notifications == 0 {
            return;
        }
        st.vm.unread_notifications = 0;
        if let Some(button) = st.status_item.button(mtm) {
            let bar_title = format_menu_bar_title_with_target(
                &st.config.menu_bar_title,
                st.vm.working,
                st.vm.unread_notifications,
                st.vm.stt_phase,
                st.vm.stt_target,
            );
            button.setTitle(&NSString::from_str(&bar_title));
        }
    });
}

fn normalize_hud_dictation_history_items(
    items: Vec<HudDictationHistoryItem>,
) -> Vec<HudDictationHistoryItem> {
    items
        .into_iter()
        .filter(|item| !item.text.trim().is_empty())
        .take(MAX_HUD_DICTATION_HISTORY_MENU_ITEMS)
        .collect()
}

fn format_dictation_toast_preview(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if max_chars == 0 {
        return String::new();
    }
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = collapsed.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn clear_menu_item_targets(menu: &NSMenu) {
    for item in menu.itemArray() {
        // SAFETY: Clearing unretained menu item target and action before removing or tearing down.
        unsafe {
            item.setTarget(None);
            item.setAction(None);
        }
    }
}

fn populate_dictation_history_submenu(
    mtm: MainThreadMarker,
    submenu: &NSMenu,
    items: &[HudDictationHistoryItem],
    target_obj: &AnyObject,
) {
    clear_menu_item_targets(submenu);
    submenu.removeAllItems();

    if items.is_empty() {
        let empty = make_menu_item(mtm, "No recent dictations", None, None);
        empty.setEnabled(false);
        submenu.addItem(&empty);
        return;
    }

    let copy_last = make_menu_item(
        mtm,
        "Copy Last Dictation",
        Some(sel!(onCopyDictationItem:)),
        Some(target_obj),
    );
    copy_last.setTag(0);
    submenu.addItem(&copy_last);
    submenu.addItem(&NSMenuItem::separatorItem(mtm));

    for (idx, entry) in items.iter().enumerate() {
        let label = if entry.label.trim().is_empty() {
            format_dictation_toast_preview(&entry.text, 56)
        } else {
            entry.label.clone()
        };
        let menu_item = make_menu_item(
            mtm,
            &label,
            Some(sel!(onCopyDictationItem:)),
            Some(target_obj),
        );
        menu_item.setTag(idx as isize);
        let tip = format_dictation_toast_preview(&entry.text, 240);
        menu_item.setToolTip(Some(&NSString::from_str(&tip)));
        submenu.addItem(&menu_item);
    }

    submenu.addItem(&NSMenuItem::separatorItem(mtm));
    let clear_item = make_menu_item(
        mtm,
        "Clear History",
        Some(sel!(onClearDictationHistory:)),
        Some(target_obj),
    );
    submenu.addItem(&clear_item);
}

fn set_dictation_history_on_main(mtm: MainThreadMarker, items: Vec<HudDictationHistoryItem>) {
    let normalized = normalize_hud_dictation_history_items(items);
    HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return;
        };
        st.dictation_history_items = normalized;
        let target_obj: &AnyObject = &st._target;
        populate_dictation_history_submenu(
            mtm,
            &st.menu_dictation_history_submenu,
            &st.dictation_history_items,
            target_obj,
        );
    });
}

fn copy_dictation_history_item_on_main(mtm: MainThreadMarker, idx: usize) {
    let text = HUD_STATE.with(|slot| {
        let guard = slot.borrow();
        let st = guard.as_ref()?;
        st.dictation_history_items
            .get(idx)
            .map(|item| item.text.clone())
    });
    let Some(text) = text else {
        return;
    };
    let pasteboard = NSPasteboard::generalPasteboard();
    pasteboard.clearContents();
    let ns_str = NSString::from_str(&text);
    // SAFETY: `NSPasteboardTypeString` is a valid constant AppKit pasteboard type.
    let ok = pasteboard.setString_forType(&ns_str, unsafe { NSPasteboardTypeString });
    if ok {
        let preview = format_dictation_toast_preview(&text, 90);
        show_toast_on_main(mtm, "Copied dictation", &preview);
    }
}

fn show_toast_on_main(mtm: MainThreadMarker, title: &str, body: &str) {
    let next_gen = TOAST_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    let panel_to_order_front = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let st = guard.as_mut()?;
        if !st.vm.apply_toast(title, body) {
            return None;
        }
        let was_interactive = st.visible && !st.toast_only_visible;
        if !was_interactive {
            let target_w = st
                .config
                .panel_width
                .clamp(MIN_PANEL_WIDTH, MAX_PANEL_WIDTH);
            let target_h = effective_panel_height_on_main(st, target_w);
            let frame = current_hud_frame_on_main(mtm, st.saved_top_left, target_w, target_h);
            set_panel_frame_programmatic(&st.panel, frame, false);
            st.visible = true;
            st.toast_only_visible = true;
            st.active_toast_gen = next_gen;
            refresh_hud_visuals_on_main(mtm, st, true);
            Some(st.panel.clone())
        } else {
            refresh_hud_visuals_on_main(mtm, st, true);
            None
        }
    });
    if let Some(panel) = panel_to_order_front {
        // Non-activating order-front outside `HUD_STATE` borrow so async T3 completion toasts
        // never steal keyboard focus or risk re-entrant `RefCell` borrows.
        let _guard = ProgrammaticMoveGuard::enter();
        panel.orderFrontRegardless();
        panel.invalidateShadow();
        publish_hud_panel_window_id(&panel);
        schedule_toast_auto_hide(next_gen, TOAST_AUTO_HIDE_DURATION);
    }
    sync_voice_pill_visibility_on_main(mtm);
}

fn auto_hide_toast_if_matching_on_main(mtm: MainThreadMarker, generation: u64) {
    let should_hide = HUD_STATE.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return false;
        };
        if st.visible && st.toast_only_visible && st.active_toast_gen == generation {
            st.vm.notice_banner = None;
            st.last_body_signature = None;
            true
        } else {
            false
        }
    });
    if should_hide {
        hide_hud_on_main(mtm, false);
    }
}

fn teardown_hud_on_main(_mtm: MainThreadMarker) {
    cancel_all_hud_timers();
    EXIT_COMMAND_DELIVERED.store(false, Ordering::Release);
    set_last_previous_app(None);
    // Take `HudState` out of the `RefCell` before calling AppKit teardown methods so any
    // synchronous delegate notification (`windowDidResignKey:` / `windowDidMove:`) sees `None`.
    let taken = HUD_STATE.with(|slot| slot.borrow_mut().take());
    let mut pending_permission_cb = None;
    if let Some(mut st) = taken {
        pending_permission_cb = st.permission_slot.clear();
        // SAFETY: `st._target` was registered on `NSWorkspace::notificationCenter()` in
        // `install_hud_on_main`; removing it before dropping guarantees no dangling observer.
        unsafe {
            let target_obj: &AnyObject = &st._target;
            NSWorkspace::sharedWorkspace()
                .notificationCenter()
                .removeObserver(target_obj);
        }
        // SAFETY: Stopping animation with `None` sender is valid per AppKit documentation.
        unsafe { st.spinner.stopAnimation(None) };
        drop(st.hotkey_swallow.take());
        if let Some(ref mon) = st.global_monitor {
            // SAFETY: `mon` was returned by `addGlobalMonitorForEventsMatchingMask_handler`.
            unsafe { NSEvent::removeMonitor(mon) };
        }
        if let Some(ref mon) = st.local_monitor {
            // SAFETY: `mon` was returned by `addLocalMonitorForEventsMatchingMask_handler`.
            unsafe { NSEvent::removeMonitor(mon) };
        }
        st.panel.setDelegate(None);
        st.input_view.setDelegate(None);
        st.body_view.setDelegate(None);
        // SAFETY: Clearing weak/unretained control targets before dropping `_target`.
        unsafe {
            st.bar_model_button.setTarget(None);
            st.bar_tts_button.setTarget(None);
            st.bar_mic_button.setTarget(None);
            st.voice_pill_hit_button.setTarget(None);
            st.stop_button.setTarget(None);
            st.permission_allow_button.setTarget(None);
            st.permission_deny_button.setTarget(None);
            st.footer_model_button.setTarget(None);
            st.pin_button.setTarget(None);
            st.copy_button.setTarget(None);
            st.reset_button.setTarget(None);
            for btn in &st.code_copy_buttons {
                btn.setTarget(None);
            }
        }
        st._menu.cancelTracking();
        clear_menu_item_targets(&st.menu_dictation_history_submenu);
        st.menu_dictation_history_submenu.removeAllItems();
        st.menu_dictation_history_item.setSubmenu(None);
        clear_menu_item_targets(&st._menu);
        st.status_item.setMenu(None);
        st.voice_pill_panel.orderOut(None);
        st.panel.orderOut(None);
        NSStatusBar::systemStatusBar().removeStatusItem(&st.status_item);
    }
    clear_voice_pill_window_id();
    clear_hud_panel_window_id();
    if let Some(cb) = pending_permission_cb {
        cb(false);
    }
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
            60.0,
        );
        assert!((primary_rect.width - 640.0).abs() < 1e-6);
        assert!((primary_rect.height - 60.0).abs() < 1e-6);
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
            240.0,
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
            60.0,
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
            compute_hud_frame_appkit(&[tiny], Point { x: 100.0, y: 100.0 }, None, 640.0, 460.0);
        assert!(clamped.width <= 500.0 - SCREEN_MARGIN * 2.0 + 1e-6);
        assert!(clamped.x >= SCREEN_MARGIN - 1e-6);
        assert!(clamped.y >= SCREEN_MARGIN - 1e-6);
        assert!(clamped.y + clamped.height <= 280.0 - SCREEN_MARGIN + 1e-6);
    }

    #[test]
    fn dragged_position_persists_clamps_across_monitor_changes_and_resets_when_centered() {
        let primary = ScreenRectPair {
            frame: Rect {
                x: 0.0,
                y: 0.0,
                width: 1512.0,
                height: 982.0,
            },
            visible_frame: Rect {
                x: 0.0,
                y: 70.0,
                width: 1512.0,
                height: 874.0,
            },
        };
        let external = ScreenRectPair {
            frame: Rect {
                x: 1512.0,
                y: 0.0,
                width: 2560.0,
                height: 1440.0,
            },
            visible_frame: Rect {
                x: 1512.0,
                y: 0.0,
                width: 2560.0,
                height: 1415.0,
            },
        };

        // User dragged panel to top-left (1900, 1100) on the external monitor.
        let saved = Point {
            x: 1900.0,
            y: 1100.0,
        };
        let on_external = compute_hud_frame_with_saved_origin(
            &[primary, external],
            Point { x: 200.0, y: 500.0 }, // mouse is on primary, saved origin wins
            Some(primary.visible_frame),
            Some(saved),
            640.0,
            60.0,
        );
        assert!((on_external.x - 1900.0).abs() < 1e-6);
        assert!((on_external.y + on_external.height - 1100.0).abs() < 1e-6);

        // External monitor is unplugged: saved origin clamps cleanly inside primary visible_frame.
        let clamped_after_unplug = compute_hud_frame_with_saved_origin(
            &[primary],
            Point { x: 200.0, y: 500.0 },
            Some(primary.visible_frame),
            Some(saved),
            640.0,
            260.0,
        );
        assert!(clamped_after_unplug.x >= primary.visible_frame.x + SCREEN_MARGIN - 1e-6);
        assert!(
            clamped_after_unplug.x + clamped_after_unplug.width
                <= primary.visible_frame.x + primary.visible_frame.width - SCREEN_MARGIN + 1e-6
        );
        assert!(clamped_after_unplug.y >= primary.visible_frame.y + SCREEN_MARGIN - 1e-6);
        assert!(
            clamped_after_unplug.y + clamped_after_unplug.height
                <= primary.visible_frame.y + primary.visible_frame.height - SCREEN_MARGIN + 1e-6
        );

        // "Center Window" clears `saved_top_left` back to `None`, centering in upper third.
        let recentered = compute_hud_frame_with_saved_origin(
            &[primary],
            Point { x: 200.0, y: 500.0 },
            Some(primary.visible_frame),
            None,
            640.0,
            60.0,
        );
        assert!((recentered.x - (1512.0 - 640.0) * 0.5).abs() < 1e-6);
    }

    #[test]
    fn collapsed_60pt_idle_bar_and_expanded_adaptive_height_bounds() {
        // Idle & empty collapses cleanly to the 60pt single-row command bar.
        assert!((hud_panel_height_for_state(false, &[], "", 640.0) - 60.0).abs() < 1e-6);
        assert!((hud_panel_height_for_text("   \n ", 640.0) - 60.0).abs() < 1e-6);

        // Working with no text yet expands to at least MIN_EXPANDED_HEIGHT (176pt).
        let working_h = hud_panel_height_for_state(true, &[], "", 640.0);
        assert!((working_h - MIN_EXPANDED_HEIGHT).abs() < 1e-6);

        // Activity lines alone expand cleanly.
        let trace = vec![
            "✓ run_command: git status -sb (0.3s)".to_string(),
            "⠋ desktop_snapshot: Frontmost window…".to_string(),
        ];
        let trace_h = hud_panel_height_for_state(true, &trace, "", 640.0);
        assert!((MIN_EXPANDED_HEIGHT..=MAX_EXPANDED_HEIGHT).contains(&trace_h));

        // Adding a multi-line reply grows height monotonically up to MAX_EXPANDED_HEIGHT (560pt).
        let short_reply_h = hud_panel_height_for_state(false, &[], "All checks passed.", 640.0);
        let long_reply = (1..=30)
            .map(|i| format!("Line {i}: Detailed status summary for build and checks."))
            .collect::<Vec<_>>()
            .join("\n");
        let long_reply_h = hud_panel_height_for_state(false, &trace, &long_reply, 640.0);
        assert!(short_reply_h >= MIN_EXPANDED_HEIGHT);
        assert!(long_reply_h > short_reply_h);
        assert!((long_reply_h - MAX_EXPANDED_HEIGHT).abs() < 1e-6);
    }

    #[test]
    fn footer_status_menu_bar_glyph_model_cycle_and_pin_semantics() {
        // Menu bar title shows busy indicator only while working.
        assert_eq!(format_menu_bar_title("◈", false), "◈");
        assert_eq!(format_menu_bar_title("◈", true), "◈·");
        assert_eq!(format_menu_bar_title("  ", true), "◈·");

        // Model cycle switches cleanly through Hydrogen -> Helium -> Neon -> Hydrogen.
        assert_eq!(
            next_model_in_cycle(MODEL_HYDROGEN_SLUG),
            (MODEL_HELIUM_SLUG, "Helium")
        );
        assert_eq!(
            next_model_in_cycle("gemini-4-hydrogen-low"),
            (MODEL_HELIUM_SLUG, "Helium")
        );
        assert_eq!(
            next_model_in_cycle(MODEL_HELIUM_SLUG),
            (MODEL_NEON_SLUG, "Neon")
        );
        assert_eq!(
            next_model_in_cycle("gemini-helium-low"),
            (MODEL_NEON_SLUG, "Neon")
        );
        assert_eq!(
            next_model_in_cycle(MODEL_NEON_SLUG),
            (MODEL_HYDROGEN_SLUG, "Hydrogen")
        );
        assert_eq!(short_model_label(MODEL_HYDROGEN_SLUG, None), "Hydrogen");
        assert_eq!(short_model_label(MODEL_HELIUM_SLUG, None), "Helium");
        assert_eq!(short_model_label(MODEL_NEON_SLUG, None), "Neon");
        assert_eq!(short_model_label("gemini-4-custom", None), "Custom");
        assert_eq!(short_model_label("GEMINI-4-CARBON", None), "Carbon");
        assert_eq!(short_model_label("Gemini-Custom", None), "Custom");

        // Footer formatting while working (no `0 tok/s` suffix).
        let mut vm = HudViewModel {
            working: true,
            phase_label: Some("Thinking · Step 2".to_string()),
            context_tokens: 17_700,
            cached_tokens: 0,
            tracked_threads: 0,
            ..HudViewModel::default()
        };
        assert_eq!(format_footer_status(&vm), "Thinking · Step 2 · 17.7k ctx");

        // Footer formatting while idle with cached tokens and tracked threads.
        vm.working = false;
        vm.phase_label = None;
        vm.context_tokens = 19_900;
        vm.cached_tokens = 15_600;
        vm.tracked_threads = 2;
        assert_eq!(
            format_footer_status(&vm),
            "Idle · 19.9k ctx (15.6k cached) · 0 tok/s · 2 threads"
        );
        assert_eq!(
            format_menu_status_from_model(&vm),
            "Idle · 19.9k ctx · Hydrogen · 2 threads"
        );

        // Pinning prevents auto-hide on resign-key while unpinned auto-hides.
        assert!(should_auto_hide_on_resign_key(true, false, false));
        assert!(!should_auto_hide_on_resign_key(true, false, true));
        assert!(!should_auto_hide_on_resign_key(true, true, false));
        assert!(!should_auto_hide_on_resign_key(false, false, false));
    }

    #[test]
    fn live_updates_stream_deltas_preserve_whitespace_and_bound_activity_trace() {
        let mut vm = HudViewModel::default();
        assert!(!vm.is_expanded());

        // Start turn with activity lines and real context count.
        vm.apply_live_update(HudLiveUpdate {
            working: true,
            phase_label: Some("Thinking · Step 1".to_string()),
            model_slug: Some(MODEL_NEON_SLUG.to_string()),
            context_tokens: Some(14_200),
            cached_tokens: Some(11_000),
            tracked_threads: Some(1),
            activity_lines: Some(vec![
                "✓ run_command: git status\u{202E} (0.2s)".to_string(),
                "   ".to_string(),
                "⠋ desktop_snapshot: Frontmost window…".to_string(),
            ]),
            ..HudLiveUpdate::default()
        });
        assert!(vm.is_expanded());
        assert_eq!(vm.model_label, "Neon");
        assert_eq!(vm.activity_lines.len(), 2);
        assert!(!vm.activity_lines[0].contains('\u{202E}'));

        // Streaming token deltas preserve leading spaces & newlines without clobbering phase/trace.
        vm.apply_live_update(HudLiveUpdate {
            working: true,
            append_reply_delta: Some("Hello".to_string()),
            ..HudLiveUpdate::default()
        });
        vm.apply_live_update(HudLiveUpdate {
            working: true,
            append_reply_delta: Some(" world!\nSecond line".to_string()),
            ..HudLiveUpdate::default()
        });
        assert_eq!(vm.response_text, "Hello world!\nSecond line");
        assert_eq!(vm.phase_label.as_deref(), Some("Thinking · Step 1"));
        assert_eq!(vm.activity_lines.len(), 2);
        assert_eq!(
            vm.copyable_text().as_deref(),
            Some("Hello world!\nSecond line")
        );

        // Activity list truncates cleanly to the latest MAX_ACTIVITY_LINES entries.
        let many_lines: Vec<String> = (1..=20).map(|i| format!("✓ step {i}")).collect();
        vm.apply_live_update(HudLiveUpdate {
            working: true,
            activity_lines: Some(many_lines),
            ..HudLiveUpdate::default()
        });
        assert_eq!(vm.activity_lines.len(), MAX_ACTIVITY_LINES);
        assert_eq!(
            vm.activity_lines.first().map(String::as_str),
            Some("✓ step 9")
        );
        assert_eq!(
            vm.activity_lines.last().map(String::as_str),
            Some("✓ step 20")
        );

        // Local reset clears working/trace/reply and collapses back to the 60pt bar.
        vm.apply_local_reset();
        assert!(!vm.is_expanded());
        assert_eq!(vm.context_tokens, 0);
        assert_eq!(vm.cached_tokens, 0);
        assert!(vm.activity_lines.is_empty());
        assert!(vm.response_text.is_empty());
        assert_eq!(vm.copyable_text(), None);
    }

    #[test]
    fn hotkey_matching_enforces_modifiers_and_ignores_repeats_and_synthetic() {
        let default_key = HudHotkey::default();
        assert_eq!(default_key.display_shortcut(), "⌥Space");
        assert_eq!(
            default_key.carbon_modifiers(),
            crate::ffi::K_CARBON_OPTION_KEY
        );

        let opt = HudModifiers {
            option: true,
            ..Default::default()
        };
        assert!(default_key.matches_event(KEY_CODE_SPACE, opt, false, false));

        // Synthetic agent key events stamped with SYNTHETIC_MARK must never toggle the HUD.
        assert!(!default_key.matches_event(KEY_CODE_SPACE, opt, false, true));
        // Key repeats must not flicker-toggle the HUD.
        assert!(!default_key.matches_event(KEY_CODE_SPACE, opt, true, false));
        // Missing or extra modifiers must not match (including Ctrl+Option+Space).
        assert!(!default_key.matches_event(KEY_CODE_SPACE, HudModifiers::default(), false, false));
        assert!(!default_key.matches_event(
            KEY_CODE_SPACE,
            HudModifiers {
                control: true,
                option: true,
                ..Default::default()
            },
            false,
            false
        ));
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
        assert!(!default_key.matches_event(36, opt, false, false));

        // Configurable multi-modifier shortcut works identically and maps to Carbon bitmasks.
        let custom = HudHotkey {
            key_code: KEY_CODE_SPACE,
            command: true,
            option: false,
            control: true,
            shift: true,
        };
        assert_eq!(custom.display_shortcut(), "⌃⇧⌘Space");
        assert_eq!(
            custom.carbon_modifiers(),
            crate::ffi::K_CARBON_CONTROL_KEY
                | crate::ffi::K_CARBON_SHIFT_KEY
                | crate::ffi::K_CARBON_CMD_KEY
        );
        assert!(custom.matches_event(
            KEY_CODE_SPACE,
            HudModifiers {
                command: true,
                control: true,
                shift: true,
                ..Default::default()
            },
            false,
            false
        ));
        assert!(!custom.matches_event(KEY_CODE_SPACE, opt, false, false));

        // Bare Esc helper ignores modified, repeated, and synthetic Esc.
        assert!(is_bare_escape_key(
            KEY_CODE_ESCAPE,
            HudModifiers::default(),
            false,
            false
        ));
        assert!(!is_bare_escape_key(KEY_CODE_ESCAPE, opt, false, false));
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

        // Active CGEventTap decision logic preserves SYNTHETIC_MARK pass-through, swallows
        // physical hotkey repeats without re-toggling, and swallows+toggles physical presses.
        assert_eq!(
            decide_hotkey_tap_action(
                default_key,
                KEY_CODE_SPACE,
                crate::ffi::K_CG_EVENT_FLAG_MASK_ALTERNATE,
                false,
                0,
            ),
            HotkeyTapAction::SwallowAndToggle
        );
        assert_eq!(
            decide_hotkey_tap_action(
                default_key,
                KEY_CODE_SPACE,
                crate::ffi::K_CG_EVENT_FLAG_MASK_ALTERNATE,
                true,
                0,
            ),
            HotkeyTapAction::SwallowOnly
        );
        assert_eq!(
            decide_hotkey_tap_action(
                default_key,
                KEY_CODE_SPACE,
                crate::ffi::K_CG_EVENT_FLAG_MASK_ALTERNATE,
                false,
                crate::ffi::SYNTHETIC_MARK,
            ),
            HotkeyTapAction::PassThrough
        );
        assert_eq!(
            decide_hotkey_tap_action(
                default_key,
                KEY_CODE_SPACE,
                crate::ffi::K_CG_EVENT_FLAG_MASK_CONTROL
                    | crate::ffi::K_CG_EVENT_FLAG_MASK_ALTERNATE,
                false,
                0,
            ),
            HotkeyTapAction::PassThrough
        );
    }

    #[test]
    fn carbon_hotkey_guard_registers_and_unregisters_cleanly() {
        // Use a benign unused chord (Cmd+Ctrl+Opt+Shift+F19, keycode 80) so this test verifies
        // the live macOS Carbon RegisterEventHotKey / RemoveEventHandler FFI boundary without
        // colliding with any active user shortcut.
        let test_hotkey = HudHotkey {
            key_code: 80,
            command: true,
            option: true,
            control: true,
            shift: true,
        };
        let guard = CarbonHotKeyGuard::register(test_hotkey)
            .expect("CarbonHotKeyGuard::register should succeed on macOS");
        drop(guard);
    }

    #[test]
    fn legacy_status_header_menu_line_and_toast_format_cleanly() {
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

        // Floating voice pill window ID also registers into daemon_owned_window_ids and notifies
        // the external exclusion hook cleanly when shown/hidden.
        assert_eq!(hud_voice_pill_window_id(), None);
        publish_voice_pill_window_id_raw(54_321);
        assert_eq!(hud_voice_pill_window_id(), Some(54_321));
        assert!(crate::overlay::daemon_owned_window_ids().contains(&54_321));
        assert_eq!(
            *wid_events.lock().unwrap(),
            vec![Some(98_765), None, Some(54_321)]
        );

        clear_voice_pill_window_id();
        assert_eq!(hud_voice_pill_window_id(), None);
        assert!(!crate::overlay::daemon_owned_window_ids().contains(&54_321));
        assert_eq!(
            *wid_events.lock().unwrap(),
            vec![Some(98_765), None, Some(54_321), None]
        );

        clear_hud_window_id_hook();

        // Multi-window exclusion hook publishes BOTH the Copilot HUD panel and the floating
        // dictation pill simultaneously when both are visible at the same time.
        let multi_events = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
        let multi_clone = Arc::clone(&multi_events);
        set_hud_window_ids_hook(move |wids| {
            multi_clone.lock().unwrap().push(wids);
        });
        publish_hud_window_id_raw(11_111);
        publish_voice_pill_window_id_raw(22_222);
        assert_eq!(active_excluded_hud_window_ids(), vec![11_111, 22_222]);
        clear_voice_pill_window_id();
        assert_eq!(active_excluded_hud_window_ids(), vec![11_111]);
        clear_hud_panel_window_id();
        assert!(active_excluded_hud_window_ids().is_empty());
        assert_eq!(
            *multi_events.lock().unwrap(),
            vec![vec![11_111], vec![11_111, 22_222], vec![11_111], vec![]]
        );
        clear_hud_window_ids_hook();
    }

    #[test]
    fn visible_resize_clamps_to_short_display_and_preserves_multiline_formatting_and_toasts() {
        // Short display (height 320pt, visible height 300pt) clamps expanded height & top edge.
        let short_display = ScreenRectPair {
            frame: Rect {
                x: 0.0,
                y: 0.0,
                width: 1280.0,
                height: 320.0,
            },
            visible_frame: Rect {
                x: 0.0,
                y: 0.0,
                width: 1280.0,
                height: 300.0,
            },
        };
        let current = Rect {
            x: 320.0,
            y: 224.0,
            width: 640.0,
            height: 60.0,
        };
        let resized = compute_visible_resize_frame(
            &[short_display],
            Some(short_display.visible_frame),
            current,
            MAX_EXPANDED_HEIGHT,
        );
        assert!(resized.height <= 300.0 - SCREEN_MARGIN * 2.0 + 1e-6);
        assert!(resized.y >= SCREEN_MARGIN - 1e-6);
        assert!(resized.y + resized.height <= 300.0 - SCREEN_MARGIN + 1e-6);

        // Shortcut hint width expands cleanly for multi-modifier hotkeys.
        let default_w = shortcut_hint_width_for_label("⌥Space");
        let multi_w = shortcut_hint_width_for_label("⌃⌥⇧⌘Space");
        assert!(multi_w > default_w);
        assert!(multi_w <= MAX_SHORTCUT_HINT_WIDTH);

        // Final reply sanitization preserves code indentation and internal spacing consistently
        // with streaming deltas while stripping bidi/control characters.
        let code_reply = "Here is the diff:\n    let x  =  1;\n\tprintln!(\"ok\");\u{202E}";
        let sanitized = sanitize_multiline_reply(code_reply);
        assert_eq!(
            sanitized,
            "Here is the diff:\n    let x  =  1;\n\tprintln!(\"ok\");"
        );

        // Toast during active streaming or idle never overwrites `response_text` or injects
        // into `activity_lines`; it stays isolated in `notice_banner`.
        let mut vm = HudViewModel {
            working: true,
            response_text: "Streaming answer...".to_string(),
            activity_lines: vec!["✓ run_command: cargo test".to_string()],
            ..HudViewModel::default()
        };
        assert!(vm.apply_toast("T3 Thread Finished", "PR #99 ready."));
        assert_eq!(vm.response_text, "Streaming answer...");
        assert_eq!(vm.activity_lines, vec!["✓ run_command: cargo test"]);
        assert_eq!(
            vm.notice_banner.as_deref(),
            Some("T3 Thread Finished\nPR #99 ready.")
        );

        // Toast while idle also preserves the user's chat reply and activity lines.
        vm.working = false;
        assert!(vm.apply_toast("T3 Thread Finished", "Build green."));
        assert_eq!(vm.response_text, "Streaming answer...");
        assert_eq!(vm.activity_lines, vec!["✓ run_command: cargo test"]);
        assert_eq!(
            vm.notice_banner.as_deref(),
            Some("T3 Thread Finished\nBuild green.")
        );
    }

    #[test]
    fn multiline_composer_auto_grow_transcript_continuity_and_quiet_badge_updates() {
        // Composer height clamps cleanly to MIN_INPUT_HEIGHT..=MAX_INPUT_HEIGHT.
        assert!((compute_input_height(0.0) - MIN_INPUT_HEIGHT).abs() < 1e-6);
        assert!((compute_input_height(f64::NAN) - MIN_INPUT_HEIGHT).abs() < 1e-6);
        assert!((compute_input_height(78.0) - 78.0).abs() < 1e-6);
        assert!((compute_input_height(300.0) - MAX_INPUT_HEIGHT).abs() < 1e-6);

        // Command bar height grows from 60pt (1 line) up to 144pt (5 lines).
        assert!((compute_command_bar_height(MIN_INPUT_HEIGHT) - 60.0).abs() < 1e-6);
        assert!((compute_command_bar_height(96.0) - 120.0).abs() < 1e-6);
        assert!(
            (compute_command_bar_height(MAX_INPUT_HEIGHT) - (MAX_INPUT_HEIGHT + 24.0)).abs() < 1e-6
        );

        // Idle HUD grows vertically when typing multi-line input so every line stays visible.
        let idle_vm = HudViewModel::default();
        assert!(!idle_vm.is_expanded());
        assert!((idle_vm.target_panel_height(680.0, MIN_INPUT_HEIGHT) - 60.0).abs() < 1e-6);
        assert!((idle_vm.target_panel_height(680.0, 96.0) - 120.0).abs() < 1e-6);

        // Multi-turn transcript archives previous exchanges cleanly and caps to MAX_TRANSCRIPT_TURNS.
        let mut vm = HudViewModel::default();
        vm.begin_user_turn("First question".to_string());
        assert_eq!(vm.current_prompt.as_deref(), Some("First question"));
        assert!(vm.is_expanded());
        vm.apply_live_update(HudLiveUpdate {
            working: false,
            reply_text: Some("First answer".to_string()),
            ..HudLiveUpdate::default()
        });

        // Quiet metadata-only update (e.g. background ThreadWatcher tracked_threads refresh)
        // must NOT change `body_content_signature` or disturb chat content.
        let sig_before = vm.body_content_signature();
        vm.apply_live_update(HudLiveUpdate {
            working: false,
            context_tokens: Some(4_200),
            cached_tokens: Some(1_100),
            tracked_threads: Some(3),
            ..HudLiveUpdate::default()
        });
        assert_eq!(vm.body_content_signature(), sig_before);
        assert_eq!(vm.response_text, "First answer");
        assert_eq!(vm.tracked_threads, 3);
        assert!(vm.notice_banner.is_none());

        // Starting turn 2 archives turn 1 into transcript.
        vm.begin_user_turn("Second question".to_string());
        assert_eq!(vm.transcript.len(), 1);
        assert_eq!(vm.transcript[0].prompt.as_deref(), Some("First question"));
        assert_eq!(vm.transcript[0].reply, "First answer");
        assert_eq!(vm.current_prompt.as_deref(), Some("Second question"));
        assert!(vm.response_text.is_empty());

        // Reset clears transcript, current prompt, notice banner, and collapses back to 60pt.
        vm.apply_local_reset();
        assert!(vm.transcript.is_empty());
        assert!(vm.current_prompt.is_none());
        assert!(vm.notice_banner.is_none());
        assert!(!vm.is_expanded());

        // `apply_status_update` with `working: false` and empty `reply_text` also clears
        // transcript, current_prompt, and notice_banner so the HUD collapses cleanly.
        vm.begin_user_turn("Prompt".to_string());
        vm.apply_toast("Notice", "Temp toast");
        assert!(vm.is_expanded());
        vm.apply_status_update(HudStatusUpdate {
            working: false,
            reply_text: Some(String::new()),
            ..HudStatusUpdate::default()
        });
        assert!(!vm.is_expanded());
        assert!(vm.notice_banner.is_none());
        assert!(vm.current_prompt.is_none());
        assert!(vm.transcript.is_empty());

        // Composer width responds to `working` and `model_label` length transitions.
        let w_working = compute_composer_width(680.0, true, "Hydrogen", "⌥Space");
        let w_idle_short = compute_composer_width(680.0, false, "Neon", "⌥Space");
        let w_idle_long = compute_composer_width(680.0, false, "Hydrogen", "⌥Space");
        assert!(w_working > w_idle_short);
        assert!(w_idle_short > w_idle_long);
    }

    #[test]
    fn format_working_status_handles_elapsed_steps_phases_and_approval_state() {
        // 0s and multi-second without step count.
        assert_eq!(format_working_status(0, 0, None), "Working · 0s");
        assert_eq!(format_working_status(4, 0, None), "Working · 4s");
        assert_eq!(format_working_status(89, 0, None), "Working · 89s");

        // Multi-second with step count.
        assert_eq!(format_working_status(12, 4, None), "Working · 12s · step 4");
        assert_eq!(
            format_working_status(89, 11, Some("Running desktop_snapshot…")),
            "Running desktop_snapshot… · 89s · step 11"
        );

        // Approval-waiting state & whitespace/control sanitization.
        assert_eq!(
            format_working_status(12, 0, Some("Waiting for approval")),
            "Waiting for approval · 12s"
        );
        assert_eq!(
            format_working_status(5, 2, Some("   ")),
            "Working · 5s · step 2"
        );
        let sanitized = format_working_status(7, 1, Some("Thinking\n\u{202E}hard"));
        assert!(!sanitized.contains('\n'));
        assert!(!sanitized.contains('\u{202E}'));
        assert!(sanitized.ends_with(" · 7s · step 1"));

        // Footer and menu status integrate live elapsed timer, step counter, and approval state.
        let mut vm = HudViewModel {
            working: true,
            phase_label: None,
            turn_elapsed_secs: Some(12),
            turn_step_count: 4,
            context_tokens: 17_700,
            tracked_threads: 1,
            ..HudViewModel::default()
        };
        assert_eq!(
            format_footer_status(&vm),
            "Working · 12s · step 4 · 17.7k ctx · 1 thread"
        );
        assert_eq!(
            format_menu_status_from_model(&vm),
            "Working · 12s · step 4 · 17.7k ctx · Hydrogen · 1 thread"
        );

        // While permission prompt is active during a turn, footer displays Waiting for approval.
        vm.pending_permission = Some(format_permission_prompt_copy(&HudPermissionRequest {
            id: "perm-1".to_string(),
            tool_name: "run_command".to_string(),
            title: "Run git push".to_string(),
            detail: Some("origin feat/demo".to_string()),
        }));
        assert_eq!(
            format_footer_status(&vm),
            "Waiting for approval · 12s · 17.7k ctx · 1 thread"
        );

        // When idle with a permission prompt (no running timer), footer still says Waiting for approval.
        vm.working = false;
        vm.turn_elapsed_secs = None;
        assert_eq!(
            format_footer_status(&vm),
            "Waiting for approval · 17.7k ctx · 1 thread"
        );

        // When sandbox_bypass is enabled, both footer and menu status append a clear warning badge.
        vm.pending_permission = None;
        vm.sandbox_bypass = true;
        assert_eq!(
            format_footer_status(&vm),
            "Idle · 17.7k ctx · 0 tok/s · 1 thread · ⚠ Bypass"
        );
        assert_eq!(
            format_menu_status_from_model(&vm),
            "Idle · 17.7k ctx · Hydrogen · 1 thread · ⚠ Bypass"
        );
    }

    #[test]
    fn permission_prompt_copy_layout_math_and_height_clamping_never_overlap() {
        // Sanitized headline & detail formatting + fallbacks.
        let full = format_permission_prompt_copy(&HudPermissionRequest {
            id: "req-1".to_string(),
            tool_name: "desktop_act".to_string(),
            title: "Click \"Send\"\n\u{202E}button".to_string(),
            detail: Some("Target: Mail compose window\t(PID 42)".to_string()),
        });
        assert!(!full.title_line.contains('\n'));
        assert!(!full.title_line.contains('\u{202E}'));
        assert!(full.title_line.starts_with("Allow \""));
        assert!(full.title_line.ends_with("\"?"));
        assert!(
            full.detail_line
                .as_deref()
                .is_some_and(|d| d.contains("Mail compose window"))
        );

        let fallback_tool = format_permission_prompt_copy(&HudPermissionRequest {
            id: "req-2".to_string(),
            tool_name: "run_command".to_string(),
            title: "   ".to_string(),
            detail: Some("   ".to_string()),
        });
        assert_eq!(fallback_tool.title_line, "Allow \"run_command\"?");
        assert_eq!(fallback_tool.detail_line, None);

        let fallback_empty = format_permission_prompt_copy(&HudPermissionRequest {
            id: "req-3".to_string(),
            tool_name: String::new(),
            title: String::new(),
            detail: None,
        });
        assert_eq!(fallback_empty.title_line, "Allow \"this action\"?");

        // Permission prompt alone forces expansion to the exact non-overlapping minimum height
        // (`bar_h + perm_h + FOOTER_HEIGHT + 72.0`: 212pt single-line, 226pt with detail).
        assert!(should_expand_hud_with_permission(false, &[], "", true));
        let perm_only_single =
            hud_panel_height_for_state_with_permission(false, &[], "", true, false, 640.0);
        let perm_only_detail =
            hud_panel_height_for_state_with_permission(false, &[], "", true, true, 640.0);
        let expected_single =
            COMMAND_BAR_HEIGHT + PERMISSION_BAR_HEIGHT_SINGLE + FOOTER_HEIGHT + 72.0;
        let expected_detail =
            COMMAND_BAR_HEIGHT + PERMISSION_BAR_HEIGHT_WITH_DETAIL + FOOTER_HEIGHT + 72.0;
        assert!((perm_only_single - expected_single).abs() < 1e-6);
        assert!((perm_only_detail - expected_detail).abs() < 1e-6);

        // Permission prompt plus body content grows height and clamps cleanly at MAX_EXPANDED_HEIGHT.
        let trace = vec![
            "✓ desktop_snapshot: Safari".to_string(),
            "⠋ desktop_act: Click Submit".to_string(),
        ];
        let body_without_perm = hud_panel_height_for_state_with_permission(
            true,
            &trace,
            "Short reply.",
            false,
            false,
            640.0,
        );
        let body_with_perm_single = hud_panel_height_for_state_with_permission(
            true,
            &trace,
            "Short reply.",
            true,
            false,
            640.0,
        );
        let body_with_perm_detail = hud_panel_height_for_state_with_permission(
            true,
            &trace,
            "Short reply.",
            true,
            true,
            640.0,
        );
        assert!(body_with_perm_single > body_without_perm);
        assert!(body_with_perm_detail > body_with_perm_single);
        assert!(body_with_perm_detail <= MAX_EXPANDED_HEIGHT);

        let huge_reply = (1..=40)
            .map(|i| format!("Line {i}: Detailed output from step execution."))
            .collect::<Vec<_>>()
            .join("\n");
        let clamped_huge = hud_panel_height_for_state_with_permission(
            true,
            &trace,
            &huge_reply,
            true,
            true,
            640.0,
        );
        assert!((clamped_huge - MAX_EXPANDED_HEIGHT).abs() < 1e-6);

        // Verify non-overlapping vertical layout regions across single-line and tall multi-line
        // composers at both min and max expanded heights.
        for &(h, bar_h, has_perm, has_detail) in &[
            (MIN_EXPANDED_HEIGHT, COMMAND_BAR_HEIGHT, false, false),
            (MIN_EXPANDED_HEIGHT, COMMAND_BAR_HEIGHT, true, false),
            (MIN_EXPANDED_HEIGHT, COMMAND_BAR_HEIGHT, true, true),
            (body_with_perm_detail, COMMAND_BAR_HEIGHT, true, true),
            (MAX_EXPANDED_HEIGHT, COMMAND_BAR_HEIGHT, true, true),
            (
                MAX_EXPANDED_HEIGHT,
                compute_command_bar_height(MAX_INPUT_HEIGHT),
                true,
                true,
            ),
        ] {
            let layout = compute_expanded_layout(h, bar_h, has_perm, has_detail);
            assert!(layout.permission_bar_top > bar_h);
            if has_perm {
                assert!(layout.permission_bar_height > 0.0);
                assert!(
                    layout.body_top
                        >= layout.permission_bar_top + layout.permission_bar_height - 1e-6
                );
            } else {
                assert!((layout.permission_bar_height - 0.0).abs() < 1e-6);
            }
            assert!(layout.body_height >= 0.0);
            assert!(layout.footer_top >= layout.body_top + layout.body_height);
            assert!((layout.footer_top + FOOTER_HEIGHT - h).abs() < 1e-6);
        }

        // Active permission prompt blocks auto-hide on resign-key and keeps hotkey toggle
        // focusing the HUD rather than hiding it off-screen; bare Return matches cleanly.
        assert!(!should_auto_hide_on_resign_key_with_permission(
            true, false, false, true
        ));
        assert!(should_auto_hide_on_resign_key_with_permission(
            true, false, false, false
        ));
        assert!(should_toggle_hide_hud(true, false, false));
        assert!(!should_toggle_hide_hud(true, false, true));
        assert!(!should_toggle_hide_hud(true, true, false));
        assert!(!should_toggle_hide_hud(false, false, false));
        assert!(is_bare_return_key(
            KEY_CODE_RETURN,
            HudModifiers::default(),
            false,
            false
        ));
        assert!(is_bare_return_key(
            KEY_CODE_KP_ENTER,
            HudModifiers::default(),
            false,
            false
        ));
        assert!(!is_bare_return_key(
            KEY_CODE_RETURN,
            HudModifiers {
                shift: true,
                ..Default::default()
            },
            false,
            false
        ));
        assert!(!is_bare_return_key(
            KEY_CODE_RETURN,
            HudModifiers::default(),
            true,
            false
        ));
        assert!(!is_bare_return_key(
            KEY_CODE_RETURN,
            HudModifiers::default(),
            false,
            true
        ));
    }

    #[test]
    fn pending_permission_slot_guarantees_at_most_once_resolution_across_replace_clear_and_drop() {
        let make_req = |id: &str| HudPermissionRequest {
            id: id.to_string(),
            tool_name: "run_command".to_string(),
            title: format!("Run {id}"),
            detail: None,
        };

        // 1. Resolve Allow invokes callback exactly once; subsequent clear/resolve are no-ops.
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut slot = PendingPermissionSlot::default();
        assert!(!slot.is_active());
        let calls_a = Arc::clone(&calls);
        let prev = slot.replace(
            make_req("a"),
            Box::new(move |allow| calls_a.lock().unwrap().push(("a", allow))),
        );
        assert!(prev.is_none());
        assert!(slot.is_active());

        let resolved = slot.resolve(true);
        assert!(!slot.is_active());
        let (cb, allow) = resolved.expect("active callback must resolve");
        cb(allow);
        assert!(slot.resolve(false).is_none());
        assert!(slot.clear().is_none());
        assert_eq!(*calls.lock().unwrap(), vec![("a", true)]);

        // 2. Replacing an active prompt returns the prior callback so it resolves false once.
        let calls_b = Arc::clone(&calls);
        let calls_c = Arc::clone(&calls);
        assert!(
            slot.replace(
                make_req("b"),
                Box::new(move |allow| calls_b.lock().unwrap().push(("b", allow))),
            )
            .is_none()
        );
        let superseded = slot
            .replace(
                make_req("c"),
                Box::new(move |allow| calls_c.lock().unwrap().push(("c", allow))),
            )
            .expect("replacing active prompt must return prior callback");
        superseded(false);

        // 3. Clearing the remaining prompt returns it once with no double-call on drop.
        let cleared = slot
            .clear()
            .expect("clearing active prompt must return callback");
        cleared(false);
        assert!(!slot.is_active());
        drop(slot);
        assert_eq!(
            *calls.lock().unwrap(),
            vec![("a", true), ("b", false), ("c", false)]
        );

        // 4. Dropping a slot with an unresolved callback safely resolves false once.
        let drop_calls = Arc::new(Mutex::new(Vec::new()));
        {
            let mut dropped_slot = PendingPermissionSlot::default();
            let drop_calls_d = Arc::clone(&drop_calls);
            dropped_slot.replace(
                make_req("d"),
                Box::new(move |allow| drop_calls_d.lock().unwrap().push(allow)),
            );
        }
        assert_eq!(*drop_calls.lock().unwrap(), vec![false]);
    }

    #[test]
    fn menu_labels_restart_command_and_agent_desktop_identity_filter() {
        assert_eq!(
            MENU_RESET_SESSION_LABEL,
            "Reset Session (Reload MCPs & Memory)"
        );
        assert_eq!(MENU_RESTART_HUD_LABEL, "Restart Copilot HUD");
        assert_ne!(HudCommand::RestartHud, HudCommand::Quit);
        assert_ne!(HudCommand::RestartHud, HudCommand::ResetContext);

        // Own PID, daemon bundle ID, and AgentDesktop app name are all excluded from previous_app.
        assert!(is_agent_desktop_app_identity(100, 100, "desktop", None));
        assert!(is_agent_desktop_app_identity(
            200,
            100,
            "AgentDesktop",
            Some("com.syz.agent-desktop")
        ));
        assert!(is_agent_desktop_app_identity(
            200,
            100,
            "desktopd",
            Some("COM.SYZ.AGENT-DESKTOP")
        ));
        assert!(is_agent_desktop_app_identity(
            200,
            100,
            "AgentDesktop",
            None
        ));

        // Normal user apps pass through cleanly.
        assert!(!is_agent_desktop_app_identity(
            502,
            100,
            "T3 Code (Beta)",
            Some("com.t3tools.t3code")
        ));
        assert!(!is_agent_desktop_app_identity(
            603,
            100,
            "Helium",
            Some("net.imput.helium")
        ));

        // Force-terminate only when no exit/restart command was ever delivered to a live coordinator.
        assert!(should_force_terminate_on_undelivered_exit(false, false));
        assert!(!should_force_terminate_on_undelivered_exit(true, false));
        assert!(!should_force_terminate_on_undelivered_exit(false, true));
        assert!(!should_force_terminate_on_undelivered_exit(true, true));
    }

    #[test]
    fn notice_banner_clears_on_live_state_updates_and_composer_width_never_overlaps_right_slot() {
        let mut vm = HudViewModel::default();
        assert!(!vm.is_expanded());

        // Interactive toast expands an otherwise empty HUD with a notice banner.
        assert!(vm.apply_toast("Model switch failed", "backend busy"));
        assert!(vm.is_expanded());
        assert!(vm.notice_banner.is_some());

        // Quiet background badge-only update preserves the banner without rewriting chat.
        vm.apply_live_update(HudLiveUpdate {
            working: false,
            tracked_threads: Some(2),
            context_tokens: Some(1_000),
            ..HudLiveUpdate::default()
        });
        assert!(vm.notice_banner.is_some());

        // Idle phase hint (e.g. ignored STT filler) updates phase_label without wiping active
        // notice_banner, and is ignored while a turn is actively working.
        assert!(vm.apply_idle_phase_hint("Ignored filler"));
        assert_eq!(vm.phase_label.as_deref(), Some("Ignored filler"));
        assert!(vm.notice_banner.is_some());
        vm.working = true;
        assert!(!vm.apply_idle_phase_hint("Should not clobber"));
        assert_eq!(vm.phase_label.as_deref(), Some("Ignored filler"));
        vm.working = false;

        // Subsequent valid model switch clears the stale error banner and collapses empty HUD.
        vm.apply_live_update(HudLiveUpdate {
            working: false,
            phase_label: Some("Switched to Neon".into()),
            model_slug: Some(MODEL_NEON_SLUG.into()),
            model_label: Some("Neon".into()),
            ..HudLiveUpdate::default()
        });
        assert!(vm.notice_banner.is_none());
        assert!(!vm.is_expanded());

        // Even at MIN_PANEL_WIDTH with maximum-width shortcut, model chip, TTS pill, and Mic pill,
        // composer never extends past the placed right-slot controls.
        let shortcut = "⌃⌥⇧⌘Key(123)";
        let model = "VeryLongModelLabel";
        let hint_w = shortcut_hint_width_for_label(shortcut);
        let chip_w = (model.chars().count() as f64 * 7.0 + 20.0).clamp(58.0, 108.0);
        let right_controls_left = MIN_PANEL_WIDTH
            - BAR_RIGHT_INSET
            - hint_w
            - 8.0
            - chip_w
            - 8.0
            - BAR_TTS_BTN_WIDTH
            - 8.0
            - BAR_MIC_BTN_WIDTH
            - 10.0;
        let composer_w = compute_composer_width(MIN_PANEL_WIDTH, false, model, shortcut);
        assert!(
            INPUT_LEFT_X + composer_w <= right_controls_left + 1e-6,
            "composer right edge ({}) overlapped right-slot controls ({right_controls_left})",
            INPUT_LEFT_X + composer_w
        );
    }

    #[test]
    fn light_and_dark_backdrop_contrast_meets_legibility_targets() {
        // Backing scrim must stay translucent (frosted glass) while dark enough to shield text
        // from pure white slides behind NSVisualEffectView.
        assert!(
            (0.60..=0.85).contains(&HUD_SURFACE_SCRIM_RGBA.3),
            "expected translucent smoked-glass scrim alpha in 0.60..=0.85, got {}",
            HUD_SURFACE_SCRIM_RGBA.3
        );

        let backdrops = [
            ("pure white slide", (1.0, 1.0, 1.0)),
            ("pure black desktop", (0.0, 0.0, 0.0)),
        ];
        let checks = [
            ("primary text", HUD_PRIMARY_TEXT_RGBA, 7.0),
            ("control text", HUD_CONTROL_TEXT_RGBA, 6.0),
            ("secondary text", HUD_SECONDARY_TEXT_RGBA, 5.5),
            ("user label", HUD_USER_LABEL_RGBA, 6.0),
            ("muted user label", HUD_USER_LABEL_MUTED_RGBA, 4.5),
            ("archived prompt", HUD_ARCHIVED_PROMPT_RGBA, 5.5),
            ("archived reply", HUD_ARCHIVED_REPLY_RGBA, 5.0),
            ("notice text", HUD_NOTICE_RGBA, 5.5),
            ("placeholder", HUD_PLACEHOLDER_RGBA, 4.5),
            ("voice placeholder", HUD_VOICE_PLACEHOLDER_RGBA, 4.5),
            ("shortcut hint", HUD_SHORTCUT_HINT_RGBA, 4.5),
            ("earlier label", HUD_EARLIER_LABEL_RGBA, 4.5),
            ("activity success", HUD_ACTIVITY_SUCCESS_RGBA, 4.5),
            ("activity error", HUD_ACTIVITY_ERROR_RGBA, 4.5),
            ("activity active", HUD_ACTIVITY_ACTIVE_RGBA, 4.5),
        ];

        for (backdrop_name, backdrop) in backdrops {
            for (token_name, fg, min_ratio) in checks {
                let ratio =
                    composited_contrast_ratio_over_backdrop(fg, HUD_SURFACE_SCRIM_RGBA, backdrop);
                assert!(
                    ratio >= min_ratio,
                    "{token_name} contrast over {backdrop_name} was {ratio:.2}:1 (expected >= {min_ratio:.1}:1)"
                );
            }

            // Also check colored pill labels and permission-strip copy composited over their
            // actual stacked surface fills (scrim + tint/pill fill).
            type Rgba = (f64, f64, f64, f64);
            let layered_checks: &[(&str, Rgba, &[Rgba], f64)] = &[
                (
                    "bar model chip",
                    HUD_CONTROL_TEXT_RGBA,
                    &[HUD_SURFACE_SCRIM_RGBA, PillStyle::subtle_chip().fill],
                    4.5,
                ),
                (
                    "stop button",
                    HUD_STOP_DENY_TEXT_RGBA,
                    &[HUD_SURFACE_SCRIM_RGBA, PillStyle::stop_crimson().fill],
                    4.5,
                ),
                (
                    "listening mic button",
                    HUD_VOICE_LISTENING_TEXT_RGBA,
                    &[HUD_SURFACE_SCRIM_RGBA, PillStyle::listening_crimson().fill],
                    4.5,
                ),
                (
                    "floating voice pill label",
                    HUD_VOICE_LISTENING_TEXT_RGBA,
                    &[HUD_VOICE_PILL_BG_RGBA],
                    7.0,
                ),
                (
                    "deny button (permission strip)",
                    HUD_STOP_DENY_TEXT_RGBA,
                    &[
                        HUD_SURFACE_SCRIM_RGBA,
                        HUD_PERMISSION_STRIP_RGBA,
                        PillStyle::stop_crimson().fill,
                    ],
                    4.5,
                ),
                (
                    "allow button (permission strip)",
                    HUD_ALLOW_TEXT_RGBA,
                    &[
                        HUD_SURFACE_SCRIM_RGBA,
                        HUD_PERMISSION_STRIP_RGBA,
                        PillStyle::allow_emerald().fill,
                    ],
                    4.5,
                ),
                (
                    "pinned button",
                    HUD_PINNED_TEXT_RGBA,
                    &[HUD_SURFACE_SCRIM_RGBA, PillStyle::pinned_blue().fill],
                    4.5,
                ),
                (
                    "copied button",
                    HUD_COPIED_TEXT_RGBA,
                    &[HUD_SURFACE_SCRIM_RGBA, PillStyle::copied_emerald().fill],
                    4.5,
                ),
                (
                    "permission title",
                    HUD_PERMISSION_TITLE_RGBA,
                    &[HUD_SURFACE_SCRIM_RGBA, HUD_PERMISSION_STRIP_RGBA],
                    6.0,
                ),
                (
                    "permission detail",
                    HUD_PERMISSION_DETAIL_RGBA,
                    &[HUD_SURFACE_SCRIM_RGBA, HUD_PERMISSION_STRIP_RGBA],
                    4.5,
                ),
            ];
            for &(token_name, fg, layers, min_ratio) in layered_checks {
                let ratio = composited_contrast_ratio_over_layers(fg, layers, backdrop);
                assert!(
                    ratio >= min_ratio,
                    "{token_name} contrast over {backdrop_name} was {ratio:.2}:1 (expected >= {min_ratio:.1}:1)"
                );
            }
        }
    }

    #[test]
    fn latest_reply_is_pinned_at_top_with_reverse_chronological_history_and_top_scroll_rules() {
        let mut vm = HudViewModel::default();
        vm.begin_user_turn("First question".to_string());
        vm.apply_live_update(HudLiveUpdate {
            working: false,
            reply_text: Some("First answer".to_string()),
            ..HudLiveUpdate::default()
        });
        vm.begin_user_turn("Second question".to_string());
        vm.apply_live_update(HudLiveUpdate {
            working: false,
            reply_text: Some("Second answer".to_string()),
            ..HudLiveUpdate::default()
        });
        vm.begin_user_turn("Third question".to_string());

        // While working before any activity or tokens, show current prompt + Thinking… above history.
        let thinking_sections = plan_body_sections(&vm);
        assert_eq!(
            thinking_sections,
            vec![
                HudBodySection::CurrentPrompt("Third question"),
                HudBodySection::WorkingHint("Thinking…"),
                HudBodySection::EarlierDivider,
                HudBodySection::ArchivedTurn {
                    prompt: Some("Second question"),
                    reply: "Second answer",
                },
                HudBodySection::ArchivedTurn {
                    prompt: Some("First question"),
                    reply: "First answer",
                },
            ]
        );

        // When tool steps arrive before reply text, live activity sits directly under current prompt.
        vm.apply_live_update(HudLiveUpdate {
            working: true,
            activity_lines: Some(vec!["✓ desktop_snapshot: PowerPoint".to_string()]),
            ..HudLiveUpdate::default()
        });
        let trace_only_sections = plan_body_sections(&vm);
        assert_eq!(
            trace_only_sections[0],
            HudBodySection::CurrentPrompt("Third question")
        );
        assert!(matches!(
            trace_only_sections[1],
            HudBodySection::ActivityLines(_)
        ));
        assert_eq!(trace_only_sections[2], HudBodySection::EarlierDivider);

        // Once the latest reply arrives, it is pinned right beneath the active prompt and ABOVE
        // both the completed tool trace and the reverse-chronological prior turns.
        vm.apply_live_update(HudLiveUpdate {
            working: false,
            reply_text: Some("Third answer".to_string()),
            ..HudLiveUpdate::default()
        });
        let completed_sections = plan_body_sections(&vm);
        assert_eq!(
            completed_sections,
            vec![
                HudBodySection::CurrentPrompt("Third question"),
                HudBodySection::CurrentReply("Third answer"),
                HudBodySection::ActivityLines(&vm.activity_lines),
                HudBodySection::EarlierDivider,
                HudBodySection::ArchivedTurn {
                    prompt: Some("Second question"),
                    reply: "Second answer",
                },
                HudBodySection::ArchivedTurn {
                    prompt: Some("First question"),
                    reply: "First answer",
                },
            ]
        );

        // A transient notice banner renders at the very top without altering transcript order.
        assert!(vm.apply_toast("Model busy", "Retrying on Hydrogen."));
        let notice_sections = plan_body_sections(&vm);
        assert_eq!(
            notice_sections[0],
            HudBodySection::Notice("Model busy\nRetrying on Hydrogen.")
        );
        assert_eq!(
            notice_sections[1],
            HudBodySection::CurrentPrompt("Third question")
        );
        assert_eq!(
            notice_sections[2],
            HudBodySection::CurrentReply("Third answer")
        );

        // Top-scroll decision rules: snap to top on turn start, first token, final reply, or
        // pre-reply activity; preserve manual scroll on mid-stream deltas & metadata refreshes.
        assert!(should_scroll_body_to_top_on_live_update(
            false, false, true, false, false, false
        ));
        assert!(should_scroll_body_to_top_on_live_update(
            true, false, true, false, true, false
        ));
        assert!(should_scroll_body_to_top_on_live_update(
            true, true, false, true, true, false
        ));
        assert!(should_scroll_body_to_top_on_live_update(
            true, false, true, false, false, true
        ));
        assert!(!should_scroll_body_to_top_on_live_update(
            true, true, true, false, true, false
        ));
        assert!(!should_scroll_body_to_top_on_live_update(
            false, true, false, false, true, false
        ));
    }

    #[test]
    fn menu_bar_title_with_badge_shows_unread_count_when_idle_and_busy_dot_when_working() {
        assert_eq!(format_menu_bar_title_with_badge("◈", false, 0), "◈");
        assert_eq!(format_menu_bar_title_with_badge("◈", false, 1), "◈•1");
        assert_eq!(format_menu_bar_title_with_badge("◈", false, 9), "◈•9");
        assert_eq!(format_menu_bar_title_with_badge("◈", false, 12), "◈•9+");
        assert_eq!(format_menu_bar_title_with_badge("◈", true, 4), "◈·");
        assert_eq!(format_menu_bar_title_with_badge("  ", false, 2), "◈•2");
    }

    #[test]
    fn hud_config_and_view_model_tts_defaults_and_commands() {
        let cfg = HudConfig::default();
        assert!(!cfg.tts_enabled);

        let vm = HudViewModel::default();
        assert!(!vm.tts_enabled);
        assert!(!vm.tts_loading);
        assert!(!vm.tts_speaking);

        assert_ne!(
            HudCommand::SetTtsEnabled(true),
            HudCommand::SetTtsEnabled(false)
        );
        assert_ne!(HudCommand::BargeInTts, HudCommand::StopActiveTurn);

        // Active TTS bar pill left-click stops speaking without muting; Option-click mutes;
        // idle clicks toggle Speak / Muted.
        assert_eq!(
            resolve_bar_tts_click_action(true, true, false),
            HudCommand::BargeInTts
        );
        assert_eq!(
            resolve_bar_tts_click_action(true, true, true),
            HudCommand::SetTtsEnabled(false)
        );
        assert_eq!(
            resolve_bar_tts_click_action(true, false, false),
            HudCommand::SetTtsEnabled(false)
        );
        assert_eq!(
            resolve_bar_tts_click_action(false, false, false),
            HudCommand::SetTtsEnabled(true)
        );

        // Two-stage local Esc: stop TTS first without hiding HUD, then hide on second Esc.
        assert_eq!(
            resolve_local_escape_action_with_stt(false, false, true),
            LocalEscapeAction::StopTtsOnly
        );
        assert_eq!(
            resolve_local_escape_action_with_stt(false, false, false),
            LocalEscapeAction::HideHud
        );
        assert_eq!(
            resolve_local_escape_action_with_stt(true, false, true),
            LocalEscapeAction::DenyPermission { barge_in_tts: true }
        );

        // Cmd+. stops TTS if speaking, else stops active turn if working.
        let cmd_only = HudModifiers {
            command: true,
            ..HudModifiers::default()
        };
        assert!(is_cmd_period_key(KEY_CODE_PERIOD, cmd_only, false, false));
        assert!(!is_cmd_period_key(KEY_CODE_PERIOD, cmd_only, true, false));
        assert!(!is_cmd_period_key(KEY_CODE_PERIOD, cmd_only, false, true));
        assert_eq!(
            resolve_cmd_period_action(true, true),
            Some(HudCommand::BargeInTts)
        );
        assert_eq!(
            resolve_cmd_period_action(false, true),
            Some(HudCommand::StopActiveTurn)
        );
        assert_eq!(resolve_cmd_period_action(false, false), None);

        // Active TTS pill shows "■ Stop" when idle and "■ Voice" beside turn Stop when working,
        // and prioritizes "Loading…" whenever the OmniVoice worker is loading.
        assert_eq!(tts_pill_label(true, false, true, false), "■ Stop");
        assert_eq!(tts_pill_label(true, false, true, true), "■ Voice");
        assert_eq!(tts_pill_label(true, true, false, false), "Loading…");
        assert_eq!(tts_pill_label(true, true, true, false), "Loading…");
        assert_eq!(tts_pill_label(true, true, true, true), "Loading…");
        assert_eq!(tts_pill_label(true, false, false, false), "Speak");
        assert_eq!(tts_pill_label(false, false, false, false), "Muted");
        assert_eq!(tts_pill_label(false, true, true, false), "Muted");
    }

    #[test]
    fn hud_stt_voice_hotkey_machine_mic_meter_and_escape_priority() {
        let cfg = HudConfig::default();
        assert!(cfg.stt_enabled);
        assert_eq!(cfg.voice_hotkey, Some(HudVoiceTrigger::default_voice()));
        assert_eq!(cfg.voice_mode, HudVoiceMode::Hybrid);
        assert_eq!(HudVoiceTrigger::default_voice().display_shortcut(), "⌥⌥");
        assert_eq!(HudHotkey::default().display_shortcut(), "⌥Space");

        // Mic pill RMS level meter buckets.
        assert_eq!(mic_pill_label(HudSttPhase::Idle, 0.0), "Mic");
        assert_eq!(mic_pill_label(HudSttPhase::Loading, 0.5), "Mic…");
        assert_eq!(mic_pill_label(HudSttPhase::Transcribing, 0.5), "STT…");
        assert_eq!(mic_pill_label(HudSttPhase::Listening, 0.02), "● ▁▃▁");
        assert_eq!(mic_pill_label(HudSttPhase::Listening, 0.15), "● ▃▅▃");
        assert_eq!(mic_pill_label(HudSttPhase::Listening, 0.40), "● ▅▇▅");
        assert_eq!(mic_pill_label(HudSttPhase::Listening, 0.85), "● ▇█▇");

        // Menu-bar indicator shows live voice status even when HUD is hidden in background.
        assert_eq!(
            format_menu_bar_title_with_voice("◈", false, 0, HudSttPhase::Listening),
            "◈🎙"
        );
        assert_eq!(
            format_menu_bar_title_with_voice("◈", true, 2, HudSttPhase::Listening),
            "◈🎙"
        );
        assert_eq!(
            format_menu_bar_title_with_voice("◈", false, 0, HudSttPhase::Transcribing),
            "◈…"
        );

        // Bar Mic pill click resolution.
        assert_eq!(
            resolve_bar_mic_click_action(HudSttPhase::Idle, false),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: true
            })
        );
        assert_eq!(
            resolve_bar_mic_click_action(HudSttPhase::Listening, false),
            Some(HudCommand::StopVoiceInput)
        );
        assert_eq!(
            resolve_bar_mic_click_action(HudSttPhase::Listening, true),
            Some(HudCommand::CancelVoiceInput)
        );
        assert_eq!(
            resolve_bar_mic_click_action(HudSttPhase::Transcribing, false),
            None
        );

        // Local Esc priority: permission -> active STT -> active TTS -> hide HUD.
        assert_eq!(
            resolve_local_escape_action_with_stt(false, true, true),
            LocalEscapeAction::CancelStt
        );
        assert_eq!(
            resolve_local_escape_action_with_stt(true, true, true),
            LocalEscapeAction::DenyPermission { barge_in_tts: true }
        );

        // Hybrid hotkey state machine: short tap (< 350ms) upgrades to toggle auto-stop;
        // second press stops immediately; long hold (>= 350ms) acts as push-to-talk.
        let t0 = Instant::now();
        let mut machine = VoiceHotkeyMachine::default();
        assert_eq!(
            machine.on_key_down(HudVoiceMode::Hybrid, HudSttPhase::Idle, t0),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            machine.on_release(HudVoiceMode::Hybrid, t0 + Duration::from_millis(120)),
            Some(HudCommand::SetVoiceAutoStop(true))
        );
        assert_eq!(
            machine.on_key_down(
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(800)
            ),
            Some(HudCommand::StopVoiceInput)
        );
        // Long hold (>= 350ms) stops on release.
        let t1 = t0 + Duration::from_secs(2);
        assert_eq!(
            machine.on_key_down(HudVoiceMode::Hybrid, HudSttPhase::Idle, t1),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            machine.on_release(HudVoiceMode::Hybrid, t1 + Duration::from_millis(500)),
            Some(HudCommand::StopVoiceInput)
        );

        // Explicit Toggle & PushToTalk modes.
        let mut toggle_machine = VoiceHotkeyMachine::default();
        assert_eq!(
            toggle_machine.on_key_down(HudVoiceMode::Toggle, HudSttPhase::Idle, t0),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: true
            })
        );
        assert_eq!(
            toggle_machine.on_release(HudVoiceMode::Toggle, t0 + Duration::from_millis(500)),
            None
        );

        let mut ptt_machine = VoiceHotkeyMachine::default();
        assert_eq!(
            ptt_machine.on_key_down(HudVoiceMode::PushToTalk, HudSttPhase::Idle, t0),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            ptt_machine.on_release(HudVoiceMode::PushToTalk, t0 + Duration::from_millis(100)),
            Some(HudCommand::StopVoiceInput)
        );
    }

    #[test]
    fn double_option_voice_trigger_handles_tap_toggle_ptt_and_chord_interruption() {
        let none = HudModifiers::default();
        let opt = HudModifiers {
            option: true,
            ..Default::default()
        };
        let ctrl_opt = HudModifiers {
            control: true,
            option: true,
            ..Default::default()
        };
        let target = HudModifierKey::Option;
        let t0 = Instant::now();

        // 1. Clean quick double-tap Option (`⌥⌥`) starts listening and upgrades to auto-stop.
        let mut m = VoiceHotkeyMachine::default();
        assert_eq!(
            m.on_double_tap_flags_changed(target, opt, HudVoiceMode::Hybrid, HudSttPhase::Idle, t0),
            None
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(80),
            ),
            None
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(180),
            ),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(260),
            ),
            Some(HudCommand::SetVoiceAutoStop(true))
        );

        // Single clean `⌥` tap while listening stops & sends immediately (and a habitual 2nd tap
        // does not re-trigger or double-stop).
        let t_stop = t0 + Duration::from_secs(1);
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t_stop,
            ),
            None
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t_stop + Duration::from_millis(60),
            ),
            Some(HudCommand::StopVoiceInput)
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t_stop + Duration::from_millis(140),
            ),
            None
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t_stop + Duration::from_millis(200),
            ),
            None
        );

        // 2. Tap-then-hold (`⌥` + hold `⌥` >= 350ms) acts as push-to-talk and stops on release.
        let t_ptt = t0 + Duration::from_secs(3);
        m.on_double_tap_flags_changed(target, opt, HudVoiceMode::Hybrid, HudSttPhase::Idle, t_ptt);
        m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t_ptt + Duration::from_millis(70),
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t_ptt + Duration::from_millis(150),
            ),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t_ptt + Duration::from_millis(700),
            ),
            Some(HudCommand::StopVoiceInput)
        );

        // 3. Anti-false-positive: `Option+Left` or `Option+Click` pressed twice rapidly must NEVER trigger `⌥⌥`.
        let mut chord_m = VoiceHotkeyMachine::default();
        chord_m.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0,
        );
        assert_eq!(chord_m.on_chording_interruption(), None);
        chord_m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(80),
        );
        assert_eq!(
            chord_m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(160),
            ),
            None
        );

        // 4. Anti-false-positive: `Control+Option+Space` (opening HUD) must NEVER trigger `⌥⌥`.
        let mut hud_chord_m = VoiceHotkeyMachine::default();
        hud_chord_m.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0,
        );
        hud_chord_m.on_double_tap_flags_changed(
            target,
            ctrl_opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(20),
        );
        assert_eq!(hud_chord_m.on_chording_interruption(), None);
        hud_chord_m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(90),
        );
        assert_eq!(
            hud_chord_m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(160),
            ),
            None
        );

        // 4b. Anti-false-positive: stray bare Option tap followed within 380ms by `Option+Left`,
        // `Option+Click`, or `Option+Control` immediately cancels the second-press StartVoiceInput
        // and never upgrades to hands-free auto-stop on release.
        let mut cancel_key_m = VoiceHotkeyMachine::default();
        cancel_key_m.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0,
        );
        cancel_key_m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(70),
        );
        assert_eq!(
            cancel_key_m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(180),
            ),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            cancel_key_m.on_chording_interruption(),
            Some(HudCommand::CancelVoiceInput)
        );
        assert_eq!(
            cancel_key_m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(240),
            ),
            None
        );

        let mut cancel_mod_m = VoiceHotkeyMachine::default();
        cancel_mod_m.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0,
        );
        cancel_mod_m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(70),
        );
        assert_eq!(
            cancel_mod_m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(180),
            ),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            cancel_mod_m.on_double_tap_flags_changed(
                target,
                ctrl_opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(200),
            ),
            Some(HudCommand::CancelVoiceInput)
        );
        assert_eq!(
            cancel_mod_m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(250),
            ),
            None
        );

        // 5. Anti-false-positive: slow first hold (> 300ms) or wide gap (> 380ms) must NOT trigger.
        let mut slow_m = VoiceHotkeyMachine::default();
        slow_m.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0,
        );
        slow_m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(450),
        );
        assert_eq!(
            slow_m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(520),
            ),
            None
        );

        let mut wide_m = VoiceHotkeyMachine::default();
        wide_m.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0,
        );
        wide_m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(70),
        );
        assert_eq!(
            wide_m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(550),
            ),
            None
        );
    }

    #[test]
    fn single_option_tap_early_sends_active_capture_and_guards_chords_and_other_modifiers() {
        let none = HudModifiers::default();
        let opt = HudModifiers {
            option: true,
            ..Default::default()
        };
        let ctrl = HudModifiers {
            control: true,
            ..Default::default()
        };
        let ctrl_opt = HudModifiers {
            control: true,
            option: true,
            ..Default::default()
        };
        let target = HudModifierKey::Option;
        let t0 = Instant::now();

        // 1. After starting via quick double-tap Option (`⌥⌥`) into hands-free auto-send mode,
        // a single clean Option tap immediately emits `StopVoiceInput` on release.
        let mut m = VoiceHotkeyMachine::default();
        m.on_double_tap_flags_changed(target, opt, HudVoiceMode::Hybrid, HudSttPhase::Idle, t0);
        m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Hybrid,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(70),
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(160),
            ),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(240),
            ),
            Some(HudCommand::SetVoiceAutoStop(true))
        );

        let t_send = t0 + Duration::from_secs(1);
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t_send,
            ),
            None,
            "Option key-down must wait for clean release so Option+Space / Option-click chords work"
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t_send + Duration::from_millis(90),
            ),
            Some(HudCommand::StopVoiceInput),
            "single clean Option tap while listening must immediately emit StopVoiceInput"
        );

        // 2. Habitual double-tap `⌥⌥` while listening must not emit a duplicate stop or start a new turn.
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t_send + Duration::from_millis(170),
            ),
            None
        );
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t_send + Duration::from_millis(230),
            ),
            None
        );
        // Even if STT already transitioned to Idle before the habitual second tap, no StartVoiceInput fires.
        m.reset();
        assert_eq!(
            m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t_send + Duration::from_millis(260),
            ),
            None
        );

        // 3. Single Option tap while started via Mic pill (no prior hotkey press) or while Loading also stops.
        let mut mic_started = VoiceHotkeyMachine::default();
        assert_eq!(
            mic_started.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Loading,
                t0,
            ),
            None
        );
        assert_eq!(
            mic_started.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Loading,
                t0 + Duration::from_millis(80),
            ),
            Some(HudCommand::StopVoiceInput)
        );

        // 4. Explicit Toggle mode supports single-tap early-send too.
        let mut toggle_m = VoiceHotkeyMachine::default();
        toggle_m.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Toggle,
            HudSttPhase::Idle,
            t0,
        );
        toggle_m.on_double_tap_flags_changed(
            target,
            none,
            HudVoiceMode::Toggle,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(60),
        );
        assert_eq!(
            toggle_m.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Toggle,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(140),
            ),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: true
            })
        );
        assert_eq!(
            toggle_m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Toggle,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(200),
            ),
            None
        );
        toggle_m.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Toggle,
            HudSttPhase::Listening,
            t0 + Duration::from_secs(1),
        );
        assert_eq!(
            toggle_m.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Toggle,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(1120),
            ),
            Some(HudCommand::StopVoiceInput)
        );

        // 5. Chording while listening (`Option+Space`, `Option-click`, `Option+Left`, `Ctrl+Option`)
        // must NOT trigger early-send.
        let mut chord_active = VoiceHotkeyMachine::default();
        chord_active.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Listening,
            t0,
        );
        assert_eq!(chord_active.on_chording_interruption(), None);
        assert_eq!(
            chord_active.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(100),
            ),
            None,
            "Option+Space / Option-click / Option+key must not trigger early-send"
        );

        let mut mod_chord_active = VoiceHotkeyMachine::default();
        mod_chord_active.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Listening,
            t0,
        );
        assert_eq!(
            mod_chord_active.on_double_tap_flags_changed(
                target,
                ctrl_opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(40),
            ),
            None
        );
        assert_eq!(
            mod_chord_active.on_double_tap_flags_changed(
                target,
                opt,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(80),
            ),
            None
        );
        assert_eq!(
            mod_chord_active.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(120),
            ),
            None,
            "Control+Option multi-modifier chord must not trigger early-send"
        );

        // 6. Long indecisive hold (> 600ms) while listening must not trigger early-send.
        let mut long_hold = VoiceHotkeyMachine::default();
        long_hold.on_double_tap_flags_changed(
            target,
            opt,
            HudVoiceMode::Hybrid,
            HudSttPhase::Listening,
            t0,
        );
        assert_eq!(
            long_hold.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(800),
            ),
            None
        );

        // 7. Non-target modifiers (e.g. Control used by standalone dictation `⌃⌃`) never trigger
        // early-send on Copilot's Option voice machine.
        let mut other_mod = VoiceHotkeyMachine::default();
        assert_eq!(
            other_mod.on_double_tap_flags_changed(
                target,
                ctrl,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0,
            ),
            None
        );
        assert_eq!(
            other_mod.on_double_tap_flags_changed(
                target,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(70),
            ),
            None
        );

        // 8. Standalone global STT dictation isolation: while Dictation owns the mic, Copilot's
        // Option trigger is gated out (`can_trigger_voice_for_target == false`) and routes through
        // `sync_modifier_ignored`, so Option taps never stop standalone dictation and never wedge
        // Copilot's next double-Option capture once dictation ends.
        assert!(!can_trigger_voice_for_target(
            HudSttPhase::Listening,
            HudSttTarget::Dictation,
            HudSttTarget::Copilot,
        ));
        assert!(can_trigger_voice_for_target(
            HudSttPhase::Listening,
            HudSttTarget::Copilot,
            HudSttTarget::Copilot,
        ));
        assert!(!can_trigger_voice_for_target(
            HudSttPhase::Listening,
            HudSttTarget::Copilot,
            HudSttTarget::Dictation,
        ));
    }

    #[test]
    fn ephemeral_ack_renders_above_activity_while_working_and_clears_on_reply_or_reset() {
        let mut vm = HudViewModel::default();
        vm.begin_user_turn("Check Air status".to_string());
        let sig_initial = vm.body_content_signature();

        vm.apply_live_update(HudLiveUpdate {
            working: true,
            ephemeral_ack: Some("Checking Air now.".to_string()),
            activity_lines: Some(vec!["⠋ run_command: ssh air uptime".to_string()]),
            ..HudLiveUpdate::default()
        });
        assert_eq!(vm.ephemeral_ack.as_deref(), Some("Checking Air now."));
        assert_ne!(vm.body_content_signature(), sig_initial);

        let sections = plan_body_sections(&vm);
        assert_eq!(
            sections,
            vec![
                HudBodySection::CurrentPrompt("Check Air status"),
                HudBodySection::EphemeralAck("Checking Air now."),
                HudBodySection::ActivityLines(&vm.activity_lines),
            ]
        );

        // First streamed reply delta clears ephemeral_ack automatically.
        vm.apply_live_update(HudLiveUpdate {
            working: true,
            append_reply_delta: Some("**Air**: online".to_string()),
            ..HudLiveUpdate::default()
        });
        assert!(vm.ephemeral_ack.is_none());
        let after_delta = plan_body_sections(&vm);
        assert_eq!(
            after_delta,
            vec![
                HudBodySection::CurrentPrompt("Check Air status"),
                HudBodySection::CurrentReply("**Air**: online"),
                HudBodySection::ActivityLines(&vm.activity_lines),
            ]
        );

        // Setting working = false clears ephemeral_ack even when reply_text stays empty.
        vm.begin_user_turn("Second question".to_string());
        vm.apply_live_update(HudLiveUpdate {
            working: true,
            ephemeral_ack: Some("Working on that.".to_string()),
            ..HudLiveUpdate::default()
        });
        assert_eq!(vm.ephemeral_ack.as_deref(), Some("Working on that."));
        vm.apply_live_update(HudLiveUpdate {
            working: false,
            ..HudLiveUpdate::default()
        });
        assert!(vm.ephemeral_ack.is_none());

        // Local reset clears ephemeral_ack as well.
        vm.begin_user_turn("Third question".to_string());
        vm.apply_live_update(HudLiveUpdate {
            working: true,
            ephemeral_ack: Some("Checking your screen.".to_string()),
            ..HudLiveUpdate::default()
        });
        vm.apply_local_reset();
        assert!(vm.ephemeral_ack.is_none());
    }

    #[test]
    fn hud_voice_indicator_pill_geometry_waveform_labels_and_visibility() {
        // Floating Voice Pill is shown strictly when voice capture is active and HUD is hidden.
        assert!(!should_show_floating_voice_pill(HudSttPhase::Idle, false));
        assert!(!should_show_floating_voice_pill(HudSttPhase::Idle, true));
        assert!(should_show_floating_voice_pill(HudSttPhase::Loading, false));
        assert!(should_show_floating_voice_pill(
            HudSttPhase::Listening,
            false
        ));
        assert!(should_show_floating_voice_pill(
            HudSttPhase::Transcribing,
            false
        ));
        assert!(!should_show_floating_voice_pill(
            HudSttPhase::Listening,
            true
        ));

        // Status labels & composer placeholder text reflect live speaking vs listening state.
        assert_eq!(voice_pill_status_label(HudSttPhase::Idle, false), "");
        assert_eq!(
            voice_pill_status_label(HudSttPhase::Loading, false),
            "Loading mic…"
        );
        assert_eq!(
            voice_pill_status_label(HudSttPhase::Listening, false),
            "Listening"
        );
        assert_eq!(
            voice_pill_status_label(HudSttPhase::Listening, true),
            "Speaking"
        );
        assert_eq!(
            voice_pill_status_label(HudSttPhase::Transcribing, false),
            "Transcribing…"
        );

        assert_eq!(
            voice_composer_placeholder(
                HudSttPhase::Idle,
                false,
                "Ask Copilot…",
                Some(HudVoiceTrigger::default_voice())
            ),
            "Ask Copilot…"
        );
        assert!(
            voice_composer_placeholder(
                HudSttPhase::Listening,
                false,
                "Ask Copilot…",
                Some(HudVoiceTrigger::default_voice())
            )
            .contains("Listening")
        );
        assert_eq!(
            voice_composer_placeholder(
                HudSttPhase::Listening,
                true,
                "Ask Copilot…",
                Some(HudVoiceTrigger::default_voice())
            ),
            "Speaking… (click Mic or ⌥ to send)"
        );
        assert_eq!(
            voice_composer_placeholder(
                HudSttPhase::Listening,
                true,
                "Ask Copilot…",
                Some(HudVoiceTrigger::DoubleTapModifier(HudModifierKey::Command))
            ),
            "Speaking… (click Mic or ⌘ to send)"
        );
        assert_eq!(
            voice_composer_placeholder(
                HudSttPhase::Listening,
                true,
                "Ask Copilot…",
                Some(HudVoiceTrigger::KeyCombo(HudHotkey {
                    key_code: KEY_CODE_SPACE,
                    command: false,
                    option: true,
                    control: false,
                    shift: true,
                }))
            ),
            "Speaking… (click Mic or ⌥⇧Space to send)"
        );
        assert_eq!(
            voice_composer_placeholder(HudSttPhase::Listening, true, "Ask Copilot…", None),
            "Speaking… (click Mic to send)"
        );
        assert!(
            voice_composer_placeholder(HudSttPhase::Transcribing, false, "Ask Copilot…", None)
                .contains("Transcribing")
        );

        // 5-bar waveform: flat baseline at idle, higher RMS drives taller center-weighted bars,
        // and all bars stay bounded in [0.16, 1.0].
        let idle_bars = compute_voice_waveform_bars(HudSttPhase::Idle, 0.8, 3);
        assert_eq!(idle_bars, [0.16; 5]);

        let quiet_bars = compute_voice_waveform_bars(HudSttPhase::Listening, 0.01, 4);
        let loud_bars = compute_voice_waveform_bars(HudSttPhase::Listening, 0.80, 4);
        for (&q, &l) in quiet_bars.iter().zip(loud_bars.iter()) {
            assert!((0.16..=1.0).contains(&q));
            assert!((0.16..=1.0).contains(&l));
            assert!(
                l > q + 0.2,
                "active speech RMS should visibly surge waveform bars (quiet={q}, loud={l})"
            );
        }
        assert!(
            loud_bars[2] >= loud_bars[0],
            "center waveform bar should be emphasized during speech: {loud_bars:?}"
        );

        let transcribing_a = compute_voice_waveform_bars(HudSttPhase::Transcribing, 0.0, 0);
        let transcribing_b = compute_voice_waveform_bars(HudSttPhase::Transcribing, 0.0, 3);
        assert_ne!(
            transcribing_a, transcribing_b,
            "transcribing waveform should animate across pulse ticks"
        );
        assert!(transcribing_b.iter().all(|v| (0.16..=1.0).contains(v)));

        // Multi-monitor placement: centers horizontally near top of the display under the cursor.
        let screens = [
            ScreenRectPair {
                frame: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1440.0,
                    height: 900.0,
                },
                visible_frame: Rect {
                    x: 0.0,
                    y: 40.0,
                    width: 1440.0,
                    height: 835.0,
                },
            },
            ScreenRectPair {
                frame: Rect {
                    x: 1440.0,
                    y: 0.0,
                    width: 2560.0,
                    height: 1440.0,
                },
                visible_frame: Rect {
                    x: 1440.0,
                    y: 0.0,
                    width: 2560.0,
                    height: 1415.0,
                },
            },
        ];
        let secondary_frame = compute_voice_pill_frame_appkit(
            &screens,
            Point {
                x: 2000.0,
                y: 500.0,
            },
            Some(screens[0].visible_frame),
        );
        assert_eq!(secondary_frame.width, VOICE_PILL_WIDTH);
        assert_eq!(secondary_frame.height, VOICE_PILL_HEIGHT);
        assert_eq!(
            secondary_frame.x,
            (1440.0 + (2560.0 - VOICE_PILL_WIDTH) * 0.5).round()
        );
        assert_eq!(
            secondary_frame.y,
            (1415.0 - VOICE_PILL_TOP_INSET - VOICE_PILL_HEIGHT).round()
        );
    }

    #[test]
    fn hud_standalone_dictation_hotkey_visuals_mutual_exclusion_and_event_tap() {
        let cfg = HudConfig::default();
        assert!(cfg.dictation_enabled);
        assert_eq!(
            cfg.dictation_hotkey,
            Some(HudVoiceTrigger::default_dictation())
        );
        assert_eq!(
            HudVoiceTrigger::default_dictation().display_shortcut(),
            "⌃⌃"
        );
        assert_ne!(cfg.dictation_hotkey, cfg.voice_hotkey);
        assert_eq!(cfg.dictation_mode, HudVoiceMode::Hybrid);

        // Display shortcut formats letters and function keys cleanly for custom KeyCombo bindings.
        let ctrl_shift_d = HudHotkey {
            key_code: 2, // D
            command: false,
            option: false,
            control: true,
            shift: true,
        };
        assert_eq!(ctrl_shift_d.display_shortcut(), "⌃⇧D");
        let opt_f5 = HudHotkey {
            key_code: 96, // F5
            command: false,
            option: true,
            control: false,
            shift: false,
        };
        assert_eq!(opt_f5.display_shortcut(), "⌥F5");

        // Floating pill is ALWAYS visible for Dictation (even when Copilot HUD is open), whereas
        // Copilot voice only shows the floating pill when the HUD is hidden.
        assert!(!should_show_floating_voice_pill_for_target(
            HudSttPhase::Idle,
            false,
            HudSttTarget::Dictation
        ));
        assert!(should_show_floating_voice_pill_for_target(
            HudSttPhase::Listening,
            true,
            HudSttTarget::Dictation
        ));
        assert!(should_show_floating_voice_pill_for_target(
            HudSttPhase::Transcribing,
            true,
            HudSttTarget::Dictation
        ));
        assert!(!should_show_floating_voice_pill_for_target(
            HudSttPhase::Listening,
            true,
            HudSttTarget::Copilot
        ));

        // Distinct labels & menu bar indicator for Dictation vs Copilot Voice.
        assert_eq!(
            voice_pill_status_label_for_target(
                HudSttPhase::Loading,
                false,
                HudSttTarget::Dictation
            ),
            "Loading…"
        );
        assert_eq!(
            voice_pill_status_label_for_target(
                HudSttPhase::Listening,
                false,
                HudSttTarget::Dictation
            ),
            "Dictating"
        );
        assert_eq!(
            voice_pill_status_label_for_target(
                HudSttPhase::Listening,
                true,
                HudSttTarget::Dictation
            ),
            "Dictating…"
        );
        assert_eq!(
            voice_pill_status_label_for_target(
                HudSttPhase::Transcribing,
                false,
                HudSttTarget::Dictation
            ),
            "Transcribing…"
        );
        assert_eq!(
            format_menu_bar_title_with_target(
                "◈",
                false,
                0,
                HudSttPhase::Listening,
                HudSttTarget::Dictation
            ),
            "◈✎"
        );
        assert_eq!(
            format_menu_bar_title_with_target(
                "◈",
                false,
                0,
                HudSttPhase::Listening,
                HudSttTarget::Copilot
            ),
            "◈🎙"
        );

        // Mutual exclusion between Copilot voice and Dictation.
        assert!(can_trigger_voice_for_target(
            HudSttPhase::Idle,
            HudSttTarget::Copilot,
            HudSttTarget::Dictation
        ));
        assert!(!can_trigger_voice_for_target(
            HudSttPhase::Listening,
            HudSttTarget::Dictation,
            HudSttTarget::Copilot
        ));
        assert!(!can_trigger_voice_for_target(
            HudSttPhase::Listening,
            HudSttTarget::Copilot,
            HudSttTarget::Dictation
        ));
        assert_eq!(
            resolve_bar_mic_click_action_with_target(
                HudSttPhase::Listening,
                HudSttTarget::Dictation,
                false
            ),
            None
        );
        assert_eq!(
            resolve_dictation_toggle_action(HudSttPhase::Listening, HudSttTarget::Copilot),
            None
        );
        assert_eq!(
            resolve_dictation_toggle_action(HudSttPhase::Idle, HudSttTarget::Copilot),
            Some(HudCommand::StartDictation {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            resolve_dictation_toggle_action(HudSttPhase::Listening, HudSttTarget::Dictation),
            Some(HudCommand::StopVoiceInput)
        );
        assert_eq!(
            resolve_voice_pill_click_action(HudSttPhase::Listening, false),
            Some(HudCommand::StopVoiceInput)
        );
        assert_eq!(
            resolve_voice_pill_click_action(HudSttPhase::Listening, true),
            Some(HudCommand::CancelVoiceInput)
        );

        // Double-Control (⌃⌃) hands-free dictation:
        // 1. Quick double-tap Control starts with `auto_stop_on_pause: false` and quick release
        //    MUST NOT emit `SetVoiceAutoStop(true)` (never auto-stops on silence/pause).
        // 2. While listening, `Ctrl+C` chords do not stop dictation, whereas a single clean
        //    Control tap emits `StopVoiceInput`.
        let t0 = Instant::now();
        let mut dict_machine = VoiceHotkeyMachine::default();
        let ctrl_only = HudModifiers {
            control: true,
            ..HudModifiers::default()
        };
        let none = HudModifiers::default();
        assert_eq!(
            dict_machine
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    ctrl_only,
                    HudVoiceMode::Hybrid,
                    HudSttPhase::Idle,
                    t0,
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            None
        );
        assert_eq!(
            dict_machine
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    none,
                    HudVoiceMode::Hybrid,
                    HudSttPhase::Idle,
                    t0 + Duration::from_millis(80),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            None
        );
        let started = dict_machine
            .on_double_tap_flags_changed(
                HudModifierKey::Control,
                ctrl_only,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(190),
            )
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation));
        assert_eq!(
            started,
            Some(HudCommand::StartDictation {
                auto_stop_on_pause: false
            })
        );
        // Quick release (< 350 ms) enters hands-free dictation WITHOUT enabling pause auto-stop.
        let hands_free_release = dict_machine
            .on_double_tap_flags_changed(
                HudModifierKey::Control,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(270),
            )
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation));
        assert_eq!(
            hands_free_release, None,
            "hands-free double-Control release must not emit SetVoiceAutoStop(true)"
        );
        // Ctrl+C chord while dictating must not trigger stop.
        assert_eq!(
            dict_machine
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    ctrl_only,
                    HudVoiceMode::Hybrid,
                    HudSttPhase::Listening,
                    t0 + Duration::from_secs(2),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            None
        );
        assert_eq!(dict_machine.on_chording_interruption(), None);
        assert_eq!(
            dict_machine
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    none,
                    HudVoiceMode::Hybrid,
                    HudSttPhase::Listening,
                    t0 + Duration::from_millis(2_090),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            None
        );
        // Single clean Control tap stops and transcribes hands-free dictation.
        assert_eq!(
            dict_machine
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    ctrl_only,
                    HudVoiceMode::Hybrid,
                    HudSttPhase::Listening,
                    t0 + Duration::from_secs(5),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            None
        );
        let single_tap_stop = dict_machine
            .on_double_tap_flags_changed(
                HudModifierKey::Control,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(5_080),
            )
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation));
        assert_eq!(single_tap_stop, Some(HudCommand::StopVoiceInput));

        // Esc cancel resets the dictation machine cleanly so the next double-Control starts fresh.
        dict_machine.reset();
        assert_eq!(
            dict_machine
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    ctrl_only,
                    HudVoiceMode::Hybrid,
                    HudSttPhase::Idle,
                    t0 + Duration::from_secs(8),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            None
        );
        assert_eq!(
            dict_machine
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    none,
                    HudVoiceMode::Hybrid,
                    HudSttPhase::Idle,
                    t0 + Duration::from_millis(8_070),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            None
        );
        assert_eq!(
            dict_machine
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    ctrl_only,
                    HudVoiceMode::Hybrid,
                    HudSttPhase::Idle,
                    t0 + Duration::from_millis(8_170),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            Some(HudCommand::StartDictation {
                auto_stop_on_pause: false
            })
        );
        // Holding >= 350ms acts as push-to-talk and stops on release.
        let stopped = dict_machine
            .on_double_tap_flags_changed(
                HudModifierKey::Control,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Listening,
                t0 + Duration::from_millis(8_700),
            )
            .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation));
        assert_eq!(stopped, Some(HudCommand::StopVoiceInput));

        // Explicit Toggle mode for double-Control dictation also disables auto-stop on pause.
        let mut dict_toggle = VoiceHotkeyMachine::default();
        dict_toggle.on_double_tap_flags_changed(
            HudModifierKey::Control,
            ctrl_only,
            HudVoiceMode::Toggle,
            HudSttPhase::Idle,
            t0,
        );
        dict_toggle.on_double_tap_flags_changed(
            HudModifierKey::Control,
            none,
            HudVoiceMode::Toggle,
            HudSttPhase::Idle,
            t0 + Duration::from_millis(60),
        );
        assert_eq!(
            dict_toggle
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    ctrl_only,
                    HudVoiceMode::Toggle,
                    HudSttPhase::Idle,
                    t0 + Duration::from_millis(140),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            Some(HudCommand::StartDictation {
                auto_stop_on_pause: false
            })
        );
        assert_eq!(
            dict_toggle
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    none,
                    HudVoiceMode::Toggle,
                    HudSttPhase::Listening,
                    t0 + Duration::from_millis(200),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            None
        );
        dict_toggle.on_double_tap_flags_changed(
            HudModifierKey::Control,
            ctrl_only,
            HudVoiceMode::Toggle,
            HudSttPhase::Listening,
            t0 + Duration::from_secs(3),
        );
        assert_eq!(
            dict_toggle
                .on_double_tap_flags_changed(
                    HudModifierKey::Control,
                    none,
                    HudVoiceMode::Toggle,
                    HudSttPhase::Listening,
                    t0 + Duration::from_millis(3_090),
                )
                .and_then(|c| map_voice_cmd_for_target(c, HudSttTarget::Dictation)),
            Some(HudCommand::StopVoiceInput)
        );

        // Copilot voice target retains SetVoiceAutoStop(true) on quick Hybrid release.
        assert_eq!(
            map_voice_cmd_for_target(HudCommand::SetVoiceAutoStop(true), HudSttTarget::Copilot),
            Some(HudCommand::SetVoiceAutoStop(true))
        );
        assert_eq!(
            map_voice_cmd_for_target(HudCommand::SetVoiceAutoStop(true), HudSttTarget::Dictation),
            None
        );

        // CGEventTap multi-hotkey decision swallows KeyCombo dictation hotkey & repeats while
        // preserving SYNTHETIC_MARK pass-through.
        let hud_hk = HudHotkey::default();
        let ctrl_shift_flags =
            crate::ffi::K_CG_EVENT_FLAG_MASK_CONTROL | crate::ffi::K_CG_EVENT_FLAG_MASK_SHIFT;
        assert_eq!(
            decide_hotkey_tap_action_multi(
                hud_hk,
                None,
                Some(ctrl_shift_d),
                2,
                ctrl_shift_flags,
                false,
                0
            ),
            HotkeyTapAction::SwallowAndDictationDown
        );
        assert_eq!(
            decide_hotkey_tap_action_multi(
                hud_hk,
                None,
                Some(ctrl_shift_d),
                2,
                ctrl_shift_flags,
                true,
                0
            ),
            HotkeyTapAction::SwallowOnly
        );
        assert_eq!(
            decide_hotkey_tap_action_multi(
                hud_hk,
                None,
                Some(ctrl_shift_d),
                2,
                ctrl_shift_flags,
                false,
                crate::ffi::SYNTHETIC_MARK
            ),
            HotkeyTapAction::PassThrough
        );

        // Regression: releasing a modifier while the other STT mode owns the mic must sync
        // `modifier_was_down` so the next double-tap gesture is not wedged.
        let mut opt_machine = VoiceHotkeyMachine::default();
        let opt_only = HudModifiers {
            option: true,
            ..HudModifiers::default()
        };
        assert_eq!(
            opt_machine.on_double_tap_flags_changed(
                HudModifierKey::Option,
                opt_only,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0,
            ),
            None
        );
        // Simulate dictation starting via Option+Shift+D and Option releasing while dictating.
        opt_machine.sync_modifier_ignored(HudModifierKey::Option, none);
        // Once idle again, the very next clean double-tap Option must arm and start immediately.
        assert_eq!(
            opt_machine.on_double_tap_flags_changed(
                HudModifierKey::Option,
                opt_only,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(500),
            ),
            None
        );
        assert_eq!(
            opt_machine.on_double_tap_flags_changed(
                HudModifierKey::Option,
                none,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(560),
            ),
            None
        );
        assert_eq!(
            opt_machine.on_double_tap_flags_changed(
                HudModifierKey::Option,
                opt_only,
                HudVoiceMode::Hybrid,
                HudSttPhase::Idle,
                t0 + Duration::from_millis(660),
            ),
            Some(HudCommand::StartVoiceInput {
                auto_stop_on_pause: false
            })
        );
    }

    #[test]
    fn dictation_history_menu_normalization_and_preview() {
        let items: Vec<HudDictationHistoryItem> = (1..=15)
            .map(|id| HudDictationHistoryItem {
                id,
                label: format!("item {id}"),
                text: if id == 2 {
                    "   ".to_string()
                } else {
                    format!("dictated {id}")
                },
            })
            .collect();
        let normalized = normalize_hud_dictation_history_items(items);
        assert_eq!(normalized.len(), MAX_HUD_DICTATION_HISTORY_MENU_ITEMS);
        assert_eq!(normalized[0].id, 1);
        assert_eq!(normalized[1].id, 3);
        assert_eq!(normalized[9].id, 11);

        assert_eq!(
            format_dictation_toast_preview("line 1\n\tline 2", 40),
            "line 1 line 2"
        );
        assert_eq!(format_dictation_toast_preview("你好世界和平", 4), "你好世…");
    }
}
