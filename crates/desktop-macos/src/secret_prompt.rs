//! Native macOS frosted-glass floating secret-entry card (`NSSecureTextField`).
//!
//! Security invariants:
//! - Capture-proof: sets `NSWindowSharingType::None` AND registers its `CGWindowID` in
//!   [`secret_prompt_window_ids`] (aggregated into [`crate::overlay::daemon_owned_window_ids`])
//!   and refreshes live `SCStream` `SCContentFilter` exclusions BEFORE revealing the panel so
//!   neither `desktop screenshot` nor `SCStream` can ever capture entered secrets.
//! - Zero-persistence & memory zeroization: never logs, writes to disk, or touches clipboard;
//!   clears every `NSSecureTextField` immediately upon read/dismiss/cancel/timeout/shutdown and
//!   stores extracted strings strictly in `Zeroizing<String>` / [`SecretValues`].
//! - Anti-spoofing: ignores synthetic agent clicks stamped with `SYNTHETIC_MARK`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use desktop_core::SecretPromptCancel;
use desktop_proto::{
    ErrorCode, RequestSecretPromptParams, RpcError, SecretFieldSpec, SecretPromptResult,
    SecretValues, sanitize_text, validate_open_url,
};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject};
use objc2::{AnyThread, DefinedClass, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSAppearance, NSAppearanceCustomization as _, NSAppearanceNameDarkAqua, NSApplication,
    NSApplicationActivationOptions, NSBackingStoreType, NSBezelStyle, NSBezierPath, NSButton,
    NSColor, NSEvent, NSEventModifierFlags, NSFont, NSFontWeightMedium, NSFontWeightRegular,
    NSFontWeightSemibold, NSLineBreakMode, NSPanel, NSRunningApplication, NSScreen,
    NSSecureTextField, NSTextAlignment, NSTextField, NSTextFieldBezelStyle, NSView,
    NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState, NSVisualEffectView,
    NSWindowCollectionBehavior, NSWindowSharingType, NSWindowStyleMask, NSWorkspace,
};
use objc2_foundation::{MainThreadMarker, NSPoint, NSRect, NSSize, NSString, NSURL};
use zeroize::Zeroizing;

use crate::ui::is_synthetic_event;

const CARD_WIDTH: f64 = 460.0;
const CARD_PADDING_X: f64 = 22.0;
const CARD_PADDING_TOP: f64 = 20.0;
const CARD_PADDING_BOTTOM: f64 = 18.0;
const CARD_CORNER_RADIUS: f64 = 14.0;
const CARD_WINDOW_LEVEL: isize = 26;
const FIELD_LABEL_HEIGHT: f64 = 17.0;
const FIELD_INPUT_HEIGHT: f64 = 28.0;
const FIELD_LABEL_GAP: f64 = 4.0;
const FIELD_ROW_GAP: f64 = 12.0;
const URL_ROW_HEIGHT: f64 = 22.0;
const ERROR_LABEL_HEIGHT: f64 = 18.0;
const FOOTER_HEIGHT: f64 = 32.0;
const SAVE_BTN_WIDTH: f64 = 84.0;
const DECLINE_BTN_WIDTH: f64 = 86.0;
const BTN_GAP: f64 = 10.0;
/// Tiny non-zero starting alpha when ordering the newly created panel on-screen (while empty
/// and non-key) so WindowServer and `SCShareableContent(..., onScreenWindowsOnly: true)`
/// immediately see and exclude its `CGWindowID` before the panel becomes visible or focusable.
const PRE_EXCLUSION_ALPHA: f64 = 0.01;
const POLL_SLICE: Duration = Duration::from_millis(50);

/// Registry of currently allocated secret-prompt `CGWindowID`s included in
/// [`crate::overlay::daemon_owned_window_ids`] for ScreenCaptureKit `SCContentFilter` exclusion.
static SECRET_PROMPT_WINDOW_IDS: OnceLock<Mutex<Vec<u32>>> = OnceLock::new();

static NEXT_PROMPT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Return all currently active secret-prompt `CGWindowID`s (sorted, deduplicated).
#[must_use]
pub fn secret_prompt_window_ids() -> Vec<u32> {
    let lock = SECRET_PROMPT_WINDOW_IDS.get_or_init(|| Mutex::new(Vec::new()));
    lock.lock().map(|g| g.clone()).unwrap_or_default()
}

pub(crate) fn register_secret_prompt_window_id(wid: u32) {
    if wid == 0 {
        return;
    }
    let lock = SECRET_PROMPT_WINDOW_IDS.get_or_init(|| Mutex::new(Vec::new()));
    let changed = if let Ok(mut guard) = lock.lock() {
        if guard.contains(&wid) {
            false
        } else {
            guard.push(wid);
            guard.sort_unstable();
            guard.dedup();
            true
        }
    } else {
        false
    };
    if changed {
        crate::capture::invalidate_shareable_content_cache();
    }
}

pub(crate) fn unregister_secret_prompt_window_id(wid: u32) {
    if wid == 0 {
        return;
    }
    let lock = SECRET_PROMPT_WINDOW_IDS.get_or_init(|| Mutex::new(Vec::new()));
    let changed = if let Ok(mut guard) = lock.lock() {
        let before = guard.len();
        guard.retain(|&id| id != wid);
        guard.len() != before
    } else {
        false
    };
    if changed {
        crate::capture::invalidate_shareable_content_cache();
    }
}

/// First-writer-wins completion channel between the main-thread secret card and the waiting RPC
/// worker thread.
struct SecretPromptSignal {
    outcome: Mutex<Option<SecretPromptResult>>,
    cv: Condvar,
}

impl SecretPromptSignal {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn resolve(&self, result: SecretPromptResult) {
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(result);
            self.cv.notify_all();
        }
    }

    fn wait_for_result(
        &self,
        request_id: &str,
        timeout: Duration,
        cancel: &SecretPromptCancel,
    ) -> SecretPromptResult {
        let deadline = Instant::now() + timeout;
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(res) = guard.take() {
                return res;
            }
            if cancel.is_cancelled() {
                return SecretPromptResult::cancelled(request_id);
            }
            let now = Instant::now();
            if now >= deadline {
                return SecretPromptResult::timed_out(request_id);
            }
            let wait_for = deadline.saturating_duration_since(now).min(POLL_SLICE);
            guard = match self.cv.wait_timeout(guard, wait_for) {
                Ok((g, _)) => g,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
    }
}

/// Computed AppKit layout geometry (in points, bottom-left origin matching `NSView`) for the card.
#[derive(Debug, Clone, PartialEq)]
struct CardLayout {
    width: f64,
    height: f64,
    reason_height: f64,
    field_ys: Vec<f64>,
    url_y: Option<f64>,
    error_y: f64,
    footer_y: f64,
    reason_y: f64,
    agent_y: f64,
    badge_y: f64,
    title_y: f64,
}

fn estimate_reason_height(reason: &str) -> f64 {
    let content_width = CARD_WIDTH - CARD_PADDING_X * 2.0;
    // Approximate average character width (~6.6 pt at 12.5 pt SF Pro) for line-wrap sizing.
    let chars_per_line = (content_width / 6.6).floor().max(24.0) as usize;
    let mut lines: usize = 0;
    for raw_line in reason.lines() {
        let len = raw_line.chars().count();
        lines += (len.max(1)).div_ceil(chars_per_line);
    }
    let clamped_lines = lines.clamp(1, 5);
    (clamped_lines as f64) * 17.0 + 4.0
}

fn compute_card_layout(reason: &str, field_count: usize, has_url: bool) -> CardLayout {
    let fields = field_count.max(1);
    let reason_height = estimate_reason_height(reason);
    let title_height = 22.0;
    let badge_height = 16.0;
    let agent_height = 16.0;
    let header_gap = 10.0;
    let url_block = if has_url { URL_ROW_HEIGHT + 10.0 } else { 0.0 };
    let field_block_h = FIELD_LABEL_HEIGHT + FIELD_LABEL_GAP + FIELD_INPUT_HEIGHT;
    let fields_total_h =
        (fields as f64) * field_block_h + ((fields.saturating_sub(1)) as f64) * FIELD_ROW_GAP;

    let height = CARD_PADDING_TOP
        + title_height
        + 4.0
        + badge_height
        + 3.0
        + agent_height
        + header_gap
        + reason_height
        + 10.0
        + url_block
        + fields_total_h
        + 8.0
        + ERROR_LABEL_HEIGHT
        + 10.0
        + FOOTER_HEIGHT
        + CARD_PADDING_BOTTOM;

    // AppKit uses bottom-left Y coordinates: place elements from top down.
    let mut cursor_y = height - CARD_PADDING_TOP;
    cursor_y -= title_height;
    let title_y = cursor_y;

    cursor_y -= 4.0 + badge_height;
    let badge_y = cursor_y;

    cursor_y -= 3.0 + agent_height;
    let agent_y = cursor_y;

    cursor_y -= header_gap + reason_height;
    let reason_y = cursor_y;

    cursor_y -= 10.0;
    let url_y = if has_url {
        cursor_y -= URL_ROW_HEIGHT;
        let y = cursor_y;
        cursor_y -= 10.0;
        Some(y)
    } else {
        None
    };

    let mut field_ys = Vec::with_capacity(fields);
    for idx in 0..fields {
        cursor_y -= field_block_h;
        field_ys.push(cursor_y);
        if idx + 1 < fields {
            cursor_y -= FIELD_ROW_GAP;
        }
    }

    cursor_y -= 8.0 + ERROR_LABEL_HEIGHT;
    let error_y = cursor_y;

    let footer_y = CARD_PADDING_BOTTOM;

    CardLayout {
        width: CARD_WIDTH,
        height,
        reason_height,
        field_ys,
        url_y,
        error_y,
        footer_y,
        reason_y,
        agent_y,
        badge_y,
        title_y,
    }
}

fn format_url_button_title(url: &str) -> String {
    let clean = sanitize_text(url, 56);
    format!("Open {clean} ↗")
}

/// Validate submitted field values against `specs`.
///
/// Returns `Ok(SecretValues)` when all required fields are non-empty (omitting empty optional
/// fields), or `Err((index, message))` pointing at the first missing required field.
fn validate_submitted_fields(
    specs: &[SecretFieldSpec],
    raw_values: Vec<Zeroizing<String>>,
) -> Result<SecretValues, (usize, String)> {
    let mut values = SecretValues::new();
    for (idx, (spec, raw)) in specs.iter().zip(raw_values).enumerate() {
        if raw.is_empty() {
            if !spec.optional {
                return Err((idx, format!("Please enter \"{}\"", spec.label)));
            }
            continue;
        }
        values.insert(spec.name.clone(), raw.to_string());
    }
    Ok(values)
}

fn srgb_color(rgba: (f64, f64, f64, f64)) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(rgba.0, rgba.1, rgba.2, rgba.3)
}

define_class!(
    #[unsafe(super(NSPanel))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopSecretPromptPanel"]
    struct SecretPromptPanel;

    impl SecretPromptPanel {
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

        #[allow(non_snake_case)]
        #[unsafe(method(cancelOperation:))]
        fn cancel_operation(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            // Defer panel teardown onto the next main-queue turn so AppKit finishes dispatching
            // this method before `self` (`SecretPromptPanel`) is dropped.
            DispatchQueue::main().exec_async(|| {
                decline_active_prompt_on_main();
            });
        }

        #[allow(non_snake_case)]
        #[unsafe(method(performKeyEquivalent:))]
        fn perform_key_equivalent(&self, event: &NSEvent) -> bool {
            if is_synthetic_event(event) {
                return false.into();
            }
            let flags = event.modifierFlags();
            let relevant = flags.intersection(
                NSEventModifierFlags::Command
                    | NSEventModifierFlags::Control
                    | NSEventModifierFlags::Option
                    | NSEventModifierFlags::Shift,
            );
            // Esc always declines the card (deferred so `self` stays alive through return).
            if event.keyCode() == 53 && relevant.is_empty() {
                DispatchQueue::main().exec_async(|| {
                    decline_active_prompt_on_main();
                });
                return true.into();
            }
            // In an LSUIElement accessory daemon there is no standard Edit menu, so route
            // Cmd+V / Cmd+A / Cmd+Z / Cmd+Shift+Z to the active NSSecureTextField field editor
            // and Cmd+W to decline. (Copy/Cut stay disabled by NSSecureTextField itself.)
            if relevant.contains(NSEventModifierFlags::Command)
                && !relevant.contains(NSEventModifierFlags::Control)
                && !relevant.contains(NSEventModifierFlags::Option)
                && let Some(chars) = event.charactersIgnoringModifiers()
            {
                let key = chars.to_string().to_ascii_lowercase();
                let shift = relevant.contains(NSEventModifierFlags::Shift);
                if let Some(mtm) = MainThreadMarker::new() {
                    let app = NSApplication::sharedApplication(mtm);
                    match (key.as_str(), shift) {
                        ("w", false) => {
                            DispatchQueue::main().exec_async(|| {
                                decline_active_prompt_on_main();
                            });
                            return true.into();
                        }
                        ("v", false) => {
                            // SAFETY: `paste:` is a standard NSResponder action routed to the
                            // active field editor on the main thread.
                            let _ = unsafe { app.sendAction_to_from(sel!(paste:), None, None) };
                            return true.into();
                        }
                        ("a", false) => {
                            // SAFETY: `selectAll:` is a standard NSResponder action.
                            let _ = unsafe { app.sendAction_to_from(sel!(selectAll:), None, None) };
                            return true.into();
                        }
                        ("z", false) => {
                            // SAFETY: `undo:` is a standard NSResponder action.
                            let _ = unsafe { app.sendAction_to_from(sel!(undo:), None, None) };
                            return true.into();
                        }
                        ("z", true) => {
                            // SAFETY: `redo:` is a standard NSResponder action.
                            let _ = unsafe { app.sendAction_to_from(sel!(redo:), None, None) };
                            return true.into();
                        }
                        _ => {}
                    }
                }
            }
            // SAFETY: Delegate all other key equivalents to `NSPanel`'s superclass implementation.
            let handled: bool = unsafe { msg_send![super(self), performKeyEquivalent: event] };
            handled
        }
    }
);

impl SecretPromptPanel {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let style = NSWindowStyleMask::Borderless;
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: `initWithContentRect:styleMask:backing:defer:` is the designated `NSWindow` /
        // `NSPanel` initializer on a freshly allocated `SecretPromptPanel`. `defer: false` ensures
        // WindowServer allocates a real non-zero `windowNumber` immediately so we can register it
        // in `SCContentFilter` exclusions before revealing the panel.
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
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "AgentDesktopSecretCardChromeView"]
    struct SecretCardChromeView;

    impl SecretCardChromeView {
        #[allow(non_snake_case)]
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty_rect: NSRect) {
            let bounds = self.bounds();
            let path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                bounds,
                CARD_CORNER_RADIUS,
                CARD_CORNER_RADIUS,
            );
            // Calibrated smoked dark frosted-glass backing over NSVisualEffectView.
            srgb_color((0.08, 0.09, 0.12, 0.72)).setFill();
            path.fill();

            let inset = NSRect::new(
                NSPoint::new(bounds.origin.x + 0.5, bounds.origin.y + 0.5),
                NSSize::new(
                    (bounds.size.width - 1.0).max(0.0),
                    (bounds.size.height - 1.0).max(0.0),
                ),
            );
            let border = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                inset,
                CARD_CORNER_RADIUS - 0.5,
                CARD_CORNER_RADIUS - 0.5,
            );
            border.setLineWidth(1.0);
            srgb_color((1.0, 1.0, 1.0, 0.16)).setStroke();
            border.stroke();
        }
    }
);

impl SecretCardChromeView {
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: `initWithFrame:` is the designated `NSView` initializer.
        unsafe { msg_send![super(this), initWithFrame: frame] }
    }
}

struct SecretPromptTargetIvars {
    seq: u64,
    validated_url: Option<String>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[name = "AgentDesktopSecretPromptTarget"]
    #[ivars = SecretPromptTargetIvars]
    struct SecretPromptTarget;

    impl SecretPromptTarget {
        #[allow(non_snake_case)]
        #[unsafe(method(onSaveClicked:))]
        fn on_save_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            // Defer teardown onto the next main-queue turn so `NSControl`'s unretained target
            // (`self`) stays alive until Objective-C action dispatch returns.
            let seq = self.ivars().seq;
            DispatchQueue::main().exec_async(move || {
                submit_active_prompt_on_main(seq);
            });
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onFieldReturn:))]
        fn on_field_return(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            let seq = self.ivars().seq;
            DispatchQueue::main().exec_async(move || {
                submit_active_prompt_on_main(seq);
            });
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onDeclineClicked:))]
        fn on_decline_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            let seq = self.ivars().seq;
            DispatchQueue::main().exec_async(move || {
                dismiss_active_prompt_on_main(Some(seq), DismissKind::Declined);
            });
        }

        #[allow(non_snake_case)]
        #[unsafe(method(onOpenUrlClicked:))]
        fn on_open_url_clicked(&self, _sender: Option<&AnyObject>) {
            if is_current_event_synthetic() {
                return;
            }
            if let Some(raw) = &self.ivars().validated_url
                && let Ok(valid) = validate_open_url(raw)
                && let Some(ns_url) = NSURL::URLWithString(&NSString::from_str(valid))
            {
                let _ = NSWorkspace::sharedWorkspace().openURL(&ns_url);
            }
        }
    }
);

impl SecretPromptTarget {
    fn new(seq: u64, validated_url: Option<String>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(SecretPromptTargetIvars { seq, validated_url });
        // SAFETY: Standard `NSObject` `init` on a freshly allocated instance.
        unsafe { msg_send![super(this), init] }
    }
}

fn is_current_event_synthetic() -> bool {
    MainThreadMarker::new()
        .and_then(|mtm| NSApplication::sharedApplication(mtm).currentEvent())
        .is_some_and(|ev| is_synthetic_event(&ev))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DismissKind {
    Declined,
    Cancelled,
    TimedOut,
}

struct ActiveSecretCardUi {
    seq: u64,
    request_id: String,
    panel: Retained<SecretPromptPanel>,
    window_id: u32,
    fields: Vec<(SecretFieldSpec, Retained<NSSecureTextField>)>,
    error_label: Retained<NSTextField>,
    /// Retained explicitly because `NSControl.target` is unretained/weak in AppKit.
    _target: Retained<SecretPromptTarget>,
    previous_app: Option<Retained<NSRunningApplication>>,
    signal: Arc<SecretPromptSignal>,
}

impl ActiveSecretCardUi {
    /// Scrub every `NSSecureTextField` buffer immediately so entered bytes never linger in AppKit.
    fn clear_all_inputs(&self) {
        let empty = NSString::new();
        for (_, field) in &self.fields {
            field.setStringValue(&empty);
        }
    }

    fn teardown(self) {
        let should_restore_focus = self.panel.isKeyWindow()
            || MainThreadMarker::new()
                .is_some_and(|mtm| NSApplication::sharedApplication(mtm).isActive());
        self.clear_all_inputs();
        self.panel.orderOut(None);
        unregister_secret_prompt_window_id(self.window_id);
        if should_restore_focus
            && let Some(prev) = self.previous_app
            && !prev.isTerminated()
        {
            #[allow(deprecated)]
            let _ = prev.activateWithOptions(NSApplicationActivationOptions::empty());
        }
    }
}

thread_local! {
    static ACTIVE_SECRET_CARD: RefCell<Option<ActiveSecretCardUi>> = const { RefCell::new(None) };
}

fn card_frame_on_main(mtm: MainThreadMarker, width: f64, height: f64) -> NSRect {
    let visible = NSScreen::mainScreen(mtm)
        .map(|s| s.visibleFrame())
        .unwrap_or(NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(1440.0, 900.0),
        ));
    let x = visible.origin.x + ((visible.size.width - width) * 0.5).max(16.0);
    // Slightly above vertical center (Spotlight/Raycast placement).
    let y = visible.origin.y + ((visible.size.height - height) * 0.58).max(24.0);
    NSRect::new(NSPoint::new(x, y), NSSize::new(width, height))
}

fn create_hidden_card_on_main(
    mtm: MainThreadMarker,
    seq: u64,
    params: &RequestSecretPromptParams,
    signal: Arc<SecretPromptSignal>,
) -> u32 {
    // Clean up any stale card first (defensive).
    dismiss_active_prompt_on_main(None, DismissKind::Cancelled);

    let effective_fields = params.effective_fields();
    let validated_url = params
        .url
        .as_deref()
        .and_then(|u| validate_open_url(u).ok())
        .map(str::to_string);
    let reason_clean = sanitize_text(params.reason.trim(), 512);
    let layout = compute_card_layout(
        &reason_clean,
        effective_fields.len(),
        validated_url.is_some(),
    );
    let frame = card_frame_on_main(mtm, layout.width, layout.height);

    let panel = SecretPromptPanel::new(mtm, frame);
    // Belt-and-suspenders OS-level capture protection BEFORE showing the panel.
    panel.setSharingType(NSWindowSharingType::None);
    panel.setLevel(CARD_WINDOW_LEVEL);
    panel.setFloatingPanel(true);
    panel.setHidesOnDeactivate(false);
    panel.setOpaque(false);
    panel.setBackgroundColor(Some(&NSColor::clearColor()));
    panel.setHasShadow(true);
    panel.setMovableByWindowBackground(true);
    panel.setCollectionBehavior(
        NSWindowCollectionBehavior::MoveToActiveSpace
            | NSWindowCollectionBehavior::FullScreenAuxiliary,
    );
    // Order the empty, non-key panel on-screen at tiny non-zero alpha (with
    // NSWindowSharingType::None already set) so macOS WindowServer and
    // `SCShareableContent(..., onScreenWindowsOnly: true)` immediately see and exclude its
    // `CGWindowID` during Phase 2 before the panel becomes visible or focusable.
    panel.setAlphaValue(PRE_EXCLUSION_ALPHA);

    // SAFETY: `NSAppearanceNameDarkAqua` is a valid constant AppKit appearance name.
    let dark_name = unsafe { NSAppearanceNameDarkAqua };
    if let Some(dark) = NSAppearance::appearanceNamed(dark_name) {
        panel.setAppearance(Some(&dark));
    }

    let content_rect = NSRect::new(
        NSPoint::new(0.0, 0.0),
        NSSize::new(layout.width, layout.height),
    );
    let effect_view =
        NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), content_rect);
    effect_view.setMaterial(NSVisualEffectMaterial::HUDWindow);
    effect_view.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
    effect_view.setState(NSVisualEffectState::Active);
    effect_view.setWantsLayer(true);
    panel.setContentView(Some(&effect_view));

    // SAFETY: `setWantsLayer(true)` ensures `effect_view` has a backing `CALayer` on the main
    // thread; `layer`, `setCornerRadius:`, and `setMasksToBounds:` are standard selectors.
    unsafe {
        let layer: Option<Retained<AnyObject>> = msg_send![&effect_view, layer];
        if let Some(layer) = layer {
            let _: () = msg_send![&layer, setCornerRadius: CARD_CORNER_RADIUS];
            let _: () = msg_send![&layer, setMasksToBounds: true];
        }
    }

    let chrome = SecretCardChromeView::new(mtm, content_rect);
    effect_view.addSubview(&chrome);

    let target = SecretPromptTarget::new(seq, validated_url.clone());
    let target_obj: &AnyObject = &target;
    let inner_w = layout.width - CARD_PADDING_X * 2.0;

    // Header: lock + title.
    let title_str = format!("🔒  {}", sanitize_text(params.label.trim(), 120));
    let title_label = NSTextField::labelWithString(&NSString::from_str(&title_str), mtm);
    // SAFETY: `NSFontWeightSemibold` is a valid AppKit font weight constant.
    title_label.setFont(Some(&NSFont::systemFontOfSize_weight(15.0, unsafe {
        NSFontWeightSemibold
    })));
    title_label.setTextColor(Some(&srgb_color((0.96, 0.97, 0.99, 1.0))));
    title_label.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    title_label.setMaximumNumberOfLines(1);
    title_label.setFrame(NSRect::new(
        NSPoint::new(CARD_PADDING_X, layout.title_y),
        NSSize::new(inner_w, 22.0),
    ));
    chrome.addSubview(&title_label);

    // Security badge.
    let badge_label = NSTextField::labelWithString(
        &NSString::from_str("Secret entry · Hidden from screen capture · Never logged"),
        mtm,
    );
    // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
    badge_label.setFont(Some(&NSFont::systemFontOfSize_weight(11.0, unsafe {
        NSFontWeightMedium
    })));
    badge_label.setTextColor(Some(&srgb_color((0.42, 0.85, 0.66, 0.95))));
    badge_label.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    badge_label.setMaximumNumberOfLines(1);
    badge_label.setFrame(NSRect::new(
        NSPoint::new(CARD_PADDING_X, layout.badge_y),
        NSSize::new(inner_w, 16.0),
    ));
    chrome.addSubview(&badge_label);

    // Requesting agent subtitle.
    let agent_str = format!("Requested by {}", sanitize_text(params.agent_id.trim(), 96));
    let agent_label = NSTextField::labelWithString(&NSString::from_str(&agent_str), mtm);
    // SAFETY: `NSFontWeightRegular` is a valid AppKit font weight constant.
    agent_label.setFont(Some(&NSFont::systemFontOfSize_weight(11.5, unsafe {
        NSFontWeightRegular
    })));
    agent_label.setTextColor(Some(&srgb_color((0.68, 0.72, 0.80, 0.92))));
    agent_label.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    agent_label.setMaximumNumberOfLines(1);
    agent_label.setFrame(NSRect::new(
        NSPoint::new(CARD_PADDING_X, layout.agent_y),
        NSSize::new(inner_w, 16.0),
    ));
    chrome.addSubview(&agent_label);

    // Reason text (wrapped).
    let reason_label =
        NSTextField::wrappingLabelWithString(&NSString::from_str(&reason_clean), mtm);
    // SAFETY: `NSFontWeightRegular` is a valid AppKit font weight constant.
    reason_label.setFont(Some(&NSFont::systemFontOfSize_weight(12.5, unsafe {
        NSFontWeightRegular
    })));
    reason_label.setTextColor(Some(&srgb_color((0.86, 0.89, 0.94, 0.96))));
    reason_label.setMaximumNumberOfLines(5);
    reason_label.setFrame(NSRect::new(
        NSPoint::new(CARD_PADDING_X, layout.reason_y),
        NSSize::new(inner_w, layout.reason_height),
    ));
    chrome.addSubview(&reason_label);

    // Optional clickable validated http(s) URL button.
    if let (Some(url_y), Some(valid_url)) = (layout.url_y, validated_url.as_deref()) {
        let title = NSString::from_str(&format_url_button_title(valid_url));
        // SAFETY: `onOpenUrlClicked:` is implemented on `SecretPromptTarget`, which is retained in
        // `ActiveSecretCardUi._target` for the entire lifetime of the panel.
        let url_btn = unsafe {
            NSButton::buttonWithTitle_target_action(
                &title,
                Some(target_obj),
                Some(sel!(onOpenUrlClicked:)),
                mtm,
            )
        };
        url_btn.setBordered(false);
        url_btn.setAlignment(NSTextAlignment::Left);
        url_btn.setContentTintColor(Some(&srgb_color((0.46, 0.74, 1.0, 1.0))));
        // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
        url_btn.setFont(Some(&NSFont::systemFontOfSize_weight(12.0, unsafe {
            NSFontWeightMedium
        })));
        url_btn.setToolTip(Some(&NSString::from_str(valid_url)));
        url_btn.setFrame(NSRect::new(
            NSPoint::new(CARD_PADDING_X, url_y),
            NSSize::new(inner_w, URL_ROW_HEIGHT),
        ));
        chrome.addSubview(&url_btn);
    }

    // Masked single-line NSSecureTextField rows.
    let mut fields_ui: Vec<(SecretFieldSpec, Retained<NSSecureTextField>)> =
        Vec::with_capacity(effective_fields.len());
    for (spec, &row_y) in effective_fields.iter().zip(layout.field_ys.iter()) {
        let caption_text = if spec.optional {
            format!("{} (optional)", sanitize_text(&spec.label, 96))
        } else {
            sanitize_text(&spec.label, 96)
        };
        let caption = NSTextField::labelWithString(&NSString::from_str(&caption_text), mtm);
        // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
        caption.setFont(Some(&NSFont::systemFontOfSize_weight(12.0, unsafe {
            NSFontWeightMedium
        })));
        caption.setTextColor(Some(&srgb_color((0.88, 0.90, 0.95, 0.96))));
        caption.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
        caption.setMaximumNumberOfLines(1);
        caption.setFrame(NSRect::new(
            NSPoint::new(CARD_PADDING_X, row_y + FIELD_INPUT_HEIGHT + FIELD_LABEL_GAP),
            NSSize::new(inner_w, FIELD_LABEL_HEIGHT),
        ));
        chrome.addSubview(&caption);

        let input_frame = NSRect::new(
            NSPoint::new(CARD_PADDING_X, row_y),
            NSSize::new(inner_w, FIELD_INPUT_HEIGHT),
        );
        let secure_field =
            NSSecureTextField::initWithFrame(NSSecureTextField::alloc(mtm), input_frame);
        secure_field.setBezeled(true);
        secure_field.setBezelStyle(NSTextFieldBezelStyle::RoundedBezel);
        secure_field.setDrawsBackground(true);
        secure_field.setBackgroundColor(Some(&srgb_color((0.14, 0.16, 0.21, 0.94))));
        secure_field.setTextColor(Some(&srgb_color((0.97, 0.98, 1.0, 1.0))));
        // SAFETY: `NSFontWeightRegular` is a valid AppKit font weight constant.
        secure_field.setFont(Some(&NSFont::systemFontOfSize_weight(13.0, unsafe {
            NSFontWeightRegular
        })));
        secure_field.setUsesSingleLineMode(true);
        secure_field.setPlaceholderString(Some(&NSString::from_str(if spec.optional {
            "Optional"
        } else {
            "Enter secret…"
        })));
        // SAFETY: `onFieldReturn:` is implemented on `SecretPromptTarget`, retained in
        // `ActiveSecretCardUi._target` for the lifetime of the panel.
        unsafe {
            secure_field.setTarget(Some(target_obj));
            secure_field.setAction(Some(sel!(onFieldReturn:)));
        }
        chrome.addSubview(&secure_field);
        fields_ui.push((spec.clone(), secure_field));
    }

    // Wire Tab / Shift-Tab key-view loop across all secret fields.
    if fields_ui.len() > 1 {
        for i in 0..fields_ui.len() {
            let next_idx = (i + 1) % fields_ui.len();
            let current: &NSView = &fields_ui[i].1;
            let next: &NSView = &fields_ui[next_idx].1;
            // SAFETY: Both views are valid subviews of the same panel on the main thread.
            unsafe {
                current.setNextKeyView(Some(next));
            }
        }
    }

    // Inline validation error label (initially empty).
    let error_label = NSTextField::labelWithString(&NSString::new(), mtm);
    // SAFETY: `NSFontWeightMedium` is a valid AppKit font weight constant.
    error_label.setFont(Some(&NSFont::systemFontOfSize_weight(11.5, unsafe {
        NSFontWeightMedium
    })));
    error_label.setTextColor(Some(&srgb_color((1.0, 0.56, 0.44, 0.98))));
    error_label.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    error_label.setMaximumNumberOfLines(1);
    error_label.setFrame(NSRect::new(
        NSPoint::new(CARD_PADDING_X, layout.error_y),
        NSSize::new(inner_w, ERROR_LABEL_HEIGHT),
    ));
    chrome.addSubview(&error_label);

    // Footer hint + Decline / Save buttons.
    let hint_w = (inner_w - SAVE_BTN_WIDTH - DECLINE_BTN_WIDTH - BTN_GAP - 12.0).max(120.0);
    let hint_label =
        NSTextField::labelWithString(&NSString::from_str("Esc to decline · Return to save"), mtm);
    // SAFETY: `NSFontWeightRegular` is a valid AppKit font weight constant.
    hint_label.setFont(Some(&NSFont::systemFontOfSize_weight(11.0, unsafe {
        NSFontWeightRegular
    })));
    hint_label.setTextColor(Some(&srgb_color((0.60, 0.64, 0.72, 0.90))));
    hint_label.setFrame(NSRect::new(
        NSPoint::new(CARD_PADDING_X, layout.footer_y + 7.0),
        NSSize::new(hint_w, 16.0),
    ));
    chrome.addSubview(&hint_label);

    let save_x = layout.width - CARD_PADDING_X - SAVE_BTN_WIDTH;
    let decline_x = save_x - BTN_GAP - DECLINE_BTN_WIDTH;

    // SAFETY: `onDeclineClicked:` is implemented on `SecretPromptTarget`, retained for panel life.
    let decline_btn = unsafe {
        NSButton::buttonWithTitle_target_action(
            &NSString::from_str("Decline"),
            Some(target_obj),
            Some(sel!(onDeclineClicked:)),
            mtm,
        )
    };
    decline_btn.setBezelStyle(NSBezelStyle::Push);
    decline_btn.setKeyEquivalent(&NSString::from_str("\u{1b}"));
    decline_btn.setFrame(NSRect::new(
        NSPoint::new(decline_x, layout.footer_y + 2.0),
        NSSize::new(DECLINE_BTN_WIDTH, 28.0),
    ));
    chrome.addSubview(&decline_btn);

    // SAFETY: `onSaveClicked:` is implemented on `SecretPromptTarget`, retained for panel life.
    let save_btn = unsafe {
        NSButton::buttonWithTitle_target_action(
            &NSString::from_str("Save"),
            Some(target_obj),
            Some(sel!(onSaveClicked:)),
            mtm,
        )
    };
    save_btn.setBezelStyle(NSBezelStyle::Push);
    save_btn.setKeyEquivalent(&NSString::from_str("\r"));
    save_btn.setFrame(NSRect::new(
        NSPoint::new(save_x, layout.footer_y + 2.0),
        NSSize::new(SAVE_BTN_WIDTH, 28.0),
    ));
    chrome.addSubview(&save_btn);

    // Order the empty panel on-screen (without activating/focusing) at PRE_EXCLUSION_ALPHA so
    // `SCShareableContent(..., onScreenWindowsOnly: true)` immediately discovers and excludes its
    // CGWindowID before the card is revealed to the user for typing.
    panel.orderFrontRegardless();
    let wid = u32::try_from(panel.windowNumber()).unwrap_or(0);
    register_secret_prompt_window_id(wid);

    let previous_app = NSWorkspace::sharedWorkspace().frontmostApplication();

    ACTIVE_SECRET_CARD.with(|slot| {
        *slot.borrow_mut() = Some(ActiveSecretCardUi {
            seq,
            request_id: params.request_id.trim().to_string(),
            panel,
            window_id: wid,
            fields: fields_ui,
            error_label,
            _target: target,
            previous_app,
            signal,
        });
    });

    wid
}

fn reveal_card_on_main(mtm: MainThreadMarker, seq: u64) -> Option<u32> {
    ACTIVE_SECRET_CARD.with(|slot| {
        let mut guard = slot.borrow_mut();
        let active = guard.as_mut()?;
        if active.seq != seq {
            return None;
        }
        active.panel.setAlphaValue(1.0);
        let app = NSApplication::sharedApplication(mtm);
        #[allow(deprecated)]
        app.activateIgnoringOtherApps(true);
        active.panel.makeKeyAndOrderFront(None);

        // Re-check windowNumber after ordering front in case WindowServer assigned/updated it.
        let post_wid = u32::try_from(active.panel.windowNumber()).unwrap_or(0);
        if post_wid != 0 && post_wid != active.window_id {
            unregister_secret_prompt_window_id(active.window_id);
            register_secret_prompt_window_id(post_wid);
            active.window_id = post_wid;
        }

        if let Some((_, first_field)) = active.fields.first() {
            let _ = active.panel.makeFirstResponder(Some(first_field));
        }
        Some(active.window_id)
    })
}

fn submit_active_prompt_on_main(seq: u64) {
    let completed = ACTIVE_SECRET_CARD.with(|slot| {
        let mut guard = slot.borrow_mut();
        let active = guard.as_mut()?;
        if active.seq != seq {
            return None;
        }

        let specs: Vec<SecretFieldSpec> = active.fields.iter().map(|(s, _)| s.clone()).collect();
        let raw_values: Vec<Zeroizing<String>> = active
            .fields
            .iter()
            .map(|(_, field)| Zeroizing::new(field.stringValue().to_string()))
            .collect();

        match validate_submitted_fields(&specs, raw_values) {
            Ok(values) => {
                // Immediately scrub AppKit NSSecureTextField buffers before tearing down.
                active.clear_all_inputs();
                let ui = guard.take().expect("checked above");
                Some((ui, values))
            }
            Err((bad_idx, msg)) => {
                active.error_label.setStringValue(&NSString::from_str(&msg));
                if let Some((_, field)) = active.fields.get(bad_idx) {
                    let _ = active.panel.makeFirstResponder(Some(field));
                }
                None
            }
        }
    });

    if let Some((ui, values)) = completed {
        let req_id = ui.request_id.clone();
        let signal = Arc::clone(&ui.signal);
        ui.teardown();
        signal.resolve(SecretPromptResult::saved(req_id, values));
    }
}

fn decline_active_prompt_on_main() {
    dismiss_active_prompt_on_main(None, DismissKind::Declined);
}

fn dismiss_active_prompt_on_main(expected_seq: Option<u64>, kind: DismissKind) {
    let taken = ACTIVE_SECRET_CARD.with(|slot| {
        let mut guard = slot.borrow_mut();
        let matches = match (expected_seq, guard.as_ref()) {
            (Some(seq), Some(active)) => active.seq == seq,
            (None, Some(_)) => true,
            (_, None) => false,
        };
        if matches { guard.take() } else { None }
    });

    if let Some(ui) = taken {
        let req_id = ui.request_id.clone();
        let signal = Arc::clone(&ui.signal);
        ui.teardown();
        let result = match kind {
            DismissKind::Declined => SecretPromptResult::declined(req_id),
            DismissKind::Cancelled => SecretPromptResult::cancelled(req_id),
            DismissKind::TimedOut => SecretPromptResult::timed_out(req_id),
        };
        signal.resolve(result);
    }
}

/// Immediately dismiss any open secret prompt card on the AppKit main thread (daemon shutdown).
pub(crate) fn dismiss_secret_prompt_on_main() {
    dismiss_active_prompt_on_main(None, DismissKind::Cancelled);
}

/// Present the native frosted-glass macOS secret card on the AppKit main thread and wait for
/// Save, Decline, remote cancel, or `timeout`.
///
/// Invokes `refresh_exclusions` once the panel's `CGWindowID` is registered (BEFORE making the
/// panel visible) and again if WindowServer updates the window ID or after dismissal.
pub fn prompt_secret_on_ui(
    params: &RequestSecretPromptParams,
    timeout: Duration,
    cancel: Arc<SecretPromptCancel>,
    refresh_exclusions: impl Fn() + Send + Sync + 'static,
) -> Result<SecretPromptResult, RpcError> {
    let request_id = params.request_id.trim().to_string();
    if cancel.is_cancelled() {
        return Ok(SecretPromptResult::cancelled(request_id));
    }

    let seq = NEXT_PROMPT_SEQ.fetch_add(1, Ordering::Relaxed);
    let signal = Arc::new(SecretPromptSignal::new());
    let refresh = Arc::new(refresh_exclusions);

    // Wire remote cancel / UDS disconnect / daemon shutdown directly to main-thread dismissal.
    let cancel_signal = Arc::clone(&signal);
    let cancel_req_id = request_id.clone();
    cancel.set_on_cancel(move || {
        cancel_signal.resolve(SecretPromptResult::cancelled(cancel_req_id));
        DispatchQueue::main().exec_async(move || {
            dismiss_active_prompt_on_main(Some(seq), DismissKind::Cancelled);
        });
    });

    // Phase 1: Create hidden (alpha = 0.0, NSWindowSharingType::None) panel & register CGWindowID.
    let (created_tx, created_rx) = mpsc::sync_channel::<Result<u32, ()>>(1);
    let params_owned = params.clone();
    let main_signal = Arc::clone(&signal);
    DispatchQueue::main().exec_async(move || {
        let Some(mtm) = MainThreadMarker::new() else {
            let _ = created_tx.send(Err(()));
            return;
        };
        let wid = create_hidden_card_on_main(mtm, seq, &params_owned, main_signal);
        let _ = created_tx.send(Ok(wid));
    });

    match created_rx.recv_timeout(Duration::from_secs(3)) {
        Ok(Ok(_wid)) => {}
        Ok(Err(())) | Err(_) => {
            DispatchQueue::main().exec_async(move || {
                dismiss_active_prompt_on_main(Some(seq), DismissKind::Cancelled);
            });
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                "macOS AppKit main thread did not respond to create secret prompt panel",
                "Ensure desktopd is running in GUI mode (without --headless).",
            ));
        }
    }

    // Phase 2: Refresh active SCStream SCContentFilter exclusions BEFORE revealing the panel.
    refresh();

    if cancel.is_cancelled() {
        DispatchQueue::main().exec_async(move || {
            dismiss_active_prompt_on_main(Some(seq), DismissKind::Cancelled);
        });
        return Ok(SecretPromptResult::cancelled(request_id));
    }

    // Phase 3: Reveal panel and focus first NSSecureTextField, then unconditionally re-verify
    // live SCStream exclusions (fast no-op when Phase 2 already excluded the exact window ID).
    let (reveal_tx, reveal_rx) = mpsc::sync_channel::<bool>(1);
    DispatchQueue::main().exec_async(move || {
        let revealed = MainThreadMarker::new()
            .and_then(|mtm| reveal_card_on_main(mtm, seq))
            .is_some();
        let _ = reveal_tx.send(revealed);
    });
    let _ = reveal_rx.recv_timeout(Duration::from_secs(1));
    refresh();

    // Phase 4: Wait for Save / Decline / Cancel / Timeout.
    let result = signal.wait_for_result(&request_id, timeout, &cancel);

    // Ensure panel is torn down & fields cleared even on timeout/cancel (fast no-op if already closed).
    let kind = match result.status {
        desktop_proto::SecretPromptStatus::TimedOut => DismissKind::TimedOut,
        desktop_proto::SecretPromptStatus::Cancelled => DismissKind::Cancelled,
        desktop_proto::SecretPromptStatus::Declined | desktop_proto::SecretPromptStatus::Saved => {
            DismissKind::Declined
        }
    };
    let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
    DispatchQueue::main().exec_async(move || {
        dismiss_active_prompt_on_main(Some(seq), kind);
        let _ = done_tx.send(());
    });
    let _ = done_rx.recv_timeout(Duration::from_millis(500));
    refresh();

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use desktop_proto::SecretPromptStatus;

    #[test]
    fn secret_prompt_window_ids_merge_into_daemon_owned_window_ids() {
        let test_wid = 777_123;
        unregister_secret_prompt_window_id(test_wid);
        assert!(!crate::overlay::daemon_owned_window_ids().contains(&test_wid));

        register_secret_prompt_window_id(test_wid);
        assert!(secret_prompt_window_ids().contains(&test_wid));
        assert!(crate::overlay::daemon_owned_window_ids().contains(&test_wid));

        // Duplicate registration is deduplicated and zero is ignored.
        register_secret_prompt_window_id(test_wid);
        register_secret_prompt_window_id(0);
        assert_eq!(
            secret_prompt_window_ids()
                .iter()
                .filter(|&&id| id == test_wid)
                .count(),
            1
        );
        assert!(!secret_prompt_window_ids().contains(&0));

        unregister_secret_prompt_window_id(test_wid);
        assert!(!crate::overlay::daemon_owned_window_ids().contains(&test_wid));
    }

    #[test]
    fn card_layout_scales_cleanly_for_single_multi_field_and_url() {
        let single = compute_card_layout("Install plist", 1, false);
        let with_url = compute_card_layout("Install plist", 1, true);
        let multi = compute_card_layout("Authenticate to API", 4, true);

        assert_eq!(single.field_ys.len(), 1);
        assert!(single.url_y.is_none());
        assert!(with_url.url_y.is_some());
        assert!(with_url.height > single.height);
        assert_eq!(multi.field_ys.len(), 4);
        assert!(multi.height > with_url.height);

        // Ensure strict top-to-bottom non-overlapping vertical order in AppKit coordinates.
        assert!(multi.title_y > multi.badge_y);
        assert!(multi.badge_y > multi.agent_y);
        assert!(multi.agent_y > multi.reason_y);
        assert!(multi.reason_y > multi.url_y.unwrap());
        assert!(multi.url_y.unwrap() > multi.field_ys[0]);
        for pair in multi.field_ys.windows(2) {
            assert!(pair[0] > pair[1]);
        }
        assert!(*multi.field_ys.last().unwrap() > multi.error_y);
        assert!(multi.error_y > multi.footer_y);
    }

    #[test]
    fn validate_submitted_fields_enforces_required_and_omits_empty_optional() {
        let specs = vec![
            SecretFieldSpec {
                name: "token".into(),
                label: "API Token".into(),
                optional: false,
            },
            SecretFieldSpec {
                name: "org".into(),
                label: "Org Slug".into(),
                optional: true,
            },
        ];

        // Missing required field fails pointing at index 0.
        let err = validate_submitted_fields(
            &specs,
            vec![Zeroizing::new(String::new()), Zeroizing::new("acme".into())],
        )
        .unwrap_err();
        assert_eq!(err.0, 0);
        assert!(err.1.contains("API Token"));

        // Required present + optional blank succeeds and omits optional key.
        let ok = validate_submitted_fields(
            &specs,
            vec![
                Zeroizing::new("tok-secret-123".into()),
                Zeroizing::new(String::new()),
            ],
        )
        .unwrap();
        assert_eq!(ok.get("token"), Some("tok-secret-123"));
        assert_eq!(ok.get("org"), None);
        assert_eq!(ok.len(), 1);

        // Both present includes both keys.
        let both = validate_submitted_fields(
            &specs,
            vec![
                Zeroizing::new("tok-secret-123".into()),
                Zeroizing::new("acme".into()),
            ],
        )
        .unwrap();
        assert_eq!(both.get("token"), Some("tok-secret-123"));
        assert_eq!(both.get("org"), Some("acme"));
        assert_eq!(both.len(), 2);
    }

    #[test]
    fn signal_wakes_immediately_on_cancel_and_timeout() {
        let sig = Arc::new(SecretPromptSignal::new());
        let cancel = Arc::new(SecretPromptCancel::new());
        let c2 = Arc::clone(&cancel);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            c2.cancel();
        });
        let res = sig.wait_for_result("req-c", Duration::from_secs(5), &cancel);
        assert_eq!(res.status, SecretPromptStatus::Cancelled);

        let sig2 = SecretPromptSignal::new();
        let cancel2 = SecretPromptCancel::new();
        let res2 = sig2.wait_for_result("req-t", Duration::from_millis(30), &cancel2);
        assert_eq!(res2.status, SecretPromptStatus::TimedOut);
    }
}
