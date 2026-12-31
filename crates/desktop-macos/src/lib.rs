#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(target_os = "macos")]
mod ax;
#[cfg(target_os = "macos")]
mod capture;
#[cfg(target_os = "macos")]
mod ffi;
#[cfg(target_os = "macos")]
pub mod hud;
#[cfg(target_os = "macos")]
mod hud_markdown;
#[cfg(target_os = "macos")]
mod input;
#[cfg(target_os = "macos")]
mod overlay;
#[cfg(target_os = "macos")]
mod power;
#[cfg(target_os = "macos")]
mod secret_prompt;
#[cfg(target_os = "macos")]
mod stream;
#[cfg(target_os = "macos")]
mod subprocess;
#[cfg(target_os = "macos")]
mod ui;
#[cfg(target_os = "macos")]
mod windows;

#[cfg(target_os = "macos")]
mod macos_backend {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Weak};
    use std::time::Duration;

    use desktop_core::{
        ActionBatchGuard, AnnotateBox, EscKillSwitch, FastFindResult, LiveFrameSink,
        LiveStreamHandle, OccludingOverlay, PauseReason, PlatformBackend, RawFrame, RawScreenshot,
        ResolvedOverlayItem, ResolvedRef, SecretPromptCancel, StepExecInfo, Timestamp,
        VisualSample, VisualSource, YieldPause,
    };
    use desktop_proto::{
        AppInfo, ClickMode, DisplayInfo, ErrorCode, FindParams, FocusMode, ImageFormat, KeyCombo,
        Modifiers, MouseButton, PermissionsStatus, Point, ReadTextMode, ReadTextResult, Rect,
        RequestSecretPromptParams, RpcError, ScreenState, ScreenshotTarget, ScrollDirection,
        SecretPromptResult, Snapshot, SnapshotParams, TextMethod, WindowInfo,
    };
    use dispatch2::{DispatchQueue, DispatchQueueGlobalPriority, GlobalQueueIdentifier};

    use crate::{ax, capture, hud, input, overlay, power, secret_prompt, stream, ui, windows};

    pub use crate::ui::{UiHandle, run_main_loop};

    /// Native macOS implementation of [`PlatformBackend`].
    pub struct MacOsBackend {
        kill_switch: Arc<EscKillSwitch>,
        yield_pause: Arc<YieldPause>,
        stop_flag: Arc<AtomicBool>,
        pause_flag: Arc<AtomicBool>,
        refs: ax::AxRefStore,
        awake: power::DisplayAwakeGuard,
        stream: Arc<stream::WarmCaptureStream>,
        batch_focus: input::BatchFocusHandle,
        ui: Option<UiHandle>,
    }

    impl MacOsBackend {
        /// Create a backend wired to a running AppKit main-thread UI handle (daemon mode).
        #[must_use]
        pub fn with_ui(
            kill_switch: Arc<EscKillSwitch>,
            yield_pause: Arc<YieldPause>,
            ui: UiHandle,
        ) -> Self {
            let stop_flag = kill_switch.stop_flag();
            let pause_flag = yield_pause.paused_flag();
            let stream = Arc::new(stream::WarmCaptureStream::new());
            let weak_stream: Weak<stream::WarmCaptureStream> = Arc::downgrade(&stream);
            hud::set_exclusion_refresh_hook(move || {
                if let Some(stream) = weak_stream.upgrade() {
                    DispatchQueue::global_queue(GlobalQueueIdentifier::Priority(
                        DispatchQueueGlobalPriority::Default,
                    ))
                    .exec_async(move || {
                        capture::refresh_display_stream_exclusions(&stream);
                    });
                }
            });
            Self {
                kill_switch,
                yield_pause,
                stop_flag,
                pause_flag,
                refs: ax::AxRefStore::new(),
                awake: power::DisplayAwakeGuard::new(),
                stream,
                batch_focus: input::new_batch_focus_handle(),
                ui: Some(ui),
            }
        }

        /// Create a headless backend without an AppKit runloop (suitable for CLI doctor / live tests).
        #[must_use]
        pub fn headless() -> Self {
            let stop_flag = Arc::new(AtomicBool::new(false));
            let pause_flag = Arc::new(AtomicBool::new(false));
            let kill_switch = Arc::new(EscKillSwitch::new(
                Arc::clone(&stop_flag),
                Arc::new(AtomicBool::new(false)),
            ));
            let yield_pause = Arc::new(YieldPause::new(Arc::clone(&pause_flag)));
            Self {
                kill_switch,
                yield_pause,
                stop_flag,
                pause_flag,
                refs: ax::AxRefStore::new(),
                awake: power::DisplayAwakeGuard::new(),
                stream: Arc::new(stream::WarmCaptureStream::new()),
                batch_focus: input::new_batch_focus_handle(),
                ui: None,
            }
        }
    }

    impl PlatformBackend for MacOsBackend {
        fn os_name(&self) -> &'static str {
            "macos"
        }

        fn is_macos(&self) -> bool {
            true
        }

        fn host_name(&self) -> String {
            windows::local_host_name()
        }

        fn permissions(&self) -> PermissionsStatus {
            power::permissions()
        }

        fn request_permissions(&self) -> PermissionsStatus {
            power::request_permissions()
        }

        fn screen_state(&self) -> ScreenState {
            power::screen_state()
        }

        fn wake_display(&self) -> Result<bool, RpcError> {
            power::wake_display()
        }

        fn set_display_awake(&self, active: bool) {
            self.awake.set_active(active);
            self.stream.set_lease_active(active);
        }

        fn release_warm_stream(&self, immediate: bool) {
            if immediate {
                self.stream.stop_warm();
            } else {
                self.stream.schedule_warm_idle_stop();
            }
        }

        fn invalidate_caches(&self) {
            self.stream.mark_mutation();
            capture::invalidate_shareable_content_cache();
        }

        fn set_overlay(&self, text: Option<&str>) {
            if let Some(ui) = &self.ui {
                ui.set_overlay(text);
                capture::refresh_display_stream_exclusions(&self.stream);
            }
        }

        fn set_overlay_annotations(&self, items: &[ResolvedOverlayItem]) -> Result<(), RpcError> {
            if self.ui.is_some() {
                overlay::set_overlay_annotations(items)?;
                capture::refresh_display_stream_exclusions(&self.stream);
            }
            Ok(())
        }

        fn clear_overlay_annotations(&self) -> Result<(), RpcError> {
            if self.ui.is_some() {
                overlay::clear_overlay_annotations()?;
            }
            Ok(())
        }

        fn take_dismissed_overlay_ids(&self) -> Vec<String> {
            overlay::take_dismissed_overlay_ids()
        }

        fn set_external_excluded_windows(&self, window_ids: &[u32]) {
            if overlay::set_external_excluded_windows(window_ids) {
                capture::refresh_display_stream_exclusions(&self.stream);
            }
        }

        fn set_control_active(&self, active: bool) {
            self.kill_switch.set_control_active(active);
            if active {
                self.yield_pause.arm(input::current_cursor_point());
            } else {
                self.yield_pause.disarm();
            }
        }

        fn configure_yield_pause(&self, enabled: bool, deadband_px: f64) {
            self.yield_pause.configure(enabled, deadband_px);
        }

        fn is_paused(&self) -> bool {
            self.yield_pause.is_paused()
        }

        fn pause_reason(&self) -> Option<PauseReason> {
            self.yield_pause.pause_reason()
        }

        fn resume_control(&self) -> bool {
            self.yield_pause.resume(input::current_cursor_point())
        }

        fn set_overlay_paused(&self, paused: bool) {
            if let Some(ui) = &self.ui {
                ui.set_overlay_paused(paused);
            }
        }

        fn confirm_dialog(&self, title: &str, message: &str) -> Result<bool, RpcError> {
            if let Some(ui) = &self.ui {
                ui.confirm_dialog(title, message)
            } else {
                ui::confirm_dialog_fallback(title, message)
            }
        }

        fn confirm_step_nonblocking(
            &self,
            title: &str,
            message: &str,
            target_label: &str,
        ) -> Result<bool, RpcError> {
            if let Some(ui) = &self.ui {
                ui.confirm_step_nonblocking(title, message, target_label, || {
                    capture::refresh_display_stream_exclusions(&self.stream);
                })
            } else {
                let full_message = if target_label.is_empty() {
                    message.to_string()
                } else {
                    format!("{message}\n\nTarget: {target_label}")
                };
                ui::confirm_dialog_fallback(title, &full_message)
            }
        }

        fn prompt_secret(
            &self,
            params: &RequestSecretPromptParams,
            timeout: Duration,
            cancel: Arc<SecretPromptCancel>,
        ) -> Result<SecretPromptResult, RpcError> {
            if self.ui.is_none() {
                return Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    "native secret prompt card requires the macOS GUI desktopd daemon",
                    "Run desktopd without --headless or use the agent-board Tailscale Web UI fallback.",
                ));
            }
            let stream = Arc::clone(&self.stream);
            secret_prompt::prompt_secret_on_ui(params, timeout, cancel, move || {
                capture::refresh_display_stream_exclusions(&stream);
            })
        }

        fn stop_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.stop_flag)
        }

        fn take_stop_triggered_at(&self) -> Option<Timestamp> {
            self.kill_switch.take_triggered_at()
        }

        fn displays(&self) -> Result<Vec<DisplayInfo>, RpcError> {
            windows::displays()
        }

        fn windows(&self, app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError> {
            windows::windows(app_filter)
        }

        fn focused_app(&self) -> Result<Option<AppInfo>, RpcError> {
            ax::focused_app()
        }

        fn app_at_point(&self, point: Point) -> Result<Option<AppInfo>, RpcError> {
            windows::app_at_point(point)
        }

        fn occluding_overlays_in_rect(
            &self,
            rect: Rect,
            exclude_pid: Option<u32>,
        ) -> Vec<OccludingOverlay> {
            windows::occluding_overlays_in_rect(rect, exclude_pid)
        }

        fn occluding_overlays_at_point(
            &self,
            point: Point,
            exclude_pid: Option<u32>,
        ) -> Vec<OccludingOverlay> {
            windows::occluding_overlays_at_point(point, exclude_pid)
        }

        fn find_app(&self, query: &str) -> Result<Option<AppInfo>, RpcError> {
            Ok(windows::find_app(query))
        }

        fn open_app(&self, app: &str, focus_mode: FocusMode) -> Result<AppInfo, RpcError> {
            windows::open_app(app, focus_mode)
        }

        fn default_url_app(&self, url: &str) -> Result<Option<AppInfo>, RpcError> {
            Ok(windows::default_url_app(url))
        }

        fn open_url(&self, url: &str, background: bool) -> Result<(), RpcError> {
            windows::open_url(url, background)
        }

        fn default_file_app(&self, path: &str) -> Result<Option<AppInfo>, RpcError> {
            Ok(windows::default_file_app(path))
        }

        fn open_file(
            &self,
            path: &str,
            app: Option<&str>,
            reveal: bool,
            background: bool,
        ) -> Result<(), RpcError> {
            windows::open_file(path, app, reveal, background)
        }

        fn focus_window(&self, window_id: u32) -> Result<WindowInfo, RpcError> {
            windows::focus_window(window_id)
        }

        fn move_window(
            &self,
            window_id: u32,
            position: Option<Point>,
            size: Option<(f64, f64)>,
            focus_mode: FocusMode,
        ) -> Result<(WindowInfo, bool), RpcError> {
            ax::move_window(window_id, position, size, focus_mode)
        }

        fn snapshot(
            &self,
            params: &SnapshotParams,
            redact_passwords: bool,
        ) -> Result<Snapshot, RpcError> {
            ax::take_snapshot(&self.refs, params, redact_passwords, &self.stop_flag)
        }

        fn snapshot_ephemeral(
            &self,
            params: &SnapshotParams,
            redact_passwords: bool,
        ) -> Result<Snapshot, RpcError> {
            ax::take_snapshot_ephemeral(&self.refs, params, redact_passwords, &self.stop_flag)
        }

        fn alias_snapshot_refs(&self, snapshot_id: &str, aliases: &[(String, String)]) {
            self.refs.alias_snapshot_refs(snapshot_id, aliases);
        }

        fn find_elements(
            &self,
            params: &FindParams,
            redact_passwords: bool,
        ) -> Result<Option<FastFindResult>, RpcError> {
            ax::find_elements(&self.refs, params, redact_passwords, &self.stop_flag).map(Some)
        }

        fn begin_action_batch(&self, focus_mode: FocusMode) -> Option<Box<dyn ActionBatchGuard>> {
            input::begin_action_batch(
                &self.batch_focus,
                focus_mode,
                Arc::clone(&self.stop_flag),
                Arc::clone(&self.pause_flag),
            )
        }

        fn resolve_ref(&self, ref_id: &str) -> Result<ResolvedRef, RpcError> {
            self.refs.resolve(ref_id)
        }

        fn capture(
            &self,
            target: &ScreenshotTarget,
            format: ImageFormat,
            annotate: &[AnnotateBox],
            focus_mode: FocusMode,
            max_width: Option<u32>,
        ) -> Result<RawScreenshot, RpcError> {
            capture::capture(
                &self.stream,
                target,
                format,
                annotate,
                focus_mode,
                max_width,
            )
        }

        fn capture_raw_frame(
            &self,
            target: &ScreenshotTarget,
            format: ImageFormat,
            focus_mode: FocusMode,
            max_width: Option<u32>,
        ) -> Result<Option<Box<dyn RawFrame>>, RpcError> {
            if focus_mode == FocusMode::Foreground {
                return Ok(None);
            }
            capture::capture_raw_frame(&self.stream, target, format, focus_mode, max_width)
                .map(|frame| Some(Box::new(frame) as Box<dyn RawFrame>))
        }

        fn capture_visual_signature(
            &self,
            target: &ScreenshotTarget,
        ) -> Result<VisualSample, RpcError> {
            capture::capture_visual_signature(&self.stream, target, None)
        }

        fn capture_visual_signature_for_source(
            &self,
            target: &ScreenshotTarget,
            preferred: Option<VisualSource>,
        ) -> Result<VisualSample, RpcError> {
            capture::capture_visual_signature(&self.stream, target, preferred)
        }

        fn wait_for_ui_event(&self, pid: Option<u32>, timeout: Duration) {
            ax::wait_for_ui_event(pid, timeout, &self.stop_flag);
        }

        fn wait_for_visual_frame(&self, target: &ScreenshotTarget, timeout: Duration) {
            capture::wait_for_visual_frame(&self.stream, target, timeout, &self.stop_flag);
        }

        fn start_live_stream(
            &self,
            target: &ScreenshotTarget,
            max_fps: u8,
            sink: LiveFrameSink,
        ) -> Result<Option<Box<dyn LiveStreamHandle>>, RpcError> {
            capture::start_live_stream(&self.stream, target, max_fps, sink)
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
            input::click_ref(
                &self.refs,
                &self.stop_flag,
                &self.pause_flag,
                Some(&self.batch_focus),
                ref_id,
                button,
                count,
                mods,
                click_mode,
                focus_mode,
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
            input::click_point(
                &self.stop_flag,
                &self.pause_flag,
                Some(&self.batch_focus),
                point,
                button,
                count,
                mods,
                focus_mode,
            )
        }

        fn hover_point(
            &self,
            point: Point,
            focus_mode: FocusMode,
        ) -> Result<StepExecInfo, RpcError> {
            input::hover_point(
                &self.stop_flag,
                &self.pause_flag,
                Some(&self.batch_focus),
                point,
                focus_mode,
            )
        }

        fn drag(
            &self,
            from: Point,
            to: Point,
            mods: Modifiers,
            focus_mode: FocusMode,
        ) -> Result<StepExecInfo, RpcError> {
            input::drag(
                &self.stop_flag,
                &self.pause_flag,
                Some(&self.batch_focus),
                from,
                to,
                mods,
                focus_mode,
            )
        }

        fn scroll(
            &self,
            point: Point,
            direction: ScrollDirection,
            amount: u32,
            focus_mode: FocusMode,
        ) -> Result<StepExecInfo, RpcError> {
            input::scroll(
                &self.stop_flag,
                &self.pause_flag,
                Some(&self.batch_focus),
                point,
                direction,
                amount,
                focus_mode,
            )
        }

        fn scroll_ref(
            &self,
            ref_id: &str,
            direction: ScrollDirection,
            amount: u32,
            focus_mode: FocusMode,
        ) -> Result<StepExecInfo, RpcError> {
            input::scroll_ref(
                &self.refs,
                &self.stop_flag,
                &self.pause_flag,
                Some(&self.batch_focus),
                ref_id,
                direction,
                amount,
                focus_mode,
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
            input::set_text(
                &self.refs,
                &self.stop_flag,
                &self.pause_flag,
                Some(&self.batch_focus),
                ref_id,
                text,
                replace,
                submit,
                method,
                focus_mode,
            )
        }

        fn key(
            &self,
            combo: KeyCombo,
            repeat: u8,
            focus_mode: FocusMode,
        ) -> Result<StepExecInfo, RpcError> {
            input::press_key_combo(
                &self.stop_flag,
                &self.pause_flag,
                Some(&self.batch_focus),
                combo,
                repeat,
                focus_mode,
            )
        }

        fn menu(&self, app: &str, path: &[String]) -> Result<String, RpcError> {
            ax::invoke_menu(app, path)
        }

        fn read_text(
            &self,
            ref_id: Option<&str>,
            window_id: Option<u32>,
            mode: ReadTextMode,
            redact_passwords: bool,
        ) -> Result<ReadTextResult, RpcError> {
            ax::read_text(&self.refs, ref_id, window_id, mode, redact_passwords)
        }

        fn set_clipboard(&self, text: &str) -> Result<(), RpcError> {
            ax::set_clipboard(text)
        }
    }
}

#[cfg(target_os = "macos")]
pub use ax::{FocusedInputState, FocusedTextTarget, inspect_focused_text_target, set_clipboard};
#[cfg(target_os = "macos")]
pub use hud::{
    HudCommand, HudConfig, HudDictationHistoryItem, HudHandle, HudHotkey, HudStatusUpdate,
    HudSttPhase, HudSttTarget, active_excluded_hud_window_ids, clear_hud_window_id_hook,
    clear_hud_window_ids_hook, hud_panel_window_id, hud_voice_pill_window_id, run_hud_main_loop,
    set_hud_window_id_hook, set_hud_window_ids_hook,
};
#[cfg(target_os = "macos")]
pub use input::{
    DictationInsertOutcome, DictationInsertOutcomeKind, TextInsertMethod,
    insert_dictated_text_at_cursor, insert_text_at_cursor,
};
#[cfg(target_os = "macos")]
pub use macos_backend::{MacOsBackend, UiHandle, run_main_loop};

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use desktop_core::PlatformBackend as _;

    use super::*;

    #[test]
    fn cf_string_roundtrips_unicode_and_emoji() {
        let sample = "你好 👋 agent-desktop — café";
        let cf = ffi::cf_string(sample);
        // SAFETY: `cf` is a valid owned CFString.
        let back = unsafe { ffi::cf_to_string(cf.as_ptr()) }.unwrap();
        assert_eq!(back, sample);
    }

    fn validate_live_displays(displays: &[desktop_proto::DisplayInfo]) -> bool {
        if displays.is_empty() {
            return false;
        }
        for display in displays {
            assert!(
                display.bounds.width > 0.0 && display.bounds.height > 0.0,
                "live macOS display {} should have positive bounds, got {:?}",
                display.id,
                display.bounds
            );
        }
        true
    }

    #[test]
    fn live_display_validation_skips_headless_empty_list_and_validates_non_empty() {
        assert!(!validate_live_displays(&[]));

        let display = desktop_proto::DisplayInfo {
            index: 0,
            id: 1,
            main: true,
            bounds: desktop_proto::Rect {
                x: 0.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            },
            pixel_width: 3840,
            pixel_height: 2160,
            scale: 2.0,
        };
        assert!(validate_live_displays(&[display]));
    }

    #[test]
    fn queries_live_macos_displays_windows_and_finder() {
        let backend = MacOsBackend::headless();
        assert_eq!(backend.os_name(), "macos");
        assert!(backend.is_macos());
        assert!(!backend.host_name().is_empty());

        let displays = backend.displays().unwrap();
        if !validate_live_displays(&displays) {
            eprintln!("skipping live display assertions: macOS reported 0 displays");
        }

        let _wins = backend.windows(None).unwrap();
        let finder = backend.find_app("Finder").unwrap();
        assert!(finder.is_some(), "Finder should be discoverable on macOS");
        assert_eq!(
            finder.unwrap().bundle_id.as_deref(),
            Some("com.apple.finder")
        );
    }
}
