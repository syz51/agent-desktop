use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration as StdDuration, Instant};

use desktop_proto::{
    AppInfo, ClickMode, DisplayInfo, ElementAction, ErrorCode, FocusMode, ImageFormat, KeyCombo,
    Modifiers, MouseButton, PermissionsStatus, Point, ReadTextMode, ReadTextResult, Rect,
    RequestSecretPromptParams, RpcError, ScreenState, ScreenshotTarget, ScrollDirection,
    SecretPromptResult, SecretValues, Snapshot, SnapshotParams, TextMethod, UiNode, WindowInfo,
    best_matching_window, filter_windows_by_app,
};

use crate::backend::{
    ActionBatchGuard, AnnotateBox, FastFindResult, OccludingOverlay, PlatformBackend, RawFrame,
    RawScreenshot, ResolvedOverlayItem, ResolvedRef, SecretPromptCancel, SessionOutput,
    StepExecInfo, Timestamp, VisualSample, VisualSource, current_session_output,
};
use crate::clock::{Clock, SystemClock};
use crate::kill_switch::{EscKillSwitch, PauseReason, YieldPause};
use crate::stream_hub::{LiveFrameSink, LiveStreamHandle, RawScreenshotPushedFrame};

/// Two-party timed rendezvous used by concurrency tests to prove two operations overlap in time
/// (fails fast on timeout instead of deadlocking if execution ever regresses to sequential).
pub struct OverlapRendezvous {
    state: Mutex<(usize, bool)>,
    cv: Condvar,
    timeout: StdDuration,
}

impl OverlapRendezvous {
    #[must_use]
    pub fn new(timeout: StdDuration) -> Self {
        Self {
            state: Mutex::new((0, false)),
            cv: Condvar::new(),
            timeout,
        }
    }

    /// Block until a second thread arrives within `timeout`; returns `true` iff both overlapped.
    pub fn arrive(&self) -> bool {
        let mut guard = self.state.lock().unwrap();
        guard.0 += 1;
        if guard.0 >= 2 {
            guard.1 = true;
            self.cv.notify_all();
            return true;
        }
        let deadline = Instant::now() + self.timeout;
        while !guard.1 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (g, _) = self
                .cv
                .wait_timeout(guard, deadline.saturating_duration_since(now))
                .unwrap();
            guard = g;
        }
        true
    }

    #[must_use]
    pub fn overlapped(&self) -> bool {
        self.state.lock().unwrap().1
    }
}

#[derive(Debug, Clone)]
pub struct RecordedConfirmStep {
    pub title: String,
    pub message: String,
    pub target_label: String,
    pub overlays_during_prompt: Vec<ResolvedOverlayItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockConfirmOutcome {
    Allow,
    Cancel,
    Stop,
}

#[derive(Debug, Clone)]
pub enum MockSecretPromptOutcome {
    Save(SecretValues),
    Decline,
    WaitUntilCancelled,
    Error(RpcError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordedMoveWindow {
    pub window_id: u32,
    pub position: Option<Point>,
    pub size: Option<(f64, f64)>,
    pub focus_mode: FocusMode,
}

#[derive(Debug, Default)]
pub struct MockState {
    pub screen_state: Option<ScreenState>,
    pub permissions: Option<PermissionsStatus>,
    pub overlay_history: Vec<Option<String>>,
    pub overlay_paused_history: Vec<bool>,
    pub yield_pause_config: Option<(bool, f64)>,
    pub active_overlay_annotations: Vec<ResolvedOverlayItem>,
    pub overlay_annotation_history: Vec<Vec<ResolvedOverlayItem>>,
    pub overlay_clear_count: usize,
    pub dismissed_overlay_ids: Vec<String>,
    pub external_excluded_windows: Vec<u32>,
    pub external_excluded_windows_history: Vec<Vec<u32>>,
    pub fail_overlay: bool,
    pub control_active: bool,
    pub control_active_history: Vec<bool>,
    pub display_awake: bool,
    pub warm_stream_releases: Vec<bool>,
    pub invalidate_caches_count: usize,
    pub woke_count: usize,
    pub confirm_result: bool,
    pub confirm_dialog_calls: usize,
    pub confirm_step_calls: Vec<RecordedConfirmStep>,
    pub scripted_confirm_outcomes: std::collections::VecDeque<MockConfirmOutcome>,
    pub secret_prompt_requests: Vec<RequestSecretPromptParams>,
    pub scripted_secret_outcomes: std::collections::VecDeque<MockSecretPromptOutcome>,
    pub actions_log: Vec<String>,
    pub open_app_calls: Vec<(String, FocusMode)>,
    pub open_url_calls: Vec<(String, bool)>,
    pub default_url_app: Option<AppInfo>,
    pub open_file_calls: Vec<(String, Option<String>, bool, bool)>,
    pub default_file_app: Option<AppInfo>,
    pub default_file_apps_by_path: std::collections::HashMap<String, AppInfo>,
    pub default_file_app_calls: Vec<String>,
    pub find_app_calls: Vec<String>,
    pub non_macos: bool,
    pub clipboard_writes: Vec<String>,
    pub snapshot_calls: Vec<SnapshotParams>,
    pub capture_calls: Vec<(ScreenshotTarget, bool)>,
    pub capture_max_widths: Vec<Option<u32>>,
    pub capture_raw_calls: usize,
    pub visual_sig_calls: usize,
    pub visual_sig_sources: Vec<Option<VisualSource>>,
    pub scripted_visual_samples: std::collections::VecDeque<VisualSample>,
    pub ui_event_waits: Vec<Option<u32>>,
    pub hover_calls: Vec<(Point, FocusMode)>,
    pub scroll_ref_calls: Vec<(String, ScrollDirection, u32, FocusMode)>,
    pub drag_calls: Vec<(Point, Point, FocusMode)>,
    pub move_window_calls: Vec<RecordedMoveWindow>,
    pub extra_displays: Vec<DisplayInfo>,
    pub extra_windows: Vec<WindowInfo>,
    pub vanish_window_on_focus: Option<u32>,
    pub resolved_ref_app: Option<AppInfo>,
    pub resolved_ref_window_id: Option<u32>,
    pub app_at_point_override: Option<Option<AppInfo>>,
    pub occluding_overlays: Vec<OccludingOverlay>,
    pub find_app_returns_none: bool,
    pub screenshot_bytes: Vec<u8>,
    pub visual_sig: Option<[u8; 64]>,
    pub snapshot_seq: u64,
    pub lru_refs: Option<crate::SnapshotRefLru<ResolvedRef>>,
    pub focused: Option<AppInfo>,
    pub ref_requires_focus: bool,
    pub ref_gone: bool,
    pub resolve_ref_error: Option<RpcError>,
    pub stop_on_drag: bool,
    pub pause_on_drag: bool,
    pub pause_after_click_ref: bool,
    pub non_finite_snapshot_bounds: bool,
    pub snapshot_truncated: bool,
    pub fail_snapshot: bool,
    pub fail_capture: bool,
    pub window_capture_size: Option<(u32, u32)>,
    pub display_capture_size: Option<(u32, u32)>,
    pub click_points: Vec<Point>,
    pub use_push_stream: bool,
    pub live_stream_starts: usize,
    pub live_stream_stops: usize,
    pub active_live_streams: usize,
    pub scripted_fast_find: Option<FastFindResult>,
    pub fast_find_calls: usize,
    pub batch_begin_calls: Vec<FocusMode>,
    pub batch_drop_count: usize,
    pub batch_flush_count: usize,
    pub batch_discard_count: usize,
    pub supports_isolated_outputs: bool,
    pub fail_create_isolated_output: bool,
    pub next_isolated_monitor_id: i64,
    pub active_isolated_outputs: std::collections::BTreeMap<String, SessionOutput>,
    pub created_isolated_outputs: Vec<String>,
    pub removed_isolated_outputs: Vec<String>,
    pub isolated_output_windows: std::collections::HashMap<String, Vec<WindowInfo>>,
    pub isolated_output_refs: std::collections::HashMap<String, crate::SnapshotRefLru<ResolvedRef>>,
    pub isolated_output_actions: Vec<(Option<String>, String)>,
}

pub struct MockBackend {
    pub stop: Arc<AtomicBool>,
    pub paused: Arc<AtomicBool>,
    pub control_active_flag: Arc<AtomicBool>,
    pub kill_switch: Arc<EscKillSwitch>,
    pub yield_pause: Arc<YieldPause>,
    pub state: Arc<Mutex<MockState>>,
    pub overlap_rendezvous: Mutex<Option<Arc<OverlapRendezvous>>>,
    live_sinks: Arc<Mutex<Vec<(u64, LiveFrameSink)>>>,
    next_sink_id: std::sync::atomic::AtomicU64,
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MockBackend {
    #[must_use]
    pub fn new() -> Self {
        Self::with_clock(Arc::new(SystemClock))
    }

    #[must_use]
    pub fn with_clock(clock: Arc<dyn Clock>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let control_active_flag = Arc::new(AtomicBool::new(false));
        let kill_switch = Arc::new(EscKillSwitch::with_clock(
            Arc::clone(&stop),
            Arc::clone(&control_active_flag),
            Arc::clone(&clock),
        ));
        let yield_pause = Arc::new(YieldPause::with_clock(Arc::clone(&paused), clock));
        Self {
            stop,
            paused,
            control_active_flag,
            kill_switch,
            yield_pause,
            state: Arc::new(Mutex::new(MockState {
                screen_state: Some(ScreenState::Unlocked),
                permissions: Some(PermissionsStatus {
                    accessibility: true,
                    screen_recording: true,
                }),
                confirm_result: true,
                screenshot_bytes: b"mock-jpeg-v1".to_vec(),
                focused: Some(sample_app()),
                ..MockState::default()
            })),
            overlap_rendezvous: Mutex::new(None),
            live_sinks: Arc::new(Mutex::new(Vec::new())),
            next_sink_id: std::sync::atomic::AtomicU64::new(1),
        }
    }

    /// Enable a real 3-slot `SnapshotRefLru` on this mock backend with monotonic `@eN` allocation
    /// and strict `StaleRef` eviction semantics matching macOS/Linux backends.
    pub fn enable_lru_refs(&self) {
        self.state.lock().unwrap().lru_refs = Some(crate::SnapshotRefLru::new());
    }

    fn build_mock_snapshot(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
        store_refs: bool,
    ) -> Result<Snapshot, RpcError> {
        let rendezvous = self.overlap_rendezvous.lock().unwrap().clone();
        if let Some(rv) = rendezvous {
            rv.arrive();
        }
        let all_wins = self.all_windows();
        let mut st = self.state.lock().unwrap();
        st.snapshot_calls.push(params.clone());
        if st.fail_snapshot {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "mock snapshot failure",
            ));
        }
        let active_output = current_session_output();
        let seq = if store_refs {
            st.snapshot_seq += 1;
            st.snapshot_seq
        } else {
            st.snapshot_seq
        };
        let gone = st.ref_gone;
        let non_finite = st.non_finite_snapshot_bounds;
        let truncated = st.snapshot_truncated;
        let use_lru = st.lru_refs.is_some();
        let ref_start = if store_refs {
            if let Some(ref out) = active_output {
                let lru = st.isolated_output_refs.entry(out.name.clone()).or_default();
                lru.alloc_ref_start(if gone { 2 } else { 3 })
            } else {
                st.lru_refs
                    .as_mut()
                    .map(|lru| lru.alloc_ref_start(if gone { 2 } else { 3 }))
                    .unwrap_or(1)
            }
        } else {
            1
        };
        drop(st);

        let target_win = if let Some(wid) = params.window_id {
            all_wins.into_iter().find(|w| w.id == wid).ok_or_else(|| {
                RpcError::new(ErrorCode::NotFound, format!("window w{wid} not found"))
            })?
        } else if let Some(app_q) = params.app.as_deref() {
            best_matching_window(&all_wins, app_q)
                .cloned()
                .ok_or_else(|| {
                    RpcError::new(ErrorCode::NotFound, format!("app {app_q:?} not found"))
                })?
        } else if let Some(ref out) = active_output {
            all_wins.into_iter().next().unwrap_or_else(|| {
                let bounds = out.bounds.unwrap_or(Rect {
                    x: 1920.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                });
                WindowInfo {
                    id: 1000 + out.monitor_id.unwrap_or(1) as u32,
                    title: format!("Output {}", out.name),
                    app: AppInfo {
                        name: format!("App-{}", out.name),
                        bundle_id: Some(format!("com.example.{}", out.name.to_ascii_lowercase())),
                        pid: Some(2000 + out.monitor_id.unwrap_or(1) as u32),
                        path: None,
                        running: true,
                    },
                    bounds: Rect {
                        x: bounds.x + 20.0,
                        y: bounds.y + 20.0,
                        width: 1200.0,
                        height: 800.0,
                    },
                    layer: 0,
                    alpha: 1.0,
                    focused: true,
                    minimized: false,
                    on_screen: true,
                    display_index: Some(0),
                }
            })
        } else {
            sample_window()
        };

        let wx = target_win.bounds.x;
        let wy = target_win.bounds.y;
        let root_ref = format!("@e{ref_start}");
        let field_ref = format!("@e{}", ref_start + 1);
        let btn_ref = format!("@e{}", ref_start + 2);
        let field_bounds = Rect {
            x: wx + 20.0,
            y: wy + 40.0,
            width: 200.0,
            height: 28.0,
        };
        let btn_bounds = Rect {
            x: wx + 240.0,
            y: wy + 40.0,
            width: 80.0,
            height: 28.0,
        };
        let mut children = vec![UiNode {
            ref_id: field_ref.clone(),
            role: "textfield".into(),
            subrole: Some("secure".into()),
            title: Some("Secret".into()),
            label: None,
            value: Some(if redact_passwords {
                "[REDACTED]".into()
            } else {
                "hunter2".into()
            }),
            bounds: Some(field_bounds),
            enabled: true,
            focused: true,
            selected: false,
            actions: vec![ElementAction::SetValue, ElementAction::Focus],
            children: vec![],
        }];
        if !gone {
            children.push(UiNode {
                ref_id: btn_ref.clone(),
                role: "button".into(),
                subrole: None,
                title: Some("Save".into()),
                label: None,
                value: None,
                bounds: Some(btn_bounds),
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![ElementAction::Press],
                children: vec![],
            });
        }

        let snapshot_id = if store_refs {
            format!("s{seq}")
        } else {
            "ephemeral".into()
        };
        if (use_lru || active_output.is_some()) && store_refs {
            let mut map = std::collections::HashMap::new();
            map.insert(
                root_ref.clone(),
                ResolvedRef {
                    ref_id: root_ref.clone(),
                    app: target_win.app.clone(),
                    window_id: Some(target_win.id),
                    bounds: Some(target_win.bounds),
                    actions: vec![],
                },
            );
            map.insert(
                field_ref.clone(),
                ResolvedRef {
                    ref_id: field_ref,
                    app: target_win.app.clone(),
                    window_id: Some(target_win.id),
                    bounds: Some(field_bounds),
                    actions: vec![ElementAction::SetValue, ElementAction::Focus],
                },
            );
            if !gone {
                map.insert(
                    btn_ref.clone(),
                    ResolvedRef {
                        ref_id: btn_ref,
                        app: target_win.app.clone(),
                        window_id: Some(target_win.id),
                        bounds: Some(btn_bounds),
                        actions: vec![ElementAction::Press],
                    },
                );
            }
            let mut st = self.state.lock().unwrap();
            if let Some(ref out) = active_output {
                st.isolated_output_refs
                    .entry(out.name.clone())
                    .or_default()
                    .insert(snapshot_id.clone(), map);
            } else if let Some(lru) = st.lru_refs.as_mut() {
                lru.insert(snapshot_id.clone(), map);
            }
        }

        let mut snap = Snapshot {
            snapshot_id,
            app: target_win.app,
            window_id: Some(target_win.id),
            window_title: Some(target_win.title.clone()),
            window_bounds: Some(target_win.bounds),
            truncated,
            total_nodes: if truncated {
                children.len() + 50
            } else {
                children.len() + 1
            },
            emitted_nodes: children.len() + 1,
            elapsed_ms: 4,
            root: UiNode {
                ref_id: root_ref,
                role: "window".into(),
                subrole: None,
                title: Some(target_win.title),
                label: None,
                value: None,
                bounds: Some(target_win.bounds),
                enabled: true,
                focused: target_win.focused,
                selected: false,
                actions: vec![],
                children,
            },
        };
        if non_finite {
            snap.window_bounds = Some(Rect {
                x: f64::INFINITY,
                y: f64::INFINITY,
                width: 0.0,
                height: 0.0,
            });
            snap.root.bounds = Some(Rect {
                x: 0.0,
                y: f64::NAN,
                width: 100.0,
                height: 100.0,
            });
            if let Some(child) = snap.root.children.first_mut() {
                child.bounds = Some(Rect {
                    x: 10.0,
                    y: 20.0,
                    width: f64::INFINITY,
                    height: 30.0,
                });
            }
        }
        Ok(snap)
    }

    /// Push a live frame to all active mock push-stream subscribers (when `use_push_stream = true`).
    pub fn push_live_frame(&self, raw: RawScreenshot) {
        let format = if raw.mime_type.contains("png") {
            ImageFormat::Png
        } else {
            ImageFormat::Jpeg
        };
        let frame = Arc::new(RawScreenshotPushedFrame::new(raw, format));
        let sinks: Vec<LiveFrameSink> = self
            .live_sinks
            .lock()
            .unwrap()
            .iter()
            .map(|(_, s)| s.clone())
            .collect();
        for sink in sinks {
            sink.push(Arc::clone(&frame) as Arc<dyn crate::stream_hub::PushedFrame>);
        }
    }

    /// Push a live stream error to all active mock push-stream subscribers.
    pub fn push_live_error(&self, err: RpcError) {
        let sinks: Vec<LiveFrameSink> = self
            .live_sinks
            .lock()
            .unwrap()
            .iter()
            .map(|(_, s)| s.clone())
            .collect();
        for sink in sinks {
            sink.notify_error(err.clone());
        }
    }

    /// Simulate an external OS stream stop (e.g. macOS `SCStream` `didStopWithError`) on all
    /// currently attached mock push sinks.
    pub fn close_live_streams(&self, err: RpcError) {
        let sinks: Vec<LiveFrameSink> = self
            .live_sinks
            .lock()
            .unwrap()
            .iter()
            .map(|(_, s)| s.clone())
            .collect();
        for sink in sinks {
            sink.mark_closed(err.clone());
        }
    }
}

struct MockLiveStreamHandle {
    sink_id: u64,
    state: Arc<Mutex<MockState>>,
    live_sinks: Arc<Mutex<Vec<(u64, LiveFrameSink)>>>,
}

impl Drop for MockLiveStreamHandle {
    fn drop(&mut self) {
        self.live_sinks
            .lock()
            .unwrap()
            .retain(|(id, _)| *id != self.sink_id);
        let mut st = self.state.lock().unwrap();
        st.active_live_streams = st.active_live_streams.saturating_sub(1);
        st.live_stream_stops += 1;
    }
}

impl LiveStreamHandle for MockLiveStreamHandle {}

fn sample_app() -> AppInfo {
    AppInfo {
        name: "Notes".into(),
        bundle_id: Some("com.apple.Notes".into()),
        pid: Some(1234),
        path: Some("/System/Applications/Notes.app".into()),
        running: true,
    }
}

fn sample_window() -> WindowInfo {
    WindowInfo {
        id: 101,
        title: "Project Plan".into(),
        app: sample_app(),
        bounds: Rect {
            x: 100.0,
            y: 80.0,
            width: 800.0,
            height: 600.0,
        },
        layer: 0,
        alpha: 1.0,
        focused: true,
        minimized: false,
        on_screen: true,
        display_index: Some(0),
    }
}

struct MockRawFrame {
    state: Arc<Mutex<MockState>>,
    target: ScreenshotTarget,
    width: u32,
    height: u32,
    display_bounds: Rect,
    bytes: Vec<u8>,
    visual_sig: Option<[u8; 64]>,
}

impl RawFrame for MockRawFrame {
    fn finalize(
        self: Box<Self>,
        format: ImageFormat,
        annotate: &[AnnotateBox],
        max_width: Option<u32>,
    ) -> Result<RawScreenshot, RpcError> {
        {
            let mut st = self.state.lock().unwrap();
            st.capture_calls.push((self.target, !annotate.is_empty()));
            st.capture_max_widths.push(max_width);
        }
        let (width, height) =
            desktop_proto::fit_screenshot_for(self.width, self.height, format, max_width);
        Ok(RawScreenshot {
            width,
            height,
            display_bounds: self.display_bounds,
            mime_type: format.mime_type().into(),
            bytes: self.bytes,
            visual_sig: self.visual_sig,
        })
    }
}

impl MockBackend {
    fn all_windows(&self) -> Vec<WindowInfo> {
        if let Some(out) = current_session_output() {
            let st = self.state.lock().unwrap();
            return st
                .isolated_output_windows
                .get(&out.name)
                .cloned()
                .unwrap_or_default();
        }
        let mut wins = vec![sample_window()];
        wins.extend(self.state.lock().unwrap().extra_windows.iter().cloned());
        wins
    }

    fn grab_mock_raw_frame(
        &self,
        target: &ScreenshotTarget,
        _focus_mode: FocusMode,
        count_raw: bool,
    ) -> Result<MockRawFrame, RpcError> {
        let active_output = current_session_output();
        let all_wins = self.all_windows();
        let mut st = self.state.lock().unwrap();
        if count_raw {
            st.capture_raw_calls += 1;
        }
        if st.fail_capture {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "mock capture failure",
            ));
        }
        let bytes = if let Some(ref out) = active_output {
            format!("mock-isolated-jpeg:{}", out.name).into_bytes()
        } else {
            st.screenshot_bytes.clone()
        };
        let visual_sig = st.visual_sig;
        let win_capture_size = st.window_capture_size;
        let disp_capture_size = st.display_capture_size;
        drop(st);
        let default_display_bounds =
            active_output
                .as_ref()
                .and_then(|o| o.bounds)
                .unwrap_or(Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1440.0,
                    height: 900.0,
                });
        let (width, height, display_bounds) = match target {
            ScreenshotTarget::Window { window_id } => {
                let win = all_wins
                    .iter()
                    .find(|w| w.id == *window_id)
                    .ok_or_else(|| {
                        RpcError::new(
                            ErrorCode::NotFound,
                            format!("window w{window_id} not found"),
                        )
                    })?;
                if let Some((w, h)) = win_capture_size {
                    (w, h, win.bounds)
                } else if active_output.is_some() {
                    (
                        win.bounds.width.round().max(1.0) as u32,
                        win.bounds.height.round().max(1.0) as u32,
                        win.bounds,
                    )
                } else {
                    (1440, 900, default_display_bounds)
                }
            }
            ScreenshotTarget::App { app } => {
                let win = best_matching_window(&all_wins, app).ok_or_else(|| {
                    RpcError::new(
                        ErrorCode::NotFound,
                        format!("no visible window found for app {app:?}"),
                    )
                })?;
                if let Some((w, h)) = win_capture_size {
                    (w, h, win.bounds)
                } else if active_output.is_some() {
                    (
                        win.bounds.width.round().max(1.0) as u32,
                        win.bounds.height.round().max(1.0) as u32,
                        win.bounds,
                    )
                } else {
                    (1440, 900, default_display_bounds)
                }
            }
            ScreenshotTarget::Region {
                x,
                y,
                width: rw,
                height: rh,
                ..
            } if win_capture_size.is_some() => (
                rw.round().max(1.0) as u32,
                rh.round().max(1.0) as u32,
                Rect {
                    x: *x,
                    y: *y,
                    width: *rw,
                    height: *rh,
                },
            ),
            _ => {
                let (dw, dh) = if active_output.is_some() {
                    (
                        default_display_bounds.width.round().max(1.0) as u32,
                        default_display_bounds.height.round().max(1.0) as u32,
                    )
                } else {
                    disp_capture_size.unwrap_or((1440, 900))
                };
                (dw, dh, default_display_bounds)
            }
        };
        Ok(MockRawFrame {
            state: Arc::clone(&self.state),
            target: target.clone(),
            width,
            height,
            display_bounds,
            bytes,
            visual_sig,
        })
    }
}

impl PlatformBackend for MockBackend {
    fn os_name(&self) -> &'static str {
        if self.state.lock().unwrap().non_macos {
            "linux"
        } else {
            "macos"
        }
    }

    fn is_macos(&self) -> bool {
        !self.state.lock().unwrap().non_macos
    }

    fn host_name(&self) -> String {
        "mock-mac".into()
    }

    fn permissions(&self) -> PermissionsStatus {
        self.state
            .lock()
            .unwrap()
            .permissions
            .unwrap_or(PermissionsStatus {
                accessibility: true,
                screen_recording: true,
            })
    }

    fn screen_state(&self) -> ScreenState {
        self.state
            .lock()
            .unwrap()
            .screen_state
            .unwrap_or(ScreenState::Unlocked)
    }

    fn wake_display(&self) -> Result<bool, RpcError> {
        let mut st = self.state.lock().unwrap();
        st.woke_count += 1;
        st.screen_state = Some(ScreenState::Unlocked);
        Ok(true)
    }

    fn set_display_awake(&self, active: bool) {
        self.state.lock().unwrap().display_awake = active;
    }

    fn release_warm_stream(&self, immediate: bool) {
        self.state
            .lock()
            .unwrap()
            .warm_stream_releases
            .push(immediate);
    }

    fn invalidate_caches(&self) {
        self.state.lock().unwrap().invalidate_caches_count += 1;
    }

    fn create_session_output(
        &self,
        session_id: &str,
        requested_name: Option<&str>,
    ) -> Result<SessionOutput, RpcError> {
        let mut st = self.state.lock().unwrap();
        if !st.supports_isolated_outputs {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                "per-session isolated headless outputs are only supported on Linux Hyprland sessions",
                "Omit isolated_output on macOS/X11/Xvfb, or run desktopd inside Hyprland on Linux.",
            ));
        }
        if st.fail_create_isolated_output {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "mock create_session_output failed",
            ));
        }
        let name = match requested_name {
            Some(raw) => desktop_proto::validate_output_name(raw)?,
            None => {
                let short: String = session_id
                    .chars()
                    .filter(char::is_ascii_alphanumeric)
                    .take(8)
                    .collect();
                format!("AD-{}", if short.is_empty() { "sess" } else { &short })
            }
        };
        if st
            .active_isolated_outputs
            .keys()
            .any(|k| k.eq_ignore_ascii_case(&name))
        {
            return Err(RpcError::with_next(
                ErrorCode::LeaseBusy,
                format!("mock isolated output {name:?} already exists"),
                "Choose a different output_name or omit it to auto-generate one.",
            ));
        }
        st.next_isolated_monitor_id += 1;
        let mon_id = st.next_isolated_monitor_id;
        let bounds = Rect {
            x: 1920.0 * (mon_id as f64),
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let output = SessionOutput {
            name: name.clone(),
            monitor_id: Some(mon_id),
            display_index: Some(0),
            workspace_id: Some(100 + mon_id),
            workspace_name: Some(format!("ws-{mon_id}")),
            bounds: Some(bounds),
        };
        st.active_isolated_outputs
            .insert(name.clone(), output.clone());
        st.created_isolated_outputs.push(name);
        Ok(output)
    }

    fn remove_session_output(&self, output: &SessionOutput) -> Result<(), RpcError> {
        let mut st = self.state.lock().unwrap();
        st.active_isolated_outputs.remove(&output.name);
        st.isolated_output_windows.remove(&output.name);
        st.isolated_output_refs.remove(&output.name);
        st.removed_isolated_outputs.push(output.name.clone());
        Ok(())
    }

    fn set_overlay(&self, text: Option<&str>) {
        self.state
            .lock()
            .unwrap()
            .overlay_history
            .push(text.map(str::to_string));
    }

    fn set_overlay_annotations(&self, items: &[ResolvedOverlayItem]) -> Result<(), RpcError> {
        let mut st = self.state.lock().unwrap();
        if st.fail_overlay {
            return Err(RpcError::new(
                ErrorCode::Timeout,
                "mock overlay backend timeout",
            ));
        }
        st.active_overlay_annotations = items.to_vec();
        st.overlay_annotation_history.push(items.to_vec());
        Ok(())
    }

    fn clear_overlay_annotations(&self) -> Result<(), RpcError> {
        let mut st = self.state.lock().unwrap();
        if st.fail_overlay {
            return Err(RpcError::new(
                ErrorCode::Timeout,
                "mock overlay backend timeout",
            ));
        }
        st.active_overlay_annotations.clear();
        st.overlay_clear_count += 1;
        Ok(())
    }

    fn take_dismissed_overlay_ids(&self) -> Vec<String> {
        std::mem::take(&mut self.state.lock().unwrap().dismissed_overlay_ids)
    }

    fn set_external_excluded_windows(&self, window_ids: &[u32]) {
        let mut st = self.state.lock().unwrap();
        st.external_excluded_windows = window_ids.to_vec();
        st.external_excluded_windows_history
            .push(window_ids.to_vec());
    }

    fn set_control_active(&self, active: bool) {
        self.kill_switch.set_control_active(active);
        if active {
            self.yield_pause.arm(Some(Point { x: 100.0, y: 100.0 }));
        } else {
            self.yield_pause.disarm();
        }
        let mut st = self.state.lock().unwrap();
        st.control_active = active;
        st.control_active_history.push(active);
    }

    fn configure_yield_pause(&self, enabled: bool, deadband_px: f64) {
        self.yield_pause.configure(enabled, deadband_px);
        self.state.lock().unwrap().yield_pause_config = Some((enabled, deadband_px));
    }

    fn is_paused(&self) -> bool {
        self.yield_pause.is_paused()
    }

    fn pause_reason(&self) -> Option<PauseReason> {
        self.yield_pause.pause_reason()
    }

    fn resume_control(&self) -> bool {
        self.yield_pause.resume(Some(Point { x: 100.0, y: 100.0 }))
    }

    fn set_overlay_paused(&self, paused: bool) {
        self.state
            .lock()
            .unwrap()
            .overlay_paused_history
            .push(paused);
    }

    fn confirm_dialog(&self, _title: &str, _message: &str) -> Result<bool, RpcError> {
        let mut st = self.state.lock().unwrap();
        st.confirm_dialog_calls += 1;
        Ok(st.confirm_result)
    }

    fn confirm_step_nonblocking(
        &self,
        title: &str,
        message: &str,
        target_label: &str,
    ) -> Result<bool, RpcError> {
        let outcome = {
            let mut st = self.state.lock().unwrap();
            let overlays_during_prompt = st.active_overlay_annotations.clone();
            st.confirm_step_calls.push(RecordedConfirmStep {
                title: title.to_string(),
                message: message.to_string(),
                target_label: target_label.to_string(),
                overlays_during_prompt,
            });
            st.scripted_confirm_outcomes
                .pop_front()
                .unwrap_or(if st.confirm_result {
                    MockConfirmOutcome::Allow
                } else {
                    MockConfirmOutcome::Cancel
                })
        };
        match outcome {
            MockConfirmOutcome::Allow => Ok(true),
            MockConfirmOutcome::Cancel => Ok(false),
            MockConfirmOutcome::Stop => {
                if !self.kill_switch.trigger_stop_button() {
                    self.stop.store(true, Ordering::Release);
                }
                Err(RpcError::with_next(
                    ErrorCode::StoppedByUser,
                    "stopped by the user during step confirmation",
                    "Pause and check with the user before calling session_start to resume.",
                ))
            }
        }
    }

    fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    fn take_stop_triggered_at(&self) -> Option<Timestamp> {
        self.kill_switch.take_triggered_at()
    }

    fn displays(&self) -> Result<Vec<DisplayInfo>, RpcError> {
        if let Some(out) = current_session_output() {
            let st = self.state.lock().unwrap();
            let live = st.active_isolated_outputs.get(&out.name).ok_or_else(|| {
                RpcError::new(
                    ErrorCode::NotFound,
                    format!("mock session output {:?} no longer active", out.name),
                )
            })?;
            let bounds = live.bounds.unwrap_or(Rect {
                x: 1920.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            });
            return Ok(vec![DisplayInfo {
                index: 0,
                id: live.monitor_id.unwrap_or(1) as u32,
                main: true,
                bounds,
                pixel_width: bounds.width.round().max(1.0) as u32,
                pixel_height: bounds.height.round().max(1.0) as u32,
                scale: 1.0,
            }]);
        }
        let mut out = vec![DisplayInfo {
            index: 0,
            id: 1,
            main: true,
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 1440.0,
                height: 900.0,
            },
            pixel_width: 2880,
            pixel_height: 1800,
            scale: 2.0,
        }];
        let st = self.state.lock().unwrap();
        out.extend(st.extra_displays.clone());
        for iso in st.active_isolated_outputs.values() {
            let bounds = iso.bounds.unwrap_or(Rect {
                x: 1920.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            });
            out.push(DisplayInfo {
                index: out.len() as u32,
                id: iso.monitor_id.unwrap_or(out.len() as i64) as u32,
                main: false,
                bounds,
                pixel_width: bounds.width.round().max(1.0) as u32,
                pixel_height: bounds.height.round().max(1.0) as u32,
                scale: 1.0,
            });
        }
        Ok(out)
    }

    fn windows(&self, app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError> {
        let wins = self.all_windows();
        if let Some(q) = app_filter {
            return Ok(filter_windows_by_app(wins, q));
        }
        Ok(wins)
    }

    fn focused_app(&self) -> Result<Option<AppInfo>, RpcError> {
        Ok(self.state.lock().unwrap().focused.clone())
    }

    fn app_at_point(&self, _point: Point) -> Result<Option<AppInfo>, RpcError> {
        if let Some(override_app) = self.state.lock().unwrap().app_at_point_override.clone() {
            return Ok(override_app);
        }
        Ok(Some(sample_app()))
    }

    fn occluding_overlays_in_rect(
        &self,
        rect: Rect,
        exclude_pid: Option<u32>,
    ) -> Vec<OccludingOverlay> {
        self.state
            .lock()
            .unwrap()
            .occluding_overlays
            .iter()
            .filter(|o| {
                o.bounds.intersects(rect) && exclude_pid.is_none_or(|pid| o.app.pid != Some(pid))
            })
            .cloned()
            .collect()
    }

    fn occluding_overlays_at_point(
        &self,
        point: Point,
        exclude_pid: Option<u32>,
    ) -> Vec<OccludingOverlay> {
        self.state
            .lock()
            .unwrap()
            .occluding_overlays
            .iter()
            .filter(|o| {
                o.bounds.contains(point) && exclude_pid.is_none_or(|pid| o.app.pid != Some(pid))
            })
            .cloned()
            .collect()
    }

    fn find_app(&self, query: &str) -> Result<Option<AppInfo>, RpcError> {
        {
            let mut st = self.state.lock().unwrap();
            st.find_app_calls.push(query.to_string());
            if query.trim().is_empty() || st.find_app_returns_none {
                return Ok(None);
            }
        }
        let wins = self.all_windows();
        if let Some(win) = best_matching_window(&wins, query) {
            return Ok(Some(win.app.clone()));
        }
        Ok(Some(AppInfo {
            name: query.into(),
            bundle_id: Some(format!("com.example.{}", query.to_ascii_lowercase())),
            pid: None,
            path: None,
            running: false,
        }))
    }

    fn open_app(&self, app: &str, focus_mode: FocusMode) -> Result<AppInfo, RpcError> {
        let active_output = current_session_output();
        let all_wins = self.all_windows();
        let matched = best_matching_window(&all_wins, app).map(|w| w.app.clone());
        let mut st = self.state.lock().unwrap();
        st.open_app_calls.push((app.to_string(), focus_mode));
        st.actions_log.push(format!("open:{app}:{focus_mode:?}"));
        st.isolated_output_actions.push((
            active_output.as_ref().map(|o| o.name.clone()),
            format!("open_app:{app}"),
        ));
        if let Some(out) = active_output {
            if let Some(existing) = matched {
                return Ok(existing);
            }
            let bounds = out.bounds.unwrap_or(Rect {
                x: 1920.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            });
            let list = st
                .isolated_output_windows
                .entry(out.name.clone())
                .or_default();
            let wid = 2000 + (out.monitor_id.unwrap_or(1) as u32) * 100 + (list.len() as u32) + 1;
            let info = AppInfo {
                name: app.into(),
                bundle_id: Some(format!("com.example.{}", app.to_ascii_lowercase())),
                pid: Some(5000 + wid),
                path: None,
                running: true,
            };
            list.push(WindowInfo {
                id: wid,
                title: format!("{app} on {}", out.name),
                app: info.clone(),
                bounds: Rect {
                    x: bounds.x + 10.0,
                    y: bounds.y + 10.0,
                    width: 1280.0,
                    height: 800.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: true,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });
            return Ok(info);
        }
        Ok(matched.unwrap_or(AppInfo {
            name: app.into(),
            bundle_id: None,
            pid: Some(999),
            path: None,
            running: true,
        }))
    }

    fn default_url_app(&self, _url: &str) -> Result<Option<AppInfo>, RpcError> {
        Ok(self.state.lock().unwrap().default_url_app.clone())
    }

    fn open_url(&self, url: &str, background: bool) -> Result<(), RpcError> {
        let mut st = self.state.lock().unwrap();
        st.open_url_calls.push((url.to_string(), background));
        st.actions_log
            .push(format!("open_url:{url}:bg={background}"));
        Ok(())
    }

    fn default_file_app(&self, path: &str) -> Result<Option<AppInfo>, RpcError> {
        let mut st = self.state.lock().unwrap();
        st.default_file_app_calls.push(path.to_string());
        if let Some(mapped) = st.default_file_apps_by_path.get(path) {
            return Ok(Some(mapped.clone()));
        }
        Ok(st.default_file_app.clone())
    }

    fn open_file(
        &self,
        path: &str,
        app: Option<&str>,
        reveal: bool,
        background: bool,
    ) -> Result<(), RpcError> {
        let mut st = self.state.lock().unwrap();
        st.open_file_calls.push((
            path.to_string(),
            app.map(ToString::to_string),
            reveal,
            background,
        ));
        st.actions_log
            .push(format!("open_file:{path}:reveal={reveal}:bg={background}"));
        Ok(())
    }

    fn set_clipboard(&self, text: &str) -> Result<(), RpcError> {
        let mut st = self.state.lock().unwrap();
        st.clipboard_writes.push(text.to_string());
        st.actions_log
            .push(format!("set_clipboard:{}chars", text.chars().count()));
        Ok(())
    }

    fn focus_window(&self, window_id: u32) -> Result<WindowInfo, RpcError> {
        self.state
            .lock()
            .unwrap()
            .actions_log
            .push(format!("focus:{window_id}"));
        if let Some(win) = self.all_windows().into_iter().find(|w| w.id == window_id) {
            let mut st = self.state.lock().unwrap();
            if st.vanish_window_on_focus == Some(window_id) {
                st.vanish_window_on_focus = None;
                st.extra_windows.retain(|w| w.id != window_id);
            }
            return Ok(win);
        }
        Ok(WindowInfo {
            id: window_id,
            title: "Project Plan".into(),
            app: sample_app(),
            bounds: Rect {
                x: 100.0,
                y: 80.0,
                width: 800.0,
                height: 600.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: true,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        })
    }

    fn move_window(
        &self,
        window_id: u32,
        position: Option<Point>,
        size: Option<(f64, f64)>,
        focus_mode: FocusMode,
    ) -> Result<(WindowInfo, bool), RpcError> {
        let displays = self.displays()?;
        let mut win = self
            .all_windows()
            .into_iter()
            .find(|w| w.id == window_id)
            .ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("window w{window_id} not found"),
                    "Call list_windows to inspect currently open window IDs.",
                )
            })?;
        if let Some(pos) = position {
            win.bounds.x = pos.x;
            win.bounds.y = pos.y;
        }
        if let Some((w, h)) = size {
            win.bounds.width = w;
            win.bounds.height = h;
        }
        win.display_index = displays
            .iter()
            .find(|d| d.bounds.contains(win.bounds.center()))
            .map(|d| d.index);
        let mut st = self.state.lock().unwrap();
        if let Some(existing) = st.extra_windows.iter_mut().find(|w| w.id == window_id) {
            existing.bounds = win.bounds;
            existing.display_index = win.display_index;
        }
        st.move_window_calls.push(RecordedMoveWindow {
            window_id,
            position,
            size,
            focus_mode,
        });
        st.actions_log.push(format!(
            "move_window:{window_id}:{:.0},{:.0}:{:.0}x{:.0}",
            win.bounds.x, win.bounds.y, win.bounds.width, win.bounds.height
        ));
        Ok((win, focus_mode != FocusMode::Foreground))
    }

    fn find_elements(
        &self,
        _params: &desktop_proto::FindParams,
        _redact_passwords: bool,
    ) -> Result<Option<FastFindResult>, RpcError> {
        let mut st = self.state.lock().unwrap();
        if let Some(res) = st.scripted_fast_find.clone() {
            st.fast_find_calls += 1;
            return Ok(Some(res));
        }
        Ok(None)
    }

    fn begin_action_batch(&self, focus_mode: FocusMode) -> Option<Box<dyn ActionBatchGuard>> {
        struct MockBatchGuard(Arc<Mutex<MockState>>);
        impl ActionBatchGuard for MockBatchGuard {
            fn flush_restore(&mut self) {
                self.0.lock().unwrap().batch_flush_count += 1;
            }
            fn discard_restore(&mut self) {
                self.0.lock().unwrap().batch_discard_count += 1;
            }
        }
        impl Drop for MockBatchGuard {
            fn drop(&mut self) {
                self.0.lock().unwrap().batch_drop_count += 1;
            }
        }
        self.state
            .lock()
            .unwrap()
            .batch_begin_calls
            .push(focus_mode);
        Some(Box::new(MockBatchGuard(Arc::clone(&self.state))))
    }

    fn snapshot(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
    ) -> Result<Snapshot, RpcError> {
        self.build_mock_snapshot(params, redact_passwords, true)
    }

    fn snapshot_ephemeral(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
    ) -> Result<Snapshot, RpcError> {
        self.build_mock_snapshot(params, redact_passwords, false)
    }

    fn alias_snapshot_refs(&self, snapshot_id: &str, aliases: &[(String, String)]) {
        let mut st = self.state.lock().unwrap();
        if let Some(out) = current_session_output() {
            if let Some(lru) = st.isolated_output_refs.get_mut(&out.name) {
                lru.alias_refs(snapshot_id, aliases);
            }
        } else if let Some(lru) = st.lru_refs.as_mut() {
            lru.alias_refs(snapshot_id, aliases);
        }
    }

    fn resolve_ref(&self, ref_id: &str) -> Result<ResolvedRef, RpcError> {
        let active_output = current_session_output();
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.resolve_ref_error.clone() {
            return Err(err);
        }
        if ref_id == "@e3" && st.ref_gone {
            return Err(RpcError::new(
                ErrorCode::StaleRef,
                "@e3 is no longer present",
            ));
        }
        if let Some(ref out) = active_output {
            let mut resolved = st
                .isolated_output_refs
                .get_mut(&out.name)
                .and_then(|lru| lru.get(ref_id))
                .cloned()
                .ok_or_else(|| {
                    RpcError::with_next(
                        ErrorCode::StaleRef,
                        format!(
                            "unknown or expired element ref {ref_id:?} on output {:?}",
                            out.name
                        ),
                        "Take a fresh snapshot or find call on this isolated session to obtain current @eN refs.",
                    )
                })?;
            resolved.ref_id = ref_id.to_string();
            return Ok(resolved);
        }
        if let Some(lru) = st.lru_refs.as_mut() {
            let mut resolved = lru.get(ref_id).cloned().ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::StaleRef,
                    format!("unknown or expired element ref {ref_id:?}"),
                    "Take a fresh snapshot or find call to obtain current @eN refs.",
                )
            })?;
            resolved.ref_id = ref_id.to_string();
            return Ok(resolved);
        }
        Ok(ResolvedRef {
            ref_id: ref_id.into(),
            app: st.resolved_ref_app.clone().unwrap_or_else(sample_app),
            window_id: st.resolved_ref_window_id.or(Some(101)),
            bounds: Some(Rect {
                x: 340.0,
                y: 120.0,
                width: 80.0,
                height: 28.0,
            }),
            actions: vec![ElementAction::Press],
        })
    }

    fn capture(
        &self,
        target: &ScreenshotTarget,
        format: ImageFormat,
        annotate: &[AnnotateBox],
        focus_mode: FocusMode,
        max_width: Option<u32>,
    ) -> Result<RawScreenshot, RpcError> {
        let raw = self.grab_mock_raw_frame(target, focus_mode, false)?;
        Box::new(raw).finalize(format, annotate, max_width)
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
        let rendezvous = self.overlap_rendezvous.lock().unwrap().clone();
        if let Some(rv) = rendezvous {
            rv.arrive();
        }
        let raw = self.grab_mock_raw_frame(target, focus_mode, true)?;
        Ok(Some(Box::new(raw)))
    }

    fn capture_visual_signature(
        &self,
        target: &ScreenshotTarget,
    ) -> Result<VisualSample, RpcError> {
        self.capture_visual_signature_for_source(target, None)
    }

    fn capture_visual_signature_for_source(
        &self,
        _target: &ScreenshotTarget,
        preferred: Option<VisualSource>,
    ) -> Result<VisualSample, RpcError> {
        let mut st = self.state.lock().unwrap();
        st.visual_sig_calls += 1;
        st.visual_sig_sources.push(preferred);
        if let Some(sample) = st.scripted_visual_samples.pop_front() {
            return Ok(sample);
        }
        if let Some(sig) = st.visual_sig {
            return Ok(VisualSample {
                sha: None,
                visual_sig: Some(sig),
                source: preferred.unwrap_or(VisualSource::OneShot),
                bounds: None,
            });
        }
        let sha = String::from_utf8_lossy(&st.screenshot_bytes).into_owned();
        Ok(VisualSample {
            sha: Some(sha),
            visual_sig: None,
            source: preferred.unwrap_or(VisualSource::OneShot),
            bounds: None,
        })
    }

    fn wait_for_ui_event(&self, pid: Option<u32>, timeout: std::time::Duration) {
        self.state.lock().unwrap().ui_event_waits.push(pid);
        std::thread::sleep(timeout.min(std::time::Duration::from_millis(5)));
    }

    fn wait_for_visual_frame(&self, _target: &ScreenshotTarget, timeout: std::time::Duration) {
        std::thread::sleep(timeout.min(std::time::Duration::from_millis(5)));
    }

    fn start_live_stream(
        &self,
        _target: &ScreenshotTarget,
        _max_fps: u8,
        sink: LiveFrameSink,
    ) -> Result<Option<Box<dyn LiveStreamHandle>>, RpcError> {
        let mut st = self.state.lock().unwrap();
        if !st.use_push_stream {
            return Ok(None);
        }
        st.live_stream_starts += 1;
        st.active_live_streams += 1;
        drop(st);
        let sink_id = self
            .next_sink_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.live_sinks.lock().unwrap().push((sink_id, sink));
        Ok(Some(Box::new(MockLiveStreamHandle {
            sink_id,
            state: Arc::clone(&self.state),
            live_sinks: Arc::clone(&self.live_sinks),
        })))
    }

    fn click_ref(
        &self,
        ref_id: &str,
        _button: MouseButton,
        _count: u8,
        _mods: Modifiers,
        _click_mode: ClickMode,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let mut st = self.state.lock().unwrap();
        if st.ref_requires_focus && focus_mode == FocusMode::Background {
            return Err(RpcError::with_next(
                ErrorCode::RequiresFocus,
                format!("{ref_id} does not support background AXPress"),
                "Retry with focus_mode=\"auto\" or \"foreground\".",
            ));
        }
        st.actions_log.push(format!("click_ref:{ref_id}"));
        let trigger_pause = st.pause_after_click_ref;
        let used_bg = !st.ref_requires_focus;
        drop(st);
        if trigger_pause {
            self.yield_pause
                .on_mouse_move(Point { x: 200.0, y: 200.0 }, false);
        }
        Ok(StepExecInfo {
            detail: format!("pressed {ref_id} via AXPress"),
            used_background: used_bg,
        })
    }

    fn click_point(
        &self,
        point: Point,
        _button: MouseButton,
        _count: u8,
        _mods: Modifiers,
        _focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let mut st = self.state.lock().unwrap();
        st.click_points.push(point);
        st.actions_log
            .push(format!("click_pt:{:.0},{:.0}", point.x, point.y));
        Ok(StepExecInfo {
            detail: format!("clicked ({:.0}, {:.0})", point.x, point.y),
            used_background: false,
        })
    }

    fn hover_point(&self, point: Point, focus_mode: FocusMode) -> Result<StepExecInfo, RpcError> {
        if focus_mode == FocusMode::Background {
            return Err(RpcError::with_next(
                ErrorCode::RequiresFocus,
                "hover requires physical pointer movement",
                "Use focus_mode=\"auto\" or \"foreground\".",
            ));
        }
        let mut st = self.state.lock().unwrap();
        st.hover_calls.push((point, focus_mode));
        st.actions_log
            .push(format!("hover:{:.0},{:.0}", point.x, point.y));
        Ok(StepExecInfo {
            detail: "hovered".into(),
            used_background: false,
        })
    }

    fn drag(
        &self,
        from: Point,
        to: Point,
        _mods: Modifiers,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        if self.state.lock().unwrap().stop_on_drag {
            self.stop.store(true, Ordering::Release);
        }
        if self.stop.load(Ordering::Acquire) {
            return Err(RpcError::new(ErrorCode::StoppedByUser, "stopped"));
        }
        if self.state.lock().unwrap().pause_on_drag {
            self.yield_pause.pause(PauseReason::MouseMoved);
        }
        if self.yield_pause.is_paused() {
            return Err(RpcError::with_next(
                ErrorCode::PausedByUser,
                "paused by the user during drag",
                "Call resume after the user finishes.",
            ));
        }
        let mut st = self.state.lock().unwrap();
        st.drag_calls.push((from, to, focus_mode));
        st.actions_log.push(format!(
            "drag:{:.0},{:.0}->{:.0},{:.0}",
            from.x, from.y, to.x, to.y
        ));
        Ok(StepExecInfo {
            detail: "dragged".into(),
            used_background: false,
        })
    }

    fn scroll(
        &self,
        _point: Point,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        if focus_mode == FocusMode::Background {
            return Err(RpcError::with_next(
                ErrorCode::RequiresFocus,
                "raw coordinate scroll requires pointer input",
                "Target an @eN ref or use focus_mode=\"auto\".",
            ));
        }
        self.state
            .lock()
            .unwrap()
            .actions_log
            .push(format!("scroll:{direction:?}:{amount}"));
        Ok(StepExecInfo {
            detail: format!("scrolled {direction:?}"),
            used_background: false,
        })
    }

    fn scroll_ref(
        &self,
        ref_id: &str,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        let mut st = self.state.lock().unwrap();
        st.scroll_ref_calls
            .push((ref_id.to_string(), direction, amount, focus_mode));
        st.actions_log
            .push(format!("scroll_ref:{ref_id}:{direction:?}:{amount}"));
        Ok(StepExecInfo {
            detail: format!("scrolled {ref_id} {direction:?} via AXScrollBar (background)"),
            used_background: true,
        })
    }

    fn set_text(
        &self,
        ref_id: Option<&str>,
        text: &str,
        _replace: bool,
        _submit: bool,
        _method: TextMethod,
        _focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.state.lock().unwrap().actions_log.push(format!(
            "set_text:{}:{len}",
            ref_id.unwrap_or("focused"),
            len = text.len()
        ));
        Ok(StepExecInfo {
            detail: format!("set {} chars", text.len()),
            used_background: ref_id.is_some(),
        })
    }

    fn key(
        &self,
        combo: KeyCombo,
        repeat: u8,
        _focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.state
            .lock()
            .unwrap()
            .actions_log
            .push(format!("key:{:?}x{repeat}", combo.key));
        Ok(StepExecInfo {
            detail: format!("pressed {:?}", combo.key),
            used_background: false,
        })
    }

    fn menu(&self, app: &str, path: &[String]) -> Result<String, RpcError> {
        self.state
            .lock()
            .unwrap()
            .actions_log
            .push(format!("menu:{app}:{}", path.join(">")));
        Ok(format!("invoked {} in {app}", path.join(" > ")))
    }

    fn read_text(
        &self,
        ref_id: Option<&str>,
        _window_id: Option<u32>,
        mode: ReadTextMode,
        _redact_passwords: bool,
    ) -> Result<ReadTextResult, RpcError> {
        Ok(ReadTextResult {
            text: format!("mock-{mode:?}-{}", ref_id.unwrap_or("focused")),
            source: "mock".into(),
        })
    }

    fn prompt_secret(
        &self,
        params: &RequestSecretPromptParams,
        timeout: StdDuration,
        cancel: Arc<SecretPromptCancel>,
    ) -> Result<SecretPromptResult, RpcError> {
        let outcome = {
            let mut st = self.state.lock().unwrap();
            st.secret_prompt_requests.push(params.clone());
            st.scripted_secret_outcomes
                .pop_front()
                .unwrap_or(MockSecretPromptOutcome::Decline)
        };
        let req_id = params.request_id.trim().to_string();
        match outcome {
            MockSecretPromptOutcome::Save(values) => Ok(SecretPromptResult::saved(req_id, values)),
            MockSecretPromptOutcome::Decline => Ok(SecretPromptResult::declined(req_id)),
            MockSecretPromptOutcome::WaitUntilCancelled => {
                if cancel.wait_timeout(timeout) {
                    Ok(SecretPromptResult::cancelled(req_id))
                } else {
                    Ok(SecretPromptResult::timed_out(req_id))
                }
            }
            MockSecretPromptOutcome::Error(err) => Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use chrono::{Duration, Utc};
    use desktop_proto::{
        ActParams, ActionStep, ClickMode, ErrorCode, FindParams, FocusMode, MouseButton,
        PolicyConfig, PolicyMode, PostAction, RpcMethod, RpcResult, ScreenState, ScreenshotParams,
        SessionStartParams, SnapshotParams, Target, TextMethod, WaitCondition, WaitParams,
    };
    use tempfile::TempDir;

    use super::*;
    use crate::audit::AuditLog;
    use crate::clock::MockClock;
    use crate::engine::DesktopEngine;
    use crate::policy::PolicyStore;

    fn make_engine() -> (DesktopEngine, Arc<MockBackend>, Arc<MockClock>, TempDir) {
        let tmp = TempDir::new().unwrap();
        let clock = Arc::new(MockClock::new(Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let policy = PolicyStore::new(tmp.path().join("policy.toml"));
        let audit = AuditLog::new(tmp.path());
        let engine = DesktopEngine::new(backend.clone(), clock.clone(), policy, audit);
        (engine, backend, clock, tmp)
    }

    #[test]
    fn open_policy_auto_acquires_lease_and_disconnect_releases() {
        let (engine, backend, _, _tmp) = make_engine();

        // Client 1 auto-acquires lease on snapshot without explicit session_start.
        let res = engine
            .handle(
                Some(1),
                None,
                Some("gemini"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        assert!(matches!(res, RpcResult::Snapshot(_)));
        assert!(backend.state.lock().unwrap().display_awake);

        // Client 2 gets LeaseBusy while client 1 holds control.
        let err = engine
            .handle(
                Some(2),
                None,
                Some("claude"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::LeaseBusy);

        // Client 1 disconnects -> lease immediately freed & overlay cleared.
        engine.on_client_disconnect(1);
        assert!(!backend.state.lock().unwrap().display_awake);
        assert_eq!(
            backend.state.lock().unwrap().overlay_history.last(),
            Some(&None)
        );

        // Client 2 now succeeds immediately.
        assert!(
            engine
                .handle(
                    Some(2),
                    None,
                    Some("claude"),
                    RpcMethod::Snapshot(SnapshotParams::default()),
                )
                .is_ok()
        );
    }

    #[test]
    fn lease_expires_via_injectable_clock() {
        let (engine, _, clock, _tmp) = make_engine();
        engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();

        clock.advance(Duration::minutes(11));

        // Client 2 can take over after expiry.
        assert!(
            engine
                .handle(
                    Some(2),
                    None,
                    Some("b"),
                    RpcMethod::SessionStart(SessionStartParams::default()),
                )
                .is_ok()
        );
    }

    #[test]
    fn screen_locked_fails_fast_and_display_asleep_auto_wakes() {
        let (engine, backend, _, _tmp) = make_engine();
        backend.state.lock().unwrap().screen_state = Some(ScreenState::ScreenLocked);
        let err = engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::ScreenLocked);
        // Must not acquire a lease or flash overlay when failing on ScreenLocked.
        assert!(backend.state.lock().unwrap().overlay_history.is_empty());
        assert!(!backend.state.lock().unwrap().display_awake);

        backend.state.lock().unwrap().screen_state = Some(ScreenState::DisplayAsleep);
        let res = engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap();
        assert!(matches!(res, RpcResult::Screenshot(_)));
        assert_eq!(backend.state.lock().unwrap().woke_count, 1);
    }

    #[test]
    fn batched_act_and_mid_batch_stop_work_cleanly() {
        let (engine, backend, _, _tmp) = make_engine();

        let snap = match engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        {
            RpcResult::Snapshot(s) => s,
            _ => unreachable!(),
        };

        // Run a 3-step batch with expect_snapshot + post-action snapshot.
        let act = match engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::SetText {
                            ref_id: Some("@e2".into()),
                            query: None,
                            role: None,
                            app: None,
                            window_id: None,
                            timeout_ms: None,
                            text: "hello world".into(),
                            replace: true,
                            submit: false,
                            method: TextMethod::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e3".into(),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Key {
                            combo: "mod+s".into(),
                            repeat: 1,
                            confirm: false,
                        },
                    ],
                    after: PostAction::Snapshot,
                    expect_snapshot: Some(snap.snapshot_id),
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(act.completed, 3);
        assert_eq!(act.total, 3);
        assert!(act.error.is_none());
        assert!(act.snapshot.is_some());

        // Trigger physical stop -> next act fails with StoppedByUser cleanly.
        backend.stop.store(true, Ordering::Release);
        let err = engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Key {
                        combo: "Return".into(),
                        repeat: 1,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
    }

    #[test]
    fn background_focus_mode_reports_requires_focus_when_needed() {
        let (engine, backend, _, _tmp) = make_engine();
        backend.state.lock().unwrap().ref_requires_focus = true;

        let res = match engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(res.completed, 0);
        assert_eq!(res.error.unwrap().code, ErrorCode::RequiresFocus);
    }

    #[test]
    fn screenshot_unchanged_short_circuits_image_payload() {
        let (engine, backend, _, _tmp) = make_engine();
        let first = match engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap()
        {
            RpcResult::Screenshot(s) => s,
            _ => unreachable!(),
        };
        assert!(!first.unchanged);
        assert!(first.data_base64.is_some());

        let second = match engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Screenshot(ScreenshotParams {
                    if_changed_since: Some(first.hash.clone()),
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Screenshot(s) => s,
            _ => unreachable!(),
        };
        assert!(second.unchanged);
        assert!(second.data_base64.is_none());

        backend.state.lock().unwrap().screenshot_bytes = b"mock-jpeg-v2".to_vec();
        let third = match engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Screenshot(ScreenshotParams {
                    if_changed_since: Some(first.hash),
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Screenshot(s) => s,
            _ => unreachable!(),
        };
        assert!(!third.unchanged);
        assert!(third.data_base64.is_some());
    }

    #[test]
    fn opt_in_policy_deny_and_confirm_and_find_and_wait() {
        let (engine, backend, _, tmp) = make_engine();

        // Find matches Save button.
        let found = match engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Find(FindParams {
                    query: "save".into(),
                    role: Some("button".into()),
                    app: None,
                    window_id: None,
                    limit: 10,
                }),
            )
            .unwrap()
        {
            RpcResult::Find { matches, .. } => matches,
            _ => unreachable!(),
        };
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].ref_id, "@e3");

        // Wait for Exists succeeds immediately.
        let waited = match engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::Exists {
                        query: "Save".into(),
                        role: Some("button".into()),
                        app: None,
                    },
                    timeout_ms: 500,
                    after: PostAction::None,
                }),
            )
            .unwrap()
        {
            RpcResult::Wait { matched, .. } => matched,
            _ => unreachable!(),
        };
        assert!(waited);

        // Opt-in deny_apps blocks Notes when explicitly configured by owner.
        engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Open,
                    deny_apps: vec!["com.apple.Notes".into()],
                    confirm_apps: vec![],
                    redact_passwords: true,
                    overlay: true,
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let err = engine
            .handle(
                Some(1),
                None,
                Some("a"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::PolicyDenied);

        // Audit file was written.
        let audit_text = std::fs::read_to_string(tmp.path().join("events.jsonl")).unwrap();
        assert!(audit_text.contains("policy_set"));

        // Confirm mode respects dialog denial.
        backend.state.lock().unwrap().confirm_result = false;
        engine
            .handle(
                Some(2),
                None,
                Some("a"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Confirm,
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        engine.on_client_disconnect(1);
        let err = engine
            .handle(
                Some(2),
                None,
                Some("a"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::PolicyDenied);
    }

    fn key_act(combo: &str) -> RpcMethod {
        RpcMethod::Act(ActParams {
            steps: vec![ActionStep::Key {
                combo: combo.into(),
                repeat: 1,
                confirm: false,
            }],
            after: PostAction::None,
            expect_snapshot: None,
            focus_mode: FocusMode::Auto,
            release_after: false,
            dry_run: false,
        })
    }

    #[test]
    fn stale_idle_esc_does_not_poison_next_auto_start() {
        let (engine, backend, _, _tmp) = make_engine();
        let t0 = std::time::Instant::now();

        // Physical double-Esc while completely idle must not latch stop_flag.
        assert!(!backend.kill_switch.on_physical_esc_at(t0));
        assert!(
            !backend
                .kill_switch
                .on_physical_esc_at(t0 + std::time::Duration::from_millis(100))
        );
        assert!(!backend.stop.load(Ordering::Acquire));

        // Even if stop_flag was somehow latched while idle (no active lease and no explicit
        // stop cooldown), auto-starting a brand-new lease in Open mode clears it and succeeds.
        backend.stop.store(true, Ordering::Release);
        let res = engine
            .handle(Some(1), None, Some("agent"), key_act("Return"))
            .unwrap();
        assert!(matches!(res, RpcResult::Act(r) if r.completed == 1));
        assert!(!backend.stop.load(Ordering::Acquire));
        assert!(backend.state.lock().unwrap().control_active);
    }

    #[test]
    fn read_only_calls_do_not_arm_kill_switch_or_trip_on_idle_esc() {
        use desktop_proto::{ListWindowsParams, ReadTextParams};

        let (engine, backend, _, _tmp) = make_engine();
        let t0 = std::time::Instant::now();

        // All read-only observation calls run without arming control_active or showing the pill.
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("observer"),
                    RpcMethod::ListWindows(ListWindowsParams::default()),
                )
                .is_ok()
        );
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("observer"),
                    RpcMethod::Snapshot(SnapshotParams::default()),
                )
                .is_ok()
        );
        assert!(!backend.state.lock().unwrap().control_active);
        assert!(!backend.kill_switch.is_control_active());
        assert!(backend.state.lock().unwrap().overlay_history.is_empty());

        // Normal user Esc presses (even rapid double-Esc) while an agent is merely observing
        // must not latch stop_flag or abort find/screenshot/read_text.
        assert!(!backend.kill_switch.on_physical_esc_at(t0));
        assert!(
            !backend
                .kill_switch
                .on_physical_esc_at(t0 + std::time::Duration::from_millis(120))
        );
        assert!(!backend.stop.load(Ordering::Acquire));

        // Even a stray latched stop_flag does not fail read-only calls while unarmed.
        backend.stop.store(true, Ordering::Release);
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("observer"),
                    RpcMethod::Find(FindParams {
                        query: "Save".into(),
                        role: Some("button".into()),
                        app: None,
                        window_id: None,
                        limit: 5,
                    }),
                )
                .is_ok()
        );
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("observer"),
                    RpcMethod::Screenshot(ScreenshotParams::default()),
                )
                .is_ok()
        );
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("observer"),
                    RpcMethod::ReadText(ReadTextParams::default()),
                )
                .is_ok()
        );
        assert!(!backend.state.lock().unwrap().control_active);
        assert!(backend.state.lock().unwrap().overlay_history.is_empty());

        // Upgrading the same client to a mutating `act` clears the stray flag, arms the
        // kill-switch, and displays the Stop overlay.
        assert!(
            engine
                .handle(Some(1), None, Some("observer"), key_act("Return"))
                .is_ok()
        );
        assert!(backend.state.lock().unwrap().control_active);
        assert!(backend.kill_switch.is_control_active());
        assert!(matches!(
            backend.state.lock().unwrap().overlay_history.last(),
            Some(Some(label)) if label.contains("observer controls: desktop")
        ));
    }

    #[test]
    fn single_esc_ignored_and_double_esc_within_450ms_stops_active_lease() {
        let (engine, backend, _, _tmp) = make_engine();
        let t0 = std::time::Instant::now();

        // Auto-start a mutating control lease.
        engine
            .handle(Some(1), None, Some("driver"), key_act("a"))
            .unwrap();
        assert!(backend.kill_switch.is_control_active());

        // Single Esc is ignored; session continues working.
        assert!(!backend.kill_switch.on_physical_esc_at(t0));
        engine
            .handle(Some(1), None, Some("driver"), key_act("b"))
            .unwrap();

        // Second Esc outside 450 ms (451 ms) does not trigger; starts a new window.
        let t1 = t0 + std::time::Duration::from_millis(451);
        assert!(!backend.kill_switch.on_physical_esc_at(t1));
        engine
            .handle(Some(1), None, Some("driver"), key_act("c"))
            .unwrap();

        // Deliberate double-Esc within 450 ms of t1 latches stop_flag and disarms kill-switch.
        let t2 = t1 + std::time::Duration::from_millis(300);
        assert!(backend.kill_switch.on_physical_esc_at(t2));
        assert!(backend.stop.load(Ordering::Acquire));

        // Active lease immediately fails with StoppedByUser and tears down cleanly.
        let err = engine
            .handle(Some(1), None, Some("driver"), key_act("d"))
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(!backend.stop.load(Ordering::Acquire));
        assert!(!backend.state.lock().unwrap().display_awake);
        assert!(!backend.state.lock().unwrap().control_active);
        assert_eq!(
            backend.state.lock().unwrap().overlay_history.last(),
            Some(&None)
        );
    }

    #[test]
    fn racing_call_after_explicit_stop_does_not_silently_auto_reacquire() {
        use crate::engine::EXPLICIT_STOP_COOLDOWN_SECS;

        let (engine, backend, clock, _tmp) = make_engine();
        let t0 = std::time::Instant::now();

        // 1. Explicit stop via double-Esc during active control lease.
        engine
            .handle(Some(1), None, Some("driver"), key_act("a"))
            .unwrap();
        assert!(!backend.kill_switch.on_physical_esc_at(t0));
        assert!(
            backend
                .kill_switch
                .on_physical_esc_at(t0 + std::time::Duration::from_millis(200))
        );
        let err = engine
            .handle(Some(1), None, Some("driver"), key_act("b"))
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // Racing parallel calls 500 ms later (same or different client) must NOT silently
        // auto-reacquire a lease in Open mode.
        clock.advance(Duration::milliseconds(500));
        let racing_act = engine
            .handle(Some(1), None, Some("driver"), key_act("c"))
            .unwrap_err();
        assert_eq!(racing_act.code, ErrorCode::StoppedByUser);
        let racing_other = engine
            .handle(
                Some(2),
                None,
                Some("parallel"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(racing_other.code, ErrorCode::StoppedByUser);

        // Explicit `session_start` clears the cooldown immediately.
        let started = engine
            .handle(
                Some(1),
                None,
                Some("driver"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        assert!(matches!(started, RpcResult::Session { .. }));
        assert!(backend.kill_switch.is_control_active());

        // 2. Explicit stop via floating Stop button.
        assert!(backend.kill_switch.trigger_stop_button());
        let err = engine
            .handle(
                Some(1),
                None,
                Some("driver"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // Still blocked 500 ms later.
        clock.advance(Duration::milliseconds(500));
        assert_eq!(
            engine
                .handle(Some(1), None, Some("driver"), key_act("d"))
                .unwrap_err()
                .code,
            ErrorCode::StoppedByUser
        );

        // After cooldown elapses, auto-start works again without requiring session_start.
        clock.advance(Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS));
        engine
            .handle(Some(1), None, Some("driver"), key_act("e"))
            .unwrap();

        // 3. Explicit stop via `desktop stop` RPC (`RpcMethod::Stop`).
        let stop_res = engine
            .handle(Some(9), None, Some("cli"), RpcMethod::Stop)
            .unwrap();
        assert!(matches!(
            stop_res,
            RpcResult::Stopped {
                had_active_session: true
            }
        ));
        clock.advance(Duration::milliseconds(500));
        assert_eq!(
            engine
                .handle(Some(1), None, Some("driver"), key_act("f"))
                .unwrap_err()
                .code,
            ErrorCode::StoppedByUser
        );
        // Explicit `session_start` immediately resumes.
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("driver"),
                    RpcMethod::SessionStart(SessionStartParams::default()),
                )
                .is_ok()
        );
    }

    #[test]
    fn mid_batch_backend_stop_tears_down_lease_and_blocks_racing_call() {
        let (engine, backend, clock, _tmp) = make_engine();

        // Start a session and run a 2-step batch where the 2nd step (drag) hits a mid-step
        // physical stop inside the backend.
        engine
            .handle(
                Some(1),
                None,
                Some("driver"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();

        backend.state.lock().unwrap().stop_on_drag = true;
        let res = match engine
            .handle(
                Some(1),
                None,
                Some("driver"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Key {
                            combo: "a".into(),
                            repeat: 1,
                            confirm: false,
                        },
                        ActionStep::Drag {
                            from: Target::Point {
                                x: 10.0,
                                y: 10.0,
                                display: None,
                            },
                            to: Target::Point {
                                x: 50.0,
                                y: 50.0,
                                display: None,
                            },
                            modifiers: vec![],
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
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(res.completed, 1);
        assert!(res.stopped_early);
        assert!(res.released);
        assert_eq!(res.error.unwrap().code, ErrorCode::StoppedByUser);
        assert!(!backend.state.lock().unwrap().control_active);
        assert!(!backend.state.lock().unwrap().display_awake);
        assert!(!backend.stop.load(Ordering::Acquire));

        // Racing call 500 ms later must not silently auto-reacquire.
        clock.advance(Duration::milliseconds(500));
        assert_eq!(
            engine
                .handle(Some(2), None, Some("racer"), key_act("Return"))
                .unwrap_err()
                .code,
            ErrorCode::StoppedByUser
        );
    }

    #[test]
    fn delayed_call_after_unreaped_stop_does_not_inherit_stale_cooldown() {
        let (engine, backend, clock, _tmp) = make_engine();

        // Client 1 starts a control lease and user triggers Stop at t=1s, then no RPC arrives
        // for 15 minutes (past both the 5s cooldown and the 10m lease TTL).
        engine
            .handle(Some(1), None, Some("driver"), key_act("a"))
            .unwrap();
        clock.advance(Duration::seconds(1));
        assert!(backend.kill_switch.trigger_stop_button());

        clock.advance(Duration::minutes(15));
        assert!(
            engine
                .handle(Some(2), None, Some("fresh"), key_act("b"))
                .is_ok(),
            "unrelated call 15 minutes after stop must not fail with a fresh cooldown"
        );

        // Likewise, 60 seconds after an un-reaped stop (before lease TTL expiry), an unrelated
        // client should not be blocked by a stale cooldown.
        assert!(backend.kill_switch.trigger_stop_button());
        clock.advance(Duration::seconds(60));
        assert!(
            engine
                .handle(Some(3), None, Some("other"), key_act("c"))
                .is_ok(),
            "unrelated client 60 seconds after stop should not hit stale cooldown"
        );
    }

    #[test]
    fn session_end_after_stop_preserves_cooldown_and_clears_flag() {
        let (engine, backend, clock, _tmp) = make_engine();

        engine
            .handle(
                Some(1),
                None,
                Some("driver"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        assert!(backend.kill_switch.trigger_stop_button());

        // Client 1 calls session_end before another RPC sees stop_flag.
        engine
            .handle(Some(1), None, Some("driver"), RpcMethod::SessionEnd)
            .unwrap();
        assert!(!backend.stop.load(Ordering::Acquire));

        // A racing call 500 ms later must still honor the explicit-stop cooldown.
        clock.advance(Duration::milliseconds(500));
        assert_eq!(
            engine
                .handle(Some(2), None, Some("racer"), key_act("a"))
                .unwrap_err()
                .code,
            ErrorCode::StoppedByUser
        );
    }

    #[test]
    fn open_app_passes_focus_mode_and_reports_background_execution() {
        let (engine, backend, _, _tmp) = make_engine();

        for (mode, expect_bg) in [
            (FocusMode::Background, true),
            (FocusMode::Auto, true),
            (FocusMode::Foreground, false),
        ] {
            let act = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![ActionStep::OpenApp {
                            app: "Notes".into(),
                            confirm: false,
                        }],
                        after: PostAction::None,
                        expect_snapshot: None,
                        focus_mode: mode,
                        release_after: false,
                        dry_run: false,
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => r,
                _ => unreachable!(),
            };
            assert_eq!(act.completed, 1);
            assert_eq!(act.steps[0].op, "open_app");
            assert_eq!(act.steps[0].used_background, expect_bg);
        }

        assert_eq!(
            backend.state.lock().unwrap().open_app_calls,
            vec![
                ("Notes".into(), FocusMode::Background),
                ("Notes".into(), FocusMode::Auto),
                ("Notes".into(), FocusMode::Foreground),
            ]
        );
    }

    #[test]
    fn compound_act_read_text_and_release_after() {
        let (engine, backend, _, _tmp) = make_engine();

        let act = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e3".into(),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::ReadText {
                            mode: ReadTextMode::Value,
                            ref_id: Some("@e2".into()),
                            window_id: Some(101),
                            confirm: false,
                        },
                        ActionStep::ReadText {
                            mode: ReadTextMode::Clipboard,
                            ref_id: None,
                            window_id: None,
                            confirm: false,
                        },
                        ActionStep::Menu {
                            app: "Notes".into(),
                            path: vec!["File".into(), "New Note".into()],
                            confirm: false,
                        },
                    ],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: true,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };

        assert_eq!(act.completed, 4);
        assert_eq!(act.total, 4);
        assert!(act.error.is_none());
        assert!(act.released);
        assert!(act.snapshot.is_some());
        assert_eq!(act.steps[1].op, "read_text");
        assert!(act.steps[1].used_background);
        assert_eq!(act.steps[1].text.as_deref(), Some("mock-Value-@e2"));
        assert!(act.steps[1].detail.contains("mock-Value-@e2"));
        assert_eq!(act.steps[2].text.as_deref(), Some("mock-Clipboard-focused"));
        assert!(act.steps[2].detail.contains("mock-Clipboard-focused"));

        // Lease was released cleanly: display_awake and control_active are false and another
        // client can immediately acquire (no explicit-stop cooldown on clean release_after).
        assert!(!backend.state.lock().unwrap().display_awake);
        assert!(!backend.state.lock().unwrap().control_active);
        assert!(
            engine
                .handle(
                    Some(2),
                    None,
                    Some("agent-2"),
                    RpcMethod::Snapshot(SnapshotParams::default()),
                )
                .is_ok()
        );
    }

    #[test]
    fn act_session_end_step_and_release_after_on_error() {
        let (engine, backend, _, _tmp) = make_engine();

        // ActionStep::SessionEnd { confirm: false } releases the lease inline and is idempotent with release_after.
        let act = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::ReadText {
                            mode: ReadTextMode::Selection,
                            ref_id: Some("@e2".into()),
                            window_id: None,
                            confirm: false,
                        },
                        ActionStep::SessionEnd { confirm: false },
                    ],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: true,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(act.completed, 2);
        assert!(act.released);
        assert_eq!(act.steps[1].op, "session_end");
        assert!(act.steps[1].used_background);
        assert!(!backend.state.lock().unwrap().display_awake);
        assert!(!backend.state.lock().unwrap().control_active);

        // On mid-batch failure, release_after=true still frees the lease so it never leaks.
        backend.state.lock().unwrap().ref_requires_focus = true;
        let failed = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: true,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(failed.completed, 0);
        assert!(failed.error.is_some());
        assert!(failed.released);
        assert!(!backend.state.lock().unwrap().display_awake);
        assert!(!backend.state.lock().unwrap().control_active);
        assert!(
            engine
                .handle(
                    Some(2),
                    None,
                    Some("agent-2"),
                    RpcMethod::Snapshot(SnapshotParams::default()),
                )
                .is_ok()
        );
    }

    #[test]
    fn read_text_enforces_app_policy_without_ref_and_session_end_preserves_after_scope() {
        let (engine, backend, _, _tmp) = make_engine();

        // Deny Notes: ActionStep::ReadText with no ref (focused app = Notes) must be blocked.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Open,
                    deny_apps: vec!["com.apple.Notes".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let denied = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::ReadText {
                        mode: ReadTextMode::Value,
                        ref_id: None,
                        window_id: None,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: true,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(denied.completed, 0);
        assert_eq!(denied.error.unwrap().code, ErrorCode::PolicyDenied);
        assert!(denied.released);
        assert!(!backend.state.lock().unwrap().control_active);

        // Reset policy, start a session scoped to Safari (NOT Notes).
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::PolicySet(PolicyConfig::default()),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("scoped".into()),
                    apps: Some(vec!["Safari".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();

        // Trailing SessionEnd with after=Snapshot must still enforce scoped_apps during after capture,
        // then release the lease afterward.
        let scoped = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::SessionEnd { confirm: false }],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(scoped.completed, 1);
        assert!(scoped.released);
        // Notes is out of the Safari-only scope, so after=Snapshot was rejected by scope before release.
        assert!(scoped.snapshot.is_none());
        assert!(!backend.state.lock().unwrap().display_awake);
        assert!(!backend.state.lock().unwrap().control_active);
    }

    #[test]
    fn mid_step_stop_tears_down_lease_and_marks_released() {
        use crate::engine::EXPLICIT_STOP_COOLDOWN_SECS;

        let (engine, backend, clock, _tmp) = make_engine();

        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        assert!(backend.state.lock().unwrap().display_awake);
        assert!(backend.state.lock().unwrap().control_active);

        // Simulate a backend input step returning StoppedByUser mid-step (without check_session_not_stopped).
        backend.state.lock().unwrap().stop_on_drag = true;
        let res = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Drag {
                        from: Target::Point {
                            x: 10.0,
                            y: 10.0,
                            display: None,
                        },
                        to: Target::Point {
                            x: 50.0,
                            y: 50.0,
                            display: None,
                        },
                        modifiers: vec![],
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: true,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(res.completed, 0);
        assert!(res.stopped_early);
        assert!(res.released);
        assert_eq!(res.error.unwrap().code, ErrorCode::StoppedByUser);
        assert!(!backend.state.lock().unwrap().display_awake);
        assert!(!backend.state.lock().unwrap().control_active);

        // Racing call within cooldown is rejected; after cooldown elapses (or via explicit
        // session_start), another client can acquire cleanly since the lease was torn down.
        assert_eq!(
            engine
                .handle(
                    Some(2),
                    None,
                    Some("agent-2"),
                    RpcMethod::Snapshot(SnapshotParams::default()),
                )
                .unwrap_err()
                .code,
            ErrorCode::StoppedByUser
        );
        clock.advance(Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS));
        assert!(
            engine
                .handle(
                    Some(2),
                    None,
                    Some("agent-2"),
                    RpcMethod::Snapshot(SnapshotParams::default()),
                )
                .is_ok()
        );
    }

    #[test]
    fn act_background_open_app_targets_opened_app_and_falls_back_when_no_window() {
        let (engine, backend, _, _tmp) = make_engine();
        let calc_app = AppInfo {
            name: "Calculator".into(),
            bundle_id: Some("com.apple.calculator".into()),
            pid: Some(2020),
            path: Some("/System/Applications/Calculator.app".into()),
            running: true,
        };
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(WindowInfo {
                id: 202,
                title: "Calculator".into(),
                app: calc_app.clone(),
                bounds: Rect {
                    x: 400.0,
                    y: 200.0,
                    width: 300.0,
                    height: 400.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });

        // 1. Background open_app("Calculator") + sleep + after=Snapshot must snapshot Calculator,
        //    NOT the frontmost Notes app.
        let act_snap = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::OpenApp {
                            app: "Calculator".into(),
                            confirm: false,
                        },
                        ActionStep::Sleep {
                            ms: 1,
                            confirm: false,
                        },
                    ],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let snap = act_snap.snapshot.expect("post-action snapshot returned");
        assert_eq!(snap.app.name, "Calculator");
        assert_eq!(snap.window_id, Some(202));
        assert_eq!(
            backend
                .state
                .lock()
                .unwrap()
                .snapshot_calls
                .last()
                .and_then(|p| p.app.as_deref()),
            Some("com.apple.calculator")
        );

        // 2. Background open_app("Calculator") + after=Screenshot and after=Annotated capture Calculator.
        let act_shot = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenApp {
                        app: "Calculator".into(),
                        confirm: false,
                    }],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert!(act_shot.screenshot.is_some());
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last(),
            Some(&(
                ScreenshotTarget::App {
                    app: "com.apple.calculator".into()
                },
                false
            ))
        );

        let act_ann = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenApp {
                        app: "Calculator".into(),
                        confirm: false,
                    }],
                    after: PostAction::Annotated,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let ann_shot = act_ann.screenshot.expect("annotated screenshot returned");
        assert!(ann_shot.snapshot_id.is_some());
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last(),
            Some(&(
                ScreenshotTarget::App {
                    app: "com.apple.calculator".into()
                },
                true
            ))
        );

        // 3. Opening an app that has no visible window yet falls back cleanly to frontmost (Notes).
        let act_no_win = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenApp {
                        app: "NoWindowApp".into(),
                        confirm: false,
                    }],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let fallback_snap = act_no_win
            .snapshot
            .expect("graceful fallback snapshot when app has no window");
        assert_eq!(fallback_snap.app.name, "Notes");
        assert_eq!(fallback_snap.window_id, Some(101));

        // 4. Menu Quit clears the tracked target so post-action snapshot falls back cleanly to Notes.
        let act_quit = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::OpenApp {
                            app: "Calculator".into(),
                            confirm: false,
                        },
                        ActionStep::Menu {
                            app: "Calculator".into(),
                            path: vec!["Calculator".into(), "Quit Calculator".into()],
                            confirm: false,
                        },
                    ],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let quit_snap = act_quit.snapshot.expect("fallback snapshot after quit");
        assert_eq!(quit_snap.app.name, "Notes");
        assert_eq!(quit_snap.window_id, Some(101));

        // 5. FocusWindow and ref-targeted Click/SetText target the touched window_id (202).
        let act_focus = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::FocusWindow {
                        window_id: 202,
                        confirm: false,
                    }],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let focus_snap = act_focus.snapshot.expect("focus_window post snapshot");
        assert_eq!(focus_snap.app.name, "Calculator");
        assert_eq!(focus_snap.window_id, Some(202));

        {
            let mut st = backend.state.lock().unwrap();
            st.resolved_ref_app = Some(calc_app);
            st.resolved_ref_window_id = Some(202);
        }
        let act_ref = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let ref_snap = act_ref.snapshot.expect("click ref post snapshot");
        assert_eq!(ref_snap.app.name, "Calculator");
        assert_eq!(ref_snap.window_id, Some(202));

        // 6. FocusWindow on a window ID that disappears before post-action snapshot falls back gracefully.
        {
            let mut st = backend.state.lock().unwrap();
            st.extra_windows.push(WindowInfo {
                id: 999,
                title: "Ephemeral".into(),
                app: sample_app(),
                bounds: Rect {
                    x: 100.0,
                    y: 80.0,
                    width: 600.0,
                    height: 400.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });
            st.vanish_window_on_focus = Some(999);
        }
        let act_vanished = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::FocusWindow {
                        window_id: 999,
                        confirm: false,
                    }],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let vanished_snap = act_vanished
            .snapshot
            .expect("graceful fallback when targeted window disappears");
        assert_eq!(vanished_snap.app.name, "Notes");
        assert_eq!(vanished_snap.window_id, Some(101));

        // 7. An app that only has a non-normal layer window (e.g. menu-bar extra at layer=25)
        //    is treated as having no usable window and falls back gracefully to frontmost (Notes).
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(WindowInfo {
                id: 205,
                title: String::new(),
                app: AppInfo {
                    name: "MenuBarOnly".into(),
                    bundle_id: Some("com.example.menubaronly".into()),
                    pid: Some(2050),
                    path: None,
                    running: true,
                },
                bounds: Rect {
                    x: 1200.0,
                    y: 0.0,
                    width: 24.0,
                    height: 24.0,
                },
                layer: 25,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });
        let act_menubar = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenApp {
                        app: "MenuBarOnly".into(),
                        confirm: false,
                    }],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let menubar_fallback = act_menubar
            .snapshot
            .expect("fallback snapshot when app only has layer!=0 windows");
        assert_eq!(menubar_fallback.app.name, "Notes");
        assert_eq!(menubar_fallback.window_id, Some(101));

        // 8. Wait(FocusedApp) overrides a prior ref target from another app.
        {
            let mut st = backend.state.lock().unwrap();
            st.resolved_ref_app = None;
            st.resolved_ref_window_id = Some(101);
            st.focused = Some(AppInfo {
                name: "Calculator".into(),
                bundle_id: Some("com.apple.calculator".into()),
                pid: Some(2020),
                path: Some("/System/Applications/Calculator.app".into()),
                running: true,
            });
        }
        let act_wait_switch = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e3".into(),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Wait {
                            until: WaitCondition::FocusedApp {
                                app: "Calculator".into(),
                            },
                            timeout_ms: 500,
                            confirm: false,
                        },
                    ],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let wait_snap = act_wait_switch
            .snapshot
            .expect("post-action snapshot after Wait(FocusedApp)");
        assert_eq!(wait_snap.app.name, "Calculator");
        assert_eq!(wait_snap.window_id, Some(202));
    }

    #[test]
    fn list_windows_supports_prefix_substring_ranking_and_keeps_policy_strict() {
        let (engine, backend, _, _tmp) = make_engine();
        let t3_beta = AppInfo {
            name: "T3 Code (Beta)".into(),
            bundle_id: Some("com.t3tools.t3code".into()),
            pid: Some(3001),
            path: Some("/Applications/T3 Code (Beta).app".into()),
            running: true,
        };
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(WindowInfo {
                id: 301,
                title: "agent-desktop".into(),
                app: t3_beta.clone(),
                bounds: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1200.0,
                    height: 800.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });

        // Substring / word-prefix lookup finds "T3 Code (Beta)" via app="T3 Code".
        let wins = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::ListWindows(desktop_proto::ListWindowsParams {
                    app: Some("T3 Code".into()),
                    include_displays: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Windows { windows, .. } => windows,
            _ => unreachable!(),
        };
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].id, 301);
        assert_eq!(wins[0].app.name, "T3 Code (Beta)");

        // Empty/whitespace query returns [].
        let empty = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::ListWindows(desktop_proto::ListWindowsParams {
                    app: Some("   ".into()),
                    include_displays: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Windows { windows, .. } => windows,
            _ => unreachable!(),
        };
        assert!(empty.is_empty());

        // When an exact "T3 Code" window also exists, exact is preferred over word-prefix.
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(WindowInfo {
                id: 302,
                title: "Stable".into(),
                app: AppInfo {
                    name: "T3 Code".into(),
                    bundle_id: Some("com.t3tools.t3code.stable".into()),
                    pid: Some(3002),
                    path: Some("/Applications/T3 Code.app".into()),
                    running: true,
                },
                bounds: Rect {
                    x: 10.0,
                    y: 10.0,
                    width: 1200.0,
                    height: 800.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });
        let exact_wins = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::ListWindows(desktop_proto::ListWindowsParams {
                    app: Some("T3 Code".into()),
                    include_displays: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Windows { windows, .. } => windows,
            _ => unreachable!(),
        };
        assert_eq!(
            exact_wins.iter().map(|w| w.id).collect::<Vec<_>>(),
            vec![302]
        );

        // Policy deny_apps = ["Code"] must NOT block "T3 Code (Beta)" (policy stays exact-only).
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Open,
                    deny_apps: vec!["Code".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let snap_allowed = engine.handle(
            Some(1),
            None,
            Some("agent"),
            RpcMethod::Snapshot(SnapshotParams {
                window_id: Some(301),
                ..SnapshotParams::default()
            }),
        );
        assert!(snap_allowed.is_ok());

        // Exact bundle_id in deny_apps DOES block "T3 Code (Beta)".
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Open,
                    deny_apps: vec!["com.t3tools.t3code".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let snap_denied = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Snapshot(SnapshotParams {
                    window_id: Some(301),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(snap_denied.code, ErrorCode::PolicyDenied);
    }

    #[test]
    fn annotated_screenshot_requests_bounds_while_default_snapshot_omits_them() {
        let (engine, backend, _, _tmp) = make_engine();

        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    annotate: true,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();

        let calls = backend.state.lock().unwrap().snapshot_calls.clone();
        assert_eq!(calls.len(), 2);
        assert!(
            !calls[0].include_bounds,
            "default snapshot must not request geometry bounds"
        );
        assert!(
            calls[1].include_bounds,
            "annotated screenshot must request bounds for Set-of-Marks boxes"
        );
    }

    #[test]
    fn background_hover_is_rejected_and_ref_scroll_routes_through_scroll_ref() {
        let (engine, backend, _, _tmp) = make_engine();

        let hover_act = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Hover {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(
            hover_act.error.as_ref().map(|e| e.code),
            Some(ErrorCode::RequiresFocus),
            "hover in background mode must fail fast instead of moving cursor"
        );

        let scroll_act = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Scroll {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        direction: ScrollDirection::Down,
                        amount: 4,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert!(scroll_act.error.is_none());
        assert!(scroll_act.steps[0].used_background);
        assert_eq!(
            backend.state.lock().unwrap().scroll_ref_calls,
            vec![(
                "@e3".into(),
                ScrollDirection::Down,
                4,
                FocusMode::Background
            )]
        );
    }

    #[test]
    fn wait_visual_change_uses_lightweight_signature_and_ui_wait_notifies_pid() {
        let (engine, backend, _, _tmp) = make_engine();
        backend.state.lock().unwrap().visual_sig = Some([50u8; 64]);

        let backend_bg = Arc::clone(&backend);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            backend_bg.state.lock().unwrap().visual_sig = Some([120u8; 64]);
        });

        let wait_res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::VisualChange {
                        target: ScreenshotTarget::Display { index: None },
                    },
                    timeout_ms: 500,
                    after: PostAction::None,
                }),
            )
            .unwrap();
        handle.join().unwrap();

        match wait_res {
            RpcResult::Wait { matched, .. } => assert!(matched),
            _ => unreachable!(),
        }
        let st = backend.state.lock().unwrap();
        assert!(
            st.visual_sig_calls >= 2,
            "visual wait should use lightweight capture_visual_signature"
        );
        assert!(
            st.capture_calls.is_empty(),
            "visual wait must not trigger full JPEG capture when capture_visual_signature is implemented"
        );
        drop(st);

        // Verify UI wait passes target app PID to wait_for_ui_event.
        let exists_res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::Exists {
                        query: "NonExistentWidget".into(),
                        role: None,
                        app: Some("Notes".into()),
                    },
                    timeout_ms: 40,
                    after: PostAction::None,
                }),
            )
            .unwrap();
        match exists_res {
            RpcResult::Wait { matched, .. } => assert!(!matched),
            _ => unreachable!(),
        }
        let waits = backend.state.lock().unwrap().ui_event_waits.clone();
        assert!(
            waits.contains(&Some(1234)),
            "expected wait_for_ui_event to receive Notes pid 1234, got {waits:?}"
        );
    }

    #[test]
    fn reap_expired_lease_tears_down_expired_and_stopped_leases_without_rpcs() {
        let (engine, backend, clock, _tmp) = make_engine();

        // Start a session with default TTL (10 minutes).
        engine
            .handle(
                Some(1),
                None,
                Some("remote-agent"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        assert!(backend.state.lock().unwrap().display_awake);
        assert!(
            !engine.reap_expired_lease(),
            "active lease must not be reaped before TTL"
        );
        assert!(backend.state.lock().unwrap().display_awake);

        // Advance past TTL: reaper tears down display_awake & overlay even with zero incoming RPCs.
        clock.advance(Duration::minutes(11));
        assert!(engine.reap_expired_lease(), "expired lease must be reaped");
        assert!(!backend.state.lock().unwrap().display_awake);
        assert_eq!(
            backend.state.lock().unwrap().overlay_history.last(),
            Some(&None)
        );
        assert!(
            !engine.reap_expired_lease(),
            "second reap should be a no-op"
        );

        // Now acquire an armed control lease and trip the physical kill-switch while idle.
        // Before TTL expires, reap_expired_lease must NOT clear stop_flag or remove the lease,
        // so in-flight steps can abort and the stopped owner still receives StoppedByUser.
        engine
            .handle(
                Some(2),
                None,
                Some("remote-agent-2"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert!(backend.state.lock().unwrap().control_active);

        backend.stop.store(true, Ordering::Release);
        assert!(
            !engine.reap_expired_lease(),
            "reaper must not prematurely clear stop_flag on a non-expired lease"
        );
        assert!(backend.stop.load(Ordering::Acquire));

        // Even past the 5s cooldown, the stopped owner's next RPC still receives StoppedByUser.
        clock.advance(Duration::seconds(10));
        let stopped_err = engine
            .handle(
                Some(2),
                None,
                Some("remote-agent-2"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(stopped_err.code, ErrorCode::StoppedByUser);
        assert!(!backend.stop.load(Ordering::Acquire));
        assert!(!backend.state.lock().unwrap().control_active);
        assert!(!backend.state.lock().unwrap().display_awake);
        assert_eq!(
            backend.state.lock().unwrap().overlay_history.last(),
            Some(&None)
        );
    }

    #[test]
    fn standalone_read_text_enforces_app_policy_and_session_scope() {
        use desktop_proto::ReadTextParams;

        let (engine, backend, _, _tmp) = make_engine();
        let calc_app = AppInfo {
            name: "Calculator".into(),
            bundle_id: Some("com.apple.calculator".into()),
            pid: Some(2020),
            path: Some("/System/Applications/Calculator.app".into()),
            running: true,
        };
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(WindowInfo {
                id: 202,
                title: "Calculator".into(),
                app: calc_app.clone(),
                bounds: Rect {
                    x: 400.0,
                    y: 200.0,
                    width: 300.0,
                    height: 400.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });

        // 1. deny_apps blocks Calculator via ref_id, window_id, and focused_app in Value & Selection
        //    modes while allowing Notes and allowing Clipboard mode.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Open,
                    deny_apps: vec!["com.apple.calculator".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();

        // ref_id pointing to denied Calculator (even though focused app is allowed Notes).
        backend.state.lock().unwrap().resolved_ref_app = Some(calc_app.clone());
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            let err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: Some("@e2".into()),
                        window_id: None,
                        mode,
                    }),
                )
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::PolicyDenied);
        }
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: Some("@e2".into()),
                        window_id: None,
                        mode: ReadTextMode::Clipboard,
                    }),
                )
                .is_ok()
        );

        // window_id pointing to denied Calculator (while focused app is allowed Notes).
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            let err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: Some(202),
                        mode,
                    }),
                )
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::PolicyDenied);
        }
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: Some(202),
                        mode: ReadTextMode::Clipboard,
                    }),
                )
                .is_ok()
        );

        // Allowed focused app (Notes) succeeds in Value and Selection modes.
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            assert!(
                engine
                    .handle(
                        Some(1),
                        None,
                        Some("agent-1"),
                        RpcMethod::ReadText(ReadTextParams {
                            ref_id: None,
                            window_id: None,
                            mode,
                        }),
                    )
                    .is_ok()
            );
        }

        // Focused app set to denied Calculator blocks focused_app (window_id: None),
        // unknown explicit window_id fails closed with NotFound instead of falling through
        // to focused_app, and Clipboard mode remains allowed.
        backend.state.lock().unwrap().focused = Some(calc_app.clone());
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            let err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: None,
                        mode,
                    }),
                )
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::PolicyDenied);
        }
        let missing_err = engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::ReadText(ReadTextParams {
                    ref_id: None,
                    window_id: Some(999),
                    mode: ReadTextMode::Value,
                }),
            )
            .unwrap_err();
        assert_eq!(missing_err.code, ErrorCode::NotFound);
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: None,
                        mode: ReadTextMode::Clipboard,
                    }),
                )
                .is_ok()
        );

        // 2. confirm_apps enforces confirmation dialog on standalone read_text.
        {
            let mut st = backend.state.lock().unwrap();
            st.focused = Some(sample_app());
            st.resolved_ref_app = None;
            st.confirm_result = false;
        }
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Open,
                    confirm_apps: vec!["com.apple.Notes".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        for params in [
            ReadTextParams {
                ref_id: Some("@e2".into()),
                window_id: None,
                mode: ReadTextMode::Value,
            },
            ReadTextParams {
                ref_id: None,
                window_id: Some(101),
                mode: ReadTextMode::Selection,
            },
            ReadTextParams {
                ref_id: None,
                window_id: None,
                mode: ReadTextMode::Value,
            },
        ] {
            let err = engine
                .handle(Some(1), None, Some("agent-1"), RpcMethod::ReadText(params))
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::PolicyDenied);
        }
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: None,
                        mode: ReadTextMode::Clipboard,
                    }),
                )
                .is_ok()
        );
        backend.state.lock().unwrap().confirm_result = true;
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: None,
                        mode: ReadTextMode::Value,
                    }),
                )
                .is_ok()
        );

        // 3. session_start(apps: ["Notes"]) rejects out-of-scope Calculator across ref_id,
        //    window_id, and focused_app in Value & Selection modes while allowing Notes & Clipboard.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::PolicySet(PolicyConfig::default()),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("scoped".into()),
                    apps: Some(vec!["Notes".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();

        backend.state.lock().unwrap().resolved_ref_app = Some(calc_app.clone());
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            let ref_err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: Some("@e2".into()),
                        window_id: None,
                        mode,
                    }),
                )
                .unwrap_err();
            assert_eq!(ref_err.code, ErrorCode::PolicyDenied);

            let win_err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: Some(202),
                        mode,
                    }),
                )
                .unwrap_err();
            assert_eq!(win_err.code, ErrorCode::PolicyDenied);

            assert!(
                engine
                    .handle(
                        Some(1),
                        None,
                        Some("agent-1"),
                        RpcMethod::ReadText(ReadTextParams {
                            ref_id: None,
                            window_id: Some(101),
                            mode,
                        }),
                    )
                    .is_ok()
            );
        }

        backend.state.lock().unwrap().focused = Some(calc_app);
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            let focused_err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: None,
                        mode,
                    }),
                )
                .unwrap_err();
            assert_eq!(focused_err.code, ErrorCode::PolicyDenied);

            // Unknown explicit window_id must return NotFound (never fall through to focused_app).
            let missing_win_err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: Some(99_999),
                        mode,
                    }),
                )
                .unwrap_err();
            assert_eq!(missing_win_err.code, ErrorCode::NotFound);

            // Allowed explicit window_id (Notes w101) succeeds even while out-of-scope Calculator is focused.
            assert!(
                engine
                    .handle(
                        Some(1),
                        None,
                        Some("agent-1"),
                        RpcMethod::ReadText(ReadTextParams {
                            ref_id: None,
                            window_id: Some(101),
                            mode,
                        }),
                    )
                    .is_ok()
            );
        }
        assert!(
            engine
                .handle(
                    Some(1),
                    None,
                    Some("agent-1"),
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id: None,
                        window_id: None,
                        mode: ReadTextMode::Clipboard,
                    }),
                )
                .is_ok()
        );
    }

    #[test]
    fn sticky_screenshot_target_persists_across_coordinate_act_batches_and_resets_cleanly() {
        let (engine, backend, _clock, _tmp) = make_engine();

        // 1. Focus window 101 with after=screenshot -> captures window 101 and latches sticky target.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::FocusWindow {
                        window_id: 101,
                        confirm: false,
                    }],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last().cloned(),
            Some((ScreenshotTarget::Window { window_id: 101 }, false))
        );

        // 2. Follow-up coordinate click/scroll/key/set_text without focus_window stays on window 101.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Click {
                            target: Target::Point {
                                x: 100.0,
                                y: 120.0,
                                display: None,
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Scroll {
                            target: Target::Point {
                                x: 100.0,
                                y: 120.0,
                                display: None,
                            },
                            direction: ScrollDirection::Down,
                            amount: 5,
                            confirm: false,
                        },
                        ActionStep::Key {
                            combo: "Return".into(),
                            repeat: 1,
                            confirm: false,
                        },
                        ActionStep::SetText {
                            ref_id: None,
                            query: None,
                            role: None,
                            app: None,
                            window_id: None,
                            timeout_ms: None,
                            text: "ok".into(),
                            replace: false,
                            submit: false,
                            method: TextMethod::Auto,
                            confirm: false,
                        },
                    ],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last().cloned(),
            Some((ScreenshotTarget::Window { window_id: 101 }, false))
        );

        // 3. after=annotated also honors sticky window 101.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    after: PostAction::Annotated,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last().cloned(),
            Some((ScreenshotTarget::Window { window_id: 101 }, true))
        );

        // 4. after=snapshot is NOT overridden by sticky screenshot target (targets focused window).
        backend.state.lock().unwrap().snapshot_calls.clear();
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Key {
                        combo: "Tab".into(),
                        repeat: 1,
                        confirm: false,
                    }],
                    after: PostAction::Snapshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        let last_snap = backend
            .state
            .lock()
            .unwrap()
            .snapshot_calls
            .last()
            .cloned()
            .expect("post-action snapshot call");
        assert_eq!(last_snap.app, None);
        assert_eq!(last_snap.window_id, None);

        // 5. Explicit display screenshot clears stickiness.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last().cloned(),
            Some((ScreenshotTarget::Display { index: None }, false))
        );

        // 6. Explicit window screenshot sets stickiness; explicit display point click clears it.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Point {
                            x: 100.0,
                            y: 120.0,
                            display: Some(0),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last().cloned(),
            Some((ScreenshotTarget::Display { index: None }, false))
        );

        // 7. Standalone Menu("Quit") clears stickiness; minimized sticky window falls back to display.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::FocusWindow {
                        window_id: 101,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Menu(desktop_proto::MenuParams {
                    app: "Notes".into(),
                    path: vec!["Notes".into(), "Quit".into()],
                }),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last().cloned(),
            Some((ScreenshotTarget::Display { index: None }, false))
        );

        // Re-latch an extra window (w303), then minimize it -> falls back cleanly to display.
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(WindowInfo {
                id: 303,
                app: AppInfo {
                    name: "Browser".into(),
                    bundle_id: Some("com.example.browser".into()),
                    pid: Some(777),
                    path: None,
                    running: true,
                },
                title: "Settings".into(),
                bounds: Rect {
                    x: 0.0,
                    y: 33.0,
                    width: 1200.0,
                    height: 800.0,
                },
                display_index: Some(0),
                focused: false,
                minimized: false,
                on_screen: true,
                layer: 0,
                alpha: 1.0,
            });
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 303 },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        backend.state.lock().unwrap().extra_windows[0].minimized = true;
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last().cloned(),
            Some((ScreenshotTarget::Display { index: None }, false))
        );
        backend.state.lock().unwrap().extra_windows.clear();

        // 8. Lease teardown resets stickiness so a new session does not inherit prior window target.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        engine
            .handle(Some(1), None, Some("agent-1"), RpcMethod::SessionEnd)
            .unwrap();
        engine
            .handle(
                Some(2),
                None,
                Some("agent-2"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last().cloned(),
            Some((ScreenshotTarget::Display { index: None }, false))
        );
    }

    #[test]
    fn session_end_writes_single_audit_record_per_release() {
        let (engine, backend, _clock, tmp) = make_engine();
        let audit_path = tmp.path().join("events.jsonl");
        let count_events = |sid: &str, event: &str| -> usize {
            std::fs::read_to_string(&audit_path)
                .unwrap_or_default()
                .lines()
                .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
                .filter(|v| {
                    v.get("session_id").and_then(|s| s.as_str()) == Some(sid)
                        && v.get("event").and_then(|e| e.as_str()) == Some(event)
                })
                .count()
        };

        // 1. Direct SessionStart + SessionEnd -> exactly 1 session_end, 0 stopped_by_user.
        let sid1 = match engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            _ => unreachable!(),
        };
        engine
            .handle(Some(1), Some(&sid1), Some("mcp"), RpcMethod::SessionEnd)
            .unwrap();
        assert_eq!(count_events(&sid1, "session_end"), 1);
        assert_eq!(count_events(&sid1, "stopped_by_user"), 0);

        // Unmatched SessionEnd writes 0 additional records.
        engine
            .handle(Some(1), Some(&sid1), Some("mcp"), RpcMethod::SessionEnd)
            .unwrap();
        assert_eq!(count_events(&sid1, "session_end"), 1);

        // 2. SessionEnd after physical kill-switch -> exactly 1 stopped_by_user, 0 session_end.
        let sid2 = match engine
            .handle(
                Some(2),
                None,
                Some("mcp"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            _ => unreachable!(),
        };
        backend.stop_flag().store(true, Ordering::Release);
        engine
            .handle(Some(2), Some(&sid2), Some("mcp"), RpcMethod::SessionEnd)
            .unwrap();
        assert_eq!(count_events(&sid2, "stopped_by_user"), 1);
        assert_eq!(count_events(&sid2, "session_end"), 0);

        // 3. Act with release_after: true -> exactly 1 session_end.
        let sid3 = match engine
            .handle(
                Some(3),
                None,
                Some("mcp"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            _ => unreachable!(),
        };
        engine
            .handle(
                Some(3),
                Some(&sid3),
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: true,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(count_events(&sid3, "session_end"), 1);

        // 4. Act with trailing ActionStep::SessionEnd { confirm: false } -> exactly 1 session_end.
        let sid4 = match engine
            .handle(
                Some(4),
                None,
                Some("mcp"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            _ => unreachable!(),
        };
        engine
            .handle(
                Some(4),
                Some(&sid4),
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::SessionEnd { confirm: false }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        assert_eq!(count_events(&sid4, "session_end"), 1);
    }

    #[test]
    fn capture_snapshot_strips_non_finite_bounds_so_rpc_json_roundtrips() {
        let (engine, backend, _, _tmp) = make_engine();
        backend.state.lock().unwrap().non_finite_snapshot_bounds = true;

        let res = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Snapshot(SnapshotParams {
                    include_bounds: true,
                    ..SnapshotParams::default()
                }),
            )
            .unwrap();
        let snap = match &res {
            RpcResult::Snapshot(s) => s,
            _ => unreachable!(),
        };
        assert!(snap.window_bounds.is_none());
        assert!(snap.root.bounds.is_none());
        assert!(snap.root.children[0].bounds.is_none());
        // Valid sibling bounds remain intact.
        assert!(snap.root.children[1].bounds.is_some());

        // Full RpcResponse must serialize without JSON null f64 fields and deserialize cleanly.
        let wire = serde_json::to_string(&desktop_proto::RpcResponse::ok(1, res)).unwrap();
        let decoded: desktop_proto::RpcResponse = serde_json::from_str(&wire).unwrap();
        assert!(decoded.into_result().is_ok());
    }

    #[test]
    fn window_and_region_screenshots_do_not_clobber_per_display_cache() {
        let (engine, backend, _, _tmp) = make_engine();
        // Display 0 is 1440x900 @ [0,0 1440x900]; sample window w101 is [100,80 800x600],
        // rendered as a 400x300 window screenshot (2:1 scale from image px to window points).
        backend.state.lock().unwrap().window_capture_size = Some((400, 300));

        // 1. Take a full native display-0 screenshot (populates shots_by_display[0] and last_shot).
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: Some(0) },
                    max_width: Some(0),
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();

        // 2. Take a window screenshot (updates last_shot ONLY; must NOT overwrite display 0).
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();

        // 3. Click with display: None -> maps against last_shot (window 400x300 @ [100,80 800x600]).
        //    (200, 150) is center of 400x300 -> global (100 + 400, 80 + 300) = (500, 380).
        // 4. Click with display: Some(0) -> maps against preserved display 0 (1440x900 @ [0,0]).
        //    (1200, 700) would have been OOB on the 400x300 window shot, and must map to (1200, 700)!
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Click {
                            target: Target::Point {
                                x: 200.0,
                                y: 150.0,
                                display: None,
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Point {
                                x: 1200.0,
                                y: 700.0,
                                display: Some(0),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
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

        // 5. Region screenshot also updates last_shot without overwriting display 0.
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Region {
                        x: 50.0,
                        y: 40.0,
                        width: 200.0,
                        height: 100.0,
                        display: Some(0),
                    },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Click {
                            target: Target::Point {
                                x: 10.0,
                                y: 20.0,
                                display: None,
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Point {
                                x: 1300.0,
                                y: 800.0,
                                display: Some(0),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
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

        // 6. App screenshot and post-action act(after=screenshot) also update last_shot without
        //    clobbering shots_by_display[0].
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::App {
                        app: "Notes".into(),
                    },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Point {
                            x: 100.0,
                            y: 75.0,
                            display: None,
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::Screenshot,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap();
        // Explicit nonexistent display: Some(1) must error with NotFound instead of falling through.
        let missing_disp_act = match engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Point {
                            x: 50.0,
                            y: 50.0,
                            display: Some(1),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(missing_disp_act.completed, 0);
        let missing_disp_err = missing_disp_act
            .error
            .expect("expected NotFound error for missing display 1");
        assert_eq!(missing_disp_err.code, ErrorCode::NotFound);
        assert!(missing_disp_err.message.contains("display 1"));

        let pts = backend.state.lock().unwrap().click_points.clone();
        assert_eq!(
            pts,
            vec![
                Point { x: 500.0, y: 380.0 },
                Point {
                    x: 1200.0,
                    y: 700.0
                },
                Point { x: 60.0, y: 60.0 },
                Point {
                    x: 1300.0,
                    y: 800.0
                },
                Point { x: 300.0, y: 230.0 },
            ]
        );
    }

    #[test]
    fn screenshot_max_width_downscales_and_maps_coordinates_accurately() {
        let (engine, backend, _, _tmp) = make_engine();
        // Simulate a 2x Retina display: 2880x1800 native pixels over 1440x900 display points.
        backend.state.lock().unwrap().display_capture_size = Some((2880, 1800));

        // 1. Default JPEG caps 2880x1800 -> 1280x800 while preserving 1440x900 display_bounds.
        let RpcResult::Screenshot(default_shot) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!((default_shot.width, default_shot.height), (1280, 800));
        assert_eq!(default_shot.display_bounds.width, 1440.0);
        assert_eq!(default_shot.display_bounds.height, 900.0);

        // Clicking center (640, 400) and quarter (320, 200) of the 1280x800 shot maps to exact
        // global display points (720, 450) and (360, 225).
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Click {
                            target: Target::Point {
                                x: 640.0,
                                y: 400.0,
                                display: None,
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Point {
                                x: 320.0,
                                y: 200.0,
                                display: None,
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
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

        // 2. Requesting max_width: Some(0) within the FrameRing TTL must NOT return the cached
        //    1280x800 frame; it returns full native 2880x1800 and maps (1440, 900) -> (720, 450).
        let RpcResult::Screenshot(native_shot) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    max_width: Some(0),
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!((native_shot.width, native_shot.height), (2880, 1800));

        // 3. Default PNG keeps existing fit_screenshot cap; max_width: Some(0) gives full native
        //    2880x1800; explicit max_width caps PNG too.
        let RpcResult::Screenshot(png_default) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    format: ImageFormat::Png,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(
            (png_default.width, png_default.height),
            desktop_proto::fit_screenshot(2880, 1800)
        );

        let RpcResult::Screenshot(png_native) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    format: ImageFormat::Png,
                    max_width: Some(0),
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!((png_native.width, png_native.height), (2880, 1800));

        let RpcResult::Screenshot(png_capped) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    format: ImageFormat::Png,
                    max_width: Some(960),
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!((png_capped.width, png_capped.height), (960, 600));

        // 4. Out-of-range max_width fails cleanly at RPC validation.
        let bad = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    max_width: Some(32),
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(bad.code, ErrorCode::InvalidInput);

        let pts = backend.state.lock().unwrap().click_points.clone();
        assert_eq!(
            pts,
            vec![Point { x: 720.0, y: 450.0 }, Point { x: 360.0, y: 225.0 },]
        );
    }

    #[test]
    fn audit_telemetry_records_errors_truncation_and_scoped_focus_hint_without_leaking_text() {
        let (engine, backend, _, tmp) = make_engine();
        let audit_path = tmp.path().join("events.jsonl");

        // 1. Start a scoped session limited to "Google Chrome" while focused app is "Notes".
        let sid = match engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::SessionStart(SessionStartParams {
                    apps: Some(vec!["Google Chrome".into()]),
                    reason: Some("test scoped hint".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            _ => unreachable!(),
        };

        // 2. Key step while Notes is focused must fail with PolicyDenied and a focus_window hint.
        let key_act = match engine
            .handle(
                Some(1),
                Some(&sid),
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Key {
                        combo: "Escape".into(),
                        repeat: 1,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let key_err = key_act.error.expect("expected scoped PolicyDenied");
        assert_eq!(key_err.code, ErrorCode::PolicyDenied);
        let hint = key_err.next.as_deref().unwrap_or("");
        assert!(
            hint.contains("focus_window")
                && hint.contains("focus_mode=\"foreground\"")
                && hint.contains("Google Chrome"),
            "expected focus_window + foreground open_app hint listing scoped app, got: {hint}"
        );

        // 3. Ref-less SetText with secret text must also give focus_window hint and NEVER log text.
        let secret_text = "SUPER_SECRET_PASSWORD_999";
        let text_act = match engine
            .handle(
                Some(1),
                Some(&sid),
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::SetText {
                        ref_id: None,
                        query: None,
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: None,
                        text: secret_text.into(),
                        replace: true,
                        submit: false,
                        method: TextMethod::Auto,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Foreground,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => r,
            _ => unreachable!(),
        };
        let text_err = text_act.error.expect("expected scoped PolicyDenied");
        assert_eq!(text_err.code, ErrorCode::PolicyDenied);
        assert!(
            text_err
                .next
                .as_deref()
                .unwrap_or("")
                .contains("focus_window")
        );

        // 4. Invalid sleep > 5000 ms fails RPC validation and writes structured rpc_error attributed
        //    to client 1's active session even when session_id is omitted.
        let sleep_err = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 6000,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap_err();
        assert_eq!(sleep_err.code, ErrorCode::InvalidInput);

        // 4b. Client 2 hitting LeaseBusy via foreground capture_screenshot_binary must NOT be
        //     attributed to client 1's session_id.
        let busy_bin = engine
            .capture_screenshot_binary(
                Some(2),
                None,
                Some("peer-2"),
                &ScreenshotParams {
                    focus_mode: FocusMode::Foreground,
                    ..ScreenshotParams::default()
                },
            )
            .unwrap_err();
        assert_eq!(busy_bin.code, ErrorCode::LeaseBusy);

        // 5. Truncated snapshot, zero-match find, and timed-out wait write structured telemetry.
        engine
            .handle(Some(1), Some(&sid), Some("mcp"), RpcMethod::SessionEnd)
            .unwrap();
        backend.state.lock().unwrap().snapshot_truncated = true;
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Find(FindParams {
                    query: "nonexistent-needle-xyz".into(),
                    role: None,
                    app: None,
                    window_id: None,
                    limit: 10,
                }),
            )
            .unwrap();
        let wait_res = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::Exists {
                        query: "never-appears".into(),
                        role: None,
                        app: None,
                    },
                    timeout_ms: 15,
                    after: PostAction::None,
                }),
            )
            .unwrap();
        assert!(matches!(wait_res, RpcResult::Wait { matched: false, .. }));

        // 6. Declining confirmation on session_start logs `session_denied` once with no duplicate `rpc_error`.
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Confirm,
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        backend.state.lock().unwrap().confirm_result = false;
        let denied = engine
            .handle(
                Some(9),
                None,
                Some("denied-caller"),
                RpcMethod::SessionStart(SessionStartParams {
                    apps: None,
                    reason: Some("confirm-deny-check".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(denied.code, ErrorCode::PolicyDenied);

        let raw = std::fs::read_to_string(&audit_path).unwrap();
        assert!(
            !raw.contains(secret_text),
            "typed text must never appear in audit log"
        );
        assert!(
            !raw.contains("nonexistent-needle-xyz"),
            "find query text must never appear in audit log"
        );
        let events: Vec<serde_json::Value> = raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        // Check failed act entry carries error_code, rpc, duration_ms, and failing step op.
        assert!(
            events.iter().any(|e| {
                e["event"] == "act"
                    && e["rpc"] == "act"
                    && e["error_code"] == "policy_denied"
                    && e["duration_ms"].is_u64()
                    && e["detail"]
                        .as_str()
                        .is_some_and(|d| d.contains("failed at step 0: key"))
            }),
            "expected enriched failed act audit entry, got: {events:#?}"
        );

        // Check client 1's failed RPC (invalid sleep) was attributed to client 1's session_id.
        assert!(
            events.iter().any(|e| {
                e["event"] == "rpc_error"
                    && e["rpc"] == "act"
                    && e["error_code"] == "invalid_input"
                    && e["session_id"] == sid
                    && e["duration_ms"].is_u64()
            }),
            "expected rpc_error entry attributed to client 1 sid, got: {events:#?}"
        );

        // Check client 2's capture_screenshot_binary LeaseBusy error did NOT inherit client 1's sid.
        assert!(
            events.iter().any(|e| {
                e["event"] == "rpc_error"
                    && e["rpc"] == "screenshot"
                    && e["caller"] == "peer-2"
                    && e["error_code"] == "lease_busy"
                    && e.get("session_id").is_none()
            }),
            "expected unattributed rpc_error for peer-2 LeaseBusy, got: {events:#?}"
        );

        // Check truncated snapshot wrote snapshot telemetry with truncated=true and node counts.
        assert!(
            events.iter().any(|e| {
                e["event"] == "snapshot"
                    && e["rpc"] == "snapshot"
                    && e["app"] == "Notes"
                    && e["window_id"] == 101
                    && e["truncated"] == true
                    && e["emitted_nodes"].as_u64().is_some()
                    && e["total_nodes"].as_u64().unwrap_or(0)
                        > e["emitted_nodes"].as_u64().unwrap_or(0)
            }),
            "expected truncated snapshot audit entry, got: {events:#?}"
        );

        // Check zero-match find and wait timeout telemetry.
        assert!(
            events.iter().any(|e| {
                e["event"] == "find"
                    && e["rpc"] == "find"
                    && e["detail"] == "0 matches"
                    && e["app"] == "Notes"
            }),
            "expected zero-match find audit entry, got: {events:#?}"
        );
        assert!(
            events.iter().any(|e| {
                e["event"] == "wait"
                    && e["rpc"] == "wait"
                    && e["detail"] == "timed_out"
                    && e["error_code"] == "timeout"
            }),
            "expected wait timeout audit entry, got: {events:#?}"
        );

        // Check denied session_start logged exactly one session_denied and zero rpc_error for denied-caller.
        let denied_events: Vec<&serde_json::Value> = events
            .iter()
            .filter(|e| e["caller"] == "denied-caller")
            .collect();
        assert_eq!(denied_events.len(), 1, "got: {denied_events:#?}");
        assert_eq!(denied_events[0]["event"], "session_denied");
        assert_eq!(denied_events[0]["error_code"], "policy_denied");
    }

    #[test]
    fn cold_non_foreground_annotated_screenshot_overlaps_snapshot_and_raw_capture() {
        let (engine, backend, _, _tmp) = make_engine();
        let rv = Arc::new(OverlapRendezvous::new(StdDuration::from_millis(750)));
        *backend.overlap_rendezvous.lock().unwrap() = Some(Arc::clone(&rv));

        let res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    annotate: true,
                    focus_mode: FocusMode::Background,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();

        let RpcResult::Screenshot(shot) = res else {
            panic!("expected Screenshot result");
        };
        assert!(
            rv.overlapped(),
            "cold non-foreground annotated screenshot must run snapshot and raw capture concurrently"
        );
        assert!(shot.snapshot_id.is_some());
        assert!(!shot.annotated_refs.is_empty());
        let st = backend.state.lock().unwrap();
        assert_eq!(st.capture_raw_calls, 1);
        assert_eq!(
            st.capture_calls.last(),
            Some(&(ScreenshotTarget::Window { window_id: 101 }, true))
        );
    }

    #[test]
    fn foreground_annotated_screenshot_stays_sequential_and_overlap_handles_errors_cleanly() {
        let (engine, backend, _, _tmp) = make_engine();

        // 1. Foreground annotated screenshot must NOT call capture_raw_frame (stays sequential).
        let fg = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    annotate: true,
                    focus_mode: FocusMode::Foreground,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        let RpcResult::Screenshot(fg_shot) = fg else {
            panic!("expected Screenshot result");
        };
        assert!(fg_shot.snapshot_id.is_some());
        assert_eq!(backend.state.lock().unwrap().capture_raw_calls, 0);

        // 2. Snapshot failure during overlapped capture falls back cleanly to unannotated frame.
        backend.state.lock().unwrap().fail_snapshot = true;
        let fallback = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    annotate: true,
                    focus_mode: FocusMode::Auto,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        let RpcResult::Screenshot(fb_shot) = fallback else {
            panic!("expected Screenshot result");
        };
        assert!(fb_shot.snapshot_id.is_none());
        assert!(fb_shot.annotated_refs.is_empty());
        assert_eq!(backend.state.lock().unwrap().capture_raw_calls, 1);

        // 3. Raw capture failure propagates cleanly without leaking the scoped snapshot thread.
        backend.state.lock().unwrap().fail_snapshot = false;
        backend.state.lock().unwrap().fail_capture = true;
        let err = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    annotate: true,
                    focus_mode: FocusMode::Background,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("mock capture failure"));
    }

    #[test]
    fn wait_visual_change_pins_capture_source_and_rebaselines_on_engine_fallback() {
        let (engine, backend, _, _tmp) = make_engine();
        let win_bounds = Rect {
            x: 100.0,
            y: 80.0,
            width: 800.0,
            height: 600.0,
        };
        {
            let mut st = backend.state.lock().unwrap();
            // Baseline comes from Stream with sig=40; next poll falls back to OneShot with sig=100
            // and identical bounds (simulated cross-engine renderer difference, NOT a real UI
            // change), followed by another static OneShot sample at sig=101. Must NOT false-positive.
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([40u8; 64]),
                source: VisualSource::Stream,
                bounds: Some(win_bounds),
            });
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([100u8; 64]),
                source: VisualSource::OneShot,
                bounds: Some(win_bounds),
            });
            st.visual_sig = Some([101u8; 64]);
        }

        let res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::VisualChange {
                        target: ScreenshotTarget::Window { window_id: 101 },
                    },
                    timeout_ms: 40,
                    after: PostAction::None,
                }),
            )
            .unwrap();
        match res {
            RpcResult::Wait { matched, .. } => assert!(
                !matched,
                "cross-engine Stream -> OneShot fallback with identical bounds must re-baseline instead of false-positiving"
            ),
            other => panic!("expected Wait result, got {other:?}"),
        }

        let sources = backend.state.lock().unwrap().visual_sig_sources.clone();
        assert_eq!(sources[0], None);
        assert_eq!(sources[1], Some(VisualSource::Stream));
        assert!(sources.len() >= 3 && sources[2] == Some(VisualSource::OneShot));

        // Window resize/move causing Stream -> OneShot fallback with changed bounds MUST match.
        {
            let mut st = backend.state.lock().unwrap();
            st.scripted_visual_samples.clear();
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([40u8; 64]),
                source: VisualSource::Stream,
                bounds: Some(win_bounds),
            });
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([40u8; 64]),
                source: VisualSource::OneShot,
                bounds: Some(Rect {
                    x: 100.0,
                    y: 80.0,
                    width: 960.0,
                    height: 600.0,
                }),
            });
        }
        let resized = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::VisualChange {
                        target: ScreenshotTarget::Window { window_id: 101 },
                    },
                    timeout_ms: 200,
                    after: PostAction::None,
                }),
            )
            .unwrap();
        match resized {
            RpcResult::Wait {
                matched, detail, ..
            } => {
                assert!(
                    matched,
                    "window resize during Stream -> OneShot fallback must match"
                );
                assert!(detail.contains("bounds"), "got detail: {detail}");
            }
            other => panic!("expected Wait result, got {other:?}"),
        }

        // Same-engine genuine change (OneShot 100 -> OneShot 140) still matches immediately.
        {
            let mut st = backend.state.lock().unwrap();
            st.scripted_visual_samples.clear();
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([100u8; 64]),
                source: VisualSource::OneShot,
                bounds: Some(win_bounds),
            });
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([140u8; 64]),
                source: VisualSource::OneShot,
                bounds: Some(win_bounds),
            });
        }
        let changed = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::VisualChange {
                        target: ScreenshotTarget::Window { window_id: 101 },
                    },
                    timeout_ms: 200,
                    after: PostAction::None,
                }),
            )
            .unwrap();
        match changed {
            RpcResult::Wait { matched, .. } => {
                assert!(matched, "real same-engine visual change must match");
            }
            other => panic!("expected Wait result, got {other:?}"),
        }
    }

    #[test]
    fn overlay_resolves_refs_tracks_ttl_upserts_and_clears_cleanly() {
        use crate::backend::ResolvedOverlayGeometry;
        use desktop_proto::{
            DEFAULT_OVERLAY_TTL_MS, OverlayItem, OverlayParams, OverlayStyle, OverlayTarget,
        };

        let (engine, backend, clock, _tmp) = make_engine();

        // 1. Render a ref-targeted callout (resolved to live bounds) + timed pointer.
        let res = engine
            .handle(
                Some(1),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![
                        OverlayItem {
                            id: Some("save-hint".into()),
                            target: OverlayTarget::Ref {
                                ref_id: "@e3".into(),
                            },
                            style: OverlayStyle::Callout,
                            label: Some("Click Save\u{202E}".into()),
                            color: Some("blue".into()),
                            ttl_ms: Some(4_000),
                            sticky: false,
                            dismissible: true,
                        },
                        OverlayItem {
                            id: None,
                            target: OverlayTarget::Point { x: 500.0, y: 300.0 },
                            style: OverlayStyle::Pointer,
                            label: Some("Here".into()),
                            color: None,
                            ttl_ms: Some(10_000),
                            sticky: false,
                            dismissible: false,
                        },
                    ],
                    clear: false,
                }),
            )
            .unwrap();
        match res {
            RpcResult::Overlay {
                active,
                ids,
                cleared,
            } => {
                assert_eq!(active, 2);
                assert_eq!(ids, vec!["save-hint", "ov-1"]);
                assert!(!cleared);
            }
            other => panic!("expected Overlay result, got {other:?}"),
        }

        // Verify @e3 was resolved to MockBackend's live Rect bounds and label was sanitized.
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.active_overlay_annotations.len(), 2);
            let first = &st.active_overlay_annotations[0];
            assert_eq!(first.id, "save-hint");
            assert_eq!(
                first.geometry,
                ResolvedOverlayGeometry::Rect(Rect {
                    x: 340.0,
                    y: 120.0,
                    width: 80.0,
                    height: 28.0,
                })
            );
            assert_eq!(first.label.as_deref(), Some("Click Save"));
            assert!(first.dismissible);
            assert_eq!(first.ttl_ms, Some(4_000));
            // Guide Mode overlay must NOT arm the control kill-switch or show the Stop pill.
            assert!(!st.control_active);
            assert!(st.overlay_history.is_empty());
        }

        // 2. Client disconnect does NOT wipe Guide Mode overlays (CLI calls disconnect right away).
        engine.on_client_disconnect(1);
        assert_eq!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .len(),
            2
        );

        // 3. Stale ref fails atomically without clobbering existing active overlays.
        backend.state.lock().unwrap().ref_gone = true;
        let stale_err = engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![OverlayItem {
                        id: None,
                        target: OverlayTarget::Ref {
                            ref_id: "@e3".into(),
                        },
                        style: OverlayStyle::Box,
                        label: None,
                        color: None,
                        ttl_ms: None,
                        sticky: false,
                        dismissible: false,
                    }],
                    clear: true,
                }),
            )
            .unwrap_err();
        assert_eq!(stale_err.code, ErrorCode::StaleRef);
        assert_eq!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .len(),
            2
        );
        backend.state.lock().unwrap().ref_gone = false;

        // 4. Advance clock by 5s -> "save-hint" (4s TTL) expires while "ov-1" (10s TTL) stays alive.
        clock.advance(Duration::seconds(5));
        engine.reap_expired_lease();
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.active_overlay_annotations.len(), 1);
            assert_eq!(st.active_overlay_annotations[0].id, "ov-1");
            assert_eq!(st.active_overlay_annotations[0].ttl_ms, Some(5_000));
        }

        // 5. Upserting an existing id replaces it in place.
        let upserted = engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![OverlayItem {
                        id: Some("ov-1".into()),
                        target: OverlayTarget::Rect {
                            x: 10.0,
                            y: 20.0,
                            width: 100.0,
                            height: 50.0,
                        },
                        style: OverlayStyle::Arrow,
                        label: Some("Updated".into()),
                        color: Some("#22C55E".into()),
                        ttl_ms: Some(2_000),
                        sticky: false,
                        dismissible: false,
                    }],
                    clear: false,
                }),
            )
            .unwrap();
        assert_eq!(
            upserted,
            RpcResult::Overlay {
                active: 1,
                ids: vec!["ov-1".into()],
                cleared: false,
            }
        );
        assert_eq!(
            backend.state.lock().unwrap().active_overlay_annotations[0]
                .label
                .as_deref(),
            Some("Updated")
        );

        // 6. Advancing past remaining 2s TTL -> reap clears annotations cleanly.
        clock.advance(Duration::seconds(3));
        engine.reap_expired_lease();
        {
            let st = backend.state.lock().unwrap();
            assert!(st.active_overlay_annotations.is_empty());
            assert_eq!(st.overlay_clear_count, 1);
        }

        // 6b. Omitted ttl_ms without sticky defaults to DEFAULT_OVERLAY_TTL_MS (15s) and auto-expires.
        engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![OverlayItem {
                        id: Some("default-ttl".into()),
                        target: OverlayTarget::Point { x: 100.0, y: 100.0 },
                        style: OverlayStyle::Circle,
                        label: None,
                        color: None,
                        ttl_ms: None,
                        sticky: false,
                        dismissible: false,
                    }],
                    clear: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().active_overlay_annotations[0].ttl_ms,
            Some(DEFAULT_OVERLAY_TTL_MS)
        );
        clock.advance(Duration::milliseconds(DEFAULT_OVERLAY_TTL_MS as i64 + 1));
        engine.reap_expired_lease();
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .is_empty(),
            "overlay with omitted ttl_ms and sticky=false must auto-expire after default TTL"
        );
        assert_eq!(backend.state.lock().unwrap().overlay_clear_count, 2);

        // 7. sticky: true keeps an overlay persistent past default TTL until explicitly cleared.
        engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![OverlayItem {
                        id: Some("persist".into()),
                        target: OverlayTarget::Point { x: 100.0, y: 100.0 },
                        style: OverlayStyle::Circle,
                        label: None,
                        color: None,
                        ttl_ms: None,
                        sticky: true,
                        dismissible: false,
                    }],
                    clear: false,
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().active_overlay_annotations[0].ttl_ms,
            None
        );
        clock.advance(Duration::seconds(60));
        engine.reap_expired_lease();
        assert_eq!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .len(),
            1
        );

        let cleared = engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![],
                    clear: true,
                }),
            )
            .unwrap();
        assert_eq!(
            cleared,
            RpcResult::Overlay {
                active: 0,
                ids: vec![],
                cleared: true,
            }
        );
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .is_empty()
        );
        assert_eq!(backend.state.lock().unwrap().overlay_clear_count, 3);

        // 8. Emergency `desktop stop` also clears active Guide Mode overlays.
        engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![OverlayItem {
                        id: Some("emergency".into()),
                        target: OverlayTarget::Point { x: 20.0, y: 20.0 },
                        style: OverlayStyle::Box,
                        label: None,
                        color: None,
                        ttl_ms: None,
                        sticky: false,
                        dismissible: false,
                    }],
                    clear: false,
                }),
            )
            .unwrap();
        engine.trigger_stop(Some("user"));
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .is_empty()
        );
        assert_eq!(backend.state.lock().unwrap().overlay_clear_count, 4);

        // 9. User-dismissed overlay IDs stay dismissed and do not resurrect on later overlay calls.
        engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![OverlayItem {
                        id: Some("dismiss-me".into()),
                        target: OverlayTarget::Point { x: 40.0, y: 40.0 },
                        style: OverlayStyle::Callout,
                        label: Some("Dismissible".into()),
                        color: None,
                        ttl_ms: None,
                        sticky: false,
                        dismissible: true,
                    }],
                    clear: false,
                }),
            )
            .unwrap();
        backend
            .state
            .lock()
            .unwrap()
            .dismissed_overlay_ids
            .push("dismiss-me".into());
        let after_dismiss = engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![OverlayItem {
                        id: Some("keep-me".into()),
                        target: OverlayTarget::Point { x: 80.0, y: 80.0 },
                        style: OverlayStyle::Pointer,
                        label: None,
                        color: None,
                        ttl_ms: None,
                        sticky: false,
                        dismissible: false,
                    }],
                    clear: false,
                }),
            )
            .unwrap();
        assert_eq!(
            after_dismiss,
            RpcResult::Overlay {
                active: 1,
                ids: vec!["keep-me".into()],
                cleared: false,
            }
        );

        // 10. Backend failure leaves active_overlays untouched (no state divergence).
        backend.state.lock().unwrap().fail_overlay = true;
        let fail_err = engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![],
                    clear: true,
                }),
            )
            .unwrap_err();
        assert_eq!(fail_err.code, ErrorCode::Timeout);
        backend.state.lock().unwrap().fail_overlay = false;
        let still_kept = engine
            .handle(
                Some(2),
                None,
                Some("guide-agent"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![OverlayItem {
                        id: Some("second".into()),
                        target: OverlayTarget::Point { x: 90.0, y: 90.0 },
                        style: OverlayStyle::Box,
                        label: None,
                        color: None,
                        ttl_ms: None,
                        sticky: false,
                        dismissible: false,
                    }],
                    clear: false,
                }),
            )
            .unwrap();
        assert_eq!(
            still_kept,
            RpcResult::Overlay {
                active: 2,
                ids: vec!["keep-me".into(), "second".into()],
                cleared: false,
            }
        );
    }

    #[test]
    fn act_open_url_respects_focus_mode_dry_run_confirm_and_rejects_bad_schemes() {
        let (engine, backend, _clock, _tmp) = make_engine();

        // 1. dry_run plans open_url without invoking backend.open_url.
        let dry = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "https://www.youtube.com/watch?v=test".into(),
                        confirm: true,
                    }],
                    dry_run: true,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert!(dry.dry_run);
        assert_eq!(dry.completed, 1);
        assert_eq!(dry.steps[0].op, "open_url");
        assert!(dry.steps[0].detail.contains("https://www.youtube.com"));
        assert!(dry.steps[0].detail.contains("[confirm]"));
        assert!(backend.state.lock().unwrap().open_url_calls.is_empty());

        // 2. Auto/Foreground open_url launches with background=false.
        let auto_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "  https://www.youtube.com  ".into(),
                        confirm: false,
                    }],
                    focus_mode: FocusMode::Auto,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(auto_res.completed, 1);
        assert_eq!(auto_res.steps[0].op, "open_url");
        assert!(!auto_res.steps[0].used_background);
        assert!(
            auto_res.steps[0]
                .detail
                .contains("opened url https://www.youtube.com")
        );

        // 3. Background open_url launches with background=true.
        let bg_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "http://localhost:3000/status".into(),
                        confirm: false,
                    }],
                    focus_mode: FocusMode::Background,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(bg_res.completed, 1);
        assert!(bg_res.steps[0].used_background);
        assert_eq!(
            backend.state.lock().unwrap().open_url_calls,
            vec![
                ("https://www.youtube.com".to_string(), false),
                ("http://localhost:3000/status".to_string(), true),
            ]
        );

        // 4. Disallowed scheme is rejected before backend invocation.
        let bad_err = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "file:///etc/passwd".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(bad_err.code, ErrorCode::InvalidInput);
        assert_eq!(backend.state.lock().unwrap().open_url_calls.len(), 2);

        // 5. Session scoped_apps blocks open_url when default browser cannot be verified or is outside scope.
        let _ = engine.handle(Some(1), None, Some("agent"), RpcMethod::SessionEnd);
        engine
            .handle(
                Some(2),
                None,
                Some("scoped-agent"),
                RpcMethod::SessionStart(desktop_proto::SessionStartParams {
                    reason: Some("notes only".into()),
                    apps: Some(vec!["Notes".into()]),
                    ..desktop_proto::SessionStartParams::default()
                }),
            )
            .unwrap();
        let unverified_scoped = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "https://example.com".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(unverified_scoped.completed, 0);
        assert_eq!(
            unverified_scoped.error.unwrap().code,
            ErrorCode::PolicyDenied
        );

        // When default_url_app resolves to Safari, Notes-only scope still denies it, while deny_apps and confirm_apps enforce policy.
        let safari = AppInfo {
            name: "Safari".into(),
            bundle_id: Some("com.apple.Safari".into()),
            pid: None,
            path: Some("/Applications/Safari.app".into()),
            running: true,
        };
        backend.state.lock().unwrap().default_url_app = Some(safari.clone());
        let scoped_browser_err = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "https://example.com".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(scoped_browser_err.completed, 0);
        assert_eq!(
            scoped_browser_err.error.unwrap().code,
            ErrorCode::PolicyDenied
        );
        let _ = engine.handle(Some(2), None, Some("scoped-agent"), RpcMethod::SessionEnd);

        // deny_apps blocks open_url for the default browser.
        engine
            .handle(
                Some(3),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["Safari".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let denied_browser = match engine
            .handle(
                Some(3),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "https://example.com".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(denied_browser.completed, 0);
        assert_eq!(denied_browser.error.unwrap().code, ErrorCode::PolicyDenied);

        // confirm_apps triggers non-blocking confirmation before launching open_url.
        engine
            .handle(
                Some(3),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    confirm_apps: vec!["com.apple.Safari".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Cancel);
        let confirm_cancel = match engine
            .handle(
                Some(3),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "https://example.com".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(confirm_cancel.completed, 0);
        assert_eq!(confirm_cancel.steps[0].confirmed, Some(false));
        assert_eq!(confirm_cancel.error.unwrap().code, ErrorCode::PolicyDenied);
        assert_eq!(backend.state.lock().unwrap().open_url_calls.len(), 2);
    }

    #[test]
    fn act_set_clipboard_and_open_file_respect_validation_focus_mode_and_policy() {
        let (engine, backend, _clock, _tmp) = make_engine();

        // 1. set_clipboard executes in background without moving the cursor and dry_run skips write.
        let dry_cb = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::SetClipboard {
                        text: "hello clipboard".into(),
                        confirm: false,
                    }],
                    dry_run: true,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert!(dry_cb.dry_run);
        assert_eq!(dry_cb.steps[0].op, "set_clipboard");
        assert!(backend.state.lock().unwrap().clipboard_writes.is_empty());

        let write_cb = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::SetClipboard {
                        text: "copied text".into(),
                        confirm: false,
                    }],
                    focus_mode: FocusMode::Background,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(write_cb.completed, 1);
        assert!(write_cb.steps[0].used_background);
        assert_eq!(
            backend.state.lock().unwrap().clipboard_writes,
            vec!["copied text".to_string()]
        );

        // 2. open_file validates absolute paths and respects background + reveal + app options.
        let bad_rel = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "relative/path.txt".into(),
                        app: None,
                        reveal: false,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(bad_rel.code, ErrorCode::InvalidInput);

        let open_bg = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/report.pdf".into(),
                        app: Some("Preview".into()),
                        reveal: false,
                        confirm: false,
                    }],
                    focus_mode: FocusMode::Background,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(open_bg.completed, 1);
        assert_eq!(open_bg.steps[0].op, "open_file");
        assert!(open_bg.steps[0].used_background);
        assert_eq!(
            backend.state.lock().unwrap().open_file_calls,
            vec![(
                "/tmp/report.pdf".into(),
                Some("Preview".into()),
                false,
                true
            )]
        );

        // 3. deny_apps blocks open_file when default_file_app matches denied app, and even
        //    when an explicit app is unknown to find_app (synthetic policy check).
        backend.state.lock().unwrap().default_file_app = Some(AppInfo {
            name: "Preview".into(),
            bundle_id: Some("com.apple.Preview".into()),
            pid: None,
            path: None,
            running: false,
        });
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["Preview".into(), "SecretApp".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let denied = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/report.pdf".into(),
                        app: None,
                        reveal: false,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(denied.completed, 0);
        assert_eq!(denied.error.unwrap().code, ErrorCode::PolicyDenied);

        let denied_unfound_explicit = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/report.pdf".into(),
                        app: Some("SecretApp".into()),
                        reveal: false,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(denied_unfound_explicit.completed, 0);
        assert_eq!(
            denied_unfound_explicit.error.unwrap().code,
            ErrorCode::PolicyDenied
        );
    }

    #[test]
    fn open_file_reveal_policy_uses_parent_default_app_on_non_macos_and_finder_on_macos() {
        let (engine, backend, _clock, _tmp) = make_engine();

        let files_app = AppInfo {
            name: "Files".into(),
            bundle_id: Some("org.gnome.Nautilus".into()),
            pid: None,
            path: Some("/usr/bin/nautilus".into()),
            running: false,
        };
        let evince_app = AppInfo {
            name: "Document Viewer".into(),
            bundle_id: Some("org.gnome.Evince".into()),
            pid: None,
            path: Some("/usr/bin/evince".into()),
            running: false,
        };
        let firefox_app = AppInfo {
            name: "Firefox".into(),
            bundle_id: Some("org.mozilla.firefox".into()),
            pid: None,
            path: Some("/usr/bin/firefox".into()),
            running: false,
        };

        // 1. macOS preserves Finder lookup for reveal=true.
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["Finder".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let mac_reveal_denied = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(mac_reveal_denied.completed, 0);
        assert_eq!(
            mac_reveal_denied.error.unwrap().code,
            ErrorCode::PolicyDenied
        );
        assert_eq!(
            backend.state.lock().unwrap().find_app_calls,
            vec!["Finder".to_string()]
        );
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .default_file_app_calls
                .is_empty()
        );

        // 2. Switch to non-macOS backend: reveal=true queries default_file_app on parent dir, never Finder.
        {
            let mut st = backend.state.lock().unwrap();
            st.non_macos = true;
            st.find_app_calls.clear();
            st.default_file_app_calls.clear();
            st.default_url_app = Some(firefox_app.clone());
            st.default_file_apps_by_path
                .insert("/tmp/docs/report.pdf".into(), evince_app.clone());
            st.default_file_apps_by_path
                .insert("/tmp/docs".into(), files_app.clone());
            st.default_file_apps_by_path
                .insert("/".into(), files_app.clone());
            st.default_file_apps_by_path
                .insert("~".into(), files_app.clone());
            st.default_file_apps_by_path
                .insert("~/docs".into(), files_app.clone());
        }

        // Finder in deny_apps does NOT block Linux reveal=true; parent handler Files is allowed.
        for path in [
            "/tmp/docs/report.pdf",
            "/report.pdf",
            "/",
            "~/docs/report.pdf",
            "~/report.pdf",
            "~",
        ] {
            let res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![ActionStep::OpenFile {
                            file_path: path.into(),
                            app: None,
                            reveal: true,
                            confirm: false,
                        }],
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert_eq!(res.completed, 1, "expected reveal to succeed for {path}");
        }
        assert!(
            backend.state.lock().unwrap().find_app_calls.is_empty(),
            "non-macOS reveal=true must not query Finder"
        );
        assert_eq!(
            backend.state.lock().unwrap().default_file_app_calls,
            vec![
                "/tmp/docs".to_string(),
                "/".to_string(),
                "/".to_string(),
                "~/docs".to_string(),
                "~".to_string(),
                "~".to_string(),
            ]
        );

        // 3. deny_apps blocks non-macOS reveal=true (both dry_run and act) when Linux file manager is denied.
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["org.gnome.Nautilus".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let dry_denied = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    dry_run: true,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert!(dry_denied.dry_run);
        assert_eq!(dry_denied.completed, 0);
        assert_eq!(dry_denied.error.unwrap().code, ErrorCode::PolicyDenied);

        let reveal_denied = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(reveal_denied.completed, 0);
        assert_eq!(reveal_denied.error.unwrap().code, ErrorCode::PolicyDenied);

        // Opening the file without reveal uses the file's handler (Evince), which is still allowed.
        let open_non_reveal = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: false,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(open_non_reveal.completed, 1);

        // 4. confirm_apps triggers confirmation on non-macOS reveal=true (dry_run + cancel + approve).
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    confirm_apps: vec!["nautilus".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let dry_confirm = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    dry_run: true,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert!(dry_confirm.steps[0].detail.contains("[confirm]"));

        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Cancel);
        let confirm_cancel = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(confirm_cancel.completed, 0);
        assert_eq!(confirm_cancel.steps[0].confirmed, Some(false));
        assert_eq!(confirm_cancel.error.unwrap().code, ErrorCode::PolicyDenied);

        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Allow);
        let confirm_allow = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(confirm_allow.completed, 1);
        assert_eq!(confirm_allow.steps[0].confirmed, Some(true));

        // 5. Scoped session enforces scoped_apps for non-macOS reveal=true, open_file, and open_url.
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig::default()),
            )
            .unwrap();
        let _ = engine.handle(Some(1), None, Some("agent"), RpcMethod::SessionEnd);

        // Session scoped to Files + Firefox allows reveal=true and open_url, denies Evince open_file.
        engine
            .handle(
                Some(2),
                None,
                Some("scoped-linux"),
                RpcMethod::SessionStart(desktop_proto::SessionStartParams {
                    reason: Some("linux scoped test".into()),
                    apps: Some(vec![
                        "org.gnome.Nautilus".into(),
                        "org.mozilla.firefox".into(),
                    ]),
                    ..desktop_proto::SessionStartParams::default()
                }),
            )
            .unwrap();

        let scoped_reveal_ok = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-linux"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(scoped_reveal_ok.completed, 1);

        let scoped_url_ok = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-linux"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "https://example.com".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(scoped_url_ok.completed, 1);

        let scoped_evince_denied = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-linux"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: false,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(scoped_evince_denied.completed, 0);
        assert_eq!(
            scoped_evince_denied.error.unwrap().code,
            ErrorCode::PolicyDenied
        );

        // When default_file_app returns None for parent dir in a scoped session, reveal=true fails closed.
        let scoped_unknown_reveal_denied = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-linux"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/unmapped/dir/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(scoped_unknown_reveal_denied.completed, 0);
        assert_eq!(
            scoped_unknown_reveal_denied.error.unwrap().code,
            ErrorCode::PolicyDenied
        );

        // Out-of-scope file manager also fails in a Firefox-only session.
        let _ = engine.handle(Some(2), None, Some("scoped-linux"), RpcMethod::SessionEnd);
        engine
            .handle(
                Some(3),
                None,
                Some("firefox-only"),
                RpcMethod::SessionStart(desktop_proto::SessionStartParams {
                    reason: Some("firefox only".into()),
                    apps: Some(vec!["Firefox".into()]),
                    ..desktop_proto::SessionStartParams::default()
                }),
            )
            .unwrap();
        let out_of_scope_reveal = match engine
            .handle(
                Some(3),
                None,
                Some("firefox-only"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: "/tmp/docs/report.pdf".into(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(out_of_scope_reveal.completed, 0);
        assert_eq!(
            out_of_scope_reveal.error.unwrap().code,
            ErrorCode::PolicyDenied
        );
    }

    #[test]
    fn display_relative_drag_and_pointer_ops_work_without_cached_screenshot() {
        let (engine, backend, _, _tmp) = make_engine();
        // Add a diagonal secondary display d1 at [-1728, -1117 1728x1117].
        backend
            .state
            .lock()
            .unwrap()
            .extra_displays
            .push(DisplayInfo {
                index: 1,
                id: 2,
                main: false,
                bounds: Rect {
                    x: -1728.0,
                    y: -1117.0,
                    width: 1728.0,
                    height: 1117.0,
                },
                pixel_width: 3456,
                pixel_height: 2234,
                scale: 2.0,
            });

        // No screenshot has been taken for either display 0 or display 1.
        // Drag from d0 (100, 200) -> d1 (500, 300), click on d1 (250, 150), hover on d0 (40, 60).
        let RpcResult::Act(res) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Drag {
                            from: Target::Point {
                                x: 100.0,
                                y: 200.0,
                                display: Some(0),
                            },
                            to: Target::Point {
                                x: 500.0,
                                y: 300.0,
                                display: Some(1),
                            },
                            modifiers: vec![],
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Point {
                                x: 250.0,
                                y: 150.0,
                                display: Some(1),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Hover {
                            target: Target::Point {
                                x: 40.0,
                                y: 60.0,
                                display: Some(0),
                            },
                            confirm: false,
                        },
                    ],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(res.completed, 3, "error: {:?}", res.error);
        let st = backend.state.lock().unwrap();
        assert_eq!(
            st.drag_calls,
            vec![(
                Point { x: 100.0, y: 200.0 },
                Point {
                    x: -1228.0,
                    y: -817.0
                },
                FocusMode::Auto,
            )]
        );
        assert_eq!(
            st.click_points,
            vec![Point {
                x: -1478.0,
                y: -967.0
            }]
        );
        assert_eq!(
            st.hover_calls,
            vec![(Point { x: 40.0, y: 60.0 }, FocusMode::Auto)]
        );
        drop(st);

        // Out-of-bounds display-local coordinates on d1 fail cleanly with InvalidInput.
        let RpcResult::Act(oob) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Drag {
                        from: Target::Point {
                            x: 10.0,
                            y: 10.0,
                            display: Some(0),
                        },
                        to: Target::Point {
                            x: 2000.0,
                            y: 100.0,
                            display: Some(1),
                        },
                        modifiers: vec![],
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(oob.completed, 0);
        assert_eq!(oob.error.unwrap().code, ErrorCode::InvalidInput);

        // If a previously captured display is later unplugged, targeting it returns NotFound
        // instead of resolving against a stale shots_by_display cache entry.
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: Some(1) },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        backend.state.lock().unwrap().extra_displays.clear();
        let RpcResult::Act(unplugged) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Point {
                            x: 100.0,
                            y: 100.0,
                            display: Some(1),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(unplugged.completed, 0);
        assert_eq!(unplugged.error.unwrap().code, ErrorCode::NotFound);
    }

    #[test]
    fn move_window_op_moves_between_displays_supports_dry_run_and_enforces_policy() {
        let (engine, backend, _, _tmp) = make_engine();
        backend
            .state
            .lock()
            .unwrap()
            .extra_displays
            .push(DisplayInfo {
                index: 1,
                id: 2,
                main: false,
                bounds: Rect {
                    x: -1728.0,
                    y: -1117.0,
                    width: 1728.0,
                    height: 1117.0,
                },
                pixel_width: 3456,
                pixel_height: 2234,
                scale: 2.0,
            });
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(WindowInfo {
                id: 202,
                app: AppInfo {
                    name: "Terminal".into(),
                    bundle_id: Some("com.apple.Terminal".into()),
                    pid: Some(555),
                    path: None,
                    running: true,
                },
                title: "Shell".into(),
                bounds: Rect {
                    x: 100.0,
                    y: 80.0,
                    width: 800.0,
                    height: 600.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });

        // 1. Dry-run previews destination bounds on display 1 without mutating.
        let RpcResult::Act(dry) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::MoveWindow {
                        window_id: 202,
                        display: Some(1),
                        x: None,
                        y: None,
                        width: None,
                        height: None,
                        confirm: false,
                    }],
                    dry_run: true,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(dry.completed, 1, "error: {:?}", dry.error);
        assert_eq!(
            dry.steps[0].preview_bounds,
            Some(Rect {
                x: -1628.0,
                y: -1037.0,
                width: 800.0,
                height: 600.0,
            })
        );
        assert!(backend.state.lock().unwrap().move_window_calls.is_empty());

        // 2. Live move_window moves w202 to display 1 in background (Auto mode).
        let RpcResult::Act(moved) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::MoveWindow {
                        window_id: 202,
                        display: Some(1),
                        x: None,
                        y: None,
                        width: None,
                        height: None,
                        confirm: false,
                    }],
                    focus_mode: FocusMode::Auto,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(moved.completed, 1, "error: {:?}", moved.error);
        assert!(moved.steps[0].used_background);
        assert!(moved.steps[0].detail.contains("display 1"));
        assert_eq!(
            backend.state.lock().unwrap().move_window_calls,
            vec![RecordedMoveWindow {
                window_id: 202,
                position: Some(Point {
                    x: -1628.0,
                    y: -1037.0
                }),
                size: None,
                focus_mode: FocusMode::Auto,
            }]
        );

        // 3. Policy deny blocks move_window BEFORE invoking the backend.
        engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["Terminal".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let RpcResult::Act(denied) = engine
            .handle(
                Some(1),
                None,
                Some("mcp"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::MoveWindow {
                        window_id: 202,
                        display: Some(0),
                        x: None,
                        y: None,
                        width: None,
                        height: None,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(denied.completed, 0);
        assert_eq!(denied.error.unwrap().code, ErrorCode::PolicyDenied);
        assert_eq!(backend.state.lock().unwrap().move_window_calls.len(), 1);
    }
}
