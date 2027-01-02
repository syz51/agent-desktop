use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration as StdDuration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use chrono::DateTime;
use desktop_proto::{
    ActParams, ActResult, ActionStep, AppInfo, CancelSecretPromptParams, ClickMode,
    DEFAULT_DRY_RUN_OVERLAY_TTL_MS, DEFAULT_OVERLAY_TTL_MS, DEFAULT_QUERY_TARGET_TIMEOUT_MS,
    ElementAction, ErrorCode, ExcludeWindowsParams, FindParams, FocusMode, HostStatus, LeaseInfo,
    ListWindowsParams, MAX_OVERLAY_ITEMS, MAX_OVERLAY_LABEL_CHARS, MAX_READ_TEXT_CHARS,
    MAX_SECRET_PROMPT_TTL_SECS, MouseButton, OverlayColor, OverlayParams, OverlayStyle,
    OverlayTarget, Point, PolicyConfig, PolicyMode, PostAction, ReadTextMode, Rect,
    RequestSecretPromptParams, RpcError, RpcMethod, RpcResult, ScreenState, ScreenshotParams,
    ScreenshotResult, ScreenshotTarget, ScrollDirection, SecretPromptResult, SessionStartParams,
    Snapshot, SnapshotDiff, SnapshotParams, StepOutcome, StreamParams, Target, WaitCondition,
    best_matching_window, display_local_to_global, parse_key_combo, parse_modifiers,
    parse_overlay_color, plan_move_window, sanitize_text, screenshot_to_global, truncate_read_text,
    validate_open_file_path, validate_open_url,
};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::audit::{AuditEvent, AuditLog};
use crate::backend::{
    OccludingOverlay, PlatformBackend, RawScreenshot, ResolvedOverlayGeometry, ResolvedOverlayItem,
    SecretPromptCancel, SessionOutput, SessionOutputScopeGuard, current_session_output,
    enter_session_output_scope,
};
use crate::clock::{Clock, default_lease_ttl};
use crate::frame_ring::{DEFAULT_WARM_FRAME_TTL_MS, FrameKey, FrameRing};
use crate::kill_switch::PauseReason;
use crate::policy::{PolicyStore, check_app_policy};
use crate::stream_hub::{StreamHub, StreamSubscription};
use crate::tree::{
    collect_annotate_boxes, compute_snapshot_diff_with_aliases, find_in_snapshot,
    rewrite_snapshot_refs, snapshot_structural_fingerprint,
};

/// Threshold above which non-`act` RPCs (`snapshot`, `find`, `screenshot`, `read_text`, `menu`,
/// `wait`) emit a diagnostic telemetry record into `events.jsonl`.
const SLOW_RPC_AUDIT_MS: u64 = 250;

/// Cooldown (in seconds) after an explicit user stop (double-Esc, Stop button, or `desktop stop`)
/// during which `PolicyMode::Open` refuses to silently auto-reacquire a new lease for racing calls.
/// Calling explicit `session_start` always clears this cooldown immediately.
pub const EXPLICIT_STOP_COOLDOWN_SECS: i64 = 5;

/// Maximum number of concurrent per-session isolated virtual outputs allowed per `desktopd`
/// instance so runaway callers cannot exhaust compositor outputs.
pub const MAX_ISOLATED_OUTPUTS: usize = 16;

/// Maximum number of recently expired, stopped, or ended isolated session IDs remembered so stale
/// callers receive a clear error instead of silently falling back onto the shared desktop.
const MAX_REMEMBERED_TERMINATED_ISOLATED_SESSIONS: usize = 64;

std::thread_local! {
    static ACTIVE_ISOLATED_SESSION_ID: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn current_isolated_session_id() -> Option<String> {
    ACTIVE_ISOLATED_SESSION_ID.with(|cell| cell.borrow().clone())
}

struct IsolatedSessionScopeGuard {
    _output_guard: SessionOutputScopeGuard,
    prev_sid: Option<String>,
}

impl Drop for IsolatedSessionScopeGuard {
    fn drop(&mut self) {
        ACTIVE_ISOLATED_SESSION_ID.with(|cell| {
            *cell.borrow_mut() = self.prev_sid.take();
        });
    }
}

fn enter_isolated_session_scope(
    session_id: String,
    output: SessionOutput,
) -> IsolatedSessionScopeGuard {
    let output_guard = enter_session_output_scope(Some(output));
    let prev_sid = ACTIVE_ISOLATED_SESSION_ID.with(|cell| cell.replace(Some(session_id)));
    IsolatedSessionScopeGuard {
        _output_guard: output_guard,
        prev_sid,
    }
}

fn remember_bounded_id(queue: &mut VecDeque<String>, id: String) {
    if queue.iter().any(|existing| existing == &id) {
        return;
    }
    if queue.len() >= MAX_REMEMBERED_TERMINATED_ISOLATED_SESSIONS {
        queue.pop_front();
    }
    queue.push_back(id);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionAccess {
    /// Read-only observation (`snapshot`, `find`, `screenshot`, `read_text`, `wait`).
    /// Does not arm the physical kill-switch or show the Stop overlay by itself.
    Observe,
    /// Mutating desktop control (`act`, `menu`).
    /// Arms the physical kill-switch and shows the Stop overlay (when enabled in policy).
    Control,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ScreenshotAccess {
    /// Caller owns the active session (already owned or auto-acquired while idle).
    /// Updates session-scoped screenshot state (`last_shot`, `shots_by_display`,
    /// `sticky_screenshot_target`, and `last_snapshot` when annotated).
    SessionOwned(String),
    /// Another session holds the exclusive lease; this non-foreground capture runs in strictly
    /// read-only background mode without acquiring or mutating the active lease or its cached
    /// screenshot/snapshot state.
    ReadOnlyShared,
}

#[derive(Debug, Clone)]
struct ActiveLease {
    info: LeaseInfo,
    client_id: Option<u64>,
    /// Optional explicit app scope requested by the caller in `session_start(apps: [...])`.
    scoped_apps: Option<Vec<String>>,
    /// Access level of this lease (`Observe` for standalone read-only observation; `Control`
    /// once `session_start`, `act`, or `menu` arms the physical kill-switch and Stop overlay).
    access: SessionAccess,
    /// Sticky window/app target for `act(after: "screenshot" | "annotated")` when a batch has no
    /// explicit window/app/ref step (e.g. consecutive coordinate click/scroll/key batches after a
    /// window screenshot or `focus_window`). Scoped to this lease so teardown clears it cleanly.
    sticky_screenshot_target: Option<ActPostTarget>,
}

impl ActiveLease {
    fn is_control_armed(&self) -> bool {
        self.access == SessionAccess::Control
    }

    fn is_owned_by(&self, client_id: Option<u64>, session_id: Option<&str>) -> bool {
        session_id.is_some_and(|sid| sid == self.info.session_id)
            || (client_id.is_some() && self.client_id == client_id)
    }
}

/// Typed lifecycle state machine for the engine's single-writer desktop session.
///
/// Encoding `Idle`, `Active`, and `Cooldown` as mutually exclusive variants makes invalid
/// combinations (such as holding a lease alongside an active stop cooldown or carrying
/// `control_armed` without an active lease) unrepresentable at compile time.
#[derive(Debug, Clone, Default)]
enum SessionPhase {
    /// No active lease and no active explicit-stop cooldown.
    #[default]
    Idle,
    /// A single-writer lease is currently held.
    Active {
        lease: ActiveLease,
        /// If this session immediately superseded a user-stopped session (e.g. via explicit
        /// `session_start`), remember that stopped session ID so any in-flight batch/wait for it
        /// still aborts with `StoppedByUser`.
        superseded_stopped_session_id: Option<String>,
    },
    /// No active lease; an explicit user stop occurred and `PolicyMode::Open` refuses to
    /// silently auto-reacquire until `stopped_at + EXPLICIT_STOP_COOLDOWN_SECS` (or until an
    /// explicit `session_start` clears the cooldown immediately).
    Cooldown {
        stopped_at: DateTime<chrono::Utc>,
        stopped_session_id: String,
    },
}

impl SessionPhase {
    fn active_lease(&self) -> Option<&ActiveLease> {
        match self {
            Self::Active { lease, .. } => Some(lease),
            Self::Idle | Self::Cooldown { .. } => None,
        }
    }

    fn active_lease_mut(&mut self) -> Option<&mut ActiveLease> {
        match self {
            Self::Active { lease, .. } => Some(lease),
            Self::Idle | Self::Cooldown { .. } => None,
        }
    }

    fn is_active(&self) -> bool {
        matches!(self, Self::Active { .. })
    }

    fn take_active(&mut self) -> Option<ActiveLease> {
        match std::mem::take(self) {
            Self::Active { lease, .. } => Some(lease),
            other => {
                *self = other;
                None
            }
        }
    }

    fn enter_cooldown(&mut self, stopped_at: DateTime<chrono::Utc>, stopped_session_id: String) {
        *self = Self::Cooldown {
            stopped_at,
            stopped_session_id,
        };
    }

    fn is_cooldown_active(&self, now: DateTime<chrono::Utc>) -> bool {
        matches!(
            self,
            Self::Cooldown { stopped_at, .. }
                if now < *stopped_at + chrono::Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS)
        )
    }
}

/// Maximum number of overlay-occlusion warnings attached to a single screenshot or click outcome
/// so RPC payloads and HTTP `x-desktop-meta` headers stay compact.
const MAX_OVERLAY_WARNINGS: usize = 3;

#[derive(Debug, Clone)]
struct CachedShot {
    width: u32,
    height: u32,
    display_bounds: Rect,
    /// `true` when captured via `ScreenshotTarget::App` or `ScreenshotTarget::Window`, which
    /// omits `layer > 0` overlays on macOS single-window ScreenCaptureKit captures.
    window_scoped: bool,
    target_app_query: Option<String>,
    target_window_id: Option<u32>,
}

#[derive(Debug, Clone)]
struct ActiveOverlay {
    item: ResolvedOverlayItem,
    expires_at: Option<DateTime<chrono::Utc>>,
}

#[derive(Default)]
struct SessionPerceptionState {
    last_snapshot: Option<Snapshot>,
    last_snapshot_id: Option<String>,
    shots_by_display: HashMap<u32, CachedShot>,
    last_shot: Option<CachedShot>,
    last_shot_hash: Option<String>,
    frame_ring: FrameRing,
}

struct IsolatedSession {
    lease: ActiveLease,
    output: SessionOutput,
    perception: SessionPerceptionState,
}

#[derive(Default)]
struct EngineState {
    phase: SessionPhase,
    isolated_sessions: HashMap<String, IsolatedSession>,
    creating_isolated_outputs: HashSet<String>,
    creating_isolated_count: usize,
    expired_isolated_sessions: VecDeque<String>,
    stopped_isolated_sessions: VecDeque<String>,
    ended_isolated_sessions: VecDeque<String>,
    last_snapshot: Option<Snapshot>,
    last_snapshot_id: Option<String>,
    shots_by_display: HashMap<u32, CachedShot>,
    last_shot: Option<CachedShot>,
    last_shot_hash: Option<String>,
    frame_ring: FrameRing,
    active_overlays: Vec<ActiveOverlay>,
    next_overlay_seq: u64,
    external_excluded_windows: HashMap<u64, Vec<u32>>,
    pushed_external_excluded_windows: Vec<u32>,
}

impl EngineState {
    fn find_isolated_session_id(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
    ) -> Option<String> {
        if let Some(sid) = session_id
            && self.isolated_sessions.contains_key(sid)
        {
            return Some(sid.to_string());
        }
        if session_id.is_none()
            && let Some(cid) = client_id
        {
            return self
                .isolated_sessions
                .iter()
                .find(|(_, iso)| iso.lease.client_id == Some(cid))
                .map(|(sid, _)| sid.clone());
        }
        None
    }

    fn is_terminated_isolated_session(&self, sid: &str) -> bool {
        self.stopped_isolated_sessions.iter().any(|s| s == sid)
            || self.expired_isolated_sessions.iter().any(|s| s == sid)
            || self.ended_isolated_sessions.iter().any(|s| s == sid)
    }

    fn active_lease_for_scope(&self) -> Option<&ActiveLease> {
        if let Some(iso_sid) = current_isolated_session_id() {
            self.isolated_sessions.get(&iso_sid).map(|iso| &iso.lease)
        } else {
            self.phase.active_lease()
        }
    }

    fn active_lease_mut_for_scope(&mut self) -> Option<&mut ActiveLease> {
        if let Some(iso_sid) = current_isolated_session_id() {
            self.isolated_sessions
                .get_mut(&iso_sid)
                .map(|iso| &mut iso.lease)
        } else {
            self.phase.active_lease_mut()
        }
    }

    fn last_snapshot_for_scope(&self) -> Option<&Snapshot> {
        if let Some(iso_sid) = current_isolated_session_id() {
            self.isolated_sessions
                .get(&iso_sid)
                .and_then(|iso| iso.perception.last_snapshot.as_ref())
        } else {
            self.last_snapshot.as_ref()
        }
    }

    fn last_snapshot_id_for_scope(&self) -> Option<&str> {
        if let Some(iso_sid) = current_isolated_session_id() {
            self.isolated_sessions
                .get(&iso_sid)
                .and_then(|iso| iso.perception.last_snapshot_id.as_deref())
        } else {
            self.last_snapshot_id.as_deref()
        }
    }

    fn set_snapshot_for_scope(&mut self, snap: Snapshot) {
        if let Some(iso_sid) = current_isolated_session_id() {
            if let Some(iso) = self.isolated_sessions.get_mut(&iso_sid) {
                iso.perception.last_snapshot_id = Some(snap.snapshot_id.clone());
                iso.perception.last_snapshot = Some(snap);
            }
        } else {
            self.last_snapshot_id = Some(snap.snapshot_id.clone());
            self.last_snapshot = Some(snap);
        }
    }

    fn set_snapshot_id_for_scope(&mut self, snapshot_id: String) {
        if let Some(iso_sid) = current_isolated_session_id() {
            if let Some(iso) = self.isolated_sessions.get_mut(&iso_sid) {
                iso.perception.last_snapshot_id = Some(snapshot_id);
            }
        } else {
            self.last_snapshot_id = Some(snapshot_id);
        }
    }

    fn update_last_snapshot_if_matching_for_scope(&mut self, snap: Snapshot) {
        if let Some(iso_sid) = current_isolated_session_id() {
            if let Some(iso) = self.isolated_sessions.get_mut(&iso_sid)
                && iso.perception.last_snapshot_id.as_deref() == Some(snap.snapshot_id.as_str())
            {
                iso.perception.last_snapshot = Some(snap);
            }
        } else if self.last_snapshot_id.as_deref() == Some(snap.snapshot_id.as_str()) {
            self.last_snapshot = Some(snap);
        }
    }

    fn last_shot_for_scope(&self) -> Option<&CachedShot> {
        if let Some(iso_sid) = current_isolated_session_id() {
            self.isolated_sessions
                .get(&iso_sid)
                .and_then(|iso| iso.perception.last_shot.as_ref())
        } else {
            self.last_shot.as_ref()
        }
    }

    fn shots_by_display_mut_for_scope(&mut self) -> Option<&mut HashMap<u32, CachedShot>> {
        if let Some(iso_sid) = current_isolated_session_id() {
            self.isolated_sessions
                .get_mut(&iso_sid)
                .map(|iso| &mut iso.perception.shots_by_display)
        } else {
            Some(&mut self.shots_by_display)
        }
    }

    fn record_shot_for_scope(
        &mut self,
        display_idx: Option<u32>,
        cached_shot: CachedShot,
        hash: String,
        sticky_update: Option<ActPostTarget>,
    ) {
        if let Some(iso_sid) = current_isolated_session_id() {
            if let Some(iso) = self.isolated_sessions.get_mut(&iso_sid) {
                if let Some(idx) = display_idx {
                    iso.perception
                        .shots_by_display
                        .insert(idx, cached_shot.clone());
                }
                iso.perception.last_shot = Some(cached_shot);
                iso.perception.last_shot_hash = Some(hash);
                iso.lease.sticky_screenshot_target = sticky_update;
            }
        } else {
            if let Some(idx) = display_idx {
                self.shots_by_display.insert(idx, cached_shot.clone());
            }
            self.last_shot = Some(cached_shot);
            self.last_shot_hash = Some(hash);
            if let Some(lease) = self.phase.active_lease_mut() {
                lease.sticky_screenshot_target = sticky_update;
            }
        }
    }

    fn frame_ring_mut_for_scope(&mut self) -> Option<&mut FrameRing> {
        if let Some(iso_sid) = current_isolated_session_id() {
            self.isolated_sessions
                .get_mut(&iso_sid)
                .map(|iso| &mut iso.perception.frame_ring)
        } else {
            Some(&mut self.frame_ring)
        }
    }

    fn invalidate_all_frame_rings(&mut self, now: DateTime<chrono::Utc>) {
        self.frame_ring.invalidate_all(now);
        for iso in self.isolated_sessions.values_mut() {
            iso.perception.frame_ring.invalidate_all(now);
        }
    }
}

struct ActiveSecretPromptEntry {
    client_id: Option<u64>,
    cancel: Arc<SecretPromptCancel>,
}

#[derive(Default)]
struct SecretPromptCoordinator {
    active: HashMap<String, ActiveSecretPromptEntry>,
    queue: VecDeque<String>,
}

/// Core stateful engine shared by `desktopd` and unit/integration tests.
pub struct DesktopEngine {
    backend: Arc<dyn PlatformBackend>,
    clock: Arc<dyn Clock>,
    policy: PolicyStore,
    audit: AuditLog,
    stream_hub: Arc<StreamHub>,
    state: Mutex<EngineState>,
    /// Serializes overlay state updates with backend rendering/clearing so concurrent
    /// `overlay`, `reap_expired_lease`, and `trigger_stop` calls never reorder or leak overlays.
    overlay_op_lock: Mutex<()>,
    /// Serializes external window exclusion updates (`SetExcludedWindows` and client disconnects)
    /// so backend updates always match the latest computed union without holding `state` during I/O.
    external_exclusion_lock: Mutex<()>,
    /// Tracks active and queued native secret prompts independently of desktop control leases so
    /// `cancel_secret_prompt`, UDS disconnect, and daemon shutdown cancel prompts without blocking.
    secret_prompts: Mutex<SecretPromptCoordinator>,
    secret_prompts_cv: Condvar,
}

impl DesktopEngine {
    #[must_use]
    pub fn new(
        backend: Arc<dyn PlatformBackend>,
        clock: Arc<dyn Clock>,
        policy: PolicyStore,
        audit: AuditLog,
    ) -> Self {
        let stream_hub = StreamHub::new(Arc::clone(&backend), Arc::clone(&clock));
        Self {
            backend,
            clock,
            policy,
            audit,
            stream_hub,
            state: Mutex::new(EngineState::default()),
            overlay_op_lock: Mutex::new(()),
            external_exclusion_lock: Mutex::new(()),
            secret_prompts: Mutex::new(SecretPromptCoordinator::default()),
            secret_prompts_cv: Condvar::new(),
        }
    }

    /// Access the live change-gated screen and UI-event stream broadcast hub.
    #[must_use]
    pub fn stream_hub(&self) -> Arc<StreamHub> {
        Arc::clone(&self.stream_hub)
    }

    /// Close all active live stream subscriptions, cancel any open secret prompts, tear down
    /// any remaining per-session isolated outputs, and stop underlying capture feeds.
    pub fn shutdown_streams(&self) {
        self.cancel_all_secret_prompts();
        let remaining_isolated: Vec<IsolatedSession> = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let isolated_pairs: Vec<(String, IsolatedSession)> =
                st.isolated_sessions.drain().collect();
            let mut drained = Vec::with_capacity(isolated_pairs.len());
            for (sid, iso) in isolated_pairs {
                remember_bounded_id(&mut st.ended_isolated_sessions, sid);
                drained.push(iso);
            }
            drained
        };
        for iso in remaining_isolated {
            self.teardown_isolated_session(iso, "shutdown", None);
        }
        self.stream_hub.shutdown();
        self.backend.release_warm_stream(true);
    }

    /// Cancel an active or queued secret prompt by `request_id`. Returns `true` if a live prompt
    /// matched and was signalled to cancel.
    pub fn cancel_secret_prompt(&self, request_id: &str) -> bool {
        let key = request_id.trim();
        let cancel = {
            let coord = self
                .secret_prompts
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            coord.active.get(key).map(|e| Arc::clone(&e.cancel))
        };
        if let Some(token) = cancel {
            let transitioned = token.cancel();
            self.secret_prompts_cv.notify_all();
            transitioned
        } else {
            false
        }
    }

    /// Wake any secret-prompt queue waiters after an externally created [`SecretPromptCancel`]
    /// token is cancelled (e.g. UDS client disconnect or daemon shutdown before registration).
    pub fn notify_secret_prompt_waiters(&self) {
        self.secret_prompts_cv.notify_all();
    }

    /// Execute `RequestSecretPrompt` using a caller-supplied pre-created cancellation token so
    /// transport-level EOF or shutdown can cancel this specific request cleanly without racing
    /// against `spawn_blocking` startup or touching another client's prompt with the same ID.
    pub fn handle_request_secret_prompt_with_cancel(
        &self,
        client_id: Option<u64>,
        params: RequestSecretPromptParams,
        cancel: Arc<SecretPromptCancel>,
    ) -> Result<RpcResult, RpcError> {
        let rpc_start = Instant::now();
        let res = self.handle_request_secret_prompt_inner(client_id, params, cancel);
        if let Err(ref err) = res {
            self.record_rpc_error(
                "request_secret_prompt",
                client_id,
                None,
                None,
                err.code,
                rpc_start.elapsed().as_millis() as u64,
            );
        }
        res
    }
    /// Cancel every active or queued secret prompt (used on daemon shutdown).
    pub fn cancel_all_secret_prompts(&self) {
        let tokens: Vec<Arc<SecretPromptCancel>> = {
            let coord = self
                .secret_prompts
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            coord
                .active
                .values()
                .map(|e| Arc::clone(&e.cancel))
                .collect()
        };
        for token in tokens {
            token.cancel();
        }
        self.secret_prompts_cv.notify_all();
    }

    /// Validate policy, screen lock, and Screen Recording permission, then open a live
    /// change-gated frame + UI-event subscription without taking the single-writer control lease.
    pub fn subscribe_stream(&self, params: StreamParams) -> Result<StreamSubscription, RpcError> {
        self.subscribe_stream_for_request(None, None, params)
    }

    /// Scoped variant of [`Self::subscribe_stream`] that resolves any active per-session isolated
    /// output from `(client_id, session_id)`, rejects expired, stopped, or ended isolated sessions
    /// with the same semantics as other RPCs, runs Window/App policy checks inside that scope,
    /// renews the isolated session TTL, and subscribes [`StreamHub`] strictly inside that output
    /// scope.
    pub fn subscribe_stream_for_request(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        params: StreamParams,
    ) -> Result<StreamSubscription, RpcError> {
        let isolated_scope = self.resolve_isolated_scope_for_request(client_id, session_id)?;
        params.validate()?;
        let policy = self.policy.load()?;
        let mut needs_confirm = policy.mode == PolicyMode::Confirm;
        let mut target_label = "the screen".to_string();
        let is_isolated = isolated_scope.is_some();
        match &params.target {
            ScreenshotTarget::App { app } => {
                let info = self.find_app_or_synthetic(app)?;
                target_label = info.name.clone();
                let app_confirm = if is_isolated {
                    self.check_app_policy_read_only(&info, &policy, false)?
                } else {
                    check_app_policy(&policy, &info)?
                };
                if app_confirm {
                    needs_confirm = true;
                }
            }
            ScreenshotTarget::Window { window_id } => {
                target_label = format!("window w{window_id}");
                let wins = self.backend.windows(None)?;
                if let Some(win) = wins.into_iter().find(|w| w.id == *window_id) {
                    target_label = win.app.name.clone();
                    let app_confirm = if is_isolated {
                        self.check_app_policy_read_only(&win.app, &policy, false)?
                    } else {
                        check_app_policy(&policy, &win.app)?
                    };
                    if app_confirm {
                        needs_confirm = true;
                    }
                }
            }
            ScreenshotTarget::Display { .. } | ScreenshotTarget::Region { .. } => {}
        }
        if needs_confirm {
            let ok = self.backend.confirm_dialog(
                "agent-desktop confirmation",
                &format!("Allow live screen streaming of {target_label}?"),
            )?;
            if !ok {
                return Err(RpcError::with_next(
                    ErrorCode::PolicyDenied,
                    format!("user denied live streaming of {target_label}"),
                    "Ask the user or switch policy.toml mode to \"open\".",
                ));
            }
        }
        self.ensure_display_ready(true)?;
        self.stream_hub
            .subscribe_with_output(params, current_session_output())
    }

    /// Release any lease and external excluded window registrations held by a disconnected client
    /// immediately (eliminating stale PID locks, dangling isolated outputs, and stale companion HUD exclusions).
    pub fn on_client_disconnect(&self, client_id: u64) {
        let now = self.clock.now();
        let disconnected_isolated: Vec<IsolatedSession> = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st
                .phase
                .active_lease()
                .is_some_and(|l| l.client_id == Some(client_id))
            {
                let lease = st.phase.take_active().expect("checked above");
                let was_stopped =
                    lease.is_control_armed() && self.backend.stop_flag().load(Ordering::Acquire);
                if was_stopped {
                    let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
                    st.phase
                        .enter_cooldown(stop_time, lease.info.session_id.clone());
                    self.backend.stop_flag().store(false, Ordering::Release);
                    self.teardown_lease(&lease, "stopped_by_user", None);
                } else {
                    self.teardown_lease(&lease, "client_disconnect", None);
                }
            }
            let matching_sids: Vec<String> = st
                .isolated_sessions
                .iter()
                .filter(|(_, iso)| iso.lease.client_id == Some(client_id))
                .map(|(sid, _)| sid.clone())
                .collect();
            let mut drained = Vec::with_capacity(matching_sids.len());
            for sid in matching_sids {
                if let Some(iso) = st.isolated_sessions.remove(&sid) {
                    remember_bounded_id(&mut st.ended_isolated_sessions, sid);
                    drained.push(iso);
                }
            }
            drained
        };
        for iso in disconnected_isolated {
            self.teardown_isolated_session(iso, "client_disconnect", None);
        }

        let _excl_guard = self
            .external_exclusion_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let updated_union = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.external_excluded_windows.remove(&client_id).is_some() {
                let union = compute_external_excluded_union(&st.external_excluded_windows);
                if union != st.pushed_external_excluded_windows {
                    st.pushed_external_excluded_windows = union.clone();
                    st.invalidate_all_frame_rings(now);
                    Some(union)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(union) = updated_union {
            self.backend.set_external_excluded_windows(&union);
        }

        // Cancel any active or queued secret prompts owned by the disconnected client so a crashed
        // or timed-out caller never leaves a stale secret card floating on screen.
        let owned_secret_tokens: Vec<Arc<SecretPromptCancel>> = {
            let coord = self
                .secret_prompts
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            coord
                .active
                .values()
                .filter(|entry| entry.client_id == Some(client_id))
                .map(|entry| Arc::clone(&entry.cancel))
                .collect()
        };
        if !owned_secret_tokens.is_empty() {
            for token in owned_secret_tokens {
                token.cancel();
            }
            self.secret_prompts_cv.notify_all();
        }
    }

    fn reap_expired_isolated_sessions(&self) -> usize {
        let now = self.clock.now();
        let expired: Vec<IsolatedSession> = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let expired_sids: Vec<String> = st
                .isolated_sessions
                .iter()
                .filter(|(_, iso)| now >= iso.lease.info.expires_at)
                .map(|(sid, _)| sid.clone())
                .collect();
            let mut drained = Vec::with_capacity(expired_sids.len());
            for sid in expired_sids {
                if let Some(iso) = st.isolated_sessions.remove(&sid) {
                    remember_bounded_id(&mut st.expired_isolated_sessions, sid);
                    drained.push(iso);
                }
            }
            drained
        };
        let count = expired.len();
        for iso in expired {
            self.teardown_isolated_session(iso, "lease_expired", None);
        }
        count
    }

    fn teardown_isolated_session(
        &self,
        session: IsolatedSession,
        reason: &str,
        caller_override: Option<&str>,
    ) {
        let now = self.clock.now();
        let close_err = if reason == "stopped_by_user" {
            stopped_by_user_error()
        } else {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!(
                    "isolated session {:?} ended ({reason}) and output {:?} was removed",
                    session.lease.info.session_id, session.output.name
                ),
                "Call session_start with isolated_output=true to create a fresh isolated session.",
            )
        };
        self.stream_hub
            .close_output_feeds(&session.output.name, close_err);
        if let Err(err) = self.backend.remove_session_output(&session.output) {
            tracing::warn!(
                session_id = %session.lease.info.session_id,
                output = %session.output.name,
                reason,
                error = %err,
                "failed to remove per-session isolated output during teardown"
            );
        }
        self.stream_hub.emit_lease_changed(now, None, reason);
        if reason == "stopped_by_user" {
            self.stream_hub.emit_stopped_by_user(
                now,
                Some(session.lease.info.session_id.clone()),
                reason,
            );
        }
        let detail = format!("output={}", session.output.name);
        self.audit.record(AuditEvent {
            caller: caller_override.or(Some(&session.lease.info.owner)),
            session_id: Some(&session.lease.info.session_id),
            detail: Some(&detail),
            ..AuditEvent::new(now, reason)
        });
    }

    /// Proactively reap expired primary and isolated leases when no RPCs are arriving (e.g. an
    /// abandoned remote HTTP session), releasing display-awake, overlay, isolated outputs, and
    /// warm `SCStream` resources promptly.
    /// Deliberately leaves non-expired leases with a latched `stop_flag` intact so in-flight
    /// backend steps can abort and the stopped session is guaranteed to receive `StoppedByUser`.
    /// Returns `true` if any expired lease was torn down.
    pub fn reap_expired_lease(&self) -> bool {
        let reaped_primary = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let had_lease = st.phase.is_active();
            self.expire_lease_if_needed(&mut st);
            had_lease && !st.phase.is_active()
        };
        let reaped_isolated = self.reap_expired_isolated_sessions() > 0;
        let reaped_lease = reaped_primary || reaped_isolated;

        let _ov_guard = self
            .overlay_op_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dismissed = self.backend.take_dismissed_overlay_ids();
        let now = self.clock.now();
        let candidate = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut next = st.active_overlays.clone();
            next.retain(|o| {
                !dismissed.iter().any(|d| d == &o.item.id)
                    && o.expires_at.is_none_or(|exp| now < exp)
            });
            if next.len() != st.active_overlays.len() {
                let to_render = snapshot_active_overlays(&next, now);
                Some((next, to_render))
            } else {
                None
            }
        };
        if let Some((next_overlays, to_render)) = candidate {
            let res = if to_render.is_empty() {
                self.backend.clear_overlay_annotations()
            } else {
                self.backend.set_overlay_annotations(&to_render)
            };
            if res.is_ok() {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.active_overlays = next_overlays;
            }
        }
        reaped_lease
    }

    /// Trigger an immediate external stop (e.g. `desktop stop` CLI or SIGINT).
    pub fn trigger_stop(&self, caller: Option<&str>) -> bool {
        let now = self.clock.now();
        self.backend.stop_flag().store(true, Ordering::Release);
        let _ov_guard = self
            .overlay_op_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _ = self.backend.take_dismissed_overlay_ids();
        let (stopped_lease, stopped_isolated) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active_overlays.clear();
            let isolated_pairs: Vec<(String, IsolatedSession)> =
                st.isolated_sessions.drain().collect();
            let mut isolated = Vec::with_capacity(isolated_pairs.len());
            for (sid, iso) in isolated_pairs {
                remember_bounded_id(&mut st.stopped_isolated_sessions, sid);
                isolated.push(iso);
            }
            let primary = if let Some(lease) = st.phase.take_active() {
                let _ = self.backend.take_stop_triggered_at();
                st.phase.enter_cooldown(now, lease.info.session_id.clone());
                self.teardown_lease(&lease, "stopped_by_user", None);
                self.backend.stop_flag().store(false, Ordering::Release);
                Some(lease)
            } else {
                self.backend.set_control_active(false);
                self.backend.release_warm_stream(true);
                self.backend.stop_flag().store(false, Ordering::Release);
                None
            };
            (primary, isolated)
        };
        let _ = self.backend.clear_overlay_annotations();
        let had_isolated = !stopped_isolated.is_empty();
        for iso in stopped_isolated {
            self.teardown_isolated_session(iso, "stopped_by_user", caller);
        }
        if let Some(lease) = stopped_lease {
            self.audit.record(AuditEvent {
                caller,
                session_id: Some(&lease.info.session_id),
                detail: Some("explicit stop"),
                ..AuditEvent::new(now, "stop")
            });
            true
        } else {
            had_isolated
        }
    }

    /// Dispatch one RPC method on behalf of `(client_id, session_id, caller)`.
    pub fn handle(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
        method: RpcMethod,
    ) -> Result<RpcResult, RpcError> {
        let rpc_name = rpc_method_name(&method);
        let rpc_start = Instant::now();
        let res = self.handle_inner(client_id, session_id, caller, method, rpc_start);
        if let Err(ref err) = res
            // `handle_session_start` already writes a structured `session_denied` audit entry
            // when the user rejects confirmation; avoid double-recording `rpc_error`.
            && !(rpc_name == "session_start" && err.code == ErrorCode::PolicyDenied)
        {
            self.record_rpc_error(
                rpc_name,
                client_id,
                caller,
                session_id,
                err.code,
                rpc_start.elapsed().as_millis() as u64,
            );
        }
        res
    }

    fn record_rpc_error(
        &self,
        rpc_name: &'static str,
        client_id: Option<u64>,
        caller: Option<&str>,
        session_id: Option<&str>,
        code: ErrorCode,
        duration_ms: u64,
    ) {
        let active_sid = if session_id.is_none() {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.phase
                .active_lease()
                .filter(|l| client_id.is_some() && l.client_id == client_id)
                .map(|l| l.info.session_id.clone())
        } else {
            None
        };
        let sid = session_id.or(active_sid.as_deref());
        self.audit.record(AuditEvent {
            caller,
            session_id: sid,
            rpc: Some(rpc_name),
            duration_ms: Some(duration_ms),
            error_code: Some(error_code_label(code)),
            ..AuditEvent::new(self.clock.now(), "rpc_error")
        });
    }

    fn resolve_isolated_scope_for_request(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
    ) -> Result<Option<IsolatedSessionScopeGuard>, RpcError> {
        self.reap_expired_isolated_sessions();
        let now = self.clock.now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(iso_sid) = st.find_isolated_session_id(client_id, session_id)
            && let Some(iso) = st.isolated_sessions.get_mut(&iso_sid)
        {
            iso.lease.info.expires_at = now + default_lease_ttl();
            let output = iso.output.clone();
            return Ok(Some(enter_isolated_session_scope(iso_sid, output)));
        }
        if let Some(sid) = session_id {
            if st.stopped_isolated_sessions.iter().any(|s| s == sid) {
                return Err(stopped_by_user_error());
            }
            if st.expired_isolated_sessions.iter().any(|s| s == sid) {
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    format!(
                        "isolated session {sid:?} expired and its headless output was cleaned up"
                    ),
                    "Call session_start with isolated_output=true to create a fresh isolated session.",
                ));
            }
            if st.ended_isolated_sessions.iter().any(|s| s == sid) {
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    format!(
                        "isolated session {sid:?} has already ended and its headless output was cleaned up"
                    ),
                    "Call session_start with isolated_output=true to create a fresh isolated session.",
                ));
            }
        }
        Ok(None)
    }

    fn handle_inner(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
        method: RpcMethod,
        rpc_start: Instant,
    ) -> Result<RpcResult, RpcError> {
        let _isolated_scope = match &method {
            RpcMethod::ListWindows(_)
            | RpcMethod::Snapshot(_)
            | RpcMethod::Find(_)
            | RpcMethod::Screenshot(_)
            | RpcMethod::Act(_)
            | RpcMethod::ReadText(_)
            | RpcMethod::Menu(_)
            | RpcMethod::Wait(_)
            | RpcMethod::Overlay(_)
            | RpcMethod::Resume => {
                self.resolve_isolated_scope_for_request(client_id, session_id)?
            }
            _ => None,
        };
        match method {
            RpcMethod::Status => self.handle_status(),
            RpcMethod::RequestPermissions => {
                let _ = self.backend.request_permissions();
                self.handle_status()
            }
            RpcMethod::ListWindows(params) => self.handle_list_windows(params),
            RpcMethod::PolicyGet => Ok(RpcResult::Policy(self.policy.load()?)),
            RpcMethod::PolicySet(cfg) => {
                cfg.validate()?;
                self.policy.save(&cfg)?;
                self.backend
                    .configure_yield_pause(cfg.yield_on_mouse_move, cfg.mouse_deadband_px);
                self.audit.record(AuditEvent {
                    caller,
                    session_id,
                    rpc: Some("policy_set"),
                    detail: Some(match cfg.mode {
                        PolicyMode::Open => "open",
                        PolicyMode::Confirm => "confirm",
                    }),
                    ..AuditEvent::new(self.clock.now(), "policy_set")
                });
                Ok(RpcResult::Policy(cfg))
            }
            RpcMethod::Stop => {
                let had_active_session = self.trigger_stop(caller);
                Ok(RpcResult::Stopped { had_active_session })
            }
            RpcMethod::Resume => self.handle_resume(client_id, session_id, caller),
            RpcMethod::Stream(_) => Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                "stream requires a streaming transport connection",
                "Subscribe over UDS with RpcMethod::Stream or over HTTP POST /v1/stream.",
            )),
            RpcMethod::SessionStart(params) => self.handle_session_start(client_id, caller, params),
            RpcMethod::SessionEnd => self.handle_session_end(client_id, session_id, caller),
            RpcMethod::Snapshot(params) => {
                params.validate()?;
                let policy = self.policy.load()?;
                self.ensure_display_ready(false)?;
                let active_sid = self.ensure_active_session(
                    client_id,
                    session_id,
                    caller,
                    &policy,
                    SessionAccess::Observe,
                )?;
                let snap = self.capture_snapshot(&params, &policy)?;
                let elapsed_ms = rpc_start.elapsed().as_millis() as u64;
                if snap.truncated || elapsed_ms >= SLOW_RPC_AUDIT_MS {
                    self.audit.record(AuditEvent {
                        caller,
                        session_id: Some(&active_sid),
                        rpc: Some("snapshot"),
                        duration_ms: Some(elapsed_ms),
                        app: Some(&snap.app.name),
                        window_id: snap.window_id,
                        truncated: Some(snap.truncated),
                        emitted_nodes: Some(snap.emitted_nodes),
                        total_nodes: Some(snap.total_nodes),
                        ..AuditEvent::new(self.clock.now(), "snapshot")
                    });
                }
                Ok(RpcResult::Snapshot(Box::new(snap)))
            }
            RpcMethod::Find(params) => {
                params.validate()?;
                let policy = self.policy.load()?;
                self.ensure_display_ready(false)?;
                let active_sid = self.ensure_active_session(
                    client_id,
                    session_id,
                    caller,
                    &policy,
                    SessionAccess::Observe,
                )?;
                let (
                    snapshot_id,
                    matches,
                    app_name,
                    window_id,
                    truncated,
                    emitted_nodes,
                    total_nodes,
                ) = if let Some(fast) = self
                    .backend
                    .find_elements(&params, policy.redact_passwords)?
                {
                    self.ensure_app_allowed(&fast.app, &policy)?;
                    {
                        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.set_snapshot_id_for_scope(fast.snapshot_id.clone());
                    }
                    (
                        fast.snapshot_id,
                        fast.matches,
                        fast.app.name,
                        fast.window_id,
                        fast.truncated,
                        fast.emitted_nodes,
                        fast.total_nodes,
                    )
                } else {
                    let snap_params = SnapshotParams {
                        app: params.app.clone(),
                        window_id: params.window_id,
                        root_ref: None,
                        max_depth: Some(16),
                        max_nodes: Some(500),
                        focus_mode: FocusMode::Background,
                        include_bounds: false,
                    };
                    let snap = self.capture_snapshot(&snap_params, &policy)?;
                    let matches = find_in_snapshot(
                        &snap,
                        &params.query,
                        params.role.as_deref(),
                        params.limit,
                    );
                    (
                        snap.snapshot_id,
                        matches,
                        snap.app.name,
                        snap.window_id,
                        snap.truncated,
                        snap.emitted_nodes,
                        snap.total_nodes,
                    )
                };
                let elapsed_ms = rpc_start.elapsed().as_millis() as u64;
                if truncated || matches.is_empty() || elapsed_ms >= SLOW_RPC_AUDIT_MS {
                    let detail = format!("{} matches", matches.len());
                    self.audit.record(AuditEvent {
                        caller,
                        session_id: Some(&active_sid),
                        detail: Some(&detail),
                        rpc: Some("find"),
                        duration_ms: Some(elapsed_ms),
                        app: Some(&app_name),
                        window_id,
                        truncated: Some(truncated),
                        emitted_nodes: Some(emitted_nodes),
                        total_nodes: Some(total_nodes),
                        ..AuditEvent::new(self.clock.now(), "find")
                    });
                }
                Ok(RpcResult::Find {
                    snapshot_id,
                    matches,
                })
            }
            RpcMethod::Screenshot(params) => {
                let (mut meta, raw_bytes) =
                    self.execute_screenshot_raw(client_id, session_id, caller, &params, rpc_start)?;
                meta.data_base64 = raw_bytes.map(|b| BASE64.encode(&b));
                Ok(RpcResult::Screenshot(Box::new(meta)))
            }
            RpcMethod::Act(params) => {
                params.validate(self.backend.is_macos())?;
                let policy = self.policy.load()?;
                if params.dry_run {
                    self.ensure_display_ready(false)?;
                    let existing_sid = self.check_session_for_read_only_without_acquiring(
                        client_id, session_id, &policy,
                    )?;
                    let result =
                        self.run_act_dry_run(params, &policy, caller, existing_sid.as_deref())?;
                    return Ok(RpcResult::Act(Box::new(result)));
                }
                self.ensure_display_ready(act_requires_screen_recording(&params))?;
                let active_sid = self.ensure_active_session(
                    client_id,
                    session_id,
                    caller,
                    &policy,
                    SessionAccess::Control,
                )?;
                let result = self.run_act(client_id, params, &policy, caller, &active_sid)?;
                Ok(RpcResult::Act(Box::new(result)))
            }
            RpcMethod::ReadText(params) => {
                let policy = self.policy.load()?;
                let active_sid = self.ensure_active_session(
                    client_id,
                    session_id,
                    caller,
                    &policy,
                    SessionAccess::Observe,
                )?;
                self.ensure_read_text_allowed(
                    params.ref_id.as_deref(),
                    params.window_id,
                    params.mode,
                    &policy,
                )?;
                let mut res = self.backend.read_text(
                    params.ref_id.as_deref(),
                    params.window_id,
                    params.mode,
                    policy.redact_passwords,
                )?;
                res.text = truncate_read_text(res.text, MAX_READ_TEXT_CHARS);
                let elapsed_ms = rpc_start.elapsed().as_millis() as u64;
                if elapsed_ms >= SLOW_RPC_AUDIT_MS {
                    self.audit.record(AuditEvent {
                        caller,
                        session_id: Some(&active_sid),
                        rpc: Some("read_text"),
                        duration_ms: Some(elapsed_ms),
                        window_id: params.window_id,
                        ..AuditEvent::new(self.clock.now(), "read_text")
                    });
                }
                Ok(RpcResult::ReadText(res))
            }
            RpcMethod::Menu(params) => {
                params.validate()?;
                let policy = self.policy.load()?;
                let active_sid = self.ensure_active_session(
                    client_id,
                    session_id,
                    caller,
                    &policy,
                    SessionAccess::Control,
                )?;
                self.check_session_not_paused(&active_sid)?;
                let resolved_app = self.ensure_app_allowed_by_query(&params.app, &policy)?;
                let detail = self.backend.menu(&params.app, &params.path)?;
                self.invalidate_frame_caches();
                self.apply_sticky_screenshot_target(menu_post_target_update(
                    resolved_app.as_ref(),
                    &params.app,
                    &params.path,
                ));
                let elapsed_ms = rpc_start.elapsed().as_millis() as u64;
                if elapsed_ms >= SLOW_RPC_AUDIT_MS {
                    let app_name = resolved_app
                        .as_ref()
                        .map(|a| a.name.as_str())
                        .unwrap_or(params.app.as_str());
                    self.audit.record(AuditEvent {
                        caller,
                        session_id: Some(&active_sid),
                        rpc: Some("menu"),
                        duration_ms: Some(elapsed_ms),
                        app: Some(app_name),
                        ..AuditEvent::new(self.clock.now(), "menu")
                    });
                }
                Ok(RpcResult::Menu { detail })
            }
            RpcMethod::Wait(params) => {
                params.validate()?;
                let policy = self.policy.load()?;
                let require_sc = condition_requires_screen_recording(&params.condition)
                    || matches!(params.after, PostAction::Screenshot | PostAction::Annotated);
                self.ensure_display_ready(require_sc)?;
                let active_sid = self.ensure_active_session(
                    client_id,
                    session_id,
                    caller,
                    &policy,
                    SessionAccess::Observe,
                )?;
                let pre_wait_snapshot = if params.after == PostAction::Diff {
                    self.state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .last_snapshot_for_scope()
                        .cloned()
                } else {
                    None
                };
                let (matched, elapsed_ms, detail, matched_post_target) =
                    self.run_wait(&params.condition, params.timeout_ms, &policy, &active_sid)?;
                let is_visual = matches!(params.condition, WaitCondition::VisualChange { .. })
                    || detail.contains("visual change detected");
                let bounds_changed = detail.contains("(bounds)");
                if is_visual && !bounds_changed {
                    // Evict any pre-wait FrameRing cache entry while keeping WarmCaptureStream
                    // warm so `after: "screenshot" | "annotated"` reuses the freshly-changed frame
                    // directly from RAM without paying a settle stall or cold SCShareableContent.
                    let now = self.clock.now();
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(ring) = st.frame_ring_mut_for_scope() {
                        ring.invalidate_all(now);
                    }
                } else {
                    // Non-visual waits and window moves/resizes invalidate backend caches as well
                    // so SCShareableContent / warm stream geometry refreshes cleanly.
                    self.invalidate_frame_caches();
                }
                let (snapshot, diff, screenshot) = if matched && params.after != PostAction::None {
                    self.capture_post_wait(
                        params.after,
                        &params.condition,
                        matched_post_target.as_ref(),
                        pre_wait_snapshot.as_ref(),
                        &policy,
                    )
                } else {
                    (None, None, None)
                };
                if !matched || elapsed_ms >= SLOW_RPC_AUDIT_MS {
                    self.audit.record(AuditEvent {
                        caller,
                        session_id: Some(&active_sid),
                        detail: Some(if matched { "matched" } else { "timed_out" }),
                        rpc: Some("wait"),
                        duration_ms: Some(elapsed_ms),
                        error_code: (!matched).then_some(error_code_label(ErrorCode::Timeout)),
                        ..AuditEvent::new(self.clock.now(), "wait")
                    });
                }
                Ok(RpcResult::Wait {
                    matched,
                    elapsed_ms,
                    detail,
                    snapshot: snapshot.map(Box::new),
                    diff: diff.map(Box::new),
                    screenshot: screenshot.map(Box::new),
                })
            }
            RpcMethod::Overlay(params) => {
                self.handle_overlay(params, client_id, session_id, caller, rpc_start)
            }
            RpcMethod::SetExcludedWindows(params) => {
                self.handle_set_excluded_windows(client_id, params)
            }
            RpcMethod::RequestSecretPrompt(params) => {
                self.handle_request_secret_prompt(client_id, params)
            }
            RpcMethod::CancelSecretPrompt(params) => self.handle_cancel_secret_prompt(params),
        }
    }

    fn handle_request_secret_prompt(
        &self,
        client_id: Option<u64>,
        params: RequestSecretPromptParams,
    ) -> Result<RpcResult, RpcError> {
        self.handle_request_secret_prompt_inner(
            client_id,
            params,
            Arc::new(SecretPromptCancel::new()),
        )
    }

    fn handle_request_secret_prompt_inner(
        &self,
        client_id: Option<u64>,
        params: RequestSecretPromptParams,
        cancel: Arc<SecretPromptCancel>,
    ) -> Result<RpcResult, RpcError> {
        params.validate()?;
        let req_id = params.request_id.trim().to_string();
        if cancel.is_cancelled() {
            return Ok(RpcResult::SecretPrompt(SecretPromptResult::cancelled(
                req_id,
            )));
        }
        let now = self.clock.now();
        let remaining = params.expires_at - now;
        if remaining <= chrono::Duration::zero() {
            return Ok(RpcResult::SecretPrompt(SecretPromptResult::timed_out(
                req_id,
            )));
        }
        if remaining.num_seconds() > MAX_SECRET_PROMPT_TTL_SECS {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "expires_at exceeds maximum allowed lifetime ({MAX_SECRET_PROMPT_TTL_SECS}s)"
                ),
                "Set expires_at within 24 hours of the current UTC time.",
            ));
        }
        self.ensure_screen_unlocked_for_secret_prompt()?;

        {
            let mut coord = self
                .secret_prompts
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if cancel.is_cancelled() {
                return Ok(RpcResult::SecretPrompt(SecretPromptResult::cancelled(
                    req_id,
                )));
            }
            if coord.active.contains_key(&req_id) {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!("secret prompt request_id {req_id:?} is already active"),
                    "Use a unique request_id or cancel the active prompt first with cancel_secret_prompt.",
                ));
            }
            coord.active.insert(
                req_id.clone(),
                ActiveSecretPromptEntry {
                    client_id,
                    cancel: Arc::clone(&cancel),
                },
            );
            coord.queue.push_back(req_id.clone());
        }

        struct SecretPromptCleanupGuard<'a> {
            engine: &'a DesktopEngine,
            req_id: String,
        }
        impl Drop for SecretPromptCleanupGuard<'_> {
            fn drop(&mut self) {
                let mut coord = self
                    .engine
                    .secret_prompts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                coord.active.remove(&self.req_id);
                coord.queue.retain(|id| id != &self.req_id);
                self.engine.secret_prompts_cv.notify_all();
            }
        }
        let _cleanup = SecretPromptCleanupGuard {
            engine: self,
            req_id: req_id.clone(),
        };

        // Wait until this request reaches the front of the presentation queue while responding
        // immediately to cancellation or expiry.
        {
            let mut coord = self
                .secret_prompts
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            loop {
                if cancel.is_cancelled() {
                    return Ok(RpcResult::SecretPrompt(SecretPromptResult::cancelled(
                        req_id,
                    )));
                }
                let remaining_now = params.expires_at - self.clock.now();
                if remaining_now <= chrono::Duration::zero() {
                    return Ok(RpcResult::SecretPrompt(SecretPromptResult::timed_out(
                        req_id,
                    )));
                }
                if coord.queue.front().map(String::as_str) == Some(req_id.as_str()) {
                    break;
                }
                let wait_for = remaining_now
                    .to_std()
                    .unwrap_or(StdDuration::from_millis(50))
                    .min(StdDuration::from_millis(50));
                coord = match self.secret_prompts_cv.wait_timeout(coord, wait_for) {
                    Ok((g, _)) => g,
                    Err(poisoned) => poisoned.into_inner().0,
                };
            }
        }

        if cancel.is_cancelled() {
            return Ok(RpcResult::SecretPrompt(SecretPromptResult::cancelled(
                req_id,
            )));
        }
        let remaining_for_ui = params.expires_at - self.clock.now();
        let Ok(timeout) = remaining_for_ui.to_std() else {
            return Ok(RpcResult::SecretPrompt(SecretPromptResult::timed_out(
                req_id,
            )));
        };
        if timeout.is_zero() {
            return Ok(RpcResult::SecretPrompt(SecretPromptResult::timed_out(
                req_id,
            )));
        }
        self.ensure_screen_unlocked_for_secret_prompt()?;

        // Never audit-log secret values or persist them anywhere; return strictly to caller.
        let result = self.backend.prompt_secret(&params, timeout, cancel)?;
        Ok(RpcResult::SecretPrompt(result))
    }

    fn ensure_screen_unlocked_for_secret_prompt(&self) -> Result<(), RpcError> {
        if self.backend.screen_state() == ScreenState::ScreenLocked {
            return Err(RpcError::with_next(
                ErrorCode::ScreenLocked,
                "this machine's screen is locked (loginwindow is active); cannot present secret prompt",
                "Unlock this machine, or fall back to remote/web secret entry.",
            ));
        }
        Ok(())
    }

    fn handle_cancel_secret_prompt(
        &self,
        params: CancelSecretPromptParams,
    ) -> Result<RpcResult, RpcError> {
        params.validate()?;
        let req_id = params.request_id.trim().to_string();
        let cancelled = self.cancel_secret_prompt(&req_id);
        Ok(RpcResult::SecretPromptCancelled {
            request_id: req_id,
            cancelled,
        })
    }

    fn handle_set_excluded_windows(
        &self,
        client_id: Option<u64>,
        params: ExcludeWindowsParams,
    ) -> Result<RpcResult, RpcError> {
        let Some(key) = client_id else {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                "set_excluded_windows requires a persistent local client connection",
                "Call set_excluded_windows over the local Unix domain socket.",
            ));
        };
        params.validate()?;
        let mut normalized: Vec<u32> = params
            .window_ids
            .into_iter()
            .filter(|&id| id != 0)
            .collect();
        normalized.sort_unstable();
        normalized.dedup();

        let now = self.clock.now();
        let _excl_guard = self
            .external_exclusion_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (union, changed) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if normalized.is_empty() {
                st.external_excluded_windows.remove(&key);
            } else {
                st.external_excluded_windows.insert(key, normalized);
            }
            let union = compute_external_excluded_union(&st.external_excluded_windows);
            let changed = union != st.pushed_external_excluded_windows;
            if changed {
                st.pushed_external_excluded_windows = union.clone();
                st.invalidate_all_frame_rings(now);
            }
            (union, changed)
        };
        if changed {
            self.backend.set_external_excluded_windows(&union);
        }
        Ok(RpcResult::ExcludedWindows { count: union.len() })
    }

    fn resolve_overlay_items(
        &self,
        items: &[desktop_proto::OverlayItem],
    ) -> Result<Vec<ResolvedOverlaySpec>, RpcError> {
        let mut resolved_incoming = Vec::with_capacity(items.len());
        for item in items {
            let geometry = match &item.target {
                OverlayTarget::Ref { ref_id } => {
                    let resolved = self.backend.resolve_ref(ref_id)?;
                    let bounds = resolved.bounds.filter(|b| !b.is_empty()).ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::StaleRef,
                            format!("{ref_id} has no visible bounding box"),
                            "Take a fresh snapshot or specify explicit rect/point coordinates.",
                        )
                    })?;
                    ResolvedOverlayGeometry::Rect(bounds)
                }
                OverlayTarget::Rect {
                    x,
                    y,
                    width,
                    height,
                } => ResolvedOverlayGeometry::Rect(Rect {
                    x: *x,
                    y: *y,
                    width: *width,
                    height: *height,
                }),
                OverlayTarget::Point { x, y } => {
                    ResolvedOverlayGeometry::Point(Point { x: *x, y: *y })
                }
            };
            let color = match item.color.as_deref() {
                Some(raw) => parse_overlay_color(raw)?,
                None => item.style.default_color(),
            };
            let label = item
                .label
                .as_deref()
                .map(|s| sanitize_text(s, MAX_OVERLAY_LABEL_CHARS))
                .filter(|s| !s.is_empty());
            let explicit_id = item.id.as_deref().map(|s| s.trim().to_string());
            let effective_ttl_ms = match (item.ttl_ms, item.sticky) {
                (Some(ms), _) => Some(ms),
                (None, true) => None,
                (None, false) => Some(DEFAULT_OVERLAY_TTL_MS),
            };
            resolved_incoming.push(ResolvedOverlaySpec {
                explicit_id,
                geometry,
                style: item.style,
                label,
                color,
                ttl_ms: effective_ttl_ms,
                dismissible: item.dismissible,
            });
        }
        Ok(resolved_incoming)
    }

    fn apply_overlay(
        &self,
        items: &[desktop_proto::OverlayItem],
        clear: bool,
    ) -> Result<(usize, Vec<String>), RpcError> {
        // Resolve all incoming targets (including live @eN refs) BEFORE mutating active state
        // so a stale ref error leaves existing overlays untouched.
        let resolved_incoming = self.resolve_overlay_items(items)?;

        let _ov_guard = self
            .overlay_op_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dismissed = self.backend.take_dismissed_overlay_ids();
        let now = self.clock.now();
        let (next_overlays, next_seq, to_render, ids) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut next_overlays = st.active_overlays.clone();
            let mut next_seq = st.next_overlay_seq;
            next_overlays.retain(|o| {
                !dismissed.iter().any(|d| d == &o.item.id)
                    && o.expires_at.is_none_or(|exp| now < exp)
            });
            if clear {
                next_overlays.clear();
            }
            for spec in resolved_incoming {
                let id = match spec.explicit_id {
                    Some(id) => id,
                    None => {
                        next_seq += 1;
                        format!("ov-{next_seq}")
                    }
                };
                let expires_at = spec
                    .ttl_ms
                    .map(|ms| now + chrono::Duration::milliseconds(ms as i64));
                let entry = ActiveOverlay {
                    item: ResolvedOverlayItem {
                        id: id.clone(),
                        geometry: spec.geometry,
                        style: spec.style,
                        label: spec.label,
                        color: spec.color,
                        ttl_ms: spec.ttl_ms,
                        dismissible: spec.dismissible,
                    },
                    expires_at,
                };
                if let Some(existing) = next_overlays.iter_mut().find(|o| o.item.id == id) {
                    *existing = entry;
                } else {
                    next_overlays.push(entry);
                }
            }
            if next_overlays.len() > MAX_OVERLAY_ITEMS {
                let overflow = next_overlays.len() - MAX_OVERLAY_ITEMS;
                next_overlays.drain(0..overflow);
            }
            let to_render = snapshot_active_overlays(&next_overlays, now);
            let ids: Vec<String> = to_render.iter().map(|i| i.id.clone()).collect();
            (next_overlays, next_seq, to_render, ids)
        };

        // Apply on the backend before committing to EngineState so a backend error or timeout
        // never leaves active_overlays diverged from what is on screen.
        if to_render.is_empty() {
            self.backend.clear_overlay_annotations()?;
        } else {
            self.backend.set_overlay_annotations(&to_render)?;
        }

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active_overlays = next_overlays;
            st.next_overlay_seq = next_seq;
        }

        Ok((ids.len(), ids))
    }

    fn handle_overlay(
        &self,
        params: OverlayParams,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
        rpc_start: Instant,
    ) -> Result<RpcResult, RpcError> {
        params.validate()?;
        let (active, ids) = self.apply_overlay(&params.items, params.clear)?;

        let elapsed_ms = rpc_start.elapsed().as_millis() as u64;
        if elapsed_ms >= SLOW_RPC_AUDIT_MS {
            let inferred_sid = if session_id.is_none() {
                current_isolated_session_id().or_else(|| {
                    let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.phase
                        .active_lease()
                        .filter(|l| client_id.is_some() && l.client_id == client_id)
                        .map(|l| l.info.session_id.clone())
                })
            } else {
                None
            };
            let audit_sid = session_id.or(inferred_sid.as_deref());
            let detail = format!("{active} active (clear={})", params.clear);
            self.audit.record(AuditEvent {
                caller,
                session_id: audit_sid,
                rpc: Some("overlay"),
                detail: Some(&detail),
                duration_ms: Some(elapsed_ms),
                ..AuditEvent::new(self.clock.now(), "overlay")
            });
        }

        Ok(RpcResult::Overlay {
            active,
            ids,
            cleared: params.clear,
        })
    }

    fn handle_status(&self) -> Result<RpcResult, RpcError> {
        let policy = self.policy.load()?;
        self.reap_expired_isolated_sessions();
        let displays = self.backend.displays().map(|d| d.len() as u32).unwrap_or(0);
        let (active_lease, isolated_sessions) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.expire_lease_if_needed(&mut st);
            let primary = st.phase.active_lease().and_then(|l| {
                if l.is_control_armed() && self.backend.stop_flag().load(Ordering::Acquire) {
                    None
                } else {
                    Some(l.info.clone())
                }
            });
            let mut isolated: Vec<LeaseInfo> = st
                .isolated_sessions
                .values()
                .map(|s| s.lease.info.clone())
                .collect();
            isolated.sort_by(|a, b| {
                a.acquired_at
                    .cmp(&b.acquired_at)
                    .then_with(|| a.session_id.cmp(&b.session_id))
            });
            (primary, isolated)
        };
        Ok(RpcResult::Status(HostStatus {
            host: self.backend.host_name(),
            os: self.backend.os_name().into(),
            version: env!("CARGO_PKG_VERSION").into(),
            screen_state: self.backend.screen_state(),
            permissions: self.backend.permissions(),
            policy_mode: policy.mode,
            active_lease,
            displays,
            isolated_sessions,
        }))
    }

    fn handle_list_windows(&self, params: ListWindowsParams) -> Result<RpcResult, RpcError> {
        let displays = if params.include_displays {
            self.backend.displays()?
        } else {
            Vec::new()
        };
        let windows = self.backend.windows(params.app.as_deref())?;
        Ok(RpcResult::Windows { displays, windows })
    }

    fn handle_session_start(
        &self,
        client_id: Option<u64>,
        caller: Option<&str>,
        params: SessionStartParams,
    ) -> Result<RpcResult, RpcError> {
        params.validate()?;
        if params.wants_isolated_output() {
            return self.handle_session_start_isolated(client_id, caller, params);
        }
        let policy = self.policy.load()?;
        // Check opt-in deny/confirm rules on explicitly named apps before taking the lease.
        let mut needs_confirm = policy.mode == PolicyMode::Confirm;
        if let Some(apps) = &params.apps {
            for query in apps {
                let app = self.find_app_or_synthetic(query)?;
                if check_app_policy(&policy, &app)? {
                    needs_confirm = true;
                }
            }
        }

        if needs_confirm {
            let owner = caller.unwrap_or("agent");
            let app_list = params
                .apps
                .as_ref()
                .map(|a| a.join(", "))
                .unwrap_or_else(|| "all apps".into());
            let reason = params.reason.as_deref().unwrap_or("desktop automation");
            let ok = self.backend.confirm_dialog(
                "agent-desktop confirmation",
                &format!("{owner} wants to control {app_list}.\n\nReason: {reason}"),
            )?;
            if !ok {
                self.audit.record(AuditEvent {
                    caller,
                    detail: Some(reason),
                    rpc: Some("session_start"),
                    error_code: Some(error_code_label(ErrorCode::PolicyDenied)),
                    ..AuditEvent::new(self.clock.now(), "session_denied")
                });
                return Err(RpcError::with_next(
                    ErrorCode::PolicyDenied,
                    "user denied session confirmation",
                    "Ask the user or switch policy.toml mode to \"open\".",
                ));
            }
        }

        let woke_display = self.ensure_display_ready(false)?;

        let wait_deadline = params
            .wait_for_lease_ms
            .map(|ms| Instant::now() + StdDuration::from_millis(ms.min(15_000)));

        let lease = loop {
            let now = self.clock.now();
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.expire_lease_if_needed(&mut st);

            // If a previously armed control lease was stopped by double-Esc or the Stop button,
            // reap it into `Cooldown` before evaluating lease ownership so an explicit
            // `session_start` can begin a clean new session immediately while ensuring any
            // in-flight batch for the stopped session still aborts via
            // `superseded_stopped_session_id`.
            if st
                .phase
                .active_lease()
                .is_some_and(ActiveLease::is_control_armed)
                && self.backend.stop_flag().load(Ordering::Acquire)
            {
                let stopped = st.phase.take_active().expect("checked above");
                let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
                st.phase
                    .enter_cooldown(stop_time, stopped.info.session_id.clone());
                self.backend.stop_flag().store(false, Ordering::Release);
                self.teardown_lease(&stopped, "stopped_by_user", None);
                continue;
            }

            let (can_take, reuse_session_id, superseded) = match &st.phase {
                SessionPhase::Idle => (true, None, None),
                SessionPhase::Cooldown {
                    stopped_session_id, ..
                } => (true, None, Some(stopped_session_id.clone())),
                SessionPhase::Active {
                    lease: existing,
                    superseded_stopped_session_id,
                } if client_id.is_some() && existing.client_id == client_id => (
                    true,
                    Some(existing.info.session_id.clone()),
                    superseded_stopped_session_id.clone(),
                ),
                SessionPhase::Active { .. } => (false, None, None),
            };

            if can_take {
                let session_id = reuse_session_id.unwrap_or_else(|| Uuid::new_v4().to_string());
                let owner = caller.unwrap_or("agent").to_string();
                let info = LeaseInfo {
                    session_id,
                    owner: owner.clone(),
                    acquired_at: now,
                    expires_at: now + default_lease_ttl(),
                    apps: params.apps.clone(),
                    output_name: None,
                    display_index: None,
                };
                let active = ActiveLease {
                    info: info.clone(),
                    client_id,
                    scoped_apps: params.apps.clone(),
                    access: SessionAccess::Control,
                    sticky_screenshot_target: None,
                };
                // Explicit `session_start` always clears any prior explicit-stop cooldown while
                // carrying over any superseded stopped session ID for in-flight aborts.
                st.phase = SessionPhase::Active {
                    lease: active,
                    superseded_stopped_session_id: superseded,
                };
                let _ = self.backend.take_stop_triggered_at();
                self.backend.stop_flag().store(false, Ordering::Release);
                self.backend.set_display_awake(true);
                self.backend
                    .configure_yield_pause(policy.yield_on_mouse_move, policy.mouse_deadband_px);
                self.backend.set_control_active(true);
                if policy.overlay {
                    let scope = params
                        .apps
                        .as_ref()
                        .map(|a| a.join(", "))
                        .unwrap_or_else(|| "desktop".into());
                    self.backend
                        .set_overlay(Some(&format!("{} controls: {scope}", info.owner)));
                }
                break info;
            }

            let holder = st
                .phase
                .active_lease()
                .map(|l| l.info.owner.clone())
                .unwrap_or_default();
            drop(st);

            if wait_deadline.is_some_and(|d| Instant::now() < d) {
                std::thread::sleep(StdDuration::from_millis(50));
                continue;
            }
            return Err(RpcError::with_next(
                ErrorCode::LeaseBusy,
                format!("another session ({holder}) currently holds control of this machine"),
                "Retry with wait_for_lease_ms or wait for the active session to release.",
            ));
        };

        self.stream_hub
            .emit_lease_changed(self.clock.now(), Some(lease.clone()), "acquired");
        self.audit.record(AuditEvent {
            caller,
            session_id: Some(&lease.session_id),
            detail: params.reason.as_deref(),
            rpc: Some("session_start"),
            ..AuditEvent::new(self.clock.now(), "session_start")
        });

        Ok(RpcResult::Session {
            lease,
            woke_display,
        })
    }

    fn handle_session_start_isolated(
        &self,
        client_id: Option<u64>,
        caller: Option<&str>,
        params: SessionStartParams,
    ) -> Result<RpcResult, RpcError> {
        let policy = self.policy.load()?;
        let mut needs_confirm = policy.mode == PolicyMode::Confirm;
        if let Some(apps) = &params.apps {
            for query in apps {
                let app = self.find_app_or_synthetic(query)?;
                if check_app_policy(&policy, &app)? {
                    needs_confirm = true;
                }
            }
        }
        if needs_confirm {
            let owner = caller.unwrap_or("agent");
            let app_list = params
                .apps
                .as_ref()
                .map(|a| a.join(", "))
                .unwrap_or_else(|| "all apps".into());
            let reason = params
                .reason
                .as_deref()
                .unwrap_or("isolated desktop automation");
            let ok = self.backend.confirm_dialog(
                "agent-desktop confirmation",
                &format!(
                    "{owner} wants an isolated headless output for {app_list}.\n\nReason: {reason}"
                ),
            )?;
            if !ok {
                self.audit.record(AuditEvent {
                    caller,
                    detail: Some(reason),
                    rpc: Some("session_start"),
                    error_code: Some(error_code_label(ErrorCode::PolicyDenied)),
                    ..AuditEvent::new(self.clock.now(), "session_denied")
                });
                return Err(RpcError::with_next(
                    ErrorCode::PolicyDenied,
                    "user denied session confirmation",
                    "Ask the user or switch policy.toml mode to \"open\".",
                ));
            }
        }

        if self.backend.screen_state() == ScreenState::ScreenLocked {
            return Err(RpcError::with_next(
                ErrorCode::ScreenLocked,
                "this machine's screen is locked (loginwindow/ext-session-lock is active)",
                "Unlock the session before starting an isolated desktop session.",
            ));
        }

        let requested_name = match params.output_name.as_deref() {
            Some(raw) => Some(desktop_proto::validate_output_name(raw)?),
            None => None,
        };
        let requested_key = requested_name.as_deref().map(str::to_ascii_lowercase);
        let wait_deadline = params
            .wait_for_lease_ms
            .map(|ms| Instant::now() + StdDuration::from_millis(ms.min(15_000)));

        // Reserve a slot (and optional explicit output name) before invoking backend subprocesses
        // so concurrent callers never race past `MAX_ISOLATED_OUTPUTS` or onto the same output name.
        struct CreateSlotGuard<'a> {
            engine: &'a DesktopEngine,
            reserved_key: Option<String>,
            committed: bool,
        }
        impl Drop for CreateSlotGuard<'_> {
            fn drop(&mut self) {
                if self.committed {
                    return;
                }
                let mut st = self.engine.state.lock().unwrap_or_else(|e| e.into_inner());
                st.creating_isolated_count = st.creating_isolated_count.saturating_sub(1);
                if let Some(key) = self.reserved_key.take() {
                    st.creating_isolated_outputs.remove(&key);
                }
            }
        }

        let mut slot_guard = loop {
            self.reap_expired_isolated_sessions();
            let now = self.clock.now();
            let busy_err = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

                if let Some(cid) = client_id
                    && let Some(existing_sid) = st
                        .isolated_sessions
                        .iter()
                        .find(|(_, iso)| iso.lease.client_id == Some(cid))
                        .map(|(sid, _)| sid.clone())
                {
                    let existing = st
                        .isolated_sessions
                        .get_mut(&existing_sid)
                        .expect("matched above");
                    let name_matches = requested_key
                        .as_deref()
                        .is_none_or(|rk| existing.output.name.eq_ignore_ascii_case(rk));
                    if !name_matches {
                        return Err(RpcError::with_next(
                            ErrorCode::LeaseBusy,
                            format!(
                                "this client already owns isolated output {:?}",
                                existing.output.name
                            ),
                            "Call session_end before starting a new isolated output with a different name.",
                        ));
                    }
                    existing.lease.info.expires_at = now + default_lease_ttl();
                    existing.lease.info.apps = params.apps.clone();
                    existing.lease.scoped_apps = params.apps.clone();
                    let lease = existing.lease.info.clone();
                    drop(st);
                    return Ok(RpcResult::Session {
                        lease,
                        woke_display: false,
                    });
                }

                if let Some(ref rk) = requested_key {
                    let holder = st
                        .isolated_sessions
                        .values()
                        .find(|iso| iso.output.name.eq_ignore_ascii_case(rk))
                        .map(|iso| iso.lease.info.owner.clone());
                    if let Some(owner) = holder {
                        Some(RpcError::with_next(
                            ErrorCode::LeaseBusy,
                            format!(
                                "isolated output {:?} is already in use by {owner}",
                                requested_name.as_deref().unwrap_or(rk)
                            ),
                            "Omit output_name to auto-allocate a unique output, pass another name, or retry with wait_for_lease_ms.",
                        ))
                    } else if st.creating_isolated_outputs.contains(rk) {
                        Some(RpcError::with_next(
                            ErrorCode::LeaseBusy,
                            format!(
                                "isolated output {:?} is currently being created by another session",
                                requested_name.as_deref().unwrap_or(rk)
                            ),
                            "Omit output_name to auto-allocate a unique output or retry with wait_for_lease_ms.",
                        ))
                    } else if st.isolated_sessions.len() + st.creating_isolated_count
                        >= MAX_ISOLATED_OUTPUTS
                    {
                        Some(RpcError::with_next(
                            ErrorCode::LeaseBusy,
                            format!(
                                "maximum concurrent isolated outputs ({MAX_ISOLATED_OUTPUTS}) reached"
                            ),
                            "Release an existing isolated session with session_end or retry with wait_for_lease_ms.",
                        ))
                    } else {
                        st.creating_isolated_count += 1;
                        st.creating_isolated_outputs.insert(rk.clone());
                        None
                    }
                } else if st.isolated_sessions.len() + st.creating_isolated_count
                    >= MAX_ISOLATED_OUTPUTS
                {
                    Some(RpcError::with_next(
                        ErrorCode::LeaseBusy,
                        format!(
                            "maximum concurrent isolated outputs ({MAX_ISOLATED_OUTPUTS}) reached"
                        ),
                        "Release an existing isolated session with session_end or retry with wait_for_lease_ms.",
                    ))
                } else {
                    st.creating_isolated_count += 1;
                    None
                }
            };

            if let Some(err) = busy_err {
                if wait_deadline.is_some_and(|d| Instant::now() < d) {
                    std::thread::sleep(StdDuration::from_millis(50));
                    continue;
                }
                return Err(err);
            }
            break CreateSlotGuard {
                engine: self,
                reserved_key: requested_key.clone(),
                committed: false,
            };
        };

        let session_id = Uuid::new_v4().to_string();
        let output = self
            .backend
            .create_session_output(&session_id, requested_name.as_deref())?;

        let now = self.clock.now();
        let owner = caller.unwrap_or("agent").to_string();
        let info = LeaseInfo {
            session_id: session_id.clone(),
            owner: owner.clone(),
            acquired_at: now,
            expires_at: now + default_lease_ttl(),
            apps: params.apps.clone(),
            output_name: Some(output.name.clone()),
            display_index: output.display_index,
        };
        let active = ActiveLease {
            info: info.clone(),
            client_id,
            scoped_apps: params.apps.clone(),
            access: SessionAccess::Control,
            sticky_screenshot_target: None,
        };

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.creating_isolated_count = st.creating_isolated_count.saturating_sub(1);
            if let Some(key) = slot_guard.reserved_key.take() {
                st.creating_isolated_outputs.remove(&key);
            }
            slot_guard.committed = true;
            st.isolated_sessions.insert(
                session_id.clone(),
                IsolatedSession {
                    lease: active,
                    output: output.clone(),
                    perception: SessionPerceptionState::default(),
                },
            );
        }

        self.stream_hub
            .emit_lease_changed(now, Some(info.clone()), "acquired");
        let detail = match params.reason.as_deref() {
            Some(r) if !r.trim().is_empty() => format!("output={} · {r}", output.name),
            _ => format!("output={}", output.name),
        };
        self.audit.record(AuditEvent {
            caller,
            session_id: Some(&info.session_id),
            detail: Some(&detail),
            rpc: Some("session_start"),
            ..AuditEvent::new(now, "session_start")
        });

        Ok(RpcResult::Session {
            lease: info,
            woke_display: false,
        })
    }

    fn handle_session_end(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
    ) -> Result<RpcResult, RpcError> {
        self.reap_expired_isolated_sessions();
        let removed_isolated = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(sid) = st.find_isolated_session_id(client_id, session_id) {
                if let Some(iso) = st.isolated_sessions.remove(&sid) {
                    remember_bounded_id(&mut st.ended_isolated_sessions, sid);
                    Some(iso)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(iso) = removed_isolated {
            let output_name = iso.output.name.clone();
            self.teardown_isolated_session(iso, "session_end", caller);
            return Ok(RpcResult::Released {
                message: format!("Isolated session released; output {output_name} removed."),
            });
        }

        let now = self.clock.now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sid) = session_id
            && st.is_terminated_isolated_session(sid)
        {
            return Ok(RpcResult::Released {
                message: "No matching active session was held.".into(),
            });
        }
        let matches = st.phase.active_lease().is_some_and(|l| {
            l.is_owned_by(client_id, session_id) || (session_id.is_none() && client_id.is_none())
        });
        if matches {
            let lease = st.phase.take_active().expect("checked above");
            let was_stopped =
                lease.is_control_armed() && self.backend.stop_flag().load(Ordering::Acquire);
            if was_stopped {
                let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
                st.phase
                    .enter_cooldown(stop_time, lease.info.session_id.clone());
                self.backend.stop_flag().store(false, Ordering::Release);
                self.teardown_lease(&lease, "stopped_by_user", None);
            } else {
                self.teardown_lease(&lease, "session_end", caller);
            }
            Ok(RpcResult::Released {
                message: "Session released; lease is free.".into(),
            })
        } else {
            if !st.phase.is_active() {
                self.backend.release_warm_stream(true);
            }
            Ok(RpcResult::Released {
                message: "No matching active session was held.".into(),
            })
        }
    }

    fn handle_resume(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
    ) -> Result<RpcResult, RpcError> {
        if let Some(iso_sid) = current_isolated_session_id() {
            let now = self.clock.now();
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(iso) = st.isolated_sessions.get_mut(&iso_sid) {
                iso.lease.info.expires_at = now + default_lease_ttl();
                return Ok(RpcResult::Resumed {
                    was_paused: false,
                    message: "Isolated session is running (not paused).".into(),
                });
            }
            return Err(stopped_by_user_error());
        }
        let policy = self.policy.load()?;
        self.backend
            .configure_yield_pause(policy.yield_on_mouse_move, policy.mouse_deadband_px);

        let now = self.clock.now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.expire_lease_if_needed(&mut st);

        // Hard stop (Double-Esc / Stop button) cannot be resumed in-place; tear down and report.
        if st
            .phase
            .active_lease()
            .is_some_and(ActiveLease::is_control_armed)
            && self.backend.stop_flag().load(Ordering::Acquire)
        {
            let lease = st.phase.take_active().expect("checked above");
            let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
            st.phase
                .enter_cooldown(stop_time, lease.info.session_id.clone());
            self.backend.stop_flag().store(false, Ordering::Release);
            self.teardown_lease(&lease, "stopped_by_user", None);
            return Err(stopped_by_user_error());
        }

        match &mut st.phase {
            SessionPhase::Cooldown { stopped_at, .. }
                if now < *stopped_at + chrono::Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS) =>
            {
                Err(stopped_by_user_error())
            }
            SessionPhase::Idle | SessionPhase::Cooldown { .. } => Ok(RpcResult::Resumed {
                was_paused: false,
                message: "No active desktop session to resume.".into(),
            }),
            SessionPhase::Active { lease, .. } => {
                if !(lease.is_owned_by(client_id, session_id)
                    || (session_id.is_none() && client_id.is_none()))
                {
                    let owner = lease.info.owner.clone();
                    return Err(RpcError::with_next(
                        ErrorCode::LeaseBusy,
                        format!("another session ({owner}) currently controls this machine"),
                        "Wait for the active session to release or pass its session ID.",
                    ));
                }
                lease.info.expires_at = now + default_lease_ttl();
                let sid = lease.info.session_id.clone();
                let was_paused = self.backend.resume_control();
                if was_paused {
                    self.backend.set_overlay_paused(false);
                }
                drop(st);
                if was_paused {
                    self.audit.record(AuditEvent {
                        caller,
                        session_id: Some(&sid),
                        rpc: Some("resume"),
                        detail: Some("resumed from user yield-pause"),
                        ..AuditEvent::new(now, "resume")
                    });
                    Ok(RpcResult::Resumed {
                        was_paused: true,
                        message: "Resumed paused desktop session.".into(),
                    })
                } else {
                    Ok(RpcResult::Resumed {
                        was_paused: false,
                        message: "Session is already running (not paused).".into(),
                    })
                }
            }
        }
    }

    /// Enforce `PolicyMode::Confirm`, `LeaseBusy`, and `StoppedByUser`/cooldown for non-mutating
    /// calls like `act(dry_run: true)` without acquiring a new lease when idle in `Open` mode.
    fn check_session_for_read_only_without_acquiring(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        policy: &PolicyConfig,
    ) -> Result<Option<String>, RpcError> {
        let now = self.clock.now();
        if let Some(iso_sid) = current_isolated_session_id() {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(iso) = st.isolated_sessions.get_mut(&iso_sid) {
                iso.lease.info.expires_at = now + default_lease_ttl();
                return Ok(Some(iso_sid));
            }
            return Err(stopped_by_user_error());
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.expire_lease_if_needed(&mut st);

        if st
            .phase
            .active_lease()
            .is_some_and(ActiveLease::is_control_armed)
            && self.backend.stop_flag().load(Ordering::Acquire)
        {
            let lease = st.phase.take_active().expect("checked above");
            let was_owner = lease.is_owned_by(client_id, session_id);
            let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
            st.phase
                .enter_cooldown(stop_time, lease.info.session_id.clone());
            self.backend.stop_flag().store(false, Ordering::Release);
            self.teardown_lease(&lease, "stopped_by_user", None);
            if was_owner || st.phase.is_cooldown_active(now) {
                return Err(stopped_by_user_error());
            }
        }

        match &mut st.phase {
            SessionPhase::Active {
                lease: existing, ..
            } => {
                if existing.is_owned_by(client_id, session_id) {
                    existing.info.expires_at = now + default_lease_ttl();
                    Ok(Some(existing.info.session_id.clone()))
                } else {
                    let owner = existing.info.owner.clone();
                    Err(RpcError::with_next(
                        ErrorCode::LeaseBusy,
                        format!("another session ({owner}) currently controls this machine"),
                        "Call session_start with wait_for_lease_ms or wait for it to release.",
                    ))
                }
            }
            SessionPhase::Cooldown { stopped_at, .. } => {
                if now < *stopped_at + chrono::Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS) {
                    return Err(stopped_by_user_error());
                }
                st.phase = SessionPhase::Idle;
                if policy.mode == PolicyMode::Open {
                    Ok(None)
                } else {
                    Err(RpcError::with_next(
                        ErrorCode::PolicyDenied,
                        "confirm policy is active; no session is started",
                        "Call session_start first so the user can confirm.",
                    ))
                }
            }
            SessionPhase::Idle => {
                if policy.mode == PolicyMode::Open {
                    Ok(None)
                } else {
                    Err(RpcError::with_next(
                        ErrorCode::PolicyDenied,
                        "confirm policy is active; no session is started",
                        "Call session_start first so the user can confirm.",
                    ))
                }
            }
        }
    }

    fn ensure_active_session(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
        policy: &PolicyConfig,
        access: SessionAccess,
    ) -> Result<String, RpcError> {
        let sid =
            self.acquire_session(client_id, session_id, caller, policy, access, false, None)?;
        Ok(sid.expect("non-shared session acquisition always returns a session id"))
    }

    /// Resolve lease access for a `Screenshot` request.
    ///
    /// - When idle or owned by the caller, behaves identically to `ensure_active_session(..., Observe)`.
    /// - When another session holds the lease:
    ///   - `FocusMode::Foreground` fails with `LeaseBusy` because focusing/raising a window
    ///     mutates desktop state.
    ///   - `PolicyMode::Confirm` fails with `PolicyDenied` so an unconfirmed caller cannot bypass
    ///     confirmation policy.
    ///   - Otherwise (`PolicyMode::Open` + non-foreground capture), returns
    ///     `ScreenshotAccess::ReadOnlyShared` so read-only screenshots succeed without disturbing
    ///     the active session.
    fn prepare_screenshot_session(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
        policy: &PolicyConfig,
        focus_mode: FocusMode,
    ) -> Result<ScreenshotAccess, RpcError> {
        let allow_shared_observe = focus_mode != FocusMode::Foreground;
        let busy_next = (focus_mode == FocusMode::Foreground).then_some(
            "Use focus_mode \"auto\" or \"background\" for a read-only screenshot, or wait for the active session to release.",
        );
        match self.acquire_session(
            client_id,
            session_id,
            caller,
            policy,
            SessionAccess::Observe,
            allow_shared_observe,
            busy_next,
        )? {
            Some(sid) => Ok(ScreenshotAccess::SessionOwned(sid)),
            None => Ok(ScreenshotAccess::ReadOnlyShared),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire_session(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
        policy: &PolicyConfig,
        access: SessionAccess,
        allow_shared_observe: bool,
        busy_next: Option<&str>,
    ) -> Result<Option<String>, RpcError> {
        let now = self.clock.now();
        if let Some(iso_sid) = current_isolated_session_id() {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(iso) = st.isolated_sessions.get_mut(&iso_sid) {
                iso.lease.info.expires_at = now + default_lease_ttl();
                return Ok(Some(iso_sid));
            }
            return Err(stopped_by_user_error());
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.expire_lease_if_needed(&mut st);

        // Only check `stop_flag` against an *existing* armed control lease. Idle Esc presses
        // and standalone read-only observation never trip `[StoppedByUser]`.
        if st
            .phase
            .active_lease()
            .is_some_and(ActiveLease::is_control_armed)
            && self.backend.stop_flag().load(Ordering::Acquire)
        {
            let lease = st.phase.take_active().expect("checked above");
            let was_owner = lease.is_owned_by(client_id, session_id);
            let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
            st.phase
                .enter_cooldown(stop_time, lease.info.session_id.clone());
            self.backend.stop_flag().store(false, Ordering::Release);
            self.teardown_lease(&lease, "stopped_by_user", None);
            // Always notify the stopped session itself; for an unrelated caller, only reject if
            // the explicit-stop cooldown measured from `stop_time` is still active.
            if was_owner || st.phase.is_cooldown_active(now) {
                return Err(stopped_by_user_error());
            }
        }

        let superseded = match &mut st.phase {
            SessionPhase::Active {
                lease: existing,
                superseded_stopped_session_id,
            } => {
                if existing.is_owned_by(client_id, session_id) {
                    existing.info.expires_at = now + default_lease_ttl();
                    let sid = existing.info.session_id.clone();
                    if access == SessionAccess::Control {
                        self.backend.configure_yield_pause(
                            policy.yield_on_mouse_move,
                            policy.mouse_deadband_px,
                        );
                    }
                    if !existing.is_control_armed() && access == SessionAccess::Control {
                        existing.access = SessionAccess::Control;
                        let owner = existing.info.owner.clone();
                        let scope = existing
                            .scoped_apps
                            .as_ref()
                            .map(|a| a.join(", "))
                            .unwrap_or_else(|| "desktop".into());
                        let _ = self.backend.take_stop_triggered_at();
                        self.backend.stop_flag().store(false, Ordering::Release);
                        self.backend.set_control_active(true);
                        if policy.overlay {
                            self.backend
                                .set_overlay(Some(&format!("{owner} controls: {scope}")));
                        }
                        let upgraded_info = existing.info.clone();
                        drop(st);
                        self.stream_hub.emit_lease_changed(
                            now,
                            Some(upgraded_info),
                            "upgraded_control",
                        );
                    }
                    return Ok(Some(sid));
                }
                if session_id.is_some() && superseded_stopped_session_id.as_deref() == session_id {
                    return Err(stopped_by_user_error());
                }
                if allow_shared_observe {
                    if policy.mode != PolicyMode::Open {
                        return Err(RpcError::with_next(
                            ErrorCode::PolicyDenied,
                            "confirm policy is active; no session is started",
                            "Call session_start first so the user can confirm.",
                        ));
                    }
                    return Ok(None);
                }
                let owner = existing.info.owner.clone();
                return Err(RpcError::with_next(
                    ErrorCode::LeaseBusy,
                    format!("another session ({owner}) currently controls this machine"),
                    busy_next.unwrap_or(
                        "Call session_start with wait_for_lease_ms or wait for it to release.",
                    ),
                ));
            }
            // Prevent racing parallel calls from silently auto-reacquiring a new lease immediately
            // after the user explicitly triggered double-Esc, Stop button, or `desktop stop`.
            SessionPhase::Cooldown {
                stopped_at,
                stopped_session_id,
            } => {
                if now < *stopped_at + chrono::Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS) {
                    return Err(stopped_by_user_error());
                }
                let sid = stopped_session_id.clone();
                st.phase = SessionPhase::Idle;
                Some(sid)
            }
            SessionPhase::Idle => None,
        };

        // In default Open mode, auto-acquire a lease on first action/observe call to save a round-trip.
        if policy.mode == PolicyMode::Open {
            let owner = caller.unwrap_or("agent").to_string();
            let info = LeaseInfo {
                session_id: Uuid::new_v4().to_string(),
                owner: owner.clone(),
                acquired_at: now,
                expires_at: now + default_lease_ttl(),
                apps: None,
                output_name: None,
                display_index: None,
            };
            let sid = info.session_id.clone();
            let info_for_event = info.clone();
            let control_armed = access == SessionAccess::Control;
            st.phase = SessionPhase::Active {
                lease: ActiveLease {
                    info,
                    client_id,
                    scoped_apps: None,
                    access,
                    sticky_screenshot_target: None,
                },
                superseded_stopped_session_id: superseded,
            };
            // Clear any stale `stop_flag` when auto-starting a brand-new lease (matching `handle_session_start`).
            let _ = self.backend.take_stop_triggered_at();
            self.backend.stop_flag().store(false, Ordering::Release);
            self.backend.set_display_awake(true);
            if control_armed {
                self.backend
                    .configure_yield_pause(policy.yield_on_mouse_move, policy.mouse_deadband_px);
                self.backend.set_control_active(true);
                if policy.overlay {
                    self.backend
                        .set_overlay(Some(&format!("{owner} controls: desktop")));
                }
            }
            drop(st);
            self.stream_hub
                .emit_lease_changed(now, Some(info_for_event), "auto_acquired");
            self.audit.record(AuditEvent {
                caller,
                session_id: Some(&sid),
                ..AuditEvent::new(now, "session_auto_start")
            });
            return Ok(Some(sid));
        }

        Err(RpcError::with_next(
            ErrorCode::PolicyDenied,
            "confirm policy is active; no session is started",
            "Call session_start first so the user can confirm.",
        ))
    }

    fn ensure_display_ready(&self, require_screen_recording: bool) -> Result<bool, RpcError> {
        match self.backend.screen_state() {
            ScreenState::ScreenLocked => {
                return Err(RpcError::with_next(
                    ErrorCode::ScreenLocked,
                    "this machine's screen is locked (loginwindow is active)",
                    "Unlock the Mac, or disable 'Require password after display is turned off' with a virtual display for unattended use.",
                ));
            }
            ScreenState::DisplayAsleep => {
                let woke = self.backend.wake_display()?;
                if require_screen_recording && !self.backend.permissions().screen_recording {
                    return Err(RpcError::with_next(
                        ErrorCode::PermissionDenied,
                        "Screen Recording permission is not granted",
                        "Grant Screen Recording to AgentDesktop.app in System Settings > Privacy & Security.",
                    ));
                }
                return Ok(woke);
            }
            ScreenState::Unlocked => {}
        }
        if require_screen_recording && !self.backend.permissions().screen_recording {
            return Err(RpcError::with_next(
                ErrorCode::PermissionDenied,
                "Screen Recording permission is not granted",
                "Grant Screen Recording to AgentDesktop.app in System Settings > Privacy & Security.",
            ));
        }
        Ok(false)
    }

    fn check_session_not_stopped(&self, active_sid: &str) -> Result<(), RpcError> {
        if current_isolated_session_id().as_deref() == Some(active_sid) {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.isolated_sessions.contains_key(active_sid) {
                return Ok(());
            }
            return Err(stopped_by_user_error());
        }
        let now = self.clock.now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match &st.phase {
            SessionPhase::Active {
                lease,
                superseded_stopped_session_id,
            } => {
                if lease.info.session_id == active_sid {
                    if lease.is_control_armed() && self.backend.stop_flag().load(Ordering::Acquire)
                    {
                        let lease = st.phase.take_active().expect("matched Active");
                        let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
                        st.phase
                            .enter_cooldown(stop_time, lease.info.session_id.clone());
                        self.backend.stop_flag().store(false, Ordering::Release);
                        self.teardown_lease(&lease, "stopped_by_user", None);
                        return Err(stopped_by_user_error());
                    }
                    Ok(())
                } else if superseded_stopped_session_id.as_deref() == Some(active_sid) {
                    Err(stopped_by_user_error())
                } else {
                    Ok(())
                }
            }
            SessionPhase::Cooldown { .. } => Err(stopped_by_user_error()),
            SessionPhase::Idle => Ok(()),
        }
    }

    fn check_session_not_paused(&self, active_sid: &str) -> Result<(), RpcError> {
        self.check_session_not_stopped(active_sid)?;
        if current_isolated_session_id().as_deref() == Some(active_sid) {
            return Ok(());
        }
        let is_control_lease = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.phase
                .active_lease()
                .is_some_and(|l| l.info.session_id == active_sid && l.is_control_armed())
        };
        if is_control_lease && self.backend.is_paused() {
            self.backend.set_overlay_paused(true);
            return Err(paused_by_user_error(self.backend.pause_reason()));
        }
        Ok(())
    }

    fn finalize_user_stop(&self, active_sid: &str) {
        let now = self.clock.now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .phase
            .active_lease()
            .is_some_and(|l| l.info.session_id == active_sid)
        {
            let lease = st.phase.take_active().expect("checked above");
            let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
            st.phase.enter_cooldown(stop_time, active_sid.to_string());
            self.backend.stop_flag().store(false, Ordering::Release);
            self.teardown_lease(&lease, "stopped_by_user", None);
        }
    }

    fn expire_lease_if_needed(&self, st: &mut EngineState) {
        let now: DateTime<chrono::Utc> = self.clock.now();
        if st
            .phase
            .active_lease()
            .is_some_and(|l| now >= l.info.expires_at)
            && let Some(lease) = st.phase.take_active()
        {
            if lease.is_control_armed() && self.backend.stop_flag().load(Ordering::Acquire) {
                let stop_time = self.backend.take_stop_triggered_at().unwrap_or(now);
                st.phase
                    .enter_cooldown(stop_time, lease.info.session_id.clone());
                self.backend.stop_flag().store(false, Ordering::Release);
                self.teardown_lease(&lease, "stopped_by_user", None);
            } else {
                self.teardown_lease(&lease, "lease_expired", None);
            }
        }
    }

    fn teardown_lease(&self, lease: &ActiveLease, reason: &str, caller_override: Option<&str>) {
        let now = self.clock.now();
        self.backend.set_control_active(false);
        self.backend.set_overlay(None);
        self.backend.set_display_awake(false);
        // Normal client disconnects keep the warm capture stream alive for a short bounded idle
        // grace window so back-to-back standalone grabs stay warm; explicit session_end, user
        // stop, and expired leases tear it down immediately with zero grace.
        self.backend
            .release_warm_stream(reason != "client_disconnect");
        self.stream_hub.emit_lease_changed(now, None, reason);
        if reason == "stopped_by_user" {
            self.stream_hub
                .emit_stopped_by_user(now, Some(lease.info.session_id.clone()), reason);
        }
        self.audit.record(AuditEvent {
            caller: caller_override.or(Some(&lease.info.owner)),
            session_id: Some(&lease.info.session_id),
            ..AuditEvent::new(now, reason)
        });
    }

    fn apply_sticky_screenshot_target(&self, update: PostTargetUpdate) {
        if update == PostTargetUpdate::Keep {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(lease) = st.active_lease_mut_for_scope() {
            match update {
                PostTargetUpdate::Keep => {}
                PostTargetUpdate::Set(target) => lease.sticky_screenshot_target = Some(target),
                PostTargetUpdate::Clear => lease.sticky_screenshot_target = None,
            }
        }
    }

    fn sticky_screenshot_target(&self) -> Option<ActPostTarget> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_lease_for_scope()
            .and_then(|l| l.sticky_screenshot_target.clone())
    }

    fn ensure_app_allowed(&self, app: &AppInfo, policy: &PolicyConfig) -> Result<(), RpcError> {
        self.ensure_app_allowed_with_options(app, policy, false, false)
    }

    /// Check `deny_apps` and optional session `scoped_apps` without popping up a dialog.
    /// Returns `Ok(true)` if the app matches opt-in `confirm_apps` (when `policy.mode != Confirm`).
    fn check_app_policy_read_only(
        &self,
        app: &AppInfo,
        policy: &PolicyConfig,
        from_focused_input: bool,
    ) -> Result<bool, RpcError> {
        let needs_confirm = check_app_policy(policy, app)?;
        // Also honor optional caller-requested app scope in `session_start(apps: [...])`.
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(scope) = st
            .active_lease_for_scope()
            .and_then(|l| l.scoped_apps.as_ref())
            && !scope.iter().any(|rule| app.matches_policy_rule(rule))
        {
            let next = if from_focused_input && !scope.is_empty() {
                format!(
                    "Focus a window in this session's scope ({}) with focus_window (or open_app with focus_mode=\"foreground\") first, or call session_start with {} included (or omit apps).",
                    scope.join(", "),
                    app.name
                )
            } else {
                "Call session_start with that app included (or omit apps for unrestricted access)."
                    .to_string()
            };
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                format!("{} is outside this session's requested app scope", app.name),
                next,
            ));
        }
        Ok(needs_confirm && policy.mode != PolicyMode::Confirm)
    }

    fn ensure_app_allowed_returning_confirmed(
        &self,
        app: &AppInfo,
        policy: &PolicyConfig,
        from_focused_input: bool,
        already_confirmed: bool,
    ) -> Result<bool, RpcError> {
        let needs_step_confirm =
            self.check_app_policy_read_only(app, policy, from_focused_input)?;
        if needs_step_confirm && !already_confirmed {
            // App matched user-configured `confirm_apps`.
            let ok = self.backend.confirm_dialog(
                "agent-desktop confirmation",
                &format!("Allow control of {}?", app.name),
            )?;
            if !ok {
                return Err(RpcError::new(
                    ErrorCode::PolicyDenied,
                    format!("user denied control of {}", app.name),
                ));
            }
            return Ok(true);
        }
        Ok(already_confirmed)
    }

    fn ensure_app_allowed_with_options(
        &self,
        app: &AppInfo,
        policy: &PolicyConfig,
        from_focused_input: bool,
        already_confirmed: bool,
    ) -> Result<(), RpcError> {
        self.ensure_app_allowed_returning_confirmed(
            app,
            policy,
            from_focused_input,
            already_confirmed,
        )
        .map(|_| ())
    }

    fn find_app_or_synthetic(&self, query: &str) -> Result<AppInfo, RpcError> {
        Ok(match self.backend.find_app(query)? {
            Some(app) => app,
            None => Self::synthetic_app_for_query(query),
        })
    }

    fn check_app_policy_by_query_read_only(
        &self,
        query: &str,
        policy: &PolicyConfig,
    ) -> Result<bool, RpcError> {
        let info = self.find_app_or_synthetic(query)?;
        self.check_app_policy_read_only(&info, policy, false)
    }

    fn ensure_app_allowed_by_query_with_options(
        &self,
        query: &str,
        policy: &PolicyConfig,
        already_confirmed: bool,
    ) -> Result<Option<AppInfo>, RpcError> {
        match self.backend.find_app(query)? {
            Some(app) => {
                self.ensure_app_allowed_with_options(&app, policy, false, already_confirmed)?;
                Ok(Some(app))
            }
            None => {
                let synthetic = Self::synthetic_app_for_query(query);
                self.ensure_app_allowed_with_options(&synthetic, policy, false, already_confirmed)?;
                Ok(None)
            }
        }
    }

    fn ensure_app_allowed_by_query(
        &self,
        query: &str,
        policy: &PolicyConfig,
    ) -> Result<Option<AppInfo>, RpcError> {
        self.ensure_app_allowed_by_query_with_options(query, policy, false)
    }

    fn check_open_url_policy_read_only(
        &self,
        url: &str,
        policy: &PolicyConfig,
    ) -> Result<bool, RpcError> {
        if let Some(app) = self.backend.default_url_app(url)? {
            return self.check_app_policy_read_only(&app, policy, false);
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .active_lease_for_scope()
            .and_then(|l| l.scoped_apps.as_ref())
            .is_some()
        {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                "open_url cannot verify the default browser against this session's requested app scope",
                "Call session_start without an apps restriction (or use open_app on an allowed browser) to open URLs.",
            ));
        }
        Ok(false)
    }

    fn ensure_open_url_allowed(
        &self,
        url: &str,
        policy: &PolicyConfig,
        already_confirmed: bool,
    ) -> Result<(), RpcError> {
        if let Some(app) = self.backend.default_url_app(url)? {
            return self.ensure_app_allowed_with_options(&app, policy, false, already_confirmed);
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .active_lease_for_scope()
            .and_then(|l| l.scoped_apps.as_ref())
            .is_some()
        {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                "open_url cannot verify the default browser against this session's requested app scope",
                "Call session_start without an apps restriction (or use open_app on an allowed browser) to open URLs.",
            ));
        }
        Ok(())
    }

    fn synthetic_app_for_query(query: &str) -> AppInfo {
        let trimmed = query.trim();
        let bundle_id =
            (trimmed.contains('.') && !trimmed.ends_with(".app")).then(|| trimmed.to_string());
        AppInfo {
            name: trimmed.to_string(),
            bundle_id,
            pid: None,
            path: None,
            running: false,
        }
    }

    fn reveal_target_path(path: &str) -> &str {
        match std::path::Path::new(path)
            .parent()
            .and_then(std::path::Path::to_str)
        {
            Some(parent) if !parent.is_empty() => parent,
            _ => path,
        }
    }

    fn resolve_open_file_reveal_app(&self, path: &str) -> Result<Option<AppInfo>, RpcError> {
        if self.backend.is_macos() {
            self.backend.find_app("Finder")
        } else {
            self.backend
                .default_file_app(Self::reveal_target_path(path))
        }
    }

    fn check_open_file_policy_read_only(
        &self,
        path: &str,
        app: Option<&str>,
        reveal: bool,
        policy: &PolicyConfig,
    ) -> Result<bool, RpcError> {
        if reveal {
            if let Some(info) = self.resolve_open_file_reveal_app(path)? {
                return self.check_app_policy_read_only(&info, policy, false);
            }
        } else if let Some(explicit_app) = app {
            return self.check_app_policy_by_query_read_only(explicit_app, policy);
        } else if let Some(info) = self.backend.default_file_app(path)? {
            return self.check_app_policy_read_only(&info, policy, false);
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .active_lease_for_scope()
            .and_then(|l| l.scoped_apps.as_ref())
            .is_some()
        {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                "open_file cannot verify the target app against this session's requested app scope",
                "Call session_start without an apps restriction or pass an explicit allowed `app`.",
            ));
        }
        Ok(false)
    }

    fn ensure_open_file_allowed(
        &self,
        path: &str,
        app: Option<&str>,
        reveal: bool,
        policy: &PolicyConfig,
        already_confirmed: bool,
    ) -> Result<(), RpcError> {
        if reveal {
            if let Some(info) = self.resolve_open_file_reveal_app(path)? {
                return self.ensure_app_allowed_with_options(
                    &info,
                    policy,
                    false,
                    already_confirmed,
                );
            }
        } else if let Some(explicit_app) = app {
            self.ensure_app_allowed_by_query_with_options(explicit_app, policy, already_confirmed)?;
            return Ok(());
        } else if let Some(info) = self.backend.default_file_app(path)? {
            return self.ensure_app_allowed_with_options(&info, policy, false, already_confirmed);
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .active_lease_for_scope()
            .and_then(|l| l.scoped_apps.as_ref())
            .is_some()
        {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                "open_file cannot verify the target app against this session's requested app scope",
                "Call session_start without an apps restriction or pass an explicit allowed `app`.",
            ));
        }
        Ok(())
    }

    fn ensure_read_text_allowed_with_options(
        &self,
        ref_id: Option<&str>,
        window_id: Option<u32>,
        mode: ReadTextMode,
        policy: &PolicyConfig,
        already_confirmed: bool,
    ) -> Result<(), RpcError> {
        if mode == ReadTextMode::Clipboard {
            return Ok(());
        }
        if let Some(r) = ref_id {
            let resolved = self.backend.resolve_ref(r)?;
            self.ensure_app_allowed_with_options(&resolved.app, policy, false, already_confirmed)?;
        } else if let Some(wid) = window_id {
            let win = self
                .backend
                .windows(None)?
                .into_iter()
                .find(|w| w.id == wid)
                .ok_or_else(|| {
                    RpcError::with_next(
                        ErrorCode::NotFound,
                        format!("window w{wid} not found"),
                        "Call list_windows to inspect currently open window IDs.",
                    )
                })?;
            self.ensure_app_allowed_with_options(&win.app, policy, false, already_confirmed)?;
        } else if let Some(app) = self.backend.focused_app()? {
            self.ensure_app_allowed_with_options(&app, policy, false, already_confirmed)?;
        }
        Ok(())
    }

    fn ensure_read_text_allowed(
        &self,
        ref_id: Option<&str>,
        window_id: Option<u32>,
        mode: ReadTextMode,
        policy: &PolicyConfig,
    ) -> Result<(), RpcError> {
        self.ensure_read_text_allowed_with_options(ref_id, window_id, mode, policy, false)
    }

    fn capture_snapshot(
        &self,
        params: &SnapshotParams,
        policy: &PolicyConfig,
    ) -> Result<Snapshot, RpcError> {
        self.capture_snapshot_with_options(params, policy, false)
    }

    fn capture_snapshot_with_options(
        &self,
        params: &SnapshotParams,
        policy: &PolicyConfig,
        already_confirmed: bool,
    ) -> Result<Snapshot, RpcError> {
        let mut snap = self.backend.snapshot(params, policy.redact_passwords)?;
        sanitize_snapshot_bounds(&mut snap);
        self.ensure_app_allowed_with_options(&snap.app, policy, false, already_confirmed)?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.set_snapshot_for_scope(snap.clone());
        Ok(snap)
    }

    fn has_lease_owner_app_policy(&self, policy: &PolicyConfig) -> bool {
        if !policy.deny_apps.is_empty()
            || (!policy.confirm_apps.is_empty() && policy.mode != PolicyMode::Confirm)
        {
            return true;
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_lease_for_scope()
            .and_then(|l| l.scoped_apps.as_ref())
            .is_some()
    }

    fn resolve_screenshot_target_app(
        &self,
        target: &ScreenshotTarget,
    ) -> Result<Option<AppInfo>, RpcError> {
        match target {
            ScreenshotTarget::App { app } => {
                let wins = self.backend.windows(Some(app))?;
                let info =
                    if let Some(win) = best_matching_window(&wins, app).or_else(|| wins.first()) {
                        win.app.clone()
                    } else if let Some(found) = self.backend.find_app(app)? {
                        found
                    } else {
                        Self::synthetic_app_for_query(app)
                    };
                Ok(Some(info))
            }
            ScreenshotTarget::Window { window_id } => Ok(self
                .backend
                .windows(None)?
                .into_iter()
                .find(|w| w.id == *window_id)
                .map(|w| w.app)),
            ScreenshotTarget::Display { .. } | ScreenshotTarget::Region { .. } => Ok(None),
        }
    }

    /// Enforce opt-in `deny_apps`, `confirm_apps`, and active session `scoped_apps` on explicit
    /// `App` or `Window` screenshot targets for the active lease owner before any frame cache
    /// lookup, overlapped raw frame grab, or backend capture.
    /// Returns `Ok((target_checked, confirmed))` where `target_checked` is `true` when an explicit
    /// target app was resolved and checked, and `confirmed` is `true` when `confirm_apps`
    /// confirmation was already granted (either previously or by this check).
    fn ensure_lease_owner_screenshot_target_policy(
        &self,
        target: &ScreenshotTarget,
        policy: &PolicyConfig,
        already_confirmed: bool,
    ) -> Result<(bool, bool), RpcError> {
        if !matches!(
            target,
            ScreenshotTarget::App { .. } | ScreenshotTarget::Window { .. }
        ) {
            return Ok((false, already_confirmed));
        }
        if !self.has_lease_owner_app_policy(policy) {
            return Ok((false, already_confirmed));
        }
        let Some(app) = self.resolve_screenshot_target_app(target)? else {
            return Ok((false, already_confirmed));
        };
        let confirmed =
            self.ensure_app_allowed_returning_confirmed(&app, policy, false, already_confirmed)?;
        Ok((true, confirmed))
    }

    /// Enforce opt-in `deny_apps` / `confirm_apps` on explicit `Window` or `App` screenshot
    /// targets for shared read-only observers without applying another session's `scoped_apps`.
    /// Returns `Ok(true)` when the user explicitly confirmed `confirm_apps`.
    fn ensure_shared_screenshot_target_policy(
        &self,
        target: &ScreenshotTarget,
        policy: &PolicyConfig,
    ) -> Result<bool, RpcError> {
        if policy.deny_apps.is_empty() && policy.confirm_apps.is_empty() {
            return Ok(false);
        }
        let target_app = self.resolve_screenshot_target_app(target)?;
        if let Some(app) = target_app
            && check_app_policy(policy, &app)?
            && policy.mode != PolicyMode::Confirm
        {
            let ok = self.backend.confirm_dialog(
                "agent-desktop confirmation",
                &format!("Allow screenshot of {}?", app.name),
            )?;
            if !ok {
                return Err(RpcError::new(
                    ErrorCode::PolicyDenied,
                    format!("user denied screenshot of {}", app.name),
                ));
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Capture an ephemeral snapshot for a shared read-only observer (e.g. `screenshot --annotate`
    /// while another session holds the lease). Never overwrites `last_snapshot` / `last_snapshot_id`
    /// or `SnapshotRefLru`, and enforces global `deny_apps` / `confirm_apps` policy without applying
    /// the active lease holder's `scoped_apps`.
    fn capture_snapshot_ephemeral_shared(
        &self,
        params: &SnapshotParams,
        policy: &PolicyConfig,
        already_confirmed: bool,
    ) -> Result<Snapshot, RpcError> {
        let mut snap = self
            .backend
            .snapshot_ephemeral(params, policy.redact_passwords)?;
        sanitize_snapshot_bounds(&mut snap);
        let needs_confirm = check_app_policy(policy, &snap.app)?;
        if needs_confirm && policy.mode != PolicyMode::Confirm && !already_confirmed {
            let ok = self.backend.confirm_dialog(
                "agent-desktop confirmation",
                &format!("Allow screenshot annotation of {}?", snap.app.name),
            )?;
            if !ok {
                return Err(RpcError::new(
                    ErrorCode::PolicyDenied,
                    format!("user denied screenshot annotation of {}", snap.app.name),
                ));
            }
        }
        Ok(snap)
    }

    fn execute_screenshot_raw(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
        params: &ScreenshotParams,
        rpc_start: Instant,
    ) -> Result<(ScreenshotResult, Option<Vec<u8>>), RpcError> {
        params.validate()?;
        let policy = self.policy.load()?;
        self.ensure_display_ready(true)?;
        let access = self.prepare_screenshot_session(
            client_id,
            session_id,
            caller,
            &policy,
            params.focus_mode,
        )?;
        let (is_lease_owner, active_sid) = match access {
            ScreenshotAccess::SessionOwned(sid) => (true, Some(sid)),
            ScreenshotAccess::ReadOnlyShared => (false, None),
        };
        let target_confirmed = if !is_lease_owner {
            self.ensure_shared_screenshot_target_policy(&params.target, &policy)?
        } else {
            false
        };
        let out = self.capture_screenshot_raw_with_options(
            params,
            &policy,
            is_lease_owner,
            target_confirmed,
        )?;
        let elapsed_ms = rpc_start.elapsed().as_millis() as u64;
        if elapsed_ms >= SLOW_RPC_AUDIT_MS {
            let detail = format!("{}x{}", out.0.width, out.0.height);
            self.audit.record(AuditEvent {
                caller,
                session_id: active_sid.as_deref(),
                detail: Some(&detail),
                rpc: Some("screenshot"),
                duration_ms: Some(elapsed_ms),
                ..AuditEvent::new(self.clock.now(), "screenshot")
            });
        }
        Ok(out)
    }

    /// Capture a screenshot and return `(metadata_without_base64, optional_raw_bytes)` for
    /// zero-Base64 binary HTTP transfer (`/v1/screenshot`).
    pub fn capture_screenshot_binary(
        &self,
        client_id: Option<u64>,
        session_id: Option<&str>,
        caller: Option<&str>,
        params: &ScreenshotParams,
    ) -> Result<(ScreenshotResult, Option<Vec<u8>>), RpcError> {
        let rpc_start = Instant::now();
        let res = match self.resolve_isolated_scope_for_request(client_id, session_id) {
            Ok(_scope) => {
                self.execute_screenshot_raw(client_id, session_id, caller, params, rpc_start)
            }
            Err(err) => Err(err),
        };
        if let Err(ref err) = res {
            self.record_rpc_error(
                "screenshot",
                client_id,
                caller,
                session_id,
                err.code,
                rpc_start.elapsed().as_millis() as u64,
            );
        }
        res
    }

    fn invalidate_frame_caches(&self) {
        let now = self.clock.now();
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ring) = st.frame_ring_mut_for_scope() {
                ring.invalidate_all(now);
            }
        }
        self.backend.invalidate_caches();
    }

    fn capture_screenshot(
        &self,
        params: &ScreenshotParams,
        policy: &PolicyConfig,
    ) -> Result<ScreenshotResult, RpcError> {
        let (mut meta, raw_bytes) =
            self.capture_screenshot_raw_with_options(params, policy, true, false)?;
        meta.data_base64 = raw_bytes.map(|b| BASE64.encode(&b));
        Ok(meta)
    }

    fn capture_screenshot_raw_with_options(
        &self,
        params: &ScreenshotParams,
        policy: &PolicyConfig,
        is_lease_owner: bool,
        target_confirmed: bool,
    ) -> Result<(ScreenshotResult, Option<Vec<u8>>), RpcError> {
        let (owner_target_checked, target_confirmed) = if is_lease_owner {
            self.ensure_lease_owner_screenshot_target_policy(
                &params.target,
                policy,
                target_confirmed,
            )?
        } else {
            (false, target_confirmed)
        };
        let effective_focus_mode = if is_lease_owner {
            params.focus_mode
        } else {
            FocusMode::Background
        };
        let needs_pre_capture_policy = if is_lease_owner {
            matches!(params.target, ScreenshotTarget::Window { .. })
                && !owner_target_checked
                && self.has_lease_owner_app_policy(policy)
        } else {
            !target_confirmed && (!policy.deny_apps.is_empty() || !policy.confirm_apps.is_empty())
        };
        let (annotate_boxes, snapshot_id, overlapped_frame) = if params.annotate
            && effective_focus_mode != FocusMode::Foreground
            && !needs_pre_capture_policy
        {
            let snap_params = snapshot_params_for_target(&params.target, effective_focus_mode);
            // Overlap AX tree traversal and raw frame grab (e.g. cold ScreenCaptureKit / X11)
            // safely on non-foreground annotated screenshots. Keep `capture_snapshot` on the
            // calling thread so Tokio `spawn_blocking` callers (such as Linux AT-SPI2 D-Bus
            // connection caching) retain their ambient runtime handle, and run the raw frame
            // grab on the scoped worker thread. Foreground mode and unconfirmed pre-capture
            // policy checks stay sequential so focus activation or confirmation completes before
            // capture.
            let active_output = current_session_output();
            let (snap_res, raw_res) = std::thread::scope(|s| {
                let frame_handle = s.spawn(move || {
                    let _scope = enter_session_output_scope(active_output);
                    self.backend.capture_raw_frame(
                        &params.target,
                        params.format,
                        effective_focus_mode,
                        params.max_width,
                    )
                });
                let snap_res = if is_lease_owner {
                    self.capture_snapshot_with_options(&snap_params, policy, target_confirmed)
                } else {
                    self.capture_snapshot_ephemeral_shared(&snap_params, policy, target_confirmed)
                };
                let frame_res = match frame_handle.join() {
                    Ok(res) => res,
                    Err(_) => Err(RpcError::new(
                        ErrorCode::Internal,
                        "screenshot capture worker thread panicked",
                    )),
                };
                (snap_res, frame_res)
            });
            let (boxes, sid) = match snap_res {
                Ok(snap) => (collect_annotate_boxes(&snap, 80), Some(snap.snapshot_id)),
                Err(err) if err.code == ErrorCode::PolicyDenied => return Err(err),
                Err(_) => (Vec::new(), None),
            };
            (boxes, sid, raw_res?)
        } else if params.annotate {
            let snap_params = snapshot_params_for_target(&params.target, effective_focus_mode);
            let snap_res = if is_lease_owner {
                self.capture_snapshot_with_options(&snap_params, policy, target_confirmed)
            } else {
                self.capture_snapshot_ephemeral_shared(&snap_params, policy, target_confirmed)
            };
            let (boxes, sid) = match snap_res {
                Ok(snap) => (collect_annotate_boxes(&snap, 80), Some(snap.snapshot_id)),
                Err(err) if err.code == ErrorCode::PolicyDenied => return Err(err),
                Err(_) => (Vec::new(), None),
            };
            (boxes, sid, None)
        } else {
            (Vec::new(), None, None)
        };

        let frame_key = FrameKey::from_target(&params.target);
        let (raw, hash) = if let Some(raw_frame) = overlapped_frame {
            let raw = raw_frame.finalize(params.format, &annotate_boxes, params.max_width)?;
            let hash = short_sha256(&raw.bytes);
            if is_lease_owner && annotate_boxes.is_empty() {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ring) = st.frame_ring_mut_for_scope() {
                    ring.record(
                        self.clock.now(),
                        frame_key,
                        params.format,
                        params.max_width,
                        raw.clone(),
                        hash.clone(),
                    );
                }
            }
            (raw, hash)
        } else {
            let now = self.clock.now();
            // Serve unannotated screenshots from the warm frame ring if captured within 120 ms
            // with no intervening action/wait/sleep (bypass when caller polls `if_changed_since`).
            let cached = if params.if_changed_since.is_none()
                && annotate_boxes.is_empty()
                && effective_focus_mode != FocusMode::Foreground
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.frame_ring_mut_for_scope().and_then(|ring| {
                    ring.get_fresh(
                        now,
                        &frame_key,
                        params.format,
                        params.max_width,
                        DEFAULT_WARM_FRAME_TTL_MS,
                    )
                })
            } else {
                None
            };

            if let Some(hit) = cached {
                (hit.raw, hit.hash)
            } else {
                let raw: RawScreenshot = self.backend.capture(
                    &params.target,
                    params.format,
                    &annotate_boxes,
                    effective_focus_mode,
                    params.max_width,
                )?;
                let hash = short_sha256(&raw.bytes);
                if is_lease_owner && annotate_boxes.is_empty() {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(ring) = st.frame_ring_mut_for_scope() {
                        ring.record(
                            self.clock.now(),
                            frame_key,
                            params.format,
                            params.max_width,
                            raw.clone(),
                            hash.clone(),
                        );
                    }
                }
                (raw, hash)
            }
        };

        if !raw.display_bounds.is_finite() {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "backend returned non-finite screenshot bounds",
            ));
        }

        let unchanged = params
            .if_changed_since
            .as_deref()
            .is_some_and(|prev| prev == hash);

        let (window_scoped, target_app_query, target_window_id) = match &params.target {
            ScreenshotTarget::App { app } => (true, Some(app.clone()), None),
            ScreenshotTarget::Window { window_id } => (true, None, Some(*window_id)),
            ScreenshotTarget::Display { .. } | ScreenshotTarget::Region { .. } => {
                (false, None, None)
            }
        };

        let warnings = if window_scoped {
            let overlays = self.filter_overlays_for_target(
                self.backend
                    .occluding_overlays_in_rect(raw.display_bounds, None),
                target_app_query.as_deref(),
                target_window_id,
            );
            format_screenshot_overlay_warnings(&overlays)
        } else {
            Vec::new()
        };

        if is_lease_owner {
            let display_shot_idx = match &params.target {
                ScreenshotTarget::Display { index: Some(idx) } => Some(*idx),
                ScreenshotTarget::Display { index: None } => {
                    let main_idx = self
                        .backend
                        .displays()
                        .ok()
                        .and_then(|ds| {
                            ds.iter()
                                .find(|d| d.main)
                                .or_else(|| ds.first())
                                .map(|d| d.index)
                        })
                        .unwrap_or(0);
                    Some(main_idx)
                }
                ScreenshotTarget::Window { .. }
                | ScreenshotTarget::App { .. }
                | ScreenshotTarget::Region { .. } => None,
            };

            let sticky_update = match &params.target {
                ScreenshotTarget::Window { window_id } => Some(ActPostTarget::Window(*window_id)),
                ScreenshotTarget::App { app } => Some(ActPostTarget::App(app.clone())),
                ScreenshotTarget::Display { .. } | ScreenshotTarget::Region { .. } => None,
            };

            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let cached_shot = CachedShot {
                width: raw.width,
                height: raw.height,
                display_bounds: raw.display_bounds,
                window_scoped,
                target_app_query,
                target_window_id,
            };
            st.record_shot_for_scope(display_shot_idx, cached_shot, hash.clone(), sticky_update);
        }

        let annotated_refs = annotate_boxes.into_iter().map(|b| b.ref_id).collect();
        let bytes_opt = if unchanged { None } else { Some(raw.bytes) };

        let meta = ScreenshotResult {
            snapshot_id,
            width: raw.width,
            height: raw.height,
            display_bounds: raw.display_bounds,
            mime_type: raw.mime_type,
            hash,
            unchanged,
            data_base64: None,
            annotated_refs,
            warnings,
        };
        Ok((meta, bytes_opt))
    }

    #[allow(clippy::too_many_arguments)]
    fn find_matches_once(
        &self,
        query: &str,
        role: Option<&str>,
        app: Option<&str>,
        window_id: Option<u32>,
        limit: usize,
        policy: &PolicyConfig,
        policy_check: FindPolicyCheck,
        persist_refs: bool,
    ) -> Result<(Vec<desktop_proto::FindMatch>, AppInfo, Option<u32>), RpcError> {
        let check_app = |info: &AppInfo| -> Result<(), RpcError> {
            match policy_check {
                FindPolicyCheck::ReadOnly => {
                    let _ = self.check_app_policy_read_only(info, policy, false)?;
                    Ok(())
                }
                FindPolicyCheck::Enforce { already_confirmed } => {
                    self.ensure_app_allowed_with_options(info, policy, false, already_confirmed)
                }
            }
        };
        let find_params = FindParams {
            query: query.to_string(),
            role: role.map(str::to_string),
            app: app.map(str::to_string),
            window_id,
            limit,
        };
        if let Some(fast) = self
            .backend
            .find_elements(&find_params, policy.redact_passwords)?
        {
            check_app(&fast.app)?;
            return Ok((fast.matches, fast.app, fast.window_id));
        }
        let snap_params = SnapshotParams {
            app: app.map(str::to_string),
            window_id,
            root_ref: None,
            max_depth: Some(16),
            max_nodes: Some(500),
            focus_mode: FocusMode::Background,
            include_bounds: false,
        };
        let snap = if persist_refs {
            self.backend
                .snapshot(&snap_params, policy.redact_passwords)?
        } else {
            self.backend
                .snapshot_ephemeral(&snap_params, policy.redact_passwords)?
        };
        check_app(&snap.app)?;
        let matches = find_in_snapshot(&snap, query, role, limit);
        Ok((matches, snap.app, snap.window_id))
    }

    /// Capture an internal snapshot without overwriting `EngineState.last_snapshot` or
    /// `last_snapshot_id` and without evicting caller-held refs from `SnapshotRefLru`.
    fn capture_snapshot_ephemeral(
        &self,
        params: &SnapshotParams,
        policy: &PolicyConfig,
    ) -> Result<Snapshot, RpcError> {
        let snap = self
            .backend
            .snapshot_ephemeral(params, policy.redact_passwords)?;
        self.ensure_app_allowed(&snap.app, policy)?;
        Ok(snap)
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_query_target(
        &self,
        query: &str,
        role: Option<&str>,
        explicit_app: Option<&str>,
        explicit_window_id: Option<u32>,
        timeout_ms: Option<u64>,
        policy: &PolicyConfig,
        active_sid: &str,
        already_confirmed: bool,
        post_target_hint: Option<&ActPostTarget>,
    ) -> Result<(String, Option<ActPostTarget>), RpcError> {
        let (eff_app, eff_wid) = match (explicit_app, explicit_window_id) {
            (Some(a), w) => (Some(a.to_string()), w),
            (None, Some(w)) => (None, Some(w)),
            (None, None) => match post_target_hint {
                Some(ActPostTarget::Window(wid)) => (None, Some(*wid)),
                Some(ActPostTarget::App(a)) => (Some(a.clone()), None),
                None => (None, None),
            },
        };
        let timeout =
            StdDuration::from_millis(timeout_ms.unwrap_or(DEFAULT_QUERY_TARGET_TIMEOUT_MS));
        let start = Instant::now();
        let deadline = start + timeout;

        loop {
            self.check_session_not_paused(active_sid)?;
            let (matches, app, wid) = match self.find_matches_once(
                query,
                role,
                eff_app.as_deref(),
                eff_wid,
                1,
                policy,
                FindPolicyCheck::Enforce { already_confirmed },
                true,
            ) {
                Ok(res) => res,
                Err(err) if err.code == ErrorCode::NotFound => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(err);
                    }
                    let rem = deadline.saturating_duration_since(now);
                    self.backend
                        .wait_for_ui_event(None, rem.min(StdDuration::from_millis(120)));
                    continue;
                }
                Err(err) => return Err(err),
            };
            if let Some(hit) = matches.into_iter().next() {
                let target = wid.map(ActPostTarget::Window).or_else(|| {
                    let key = app_target_key(&app, "");
                    (!key.trim().is_empty()).then_some(ActPostTarget::App(key))
                });
                return Ok((hit.ref_id, target));
            }
            let now = Instant::now();
            if now >= deadline {
                let role_desc = role.map(|r| format!(" (role={r:?})")).unwrap_or_default();
                return Err(RpcError::with_next(
                    ErrorCode::NotFound,
                    format!(
                        "query {query:?}{role_desc} did not match any element within {} ms",
                        start.elapsed().as_millis()
                    ),
                    "Check the element label/role with find or snapshot, or raise timeout_ms.",
                ));
            }
            let rem = deadline.saturating_duration_since(now);
            self.backend
                .wait_for_ui_event(app.pid, rem.min(StdDuration::from_millis(120)));
        }
    }

    fn resolve_target_point(
        &self,
        target: &Target,
        policy: &PolicyConfig,
    ) -> Result<ResolvedTargetPoint, RpcError> {
        match target {
            Target::Ref { ref_id } => {
                let resolved = self.backend.resolve_ref(ref_id)?;
                // Enforce deny_apps and session scope before inspecting bounds so denied or
                // out-of-scope refs always fail with PolicyDenied (matching inspect_step_plan,
                // Click, and Scroll).
                self.check_app_policy_read_only(&resolved.app, policy, false)?;
                let post_target = post_target_from_resolved(&resolved);
                let point = resolved
                    .bounds
                    .filter(|b| !b.is_empty())
                    .map(|b| b.center())
                    .ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::StaleRef,
                            format!("{ref_id} has no visible bounding box"),
                            "Take a fresh snapshot or screenshot.",
                        )
                    })?;
                Ok(ResolvedTargetPoint {
                    point,
                    post_target,
                    ref_app: Some(resolved.app),
                })
            }
            Target::Point { x, y, display } => {
                if let Some(idx) = display {
                    let displays = self.backend.displays()?;
                    let disp = displays.iter().find(|d| d.index == *idx).ok_or_else(|| {
                        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(shots) = st.shots_by_display_mut_for_scope() {
                            shots.remove(idx);
                        }
                        RpcError::with_next(
                            ErrorCode::NotFound,
                            format!("display {idx} not found ({} active)", displays.len()),
                            "Call list_windows with include_displays=true to inspect active display indices.",
                        )
                    })?;
                    let matching_shot = {
                        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.shots_by_display_mut_for_scope()
                            .and_then(|shots| match shots.get(idx) {
                                Some(shot) if shot.display_bounds == disp.bounds => {
                                    Some(shot.clone())
                                }
                                Some(_) => {
                                    shots.remove(idx);
                                    None
                                }
                                None => None,
                            })
                    };
                    if let Some(shot) = matching_shot {
                        let point = screenshot_to_global(
                            shot.display_bounds,
                            shot.width,
                            shot.height,
                            *x,
                            *y,
                        )?;
                        return Ok(ResolvedTargetPoint {
                            point,
                            post_target: None,
                            ref_app: None,
                        });
                    }
                    let point = display_local_to_global(disp.bounds, *x, *y)?;
                    return Ok(ResolvedTargetPoint {
                        point,
                        post_target: None,
                        ref_app: None,
                    });
                }
                let cached_shot = {
                    let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.last_shot_for_scope().cloned()
                };
                if let Some(shot) = cached_shot {
                    let point =
                        screenshot_to_global(shot.display_bounds, shot.width, shot.height, *x, *y)?;
                    return Ok(ResolvedTargetPoint {
                        point,
                        post_target: None,
                        ref_app: None,
                    });
                }
                // Fallback: if no screenshot has been taken yet and coordinates are direct display
                // points (e.g. from snapshot bounds), validate finiteness and pass through directly.
                if !x.is_finite() || !y.is_finite() {
                    return Err(RpcError::new(
                        ErrorCode::InvalidInput,
                        "point coordinates must be finite numbers",
                    ));
                }
                Ok(ResolvedTargetPoint {
                    point: Point { x: *x, y: *y },
                    post_target: None,
                    ref_app: None,
                })
            }
            Target::Query { .. } => Err(RpcError::new(
                ErrorCode::Internal,
                "query target must be resolved to a ref before point resolution",
            )),
        }
    }

    fn ensure_target_point_allowed(
        &self,
        resolved: &ResolvedTargetPoint,
        policy: &PolicyConfig,
        already_confirmed: bool,
    ) -> Result<(), RpcError> {
        if let Some(ref_app) = resolved.ref_app.as_ref() {
            self.ensure_app_allowed_with_options(ref_app, policy, false, already_confirmed)?;
        }
        if let Some(top_app) = self.backend.app_at_point(resolved.point)?
            && resolved
                .ref_app
                .as_ref()
                .is_none_or(|ref_app| !same_policy_app(ref_app, &top_app))
        {
            self.ensure_app_allowed_with_options(&top_app, policy, false, already_confirmed)?;
        }
        Ok(())
    }

    fn resolve_usable_post_target(
        &self,
        target: Option<&ActPostTarget>,
        check_window_visible: bool,
    ) -> Option<ActPostTarget> {
        match target {
            Some(ActPostTarget::Window(wid)) => {
                if check_window_visible {
                    // Reject windows known to be minimized/offscreen, while preserving floating
                    // panels (`layer != 0`) that `windows(None)` may omit on macOS (closed windows
                    // still fall back cleanly to display capture when `capture_screenshot` fails).
                    let known_hidden = self.backend.windows(None).ok().is_some_and(|wins| {
                        wins.iter()
                            .find(|w| w.id == *wid)
                            .is_some_and(|w| !w.on_screen || w.minimized)
                    });
                    (!known_hidden).then_some(ActPostTarget::Window(*wid))
                } else {
                    Some(ActPostTarget::Window(*wid))
                }
            }
            Some(ActPostTarget::App(app)) => {
                // Only target the tracked app when it currently has at least one visible normal
                // (`layer == 0`) window, avoiding empty/application-only snapshots or menu-bar/backdrop
                // captures right after launch or Quit.
                let has_visible = self.backend.windows(Some(app)).ok().is_some_and(|wins| {
                    wins.iter()
                        .any(|w| w.on_screen && !w.minimized && w.layer == 0)
                });
                has_visible.then(|| ActPostTarget::App(app.clone()))
            }
            None => None,
        }
    }

    fn capture_post_wait(
        &self,
        after: PostAction,
        condition: &WaitCondition,
        matched_post_target: Option<&ActPostTarget>,
        base_snapshot: Option<&Snapshot>,
        policy: &PolicyConfig,
    ) -> (
        Option<Snapshot>,
        Option<SnapshotDiff>,
        Option<ScreenshotResult>,
    ) {
        if after == PostAction::None {
            return (None, None, None);
        }

        // For `wait(visual_change, after: "screenshot" | "annotated")`, capture the exact
        // `visual_change` target (including display index and region crops) directly.
        if matches!(after, PostAction::Screenshot | PostAction::Annotated)
            && let WaitCondition::VisualChange { target } = condition
        {
            let annotate = after == PostAction::Annotated;
            let primary = self.capture_screenshot(
                &ScreenshotParams {
                    target: target.clone(),
                    annotate,
                    focus_mode: FocusMode::Background,
                    ..ScreenshotParams::default()
                },
                policy,
            );
            let shot = match primary {
                Ok(s) => Some(s),
                Err(err) if err.code == ErrorCode::PolicyDenied => None,
                Err(_) if *target != ScreenshotTarget::Display { index: None } => self
                    .capture_screenshot(
                        &ScreenshotParams {
                            annotate,
                            focus_mode: FocusMode::Background,
                            ..ScreenshotParams::default()
                        },
                        policy,
                    )
                    .ok(),
                Err(_) => None,
            };
            return (None, None, shot);
        }

        let fallback_target = matched_post_target
            .is_none()
            .then(|| self.post_target_for_wait_condition(condition))
            .flatten();
        let effective_target = matched_post_target.or(fallback_target.as_ref());
        self.capture_post_action(
            after,
            FocusMode::Background,
            effective_target,
            base_snapshot,
            policy,
        )
    }

    fn post_target_for_wait_condition(&self, condition: &WaitCondition) -> Option<ActPostTarget> {
        match condition {
            WaitCondition::FocusedApp { app } => {
                let key = self
                    .backend
                    .focused_app()
                    .ok()
                    .flatten()
                    .filter(|focused| focused.matches_query(app))
                    .map(|focused| app_target_key(&focused, app))
                    .unwrap_or_else(|| app.clone());
                Some(ActPostTarget::App(key))
            }
            WaitCondition::Exists { app: Some(app), .. }
            | WaitCondition::Gone { app: Some(app), .. }
            | WaitCondition::WindowTitleContains { app: Some(app), .. } => {
                Some(ActPostTarget::App(app.clone()))
            }
            WaitCondition::TitleChanged {
                window_id: Some(wid),
                ..
            }
            | WaitCondition::Settled {
                window_id: Some(wid),
                ..
            } => Some(ActPostTarget::Window(*wid)),
            WaitCondition::TitleChanged { app: Some(app), .. }
            | WaitCondition::Settled { app: Some(app), .. } => {
                Some(ActPostTarget::App(app.clone()))
            }
            WaitCondition::AnyOf { conditions } => conditions
                .iter()
                .find_map(|c| self.post_target_for_wait_condition(c)),
            WaitCondition::VisualChange {
                target: ScreenshotTarget::Window { window_id },
            } => Some(ActPostTarget::Window(*window_id)),
            WaitCondition::VisualChange {
                target: ScreenshotTarget::App { app },
            } => Some(ActPostTarget::App(app.clone())),
            _ => None,
        }
    }

    fn capture_post_action(
        &self,
        after: PostAction,
        focus_mode: FocusMode,
        post_target: Option<&ActPostTarget>,
        base_snapshot: Option<&Snapshot>,
        policy: &PolicyConfig,
    ) -> (
        Option<Snapshot>,
        Option<SnapshotDiff>,
        Option<ScreenshotResult>,
    ) {
        if after == PostAction::None {
            return (None, None, None);
        }

        match after {
            PostAction::None => unreachable!("handled above"),
            PostAction::Snapshot | PostAction::Diff => {
                let usable_target = self.resolve_usable_post_target(post_target, false);
                let targeted = match &usable_target {
                    Some(ActPostTarget::Window(wid)) => Some(self.capture_snapshot(
                        &SnapshotParams {
                            window_id: Some(*wid),
                            focus_mode,
                            ..SnapshotParams::default()
                        },
                        policy,
                    )),
                    Some(ActPostTarget::App(app)) => Some(self.capture_snapshot(
                        &SnapshotParams {
                            app: Some(app.clone()),
                            focus_mode,
                            ..SnapshotParams::default()
                        },
                        policy,
                    )),
                    None => None,
                };
                let snap = match targeted {
                    Some(Ok(s)) => Some(s),
                    Some(Err(err)) if err.code == ErrorCode::PolicyDenied => None,
                    Some(Err(_)) | None => self
                        .capture_snapshot(
                            &SnapshotParams {
                                focus_mode,
                                ..SnapshotParams::default()
                            },
                            policy,
                        )
                        .ok(),
                };
                if after == PostAction::Diff {
                    let diff = snap.map(|mut s| {
                        let (diff, unchanged_aliases) =
                            compute_snapshot_diff_with_aliases(base_snapshot, &s);
                        if !unchanged_aliases.is_empty() {
                            self.backend
                                .alias_snapshot_refs(&s.snapshot_id, &unchanged_aliases);
                            let new_to_old: HashMap<String, String> = unchanged_aliases
                                .into_iter()
                                .map(|(old_ref, new_ref)| (new_ref, old_ref))
                                .collect();
                            rewrite_snapshot_refs(&mut s, &new_to_old);
                            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                            st.update_last_snapshot_if_matching_for_scope(s);
                        }
                        diff
                    });
                    (None, diff, None)
                } else {
                    (snap, None, None)
                }
            }
            PostAction::Screenshot | PostAction::Annotated => {
                let annotate = after == PostAction::Annotated;
                // When the current batch had no explicit window/app/ref step (e.g. coordinate
                // click/scroll/key), stay locked to this session's sticky window/app target
                // instead of snapping out to a full-display capture.
                let (effective_target, from_sticky) = match post_target {
                    Some(t) => (Some(t.clone()), false),
                    None => (self.sticky_screenshot_target(), true),
                };
                let usable_target =
                    self.resolve_usable_post_target(effective_target.as_ref(), from_sticky);
                if from_sticky && effective_target.is_some() && usable_target.is_none() {
                    self.apply_sticky_screenshot_target(PostTargetUpdate::Clear);
                }
                let targeted = match &usable_target {
                    Some(ActPostTarget::Window(wid)) => Some(self.capture_screenshot(
                        &ScreenshotParams {
                            target: ScreenshotTarget::Window { window_id: *wid },
                            annotate,
                            focus_mode,
                            ..ScreenshotParams::default()
                        },
                        policy,
                    )),
                    Some(ActPostTarget::App(app)) => Some(self.capture_screenshot(
                        &ScreenshotParams {
                            target: ScreenshotTarget::App { app: app.clone() },
                            annotate,
                            focus_mode,
                            ..ScreenshotParams::default()
                        },
                        policy,
                    )),
                    None => None,
                };
                let shot = match targeted {
                    Some(Ok(s)) => Some(s),
                    Some(Err(err)) if err.code == ErrorCode::PolicyDenied => None,
                    Some(Err(_)) | None => self
                        .capture_screenshot(
                            &ScreenshotParams {
                                annotate,
                                focus_mode,
                                ..ScreenshotParams::default()
                            },
                            policy,
                        )
                        .ok(),
                };
                (None, None, shot)
            }
        }
    }

    fn run_act(
        &self,
        client_id: Option<u64>,
        params: ActParams,
        policy: &PolicyConfig,
        caller: Option<&str>,
        active_sid: &str,
    ) -> Result<ActResult, RpcError> {
        let batch_start = Instant::now();
        if let Some(expected) = &params.expect_snapshot {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let current = st
                .last_snapshot_id_for_scope()
                .or_else(|| st.last_snapshot_for_scope().map(|s| s.snapshot_id.as_str()));
            if current != Some(expected.as_str()) {
                return Err(RpcError::with_next(
                    ErrorCode::StaleRef,
                    format!(
                        "expected snapshot {expected:?}, but current snapshot is {:?}",
                        current.unwrap_or("none")
                    ),
                    "Take a fresh snapshot and retry with the updated refs.",
                ));
            }
        }

        let pre_batch_snapshot = if params.after == PostAction::Diff {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .last_snapshot_for_scope()
                .cloned()
        } else {
            None
        };

        let total = params.steps.len();
        self.clear_dry_run_overlays();
        let mut batch_focus_guard = self.backend.begin_action_batch(params.focus_mode);
        let mut outcomes = Vec::with_capacity(total);
        let mut failed_error: Option<RpcError> = None;
        let mut stopped_early = false;
        let mut paused_early = false;
        let mut paused_step: Option<usize> = None;
        let mut deferred_session_end = false;
        let mut released = false;
        let mut post_target: Option<ActPostTarget> = None;
        let mut sticky_update = PostTargetUpdate::Keep;

        for (index, step) in params.steps.into_iter().enumerate() {
            if let Err(err) = self.check_session_not_paused(active_sid) {
                if err.code == ErrorCode::StoppedByUser {
                    stopped_early = true;
                    released = true;
                } else {
                    paused_early = true;
                    paused_step = Some(index);
                }
                failed_error = Some(err);
                break;
            }
            let step_start = Instant::now();
            let op_name = step_op_name(&step).to_string();
            let step_confirm_result = match self.confirm_step_if_needed(
                index,
                total,
                &step,
                params.focus_mode,
                policy,
                active_sid,
            ) {
                Ok(confirmed) => confirmed,
                Err((err, confirmed_outcome)) => {
                    let is_stop = err.code == ErrorCode::StoppedByUser;
                    let is_pause = err.code == ErrorCode::PausedByUser;
                    outcomes.push(StepOutcome {
                        index,
                        op: op_name,
                        ok: false,
                        detail: err.message.clone(),
                        used_background: false,
                        duration_ms: step_start.elapsed().as_millis() as u64,
                        text: None,
                        preview_bounds: None,
                        preview_point: None,
                        confirmed: confirmed_outcome,
                        warnings: Vec::new(),
                    });
                    if is_stop {
                        stopped_early = true;
                        self.finalize_user_stop(active_sid);
                        released = true;
                    } else if is_pause {
                        paused_early = true;
                        paused_step = Some(index);
                        self.backend.set_overlay_paused(true);
                    }
                    failed_error = Some(err);
                    break;
                }
            };
            let already_confirmed = step_confirm_result == Some(true);
            // Flush any borrowed focus before `Wait(FocusedApp)` so waiting for the prior app to
            // be frontmost does not stall until the end of the batch.
            if matches!(
                step,
                ActionStep::Wait {
                    until: WaitCondition::FocusedApp { .. },
                    ..
                }
            ) && let Some(guard) = batch_focus_guard.as_mut()
            {
                guard.flush_restore();
            }
            // Explicit focus-changing steps (`FocusWindow`, foreground `MoveWindow`/`OpenApp`,
            // non-background `OpenUrl`/`OpenFile`) discard any pending batch restore only after
            // the step succeeds, so a failed or policy-denied step never cancels restoring
            // focus/cursor borrowed by earlier Auto-mode steps.
            let discards_batch_restore = match &step {
                ActionStep::FocusWindow { .. } => true,
                ActionStep::MoveWindow { .. } | ActionStep::OpenApp { .. } => {
                    params.focus_mode == FocusMode::Foreground
                }
                ActionStep::OpenUrl { .. } | ActionStep::OpenFile { .. } => {
                    params.focus_mode != FocusMode::Background
                }
                _ => false,
            };
            match self.execute_step(
                step,
                params.focus_mode,
                policy,
                active_sid,
                already_confirmed,
                post_target.as_ref(),
            ) {
                Ok(exec) => {
                    if discards_batch_restore && let Some(guard) = batch_focus_guard.as_mut() {
                        guard.discard_restore();
                    }
                    // Invalidate warm frame caches after steps that may change screen contents
                    // so post-step or post-wait screenshots never return a pre-step cached frame.
                    if exec.mutated_screen {
                        self.invalidate_frame_caches();
                    }
                    if exec.released_session {
                        deferred_session_end = true;
                    }
                    match exec.post_target {
                        PostTargetUpdate::Keep => {}
                        PostTargetUpdate::Set(target) => {
                            post_target = Some(target.clone());
                            sticky_update = PostTargetUpdate::Set(target);
                        }
                        PostTargetUpdate::Clear => {
                            post_target = None;
                            sticky_update = PostTargetUpdate::Clear;
                        }
                    }
                    outcomes.push(StepOutcome {
                        index,
                        op: op_name,
                        ok: true,
                        detail: exec.detail,
                        used_background: exec.used_background,
                        duration_ms: step_start.elapsed().as_millis() as u64,
                        text: exec.text,
                        preview_bounds: None,
                        preview_point: None,
                        confirmed: step_confirm_result,
                        warnings: exec.warnings,
                    });
                }
                Err(err) => {
                    let is_stop = err.code == ErrorCode::StoppedByUser;
                    let is_pause = err.code == ErrorCode::PausedByUser;
                    outcomes.push(StepOutcome {
                        index,
                        op: op_name,
                        ok: false,
                        detail: err.message.clone(),
                        used_background: false,
                        duration_ms: step_start.elapsed().as_millis() as u64,
                        text: None,
                        preview_bounds: None,
                        preview_point: None,
                        confirmed: step_confirm_result,
                        warnings: Vec::new(),
                    });
                    if is_stop {
                        stopped_early = true;
                        // Ensure lease is torn down, control_active is disarmed, and the
                        // explicit-stop cooldown is recorded even when a backend step returned
                        // StoppedByUser directly without going through check_session_not_stopped().
                        self.finalize_user_stop(active_sid);
                        released = true;
                    } else if is_pause {
                        paused_early = true;
                        paused_step = Some(index);
                        self.backend.set_overlay_paused(true);
                    }
                    failed_error = Some(err);
                    break;
                }
            }
        }

        // Restore batch-level focus/cursor once after all steps finish, before post-action capture.
        drop(batch_focus_guard);

        if !released && sticky_update != PostTargetUpdate::Keep {
            self.apply_sticky_screenshot_target(sticky_update);
        }

        let completed = outcomes.iter().filter(|s| s.ok).count();
        let (snapshot, diff, screenshot) = if failed_error.is_none() {
            self.capture_post_action(
                params.after,
                params.focus_mode,
                post_target.as_ref(),
                pre_batch_snapshot.as_ref(),
                policy,
            )
        } else {
            (None, None, None)
        };

        let duration_ms = batch_start.elapsed().as_millis() as u64;
        let detail = if paused_early {
            format!(
                "{completed}/{total} steps (paused by user at step {})",
                paused_step.unwrap_or(completed)
            )
        } else if let Some(failed_step) = outcomes.iter().find(|s| !s.ok) {
            format!(
                "{completed}/{total} steps (failed at step {}: {})",
                failed_step.index, failed_step.op
            )
        } else {
            format!("{completed}/{total} steps")
        };
        let app_name = snapshot
            .as_ref()
            .map(|s| s.app.name.as_str())
            .or_else(|| diff.as_ref().map(|d| d.app.name.as_str()))
            .or(match post_target.as_ref() {
                Some(ActPostTarget::App(a)) => Some(a.as_str()),
                _ => None,
            });
        let window_id = snapshot
            .as_ref()
            .and_then(|s| s.window_id)
            .or_else(|| diff.as_ref().and_then(|d| d.window_id))
            .or(match post_target.as_ref() {
                Some(ActPostTarget::Window(wid)) => Some(*wid),
                _ => None,
            });
        self.audit.record(AuditEvent {
            caller,
            session_id: Some(active_sid),
            detail: Some(&detail),
            rpc: Some("act"),
            duration_ms: Some(duration_ms),
            error_code: failed_error.as_ref().map(|e| error_code_label(e.code)),
            app: app_name,
            window_id,
            truncated: snapshot
                .as_ref()
                .map(|s| s.truncated)
                .or_else(|| diff.as_ref().map(|d| d.truncated)),
            emitted_nodes: snapshot
                .as_ref()
                .map(|s| s.emitted_nodes)
                .or_else(|| diff.as_ref().map(|d| d.emitted_nodes)),
            total_nodes: snapshot
                .as_ref()
                .map(|s| s.total_nodes)
                .or_else(|| diff.as_ref().map(|d| d.total_nodes)),
            ..AuditEvent::new(self.clock.now(), "act")
        });

        if (params.release_after || deferred_session_end) && !released && !paused_early {
            let _ = self.handle_session_end(client_id, Some(active_sid), caller);
            released = true;
        }

        Ok(ActResult {
            completed,
            total,
            stopped_early,
            paused_early,
            paused_step,
            dry_run: false,
            error: failed_error,
            duration_ms,
            steps: outcomes,
            snapshot,
            diff,
            screenshot,
            released,
        })
    }

    /// Resolve every target in an `act(dry_run: true)` batch without mutating desktop state,
    /// render numbered live on-screen preview overlays (`1`, `2`, `3`, ...), and return the
    /// planned step outcomes.
    fn run_act_dry_run(
        &self,
        params: ActParams,
        policy: &PolicyConfig,
        caller: Option<&str>,
        active_sid: Option<&str>,
    ) -> Result<ActResult, RpcError> {
        let batch_start = Instant::now();
        if let Some(expected) = &params.expect_snapshot {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let current = st
                .last_snapshot_id_for_scope()
                .or_else(|| st.last_snapshot_for_scope().map(|s| s.snapshot_id.as_str()));
            if current != Some(expected.as_str()) {
                return Err(RpcError::with_next(
                    ErrorCode::StaleRef,
                    format!(
                        "expected snapshot {expected:?}, but current snapshot is {:?}",
                        current.unwrap_or("none")
                    ),
                    "Take a fresh snapshot and retry with the updated refs.",
                ));
            }
        }

        let total = params.steps.len();
        let mut outcomes = Vec::with_capacity(total);
        let mut preview_overlays: Vec<ResolvedOverlayItem> = Vec::new();
        let mut failed_error: Option<RpcError> = None;

        for (index, step) in params.steps.iter().enumerate() {
            let step_start = Instant::now();
            let op_name = step_op_name(step).to_string();
            let step_num = index + 1;
            match self.inspect_step_plan(step, params.focus_mode, policy) {
                Ok(plan) => {
                    let will_confirm = step.confirm() || plan.requires_policy_confirm;
                    let color = if will_confirm {
                        CONFIRM_ACCENT_COLOR
                    } else {
                        DRY_RUN_ACCENT_COLOR
                    };
                    let confirm_tag = if will_confirm { " [confirm]" } else { "" };
                    let detail = format!("{}{confirm_tag}", plan.summary);

                    let multi_geom = plan.overlay_geometries.len() > 1;
                    for (sub_idx, (geometry, style, short_label)) in
                        plan.overlay_geometries.into_iter().enumerate()
                    {
                        let id = if multi_geom {
                            format!("dry-run-{step_num}-{}", sub_idx + 1)
                        } else {
                            format!("dry-run-{step_num}")
                        };
                        let label_text = sanitize_text(
                            &format!("{step_num} · {short_label}{confirm_tag}"),
                            MAX_OVERLAY_LABEL_CHARS,
                        );
                        preview_overlays.push(ResolvedOverlayItem {
                            id,
                            geometry,
                            style,
                            label: Some(label_text),
                            color,
                            ttl_ms: Some(DEFAULT_DRY_RUN_OVERLAY_TTL_MS),
                            dismissible: true,
                        });
                    }

                    let warnings = self.dry_run_click_overlay_warnings(
                        step,
                        plan.preview_point,
                        params.focus_mode,
                    );
                    outcomes.push(StepOutcome {
                        index,
                        op: op_name,
                        ok: true,
                        detail,
                        used_background: true,
                        duration_ms: step_start.elapsed().as_millis() as u64,
                        text: None,
                        preview_bounds: plan.preview_bounds,
                        preview_point: plan.preview_point,
                        confirmed: None,
                        warnings,
                    });
                }
                Err(err) => {
                    outcomes.push(StepOutcome {
                        index,
                        op: op_name,
                        ok: false,
                        detail: err.message.clone(),
                        used_background: true,
                        duration_ms: step_start.elapsed().as_millis() as u64,
                        text: None,
                        preview_bounds: None,
                        preview_point: None,
                        confirmed: None,
                        warnings: Vec::new(),
                    });
                    failed_error = Some(err);
                    break;
                }
            }
        }

        if failed_error.is_none() {
            if preview_overlays.is_empty() {
                self.clear_dry_run_overlays();
            } else {
                self.apply_dry_run_overlays(preview_overlays)?;
            }
        }

        let completed = outcomes.iter().filter(|s| s.ok).count();
        let duration_ms = batch_start.elapsed().as_millis() as u64;
        let audit_detail = format!("dry_run: {completed}/{total} steps");
        self.audit.record(AuditEvent {
            caller,
            session_id: active_sid,
            detail: Some(&audit_detail),
            rpc: Some("act"),
            duration_ms: Some(duration_ms),
            error_code: failed_error.as_ref().map(|e| error_code_label(e.code)),
            ..AuditEvent::new(self.clock.now(), "act_dry_run")
        });

        Ok(ActResult {
            completed,
            total,
            stopped_early: false,
            paused_early: false,
            paused_step: None,
            dry_run: true,
            error: failed_error,
            duration_ms,
            steps: outcomes,
            snapshot: None,
            diff: None,
            screenshot: None,
            released: false,
        })
    }

    /// Atomically replace all active overlays whose ID starts with `prefix` with `new_items`,
    /// preserving unrelated Guide Mode overlays, enforcing `MAX_OVERLAY_ITEMS`, and syncing
    /// the backend before committing to `EngineState`.
    fn replace_prefixed_overlays(
        &self,
        prefix: &str,
        new_items: Vec<ResolvedOverlayItem>,
    ) -> Result<(), RpcError> {
        let _ov_guard = self
            .overlay_op_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dismissed = self.backend.take_dismissed_overlay_ids();
        let now = self.clock.now();
        let (next_overlays, to_render) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut next_overlays: Vec<ActiveOverlay> = st
                .active_overlays
                .iter()
                .filter(|o| {
                    !o.item.id.starts_with(prefix)
                        && !dismissed.iter().any(|d| d == &o.item.id)
                        && o.expires_at.is_none_or(|exp| now < exp)
                })
                .cloned()
                .collect();
            for item in new_items {
                let expires_at = item
                    .ttl_ms
                    .map(|ms| now + chrono::Duration::milliseconds(ms as i64));
                next_overlays.push(ActiveOverlay { item, expires_at });
            }
            if next_overlays.len() > MAX_OVERLAY_ITEMS {
                let overflow = next_overlays.len() - MAX_OVERLAY_ITEMS;
                next_overlays.drain(0..overflow);
            }
            let to_render = snapshot_active_overlays(&next_overlays, now);
            (next_overlays, to_render)
        };

        if to_render.is_empty() {
            self.backend.clear_overlay_annotations()?;
        } else {
            self.backend.set_overlay_annotations(&to_render)?;
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_overlays = next_overlays;
        Ok(())
    }

    fn apply_dry_run_overlays(
        &self,
        preview_items: Vec<ResolvedOverlayItem>,
    ) -> Result<(), RpcError> {
        self.replace_prefixed_overlays("dry-run-", preview_items)
    }

    fn clear_dry_run_overlays(&self) {
        let has_dry_run = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_overlays
            .iter()
            .any(|o| o.item.id.starts_with("dry-run-"));
        if has_dry_run {
            let _ = self.replace_prefixed_overlays("dry-run-", Vec::new());
        }
    }

    fn install_confirm_overlays(&self, items: Vec<ResolvedOverlayItem>) {
        if !items.is_empty() {
            let _ = self.replace_prefixed_overlays("confirm-step", items);
        }
    }

    fn clear_confirm_overlays(&self) {
        let _ = self.replace_prefixed_overlays("confirm-step", Vec::new());
    }

    /// Gate a step behind a live Guide Mode highlight + non-blocking user confirmation pill
    /// whenever the step sets `confirm: true` or targets an app in opt-in `policy.confirm_apps`.
    ///
    /// Returns:
    /// - `Ok(None)` when no confirmation was needed (fast path: zero extra backend calls).
    /// - `Ok(Some(true))` when the user explicitly allowed the step.
    /// - `Err((err, confirmed_outcome))` when pre-check failed (`None`) or user cancelled/stopped
    ///   (`Some(false)`).
    fn confirm_step_if_needed(
        &self,
        index: usize,
        total: usize,
        step: &ActionStep,
        focus_mode: FocusMode,
        policy: &PolicyConfig,
        active_sid: &str,
    ) -> Result<Option<bool>, (RpcError, Option<bool>)> {
        let explicit_confirm = step.confirm();
        let check_confirm_apps =
            policy.mode != PolicyMode::Confirm && !policy.confirm_apps.is_empty();
        if !explicit_confirm && !check_confirm_apps {
            return Ok(None);
        }

        let plan = self
            .inspect_step_plan(step, focus_mode, policy)
            .map_err(|err| (err, None))?;
        if !explicit_confirm && !plan.requires_policy_confirm {
            return Ok(None);
        }

        let step_num = index + 1;
        let highlight_items: Vec<ResolvedOverlayItem> = plan
            .overlay_geometries
            .into_iter()
            .enumerate()
            .map(|(sub_idx, (geometry, style, short_label))| {
                let id = if sub_idx == 0 {
                    "confirm-step".to_string()
                } else {
                    format!("confirm-step-{}", sub_idx + 1)
                };
                let label = sanitize_text(
                    &format!("Confirm {step_num}/{total}: {short_label}"),
                    MAX_OVERLAY_LABEL_CHARS,
                );
                ResolvedOverlayItem {
                    id,
                    geometry,
                    style,
                    label: Some(label),
                    color: CONFIRM_ACCENT_COLOR,
                    ttl_ms: None,
                    dismissible: false,
                }
            })
            .collect();

        // RAII guard ensures the target highlight overlay is always cleared on every exit path
        // (Allow, Cancel, Double-Esc, Stop, Timeout, or panic).
        let _highlight_guard = ConfirmHighlightGuard::install(self, highlight_items);

        let message = format!("Step {step_num}/{total}: {}", plan.target_label);
        let decision = self.backend.confirm_step_nonblocking(
            "agent-desktop confirmation",
            &message,
            &plan.target_label,
        );

        drop(_highlight_guard);

        match decision {
            Ok(allowed) => {
                // Re-check hard stop even if the confirmation returned cleanly so a concurrent
                // Double-Esc / Stop / `desktop stop` always reports `StoppedByUser`.
                if let Err(stop_err) = self.check_session_not_stopped(active_sid) {
                    return Err((stop_err, Some(false)));
                }
                if allowed {
                    Ok(Some(true))
                } else {
                    Err((
                        RpcError::with_next(
                            ErrorCode::PolicyDenied,
                            format!(
                                "user cancelled step {index} ({}): {}",
                                step_op_name(step),
                                plan.target_label
                            ),
                            "Check with the user before retrying this step.",
                        ),
                        Some(false),
                    ))
                }
            }
            Err(err) => {
                if err.code != ErrorCode::StoppedByUser
                    && let Err(stop_err) = self.check_session_not_stopped(active_sid)
                {
                    return Err((stop_err, Some(false)));
                }
                Err((err, Some(false)))
            }
        }
    }

    /// Read-only step inspection shared by `dry_run` preview and per-step confirmation highlight.
    /// Never mutates desktop state or pops up dialogs.
    fn inspect_step_plan(
        &self,
        step: &ActionStep,
        focus_mode: FocusMode,
        policy: &PolicyConfig,
    ) -> Result<StepPlan, RpcError> {
        let is_macos = self.backend.is_macos();
        match step {
            ActionStep::Click {
                target,
                button,
                count,
                modifiers,
                ..
            } => {
                parse_modifiers(modifiers, is_macos)?;
                let verb = click_verb(*button, *count);
                let mod_prefix = if modifiers.is_empty() {
                    String::new()
                } else {
                    format!("{}+", modifiers.join("+"))
                };
                match target {
                    Target::Ref { ref_id } => {
                        let resolved = self.backend.resolve_ref(ref_id)?;
                        let policy_confirm =
                            self.check_app_policy_read_only(&resolved.app, policy, false)?;
                        let bounds = resolved.bounds.filter(|b| !b.is_empty());
                        let point = bounds.map(|b| b.center());
                        let short = format!("{mod_prefix}{verb} {ref_id}");
                        let target_label = format!("{short} in {}", resolved.app.name);
                        let mut summary = format!("dry_run: {target_label}");
                        if let Some(b) = bounds {
                            summary.push_str(&format!(
                                " [{:.0},{:.0} {:.0}x{:.0}]",
                                b.x, b.y, b.width, b.height
                            ));
                        }
                        let overlay_geometries = bounds
                            .map(|b| {
                                vec![(ResolvedOverlayGeometry::Rect(b), OverlayStyle::Box, short)]
                            })
                            .unwrap_or_default();
                        Ok(StepPlan {
                            summary,
                            target_label,
                            preview_bounds: bounds,
                            preview_point: point,
                            overlay_geometries,
                            requires_policy_confirm: policy_confirm,
                        })
                    }
                    Target::Point { .. } => {
                        let pt = self.resolve_target_point(target, policy)?.point;
                        let (policy_confirm, app_suffix) = match self.backend.app_at_point(pt)? {
                            Some(app) => {
                                let c = self.check_app_policy_read_only(&app, policy, false)?;
                                (c, format!(" in {}", app.name))
                            }
                            None => (false, String::new()),
                        };
                        let short = format!("{mod_prefix}{verb} ({:.0},{:.0})", pt.x, pt.y);
                        let target_label = format!("{short}{app_suffix}");
                        Ok(StepPlan {
                            summary: format!("dry_run: {target_label}"),
                            target_label,
                            preview_bounds: None,
                            preview_point: Some(pt),
                            overlay_geometries: vec![(
                                ResolvedOverlayGeometry::Point(pt),
                                OverlayStyle::Pointer,
                                short,
                            )],
                            requires_policy_confirm: policy_confirm,
                        })
                    }
                    Target::Query {
                        query,
                        role,
                        app,
                        window_id,
                        ..
                    } => {
                        let short = match role.as_deref() {
                            Some(r) => format!("{mod_prefix}{verb} {r} {query:?}"),
                            None => format!("{mod_prefix}{verb} {query:?}"),
                        };
                        match self.find_matches_once(
                            query,
                            role.as_deref(),
                            app.as_deref(),
                            *window_id,
                            1,
                            policy,
                            FindPolicyCheck::ReadOnly,
                            true,
                        ) {
                            Err(err) if err.code == ErrorCode::PolicyDenied => return Err(err),
                            Ok((matches, matched_app, _)) => {
                                if let Some(hit) = matches.first()
                                    && let Ok(resolved) = self.backend.resolve_ref(&hit.ref_id)
                                {
                                    let policy_confirm = self.check_app_policy_read_only(
                                        &resolved.app,
                                        policy,
                                        false,
                                    )?;
                                    let bounds = resolved.bounds.filter(|b| !b.is_empty());
                                    let point = bounds.map(|b| b.center());
                                    let target_label =
                                        format!("{short} ({}) in {}", hit.ref_id, matched_app.name);
                                    let overlay_geometries = bounds
                                        .map(|b| {
                                            vec![(
                                                ResolvedOverlayGeometry::Rect(b),
                                                OverlayStyle::Box,
                                                short,
                                            )]
                                        })
                                        .unwrap_or_default();
                                    return Ok(StepPlan {
                                        summary: format!("dry_run: {target_label}"),
                                        target_label,
                                        preview_bounds: bounds,
                                        preview_point: point,
                                        overlay_geometries,
                                        requires_policy_confirm: policy_confirm,
                                    });
                                }
                            }
                            Err(_) => {}
                        }
                        let policy_confirm = match app.as_deref() {
                            Some(a) => self.check_app_policy_by_query_read_only(a, policy)?,
                            None => false,
                        };
                        let target_label = format!("{short} (dynamic)");
                        Ok(StepPlan {
                            summary: format!("dry_run: {target_label}"),
                            target_label,
                            preview_bounds: None,
                            preview_point: None,
                            overlay_geometries: Vec::new(),
                            requires_policy_confirm: policy_confirm,
                        })
                    }
                }
            }
            ActionStep::Hover { target, .. } => match target {
                Target::Ref { ref_id } => {
                    let resolved = self.backend.resolve_ref(ref_id)?;
                    let mut policy_confirm =
                        self.check_app_policy_read_only(&resolved.app, policy, false)?;
                    let bounds = resolved.bounds.filter(|b| !b.is_empty()).ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::StaleRef,
                            format!("{ref_id} has no visible bounding box"),
                            "Take a fresh snapshot or screenshot.",
                        )
                    })?;
                    let mut app_label = resolved.app.name.clone();
                    if let Some(top) = self.backend.app_at_point(bounds.center())? {
                        policy_confirm |= self.check_app_policy_read_only(&top, policy, false)?;
                        if top.name != resolved.app.name {
                            app_label = format!("{} (under {})", resolved.app.name, top.name);
                        }
                    }
                    let short = format!("hover {ref_id}");
                    let target_label = format!("{short} in {app_label}");
                    Ok(StepPlan {
                        summary: format!(
                            "dry_run: {target_label} [{:.0},{:.0} {:.0}x{:.0}]",
                            bounds.x, bounds.y, bounds.width, bounds.height
                        ),
                        target_label,
                        preview_bounds: Some(bounds),
                        preview_point: Some(bounds.center()),
                        overlay_geometries: vec![(
                            ResolvedOverlayGeometry::Rect(bounds),
                            OverlayStyle::Box,
                            short,
                        )],
                        requires_policy_confirm: policy_confirm,
                    })
                }
                Target::Point { .. } => {
                    let pt = self.resolve_target_point(target, policy)?.point;
                    let policy_confirm = match self.backend.app_at_point(pt)? {
                        Some(app) => self.check_app_policy_read_only(&app, policy, false)?,
                        None => false,
                    };
                    let short = format!("hover ({:.0},{:.0})", pt.x, pt.y);
                    Ok(StepPlan {
                        summary: format!("dry_run: {short}"),
                        target_label: short.clone(),
                        preview_bounds: None,
                        preview_point: Some(pt),
                        overlay_geometries: vec![(
                            ResolvedOverlayGeometry::Point(pt),
                            OverlayStyle::Pointer,
                            short,
                        )],
                        requires_policy_confirm: policy_confirm,
                    })
                }
                Target::Query {
                    query, role, app, ..
                } => {
                    let policy_confirm = match app.as_deref() {
                        Some(a) => self.check_app_policy_by_query_read_only(a, policy)?,
                        None => false,
                    };
                    let short = match role.as_deref() {
                        Some(r) => format!("hover {r} {query:?}"),
                        None => format!("hover {query:?}"),
                    };
                    Ok(StepPlan {
                        summary: format!("dry_run: {short} (dynamic)"),
                        target_label: format!("{short} (dynamic)"),
                        preview_bounds: None,
                        preview_point: None,
                        overlay_geometries: Vec::new(),
                        requires_policy_confirm: policy_confirm,
                    })
                }
            },
            ActionStep::Drag {
                from,
                to,
                modifiers,
                ..
            } => {
                parse_modifiers(modifiers, is_macos)?;
                let (p1, g1, d1, c1) = self.inspect_endpoint_target(from, policy)?;
                let (p2, g2, d2, c2) = self.inspect_endpoint_target(to, policy)?;
                let preview_bounds = match (p1, p2) {
                    (Some(a), Some(b)) => {
                        let min_x = a.x.min(b.x);
                        let min_y = a.y.min(b.y);
                        let max_x = a.x.max(b.x);
                        let max_y = a.y.max(b.y);
                        Some(Rect {
                            x: min_x,
                            y: min_y,
                            width: (max_x - min_x).max(1.0),
                            height: (max_y - min_y).max(1.0),
                        })
                    }
                    _ => None,
                };
                let mut overlay_geometries = Vec::new();
                if let Some(geom) = g1 {
                    overlay_geometries.push((
                        geom,
                        OverlayStyle::Circle,
                        format!("drag start {d1}"),
                    ));
                }
                if let Some(geom) = g2 {
                    overlay_geometries.push((geom, OverlayStyle::Arrow, format!("drag end {d2}")));
                }
                let target_label = format!("drag {d1} -> {d2}");
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds,
                    preview_point: p2.or(p1),
                    overlay_geometries,
                    requires_policy_confirm: c1 || c2,
                })
            }
            ActionStep::Scroll {
                target,
                direction,
                amount,
                ..
            } => {
                let dir = scroll_direction_label(*direction);
                match target {
                    Target::Ref { ref_id } => {
                        let resolved = self.backend.resolve_ref(ref_id)?;
                        let mut policy_confirm =
                            self.check_app_policy_read_only(&resolved.app, policy, false)?;
                        let bounds = resolved.bounds.filter(|b| !b.is_empty());
                        if focus_mode != FocusMode::Background
                            && let Some(b) = bounds
                            && let Some(top) = self.backend.app_at_point(b.center())?
                        {
                            policy_confirm |=
                                self.check_app_policy_read_only(&top, policy, false)?;
                        }
                        let short = format!("scroll {dir} x{amount} {ref_id}");
                        let target_label = format!("{short} in {}", resolved.app.name);
                        let overlay_geometries = bounds
                            .map(|b| {
                                vec![(ResolvedOverlayGeometry::Rect(b), OverlayStyle::Box, short)]
                            })
                            .unwrap_or_default();
                        Ok(StepPlan {
                            summary: format!("dry_run: {target_label}"),
                            target_label,
                            preview_bounds: bounds,
                            preview_point: bounds.map(|b| b.center()),
                            overlay_geometries,
                            requires_policy_confirm: policy_confirm,
                        })
                    }
                    Target::Point { .. } => {
                        let pt = self.resolve_target_point(target, policy)?.point;
                        let policy_confirm = match self.backend.app_at_point(pt)? {
                            Some(app) => self.check_app_policy_read_only(&app, policy, false)?,
                            None => false,
                        };
                        let short = format!("scroll {dir} x{amount} ({:.0},{:.0})", pt.x, pt.y);
                        Ok(StepPlan {
                            summary: format!("dry_run: {short}"),
                            target_label: short.clone(),
                            preview_bounds: None,
                            preview_point: Some(pt),
                            overlay_geometries: vec![(
                                ResolvedOverlayGeometry::Point(pt),
                                OverlayStyle::Circle,
                                short,
                            )],
                            requires_policy_confirm: policy_confirm,
                        })
                    }
                    Target::Query {
                        query, role, app, ..
                    } => {
                        let policy_confirm = match app.as_deref() {
                            Some(a) => self.check_app_policy_by_query_read_only(a, policy)?,
                            None => false,
                        };
                        let short = match role.as_deref() {
                            Some(r) => format!("scroll {dir} x{amount} {r} {query:?}"),
                            None => format!("scroll {dir} x{amount} {query:?}"),
                        };
                        Ok(StepPlan {
                            summary: format!("dry_run: {short} (dynamic)"),
                            target_label: format!("{short} (dynamic)"),
                            preview_bounds: None,
                            preview_point: None,
                            overlay_geometries: Vec::new(),
                            requires_policy_confirm: policy_confirm,
                        })
                    }
                }
            }
            ActionStep::SetText {
                ref_id,
                query,
                role,
                app,
                text,
                submit,
                ..
            } => {
                let char_count = text.chars().count();
                let text_preview = if policy.redact_passwords {
                    format!("({char_count} chars)")
                } else if char_count <= 24 {
                    format!("{:?}", sanitize_text(text, 24))
                } else {
                    format!("{:?} ({char_count} chars)", sanitize_text(text, 20))
                };
                let submit_suffix = if *submit { " + submit" } else { "" };
                if let Some(r) = ref_id {
                    let resolved = self.backend.resolve_ref(r)?;
                    let policy_confirm =
                        self.check_app_policy_read_only(&resolved.app, policy, false)?;
                    let bounds = resolved.bounds.filter(|b| !b.is_empty());
                    let short = format!("set_text {r} {text_preview}{submit_suffix}");
                    let target_label = format!("{short} in {}", resolved.app.name);
                    let overlay_geometries = bounds
                        .map(|b| vec![(ResolvedOverlayGeometry::Rect(b), OverlayStyle::Box, short)])
                        .unwrap_or_default();
                    Ok(StepPlan {
                        summary: format!("dry_run: {target_label}"),
                        target_label,
                        preview_bounds: bounds,
                        preview_point: bounds.map(|b| b.center()),
                        overlay_geometries,
                        requires_policy_confirm: policy_confirm,
                    })
                } else if let Some(q) = query {
                    let policy_confirm = match app.as_deref() {
                        Some(a) => self.check_app_policy_by_query_read_only(a, policy)?,
                        None => false,
                    };
                    let q_desc = match role.as_deref() {
                        Some(r) => format!("{r} {q:?}"),
                        None => format!("{q:?}"),
                    };
                    let target_label =
                        format!("set_text {q_desc} {text_preview}{submit_suffix} (dynamic)");
                    Ok(StepPlan {
                        summary: format!("dry_run: {target_label}"),
                        target_label,
                        preview_bounds: None,
                        preview_point: None,
                        overlay_geometries: Vec::new(),
                        requires_policy_confirm: policy_confirm,
                    })
                } else {
                    let (policy_confirm, app_suffix) = match self.backend.focused_app()? {
                        Some(app) => {
                            let c = self.check_app_policy_read_only(&app, policy, true)?;
                            (c, format!(" in {}", app.name))
                        }
                        None => (false, String::new()),
                    };
                    let target_label =
                        format!("set_text {text_preview}{submit_suffix}{app_suffix}");
                    Ok(StepPlan {
                        summary: format!("dry_run: {target_label}"),
                        target_label,
                        preview_bounds: None,
                        preview_point: None,
                        overlay_geometries: Vec::new(),
                        requires_policy_confirm: policy_confirm,
                    })
                }
            }
            ActionStep::Key { combo, repeat, .. } => {
                parse_key_combo(combo, is_macos)?;
                let (policy_confirm, app_suffix) = match self.backend.focused_app()? {
                    Some(app) => {
                        let c = self.check_app_policy_read_only(&app, policy, true)?;
                        (c, format!(" in {}", app.name))
                    }
                    None => (false, String::new()),
                };
                let rep = if *repeat > 1 {
                    format!(" x{repeat}")
                } else {
                    String::new()
                };
                let target_label = format!("key {combo}{rep}{app_suffix}");
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: None,
                    preview_point: None,
                    overlay_geometries: Vec::new(),
                    requires_policy_confirm: policy_confirm,
                })
            }
            ActionStep::OpenApp { app, .. } => {
                let policy_confirm = self.check_app_policy_by_query_read_only(app, policy)?;
                let bounds = self.backend.windows(Some(app)).ok().and_then(|wins| {
                    wins.into_iter()
                        .find(|w| w.on_screen && !w.minimized && !w.bounds.is_empty())
                        .map(|w| w.bounds)
                });
                let short = format!("open_app {app}");
                let overlay_geometries = bounds
                    .map(|b| {
                        vec![(
                            ResolvedOverlayGeometry::Rect(b),
                            OverlayStyle::Box,
                            short.clone(),
                        )]
                    })
                    .unwrap_or_default();
                Ok(StepPlan {
                    summary: format!("dry_run: {short}"),
                    target_label: short,
                    preview_bounds: bounds,
                    preview_point: bounds.map(|b| b.center()),
                    overlay_geometries,
                    requires_policy_confirm: policy_confirm,
                })
            }
            ActionStep::OpenUrl { url, .. } => {
                let trimmed = validate_open_url(url)?;
                let policy_confirm = self.check_open_url_policy_read_only(trimmed, policy)?;
                let safe_url = sanitize_text(trimmed, 120);
                let target_label = format!("open_url {safe_url}");
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: None,
                    preview_point: None,
                    overlay_geometries: Vec::new(),
                    requires_policy_confirm: policy_confirm,
                })
            }
            ActionStep::OpenFile {
                file_path,
                app,
                reveal,
                ..
            } => {
                let trimmed = validate_open_file_path(file_path)?;
                let policy_confirm = self.check_open_file_policy_read_only(
                    trimmed,
                    app.as_deref(),
                    *reveal,
                    policy,
                )?;
                let safe_path = sanitize_text(trimmed, 120);
                let target_label = if *reveal {
                    format!("open_file (reveal) {safe_path}")
                } else {
                    format!("open_file {safe_path}")
                };
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: None,
                    preview_point: None,
                    overlay_geometries: Vec::new(),
                    requires_policy_confirm: policy_confirm,
                })
            }
            ActionStep::FocusWindow { window_id, .. } => {
                let win = self
                    .backend
                    .windows(None)?
                    .into_iter()
                    .find(|w| w.id == *window_id)
                    .ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::NotFound,
                            format!("window w{window_id} not found"),
                            "Call list_windows to inspect currently open window IDs.",
                        )
                    })?;
                let policy_confirm = self.check_app_policy_read_only(&win.app, policy, false)?;
                let bounds = (!win.bounds.is_empty()).then_some(win.bounds);
                let target_label = format!("focus_window w{window_id} ({})", win.app.name);
                let overlay_geometries = bounds
                    .map(|b| {
                        vec![(
                            ResolvedOverlayGeometry::Rect(b),
                            OverlayStyle::Box,
                            target_label.clone(),
                        )]
                    })
                    .unwrap_or_default();
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: bounds,
                    preview_point: bounds.map(|b| b.center()),
                    overlay_geometries,
                    requires_policy_confirm: policy_confirm,
                })
            }
            ActionStep::MoveWindow {
                window_id,
                display,
                x,
                y,
                width,
                height,
                ..
            } => {
                let win = self
                    .backend
                    .windows(None)?
                    .into_iter()
                    .find(|w| w.id == *window_id)
                    .ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::NotFound,
                            format!("window w{window_id} not found"),
                            "Call list_windows to inspect currently open window IDs.",
                        )
                    })?;
                let policy_confirm = self.check_app_policy_read_only(&win.app, policy, false)?;
                let displays = self.backend.displays()?;
                let plan =
                    plan_move_window(win.bounds, &displays, *display, *x, *y, *width, *height)?;
                let dest_desc = match plan.target_display {
                    Some(d) => format!(
                        "display {d} [{:.0},{:.0} {:.0}x{:.0}]",
                        plan.target_bounds.x,
                        plan.target_bounds.y,
                        plan.target_bounds.width,
                        plan.target_bounds.height
                    ),
                    None => format!(
                        "[{:.0},{:.0} {:.0}x{:.0}]",
                        plan.target_bounds.x,
                        plan.target_bounds.y,
                        plan.target_bounds.width,
                        plan.target_bounds.height
                    ),
                };
                let target_label =
                    format!("move_window w{window_id} ({}) -> {dest_desc}", win.app.name);
                let bounds = (!plan.target_bounds.is_empty()).then_some(plan.target_bounds);
                let overlay_geometries = bounds
                    .map(|b| {
                        vec![(
                            ResolvedOverlayGeometry::Rect(b),
                            OverlayStyle::Box,
                            target_label.clone(),
                        )]
                    })
                    .unwrap_or_default();
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: bounds,
                    preview_point: bounds.map(|b| b.center()),
                    overlay_geometries,
                    requires_policy_confirm: policy_confirm,
                })
            }
            ActionStep::Menu { app, path, .. } => {
                let policy_confirm = self.check_app_policy_by_query_read_only(app, policy)?;
                let bounds = self.backend.windows(Some(app)).ok().and_then(|wins| {
                    wins.into_iter()
                        .find(|w| w.on_screen && !w.minimized && !w.bounds.is_empty())
                        .map(|w| w.bounds)
                });
                let target_label = format!("menu {app} > {}", path.join(" > "));
                let overlay_geometries = bounds
                    .map(|b| {
                        vec![(
                            ResolvedOverlayGeometry::Point(Point {
                                x: b.x + 16.0,
                                y: b.y + 16.0,
                            }),
                            OverlayStyle::Callout,
                            target_label.clone(),
                        )]
                    })
                    .unwrap_or_default();
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: bounds,
                    preview_point: bounds.map(|b| b.center()),
                    overlay_geometries,
                    requires_policy_confirm: policy_confirm,
                })
            }
            ActionStep::ReadText {
                mode,
                ref_id,
                window_id,
                ..
            } => {
                let mut policy_confirm = false;
                let mut bounds = None;
                if *mode != ReadTextMode::Clipboard {
                    if let Some(r) = ref_id {
                        let resolved = self.backend.resolve_ref(r)?;
                        policy_confirm =
                            self.check_app_policy_read_only(&resolved.app, policy, false)?;
                        bounds = resolved.bounds.filter(|b| !b.is_empty());
                    } else if let Some(wid) = window_id {
                        let win = self
                            .backend
                            .windows(None)?
                            .into_iter()
                            .find(|w| w.id == *wid)
                            .ok_or_else(|| {
                                RpcError::with_next(
                                    ErrorCode::NotFound,
                                    format!("window w{wid} not found"),
                                    "Call list_windows to inspect currently open window IDs.",
                                )
                            })?;
                        policy_confirm =
                            self.check_app_policy_read_only(&win.app, policy, false)?;
                        bounds = (!win.bounds.is_empty()).then_some(win.bounds);
                    } else if let Some(app) = self.backend.focused_app()? {
                        policy_confirm = self.check_app_policy_read_only(&app, policy, false)?;
                    }
                }
                let mode_str = match mode {
                    ReadTextMode::Value => "value",
                    ReadTextMode::Selection => "selection",
                    ReadTextMode::Clipboard => "clipboard",
                };
                let target_label = match ref_id {
                    Some(r) => format!("read_text {r} ({mode_str})"),
                    None => format!("read_text ({mode_str})"),
                };
                let overlay_geometries = bounds
                    .map(|b| {
                        vec![(
                            ResolvedOverlayGeometry::Rect(b),
                            OverlayStyle::Box,
                            target_label.clone(),
                        )]
                    })
                    .unwrap_or_default();
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: bounds,
                    preview_point: bounds.map(|b| b.center()),
                    overlay_geometries,
                    requires_policy_confirm: policy_confirm,
                })
            }
            ActionStep::SetClipboard { text, .. } => {
                let chars = text.chars().count();
                let target_label = format!("set_clipboard ({chars} chars)");
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: None,
                    preview_point: None,
                    overlay_geometries: Vec::new(),
                    requires_policy_confirm: false,
                })
            }
            ActionStep::Wait {
                until, timeout_ms, ..
            } => {
                let cond_desc = match until {
                    WaitCondition::Exists { query, .. } => format!("exists {query:?}"),
                    WaitCondition::Gone { ref_id, query, .. } => {
                        if let Some(r) = ref_id {
                            format!("gone {r}")
                        } else {
                            format!("gone {:?}", query.as_deref().unwrap_or(""))
                        }
                    }
                    WaitCondition::FocusedApp { app } => format!("focused_app {app:?}"),
                    WaitCondition::WindowTitleContains { text, .. } => {
                        format!("window_title {text:?}")
                    }
                    WaitCondition::TitleChanged { from, .. } => match from {
                        Some(t) => format!("title_changed from {t:?}"),
                        None => "title_changed".into(),
                    },
                    WaitCondition::Settled { quiet_ms, .. } => {
                        format!("settled ({quiet_ms}ms)")
                    }
                    WaitCondition::AnyOf { conditions } => {
                        format!("any_of ({} conditions)", conditions.len())
                    }
                    WaitCondition::VisualChange { .. } => "visual_change".into(),
                };
                let target_label = format!("wait {cond_desc} (timeout {timeout_ms}ms)");
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: None,
                    preview_point: None,
                    overlay_geometries: Vec::new(),
                    requires_policy_confirm: false,
                })
            }
            ActionStep::Sleep { ms, .. } => {
                let target_label = format!("sleep {ms}ms");
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds: None,
                    preview_point: None,
                    overlay_geometries: Vec::new(),
                    requires_policy_confirm: false,
                })
            }
            ActionStep::Overlay { items, clear, .. } => {
                let resolved = self.resolve_overlay_items(items)?;
                let preview_bounds = resolved.first().and_then(|s| match s.geometry {
                    ResolvedOverlayGeometry::Rect(r) => Some(r),
                    ResolvedOverlayGeometry::Point(_) => None,
                });
                let preview_point = resolved.first().map(|s| s.geometry.anchor_point());
                let overlay_geometries = resolved
                    .into_iter()
                    .map(|spec| {
                        let short = spec.label.unwrap_or_else(|| "overlay".into());
                        (spec.geometry, spec.style, short)
                    })
                    .collect();
                let target_label = if items.is_empty() && *clear {
                    "overlay clear".into()
                } else if *clear {
                    format!("overlay replace ({} item(s))", items.len())
                } else {
                    format!("overlay {} item(s)", items.len())
                };
                Ok(StepPlan {
                    summary: format!("dry_run: {target_label}"),
                    target_label,
                    preview_bounds,
                    preview_point,
                    overlay_geometries,
                    requires_policy_confirm: false,
                })
            }
            ActionStep::SessionEnd { .. } => Ok(StepPlan {
                summary: "dry_run: release session".into(),
                target_label: "release session".into(),
                preview_bounds: None,
                preview_point: None,
                overlay_geometries: Vec::new(),
                requires_policy_confirm: false,
            }),
        }
    }

    fn inspect_endpoint_target(
        &self,
        target: &Target,
        policy: &PolicyConfig,
    ) -> Result<(Option<Point>, Option<ResolvedOverlayGeometry>, String, bool), RpcError> {
        match target {
            Target::Ref { ref_id } => {
                let resolved = self.backend.resolve_ref(ref_id)?;
                let mut c = self.check_app_policy_read_only(&resolved.app, policy, false)?;
                let bounds = resolved.bounds.filter(|b| !b.is_empty()).ok_or_else(|| {
                    RpcError::with_next(
                        ErrorCode::StaleRef,
                        format!("{ref_id} has no visible bounding box"),
                        "Take a fresh snapshot or screenshot.",
                    )
                })?;
                let mut desc = ref_id.clone();
                if let Some(top) = self.backend.app_at_point(bounds.center())? {
                    c |= self.check_app_policy_read_only(&top, policy, false)?;
                    if top.name != resolved.app.name {
                        desc = format!("{ref_id} (under {})", top.name);
                    }
                }
                Ok((
                    Some(bounds.center()),
                    Some(ResolvedOverlayGeometry::Rect(bounds)),
                    desc,
                    c,
                ))
            }
            Target::Point { .. } => {
                let pt = self.resolve_target_point(target, policy)?.point;
                let c = match self.backend.app_at_point(pt)? {
                    Some(app) => self.check_app_policy_read_only(&app, policy, false)?,
                    None => false,
                };
                Ok((
                    Some(pt),
                    Some(ResolvedOverlayGeometry::Point(pt)),
                    format!("({:.0},{:.0})", pt.x, pt.y),
                    c,
                ))
            }
            Target::Query {
                query,
                role,
                app,
                window_id,
                ..
            } => {
                match self.find_matches_once(
                    query,
                    role.as_deref(),
                    app.as_deref(),
                    *window_id,
                    1,
                    policy,
                    FindPolicyCheck::ReadOnly,
                    true,
                ) {
                    Err(err) if err.code == ErrorCode::PolicyDenied => return Err(err),
                    Ok((matches, _, _)) => {
                        if let Some(hit) = matches.into_iter().next()
                            && let Ok(plan) = self.inspect_endpoint_target(
                                &Target::Ref { ref_id: hit.ref_id },
                                policy,
                            )
                        {
                            return Ok(plan);
                        }
                    }
                    Err(_) => {}
                }
                let policy_confirm = match app.as_deref() {
                    Some(a) => self.check_app_policy_by_query_read_only(a, policy)?,
                    None => false,
                };
                let desc = match role.as_deref() {
                    Some(r) => format!("{r} {query:?} (dynamic)"),
                    None => format!("{query:?} (dynamic)"),
                };
                Ok((None, None, desc, policy_confirm))
            }
        }
    }

    fn execute_step(
        &self,
        step: ActionStep,
        focus_mode: FocusMode,
        policy: &PolicyConfig,
        active_sid: &str,
        already_confirmed: bool,
        post_target_hint: Option<&ActPostTarget>,
    ) -> Result<StepRun, RpcError> {
        let is_macos = self.backend.is_macos();
        match step {
            ActionStep::Click {
                target,
                button,
                count,
                modifiers,
                mode,
                ..
            } => {
                let mods = parse_modifiers(&modifiers, is_macos)?;
                let target = match target {
                    Target::Query {
                        query,
                        role,
                        app,
                        window_id,
                        timeout_ms,
                    } => {
                        let (ref_id, _) = self.resolve_query_target(
                            &query,
                            role.as_deref(),
                            app.as_deref(),
                            window_id,
                            timeout_ms,
                            policy,
                            active_sid,
                            already_confirmed,
                            post_target_hint,
                        )?;
                        Target::Ref { ref_id }
                    }
                    other => other,
                };
                match target {
                    Target::Ref { ref_id } => {
                        let resolved = self.backend.resolve_ref(&ref_id)?;
                        self.ensure_app_allowed_with_options(
                            &resolved.app,
                            policy,
                            false,
                            already_confirmed,
                        )?;
                        let post_target = post_target_from_resolved(&resolved);
                        // Sample layer>0 overlays BEFORE dispatching the click so clicking a
                        // transient banner (which may dismiss it immediately) is still detected.
                        let pre_click_overlays = if focus_mode != FocusMode::Background
                            && let Some(bounds) = resolved.bounds.filter(|b| !b.is_empty())
                        {
                            let center = bounds.center();
                            Some((
                                center,
                                self.backend
                                    .occluding_overlays_at_point(center, resolved.app.pid),
                            ))
                        } else {
                            None
                        };
                        let info = self
                            .backend
                            .click_ref(&ref_id, button, count, mods, mode, focus_mode)?;
                        let warnings = if !info.used_background
                            && let Some((center, overlays)) = pre_click_overlays
                        {
                            format_click_overlay_warnings(center, &overlays, true)
                        } else {
                            Vec::new()
                        };
                        Ok(StepRun::mutating(info.detail, info.used_background)
                            .with_optional_target(post_target)
                            .with_warnings(warnings))
                    }
                    point_target @ Target::Point { display, .. } => {
                        let p = self.resolve_target_point(&point_target, policy)?.point;
                        if let Some(app) = self.backend.app_at_point(p)? {
                            self.ensure_app_allowed_with_options(
                                &app,
                                policy,
                                false,
                                already_confirmed,
                            )?;
                        }
                        let warnings = self.point_click_overlay_warnings(p, display);
                        let info = self
                            .backend
                            .click_point(p, button, count, mods, focus_mode)?;
                        let mut run = StepRun::mutating(info.detail, info.used_background)
                            .with_warnings(warnings);
                        if display.is_some() {
                            run.post_target = PostTargetUpdate::Clear;
                        }
                        Ok(run)
                    }
                    Target::Query { .. } => unreachable!("resolved above"),
                }
            }
            ActionStep::Hover { target, .. } => {
                let target = match target {
                    Target::Query {
                        query,
                        role,
                        app,
                        window_id,
                        timeout_ms,
                    } => {
                        let (ref_id, _) = self.resolve_query_target(
                            &query,
                            role.as_deref(),
                            app.as_deref(),
                            window_id,
                            timeout_ms,
                            policy,
                            active_sid,
                            already_confirmed,
                            post_target_hint,
                        )?;
                        Target::Ref { ref_id }
                    }
                    other => other,
                };
                let explicit_display = matches!(
                    target,
                    Target::Point {
                        display: Some(_),
                        ..
                    }
                );
                let resolved = self.resolve_target_point(&target, policy)?;
                self.ensure_target_point_allowed(&resolved, policy, already_confirmed)?;
                let info = self.backend.hover_point(resolved.point, focus_mode)?;
                let mut run = StepRun::mutating(info.detail, info.used_background)
                    .with_optional_target(resolved.post_target);
                if explicit_display {
                    run.post_target = PostTargetUpdate::Clear;
                }
                Ok(run)
            }
            ActionStep::Drag {
                from,
                to,
                modifiers,
                ..
            } => {
                let mods = parse_modifiers(&modifiers, is_macos)?;
                let from_explicit_display = matches!(
                    from,
                    Target::Point {
                        display: Some(_),
                        ..
                    }
                );
                let to_explicit_display = matches!(
                    to,
                    Target::Point {
                        display: Some(_),
                        ..
                    }
                );
                // Resolve `from` all the way to its screen Point BEFORE polling `to`, so
                // multi-poll `to` resolution can never evict `from`'s ref from `SnapshotRefLru`.
                let from = match from {
                    Target::Query {
                        query,
                        role,
                        app,
                        window_id,
                        timeout_ms,
                    } => {
                        let (ref_id, _) = self.resolve_query_target(
                            &query,
                            role.as_deref(),
                            app.as_deref(),
                            window_id,
                            timeout_ms,
                            policy,
                            active_sid,
                            already_confirmed,
                            post_target_hint,
                        )?;
                        Target::Ref { ref_id }
                    }
                    other => other,
                };
                let from_resolved = self.resolve_target_point(&from, policy)?;
                let to = match to {
                    Target::Query {
                        query,
                        role,
                        app,
                        window_id,
                        timeout_ms,
                    } => {
                        let (ref_id, _) = self.resolve_query_target(
                            &query,
                            role.as_deref(),
                            app.as_deref(),
                            window_id,
                            timeout_ms,
                            policy,
                            active_sid,
                            already_confirmed,
                            from_resolved.post_target.as_ref().or(post_target_hint),
                        )?;
                        Target::Ref { ref_id }
                    }
                    other => other,
                };
                let explicit_display = from_explicit_display || to_explicit_display;
                let to_resolved = self.resolve_target_point(&to, policy)?;
                self.ensure_target_point_allowed(&from_resolved, policy, already_confirmed)?;
                self.ensure_target_point_allowed(&to_resolved, policy, already_confirmed)?;
                let info =
                    self.backend
                        .drag(from_resolved.point, to_resolved.point, mods, focus_mode)?;
                let mut run = StepRun::mutating(info.detail, info.used_background)
                    .with_optional_target(to_resolved.post_target.or(from_resolved.post_target));
                if explicit_display && run.post_target == PostTargetUpdate::Keep {
                    run.post_target = PostTargetUpdate::Clear;
                }
                Ok(run)
            }
            ActionStep::Scroll {
                target,
                direction,
                amount,
                ..
            } => {
                let target = match target {
                    Target::Query {
                        query,
                        role,
                        app,
                        window_id,
                        timeout_ms,
                    } => {
                        let (ref_id, _) = self.resolve_query_target(
                            &query,
                            role.as_deref(),
                            app.as_deref(),
                            window_id,
                            timeout_ms,
                            policy,
                            active_sid,
                            already_confirmed,
                            post_target_hint,
                        )?;
                        Target::Ref { ref_id }
                    }
                    other => other,
                };
                match target {
                    Target::Ref { ref_id } => {
                        let resolved = self.backend.resolve_ref(&ref_id)?;
                        self.ensure_app_allowed_with_options(
                            &resolved.app,
                            policy,
                            false,
                            already_confirmed,
                        )?;
                        // When pointer-wheel fallback is permitted, also verify policy on whichever
                        // window currently sits at the target point (prevents scrolling an occluding
                        // denied app on backends without window activation or background AX scroll).
                        if focus_mode != FocusMode::Background
                            && let Some(bounds) = resolved.bounds.filter(|b| !b.is_empty())
                            && let Some(top) = self.backend.app_at_point(bounds.center())?
                        {
                            self.ensure_app_allowed_with_options(
                                &top,
                                policy,
                                false,
                                already_confirmed,
                            )?;
                        }
                        let post_target = post_target_from_resolved(&resolved);
                        let info = self
                            .backend
                            .scroll_ref(&ref_id, direction, amount, focus_mode)?;
                        Ok(StepRun::mutating(info.detail, info.used_background)
                            .with_optional_target(post_target))
                    }
                    point_target @ Target::Point { display, .. } => {
                        let resolved = self.resolve_target_point(&point_target, policy)?;
                        if let Some(app) = self.backend.app_at_point(resolved.point)? {
                            self.ensure_app_allowed_with_options(
                                &app,
                                policy,
                                false,
                                already_confirmed,
                            )?;
                        }
                        let info =
                            self.backend
                                .scroll(resolved.point, direction, amount, focus_mode)?;
                        let mut run = StepRun::mutating(info.detail, info.used_background)
                            .with_optional_target(resolved.post_target);
                        if display.is_some() {
                            run.post_target = PostTargetUpdate::Clear;
                        }
                        Ok(run)
                    }
                    Target::Query { .. } => unreachable!("resolved above"),
                }
            }
            ActionStep::SetText {
                ref_id,
                query,
                role,
                app,
                window_id,
                timeout_ms,
                text,
                replace,
                submit,
                method,
                ..
            } => {
                let effective_ref_id = if let Some(q) = query {
                    let (resolved_ref, _) = self.resolve_query_target(
                        &q,
                        role.as_deref(),
                        app.as_deref(),
                        window_id,
                        timeout_ms,
                        policy,
                        active_sid,
                        already_confirmed,
                        post_target_hint,
                    )?;
                    Some(resolved_ref)
                } else {
                    ref_id
                };
                let mut post_target = None;
                if let Some(r) = &effective_ref_id {
                    let resolved = self.backend.resolve_ref(r)?;
                    self.ensure_app_allowed_with_options(
                        &resolved.app,
                        policy,
                        false,
                        already_confirmed,
                    )?;
                    post_target = post_target_from_resolved(&resolved);
                } else if let Some(app) = self.backend.focused_app()? {
                    self.ensure_app_allowed_with_options(&app, policy, true, already_confirmed)?;
                }
                let info = self.backend.set_text(
                    effective_ref_id.as_deref(),
                    &text,
                    replace,
                    submit,
                    method,
                    focus_mode,
                )?;
                Ok(StepRun::mutating(info.detail, info.used_background)
                    .with_optional_target(post_target))
            }
            ActionStep::Key { combo, repeat, .. } => {
                let parsed = parse_key_combo(&combo, is_macos)?;
                if let Some(app) = self.backend.focused_app()? {
                    self.ensure_app_allowed_with_options(&app, policy, true, already_confirmed)?;
                }
                let info = self.backend.key(parsed, repeat, focus_mode)?;
                Ok(StepRun::mutating(info.detail, info.used_background))
            }
            ActionStep::OpenApp { app, .. } => {
                self.ensure_app_allowed_by_query_with_options(&app, policy, already_confirmed)?;
                let opened = self.backend.open_app(&app, focus_mode)?;
                let target_app = app_target_key(&opened, &app);
                let used_background = if is_macos {
                    focus_mode != FocusMode::Foreground
                } else {
                    focus_mode == FocusMode::Background
                };
                let detail = if used_background {
                    format!("opened {} (background)", opened.name)
                } else {
                    format!("opened {}", opened.name)
                };
                Ok(StepRun::mutating(detail, used_background)
                    .with_target(ActPostTarget::App(target_app)))
            }
            ActionStep::OpenUrl { url, .. } => {
                let trimmed = validate_open_url(&url)?;
                self.ensure_open_url_allowed(trimmed, policy, already_confirmed)?;
                let background = focus_mode == FocusMode::Background;
                self.backend.open_url(trimmed, background)?;
                let safe_url = sanitize_text(trimmed, 160);
                let detail = if background {
                    format!("opened url {safe_url} (background)")
                } else {
                    format!("opened url {safe_url}")
                };
                let mut run = StepRun::mutating(detail, background);
                if !background {
                    run.post_target = PostTargetUpdate::Clear;
                }
                Ok(run)
            }
            ActionStep::OpenFile {
                file_path,
                app,
                reveal,
                ..
            } => {
                let trimmed = validate_open_file_path(&file_path)?;
                self.ensure_open_file_allowed(
                    trimmed,
                    app.as_deref(),
                    reveal,
                    policy,
                    already_confirmed,
                )?;
                let background = focus_mode == FocusMode::Background;
                self.backend
                    .open_file(trimmed, app.as_deref(), reveal, background)?;
                let safe_path = sanitize_text(trimmed, 160);
                let verb = if reveal { "revealed" } else { "opened" };
                let detail = if background {
                    format!("{verb} file {safe_path} (background)")
                } else {
                    format!("{verb} file {safe_path}")
                };
                let mut run = StepRun::mutating(detail, background);
                if !background {
                    run.post_target = PostTargetUpdate::Clear;
                }
                Ok(run)
            }
            ActionStep::FocusWindow { window_id, .. } => {
                let target = self
                    .backend
                    .windows(None)?
                    .into_iter()
                    .find(|w| w.id == window_id)
                    .ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::NotFound,
                            format!("window w{window_id} not found"),
                            "Call list_windows to inspect currently open window IDs.",
                        )
                    })?;
                self.ensure_app_allowed_with_options(
                    &target.app,
                    policy,
                    false,
                    already_confirmed,
                )?;
                let win = self.backend.focus_window(window_id)?;
                Ok(StepRun::mutating(
                    format!("focused window w{} ({})", win.id, win.app.name),
                    false,
                )
                .with_target(ActPostTarget::Window(win.id)))
            }
            ActionStep::MoveWindow {
                window_id,
                display,
                x,
                y,
                width,
                height,
                ..
            } => {
                let win = self
                    .backend
                    .windows(None)?
                    .into_iter()
                    .find(|w| w.id == window_id)
                    .ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::NotFound,
                            format!("window w{window_id} not found"),
                            "Call list_windows to inspect currently open window IDs.",
                        )
                    })?;
                self.ensure_app_allowed_with_options(&win.app, policy, false, already_confirmed)?;
                let displays = self.backend.displays()?;
                let plan = plan_move_window(win.bounds, &displays, display, x, y, width, height)?;
                let (moved, used_background) =
                    self.backend
                        .move_window(window_id, plan.position, plan.size, focus_mode)?;
                let disp_suffix = moved
                    .display_index
                    .or(plan.target_display)
                    .map(|d| format!(" (display {d})"))
                    .unwrap_or_default();
                let detail = format!(
                    "moved window w{} ({}) to [{:.0},{:.0} {:.0}x{:.0}]{disp_suffix}",
                    moved.id,
                    moved.app.name,
                    moved.bounds.x,
                    moved.bounds.y,
                    moved.bounds.width,
                    moved.bounds.height,
                );
                Ok(StepRun::mutating(detail, used_background)
                    .with_target(ActPostTarget::Window(moved.id)))
            }
            ActionStep::Menu { app, path, .. } => {
                let resolved_app =
                    self.ensure_app_allowed_by_query_with_options(&app, policy, already_confirmed)?;
                let detail = self.backend.menu(&app, &path)?;
                let mut run = StepRun::mutating(detail, true);
                run.post_target = menu_post_target_update(resolved_app.as_ref(), &app, &path);
                Ok(run)
            }
            ActionStep::ReadText {
                mode,
                ref_id,
                window_id,
                ..
            } => {
                self.ensure_read_text_allowed_with_options(
                    ref_id.as_deref(),
                    window_id,
                    mode,
                    policy,
                    already_confirmed,
                )?;
                let mut res = self.backend.read_text(
                    ref_id.as_deref(),
                    window_id,
                    mode,
                    policy.redact_passwords,
                )?;
                res.text = truncate_read_text(res.text, MAX_READ_TEXT_CHARS);
                let mode_label = match mode {
                    ReadTextMode::Value => "value",
                    ReadTextMode::Selection => "selection",
                    ReadTextMode::Clipboard => "clipboard",
                };
                let detail = if res.text.is_empty() {
                    format!("read {} ({mode_label}): (empty)", res.source)
                } else {
                    format!("read {} ({mode_label}): {}", res.source, res.text)
                };
                Ok(StepRun {
                    detail,
                    used_background: true,
                    text: Some(res.text),
                    released_session: false,
                    mutated_screen: false,
                    post_target: PostTargetUpdate::Keep,
                    warnings: Vec::new(),
                })
            }
            ActionStep::SetClipboard { text, .. } => {
                let chars = text.chars().count();
                self.backend.set_clipboard(&text)?;
                Ok(StepRun {
                    detail: format!("wrote {chars} char(s) to clipboard"),
                    used_background: true,
                    text: None,
                    released_session: false,
                    mutated_screen: false,
                    post_target: PostTargetUpdate::Keep,
                    warnings: Vec::new(),
                })
            }
            ActionStep::Wait {
                until, timeout_ms, ..
            } => {
                let (matched, elapsed, detail, matched_post_target) =
                    self.run_wait(&until, timeout_ms, policy, active_sid)?;
                if !matched {
                    return Err(RpcError::with_next(
                        ErrorCode::Timeout,
                        format!("wait timed out after {elapsed} ms: {detail}"),
                        "Take a snapshot or screenshot to inspect current UI state.",
                    ));
                }
                let post_target =
                    matched_post_target.or_else(|| self.post_target_for_wait_condition(&until));
                Ok(StepRun::mutating(detail, true).with_optional_target(post_target))
            }
            ActionStep::Sleep { ms, .. } => {
                let deadline = Instant::now() + StdDuration::from_millis(ms);
                while Instant::now() < deadline {
                    self.check_session_not_paused(active_sid)?;
                    let rem = deadline.saturating_duration_since(Instant::now());
                    std::thread::sleep(rem.min(StdDuration::from_millis(25)));
                }
                Ok(StepRun::mutating(format!("slept {ms} ms"), true))
            }
            ActionStep::Overlay { items, clear, .. } => {
                let (active, ids) = self.apply_overlay(&items, clear)?;
                let detail = if active == 0 {
                    "overlay: cleared".into()
                } else if clear {
                    format!("overlay: replaced ({active} active: {})", ids.join(", "))
                } else {
                    format!("overlay: {active} active ({})", ids.join(", "))
                };
                Ok(StepRun {
                    detail,
                    used_background: true,
                    text: None,
                    released_session: false,
                    mutated_screen: false,
                    post_target: PostTargetUpdate::Keep,
                    warnings: Vec::new(),
                })
            }
            ActionStep::SessionEnd { .. } => Ok(StepRun {
                detail: "Session released; lease is free.".into(),
                used_background: true,
                text: None,
                released_session: true,
                mutated_screen: false,
                post_target: PostTargetUpdate::Keep,
                warnings: Vec::new(),
            }),
        }
    }

    fn filter_overlays_for_target(
        &self,
        mut overlays: Vec<OccludingOverlay>,
        target_app_query: Option<&str>,
        target_window_id: Option<u32>,
    ) -> Vec<OccludingOverlay> {
        if overlays.is_empty() {
            return overlays;
        }
        if let Some(wid) = target_window_id
            && let Ok(wins) = self.backend.windows(None)
            && let Some(win) = wins.into_iter().find(|w| w.id == wid)
        {
            overlays.retain(|o| {
                if let (Some(opid), Some(wpid)) = (o.app.pid, win.app.pid) {
                    opid != wpid
                } else {
                    !same_policy_app(&o.app, &win.app)
                }
            });
        }
        if let Some(query) = target_app_query {
            overlays.retain(|o| !o.app.matches_query(query));
        }
        overlays
    }

    fn point_click_overlay_warnings(&self, point: Point, display: Option<u32>) -> Vec<String> {
        let overlays = self.backend.occluding_overlays_at_point(point, None);
        if overlays.is_empty() {
            return Vec::new();
        }
        let (window_scoped, target_app_query, target_window_id) = if display.is_none() {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.last_shot_for_scope().map_or((false, None, None), |s| {
                (
                    s.window_scoped,
                    s.target_app_query.clone(),
                    s.target_window_id,
                )
            })
        } else {
            (false, None, None)
        };
        let filtered = if window_scoped {
            self.filter_overlays_for_target(overlays, target_app_query.as_deref(), target_window_id)
        } else {
            overlays
        };
        format_click_overlay_warnings(point, &filtered, window_scoped)
    }

    fn dry_run_click_overlay_warnings(
        &self,
        step: &ActionStep,
        preview_point: Option<Point>,
        focus_mode: FocusMode,
    ) -> Vec<String> {
        let ActionStep::Click {
            target,
            button,
            count,
            modifiers,
            mode,
            ..
        } = step
        else {
            return Vec::new();
        };
        let Some(pt) = preview_point else {
            return Vec::new();
        };
        match target {
            Target::Point { display, .. } => self.point_click_overlay_warnings(pt, *display),
            Target::Ref { ref_id } => {
                if focus_mode == FocusMode::Background {
                    return Vec::new();
                }
                let overlays = self.backend.occluding_overlays_at_point(pt, None);
                if overlays.is_empty() {
                    return Vec::new();
                }
                let Ok(resolved) = self.backend.resolve_ref(ref_id) else {
                    return Vec::new();
                };
                let expects_pointer = *mode == ClickMode::Pointer
                    || *button != MouseButton::Left
                    || *count > 1
                    || !modifiers.is_empty()
                    || !resolved.actions.contains(&ElementAction::Press);
                if !expects_pointer {
                    return Vec::new();
                }
                let filtered: Vec<OccludingOverlay> = overlays
                    .into_iter()
                    .filter(|o| resolved.app.pid.is_none_or(|pid| o.app.pid != Some(pid)))
                    .collect();
                format_click_overlay_warnings(pt, &filtered, true)
            }
            Target::Query { app, window_id, .. } => {
                if focus_mode == FocusMode::Background {
                    return Vec::new();
                }
                let overlays = self.backend.occluding_overlays_at_point(pt, None);
                if overlays.is_empty() {
                    return Vec::new();
                }
                let filtered =
                    self.filter_overlays_for_target(overlays, app.as_deref(), *window_id);
                format_click_overlay_warnings(pt, &filtered, true)
            }
        }
    }

    fn current_window_title(
        &self,
        app: Option<&str>,
        window_id: Option<u32>,
    ) -> Result<(Option<String>, Option<u32>), RpcError> {
        let wins = self.backend.windows(app)?;
        let win = if let Some(wid) = window_id {
            wins.into_iter().find(|w| w.id == wid)
        } else {
            wins.iter()
                .find(|w| w.focused)
                .cloned()
                .or_else(|| wins.into_iter().next())
        };
        Ok((
            win.as_ref().map(|w| w.title.clone()),
            win.and_then(|w| w.app.pid),
        ))
    }

    fn init_wait_tracker(
        &self,
        condition: &WaitCondition,
        policy: &PolicyConfig,
        tolerate_not_found: bool,
    ) -> Result<WaitTracker, RpcError> {
        match condition {
            WaitCondition::VisualChange { target } => {
                match self
                    .backend
                    .capture_visual_signature_for_source(target, None)
                {
                    Ok(sig) => Ok(WaitTracker::Visual(Some(sig))),
                    Err(err) if tolerate_not_found && err.code == ErrorCode::NotFound => {
                        Ok(WaitTracker::Visual(None))
                    }
                    Err(err) => Err(err),
                }
            }
            WaitCondition::TitleChanged {
                from,
                app,
                window_id,
            } => {
                let baseline = match from {
                    Some(t) => Some(t.clone()),
                    None => match self.current_window_title(app.as_deref(), *window_id) {
                        Ok((t, _)) => t,
                        Err(err) if err.code == ErrorCode::NotFound => None,
                        Err(err) => return Err(err),
                    },
                };
                Ok(WaitTracker::Title { baseline })
            }
            WaitCondition::Settled { app, window_id, .. } => {
                match self.capture_snapshot_ephemeral(
                    &SnapshotParams {
                        app: app.clone(),
                        window_id: *window_id,
                        focus_mode: FocusMode::Background,
                        ..SnapshotParams::default()
                    },
                    policy,
                ) {
                    Ok(snap) => Ok(WaitTracker::Settled {
                        last_fp: Some(snapshot_structural_fingerprint(&snap)),
                        last_change: Some(Instant::now()),
                        initial_skipped: false,
                    }),
                    Err(err) if err.code == ErrorCode::NotFound => Ok(WaitTracker::Settled {
                        last_fp: None,
                        last_change: None,
                        initial_skipped: false,
                    }),
                    Err(err) => Err(err),
                }
            }
            WaitCondition::AnyOf { conditions } => {
                let mut children = Vec::with_capacity(conditions.len());
                for c in conditions {
                    children.push(self.init_wait_tracker(c, policy, true)?);
                }
                Ok(WaitTracker::AnyOf(children))
            }
            _ => Ok(WaitTracker::Stateless),
        }
    }

    #[allow(clippy::type_complexity)]
    fn check_wait_condition(
        &self,
        condition: &WaitCondition,
        tracker: &mut WaitTracker,
        policy: &PolicyConfig,
    ) -> Result<(Option<(String, Option<ActPostTarget>)>, Option<u32>), RpcError> {
        match condition {
            WaitCondition::Exists { query, role, app } => {
                let (hits, matched_app, wid) = match self.find_matches_once(
                    query,
                    role.as_deref(),
                    app.as_deref(),
                    None,
                    1,
                    policy,
                    FindPolicyCheck::Enforce {
                        already_confirmed: false,
                    },
                    false,
                ) {
                    Ok(res) => res,
                    Err(err) if err.code == ErrorCode::NotFound => return Ok((None, None)),
                    Err(err) => return Err(err),
                };
                if let Some(hit) = hits.first() {
                    let target = wid.map(ActPostTarget::Window).or_else(|| {
                        let key = app_target_key(&matched_app, app.as_deref().unwrap_or(""));
                        (!key.trim().is_empty()).then_some(ActPostTarget::App(key))
                    });
                    return Ok((
                        Some((format!("found {} ({})", hit.ref_id, hit.role), target)),
                        matched_app.pid,
                    ));
                }
                Ok((None, matched_app.pid))
            }
            WaitCondition::Gone { ref_id, query, app } => {
                if let Some(r) = ref_id {
                    match self.backend.resolve_ref(r) {
                        Err(err)
                            if matches!(err.code, ErrorCode::StaleRef | ErrorCode::NotFound) =>
                        {
                            Ok((Some((format!("{r} is gone"), None)), None))
                        }
                        Err(err) => Err(err),
                        Ok(resolved) => Ok((None, resolved.app.pid)),
                    }
                } else if let Some(q) = query {
                    let (hits, matched_app, _) = match self.find_matches_once(
                        q,
                        None,
                        app.as_deref(),
                        None,
                        1,
                        policy,
                        FindPolicyCheck::Enforce {
                            already_confirmed: false,
                        },
                        false,
                    ) {
                        Ok(res) => res,
                        Err(err) if err.code == ErrorCode::NotFound => {
                            return Ok((
                                Some((
                                    format!("no element matching {q:?}"),
                                    self.post_target_for_wait_condition(condition),
                                )),
                                None,
                            ));
                        }
                        Err(err) => return Err(err),
                    };
                    if hits.is_empty() {
                        return Ok((
                            Some((
                                format!("no element matching {q:?}"),
                                self.post_target_for_wait_condition(condition),
                            )),
                            matched_app.pid,
                        ));
                    }
                    Ok((None, matched_app.pid))
                } else {
                    Ok((None, None))
                }
            }
            WaitCondition::FocusedApp { app } => {
                if let Some(focused) = self.backend.focused_app()? {
                    if focused.matches_query(app) {
                        let key = app_target_key(&focused, app);
                        return Ok((
                            Some((
                                format!("{} is focused", focused.name),
                                Some(ActPostTarget::App(key)),
                            )),
                            focused.pid,
                        ));
                    }
                    return Ok((None, focused.pid));
                }
                Ok((None, None))
            }
            WaitCondition::WindowTitleContains { text, app } => {
                let needle = text.to_ascii_lowercase();
                let wins = self.backend.windows(app.as_deref())?;
                let pid = wins.first().and_then(|w| w.app.pid);
                if let Some(w) = wins
                    .iter()
                    .find(|w| w.title.to_ascii_lowercase().contains(&needle))
                {
                    return Ok((
                        Some((
                            format!("window w{} matched {:?}", w.id, w.title),
                            Some(ActPostTarget::Window(w.id)),
                        )),
                        w.app.pid.or(pid),
                    ));
                }
                Ok((None, pid))
            }
            WaitCondition::TitleChanged { app, window_id, .. } => {
                let (cur_title, pid) = match self.current_window_title(app.as_deref(), *window_id) {
                    Ok(res) => res,
                    Err(err) if err.code == ErrorCode::NotFound => return Ok((None, None)),
                    Err(err) => return Err(err),
                };
                if let WaitTracker::Title { baseline } = tracker
                    && cur_title != *baseline
                    && let Some(new_title) = cur_title
                {
                    return Ok((
                        Some((
                            format!("window title changed to {new_title:?}"),
                            self.post_target_for_wait_condition(condition),
                        )),
                        pid,
                    ));
                }
                Ok((None, pid))
            }
            WaitCondition::Settled {
                quiet_ms,
                app,
                window_id,
            } => {
                if let WaitTracker::Settled {
                    last_fp,
                    last_change,
                    initial_skipped,
                } = tracker
                {
                    let now = Instant::now();
                    if !*initial_skipped
                        && let Some(since) = *last_change
                        && now.duration_since(since) < StdDuration::from_millis(*quiet_ms)
                    {
                        *initial_skipped = true;
                        return Ok((None, None));
                    }
                    let snap = match self.capture_snapshot_ephemeral(
                        &SnapshotParams {
                            app: app.clone(),
                            window_id: *window_id,
                            focus_mode: FocusMode::Background,
                            ..SnapshotParams::default()
                        },
                        policy,
                    ) {
                        Ok(s) => s,
                        Err(err) if err.code == ErrorCode::NotFound => {
                            *last_fp = None;
                            *last_change = None;
                            *initial_skipped = false;
                            return Ok((None, None));
                        }
                        Err(err) => return Err(err),
                    };
                    let fp = snapshot_structural_fingerprint(&snap);
                    let pid = snap.app.pid;
                    let after = Instant::now();
                    if *last_fp != Some(fp) {
                        *last_fp = Some(fp);
                        *last_change = Some(after);
                    } else if let Some(since) = *last_change
                        && after.duration_since(since) >= StdDuration::from_millis(*quiet_ms)
                    {
                        let target = snap
                            .window_id
                            .map(ActPostTarget::Window)
                            .or_else(|| self.post_target_for_wait_condition(condition));
                        return Ok((
                            Some((format!("UI settled (quiet for {quiet_ms} ms)"), target)),
                            pid,
                        ));
                    }
                    return Ok((None, pid));
                }
                Ok((None, None))
            }
            WaitCondition::AnyOf { conditions } => {
                let mut observe_pid = None;
                if let WaitTracker::AnyOf(trackers) = tracker {
                    for (idx, (cond, sub_tracker)) in
                        conditions.iter().zip(trackers.iter_mut()).enumerate()
                    {
                        let (hit, pid) = self.check_wait_condition(cond, sub_tracker, policy)?;
                        if observe_pid.is_none() {
                            observe_pid = pid;
                        }
                        if let Some((detail, branch_target)) = hit {
                            let target =
                                branch_target.or_else(|| self.post_target_for_wait_condition(cond));
                            return Ok((Some((format!("any_of[{idx}]: {detail}"), target)), pid));
                        }
                    }
                }
                Ok((None, observe_pid))
            }
            WaitCondition::VisualChange { target } => {
                let WaitTracker::Visual(base_slot) = tracker else {
                    return Ok((None, None));
                };
                let Some(base) = base_slot.as_mut() else {
                    match self
                        .backend
                        .capture_visual_signature_for_source(target, None)
                    {
                        Ok(sig) => *base_slot = Some(sig),
                        Err(err) if err.code == ErrorCode::NotFound => {}
                        Err(err) => return Err(err),
                    }
                    return Ok((None, None));
                };
                let sample = match self
                    .backend
                    .capture_visual_signature_for_source(target, Some(base.source))
                {
                    Ok(s) => s,
                    Err(err) if err.code == ErrorCode::NotFound => return Ok((None, None)),
                    Err(err) => return Err(err),
                };
                let bounds_changed = matches!(
                    (base.bounds, sample.bounds),
                    (Some(a), Some(b)) if !rects_approx_eq(a, b)
                );
                if bounds_changed {
                    return Ok((
                        Some((
                            "visual change detected (bounds)".into(),
                            self.post_target_for_wait_condition(condition),
                        )),
                        None,
                    ));
                }
                if base.source != sample.source {
                    // Never compare signatures across distinct capture engines; re-seed baseline.
                    *base = sample;
                    return Ok((None, None));
                }
                let changed = match (&base.visual_sig, &sample.visual_sig) {
                    (Some(a), Some(b)) => {
                        if base.sha.is_some() && base.sha == sample.sha {
                            false
                        } else {
                            crate::frame_ring::max_visual_delta(a, b)
                                >= crate::frame_ring::DEFAULT_VISUAL_DIFF_THRESHOLD
                        }
                    }
                    _ => match (base.sha.as_deref(), sample.sha.as_deref()) {
                        (Some(a), Some(b)) => a != b,
                        _ => false,
                    },
                };
                if changed {
                    let tag = sample.sha.as_deref().unwrap_or("sig");
                    return Ok((
                        Some((
                            format!("visual change detected ({tag})"),
                            self.post_target_for_wait_condition(condition),
                        )),
                        None,
                    ));
                }
                Ok((None, None))
            }
        }
    }

    fn run_wait(
        &self,
        condition: &WaitCondition,
        timeout_ms: u64,
        policy: &PolicyConfig,
        active_sid: &str,
    ) -> Result<(bool, u64, String, Option<ActPostTarget>), RpcError> {
        let start = Instant::now();
        let deadline = start + StdDuration::from_millis(timeout_ms);
        let mut tracker = self.init_wait_tracker(condition, policy, false)?;

        loop {
            self.check_session_not_paused(active_sid)?;
            let (matched_hit, observe_pid) =
                self.check_wait_condition(condition, &mut tracker, policy)?;
            if let Some((detail, post_target)) = matched_hit {
                return Ok((
                    true,
                    start.elapsed().as_millis() as u64,
                    detail,
                    post_target,
                ));
            }

            let now = Instant::now();
            if now >= deadline {
                return Ok((
                    false,
                    start.elapsed().as_millis() as u64,
                    "condition not met before timeout".into(),
                    None,
                ));
            }
            let rem = deadline.saturating_duration_since(now);
            match condition {
                WaitCondition::VisualChange { target } => {
                    self.backend
                        .wait_for_visual_frame(target, rem.min(StdDuration::from_millis(120)));
                }
                WaitCondition::Settled { quiet_ms, .. } => {
                    let slice = rem.min(StdDuration::from_millis((*quiet_ms / 2).clamp(25, 100)));
                    self.backend.wait_for_ui_event(observe_pid, slice);
                }
                WaitCondition::AnyOf { conditions } => {
                    let min_ms = conditions
                        .iter()
                        .map(|c| match c {
                            WaitCondition::Settled { quiet_ms, .. } => {
                                (*quiet_ms / 2).clamp(25, 100)
                            }
                            WaitCondition::VisualChange { .. } => 80,
                            _ => 150,
                        })
                        .min()
                        .unwrap_or(150);
                    self.backend
                        .wait_for_ui_event(observe_pid, rem.min(StdDuration::from_millis(min_ms)));
                }
                _ => {
                    self.backend
                        .wait_for_ui_event(observe_pid, rem.min(StdDuration::from_millis(150)));
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FindPolicyCheck {
    ReadOnly,
    Enforce { already_confirmed: bool },
}

enum WaitTracker {
    Stateless,
    Visual(Option<crate::backend::VisualSample>),
    Title {
        baseline: Option<String>,
    },
    Settled {
        last_fp: Option<u64>,
        last_change: Option<Instant>,
        initial_skipped: bool,
    },
    AnyOf(Vec<WaitTracker>),
}

fn condition_requires_screen_recording(condition: &WaitCondition) -> bool {
    match condition {
        WaitCondition::VisualChange { .. } => true,
        WaitCondition::AnyOf { conditions } => {
            conditions.iter().any(condition_requires_screen_recording)
        }
        _ => false,
    }
}

fn act_requires_screen_recording(params: &ActParams) -> bool {
    matches!(params.after, PostAction::Screenshot | PostAction::Annotated)
        || params.steps.iter().any(|step| {
            matches!(
                step,
                ActionStep::Wait { until, .. } if condition_requires_screen_recording(until)
            )
        })
}

fn rects_approx_eq(a: Rect, b: Rect) -> bool {
    (a.x - b.x).abs() <= 0.5
        && (a.y - b.y).abs() <= 0.5
        && (a.width - b.width).abs() <= 0.5
        && (a.height - b.height).abs() <= 0.5
}

fn snapshot_params_for_target(target: &ScreenshotTarget, focus_mode: FocusMode) -> SnapshotParams {
    match target {
        ScreenshotTarget::Window { window_id } => SnapshotParams {
            window_id: Some(*window_id),
            focus_mode,
            include_bounds: true,
            ..SnapshotParams::default()
        },
        ScreenshotTarget::App { app } => SnapshotParams {
            app: Some(app.clone()),
            focus_mode,
            include_bounds: true,
            ..SnapshotParams::default()
        },
        _ => SnapshotParams {
            focus_mode,
            include_bounds: true,
            ..SnapshotParams::default()
        },
    }
}

fn stopped_by_user_error() -> RpcError {
    RpcError::with_next(
        ErrorCode::StoppedByUser,
        "stopped by the user (double-Esc, Stop button, or desktop stop)",
        "Pause and check with the user before calling session_start to resume.",
    )
}

fn paused_by_user_error(reason: Option<PauseReason>) -> RpcError {
    let trigger = reason.map_or("physical mouse or keyboard input", PauseReason::as_str);
    RpcError::with_next(
        ErrorCode::PausedByUser,
        format!("paused by the user ({trigger}); session lease is preserved"),
        "Wait for the user to finish or click Resume on the pill, then call resume (or retry act after Resume).",
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ActPostTarget {
    Window(u32),
    App(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PostTargetUpdate {
    Keep,
    Set(ActPostTarget),
    Clear,
}

fn app_target_key(app: &AppInfo, fallback: &str) -> String {
    if let Some(bid) = app.bundle_id.as_deref().filter(|s| !s.trim().is_empty()) {
        return bid.to_string();
    }
    if !app.name.trim().is_empty() {
        return app.name.clone();
    }
    fallback.to_string()
}

fn post_target_from_resolved(resolved: &crate::backend::ResolvedRef) -> Option<ActPostTarget> {
    if let Some(wid) = resolved.window_id {
        return Some(ActPostTarget::Window(wid));
    }
    let key = app_target_key(&resolved.app, "");
    (!key.trim().is_empty()).then_some(ActPostTarget::App(key))
}

fn menu_post_target_update(
    resolved_app: Option<&AppInfo>,
    app_query: &str,
    path: &[String],
) -> PostTargetUpdate {
    if is_quit_or_close_menu(path) {
        PostTargetUpdate::Clear
    } else {
        let target_app = resolved_app
            .map(|info| app_target_key(info, app_query))
            .unwrap_or_else(|| app_query.to_string());
        PostTargetUpdate::Set(ActPostTarget::App(target_app))
    }
}

fn is_quit_or_close_menu(path: &[String]) -> bool {
    let Some(last) = path.last() else {
        return false;
    };
    let label = last.trim().to_lowercase();
    label == "quit"
        || label.starts_with("quit ")
        || label == "exit"
        || label == "close"
        || label == "close window"
        || label == "close all"
        || label == "close all windows"
        || label.starts_with("退出")
        || label == "关闭"
        || label == "关闭窗口"
}

struct StepRun {
    detail: String,
    used_background: bool,
    text: Option<String>,
    released_session: bool,
    mutated_screen: bool,
    post_target: PostTargetUpdate,
    warnings: Vec<String>,
}

impl StepRun {
    fn mutating(detail: String, used_background: bool) -> Self {
        Self {
            detail,
            used_background,
            text: None,
            released_session: false,
            mutated_screen: true,
            post_target: PostTargetUpdate::Keep,
            warnings: Vec::new(),
        }
    }

    fn with_warnings(mut self, warnings: Vec<String>) -> Self {
        self.warnings = warnings;
        self
    }

    fn with_target(mut self, target: ActPostTarget) -> Self {
        self.post_target = PostTargetUpdate::Set(target);
        self
    }

    fn with_optional_target(mut self, target: Option<ActPostTarget>) -> Self {
        if let Some(target) = target {
            self.post_target = PostTargetUpdate::Set(target);
        }
        self
    }
}

const DRY_RUN_ACCENT_COLOR: OverlayColor = OverlayColor {
    r: 0.231,
    g: 0.510,
    b: 0.965,
    a: 1.0,
};

const CONFIRM_ACCENT_COLOR: OverlayColor = OverlayColor {
    r: 0.961,
    g: 0.620,
    b: 0.043,
    a: 1.0,
};

struct ResolvedTargetPoint {
    point: Point,
    post_target: Option<ActPostTarget>,
    ref_app: Option<AppInfo>,
}

fn same_policy_app(a: &AppInfo, b: &AppInfo) -> bool {
    a.name == b.name && a.bundle_id == b.bundle_id && a.path == b.path
}

fn format_overlay_identity(overlay: &OccludingOverlay) -> String {
    let name = sanitize_text(&overlay.app.name, 64);
    let label = if name.is_empty() {
        "system overlay".to_string()
    } else {
        format!("{name:?}")
    };
    let bid_part = overlay
        .app
        .bundle_id
        .as_deref()
        .map(|b| sanitize_text(b, 80))
        .filter(|b| !b.is_empty())
        .map(|b| format!(" ({b})"))
        .unwrap_or_default();
    format!("layer={} overlay {label}{bid_part}", overlay.layer)
}

fn format_overlay_bounds(b: Rect) -> String {
    format!("[{:.0},{:.0} {:.0}x{:.0}]", b.x, b.y, b.width, b.height)
}

fn format_screenshot_overlay_warnings(overlays: &[OccludingOverlay]) -> Vec<String> {
    overlays
        .iter()
        .take(MAX_OVERLAY_WARNINGS)
        .map(|o| {
            let ident = format_overlay_identity(o);
            let bounds = format_overlay_bounds(o.bounds);
            if o.container_bounds {
                format!(
                    "{ident} covers {bounds} (full-display container; banner may occlude a sub-region) and is omitted from app/window screenshots; use a display/region screenshot or dismiss the overlay before clicking"
                )
            } else {
                format!(
                    "{ident} at {bounds} overlaps this window and is omitted from app/window screenshots; use a display/region screenshot or dismiss the overlay before clicking"
                )
            }
        })
        .collect()
}

fn format_click_overlay_warnings(
    point: Point,
    overlays: &[OccludingOverlay],
    mapped_from_window_shot: bool,
) -> Vec<String> {
    overlays
        .iter()
        .take(MAX_OVERLAY_WARNINGS)
        .map(|o| {
            let ident = format_overlay_identity(o);
            let bounds = format_overlay_bounds(o.bounds);
            match (mapped_from_window_shot, o.container_bounds) {
                (true, true) => format!(
                    "click at ({:.0}, {:.0}) may hit {ident} covering {bounds} (full-display container omitted from app/window screenshots; banner may occlude a sub-region); verify with a display/region screenshot or dismiss the overlay",
                    point.x, point.y
                ),
                (true, false) => format!(
                    "click at ({:.0}, {:.0}) is occluded by {ident} at {bounds} (omitted from app/window screenshots); verify with a display/region screenshot or dismiss the overlay",
                    point.x, point.y
                ),
                (false, true) => format!(
                    "click at ({:.0}, {:.0}) may be intercepted by {ident} covering {bounds} (full-display container; banner may occlude a sub-region); verify with a display/region screenshot or dismiss the overlay",
                    point.x, point.y
                ),
                (false, false) => format!(
                    "click at ({:.0}, {:.0}) lands inside {ident} at {bounds}; dismiss the overlay if targeting an app underneath",
                    point.x, point.y
                ),
            }
        })
        .collect()
}

struct StepPlan {
    summary: String,
    target_label: String,
    preview_bounds: Option<Rect>,
    preview_point: Option<Point>,
    overlay_geometries: Vec<(ResolvedOverlayGeometry, OverlayStyle, String)>,
    requires_policy_confirm: bool,
}

struct ConfirmHighlightGuard<'a> {
    engine: &'a DesktopEngine,
    active: bool,
}

impl<'a> ConfirmHighlightGuard<'a> {
    fn install(engine: &'a DesktopEngine, items: Vec<ResolvedOverlayItem>) -> Self {
        if items.is_empty() {
            return Self {
                engine,
                active: false,
            };
        }
        engine.install_confirm_overlays(items);
        Self {
            engine,
            active: true,
        }
    }
}

impl Drop for ConfirmHighlightGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.engine.clear_confirm_overlays();
        }
    }
}

fn click_verb(button: MouseButton, count: u8) -> &'static str {
    match (button, count) {
        (MouseButton::Right, _) => "right-click",
        (MouseButton::Middle, _) => "middle-click",
        (MouseButton::Left, 2) => "double-click",
        (MouseButton::Left, 3) => "triple-click",
        _ => "click",
    }
}

fn scroll_direction_label(direction: ScrollDirection) -> &'static str {
    match direction {
        ScrollDirection::Up => "up",
        ScrollDirection::Down => "down",
        ScrollDirection::Left => "left",
        ScrollDirection::Right => "right",
    }
}

struct ResolvedOverlaySpec {
    explicit_id: Option<String>,
    geometry: ResolvedOverlayGeometry,
    style: OverlayStyle,
    label: Option<String>,
    color: OverlayColor,
    ttl_ms: Option<u64>,
    dismissible: bool,
}

fn step_op_name(step: &ActionStep) -> &'static str {
    match step {
        ActionStep::Click { .. } => "click",
        ActionStep::Hover { .. } => "hover",
        ActionStep::Drag { .. } => "drag",
        ActionStep::Scroll { .. } => "scroll",
        ActionStep::SetText { .. } => "set_text",
        ActionStep::Key { .. } => "key",
        ActionStep::OpenApp { .. } => "open_app",
        ActionStep::OpenUrl { .. } => "open_url",
        ActionStep::OpenFile { .. } => "open_file",
        ActionStep::FocusWindow { .. } => "focus_window",
        ActionStep::MoveWindow { .. } => "move_window",
        ActionStep::Menu { .. } => "menu",
        ActionStep::ReadText { .. } => "read_text",
        ActionStep::SetClipboard { .. } => "set_clipboard",
        ActionStep::Wait { .. } => "wait",
        ActionStep::Sleep { .. } => "sleep",
        ActionStep::Overlay { .. } => "overlay",
        ActionStep::SessionEnd { .. } => "session_end",
    }
}

fn rpc_method_name(method: &RpcMethod) -> &'static str {
    match method {
        RpcMethod::Status => "status",
        RpcMethod::RequestPermissions => "request_permissions",
        RpcMethod::ListWindows(_) => "list_windows",
        RpcMethod::PolicyGet => "policy_get",
        RpcMethod::PolicySet(_) => "policy_set",
        RpcMethod::Stop => "stop",
        RpcMethod::Resume => "resume",
        RpcMethod::SessionStart(_) => "session_start",
        RpcMethod::SessionEnd => "session_end",
        RpcMethod::Snapshot(_) => "snapshot",
        RpcMethod::Find(_) => "find",
        RpcMethod::Screenshot(_) => "screenshot",
        RpcMethod::Act(_) => "act",
        RpcMethod::ReadText(_) => "read_text",
        RpcMethod::Menu(_) => "menu",
        RpcMethod::Wait(_) => "wait",
        RpcMethod::Overlay(_) => "overlay",
        RpcMethod::Stream(_) => "stream",
        RpcMethod::SetExcludedWindows(_) => "set_excluded_windows",
        RpcMethod::RequestSecretPrompt(_) => "request_secret_prompt",
        RpcMethod::CancelSecretPrompt(_) => "cancel_secret_prompt",
    }
}

fn compute_external_excluded_union(per_client: &HashMap<u64, Vec<u32>>) -> Vec<u32> {
    let mut union: Vec<u32> = per_client
        .values()
        .flat_map(|ids| ids.iter().copied())
        .filter(|&id| id != 0)
        .collect();
    union.sort_unstable();
    union.dedup();
    union
}

fn snapshot_active_overlays(
    overlays: &[ActiveOverlay],
    now: DateTime<chrono::Utc>,
) -> Vec<ResolvedOverlayItem> {
    overlays
        .iter()
        .map(|entry| {
            let mut item = entry.item.clone();
            item.ttl_ms = entry
                .expires_at
                .map(|exp| (exp - now).num_milliseconds().max(1) as u64);
            item
        })
        .collect()
}

fn error_code_label(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::InvalidInput => "invalid_input",
        ErrorCode::NotFound => "not_found",
        ErrorCode::StaleRef => "stale_ref",
        ErrorCode::PermissionDenied => "permission_denied",
        ErrorCode::ScreenLocked => "screen_locked",
        ErrorCode::LeaseBusy => "lease_busy",
        ErrorCode::StoppedByUser => "stopped_by_user",
        ErrorCode::PausedByUser => "paused_by_user",
        ErrorCode::RequiresFocus => "requires_focus",
        ErrorCode::PolicyDenied => "policy_denied",
        ErrorCode::Timeout => "timeout",
        ErrorCode::BackendError => "backend_error",
        ErrorCode::Internal => "internal",
    }
}

fn sanitize_node_bounds(node: &mut desktop_proto::UiNode) {
    node.bounds = node.bounds.filter(Rect::is_finite);
    for child in &mut node.children {
        sanitize_node_bounds(child);
    }
}

impl Drop for DesktopEngine {
    fn drop(&mut self) {
        let remaining: Vec<IsolatedSession> = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.isolated_sessions.drain().map(|(_, s)| s).collect()
        };
        for iso in remaining {
            if let Err(err) = self.backend.remove_session_output(&iso.output) {
                tracing::warn!(
                    session_id = %iso.lease.info.session_id,
                    output = %iso.output.name,
                    error = %err,
                    "failed to remove per-session isolated output on engine drop"
                );
            }
        }
    }
}

fn sanitize_snapshot_bounds(snap: &mut Snapshot) {
    snap.window_bounds = snap.window_bounds.filter(Rect::is_finite);
    sanitize_node_bounds(&mut snap.root);
}

fn short_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use chrono::Duration;
    use tempfile::TempDir;

    use super::*;
    use crate::clock::MockClock;
    use crate::mock::MockBackend;

    #[test]
    fn session_phase_transitions_through_idle_active_cooldown_and_supersede() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Starts Idle.
        assert!(matches!(
            engine.state.lock().unwrap().phase,
            SessionPhase::Idle
        ));

        // Read-only observe call transitions Idle -> Active(Observe).
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        let sid1 = match &engine.state.lock().unwrap().phase {
            SessionPhase::Active {
                lease,
                superseded_stopped_session_id,
            } => {
                assert_eq!(lease.access, SessionAccess::Observe);
                assert!(superseded_stopped_session_id.is_none());
                lease.info.session_id.clone()
            }
            other => panic!("expected Active(Observe), got {other:?}"),
        };

        // Explicit session_start upgrades same client to Active(Control).
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        assert!(matches!(
            &engine.state.lock().unwrap().phase,
            SessionPhase::Active { lease, .. }
                if lease.info.session_id == sid1 && lease.access == SessionAccess::Control
        ));

        // Latch stop_flag and let another client call explicit session_start:
        // reaps sid1 -> enters Active(Control) for client 2 while retaining superseded sid1.
        backend.stop_flag().store(true, Ordering::Release);
        engine
            .handle(
                Some(2),
                None,
                Some("agent-2"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        let sid2 = match &engine.state.lock().unwrap().phase {
            SessionPhase::Active {
                lease,
                superseded_stopped_session_id,
            } => {
                assert_eq!(lease.client_id, Some(2));
                assert_ne!(lease.info.session_id, sid1);
                assert_eq!(
                    superseded_stopped_session_id.as_deref(),
                    Some(sid1.as_str())
                );
                lease.info.session_id.clone()
            }
            other => panic!("expected Active(Control) superseding sid1, got {other:?}"),
        };

        // Any in-flight step from superseded sid1 still aborts with StoppedByUser, while sid2 continues.
        assert_eq!(
            engine.check_session_not_stopped(&sid1).unwrap_err().code,
            ErrorCode::StoppedByUser
        );
        assert!(engine.check_session_not_stopped(&sid2).is_ok());

        // Trigger external stop -> transitions Active -> Cooldown.
        assert!(engine.trigger_stop(Some("user")));
        assert!(matches!(
            &engine.state.lock().unwrap().phase,
            SessionPhase::Cooldown { stopped_session_id, .. } if stopped_session_id == &sid2
        ));
        assert_eq!(
            engine.check_session_not_stopped(&sid2).unwrap_err().code,
            ErrorCode::StoppedByUser
        );

        // After cooldown elapses and session ends cleanly, phase returns to Idle.
        clock.advance(Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS));
        engine
            .handle(
                Some(3),
                None,
                Some("agent-3"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        assert!(matches!(
            &engine.state.lock().unwrap().phase,
            SessionPhase::Active { lease, .. } if lease.client_id == Some(3)
        ));
        engine.on_client_disconnect(3);
        assert!(matches!(
            engine.state.lock().unwrap().phase,
            SessionPhase::Idle
        ));
    }

    #[test]
    fn engine_mid_batch_yield_pause_preserves_lease_and_resumes_cleanly() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Start explicit control session.
        let session_id = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            other => panic!("expected Session, got {other:?}"),
        };
        assert!(backend.yield_pause.is_armed());
        assert_eq!(
            backend.state.lock().unwrap().yield_pause_config,
            Some((true, 16.0))
        );

        // Simulate physical mouse movement past deadband right after step 0 (`click_ref`).
        backend.state.lock().unwrap().pause_after_click_ref = true;
        let act_res = match engine
            .handle(
                Some(1),
                Some(&session_id),
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e3".into(),
                            },
                            button: desktop_proto::MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e3".into(),
                            },
                            button: desktop_proto::MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: false,
                        },
                    ],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Auto,
                    release_after: true,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => *act,
            other => panic!("expected Act, got {other:?}"),
        };

        // Step 0 completed; step 1 paused cleanly without releasing the lease.
        assert_eq!(act_res.completed, 1);
        assert_eq!(act_res.total, 2);
        assert!(!act_res.stopped_early);
        assert!(act_res.paused_early);
        assert_eq!(act_res.paused_step, Some(1));
        assert!(
            !act_res.released,
            "yield-pause must preserve the active lease"
        );
        let err = act_res.error.expect("expected PausedByUser error");
        assert_eq!(err.code, ErrorCode::PausedByUser);
        assert!(err.next.as_deref().unwrap_or("").contains("resume"));
        assert!(
            engine.state.lock().unwrap().phase.is_active(),
            "lease must remain active while paused"
        );
        assert!(backend.is_paused());

        // Calling `act` again while still paused fails immediately at step 0 without releasing lease.
        backend.state.lock().unwrap().pause_after_click_ref = false;
        let retry_while_paused = match engine
            .handle(
                Some(1),
                Some(&session_id),
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 5,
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
            RpcResult::Act(act) => *act,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(retry_while_paused.completed, 0);
        assert!(retry_while_paused.paused_early);
        assert_eq!(retry_while_paused.paused_step, Some(0));
        assert!(!retry_while_paused.released);

        // Read-only `snapshot` still works while paused so the agent can inspect human changes.
        let snap = engine.handle(
            Some(1),
            Some(&session_id),
            Some("agent-1"),
            RpcMethod::Snapshot(SnapshotParams::default()),
        );
        assert!(snap.is_ok());

        // `menu` refuses while paused without tearing down the lease.
        let menu_err = engine
            .handle(
                Some(1),
                Some(&session_id),
                Some("agent-1"),
                RpcMethod::Menu(desktop_proto::MenuParams {
                    app: "Notes".into(),
                    path: vec!["File".into(), "New Note".into()],
                }),
            )
            .unwrap_err();
        assert_eq!(menu_err.code, ErrorCode::PausedByUser);

        // `RpcMethod::Resume` clears pause, updates overlay, and allows subsequent `act` to run.
        let resumed = engine
            .handle(
                Some(1),
                Some(&session_id),
                Some("agent-1"),
                RpcMethod::Resume,
            )
            .unwrap();
        assert!(matches!(
            resumed,
            RpcResult::Resumed {
                was_paused: true,
                ..
            }
        ));
        assert!(!backend.is_paused());
        assert_eq!(
            backend.state.lock().unwrap().overlay_paused_history.last(),
            Some(&false)
        );

        let after_resume = match engine
            .handle(
                Some(1),
                Some(&session_id),
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 5,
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
            RpcResult::Act(act) => *act,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(after_resume.completed, 1);
        assert!(!after_resume.paused_early);
        assert_eq!(after_resume.paused_step, None);

        // Mid-step backend pause (during drag) also returns paused_early without releasing lease.
        backend.state.lock().unwrap().pause_on_drag = true;
        let drag_paused = match engine
            .handle(
                Some(1),
                Some(&session_id),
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
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => *act,
            other => panic!("expected Act, got {other:?}"),
        };
        assert!(drag_paused.paused_early);
        assert_eq!(drag_paused.paused_step, Some(0));
        assert!(!drag_paused.stopped_early);
        assert!(!drag_paused.released);
        assert_eq!(drag_paused.error.unwrap().code, ErrorCode::PausedByUser);

        // Hard stop (Double-Esc / Stop button) while paused STILL tears down the lease.
        let now = Instant::now();
        assert!(!backend.kill_switch.on_physical_esc_at(now));
        assert!(
            backend
                .kill_switch
                .on_physical_esc_at(now + StdDuration::from_millis(100))
        );
        let resume_after_hard_stop = engine
            .handle(
                Some(1),
                Some(&session_id),
                Some("agent-1"),
                RpcMethod::Resume,
            )
            .unwrap_err();
        assert_eq!(resume_after_hard_stop.code, ErrorCode::StoppedByUser);
        assert!(!engine.state.lock().unwrap().phase.is_active());
    }

    #[test]
    fn policy_set_configures_yield_pause_and_rejects_invalid_deadband() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Reject negative / NaN deadband.
        let bad = engine
            .handle(
                Some(1),
                None,
                Some("cli"),
                RpcMethod::PolicySet(PolicyConfig {
                    mouse_deadband_px: -2.0,
                    ..PolicyConfig::default()
                }),
            )
            .unwrap_err();
        assert_eq!(bad.code, ErrorCode::InvalidInput);

        // Update policy to disable yield_on_mouse_move and set custom deadband.
        let updated = PolicyConfig {
            yield_on_mouse_move: false,
            mouse_deadband_px: 32.0,
            ..PolicyConfig::default()
        };
        engine
            .handle(
                Some(1),
                None,
                Some("cli"),
                RpcMethod::PolicySet(updated.clone()),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().yield_pause_config,
            Some((false, 32.0))
        );

        // Verify persisted policy round-trips via PolicyGet.
        let fetched = engine
            .handle(Some(1), None, Some("cli"), RpcMethod::PolicyGet)
            .unwrap();
        assert_eq!(fetched, RpcResult::Policy(updated));
    }

    #[test]
    fn dry_run_resolves_refs_and_coordinates_emits_numbered_overlays_and_mutates_nothing() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Take a snapshot and screenshot so both @eN refs and screenshot coordinates resolve.
        let snap = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        {
            RpcResult::Snapshot(s) => s,
            other => panic!("expected Snapshot, got {other:?}"),
        };
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Screenshot(ScreenshotParams {
                    max_width: Some(0),
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();

        let dry_res = match engine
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
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Point {
                                x: 400.0,
                                y: 250.0,
                                display: None,
                            },
                            button: MouseButton::Right,
                            count: 1,
                            modifiers: vec![],
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: true,
                        },
                        ActionStep::SetText {
                            ref_id: Some("@e2".into()),
                            query: None,
                            role: None,
                            app: None,
                            window_id: None,
                            timeout_ms: None,
                            text: "hello".into(),
                            replace: true,
                            submit: false,
                            method: desktop_proto::TextMethod::Auto,
                            confirm: false,
                        },
                        ActionStep::Drag {
                            from: Target::Ref {
                                ref_id: "@e2".into(),
                            },
                            to: Target::Point {
                                x: 500.0,
                                y: 300.0,
                                display: None,
                            },
                            modifiers: vec![],
                            confirm: false,
                        },
                        ActionStep::Key {
                            combo: "Return".into(),
                            repeat: 1,
                            confirm: true,
                        },
                        ActionStep::OpenApp {
                            app: "Notes".into(),
                            confirm: false,
                        },
                        ActionStep::Sleep {
                            ms: 500,
                            confirm: false,
                        },
                        ActionStep::SessionEnd { confirm: false },
                    ],
                    after: PostAction::Snapshot,
                    expect_snapshot: Some(snap.snapshot_id.clone()),
                    focus_mode: FocusMode::Auto,
                    release_after: true,
                    dry_run: true,
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };

        assert!(dry_res.dry_run);
        assert_eq!(dry_res.completed, 8);
        assert_eq!(dry_res.total, 8);
        assert!(dry_res.error.is_none());
        assert!(!dry_res.released, "dry_run must never release the lease");
        assert!(dry_res.snapshot.is_none());
        assert!(dry_res.screenshot.is_none());

        // Step 0 (@e3) resolved exact bounding rect and center point; step 1 resolved point.
        assert_eq!(
            dry_res.steps[0].preview_bounds,
            Some(Rect {
                x: 340.0,
                y: 120.0,
                width: 80.0,
                height: 28.0,
            })
        );
        assert_eq!(
            dry_res.steps[0].preview_point,
            Some(Point { x: 380.0, y: 134.0 })
        );
        assert!(dry_res.steps[0].detail.contains("dry_run:"));
        assert_eq!(
            dry_res.steps[1].preview_point,
            Some(Point { x: 400.0, y: 250.0 })
        );
        assert!(dry_res.steps[1].detail.contains("[confirm]"));
        assert!(dry_res.steps[4].detail.contains("[confirm]"));

        // Verify ZERO mutations occurred on the backend and control kill-switch was not armed.
        {
            let st = backend.state.lock().unwrap();
            assert!(
                st.actions_log.is_empty(),
                "dry_run mutated desktop: {:?}",
                st.actions_log
            );
            assert!(st.open_app_calls.is_empty());
            assert!(st.click_points.is_empty());
            assert!(st.hover_calls.is_empty());
            assert!(st.scroll_ref_calls.is_empty());
            assert!(st.confirm_step_calls.is_empty());
            assert!(
                !st.control_active,
                "dry_run should stay Observe without arming control"
            );

            // Numbered overlays emitted with default 5000ms TTL and amber highlight for confirm steps.
            let ovs = &st.active_overlay_annotations;
            assert!(
                ovs.len() >= 5,
                "expected numbered preview overlays: {ovs:?}"
            );
            assert_eq!(ovs[0].id, "dry-run-1");
            assert!(
                ovs[0]
                    .label
                    .as_deref()
                    .unwrap()
                    .starts_with("1 · click @e3")
            );
            assert_eq!(ovs[0].ttl_ms, Some(DEFAULT_DRY_RUN_OVERLAY_TTL_MS));
            assert!(ovs[0].dismissible);
            assert_eq!(ovs[0].color, DRY_RUN_ACCENT_COLOR);

            assert_eq!(ovs[1].id, "dry-run-2");
            assert!(
                ovs[1]
                    .label
                    .as_deref()
                    .unwrap()
                    .contains("2 · right-click (400,250) [confirm]")
            );
            assert_eq!(ovs[1].color, CONFIRM_ACCENT_COLOR);
        }

        // A subsequent non-spatial dry_run (e.g. key/sleep only) clears stale dry-run-* overlays
        // without touching unrelated Guide Mode overlays.
        let non_spatial_dry = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Key {
                        combo: "Return".into(),
                        repeat: 1,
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
        assert_eq!(non_spatial_dry.completed, 1);
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .is_empty(),
            "non-spatial dry_run must clear stale dry-run-* overlays"
        );

        // Missing FocusWindow target in dry_run fails cleanly with NotFound.
        let missing_win_dry = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::FocusWindow {
                        window_id: 999_999,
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
        assert_eq!(missing_win_dry.completed, 0);
        assert_eq!(missing_win_dry.error.unwrap().code, ErrorCode::NotFound);

        // Advancing clock past default dry-run TTL expires and clears overlays on reap.
        let _ = engine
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
                        mode: desktop_proto::ClickMode::Auto,
                        confirm: false,
                    }],
                    dry_run: true,
                    ..ActParams::default()
                }),
            )
            .unwrap();
        assert_eq!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .len(),
            1
        );
        clock.advance(Duration::milliseconds(
            DEFAULT_DRY_RUN_OVERLAY_TTL_MS as i64 + 1,
        ));
        engine.reap_expired_lease();
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .is_empty()
        );

        // Stale ref in dry_run fails cleanly without mutating or clobbering existing overlays.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("existing".into()),
                        target: OverlayTarget::Point { x: 10.0, y: 10.0 },
                        style: OverlayStyle::Pointer,
                        label: Some("Keep".into()),
                        color: None,
                        ttl_ms: None,
                        sticky: true,
                        dismissible: false,
                    }],
                    clear: false,
                }),
            )
            .unwrap();
        backend.state.lock().unwrap().ref_gone = true;
        let stale_dry = match engine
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
                        mode: desktop_proto::ClickMode::Auto,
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
        assert!(stale_dry.dry_run);
        assert_eq!(stale_dry.completed, 0);
        assert_eq!(stale_dry.error.unwrap().code, ErrorCode::StaleRef);
        assert_eq!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .len(),
            1
        );
        assert_eq!(
            backend.state.lock().unwrap().active_overlay_annotations[0].id,
            "existing"
        );
    }

    #[test]
    fn per_step_confirm_highlights_target_and_handles_allow_cancel_and_stop() {
        use crate::mock::MockConfirmOutcome;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Install an unrelated Guide Mode overlay to verify confirm highlight preserves it.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("keep-me".into()),
                        target: OverlayTarget::Point { x: 20.0, y: 20.0 },
                        style: OverlayStyle::Pointer,
                        label: Some("Guide".into()),
                        color: None,
                        ttl_ms: None,
                        sticky: true,
                        dismissible: false,
                    }],
                    clear: false,
                }),
            )
            .unwrap();

        // 1. Allow path: highlights @e3 during confirm prompt, executes step, clears highlight,
        //    and restores pre-existing "keep-me" overlay.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Allow);
        let allow_res = match engine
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
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: true,
                        },
                        ActionStep::SetText {
                            ref_id: Some("@e2".into()),
                            query: None,
                            role: None,
                            app: None,
                            window_id: None,
                            timeout_ms: None,
                            text: "ok".into(),
                            replace: true,
                            submit: false,
                            method: desktop_proto::TextMethod::Auto,
                            confirm: false,
                        },
                    ],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(allow_res.completed, 2);
        assert!(allow_res.error.is_none());
        assert_eq!(allow_res.steps[0].confirmed, Some(true));
        assert_eq!(allow_res.steps[1].confirmed, None);
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.confirm_step_calls.len(), 1);
            let call = &st.confirm_step_calls[0];
            assert!(call.target_label.contains("click @e3"));
            assert!(
                call.overlays_during_prompt
                    .iter()
                    .any(|o| o.id == "confirm-step"
                        && o.geometry
                            == ResolvedOverlayGeometry::Rect(Rect {
                                x: 340.0,
                                y: 120.0,
                                width: 80.0,
                                height: 28.0,
                            })),
                "expected confirm-step highlight on @e3 during prompt: {:?}",
                call.overlays_during_prompt
            );
            assert!(
                st.active_overlay_annotations.len() == 1
                    && st.active_overlay_annotations[0].id == "keep-me",
                "confirm highlight must clear while preserving prior overlays: {:?}",
                st.active_overlay_annotations
            );
            assert!(st.actions_log.iter().any(|a| a.contains("click_ref:@e3")));
            assert!(st.actions_log.iter().any(|a| a.contains("set_text")));
        }

        // Clear Guide Mode overlay so subsequent confirm paths verify full clear_overlay_annotations.
        engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![],
                    clear: true,
                }),
            )
            .unwrap();
        backend.state.lock().unwrap().actions_log.clear();
        let clear_before = backend.state.lock().unwrap().overlay_clear_count;

        // 2. Cancel path: step 0 executes, step 1 highlights target -> Cancel -> PolicyDenied,
        //    gated step does NOT execute, highlight is cleared, lease stays active.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Cancel);
        let cancel_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent-1"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Sleep {
                            ms: 1,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e3".into(),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: true,
                        },
                    ],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(cancel_res.completed, 1);
        assert!(!cancel_res.stopped_early);
        assert!(!cancel_res.released);
        assert_eq!(cancel_res.steps.len(), 2);
        assert!(cancel_res.steps[0].ok);
        assert!(!cancel_res.steps[1].ok);
        assert_eq!(cancel_res.steps[1].confirmed, Some(false));
        assert_eq!(cancel_res.error.unwrap().code, ErrorCode::PolicyDenied);
        {
            let st = backend.state.lock().unwrap();
            assert!(
                st.actions_log.is_empty(),
                "cancelled step must not execute: {:?}",
                st.actions_log
            );
            assert!(st.active_overlay_annotations.is_empty());
            assert!(st.overlay_clear_count > clear_before);
        }
        assert!(
            engine.state.lock().unwrap().phase.is_active(),
            "Cancel should preserve session lease"
        );

        // 3. Stop path (Double-Esc / Stop during confirm pill): aborts with StoppedByUser,
        //    does NOT execute gated step, clears highlight overlay, and tears down lease.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Stop);
        let stop_res = match engine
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
                        mode: desktop_proto::ClickMode::Auto,
                        confirm: true,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(stop_res.completed, 0);
        assert!(stop_res.stopped_early);
        assert!(stop_res.released);
        assert_eq!(stop_res.steps[0].confirmed, Some(false));
        assert_eq!(stop_res.error.unwrap().code, ErrorCode::StoppedByUser);
        assert!(backend.state.lock().unwrap().actions_log.is_empty());
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .is_empty()
        );
        assert!(
            !engine.state.lock().unwrap().phase.is_active(),
            "Stop during confirm must tear down the lease"
        );
    }

    #[test]
    fn policy_confirm_apps_prompts_once_via_nonblocking_confirm_with_highlight() {
        use crate::mock::MockConfirmOutcome;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let policy_store = PolicyStore::new(tmp.path().join("policy.toml"));
        policy_store
            .save(&PolicyConfig {
                mode: PolicyMode::Open,
                confirm_apps: vec!["Notes".into()],
                ..PolicyConfig::default()
            })
            .unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            policy_store,
            AuditLog::new(tmp.path()),
        );

        // Even with confirm: false on the step, confirm_apps triggers non-blocking highlight + confirm.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Allow);
        let allowed = match engine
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
                        mode: desktop_proto::ClickMode::Auto,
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
        assert_eq!(allowed.completed, 1);
        assert_eq!(allowed.steps[0].confirmed, Some(true));
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.confirm_step_calls.len(), 1);
            assert!(
                st.confirm_step_calls[0]
                    .overlays_during_prompt
                    .iter()
                    .any(|o| o.id == "confirm-step")
            );
            assert!(st.active_overlay_annotations.is_empty());
        }

        // Cancel on confirm_apps aborts cleanly without clicking.
        backend.state.lock().unwrap().actions_log.clear();
        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Cancel);
        let denied = match engine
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
                        mode: desktop_proto::ClickMode::Auto,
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
        assert_eq!(denied.steps[0].confirmed, Some(false));
        assert_eq!(denied.error.unwrap().code, ErrorCode::PolicyDenied);
        assert!(backend.state.lock().unwrap().actions_log.is_empty());
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_overlay_annotations
                .is_empty()
        );
    }

    #[test]
    fn wait_after_captures_snapshot_screenshot_and_preserves_warm_stream_on_visual_change() {
        use crate::backend::{VisualSample, VisualSource};
        use desktop_proto::WaitParams;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // 1. wait(exists, after: "snapshot") returns the post-wait snapshot in one RPC.
        let exists_res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::Exists {
                        query: "Save".into(),
                        role: Some("button".into()),
                        app: Some("Notes".into()),
                    },
                    timeout_ms: 500,
                    after: PostAction::Snapshot,
                }),
            )
            .unwrap();
        match exists_res {
            RpcResult::Wait {
                matched,
                snapshot,
                screenshot,
                ..
            } => {
                assert!(matched);
                assert!(snapshot.is_some());
                assert!(screenshot.is_none());
            }
            other => panic!("expected Wait, got {other:?}"),
        }

        // 2. wait timeout with after: "snapshot" must NOT attach a snapshot or screenshot.
        let timeout_res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::Exists {
                        query: "DoesNotExist".into(),
                        role: None,
                        app: Some("Notes".into()),
                    },
                    timeout_ms: 25,
                    after: PostAction::Snapshot,
                }),
            )
            .unwrap();
        match timeout_res {
            RpcResult::Wait {
                matched,
                snapshot,
                screenshot,
                ..
            } => {
                assert!(!matched);
                assert!(snapshot.is_none());
                assert!(screenshot.is_none());
            }
            other => panic!("expected Wait, got {other:?}"),
        }

        // 3. wait(visual_change, target: Window(101), after: "screenshot"):
        //    First prime FrameRing with pre-wait bytes so we verify FrameRing IS invalidated while
        //    backend.invalidate_caches() is NOT called (keeping WarmCaptureStream warm!).
        backend.state.lock().unwrap().screenshot_bytes = b"pre-wait-frame".to_vec();
        let pre_shot = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Screenshot(s) => s,
            other => panic!("expected Screenshot, got {other:?}"),
        };

        let win_bounds = Rect {
            x: 100.0,
            y: 80.0,
            width: 800.0,
            height: 600.0,
        };
        let inv_before = {
            let mut st = backend.state.lock().unwrap();
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([20u8; 64]),
                source: VisualSource::Stream,
                bounds: Some(win_bounds),
            });
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([180u8; 64]),
                source: VisualSource::Stream,
                bounds: Some(win_bounds),
            });
            st.screenshot_bytes = b"post-wait-changed-frame".to_vec();
            st.invalidate_caches_count
        };

        let vis_res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::VisualChange {
                        target: ScreenshotTarget::Window { window_id: 101 },
                    },
                    timeout_ms: 500,
                    after: PostAction::Screenshot,
                }),
            )
            .unwrap();
        match vis_res {
            RpcResult::Wait {
                matched,
                snapshot,
                screenshot,
                ..
            } => {
                assert!(matched);
                assert!(snapshot.is_none());
                let shot = screenshot
                    .expect("wait(visual_change, after=screenshot) must attach screenshot");
                assert_ne!(
                    shot.hash, pre_shot.hash,
                    "post-wait screenshot must not serve stale pre-wait FrameRing entry"
                );
            }
            other => panic!("expected Wait, got {other:?}"),
        }
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(
                st.invalidate_caches_count, inv_before,
                "visual_change wait must not invalidate WarmCaptureStream caches before post-wait capture"
            );
            assert_eq!(
                st.capture_calls.last(),
                Some(&(ScreenshotTarget::Window { window_id: 101 }, false))
            );
        }

        // 4. wait(visual_change, target: Region, after: "annotated") targets the exact Region.
        let region = ScreenshotTarget::Region {
            x: 10.0,
            y: 20.0,
            width: 200.0,
            height: 150.0,
            display: Some(0),
        };
        {
            let mut st = backend.state.lock().unwrap();
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([10u8; 64]),
                source: VisualSource::OneShot,
                bounds: None,
            });
            st.scripted_visual_samples.push_back(VisualSample {
                sha: None,
                visual_sig: Some([220u8; 64]),
                source: VisualSource::OneShot,
                bounds: None,
            });
            st.screenshot_bytes = b"region-post-wait".to_vec();
        }
        let region_res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::VisualChange {
                        target: region.clone(),
                    },
                    timeout_ms: 500,
                    after: PostAction::Annotated,
                }),
            )
            .unwrap();
        match region_res {
            RpcResult::Wait {
                matched,
                screenshot,
                ..
            } => {
                assert!(matched);
                assert!(screenshot.is_some());
            }
            other => panic!("expected Wait, got {other:?}"),
        }
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.last(),
            Some(&(region, true))
        );
    }

    #[test]
    fn inline_act_overlay_supports_dry_run_confirm_and_live_execution() {
        use crate::mock::MockConfirmOutcome;
        use desktop_proto::OverlayItem;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // 1. Standalone act(dry_run: true) with inline Overlay resolves @e3 bounds without
        //    acquiring a lease or mutating user overlays.
        let dry = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Overlay {
                        items: vec![OverlayItem {
                            id: Some("guide-1".into()),
                            target: OverlayTarget::Ref {
                                ref_id: "@e3".into(),
                            },
                            style: OverlayStyle::Callout,
                            label: Some("Save here".into()),
                            color: Some("blue".into()),
                            ttl_ms: Some(4000),
                            sticky: false,
                            dismissible: true,
                        }],
                        clear: false,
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
        assert!(dry.dry_run);
        assert_eq!(dry.completed, 1);
        assert!(dry.steps[0].preview_bounds.is_some());
        assert!(dry.steps[0].preview_point.is_some());
        assert!(
            !engine.state.lock().unwrap().phase.is_active(),
            "standalone dry_run must not acquire a lease"
        );
        {
            let st = backend.state.lock().unwrap();
            assert!(
                st.active_overlay_annotations
                    .iter()
                    .all(|o| o.id.starts_with("dry-run-")),
                "dry_run must only render preview overlays, not live guide-1: {:?}",
                st.active_overlay_annotations
            );
        }

        // 2. Real act batch combines confirm-gated inline Overlay, Click, and Overlay clear.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Allow);
        let live = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Overlay {
                            items: vec![OverlayItem {
                                id: Some("guide-1".into()),
                                target: OverlayTarget::Ref {
                                    ref_id: "@e3".into(),
                                },
                                style: OverlayStyle::Callout,
                                label: Some("Save here".into()),
                                color: Some("green".into()),
                                ttl_ms: None,
                                sticky: false,
                                dismissible: false,
                            }],
                            clear: false,
                            confirm: true,
                        },
                        ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e3".into(),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Overlay {
                            items: vec![],
                            clear: true,
                            confirm: false,
                        },
                    ],
                    release_after: true,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(live.completed, 3);
        assert!(live.released);
        assert_eq!(live.steps[0].op, "overlay");
        assert_eq!(live.steps[0].confirmed, Some(true));
        assert!(live.steps[0].detail.contains("guide-1"));
        assert_eq!(live.steps[2].detail, "overlay: cleared");
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.confirm_step_calls.len(), 1);
            assert!(
                st.overlay_annotation_history
                    .iter()
                    .any(|snap| snap.iter().any(|o| o.id == "guide-1")),
                "inline overlay step must render guide-1"
            );
            assert!(
                st.active_overlay_annotations.is_empty(),
                "trailing overlay clear must clear annotations"
            );
        }
    }

    #[test]
    fn warm_stream_release_uses_idle_grace_only_on_client_disconnect() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // 1. Normal client disconnect after standalone observe -> grace keepalive (`immediate = false`).
        engine
            .handle(
                Some(1),
                None,
                Some("cli"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        engine.on_client_disconnect(1);
        assert_eq!(
            backend.state.lock().unwrap().warm_stream_releases,
            vec![false]
        );

        // 2. Explicit session_end (both active and idle) -> immediate stop (`immediate = true`).
        engine
            .handle(
                Some(2),
                None,
                Some("mcp"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        engine
            .handle(Some(2), None, Some("mcp"), RpcMethod::SessionEnd)
            .unwrap();
        engine
            .handle(Some(2), None, Some("mcp"), RpcMethod::SessionEnd)
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().warm_stream_releases,
            vec![false, true, true]
        );

        // 3. Explicit stop (active and idle) -> immediate stop (`immediate = true`).
        engine
            .handle(
                Some(3),
                None,
                Some("mcp"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        assert!(engine.trigger_stop(Some("user")));
        assert!(!engine.trigger_stop(Some("user")));
        assert_eq!(
            backend.state.lock().unwrap().warm_stream_releases,
            vec![false, true, true, true, true]
        );

        // 4. Lease TTL expiry -> immediate stop (`immediate = true`).
        clock.advance(Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS + 1));
        engine
            .handle(
                Some(4),
                None,
                Some("mcp"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        clock.advance(Duration::minutes(15));
        assert!(engine.reap_expired_lease());
        assert_eq!(
            backend.state.lock().unwrap().warm_stream_releases,
            vec![false, true, true, true, true, true]
        );

        // 5. Daemon shutdown_streams -> immediate stop (`immediate = true`).
        engine.shutdown_streams();
        assert_eq!(
            backend.state.lock().unwrap().warm_stream_releases,
            vec![false, true, true, true, true, true, true]
        );

        // 6. Unmatched session_end from another client while client 5 holds a lease must NOT
        //    stop client 5's active warm stream.
        backend.state.lock().unwrap().warm_stream_releases.clear();
        engine
            .handle(
                Some(5),
                None,
                Some("holder"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        engine
            .handle(Some(99), None, Some("other"), RpcMethod::SessionEnd)
            .unwrap();
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .warm_stream_releases
                .is_empty(),
            "non-matching session_end while another client holds lease must not stop warm stream"
        );
    }

    #[test]
    fn dry_run_enforces_lease_busy_confirm_mode_and_stop_cooldown_without_acquiring_lease() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let policy_path = tmp.path().join("policy.toml");
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(policy_path.clone()),
            AuditLog::new(tmp.path()),
        );

        let dry_params = || {
            RpcMethod::Act(ActParams {
                steps: vec![ActionStep::Sleep {
                    ms: 1,
                    confirm: false,
                }],
                dry_run: true,
                ..ActParams::default()
            })
        };

        // 1. Another client holding a lease causes dry_run to return LeaseBusy.
        engine
            .handle(
                Some(1),
                None,
                Some("holder"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        let busy = engine
            .handle(Some(2), None, Some("other"), dry_params())
            .unwrap_err();
        assert_eq!(busy.code, ErrorCode::LeaseBusy);

        // 2. After explicit stop, dry_run respects the stop cooldown with StoppedByUser.
        assert!(engine.trigger_stop(Some("user")));
        let stopped = engine
            .handle(Some(2), None, Some("other"), dry_params())
            .unwrap_err();
        assert_eq!(stopped.code, ErrorCode::StoppedByUser);

        // 3. After cooldown expires, PolicyMode::Confirm rejects dry_run without a session.
        clock.advance(Duration::seconds(EXPLICIT_STOP_COOLDOWN_SECS + 1));
        PolicyStore::new(policy_path)
            .save(&PolicyConfig {
                mode: PolicyMode::Confirm,
                ..PolicyConfig::default()
            })
            .unwrap();
        let denied = engine
            .handle(Some(2), None, Some("other"), dry_params())
            .unwrap_err();
        assert_eq!(denied.code, ErrorCode::PolicyDenied);
        assert!(!engine.state.lock().unwrap().phase.is_active());
    }

    #[test]
    fn wait_after_screenshot_fails_fast_without_lease_when_screen_recording_missing() {
        use desktop_proto::{PermissionsStatus, WaitParams};

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().permissions = Some(PermissionsStatus {
            accessibility: true,
            screen_recording: false,
        });
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend,
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let err = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::Exists {
                        query: "Save".into(),
                        role: None,
                        app: None,
                    },
                    timeout_ms: 500,
                    after: PostAction::Screenshot,
                }),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::PermissionDenied);
        assert!(
            !engine.state.lock().unwrap().phase.is_active(),
            "failing wait before display ready must not leave a lease behind"
        );
    }

    #[test]
    fn act_ax_only_succeeds_without_screen_recording_and_preserves_display_checks() {
        use desktop_proto::PermissionsStatus;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().permissions = Some(PermissionsStatus {
            accessibility: true,
            screen_recording: false,
        });
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let click_and_set_text = || {
            vec![
                ActionStep::Click {
                    target: Target::Ref {
                        ref_id: "@e3".into(),
                    },
                    button: MouseButton::Left,
                    count: 1,
                    modifiers: vec![],
                    mode: desktop_proto::ClickMode::Auto,
                    confirm: false,
                },
                ActionStep::SetText {
                    ref_id: Some("@e2".into()),
                    query: None,
                    role: None,
                    app: None,
                    window_id: None,
                    timeout_ms: None,
                    text: "hello".into(),
                    replace: true,
                    submit: false,
                    method: desktop_proto::TextMethod::Auto,
                    confirm: false,
                },
                ActionStep::Wait {
                    until: WaitCondition::AnyOf {
                        conditions: vec![
                            WaitCondition::FocusedApp {
                                app: "Notes".into(),
                            },
                            WaitCondition::Exists {
                                query: "New Note".into(),
                                role: Some("button".into()),
                                app: None,
                            },
                        ],
                    },
                    timeout_ms: 200,
                    confirm: false,
                },
            ]
        };

        // 1. AX-only act with after = None succeeds when screen_recording = false.
        let res_none = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: click_and_set_text(),
                    after: PostAction::None,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(res_none.completed, 3);
        assert!(res_none.error.is_none());

        // 2. AX-only act with after = Snapshot succeeds and captures snapshot.
        let res_snap = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: click_and_set_text(),
                    after: PostAction::Snapshot,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(res_snap.completed, 3);
        assert!(res_snap.error.is_none());
        assert!(res_snap.snapshot.is_some());

        // 3. AX-only act with after = Diff succeeds and produces a diff.
        let res_diff = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: click_and_set_text(),
                    after: PostAction::Diff,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(res_diff.completed, 3);
        assert!(res_diff.error.is_none());
        assert!(res_diff.diff.is_some());

        // Release lease before verifying ScreenLocked / DisplayAsleep behavior on Act.
        engine.on_client_disconnect(1);
        assert!(!engine.state.lock().unwrap().phase.is_active());

        // 4. ScreenLocked still fails fast without acquiring a lease even for AX-only Act.
        backend.state.lock().unwrap().screen_state = Some(ScreenState::ScreenLocked);
        let locked_err = engine
            .handle(
                Some(2),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: click_and_set_text(),
                    after: PostAction::None,
                    ..ActParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(locked_err.code, ErrorCode::ScreenLocked);
        assert!(!engine.state.lock().unwrap().phase.is_active());

        // 5. DisplayAsleep still wakes the display and succeeds for AX-only Act.
        backend.state.lock().unwrap().screen_state = Some(ScreenState::DisplayAsleep);
        let wake_res = match engine
            .handle(
                Some(2),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: click_and_set_text(),
                    after: PostAction::None,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(wake_res.completed, 3);
        assert!(wake_res.error.is_none());
        assert_eq!(backend.state.lock().unwrap().woke_count, 1);
    }

    #[test]
    fn act_pixel_capturing_fails_fast_without_lease_when_screen_recording_missing() {
        use desktop_proto::PermissionsStatus;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().permissions = Some(PermissionsStatus {
            accessibility: true,
            screen_recording: false,
        });
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let click_step = ActionStep::Click {
            target: Target::Ref {
                ref_id: "@e3".into(),
            },
            button: MouseButton::Left,
            count: 1,
            modifiers: vec![],
            mode: desktop_proto::ClickMode::Auto,
            confirm: false,
        };

        let cases = [
            (
                "after=screenshot",
                ActParams {
                    steps: vec![click_step.clone()],
                    after: PostAction::Screenshot,
                    ..ActParams::default()
                },
            ),
            (
                "after=annotated",
                ActParams {
                    steps: vec![click_step.clone()],
                    after: PostAction::Annotated,
                    ..ActParams::default()
                },
            ),
            (
                "step=wait(visual_change)",
                ActParams {
                    steps: vec![
                        click_step.clone(),
                        ActionStep::Wait {
                            until: WaitCondition::VisualChange {
                                target: ScreenshotTarget::default(),
                            },
                            timeout_ms: 200,
                            confirm: false,
                        },
                    ],
                    after: PostAction::None,
                    ..ActParams::default()
                },
            ),
            (
                "step=wait(any_of(visual_change))",
                ActParams {
                    steps: vec![
                        click_step,
                        ActionStep::Wait {
                            until: WaitCondition::AnyOf {
                                conditions: vec![
                                    WaitCondition::FocusedApp {
                                        app: "Notes".into(),
                                    },
                                    WaitCondition::VisualChange {
                                        target: ScreenshotTarget::default(),
                                    },
                                ],
                            },
                            timeout_ms: 200,
                            confirm: false,
                        },
                    ],
                    after: PostAction::None,
                    ..ActParams::default()
                },
            ),
        ];

        for (label, params) in cases {
            let err = engine
                .handle(Some(1), None, Some("agent"), RpcMethod::Act(params))
                .unwrap_err();
            assert_eq!(
                err.code,
                ErrorCode::PermissionDenied,
                "case {label} should fail fast with PermissionDenied"
            );
            assert!(
                !engine.state.lock().unwrap().phase.is_active(),
                "case {label} must not acquire a lease on PermissionDenied"
            );
            assert!(
                backend.state.lock().unwrap().actions_log.is_empty(),
                "case {label} must fail before executing any steps"
            );
        }
    }

    #[test]
    fn set_excluded_windows_tracks_per_client_union_cleans_up_on_disconnect_without_lease() {
        use desktop_proto::{ExcludeWindowsParams, MAX_EXCLUDED_WINDOWS};

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Missing client_id is rejected so stateless callers cannot leak exclusions.
        let no_client = engine
            .handle(
                None,
                None,
                Some("stateless"),
                RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
                    window_ids: vec![123],
                }),
            )
            .unwrap_err();
        assert_eq!(no_client.code, ErrorCode::InvalidInput);
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .external_excluded_windows
                .is_empty()
        );

        // Client 10 registers excluded windows (including duplicates and invalid 0).
        let res1 = engine
            .handle(
                Some(10),
                None,
                Some("copilot-hud"),
                RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
                    window_ids: vec![500, 0, 200, 500],
                }),
            )
            .unwrap();
        assert_eq!(res1, RpcResult::ExcludedWindows { count: 2 });
        assert_eq!(
            backend.state.lock().unwrap().external_excluded_windows,
            vec![200, 500]
        );
        // Must NOT acquire a control or observe lease.
        assert!(
            !engine.state.lock().unwrap().phase.is_active(),
            "SetExcludedWindows must never acquire a session lease"
        );

        // Even while Client 99 holds an active control lease, Client 20 can register excluded windows.
        engine
            .handle(
                Some(99),
                None,
                Some("actor"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        let res2 = engine
            .handle(
                Some(20),
                None,
                Some("helper-hud"),
                RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
                    window_ids: vec![500, 700],
                }),
            )
            .unwrap();
        assert_eq!(res2, RpcResult::ExcludedWindows { count: 3 });
        assert_eq!(
            backend.state.lock().unwrap().external_excluded_windows,
            vec![200, 500, 700]
        );

        // Re-sending the exact same window IDs does not trigger a redundant backend push.
        let history_before = backend
            .state
            .lock()
            .unwrap()
            .external_excluded_windows_history
            .len();
        let res_noop = engine
            .handle(
                Some(20),
                None,
                Some("helper-hud"),
                RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
                    window_ids: vec![700, 500],
                }),
            )
            .unwrap();
        assert_eq!(res_noop, RpcResult::ExcludedWindows { count: 3 });
        assert_eq!(
            backend
                .state
                .lock()
                .unwrap()
                .external_excluded_windows_history
                .len(),
            history_before
        );

        // Over-limit request fails validation cleanly without mutating existing exclusions.
        let err = engine
            .handle(
                Some(10),
                None,
                Some("copilot-hud"),
                RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
                    window_ids: (1..=((MAX_EXCLUDED_WINDOWS + 1) as u32)).collect(),
                }),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert_eq!(
            backend.state.lock().unwrap().external_excluded_windows,
            vec![200, 500, 700]
        );

        // Updating external exclusions invalidates warm display frame_ring entries so cached
        // pre-exclusion screenshots never leak the newly excluded HUD panel.
        engine
            .handle(
                Some(99),
                None,
                Some("actor"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap();
        let captures_before = backend.state.lock().unwrap().capture_calls.len();
        // Second screenshot immediately after hits the 120ms frame_ring cache.
        engine
            .handle(
                Some(99),
                None,
                Some("actor"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.len(),
            captures_before
        );

        // Disconnecting Client 10 changes the union ([200, 500, 700] -> [500, 700]) and must
        // invalidate frame_ring so the next screenshot captures fresh pixels.
        engine.on_client_disconnect(10);
        assert_eq!(
            backend.state.lock().unwrap().external_excluded_windows,
            vec![500, 700]
        );
        engine
            .handle(
                Some(99),
                None,
                Some("actor"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.len(),
            captures_before + 1,
            "changing excluded windows must invalidate warm frame_ring cache"
        );
        // Active lease owned by Client 99 remains untouched.
        assert!(engine.state.lock().unwrap().phase.is_active());

        // Disconnecting Client 20 clears all remaining external exclusions.
        engine.on_client_disconnect(20);
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .external_excluded_windows
                .is_empty()
        );
    }

    #[test]
    fn find_uses_backend_fast_path_enforces_policy_and_updates_expect_snapshot() {
        let tmp = tempfile::tempdir().unwrap();
        let clock = Arc::new(crate::clock::MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(crate::mock::MockBackend::with_clock(
            Arc::clone(&clock) as Arc<dyn Clock>
        ));
        let engine = DesktopEngine::new(
            Arc::clone(&backend) as Arc<dyn PlatformBackend>,
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );
        let fast_app = AppInfo {
            name: "Notes".into(),
            bundle_id: Some("com.apple.Notes".into()),
            pid: Some(1234),
            path: None,
            running: true,
        };
        backend.state.lock().unwrap().scripted_fast_find = Some(crate::FastFindResult {
            snapshot_id: "s77".into(),
            app: fast_app.clone(),
            window_id: Some(101),
            matches: vec![desktop_proto::FindMatch {
                ref_id: "@e3".into(),
                role: "button".into(),
                title: Some("Save".into()),
                label: None,
                value: None,
                bounds: None,
                actions: vec![desktop_proto::ElementAction::Press],
                path: vec!["window:Project Plan".into()],
            }],
            truncated: false,
            total_nodes: 12,
            emitted_nodes: 1,
        });

        let res = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Find(desktop_proto::FindParams {
                    query: "Save".into(),
                    role: Some("button".into()),
                    app: None,
                    window_id: None,
                    limit: 10,
                }),
            )
            .unwrap();
        match res {
            RpcResult::Find {
                snapshot_id,
                matches,
            } => {
                assert_eq!(snapshot_id, "s77");
                assert_eq!(matches.len(), 1);
                assert_eq!(matches[0].ref_id, "@e3");
            }
            other => panic!("expected Find result, got {other:?}"),
        }
        assert_eq!(backend.state.lock().unwrap().fast_find_calls, 1);
        assert!(
            backend.state.lock().unwrap().snapshot_calls.is_empty(),
            "fast find path must bypass full snapshot traversal"
        );

        // `expect_snapshot: "s77"` must succeed against the snapshot_id produced by fast find,
        // and `run_act` must begin and drop the batch focus guard once per batch.
        let act_res = engine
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
                        mode: desktop_proto::ClickMode::Auto,
                        confirm: false,
                    }],
                    expect_snapshot: Some("s77".into()),
                    focus_mode: FocusMode::Auto,
                    ..ActParams::default()
                }),
            )
            .unwrap();
        match act_res {
            RpcResult::Act(act) => assert_eq!(act.completed, 1),
            other => panic!("expected Act result, got {other:?}"),
        }
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.batch_begin_calls, vec![FocusMode::Auto]);
            assert_eq!(st.batch_drop_count, 1);
        }

        // Verify batch focus guard flushes before Wait(FocusedApp) and discards on FocusWindow.
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::Wait {
                            until: WaitCondition::FocusedApp {
                                app: "Notes".into(),
                            },
                            timeout_ms: 500,
                            confirm: false,
                        },
                        ActionStep::FocusWindow {
                            window_id: 101,
                            confirm: false,
                        },
                    ],
                    focus_mode: FocusMode::Auto,
                    ..ActParams::default()
                }),
            )
            .unwrap();
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.batch_flush_count, 1);
            assert_eq!(st.batch_discard_count, 1);
        }

        // Fast find still enforces deny_apps policy before returning matches.
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["Notes".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let err = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Find(desktop_proto::FindParams {
                    query: "Save".into(),
                    role: None,
                    app: None,
                    window_id: None,
                    limit: 10,
                }),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::PolicyDenied);
    }

    #[test]
    fn pillar1_query_targets_wait_conditions_and_post_diff_end_to_end() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Prime an initial snapshot so PostAction::Diff has a baseline.
        let initial_snap = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        {
            RpcResult::Snapshot(s) => s,
            other => panic!("expected Snapshot, got {other:?}"),
        };
        let initial_id = initial_snap.snapshot_id.clone();

        // 1. Multi-step act chaining query targets + intermediate wait(settled) + after: Diff.
        //    `pre_batch_snapshot` must stay pinned to `initial_id` despite intermediate wait(settled).
        let act_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::OpenApp {
                            app: "Notes".into(),
                            confirm: false,
                        },
                        ActionStep::SetText {
                            ref_id: None,
                            query: Some("Secret".into()),
                            role: Some("textfield".into()),
                            app: None,
                            window_id: None,
                            timeout_ms: Some(500),
                            text: "chained query text".into(),
                            replace: true,
                            submit: false,
                            method: desktop_proto::TextMethod::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Query {
                                query: "Save".into(),
                                role: Some("button".into()),
                                app: None,
                                window_id: None,
                                timeout_ms: Some(500),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: false,
                        },
                        ActionStep::Wait {
                            until: WaitCondition::Settled {
                                quiet_ms: 60,
                                app: Some("Notes".into()),
                                window_id: None,
                            },
                            timeout_ms: 500,
                            confirm: false,
                        },
                    ],
                    after: PostAction::Diff,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(act_res.completed, 4);
        assert!(act_res.error.is_none());
        assert!(act_res.snapshot.is_none());
        let diff = act_res
            .diff
            .expect("after=diff must populate ActResult.diff");
        assert_eq!(diff.base_snapshot_id.as_deref(), Some(initial_id.as_str()));

        // 2. Dry-run with query target resolves without mutating backend.
        let before_actions = backend.state.lock().unwrap().actions_log.len();
        let dry_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Query {
                            query: "Save".into(),
                            role: Some("button".into()),
                            app: Some("Notes".into()),
                            window_id: None,
                            timeout_ms: Some(200),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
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
        assert!(dry_res.dry_run);
        assert_eq!(dry_res.completed, 1);
        assert!(dry_res.steps[0].detail.contains("click button \"Save\""));
        assert_eq!(
            backend.state.lock().unwrap().actions_log.len(),
            before_actions
        );

        // 3. Unmatched query target fails cleanly with NotFound after timeout_ms.
        let missing_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Query {
                            query: "DefinitelyMissingButton".into(),
                            role: Some("button".into()),
                            app: Some("Notes".into()),
                            window_id: None,
                            timeout_ms: Some(30),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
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
        assert_eq!(missing_res.completed, 0);
        assert_eq!(missing_res.error.unwrap().code, ErrorCode::NotFound);

        // 4. WaitCondition::TitleChanged with explicit `from` different from current matches immediately.
        let title_wait = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(desktop_proto::WaitParams {
                    condition: WaitCondition::TitleChanged {
                        from: Some("Previous Page".into()),
                        app: Some("Notes".into()),
                        window_id: None,
                    },
                    timeout_ms: 500,
                    after: PostAction::Diff,
                }),
            )
            .unwrap();
        match title_wait {
            RpcResult::Wait {
                matched,
                detail,
                diff,
                ..
            } => {
                assert!(matched);
                assert!(detail.contains("window title changed"));
                assert!(diff.is_some());
            }
            other => panic!("expected Wait, got {other:?}"),
        }

        // 5. WaitCondition::AnyOf short-circuits on matching branch #1.
        let any_wait = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(desktop_proto::WaitParams {
                    condition: WaitCondition::AnyOf {
                        conditions: vec![
                            WaitCondition::Exists {
                                query: "NoSuchElement".into(),
                                role: None,
                                app: Some("Notes".into()),
                            },
                            WaitCondition::Exists {
                                query: "Save".into(),
                                role: Some("button".into()),
                                app: Some("Notes".into()),
                            },
                        ],
                    },
                    timeout_ms: 500,
                    after: PostAction::None,
                }),
            )
            .unwrap();
        match any_wait {
            RpcResult::Wait {
                matched, detail, ..
            } => {
                assert!(matched);
                assert!(detail.starts_with("any_of[1]:"));
            }
            other => panic!("expected Wait, got {other:?}"),
        }
    }

    #[test]
    fn pillar1_review_regressions_settled_snapshot_anyof_notfound_and_dryrun_policy() {
        use crate::mock::MockConfirmOutcome;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // 1. WaitCondition::Settled (after: None) MUST NOT overwrite last_snapshot_id/last_snapshot.
        let snap1 = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        {
            RpcResult::Snapshot(s) => s,
            other => panic!("expected Snapshot, got {other:?}"),
        };
        let wait_settled = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(desktop_proto::WaitParams {
                    condition: WaitCondition::Settled {
                        quiet_ms: 50,
                        app: Some("Notes".into()),
                        window_id: None,
                    },
                    timeout_ms: 500,
                    after: PostAction::None,
                }),
            )
            .unwrap();
        assert!(matches!(
            wait_settled,
            RpcResult::Wait { matched: true, .. }
        ));
        // expect_snapshot against snap1 must still succeed (not StaleRef from internal settle poll).
        let expect_ok = engine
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
                        mode: desktop_proto::ClickMode::Auto,
                        confirm: false,
                    }],
                    expect_snapshot: Some(snap1.snapshot_id.clone()),
                    ..ActParams::default()
                }),
            )
            .unwrap();
        assert!(matches!(expect_ok, RpcResult::Act(ref a) if a.completed == 1));

        // 2. WaitCondition::AnyOf tolerates NotFound in branch 0, matches branch 1, and uses branch 1's target.
        let any_notfound = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(desktop_proto::WaitParams {
                    condition: WaitCondition::AnyOf {
                        conditions: vec![
                            WaitCondition::Exists {
                                query: "Sign in".into(),
                                role: None,
                                app: Some("NoSuchBrowserApp".into()),
                            },
                            WaitCondition::Settled {
                                quiet_ms: 50,
                                app: Some("NoSuchBrowserApp".into()),
                                window_id: None,
                            },
                            WaitCondition::Exists {
                                query: "Save".into(),
                                role: Some("button".into()),
                                app: Some("Notes".into()),
                            },
                        ],
                    },
                    timeout_ms: 500,
                    after: PostAction::Diff,
                }),
            )
            .unwrap();
        match any_notfound {
            RpcResult::Wait {
                matched,
                detail,
                diff,
                ..
            } => {
                assert!(matched);
                assert!(detail.starts_with("any_of[2]:"), "got detail={detail}");
                let diff = diff.expect("after=diff must return diff for matched branch");
                assert_eq!(diff.app.name, "Notes");
            }
            other => panic!("expected Wait, got {other:?}"),
        }

        // 3. resolve_query_target retries when app returns NotFound instead of failing on poll 0.
        backend.state.lock().unwrap().ui_event_waits.clear();
        let retry_missing = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Query {
                            query: "New Note".into(),
                            role: None,
                            app: Some("NoSuchLaunchingApp".into()),
                            window_id: None,
                            timeout_ms: Some(30),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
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
        assert_eq!(retry_missing.error.unwrap().code, ErrorCode::NotFound);
        assert!(
            !backend.state.lock().unwrap().ui_event_waits.is_empty(),
            "resolve_query_target must retry on NotFound until timeout_ms expires"
        );

        // 4. dry_run Drag with dynamic missing query endpoints succeeds with `(dynamic)` plan.
        let dynamic_drag = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Drag {
                        from: Target::Query {
                            query: "Future Item A".into(),
                            role: None,
                            app: Some("Notes".into()),
                            window_id: None,
                            timeout_ms: None,
                        },
                        to: Target::Query {
                            query: "Future Item B".into(),
                            role: None,
                            app: Some("Notes".into()),
                            window_id: None,
                            timeout_ms: None,
                        },
                        modifiers: vec![],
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
        assert_eq!(dynamic_drag.completed, 1);
        assert!(dynamic_drag.error.is_none());
        assert!(dynamic_drag.steps[0].detail.contains("(dynamic)"));

        // 5. With confirm_apps=["Notes"]:
        //    - dry_run on Click(Target::Query) NEVER triggers blocking confirm_dialog.
        //    - confirmed Click(Target::Query) prompts once via non-blocking pill (0 blocking confirm_dialog_calls).
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    confirm_apps: vec!["Notes".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let before_dialogs = backend.state.lock().unwrap().confirm_dialog_calls;
        let dry_confirm = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Query {
                            query: "Save".into(),
                            role: Some("button".into()),
                            app: Some("Notes".into()),
                            window_id: None,
                            timeout_ms: None,
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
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
        assert_eq!(dry_confirm.completed, 1);
        assert_eq!(
            backend.state.lock().unwrap().confirm_dialog_calls,
            before_dialogs,
            "dry_run must never trigger a blocking confirm_dialog"
        );

        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Allow);
        let run_confirm = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Query {
                            query: "Save".into(),
                            role: Some("button".into()),
                            app: Some("Notes".into()),
                            window_id: None,
                            timeout_ms: None,
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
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
        assert_eq!(run_confirm.completed, 1);
        assert_eq!(
            backend.state.lock().unwrap().confirm_dialog_calls,
            before_dialogs,
            "already-confirmed query step must not pop a second blocking confirm_dialog"
        );
        assert_eq!(backend.state.lock().unwrap().confirm_step_calls.len(), 1);

        // 6. With deny_apps=["Notes"], dry_run on Click(Target::Query) propagates PolicyDenied (never swallows).
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["Notes".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let denied_dry = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Query {
                            query: "Save".into(),
                            role: Some("button".into()),
                            app: None,
                            window_id: None,
                            timeout_ms: None,
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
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
        assert_eq!(denied_dry.completed, 0);
        assert_eq!(denied_dry.error.unwrap().code, ErrorCode::PolicyDenied);
    }

    #[test]
    fn post_action_diff_preserves_unchanged_refs_across_four_plus_diffs_and_query_batches() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.enable_lru_refs();
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // 1. Capture baseline s1: @e1 window, @e2 textfield "Secret", @e3 button "Save".
        let s1 = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        {
            RpcResult::Snapshot(s) => s,
            other => panic!("expected Snapshot, got {other:?}"),
        };
        assert_eq!(s1.snapshot_id, "s1");
        let save_ref = s1
            .root
            .children
            .iter()
            .find(|c| c.title.as_deref() == Some("Save"))
            .unwrap()
            .ref_id
            .clone();
        assert_eq!(save_ref, "@e3");

        // 2. Run 5 consecutive `after: "diff"` turns (strictly > 3-slot SnapshotRefLru capacity).
        //    Baseline s1 is evicted from the 3-slot LRU, yet unchanged `@e3` stays valid via aliasing!
        for turn in 0..5 {
            let res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![ActionStep::Key {
                            combo: "Return".into(),
                            repeat: 1,
                            confirm: false,
                        }],
                        after: PostAction::Diff,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert_eq!(res.completed, 1, "turn {turn} failed");
            let diff = res.diff.expect("after=diff must return SnapshotDiff");
            assert!(diff.added.is_empty());
            assert!(diff.changed.is_empty());
            assert!(diff.removed.is_empty());
            assert_eq!(diff.unchanged_count, 3);
        }

        // Verify s1 itself aged out of the 3-slot LRU, yet bare `@e3` STILL resolves and clicks!
        assert_eq!(
            backend.resolve_ref("s1:@e3").unwrap_err().code,
            ErrorCode::StaleRef,
            "s1 must have been evicted from the 3-slot LRU"
        );
        let click_unchanged = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: save_ref.clone(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(click_unchanged.completed, 1);
        assert!(click_unchanged.error.is_none());

        // 3. Mixed batch with 2 Target::Query steps + after: "diff" (pushes 3 new LRU slots in 1 call)
        //    must STILL carry forward unchanged `@e3` so a subsequent `click(ref: "@e3")` succeeds.
        let mixed = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::SetText {
                            ref_id: None,
                            query: Some("Secret".into()),
                            role: Some("textfield".into()),
                            app: None,
                            window_id: None,
                            timeout_ms: Some(500),
                            text: "mixed-query".into(),
                            replace: true,
                            submit: false,
                            method: desktop_proto::TextMethod::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Query {
                                query: "Save".into(),
                                role: Some("button".into()),
                                app: None,
                                window_id: None,
                                timeout_ms: Some(500),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: vec![],
                            mode: desktop_proto::ClickMode::Auto,
                            confirm: false,
                        },
                    ],
                    after: PostAction::Diff,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(mixed.completed, 2);
        assert!(mixed.diff.is_some());

        let click_after_mixed = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref { ref_id: save_ref },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::None,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(click_after_mixed.completed, 1);
        assert!(click_after_mixed.error.is_none());
    }

    #[test]
    fn readonly_screenshot_succeeds_while_another_session_holds_lease_without_clobbering_state() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Client 1 starts an explicit scoped control session, takes a snapshot, and takes a
        // window screenshot (populating last_snapshot, last_shot, sticky_screenshot_target).
        let sid1 = match engine
            .handle(
                Some(1),
                None,
                Some("mcp@remote"),
                RpcMethod::SessionStart(SessionStartParams {
                    apps: Some(vec!["Notes".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            other => panic!("expected Session, got {other:?}"),
        };
        let snap1 = match engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("mcp@remote"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        {
            RpcResult::Snapshot(s) => *s,
            other => panic!("expected Snapshot, got {other:?}"),
        };
        let owner_shot = match engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("mcp@remote"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Screenshot(s) => *s,
            other => panic!("expected Screenshot, got {other:?}"),
        };

        // Snapshot engine state owned by Client 1 before Client 2 observes.
        let (orig_expires, orig_hash, orig_sticky, orig_last_snap_id) = {
            let st = engine.state.lock().unwrap();
            let lease = st.phase.active_lease().expect("client 1 lease active");
            (
                lease.info.expires_at,
                st.last_shot_hash.clone(),
                lease.sticky_screenshot_target.clone(),
                st.last_snapshot_id.clone(),
            )
        };
        assert_eq!(orig_hash.as_deref(), Some(owner_shot.hash.as_str()));
        assert_eq!(orig_sticky, Some(ActPostTarget::Window(101)));
        assert_eq!(
            orig_last_snap_id.as_deref(),
            Some(snap1.snapshot_id.as_str())
        );

        clock.advance(Duration::seconds(5));

        // 1. Client 2 takes a non-foreground RPC screenshot (default FocusMode::Auto) of Display
        //    and a binary screenshot of Window(101) while Client 1 holds the exclusive lease.
        let shared_rpc = match engine
            .handle(
                Some(2),
                None,
                Some("cli@remote"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    focus_mode: FocusMode::Auto,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Screenshot(s) => *s,
            other => panic!("expected Screenshot, got {other:?}"),
        };
        assert!(shared_rpc.data_base64.is_some());

        let (shared_bin_meta, shared_bin_bytes) = engine
            .capture_screenshot_binary(
                Some(2),
                None,
                Some("cli@remote"),
                &ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    focus_mode: FocusMode::Auto,
                    annotate: true,
                    ..ScreenshotParams::default()
                },
            )
            .unwrap();
        assert!(shared_bin_bytes.is_some());
        assert!(!shared_bin_meta.annotated_refs.is_empty());

        // Client 1's lease, expires_at, sticky_screenshot_target, last_shot_hash, shots_by_display,
        // and last_snapshot_id must remain completely untouched by Client 2's read-only captures.
        {
            let st = engine.state.lock().unwrap();
            let lease = st
                .phase
                .active_lease()
                .expect("client 1 lease still active");
            assert_eq!(lease.info.session_id, sid1);
            assert_eq!(lease.client_id, Some(1));
            assert_eq!(lease.access, SessionAccess::Control);
            assert_eq!(lease.info.expires_at, orig_expires);
            assert_eq!(lease.sticky_screenshot_target, orig_sticky);
            assert_eq!(st.last_shot_hash, orig_hash);
            assert_eq!(st.last_snapshot_id, orig_last_snap_id);
            assert!(
                st.shots_by_display.is_empty(),
                "shared observer display screenshot must not overwrite owner's shots_by_display"
            );
        }

        // Client 2 disconnecting must not release Client 1's lease.
        engine.on_client_disconnect(2);
        assert_eq!(
            engine
                .state
                .lock()
                .unwrap()
                .phase
                .active_lease()
                .map(|l| l.info.session_id.as_str()),
            Some(sid1.as_str())
        );

        // 2. Client 2 requesting FocusMode::Foreground STILL fails with LeaseBusy (focus mutates).
        let fg_err = engine
            .handle(
                Some(2),
                None,
                Some("cli@remote"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    focus_mode: FocusMode::Foreground,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(fg_err.code, ErrorCode::LeaseBusy);

        // 3. Global deny_apps still blocks a shared observer screenshot targeting a denied app.
        engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("mcp@remote"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["Notes".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let denied_err = engine
            .capture_screenshot_binary(
                Some(2),
                None,
                Some("cli@remote"),
                &ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    ..ScreenshotParams::default()
                },
            )
            .unwrap_err();
        assert_eq!(denied_err.code, ErrorCode::PolicyDenied);

        // 4. PolicyMode::Confirm blocks an unconfirmed shared observer screenshot.
        engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("mcp@remote"),
                RpcMethod::PolicySet(PolicyConfig {
                    mode: PolicyMode::Confirm,
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let confirm_err = engine
            .handle(
                Some(2),
                None,
                Some("cli@remote"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(confirm_err.code, ErrorCode::PolicyDenied);

        // 5. Explicit user stop puts engine into Cooldown and blocks screenshots until cooldown ends.
        engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("mcp@remote"),
                RpcMethod::PolicySet(PolicyConfig::default()),
            )
            .unwrap();
        assert!(engine.trigger_stop(Some("user")));
        let stop_err = engine
            .handle(
                Some(2),
                None,
                Some("cli@remote"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(stop_err.code, ErrorCode::StoppedByUser);

        // 6. After Client 2 supersedes Client 1's stopped session via explicit session_start,
        //    Client 1 passing its superseded stopped session_id MUST still get StoppedByUser
        //    (not ReadOnlyShared).
        let sid2 = match engine
            .handle(
                Some(2),
                None,
                Some("mcp-2"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            other => panic!("expected Session, got {other:?}"),
        };
        let stale_stopped = engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("mcp@remote"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(stale_stopped.code, ErrorCode::StoppedByUser);

        // 7. Shared observer screenshots must NOT populate st.frame_ring so they cannot serve
        //    stale pre-action frames to the active lease owner.
        let captures_before_shared = backend.state.lock().unwrap().capture_calls.len();
        engine
            .handle(
                Some(3),
                None,
                Some("cli-observer"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.len(),
            captures_before_shared + 1
        );
        // Immediate owner screenshot on the same target (0 ms elapsed) must capture fresh rather
        // than hitting an observer-recorded frame_ring entry.
        engine
            .handle(
                Some(2),
                Some(&sid2),
                Some("mcp-2"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.len(),
            captures_before_shared + 2,
            "shared observer must not record into owner's frame_ring"
        );

        // 8. Shared observer opt-in confirm_apps & ScreenshotTarget::App policy enforcement:
        //    - App target in confirm_apps prompts once (deduplicated with annotate=true) when allowed.
        //    - Denying confirm_dialog returns PolicyDenied.
        //    - Display target with annotate=true propagates PolicyDenied when focused app is in
        //      deny_apps or confirm_apps (denied) instead of swallowing it and returning pixels.
        engine
            .handle(
                Some(2),
                Some(&sid2),
                Some("mcp-2"),
                RpcMethod::PolicySet(PolicyConfig {
                    confirm_apps: vec!["Notes".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        backend.state.lock().unwrap().confirm_dialog_calls = 0;
        backend.state.lock().unwrap().confirm_result = true;
        let confirmed_app_shot = engine
            .handle(
                Some(3),
                None,
                Some("cli-observer"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::App {
                        app: "Notes".into(),
                    },
                    annotate: true,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();
        assert!(matches!(confirmed_app_shot, RpcResult::Screenshot(_)));
        assert_eq!(
            backend.state.lock().unwrap().confirm_dialog_calls,
            1,
            "confirm_apps on annotated shared App screenshot must prompt exactly once"
        );

        // Denying confirm_dialog rejects App target with PolicyDenied.
        backend.state.lock().unwrap().confirm_result = false;
        let denied_app_confirm = engine
            .handle(
                Some(3),
                None,
                Some("cli-observer"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::App {
                        app: "Notes".into(),
                    },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(denied_app_confirm.code, ErrorCode::PolicyDenied);

        // Display target with annotate=true propagates PolicyDenied when confirm_dialog is denied
        // (and runs policy check before capturing pixels).
        let captures_before_deny = backend.state.lock().unwrap().capture_calls.len();
        let denied_display_annotate = engine
            .handle(
                Some(3),
                None,
                Some("cli-observer"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    annotate: true,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(denied_display_annotate.code, ErrorCode::PolicyDenied);
        assert_eq!(
            backend.state.lock().unwrap().capture_calls.len(),
            captures_before_deny,
            "PolicyDenied on annotated shared Display screenshot must abort before capturing pixels"
        );

        // Display target with annotate=true propagates PolicyDenied when focused app is in deny_apps.
        engine
            .handle(
                Some(2),
                Some(&sid2),
                Some("mcp-2"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["Notes".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        let denied_display_deny_apps = engine
            .handle(
                Some(3),
                None,
                Some("cli-observer"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    annotate: true,
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(denied_display_deny_apps.code, ErrorCode::PolicyDenied);
    }

    #[test]
    fn secret_prompt_save_decline_expiry_no_audit_and_no_lease() {
        use desktop_proto::{SecretFieldSpec, SecretPromptStatus, SecretValues};
        use tempfile::TempDir;

        use crate::clock::MockClock;
        use crate::mock::{MockBackend, MockSecretPromptOutcome};

        let tmp = TempDir::new().unwrap();
        let backend = Arc::new(MockBackend::new());
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let audit_path = tmp.path().join("events.jsonl");
        let engine = DesktopEngine::new(
            Arc::clone(&backend) as Arc<dyn PlatformBackend>,
            Arc::clone(&clock) as Arc<dyn Clock>,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        // Client 1 holds an exclusive desktop control lease.
        let lease_res = engine
            .handle(
                Some(1),
                None,
                Some("holder"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap();
        assert!(matches!(lease_res, RpcResult::Session { .. }));

        // Client 2 calls request_secret_prompt while Client 1 holds the lease: must succeed without LeaseBusy.
        let mut expected = SecretValues::new();
        expected.insert("token".into(), "top-secret-token-42".into());
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::Save(expected));

        let saved = engine
            .handle(
                Some(2),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "sec-1".into(),
                    label: "Staging API Token".into(),
                    reason: "Deploy release artifact".into(),
                    fields: vec![SecretFieldSpec {
                        name: "token".into(),
                        label: "Token".into(),
                        optional: false,
                    }],
                    url: Some("https://example.com/tokens".into()),
                    agent_id: "antigravity:t3-1".into(),
                    expires_at: clock.now() + chrono::Duration::seconds(300),
                }),
            )
            .unwrap();
        match saved {
            RpcResult::SecretPrompt(res) => {
                assert_eq!(res.request_id, "sec-1");
                assert_eq!(res.status, SecretPromptStatus::Saved);
                assert_eq!(
                    res.values.as_ref().and_then(|v| v.get("token")),
                    Some("top-secret-token-42")
                );
            }
            other => panic!("expected SecretPrompt, got {other:?}"),
        }

        // Audit log must never contain secret bytes.
        if audit_path.exists() {
            let log_text = std::fs::read_to_string(&audit_path).unwrap();
            assert!(!log_text.contains("top-secret-token-42"));
            assert!(!log_text.contains("sec-1"));
        }

        // Already-expired prompt returns TimedOut immediately without invoking backend.
        let calls_before = backend.state.lock().unwrap().secret_prompt_requests.len();
        let expired = engine
            .handle(
                Some(2),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "sec-expired".into(),
                    label: "Expired".into(),
                    reason: "Already past expires_at".into(),
                    fields: vec![],
                    url: None,
                    agent_id: "antigravity:t3-1".into(),
                    expires_at: clock.now() - chrono::Duration::seconds(1),
                }),
            )
            .unwrap();
        match expired {
            RpcResult::SecretPrompt(res) => {
                assert_eq!(res.status, SecretPromptStatus::TimedOut);
                assert!(res.values.is_none());
            }
            other => panic!("expected TimedOut, got {other:?}"),
        }
        assert_eq!(
            backend.state.lock().unwrap().secret_prompt_requests.len(),
            calls_before
        );

        // Excessive TTL (> 24h + 5m) is rejected with InvalidInput.
        let too_far = engine
            .handle(
                Some(2),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "sec-far".into(),
                    label: "Too far".into(),
                    reason: "Far future".into(),
                    fields: vec![],
                    url: None,
                    agent_id: "antigravity:t3-1".into(),
                    expires_at: clock.now() + chrono::Duration::hours(48),
                }),
            )
            .unwrap_err();
        assert_eq!(too_far.code, ErrorCode::InvalidInput);

        // Decline path returns Declined with values omitted.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::Decline);
        let declined = engine
            .handle(
                Some(2),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "sec-declined".into(),
                    label: "Password".into(),
                    reason: "User declines".into(),
                    fields: vec![],
                    url: None,
                    agent_id: "antigravity:t3-1".into(),
                    expires_at: clock.now() + chrono::Duration::seconds(60),
                }),
            )
            .unwrap();
        match declined {
            RpcResult::SecretPrompt(res) => {
                assert_eq!(res.status, SecretPromptStatus::Declined);
                assert!(res.values.is_none());
            }
            other => panic!("expected Declined, got {other:?}"),
        }
    }

    #[test]
    fn secret_prompt_cancel_duplicate_queued_and_disconnect() {
        use desktop_proto::SecretPromptStatus;
        use tempfile::TempDir;

        use crate::clock::SystemClock;
        use crate::mock::{MockBackend, MockSecretPromptOutcome};

        let tmp = TempDir::new().unwrap();
        let backend = Arc::new(MockBackend::new());
        let engine = Arc::new(DesktopEngine::new(
            Arc::clone(&backend) as Arc<dyn PlatformBackend>,
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));

        // Cancelling an unknown ID returns cancelled: false.
        let unknown = engine
            .handle(
                Some(9),
                None,
                Some("agent-board"),
                RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
                    request_id: "nonexistent".into(),
                }),
            )
            .unwrap();
        assert_eq!(
            unknown,
            RpcResult::SecretPromptCancelled {
                request_id: "nonexistent".into(),
                cancelled: false,
            }
        );

        // Start a blocking secret prompt on thread 1.
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::WaitUntilCancelled);
        let eng1 = Arc::clone(&engine);
        let h1 = std::thread::spawn(move || {
            eng1.handle(
                Some(10),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "sec-live".into(),
                    label: "Sudo".into(),
                    reason: "Update plist".into(),
                    fields: vec![],
                    url: None,
                    agent_id: "antigravity:t3-10".into(),
                    expires_at: chrono::Utc::now() + chrono::Duration::seconds(60),
                }),
            )
        });

        // Wait until backend received sec-live.
        for _ in 0..100 {
            if backend.state.lock().unwrap().secret_prompt_requests.len() == 1 {
                break;
            }
            std::thread::sleep(StdDuration::from_millis(5));
        }
        assert_eq!(
            backend.state.lock().unwrap().secret_prompt_requests.len(),
            1
        );

        // Duplicate active request_id is rejected immediately.
        let dup = engine
            .handle(
                Some(11),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "sec-live".into(),
                    label: "Dup".into(),
                    reason: "Dup".into(),
                    fields: vec![],
                    url: None,
                    agent_id: "antigravity:t3-11".into(),
                    expires_at: chrono::Utc::now() + chrono::Duration::seconds(60),
                }),
            )
            .unwrap_err();
        assert_eq!(dup.code, ErrorCode::InvalidInput);

        // Queue a second prompt sec-queued on client 12, then disconnect client 12 while queued.
        let eng2 = Arc::clone(&engine);
        let h2 = std::thread::spawn(move || {
            eng2.handle(
                Some(12),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(RequestSecretPromptParams {
                    request_id: "sec-queued".into(),
                    label: "Queued".into(),
                    reason: "Queued behind sec-live".into(),
                    fields: vec![],
                    url: None,
                    agent_id: "antigravity:t3-12".into(),
                    expires_at: chrono::Utc::now() + chrono::Duration::seconds(60),
                }),
            )
        });

        for _ in 0..100 {
            let queued = engine
                .secret_prompts
                .lock()
                .unwrap()
                .active
                .contains_key("sec-queued");
            if queued {
                break;
            }
            std::thread::sleep(StdDuration::from_millis(5));
        }

        // Disconnecting client 12 cancels sec-queued immediately without unblocking sec-live.
        engine.on_client_disconnect(12);
        let res2 = h2.join().unwrap().unwrap();
        match res2 {
            RpcResult::SecretPrompt(r) => {
                assert_eq!(r.request_id, "sec-queued");
                assert_eq!(r.status, SecretPromptStatus::Cancelled);
            }
            other => panic!("expected Cancelled for queued prompt, got {other:?}"),
        }

        // Remote cancel_secret_prompt cancels sec-live immediately.
        let cancel_res = engine
            .handle(
                Some(13),
                None,
                Some("agent-board"),
                RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
                    request_id: "sec-live".into(),
                }),
            )
            .unwrap();
        assert_eq!(
            cancel_res,
            RpcResult::SecretPromptCancelled {
                request_id: "sec-live".into(),
                cancelled: true,
            }
        );

        let res1 = h1.join().unwrap().unwrap();
        match res1 {
            RpcResult::SecretPrompt(r) => {
                assert_eq!(r.request_id, "sec-live");
                assert_eq!(r.status, SecretPromptStatus::Cancelled);
                assert!(r.values.is_none());
            }
            other => panic!("expected Cancelled for live prompt, got {other:?}"),
        }
    }

    #[test]
    fn secret_prompt_rejects_when_screen_locked_before_queueing_and_while_queued() {
        use desktop_proto::SecretPromptStatus;
        use tempfile::TempDir;

        use crate::clock::SystemClock;
        use crate::mock::{MockBackend, MockSecretPromptOutcome};

        let tmp = TempDir::new().unwrap();
        let backend = Arc::new(MockBackend::new());
        let engine = Arc::new(DesktopEngine::new(
            Arc::clone(&backend) as Arc<dyn PlatformBackend>,
            Arc::new(SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        ));

        let make_params = |id: &str| RequestSecretPromptParams {
            request_id: id.into(),
            label: "API Token".into(),
            reason: "Authenticate remote task".into(),
            fields: vec![],
            url: None,
            agent_id: "antigravity:t3-1".into(),
            expires_at: chrono::Utc::now() + chrono::Duration::seconds(60),
        };

        // 1. Screen already locked: both handle() and handle_request_secret_prompt_with_cancel()
        //    fail fast with ErrorCode::ScreenLocked without invoking backend.prompt_secret().
        backend.state.lock().unwrap().screen_state = Some(ScreenState::ScreenLocked);

        let err = engine
            .handle(
                Some(1),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(make_params("sec-locked-1")),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::ScreenLocked);
        assert!(err.next.is_some());

        let err_with_cancel = engine
            .handle_request_secret_prompt_with_cancel(
                Some(1),
                make_params("sec-locked-2"),
                Arc::new(SecretPromptCancel::new()),
            )
            .unwrap_err();
        assert_eq!(err_with_cancel.code, ErrorCode::ScreenLocked);
        assert!(err_with_cancel.next.is_some());

        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .secret_prompt_requests
                .is_empty(),
            "prompt_secret must not be called when screen is locked"
        );
        {
            let coord = engine.secret_prompts.lock().unwrap();
            assert!(coord.active.is_empty());
            assert!(coord.queue.is_empty());
        }

        // 2. Screen locks while a second request is waiting in the queue: once the first prompt
        //    finishes, the queued prompt must fail with ScreenLocked without calling prompt_secret.
        backend.state.lock().unwrap().screen_state = Some(ScreenState::Unlocked);
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::WaitUntilCancelled);

        let eng1 = Arc::clone(&engine);
        let params1 = make_params("sec-first");
        let h1 = std::thread::spawn(move || {
            eng1.handle(
                Some(10),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(params1),
            )
        });

        for _ in 0..100 {
            if backend.state.lock().unwrap().secret_prompt_requests.len() == 1 {
                break;
            }
            std::thread::sleep(StdDuration::from_millis(5));
        }
        assert_eq!(
            backend.state.lock().unwrap().secret_prompt_requests.len(),
            1
        );

        let eng2 = Arc::clone(&engine);
        let params2 = make_params("sec-queued-lock");
        let h2 = std::thread::spawn(move || {
            eng2.handle(
                Some(11),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(params2),
            )
        });

        for _ in 0..100 {
            if engine
                .secret_prompts
                .lock()
                .unwrap()
                .active
                .contains_key("sec-queued-lock")
            {
                break;
            }
            std::thread::sleep(StdDuration::from_millis(5));
        }
        assert!(
            engine
                .secret_prompts
                .lock()
                .unwrap()
                .active
                .contains_key("sec-queued-lock")
        );

        // Lock screen while sec-queued-lock is waiting behind sec-first, then cancel sec-first.
        backend.state.lock().unwrap().screen_state = Some(ScreenState::ScreenLocked);
        let cancel_res = engine
            .handle(
                Some(12),
                None,
                Some("agent-board"),
                RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
                    request_id: "sec-first".into(),
                }),
            )
            .unwrap();
        assert_eq!(
            cancel_res,
            RpcResult::SecretPromptCancelled {
                request_id: "sec-first".into(),
                cancelled: true,
            }
        );

        let res1 = h1.join().unwrap().unwrap();
        assert!(matches!(
            res1,
            RpcResult::SecretPrompt(ref r) if r.status == SecretPromptStatus::Cancelled
        ));

        let err2 = h2.join().unwrap().unwrap_err();
        assert_eq!(err2.code, ErrorCode::ScreenLocked);
        assert_eq!(
            backend.state.lock().unwrap().secret_prompt_requests.len(),
            1,
            "queued prompt must not invoke backend.prompt_secret after screen locks"
        );
        {
            let coord = engine.secret_prompts.lock().unwrap();
            assert!(coord.active.is_empty());
            assert!(coord.queue.is_empty());
        }

        // 3. DisplayAsleep (unlocked session) is not rejected as ScreenLocked.
        backend.state.lock().unwrap().screen_state = Some(ScreenState::DisplayAsleep);
        backend
            .state
            .lock()
            .unwrap()
            .scripted_secret_outcomes
            .push_back(MockSecretPromptOutcome::Decline);
        let asleep_res = engine
            .handle(
                Some(13),
                None,
                Some("agent-board"),
                RpcMethod::RequestSecretPrompt(make_params("sec-asleep")),
            )
            .unwrap();
        assert!(matches!(
            asleep_res,
            RpcResult::SecretPrompt(ref r) if r.status == SecretPromptStatus::Declined
        ));
        assert_eq!(
            backend.state.lock().unwrap().secret_prompt_requests.len(),
            2
        );
    }

    #[test]
    fn wait_gone_ref_id_matches_stale_ref_and_not_found_and_propagates_other_errors() {
        use desktop_proto::WaitParams;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let wait_gone = |timeout_ms: u64| {
            engine.handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::Gone {
                        ref_id: Some("@e3".into()),
                        query: None,
                        app: None,
                    },
                    timeout_ms,
                    after: PostAction::None,
                }),
            )
        };

        // 0. While resolve_ref succeeds, Gone does not match and times out.
        match wait_gone(15).unwrap() {
            RpcResult::Wait { matched, .. } => assert!(!matched),
            other => panic!("expected Wait, got {other:?}"),
        }

        // 1. StaleRef and NotFound both satisfy WaitCondition::Gone.
        for (code, msg) in [
            (ErrorCode::StaleRef, "@e3 is no longer present"),
            (ErrorCode::NotFound, "element @e3 not found"),
        ] {
            backend.state.lock().unwrap().resolve_ref_error = Some(RpcError::new(code, msg));
            match wait_gone(500).unwrap() {
                RpcResult::Wait {
                    matched, detail, ..
                } => {
                    assert!(matched, "{code:?} should satisfy WaitCondition::Gone");
                    assert_eq!(detail, "@e3 is gone");
                }
                other => panic!("expected Wait for {code:?}, got {other:?}"),
            }
        }

        // 2. Non-gone errors (Timeout, BackendError, PermissionDenied) must propagate.
        for (code, msg) in [
            (ErrorCode::Timeout, "AT-SPI resolve_ref timed out"),
            (ErrorCode::BackendError, "D-Bus connection lost"),
            (
                ErrorCode::PermissionDenied,
                "Accessibility permission revoked",
            ),
        ] {
            backend.state.lock().unwrap().resolve_ref_error = Some(RpcError::new(code, msg));
            let err = wait_gone(500).unwrap_err();
            assert_eq!(
                err.code, code,
                "{code:?} must propagate from WaitCondition::Gone"
            );
            assert_eq!(err.message, msg);
        }

        // 3. AnyOf wrapping Gone { ref_id } must also propagate Timeout instead of matching.
        backend.state.lock().unwrap().resolve_ref_error =
            Some(RpcError::new(ErrorCode::Timeout, "hung app"));
        let err = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Wait(WaitParams {
                    condition: WaitCondition::AnyOf {
                        conditions: vec![
                            WaitCondition::Gone {
                                ref_id: Some("@e3".into()),
                                query: None,
                                app: None,
                            },
                            WaitCondition::Exists {
                                query: "Save".into(),
                                role: Some("button".into()),
                                app: Some("Notes".into()),
                            },
                        ],
                    },
                    timeout_ms: 500,
                    after: PostAction::None,
                }),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert_eq!(err.message, "hung app");
    }

    #[test]
    fn focus_window_enforces_policy_before_focus_and_discards_guard_only_on_success() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let denied_window = desktop_proto::WindowInfo {
            id: 202,
            title: "Vault".into(),
            app: AppInfo {
                name: "1Password".into(),
                bundle_id: Some("com.1password.1password".into()),
                pid: Some(2020),
                path: Some("/Applications/1Password.app".into()),
                running: true,
            },
            bounds: Rect {
                x: 200.0,
                y: 120.0,
                width: 700.0,
                height: 500.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: false,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };
        let other_allowed_window = desktop_proto::WindowInfo {
            id: 203,
            title: "Calculator".into(),
            app: AppInfo {
                name: "Calculator".into(),
                bundle_id: Some("com.apple.calculator".into()),
                pid: Some(2030),
                path: Some("/System/Applications/Calculator.app".into()),
                running: true,
            },
            bounds: Rect {
                x: 240.0,
                y: 140.0,
                width: 400.0,
                height: 480.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: false,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .extend([denied_window, other_allowed_window]);

        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["1Password".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();

        let click_ref_step = || ActionStep::Click {
            target: Target::Ref {
                ref_id: "@e3".into(),
            },
            button: MouseButton::Left,
            count: 1,
            modifiers: vec![],
            mode: desktop_proto::ClickMode::Auto,
            confirm: false,
        };

        // Start a session scoped to Notes only (covers both deny_apps and out-of-scope checks).
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("focus policy test".into()),
                    apps: Some(vec!["Notes".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();

        // 1. Denied FocusWindow returns PolicyDenied with zero focus_window backend calls and
        //    does NOT discard batch focus restore from the preceding Auto-mode step.
        let denied_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        click_ref_step(),
                        ActionStep::FocusWindow {
                            window_id: 202,
                            confirm: false,
                        },
                    ],
                    focus_mode: FocusMode::Auto,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(denied_res.completed, 1);
        assert_eq!(
            denied_res.error.as_ref().map(|e| e.code),
            Some(ErrorCode::PolicyDenied)
        );
        {
            let st = backend.state.lock().unwrap();
            assert!(
                !st.actions_log
                    .iter()
                    .any(|entry| entry.starts_with("focus:")),
                "denied FocusWindow must not invoke backend.focus_window: {:?}",
                st.actions_log
            );
            assert_eq!(st.batch_discard_count, 0);
            assert_eq!(st.batch_drop_count, 1);
        }

        // 2. Out-of-scope FocusWindow (Calculator outside session_start(apps=["Notes"])) returns
        //    PolicyDenied with zero focus_window backend calls and preserves batch restore.
        let oos_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        click_ref_step(),
                        ActionStep::FocusWindow {
                            window_id: 203,
                            confirm: false,
                        },
                    ],
                    focus_mode: FocusMode::Auto,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(oos_res.completed, 1);
        assert_eq!(
            oos_res.error.as_ref().map(|e| e.code),
            Some(ErrorCode::PolicyDenied)
        );
        {
            let st = backend.state.lock().unwrap();
            assert!(
                !st.actions_log
                    .iter()
                    .any(|entry| entry.starts_with("focus:")),
                "out-of-scope FocusWindow must not invoke backend.focus_window: {:?}",
                st.actions_log
            );
            assert_eq!(st.batch_discard_count, 0);
            assert_eq!(st.batch_drop_count, 2);
        }

        // 3. Missing FocusWindow returns NotFound with zero focus_window backend calls and
        //    preserves batch restore.
        let missing_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        click_ref_step(),
                        ActionStep::FocusWindow {
                            window_id: 9999,
                            confirm: false,
                        },
                    ],
                    focus_mode: FocusMode::Auto,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(missing_res.completed, 1);
        assert_eq!(
            missing_res.error.as_ref().map(|e| e.code),
            Some(ErrorCode::NotFound)
        );
        {
            let st = backend.state.lock().unwrap();
            assert!(
                !st.actions_log
                    .iter()
                    .any(|entry| entry.starts_with("focus:")),
                "missing FocusWindow must not invoke backend.focus_window: {:?}",
                st.actions_log
            );
            assert_eq!(st.batch_discard_count, 0);
            assert_eq!(st.batch_drop_count, 3);
        }

        // 4. Failed foreground OpenApp (denied) also preserves batch restore.
        let denied_open_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        click_ref_step(),
                        ActionStep::OpenApp {
                            app: "1Password".into(),
                            confirm: false,
                        },
                    ],
                    focus_mode: FocusMode::Foreground,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(denied_open_res.completed, 1);
        assert_eq!(
            denied_open_res.error.as_ref().map(|e| e.code),
            Some(ErrorCode::PolicyDenied)
        );
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.batch_discard_count, 0);
            assert_eq!(st.batch_drop_count, 4);
        }

        // 5. Successful FocusWindow on an allowed, in-scope window invokes backend.focus_window
        //    and discards pending batch restore so dropping the guard does not yank focus back.
        let ok_res = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        click_ref_step(),
                        ActionStep::FocusWindow {
                            window_id: 101,
                            confirm: false,
                        },
                    ],
                    focus_mode: FocusMode::Auto,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(act) => act,
            other => panic!("expected Act result, got {other:?}"),
        };
        assert_eq!(ok_res.completed, 2);
        assert!(ok_res.error.is_none());
        {
            let st = backend.state.lock().unwrap();
            assert!(
                st.actions_log.iter().any(|entry| entry == "focus:101"),
                "allowed FocusWindow should invoke backend.focus_window: {:?}",
                st.actions_log
            );
            assert_eq!(st.batch_discard_count, 1);
            assert_eq!(st.batch_drop_count, 5);
        }
    }

    #[test]
    fn hover_and_drag_enforce_deny_and_scope_policy_on_ref_owners() {
        use std::collections::HashMap;

        use desktop_proto::ElementAction;

        use crate::backend::ResolvedRef;

        let notes_app = AppInfo {
            name: "Notes".into(),
            bundle_id: Some("com.apple.Notes".into()),
            pid: Some(100),
            path: Some("/System/Applications/Notes.app".into()),
            running: true,
        };
        let denied_app = AppInfo {
            name: "1Password".into(),
            bundle_id: Some("com.1password.1password".into()),
            pid: Some(200),
            path: Some("/Applications/1Password.app".into()),
            running: true,
        };
        let mail_app = AppInfo {
            name: "Mail".into(),
            bundle_id: Some("com.apple.mail".into()),
            pid: Some(300),
            path: Some("/System/Applications/Mail.app".into()),
            running: true,
        };

        let make_refs = || {
            let mut refs = HashMap::new();
            refs.insert(
                "@e1".to_string(),
                ResolvedRef {
                    ref_id: "@e1".into(),
                    app: notes_app.clone(),
                    window_id: Some(101),
                    bounds: Some(Rect {
                        x: 100.0,
                        y: 100.0,
                        width: 80.0,
                        height: 28.0,
                    }),
                    actions: vec![ElementAction::Press],
                },
            );
            refs.insert(
                "@e2".to_string(),
                ResolvedRef {
                    ref_id: "@e2".into(),
                    app: denied_app.clone(),
                    window_id: Some(202),
                    bounds: Some(Rect {
                        x: 200.0,
                        y: 200.0,
                        width: 80.0,
                        height: 28.0,
                    }),
                    actions: vec![ElementAction::Press],
                },
            );
            refs.insert(
                "@e3".to_string(),
                ResolvedRef {
                    ref_id: "@e3".into(),
                    app: mail_app.clone(),
                    window_id: Some(303),
                    bounds: Some(Rect {
                        x: 300.0,
                        y: 300.0,
                        width: 80.0,
                        height: 28.0,
                    }),
                    actions: vec![ElementAction::Press],
                },
            );
            refs.insert(
                "@e4".to_string(),
                ResolvedRef {
                    ref_id: "@e4".into(),
                    app: denied_app.clone(),
                    window_id: Some(202),
                    bounds: None,
                    actions: vec![ElementAction::Press],
                },
            );
            refs
        };

        for (label, point_app) in [
            ("app_at_point=None", None),
            ("app_at_point=allowed(Notes)", Some(notes_app.clone())),
        ] {
            // 1. deny_apps policy enforced on Target::Ref owners for Hover and Drag (from & to).
            let clock = Arc::new(MockClock::new(chrono::Utc::now()));
            let backend = Arc::new(MockBackend::with_clock(clock.clone()));
            backend.enable_lru_refs();
            backend
                .state
                .lock()
                .unwrap()
                .lru_refs
                .as_mut()
                .unwrap()
                .insert("snap-1", make_refs());
            backend.state.lock().unwrap().app_at_point_override = Some(point_app.clone());

            let tmp = TempDir::new().unwrap();
            let policy_store = PolicyStore::new(tmp.path().join("policy.toml"));
            policy_store
                .save(&PolicyConfig {
                    mode: PolicyMode::Open,
                    deny_apps: vec!["1Password".into()],
                    ..PolicyConfig::default()
                })
                .unwrap();
            let engine = DesktopEngine::new(
                backend.clone(),
                clock,
                policy_store,
                AuditLog::new(tmp.path()),
            );

            let run_act = |steps: Vec<ActionStep>, dry_run: bool| match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps,
                        dry_run,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };

            let denied_cases: Vec<(&str, ActionStep)> = vec![
                (
                    "hover denied ref",
                    ActionStep::Hover {
                        target: Target::Ref {
                            ref_id: "@e2".into(),
                        },
                        confirm: false,
                    },
                ),
                (
                    "hover denied ref without bounds",
                    ActionStep::Hover {
                        target: Target::Ref {
                            ref_id: "@e4".into(),
                        },
                        confirm: false,
                    },
                ),
                (
                    "drag from denied ref to allowed ref",
                    ActionStep::Drag {
                        from: Target::Ref {
                            ref_id: "@e2".into(),
                        },
                        to: Target::Ref {
                            ref_id: "@e1".into(),
                        },
                        modifiers: vec![],
                        confirm: false,
                    },
                ),
                (
                    "drag from allowed ref to denied ref",
                    ActionStep::Drag {
                        from: Target::Ref {
                            ref_id: "@e1".into(),
                        },
                        to: Target::Ref {
                            ref_id: "@e2".into(),
                        },
                        modifiers: vec![],
                        confirm: false,
                    },
                ),
                (
                    "drag from denied ref without bounds to allowed ref",
                    ActionStep::Drag {
                        from: Target::Ref {
                            ref_id: "@e4".into(),
                        },
                        to: Target::Ref {
                            ref_id: "@e1".into(),
                        },
                        modifiers: vec![],
                        confirm: false,
                    },
                ),
                (
                    "drag from allowed ref to denied ref without bounds",
                    ActionStep::Drag {
                        from: Target::Ref {
                            ref_id: "@e1".into(),
                        },
                        to: Target::Ref {
                            ref_id: "@e4".into(),
                        },
                        modifiers: vec![],
                        confirm: false,
                    },
                ),
            ];

            for (case_name, step) in denied_cases {
                for dry_run in [true, false] {
                    let res = run_act(vec![step.clone()], dry_run);
                    assert_eq!(
                        res.completed, 0,
                        "{label} / {case_name} (dry_run={dry_run}) must not complete"
                    );
                    assert_eq!(
                        res.error.as_ref().map(|e| e.code),
                        Some(ErrorCode::PolicyDenied),
                        "{label} / {case_name} (dry_run={dry_run}) must fail with PolicyDenied"
                    );
                }
            }
            {
                let st = backend.state.lock().unwrap();
                assert!(
                    st.hover_calls.is_empty(),
                    "{label}: denied hover must make zero hover_point calls"
                );
                assert!(
                    st.drag_calls.is_empty(),
                    "{label}: denied drag must make zero drag calls"
                );
            }

            // 2. session_start(apps=["Notes"]) rejects out-of-scope Mail ref (@e3) on Hover & Drag.
            let clock = Arc::new(MockClock::new(chrono::Utc::now()));
            let backend = Arc::new(MockBackend::with_clock(clock.clone()));
            backend.enable_lru_refs();
            backend
                .state
                .lock()
                .unwrap()
                .lru_refs
                .as_mut()
                .unwrap()
                .insert("snap-1", make_refs());
            backend.state.lock().unwrap().app_at_point_override = Some(point_app.clone());

            let tmp = TempDir::new().unwrap();
            let engine = DesktopEngine::new(
                backend.clone(),
                clock,
                PolicyStore::new(tmp.path().join("policy.toml")),
                AuditLog::new(tmp.path()),
            );

            let sid = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::SessionStart(SessionStartParams {
                        reason: Some("scoped test".into()),
                        apps: Some(vec!["Notes".into()]),
                        ..SessionStartParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Session { lease, .. } => lease.session_id,
                other => panic!("expected Session, got {other:?}"),
            };

            let run_scoped_act = |steps: Vec<ActionStep>, dry_run: bool| match engine
                .handle(
                    Some(1),
                    Some(&sid),
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps,
                        dry_run,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };

            let out_of_scope_cases: Vec<(&str, ActionStep)> = vec![
                (
                    "hover out-of-scope ref",
                    ActionStep::Hover {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        confirm: false,
                    },
                ),
                (
                    "drag from out-of-scope ref to in-scope ref",
                    ActionStep::Drag {
                        from: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        to: Target::Ref {
                            ref_id: "@e1".into(),
                        },
                        modifiers: vec![],
                        confirm: false,
                    },
                ),
                (
                    "drag from in-scope ref to out-of-scope ref",
                    ActionStep::Drag {
                        from: Target::Ref {
                            ref_id: "@e1".into(),
                        },
                        to: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        modifiers: vec![],
                        confirm: false,
                    },
                ),
            ];

            for (case_name, step) in out_of_scope_cases {
                for dry_run in [true, false] {
                    let res = run_scoped_act(vec![step.clone()], dry_run);
                    assert_eq!(
                        res.completed, 0,
                        "{label} / {case_name} (dry_run={dry_run}) must not complete"
                    );
                    assert_eq!(
                        res.error.as_ref().map(|e| e.code),
                        Some(ErrorCode::PolicyDenied),
                        "{label} / {case_name} (dry_run={dry_run}) must fail with PolicyDenied"
                    );
                }
            }
            {
                let st = backend.state.lock().unwrap();
                assert!(st.hover_calls.is_empty());
                assert!(st.drag_calls.is_empty());
            }

            // Positive check: in-scope @e1 Hover and Drag succeed.
            let ok_hover = run_scoped_act(
                vec![ActionStep::Hover {
                    target: Target::Ref {
                        ref_id: "@e1".into(),
                    },
                    confirm: false,
                }],
                false,
            );
            assert!(ok_hover.error.is_none(), "{label}: in-scope hover failed");
            let ok_drag = run_scoped_act(
                vec![ActionStep::Drag {
                    from: Target::Ref {
                        ref_id: "@e1".into(),
                    },
                    to: Target::Ref {
                        ref_id: "@e1".into(),
                    },
                    modifiers: vec![],
                    confirm: false,
                }],
                false,
            );
            assert!(ok_drag.error.is_none(), "{label}: in-scope drag failed");
            {
                let st = backend.state.lock().unwrap();
                assert_eq!(st.hover_calls.len(), 1);
                assert_eq!(st.drag_calls.len(), 1);
            }
        }

        // 3. Allowed ref occluded by a denied app at app_at_point is still rejected.
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.enable_lru_refs();
        backend
            .state
            .lock()
            .unwrap()
            .lru_refs
            .as_mut()
            .unwrap()
            .insert("snap-1", make_refs());
        backend.state.lock().unwrap().app_at_point_override = Some(Some(denied_app));

        let tmp = TempDir::new().unwrap();
        let policy_store = PolicyStore::new(tmp.path().join("policy.toml"));
        policy_store
            .save(&PolicyConfig {
                mode: PolicyMode::Open,
                deny_apps: vec!["1Password".into()],
                ..PolicyConfig::default()
            })
            .unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            policy_store,
            AuditLog::new(tmp.path()),
        );

        for step in [
            ActionStep::Hover {
                target: Target::Ref {
                    ref_id: "@e1".into(),
                },
                confirm: false,
            },
            ActionStep::Drag {
                from: Target::Ref {
                    ref_id: "@e1".into(),
                },
                to: Target::Ref {
                    ref_id: "@e1".into(),
                },
                modifiers: vec![],
                confirm: false,
            },
        ] {
            let res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![step],
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert_eq!(res.completed, 0);
            assert_eq!(
                res.error.as_ref().map(|e| e.code),
                Some(ErrorCode::PolicyDenied)
            );
        }
        let st = backend.state.lock().unwrap();
        assert!(st.hover_calls.is_empty());
        assert!(st.drag_calls.is_empty());
    }

    #[test]
    fn hover_and_drag_confirm_apps_prompt_once_without_duplicate_dialog() {
        use crate::mock::MockConfirmOutcome;

        let notes_app = AppInfo {
            name: "Notes".into(),
            bundle_id: Some("com.apple.Notes".into()),
            pid: Some(100),
            path: Some("/System/Applications/Notes.app".into()),
            running: true,
        };
        let mail_app = AppInfo {
            name: "Mail".into(),
            bundle_id: Some("com.apple.mail".into()),
            pid: Some(300),
            path: Some("/System/Applications/Mail.app".into()),
            running: true,
        };

        for (label, point_app) in [
            ("app_at_point=None", None),
            ("app_at_point=same(Notes)", Some(notes_app.clone())),
        ] {
            let clock = Arc::new(MockClock::new(chrono::Utc::now()));
            let backend = Arc::new(MockBackend::with_clock(clock.clone()));
            backend.state.lock().unwrap().resolved_ref_app = Some(notes_app.clone());
            backend.state.lock().unwrap().app_at_point_override = Some(point_app);

            let tmp = TempDir::new().unwrap();
            let policy_store = PolicyStore::new(tmp.path().join("policy.toml"));
            let policy = PolicyConfig {
                mode: PolicyMode::Open,
                confirm_apps: vec!["Notes".into(), "Mail".into()],
                ..PolicyConfig::default()
            };
            policy_store.save(&policy).unwrap();
            let engine = DesktopEngine::new(
                backend.clone(),
                clock,
                policy_store,
                AuditLog::new(tmp.path()),
            );

            for (name, step) in [
                (
                    "hover",
                    ActionStep::Hover {
                        target: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        confirm: false,
                    },
                ),
                (
                    "drag",
                    ActionStep::Drag {
                        from: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        to: Target::Ref {
                            ref_id: "@e3".into(),
                        },
                        modifiers: vec![],
                        confirm: false,
                    },
                ),
            ] {
                {
                    let mut st = backend.state.lock().unwrap();
                    st.confirm_step_calls.clear();
                    st.confirm_dialog_calls = 0;
                    st.hover_calls.clear();
                    st.drag_calls.clear();
                    st.scripted_confirm_outcomes
                        .push_back(MockConfirmOutcome::Allow);
                }
                let allowed = match engine
                    .handle(
                        Some(1),
                        None,
                        Some("agent"),
                        RpcMethod::Act(ActParams {
                            steps: vec![step.clone()],
                            ..ActParams::default()
                        }),
                    )
                    .unwrap()
                {
                    RpcResult::Act(r) => *r,
                    other => panic!("expected Act, got {other:?}"),
                };
                assert_eq!(allowed.completed, 1, "{label}/{name} allow must complete");
                assert_eq!(allowed.steps[0].confirmed, Some(true));
                {
                    let st = backend.state.lock().unwrap();
                    assert_eq!(
                        st.confirm_step_calls.len(),
                        1,
                        "{label}/{name} must prompt nonblocking confirm once"
                    );
                    assert_eq!(
                        st.confirm_dialog_calls, 0,
                        "{label}/{name} must not open fallback confirm_dialog after confirm_step"
                    );
                }

                {
                    let mut st = backend.state.lock().unwrap();
                    st.hover_calls.clear();
                    st.drag_calls.clear();
                    st.scripted_confirm_outcomes
                        .push_back(MockConfirmOutcome::Cancel);
                }
                let cancelled = match engine
                    .handle(
                        Some(1),
                        None,
                        Some("agent"),
                        RpcMethod::Act(ActParams {
                            steps: vec![step],
                            ..ActParams::default()
                        }),
                    )
                    .unwrap()
                {
                    RpcResult::Act(r) => *r,
                    other => panic!("expected Act, got {other:?}"),
                };
                assert_eq!(cancelled.completed, 0);
                assert_eq!(
                    cancelled.error.as_ref().map(|e| e.code),
                    Some(ErrorCode::PolicyDenied)
                );
                let st = backend.state.lock().unwrap();
                assert!(st.hover_calls.is_empty());
                assert!(st.drag_calls.is_empty());
            }

            // Directly verify ensure_target_point_allowed skips duplicate confirm_dialog when
            // ref_app and app_at_point have identical policy identity, and checks both when distinct.
            let resolved = ResolvedTargetPoint {
                point: Point { x: 100.0, y: 100.0 },
                post_target: None,
                ref_app: Some(notes_app.clone()),
            };
            backend.state.lock().unwrap().confirm_dialog_calls = 0;
            backend.state.lock().unwrap().app_at_point_override = Some(Some(notes_app.clone()));
            engine
                .ensure_target_point_allowed(&resolved, &policy, false)
                .unwrap();
            assert_eq!(
                backend.state.lock().unwrap().confirm_dialog_calls,
                1,
                "{label}: identical ref_app and app_at_point must only prompt once"
            );

            backend.state.lock().unwrap().confirm_dialog_calls = 0;
            backend.state.lock().unwrap().app_at_point_override = Some(Some(mail_app.clone()));
            engine
                .ensure_target_point_allowed(&resolved, &policy, false)
                .unwrap();
            assert_eq!(
                backend.state.lock().unwrap().confirm_dialog_calls,
                2,
                "{label}: distinct ref_app and app_at_point must both be checked"
            );
        }
    }

    #[test]
    fn lease_owner_screenshot_enforces_deny_apps_and_scoped_apps_before_capture_and_frame_ring() {
        let one_password_app = AppInfo {
            name: "1Password".into(),
            bundle_id: Some("com.1password.1password".into()),
            pid: Some(2020),
            path: Some("/Applications/1Password.app".into()),
            running: true,
        };
        let one_password_window = desktop_proto::WindowInfo {
            id: 202,
            title: "Vault".into(),
            app: one_password_app,
            bounds: Rect {
                x: 200.0,
                y: 120.0,
                width: 640.0,
                height: 480.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: false,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(one_password_window);

        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let sid1 = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            other => panic!("expected Session, got {other:?}"),
        };

        let targets = [
            ("window", ScreenshotTarget::Window { window_id: 202 }),
            (
                "app",
                ScreenshotTarget::App {
                    app: "1Password".into(),
                },
            ),
        ];

        // 1. Warm frame_ring for both Window(202) and App("1Password") under open policy.
        for (label, target) in &targets {
            engine
                .handle(
                    Some(1),
                    Some(&sid1),
                    Some("agent"),
                    RpcMethod::Screenshot(ScreenshotParams {
                        target: target.clone(),
                        ..ScreenshotParams::default()
                    }),
                )
                .unwrap();
            let count_after_first = backend.state.lock().unwrap().capture_calls.len();
            // Sanity check: immediate repeat hits frame_ring without a new backend capture.
            engine
                .handle(
                    Some(1),
                    Some(&sid1),
                    Some("agent"),
                    RpcMethod::Screenshot(ScreenshotParams {
                        target: target.clone(),
                        ..ScreenshotParams::default()
                    }),
                )
                .unwrap();
            assert_eq!(
                backend.state.lock().unwrap().capture_calls.len(),
                count_after_first,
                "{label}: open-policy immediate repeat should warm-hit frame_ring"
            );
        }

        // 2. Add 1Password (and an uninstalled app) to deny_apps without advancing clock (0 ms):
        //    both standalone RPC and binary screenshot must fail with PolicyDenied across
        //    annotate=false (frame_ring non-bypass), annotate=true Background (capture_raw_frame
        //    non-bypass), and annotate=true with fail_snapshot=true.
        engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec!["1Password".into(), "MissingSecretApp".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();

        let captures_before = backend.state.lock().unwrap().capture_calls.len();
        let raw_before = backend.state.lock().unwrap().capture_raw_calls;
        let snaps_before = backend.state.lock().unwrap().snapshot_calls.len();

        for (label, target) in &targets {
            for (annotate, fail_snapshot) in [(false, false), (true, false), (true, true)] {
                backend.state.lock().unwrap().fail_snapshot = fail_snapshot;
                let params = ScreenshotParams {
                    target: target.clone(),
                    annotate,
                    focus_mode: FocusMode::Background,
                    ..ScreenshotParams::default()
                };
                let rpc_err = engine
                    .handle(
                        Some(1),
                        Some(&sid1),
                        Some("agent"),
                        RpcMethod::Screenshot(params.clone()),
                    )
                    .unwrap_err();
                assert_eq!(
                    rpc_err.code,
                    ErrorCode::PolicyDenied,
                    "deny_apps RPC {label} (annotate={annotate}, fail_snapshot={fail_snapshot})"
                );
                let bin_err = engine
                    .capture_screenshot_binary(Some(1), Some(&sid1), Some("agent"), &params)
                    .unwrap_err();
                assert_eq!(
                    bin_err.code,
                    ErrorCode::PolicyDenied,
                    "deny_apps binary {label} (annotate={annotate}, fail_snapshot={fail_snapshot})"
                );
            }
        }
        backend.state.lock().unwrap().fail_snapshot = false;

        // App without any open window is also denied via find_app / synthetic_app_for_query.
        let missing_denied = engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::App {
                        app: "MissingSecretApp".into(),
                    },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(missing_denied.code, ErrorCode::PolicyDenied);

        {
            let st = backend.state.lock().unwrap();
            assert_eq!(
                st.capture_calls.len(),
                captures_before,
                "deny_apps must block before backend.capture and frame_ring"
            );
            assert_eq!(
                st.capture_raw_calls, raw_before,
                "deny_apps must block before overlapped backend.capture_raw_frame"
            );
            assert_eq!(
                st.snapshot_calls.len(),
                snaps_before,
                "deny_apps must block before snapshot"
            );
        }

        // Display capture (annotate=false) behavior stays unchanged under deny_apps.
        engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap();

        // 3. Reset to open policy, re-warm frame_ring, then start a session scoped to ["Notes"].
        engine
            .handle(
                Some(1),
                Some(&sid1),
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig::default()),
            )
            .unwrap();
        for (_, target) in &targets {
            engine
                .handle(
                    Some(1),
                    Some(&sid1),
                    Some("agent"),
                    RpcMethod::Screenshot(ScreenshotParams {
                        target: target.clone(),
                        ..ScreenshotParams::default()
                    }),
                )
                .unwrap();
        }
        engine
            .handle(Some(1), Some(&sid1), Some("agent"), RpcMethod::SessionEnd)
            .unwrap();

        let scoped_sid = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams {
                    apps: Some(vec!["Notes".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            other => panic!("expected Session, got {other:?}"),
        };

        let captures_before_scope = backend.state.lock().unwrap().capture_calls.len();
        let raw_before_scope = backend.state.lock().unwrap().capture_raw_calls;
        let snaps_before_scope = backend.state.lock().unwrap().snapshot_calls.len();

        for (label, target) in &targets {
            for (annotate, fail_snapshot) in [(false, false), (true, false), (true, true)] {
                backend.state.lock().unwrap().fail_snapshot = fail_snapshot;
                let params = ScreenshotParams {
                    target: target.clone(),
                    annotate,
                    focus_mode: FocusMode::Background,
                    ..ScreenshotParams::default()
                };
                let rpc_err = engine
                    .handle(
                        Some(1),
                        Some(&scoped_sid),
                        Some("agent"),
                        RpcMethod::Screenshot(params.clone()),
                    )
                    .unwrap_err();
                assert_eq!(
                    rpc_err.code,
                    ErrorCode::PolicyDenied,
                    "scoped_apps RPC {label} (annotate={annotate}, fail_snapshot={fail_snapshot})"
                );
                let bin_err = engine
                    .capture_screenshot_binary(Some(1), Some(&scoped_sid), Some("agent"), &params)
                    .unwrap_err();
                assert_eq!(
                    bin_err.code,
                    ErrorCode::PolicyDenied,
                    "scoped_apps binary {label} (annotate={annotate}, fail_snapshot={fail_snapshot})"
                );
            }
        }
        backend.state.lock().unwrap().fail_snapshot = false;

        {
            let st = backend.state.lock().unwrap();
            assert_eq!(
                st.capture_calls.len(),
                captures_before_scope,
                "scoped_apps must block before backend.capture and frame_ring"
            );
            assert_eq!(
                st.capture_raw_calls, raw_before_scope,
                "scoped_apps must block before overlapped backend.capture_raw_frame"
            );
            assert_eq!(
                st.snapshot_calls.len(),
                snaps_before_scope,
                "scoped_apps must block before snapshot"
            );
        }

        // Positive check: in-scope Notes targets still succeed.
        for in_scope_target in [
            ScreenshotTarget::Window { window_id: 101 },
            ScreenshotTarget::App {
                app: "Notes".into(),
            },
        ] {
            let shot = engine
                .handle(
                    Some(1),
                    Some(&scoped_sid),
                    Some("agent"),
                    RpcMethod::Screenshot(ScreenshotParams {
                        target: in_scope_target,
                        annotate: true,
                        focus_mode: FocusMode::Background,
                        ..ScreenshotParams::default()
                    }),
                )
                .unwrap();
            assert!(matches!(shot, RpcResult::Screenshot(_)));
        }
    }

    #[test]
    fn lease_owner_screenshot_confirm_apps_prompts_once_and_blocks_when_declined() {
        let one_password_window = desktop_proto::WindowInfo {
            id: 202,
            title: "Vault".into(),
            app: AppInfo {
                name: "1Password".into(),
                bundle_id: Some("com.1password.1password".into()),
                pid: Some(2020),
                path: Some("/Applications/1Password.app".into()),
                running: true,
            },
            bounds: Rect {
                x: 200.0,
                y: 120.0,
                width: 640.0,
                height: 480.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: false,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(one_password_window);

        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let sid = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            other => panic!("expected Session, got {other:?}"),
        };

        let targets = [
            ("window", ScreenshotTarget::Window { window_id: 202 }),
            (
                "app",
                ScreenshotTarget::App {
                    app: "1Password".into(),
                },
            ),
        ];

        // Prime frame_ring while open policy is active.
        for (_, target) in &targets {
            engine
                .handle(
                    Some(1),
                    Some(&sid),
                    Some("agent"),
                    RpcMethod::Screenshot(ScreenshotParams {
                        target: target.clone(),
                        ..ScreenshotParams::default()
                    }),
                )
                .unwrap();
        }

        // Enable confirm_apps for 1Password.
        engine
            .handle(
                Some(1),
                Some(&sid),
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    confirm_apps: vec!["1Password".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();

        // 1. Declining confirmation rejects both annotate=false (no frame_ring bypass) and
        //    annotate=true (no overlapped capture_raw_frame bypass), prompting once per call.
        backend.state.lock().unwrap().confirm_result = false;
        let captures_before_deny = backend.state.lock().unwrap().capture_calls.len();
        let raw_before_deny = backend.state.lock().unwrap().capture_raw_calls;
        for (label, target) in &targets {
            for annotate in [false, true] {
                backend.state.lock().unwrap().confirm_dialog_calls = 0;
                let params = ScreenshotParams {
                    target: target.clone(),
                    annotate,
                    focus_mode: FocusMode::Background,
                    ..ScreenshotParams::default()
                };
                let rpc_err = engine
                    .handle(
                        Some(1),
                        Some(&sid),
                        Some("agent"),
                        RpcMethod::Screenshot(params.clone()),
                    )
                    .unwrap_err();
                assert_eq!(
                    rpc_err.code,
                    ErrorCode::PolicyDenied,
                    "declined confirm_apps RPC {label} (annotate={annotate})"
                );
                assert_eq!(backend.state.lock().unwrap().confirm_dialog_calls, 1);

                backend.state.lock().unwrap().confirm_dialog_calls = 0;
                let bin_err = engine
                    .capture_screenshot_binary(Some(1), Some(&sid), Some("agent"), &params)
                    .unwrap_err();
                assert_eq!(
                    bin_err.code,
                    ErrorCode::PolicyDenied,
                    "declined confirm_apps binary {label} (annotate={annotate})"
                );
                assert_eq!(backend.state.lock().unwrap().confirm_dialog_calls, 1);
            }
        }
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.capture_calls.len(), captures_before_deny);
            assert_eq!(st.capture_raw_calls, raw_before_deny);
        }

        // 2. Allowing confirmation succeeds and prompts EXACTLY ONCE even when annotate=true
        //    (both overlapped Background and sequential Foreground paths, RPC and binary).
        backend.state.lock().unwrap().confirm_result = true;
        for (label, target) in &targets {
            for (annotate, focus_mode) in [
                (false, FocusMode::Background),
                (true, FocusMode::Background),
                (true, FocusMode::Foreground),
            ] {
                backend.state.lock().unwrap().confirm_dialog_calls = 0;
                let params = ScreenshotParams {
                    target: target.clone(),
                    annotate,
                    focus_mode,
                    ..ScreenshotParams::default()
                };
                let rpc_res = engine
                    .handle(
                        Some(1),
                        Some(&sid),
                        Some("agent"),
                        RpcMethod::Screenshot(params.clone()),
                    )
                    .unwrap();
                let RpcResult::Screenshot(shot) = rpc_res else {
                    panic!("expected Screenshot result");
                };
                if annotate {
                    assert!(!shot.annotated_refs.is_empty());
                }
                assert_eq!(
                    backend.state.lock().unwrap().confirm_dialog_calls,
                    1,
                    "allowed confirm_apps RPC {label} (annotate={annotate}, focus={focus_mode:?}) must prompt once"
                );

                backend.state.lock().unwrap().confirm_dialog_calls = 0;
                let (bin_meta, bin_bytes) = engine
                    .capture_screenshot_binary(Some(1), Some(&sid), Some("agent"), &params)
                    .unwrap();
                assert!(bin_bytes.is_some());
                if annotate {
                    assert!(!bin_meta.annotated_refs.is_empty());
                }
                assert_eq!(
                    backend.state.lock().unwrap().confirm_dialog_calls,
                    1,
                    "allowed confirm_apps binary {label} (annotate={annotate}, focus={focus_mode:?}) must prompt once"
                );
            }
        }
    }

    #[test]
    fn lease_owner_post_action_and_post_wait_screenshots_enforce_app_policy() {
        let one_password_app = AppInfo {
            name: "1Password".into(),
            bundle_id: Some("com.1password.1password".into()),
            pid: Some(2020),
            path: Some("/Applications/1Password.app".into()),
            running: true,
        };
        let one_password_window = desktop_proto::WindowInfo {
            id: 202,
            title: "Vault".into(),
            app: one_password_app.clone(),
            bounds: Rect {
                x: 200.0,
                y: 120.0,
                width: 640.0,
                height: 480.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: false,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend
            .state
            .lock()
            .unwrap()
            .extra_windows
            .push(one_password_window);

        let tmp = TempDir::new().unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let sid = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => lease.session_id,
            other => panic!("expected Session, got {other:?}"),
        };

        // 1. act(after=screenshot|annotated) with sticky Window(202) and App("1Password") under deny_apps.
        for (label, target) in [
            ("window", ScreenshotTarget::Window { window_id: 202 }),
            (
                "app",
                ScreenshotTarget::App {
                    app: "1Password".into(),
                },
            ),
        ] {
            // Set open policy and take a targeted screenshot to set sticky_screenshot_target
            // and warm frame_ring.
            engine
                .handle(
                    Some(1),
                    Some(&sid),
                    Some("agent"),
                    RpcMethod::PolicySet(PolicyConfig::default()),
                )
                .unwrap();
            engine
                .handle(
                    Some(1),
                    Some(&sid),
                    Some("agent"),
                    RpcMethod::Screenshot(ScreenshotParams {
                        target: target.clone(),
                        ..ScreenshotParams::default()
                    }),
                )
                .unwrap();

            // Deny 1Password; subsequent act after=screenshot|annotated must omit screenshot
            // without falling back to Display or capturing pixels.
            engine
                .handle(
                    Some(1),
                    Some(&sid),
                    Some("agent"),
                    RpcMethod::PolicySet(PolicyConfig {
                        deny_apps: vec!["1Password".into()],
                        ..PolicyConfig::default()
                    }),
                )
                .unwrap();
            let captures_before = backend.state.lock().unwrap().capture_calls.len();
            let raw_before = backend.state.lock().unwrap().capture_raw_calls;
            for after in [PostAction::Screenshot, PostAction::Annotated] {
                let res = match engine
                    .handle(
                        Some(1),
                        Some(&sid),
                        Some("agent"),
                        RpcMethod::Act(ActParams {
                            steps: vec![ActionStep::Sleep {
                                ms: 1,
                                confirm: false,
                            }],
                            after,
                            focus_mode: FocusMode::Background,
                            ..ActParams::default()
                        }),
                    )
                    .unwrap()
                {
                    RpcResult::Act(r) => *r,
                    other => panic!("expected Act, got {other:?}"),
                };
                assert!(res.error.is_none());
                assert!(
                    res.screenshot.is_none(),
                    "act after={after:?} on denied sticky {label} must omit screenshot"
                );
            }
            {
                let st = backend.state.lock().unwrap();
                assert_eq!(st.capture_calls.len(), captures_before);
                assert_eq!(st.capture_raw_calls, raw_before);
            }

            // confirm_apps on act after=annotated: allow prompts once; decline omits screenshot.
            engine
                .handle(
                    Some(1),
                    Some(&sid),
                    Some("agent"),
                    RpcMethod::PolicySet(PolicyConfig {
                        confirm_apps: vec!["1Password".into()],
                        ..PolicyConfig::default()
                    }),
                )
                .unwrap();

            backend.state.lock().unwrap().confirm_result = true;
            backend.state.lock().unwrap().confirm_dialog_calls = 0;
            let allowed = match engine
                .handle(
                    Some(1),
                    Some(&sid),
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![ActionStep::Sleep {
                            ms: 1,
                            confirm: false,
                        }],
                        after: PostAction::Annotated,
                        focus_mode: FocusMode::Background,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert!(allowed.screenshot.is_some());
            assert_eq!(
                backend.state.lock().unwrap().confirm_dialog_calls,
                1,
                "act after=annotated confirm_apps ({label}) must prompt once"
            );

            backend.state.lock().unwrap().confirm_result = false;
            backend.state.lock().unwrap().confirm_dialog_calls = 0;
            let captures_before_decline = backend.state.lock().unwrap().capture_calls.len();
            let raw_before_decline = backend.state.lock().unwrap().capture_raw_calls;
            let declined = match engine
                .handle(
                    Some(1),
                    Some(&sid),
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![ActionStep::Sleep {
                            ms: 1,
                            confirm: false,
                        }],
                        after: PostAction::Annotated,
                        focus_mode: FocusMode::Background,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert!(declined.screenshot.is_none());
            assert_eq!(backend.state.lock().unwrap().confirm_dialog_calls, 1);
            assert_eq!(
                backend.state.lock().unwrap().capture_calls.len(),
                captures_before_decline
            );
            assert_eq!(
                backend.state.lock().unwrap().capture_raw_calls,
                raw_before_decline
            );
        }

        // 2. wait(after=screenshot|annotated) targeting denied/out-of-scope Window & App
        //    (WindowTitleContains, FocusedApp, and VisualChange) omits screenshot without capture.
        let win_bounds = Rect {
            x: 200.0,
            y: 120.0,
            width: 640.0,
            height: 480.0,
        };
        backend.state.lock().unwrap().focused = Some(one_password_app);

        for (mode_label, scoped_apps, deny_apps) in [
            ("deny_apps", None, vec!["1Password".to_string()]),
            ("scoped_apps", Some(vec!["Notes".to_string()]), vec![]),
        ] {
            engine
                .handle(Some(1), Some(&sid), Some("agent"), RpcMethod::SessionEnd)
                .ok();
            let active_sid = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::SessionStart(SessionStartParams {
                        apps: scoped_apps,
                        ..SessionStartParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Session { lease, .. } => lease.session_id,
                other => panic!("expected Session, got {other:?}"),
            };
            engine
                .handle(
                    Some(1),
                    Some(&active_sid),
                    Some("agent"),
                    RpcMethod::PolicySet(PolicyConfig {
                        deny_apps,
                        ..PolicyConfig::default()
                    }),
                )
                .unwrap();

            let captures_before = backend.state.lock().unwrap().capture_calls.len();
            let raw_before = backend.state.lock().unwrap().capture_raw_calls;

            let conditions = [
                (
                    "window_title_contains",
                    WaitCondition::WindowTitleContains {
                        text: "Vault".into(),
                        app: Some("1Password".into()),
                    },
                ),
                (
                    "focused_app",
                    WaitCondition::FocusedApp {
                        app: "1Password".into(),
                    },
                ),
                (
                    "visual_change_window",
                    WaitCondition::VisualChange {
                        target: ScreenshotTarget::Window { window_id: 202 },
                    },
                ),
                (
                    "visual_change_app",
                    WaitCondition::VisualChange {
                        target: ScreenshotTarget::App {
                            app: "1Password".into(),
                        },
                    },
                ),
            ];

            for (cond_label, condition) in conditions {
                for after in [PostAction::Screenshot, PostAction::Annotated] {
                    if matches!(condition, WaitCondition::VisualChange { .. }) {
                        let mut st = backend.state.lock().unwrap();
                        st.scripted_visual_samples.clear();
                        st.scripted_visual_samples.push_back(crate::VisualSample {
                            sha: None,
                            visual_sig: Some([10u8; 64]),
                            source: crate::VisualSource::Stream,
                            bounds: Some(win_bounds),
                        });
                        st.scripted_visual_samples.push_back(crate::VisualSample {
                            sha: None,
                            visual_sig: Some([200u8; 64]),
                            source: crate::VisualSource::Stream,
                            bounds: Some(win_bounds),
                        });
                    }
                    let (matched, screenshot) = match engine
                        .handle(
                            Some(1),
                            Some(&active_sid),
                            Some("agent"),
                            RpcMethod::Wait(desktop_proto::WaitParams {
                                condition: condition.clone(),
                                timeout_ms: 500,
                                after,
                            }),
                        )
                        .unwrap()
                    {
                        RpcResult::Wait {
                            matched,
                            screenshot,
                            ..
                        } => (matched, screenshot),
                        other => panic!("expected Wait, got {other:?}"),
                    };
                    assert!(
                        matched,
                        "{mode_label}/{cond_label} after={after:?} should match"
                    );
                    assert!(
                        screenshot.is_none(),
                        "{mode_label}/{cond_label} after={after:?} must omit screenshot on PolicyDenied"
                    );
                }
            }

            // Also verify `act` with an in-batch Wait step targeting the denied/out-of-scope
            // Window or App omits `after=screenshot|annotated` without capturing pixels.
            for (step_label, condition) in [
                (
                    "act_wait_window",
                    WaitCondition::WindowTitleContains {
                        text: "Vault".into(),
                        app: Some("1Password".into()),
                    },
                ),
                (
                    "act_wait_app",
                    WaitCondition::FocusedApp {
                        app: "1Password".into(),
                    },
                ),
            ] {
                for after in [PostAction::Screenshot, PostAction::Annotated] {
                    let act_res = match engine
                        .handle(
                            Some(1),
                            Some(&active_sid),
                            Some("agent"),
                            RpcMethod::Act(ActParams {
                                steps: vec![ActionStep::Wait {
                                    until: condition.clone(),
                                    timeout_ms: 500,
                                    confirm: false,
                                }],
                                after,
                                focus_mode: FocusMode::Background,
                                ..ActParams::default()
                            }),
                        )
                        .unwrap()
                    {
                        RpcResult::Act(r) => *r,
                        other => panic!("expected Act, got {other:?}"),
                    };
                    assert!(
                        act_res.error.is_none(),
                        "{mode_label}/{step_label} after={after:?} should complete wait step"
                    );
                    assert!(
                        act_res.screenshot.is_none(),
                        "{mode_label}/{step_label} after={after:?} must omit post-action screenshot on PolicyDenied"
                    );
                }
            }

            {
                let st = backend.state.lock().unwrap();
                assert_eq!(
                    st.capture_calls.len(),
                    captures_before,
                    "{mode_label}: post-wait/post-act denied screenshot must not call backend.capture"
                );
                assert_eq!(
                    st.capture_raw_calls, raw_before,
                    "{mode_label}: post-wait/post-act denied screenshot must not call backend.capture_raw_frame"
                );
            }
            engine
                .handle(
                    Some(1),
                    Some(&active_sid),
                    Some("agent"),
                    RpcMethod::SessionEnd,
                )
                .unwrap();
        }
    }

    #[test]
    fn find_app_returns_none_enforces_deny_and_scope_on_open_app_menu_and_session_start() {
        use desktop_proto::MenuParams;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().find_app_returns_none = true;

        let tmp = TempDir::new().unwrap();
        let policy_store = PolicyStore::new(tmp.path().join("policy.toml"));
        let policy = PolicyConfig {
            mode: PolicyMode::Open,
            deny_apps: vec!["1Password".into(), "org.keepassxc.".into()],
            ..PolicyConfig::default()
        };
        policy_store.save(&policy).unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            policy_store,
            AuditLog::new(tmp.path()),
        );

        // 1. SessionStart(apps) rejects denied app name and bundle/desktop-ID prefix when find_app == None.
        for denied in ["1Password", "org.keepassxc.KeePassXC"] {
            let err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::SessionStart(SessionStartParams {
                        reason: Some("denied start".into()),
                        apps: Some(vec![denied.into()]),
                        ..SessionStartParams::default()
                    }),
                )
                .unwrap_err();
            assert_eq!(
                err.code,
                ErrorCode::PolicyDenied,
                "session_start({denied}) must be denied when find_app returns None"
            );
            assert!(
                matches!(engine.state.lock().unwrap().phase, SessionPhase::Idle),
                "denied session_start({denied}) must not acquire a lease"
            );
        }

        // 2. subscribe_stream and shared screenshot target policy also enforce deny_apps when find_app == None.
        let stream_err = engine
            .subscribe_stream(StreamParams {
                target: ScreenshotTarget::App {
                    app: "1Password".into(),
                },
                ..StreamParams::default()
            })
            .err()
            .expect("denied subscribe_stream must fail");
        assert_eq!(stream_err.code, ErrorCode::PolicyDenied);
        let shared_shot_err = engine
            .ensure_shared_screenshot_target_policy(
                &ScreenshotTarget::App {
                    app: "org.keepassxc.KeePassXC".into(),
                },
                &policy,
            )
            .unwrap_err();
        assert_eq!(shared_shot_err.code, ErrorCode::PolicyDenied);

        // 3. Start a session scoped to Notes only (still with find_app == None).
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("scoped session".into()),
                    apps: Some(vec!["Notes".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();

        // 4. Denied and out-of-scope apps are blocked on ActionStep::OpenApp, ActionStep::Menu,
        //    and RpcMethod::Menu before invoking backend.open_app or backend.menu.
        for blocked in ["1Password", "org.keepassxc.KeePassXC", "Calculator"] {
            let open_res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![ActionStep::OpenApp {
                            app: blocked.into(),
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
            assert_eq!(open_res.completed, 0, "OpenApp({blocked}) must fail");
            assert_eq!(
                open_res.error.as_ref().map(|e| e.code),
                Some(ErrorCode::PolicyDenied)
            );

            let menu_step_res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![ActionStep::Menu {
                            app: blocked.into(),
                            path: vec!["File".into(), "New".into()],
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
            assert_eq!(
                menu_step_res.completed, 0,
                "ActionStep::Menu({blocked}) must fail"
            );
            assert_eq!(
                menu_step_res.error.as_ref().map(|e| e.code),
                Some(ErrorCode::PolicyDenied)
            );

            let menu_rpc_err = engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Menu(MenuParams {
                        app: blocked.into(),
                        path: vec!["File".into(), "New".into()],
                    }),
                )
                .unwrap_err();
            assert_eq!(
                menu_rpc_err.code,
                ErrorCode::PolicyDenied,
                "RpcMethod::Menu({blocked}) must fail"
            );
        }
        {
            let st = backend.state.lock().unwrap();
            assert!(
                st.open_app_calls.is_empty(),
                "blocked OpenApp must never invoke backend.open_app: {:?}",
                st.open_app_calls
            );
            assert!(
                !st.actions_log.iter().any(|e| e.starts_with("menu:")),
                "blocked Menu must never invoke backend.menu: {:?}",
                st.actions_log
            );
        }

        // 5. Allowed query with find_app == None returns Ok(None) from
        //    ensure_app_allowed_by_query_with_options and still executes OpenApp / Menu cleanly.
        assert!(
            engine
                .ensure_app_allowed_by_query_with_options("Notes", &policy, false)
                .unwrap()
                .is_none(),
            "allowed query with find_app == None must still return Ok(None)"
        );
        let allowed_act = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::OpenApp {
                            app: "Notes".into(),
                            confirm: false,
                        },
                        ActionStep::Menu {
                            app: "Notes".into(),
                            path: vec!["File".into(), "New".into()],
                            confirm: false,
                        },
                    ],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(allowed_act.completed, 2);
        assert!(allowed_act.error.is_none());

        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Menu(MenuParams {
                    app: "Notes".into(),
                    path: vec!["File".into(), "Save".into()],
                }),
            )
            .unwrap();
        let st = backend.state.lock().unwrap();
        assert_eq!(st.open_app_calls.len(), 1);
        assert_eq!(st.open_app_calls[0].0, "Notes");
        assert!(st.actions_log.iter().any(|e| e == "menu:Notes:File>New"));
        assert!(st.actions_log.iter().any(|e| e == "menu:Notes:File>Save"));
    }

    #[test]
    fn find_app_returns_none_enforces_confirm_apps_on_open_app_menu_and_session_start() {
        use crate::mock::MockConfirmOutcome;
        use desktop_proto::MenuParams;

        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().find_app_returns_none = true;

        let tmp = TempDir::new().unwrap();
        let policy_store = PolicyStore::new(tmp.path().join("policy.toml"));
        let policy = PolicyConfig {
            mode: PolicyMode::Open,
            confirm_apps: vec!["1Password".into(), "org.keepassxc.".into()],
            ..PolicyConfig::default()
        };
        policy_store.save(&policy).unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            policy_store,
            AuditLog::new(tmp.path()),
        );

        // 1. SessionStart(apps) prompts when an app matches confirm_apps with find_app == None.
        backend.state.lock().unwrap().confirm_result = false;
        let denied_start = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("confirm start".into()),
                    apps: Some(vec!["1Password".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(denied_start.code, ErrorCode::PolicyDenied);
        assert_eq!(backend.state.lock().unwrap().confirm_dialog_calls, 1);
        assert!(matches!(
            engine.state.lock().unwrap().phase,
            SessionPhase::Idle
        ));

        backend.state.lock().unwrap().confirm_result = true;
        backend.state.lock().unwrap().confirm_dialog_calls = 0;
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("confirm start allow".into()),
                    apps: Some(vec!["org.keepassxc.KeePassXC".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();
        assert_eq!(backend.state.lock().unwrap().confirm_dialog_calls, 1);

        // Switch to an unrestricted session (no apps filter) to test step-level confirm_apps.
        engine
            .handle(Some(1), None, Some("agent"), RpcMethod::SessionEnd)
            .unwrap();
        backend.state.lock().unwrap().confirm_dialog_calls = 0;
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("unrestricted".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();
        assert_eq!(backend.state.lock().unwrap().confirm_dialog_calls, 0);

        // 2. ActionStep::OpenApp and ActionStep::Menu prompt once via non-blocking confirm
        //    (without duplicate confirm_dialog) and block execution on Cancel.
        for (label, step) in [
            (
                "open_app",
                ActionStep::OpenApp {
                    app: "1Password".into(),
                    confirm: false,
                },
            ),
            (
                "menu_step",
                ActionStep::Menu {
                    app: "org.keepassxc.KeePassXC".into(),
                    path: vec!["Database".into(), "Lock".into()],
                    confirm: false,
                },
            ),
        ] {
            {
                let mut st = backend.state.lock().unwrap();
                st.confirm_step_calls.clear();
                st.confirm_dialog_calls = 0;
                st.open_app_calls.clear();
                st.actions_log.clear();
                st.scripted_confirm_outcomes
                    .push_back(MockConfirmOutcome::Cancel);
            }
            let cancelled = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![step.clone()],
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert_eq!(cancelled.completed, 0, "{label} cancel must not execute");
            assert_eq!(
                cancelled.error.as_ref().map(|e| e.code),
                Some(ErrorCode::PolicyDenied)
            );
            {
                let st = backend.state.lock().unwrap();
                assert_eq!(st.confirm_step_calls.len(), 1, "{label} must prompt once");
                assert_eq!(st.confirm_dialog_calls, 0);
                assert!(st.open_app_calls.is_empty());
                assert!(!st.actions_log.iter().any(|e| e.starts_with("menu:")));
            }

            {
                let mut st = backend.state.lock().unwrap();
                st.confirm_step_calls.clear();
                st.confirm_dialog_calls = 0;
                st.scripted_confirm_outcomes
                    .push_back(MockConfirmOutcome::Allow);
            }
            let allowed = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![step],
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert_eq!(allowed.completed, 1, "{label} allow must complete");
            assert_eq!(allowed.steps[0].confirmed, Some(true));
            let st = backend.state.lock().unwrap();
            assert_eq!(st.confirm_step_calls.len(), 1, "{label} must prompt once");
            assert_eq!(
                st.confirm_dialog_calls, 0,
                "{label} must not trigger duplicate confirm_dialog"
            );
        }

        // 3. RpcMethod::Menu prompts via confirm_dialog when find_app == None.
        {
            let mut st = backend.state.lock().unwrap();
            st.confirm_dialog_calls = 0;
            st.confirm_result = false;
            st.actions_log.clear();
        }
        let denied_menu = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Menu(MenuParams {
                    app: "1Password".into(),
                    path: vec!["File".into(), "Lock".into()],
                }),
            )
            .unwrap_err();
        assert_eq!(denied_menu.code, ErrorCode::PolicyDenied);
        {
            let st = backend.state.lock().unwrap();
            assert_eq!(st.confirm_dialog_calls, 1);
            assert!(!st.actions_log.iter().any(|e| e.starts_with("menu:")));
        }

        {
            let mut st = backend.state.lock().unwrap();
            st.confirm_dialog_calls = 0;
            st.confirm_result = true;
        }
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Menu(MenuParams {
                    app: "1Password".into(),
                    path: vec!["File".into(), "Lock".into()],
                }),
            )
            .unwrap();
        let st = backend.state.lock().unwrap();
        assert_eq!(st.confirm_dialog_calls, 1);
        assert!(
            st.actions_log
                .iter()
                .any(|e| e == "menu:1Password:File>Lock")
        );
    }

    #[test]
    fn find_app_returns_none_enforces_policy_on_dry_run_steps() {
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().find_app_returns_none = true;

        let tmp = TempDir::new().unwrap();
        let policy_store = PolicyStore::new(tmp.path().join("policy.toml"));
        let policy = PolicyConfig {
            mode: PolicyMode::Open,
            deny_apps: vec!["1Password".into()],
            confirm_apps: vec!["VaultApp".into()],
            ..PolicyConfig::default()
        };
        policy_store.save(&policy).unwrap();
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            policy_store,
            AuditLog::new(tmp.path()),
        );

        let steps_for_app = |app_name: &str| -> Vec<(&'static str, ActionStep)> {
            let query_target = || Target::Query {
                query: "Unlock".into(),
                role: Some("button".into()),
                app: Some(app_name.into()),
                window_id: None,
                timeout_ms: None,
            };
            vec![
                (
                    "open_app",
                    ActionStep::OpenApp {
                        app: app_name.into(),
                        confirm: false,
                    },
                ),
                (
                    "menu",
                    ActionStep::Menu {
                        app: app_name.into(),
                        path: vec!["File".into(), "New".into()],
                        confirm: false,
                    },
                ),
                (
                    "click_query",
                    ActionStep::Click {
                        target: query_target(),
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: desktop_proto::ClickMode::Auto,
                        confirm: false,
                    },
                ),
                (
                    "hover_query",
                    ActionStep::Hover {
                        target: query_target(),
                        confirm: false,
                    },
                ),
                (
                    "scroll_query",
                    ActionStep::Scroll {
                        target: query_target(),
                        direction: ScrollDirection::Down,
                        amount: 3,
                        confirm: false,
                    },
                ),
                (
                    "set_text_query",
                    ActionStep::SetText {
                        ref_id: None,
                        query: Some("Passphrase".into()),
                        role: Some("textfield".into()),
                        app: Some(app_name.into()),
                        window_id: None,
                        timeout_ms: None,
                        text: "hello".into(),
                        replace: false,
                        submit: false,
                        method: desktop_proto::TextMethod::Auto,
                        confirm: false,
                    },
                ),
                (
                    "drag_query",
                    ActionStep::Drag {
                        from: query_target(),
                        to: Target::Point {
                            x: 100.0,
                            y: 100.0,
                            display: None,
                        },
                        modifiers: vec![],
                        confirm: false,
                    },
                ),
            ]
        };

        // 1. Denied app fails dry_run with PolicyDenied across every query-based step type.
        for (label, step) in steps_for_app("1Password") {
            let res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![step],
                        dry_run: true,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert!(res.dry_run);
            assert_eq!(res.completed, 0, "denied dry_run {label} must fail");
            assert_eq!(
                res.error.as_ref().map(|e| e.code),
                Some(ErrorCode::PolicyDenied),
                "denied dry_run {label} must return PolicyDenied"
            );
        }

        // 2. confirm_apps marks dry_run steps with [confirm] without popping dialogs.
        for (label, step) in steps_for_app("VaultApp") {
            let res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![step],
                        dry_run: true,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert!(res.dry_run);
            assert_eq!(res.completed, 1, "confirm_apps dry_run {label} must plan");
            assert!(
                res.steps[0].detail.ends_with(" [confirm]"),
                "confirm_apps dry_run {label} must carry [confirm] tag, got: {}",
                res.steps[0].detail
            );
        }

        // 3. Allowed app plans cleanly without [confirm].
        for (label, step) in steps_for_app("AllowedApp") {
            let res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![step],
                        dry_run: true,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert_eq!(res.completed, 1, "allowed dry_run {label} must plan");
            assert!(
                !res.steps[0].detail.contains("[confirm]"),
                "allowed dry_run {label} must not carry [confirm], got: {}",
                res.steps[0].detail
            );
        }

        // 4. Out-of-scope app fails dry_run with PolicyDenied when session_start(apps) is active.
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("scoped dry_run".into()),
                    apps: Some(vec!["Notes".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();
        for (label, step) in steps_for_app("Calculator") {
            let res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![step],
                        dry_run: true,
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert_eq!(res.completed, 0, "out-of-scope dry_run {label} must fail");
            assert_eq!(
                res.error.as_ref().map(|e| e.code),
                Some(ErrorCode::PolicyDenied),
                "out-of-scope dry_run {label} must return PolicyDenied"
            );
        }

        let st = backend.state.lock().unwrap();
        assert_eq!(st.confirm_dialog_calls, 0);
        assert!(st.confirm_step_calls.is_empty());
        assert!(st.open_app_calls.is_empty());
        assert!(st.actions_log.is_empty());
    }

    #[test]
    fn layer_gt_zero_overlay_warns_on_app_screenshots_and_physical_clicks() {
        let tmp = TempDir::new().unwrap();
        let backend = Arc::new(MockBackend::new());
        let engine = DesktopEngine::new(
            backend.clone(),
            Arc::new(crate::clock::SystemClock),
            PolicyStore::new(tmp.path().join("policy.toml")),
            AuditLog::new(tmp.path()),
        );

        let nc_overlay = OccludingOverlay {
            app: AppInfo {
                name: "Notification Center".into(),
                bundle_id: Some("com.apple.notificationcenterui".into()),
                pid: Some(777),
                path: None,
                running: true,
            },
            layer: 23,
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 1440.0,
                height: 900.0,
            },
            container_bounds: true,
        };
        let notes_own_overlay = OccludingOverlay {
            app: AppInfo {
                name: "Notes".into(),
                bundle_id: Some("com.apple.Notes".into()),
                pid: Some(1234),
                path: None,
                running: true,
            },
            layer: 3,
            bounds: Rect {
                x: 100.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            },
            container_bounds: false,
        };
        backend.state.lock().unwrap().occluding_overlays =
            vec![nc_overlay.clone(), notes_own_overlay];

        // 1. App-targeted screenshot warns about Notification Center (and filters out Notes's own
        // layer=3 floating window).
        let RpcResult::Screenshot(app_shot) = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::App {
                        app: "Notes".into(),
                    },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Screenshot");
        };
        assert_eq!(app_shot.warnings.len(), 1);
        assert!(app_shot.warnings[0].contains("layer=23"));
        assert!(app_shot.warnings[0].contains("com.apple.notificationcenterui"));
        assert!(app_shot.warnings[0].contains("omitted from app/window screenshots"));

        // 2. Coordinate click mapped from the app screenshot warns before clicking.
        let RpcResult::Act(point_act) = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Point {
                            x: 100.0,
                            y: 80.0,
                            display: None,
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
            panic!("expected Act");
        };
        assert_eq!(point_act.completed, 1);
        assert_eq!(point_act.steps[0].warnings.len(), 1);
        assert!(point_act.steps[0].warnings[0].contains("layer=23"));
        assert!(point_act.steps[0].warnings[0].contains("com.apple.notificationcenterui"));
        assert!(point_act.steps[0].warnings[0].contains("app/window screenshots"));

        // 3. Display screenshot does NOT emit the "omitted from app/window screenshots" warning.
        let RpcResult::Screenshot(display_shot) = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: Some(0) },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Screenshot");
        };
        assert!(
            display_shot.warnings.is_empty(),
            "display screenshot includes overlays visually and should not emit window-omission warning"
        );

        // 4. Semantic background AXPress on @eN ref does NOT warn (overlay cannot intercept AXPress),
        // while physical pointer click on @eN ref DOES warn.
        let _ = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap();
        let RpcResult::Act(semantic_act) = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e2".into(),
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
            panic!("expected Act");
        };
        assert!(semantic_act.steps[0].used_background);
        assert!(
            semantic_act.steps[0].warnings.is_empty(),
            "background AXPress should not warn on visual overlay"
        );

        backend.state.lock().unwrap().ref_requires_focus = true;
        let RpcResult::Act(pointer_act) = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e2".into(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Pointer,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Act");
        };
        assert!(!pointer_act.steps[0].used_background);
        assert_eq!(pointer_act.steps[0].warnings.len(), 1);
        assert!(pointer_act.steps[0].warnings[0].contains("layer=23"));

        // 5. dry_run also surfaces overlay warnings for pointer-click steps.
        let RpcResult::Act(dry_act) = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: "@e2".into(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Pointer,
                        confirm: false,
                    }],
                    dry_run: true,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Act");
        };
        assert_eq!(dry_act.steps[0].warnings.len(), 1);
        assert!(dry_act.steps[0].warnings[0].contains("com.apple.notificationcenterui"));

        // 6. Warning list is capped at MAX_OVERLAY_WARNINGS.
        backend.state.lock().unwrap().occluding_overlays = (0..6)
            .map(|i| OccludingOverlay {
                app: AppInfo {
                    name: format!("Overlay{i}"),
                    bundle_id: Some(format!("com.example.overlay{i}")),
                    pid: Some(800 + i),
                    path: None,
                    running: true,
                },
                layer: 20 + i as i32,
                bounds: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1440.0,
                    height: 900.0,
                },
                container_bounds: false,
            })
            .collect();
        let RpcResult::Screenshot(capped_shot) = engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Window { window_id: 101 },
                    ..ScreenshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Screenshot");
        };
        assert_eq!(capped_shot.warnings.len(), MAX_OVERLAY_WARNINGS);
    }

    #[test]
    fn isolated_output_lifecycle_concurrent_sessions_and_cleanup_on_end_disconnect_timeout_stop_and_drop()
     {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(crate::clock::MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(crate::mock::MockBackend::with_clock(clock.clone()));
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(dir.path().join("policy.toml")),
            AuditLog::new(&dir.path().join("state")),
        );

        // 1. Unsupported backend returns actionable BackendError.
        let unsupported = engine
            .handle(
                Some(1),
                None,
                Some("worker-1"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    ..SessionStartParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(unsupported.code, ErrorCode::BackendError);
        assert!(unsupported.next.is_some());

        // Enable mock Hyprland isolated output support.
        backend.state.lock().unwrap().supports_isolated_outputs = true;

        // 2. Primary session + 3 concurrent isolated sessions coexist with zero LeaseBusy collisions.
        let primary_sid = match engine
            .handle(
                Some(10),
                None,
                Some("primary-user"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        {
            RpcResult::Session { lease, .. } => {
                assert_eq!(lease.output_name, None);
                lease.session_id
            }
            other => panic!("expected primary Session, got {other:?}"),
        };

        let mut iso_sessions = Vec::new();
        for (cid, name, out_name) in [
            (101u64, "worker-a", Some("AD-worker-a")),
            (102u64, "worker-b", Some("AD-worker-b")),
            (103u64, "worker-c", None),
        ] {
            let RpcResult::Session { lease, .. } = engine
                .handle(
                    Some(cid),
                    None,
                    Some(name),
                    RpcMethod::SessionStart(SessionStartParams {
                        isolated_output: true,
                        output_name: out_name.map(str::to_string),
                        ..SessionStartParams::default()
                    }),
                )
                .unwrap()
            else {
                panic!("expected isolated Session");
            };
            assert!(lease.output_name.is_some());
            assert_eq!(lease.display_index, Some(0));
            iso_sessions.push((cid, lease.session_id, lease.output_name.unwrap()));
        }

        // Duplicate explicit output_name from another client is rejected with LeaseBusy.
        let dup = engine
            .handle(
                Some(104),
                None,
                Some("worker-dup"),
                RpcMethod::SessionStart(SessionStartParams {
                    output_name: Some("AD-worker-a".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(dup.code, ErrorCode::LeaseBusy);

        // Status reports primary lease + all 3 concurrent isolated sessions.
        let RpcResult::Status(st) = engine.handle(None, None, None, RpcMethod::Status).unwrap()
        else {
            panic!("expected Status");
        };
        assert_eq!(
            st.active_lease.as_ref().map(|l| l.session_id.as_str()),
            Some(primary_sid.as_str())
        );
        assert_eq!(st.isolated_sessions.len(), 3);

        // 3. Concurrent sessions open apps, list windows, snapshot, screenshot, and act independently.
        let (cid_a, sid_a, out_a) = &iso_sessions[0];
        let (cid_b, sid_b, out_b) = &iso_sessions[1];

        engine
            .handle(
                Some(*cid_a),
                Some(sid_a),
                Some("worker-a"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenApp {
                        app: "ChromeA".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap();
        engine
            .handle(
                Some(*cid_b),
                Some(sid_b),
                Some("worker-b"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenApp {
                        app: "ChromeB".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap();

        let RpcResult::Windows {
            displays: da,
            windows: wa,
        } = engine
            .handle(
                Some(*cid_a),
                Some(sid_a),
                Some("worker-a"),
                RpcMethod::ListWindows(ListWindowsParams {
                    app: None,
                    include_displays: true,
                }),
            )
            .unwrap()
        else {
            panic!("expected Windows for A");
        };
        let RpcResult::Windows {
            displays: db,
            windows: wb,
        } = engine
            .handle(
                Some(*cid_b),
                Some(sid_b),
                Some("worker-b"),
                RpcMethod::ListWindows(ListWindowsParams {
                    app: None,
                    include_displays: true,
                }),
            )
            .unwrap()
        else {
            panic!("expected Windows for B");
        };
        assert_eq!(da.len(), 1);
        assert_eq!(db.len(), 1);
        assert_ne!(da[0].bounds.x, db[0].bounds.x);
        assert_eq!(wa.len(), 1);
        assert_eq!(wa[0].app.name, "ChromeA");
        assert_eq!(wb.len(), 1);
        assert_eq!(wb[0].app.name, "ChromeB");

        // Screenshots are isolated per output (no shared FrameRing bleed).
        let RpcResult::Screenshot(shot_a) = engine
            .handle(
                Some(*cid_a),
                Some(sid_a),
                Some("worker-a"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap()
        else {
            panic!("expected Screenshot A");
        };
        let RpcResult::Screenshot(shot_b) = engine
            .handle(
                Some(*cid_b),
                Some(sid_b),
                Some("worker-b"),
                RpcMethod::Screenshot(ScreenshotParams::default()),
            )
            .unwrap()
        else {
            panic!("expected Screenshot B");
        };
        assert_ne!(shot_a.hash, shot_b.hash);
        assert_ne!(shot_a.display_bounds.x, shot_b.display_bounds.x);

        // Snapshots and @eN refs are isolated per output.
        let RpcResult::Snapshot(snap_a) = engine
            .handle(
                Some(*cid_a),
                Some(sid_a),
                Some("worker-a"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        else {
            panic!("expected Snapshot A");
        };
        let RpcResult::Snapshot(snap_b) = engine
            .handle(
                Some(*cid_b),
                Some(sid_b),
                Some("worker-b"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        else {
            panic!("expected Snapshot B");
        };
        assert_eq!(snap_a.app.name, "ChromeA");
        assert_eq!(snap_b.app.name, "ChromeB");

        let save_a = snap_a.root.children[1].ref_id.clone();
        let act_a = match engine
            .handle(
                Some(*cid_a),
                Some(sid_a),
                Some("worker-a"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref { ref_id: save_a },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: vec![],
                        mode: ClickMode::Auto,
                        confirm: false,
                    }],
                    after: PostAction::Diff,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act A, got {other:?}"),
        };
        assert_eq!(act_a.completed, 1);
        assert!(act_a.diff.is_some());

        // 4a. Cleanup on explicit SessionEnd removes worker A's output only.
        let RpcResult::Released { message } = engine
            .handle(
                Some(*cid_a),
                Some(sid_a),
                Some("worker-a"),
                RpcMethod::SessionEnd,
            )
            .unwrap()
        else {
            panic!("expected Released");
        };
        assert!(message.contains(out_a));
        assert!(
            !backend
                .state
                .lock()
                .unwrap()
                .active_isolated_outputs
                .contains_key(out_a)
        );
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_isolated_outputs
                .contains_key(out_b)
        );
        let ended_a_err = engine
            .handle(
                Some(*cid_a),
                Some(sid_a),
                Some("worker-a"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(ended_a_err.code, ErrorCode::NotFound);

        // 4b. Cleanup on client disconnect removes worker B's output immediately and rejects stale session_id.
        engine.on_client_disconnect(*cid_b);
        assert!(
            !backend
                .state
                .lock()
                .unwrap()
                .active_isolated_outputs
                .contains_key(out_b)
        );
        let disc_b_err = engine
            .handle(
                Some(*cid_b),
                Some(sid_b),
                Some("worker-b"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(disc_b_err.code, ErrorCode::NotFound);

        // 4c. Cleanup on lease timeout removes worker C's output and rejects stale session_id.
        let (cid_c, sid_c, out_c) = &iso_sessions[2];
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_isolated_outputs
                .contains_key(out_c)
        );
        clock.advance(Duration::minutes(11));
        assert!(engine.reap_expired_lease());
        assert!(
            !backend
                .state
                .lock()
                .unwrap()
                .active_isolated_outputs
                .contains_key(out_c)
        );
        let stale_err = engine
            .handle(
                Some(*cid_c),
                Some(sid_c),
                Some("worker-c"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(stale_err.code, ErrorCode::NotFound);

        // 4d. Cleanup on explicit stop removes active isolated sessions and rejects with StoppedByUser.
        let RpcResult::Session {
            lease: stopped_lease,
            ..
        } = engine
            .handle(
                Some(201),
                None,
                Some("worker-stop"),
                RpcMethod::SessionStart(SessionStartParams {
                    output_name: Some("AD-stop-me".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Session");
        };
        assert!(engine.trigger_stop(Some("owner")));
        assert!(
            !backend
                .state
                .lock()
                .unwrap()
                .active_isolated_outputs
                .contains_key("AD-stop-me")
        );
        let stopped_err = engine
            .handle(
                Some(201),
                Some(&stopped_lease.session_id),
                Some("worker-stop"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(stopped_err.code, ErrorCode::StoppedByUser);

        // 4e. Cleanup on DesktopEngine Drop removes any still-active isolated outputs.
        let _drop_lease = engine
            .handle(
                Some(202),
                None,
                Some("worker-drop"),
                RpcMethod::SessionStart(SessionStartParams {
                    output_name: Some("AD-drop-me".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_isolated_outputs
                .contains_key("AD-drop-me")
        );
        drop(engine);
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .active_isolated_outputs
                .is_empty(),
            "dropping DesktopEngine must remove all remaining isolated outputs"
        );
        assert!(
            backend
                .state
                .lock()
                .unwrap()
                .removed_isolated_outputs
                .iter()
                .any(|n| n == "AD-drop-me")
        );
    }

    #[tokio::test]
    async fn subscribe_stream_for_request_scopes_isolated_outputs_policy_ttl_and_rejects_expired_or_stopped()
     {
        use desktop_proto::StreamEvent;

        let dir = TempDir::new().unwrap();
        let clock = Arc::new(crate::clock::MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(crate::mock::MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().supports_isolated_outputs = true;

        let policy_store = PolicyStore::new(dir.path().join("policy.toml"));
        policy_store
            .save(&PolicyConfig {
                mode: PolicyMode::Open,
                deny_apps: vec!["SecretApp".into()],
                ..PolicyConfig::default()
            })
            .unwrap();

        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            policy_store,
            AuditLog::new(&dir.path().join("state")),
        );

        // Start two concurrent isolated sessions: A (scoped to ChromeA) and B (unrestricted).
        let RpcResult::Session { lease: lease_a, .. } = engine
            .handle(
                Some(301),
                None,
                Some("worker-a"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-stream-a".into()),
                    apps: Some(vec!["ChromeA".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session A");
        };
        let RpcResult::Session { lease: lease_b, .. } = engine
            .handle(
                Some(302),
                None,
                Some("worker-b"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-stream-b".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session B");
        };

        // Open distinct apps in each isolated output.
        engine
            .handle(
                Some(301),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenApp {
                        app: "ChromeA".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap();
        // Seed a SecretApp window directly inside AD-stream-b to verify Window target policy check
        // inspects the isolated output rather than the physical monitor.
        let win_b_id = {
            let mut st = backend.state.lock().unwrap();
            let out_b = st
                .active_isolated_outputs
                .get("AD-stream-b")
                .cloned()
                .unwrap();
            let b_bounds = out_b.bounds.unwrap();
            let wid = 9901u32;
            st.isolated_output_windows.insert(
                "AD-stream-b".into(),
                vec![desktop_proto::WindowInfo {
                    id: wid,
                    title: "Secret Vault".into(),
                    app: AppInfo {
                        name: "SecretApp".into(),
                        bundle_id: Some("com.example.secretapp".into()),
                        pid: Some(9901),
                        path: None,
                        running: true,
                    },
                    bounds: Rect {
                        x: b_bounds.x + 10.0,
                        y: b_bounds.y + 10.0,
                        width: 600.0,
                        height: 400.0,
                    },
                    layer: 0,
                    alpha: 1.0,
                    focused: true,
                    minimized: false,
                    on_screen: true,
                    display_index: Some(0),
                }],
            );
            wid
        };

        let RpcResult::Windows {
            windows: wins_a, ..
        } = engine
            .handle(
                Some(301),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::ListWindows(ListWindowsParams::default()),
            )
            .unwrap()
        else {
            panic!("expected Windows A");
        };
        assert_eq!(wins_a.len(), 1);
        let win_a = wins_a[0].clone();

        // 1. Policy checks run inside the isolated output scope:
        //    - Window target belonging to denied app inside AD-stream-b must be rejected.
        let denied_win = engine
            .subscribe_stream_for_request(
                Some(302),
                Some(&lease_b.session_id),
                StreamParams {
                    target: ScreenshotTarget::Window {
                        window_id: win_b_id,
                    },
                    include_events: false,
                    heartbeat_ms: Some(0),
                    ..StreamParams::default()
                },
            )
            .err()
            .expect("denied app window on isolated output must be rejected");
        assert_eq!(denied_win.code, ErrorCode::PolicyDenied);

        //    - App target outside session A's scoped_apps must be rejected.
        let out_of_scope_app = engine
            .subscribe_stream_for_request(
                Some(301),
                Some(&lease_a.session_id),
                StreamParams {
                    target: ScreenshotTarget::App {
                        app: "OtherApp".into(),
                    },
                    include_events: false,
                    heartbeat_ms: Some(0),
                    ..StreamParams::default()
                },
            )
            .err()
            .expect("out-of-scope app on isolated session must be rejected");
        assert_eq!(out_of_scope_app.code, ErrorCode::PolicyDenied);

        // 2. Concurrent Display, Window, and App streams receive frames strictly from their own scope.
        let mut sub_phys = engine
            .subscribe_stream(StreamParams {
                max_fps: 10,
                include_events: false,
                heartbeat_ms: Some(0),
                ..StreamParams::default()
            })
            .unwrap();
        let mut sub_a_disp = engine
            .subscribe_stream_for_request(
                Some(301),
                Some(&lease_a.session_id),
                StreamParams {
                    max_fps: 10,
                    include_events: false,
                    heartbeat_ms: Some(0),
                    ..StreamParams::default()
                },
            )
            .unwrap();
        let mut sub_a_win = engine
            .subscribe_stream_for_request(
                Some(301),
                Some(&lease_a.session_id),
                StreamParams {
                    target: ScreenshotTarget::Window {
                        window_id: win_a.id,
                    },
                    max_fps: 10,
                    include_events: false,
                    heartbeat_ms: Some(0),
                    ..StreamParams::default()
                },
            )
            .unwrap();
        let mut sub_a_app = engine
            .subscribe_stream_for_request(
                Some(301),
                Some(&lease_a.session_id),
                StreamParams {
                    target: ScreenshotTarget::App {
                        app: "ChromeA".into(),
                    },
                    max_fps: 10,
                    include_events: false,
                    heartbeat_ms: Some(0),
                    ..StreamParams::default()
                },
            )
            .unwrap();
        let mut sub_b_disp = engine
            .subscribe_stream_for_request(
                Some(302),
                Some(&lease_b.session_id),
                StreamParams {
                    max_fps: 10,
                    include_events: false,
                    heartbeat_ms: Some(0),
                    ..StreamParams::default()
                },
            )
            .unwrap();

        let expect_frame = |ev: StreamEvent| match ev {
            StreamEvent::Frame(f) => {
                let bytes = BASE64.decode(f.data_base64.unwrap()).unwrap();
                (bytes, f.display_bounds)
            }
            other => panic!("expected Frame, got {other:?}"),
        };

        let (phys_bytes, _) = expect_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_phys.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        let (a_disp_bytes, _) = expect_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_a_disp.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        let (a_win_bytes, a_win_bounds) = expect_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_a_win.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        let (a_app_bytes, a_app_bounds) = expect_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_a_app.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        let (b_disp_bytes, _) = expect_frame(
            tokio::time::timeout(StdDuration::from_secs(2), sub_b_disp.recv())
                .await
                .unwrap()
                .unwrap(),
        );

        assert_eq!(phys_bytes, b"mock-jpeg-v1");
        assert_eq!(a_disp_bytes, b"mock-isolated-jpeg:AD-stream-a");
        assert_eq!(a_win_bytes, b"mock-isolated-jpeg:AD-stream-a");
        assert_eq!(a_win_bounds, win_a.bounds);
        assert_eq!(a_app_bytes, b"mock-isolated-jpeg:AD-stream-a");
        assert_eq!(a_app_bounds, win_a.bounds);
        assert_eq!(b_disp_bytes, b"mock-isolated-jpeg:AD-stream-b");

        drop(sub_phys);
        drop(sub_a_win);
        drop(sub_a_app);
        drop(sub_b_disp);

        // 3. Subscribing renews isolated session TTL: advance 8m, subscribe A (renews +10m),
        //    advance 5m -> B expires (13m total) while A remains alive (5m since renewal).
        clock.advance(Duration::minutes(8));
        let sub_a_renew = engine
            .subscribe_stream_for_request(
                Some(301),
                Some(&lease_a.session_id),
                StreamParams {
                    include_events: false,
                    heartbeat_ms: Some(0),
                    ..StreamParams::default()
                },
            )
            .unwrap();
        drop(sub_a_renew);

        clock.advance(Duration::minutes(5));
        let expired_b = engine
            .subscribe_stream_for_request(
                Some(302),
                Some(&lease_b.session_id),
                StreamParams::default(),
            )
            .err()
            .expect("expired isolated session B must be rejected");
        assert_eq!(expired_b.code, ErrorCode::NotFound);

        // Session A is still alive after TTL renewal.
        let sub_a_alive = engine
            .subscribe_stream_for_request(
                Some(301),
                Some(&lease_a.session_id),
                StreamParams {
                    include_events: false,
                    heartbeat_ms: Some(0),
                    ..StreamParams::default()
                },
            )
            .unwrap();
        drop(sub_a_alive);

        // 4. Stopping isolated session A rejects future stream subscriptions with StoppedByUser
        //    and notifies existing subscribers with StoppedByUser error.
        assert!(engine.trigger_stop(Some("owner")));
        let stop_ev = tokio::time::timeout(StdDuration::from_secs(1), sub_a_disp.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            stop_ev,
            StreamEvent::Error { ref error, .. } if error.code == ErrorCode::StoppedByUser
        ));
        let stopped_a = engine
            .subscribe_stream_for_request(
                Some(301),
                Some(&lease_a.session_id),
                StreamParams::default(),
            )
            .err()
            .expect("stopped isolated session A must be rejected");
        assert_eq!(stopped_a.code, ErrorCode::StoppedByUser);

        drop(sub_a_disp);
    }

    #[test]
    fn isolated_overlay_scopes_ref_resolution_renews_ttl_and_isolates_ref_stores() {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        {
            let mut st = backend.state.lock().unwrap();
            st.supports_isolated_outputs = true;
            st.lru_refs = Some(crate::SnapshotRefLru::default());
        }
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(dir.path().join("policy.toml")),
            AuditLog::new(&dir.path().join("state")),
        );

        let RpcResult::Session {
            lease: primary_lease,
            ..
        } = engine
            .handle(
                Some(10),
                None,
                Some("primary-user"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        else {
            panic!("expected primary Session");
        };

        let RpcResult::Session { lease: lease_a, .. } = engine
            .handle(
                Some(101),
                None,
                Some("worker-a"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-overlay-a".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session A");
        };
        let RpcResult::Session { lease: lease_b, .. } = engine
            .handle(
                Some(102),
                None,
                Some("worker-b"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-overlay-b".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session B");
        };

        // Populate shared/primary ref store with 3 snapshots (@e1..@e9).
        let mut primary_snaps = Vec::new();
        for _ in 0..3 {
            let RpcResult::Snapshot(snap) = engine
                .handle(
                    Some(10),
                    Some(&primary_lease.session_id),
                    Some("primary-user"),
                    RpcMethod::Snapshot(SnapshotParams::default()),
                )
                .unwrap()
            else {
                panic!("expected primary Snapshot");
            };
            primary_snaps.push(*snap);
        }

        // Populate isolated session A with 1 snapshot (@e1..@e3).
        let RpcResult::Snapshot(snap_a) = engine
            .handle(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        else {
            panic!("expected Snapshot A");
        };

        // Populate isolated session B with 2 snapshots (@e1..@e6).
        let mut snaps_b = Vec::new();
        for _ in 0..2 {
            let RpcResult::Snapshot(snap) = engine
                .handle(
                    Some(102),
                    Some(&lease_b.session_id),
                    Some("worker-b"),
                    RpcMethod::Snapshot(SnapshotParams::default()),
                )
                .unwrap()
            else {
                panic!("expected Snapshot B");
            };
            snaps_b.push(*snap);
        }

        let save_a_node = &snap_a.root.children[1];
        let save_a_ref = save_a_node.ref_id.clone();
        let save_a_bounds = save_a_node.bounds.expect("save_a bounds");
        let primary_first_save_bounds = primary_snaps[0].root.children[1].bounds.unwrap();
        let b_only_ref = snaps_b[1].root.children[1].ref_id.clone();
        let primary_only_node = &primary_snaps[2].root.children[1];
        let primary_only_ref = primary_only_node.ref_id.clone();
        let primary_only_bounds = primary_only_node.bounds.expect("primary_only bounds");
        assert_ne!(
            save_a_bounds, primary_first_save_bounds,
            "isolated A and primary bounds must be distinct so ref resolution target is observable"
        );

        // Standalone Overlay with explicit session_id resolves isolated session A's own ref.
        let RpcResult::Overlay { active, ids, .. } = engine
            .handle(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("iso-a-explicit".into()),
                        target: OverlayTarget::Ref {
                            ref_id: save_a_ref.clone(),
                        },
                        style: OverlayStyle::Box,
                        label: Some("A".into()),
                        color: None,
                        ttl_ms: None,
                        sticky: false,
                        dismissible: false,
                    }],
                    clear: true,
                }),
            )
            .unwrap()
        else {
            panic!("expected Overlay result");
        };
        assert_eq!(active, 1);
        assert_eq!(ids, vec!["iso-a-explicit"]);
        let rendered = backend
            .state
            .lock()
            .unwrap()
            .active_overlay_annotations
            .clone();
        assert_eq!(rendered.len(), 1);
        assert_eq!(
            rendered[0].geometry,
            ResolvedOverlayGeometry::Rect(save_a_bounds)
        );

        // Standalone Overlay bound via client_id (without explicit session_id) also resolves A's ref.
        let RpcResult::Overlay { active, .. } = engine
            .handle(
                Some(101),
                None,
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("iso-a-client-bound".into()),
                        target: OverlayTarget::Ref {
                            ref_id: save_a_ref.clone(),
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
            .unwrap()
        else {
            panic!("expected Overlay result");
        };
        assert_eq!(active, 1);
        let rendered = backend
            .state
            .lock()
            .unwrap()
            .active_overlay_annotations
            .clone();
        assert_eq!(
            rendered[0].geometry,
            ResolvedOverlayGeometry::Rect(save_a_bounds)
        );

        // Isolated session A cannot resolve sibling isolated session B's ref.
        let sibling_err = engine
            .handle(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("should-fail-sibling".into()),
                        target: OverlayTarget::Ref { ref_id: b_only_ref },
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
            .unwrap_err();
        assert_eq!(sibling_err.code, ErrorCode::StaleRef);

        // Isolated session A cannot resolve the shared/primary session's ref.
        let shared_err = engine
            .handle(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("should-fail-shared".into()),
                        target: OverlayTarget::Ref {
                            ref_id: primary_only_ref.clone(),
                        },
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
            .unwrap_err();
        assert_eq!(shared_err.code, ErrorCode::StaleRef);

        // Existing overlay remains intact after failed cross-session ref resolution.
        let rendered = backend
            .state
            .lock()
            .unwrap()
            .active_overlay_annotations
            .clone();
        assert_eq!(rendered.len(), 1);
        assert_eq!(rendered[0].id, "iso-a-client-bound");

        // Standalone Overlay renews the isolated session's lease TTL.
        clock.advance(Duration::minutes(5));
        engine
            .handle(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("iso-a-renew".into()),
                        target: OverlayTarget::Ref { ref_id: save_a_ref },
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
            .unwrap();
        let RpcResult::Status(status) = engine.handle(None, None, None, RpcMethod::Status).unwrap()
        else {
            panic!("expected Status");
        };
        let renewed_a = status
            .isolated_sessions
            .iter()
            .find(|l| l.session_id == lease_a.session_id)
            .expect("isolated session A still active");
        assert!(
            renewed_a.expires_at > lease_a.expires_at,
            "standalone Overlay must renew isolated session TTL"
        );

        // Primary (non-isolated) standalone Overlay still resolves from the shared ref store.
        engine
            .handle(
                Some(10),
                Some(&primary_lease.session_id),
                Some("primary-user"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("primary-ref".into()),
                        target: OverlayTarget::Ref {
                            ref_id: primary_only_ref,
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
            .unwrap();
        let rendered = backend
            .state
            .lock()
            .unwrap()
            .active_overlay_annotations
            .clone();
        assert_eq!(rendered.len(), 1);
        assert_eq!(
            rendered[0].geometry,
            ResolvedOverlayGeometry::Rect(primary_only_bounds)
        );
    }

    #[test]
    fn isolated_overlay_guards_expired_and_stopped_sessions_and_audits_session_id() {
        let dir = TempDir::new().unwrap();
        let state_dir = dir.path().join("state");
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        {
            let mut st = backend.state.lock().unwrap();
            st.supports_isolated_outputs = true;
            st.lru_refs = Some(crate::SnapshotRefLru::default());
        }
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(dir.path().join("policy.toml")),
            AuditLog::new(&state_dir),
        );

        let RpcResult::Session { lease: lease_a, .. } = engine
            .handle(
                Some(101),
                None,
                Some("worker-a"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-audit-a".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session A");
        };

        let RpcResult::Snapshot(snap_a) = engine
            .handle(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        else {
            panic!("expected Snapshot A");
        };
        let save_a_ref = snap_a.root.children[1].ref_id.clone();

        // Slow-RPC audit entries record session_id for both explicit and client-bound isolated calls.
        let slow_start = Instant::now()
            .checked_sub(StdDuration::from_millis(SLOW_RPC_AUDIT_MS + 10))
            .expect("monotonic clock past 260ms");
        engine
            .handle_inner(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("slow-explicit".into()),
                        target: OverlayTarget::Ref {
                            ref_id: save_a_ref.clone(),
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
                slow_start,
            )
            .unwrap();
        engine
            .handle_inner(
                Some(101),
                None,
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("slow-client-bound".into()),
                        target: OverlayTarget::Ref {
                            ref_id: save_a_ref.clone(),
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
                slow_start,
            )
            .unwrap();

        let audit_path = state_dir.join("events.jsonl");
        let log_text = std::fs::read_to_string(&audit_path).expect("audit log written");
        let overlay_events: Vec<serde_json::Value> = log_text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|v: &serde_json::Value| v["event"] == "overlay" && v["rpc"] == "overlay")
            .collect();
        assert_eq!(overlay_events.len(), 2);
        for ev in &overlay_events {
            assert_eq!(
                ev["session_id"].as_str(),
                Some(lease_a.session_id.as_str()),
                "slow overlay audit event must record session_id: {ev}"
            );
            assert!(
                ev["duration_ms"].as_u64().unwrap_or(0) >= SLOW_RPC_AUDIT_MS,
                "expected duration_ms >= SLOW_RPC_AUDIT_MS: {ev}"
            );
        }

        // Expired isolated session returns NotFound for standalone Overlay (both Ref and clear-only).
        clock.advance(Duration::minutes(11));
        let expired_ref_err = engine
            .handle(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("after-expire".into()),
                        target: OverlayTarget::Ref { ref_id: save_a_ref },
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
            .unwrap_err();
        assert_eq!(expired_ref_err.code, ErrorCode::NotFound);

        let expired_clear_err = engine
            .handle(
                Some(101),
                Some(&lease_a.session_id),
                Some("worker-a"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![],
                    clear: true,
                }),
            )
            .unwrap_err();
        assert_eq!(expired_clear_err.code, ErrorCode::NotFound);

        // Stopped isolated session returns StoppedByUser for standalone Overlay.
        let RpcResult::Session {
            lease: stopped_lease,
            ..
        } = engine
            .handle(
                Some(201),
                None,
                Some("worker-stop"),
                RpcMethod::SessionStart(SessionStartParams {
                    output_name: Some("AD-stop-overlay".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session to stop");
        };
        assert!(engine.trigger_stop(Some("owner")));
        let stopped_err = engine
            .handle(
                Some(201),
                Some(&stopped_lease.session_id),
                Some("worker-stop"),
                RpcMethod::Overlay(OverlayParams {
                    items: vec![desktop_proto::OverlayItem {
                        id: Some("after-stop".into()),
                        target: OverlayTarget::Point { x: 10.0, y: 10.0 },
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
            .unwrap_err();
        assert_eq!(stopped_err.code, ErrorCode::StoppedByUser);
    }

    #[tokio::test]
    async fn ended_and_disconnected_isolated_sessions_fail_closed_across_rpcs_binary_screenshot_and_stream()
     {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().supports_isolated_outputs = true;
        let engine = DesktopEngine::new(
            backend.clone(),
            clock.clone(),
            PolicyStore::new(dir.path().join("policy.toml")),
            AuditLog::new(&dir.path().join("state")),
        );

        let assert_no_primary_lease = |engine: &DesktopEngine, ctx: &str| {
            let RpcResult::Status(st) = engine.handle(None, None, None, RpcMethod::Status).unwrap()
            else {
                panic!("expected Status");
            };
            assert!(
                st.active_lease.is_none(),
                "{ctx}: stale isolated session_id must not auto-acquire a primary lease (got {:?})",
                st.active_lease
            );
        };

        let assert_rejected_not_found = |err: RpcError, ctx: &str| {
            assert_eq!(
                err.code,
                ErrorCode::NotFound,
                "{ctx}: expected NotFound, got {err:?}"
            );
            assert!(
                err.next.as_deref().is_some_and(|n| !n.trim().is_empty()),
                "{ctx}: expected actionable next hint, got {err:?}"
            );
        };

        // 1. Explicit SessionEnd on an isolated session fails closed on all subsequent scoped calls.
        let RpcResult::Session {
            lease: ended_lease, ..
        } = engine
            .handle(
                Some(401),
                None,
                Some("worker-end"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-fail-closed-end".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session");
        };
        let ended_sid = ended_lease.session_id.clone();

        let RpcResult::Released { message } = engine
            .handle(
                Some(401),
                Some(&ended_sid),
                Some("worker-end"),
                RpcMethod::SessionEnd,
            )
            .unwrap()
        else {
            panic!("expected Released");
        };
        assert!(message.contains("AD-fail-closed-end"));

        // Scoped handle RPCs: Act, Snapshot, ListWindows all fail closed without acquiring primary lease.
        let act_err = engine
            .handle(
                Some(401),
                Some(&ended_sid),
                Some("worker-end"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap_err();
        assert_rejected_not_found(act_err, "ended Act");
        assert_no_primary_lease(&engine, "ended Act");

        let snap_err = engine
            .handle(
                None,
                Some(&ended_sid),
                Some("http-worker-end"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_rejected_not_found(snap_err, "ended Snapshot");
        assert_no_primary_lease(&engine, "ended Snapshot");

        let wins_err = engine
            .handle(
                Some(401),
                Some(&ended_sid),
                Some("worker-end"),
                RpcMethod::ListWindows(ListWindowsParams::default()),
            )
            .unwrap_err();
        assert_rejected_not_found(wins_err, "ended ListWindows");
        assert_no_primary_lease(&engine, "ended ListWindows");

        // Binary screenshot endpoint fails closed.
        let shot_err = engine
            .capture_screenshot_binary(
                Some(401),
                Some(&ended_sid),
                Some("worker-end"),
                &ScreenshotParams::default(),
            )
            .unwrap_err();
        assert_rejected_not_found(shot_err, "ended capture_screenshot_binary");
        assert_no_primary_lease(&engine, "ended capture_screenshot_binary");

        // Stream subscription fails closed.
        let stream_err = engine
            .subscribe_stream_for_request(Some(401), Some(&ended_sid), StreamParams::default())
            .err()
            .expect("ended isolated session must reject subscribe_stream_for_request");
        assert_rejected_not_found(stream_err, "ended subscribe_stream_for_request");
        assert_no_primary_lease(&engine, "ended subscribe_stream_for_request");

        // Repeated SessionEnd with the already-ended isolated session_id stays idempotent.
        let RpcResult::Released { .. } = engine
            .handle(
                Some(401),
                Some(&ended_sid),
                Some("worker-end"),
                RpcMethod::SessionEnd,
            )
            .unwrap()
        else {
            panic!("expected idempotent Released for repeated SessionEnd");
        };

        // 2. act(release_after = true) on an isolated session also records its ID as ended.
        let RpcResult::Session {
            lease: release_after_lease,
            ..
        } = engine
            .handle(
                Some(402),
                None,
                Some("worker-release-after"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-fail-closed-ra".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session");
        };
        let ra_sid = release_after_lease.session_id.clone();
        let RpcResult::Act(act_res) = engine
            .handle(
                Some(402),
                Some(&ra_sid),
                Some("worker-release-after"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    release_after: true,
                    ..ActParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Act result");
        };
        assert!(act_res.released);
        let ra_err = engine
            .handle(
                Some(402),
                Some(&ra_sid),
                Some("worker-release-after"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_rejected_not_found(ra_err, "release_after Snapshot");
        assert_no_primary_lease(&engine, "release_after Snapshot");

        // 3. on_client_disconnect on an isolated session fails closed on all subsequent calls.
        let RpcResult::Session {
            lease: disc_lease, ..
        } = engine
            .handle(
                Some(403),
                None,
                Some("worker-disc"),
                RpcMethod::SessionStart(SessionStartParams {
                    isolated_output: true,
                    output_name: Some("AD-fail-closed-disc".into()),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected isolated Session");
        };
        let disc_sid = disc_lease.session_id.clone();
        engine.on_client_disconnect(403);

        let disc_act_err = engine
            .handle(
                None,
                Some(&disc_sid),
                Some("worker-disc-http"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Sleep {
                        ms: 1,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap_err();
        assert_rejected_not_found(disc_act_err, "disconnected Act");
        assert_no_primary_lease(&engine, "disconnected Act");

        let disc_snap_err = engine
            .handle(
                Some(403),
                Some(&disc_sid),
                Some("worker-disc"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_rejected_not_found(disc_snap_err, "disconnected Snapshot");
        assert_no_primary_lease(&engine, "disconnected Snapshot");

        let disc_wins_err = engine
            .handle(
                Some(403),
                Some(&disc_sid),
                Some("worker-disc"),
                RpcMethod::ListWindows(ListWindowsParams::default()),
            )
            .unwrap_err();
        assert_rejected_not_found(disc_wins_err, "disconnected ListWindows");
        assert_no_primary_lease(&engine, "disconnected ListWindows");

        let disc_shot_err = engine
            .capture_screenshot_binary(
                None,
                Some(&disc_sid),
                Some("worker-disc-http"),
                &ScreenshotParams::default(),
            )
            .unwrap_err();
        assert_rejected_not_found(disc_shot_err, "disconnected capture_screenshot_binary");
        assert_no_primary_lease(&engine, "disconnected capture_screenshot_binary");

        let disc_stream_err = engine
            .subscribe_stream_for_request(None, Some(&disc_sid), StreamParams::default())
            .err()
            .expect("disconnected isolated session must reject subscribe_stream_for_request");
        assert_rejected_not_found(disc_stream_err, "disconnected subscribe_stream_for_request");
        assert_no_primary_lease(&engine, "disconnected subscribe_stream_for_request");

        // Repeated SessionEnd with the disconnected isolated session_id remains idempotent.
        let RpcResult::Released { .. } = engine
            .handle(
                Some(403),
                Some(&disc_sid),
                Some("worker-disc"),
                RpcMethod::SessionEnd,
            )
            .unwrap()
        else {
            panic!("expected idempotent Released for disconnected isolated SessionEnd");
        };

        // 4. Primary-session PolicyMode::Open auto-reacquire behavior is unchanged, and a stale
        //    repeated SessionEnd for an old isolated session_id must not tear down a primary lease
        //    later held by the same client_id.
        let RpcResult::Session {
            lease: primary_lease,
            ..
        } = engine
            .handle(
                Some(401),
                None,
                Some("primary-owner"),
                RpcMethod::SessionStart(SessionStartParams::default()),
            )
            .unwrap()
        else {
            panic!("expected primary Session");
        };
        let primary_sid = primary_lease.session_id.clone();

        // Stale repeated SessionEnd with client 401's old isolated session_id must not drop primary.
        let RpcResult::Released { .. } = engine
            .handle(
                Some(401),
                Some(&ended_sid),
                Some("worker-end"),
                RpcMethod::SessionEnd,
            )
            .unwrap()
        else {
            panic!("expected idempotent Released");
        };
        let RpcResult::Status(st) = engine.handle(None, None, None, RpcMethod::Status).unwrap()
        else {
            panic!("expected Status");
        };
        assert_eq!(
            st.active_lease.as_ref().map(|l| l.session_id.as_str()),
            Some(primary_sid.as_str()),
            "stale isolated SessionEnd must not release an unrelated primary lease"
        );

        // End the primary session normally, then verify PolicyMode::Open still auto-reacquires.
        let RpcResult::Released { .. } = engine
            .handle(
                Some(401),
                Some(&primary_sid),
                Some("primary-owner"),
                RpcMethod::SessionEnd,
            )
            .unwrap()
        else {
            panic!("expected primary Released");
        };
        let RpcResult::Snapshot(_) = engine
            .handle(
                Some(401),
                Some(&primary_sid),
                Some("primary-owner"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap()
        else {
            panic!("expected Snapshot to auto-reacquire primary session in PolicyMode::Open");
        };
        let RpcResult::Status(st_after) =
            engine.handle(None, None, None, RpcMethod::Status).unwrap()
        else {
            panic!("expected Status");
        };
        assert!(
            st_after.active_lease.is_some(),
            "primary session should auto-reacquire in PolicyMode::Open"
        );
    }

    #[test]
    fn ended_isolated_sessions_queue_is_bounded() {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(MockClock::new(chrono::Utc::now()));
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        backend.state.lock().unwrap().supports_isolated_outputs = true;
        let engine = DesktopEngine::new(
            backend,
            clock,
            PolicyStore::new(dir.path().join("policy.toml")),
            AuditLog::new(&dir.path().join("state")),
        );

        let total = MAX_REMEMBERED_TERMINATED_ISOLATED_SESSIONS + 5;
        let mut sids = Vec::with_capacity(total);
        for i in 0..total {
            let cid = 1000 + i as u64;
            let RpcResult::Session { lease, .. } = engine
                .handle(
                    Some(cid),
                    None,
                    Some("worker-bounded"),
                    RpcMethod::SessionStart(SessionStartParams {
                        isolated_output: true,
                        ..SessionStartParams::default()
                    }),
                )
                .unwrap()
            else {
                panic!("expected isolated Session");
            };
            sids.push(lease.session_id.clone());
            if i % 2 == 0 {
                engine
                    .handle(
                        Some(cid),
                        Some(&lease.session_id),
                        Some("worker-bounded"),
                        RpcMethod::SessionEnd,
                    )
                    .unwrap();
            } else {
                engine.on_client_disconnect(cid);
            }
        }

        {
            let st = engine.state.lock().unwrap();
            assert_eq!(
                st.ended_isolated_sessions.len(),
                MAX_REMEMBERED_TERMINATED_ISOLATED_SESSIONS
            );
            assert!(
                !st.ended_isolated_sessions.iter().any(|s| s == &sids[0]),
                "oldest ended isolated session ID should be evicted once capacity is exceeded"
            );
            assert!(
                st.ended_isolated_sessions
                    .iter()
                    .any(|s| s == sids.last().unwrap()),
                "newest ended isolated session ID should be retained"
            );
        }

        // Most recently ended isolated session still fails closed with NotFound.
        let latest_err = engine
            .handle(
                None,
                Some(sids.last().unwrap()),
                Some("worker-bounded"),
                RpcMethod::Snapshot(SnapshotParams::default()),
            )
            .unwrap_err();
        assert_eq!(latest_err.code, ErrorCode::NotFound);
    }
}
