//! Opt-in Chromium DevTools Protocol (CDP) fast lane (`#![forbid(unsafe_code)]`).
//!
//! Wraps any [`PlatformBackend`] (`MacOsBackend`, `LinuxBackend`, `MockBackend`) and accelerates
//! supported Chromium-family browsers (Helium, Google Chrome, Brave, Arc, Chromium, Edge,
//! Vivaldi) via loopback `DevToolsActivePort` or explicit loopback `[browser.endpoints]` in
//! `policy.toml`, while enforcing strict origin isolation, least-privilege CDP commands,
//! default-on secret redaction, single-flight connection discipline, and transparent fallback to
//! the inner OS Accessibility backend.

pub mod cdp;
pub mod security;
pub mod ws;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use desktop_proto::{
    AppInfo, BrowserFastLaneConfig, ClickMode, DisplayInfo, ErrorCode, FindParams, FocusMode,
    ImageFormat, KeyCombo, MAX_READ_TEXT_CHARS, Modifiers, MouseButton, PermissionsStatus, Point,
    PolicyConfig, ReadTextMode, ReadTextResult, RpcError, ScreenState, ScreenshotTarget,
    ScrollDirection, Snapshot, SnapshotParams, TextMethod, WindowInfo, truncate_read_text,
};

use crate::backend::{
    ActionBatchGuard, AnnotateBox, FastFindResult, PlatformBackend, RawFrame, RawScreenshot,
    ResolvedOverlayItem, ResolvedRef, StepExecInfo, Timestamp, VisualSample, VisualSource,
};
use crate::browser::cdp::{CdpConnection, CdpRefEntry, viewport_to_global_rect};
use crate::browser::security::{
    CdpEndpoint, CdpTargetInfo, OriginDecision, SECRET_REDACTED_VALUE, discover_cdp_endpoint,
    evaluate_target_url, is_browser_ref, is_browser_snapshot_id, match_page_target,
    match_supported_browser,
};
use crate::kill_switch::PauseReason;
use crate::policy::PolicyStore;
use crate::ref_store::{DEFAULT_REF_SNAPSHOT_CAPACITY, SnapshotRefLru};
use crate::stream_hub::{LiveFrameSink, LiveStreamHandle};
use crate::tree::find_in_snapshot;

/// Short backoff after a transient transport error (e.g. browser not running or port closed).
const CONNECT_FAILURE_BACKOFF: Duration = Duration::from_secs(5);
/// Escalating backoff schedule after Chromium M144+ rejects or times out a WebSocket consent
/// handshake ("Allow remote debugging?" dismissed/denied), so unattended sessions never stall
/// for 15s and re-trigger the modal every 5 minutes (5m -> 15m -> 30m -> 60m cap).
const CONSENT_REJECTION_BACKOFFS: &[Duration] = &[
    Duration::from_secs(5 * 60),
    Duration::from_secs(15 * 60),
    Duration::from_secs(30 * 60),
    Duration::from_secs(60 * 60),
];

fn is_consent_connect_error(err: &RpcError) -> bool {
    err.message.starts_with("CDP WebSocket upgrade rejected:")
        || (err.code == ErrorCode::Timeout && err.message.starts_with("CDP WebSocket handshake"))
}

fn consent_backoff_for_failures(consecutive_failures: u32) -> Duration {
    let idx = (consecutive_failures as usize).min(CONSENT_REJECTION_BACKOFFS.len() - 1);
    CONSENT_REJECTION_BACKOFFS[idx]
}

#[cfg(test)]
fn backoff_for_connect_error(err: &RpcError, prior_consent_failures: u32) -> Duration {
    if is_consent_connect_error(err) {
        consent_backoff_for_failures(prior_consent_failures)
    } else {
        CONNECT_FAILURE_BACKOFF
    }
}

struct PoolEntry {
    conn: Option<CdpConnection>,
    backoff_until: Option<Instant>,
    consecutive_consent_failures: u32,
}

impl PoolEntry {
    fn new() -> Self {
        Self {
            conn: None,
            backoff_until: None,
            consecutive_consent_failures: 0,
        }
    }

    fn record_connect_success(&mut self, conn: CdpConnection) {
        self.conn = Some(conn);
        self.backoff_until = None;
        self.consecutive_consent_failures = 0;
    }

    /// Record a failed cold connect attempt and return the backoff duration applied (or `None`
    /// when aborted by user stop, which never penalizes reconnect backoff).
    fn record_connect_error(&mut self, err: &RpcError, now: Instant) -> Option<Duration> {
        if err.code == ErrorCode::StoppedByUser {
            return None;
        }
        let backoff = if is_consent_connect_error(err) {
            let dur = consent_backoff_for_failures(self.consecutive_consent_failures);
            self.consecutive_consent_failures = self.consecutive_consent_failures.saturating_add(1);
            dur
        } else {
            CONNECT_FAILURE_BACKOFF
        };
        self.backoff_until = Some(now + backoff);
        Some(backoff)
    }
}

/// Thread-safe LRU store for CDP `@bN` browser refs, scoped by the active per-session isolated
/// output (`current_session_output()`) with a shared monotonic `@bN` allocator so concurrent
/// workers on distinct outputs never evict or cross-resolve each other's browser refs.
struct BrowserRefStore {
    capacity: usize,
    next_ref_seq: AtomicUsize,
    scopes: Mutex<HashMap<Option<String>, SnapshotRefLru<CdpRefEntry>>>,
}

impl BrowserRefStore {
    fn new() -> Self {
        Self::with_capacity(DEFAULT_REF_SNAPSHOT_CAPACITY)
    }

    fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            next_ref_seq: AtomicUsize::new(1),
            scopes: Mutex::new(HashMap::new()),
        }
    }

    fn current_scope_key() -> Option<String> {
        crate::backend::current_session_output().map(|o| o.name)
    }

    fn alloc_ref_start(&self, count: usize) -> usize {
        let n = count.max(1);
        self.next_ref_seq.fetch_add(n, Ordering::Relaxed)
    }

    fn insert(&self, snapshot_id: impl Into<String>, entries: HashMap<String, CdpRefEntry>) {
        let key = Self::current_scope_key();
        let cap = self.capacity;
        let mut scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        scopes
            .entry(key)
            .or_insert_with(|| SnapshotRefLru::with_capacity(cap))
            .insert(snapshot_id, entries);
    }

    fn alias_refs(&self, snapshot_id: &str, aliases: &[(String, String)]) {
        let key = Self::current_scope_key();
        let mut scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(lru) = scopes.get_mut(&key) {
            lru.alias_refs(snapshot_id, aliases);
        }
    }

    fn get(&self, ref_id: &str) -> Option<CdpRefEntry> {
        let key = Self::current_scope_key();
        let mut scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        scopes
            .get_mut(&key)
            .and_then(|lru| lru.get(ref_id))
            .cloned()
    }

    fn remove_scope(&self, output_name: &str) {
        self.scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&Some(output_name.to_string()));
    }
}

/// Decorator implementing [`PlatformBackend`] that transparently routes eligible Chromium
/// browser windows through a local loopback CDP fast lane (`@bN` refs) and falls back cleanly
/// to the inner OS Accessibility backend everywhere else.
pub struct BrowserFastLaneBackend {
    inner: Arc<dyn PlatformBackend>,
    policy: PolicyStore,
    home_dir: Option<PathBuf>,
    refs: BrowserRefStore,
    next_snapshot_seq: AtomicU64,
    /// Per-endpoint mutexes so dialing one browser (e.g. waiting for a human to click Allow on
    /// Chromium M144+'s consent dialog) never stalls policy teardown or other browser endpoints.
    pool: Mutex<HashMap<String, Arc<Mutex<PoolEntry>>>>,
}

impl BrowserFastLaneBackend {
    #[must_use]
    pub fn new(inner: Arc<dyn PlatformBackend>, policy: PolicyStore) -> Self {
        let home_dir = std::env::var_os("HOME").map(PathBuf::from);
        Self::with_home_dir(inner, policy, home_dir)
    }

    #[must_use]
    pub fn with_home_dir(
        inner: Arc<dyn PlatformBackend>,
        policy: PolicyStore,
        home_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            inner,
            policy,
            home_dir,
            refs: BrowserRefStore::new(),
            next_snapshot_seq: AtomicU64::new(1),
            pool: Mutex::new(HashMap::new()),
        }
    }

    fn load_policy_best_effort(&self) -> PolicyConfig {
        let cfg = self.policy.load().unwrap_or_default();
        if !cfg.browser.enabled {
            // Immediately release any cached CDP connections when toggled off.
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if !pool.is_empty() {
                pool.clear();
            }
        }
        cfg
    }

    fn next_snapshot_id(&self) -> String {
        let seq = self.next_snapshot_seq.fetch_add(1, Ordering::Relaxed);
        format!("b{seq}")
    }

    fn resolve_target_window(
        &self,
        window_id: Option<u32>,
        app: Option<&str>,
    ) -> Option<WindowInfo> {
        let windows = self.inner.windows(None).ok()?;
        if let Some(wid) = window_id {
            return windows.into_iter().find(|w| w.id == wid);
        }
        select_browser_window(&windows, app).cloned()
    }

    fn with_connection<T, F>(&self, endpoint: &CdpEndpoint, f: F) -> Result<T, RpcError>
    where
        F: FnOnce(&mut CdpConnection) -> Result<T, RpcError>,
    {
        self.check_not_stopped()?;
        let key = endpoint.pool_key();
        let entry_lock = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(
                pool.entry(key)
                    .or_insert_with(|| Arc::new(Mutex::new(PoolEntry::new()))),
            )
        };
        let mut entry = entry_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.check_not_stopped()?;
        let now = Instant::now();
        if entry.conn.is_none() && entry.backoff_until.is_some_and(|until| now < until) {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP endpoint in temporary reconnect backoff",
            ));
        }

        if entry.conn.is_none() {
            let stop_flag = self.inner.stop_flag();
            match CdpConnection::connect(endpoint, Some(stop_flag.as_ref())) {
                Ok(conn) => {
                    entry.record_connect_success(conn);
                }
                Err(err) => {
                    entry.record_connect_error(&err, Instant::now());
                    return Err(err);
                }
            }
        }

        let conn = entry.conn.as_mut().expect("checked connected above");
        let res = f(conn);
        // Only tear down the persistent socket and apply reconnect backoff when the WebSocket
        // transport itself broke (never on normal CDP JSON-RPC errors like detached DOM nodes).
        if conn.is_transport_broken() {
            entry.conn = None;
            entry.backoff_until = Some(Instant::now() + CONNECT_FAILURE_BACKOFF);
        }
        res
    }

    fn verify_live_target_origin(
        conn: &mut CdpConnection,
        target_id: &str,
        expected_origin: Option<&str>,
        browser_cfg: &BrowserFastLaneConfig,
    ) -> Result<CdpTargetInfo, RpcError> {
        let targets = conn.get_targets()?;
        let Some(target) = targets
            .into_iter()
            .find(|t| t.target_id == target_id && t.target_type == "page")
        else {
            conn.detach_target(target_id);
            return Err(RpcError::with_next(
                ErrorCode::StaleRef,
                "browser tab closed or detached",
                "Take a fresh snapshot or find to target the current tab.",
            ));
        };
        match evaluate_target_url(&target.url, browser_cfg) {
            OriginDecision::Allow { canonical_origin } => {
                if let Some(expected) = expected_origin
                    && expected != canonical_origin
                {
                    conn.detach_target(target_id);
                    return Err(RpcError::with_next(
                        ErrorCode::StaleRef,
                        format!("browser tab navigated from {expected} to {canonical_origin}"),
                        "Take a fresh snapshot or find for the new origin.",
                    ));
                }
                Ok(target)
            }
            OriginDecision::Deny { reason } => {
                conn.detach_target(target_id);
                Err(RpcError::with_next(
                    ErrorCode::PolicyDenied,
                    format!("browser tab navigated to a disallowed origin: {reason}"),
                    "Adjust [browser] allow_origins/deny_origins in policy.toml or fall back to OS Accessibility.",
                ))
            }
        }
    }

    fn is_app_denied(policy: &PolicyConfig, app: &AppInfo) -> bool {
        policy
            .deny_apps
            .iter()
            .any(|rule| app.matches_policy_rule(rule))
    }

    fn try_cdp_snapshot(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
        ephemeral: bool,
    ) -> Result<Option<Snapshot>, RpcError> {
        let explicit_browser_root = params.root_ref.as_deref().is_some_and(is_browser_ref);
        // Explicit `@eN` root_ref drills into OS AX chrome (e.g. toolbar/omnibox).
        if params.root_ref.is_some() && !explicit_browser_root {
            return Ok(None);
        }

        let policy = self.load_policy_best_effort();
        if !policy.browser.enabled {
            if explicit_browser_root {
                return Err(RpcError::with_next(
                    ErrorCode::PolicyDenied,
                    "browser fast lane disabled while resolving browser root_ref",
                    "Take a fresh OS Accessibility snapshot or re-enable [browser].enabled in policy.toml.",
                ));
            }
            return Ok(None);
        }
        let effective_redact = redact_passwords || policy.browser.redact_secrets;

        let root_entry = if let Some(root_ref) = params.root_ref.as_deref() {
            Some(self.lookup_browser_ref(root_ref)?)
        } else {
            None
        };

        let Some(window) = (if let Some(ref entry) = root_entry {
            self.resolve_target_window(entry.window_id, Some(&entry.app.name))
        } else {
            self.resolve_target_window(params.window_id, params.app.as_deref())
        }) else {
            return Ok(None);
        };
        // Never touch DevToolsActivePort or open a WebSocket for an app in policy.deny_apps.
        if Self::is_app_denied(&policy, &window.app) {
            return Ok(None);
        }
        let Some(browser) = match_supported_browser(&window.app, &policy.browser) else {
            return Ok(None);
        };
        let Some(endpoint) = (if let Some(ref entry) = root_entry {
            Some(entry.endpoint.clone())
        } else {
            discover_cdp_endpoint(
                &window.app,
                browser,
                &policy.browser,
                self.home_dir.as_deref(),
                self.inner.is_macos(),
            )
        }) else {
            return Ok(None);
        };

        let snapshot_id = self.next_snapshot_id();
        let root_ax_id = root_entry.as_ref().map(|e| e.ax_node_id.clone());
        let root_target_id = root_entry.as_ref().map(|e| e.target_id.clone());
        let root_origin = root_entry.as_ref().map(|e| e.origin.clone());

        let result = self.with_connection(&endpoint, |conn| {
            let matched = if let Some(ref tid) = root_target_id {
                Self::verify_live_target_origin(conn, tid, root_origin.as_deref(), &policy.browser)?
            } else {
                let targets = conn.get_targets()?;
                match_page_target(&window.title, browser, &targets)
                    .cloned()
                    .ok_or_else(|| {
                        RpcError::new(ErrorCode::NotFound, "no unique matching CDP page target")
                    })?
            };

            let canonical_origin = match evaluate_target_url(&matched.url, &policy.browser) {
                OriginDecision::Allow { canonical_origin } => canonical_origin,
                OriginDecision::Deny { reason } => {
                    return Err(RpcError::new(ErrorCode::PolicyDenied, reason));
                }
            };

            let session_id = conn.attach_target(&matched.target_id)?;
            conn.build_snapshot(
                &session_id,
                &endpoint,
                &matched,
                &canonical_origin,
                &window,
                params,
                root_ax_id.as_deref(),
                effective_redact,
                snapshot_id.clone(),
                |count| {
                    if ephemeral {
                        1
                    } else {
                        self.refs.alloc_ref_start(count)
                    }
                },
            )
        });

        match result {
            Ok((snap, ref_map)) => {
                if !ephemeral && !ref_map.is_empty() {
                    self.refs.insert(snap.snapshot_id.clone(), ref_map);
                }
                Ok(Some(snap))
            }
            Err(err) => {
                if explicit_browser_root || err.code == ErrorCode::StoppedByUser {
                    return Err(err);
                }
                // Keep fallback logging at debug level without printing visited tab origins at
                // default info verbosity so denied/sensitive URLs are never written to daemon logs.
                tracing::debug!(
                    app = %window.app.name,
                    window_id = window.id,
                    code = ?err.code,
                    "CDP fast lane snapshot fell back to OS AX"
                );
                Ok(None)
            }
        }
    }

    fn lookup_browser_ref(&self, ref_id: &str) -> Result<CdpRefEntry, RpcError> {
        self.refs.get(ref_id).ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                format!("{ref_id} is no longer in the browser ref store"),
                "Take a fresh snapshot or find to get current element refs.",
            )
        })
    }

    fn check_not_stopped(&self) -> Result<(), RpcError> {
        if self.inner.stop_flag().load(Ordering::Acquire) {
            return Err(RpcError::with_next(
                ErrorCode::StoppedByUser,
                "aborted by user stop signal",
                "Start a fresh session after the user is ready.",
            ));
        }
        Ok(())
    }
}

impl PlatformBackend for BrowserFastLaneBackend {
    fn os_name(&self) -> &'static str {
        self.inner.os_name()
    }
    fn is_macos(&self) -> bool {
        self.inner.is_macos()
    }
    fn host_name(&self) -> String {
        self.inner.host_name()
    }
    fn permissions(&self) -> PermissionsStatus {
        self.inner.permissions()
    }
    fn request_permissions(&self) -> PermissionsStatus {
        self.inner.request_permissions()
    }
    fn screen_state(&self) -> ScreenState {
        self.inner.screen_state()
    }
    fn wake_display(&self) -> Result<bool, RpcError> {
        self.inner.wake_display()
    }
    fn set_display_awake(&self, active: bool) {
        self.inner.set_display_awake(active);
    }
    fn release_warm_stream(&self, immediate: bool) {
        self.inner.release_warm_stream(immediate);
    }
    fn invalidate_caches(&self) {
        self.inner.invalidate_caches();
    }
    fn create_session_output(
        &self,
        session_id: &str,
        requested_name: Option<&str>,
    ) -> Result<crate::backend::SessionOutput, RpcError> {
        self.inner.create_session_output(session_id, requested_name)
    }
    fn remove_session_output(
        &self,
        output: &crate::backend::SessionOutput,
    ) -> Result<(), RpcError> {
        self.refs.remove_scope(&output.name);
        self.inner.remove_session_output(output)
    }
    fn set_overlay(&self, text: Option<&str>) {
        self.inner.set_overlay(text);
    }
    fn set_overlay_annotations(&self, items: &[ResolvedOverlayItem]) -> Result<(), RpcError> {
        self.inner.set_overlay_annotations(items)
    }
    fn clear_overlay_annotations(&self) -> Result<(), RpcError> {
        self.inner.clear_overlay_annotations()
    }
    fn take_dismissed_overlay_ids(&self) -> Vec<String> {
        self.inner.take_dismissed_overlay_ids()
    }
    fn set_external_excluded_windows(&self, window_ids: &[u32]) {
        self.inner.set_external_excluded_windows(window_ids);
    }
    fn set_control_active(&self, active: bool) {
        self.inner.set_control_active(active);
    }
    fn configure_yield_pause(&self, enabled: bool, deadband_px: f64) {
        self.inner.configure_yield_pause(enabled, deadband_px);
    }
    fn is_paused(&self) -> bool {
        self.inner.is_paused()
    }
    fn pause_reason(&self) -> Option<PauseReason> {
        self.inner.pause_reason()
    }
    fn resume_control(&self) -> bool {
        self.inner.resume_control()
    }
    fn set_overlay_paused(&self, paused: bool) {
        self.inner.set_overlay_paused(paused);
    }
    fn confirm_dialog(&self, title: &str, message: &str) -> Result<bool, RpcError> {
        self.inner.confirm_dialog(title, message)
    }
    fn confirm_step_nonblocking(
        &self,
        title: &str,
        message: &str,
        target_label: &str,
    ) -> Result<bool, RpcError> {
        self.inner
            .confirm_step_nonblocking(title, message, target_label)
    }
    fn prompt_secret(
        &self,
        params: &desktop_proto::RequestSecretPromptParams,
        timeout: Duration,
        cancel: Arc<crate::backend::SecretPromptCancel>,
    ) -> Result<desktop_proto::SecretPromptResult, RpcError> {
        self.inner.prompt_secret(params, timeout, cancel)
    }
    fn stop_flag(&self) -> Arc<AtomicBool> {
        self.inner.stop_flag()
    }
    fn take_stop_triggered_at(&self) -> Option<Timestamp> {
        self.inner.take_stop_triggered_at()
    }
    fn displays(&self) -> Result<Vec<DisplayInfo>, RpcError> {
        self.inner.displays()
    }
    fn windows(&self, app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError> {
        self.inner.windows(app_filter)
    }
    fn focused_app(&self) -> Result<Option<AppInfo>, RpcError> {
        self.inner.focused_app()
    }
    fn app_at_point(&self, point: Point) -> Result<Option<AppInfo>, RpcError> {
        self.inner.app_at_point(point)
    }
    fn occluding_overlays_in_rect(
        &self,
        rect: desktop_proto::Rect,
        exclude_pid: Option<u32>,
    ) -> Vec<crate::backend::OccludingOverlay> {
        self.inner.occluding_overlays_in_rect(rect, exclude_pid)
    }
    fn occluding_overlays_at_point(
        &self,
        point: Point,
        exclude_pid: Option<u32>,
    ) -> Vec<crate::backend::OccludingOverlay> {
        self.inner.occluding_overlays_at_point(point, exclude_pid)
    }
    fn find_app(&self, query: &str) -> Result<Option<AppInfo>, RpcError> {
        self.inner.find_app(query)
    }
    fn open_app(&self, app: &str, focus_mode: FocusMode) -> Result<AppInfo, RpcError> {
        self.inner.open_app(app, focus_mode)
    }
    fn default_url_app(&self, url: &str) -> Result<Option<AppInfo>, RpcError> {
        self.inner.default_url_app(url)
    }
    fn open_url(&self, url: &str, background: bool) -> Result<(), RpcError> {
        self.inner.open_url(url, background)
    }
    fn default_file_app(&self, path: &str) -> Result<Option<AppInfo>, RpcError> {
        self.inner.default_file_app(path)
    }
    fn open_file(
        &self,
        path: &str,
        app: Option<&str>,
        reveal: bool,
        background: bool,
    ) -> Result<(), RpcError> {
        self.inner.open_file(path, app, reveal, background)
    }
    fn focus_window(&self, window_id: u32) -> Result<WindowInfo, RpcError> {
        self.inner.focus_window(window_id)
    }
    fn move_window(
        &self,
        window_id: u32,
        position: Option<Point>,
        size: Option<(f64, f64)>,
        focus_mode: FocusMode,
    ) -> Result<(WindowInfo, bool), RpcError> {
        self.inner
            .move_window(window_id, position, size, focus_mode)
    }

    fn snapshot(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
    ) -> Result<Snapshot, RpcError> {
        if let Some(snap) = self.try_cdp_snapshot(params, redact_passwords, false)? {
            return Ok(snap);
        }
        self.inner.snapshot(params, redact_passwords)
    }

    fn snapshot_ephemeral(
        &self,
        params: &SnapshotParams,
        redact_passwords: bool,
    ) -> Result<Snapshot, RpcError> {
        if let Some(snap) = self.try_cdp_snapshot(params, redact_passwords, true)? {
            return Ok(snap);
        }
        self.inner.snapshot_ephemeral(params, redact_passwords)
    }

    fn alias_snapshot_refs(&self, snapshot_id: &str, aliases: &[(String, String)]) {
        if is_browser_snapshot_id(snapshot_id) {
            self.refs.alias_refs(snapshot_id, aliases);
        } else {
            self.inner.alias_snapshot_refs(snapshot_id, aliases);
        }
    }

    fn find_elements(
        &self,
        params: &FindParams,
        redact_passwords: bool,
    ) -> Result<Option<FastFindResult>, RpcError> {
        let policy = self.load_policy_best_effort();
        if !policy.browser.enabled {
            return self.inner.find_elements(params, redact_passwords);
        }
        let Some(window) = self.resolve_target_window(params.window_id, params.app.as_deref())
        else {
            return self.inner.find_elements(params, redact_passwords);
        };
        if Self::is_app_denied(&policy, &window.app) {
            return self.inner.find_elements(params, redact_passwords);
        }
        let Some(browser) = match_supported_browser(&window.app, &policy.browser) else {
            return self.inner.find_elements(params, redact_passwords);
        };
        let Some(endpoint) = discover_cdp_endpoint(
            &window.app,
            browser,
            &policy.browser,
            self.home_dir.as_deref(),
            self.inner.is_macos(),
        ) else {
            return self.inner.find_elements(params, redact_passwords);
        };

        let effective_redact = redact_passwords || policy.browser.redact_secrets;
        let snap_params = SnapshotParams {
            app: params.app.clone(),
            window_id: Some(window.id),
            root_ref: None,
            max_depth: Some(24),
            max_nodes: Some(1_000),
            focus_mode: FocusMode::Background,
            include_bounds: false,
        };
        let snapshot_id = self.next_snapshot_id();
        let cdp_res = self.with_connection(&endpoint, |conn| {
            let targets = conn.get_targets()?;
            let matched = match_page_target(&window.title, browser, &targets)
                .cloned()
                .ok_or_else(|| {
                    RpcError::new(ErrorCode::NotFound, "no unique matching CDP page target")
                })?;
            let canonical_origin = match evaluate_target_url(&matched.url, &policy.browser) {
                OriginDecision::Allow { canonical_origin } => canonical_origin,
                OriginDecision::Deny { reason } => {
                    return Err(RpcError::new(ErrorCode::PolicyDenied, reason));
                }
            };
            let session_id = conn.attach_target(&matched.target_id)?;
            conn.build_snapshot(
                &session_id,
                &endpoint,
                &matched,
                &canonical_origin,
                &window,
                &snap_params,
                None,
                effective_redact,
                snapshot_id.clone(),
                |count| self.refs.alloc_ref_start(count),
            )
        });

        match cdp_res {
            Ok((snap, ref_map)) => {
                let matches =
                    find_in_snapshot(&snap, &params.query, params.role.as_deref(), params.limit);
                // Only insert matched refs into LRU so 0-match polls never evict prior refs.
                if !matches.is_empty() {
                    let matched_refs: HashMap<String, CdpRefEntry> = matches
                        .iter()
                        .filter_map(|m| {
                            ref_map
                                .get(&m.ref_id)
                                .cloned()
                                .map(|entry| (m.ref_id.clone(), entry))
                        })
                        .collect();
                    if !matched_refs.is_empty() {
                        self.refs.insert(snap.snapshot_id.clone(), matched_refs);
                    }
                }
                Ok(Some(FastFindResult {
                    snapshot_id: snap.snapshot_id,
                    app: snap.app,
                    window_id: snap.window_id,
                    matches,
                    truncated: snap.truncated,
                    total_nodes: snap.total_nodes,
                    emitted_nodes: snap.emitted_nodes,
                }))
            }
            Err(err) if err.code == ErrorCode::StoppedByUser => Err(err),
            Err(_) => self.inner.find_elements(params, redact_passwords),
        }
    }

    fn begin_action_batch(&self, focus_mode: FocusMode) -> Option<Box<dyn ActionBatchGuard>> {
        self.inner.begin_action_batch(focus_mode)
    }

    fn resolve_ref(&self, ref_id: &str) -> Result<ResolvedRef, RpcError> {
        if !is_browser_ref(ref_id) {
            return self.inner.resolve_ref(ref_id);
        }
        let policy = self.load_policy_best_effort();
        if !policy.browser.enabled {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                format!("browser fast lane disabled while resolving {ref_id}"),
                "Take a fresh OS Accessibility snapshot or re-enable [browser].enabled in policy.toml.",
            ));
        }
        let entry = self.lookup_browser_ref(ref_id)?;
        let live_bounds = self.with_connection(&entry.endpoint, |conn| {
            Self::verify_live_target_origin(
                conn,
                &entry.target_id,
                Some(&entry.origin),
                &policy.browser,
            )?;
            let Some(dom_id) = entry.backend_dom_node_id else {
                return Ok(entry.bounds);
            };
            let session_id = conn.attach_target(&entry.target_id)?;
            let vp = conn.node_viewport_rect(&session_id, dom_id)?;
            Ok(entry
                .window_bounds
                .map(|wb| viewport_to_global_rect(vp, wb, entry.viewport_inset))
                .or(Some(vp)))
        })?;
        Ok(ResolvedRef {
            ref_id: ref_id.to_string(),
            app: entry.app,
            window_id: entry.window_id,
            bounds: live_bounds,
            actions: entry.actions,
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
        self.inner
            .capture(target, format, annotate, focus_mode, max_width)
    }

    fn capture_raw_frame(
        &self,
        target: &ScreenshotTarget,
        format: ImageFormat,
        focus_mode: FocusMode,
        max_width: Option<u32>,
    ) -> Result<Option<Box<dyn RawFrame>>, RpcError> {
        self.inner
            .capture_raw_frame(target, format, focus_mode, max_width)
    }

    fn capture_visual_signature(
        &self,
        target: &ScreenshotTarget,
    ) -> Result<VisualSample, RpcError> {
        self.inner.capture_visual_signature(target)
    }

    fn capture_visual_signature_for_source(
        &self,
        target: &ScreenshotTarget,
        preferred: Option<VisualSource>,
    ) -> Result<VisualSample, RpcError> {
        self.inner
            .capture_visual_signature_for_source(target, preferred)
    }

    fn wait_for_ui_event(&self, pid: Option<u32>, timeout: Duration) {
        self.inner.wait_for_ui_event(pid, timeout);
    }

    fn wait_for_visual_frame(&self, target: &ScreenshotTarget, timeout: Duration) {
        self.inner.wait_for_visual_frame(target, timeout);
    }

    fn start_live_stream(
        &self,
        target: &ScreenshotTarget,
        max_fps: u8,
        sink: LiveFrameSink,
    ) -> Result<Option<Box<dyn LiveStreamHandle>>, RpcError> {
        self.inner.start_live_stream(target, max_fps, sink)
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
        if !is_browser_ref(ref_id) {
            return self
                .inner
                .click_ref(ref_id, button, count, mods, click_mode, focus_mode);
        }
        self.check_not_stopped()?;
        let policy = self.load_policy_best_effort();
        if !policy.browser.enabled {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                format!("browser fast lane disabled before clicking {ref_id}"),
                "Take a fresh OS Accessibility snapshot or re-enable [browser].enabled in policy.toml.",
            ));
        }
        let entry = self.lookup_browser_ref(ref_id)?;
        let dom_id = entry.backend_dom_node_id.ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                format!("{ref_id} has no backing DOM node id"),
                "Take a fresh snapshot or target an interactive DOM control.",
            )
        })?;
        let center = self.with_connection(&entry.endpoint, |conn| {
            Self::verify_live_target_origin(
                conn,
                &entry.target_id,
                Some(&entry.origin),
                &policy.browser,
            )?;
            let session_id = conn.attach_target(&entry.target_id)?;
            conn.click_node(&session_id, dom_id, button, count, mods, click_mode)
        })?;
        Ok(StepExecInfo {
            detail: format!("cdp clicked {ref_id} at ({:.0},{:.0})", center.x, center.y),
            used_background: true,
        })
    }

    fn click_point(
        &self,
        point: Point,
        button: MouseButton,
        count: u8,
        mods: Modifiers,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.inner
            .click_point(point, button, count, mods, focus_mode)
    }

    fn hover_point(&self, point: Point, focus_mode: FocusMode) -> Result<StepExecInfo, RpcError> {
        self.inner.hover_point(point, focus_mode)
    }

    fn drag(
        &self,
        from: Point,
        to: Point,
        mods: Modifiers,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.inner.drag(from, to, mods, focus_mode)
    }

    fn scroll(
        &self,
        point: Point,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.inner.scroll(point, direction, amount, focus_mode)
    }

    fn scroll_ref(
        &self,
        ref_id: &str,
        direction: ScrollDirection,
        amount: u32,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        if !is_browser_ref(ref_id) {
            return self.inner.scroll_ref(ref_id, direction, amount, focus_mode);
        }
        self.check_not_stopped()?;
        let policy = self.load_policy_best_effort();
        if !policy.browser.enabled {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                format!("browser fast lane disabled before scrolling {ref_id}"),
                "Take a fresh OS Accessibility snapshot or re-enable [browser].enabled in policy.toml.",
            ));
        }
        let entry = self.lookup_browser_ref(ref_id)?;
        let dom_id = entry.backend_dom_node_id.ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                format!("{ref_id} has no backing DOM node id"),
                "Take a fresh snapshot or scroll an explicit coordinate.",
            )
        })?;
        self.with_connection(&entry.endpoint, |conn| {
            Self::verify_live_target_origin(
                conn,
                &entry.target_id,
                Some(&entry.origin),
                &policy.browser,
            )?;
            let session_id = conn.attach_target(&entry.target_id)?;
            conn.scroll_node(&session_id, dom_id, direction, amount)
        })?;
        Ok(StepExecInfo {
            detail: format!("cdp scrolled {ref_id}"),
            used_background: true,
        })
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
        let Some(r) = ref_id.filter(|id| is_browser_ref(id)) else {
            return self
                .inner
                .set_text(ref_id, text, replace, submit, method, focus_mode);
        };
        self.check_not_stopped()?;
        let policy = self.load_policy_best_effort();
        if !policy.browser.enabled {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                format!("browser fast lane disabled before set_text on {r}"),
                "Take a fresh OS Accessibility snapshot or re-enable [browser].enabled in policy.toml.",
            ));
        }
        let entry = self.lookup_browser_ref(r)?;
        let dom_id = entry.backend_dom_node_id.ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                format!("{r} has no backing DOM node id"),
                "Take a fresh snapshot or target an editable DOM control.",
            )
        })?;
        self.with_connection(&entry.endpoint, |conn| {
            Self::verify_live_target_origin(
                conn,
                &entry.target_id,
                Some(&entry.origin),
                &policy.browser,
            )?;
            let session_id = conn.attach_target(&entry.target_id)?;
            conn.set_text_node(&session_id, dom_id, text, replace, submit)
        })?;
        Ok(StepExecInfo {
            detail: format!("cdp set_text on {r} ({} chars)", text.chars().count()),
            used_background: true,
        })
    }

    fn key(
        &self,
        combo: KeyCombo,
        repeat: u8,
        focus_mode: FocusMode,
    ) -> Result<StepExecInfo, RpcError> {
        self.inner.key(combo, repeat, focus_mode)
    }

    fn menu(&self, app: &str, path: &[String]) -> Result<String, RpcError> {
        self.inner.menu(app, path)
    }

    fn read_text(
        &self,
        ref_id: Option<&str>,
        window_id: Option<u32>,
        mode: ReadTextMode,
        redact_passwords: bool,
    ) -> Result<ReadTextResult, RpcError> {
        let Some(r) = ref_id.filter(|id| is_browser_ref(id)) else {
            return self
                .inner
                .read_text(ref_id, window_id, mode, redact_passwords);
        };
        if mode == ReadTextMode::Clipboard {
            return self
                .inner
                .read_text(ref_id, window_id, mode, redact_passwords);
        }
        let policy = self.load_policy_best_effort();
        if !policy.browser.enabled {
            return Err(RpcError::with_next(
                ErrorCode::PolicyDenied,
                format!("browser fast lane disabled before read_text on {r}"),
                "Take a fresh OS Accessibility snapshot or re-enable [browser].enabled in policy.toml.",
            ));
        }
        let effective_redact = redact_passwords || policy.browser.redact_secrets;
        let entry = self.lookup_browser_ref(r)?;
        let dom_id = entry.backend_dom_node_id.ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                format!("{r} has no backing DOM node id"),
                "Take a fresh snapshot or find to target a DOM element.",
            )
        })?;
        let (dom_secret, raw_text) = self.with_connection(&entry.endpoint, |conn| {
            Self::verify_live_target_origin(
                conn,
                &entry.target_id,
                Some(&entry.origin),
                &policy.browser,
            )?;
            let session_id = conn.attach_target(&entry.target_id)?;
            conn.read_text_node(&session_id, dom_id, mode, effective_redact)
        })?;

        let source = format!("cdp:{r}");
        if effective_redact && (entry.is_secret || dom_secret) {
            return Ok(ReadTextResult {
                text: SECRET_REDACTED_VALUE.to_string(),
                source,
            });
        }
        let text = truncate_read_text(raw_text, MAX_READ_TEXT_CHARS);
        Ok(ReadTextResult { text, source })
    }

    fn set_clipboard(&self, text: &str) -> Result<(), RpcError> {
        self.inner.set_clipboard(text)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BrowserWindowScore {
    rank: Option<desktop_proto::AppMatchRank>,
    normal_layer: bool,
    not_minimized: bool,
    has_title: bool,
    substantial: bool,
    focused: bool,
}

fn same_app_instance(a: &AppInfo, b: &AppInfo) -> bool {
    match (a.pid, b.pid) {
        (Some(pa), Some(pb)) => pa == pb,
        _ => a.canonical_key() == b.canonical_key(),
    }
}

/// Select the real browser window when targeting by `--app` or implicit focus, skipping tiny
/// untitled `layer == 0` helper windows (such as Chrome's hover-URL status bubble or tooltips)
/// that often appear ahead of the main browser window in z-order while preserving z-order on ties
/// (never picking a larger background window ahead of the frontmost real window).
fn select_browser_window<'a>(
    windows: &'a [WindowInfo],
    app_query: Option<&str>,
) -> Option<&'a WindowInfo> {
    // For implicit focus (`app_query == None`), stay strictly within the frontmost application so
    // a background browser never steals focus from a foreground native app (e.g. Terminal/Notes),
    // while still skipping an untitled focused helper bubble belonging to a frontmost browser.
    let front_app = if app_query.is_none() {
        Some(
            &windows
                .iter()
                .find(|w| w.focused)
                .or_else(|| windows.first())?
                .app,
        )
    } else {
        None
    };

    let mut best: Option<(BrowserWindowScore, &'a WindowInfo)> = None;
    for w in windows {
        let rank = if let Some(q) = app_query {
            let Some(r) = w.app.match_rank(q) else {
                continue;
            };
            Some(r)
        } else if let Some(fa) = front_app {
            if !same_app_instance(&w.app, fa) {
                continue;
            }
            None
        } else {
            None
        };
        let is_substantial =
            w.bounds.is_finite() && w.bounds.width >= 200.0 && w.bounds.height >= 120.0;
        let score = BrowserWindowScore {
            rank,
            normal_layer: w.layer == 0,
            not_minimized: !w.minimized,
            has_title: !w.title.trim().is_empty(),
            substantial: is_substantial,
            focused: w.focused,
        };
        // Strict `>` preserves original z-order on equal scores.
        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, w));
        }
    }
    best.map(|(_, w)| w)
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::AtomicBool;
    use std::thread;

    use desktop_proto::{ActParams, ActionStep, PostAction, Rect, RpcMethod, RpcResult, Target};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::audit::AuditLog;
    use crate::browser::ws::compute_ws_accept;
    use crate::clock::MockClock;
    use crate::engine::DesktopEngine;
    use crate::mock::MockBackend;

    struct MockCdpState {
        tab_url: String,
        tab_title: String,
        input_value: String,
        password_value: String,
        otp_value: String,
        sensitive_value: String,
        scroll_offset_y: f64,
        detached_node_ids: Vec<i64>,
        omit_ax_node_ids: Vec<String>,
        clicked_coords: Vec<(f64, f64)>,
        key_events: Vec<(String, String, Option<String>)>,
        ax_tree_params: Vec<Value>,
        methods_called: Vec<String>,
        connections_accepted: usize,
    }

    struct MockCdpServer {
        port: u16,
        state: Arc<Mutex<MockCdpState>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockCdpServer {
        fn start(initial_url: &str, initial_title: &str) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let state = Arc::new(Mutex::new(MockCdpState {
                tab_url: initial_url.to_string(),
                tab_title: initial_title.to_string(),
                input_value: "initial".to_string(),
                password_value: "super-secret-pw".to_string(),
                otp_value: "654321".to_string(),
                sensitive_value: "sk-live-secret".to_string(),
                scroll_offset_y: 0.0,
                detached_node_ids: Vec::new(),
                omit_ax_node_ids: Vec::new(),
                clicked_coords: Vec::new(),
                key_events: Vec::new(),
                ax_tree_params: Vec::new(),
                methods_called: Vec::new(),
                connections_accepted: 0,
            }));
            let shutdown = Arc::new(AtomicBool::new(false));
            let state_bg = Arc::clone(&state);
            let shut_bg = Arc::clone(&shutdown);

            let handle = thread::spawn(move || {
                while !shut_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let st = Arc::clone(&state_bg);
                            let sh = Arc::clone(&shut_bg);
                            thread::spawn(move || serve_mock_cdp_conn(stream, st, sh));
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                port,
                state,
                shutdown,
                handle: Some(handle),
            }
        }
    }

    impl Drop for MockCdpServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Release);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn write_ws_text(stream: &mut TcpStream, text: &str) -> std::io::Result<()> {
        let payload = text.as_bytes();
        let mut head = Vec::new();
        head.push(0x81);
        if payload.len() < 126 {
            head.push(payload.len() as u8);
        } else if payload.len() <= u16::MAX as usize {
            head.push(126);
            head.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        } else {
            head.push(127);
            head.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        }
        stream.write_all(&head)?;
        stream.write_all(payload)?;
        stream.flush()
    }

    fn read_ws_client_text(reader: &mut BufReader<TcpStream>) -> std::io::Result<String> {
        let mut h = [0u8; 2];
        reader.read_exact(&mut h)?;
        let mut len = u64::from(h[1] & 0x7F);
        if len == 126 {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext)?;
            len = u64::from(u16::from_be_bytes(ext));
        } else if len == 127 {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext)?;
            len = u64::from_be_bytes(ext);
        }
        let mut mask = [0u8; 4];
        reader.read_exact(&mut mask)?;
        let mut buf = vec![0u8; len as usize];
        reader.read_exact(&mut buf)?;
        for (i, b) in buf.iter_mut().enumerate() {
            *b ^= mask[i & 3];
        }
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn serve_mock_cdp_conn(
        stream: TcpStream,
        state: Arc<Mutex<MockCdpState>>,
        shutdown: Arc<AtomicBool>,
    ) {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
        let mut reader = BufReader::new(stream);
        let mut key = String::new();
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => return,
                Ok(_) => {
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                    if let Some((n, v)) = line.split_once(':')
                        && n.trim().eq_ignore_ascii_case("sec-websocket-key")
                    {
                        key = v.trim().to_string();
                    }
                }
            }
        }
        let accept = compute_ws_accept(&key);
        let resp = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\r\n"
        );
        if reader.get_mut().write_all(resp.as_bytes()).is_err() {
            return;
        }
        state.lock().unwrap().connections_accepted += 1;

        while !shutdown.load(Ordering::Acquire) {
            let raw = match read_ws_client_text(&mut reader) {
                Ok(s) => s,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    continue;
                }
                Err(_) => break,
            };
            let Ok(req): Result<Value, _> = serde_json::from_str(&raw) else {
                continue;
            };
            let id = req.get("id").and_then(Value::as_u64).unwrap_or(0);
            let method = req
                .get("method")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let params = req.get("params").cloned().unwrap_or(Value::Null);

            let mut st = state.lock().unwrap();
            st.methods_called.push(method.clone());

            let reply = if method == "DOM.getContentQuads"
                && params
                    .get("backendNodeId")
                    .and_then(Value::as_i64)
                    .is_some_and(|nid| st.detached_node_ids.contains(&nid))
            {
                json!({
                    "id": id,
                    "error": {
                        "code": -32000,
                        "message": "Could not find node with given id"
                    }
                })
                .to_string()
            } else {
                let result = match method.as_str() {
                    "Target.getTargets" => json!({
                        "targetInfos": [{
                            "targetId": "page-1",
                            "type": "page",
                            "title": st.tab_title,
                            "url": st.tab_url,
                            "attached": false
                        }]
                    }),
                    "Target.attachToTarget" => json!({ "sessionId": "sess-1" }),
                    "Target.detachFromTarget" => json!({}),
                    "Runtime.evaluate" => json!({
                        "result": {
                            "value": {
                                "outerWidth": 1200,
                                "outerHeight": 800,
                                "innerWidth": 1200,
                                "innerHeight": 720
                            }
                        }
                    }),
                    "DOMSnapshot.captureSnapshot" => json!({
                        "strings": [
                            "type",
                            "password",
                            "autocomplete",
                            "one-time-code",
                            "data-sensitive",
                            ""
                        ],
                        "documents": [{
                            "scrollOffsetX": 0.0,
                            "scrollOffsetY": st.scroll_offset_y,
                            "nodes": {
                                "backendNodeId": [101, 102, 103, 104, 105],
                                "attributes": [
                                    [],
                                    [0, 1],
                                    [],
                                    [2, 3],
                                    [4, 5]
                                ]
                            },
                            "layout": {
                                "nodeIndex": [0, 1, 2, 3, 4],
                                "bounds": [
                                    [20.0, 40.0 + st.scroll_offset_y, 200.0, 32.0],
                                    [20.0, 90.0 + st.scroll_offset_y, 200.0, 32.0],
                                    [20.0, 140.0 + st.scroll_offset_y, 120.0, 36.0],
                                    [20.0, 190.0 + st.scroll_offset_y, 200.0, 32.0],
                                    [20.0, 240.0 + st.scroll_offset_y, 200.0, 32.0]
                                ]
                            }
                        }]
                    }),
                    "Accessibility.getFullAXTree" => {
                        st.ax_tree_params.push(params.clone());
                        let all_nodes = vec![
                            json!({
                                "nodeId": "ax-root",
                                "ignored": false,
                                "role": { "type": "role", "value": "RootWebArea" },
                                "name": { "type": "computedString", "value": st.tab_title },
                                "childIds": ["ax-input", "ax-pw", "ax-btn", "ax-otp", "ax-sens"]
                            }),
                            json!({
                                "nodeId": "ax-input",
                                "ignored": false,
                                "role": { "type": "role", "value": "textbox" },
                                "name": { "type": "computedString", "value": "Search Repo" },
                                "value": { "type": "string", "value": st.input_value },
                                "backendDOMNodeId": 101,
                                "properties": [
                                    { "name": "editable", "value": { "type": "string", "value": "plaintext" } }
                                ],
                                "childIds": []
                            }),
                            json!({
                                "nodeId": "ax-pw",
                                "ignored": false,
                                "role": { "type": "role", "value": "textbox" },
                                "name": { "type": "computedString", "value": "API Token" },
                                "value": { "type": "string", "value": st.password_value },
                                "backendDOMNodeId": 102,
                                "properties": [],
                                "childIds": []
                            }),
                            json!({
                                "nodeId": "ax-btn",
                                "ignored": false,
                                "role": { "type": "role", "value": "button" },
                                "name": { "type": "computedString", "value": "Submit" },
                                "backendDOMNodeId": 103,
                                "childIds": ["ax-btn-itb"]
                            }),
                            // Chromium emits duplicate InlineTextBox leaves under StaticText/controls;
                            // build_snapshot must skip them to avoid burning snapshot budget.
                            json!({
                                "nodeId": "ax-btn-itb",
                                "ignored": false,
                                "role": { "type": "internalRole", "value": "InlineTextBox" },
                                "name": { "type": "computedString", "value": "Submit" },
                                "childIds": []
                            }),
                            // Real Chromium omits autocomplete="one-time-code" and data-sensitive
                            // from Accessibility.getFullAXTree AND nests shadow-DOM StaticText /
                            // InlineTextBox children holding the plaintext value.
                            json!({
                                "nodeId": "ax-otp",
                                "ignored": false,
                                "role": { "type": "role", "value": "textbox" },
                                "name": { "type": "computedString", "value": "Verification Code" },
                                "value": { "type": "string", "value": st.otp_value },
                                "backendDOMNodeId": 104,
                                "properties": [],
                                "childIds": ["ax-otp-shadow"]
                            }),
                            json!({
                                "nodeId": "ax-otp-shadow",
                                "ignored": false,
                                "role": { "type": "internalRole", "value": "StaticText" },
                                "name": { "type": "computedString", "value": st.otp_value },
                                "backendDOMNodeId": 1040,
                                "childIds": []
                            }),
                            json!({
                                "nodeId": "ax-sens",
                                "ignored": false,
                                "role": { "type": "role", "value": "textbox" },
                                "name": { "type": "computedString", "value": "Secret Key" },
                                "value": { "type": "string", "value": st.sensitive_value },
                                "backendDOMNodeId": 105,
                                "properties": [],
                                "childIds": ["ax-sens-shadow"]
                            }),
                            json!({
                                "nodeId": "ax-sens-shadow",
                                "ignored": false,
                                "role": { "type": "internalRole", "value": "StaticText" },
                                "name": { "type": "computedString", "value": st.sensitive_value },
                                "backendDOMNodeId": 1050,
                                "childIds": []
                            }),
                        ];
                        let filtered: Vec<Value> = all_nodes
                            .into_iter()
                            .filter(|n| {
                                n.get("nodeId")
                                    .and_then(Value::as_str)
                                    .is_none_or(|nid| !st.omit_ax_node_ids.iter().any(|o| o == nid))
                            })
                            .collect();
                        json!({ "nodes": filtered })
                    }
                    "DOM.scrollIntoViewIfNeeded" | "DOM.focus" => json!({}),
                    "DOM.getContentQuads" => {
                        let node_id = params
                            .get("backendNodeId")
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                        let (x, y, w, h) = match node_id {
                            101 => (20.0, 40.0, 200.0, 32.0),
                            102 => (20.0, 90.0, 200.0, 32.0),
                            104 => (20.0, 190.0, 200.0, 32.0),
                            105 => (20.0, 240.0, 200.0, 32.0),
                            _ => (20.0, 140.0, 120.0, 36.0),
                        };
                        json!({
                            "quads": [[x, y, x + w, y, x + w, y + h, x, y + h]]
                        })
                    }
                    "DOM.resolveNode" => {
                        let node_id = params
                            .get("backendNodeId")
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                        json!({ "object": { "objectId": format!("obj-{node_id}") } })
                    }
                    "Runtime.callFunctionOn" => {
                        let obj_id = params.get("objectId").and_then(Value::as_str).unwrap_or("");
                        let decl = params
                            .get("functionDeclaration")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if decl.contains("selectAllChildren") {
                            if obj_id == "obj-101" {
                                st.input_value.clear();
                            }
                            json!({ "result": { "value": true } })
                        } else {
                            let redact = params
                                .pointer("/arguments/1/value")
                                .and_then(Value::as_bool)
                                .unwrap_or(true);
                            if obj_id == "obj-102" {
                                if redact {
                                    json!({ "result": { "value": { "secret": true, "text": "" } } })
                                } else {
                                    json!({ "result": { "value": { "secret": false, "text": st.password_value } } })
                                }
                            } else {
                                json!({ "result": { "value": { "secret": false, "text": st.input_value } } })
                            }
                        }
                    }
                    "Input.insertText" => {
                        if let Some(txt) = params.get("text").and_then(Value::as_str) {
                            st.input_value.push_str(txt);
                        }
                        json!({})
                    }
                    "Input.dispatchKeyEvent" => {
                        let ev_type = params
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let key = params
                            .get("key")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let text = params
                            .get("text")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        st.key_events.push((ev_type, key, text));
                        json!({})
                    }
                    "Input.dispatchMouseEvent" => {
                        if params.get("type").and_then(Value::as_str) == Some("mousePressed") {
                            let x = params.get("x").and_then(Value::as_f64).unwrap_or(0.0);
                            let y = params.get("y").and_then(Value::as_f64).unwrap_or(0.0);
                            st.clicked_coords.push((x, y));
                        }
                        json!({})
                    }
                    _ => json!({}),
                };
                json!({ "id": id, "result": result }).to_string()
            };
            drop(st);

            if write_ws_text(reader.get_mut(), &reply).is_err() {
                break;
            }
        }
    }

    fn setup_helium_mock(
        home: &TempDir,
        port: u16,
        cfg: PolicyConfig,
    ) -> (DesktopEngine, Arc<MockBackend>) {
        let devtools_dir = home
            .path()
            .join("Library/Application Support/net.imput.helium");
        std::fs::create_dir_all(&devtools_dir).unwrap();
        std::fs::write(
            devtools_dir.join("DevToolsActivePort"),
            format!("{port}\n/devtools/browser/test-session\n"),
        )
        .unwrap();

        let mock = Arc::new(MockBackend::new());
        let helium_app = AppInfo {
            name: "Helium".into(),
            bundle_id: Some("net.imput.helium".into()),
            pid: Some(9086),
            path: Some("/Applications/Helium.app".into()),
            running: true,
        };
        {
            let mut st = mock.state.lock().unwrap();
            st.focused = Some(helium_app.clone());
            st.extra_windows.push(WindowInfo {
                id: 500,
                title: "Project Board - Helium".into(),
                app: helium_app,
                bounds: Rect {
                    x: 100.0,
                    y: 50.0,
                    width: 1200.0,
                    height: 800.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: true,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            });
        }

        let policy_store = PolicyStore::new(home.path().join("policy.toml"));
        policy_store.save(&cfg).unwrap();

        let fast_lane = Arc::new(BrowserFastLaneBackend::with_home_dir(
            mock.clone(),
            policy_store.clone(),
            Some(home.path().to_path_buf()),
        ));
        let engine = DesktopEngine::new(
            fast_lane,
            Arc::new(MockClock::new(chrono::Utc::now())),
            policy_store,
            AuditLog::new(home.path()),
        );
        (engine, mock)
    }

    #[test]
    fn opt_in_default_disabled_falls_back_to_os_ax_without_touching_cdp() {
        let home = TempDir::new().unwrap();
        let server = MockCdpServer::start("https://app.example.com/board", "Project Board");
        let (engine, _mock) = setup_helium_mock(&home, server.port, PolicyConfig::default());

        let res = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap();
        let RpcResult::Snapshot(snap) = res else {
            panic!("expected Snapshot");
        };
        assert!(
            snap.root.ref_id.starts_with("@e"),
            "disabled browser fast lane must use OS AX @e refs, got {}",
            snap.root.ref_id
        );
        assert!(
            server.state.lock().unwrap().methods_called.is_empty(),
            "disabled fast lane must never connect to DevToolsActivePort"
        );
    }

    #[test]
    fn cdp_fast_lane_end_to_end_snapshot_redaction_find_set_text_click_and_nav_denial() {
        let home = TempDir::new().unwrap();
        let server = MockCdpServer::start("https://app.example.com/board", "Project Board");
        let mut cfg = PolicyConfig::default();
        cfg.browser.enabled = true;
        cfg.browser.deny_origins = vec!["https://*.bank.example".into()];
        let (engine, _mock) = setup_helium_mock(&home, server.port, cfg);

        // 1. Snapshot over CDP emits @bN refs and redacts password value by default.
        let RpcResult::Snapshot(snap) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Snapshot");
        };
        assert!(snap.snapshot_id.starts_with('b'));
        let compact = snap.render_compact();
        assert!(compact.contains("@b"), "expected @b refs in:\n{compact}");
        assert!(
            compact.contains(SECRET_REDACTED_VALUE),
            "expected redacted password in:\n{compact}"
        );
        assert!(
            !compact.contains("super-secret-pw"),
            "raw password must never appear in CDP snapshot:\n{compact}"
        );
        assert!(
            !compact.contains("654321"),
            "HTML autocomplete=one-time-code must be redacted via DOMSnapshot attributes:\n{compact}"
        );
        assert!(
            !compact.contains("sk-live-secret"),
            "HTML data-sensitive must be redacted via DOMSnapshot attributes:\n{compact}"
        );
        assert!(
            !compact.contains("generic \"Submit\""),
            "InlineTextBox duplicate child must be skipped:\n{compact}"
        );

        // 2. Find locates the textbox, password input, and Submit button via CDP.
        let RpcResult::Find { matches, .. } = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Find(FindParams {
                    query: "API Token".into(),
                    role: None,
                    app: Some("Helium".into()),
                    window_id: None,
                    limit: 10,
                }),
            )
            .unwrap()
        else {
            panic!("expected Find");
        };
        assert_eq!(matches.len(), 1);
        let pw_ref = matches[0].ref_id.clone();
        assert!(is_browser_ref(&pw_ref));

        // 3. read_text on the password @bN ref is redacted even when global redact_passwords=false.
        let RpcResult::ReadText(pw_read) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::ReadText(desktop_proto::ReadTextParams {
                    ref_id: Some(pw_ref),
                    window_id: None,
                    mode: ReadTextMode::Value,
                }),
            )
            .unwrap()
        else {
            panic!("expected ReadText");
        };
        assert_eq!(pw_read.text, SECRET_REDACTED_VALUE);

        // 4. Batched act: inline Query set_text + click Submit + after="diff" runs over CDP.
        let RpcResult::Act(act) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::SetText {
                            ref_id: None,
                            query: Some("Search Repo".into()),
                            role: Some("textfield".into()),
                            app: Some("Helium".into()),
                            window_id: None,
                            timeout_ms: None,
                            text: "agent-desktop".into(),
                            replace: true,
                            submit: false,
                            method: TextMethod::Auto,
                            confirm: false,
                        },
                        ActionStep::Click {
                            target: Target::Query {
                                query: "Submit".into(),
                                role: Some("button".into()),
                                app: Some("Helium".into()),
                                window_id: None,
                                timeout_ms: None,
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: Vec::new(),
                            mode: ClickMode::Auto,
                            confirm: false,
                        },
                    ],
                    after: PostAction::Diff,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: false,
                    dry_run: false,
                }),
            )
            .unwrap()
        else {
            panic!("expected Act");
        };
        assert_eq!(act.completed, 2);
        assert!(act.steps.iter().all(|o| o.used_background));
        assert!(act.diff.is_some());
        {
            let st = server.state.lock().unwrap();
            assert_eq!(st.input_value, "agent-desktop");
            assert_eq!(st.clicked_coords, vec![(80.0, 158.0)]);
        }

        // 5. Capture a fresh @bN ref for Submit, then navigate the tab to a denied banking origin.
        let RpcResult::Find {
            matches: btn_matches,
            ..
        } = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Find(FindParams {
                    query: "Submit".into(),
                    role: None,
                    app: Some("Helium".into()),
                    window_id: None,
                    limit: 10,
                }),
            )
            .unwrap()
        else {
            panic!("expected Find");
        };
        let submit_ref = btn_matches[0].ref_id.clone();

        server.state.lock().unwrap().tab_url = "https://portal.bank.example/transfer".into();

        // Attempting to act on the pre-navigation @bN ref must be blocked with PolicyDenied.
        let RpcResult::Act(denied_act) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref { ref_id: submit_ref },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: Vec::new(),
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
        else {
            panic!("expected Act result with PolicyDenied error");
        };
        assert_eq!(denied_act.completed, 0);
        assert_eq!(
            denied_act.error.as_ref().map(|e| e.code),
            Some(ErrorCode::PolicyDenied)
        );
        assert_eq!(
            server.state.lock().unwrap().clicked_coords.len(),
            1,
            "denied navigation click must never dispatch CDP mouse events"
        );
        assert!(
            server
                .state
                .lock()
                .unwrap()
                .methods_called
                .iter()
                .any(|m| m == "Target.detachFromTarget"),
            "origin denial must detach Chromium's CDP session via Target.detachFromTarget"
        );

        // Fresh snapshot on the denied banking origin transparently falls back to OS AX (@eN).
        let RpcResult::Snapshot(fallback_snap) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected fallback Snapshot");
        };
        assert!(
            fallback_snap.root.ref_id.starts_with("@e"),
            "denied origin snapshot must fall back to OS AX, got {}",
            fallback_snap.root.ref_id
        );
    }

    #[test]
    fn cdp_root_ref_os_ax_bypass_resolve_global_coords_scroll_and_stop_flag() {
        let home = TempDir::new().unwrap();
        let server = MockCdpServer::start("https://app.example.com/board", "Project Board");
        let mut cfg = PolicyConfig::default();
        cfg.browser.enabled = true;
        let (engine, mock) = setup_helium_mock(&home, server.port, cfg);

        // 1. Explicit OS AX root_ref (`@e1`) must bypass CDP and delegate directly to OS AX.
        let RpcResult::Snapshot(ax_snap) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    root_ref: Some("@e1".into()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected OS AX snapshot");
        };
        assert!(ax_snap.root.ref_id.starts_with("@e"));

        // 2. Capture CDP snapshot and verify @bN global coordinates include window origin + 80px chrome inset.
        let RpcResult::Snapshot(cdp_snap) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected CDP snapshot");
        };
        let submit_node = find_in_snapshot(&cdp_snap, "Submit", Some("button"), 5);
        assert_eq!(submit_node.len(), 1);
        let submit_ref = submit_node[0].ref_id.clone();
        // Mock window=(100, 50), inset=(0, 80), Submit vp=(20, 140, 120, 36) => global=(120, 270, 120, 36).
        let b = submit_node[0].bounds.expect("expected layout bounds");
        assert_eq!(
            b,
            Rect {
                x: 120.0,
                y: 270.0,
                width: 120.0,
                height: 36.0,
            }
        );

        // 3. Scroll via CDP ref works in background without waking/focusing.
        let RpcResult::Act(scroll_res) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Scroll {
                        target: Target::Ref {
                            ref_id: submit_ref.clone(),
                        },
                        direction: ScrollDirection::Down,
                        amount: 3,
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
        else {
            panic!("expected Act");
        };
        assert_eq!(scroll_res.completed, 1);
        assert!(scroll_res.steps[0].used_background);

        // 4. Multiple consecutive after="diff" turns keep the original unchanged @bN ref resolvable
        // even past the 3-slot SnapshotRefLru capacity.
        for i in 0..4 {
            server.state.lock().unwrap().input_value = format!("v{i}");
            let RpcResult::Act(diff_act) = engine
                .handle(
                    Some(1),
                    None,
                    Some("test"),
                    RpcMethod::Act(ActParams {
                        steps: vec![ActionStep::Click {
                            target: Target::Ref {
                                ref_id: submit_ref.clone(),
                            },
                            button: MouseButton::Left,
                            count: 1,
                            modifiers: Vec::new(),
                            mode: ClickMode::Auto,
                            confirm: false,
                        }],
                        after: PostAction::Diff,
                        expect_snapshot: None,
                        focus_mode: FocusMode::Background,
                        release_after: false,
                        dry_run: false,
                    }),
                )
                .unwrap()
            else {
                panic!("expected Act");
            };
            assert_eq!(diff_act.completed, 1);
        }

        // 5. Stop flag immediately aborts CDP actions.
        mock.stop.store(true, Ordering::Release);
        let stopped_err = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref { ref_id: submit_ref },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: Vec::new(),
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
            .unwrap_err();
        assert_eq!(stopped_err.code, ErrorCode::StoppedByUser);
    }

    #[test]
    fn cdp_security_and_correctness_regressions() {
        // 1. policy.deny_apps must block CDP BEFORE opening any WebSocket or reading DevToolsActivePort.
        {
            let home = TempDir::new().unwrap();
            let server = MockCdpServer::start("https://app.example.com/board", "Project Board");
            let mut cfg = PolicyConfig::default();
            cfg.browser.enabled = true;
            cfg.deny_apps = vec!["Helium".into()];
            let (engine, _mock) = setup_helium_mock(&home, server.port, cfg);

            let err = engine
                .handle(
                    Some(1),
                    None,
                    Some("test"),
                    RpcMethod::Snapshot(SnapshotParams {
                        app: Some("Helium".into()),
                        ..SnapshotParams::default()
                    }),
                )
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::PolicyDenied);
            assert_eq!(
                server.state.lock().unwrap().connections_accepted,
                0,
                "deny_apps must prevent CDP from connecting to the browser"
            );
        }

        // 2. Scroll offset subtraction, Enter `char` event on submit: true, detached-node StaleRef
        //    without dropping the persistent WebSocket, root_ref subtree & StaleRef, and
        //    cross-origin navigation rejection + Target.detachFromTarget.
        let home = TempDir::new().unwrap();
        let server = MockCdpServer::start("https://site-a.example.com/app", "Project Board");
        server.state.lock().unwrap().scroll_offset_y = 800.0;
        let mut cfg = PolicyConfig::default();
        cfg.browser.enabled = true;
        let (engine, _mock) = setup_helium_mock(&home, server.port, cfg);

        let RpcResult::Snapshot(snap) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected Snapshot");
        };
        let submit = find_in_snapshot(&snap, "Submit", Some("button"), 5);
        assert_eq!(submit.len(), 1);
        let submit_ref = submit[0].ref_id.clone();
        // Even with scrollOffsetY = 800, viewport rect is (20, 140) => global (120, 270).
        assert_eq!(
            submit[0].bounds,
            Some(Rect {
                x: 120.0,
                y: 270.0,
                width: 120.0,
                height: 36.0,
            })
        );

        let search = find_in_snapshot(&snap, "Search Repo", Some("textfield"), 5);
        assert_eq!(search.len(), 1);
        let search_ref = search[0].ref_id.clone();

        // set_text(..., submit: true) must emit rawKeyDown, char("\r"), and keyUp for Enter.
        let RpcResult::Act(submit_act) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::SetText {
                        ref_id: Some(search_ref.clone()),
                        query: None,
                        role: None,
                        app: None,
                        window_id: None,
                        timeout_ms: None,
                        text: "hello".into(),
                        replace: false,
                        submit: true,
                        method: TextMethod::Auto,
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
        else {
            panic!("expected Act");
        };
        assert_eq!(submit_act.completed, 1);
        {
            let st = server.state.lock().unwrap();
            let enter_events: Vec<_> = st
                .key_events
                .iter()
                .filter(|(_, k, _)| k == "Enter")
                .cloned()
                .collect();
            assert_eq!(
                enter_events,
                vec![
                    ("rawKeyDown".into(), "Enter".into(), None),
                    ("char".into(), "Enter".into(), Some("\r".into())),
                    ("keyUp".into(), "Enter".into(), None),
                ]
            );
        }

        // Detach node 103 (Submit): both click_ref and resolve_ref (dry_run) must return StaleRef
        // WITHOUT tearing down the persistent WebSocket (connections_accepted stays 1).
        server.state.lock().unwrap().detached_node_ids.push(103);
        let RpcResult::Act(detached_click) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref {
                            ref_id: submit_ref.clone(),
                        },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: Vec::new(),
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
        else {
            panic!("expected Act");
        };
        assert_eq!(
            detached_click.error.as_ref().map(|e| e.code),
            Some(ErrorCode::StaleRef)
        );
        // Hover resolves bounds via resolve_ref: must also fail with StaleRef, not return stale bounds.
        let RpcResult::Act(detached_hover) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Hover {
                        target: Target::Ref {
                            ref_id: submit_ref.clone(),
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
        else {
            panic!("expected Act");
        };
        assert_eq!(
            detached_hover.error.as_ref().map(|e| e.code),
            Some(ErrorCode::StaleRef)
        );
        // Immediate follow-up CDP call on another live ref still reuses the SAME single WebSocket.
        let RpcResult::Snapshot(sub_snap) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    root_ref: Some(search_ref.clone()),
                    max_depth: Some(4),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap()
        else {
            panic!("expected subtree Snapshot");
        };
        assert_eq!(sub_snap.root.title.as_deref(), Some("Search Repo"));
        assert_eq!(
            server.state.lock().unwrap().connections_accepted,
            1,
            "detached node errors must not drop the persistent WebSocket"
        );
        // root_ref snapshot must omit `depth` from Accessibility.getFullAXTree.
        assert!(
            server
                .state
                .lock()
                .unwrap()
                .ax_tree_params
                .last()
                .is_some_and(|p| p.get("depth").is_none())
        );

        // Missing root_ref node in AX tree must return StaleRef, not silently snapshot the whole page.
        server
            .state
            .lock()
            .unwrap()
            .omit_ax_node_ids
            .push("ax-input".into());
        let missing_root_err = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    root_ref: Some(search_ref.clone()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(missing_root_err.code, ErrorCode::StaleRef);
        server.state.lock().unwrap().omit_ax_node_ids.clear();

        // Cross-origin navigation to another allowed origin must reject the old @bN ref with
        // StaleRef and call Target.detachFromTarget.
        server.state.lock().unwrap().tab_url = "https://site-b.example.com/other".into();
        let RpcResult::Act(cross_origin_act) = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::Click {
                        target: Target::Ref { ref_id: search_ref },
                        button: MouseButton::Left,
                        count: 1,
                        modifiers: Vec::new(),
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
        else {
            panic!("expected Act");
        };
        assert_eq!(
            cross_origin_act.error.as_ref().map(|e| e.code),
            Some(ErrorCode::StaleRef)
        );
        assert!(
            server
                .state
                .lock()
                .unwrap()
                .methods_called
                .iter()
                .any(|m| m == "Target.detachFromTarget")
        );

        // Cross-prefix diff transition (@eN <-> @bN) must never emit cross-prefix aliases.
        let mut ax_snap = snap.clone();
        ax_snap.snapshot_id = "s1".into();
        ax_snap.root.ref_id = "@e1".into();
        let (_diff, aliases) =
            crate::tree::compute_snapshot_diff_with_aliases(Some(&ax_snap), &snap);
        assert!(
            aliases.is_empty(),
            "OS AX (@e) -> CDP (@b) transition must not produce cross-prefix aliases: {aliases:?}"
        );
    }

    #[test]
    fn select_browser_window_skips_chrome_untitled_helper_bubble() {
        let chrome = AppInfo {
            name: "Google Chrome".into(),
            bundle_id: Some("com.google.Chrome".into()),
            pid: Some(61712),
            path: Some("/Applications/Google Chrome.app".into()),
            running: true,
        };
        let windows = vec![
            // Unrelated app appearing first in z-order must be skipped cleanly.
            WindowInfo {
                id: 100,
                title: "Notes".into(),
                app: AppInfo {
                    name: "Notes".into(),
                    bundle_id: Some("com.apple.Notes".into()),
                    pid: Some(42),
                    path: None,
                    running: true,
                },
                bounds: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1200.0,
                    height: 900.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: true,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            },
            // Tiny untitled layer=0 hover-URL status bubble appearing first in z-order.
            WindowInfo {
                id: 46056,
                title: String::new(),
                app: chrome.clone(),
                bounds: Rect {
                    x: 55.0,
                    y: 1330.0,
                    width: 247.0,
                    height: 22.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            },
            // Real main browser window behind the status bubble.
            WindowInfo {
                id: 45346,
                title: "Dashboard - Google Chrome".into(),
                app: chrome,
                bounds: Rect {
                    x: 0.0,
                    y: 30.0,
                    width: 2560.0,
                    height: 1321.0,
                },
                layer: 0,
                alpha: 1.0,
                focused: false,
                minimized: false,
                on_screen: true,
                display_index: Some(0),
            },
        ];
        let picked = select_browser_window(&windows, Some("Google Chrome")).unwrap();
        assert_eq!(picked.id, 45346);

        // 2. Implicit focus (None) when Chrome is frontmost and its untitled helper bubble gets
        //    `focused = true` on macOS must still pick the real titled Chrome window.
        let mut chrome_front = windows[1..].to_vec();
        chrome_front[0].focused = true; // untitled 247x22 bubble got focused=true on macOS
        assert_eq!(
            select_browser_window(&chrome_front, None).map(|w| w.id),
            Some(45346)
        );

        // 2b. Implicit focus (None) with multiple real titled substantial windows in the frontmost
        //     browser must still pick the focused window even when an unfocused window appears first.
        let mut two_real = vec![
            WindowInfo {
                id: 45345,
                title: "Background Tab - Google Chrome".into(),
                focused: false,
                ..windows[2].clone()
            },
            WindowInfo {
                id: 45346,
                title: "Focused Tab - Google Chrome".into(),
                focused: true,
                ..windows[2].clone()
            },
        ];
        assert_eq!(
            select_browser_window(&two_real, None).map(|w| w.id),
            Some(45346)
        );
        two_real[1].focused = false;
        assert_eq!(
            select_browser_window(&two_real, None).map(|w| w.id),
            Some(45345)
        );

        // 3. Implicit focus (None) when Notes is frontmost must stay on Notes (never hijack to a
        //    larger background browser window).
        assert_eq!(
            select_browser_window(&windows, None).map(|w| w.id),
            Some(100)
        );

        // 4. Two real titled unfocused Chrome windows preserve z-order (frontmost 1280x900 beats
        //    larger background 2560x1440 window) and skip NaN-bounds/minimized/non-zero-layer windows.
        let mut multi_chrome = vec![
            WindowInfo {
                id: 50001,
                title: "Minimized".into(),
                minimized: true,
                ..windows[2].clone()
            },
            WindowInfo {
                id: 50002,
                title: "NaN Bounds".into(),
                bounds: Rect {
                    x: f64::NAN,
                    y: 0.0,
                    width: 1200.0,
                    height: 800.0,
                },
                ..windows[2].clone()
            },
            WindowInfo {
                id: 50003,
                title: "Frontmost Real Window".into(),
                bounds: Rect {
                    x: 0.0,
                    y: 30.0,
                    width: 1280.0,
                    height: 900.0,
                },
                ..windows[2].clone()
            },
            WindowInfo {
                id: 50004,
                title: "Larger Background Window".into(),
                bounds: Rect {
                    x: 0.0,
                    y: 30.0,
                    width: 2560.0,
                    height: 1440.0,
                },
                ..windows[2].clone()
            },
        ];
        assert_eq!(
            select_browser_window(&multi_chrome, Some("Google Chrome")).map(|w| w.id),
            Some(50003)
        );
        // Non-zero layer window is deprioritized below normal layer=0 window.
        multi_chrome[2].layer = 3;
        assert_eq!(
            select_browser_window(&multi_chrome, Some("Google Chrome")).map(|w| w.id),
            Some(50004)
        );
    }

    #[test]
    fn consent_rejection_and_handshake_timeout_use_bounded_exponential_backoff() {
        let rejected = RpcError::new(
            ErrorCode::BackendError,
            "CDP WebSocket upgrade rejected: HTTP/1.1 403 Forbidden",
        );
        let ws_timed_out = RpcError::new(
            ErrorCode::Timeout,
            "CDP WebSocket handshake status timed out",
        );
        let ws_hdr_timed_out = RpcError::new(
            ErrorCode::Timeout,
            "CDP WebSocket handshake header: Resource temporarily unavailable",
        );
        let discovery_timed_out =
            RpcError::new(ErrorCode::Timeout, "CDP /json/version discovery timed out");
        let port_403_closed = RpcError::new(
            ErrorCode::BackendError,
            "CDP connect 127.0.0.1:54032: Connection refused",
        );
        let closed = RpcError::new(
            ErrorCode::BackendError,
            "CDP connect 127.0.0.1:9222: Connection refused",
        );
        let stopped = RpcError::new(
            ErrorCode::StoppedByUser,
            "CDP WebSocket handshake aborted by user stop signal",
        );

        assert_eq!(
            backoff_for_connect_error(&rejected, 0),
            CONSENT_REJECTION_BACKOFFS[0]
        );
        assert_eq!(
            backoff_for_connect_error(&ws_timed_out, 0),
            CONSENT_REJECTION_BACKOFFS[0]
        );
        assert_eq!(
            backoff_for_connect_error(&ws_hdr_timed_out, 0),
            CONSENT_REJECTION_BACKOFFS[0]
        );
        assert_eq!(
            backoff_for_connect_error(&discovery_timed_out, 3),
            CONNECT_FAILURE_BACKOFF
        );
        assert_eq!(
            backoff_for_connect_error(&port_403_closed, 3),
            CONNECT_FAILURE_BACKOFF
        );
        assert_eq!(
            backoff_for_connect_error(&closed, 3),
            CONNECT_FAILURE_BACKOFF
        );

        // PoolEntry progression: 5m -> 15m -> 30m -> 60m cap.
        let mut entry = PoolEntry::new();
        let t0 = Instant::now();
        assert_eq!(
            entry.record_connect_error(&ws_timed_out, t0),
            Some(Duration::from_secs(5 * 60))
        );
        assert_eq!(entry.consecutive_consent_failures, 1);
        assert_eq!(entry.backoff_until, Some(t0 + Duration::from_secs(5 * 60)));

        let t1 = t0 + Duration::from_secs(5 * 60);
        assert_eq!(
            entry.record_connect_error(&rejected, t1),
            Some(Duration::from_secs(15 * 60))
        );
        assert_eq!(entry.consecutive_consent_failures, 2);
        assert_eq!(entry.backoff_until, Some(t1 + Duration::from_secs(15 * 60)));

        let t2 = t1 + Duration::from_secs(15 * 60);
        assert_eq!(
            entry.record_connect_error(&ws_hdr_timed_out, t2),
            Some(Duration::from_secs(30 * 60))
        );
        assert_eq!(entry.consecutive_consent_failures, 3);
        assert_eq!(entry.backoff_until, Some(t2 + Duration::from_secs(30 * 60)));

        let t3 = t2 + Duration::from_secs(30 * 60);
        assert_eq!(
            entry.record_connect_error(&ws_timed_out, t3),
            Some(Duration::from_secs(60 * 60))
        );
        assert_eq!(entry.consecutive_consent_failures, 4);
        assert_eq!(entry.backoff_until, Some(t3 + Duration::from_secs(60 * 60)));

        // Further consecutive failures stay capped at 60m.
        let t4 = t3 + Duration::from_secs(60 * 60);
        assert_eq!(
            entry.record_connect_error(&rejected, t4),
            Some(Duration::from_secs(60 * 60))
        );
        assert_eq!(entry.consecutive_consent_failures, 5);
        assert_eq!(entry.backoff_until, Some(t4 + Duration::from_secs(60 * 60)));

        // User stop never alters backoff_until or consecutive_consent_failures.
        let prev_until = entry.backoff_until;
        assert_eq!(entry.record_connect_error(&stopped, t4), None);
        assert_eq!(entry.backoff_until, prev_until);
        assert_eq!(entry.consecutive_consent_failures, 5);

        // Transient connect error uses 5s backoff without escalating consent counter.
        let t5 = t4 + Duration::from_secs(60 * 60);
        assert_eq!(
            entry.record_connect_error(&closed, t5),
            Some(CONNECT_FAILURE_BACKOFF)
        );
        assert_eq!(entry.consecutive_consent_failures, 5);
        assert_eq!(entry.backoff_until, Some(t5 + CONNECT_FAILURE_BACKOFF));

        // Successful connect clears backoff and resets consecutive_consent_failures to 0.
        let server = MockCdpServer::start("https://app.example.com/board", "Project Board");
        let ep = CdpEndpoint::Ws {
            host: "127.0.0.1".into(),
            port: server.port,
            path: "/devtools/browser/reset-test".into(),
        };
        let conn = CdpConnection::connect(&ep, None).unwrap();
        entry.record_connect_success(conn);
        assert_eq!(entry.consecutive_consent_failures, 0);
        assert_eq!(entry.backoff_until, None);

        // Next consent timeout after reset starts fresh at 5m.
        let t6 = Instant::now();
        assert_eq!(
            entry.record_connect_error(&ws_timed_out, t6),
            Some(Duration::from_secs(5 * 60))
        );
        assert_eq!(entry.consecutive_consent_failures, 1);
    }

    #[test]
    fn snapshot_and_find_elements_propagate_stopped_by_user_without_os_ax_fallback() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let mut req = [0u8; 512];
            // Accept two stalled handshakes: one for snapshot, one for find_elements.
            for _ in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let _ = s.read(&mut req);
                let _ = done_rx.recv_timeout(Duration::from_secs(3));
            }
        });

        let home = TempDir::new().unwrap();
        let mut cfg = PolicyConfig::default();
        cfg.browser.enabled = true;
        let (engine, mock) = setup_helium_mock(&home, port, cfg);

        // 1. Mid-handshake stop during snapshot aborts within <= 500ms and propagates
        //    StoppedByUser without falling back to OS AX.
        let stop_bg = Arc::clone(&mock.stop);
        let t_snap_trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            stop_bg.store(true, Ordering::Release);
        });
        let t0 = Instant::now();
        let snap_err = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap_err();
        let snap_elapsed = t0.elapsed();
        assert_eq!(snap_err.code, ErrorCode::StoppedByUser);
        assert!(
            snap_elapsed < Duration::from_millis(500),
            "snapshot handshake stop took {snap_elapsed:?}, expected < 500ms"
        );
        t_snap_trigger.join().unwrap();
        let _ = done_tx.send(());

        // 2. Pre-stopped snapshot fails immediately before dialing without falling back to OS AX.
        let pre_snap_err = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Snapshot(SnapshotParams {
                    app: Some("Helium".into()),
                    ..SnapshotParams::default()
                }),
            )
            .unwrap_err();
        assert_eq!(pre_snap_err.code, ErrorCode::StoppedByUser);

        // 3. Pre-stopped find_elements fails immediately before dialing without falling back.
        let pre_find_err = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Find(FindParams {
                    query: "Submit".into(),
                    role: None,
                    app: Some("Helium".into()),
                    window_id: None,
                    limit: 10,
                }),
            )
            .unwrap_err();
        assert_eq!(pre_find_err.code, ErrorCode::StoppedByUser);

        // 4. Clear stop_flag: StoppedByUser did NOT place the endpoint in reconnect backoff, so
        //    find_elements dials immediately and aborts mid-handshake within <= 500ms on Stop.
        mock.stop.store(false, Ordering::Release);
        let stop_bg2 = Arc::clone(&mock.stop);
        let t_find_trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            stop_bg2.store(true, Ordering::Release);
        });
        let t1 = Instant::now();
        let find_err = engine
            .handle(
                Some(1),
                None,
                Some("test"),
                RpcMethod::Find(FindParams {
                    query: "Submit".into(),
                    role: None,
                    app: Some("Helium".into()),
                    window_id: None,
                    limit: 10,
                }),
            )
            .unwrap_err();
        let find_elapsed = t1.elapsed();
        assert_eq!(find_err.code, ErrorCode::StoppedByUser);
        assert!(
            find_elapsed < Duration::from_millis(500),
            "find_elements handshake stop took {find_elapsed:?}, expected < 500ms"
        );
        t_find_trigger.join().unwrap();
        let _ = done_tx.send(());

        server.join().unwrap();
    }

    #[test]
    fn browser_pool_keys_isolate_backoff_on_endpoint_restart_and_reset_on_connect() {
        let home = TempDir::new().unwrap();
        let mut cfg = PolicyConfig::default();
        cfg.browser.enabled = true;
        let policy_store = PolicyStore::new(home.path().join("policy.toml"));
        policy_store.save(&cfg).unwrap();
        let mock = Arc::new(MockBackend::new());
        let fast_lane = BrowserFastLaneBackend::with_home_dir(
            mock,
            policy_store,
            Some(home.path().to_path_buf()),
        );

        // Endpoint A rejects WebSocket upgrade with HTTP 403 twice (simulating repeated consent denial).
        let reject_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let reject_port = reject_listener.local_addr().unwrap().port();
        let reject_server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut s, _) = reject_listener.accept().unwrap();
                let mut req = [0u8; 512];
                let _ = s.read(&mut req);
                let _ = s.write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n");
                let _ = s.flush();
            }
        });

        let ep_a = CdpEndpoint::Ws {
            host: "127.0.0.1".into(),
            port: reject_port,
            path: "/devtools/browser/session-a".into(),
        };
        let err1 = fast_lane
            .with_connection(&ep_a, |_| Ok(()))
            .expect_err("403 upgrade must fail");
        assert!(err1.message.starts_with("CDP WebSocket upgrade rejected:"));
        // Immediate retry on ep_a hits reconnect backoff without dialing again.
        let err2 = fast_lane
            .with_connection(&ep_a, |_| Ok(()))
            .expect_err("second attempt must hit backoff");
        assert_eq!(err2.message, "CDP endpoint in temporary reconnect backoff");
        {
            let pool = fast_lane.pool.lock().unwrap();
            let mut entry = pool.get(&ep_a.pool_key()).unwrap().lock().unwrap();
            assert_eq!(entry.consecutive_consent_failures, 1);
            assert!(entry.backoff_until.is_some());
            // Expire the first 5m backoff to exercise escalation to 15m on the second rejection.
            entry.backoff_until = None;
        }
        let err3 = fast_lane
            .with_connection(&ep_a, |_| Ok(()))
            .expect_err("second 403 upgrade must fail and escalate backoff");
        assert!(err3.message.starts_with("CDP WebSocket upgrade rejected:"));
        {
            let pool = fast_lane.pool.lock().unwrap();
            let entry = pool.get(&ep_a.pool_key()).unwrap().lock().unwrap();
            assert_eq!(entry.consecutive_consent_failures, 2);
            let remaining = entry
                .backoff_until
                .expect("backoff_until set")
                .saturating_duration_since(Instant::now());
            assert!(
                remaining > Duration::from_secs(14 * 60),
                "second consent rejection must escalate to 15m backoff, got {remaining:?}"
            );
        }
        reject_server.join().unwrap();

        // Endpoint B (new port/path after browser restart) gets a fresh PoolEntry and connects.
        let live_server = MockCdpServer::start("https://app.example.com/board", "Project Board");
        let ep_b = CdpEndpoint::Ws {
            host: "127.0.0.1".into(),
            port: live_server.port,
            path: "/devtools/browser/session-b".into(),
        };
        let targets = fast_lane
            .with_connection(&ep_b, |conn| conn.get_targets())
            .expect("new endpoint pool_key must connect without inheriting old backoff");
        assert_eq!(targets.len(), 1);
        {
            let pool = fast_lane.pool.lock().unwrap();
            let mut entry_b = pool.get(&ep_b.pool_key()).unwrap().lock().unwrap();
            assert_eq!(entry_b.consecutive_consent_failures, 0);
            assert_eq!(entry_b.backoff_until, None);
            // Simulate prior consent failures whose backoff elapsed, then verify a successful
            // reconnect via with_connection resets consecutive_consent_failures back to 0.
            entry_b.conn = None;
            entry_b.consecutive_consent_failures = 3;
            entry_b.backoff_until = None;
        }
        let targets2 = fast_lane
            .with_connection(&ep_b, |conn| conn.get_targets())
            .expect("reconnect after backoff expiry must succeed");
        assert_eq!(targets2.len(), 1);
        {
            let pool = fast_lane.pool.lock().unwrap();
            let entry_b = pool.get(&ep_b.pool_key()).unwrap().lock().unwrap();
            assert_eq!(entry_b.consecutive_consent_failures, 0);
            assert_eq!(entry_b.backoff_until, None);
        }
    }

    #[test]
    fn browser_fast_lane_scopes_refs_per_session_output_and_clears_on_remove() {
        use crate::backend::{SessionOutput, enter_session_output_scope};

        let server = MockCdpServer::start("https://app.example.com/board", "Project Board");
        let home = TempDir::new().unwrap();
        let devtools_dir = home
            .path()
            .join("Library/Application Support/net.imput.helium");
        std::fs::create_dir_all(&devtools_dir).unwrap();
        std::fs::write(
            devtools_dir.join("DevToolsActivePort"),
            format!("{}\n/devtools/browser/test-session\n", server.port),
        )
        .unwrap();

        let make_output = |name: &str, idx: i64| SessionOutput {
            name: name.to_string(),
            monitor_id: Some(idx),
            display_index: Some(0),
            workspace_id: Some(idx),
            workspace_name: Some(idx.to_string()),
            bounds: None,
        };
        let outputs: Vec<SessionOutput> = (1..=4)
            .map(|i| make_output(&format!("AD-worker-{i}"), i))
            .collect();

        let mock = Arc::new(MockBackend::new());
        {
            let mut st = mock.state.lock().unwrap();
            for (idx, out) in outputs.iter().enumerate() {
                let wid = 501 + idx as u32;
                let helium_app = AppInfo {
                    name: "Helium".into(),
                    bundle_id: Some("net.imput.helium".into()),
                    pid: Some(9086 + idx as u32),
                    path: Some("/Applications/Helium.app".into()),
                    running: true,
                };
                st.isolated_output_windows.insert(
                    out.name.clone(),
                    vec![WindowInfo {
                        id: wid,
                        title: "Project Board - Helium".into(),
                        app: helium_app,
                        bounds: Rect {
                            x: 100.0 + (idx as f64) * 1920.0,
                            y: 50.0,
                            width: 1200.0,
                            height: 800.0,
                        },
                        layer: 0,
                        alpha: 1.0,
                        focused: true,
                        minimized: false,
                        on_screen: true,
                        display_index: Some(0),
                    }],
                );
            }
        }

        let mut cfg = PolicyConfig::default();
        cfg.browser.enabled = true;
        let policy_store = PolicyStore::new(home.path().join("policy.toml"));
        policy_store.save(&cfg).unwrap();

        let fast_lane = BrowserFastLaneBackend::with_home_dir(
            mock,
            policy_store,
            Some(home.path().to_path_buf()),
        );

        // Take snapshots across 4 distinct isolated outputs (exceeding per-scope LRU capacity 3).
        let mut submit_refs = Vec::new();
        let mut snapshot_ids = Vec::new();
        for (idx, out) in outputs.iter().enumerate() {
            let _scope = enter_session_output_scope(Some(out.clone()));
            let snap_params = SnapshotParams {
                app: Some("Helium".into()),
                window_id: Some(501 + idx as u32),
                root_ref: None,
                max_depth: Some(12),
                max_nodes: Some(200),
                focus_mode: FocusMode::Background,
                include_bounds: false,
            };
            let snap = fast_lane.snapshot(&snap_params, true).unwrap();
            assert!(is_browser_snapshot_id(&snap.snapshot_id));
            let submit = find_in_snapshot(&snap, "Submit", Some("button"), 1);
            assert_eq!(submit.len(), 1);
            assert!(is_browser_ref(&submit[0].ref_id));
            submit_refs.push(submit[0].ref_id.clone());
            snapshot_ids.push(snap.snapshot_id);
        }

        // All 4 outputs received unique monotonic @bN refs (no collisions).
        let unique: std::collections::HashSet<&String> = submit_refs.iter().collect();
        assert_eq!(unique.len(), 4);

        // Taking snapshots in outputs 2, 3, 4 did NOT evict output 1's @bN refs.
        {
            let _scope = enter_session_output_scope(Some(outputs[0].clone()));
            let resolved = fast_lane.resolve_ref(&submit_refs[0]).unwrap();
            assert_eq!(resolved.ref_id, submit_refs[0]);
            // Aliasing in output 1 stays visible in output 1 only.
            fast_lane.alias_snapshot_refs(
                &snapshot_ids[0],
                &[("@b9999".to_string(), submit_refs[0].clone())],
            );
            assert!(fast_lane.resolve_ref("@b9999").is_ok());
        }

        // Output 2 cannot resolve or click Output 1's @bN ref or alias (strict isolation).
        {
            let _scope = enter_session_output_scope(Some(outputs[1].clone()));
            let err = fast_lane.resolve_ref(&submit_refs[0]).unwrap_err();
            assert_eq!(err.code, ErrorCode::StaleRef);
            let alias_err = fast_lane.resolve_ref("@b9999").unwrap_err();
            assert_eq!(alias_err.code, ErrorCode::StaleRef);
            let click_err = fast_lane
                .click_ref(
                    &submit_refs[0],
                    MouseButton::Left,
                    1,
                    Modifiers::default(),
                    ClickMode::Auto,
                    FocusMode::Background,
                )
                .unwrap_err();
            assert_eq!(click_err.code, ErrorCode::StaleRef);
            // Output 2's own ref still resolves cleanly.
            assert!(fast_lane.resolve_ref(&submit_refs[1]).is_ok());
        }

        // Removing output 1 clears its @bN ref scope without affecting output 2.
        fast_lane.remove_session_output(&outputs[0]).unwrap();
        {
            let _scope = enter_session_output_scope(Some(outputs[0].clone()));
            let err = fast_lane.resolve_ref(&submit_refs[0]).unwrap_err();
            assert_eq!(err.code, ErrorCode::StaleRef);
        }
        {
            let _scope = enter_session_output_scope(Some(outputs[1].clone()));
            assert!(fast_lane.resolve_ref(&submit_refs[1]).is_ok());
        }
    }
}
