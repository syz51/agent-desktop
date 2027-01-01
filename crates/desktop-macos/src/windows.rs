use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::sync::OnceLock;
use std::time::Duration;

use desktop_core::OccludingOverlay;
use desktop_proto::{
    AppInfo, AppMatchRank, DisplayInfo, ErrorCode, FocusMode, Point, Rect, RpcError, WindowInfo,
    filter_windows_by_app,
};
use objc2_app_kit::{
    NSApplicationActivationOptions, NSApplicationActivationPolicy, NSRunningApplication,
    NSWorkspace,
};
use objc2_foundation::{NSBundle, NSString, NSURL};

use crate::ffi::{
    self, CFArrayRef, CGDirectDisplayID, CGRect, CfOwned, K_CG_NULL_WINDOW_ID,
    K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS, K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY, cf_dict_get,
    cf_to_bool, cf_to_f64, cf_to_i64, cf_to_string,
};
use crate::subprocess::{self, SubprocessError};

const SCUTIL_TIMEOUT: Duration = Duration::from_secs(2);
const OPEN_TIMEOUT: Duration = Duration::from_secs(15);

static LOCAL_HOST_NAME: OnceLock<String> = OnceLock::new();

fn resolve_local_host_name_with(cmd: Command, timeout: Duration) -> String {
    match subprocess::run_command_with_timeout(cmd, timeout) {
        Ok(output) if output.status.success() => {
            let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if s.is_empty() { "local-mac".into() } else { s }
        }
        Ok(_) => "local-mac".into(),
        Err(SubprocessError::TimedOut { timeout, pid }) => {
            tracing::warn!(
                pid,
                timeout_ms = timeout.as_millis(),
                "scutil --get LocalHostName timed out; falling back to local-mac"
            );
            "local-mac".into()
        }
        Err(err) => {
            tracing::debug!(%err, "scutil --get LocalHostName failed; falling back to local-mac");
            "local-mac".into()
        }
    }
}

#[must_use]
pub fn local_host_name() -> String {
    LOCAL_HOST_NAME
        .get_or_init(|| {
            let mut cmd = Command::new("scutil");
            cmd.args(["--get", "LocalHostName"]);
            resolve_local_host_name_with(cmd, SCUTIL_TIMEOUT)
        })
        .clone()
}

pub fn displays() -> Result<Vec<DisplayInfo>, RpcError> {
    let mut count: u32 = 0;
    // SAFETY: Queries the number of active displays.
    let rc = unsafe { ffi::CGGetActiveDisplayList(0, ptr::null_mut(), &mut count) };
    if rc != 0 {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!("CGGetActiveDisplayList failed ({rc})"),
        ));
    }
    let mut ids = vec![0 as CGDirectDisplayID; count as usize];
    if count > 0 {
        // SAFETY: `ids` has capacity `count`.
        let rc = unsafe { ffi::CGGetActiveDisplayList(count, ids.as_mut_ptr(), &mut count) };
        if rc != 0 {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("CGGetActiveDisplayList read failed ({rc})"),
            ));
        }
        ids.truncate(count as usize);
    }

    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        // SAFETY: `id` is an active display ID from CoreGraphics.
        let bounds = unsafe { ffi::CGDisplayBounds(id) };
        // SAFETY: `id` is an active display ID from CoreGraphics.
        let main = unsafe { ffi::CGDisplayIsMain(id) } != 0;
        // SAFETY: `id` is an active display ID from CoreGraphics; returned mode is +1 owned.
        let mode = unsafe { ffi::CGDisplayCopyDisplayMode(id) };
        let (pw, ph) = if !mode.is_null() {
            // SAFETY: `mode` is a non-null CGDisplayModeRef returned above.
            let pw = unsafe { ffi::CGDisplayModeGetPixelWidth(mode) } as u32;
            // SAFETY: `mode` is a non-null CGDisplayModeRef returned above.
            let ph = unsafe { ffi::CGDisplayModeGetPixelHeight(mode) } as u32;
            // SAFETY: `mode` is owned and released exactly once here.
            unsafe { ffi::CGDisplayModeRelease(mode) };
            (pw, ph)
        } else {
            (
                bounds.size.width.max(1.0) as u32,
                bounds.size.height.max(1.0) as u32,
            )
        };
        let rect = Rect {
            x: bounds.origin.x,
            y: bounds.origin.y,
            width: bounds.size.width,
            height: bounds.size.height,
        };
        if let Some(info) = build_display_info(out.len() as u32, id, main, rect, pw, ph) {
            out.push(info);
        }
    }
    Ok(out)
}

fn build_display_info(
    index: u32,
    id: u32,
    main: bool,
    bounds: Rect,
    pixel_width: u32,
    pixel_height: u32,
) -> Option<DisplayInfo> {
    if bounds.is_empty() {
        return None;
    }
    let scale = if bounds.width > 0.0 {
        let s = f64::from(pixel_width) / bounds.width;
        if s.is_finite() && s > 0.0 { s } else { 1.0 }
    } else {
        1.0
    };
    Some(DisplayInfo {
        index,
        id,
        main,
        bounds,
        pixel_width,
        pixel_height,
        scale,
    })
}

pub fn app_info_from_running(app: &NSRunningApplication) -> AppInfo {
    let name = app
        .localizedName()
        .map(|s| s.to_string())
        .unwrap_or_default();
    let bundle_id = app.bundleIdentifier().map(|s| s.to_string());
    let pid = Some(app.processIdentifier() as u32);
    let path = app
        .bundleURL()
        .and_then(|u| u.path())
        .map(|p| p.to_string());
    AppInfo {
        name,
        bundle_id,
        pid,
        path,
        running: true,
    }
}

pub fn running_app_for_pid(pid: i32) -> Option<AppInfo> {
    let app = NSRunningApplication::runningApplicationWithProcessIdentifier(pid)?;
    Some(app_info_from_running(&app))
}

#[must_use]
pub fn frontmost_app() -> Option<AppInfo> {
    let ws = NSWorkspace::sharedWorkspace();
    let app = ws.frontmostApplication()?;
    Some(app_info_from_running(&app))
}

#[must_use]
pub fn frontmost_pid() -> Option<i32> {
    NSWorkspace::sharedWorkspace()
        .frontmostApplication()
        .map(|a| a.processIdentifier())
}

pub fn activate_pid(pid: i32) -> bool {
    let Some(app) = NSRunningApplication::runningApplicationWithProcessIdentifier(pid) else {
        return false;
    };
    #[allow(deprecated)]
    app.activateWithOptions(NSApplicationActivationOptions::ActivateIgnoringOtherApps)
}

fn bundle_info_from_path(path: &Path) -> Option<AppInfo> {
    let ns_path = NSString::from_str(&path.to_string_lossy());
    let bundle = NSBundle::bundleWithPath(&ns_path)?;
    let bundle_id = bundle.bundleIdentifier().map(|s| s.to_string());
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Some(AppInfo {
        name,
        bundle_id,
        pid: None,
        path: Some(path.to_string_lossy().into_owned()),
        running: false,
    })
}

fn activation_policy_priority(policy: NSApplicationActivationPolicy) -> u8 {
    if policy == NSApplicationActivationPolicy::Regular {
        2
    } else if policy == NSApplicationActivationPolicy::Accessory {
        1
    } else {
        0
    }
}

pub(crate) fn select_best_app_candidate<I>(
    candidates: I,
    query: &str,
) -> Option<(AppMatchRank, AppInfo)>
where
    I: IntoIterator<Item = (AppInfo, u8)>,
{
    let mut best: Option<(AppMatchRank, u8, usize, AppInfo)> = None;
    for (info, policy_priority) in candidates {
        let Some(rank) = info.match_rank(query) else {
            continue;
        };
        let name_len = info.name.len();
        let better = match &best {
            None => true,
            Some((best_rank, best_priority, best_len, _)) => {
                (rank, policy_priority, std::cmp::Reverse(name_len))
                    > (*best_rank, *best_priority, std::cmp::Reverse(*best_len))
            }
        };
        if better {
            best = Some((rank, policy_priority, name_len, info));
        }
    }
    best.map(|(rank, _, _, info)| (rank, info))
}

pub fn find_app(query: &str) -> Option<AppInfo> {
    let q = query.trim();
    if q.is_empty() {
        return None;
    }
    let ws = NSWorkspace::sharedWorkspace();
    let running = ws.runningApplications();
    let best_running = select_best_app_candidate(
        running.iter().map(|app| {
            let prio = activation_policy_priority(app.activationPolicy());
            (app_info_from_running(&app), prio)
        }),
        q,
    );
    if let Some((AppMatchRank::Exact, info)) = best_running {
        return Some(info);
    }

    // Try exact bundle ID lookup via NSWorkspace before settling for a non-exact running match.
    let ns_bid = NSString::from_str(q);
    if let Some(url) = ws.URLForApplicationWithBundleIdentifier(&ns_bid)
        && let Some(p) = url.path()
        && let Some(info) = bundle_info_from_path(Path::new(&p.to_string()))
    {
        return Some(info);
    }

    // Scan standard application directories by exact `.app` name (including CoreServices for Finder, etc.).
    let home = std::env::var("HOME").unwrap_or_default();
    let dirs = [
        "/Applications".to_string(),
        "/System/Applications".to_string(),
        "/System/Applications/Utilities".to_string(),
        "/System/Library/CoreServices".to_string(),
        format!("{home}/Applications"),
    ];
    let file_name = if q.ends_with(".app") {
        q.to_string()
    } else {
        format!("{q}.app")
    };
    for dir in &dirs {
        let candidate = Path::new(dir).join(&file_name);
        if candidate.exists()
            && let Some(info) = bundle_info_from_path(&candidate)
        {
            return Some(info);
        }
    }

    // If a running app matched by word-prefix or substring, prefer it over launching an uninstalled/stopped bundle.
    if let Some((_, info)) = best_running {
        return Some(info);
    }

    // Fallback: match installed `.app` bundles on disk by word-prefix or substring (e.g. "T3 Code" -> "T3 Code (Beta).app").
    let mut disk_candidates = Vec::new();
    for dir in &dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("app") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let probe = AppInfo {
                name: stem.to_string(),
                bundle_id: None,
                pid: None,
                path: Some(path.to_string_lossy().into_owned()),
                running: false,
            };
            if probe.match_rank(q).is_some()
                && let Some(info) = bundle_info_from_path(&path)
            {
                disk_candidates.push((info, 0));
            }
        }
    }
    select_best_app_candidate(disk_candidates, q).map(|(_, info)| info)
}

pub(crate) fn should_activate_running(focus_mode: FocusMode) -> bool {
    focus_mode == FocusMode::Foreground
}

pub(crate) fn open_command_args(
    app_path: Option<&str>,
    query: &str,
    focus_mode: FocusMode,
) -> Vec<String> {
    let mut args = Vec::with_capacity(3);
    if focus_mode != FocusMode::Foreground {
        args.push("-g".into());
    }
    if let Some(path) = app_path {
        args.push(path.into());
    } else {
        let flag = if query.contains('.') { "-b" } else { "-a" };
        args.push(flag.into());
        args.push(query.into());
    }
    args
}

pub fn default_url_app(url: &str) -> Option<AppInfo> {
    let trimmed = desktop_proto::validate_open_url(url).ok()?;
    let ns_str = NSString::from_str(trimmed);
    let ns_url = NSURL::URLWithString(&ns_str)?;
    let app_url = NSWorkspace::sharedWorkspace().URLForApplicationToOpenURL(&ns_url)?;
    let path = app_url.path()?;
    bundle_info_from_path(Path::new(&path.to_string()))
}

pub(crate) fn open_url_command_args(url: &str, background: bool) -> Vec<String> {
    let mut args = Vec::with_capacity(3);
    if background {
        args.push("-g".into());
    }
    args.push("-u".into());
    args.push(url.into());
    args
}

fn run_open_subprocess(
    cmd: Command,
    timeout: Duration,
    spawn_context: &str,
    exit_prefix: &str,
    exit_next: &str,
    timeout_next: &str,
) -> Result<(), RpcError> {
    let output = match subprocess::run_command_with_timeout(cmd, timeout) {
        Ok(output) => output,
        Err(SubprocessError::TimedOut { timeout, pid }) => {
            tracing::warn!(
                pid,
                timeout_ms = timeout.as_millis(),
                context = spawn_context,
                "/usr/bin/open timed out"
            );
            return Err(subprocess::timeout_rpc_error(
                "/usr/bin/open",
                timeout,
                timeout_next,
            ));
        }
        Err(err) => {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("failed to invoke /usr/bin/open for {spawn_context}: {err}"),
                "Verify macOS LaunchServices is available on this host.",
            ));
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        let msg = if detail.is_empty() {
            format!("{exit_prefix} exited with {}", output.status)
        } else {
            format!("{exit_prefix} exited with {}: {detail}", output.status)
        };
        return Err(RpcError::with_next(ErrorCode::BackendError, msg, exit_next));
    }
    Ok(())
}

pub fn open_url(url: &str, background: bool) -> Result<(), RpcError> {
    let trimmed = desktop_proto::validate_open_url(url)?;
    let args = open_url_command_args(trimmed, background);
    let mut cmd = Command::new("/usr/bin/open");
    cmd.args(&args);
    run_open_subprocess(
        cmd,
        OPEN_TIMEOUT,
        "URL",
        "/usr/bin/open",
        "Ensure a default web browser is registered and the URL is well-formed.",
        "macOS LaunchServices or the default web browser may be stalled or showing a modal dialog. Retry or inspect running browser processes.",
    )
}

fn expand_open_file_path(path: &str) -> Result<std::path::PathBuf, RpcError> {
    let trimmed = desktop_proto::validate_open_file_path(path)?;
    if trimmed == "~" || trimmed.starts_with("~/") {
        let home = std::env::var_os("HOME").ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::InvalidInput,
                "cannot expand '~' because HOME is not set",
                "Pass an explicit absolute path starting with '/'.",
            )
        })?;
        let mut expanded = std::path::PathBuf::from(home);
        if let Some(rest) = trimmed.strip_prefix("~/") {
            expanded.push(rest);
        }
        return Ok(expanded);
    }
    Ok(std::path::PathBuf::from(trimmed))
}

pub fn default_file_app(path: &str) -> Option<AppInfo> {
    let resolved = expand_open_file_path(path).ok()?;
    let path_str = resolved.to_str()?;
    let ns_path = NSString::from_str(path_str);
    let file_url = NSURL::fileURLWithPath(&ns_path);
    let app_url = NSWorkspace::sharedWorkspace().URLForApplicationToOpenURL(&file_url)?;
    let app_path = app_url.path()?;
    bundle_info_from_path(Path::new(&app_path.to_string()))
}

pub(crate) fn open_file_command_args(
    path: &str,
    app: Option<&str>,
    reveal: bool,
    background: bool,
) -> Vec<String> {
    let mut args = Vec::with_capacity(5);
    if background {
        args.push("-g".into());
    }
    if reveal {
        args.push("-R".into());
    } else if let Some(app_name) = app.map(str::trim).filter(|s| !s.is_empty()) {
        let flag = if app_name.contains('.') && !app_name.ends_with(".app") {
            "-b"
        } else {
            "-a"
        };
        args.push(flag.into());
        args.push(app_name.into());
    }
    args.push("--".into());
    args.push(path.into());
    args
}

pub fn open_file(
    path: &str,
    app: Option<&str>,
    reveal: bool,
    background: bool,
) -> Result<(), RpcError> {
    let resolved = expand_open_file_path(path)?;
    if !resolved.exists() {
        return Err(RpcError::with_next(
            ErrorCode::NotFound,
            format!("file or directory not found: {}", resolved.display()),
            "Verify the path exists on this host before calling open_file.",
        ));
    }
    let resolved_str = resolved.to_str().ok_or_else(|| {
        RpcError::new(
            ErrorCode::InvalidInput,
            "open_file path must be valid UTF-8",
        )
    })?;
    let args = open_file_command_args(resolved_str, app, reveal, background);
    let mut cmd = Command::new("/usr/bin/open");
    cmd.args(&args);
    run_open_subprocess(
        cmd,
        OPEN_TIMEOUT,
        "file",
        "/usr/bin/open",
        "Ensure the file exists and any requested application is installed.",
        "macOS LaunchServices or the target application may be stalled (for example on a quarantine or permission prompt). Retry or verify the target app is responsive.",
    )
}

pub fn open_app(query: &str, focus_mode: FocusMode) -> Result<AppInfo, RpcError> {
    let app = find_app(query).ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::NotFound,
            format!("app {query:?} not found"),
            "Pass a valid macOS application name (e.g. \"Notes\") or bundle ID (e.g. \"com.apple.Notes\").",
        )
    })?;
    if let Some(pid) = app.pid {
        if !should_activate_running(focus_mode) {
            return Ok(app);
        }
        if activate_pid(pid as i32) {
            return Ok(app);
        }
    }
    let args = open_command_args(app.path.as_deref(), query, focus_mode);
    let mut cmd = Command::new("/usr/bin/open");
    cmd.args(&args);
    let exit_prefix = format!("/usr/bin/open {}", args.join(" "));
    run_open_subprocess(
        cmd,
        OPEN_TIMEOUT,
        "app",
        &exit_prefix,
        "Verify the application is installed, undamaged, and permitted to launch on this host.",
        "macOS LaunchServices or the application may be stalled on launch or a quarantine dialog. Check the desktop and retry.",
    )?;
    Ok(app)
}

pub fn windows(app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError> {
    if let Some(filter) = app_filter
        && filter.trim().is_empty()
    {
        return Ok(Vec::new());
    }
    let displays = displays()?;
    windows_with_displays(app_filter, &displays)
}

/// Enumerate on-screen windows reusing an already-fetched `displays` slice and caching per-PID
/// `NSRunningApplication` lookups across all windows belonging to the same process.
pub fn windows_with_displays(
    app_filter: Option<&str>,
    displays: &[DisplayInfo],
) -> Result<Vec<WindowInfo>, RpcError> {
    if let Some(filter) = app_filter
        && filter.trim().is_empty()
    {
        return Ok(Vec::new());
    }
    let front_pid = frontmost_pid();

    // SAFETY: CoreGraphics returns an owned CFArray of CFDictionary entries.
    let list_raw: CFArrayRef = unsafe {
        ffi::CGWindowListCopyWindowInfo(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            K_CG_NULL_WINDOW_ID,
        )
    };
    let Some(list) = (unsafe { CfOwned::from_owned(list_raw) }) else {
        return Ok(Vec::new());
    };

    let mut pid_apps: HashMap<i32, Option<AppInfo>> = HashMap::new();
    let mut out = Vec::new();
    // SAFETY: `list` is a valid CFArrayRef.
    let count = unsafe { ffi::CFArrayGetCount(list.as_ptr()) };
    for i in 0..count {
        // SAFETY: `i < count` is within bounds.
        let dict = unsafe { ffi::CFArrayGetValueAtIndex(list.as_ptr(), i) };
        if dict.is_null() {
            continue;
        }
        let pid = unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowOwnerPID")) }.unwrap_or(-1) as i32;
        if pid <= 0 {
            continue;
        }
        let Some(app) = pid_apps
            .entry(pid)
            .or_insert_with(|| running_app_for_pid(pid))
            .clone()
        else {
            continue;
        };
        if let Some(filter) = app_filter
            && !app.matches_query(filter)
        {
            continue;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let alpha = unsafe { cf_to_f64(cf_dict_get(dict, "kCGWindowAlpha")) }.unwrap_or(1.0);
        if !alpha.is_finite() || alpha <= 0.0 {
            continue;
        }
        let layer = unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowLayer")) }.unwrap_or(0) as i32;
        // Skip system chrome/overlays above normal floating window layers unless explicitly filtered.
        if app_filter.is_none() && layer != 0 {
            continue;
        }
        let wid = unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowNumber")) }.unwrap_or(0) as u32;
        let title = unsafe { cf_to_string(cf_dict_get(dict, "kCGWindowName")) }.unwrap_or_default();
        let bounds_dict = unsafe { cf_dict_get(dict, "kCGWindowBounds") };
        let mut cg_rect = CGRect::default();
        if bounds_dict.is_null()
            || !unsafe { ffi::CGRectMakeWithDictionaryRepresentation(bounds_dict, &mut cg_rect) }
        {
            continue;
        }
        let bounds = Rect {
            x: cg_rect.origin.x,
            y: cg_rect.origin.y,
            width: cg_rect.size.width,
            height: cg_rect.size.height,
        };
        if bounds.is_empty() {
            continue;
        }
        let center = bounds.center();
        let display_index = displays
            .iter()
            .find(|d| d.bounds.contains(center))
            .map(|d| d.index);
        let focused = front_pid == Some(pid) && !out.iter().any(|w: &WindowInfo| w.focused);
        out.push(WindowInfo {
            id: wid,
            title,
            app,
            bounds,
            layer,
            alpha,
            focused,
            minimized: false,
            on_screen: true,
            display_index,
        });
    }
    if let Some(filter) = app_filter {
        return Ok(filter_windows_by_app(out, filter));
    }
    Ok(out)
}

/// macOS system backdrop, HUD, and screen-sharing daemons that maintain click-through full-screen
/// or non-zero-layer overlay windows which should not intercept `app_at_point` hit-testing for
/// normal application windows underneath them. Interactive menu-bar popovers (such as Control
/// Center and SystemUIServer) and layer-0 control surfaces are intentionally NOT skipped here so
/// app-scope/deny policies still cover them.
const SYSTEM_OVERLAY_BUNDLES: &[&str] = &[
    "com.apple.notificationcenterui",
    "com.apple.WindowManager",
    "com.apple.wallpaper.agent",
    "com.apple.screencaptureui",
    "com.apple.OSDUIHelper",
    "com.apple.TextInputUI.xpc.CursorUIViewService",
    "com.apple.universalcontrol",
];

/// Minimum window alpha required to count as an occluding surface in `app_at_point`
/// (skips invisible `0.0` and near-zero-alpha `<= 0.01` Chromium/Electron/AppKit tracking or
/// fade-out helper windows).
const MIN_HIT_TEST_ALPHA: f64 = 0.01;
/// Minimum width and height (in display points) required to count as an occluding surface in
/// `app_at_point` (skips empty, `1x1`, `2x2`, and `<= 2px` sliver sentinel/IME helper windows).
const MIN_HIT_TEST_DIM: f64 = 2.0;
/// Highest interactive macOS `CGWindowLevel` (`kCGPopUpMenuWindowLevel = 101`).
/// Layers above this (`kCGOverlayWindowLevel = 102`, `kCGHelpWindowLevel = 200` hover tooltips,
/// `kCGDraggingWindowLevel = 500` drag ghosts, `kCGScreenSaverWindowLevel = 1000`,
/// `kCGAssistiveTechHighWindowLevel = 1500`, `kCGCursorWindowLevel`) are non-occluding
/// overlays/tooltips/indicators and must not trigger false occlusion hits.
const MAX_INTERACTIVE_WINDOW_LAYER: i32 = 101;

/// Result of front-to-back `CGWindowListCopyWindowInfo` hit-testing at a screen point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HitTestWindow {
    pub app: AppInfo,
    pub window_id: Option<u32>,
}

#[derive(Debug, Clone)]
struct HitTestEntry {
    window_id: u32,
    rect: Rect,
    layer: i32,
    alpha: f64,
    pid: i32,
    on_screen: bool,
}

fn should_skip_hit_test_entry(entry: &HitTestEntry, own_pid: i32) -> bool {
    !entry.on_screen
        || !entry.alpha.is_finite()
        || entry.alpha <= MIN_HIT_TEST_ALPHA
        || entry.pid <= 0
        || entry.pid == own_pid
        || entry.layer < 0
        || entry.layer > MAX_INTERACTIVE_WINDOW_LAYER
        || !entry.rect.is_finite()
        || entry.rect.width <= MIN_HIT_TEST_DIM
        || entry.rect.height <= MIN_HIT_TEST_DIM
}

fn should_skip_hit_test_app(layer: i32, bundle_id: Option<&str>) -> bool {
    match bundle_id {
        // Dock owns full-screen wallpaper/backdrop layers and never hosts user document windows.
        Some("com.apple.dock") => true,
        Some(bid) if layer != 0 => SYSTEM_OVERLAY_BUNDLES.contains(&bid),
        _ => false,
    }
}

fn select_hit_test_window<F>(
    entries: impl IntoIterator<Item = HitTestEntry>,
    point: Point,
    own_pid: i32,
    mut resolve_app: F,
) -> Option<HitTestWindow>
where
    F: FnMut(i32) -> Option<AppInfo>,
{
    for entry in entries {
        if should_skip_hit_test_entry(&entry, own_pid) || !entry.rect.contains(point) {
            continue;
        }
        if let Some(app) = resolve_app(entry.pid) {
            if should_skip_hit_test_app(entry.layer, app.bundle_id.as_deref()) {
                continue;
            }
            return Some(HitTestWindow {
                app,
                window_id: (entry.window_id != 0).then_some(entry.window_id),
            });
        }
    }
    None
}

#[cfg(test)]
fn select_hit_test_app<F>(
    entries: impl IntoIterator<Item = HitTestEntry>,
    point: Point,
    own_pid: i32,
    resolve_app: F,
) -> Option<AppInfo>
where
    F: FnMut(i32) -> Option<AppInfo>,
{
    select_hit_test_window(entries, point, own_pid, resolve_app).map(|hit| hit.app)
}

pub fn window_at_point(point: Point) -> Result<Option<HitTestWindow>, RpcError> {
    // SAFETY: CoreGraphics returns an owned CFArray of on-screen windows front-to-back.
    let list_raw = unsafe {
        ffi::CGWindowListCopyWindowInfo(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            K_CG_NULL_WINDOW_ID,
        )
    };
    let Some(list) = (unsafe { CfOwned::from_owned(list_raw) }) else {
        return Ok(frontmost_app().map(|app| HitTestWindow {
            app,
            window_id: None,
        }));
    };
    let own_pid = std::process::id() as i32;
    // SAFETY: `list` is a valid CFArrayRef owned by `CfOwned`.
    let count = unsafe { ffi::CFArrayGetCount(list.as_ptr()) };
    let list_ptr = list.as_ptr();
    // Stream CoreGraphics entries lazily so hit-testing short-circuits on the top-most
    // matching window without unpacking every window on the desktop.
    let entries = (0..count).filter_map(|i| {
        // SAFETY: `i < count` is within bounds of `list` (kept alive for this call).
        let dict = unsafe { ffi::CFArrayGetValueAtIndex(list_ptr, i) };
        if dict.is_null() {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        // Per CGWindow.h, if `kCGWindowIsOnscreen` is absent, the window is not ordered on screen.
        let on_screen =
            unsafe { cf_to_bool(cf_dict_get(dict, "kCGWindowIsOnscreen")) }.unwrap_or(false);
        if !on_screen {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let alpha = unsafe { cf_to_f64(cf_dict_get(dict, "kCGWindowAlpha")) }.unwrap_or(1.0);
        if !alpha.is_finite() || alpha <= MIN_HIT_TEST_ALPHA {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let layer = unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowLayer")) }.unwrap_or(0) as i32;
        if !(0..=MAX_INTERACTIVE_WINDOW_LAYER).contains(&layer) {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let pid = unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowOwnerPID")) }.unwrap_or(-1) as i32;
        if pid <= 0 || pid == own_pid {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let window_id = unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowNumber")) }
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let bounds_dict = unsafe { cf_dict_get(dict, "kCGWindowBounds") };
        let mut cg_rect = CGRect::default();
        // SAFETY: `bounds_dict` is checked non-null before passing to CoreGraphics.
        if bounds_dict.is_null()
            || !unsafe { ffi::CGRectMakeWithDictionaryRepresentation(bounds_dict, &mut cg_rect) }
        {
            return None;
        }
        Some(HitTestEntry {
            window_id,
            rect: Rect {
                x: cg_rect.origin.x,
                y: cg_rect.origin.y,
                width: cg_rect.size.width,
                height: cg_rect.size.height,
            },
            layer,
            alpha,
            pid,
            on_screen,
        })
    });
    let mut pid_apps: HashMap<i32, Option<AppInfo>> = HashMap::new();
    let hit = select_hit_test_window(entries, point, own_pid, |pid| {
        pid_apps
            .entry(pid)
            .or_insert_with(|| running_app_for_pid(pid))
            .clone()
    });
    Ok(hit.or_else(|| {
        frontmost_app().map(|app| HitTestWindow {
            app,
            window_id: None,
        })
    }))
}

pub fn app_at_point(point: Point) -> Result<Option<AppInfo>, RpcError> {
    Ok(window_at_point(point)?.map(|hit| hit.app))
}

/// Bundle ID for macOS Notification Center (`layer=23` banners often reported as a full-display
/// container in `CGWindowListCopyWindowInfo`).
const NOTIFICATION_CENTER_BUNDLE_ID: &str = "com.apple.notificationcenterui";

/// macOS system daemons whose `layer > 0` windows are permanently click-through backdrops, HUDs,
/// or recording indicators rather than interactive overlays that intercept pointer clicks.
/// Unlike [`SYSTEM_OVERLAY_BUNDLES`] (used by `app_at_point` policy checks), this list
/// intentionally does NOT skip `com.apple.notificationcenterui` so active Notification Center
/// banners are detected and warned on.
const NON_OCCLUDING_OVERLAY_BUNDLES: &[&str] = &[
    "com.apple.dock",
    "com.apple.WindowManager",
    "com.apple.wallpaper.agent",
    "com.apple.screencaptureui",
    "com.apple.OSDUIHelper",
    "com.apple.TextInputUI.xpc.CursorUIViewService",
    "com.apple.universalcontrol",
];

/// macOS `kCGStatusWindowLevel` (menu-bar status items and status popovers).
const STATUS_WINDOW_LAYER: i32 = 25;
/// Maximum height (display points) of top-edge menu-bar status-item slivers skipped at
/// [`STATUS_WINDOW_LAYER`] so fullscreen windows do not trigger false occlusion warnings.
const MAX_MENUBAR_SLIVER_HEIGHT: f64 = 44.0;

#[derive(Debug, Clone)]
struct OverlayWindowEntry {
    window_id: u32,
    rect: Rect,
    layer: i32,
    alpha: f64,
    pid: i32,
    on_screen: bool,
}

#[derive(Debug, Clone, Copy)]
enum OverlayQuery {
    Rect(Rect),
    Point(Point),
}

impl OverlayQuery {
    fn matches(self, candidate: Rect) -> bool {
        match self {
            Self::Rect(r) => candidate.intersects(r),
            Self::Point(p) => candidate.contains(p),
        }
    }
}

fn is_menubar_status_sliver(layer: i32, rect: Rect, displays: &[DisplayInfo]) -> bool {
    if layer != STATUS_WINDOW_LAYER || rect.height > MAX_MENUBAR_SLIVER_HEIGHT {
        return false;
    }
    displays.iter().any(|d| {
        !d.bounds.is_empty()
            && rect.x < d.bounds.x + d.bounds.width
            && rect.x + rect.width > d.bounds.x
            && rect.y >= d.bounds.y - 2.0
            && rect.y + rect.height <= d.bounds.y + MAX_MENUBAR_SLIVER_HEIGHT
    })
}

fn is_full_display_container(rect: Rect, displays: &[DisplayInfo]) -> bool {
    displays.iter().any(|d| {
        !d.bounds.is_empty()
            && rect.intersects(d.bounds)
            && rect.width >= d.bounds.width * 0.9
            && rect.height >= d.bounds.height * 0.9
    })
}

fn merge_occluding_overlay(out: &mut Vec<OccludingOverlay>, candidate: OccludingOverlay) {
    let key = candidate.app.canonical_key();
    for existing in out.iter_mut() {
        if existing.layer == candidate.layer
            && existing.container_bounds == candidate.container_bounds
            && existing.app.canonical_key() == key
            && existing.bounds.intersects(candidate.bounds)
        {
            let x1 = existing.bounds.x.min(candidate.bounds.x);
            let y1 = existing.bounds.y.min(candidate.bounds.y);
            let x2 = (existing.bounds.x + existing.bounds.width)
                .max(candidate.bounds.x + candidate.bounds.width);
            let y2 = (existing.bounds.y + existing.bounds.height)
                .max(candidate.bounds.y + candidate.bounds.height);
            existing.bounds = Rect {
                x: x1,
                y: y1,
                width: x2 - x1,
                height: y2 - y1,
            };
            return;
        }
    }
    out.push(candidate);
}

#[allow(clippy::too_many_arguments)]
fn select_occluding_overlays<F, R>(
    entries: impl IntoIterator<Item = OverlayWindowEntry>,
    query: OverlayQuery,
    displays: &[DisplayInfo],
    own_pid: i32,
    excluded_window_ids: &[u32],
    exclude_pid: Option<u32>,
    mut resolve_app: F,
    mut refine_nc_rects: R,
) -> Vec<OccludingOverlay>
where
    F: FnMut(i32) -> Option<AppInfo>,
    R: FnMut(i32, Rect) -> Vec<Rect>,
{
    let mut out = Vec::new();
    for entry in entries {
        if !entry.on_screen
            || !entry.alpha.is_finite()
            || entry.alpha <= MIN_HIT_TEST_ALPHA
            || entry.pid <= 0
            || entry.pid == own_pid
            || exclude_pid.is_some_and(|p| p == entry.pid as u32)
            || entry.layer <= 0
            || entry.layer > MAX_INTERACTIVE_WINDOW_LAYER
            || !entry.rect.is_finite()
            || entry.rect.width <= MIN_HIT_TEST_DIM
            || entry.rect.height <= MIN_HIT_TEST_DIM
            || excluded_window_ids.binary_search(&entry.window_id).is_ok()
            || is_menubar_status_sliver(entry.layer, entry.rect, displays)
            || !query.matches(entry.rect)
        {
            continue;
        }
        let Some(app) = resolve_app(entry.pid) else {
            continue;
        };
        if app
            .bundle_id
            .as_deref()
            .is_some_and(|bid| NON_OCCLUDING_OVERLAY_BUNDLES.contains(&bid))
        {
            continue;
        }
        let full_display = is_full_display_container(entry.rect, displays);
        if app.bundle_id.as_deref() == Some(NOTIFICATION_CENTER_BUNDLE_ID) && full_display {
            let refined = refine_nc_rects(entry.pid, entry.rect);
            if !refined.is_empty() {
                for banner_rect in refined {
                    if query.matches(banner_rect) {
                        merge_occluding_overlay(
                            &mut out,
                            OccludingOverlay {
                                app: app.clone(),
                                layer: entry.layer,
                                bounds: banner_rect,
                                container_bounds: false,
                            },
                        );
                    }
                }
                continue;
            }
        }
        merge_occluding_overlay(
            &mut out,
            OccludingOverlay {
                app,
                layer: entry.layer,
                bounds: entry.rect,
                container_bounds: full_display,
            },
        );
    }
    out
}

fn query_occluding_overlays(
    query: OverlayQuery,
    exclude_pid: Option<u32>,
) -> Vec<OccludingOverlay> {
    // SAFETY: CoreGraphics returns an owned CFArray of on-screen windows front-to-back.
    let list_raw = unsafe {
        ffi::CGWindowListCopyWindowInfo(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            K_CG_NULL_WINDOW_ID,
        )
    };
    let Some(list) = (unsafe { CfOwned::from_owned(list_raw) }) else {
        return Vec::new();
    };
    let own_pid = std::process::id() as i32;
    let excluded_window_ids = crate::overlay::daemon_owned_window_ids();
    let displays = displays().unwrap_or_default();
    // SAFETY: `list` is a valid CFArrayRef owned by `CfOwned`.
    let count = unsafe { ffi::CFArrayGetCount(list.as_ptr()) };
    let list_ptr = list.as_ptr();
    let entries = (0..count).filter_map(|i| {
        // SAFETY: `i < count` is within bounds of `list`.
        let dict = unsafe { ffi::CFArrayGetValueAtIndex(list_ptr, i) };
        if dict.is_null() {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let on_screen =
            unsafe { cf_to_bool(cf_dict_get(dict, "kCGWindowIsOnscreen")) }.unwrap_or(false);
        if !on_screen {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let layer = unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowLayer")) }.unwrap_or(0) as i32;
        if !(1..=MAX_INTERACTIVE_WINDOW_LAYER).contains(&layer) {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let alpha = unsafe { cf_to_f64(cf_dict_get(dict, "kCGWindowAlpha")) }.unwrap_or(1.0);
        if !alpha.is_finite() || alpha <= MIN_HIT_TEST_ALPHA {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let pid = unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowOwnerPID")) }.unwrap_or(-1) as i32;
        if pid <= 0 || pid == own_pid || exclude_pid.is_some_and(|p| p == pid as u32) {
            return None;
        }
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let window_id =
            unsafe { cf_to_i64(cf_dict_get(dict, "kCGWindowNumber")) }.unwrap_or(0) as u32;
        // SAFETY: `dict` is a non-null CFDictionaryRef element from CoreGraphics.
        let bounds_dict = unsafe { cf_dict_get(dict, "kCGWindowBounds") };
        let mut cg_rect = CGRect::default();
        // SAFETY: `bounds_dict` is checked non-null before passing to CoreGraphics.
        if bounds_dict.is_null()
            || !unsafe { ffi::CGRectMakeWithDictionaryRepresentation(bounds_dict, &mut cg_rect) }
        {
            return None;
        }
        Some(OverlayWindowEntry {
            window_id,
            rect: Rect {
                x: cg_rect.origin.x,
                y: cg_rect.origin.y,
                width: cg_rect.size.width,
                height: cg_rect.size.height,
            },
            layer,
            alpha,
            pid,
            on_screen,
        })
    });
    let mut pid_apps: HashMap<i32, Option<AppInfo>> = HashMap::new();
    let mut nc_rects_cache: HashMap<i32, Vec<Rect>> = HashMap::new();
    select_occluding_overlays(
        entries,
        query,
        &displays,
        own_pid,
        &excluded_window_ids,
        exclude_pid,
        |pid| {
            pid_apps
                .entry(pid)
                .or_insert_with(|| running_app_for_pid(pid))
                .clone()
        },
        |pid, container_rect| {
            nc_rects_cache
                .entry(pid)
                .or_insert_with(|| crate::ax::notification_center_banner_rects(pid, container_rect))
                .clone()
        },
    )
}

pub fn occluding_overlays_in_rect(rect: Rect, exclude_pid: Option<u32>) -> Vec<OccludingOverlay> {
    if rect.is_empty() {
        return Vec::new();
    }
    query_occluding_overlays(OverlayQuery::Rect(rect), exclude_pid)
}

pub fn occluding_overlays_at_point(
    point: Point,
    exclude_pid: Option<u32>,
) -> Vec<OccludingOverlay> {
    if !point.x.is_finite() || !point.y.is_finite() {
        return Vec::new();
    }
    query_occluding_overlays(OverlayQuery::Point(point), exclude_pid)
}

pub fn focus_window(window_id: u32) -> Result<WindowInfo, RpcError> {
    let all = windows(None)?;
    let win = all.into_iter().find(|w| w.id == window_id).ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::NotFound,
            format!("window w{window_id} not found"),
            "Call list_windows to inspect currently open window IDs.",
        )
    })?;
    if let Some(pid) = win.app.pid {
        activate_pid(pid as i32);
    }
    let _ = crate::ax::raise_window_by_title(win.app.pid.unwrap_or(0) as i32, &win.title);
    Ok(win)
}

#[allow(dead_code)]
fn _keep_nsurl_import(_: Option<&NSURL>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_app_respects_focus_mode_activation_and_command_args() {
        assert!(!should_activate_running(FocusMode::Background));
        assert!(!should_activate_running(FocusMode::Auto));
        assert!(should_activate_running(FocusMode::Foreground));

        assert_eq!(
            open_command_args(
                Some("/Applications/Notes.app"),
                "Notes",
                FocusMode::Background
            ),
            vec!["-g", "/Applications/Notes.app"]
        );
        assert_eq!(
            open_command_args(Some("/Applications/Notes.app"), "Notes", FocusMode::Auto),
            vec!["-g", "/Applications/Notes.app"]
        );
        assert_eq!(
            open_command_args(
                Some("/Applications/Notes.app"),
                "Notes",
                FocusMode::Foreground
            ),
            vec!["/Applications/Notes.app"]
        );

        assert_eq!(
            open_command_args(None, "Notes", FocusMode::Background),
            vec!["-g", "-a", "Notes"]
        );
        assert_eq!(
            open_command_args(None, "com.apple.Notes", FocusMode::Auto),
            vec!["-g", "-b", "com.apple.Notes"]
        );
        assert_eq!(
            open_command_args(None, "com.apple.Notes", FocusMode::Foreground),
            vec!["-b", "com.apple.Notes"]
        );
    }

    #[test]
    fn open_app_running_finder_in_background_and_auto_does_not_steal_focus() {
        let Some(finder) = find_app("Finder").filter(|a| a.pid.is_some()) else {
            return;
        };
        let before = frontmost_pid();
        let app_bg = open_app("Finder", FocusMode::Background).unwrap();
        assert_eq!(app_bg.bundle_id.as_deref(), Some("com.apple.finder"));
        let app_auto = open_app("Finder", FocusMode::Auto).unwrap();
        assert_eq!(app_auto.bundle_id.as_deref(), Some("com.apple.finder"));
        if before != finder.pid.map(|p| p as i32) {
            assert_eq!(frontmost_pid(), before);
        }
    }

    #[test]
    fn select_best_app_candidate_prefers_exact_and_regular_gui_app_over_helpers() {
        let helper = AppInfo {
            name: "T3 Code (Beta) Helper (Renderer)".into(),
            bundle_id: Some("com.t3tools.t3code.helper.renderer".into()),
            pid: Some(101),
            path: None,
            running: true,
        };
        let main_beta = AppInfo {
            name: "T3 Code (Beta)".into(),
            bundle_id: Some("com.t3tools.t3code".into()),
            pid: Some(100),
            path: Some("/Applications/T3 Code (Beta).app".into()),
            running: true,
        };
        let exact_app = AppInfo {
            name: "T3 Code".into(),
            bundle_id: Some("com.t3tools.t3code.stable".into()),
            pid: Some(102),
            path: Some("/Applications/T3 Code.app".into()),
            running: true,
        };

        // Helper appears first in the list, yet the Regular GUI app wins over Prohibited helper.
        let chosen =
            select_best_app_candidate(vec![(helper.clone(), 0), (main_beta.clone(), 2)], "T3 Code")
                .unwrap();
        assert_eq!(chosen.0, AppMatchRank::WordPrefix);
        assert_eq!(chosen.1.name, "T3 Code (Beta)");

        // Even with equal activation priority, shorter name ("T3 Code (Beta)") beats longer helper.
        let chosen_same_prio =
            select_best_app_candidate(vec![(helper.clone(), 2), (main_beta.clone(), 2)], "T3 Code")
                .unwrap();
        assert_eq!(chosen_same_prio.1.name, "T3 Code (Beta)");

        // Exact match always beats word-prefix even if listed last.
        let chosen_exact =
            select_best_app_candidate(vec![(helper, 0), (main_beta, 2), (exact_app, 2)], "T3 Code")
                .unwrap();
        assert_eq!(chosen_exact.0, AppMatchRank::Exact);
        assert_eq!(chosen_exact.1.name, "T3 Code");

        // Empty query returns None.
        assert!(select_best_app_candidate(Vec::<(AppInfo, u8)>::new(), "").is_none());
    }

    fn mock_app(name: &str, bundle_id: &str, pid: u32) -> AppInfo {
        AppInfo {
            name: name.into(),
            bundle_id: Some(bundle_id.into()),
            pid: Some(pid),
            path: None,
            running: true,
        }
    }

    #[test]
    fn hit_test_skips_notification_center_system_overlays_and_own_stop_panel() {
        let full = Rect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let browser_rect = Rect {
            x: 225.0,
            y: 30.0,
            width: 1470.0,
            height: 833.0,
        };
        let own_pid = 999;
        let apps: HashMap<i32, AppInfo> = HashMap::from([
            (own_pid, mock_app("desktopd", "com.syz.agent-desktop", 999)),
            (
                10,
                mock_app("Notification Center", "com.apple.notificationcenterui", 10),
            ),
            (11, mock_app("Dock", "com.apple.dock", 11)),
            (12, mock_app("WindowManager", "com.apple.WindowManager", 12)),
            (13, mock_app("Wallpaper", "com.apple.wallpaper.agent", 13)),
            (14, mock_app("截屏", "com.apple.screencaptureui", 14)),
            (20, mock_app("Helium", "net.imput.helium", 20)),
        ]);

        let entries = vec![
            // Own AgentDesktop Stop pill at NSStatusWindowLevel (25).
            HitTestEntry {
                window_id: 1,
                rect: full,
                layer: 25,
                alpha: 1.0,
                pid: own_pid,
                on_screen: true,
            },
            // ScreenCaptureKit sharing-indicator overlays ("截屏" / screencaptureui) both inside
            // interactive non-zero layers (layer 24, exercising `SYSTEM_OVERLAY_BUNDLES`) and at
            // screensaver level (layer 1000).
            HitTestEntry {
                window_id: 2,
                rect: full,
                layer: 24,
                alpha: 1.0,
                pid: 14,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 3,
                rect: full,
                layer: 1000,
                alpha: 1.0,
                pid: 14,
                on_screen: true,
            },
            // Invisible full-screen Notification Center overlay at non-zero layer.
            HitTestEntry {
                window_id: 4,
                rect: full,
                layer: 20,
                alpha: 1.0,
                pid: 10,
                on_screen: true,
            },
            // Dock backdrop at both layer 20 and layer 0, plus WindowManager and Wallpaper overlays.
            HitTestEntry {
                window_id: 5,
                rect: full,
                layer: 20,
                alpha: 1.0,
                pid: 11,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 6,
                rect: full,
                layer: 0,
                alpha: 1.0,
                pid: 11,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 7,
                rect: full,
                layer: 19,
                alpha: 1.0,
                pid: 12,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 8,
                rect: full,
                layer: 25,
                alpha: 1.0,
                pid: 13,
                on_screen: true,
            },
            // Transparent helper window.
            HitTestEntry {
                window_id: 9,
                rect: full,
                layer: 0,
                alpha: 0.0,
                pid: 10,
                on_screen: true,
            },
            // Real browser window underneath.
            HitTestEntry {
                window_id: 10,
                rect: browser_rect,
                layer: 0,
                alpha: 1.0,
                pid: 20,
                on_screen: true,
            },
        ];

        let hit = select_hit_test_app(entries, Point { x: 840.0, y: 385.0 }, own_pid, |pid| {
            apps.get(&pid).cloned()
        });
        assert_eq!(
            hit.as_ref().and_then(|a| a.bundle_id.as_deref()),
            Some("net.imput.helium")
        );
    }

    #[test]
    fn hit_test_skips_negative_layer_desktop_widgets_and_keeps_interactive_overlays() {
        let rect = Rect {
            x: 100.0,
            y: 100.0,
            width: 600.0,
            height: 400.0,
        };
        let apps: HashMap<i32, AppInfo> = HashMap::from([
            (
                10,
                mock_app("Notification Center", "com.apple.notificationcenterui", 10),
            ),
            (
                15,
                mock_app("Control Center", "com.apple.controlcenter", 15),
            ),
            (30, mock_app("1Password", "com.1password.1password", 30)),
            (40, mock_app("Google Chrome", "com.google.Chrome", 40)),
        ]);

        // Negative-layer desktop widget should be skipped (returns None when no normal window matches).
        let widget_only = vec![HitTestEntry {
            window_id: 1,
            rect,
            layer: -2_147_483_601,
            alpha: 1.0,
            pid: 10,
            on_screen: true,
        }];
        assert!(
            select_hit_test_app(widget_only, Point { x: 200.0, y: 200.0 }, 999, |pid| {
                apps.get(&pid).cloned()
            })
            .is_none()
        );

        // Interactive Control Center popover (layer=25) MUST still be detected so deny_apps /
        // confirm_apps / scoped session policies protect it.
        let with_control_center = vec![
            HitTestEntry {
                window_id: 2,
                rect,
                layer: 25,
                alpha: 1.0,
                pid: 15,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 3,
                rect,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
        ];
        let cc_hit = select_hit_test_app(
            with_control_center,
            Point { x: 200.0, y: 200.0 },
            999,
            |pid| apps.get(&pid).cloned(),
        );
        assert_eq!(
            cc_hit.as_ref().and_then(|a| a.bundle_id.as_deref()),
            Some("com.apple.controlcenter")
        );

        // Real third-party floating panel (layer=3) or popup menu (layer=101) MUST still be
        // detected so deny_apps / confirm_apps / session app scope protect it.
        let with_floating = vec![
            HitTestEntry {
                window_id: 4,
                rect,
                layer: 3,
                alpha: 1.0,
                pid: 30,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 5,
                rect,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
        ];
        let hit = select_hit_test_app(with_floating, Point { x: 200.0, y: 200.0 }, 999, |pid| {
            apps.get(&pid).cloned()
        });
        assert_eq!(
            hit.as_ref().and_then(|a| a.bundle_id.as_deref()),
            Some("com.1password.1password")
        );

        // App popup menu (kCGPopUpMenuWindowLevel = 101) is also preserved.
        let with_popup = vec![HitTestEntry {
            window_id: 6,
            rect,
            layer: 101,
            alpha: 1.0,
            pid: 40,
            on_screen: true,
        }];
        let popup_hit = select_hit_test_app(with_popup, Point { x: 200.0, y: 200.0 }, 999, |pid| {
            apps.get(&pid).cloned()
        });
        assert_eq!(
            popup_hit.as_ref().and_then(|a| a.bundle_id.as_deref()),
            Some("com.google.Chrome")
        );

        // Layer-0 screencaptureui interactive surface MUST still be detected (only non-zero-layer
        // ScreenCaptureKit sharing-indicator overlays are skipped).
        let mut apps_with_sc = apps;
        apps_with_sc.insert(14, mock_app("截屏", "com.apple.screencaptureui", 14));
        let with_sc_layer0 = vec![
            HitTestEntry {
                window_id: 7,
                rect,
                layer: 0,
                alpha: 1.0,
                pid: 14,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 8,
                rect,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
        ];
        let sc_hit =
            select_hit_test_app(with_sc_layer0, Point { x: 200.0, y: 200.0 }, 999, |pid| {
                apps_with_sc.get(&pid).cloned()
            });
        assert_eq!(
            sc_hit.as_ref().and_then(|a| a.bundle_id.as_deref()),
            Some("com.apple.screencaptureui")
        );
    }

    #[test]
    fn hit_test_filters_offscreen_near_zero_alpha_tiny_helpers_and_non_occluding_layers() {
        let target_pt = Point {
            x: 618.0,
            y: 1027.0,
        };
        let t3_rect = Rect {
            x: 480.0,
            y: 214.0,
            width: 1513.0,
            height: 985.0,
        };
        let apps: HashMap<i32, AppInfo> = HashMap::from([
            (40, mock_app("Google Chrome", "com.google.Chrome", 40)),
            (50, mock_app("T3 Code (Beta)", "com.t3tools.t3code", 50)),
            (60, mock_app("OSDUIHelper", "com.apple.OSDUIHelper", 60)),
            (
                61,
                mock_app(
                    "CursorUIViewService",
                    "com.apple.TextInputUI.xpc.CursorUIViewService",
                    61,
                ),
            ),
            (
                62,
                mock_app("Universal Control", "com.apple.universalcontrol", 62),
            ),
        ]);

        let entries = vec![
            // Chrome window marked offscreen despite appearing in CGWindowList.
            HitTestEntry {
                window_id: 1,
                rect: t3_rect,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: false,
            },
            // Chrome near-zero alpha fade/tracking helper window.
            HitTestEntry {
                window_id: 2,
                rect: t3_rect,
                layer: 3,
                alpha: 0.005,
                pid: 40,
                on_screen: true,
            },
            // Chrome 1x1 sentinel helper window at target point.
            HitTestEntry {
                window_id: 3,
                rect: Rect {
                    x: 618.0,
                    y: 1027.0,
                    width: 1.0,
                    height: 1.0,
                },
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
            // Chrome 2px sliver edge helper window.
            HitTestEntry {
                window_id: 4,
                rect: Rect {
                    x: 500.0,
                    y: 1026.0,
                    width: 400.0,
                    height: 2.0,
                },
                layer: 3,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
            // Chrome non-occluding tooltip (`kCGHelpWindowLevel = 200`), overlay (102), and drag ghost (500).
            HitTestEntry {
                window_id: 5,
                rect: t3_rect,
                layer: 200,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 6,
                rect: t3_rect,
                layer: 102,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 7,
                rect: t3_rect,
                layer: 500,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
            // macOS click-through HUD, input-source cursor badge, and Universal Control overlays.
            HitTestEntry {
                window_id: 8,
                rect: t3_rect,
                layer: 25,
                alpha: 1.0,
                pid: 60,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 9,
                rect: t3_rect,
                layer: 25,
                alpha: 1.0,
                pid: 61,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 10,
                rect: t3_rect,
                layer: 25,
                alpha: 1.0,
                pid: 62,
                on_screen: true,
            },
            // Focused T3 Code window underneath.
            HitTestEntry {
                window_id: 11,
                rect: t3_rect,
                layer: 0,
                alpha: 1.0,
                pid: 50,
                on_screen: true,
            },
            // Background Chrome window behind T3 Code.
            HitTestEntry {
                window_id: 12,
                rect: t3_rect,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
        ];

        let hit = select_hit_test_app(entries, target_pt, 999, |pid| apps.get(&pid).cloned());
        assert_eq!(
            hit.as_ref().and_then(|a| a.bundle_id.as_deref()),
            Some("com.t3tools.t3code")
        );

        // Translucent real floating window (alpha 0.5, 100x40, layer 3) is NOT skipped.
        let real_translucent = vec![
            HitTestEntry {
                window_id: 13,
                rect: Rect {
                    x: 560.0,
                    y: 1000.0,
                    width: 100.0,
                    height: 40.0,
                },
                layer: 3,
                alpha: 0.5,
                pid: 40,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 14,
                rect: t3_rect,
                layer: 0,
                alpha: 1.0,
                pid: 50,
                on_screen: true,
            },
        ];
        let hit_translucent = select_hit_test_app(real_translucent, target_pt, 999, |pid| {
            apps.get(&pid).cloned()
        });
        assert_eq!(
            hit_translucent
                .as_ref()
                .and_then(|a| a.bundle_id.as_deref()),
            Some("com.google.Chrome")
        );
    }

    #[test]
    fn select_hit_test_window_distinguishes_same_pid_sibling_windows_and_preserves_filters() {
        let apps: HashMap<i32, AppInfo> = HashMap::from([
            (40, mock_app("Google Chrome", "com.google.Chrome", 40)),
            (
                10,
                mock_app("Notification Center", "com.apple.notificationcenterui", 10),
            ),
        ]);
        let front_sibling = Rect {
            x: 100.0,
            y: 100.0,
            width: 800.0,
            height: 600.0,
        };
        let back_sibling = Rect {
            x: 100.0,
            y: 100.0,
            width: 1200.0,
            height: 800.0,
        };
        let entries = vec![
            // Non-occluding system overlay and offscreen/transparent helper windows are skipped.
            HitTestEntry {
                window_id: 901,
                rect: back_sibling,
                layer: 20,
                alpha: 1.0,
                pid: 10,
                on_screen: true,
            },
            HitTestEntry {
                window_id: 902,
                rect: back_sibling,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: false,
            },
            HitTestEntry {
                window_id: 903,
                rect: back_sibling,
                layer: 3,
                alpha: 0.005,
                pid: 40,
                on_screen: true,
            },
            // Front sibling window of PID 40.
            HitTestEntry {
                window_id: 202,
                rect: front_sibling,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
            // Back sibling window of the same PID 40.
            HitTestEntry {
                window_id: 101,
                rect: back_sibling,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            },
        ];

        // Inside the overlapping region, the front sibling window ID wins.
        let overlap_hit =
            select_hit_test_window(entries.clone(), Point { x: 400.0, y: 300.0 }, 999, |pid| {
                apps.get(&pid).cloned()
            })
            .expect("should hit front sibling");
        assert_eq!(overlap_hit.app.pid, Some(40));
        assert_eq!(overlap_hit.window_id, Some(202));

        // Outside the front sibling, the back sibling window ID is returned.
        let back_hit = select_hit_test_window(
            entries,
            Point {
                x: 1100.0,
                y: 750.0,
            },
            999,
            |pid| apps.get(&pid).cloned(),
        )
        .expect("should hit back sibling");
        assert_eq!(back_hit.app.pid, Some(40));
        assert_eq!(back_hit.window_id, Some(101));

        // Missing/zero kCGWindowNumber preserves app hit-testing with window_id = None.
        let zero_wid_hit = select_hit_test_window(
            vec![HitTestEntry {
                window_id: 0,
                rect: front_sibling,
                layer: 0,
                alpha: 1.0,
                pid: 40,
                on_screen: true,
            }],
            Point { x: 400.0, y: 300.0 },
            999,
            |pid| apps.get(&pid).cloned(),
        )
        .expect("zero window_id should still match app");
        assert_eq!(zero_wid_hit.app.pid, Some(40));
        assert_eq!(zero_wid_hit.window_id, None);
    }

    #[test]
    fn build_display_info_skips_non_finite_and_keeps_indices_dense() {
        let raw = [
            (
                10,
                false,
                Rect {
                    x: f64::INFINITY,
                    y: 0.0,
                    width: 0.0,
                    height: 0.0,
                },
                0,
                0,
            ),
            (
                20,
                true,
                Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1728.0,
                    height: 1117.0,
                },
                3456,
                2234,
            ),
        ];
        let mut out = Vec::new();
        for (id, main, bounds, pw, ph) in raw {
            if let Some(info) = build_display_info(out.len() as u32, id, main, bounds, pw, ph) {
                out.push(info);
            }
        }
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].index, 0);
        assert_eq!(out[0].id, 20);
        assert_eq!(out[0].scale, 2.0);
    }

    #[test]
    fn open_url_command_args_uses_u_flag_and_optional_background_g() {
        assert_eq!(
            open_url_command_args("https://www.youtube.com", false),
            vec!["-u", "https://www.youtube.com"]
        );
        assert_eq!(
            open_url_command_args("https://www.youtube.com", true),
            vec!["-g", "-u", "https://www.youtube.com"]
        );
        // Invalid schemes fail validation at the backend boundary without invoking /usr/bin/open.
        assert_eq!(
            open_url("file:///etc/passwd", false).unwrap_err().code,
            ErrorCode::InvalidInput
        );
        // Invalid schemes do not resolve a default URL handler either.
        assert!(default_url_app("file:///etc/passwd").is_none());
    }

    #[test]
    fn open_file_command_args_respects_background_reveal_and_app_flags() {
        assert_eq!(
            open_file_command_args("/tmp/notes.pdf", None, false, false),
            vec!["--", "/tmp/notes.pdf"]
        );
        assert_eq!(
            open_file_command_args("/tmp/notes.pdf", None, false, true),
            vec!["-g", "--", "/tmp/notes.pdf"]
        );
        assert_eq!(
            open_file_command_args("/tmp/notes.pdf", None, true, true),
            vec!["-g", "-R", "--", "/tmp/notes.pdf"]
        );
        assert_eq!(
            open_file_command_args("/tmp/notes.pdf", Some("Preview"), false, false),
            vec!["-a", "Preview", "--", "/tmp/notes.pdf"]
        );
        assert_eq!(
            open_file_command_args("/tmp/notes.pdf", Some("com.apple.Preview"), false, true),
            vec!["-g", "-b", "com.apple.Preview", "--", "/tmp/notes.pdf"]
        );
        assert_eq!(
            open_file("relative.txt", None, false, false)
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn local_host_name_helper_trims_output_and_falls_back_on_error_or_timeout() {
        let mut ok_cmd = Command::new("/bin/sh");
        ok_cmd.args(["-c", "printf '  studio-mac  \\n'"]);
        assert_eq!(
            resolve_local_host_name_with(ok_cmd, Duration::from_secs(2)),
            "studio-mac"
        );

        let mut empty_cmd = Command::new("/bin/sh");
        empty_cmd.args(["-c", "printf '   \\n'"]);
        assert_eq!(
            resolve_local_host_name_with(empty_cmd, Duration::from_secs(2)),
            "local-mac"
        );

        let mut fail_cmd = Command::new("/bin/sh");
        fail_cmd.args(["-c", "echo 'host' && exit 1"]);
        assert_eq!(
            resolve_local_host_name_with(fail_cmd, Duration::from_secs(2)),
            "local-mac"
        );

        let mut stalled_cmd = Command::new("/bin/sh");
        stalled_cmd.args(["-c", "exec sleep 60"]);
        let start = std::time::Instant::now();
        assert_eq!(
            resolve_local_host_name_with(stalled_cmd, Duration::from_millis(120)),
            "local-mac"
        );
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "stalled scutil fallback should not block"
        );
    }

    #[test]
    fn open_subprocess_surfaces_stderr_and_classifies_timeout_with_next_hint() {
        let mut fail_cmd = Command::new("/bin/sh");
        fail_cmd.args([
            "-c",
            "echo 'Unable to find application named Foo' >&2; exit 1",
        ]);
        let fail_err = run_open_subprocess(
            fail_cmd,
            Duration::from_secs(2),
            "app",
            "/usr/bin/open -a Foo",
            "Verify app.",
            "Retry app.",
        )
        .unwrap_err();
        assert_eq!(fail_err.code, ErrorCode::BackendError);
        assert!(
            fail_err
                .message
                .contains("Unable to find application named Foo"),
            "stderr must be surfaced, got: {}",
            fail_err.message
        );
        assert_eq!(fail_err.next.as_deref(), Some("Verify app."));

        let mut stalled_cmd = Command::new("/bin/sh");
        stalled_cmd.args(["-c", "exec sleep 60"]);
        let start = std::time::Instant::now();
        let timeout_err = run_open_subprocess(
            stalled_cmd,
            Duration::from_millis(120),
            "app",
            "/usr/bin/open -a Foo",
            "Verify app.",
            "Retry app.",
        )
        .unwrap_err();
        assert_eq!(timeout_err.code, ErrorCode::Timeout);
        assert_eq!(timeout_err.next.as_deref(), Some("Retry app."));
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "timed-out open subprocess should return promptly"
        );
    }

    #[test]
    fn select_occluding_overlays_detects_notification_center_and_skips_click_through_backdrops() {
        let full = Rect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let displays = vec![DisplayInfo {
            index: 0,
            id: 1,
            main: true,
            bounds: full,
            pixel_width: 3840,
            pixel_height: 2160,
            scale: 2.0,
        }];
        let app_window = Rect {
            x: 100.0,
            y: 40.0,
            width: 1720.0,
            height: 980.0,
        };
        let own_pid = 999;
        let excluded_hud_wid = 777;
        let target_app_pid = 50;
        let apps: HashMap<i32, AppInfo> = HashMap::from([
            (own_pid, mock_app("desktopd", "com.syz.agent-desktop", 999)),
            (
                10,
                mock_app("Notification Center", "com.apple.notificationcenterui", 10),
            ),
            (11, mock_app("Dock", "com.apple.dock", 11)),
            (12, mock_app("WindowManager", "com.apple.WindowManager", 12)),
            (13, mock_app("Wallpaper", "com.apple.wallpaper.agent", 13)),
            (14, mock_app("Screenshot", "com.apple.screencaptureui", 14)),
            (15, mock_app("OSDUIHelper", "com.apple.OSDUIHelper", 15)),
            (
                16,
                mock_app(
                    "CursorUIViewService",
                    "com.apple.TextInputUI.xpc.CursorUIViewService",
                    16,
                ),
            ),
            (
                17,
                mock_app("Universal Control", "com.apple.universalcontrol", 17),
            ),
            (
                18,
                mock_app("Control Center", "com.apple.controlcenter", 18),
            ),
            (
                19,
                mock_app(
                    "UserNotificationCenter",
                    "com.apple.UserNotificationCenter",
                    19,
                ),
            ),
            (
                20,
                mock_app("AgentDesktop HUD", "com.syz.agent-desktop-copilot", 20),
            ),
            (
                target_app_pid,
                mock_app("TargetApp", "com.example.target", target_app_pid as u32),
            ),
        ]);

        let entries = vec![
            // Own Stop pill and external excluded Copilot HUD must be skipped.
            OverlayWindowEntry {
                window_id: 1,
                rect: full,
                layer: 25,
                alpha: 1.0,
                pid: own_pid,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: excluded_hud_wid,
                rect: Rect {
                    x: 500.0,
                    y: 200.0,
                    width: 600.0,
                    height: 400.0,
                },
                layer: 25,
                alpha: 1.0,
                pid: 20,
                on_screen: true,
            },
            // Permanently click-through macOS system daemons must be skipped.
            OverlayWindowEntry {
                window_id: 2,
                rect: full,
                layer: 20,
                alpha: 1.0,
                pid: 11,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 3,
                rect: full,
                layer: 19,
                alpha: 1.0,
                pid: 12,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 4,
                rect: full,
                layer: 25,
                alpha: 1.0,
                pid: 13,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 5,
                rect: full,
                layer: 24,
                alpha: 1.0,
                pid: 14,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 6,
                rect: full,
                layer: 25,
                alpha: 1.0,
                pid: 15,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 7,
                rect: full,
                layer: 25,
                alpha: 1.0,
                pid: 16,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 8,
                rect: full,
                layer: 25,
                alpha: 1.0,
                pid: 17,
                on_screen: true,
            },
            // Menu-bar status-item sliver at layer=25 must be skipped even for fullscreen targets.
            OverlayWindowEntry {
                window_id: 9,
                rect: Rect {
                    x: 1650.0,
                    y: 0.0,
                    width: 32.0,
                    height: 24.0,
                },
                layer: 25,
                alpha: 1.0,
                pid: 18,
                on_screen: true,
            },
            // Target app's own floating layer=3 window must be excluded via `exclude_pid`.
            OverlayWindowEntry {
                window_id: 10,
                rect: Rect {
                    x: 300.0,
                    y: 300.0,
                    width: 200.0,
                    height: 150.0,
                },
                layer: 3,
                alpha: 1.0,
                pid: target_app_pid,
                on_screen: true,
            },
            // Non-interactive/offscreen/layer=0/layer>101/transparent windows must be skipped.
            OverlayWindowEntry {
                window_id: 11,
                rect: full,
                layer: 0,
                alpha: 1.0,
                pid: 19,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 12,
                rect: full,
                layer: 200,
                alpha: 1.0,
                pid: 19,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 13,
                rect: full,
                layer: 23,
                alpha: 1.0,
                pid: 19,
                on_screen: false,
            },
            OverlayWindowEntry {
                window_id: 14,
                rect: full,
                layer: 23,
                alpha: 0.005,
                pid: 19,
                on_screen: true,
            },
            // Real Notification Center layer=23 full-display overlay container (board-feedback-1870).
            OverlayWindowEntry {
                window_id: 15,
                rect: full,
                layer: 23,
                alpha: 1.0,
                pid: 10,
                on_screen: true,
            },
            // Real UserNotificationCenter layer=8 modal split into two overlapping windows.
            OverlayWindowEntry {
                window_id: 16,
                rect: Rect {
                    x: 755.0,
                    y: 113.0,
                    width: 410.0,
                    height: 401.0,
                },
                layer: 8,
                alpha: 1.0,
                pid: 19,
                on_screen: true,
            },
            OverlayWindowEntry {
                window_id: 17,
                rect: Rect {
                    x: 784.0,
                    y: 142.0,
                    width: 410.0,
                    height: 342.0,
                },
                layer: 8,
                alpha: 1.0,
                pid: 19,
                on_screen: true,
            },
        ];

        // 1. When AX returns no refined sub-rects, NotificationCenter stays reported as a
        // full-display container alongside the merged UserNotificationCenter modal.
        let found = select_occluding_overlays(
            entries.clone(),
            OverlayQuery::Rect(app_window),
            &displays,
            own_pid,
            &[excluded_hud_wid],
            Some(target_app_pid as u32),
            |pid| apps.get(&pid).cloned(),
            |_pid, _rect| Vec::new(),
        );
        assert_eq!(found.len(), 2);
        assert_eq!(
            found[0].app.bundle_id.as_deref(),
            Some("com.apple.notificationcenterui")
        );
        assert_eq!(found[0].layer, 23);
        assert!(found[0].container_bounds);
        assert_eq!(found[0].bounds, full);
        assert_eq!(
            found[1].app.bundle_id.as_deref(),
            Some("com.apple.UserNotificationCenter")
        );
        assert_eq!(found[1].layer, 8);
        assert!(!found[1].container_bounds);
        assert_eq!(
            found[1].bounds,
            Rect {
                x: 755.0,
                y: 113.0,
                width: 439.0,
                height: 401.0,
            }
        );

        // 2. When AX refines NotificationCenter to the exact top-right banner rect, clicks outside
        // the banner do not report NotificationCenter while clicks inside the banner do!
        let banner = Rect {
            x: 1560.0,
            y: 40.0,
            width: 345.0,
            height: 80.0,
        };
        let outside_click = select_occluding_overlays(
            entries.clone(),
            OverlayQuery::Point(Point { x: 300.0, y: 500.0 }),
            &displays,
            own_pid,
            &[excluded_hud_wid],
            Some(target_app_pid as u32),
            |pid| apps.get(&pid).cloned(),
            |_pid, _rect| vec![banner],
        );
        assert!(
            outside_click.is_empty(),
            "click far from refined banner and modal must produce no occlusion warnings, got {outside_click:?}"
        );

        let inside_banner_click = select_occluding_overlays(
            entries,
            OverlayQuery::Point(Point { x: 1700.0, y: 80.0 }),
            &displays,
            own_pid,
            &[excluded_hud_wid],
            Some(target_app_pid as u32),
            |pid| apps.get(&pid).cloned(),
            |_pid, _rect| vec![banner],
        );
        assert_eq!(inside_banner_click.len(), 1);
        assert_eq!(
            inside_banner_click[0].app.bundle_id.as_deref(),
            Some("com.apple.notificationcenterui")
        );
        assert!(!inside_banner_click[0].container_bounds);
        assert_eq!(inside_banner_click[0].bounds, banner);
    }
}
