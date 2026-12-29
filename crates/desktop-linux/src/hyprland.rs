use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use desktop_proto::{
    AppInfo, DisplayInfo, ErrorCode, Point, Rect, RpcError, ScreenState, ScreenshotTarget,
    WindowInfo,
};
use serde::Deserialize;

use crate::session::{app_info_from_pid, command_exists};
use crate::subprocess::{
    DEFAULT_MAX_OUTPUT_BYTES, OutputMode, SubprocessError, run_command_with_timeout,
    timeout_rpc_error,
};

const HYPRCTL_TIMEOUT: Duration = Duration::from_secs(2);

/// Cached mapping from synthetic `WindowInfo.id` -> Hyprland hex window address (`0x...`).
static HYPR_WINDOW_ADDRESSES: LazyLock<Mutex<HashMap<u32, String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Active Hyprland dispatcher dialect (`hyprctl eval 'hl.dispatch(...)'` on 0.57+ Lua configs,
/// or classic `hyprctl dispatch <name> <args>` on pre-Lua configs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HyprlandDialect {
    Lua,
    Classic,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HyprMonitor {
    #[serde(default)]
    pub id: i64,
    pub name: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub x: i32,
    #[serde(default)]
    pub y: i32,
    #[serde(default = "default_scale")]
    pub scale: f64,
    #[serde(default)]
    pub transform: u8,
    #[serde(default)]
    pub focused: bool,
    #[serde(default = "default_true")]
    pub dpms_status: bool,
    #[serde(default)]
    pub disabled: bool,
    #[serde(default)]
    pub active_workspace: HyprWorkspaceRef,
    #[serde(default)]
    pub solitary_blocked_by: Vec<String>,
}

fn default_scale() -> f64 {
    1.0
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct HyprWorkspaceRef {
    #[serde(default)]
    pub id: i64,
    #[serde(default)]
    pub name: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HyprClient {
    pub address: String,
    #[serde(default)]
    pub mapped: bool,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default)]
    pub at: [i32; 2],
    #[serde(default)]
    pub size: [i32; 2],
    #[serde(default)]
    pub workspace: HyprWorkspaceRef,
    #[serde(default)]
    pub monitor: i64,
    #[serde(default)]
    pub class: String,
    #[serde(default)]
    pub initial_class: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub pid: i32,
    #[serde(default)]
    pub floating: bool,
    #[serde(default)]
    pub focus_history_id: i32,
}

/// Resolved `grim` capture parameters derived from live Hyprland monitor/window state.
#[derive(Debug, Clone, PartialEq)]
pub struct GrimCapturePlan {
    /// Specific output name to pass to `grim -o <output>` (avoids stalling on DPMS-off outputs).
    pub output: Option<String>,
    /// Logical global rectangle to pass to `grim -g "<x>,<y> <w>x<h>"`.
    pub region: Option<Rect>,
    /// Logical coordinate bounds covered by the captured frame.
    pub logical_bounds: Rect,
}

impl HyprMonitor {
    /// Logical bounding box in Hyprland's global coordinate space (accounting for scale and rotation).
    #[must_use]
    pub fn logical_bounds(&self) -> Rect {
        let scale = if self.scale.is_finite() && self.scale > 0.0 {
            self.scale
        } else {
            1.0
        };
        let (phys_w, phys_h) = if self.transform % 2 == 1 {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        };
        Rect {
            x: f64::from(self.x),
            y: f64::from(self.y),
            width: (f64::from(phys_w) / scale).max(1.0),
            height: (f64::from(phys_h) / scale).max(1.0),
        }
    }

    #[must_use]
    pub fn is_session_locked(&self) -> bool {
        self.solitary_blocked_by
            .iter()
            .any(|s| s.eq_ignore_ascii_case("LOCK"))
    }
}

/// Discover the active Hyprland instance signature from `$HYPRLAND_INSTANCE_SIGNATURE` or
/// `$XDG_RUNTIME_DIR/hypr/<sig>/.socket.sock`.
#[must_use]
pub fn hyprland_signature() -> Option<String> {
    if let Ok(sig) = std::env::var("HYPRLAND_INSTANCE_SIGNATURE") {
        let trimmed = sig.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from)?;
    discover_signature_in(&runtime_dir)
}

fn discover_signature_in(runtime_dir: &Path) -> Option<String> {
    let hypr_dir = runtime_dir.join("hypr");
    let entries = std::fs::read_dir(&hypr_dir).ok()?;
    let mut best: Option<(std::time::SystemTime, String)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let sock = path.join(".socket.sock");
        if std::fs::symlink_metadata(&sock).is_err() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(ToOwned::to_owned) else {
            continue;
        };
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        if best.as_ref().is_none_or(|(prev, _)| mtime > *prev) {
            best = Some((mtime, name));
        }
    }
    best.map(|(_, name)| name)
}

/// Returns true when running inside a live Hyprland session with `hyprctl` available.
#[must_use]
pub fn is_hyprland() -> bool {
    command_exists("hyprctl") && hyprland_signature().is_some()
}

/// Validate a Hyprland hex window address (e.g. `0x55d6df410f00`) before interpolating into commands.
#[must_use]
pub fn is_valid_hypr_address(addr: &str) -> bool {
    let Some(hex) = addr.strip_prefix("0x").or_else(|| addr.strip_prefix("0X")) else {
        return false;
    };
    !hex.is_empty() && hex.len() <= 16 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Derive a deterministic non-zero `u32` window ID from a Hyprland hex address.
#[must_use]
pub fn window_id_from_address(addr: &str) -> u32 {
    if let Some(hex) = addr.strip_prefix("0x").or_else(|| addr.strip_prefix("0X"))
        && let Ok(val) = u64::from_str_radix(hex, 16)
    {
        let folded = ((val & 0xffff_ffff) as u32) ^ ((val >> 32) as u32);
        return if folded == 0 { 1 } else { folded };
    }
    // FNV-1a fallback for unexpected address formats.
    let mut hash: u32 = 0x811c_9dc5;
    for b in addr.as_bytes() {
        hash ^= u32::from(*b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    if hash == 0 { 1 } else { hash }
}

fn run_hyprctl_with(
    bin: &OsStr,
    sig: Option<&str>,
    args: &[&str],
    timeout: Duration,
) -> Result<String, RpcError> {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    if let Some(s) = sig {
        cmd.env("HYPRLAND_INSTANCE_SIGNATURE", s);
    }
    let out = match run_command_with_timeout(
        cmd,
        None,
        OutputMode::Capture {
            max_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        },
        timeout,
    ) {
        Ok(out) => out,
        Err(SubprocessError::TimedOut {
            timeout: elapsed,
            pid,
        }) => {
            tracing::warn!(
                tool = "hyprctl",
                pid,
                timeout_ms = elapsed.as_millis(),
                "hyprctl timed out"
            );
            return Err(timeout_rpc_error(
                "hyprctl",
                elapsed,
                "Check that Hyprland is running and responsive.",
            ));
        }
        Err(err) => {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("hyprctl execution failed: {err}"),
            ));
        }
    };
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        let detail = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!("hyprctl {:?} exited with {}: {detail}", args, out.status),
        ));
    }
    Ok(stdout)
}

fn run_hyprctl(args: &[&str]) -> Result<String, RpcError> {
    let sig = hyprland_signature();
    run_hyprctl_with(OsStr::new("hyprctl"), sig.as_deref(), args, HYPRCTL_TIMEOUT)
}

/// Returns true when `hyprctl` stdout/stderr indicates an error payload (Hyprland returns exit 0
/// with `error: ...` or `Invalid dispatcher` on stdout for bad eval/dispatch syntax).
fn hyprctl_reply_is_error(reply: &str) -> bool {
    let trimmed = reply.trim();
    trimmed.starts_with("error:")
        || trimmed.starts_with("Invalid dispatcher")
        || trimmed.starts_with("unknown request")
}

/// Execute a Hyprland dispatcher supporting both 0.57+ Lua (`hyprctl eval '<lua>'`) and classic
/// pre-Lua Hyprland (`hyprctl dispatch <classic_args...>`).
fn dispatch_lua_or_classic_with<FRun>(
    lua_code: &str,
    classic_args: &[&str],
    mut run: FRun,
) -> Result<HyprlandDialect, RpcError>
where
    FRun: FnMut(&[&str]) -> Result<String, RpcError>,
{
    match run(&["eval", lua_code]) {
        Ok(out) if !hyprctl_reply_is_error(&out) => Ok(HyprlandDialect::Lua),
        lua_res => {
            let mut full_classic = Vec::with_capacity(classic_args.len() + 1);
            full_classic.push("dispatch");
            full_classic.extend_from_slice(classic_args);
            match run(&full_classic) {
                Ok(out) if !hyprctl_reply_is_error(&out) => Ok(HyprlandDialect::Classic),
                Ok(classic_err) => {
                    let lua_detail = match lua_res {
                        Ok(s) => s.trim().to_string(),
                        Err(e) => e.message,
                    };
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        format!(
                            "hyprctl dispatcher failed (lua: {lua_detail}; classic: {})",
                            classic_err.trim()
                        ),
                    ))
                }
                Err(classic_err) => {
                    let lua_detail = match lua_res {
                        Ok(s) => s.trim().to_string(),
                        Err(e) => e.message,
                    };
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        format!(
                            "hyprctl dispatcher failed (lua: {lua_detail}; classic: {})",
                            classic_err.message
                        ),
                    ))
                }
            }
        }
    }
}

fn dispatch_lua_or_classic(
    lua_code: &str,
    classic_args: &[&str],
) -> Result<HyprlandDialect, RpcError> {
    dispatch_lua_or_classic_with(lua_code, classic_args, run_hyprctl)
}

/// Query active (non-disabled) Hyprland monitors via `hyprctl monitors -j`.
pub fn monitors() -> Result<Vec<HyprMonitor>, RpcError> {
    let raw = run_hyprctl(&["monitors", "-j"])?;
    parse_monitors_json(&raw)
}

pub fn parse_monitors_json(raw: &str) -> Result<Vec<HyprMonitor>, RpcError> {
    let parsed: Vec<HyprMonitor> = serde_json::from_str(raw).map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("failed to parse hyprctl monitors JSON: {e}"),
        )
    })?;
    Ok(parsed.into_iter().filter(|m| !m.disabled).collect())
}

/// Convert Hyprland active monitors into `DisplayInfo`.
#[must_use]
pub fn displays_from_monitors(monitors: &[HyprMonitor]) -> Vec<DisplayInfo> {
    let any_focused = monitors.iter().any(|m| m.focused);
    monitors
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let bounds = m.logical_bounds();
            let (pixel_width, pixel_height) = if m.transform % 2 == 1 {
                (m.height, m.width)
            } else {
                (m.width, m.height)
            };
            let scale = if m.scale.is_finite() && m.scale > 0.0 {
                m.scale
            } else {
                1.0
            };
            DisplayInfo {
                index: idx as u32,
                id: u32::try_from(m.id).unwrap_or(idx as u32),
                bounds,
                pixel_width,
                pixel_height,
                scale,
                main: if any_focused { m.focused } else { idx == 0 },
            }
        })
        .collect()
}

pub fn displays() -> Result<Vec<DisplayInfo>, RpcError> {
    let mons = monitors()?;
    if mons.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "Hyprland reported no enabled monitors",
            "Create a virtual output (e.g. `hyprctl output create headless HEADLESS-1`) or wake an attached display.",
        ));
    }
    Ok(displays_from_monitors(&mons))
}

/// Infer `ScreenState` from live Hyprland monitor lock and DPMS fields.
#[must_use]
pub fn screen_state_from_monitors(monitors: &[HyprMonitor]) -> ScreenState {
    if monitors.iter().any(HyprMonitor::is_session_locked) {
        return ScreenState::ScreenLocked;
    }
    if monitors.is_empty() || monitors.iter().all(|m| !m.dpms_status) {
        return ScreenState::DisplayAsleep;
    }
    ScreenState::Unlocked
}

pub fn screen_state() -> ScreenState {
    match monitors() {
        Ok(mons) => screen_state_from_monitors(&mons),
        Err(_) => ScreenState::Unlocked,
    }
}

/// Wake Hyprland DPMS across active monitors (supports Lua 0.57+ and classic dispatchers).
pub fn wake_display() -> Result<bool, RpcError> {
    dispatch_lua_or_classic(
        r#"hl.dispatch(hl.dsp.dpms({ action = "enable" }))"#,
        &["dpms", "on"],
    )?;
    Ok(true)
}

/// Move the compositor cursor to exact global logical coordinates `(x, y)`.
pub fn move_cursor(point: Point) -> Result<(), RpcError> {
    let x = point.x.round() as i32;
    let y = point.y.round() as i32;
    let lua = format!("hl.dispatch(hl.dsp.cursor.move({{ x = {x}, y = {y} }}))");
    let xs = x.to_string();
    let ys = y.to_string();
    dispatch_lua_or_classic(&lua, &["movecursor", &xs, &ys])?;
    Ok(())
}

pub fn parse_clients_json(raw: &str) -> Result<Vec<HyprClient>, RpcError> {
    serde_json::from_str(raw).map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("failed to parse hyprctl clients JSON: {e}"),
        )
    })
}

pub fn parse_active_window_address(raw: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    let addr = val.get("address")?.as_str()?.trim();
    if is_valid_hypr_address(addr) {
        Some(addr.to_string())
    } else {
        None
    }
}

/// Convert Hyprland clients + monitors + active window address into `WindowInfo` list.
#[must_use]
pub fn windows_from_clients(
    clients: &[HyprClient],
    monitors: &[HyprMonitor],
    active_address: Option<&str>,
    app_filter: Option<&str>,
) -> (Vec<WindowInfo>, HashMap<u32, String>) {
    let monitor_idx_by_id: HashMap<i64, (u32, i64)> = monitors
        .iter()
        .enumerate()
        .map(|(idx, m)| (m.id, (idx as u32, m.active_workspace.id)))
        .collect();

    let mut addr_map = HashMap::new();
    let mut result = Vec::new();
    for c in clients {
        if !c.mapped || c.size[0] <= 0 || c.size[1] <= 0 {
            continue;
        }
        let id = window_id_from_address(&c.address);
        if is_valid_hypr_address(&c.address) {
            addr_map.insert(id, c.address.clone());
        }
        let pid = u32::try_from(c.pid).unwrap_or(0);
        let wm_class = if !c.class.is_empty() || !c.initial_class.is_empty() {
            Some((c.initial_class.as_str(), c.class.as_str()))
        } else {
            None
        };
        let app: AppInfo = app_info_from_pid(pid, wm_class);
        if let Some(q) = app_filter
            && !app.matches_query(q)
            && !c.title.to_lowercase().contains(&q.trim().to_lowercase())
        {
            continue;
        }
        let focused = active_address.is_some_and(|a| a.eq_ignore_ascii_case(&c.address))
            || (active_address.is_none() && c.focus_history_id == 0);
        let (display_index, on_active_ws) = monitor_idx_by_id
            .get(&c.monitor)
            .map(|&(idx, active_ws)| (Some(idx), c.workspace.id == active_ws))
            .unwrap_or((None, !c.hidden));
        result.push(WindowInfo {
            id,
            title: c.title.clone(),
            app,
            bounds: Rect {
                x: f64::from(c.at[0]),
                y: f64::from(c.at[1]),
                width: f64::from(c.size[0]),
                height: f64::from(c.size[1]),
            },
            layer: i32::from(c.floating),
            alpha: 1.0,
            focused,
            minimized: c.hidden,
            on_screen: !c.hidden && on_active_ws,
            display_index,
        });
    }
    // Sort focused window first, then on-screen windows, then by window id for determinism.
    result.sort_by(|a, b| {
        b.focused
            .cmp(&a.focused)
            .then_with(|| b.on_screen.cmp(&a.on_screen))
            .then_with(|| a.id.cmp(&b.id))
    });
    (result, addr_map)
}

/// List all mapped Hyprland windows (both native Wayland and XWayland) and refresh address cache.
pub fn windows(app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError> {
    let clients_raw = run_hyprctl(&["clients", "-j"])?;
    let clients = parse_clients_json(&clients_raw)?;
    let mons = monitors().unwrap_or_default();
    let active_addr = run_hyprctl(&["activewindow", "-j"])
        .ok()
        .and_then(|raw| parse_active_window_address(&raw));
    let (wins, addr_map) =
        windows_from_clients(&clients, &mons, active_addr.as_deref(), app_filter);
    if !addr_map.is_empty() {
        let mut guard = HYPR_WINDOW_ADDRESSES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.extend(addr_map);
    }
    Ok(wins)
}

pub fn focused_window() -> Result<Option<WindowInfo>, RpcError> {
    let wins = windows(None)?;
    Ok(wins.into_iter().find(|w| w.focused))
}

fn lookup_window_address(window_id: u32) -> Result<String, RpcError> {
    if let Some(addr) = HYPR_WINDOW_ADDRESSES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&window_id)
        .cloned()
    {
        return Ok(addr);
    }
    let _ = windows(None)?;
    HYPR_WINDOW_ADDRESSES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&window_id)
        .cloned()
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("Hyprland window w{window_id} not found"),
                "Call list_windows to inspect currently open windows.",
            )
        })
}

pub fn focus_window(window_id: u32) -> Result<WindowInfo, RpcError> {
    let addr = lookup_window_address(window_id)?;
    if !is_valid_hypr_address(&addr) {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            format!("invalid Hyprland window address {addr:?}"),
        ));
    }
    let lua = format!(r#"hl.dispatch(hl.dsp.focus({{ window = "address:{addr}" }}))"#);
    let classic_arg = format!("address:{addr}");
    dispatch_lua_or_classic(&lua, &["focuswindow", &classic_arg])?;

    let wins = windows(None)?;
    wins.into_iter().find(|w| w.id == window_id).ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::NotFound,
            format!("window w{window_id} disappeared after focus"),
            "Call list_windows to inspect currently open windows.",
        )
    })
}

pub fn move_window(
    window_id: u32,
    position: Option<Point>,
    size: Option<(f64, f64)>,
) -> Result<(WindowInfo, bool), RpcError> {
    let addr = lookup_window_address(window_id)?;
    if !is_valid_hypr_address(&addr) {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            format!("invalid Hyprland window address {addr:?}"),
        ));
    }
    // Focus target window so Lua `hl.dsp.window.move`/`resize` operates on it.
    let focus_lua = format!(r#"hl.dispatch(hl.dsp.focus({{ window = "address:{addr}" }}))"#);
    let focus_classic = format!("address:{addr}");
    dispatch_lua_or_classic(&focus_lua, &["focuswindow", &focus_classic])?;

    if let Some(pos) = position {
        let x = pos.x.round() as i32;
        let y = pos.y.round() as i32;
        let lua = format!("hl.dispatch(hl.dsp.window.move({{ x = {x}, y = {y}, exact = true }}))");
        let classic = format!("exact {x} {y},address:{addr}");
        dispatch_lua_or_classic(&lua, &["movewindowpixel", &classic])?;
    }
    if let Some((w, h)) = size {
        let wi = w.round().max(1.0) as i32;
        let hi = h.round().max(1.0) as i32;
        let lua =
            format!("hl.dispatch(hl.dsp.window.resize({{ x = {wi}, y = {hi}, exact = true }}))");
        let classic = format!("exact {wi} {hi},address:{addr}");
        dispatch_lua_or_classic(&lua, &["resizewindowpixel", &classic])?;
    }

    let wins = windows(None)?;
    let updated = wins
        .into_iter()
        .find(|w| w.id == window_id)
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{window_id} closed during move_window"),
                "Call list_windows to inspect currently open windows.",
            )
        })?;
    Ok((updated, false))
}

/// Build an explicit `grim` capture plan from Hyprland monitors and windows so:
/// 1. `grim` never stalls waiting on DPMS-off outputs (fails fast with clear diagnostics, or
///    targets only awake outputs with `-o <name>`).
/// 2. Captured frames carry exact logical `display_bounds` even on HiDPI (`scale = 2`) monitors.
/// 3. Window and app screenshots crop directly to the real Wayland window bounds.
pub fn plan_grim_capture(
    target: &ScreenshotTarget,
    monitors: &[HyprMonitor],
    windows: &[WindowInfo],
) -> Result<GrimCapturePlan, RpcError> {
    if monitors.iter().any(HyprMonitor::is_session_locked) {
        return Err(RpcError::with_next(
            ErrorCode::ScreenLocked,
            "Hyprland session is locked (ext-session-lock active)",
            "Unlock the session or disable lid-close/idle locking for headless fleet operation.",
        ));
    }

    let awake: Vec<&HyprMonitor> = monitors.iter().filter(|m| m.dpms_status).collect();
    if awake.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "all active Hyprland outputs have DPMS off; grim would stall waiting for a compositor frame",
            "Wake the display or create a headless virtual output (`hyprctl output create headless HEADLESS-1`).",
        ));
    }

    match target {
        ScreenshotTarget::Display { index } => {
            let chosen = match index {
                Some(idx) => {
                    let mon = monitors.get(*idx as usize).ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::NotFound,
                            format!("display {idx} not found ({} active)", monitors.len()),
                            "Call list_windows with include_displays=true to inspect active displays.",
                        )
                    })?;
                    if !mon.dpms_status {
                        return Err(RpcError::with_next(
                            ErrorCode::BackendError,
                            format!("display {idx} ({}) has DPMS off", mon.name),
                            "Wake the display or capture an awake/headless display instead.",
                        ));
                    }
                    mon
                }
                None => awake
                    .iter()
                    .copied()
                    .find(|m| m.focused)
                    .unwrap_or(awake[0]),
            };
            Ok(GrimCapturePlan {
                output: Some(chosen.name.clone()),
                region: None,
                logical_bounds: chosen.logical_bounds(),
            })
        }
        ScreenshotTarget::Window { window_id } => {
            let win = windows.iter().find(|w| w.id == *window_id).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("window w{window_id} not found"),
                    "Call list_windows to inspect open windows.",
                )
            })?;
            ensure_window_monitor_awake(win, monitors)?;
            Ok(GrimCapturePlan {
                output: None,
                region: Some(win.bounds),
                logical_bounds: win.bounds,
            })
        }
        ScreenshotTarget::App { app } => {
            let win = desktop_proto::best_matching_window(windows, app).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("no window found for app {app:?}"),
                    "Call list_windows to inspect open applications.",
                )
            })?;
            ensure_window_monitor_awake(win, monitors)?;
            Ok(GrimCapturePlan {
                output: None,
                region: Some(win.bounds),
                logical_bounds: win.bounds,
            })
        }
        ScreenshotTarget::Region {
            x,
            y,
            width,
            height,
            display,
        } => {
            let (ox, oy) = if let Some(idx) = display {
                let mon = monitors.get(*idx as usize).ok_or_else(|| {
                    RpcError::with_next(
                        ErrorCode::NotFound,
                        format!("display {idx} not found ({} active)", monitors.len()),
                        "Call list_windows with include_displays=true to inspect active displays.",
                    )
                })?;
                if !mon.dpms_status {
                    return Err(RpcError::with_next(
                        ErrorCode::BackendError,
                        format!("display {idx} ({}) has DPMS off", mon.name),
                        "Wake the display or capture an awake/headless display instead.",
                    ));
                }
                let b = mon.logical_bounds();
                (b.x, b.y)
            } else {
                (0.0, 0.0)
            };
            let rect = Rect {
                x: ox + *x,
                y: oy + *y,
                width: *width,
                height: *height,
            };
            Ok(GrimCapturePlan {
                output: None,
                region: Some(rect),
                logical_bounds: rect,
            })
        }
    }
}

fn ensure_window_monitor_awake(win: &WindowInfo, monitors: &[HyprMonitor]) -> Result<(), RpcError> {
    if let Some(idx) = win.display_index
        && let Some(mon) = monitors.get(idx as usize)
        && !mon.dpms_status
    {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            format!(
                "window w{} ({}) is on DPMS-off display {}",
                win.id, win.title, mon.name
            ),
            "Wake the display or move the workspace onto an active/headless output.",
        ));
    }
    Ok(())
}

/// Resolve a live Hyprland `GrimCapturePlan` for `target`.
pub fn resolve_grim_capture_plan(target: &ScreenshotTarget) -> Result<GrimCapturePlan, RpcError> {
    let mons = monitors()?;
    let wins = match target {
        ScreenshotTarget::Window { .. } | ScreenshotTarget::App { .. } => windows(None)?,
        _ => Vec::new(),
    };
    plan_grim_capture(target, &mons, &wins)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MONITORS: &str = r#"[
      {
        "id": 0,
        "name": "eDP-1",
        "width": 2880,
        "height": 1800,
        "x": 0,
        "y": 0,
        "scale": 2.0,
        "transform": 0,
        "focused": false,
        "dpmsStatus": false,
        "disabled": true,
        "activeWorkspace": { "id": 1, "name": "1" },
        "solitaryBlockedBy": []
      },
      {
        "id": 1,
        "name": "HEADLESS-1",
        "width": 1920,
        "height": 1080,
        "x": 0,
        "y": 0,
        "scale": 1.0,
        "transform": 0,
        "focused": true,
        "dpmsStatus": true,
        "disabled": false,
        "activeWorkspace": { "id": 2, "name": "2" },
        "solitaryBlockedBy": ["WINDOWED", "CANDIDATE"]
      }
    ]"#;

    const SAMPLE_CLIENTS: &str = r#"[
      {
        "address": "0x55d6df3af7e0",
        "mapped": true,
        "hidden": false,
        "at": [12, 38],
        "size": [1416, 850],
        "workspace": { "id": 1, "name": "1" },
        "monitor": 1,
        "class": "foot",
        "initialClass": "foot",
        "title": "shell",
        "pid": 0,
        "floating": false,
        "focusHistoryID": 1
      },
      {
        "address": "0x55d6df410f00",
        "mapped": true,
        "hidden": false,
        "at": [12, 38],
        "size": [1896, 1030],
        "workspace": { "id": 2, "name": "2" },
        "monitor": 1,
        "class": "google-chrome",
        "initialClass": "google-chrome",
        "title": "Blacksmith - Google Chrome",
        "pid": 0,
        "floating": false,
        "focusHistoryID": 0
      }
    ]"#;

    #[test]
    fn parses_monitors_filters_disabled_and_maps_hidpi_and_rotation() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        assert_eq!(mons.len(), 1);
        assert_eq!(mons[0].name, "HEADLESS-1");
        assert_eq!(screen_state_from_monitors(&mons), ScreenState::Unlocked);

        let displays = displays_from_monitors(&mons);
        assert_eq!(displays.len(), 1);
        assert_eq!(displays[0].bounds.width, 1920.0);
        assert_eq!(displays[0].bounds.height, 1080.0);
        assert!(displays[0].main);

        // HiDPI + 90-degree rotated monitor: 2880x1800 @ scale 2, transform 1 => 900x1440 logical.
        let hidpi = HyprMonitor {
            id: 0,
            name: "eDP-1".into(),
            width: 2880,
            height: 1800,
            x: 100,
            y: 200,
            scale: 2.0,
            transform: 1,
            focused: true,
            dpms_status: true,
            disabled: false,
            active_workspace: HyprWorkspaceRef {
                id: 1,
                name: "1".into(),
            },
            solitary_blocked_by: vec![],
        };
        let b = hidpi.logical_bounds();
        assert_eq!(b.x, 100.0);
        assert_eq!(b.y, 200.0);
        assert_eq!(b.width, 900.0);
        assert_eq!(b.height, 1440.0);
    }

    #[test]
    fn detects_screen_locked_and_dpms_asleep_from_monitors() {
        let locked = HyprMonitor {
            id: 0,
            name: "eDP-1".into(),
            width: 2880,
            height: 1800,
            x: 0,
            y: 0,
            scale: 2.0,
            transform: 0,
            focused: true,
            dpms_status: true,
            disabled: false,
            active_workspace: HyprWorkspaceRef::default(),
            solitary_blocked_by: vec!["LOCK".into(), "WINDOWED".into()],
        };
        assert_eq!(
            screen_state_from_monitors(&[locked]),
            ScreenState::ScreenLocked
        );

        let asleep = HyprMonitor {
            id: 0,
            name: "eDP-1".into(),
            width: 2880,
            height: 1800,
            x: 0,
            y: 0,
            scale: 2.0,
            transform: 0,
            focused: true,
            dpms_status: false,
            disabled: false,
            active_workspace: HyprWorkspaceRef::default(),
            solitary_blocked_by: vec![],
        };
        assert_eq!(
            screen_state_from_monitors(&[asleep]),
            ScreenState::DisplayAsleep
        );
    }

    #[test]
    fn maps_clients_to_windows_with_active_workspace_and_address_map() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        let (wins, map) = windows_from_clients(&clients, &mons, Some("0x55d6df410f00"), None);
        assert_eq!(wins.len(), 2);
        // Focused Chrome window sorts first and is on active workspace 2.
        assert_eq!(wins[0].app.name, "google-chrome");
        assert_eq!(wins[0].title, "Blacksmith - Google Chrome");
        assert!(wins[0].focused);
        assert!(wins[0].on_screen);
        assert_eq!(wins[0].display_index, Some(0));
        assert_eq!(
            map.get(&wins[0].id).map(String::as_str),
            Some("0x55d6df410f00")
        );
        // Foot on workspace 1 is mapped but off active workspace 2.
        assert_eq!(wins[1].app.name, "foot");
        assert!(!wins[1].focused);
        assert!(!wins[1].on_screen);
    }

    #[test]
    fn grim_capture_plan_selects_awake_output_and_fails_fast_when_locked_or_asleep() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        let (wins, _) = windows_from_clients(&clients, &mons, Some("0x55d6df410f00"), None);

        let plan =
            plan_grim_capture(&ScreenshotTarget::Display { index: None }, &mons, &wins).unwrap();
        assert_eq!(plan.output.as_deref(), Some("HEADLESS-1"));
        assert_eq!(plan.region, None);
        assert_eq!(plan.logical_bounds.width, 1920.0);

        let win_plan = plan_grim_capture(
            &ScreenshotTarget::App {
                app: "google-chrome".into(),
            },
            &mons,
            &wins,
        )
        .unwrap();
        assert_eq!(win_plan.output, None);
        assert_eq!(win_plan.region, Some(wins[0].bounds));

        // DPMS-off monitor fails fast instead of letting grim hang.
        let mut asleep = mons.clone();
        asleep[0].dpms_status = false;
        let err = plan_grim_capture(&ScreenshotTarget::Display { index: None }, &asleep, &wins)
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("DPMS off"));

        // Locked monitor returns ScreenLocked immediately.
        let mut locked = mons.clone();
        locked[0].solitary_blocked_by.push("LOCK".into());
        let err = plan_grim_capture(&ScreenshotTarget::Display { index: None }, &locked, &wins)
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::ScreenLocked);
    }

    #[test]
    fn dispatcher_prefers_lua_and_falls_back_to_classic() {
        // 1. Lua mode (Hyprland 0.57+) succeeds directly on `eval`.
        let dialect = dispatch_lua_or_classic_with(
            "hl.dispatch(hl.dsp.dpms({ action = \"enable\" }))",
            &["dpms", "on"],
            |args| {
                assert_eq!(args[0], "eval");
                Ok("ok\n".into())
            },
        )
        .unwrap();
        assert_eq!(dialect, HyprlandDialect::Lua);

        // 2. Classic Hyprland (pre-0.57) rejects `eval` and falls back to `dispatch`.
        let mut calls = Vec::new();
        let dialect = dispatch_lua_or_classic_with(
            "hl.dispatch(hl.dsp.dpms({ action = \"enable\" }))",
            &["dpms", "on"],
            |args| {
                calls.push(args.join(" "));
                if args[0] == "eval" {
                    Ok("unknown request\n".into())
                } else {
                    Ok("ok\n".into())
                }
            },
        )
        .unwrap();
        assert_eq!(dialect, HyprlandDialect::Classic);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1], "dispatch dpms on");
    }

    #[test]
    fn validates_hypr_addresses_and_produces_stable_nonzero_ids() {
        assert!(is_valid_hypr_address("0x55d6df410f00"));
        assert!(!is_valid_hypr_address("0x55d6\"; os.execute(\"id\")"));
        assert!(!is_valid_hypr_address(""));
        assert!(!is_valid_hypr_address("55d6df410f00"));
        assert_eq!(
            window_id_from_address("0x55d6df410f00"),
            window_id_from_address("0x55d6df410f00")
        );
        assert_ne!(window_id_from_address("0x0"), 0);
    }
}
