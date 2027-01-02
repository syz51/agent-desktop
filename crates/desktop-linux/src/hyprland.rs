use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use desktop_core::SessionOutput;
use desktop_proto::{
    AppInfo, DisplayInfo, ErrorCode, FocusMode, Point, Rect, RpcError, ScreenState,
    ScreenshotTarget, WindowInfo, validate_output_name,
};
use serde::Deserialize;

use crate::session::{app_info_from_pid, command_exists};
use crate::subprocess::{
    DEFAULT_MAX_OUTPUT_BYTES, OutputMode, SubprocessError, run_command_with_timeout,
    timeout_rpc_error,
};

const HYPRCTL_TIMEOUT: Duration = Duration::from_secs(2);
const FOREGROUND_FOCUS_SETTLE: Duration = Duration::from_millis(40);
const OUTPUT_POLL_ATTEMPTS: usize = 15;
const OUTPUT_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Stacking layer for normal tiled Hyprland windows (matches `WindowInfo.layer == 0`).
pub const LAYER_TILED: i32 = 0;
/// Stacking layer for floating Hyprland windows (rendered above tiled windows).
pub const LAYER_FLOATING: i32 = 1;
/// Stacking layer for pinned Hyprland windows (rendered above regular floating windows).
pub const LAYER_PINNED: i32 = 2;

/// Cached mapping from synthetic `WindowInfo.id` -> Hyprland hex window address (`0x...`).
static HYPR_WINDOW_ADDRESSES: LazyLock<Mutex<HashMap<u32, String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Active Hyprland dispatcher dialect (`hyprctl eval 'hl.dispatch(...)'` on 0.57+ Lua configs,
/// or classic `hyprctl -- dispatch <name> <args>` on pre-Lua configs).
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
    pub make: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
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

fn default_focus_history_id() -> i32 {
    -1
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
    pub pinned: bool,
    #[serde(
        default = "default_focus_history_id",
        rename = "focusHistoryID",
        alias = "focusHistoryId"
    )]
    pub focus_history_id: i32,
}

impl HyprClient {
    /// Map Hyprland stacking level (`pinned > floating > tiled`) into `WindowInfo.layer`,
    /// preserving `0` for normal tiled windows for `/v1` wire compatibility.
    #[must_use]
    pub fn stacking_layer(&self) -> i32 {
        if self.pinned {
            LAYER_PINNED
        } else if self.floating {
            LAYER_FLOATING
        } else {
            LAYER_TILED
        }
    }
}

fn focus_history_sort_key(focus_history_id: i32) -> u32 {
    u32::try_from(focus_history_id).unwrap_or(u32::MAX)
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

    /// Return `true` when Hyprland monitor metadata confirms this is a virtual headless output
    /// rather than a physical monitor with hardware EDID.
    ///
    /// - Physical monitors report non-empty EDID `make`, `model`, or hardware `description`
    ///   strings and always return `false`.
    /// - Headless outputs either carry `"headless"` in `description`/`make`/`model` (wlroots /
    ///   explicitly tagged backends) without conflicting EDID fields, or report all three
    ///   `make`/`model`/`description` fields present with empty (or output-name-only) strings
    ///   (Aquamarine headless outputs).
    /// - Monitors with missing metadata (`make`, `model`, and `description` all `None`) return
    ///   `false` so unknown outputs are never removed conservatively.
    #[must_use]
    pub fn is_headless_output(&self) -> bool {
        let make = self.make.as_deref().map(str::trim);
        let model = self.model.as_deref().map(str::trim);
        let description = self.description.as_deref().map(str::trim);

        let contains_headless = |s: &str| s.to_ascii_lowercase().contains("headless");
        let is_non_headless_edid =
            |field: Option<&str>| field.is_some_and(|s| !s.is_empty() && !contains_headless(s));

        if is_non_headless_edid(make) || is_non_headless_edid(model) {
            return false;
        }
        if let Some(desc) = description
            && !desc.is_empty()
            && !contains_headless(desc)
            && !desc.eq_ignore_ascii_case(&self.name)
        {
            return false;
        }

        let explicit_headless = [make, model, description]
            .into_iter()
            .flatten()
            .any(contains_headless);
        let all_metadata_present = make.is_some() && model.is_some() && description.is_some();

        explicit_headless || all_metadata_present
    }

    /// Return `true` when this monitor is an orphaned daemon-created headless output: its name
    /// matches [`default_session_output_name`] (`AD-<8alnum>` or `AD-session`) and its monitor
    /// metadata confirms it is a virtual headless output.
    #[must_use]
    pub fn is_orphaned_daemon_headless_output(&self) -> bool {
        is_daemon_session_output_name(&self.name) && self.is_headless_output()
    }
}

fn socket_is_listening(path: &Path) -> bool {
    UnixStream::connect(path).is_ok()
}

/// Discover a live Hyprland instance signature from `$HYPRLAND_INSTANCE_SIGNATURE` or
/// `$XDG_RUNTIME_DIR/hypr/<sig>/.socket.sock`, verifying that the Unix socket is actively listening
/// so stale sockets left behind after a crash never trigger false Hyprland detection.
#[must_use]
pub fn hyprland_signature() -> Option<String> {
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
    if let Ok(sig) = std::env::var("HYPRLAND_INSTANCE_SIGNATURE") {
        let trimmed = sig.trim();
        if !trimmed.is_empty() {
            if let Some(ref rt) = runtime_dir {
                let sock = rt.join("hypr").join(trimmed).join(".socket.sock");
                if socket_is_listening(&sock) {
                    return Some(trimmed.to_string());
                }
            } else {
                return Some(trimmed.to_string());
            }
        }
    }
    let rt = runtime_dir?;
    discover_signature_in(&rt)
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
        if !socket_is_listening(&sock) {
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

/// Hyprland `eval` and `dispatch` commands print `ok` (or empty output) on success, while
/// errors (including exit-0 replies like `No such window found`, `Invalid dispatcher`,
/// `Unknown request`, or Lua stack traces) print non-`ok` diagnostic text.
fn hyprctl_reply_is_ok(reply: &str) -> bool {
    let trimmed = reply.trim();
    trimmed.is_empty() || trimmed.eq_ignore_ascii_case("ok")
}

/// Execute a Hyprland dispatcher supporting both 0.57+ Lua (`hyprctl eval '<lua>'`) and classic
/// pre-Lua Hyprland (`hyprctl -- dispatch <classic_args...>`).
///
/// Propagates [`ErrorCode::Timeout`] immediately without retrying so a wedged compositor never
/// stalls twice or gets downgraded to `BackendError`.
fn dispatch_lua_or_classic_with<FRun>(
    lua_code: &str,
    classic_args: &[&str],
    mut run: FRun,
) -> Result<HyprlandDialect, RpcError>
where
    FRun: FnMut(&[&str]) -> Result<String, RpcError>,
{
    match run(&["eval", lua_code]) {
        Ok(out) if hyprctl_reply_is_ok(&out) => Ok(HyprlandDialect::Lua),
        Err(err) if err.code == ErrorCode::Timeout => Err(err),
        lua_res => {
            let mut full_classic = Vec::with_capacity(classic_args.len() + 2);
            full_classic.push("--");
            full_classic.push("dispatch");
            full_classic.extend_from_slice(classic_args);
            match run(&full_classic) {
                Ok(out) if hyprctl_reply_is_ok(&out) => Ok(HyprlandDialect::Classic),
                Err(err) if err.code == ErrorCode::Timeout => Err(err),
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

fn is_output_excluded(name: &str, excluded_outputs: &HashSet<String>) -> bool {
    !excluded_outputs.is_empty()
        && excluded_outputs
            .iter()
            .any(|excluded| excluded.eq_ignore_ascii_case(name))
}

/// Filter out monitors whose names match `excluded_outputs` case-insensitively while preserving
/// physical monitors and user-managed non-daemon headless outputs.
#[must_use]
pub fn filter_excluded_monitors(
    monitors: &[HyprMonitor],
    excluded_outputs: &HashSet<String>,
) -> Vec<HyprMonitor> {
    monitors
        .iter()
        .filter(|m| !is_output_excluded(&m.name, excluded_outputs))
        .cloned()
        .collect()
}

/// Convert Hyprland active monitors into `DisplayInfo`, excluding `excluded_outputs`
/// case-insensitively.
#[must_use]
pub fn displays_from_monitors_excluding(
    monitors: &[HyprMonitor],
    excluded_outputs: &HashSet<String>,
) -> Vec<DisplayInfo> {
    let visible = filter_excluded_monitors(monitors, excluded_outputs);
    displays_from_monitors(&visible)
}

pub fn displays_excluding(
    excluded_outputs: &HashSet<String>,
) -> Result<Vec<DisplayInfo>, RpcError> {
    let mons = monitors()?;
    let visible = filter_excluded_monitors(&mons, excluded_outputs);
    if visible.is_empty() {
        let message = if mons.is_empty() {
            "Hyprland reported no enabled monitors"
        } else {
            "Hyprland reported no enabled non-isolated monitors"
        };
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            message,
            "Create a virtual output (e.g. `hyprctl output create headless HEADLESS-1`) or wake an attached display.",
        ));
    }
    Ok(displays_from_monitors(&visible))
}

pub fn displays() -> Result<Vec<DisplayInfo>, RpcError> {
    displays_excluding(&HashSet::new())
}

/// Infer `ScreenState` from live Hyprland monitor lock and DPMS fields, checking session lock
/// across all monitors while evaluating DPMS over non-excluded monitors when present.
#[must_use]
pub fn screen_state_from_monitors_excluding(
    monitors: &[HyprMonitor],
    excluded_outputs: &HashSet<String>,
) -> ScreenState {
    if monitors.iter().any(HyprMonitor::is_session_locked) {
        return ScreenState::ScreenLocked;
    }
    let visible = filter_excluded_monitors(monitors, excluded_outputs);
    let dpms_monitors = if visible.is_empty() {
        monitors
    } else {
        visible.as_slice()
    };
    if dpms_monitors.is_empty() || dpms_monitors.iter().all(|m| !m.dpms_status) {
        return ScreenState::DisplayAsleep;
    }
    ScreenState::Unlocked
}

/// Infer `ScreenState` from live Hyprland monitor lock and DPMS fields.
#[must_use]
pub fn screen_state_from_monitors(monitors: &[HyprMonitor]) -> ScreenState {
    screen_state_from_monitors_excluding(monitors, &HashSet::new())
}

pub fn screen_state_excluding(excluded_outputs: &HashSet<String>) -> ScreenState {
    match monitors() {
        Ok(mons) => screen_state_from_monitors_excluding(&mons, excluded_outputs),
        Err(_) => ScreenState::Unlocked,
    }
}

pub fn screen_state() -> ScreenState {
    screen_state_excluding(&HashSet::new())
}

/// Wake Hyprland DPMS across active monitors (supports Lua 0.57+ and classic dispatchers).
pub fn wake_display() -> Result<bool, RpcError> {
    dispatch_lua_or_classic(
        r#"hl.dispatch(hl.dsp.dpms({ action = "enable" }))"#,
        &["dpms", "on"],
    )?;
    Ok(true)
}

/// Parsed JSON output of `hyprctl cursorpos -j`.
#[derive(Debug, Clone, Deserialize)]
struct HyprCursorPos {
    x: f64,
    y: f64,
}

/// Parse the JSON output of `hyprctl cursorpos -j` into a global logical [`Point`].
pub fn parse_cursor_pos_json(raw: &str) -> Result<Point, RpcError> {
    let parsed: HyprCursorPos = serde_json::from_str(raw).map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("failed to parse hyprctl cursorpos JSON: {e}"),
        )
    })?;
    if !parsed.x.is_finite() || !parsed.y.is_finite() {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "hyprctl cursorpos returned non-finite coordinates",
        ));
    }
    Ok(Point {
        x: parsed.x,
        y: parsed.y,
    })
}

/// Query the current compositor cursor position in global logical coordinates via
/// `hyprctl cursorpos -j`.
pub fn cursor_position() -> Result<Point, RpcError> {
    let raw = run_hyprctl(&["cursorpos", "-j"])?;
    parse_cursor_pos_json(&raw)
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

/// Query the currently focused Hyprland window's hex address via `hyprctl activewindow -j`.
/// Returns `None` when no window is focused (empty workspace) or `hyprctl` fails.
#[must_use]
pub fn active_window_address() -> Option<String> {
    run_hyprctl(&["activewindow", "-j"])
        .ok()
        .and_then(|raw| parse_active_window_address(&raw))
}

/// Query Hyprland clients via `hyprctl clients -j`.
pub fn clients() -> Result<Vec<HyprClient>, RpcError> {
    let raw = run_hyprctl(&["clients", "-j"])?;
    parse_clients_json(&raw)
}

/// Return `true` when `point` (or its integer-rounded `movecursor` target) lies within the
/// logical bounds of any monitor named in `excluded_outputs` (case-insensitively).
///
/// Physical monitors and non-excluded user-managed headless outputs (such as `HEADLESS-1`)
/// return `false`.
#[must_use]
pub fn point_on_excluded_output(
    point: Point,
    monitors: &[HyprMonitor],
    excluded_outputs: &HashSet<String>,
) -> bool {
    if excluded_outputs.is_empty() || !point.x.is_finite() || !point.y.is_finite() {
        return false;
    }
    let rounded = Point {
        x: point.x.round(),
        y: point.y.round(),
    };
    monitors.iter().any(|m| {
        is_output_excluded(&m.name, excluded_outputs) && {
            let bounds = m.logical_bounds();
            bounds.contains(point) || bounds.contains(rounded)
        }
    })
}

/// Return `true` when `clients` contains a mapped window matching `addr` (case-insensitively).
#[must_use]
pub fn window_address_exists_in_clients(clients: &[HyprClient], addr: &str) -> bool {
    is_valid_hypr_address(addr)
        && clients
            .iter()
            .any(|c| c.mapped && c.address.eq_ignore_ascii_case(addr))
}

/// Return `true` when `clients` contains a mapped window matching `addr` (case-insensitively)
/// that does NOT reside on any monitor named in `excluded_outputs` (case-insensitively).
#[must_use]
pub fn window_address_exists_excluding(
    clients: &[HyprClient],
    monitors: &[HyprMonitor],
    addr: &str,
    excluded_outputs: &HashSet<String>,
) -> bool {
    if !is_valid_hypr_address(addr) {
        return false;
    }
    if excluded_outputs.is_empty() {
        return window_address_exists_in_clients(clients, addr);
    }
    let excluded_monitor_ids: HashSet<i64> = monitors
        .iter()
        .filter(|m| is_output_excluded(&m.name, excluded_outputs))
        .map(|m| m.id)
        .collect();
    clients.iter().any(|c| {
        c.mapped
            && c.address.eq_ignore_ascii_case(addr)
            && !excluded_monitor_ids.contains(&c.monitor)
    })
}

/// Return `true` when a mapped Hyprland client with hex `addr` currently exists.
#[must_use]
pub fn window_address_exists(addr: &str) -> bool {
    if !is_valid_hypr_address(addr) {
        return false;
    }
    let Ok(clients) = clients() else {
        return false;
    };
    window_address_exists_in_clients(&clients, addr)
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
///
/// Honors `AppInfo::match_rank` strictly for `app_filter` (rejecting empty/whitespace queries and
/// ranking exact app matches above partial matches, matching `x11::windows` semantics).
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
    let mut ranked = Vec::new();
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
        let match_rank = if let Some(q) = app_filter {
            let Some(rank) = app.match_rank(q) else {
                continue;
            };
            Some(rank)
        } else {
            None
        };
        let focused = active_address.is_some_and(|a| a.eq_ignore_ascii_case(&c.address))
            || (active_address.is_none() && c.focus_history_id == 0);
        let (display_index, on_active_ws) = monitor_idx_by_id
            .get(&c.monitor)
            .map(|&(idx, active_ws)| (Some(idx), c.workspace.id == active_ws))
            .unwrap_or((None, !c.hidden));
        ranked.push((
            match_rank,
            focus_history_sort_key(c.focus_history_id),
            WindowInfo {
                id,
                title: c.title.clone(),
                app,
                bounds: Rect {
                    x: f64::from(c.at[0]),
                    y: f64::from(c.at[1]),
                    width: f64::from(c.size[0]),
                    height: f64::from(c.size[1]),
                },
                layer: c.stacking_layer(),
                alpha: 1.0,
                focused,
                minimized: c.hidden,
                on_screen: !c.hidden && on_active_ws,
                display_index,
            },
        ));
    }
    // Sort by app match specificity first (when filtered), then front-to-back stacking order:
    // on_screen desc, layer desc (pinned > floating > tiled), valid focus_history_id asc
    // (negative/unfocused last), focused desc tie-break, and id asc.
    ranked.sort_by(|(ra, hist_a, a), (rb, hist_b, b)| {
        rb.cmp(ra)
            .then_with(|| b.on_screen.cmp(&a.on_screen))
            .then_with(|| b.layer.cmp(&a.layer))
            .then_with(|| hist_a.cmp(hist_b))
            .then_with(|| b.focused.cmp(&a.focused))
            .then_with(|| a.id.cmp(&b.id))
    });
    let result = ranked.into_iter().map(|(_, _, w)| w).collect();
    (result, addr_map)
}

/// Convert Hyprland clients + monitors + active window address into `WindowInfo` list while
/// excluding monitors named in `excluded_outputs` (case-insensitively) and any windows on them.
#[must_use]
pub fn windows_from_clients_excluding(
    clients: &[HyprClient],
    monitors: &[HyprMonitor],
    active_address: Option<&str>,
    app_filter: Option<&str>,
    excluded_outputs: &HashSet<String>,
) -> (Vec<WindowInfo>, HashMap<u32, String>) {
    if excluded_outputs.is_empty() {
        return windows_from_clients(clients, monitors, active_address, app_filter);
    }
    let excluded_monitor_ids: HashSet<i64> = monitors
        .iter()
        .filter(|m| is_output_excluded(&m.name, excluded_outputs))
        .map(|m| m.id)
        .collect();
    let visible_monitors = filter_excluded_monitors(monitors, excluded_outputs);
    let visible_clients: Vec<HyprClient> = clients
        .iter()
        .filter(|c| !excluded_monitor_ids.contains(&c.monitor))
        .cloned()
        .collect();
    windows_from_clients(
        &visible_clients,
        &visible_monitors,
        active_address,
        app_filter,
    )
}

fn parse_active_window_monitor_id(raw: &str) -> Result<Option<(String, Option<i64>)>, RpcError> {
    let val: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("failed to parse hyprctl activewindow JSON: {e}"),
        )
    })?;
    if val.get("mapped").and_then(serde_json::Value::as_bool) == Some(false) {
        return Ok(None);
    }
    let Some(addr) = val.get("address").and_then(serde_json::Value::as_str) else {
        return Ok(None);
    };
    let addr = addr.trim();
    if !is_valid_hypr_address(addr) {
        return Ok(None);
    }
    let monitor_id = val.get("monitor").and_then(serde_json::Value::as_i64);
    Ok(Some((addr.to_string(), monitor_id)))
}

/// If `active_address` names a mapped client residing on an active monitor in `excluded_outputs`
/// (case-insensitively), return that excluded monitor's name.
///
/// Physical monitors and user-managed non-daemon `HEADLESS-*` outputs not listed in
/// `excluded_outputs` always return `None`.
#[must_use]
pub fn active_window_excluded_output_from_clients(
    clients: &[HyprClient],
    monitors: &[HyprMonitor],
    active_address: Option<&str>,
    excluded_outputs: &HashSet<String>,
) -> Option<String> {
    if excluded_outputs.is_empty() {
        return None;
    }
    let addr = active_address.filter(|a| is_valid_hypr_address(a))?;
    let client = clients
        .iter()
        .find(|c| c.mapped && c.address.eq_ignore_ascii_case(addr))?;
    monitors
        .iter()
        .find(|m| {
            !m.disabled && m.id == client.monitor && is_output_excluded(&m.name, excluded_outputs)
        })
        .map(|m| m.name.clone())
}

fn active_window_excluded_output_with<FActive, FMonitors, FClients>(
    excluded_outputs: &HashSet<String>,
    query_active_json: FActive,
    query_monitors: FMonitors,
    query_clients: FClients,
) -> Result<Option<String>, RpcError>
where
    FActive: FnOnce() -> Result<String, RpcError>,
    FMonitors: FnOnce() -> Result<Vec<HyprMonitor>, RpcError>,
    FClients: FnOnce() -> Result<Vec<HyprClient>, RpcError>,
{
    if excluded_outputs.is_empty() {
        return Ok(None);
    }
    let active_raw = query_active_json()?;
    let Some((addr, monitor_id)) = parse_active_window_monitor_id(&active_raw)? else {
        return Ok(None);
    };
    let mons = query_monitors()?;
    if let Some(mid) = monitor_id {
        return Ok(mons
            .iter()
            .find(|m| !m.disabled && m.id == mid && is_output_excluded(&m.name, excluded_outputs))
            .map(|m| m.name.clone()));
    }
    let clients = query_clients()?;
    Ok(active_window_excluded_output_from_clients(
        &clients,
        &mons,
        Some(&addr),
        excluded_outputs,
    ))
}

/// Report whether Hyprland's globally active window currently resides on an active monitor in
/// `excluded_outputs` (case-insensitively), returning that excluded output's name if so.
///
/// Zero-overhead no-op returning `Ok(None)` when `excluded_outputs` is empty.
pub fn active_window_excluded_output(
    excluded_outputs: &HashSet<String>,
) -> Result<Option<String>, RpcError> {
    active_window_excluded_output_with(
        excluded_outputs,
        || run_hyprctl(&["activewindow", "-j"]),
        monitors,
        || {
            let raw = run_hyprctl(&["clients", "-j"])?;
            parse_clients_json(&raw)
        },
    )
}

fn find_excluded_monitor_containing_point<'a>(
    point: Point,
    monitors: &'a [HyprMonitor],
    excluded_outputs: &HashSet<String>,
) -> Option<(&'a HyprMonitor, Rect)> {
    if excluded_outputs.is_empty() || !point.x.is_finite() || !point.y.is_finite() {
        return None;
    }
    let rounded = Point {
        x: point.x.round(),
        y: point.y.round(),
    };
    for mon in monitors {
        if mon.disabled || !is_output_excluded(&mon.name, excluded_outputs) {
            continue;
        }
        let bounds = mon.logical_bounds();
        if bounds.contains(point) || bounds.contains(rounded) {
            return Some((mon, bounds));
        }
    }
    None
}

/// Validate that a global logical pointer coordinate (checking both raw logical coordinates and
/// the rounded integer coordinates used by `hyprctl movecursor`) does not land inside any active
/// monitor named in `excluded_outputs` (case-insensitively).
///
/// Preserves physical monitors and user-managed non-daemon `HEADLESS-*` outputs, and acts as a
/// zero-overhead pass-through when `excluded_outputs` is empty.
pub fn reject_point_on_excluded_monitors(
    op: &str,
    point: Point,
    monitors: &[HyprMonitor],
    excluded_outputs: &HashSet<String>,
) -> Result<Point, RpcError> {
    if excluded_outputs.is_empty() {
        return Ok(point);
    }
    if !point.x.is_finite() || !point.y.is_finite() {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("{op} coordinate ({}, {}) must be finite", point.x, point.y),
            "Use finite coordinates on a non-isolated display from list_windows(include_displays=true).",
        ));
    }
    if let Some((mon, bounds)) =
        find_excluded_monitor_containing_point(point, monitors, excluded_outputs)
    {
        let max_x = bounds.x + bounds.width;
        let max_y = bounds.y + bounds.height;
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!(
                "{op} coordinate ({}, {}) lands inside active isolated output {:?} bounds [{}, {}) x [{}, {})",
                point.x, point.y, mon.name, bounds.x, max_x, bounds.y, max_y
            ),
            "Use coordinates on a non-isolated display from list_windows(include_displays=true), pass display=N with display-local coordinates, or use an @eN ref.",
        ));
    }
    Ok(point)
}

/// Query live Hyprland monitors and reject `point` when it (or its rounded integer cursor
/// coordinate) lands inside any active monitor named in `excluded_outputs` (case-insensitively).
///
/// Zero-overhead no-op when `excluded_outputs` is empty.
pub fn reject_point_on_excluded_outputs(
    op: &str,
    point: Point,
    excluded_outputs: &HashSet<String>,
) -> Result<Point, RpcError> {
    if excluded_outputs.is_empty() {
        return Ok(point);
    }
    let mons = monitors()?;
    reject_point_on_excluded_monitors(op, point, &mons, excluded_outputs)
}

/// Validate that an unscoped `move_window` destination position and resulting window center
/// (checking both raw logical coordinates and the rounded integer coordinates dispatched to
/// Hyprland) stay outside every active monitor named in `excluded_outputs` (case-insensitively).
pub fn reject_window_move_on_excluded_monitors(
    current_bounds: Rect,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    monitors: &[HyprMonitor],
    excluded_outputs: &HashSet<String>,
) -> Result<(), RpcError> {
    if excluded_outputs.is_empty() {
        return Ok(());
    }
    if let Some((w, h)) = size
        && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("move_window size ({w}, {h}) must be positive and finite"),
            "Choose positive finite dimensions on a non-isolated display from list_windows(include_displays=true).",
        ));
    }
    if let Some(pos) = position {
        if !pos.x.is_finite() || !pos.y.is_finite() {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "move_window target position ({}, {}) must be finite",
                    pos.x, pos.y
                ),
                "Choose a finite position on a non-isolated display from list_windows(include_displays=true).",
            ));
        }
        if let Some((mon, bounds)) =
            find_excluded_monitor_containing_point(pos, monitors, excluded_outputs)
        {
            let max_x = bounds.x + bounds.width;
            let max_y = bounds.y + bounds.height;
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "move_window target position ({}, {}) lands inside active isolated output {:?} bounds [{}, {}) x [{}, {})",
                    pos.x, pos.y, mon.name, bounds.x, max_x, bounds.y, max_y
                ),
                "Choose a position and size on a non-isolated display from list_windows(include_displays=true), or pass display=N.",
            ));
        }
    }

    let target_rect = Rect {
        x: position.map_or(current_bounds.x, |p| p.x),
        y: position.map_or(current_bounds.y, |p| p.y),
        width: size.map_or(current_bounds.width, |(w, _)| w),
        height: size.map_or(current_bounds.height, |(_, h)| h),
    };
    let dispatched_rect = Rect {
        x: position.map_or(current_bounds.x, |p| p.x.round()),
        y: position.map_or(current_bounds.y, |p| p.y.round()),
        width: size.map_or(current_bounds.width, |(w, _)| w.round().max(1.0)),
        height: size.map_or(current_bounds.height, |(_, h)| h.round().max(1.0)),
    };
    for center in [target_rect.center(), dispatched_rect.center()] {
        if !center.x.is_finite() || !center.y.is_finite() {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "move_window target center ({}, {}) must be finite",
                    center.x, center.y
                ),
                "Choose a finite position and size on a non-isolated display from list_windows(include_displays=true).",
            ));
        }
        if let Some((mon, bounds)) =
            find_excluded_monitor_containing_point(center, monitors, excluded_outputs)
        {
            let max_x = bounds.x + bounds.width;
            let max_y = bounds.y + bounds.height;
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "move_window target center ({}, {}) lands inside active isolated output {:?} bounds [{}, {}) x [{}, {})",
                    center.x, center.y, mon.name, bounds.x, max_x, bounds.y, max_y
                ),
                "Choose a position and size whose window center stays on a non-isolated display from list_windows(include_displays=true), or pass display=N.",
            ));
        }
    }
    Ok(())
}

fn windows_and_monitors_excluding(
    app_filter: Option<&str>,
    excluded_outputs: &HashSet<String>,
) -> Result<(Vec<WindowInfo>, Vec<HyprMonitor>), RpcError> {
    let clients_raw = run_hyprctl(&["clients", "-j"])?;
    let clients = parse_clients_json(&clients_raw)?;
    let mons = if excluded_outputs.is_empty() {
        monitors().unwrap_or_default()
    } else {
        monitors()?
    };
    let active_addr = run_hyprctl(&["activewindow", "-j"])
        .ok()
        .and_then(|raw| parse_active_window_address(&raw));
    let (wins, addr_map) = windows_from_clients_excluding(
        &clients,
        &mons,
        active_addr.as_deref(),
        app_filter,
        excluded_outputs,
    );
    if !addr_map.is_empty() {
        let mut guard = HYPR_WINDOW_ADDRESSES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.extend(addr_map);
    }
    Ok((wins, mons))
}

/// List mapped Hyprland windows together with active displays from the same `hyprctl monitors -j`
/// snapshot, excluding monitors in `excluded_outputs` (case-insensitively) and windows on them,
/// and refreshing the address cache for visible windows.
pub fn windows_and_displays_excluding(
    app_filter: Option<&str>,
    excluded_outputs: &HashSet<String>,
) -> Result<(Vec<WindowInfo>, Vec<DisplayInfo>), RpcError> {
    let (wins, mons) = windows_and_monitors_excluding(app_filter, excluded_outputs)?;
    let displays = displays_from_monitors_excluding(&mons, excluded_outputs);
    Ok((wins, displays))
}

/// List all mapped Hyprland windows (both native Wayland and XWayland) together with active
/// displays from the same `hyprctl monitors -j` snapshot, refreshing the address cache.
pub fn windows_and_displays(
    app_filter: Option<&str>,
) -> Result<(Vec<WindowInfo>, Vec<DisplayInfo>), RpcError> {
    windows_and_displays_excluding(app_filter, &HashSet::new())
}

/// List mapped Hyprland windows excluding any windows on `excluded_outputs` (case-insensitively).
pub fn windows_excluding(
    app_filter: Option<&str>,
    excluded_outputs: &HashSet<String>,
) -> Result<Vec<WindowInfo>, RpcError> {
    windows_and_displays_excluding(app_filter, excluded_outputs).map(|(wins, _)| wins)
}

/// List all mapped Hyprland windows (both native Wayland and XWayland) and refresh address cache.
pub fn windows(app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError> {
    windows_excluding(app_filter, &HashSet::new())
}

pub fn focused_window_excluding(
    excluded_outputs: &HashSet<String>,
) -> Result<Option<WindowInfo>, RpcError> {
    let wins = windows_excluding(None, excluded_outputs)?;
    Ok(wins.into_iter().find(|w| w.focused))
}

pub fn focused_window() -> Result<Option<WindowInfo>, RpcError> {
    focused_window_excluding(&HashSet::new())
}

/// Return the currently focused Hyprland window ID via a single `hyprctl activewindow -j` query.
#[must_use]
pub fn focused_window_id() -> Option<u32> {
    let raw = run_hyprctl(&["activewindow", "-j"]).ok()?;
    let addr = parse_active_window_address(&raw)?;
    Some(window_id_from_address(&addr))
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

/// Focus a Hyprland window directly by its validated hex address without re-querying all windows.
pub fn focus_window_address(addr: &str) -> Result<(), RpcError> {
    if !is_valid_hypr_address(addr) {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            format!("invalid Hyprland window address {addr:?}"),
        ));
    }
    let lua = format!(r#"hl.dispatch(hl.dsp.focus({{ window = "address:{addr}" }}))"#);
    let classic_arg = format!("address:{addr}");
    dispatch_lua_or_classic(&lua, &["focuswindow", &classic_arg])?;
    Ok(())
}

fn focus_window_with<FQuery>(window_id: u32, query_windows: FQuery) -> Result<WindowInfo, RpcError>
where
    FQuery: FnOnce() -> Result<Vec<WindowInfo>, RpcError>,
{
    let addr = lookup_window_address(window_id)?;
    focus_window_address(&addr)?;

    let wins = query_windows()?;
    wins.into_iter().find(|w| w.id == window_id).ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::NotFound,
            format!("window w{window_id} disappeared after focus"),
            "Call list_windows to inspect currently open windows.",
        )
    })
}

fn focus_window_excluding_with<FQuery, FDispatch>(
    window_id: u32,
    mut query_visible_windows: FQuery,
    dispatch_focus: FDispatch,
) -> Result<WindowInfo, RpcError>
where
    FQuery: FnMut() -> Result<Vec<WindowInfo>, RpcError>,
    FDispatch: FnOnce(u32) -> Result<(), RpcError>,
{
    let wins = query_visible_windows()?;
    if !wins.iter().any(|w| w.id == window_id) {
        return Err(RpcError::with_next(
            ErrorCode::NotFound,
            format!("window w{window_id} not found among non-isolated Hyprland windows"),
            "Call list_windows to inspect currently open windows (windows on active isolated session outputs are excluded from unscoped sessions).",
        ));
    }
    dispatch_focus(window_id)?;
    let updated = query_visible_windows()?;
    updated
        .into_iter()
        .find(|w| w.id == window_id)
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{window_id} disappeared after focus"),
                "Call list_windows to inspect currently open windows.",
            )
        })
}

pub fn focus_window_excluding(
    window_id: u32,
    excluded_outputs: &HashSet<String>,
) -> Result<WindowInfo, RpcError> {
    if excluded_outputs.is_empty() {
        return focus_window(window_id);
    }
    focus_window_excluding_with(
        window_id,
        || windows_excluding(None, excluded_outputs),
        |wid| {
            let addr = lookup_window_address(wid)?;
            focus_window_address(&addr)
        },
    )
}

pub fn focus_window(window_id: u32) -> Result<WindowInfo, RpcError> {
    focus_window_with(window_id, || windows(None))
}

fn move_window_dispatch(
    window_id: u32,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    focus_mode: FocusMode,
) -> Result<(), RpcError> {
    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            "moving or resizing a window on interactive Hyprland requires focusing it",
            "Use focus_mode=\"auto\" or \"foreground\".",
        ));
    }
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
    Ok(())
}

fn move_window_excluding_with<FQuery, FDispatch>(
    window_id: u32,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    focus_mode: FocusMode,
    excluded_outputs: &HashSet<String>,
    mut query_state: FQuery,
    dispatch_move: FDispatch,
) -> Result<(WindowInfo, bool), RpcError>
where
    FQuery: FnMut() -> Result<(Vec<WindowInfo>, Vec<HyprMonitor>), RpcError>,
    FDispatch: FnOnce(u32, Option<Point>, Option<(f64, f64)>, FocusMode) -> Result<(), RpcError>,
{
    if focus_mode == FocusMode::Background {
        return Err(RpcError::with_next(
            ErrorCode::RequiresFocus,
            "moving or resizing a window on interactive Hyprland requires focusing it",
            "Use focus_mode=\"auto\" or \"foreground\".",
        ));
    }
    let (wins, mons) = query_state()?;
    let Some(current) = wins.into_iter().find(|w| w.id == window_id) else {
        return Err(RpcError::with_next(
            ErrorCode::NotFound,
            format!("window w{window_id} not found among non-isolated Hyprland windows"),
            "Call list_windows to inspect currently open windows (windows on active isolated session outputs are excluded from unscoped sessions).",
        ));
    };
    reject_window_move_on_excluded_monitors(
        current.bounds,
        position,
        size,
        &mons,
        excluded_outputs,
    )?;
    dispatch_move(window_id, position, size, focus_mode)?;
    let (updated, _) = query_state()?;
    let win = updated
        .into_iter()
        .find(|w| w.id == window_id)
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{window_id} closed during move_window"),
                "Call list_windows to inspect currently open windows.",
            )
        })?;
    Ok((win, false))
}

pub fn move_window_excluding(
    window_id: u32,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    focus_mode: FocusMode,
    excluded_outputs: &HashSet<String>,
) -> Result<(WindowInfo, bool), RpcError> {
    if excluded_outputs.is_empty() {
        return move_window(window_id, position, size, focus_mode);
    }
    move_window_excluding_with(
        window_id,
        position,
        size,
        focus_mode,
        excluded_outputs,
        || windows_and_monitors_excluding(None, excluded_outputs),
        move_window_dispatch,
    )
}

pub fn move_window(
    window_id: u32,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    focus_mode: FocusMode,
) -> Result<(WindowInfo, bool), RpcError> {
    move_window_dispatch(window_id, position, size, focus_mode)?;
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

fn intersect_rect(a: Rect, b: Rect) -> Option<Rect> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    let width = x1 - x0;
    let height = y1 - y0;
    if !x0.is_finite()
        || !y0.is_finite()
        || !width.is_finite()
        || !height.is_finite()
        || width <= 0.0
        || height <= 0.0
    {
        return None;
    }
    Some(Rect {
        x: x0,
        y: y0,
        width,
        height,
    })
}

fn rects_overlap(a: Rect, b: Rect) -> bool {
    intersect_rect(a, b).is_some()
}

fn ensure_monitors_capturable(monitors: &[HyprMonitor]) -> Result<(), RpcError> {
    if monitors.iter().any(HyprMonitor::is_session_locked) {
        return Err(RpcError::with_next(
            ErrorCode::ScreenLocked,
            "Hyprland session is locked (ext-session-lock active)",
            "Unlock the session or disable lid-close/idle locking for headless fleet operation.",
        ));
    }

    if monitors.iter().all(|m| !m.dpms_status) {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "all active Hyprland outputs have DPMS off; grim would stall waiting for a compositor frame",
            "Wake the display or create a headless virtual output (`hyprctl output create headless HEADLESS-1`).",
        ));
    }

    Ok(())
}

fn find_app_window<'a>(windows: &'a [WindowInfo], app: &str) -> Option<&'a WindowInfo> {
    let on_screen: Vec<WindowInfo> = windows
        .iter()
        .filter(|w| w.on_screen && !w.minimized)
        .cloned()
        .collect();
    if let Some(id) = desktop_proto::best_matching_window(&on_screen, app).map(|w| w.id) {
        return windows.iter().find(|w| w.id == id);
    }
    desktop_proto::best_matching_window(windows, app)
}

fn resolve_target_window<'a>(
    target: &ScreenshotTarget,
    windows: &'a [WindowInfo],
) -> Result<Option<&'a WindowInfo>, RpcError> {
    match target {
        ScreenshotTarget::Window { window_id } => {
            let win = windows.iter().find(|w| w.id == *window_id).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("window w{window_id} not found"),
                    "Call list_windows to inspect open windows.",
                )
            })?;
            Ok(Some(win))
        }
        ScreenshotTarget::App { app } => {
            let win = find_app_window(windows, app).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("no window found for app {app:?}"),
                    "Call list_windows to inspect open applications.",
                )
            })?;
            Ok(Some(win))
        }
        ScreenshotTarget::Display { .. } | ScreenshotTarget::Region { .. } => Ok(None),
    }
}

/// Build an explicit `grim` capture plan while excluding active daemon-owned isolated outputs
/// (`excluded_outputs`, matched case-insensitively).
///
/// Preserves session lock detection across all monitors (including excluded outputs), evaluates
/// capture availability and display indexing over non-excluded monitors only, and rejects region
/// captures that overlap an excluded isolated output.
pub fn plan_grim_capture_excluding(
    target: &ScreenshotTarget,
    all_monitors: &[HyprMonitor],
    windows: &[WindowInfo],
    excluded_outputs: &HashSet<String>,
) -> Result<GrimCapturePlan, RpcError> {
    if excluded_outputs.is_empty() {
        return plan_grim_capture(target, all_monitors, windows);
    }
    if all_monitors.iter().any(HyprMonitor::is_session_locked) {
        return Err(RpcError::with_next(
            ErrorCode::ScreenLocked,
            "Hyprland session is locked (ext-session-lock active)",
            "Unlock the session or disable lid-close/idle locking for headless fleet operation.",
        ));
    }
    let visible_monitors = filter_excluded_monitors(all_monitors, excluded_outputs);
    if visible_monitors.is_empty() && !all_monitors.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "no non-isolated Hyprland outputs are available for unscoped capture",
            "Wake an attached display or create a non-isolated virtual output (e.g. `hyprctl output create headless HEADLESS-1`).",
        ));
    }
    let plan = plan_grim_capture(target, &visible_monitors, windows)?;
    if matches!(target, ScreenshotTarget::Region { .. })
        && let Some(region) = plan.region
        && all_monitors
            .iter()
            .filter(|m| is_output_excluded(&m.name, excluded_outputs))
            .any(|m| rects_overlap(region, m.logical_bounds()))
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "requested capture region overlaps an isolated session output",
            "Pass display=<index> or choose a region wholly within visible displays (call list_windows with include_displays=true).",
        ));
    }
    Ok(plan)
}

/// Build an explicit `grim` capture plan from Hyprland monitors and windows so:
/// 1. `grim` never stalls waiting on DPMS-off outputs (fails fast with clear diagnostics, or
///    targets only awake outputs with `-o <name>`).
/// 2. Captured frames carry exact logical `display_bounds` even on HiDPI (`scale = 2`) monitors.
/// 3. Window and app screenshots require an on-screen window and crop to its real Wayland bounds.
pub fn plan_grim_capture(
    target: &ScreenshotTarget,
    monitors: &[HyprMonitor],
    windows: &[WindowInfo],
) -> Result<GrimCapturePlan, RpcError> {
    ensure_monitors_capturable(monitors)?;
    let awake: Vec<&HyprMonitor> = monitors.iter().filter(|m| m.dpms_status).collect();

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
        ScreenshotTarget::Window { .. } | ScreenshotTarget::App { .. } => {
            let win = resolve_target_window(target, windows)?
                .expect("window/app target always resolves a window");
            ensure_window_capturable(win, monitors)?;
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
            // ScreenshotTarget::Region coordinates are already global logical points across
            // desktop-proto, macOS, and X11; `display` selects/validates and clips to that display.
            let rect = Rect {
                x: *x,
                y: *y,
                width: *width,
                height: *height,
            };
            if rect.is_empty()
                || !(rect.x + rect.width).is_finite()
                || !(rect.y + rect.height).is_finite()
            {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    "requested capture region requires finite coordinates and positive width/height",
                    "Pass a region with finite coordinates and positive width and height overlapping an active display.",
                ));
            }
            let effective = match display {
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
                    intersect_rect(rect, mon.logical_bounds()).ok_or_else(|| {
                        RpcError::with_next(
                            ErrorCode::InvalidInput,
                            format!(
                                "requested capture region does not overlap display {idx} ({})",
                                mon.name
                            ),
                            "Pass a region overlapping the target display's bounds, or omit display to capture across active displays.",
                        )
                    })?
                }
                None => rect,
            };
            if let Some(asleep) = monitors
                .iter()
                .find(|m| !m.dpms_status && rects_overlap(effective, m.logical_bounds()))
            {
                return Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    format!(
                        "requested region overlaps DPMS-off display {} (grim would stall)",
                        asleep.name
                    ),
                    "Wake the display or capture a region wholly on an awake/headless output.",
                ));
            }
            if display.is_none()
                && !awake
                    .iter()
                    .any(|m| rects_overlap(effective, m.logical_bounds()))
            {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    "requested capture region does not overlap any active display",
                    "Pass a region overlapping an active display's bounds (call list_windows with include_displays=true to inspect displays).",
                ));
            }
            Ok(GrimCapturePlan {
                output: None,
                region: Some(effective),
                logical_bounds: effective,
            })
        }
    }
}

fn ensure_window_capturable(win: &WindowInfo, monitors: &[HyprMonitor]) -> Result<(), RpcError> {
    if win.minimized || !win.on_screen {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            format!(
                "window w{} ({}) is not on the active Hyprland workspace (minimized={} on_screen={})",
                win.id, win.title, win.minimized, win.on_screen
            ),
            "Call act(focus_window) first to bring the window onto the active workspace before screenshotting it.",
        ));
    }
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

/// Generate a safe, recognizable default Hyprland headless output name from `session_id`
/// (e.g. `"AD-a1b2c3d4"`).
#[must_use]
pub fn default_session_output_name(session_id: &str) -> String {
    let short: String = session_id
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(8)
        .collect();
    if short.is_empty() {
        "AD-session".to_string()
    } else {
        format!("AD-{short}")
    }
}

/// Return `true` when `name` matches the daemon's [`default_session_output_name`] pattern:
/// either `"AD-session"` or `"AD-<8 ASCII alphanumeric chars>"` (e.g. `"AD-a1b2c3d4"`).
#[must_use]
pub fn is_daemon_session_output_name(name: &str) -> bool {
    let Some(suffix) = name.strip_prefix("AD-") else {
        return false;
    };
    suffix == "session" || (suffix.len() == 8 && suffix.bytes().all(|b| b.is_ascii_alphanumeric()))
}

/// Best-effort startup sweep removing orphaned daemon-created Hyprland headless outputs left
/// behind after an ungraceful daemon exit (`SIGKILL`, OOM kill, abort, or crash).
///
/// Only outputs matching [`HyprMonitor::is_orphaned_daemon_headless_output`] (`AD-<8alnum>` or
/// `AD-session` with confirmed headless metadata) are removed; physical monitors and user-created
/// outputs such as `HEADLESS-1` are never touched. Individual removal errors are logged as
/// warnings and skipped without failing the sweep.
pub fn sweep_orphaned_headless_outputs() -> Result<Vec<String>, RpcError> {
    sweep_orphaned_headless_outputs_with(monitors, remove_headless_output)
}

/// Injectable variant of [`sweep_orphaned_headless_outputs`] for offline unit testing.
pub fn sweep_orphaned_headless_outputs_with<FMons, FRemove>(
    mut fetch_monitors: FMons,
    mut remove_output: FRemove,
) -> Result<Vec<String>, RpcError>
where
    FMons: FnMut() -> Result<Vec<HyprMonitor>, RpcError>,
    FRemove: FnMut(&str) -> Result<(), RpcError>,
{
    let mons = fetch_monitors()?;
    let mut removed = Vec::new();
    for mon in mons {
        if !mon.is_orphaned_daemon_headless_output() {
            continue;
        }
        match remove_output(&mon.name) {
            Ok(()) => {
                tracing::info!(
                    output = %mon.name,
                    "removed orphaned Hyprland headless output on startup"
                );
                removed.push(mon.name);
            }
            Err(err) if err.code == ErrorCode::Timeout => {
                tracing::warn!(
                    output = %mon.name,
                    error = %err,
                    "stopping orphaned Hyprland headless output sweep after hyprctl timeout"
                );
                break;
            }
            Err(err) => {
                tracing::warn!(
                    output = %mon.name,
                    error = %err,
                    "failed to remove orphaned Hyprland headless output on startup"
                );
            }
        }
    }
    Ok(removed)
}

fn hyprctl_output_missing_reply(reply: &str) -> bool {
    let lower = reply.trim().to_ascii_lowercase();
    lower.contains("no such")
        || lower.contains("not found")
        || lower.contains("doesn't exist")
        || lower.contains("does not exist")
        || lower.contains("unknown output")
        || lower.contains("invalid output")
}

/// Create a dynamic Hyprland headless virtual output via `hyprctl output create headless <name>`
/// and wait briefly until it appears in `hyprctl monitors -j`.
///
/// Rolls back with `hyprctl output remove <name>` if creation succeeded but the monitor never
/// became visible in `monitors -j`.
pub fn create_headless_output(name: &str) -> Result<HyprMonitor, RpcError> {
    create_headless_output_with(name, run_hyprctl, monitors, OUTPUT_POLL_ATTEMPTS, || {
        std::thread::sleep(OUTPUT_POLL_INTERVAL)
    })
}

fn create_headless_output_with<FRun, FMons, FSleep>(
    name: &str,
    mut run: FRun,
    mut fetch_monitors: FMons,
    poll_attempts: usize,
    mut sleep: FSleep,
) -> Result<HyprMonitor, RpcError>
where
    FRun: FnMut(&[&str]) -> Result<String, RpcError>,
    FMons: FnMut() -> Result<Vec<HyprMonitor>, RpcError>,
    FSleep: FnMut(),
{
    let valid_name = validate_output_name(name)?;
    let existing = fetch_monitors()?;
    if existing
        .iter()
        .any(|m| m.name.eq_ignore_ascii_case(&valid_name))
    {
        return Err(RpcError::with_next(
            ErrorCode::LeaseBusy,
            format!("Hyprland output {valid_name:?} already exists"),
            "Pass a distinct output_name or omit it to auto-generate a unique name.",
        ));
    }

    let reply = run(&["output", "create", "headless", &valid_name])?;
    if !hyprctl_reply_is_ok(&reply) {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            format!(
                "hyprctl output create headless {valid_name} failed: {}",
                reply.trim()
            ),
            "Verify Hyprland supports headless virtual outputs (`hyprctl output create headless <name>`).",
        ));
    }

    let attempts = poll_attempts.max(1);
    for attempt in 0..attempts {
        match fetch_monitors() {
            Ok(mons) => {
                if let Some(mon) = mons
                    .into_iter()
                    .find(|m| m.name.eq_ignore_ascii_case(&valid_name))
                {
                    return Ok(mon);
                }
            }
            Err(err) if err.code == ErrorCode::Timeout => {
                let _ = run(&["output", "remove", &valid_name]);
                return Err(err);
            }
            Err(err) if attempt + 1 >= attempts => {
                let _ = run(&["output", "remove", &valid_name]);
                return Err(err);
            }
            Err(_) => {}
        }
        if attempt + 1 < attempts {
            sleep();
        }
    }

    // Best-effort rollback so a slow or failed output registration never leaks an orphan output.
    let _ = run(&["output", "remove", &valid_name]);
    Err(RpcError::with_next(
        ErrorCode::BackendError,
        format!("Hyprland headless output {valid_name:?} did not appear in `hyprctl monitors -j`"),
        "Check Hyprland logs and retry session_start.",
    ))
}

/// Remove a dynamic Hyprland headless virtual output via `hyprctl output remove <name>`.
///
/// Idempotent: succeeds if the output is already absent from Hyprland.
pub fn remove_headless_output(name: &str) -> Result<(), RpcError> {
    remove_headless_output_with(name, run_hyprctl, monitors)
}

fn remove_headless_output_with<FRun, FMons>(
    name: &str,
    mut run: FRun,
    mut fetch_monitors: FMons,
) -> Result<(), RpcError>
where
    FRun: FnMut(&[&str]) -> Result<String, RpcError>,
    FMons: FnMut() -> Result<Vec<HyprMonitor>, RpcError>,
{
    let valid_name = validate_output_name(name)?;
    match run(&["output", "remove", &valid_name]) {
        Ok(reply) if hyprctl_reply_is_ok(&reply) || hyprctl_output_missing_reply(&reply) => Ok(()),
        Ok(reply) => {
            if fetch_monitors().ok().is_some_and(|mons| {
                !mons
                    .iter()
                    .any(|m| m.name.eq_ignore_ascii_case(&valid_name))
            }) {
                return Ok(());
            }
            Err(RpcError::new(
                ErrorCode::BackendError,
                format!(
                    "hyprctl output remove {valid_name} failed: {}",
                    reply.trim()
                ),
            ))
        }
        Err(err) if err.code == ErrorCode::Timeout => Err(err),
        Err(err) => {
            if fetch_monitors().ok().is_some_and(|mons| {
                !mons
                    .iter()
                    .any(|m| m.name.eq_ignore_ascii_case(&valid_name))
            }) {
                return Ok(());
            }
            Err(err)
        }
    }
}

/// Callback removing a single Hyprland headless output by name (injectable for tests).
pub type OutputRemover = Arc<dyn Fn(&str) -> Result<(), RpcError> + Send + Sync>;

/// RAII registry of daemon-created Hyprland headless virtual outputs.
///
/// Automatically removes every remaining registered output when dropped so crashes, panics, or
/// backend shutdowns never leave orphan virtual monitors behind in Hyprland.
pub struct HyprlandOutputRegistry {
    owned: Arc<Mutex<HashSet<String>>>,
    remover: OutputRemover,
}

impl Default for HyprlandOutputRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl HyprlandOutputRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::with_remover(Arc::new(remove_headless_output))
    }

    #[must_use]
    pub fn with_remover(remover: OutputRemover) -> Self {
        Self {
            owned: Arc::new(Mutex::new(HashSet::new())),
            remover,
        }
    }

    pub fn register(&self, name: impl Into<String>) {
        self.owned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.into());
    }

    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.owned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(name)
    }

    /// Return a snapshot of all currently registered daemon-owned isolated output names.
    #[must_use]
    pub fn snapshot_names(&self) -> HashSet<String> {
        self.owned.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Return a shared read-only snapshot callback for currently registered daemon-owned
    /// isolated output names without transferring ownership or drop cleanup.
    #[must_use]
    pub fn snapshot_names_fn(&self) -> Arc<dyn Fn() -> HashSet<String> + Send + Sync> {
        let owned = Arc::clone(&self.owned);
        Arc::new(move || owned.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.owned.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove a single output from the registry and Hyprland. Idempotent if already removed.
    pub fn remove(&self, name: &str) -> Result<(), RpcError> {
        let was_owned = self
            .owned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name);
        if !was_owned {
            return Ok(());
        }
        (self.remover)(name)
    }

    /// Drain and remove all remaining tracked outputs (best-effort; logs failures without panicking).
    pub fn remove_all(&self) {
        let names: Vec<String> = {
            let mut guard = self.owned.lock().unwrap_or_else(|e| e.into_inner());
            guard.drain().collect()
        };
        for name in names {
            if let Err(err) = (self.remover)(&name) {
                tracing::warn!(
                    output = %name,
                    error = %err,
                    "failed to remove Hyprland headless output during registry cleanup"
                );
            }
        }
    }
}

impl Drop for HyprlandOutputRegistry {
    fn drop(&mut self) {
        self.remove_all();
    }
}

/// Resolve the live [`HyprMonitor`] backing an isolated [`SessionOutput`].
pub fn resolve_session_monitor<'a>(
    monitors: &'a [HyprMonitor],
    output: &SessionOutput,
) -> Result<&'a HyprMonitor, RpcError> {
    monitors
        .iter()
        .find(|m| m.name.eq_ignore_ascii_case(&output.name))
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!(
                    "session headless output {:?} is no longer present in Hyprland",
                    output.name
                ),
                "Call session_start with isolated_output=true to create a fresh headless output.",
            )
        })
}

/// Build the session-scoped `DisplayInfo` list (`[d0 main]`) for an isolated [`SessionOutput`].
///
/// Always exposes the session's dedicated output as `index: 0, main: true` while retaining its
/// real global compositor `bounds` so sibling output creation/removal never shifts indices.
pub fn displays_from_monitors_for_output(
    monitors: &[HyprMonitor],
    output: &SessionOutput,
) -> Result<Vec<DisplayInfo>, RpcError> {
    let mon = resolve_session_monitor(monitors, output)?;
    let mut displays = displays_from_monitors(std::slice::from_ref(mon));
    if let Some(d) = displays.first_mut() {
        d.index = 0;
        d.main = true;
    }
    Ok(displays)
}

pub fn displays_for_output(output: &SessionOutput) -> Result<Vec<DisplayInfo>, RpcError> {
    let mons = monitors()?;
    displays_from_monitors_for_output(&mons, output)
}

/// Query the live logical coordinate bounds of an isolated [`SessionOutput`].
pub fn output_logical_bounds(output: &SessionOutput) -> Result<Rect, RpcError> {
    let mons = monitors()?;
    let mon = resolve_session_monitor(&mons, output)?;
    Ok(mon.logical_bounds())
}

/// Validate that a global logical pointer coordinate lies within an isolated [`SessionOutput`]'s
/// live logical rectangle.
///
/// Rejects non-finite or out-of-bounds coordinates with [`ErrorCode::InvalidInput`] and an
/// actionable `next` hint reporting the output's valid rectangle. For valid in-bounds fractional
/// coordinates whose integer rounding would spill onto an adjacent monitor edge (for example
/// `max_x - 0.5` from HiDPI `screenshot_to_global`), clamps by less than 1 logical pixel so
/// integer cursor dispatch (`hyprctl movecursor`) stays inside the isolated output.
pub fn confine_point_to_output_bounds(
    op: &str,
    point: Point,
    output: &SessionOutput,
    bounds: Rect,
) -> Result<Point, RpcError> {
    if bounds.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            format!("session output {:?} has empty logical bounds", output.name),
            "Inspect active displays with list_windows(include_displays=true) or restart the isolated session.",
        ));
    }
    if !bounds.contains(point) {
        let max_x = bounds.x + bounds.width;
        let max_y = bounds.y + bounds.height;
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!(
                "{op} coordinate ({}, {}) is outside isolated output {:?} bounds [{}, {}) x [{}, {})",
                point.x, point.y, output.name, bounds.x, max_x, bounds.y, max_y
            ),
            format!(
                "Use coordinates inside [{}, {}) x [{}, {}) for output {:?}, pass display=0 with display-local coordinates, take a fresh screenshot, or use an @eN ref.",
                bounds.x, max_x, bounds.y, max_y, output.name
            ),
        ));
    }
    let max_x = bounds.x + bounds.width;
    let max_y = bounds.y + bounds.height;
    let clamped_x = if point.x.round() >= max_x {
        (max_x.ceil() - 1.0).max(bounds.x)
    } else if point.x.round() < bounds.x {
        bounds.x.ceil().min(max_x - 1.0).max(bounds.x)
    } else {
        point.x
    };
    let clamped_y = if point.y.round() >= max_y {
        (max_y.ceil() - 1.0).max(bounds.y)
    } else if point.y.round() < bounds.y {
        bounds.y.ceil().min(max_y - 1.0).max(bounds.y)
    } else {
        point.y
    };
    Ok(Point {
        x: clamped_x,
        y: clamped_y,
    })
}

/// Filter Hyprland clients strictly to windows placed on `output`'s monitor, returning
/// session-scoped `WindowInfo` (with `display_index: Some(0)`) and address mappings.
pub fn windows_from_clients_for_output(
    clients: &[HyprClient],
    monitors: &[HyprMonitor],
    output: &SessionOutput,
    active_address: Option<&str>,
    app_filter: Option<&str>,
) -> Result<(Vec<WindowInfo>, HashMap<u32, String>), RpcError> {
    let mon = resolve_session_monitor(monitors, output)?;
    let filtered: Vec<HyprClient> = clients
        .iter()
        .filter(|c| c.monitor == mon.id)
        .cloned()
        .collect();
    Ok(windows_from_clients(
        &filtered,
        std::slice::from_ref(mon),
        active_address,
        app_filter,
    ))
}

pub fn windows_and_displays_for_output(
    output: &SessionOutput,
    app_filter: Option<&str>,
) -> Result<(Vec<WindowInfo>, Vec<DisplayInfo>), RpcError> {
    let clients_raw = run_hyprctl(&["clients", "-j"])?;
    let clients = parse_clients_json(&clients_raw)?;
    let mons = monitors()?;
    let active_addr = run_hyprctl(&["activewindow", "-j"])
        .ok()
        .and_then(|raw| parse_active_window_address(&raw));
    let (wins, addr_map) = windows_from_clients_for_output(
        &clients,
        &mons,
        output,
        active_addr.as_deref(),
        app_filter,
    )?;
    if !addr_map.is_empty() {
        let mut guard = HYPR_WINDOW_ADDRESSES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.extend(addr_map);
    }
    let displays = displays_from_monitors_for_output(&mons, output)?;
    Ok((wins, displays))
}

pub fn windows_for_output(
    output: &SessionOutput,
    app_filter: Option<&str>,
) -> Result<Vec<WindowInfo>, RpcError> {
    windows_and_displays_for_output(output, app_filter).map(|(wins, _)| wins)
}

/// Return the effective active window for an isolated session output: prefers the globally
/// focused window when it resides on `output`, otherwise returns the top on-screen window on
/// `output` so concurrent sessions on sibling outputs never hijack each other's default target.
#[must_use]
pub fn select_focused_window_on_output(windows: &[WindowInfo]) -> Option<WindowInfo> {
    windows
        .iter()
        .find(|w| w.focused)
        .or_else(|| windows.iter().find(|w| w.on_screen && !w.minimized))
        .or_else(|| windows.first())
        .cloned()
}

pub fn focused_window_for_output(output: &SessionOutput) -> Result<Option<WindowInfo>, RpcError> {
    let wins = windows_for_output(output, None)?;
    Ok(select_focused_window_on_output(&wins))
}

fn focus_window_on_output_with<FQuery, FDispatch>(
    window_id: u32,
    output: &SessionOutput,
    mut query_output_windows: FQuery,
    dispatch_focus: FDispatch,
) -> Result<WindowInfo, RpcError>
where
    FQuery: FnMut() -> Result<Vec<WindowInfo>, RpcError>,
    FDispatch: FnOnce(u32) -> Result<(), RpcError>,
{
    let wins = query_output_windows()?;
    if !wins.iter().any(|w| w.id == window_id) {
        return Err(RpcError::with_next(
            ErrorCode::NotFound,
            format!(
                "window w{window_id} is not on session output {:?}",
                output.name
            ),
            "Call list_windows inside this isolated session to inspect its windows.",
        ));
    }
    dispatch_focus(window_id)?;
    let updated = query_output_windows()?;
    updated
        .into_iter()
        .find(|w| w.id == window_id)
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{window_id} disappeared after focus"),
                "Call list_windows inside this isolated session to inspect its windows.",
            )
        })
}

/// Focus `window_id` only after verifying it belongs to `output` so an isolated session can
/// never steal or raise a window owned by another session, and return session-scoped
/// [`WindowInfo`] (with `display_index: Some(0)`).
pub fn focus_window_on_output(
    window_id: u32,
    output: &SessionOutput,
) -> Result<WindowInfo, RpcError> {
    focus_window_on_output_with(
        window_id,
        output,
        || windows_for_output(output, None),
        |wid| {
            let addr = lookup_window_address(wid)?;
            focus_window_address(&addr)
        },
    )
}

fn confine_window_move_to_output_bounds(
    current_bounds: Rect,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    output: &SessionOutput,
    output_bounds: Rect,
) -> Result<Option<Point>, RpcError> {
    if output_bounds.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            format!("session output {:?} has empty logical bounds", output.name),
            "Inspect active displays with list_windows(include_displays=true) or restart the isolated session.",
        ));
    }
    let max_x = output_bounds.x + output_bounds.width;
    let max_y = output_bounds.y + output_bounds.height;
    if let Some((w, h)) = size
        && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("move_window size ({w}, {h}) must be positive and finite"),
            format!(
                "Use positive finite dimensions that keep the window center inside [{}, {}) x [{}, {}) for output {:?}.",
                output_bounds.x, max_x, output_bounds.y, max_y, output.name
            ),
        ));
    }

    let confined_pos = match position {
        Some(pos) => Some(confine_point_to_output_bounds(
            "move_window",
            pos,
            output,
            output_bounds,
        )?),
        None => None,
    };

    let target_rect = Rect {
        x: confined_pos.map_or(current_bounds.x, |p| p.x),
        y: confined_pos.map_or(current_bounds.y, |p| p.y),
        width: size.map_or(current_bounds.width, |(w, _)| w),
        height: size.map_or(current_bounds.height, |(_, h)| h),
    };
    let dispatched_rect = Rect {
        x: confined_pos.map_or(current_bounds.x, |p| p.x.round()),
        y: confined_pos.map_or(current_bounds.y, |p| p.y.round()),
        width: size.map_or(current_bounds.width, |(w, _)| w.round().max(1.0)),
        height: size.map_or(current_bounds.height, |(_, h)| h.round().max(1.0)),
    };
    let center = target_rect.center();
    let dispatched_center = dispatched_rect.center();
    if !output_bounds.contains(center) || !output_bounds.contains(dispatched_center) {
        let reported_center = if !output_bounds.contains(center) {
            center
        } else {
            dispatched_center
        };
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!(
                "move_window target center ({}, {}) is outside isolated output {:?} bounds [{}, {}) x [{}, {})",
                reported_center.x,
                reported_center.y,
                output.name,
                output_bounds.x,
                max_x,
                output_bounds.y,
                max_y
            ),
            format!(
                "Choose a position and size whose window center stays inside [{}, {}) x [{}, {}) for output {:?}, or pass display=0.",
                output_bounds.x, max_x, output_bounds.y, max_y, output.name
            ),
        ));
    }

    Ok(confined_pos)
}

fn move_window_on_output_with<FQuery, FDispatch>(
    window_id: u32,
    output: &SessionOutput,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    mut query_output_state: FQuery,
    dispatch_move: FDispatch,
) -> Result<(WindowInfo, bool), RpcError>
where
    FQuery: FnMut() -> Result<(Vec<WindowInfo>, Rect), RpcError>,
    FDispatch: FnOnce(u32, Option<Point>, Option<(f64, f64)>) -> Result<(), RpcError>,
{
    let (wins, bounds) = query_output_state()?;
    let Some(win) = wins.into_iter().find(|w| w.id == window_id) else {
        return Err(RpcError::with_next(
            ErrorCode::NotFound,
            format!(
                "window w{window_id} is not on session output {:?}",
                output.name
            ),
            "Call list_windows inside this isolated session to inspect its windows.",
        ));
    };
    let confined_pos =
        confine_window_move_to_output_bounds(win.bounds, position, size, output, bounds)?;
    dispatch_move(window_id, confined_pos, size)?;
    let (updated, _) = query_output_state()?;
    let win = updated
        .into_iter()
        .find(|w| w.id == window_id)
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{window_id} closed during move_window"),
                "Call list_windows inside this isolated session to inspect its windows.",
            )
        })?;
    Ok((win, false))
}

/// Move/resize `window_id` only after verifying it belongs to `output` and that the target
/// placement stays within `output`'s live logical bounds, returning session-scoped [`WindowInfo`]
/// (with `display_index: Some(0)`).
pub fn move_window_on_output(
    window_id: u32,
    output: &SessionOutput,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    focus_mode: FocusMode,
) -> Result<(WindowInfo, bool), RpcError> {
    move_window_on_output_with(
        window_id,
        output,
        position,
        size,
        || {
            let (wins, displays) = windows_and_displays_for_output(output, None)?;
            let bounds = displays.first().map(|d| d.bounds).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("session output {:?} not found", output.name),
                    "Call list_windows inside this isolated session to inspect its output.",
                )
            })?;
            Ok((wins, bounds))
        },
        |wid, pos, sz| move_window_dispatch(wid, pos, sz, focus_mode),
    )
}

/// Resolve a `grim` capture plan restricted strictly to an isolated [`SessionOutput`].
pub fn resolve_grim_capture_plan_for_output(
    target: &ScreenshotTarget,
    focus_mode: FocusMode,
    output: &SessionOutput,
) -> Result<GrimCapturePlan, RpcError> {
    let out = output.clone();
    resolve_grim_capture_plan_with(
        target,
        focus_mode,
        || {
            let mons = monitors()?;
            let mon = resolve_session_monitor(&mons, &out)?.clone();
            Ok(vec![mon])
        },
        || windows_for_output(&out, None),
        |wid| focus_window_on_output(wid, &out),
        || std::thread::sleep(FOREGROUND_FOCUS_SETTLE),
    )
}

/// POSIX single-quote escaping for safe command construction in Hyprland `dispatch exec`.
#[must_use]
pub fn shell_quote_posix(arg: &str) -> String {
    let mut quoted = String::with_capacity(arg.len() + 2);
    quoted.push('\'');
    for ch in arg.chars() {
        if ch == '\'' {
            quoted.push_str("'\\''");
        } else {
            quoted.push(ch);
        }
    }
    quoted.push('\'');
    quoted
}

/// Format a Hyprland silent workspace launch rule (`[workspace <id> silent] <quoted-cmd>`).
#[must_use]
pub fn build_workspace_exec_rule(workspace_id: i64, program: &str, args: &[&str]) -> String {
    let mut cmd = shell_quote_posix(program);
    for arg in args {
        cmd.push(' ');
        cmd.push_str(&shell_quote_posix(arg));
    }
    format!("[workspace {workspace_id} silent] {cmd}")
}

/// Launch `program` + `args` silently onto Hyprland workspace `workspace_id` via
/// `hyprctl -- dispatch exec "[workspace <id> silent] ..."`, ensuring newly mapped windows
/// appear on the target isolated output without stealing focus on other outputs.
pub fn launch_on_workspace(
    workspace_id: i64,
    program: &str,
    args: &[&str],
) -> Result<(), RpcError> {
    launch_on_workspace_with(workspace_id, program, args, run_hyprctl)
}

fn launch_on_workspace_with<FRun>(
    workspace_id: i64,
    program: &str,
    args: &[&str],
    mut run: FRun,
) -> Result<(), RpcError>
where
    FRun: FnMut(&[&str]) -> Result<String, RpcError>,
{
    if workspace_id <= 0 {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            format!("invalid Hyprland workspace id {workspace_id}"),
        ));
    }
    if program.trim().is_empty() {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "program name cannot be empty",
        ));
    }
    let rule = build_workspace_exec_rule(workspace_id, program, args);
    let reply = run(&["--", "dispatch", "exec", &rule])?;
    if !hyprctl_reply_is_ok(&reply) {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!("hyprctl dispatch exec failed: {}", reply.trim()),
        ));
    }
    Ok(())
}

/// Launch `program` + `args` silently onto the active workspace of `output`.
pub fn launch_on_output_workspace(
    output: &SessionOutput,
    program: &str,
    args: &[&str],
) -> Result<(), RpcError> {
    let mons = monitors()?;
    let mon = resolve_session_monitor(&mons, output)?;
    let ws_id = if mon.active_workspace.id > 0 {
        mon.active_workspace.id
    } else {
        output.workspace_id.unwrap_or(0)
    };
    launch_on_workspace(ws_id, program, args)
}

/// Resolve a live Hyprland `GrimCapturePlan` for `target` without changing focus.
pub fn resolve_grim_capture_plan(target: &ScreenshotTarget) -> Result<GrimCapturePlan, RpcError> {
    resolve_grim_capture_plan_for_mode(target, FocusMode::Auto)
}

/// Resolve a live Hyprland `GrimCapturePlan` for `target` without changing focus, excluding
/// daemon-owned isolated outputs in `excluded_outputs` (case-insensitively).
pub fn resolve_grim_capture_plan_excluding(
    target: &ScreenshotTarget,
    excluded_outputs: &HashSet<String>,
) -> Result<GrimCapturePlan, RpcError> {
    resolve_grim_capture_plan_for_mode_excluding(target, FocusMode::Auto, excluded_outputs)
}

/// Resolve a live Hyprland `GrimCapturePlan` for `target`, honoring `focus_mode`.
///
/// When `focus_mode == FocusMode::Foreground` and `target` is `Window` or `App`, this resolves the
/// target window, focuses it via [`focus_window`] (switching to its workspace and raising it above
/// occluding windows), waits briefly for the compositor to settle, and re-queries live monitors and
/// windows before planning the `grim` crop. `FocusMode::Auto` and `FocusMode::Background` never
/// change window focus, and `Display`/`Region` targets never focus regardless of `focus_mode`.
pub fn resolve_grim_capture_plan_for_mode(
    target: &ScreenshotTarget,
    focus_mode: FocusMode,
) -> Result<GrimCapturePlan, RpcError> {
    resolve_grim_capture_plan_for_mode_excluding(target, focus_mode, &HashSet::new())
}

/// Resolve a live Hyprland `GrimCapturePlan` for `target`, honoring `focus_mode` while excluding
/// active daemon-owned isolated outputs in `excluded_outputs` (case-insensitively).
pub fn resolve_grim_capture_plan_for_mode_excluding(
    target: &ScreenshotTarget,
    focus_mode: FocusMode,
    excluded_outputs: &HashSet<String>,
) -> Result<GrimCapturePlan, RpcError> {
    resolve_grim_capture_plan_excluding_with(
        target,
        focus_mode,
        excluded_outputs,
        monitors,
        || windows_excluding(None, excluded_outputs),
        |wid| focus_window_excluding(wid, excluded_outputs),
        || std::thread::sleep(FOREGROUND_FOCUS_SETTLE),
    )
}

fn resolve_grim_capture_plan_with<FMons, FWins, FFocus, FSettle>(
    target: &ScreenshotTarget,
    focus_mode: FocusMode,
    fetch_monitors: FMons,
    fetch_windows: FWins,
    focus_win: FFocus,
    settle: FSettle,
) -> Result<GrimCapturePlan, RpcError>
where
    FMons: FnMut() -> Result<Vec<HyprMonitor>, RpcError>,
    FWins: FnMut() -> Result<Vec<WindowInfo>, RpcError>,
    FFocus: FnMut(u32) -> Result<WindowInfo, RpcError>,
    FSettle: FnMut(),
{
    resolve_grim_capture_plan_excluding_with(
        target,
        focus_mode,
        &HashSet::new(),
        fetch_monitors,
        fetch_windows,
        focus_win,
        settle,
    )
}

fn resolve_grim_capture_plan_excluding_with<FMons, FWins, FFocus, FSettle>(
    target: &ScreenshotTarget,
    focus_mode: FocusMode,
    excluded_outputs: &HashSet<String>,
    mut fetch_monitors: FMons,
    mut fetch_windows: FWins,
    mut focus_win: FFocus,
    mut settle: FSettle,
) -> Result<GrimCapturePlan, RpcError>
where
    FMons: FnMut() -> Result<Vec<HyprMonitor>, RpcError>,
    FWins: FnMut() -> Result<Vec<WindowInfo>, RpcError>,
    FFocus: FnMut(u32) -> Result<WindowInfo, RpcError>,
    FSettle: FnMut(),
{
    let mons = fetch_monitors()?;
    if mons.iter().any(HyprMonitor::is_session_locked) {
        return Err(RpcError::with_next(
            ErrorCode::ScreenLocked,
            "Hyprland session is locked (ext-session-lock active)",
            "Unlock the session or disable lid-close/idle locking for headless fleet operation.",
        ));
    }
    let visible_mons = filter_excluded_monitors(&mons, excluded_outputs);
    if !excluded_outputs.is_empty() && visible_mons.is_empty() && !mons.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "no non-isolated Hyprland outputs are available for unscoped capture",
            "Wake an attached display or create a non-isolated virtual output (e.g. `hyprctl output create headless HEADLESS-1`).",
        ));
    }
    ensure_monitors_capturable(&visible_mons)?;
    let needs_windows = matches!(
        target,
        ScreenshotTarget::Window { .. } | ScreenshotTarget::App { .. }
    );
    let wins = if needs_windows {
        fetch_windows()?
    } else {
        Vec::new()
    };

    if focus_mode == FocusMode::Foreground
        && let Some(target_win) = resolve_target_window(target, &wins)?
    {
        let target_id = target_win.id;
        focus_win(target_id)?;
        settle();
        let fresh_mons = fetch_monitors()?;
        let fresh_wins = fetch_windows()?;
        return plan_grim_capture_excluding(
            &ScreenshotTarget::Window {
                window_id: target_id,
            },
            &fresh_mons,
            &fresh_wins,
            excluded_outputs,
        );
    }

    plan_grim_capture_excluding(target, &mons, &wins, excluded_outputs)
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixListener;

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
        "title": "google-chrome logs",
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
    fn discover_signature_ignores_stale_dead_sockets_and_finds_live_listener() {
        let dir = tempfile::tempdir().unwrap();
        let stale_dir = dir.path().join("hypr").join("stale-sig");
        std::fs::create_dir_all(&stale_dir).unwrap();
        // A regular file or unbound socket path must NOT be treated as a live Hyprland socket.
        std::fs::write(stale_dir.join(".socket.sock"), b"").unwrap();
        assert_eq!(discover_signature_in(dir.path()), None);

        let live_dir = dir.path().join("hypr").join("live-sig");
        std::fs::create_dir_all(&live_dir).unwrap();
        let _listener = UnixListener::bind(live_dir.join(".socket.sock")).unwrap();
        assert_eq!(
            discover_signature_in(dir.path()).as_deref(),
            Some("live-sig")
        );
    }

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
            make: None,
            model: None,
            description: None,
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
            make: None,
            model: None,
            description: None,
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
            make: None,
            model: None,
            description: None,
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
    fn maps_clients_to_windows_and_honors_app_filter_strictly() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        let (wins, map) = windows_from_clients(&clients, &mons, Some("0x55d6df410f00"), None);
        assert_eq!(wins.len(), 2);
        assert_eq!(wins[0].app.name, "google-chrome");
        assert_eq!(wins[0].title, "Blacksmith - Google Chrome");
        assert!(wins[0].focused);
        assert!(wins[0].on_screen);
        assert_eq!(wins[0].display_index, Some(0));
        assert_eq!(
            map.get(&wins[0].id).map(String::as_str),
            Some("0x55d6df410f00")
        );
        assert_eq!(wins[1].app.name, "foot");
        assert!(!wins[1].focused);
        assert!(!wins[1].on_screen);

        // Filtering for "google-chrome" must NOT match `foot` merely because its title mentions it.
        let (chrome_only, _) = windows_from_clients(
            &clients,
            &mons,
            Some("0x55d6df3af7e0"),
            Some("google-chrome"),
        );
        assert_eq!(chrome_only.len(), 1);
        assert_eq!(chrome_only[0].app.name, "google-chrome");

        // Empty/whitespace app filter matches nothing (consistent with x11::windows).
        let (empty_filter, _) = windows_from_clients(&clients, &mons, None, Some("   "));
        assert!(empty_filter.is_empty());
    }

    #[test]
    fn grim_capture_plan_handles_awake_offscreen_global_region_and_dpms_overlap() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        let (wins, _) = windows_from_clients(&clients, &mons, Some("0x55d6df410f00"), None);

        let plan =
            plan_grim_capture(&ScreenshotTarget::Display { index: None }, &mons, &wins).unwrap();
        assert_eq!(plan.output.as_deref(), Some("HEADLESS-1"));
        assert_eq!(plan.region, None);
        assert_eq!(plan.logical_bounds.width, 1920.0);

        // On-screen app captures its exact window bounds.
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

        // Off-screen window on inactive workspace is rejected instead of screenshotting the wrong workspace.
        let offscreen_err = plan_grim_capture(
            &ScreenshotTarget::Window {
                window_id: wins[1].id,
            },
            &mons,
            &wins,
        )
        .unwrap_err();
        assert_eq!(offscreen_err.code, ErrorCode::BackendError);
        assert!(offscreen_err.message.contains("active Hyprland workspace"));

        // Global Region with display=Some(1) at x=1920 must NOT double-offset coordinates.
        let multi_mons = vec![
            HyprMonitor {
                id: 0,
                name: "DP-1".into(),
                make: None,
                model: None,
                description: None,
                width: 1920,
                height: 1080,
                x: 0,
                y: 0,
                scale: 1.0,
                transform: 0,
                focused: false,
                dpms_status: false,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 1,
                    name: "1".into(),
                },
                solitary_blocked_by: vec![],
            },
            HyprMonitor {
                id: 1,
                name: "HEADLESS-1".into(),
                make: None,
                model: None,
                description: None,
                width: 1920,
                height: 1080,
                x: 1920,
                y: 0,
                scale: 1.0,
                transform: 0,
                focused: true,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 2,
                    name: "2".into(),
                },
                solitary_blocked_by: vec![],
            },
        ];
        let reg_plan = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: 2000.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
                display: Some(1),
            },
            &multi_mons,
            &wins,
        )
        .unwrap();
        assert_eq!(reg_plan.logical_bounds.x, 2000.0);
        assert_eq!(reg_plan.logical_bounds.y, 100.0);

        // Region overlapping DPMS-off DP-1 at (0,0) with display=None fails fast.
        let overlap_err = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: 10.0,
                y: 10.0,
                width: 400.0,
                height: 300.0,
                display: None,
            },
            &multi_mons,
            &wins,
        )
        .unwrap_err();
        assert_eq!(overlap_err.code, ErrorCode::BackendError);
        assert!(overlap_err.message.contains("DPMS-off"));

        // Locked monitor returns ScreenLocked immediately.
        let mut locked = mons.clone();
        locked[0].solitary_blocked_by.push("LOCK".into());
        let err = plan_grim_capture(&ScreenshotTarget::Display { index: None }, &locked, &wins)
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::ScreenLocked);
    }

    #[test]
    fn plan_grim_capture_region_validates_clips_and_avoids_dpms_overhang_false_errors() {
        let multi_mons = vec![
            HyprMonitor {
                id: 0,
                name: "DP-1".into(),
                make: None,
                model: None,
                description: None,
                width: 1920,
                height: 1080,
                x: 0,
                y: 0,
                scale: 1.0,
                transform: 0,
                focused: false,
                dpms_status: false,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 1,
                    name: "1".into(),
                },
                solitary_blocked_by: vec![],
            },
            HyprMonitor {
                id: 1,
                name: "HEADLESS-1".into(),
                make: None,
                model: None,
                description: None,
                width: 3840,
                height: 2160,
                x: 1920,
                y: 0,
                scale: 2.0,
                transform: 0,
                focused: true,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 2,
                    name: "2".into(),
                },
                solitary_blocked_by: vec![],
            },
        ];

        // 1. Partial overhang onto adjacent DPMS-off DP-1 clips cleanly to awake HEADLESS-1
        //    (logical bounds [1920, 3840) x [0, 1080) at scale=2) without triggering a DPMS error.
        let clipped_plan = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: 1800.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
                display: Some(1),
            },
            &multi_mons,
            &[],
        )
        .unwrap();
        let expected = Rect {
            x: 1920.0,
            y: 100.0,
            width: 280.0,
            height: 300.0,
        };
        assert_eq!(clipped_plan.output, None);
        assert_eq!(clipped_plan.region, Some(expected));
        assert_eq!(clipped_plan.logical_bounds, expected);

        // 2. Overhang past the right/bottom edge of HiDPI display 1 clips to logical bounds.
        let edge_plan = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: 3700.0,
                y: 1000.0,
                width: 300.0,
                height: 200.0,
                display: Some(1),
            },
            &multi_mons,
            &[],
        )
        .unwrap();
        let expected_edge = Rect {
            x: 3700.0,
            y: 1000.0,
            width: 140.0,
            height: 80.0,
        };
        assert_eq!(edge_plan.region, Some(expected_edge));
        assert_eq!(edge_plan.logical_bounds, expected_edge);

        // 3. Region disjoint from display 1 (even if on another monitor) returns InvalidInput.
        let disjoint_err = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: 100.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
                display: Some(1),
            },
            &multi_mons,
            &[],
        )
        .unwrap_err();
        assert_eq!(disjoint_err.code, ErrorCode::InvalidInput);
        assert!(disjoint_err.message.contains("does not overlap display 1"));
        assert!(disjoint_err.next.is_some());

        // 4. Out-of-range display index returns NotFound.
        let not_found_err = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: 2000.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
                display: Some(9),
            },
            &multi_mons,
            &[],
        )
        .unwrap_err();
        assert_eq!(not_found_err.code, ErrorCode::NotFound);

        // 5. Explicit DPMS-off display returns BackendError.
        let dpms_err = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: 100.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
                display: Some(0),
            },
            &multi_mons,
            &[],
        )
        .unwrap_err();
        assert_eq!(dpms_err.code, ErrorCode::BackendError);
        assert!(dpms_err.message.contains("DPMS off"));

        // 6. display: None straddling a DPMS-off monitor still fails fast with BackendError.
        let straddle_dpms_err = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: 1800.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
                display: None,
            },
            &multi_mons,
            &[],
        )
        .unwrap_err();
        assert_eq!(straddle_dpms_err.code, ErrorCode::BackendError);
        assert!(straddle_dpms_err.message.contains("DPMS-off"));

        // 7. display: None completely off-screen returns InvalidInput.
        for offscreen in [
            Rect {
                x: 5000.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            },
            Rect {
                x: -500.0,
                y: 0.0,
                width: 500.0,
                height: 300.0,
            },
            Rect {
                x: 3840.0,
                y: 0.0,
                width: 200.0,
                height: 200.0,
            },
        ] {
            let err = plan_grim_capture(
                &ScreenshotTarget::Region {
                    x: offscreen.x,
                    y: offscreen.y,
                    width: offscreen.width,
                    height: offscreen.height,
                    display: None,
                },
                &multi_mons,
                &[],
            )
            .unwrap_err();
            assert_eq!(
                err.code,
                ErrorCode::InvalidInput,
                "offscreen: {offscreen:?}"
            );
            assert!(err.next.is_some());
        }

        // 8. display: None preserves multi-monitor spanning regions across awake monitors.
        let mut both_awake = multi_mons.clone();
        both_awake[0].dpms_status = true;
        let span_rect = Rect {
            x: 1800.0,
            y: 100.0,
            width: 400.0,
            height: 300.0,
        };
        let span_plan = plan_grim_capture(
            &ScreenshotTarget::Region {
                x: span_rect.x,
                y: span_rect.y,
                width: span_rect.width,
                height: span_rect.height,
                display: None,
            },
            &both_awake,
            &[],
        )
        .unwrap();
        assert_eq!(span_plan.region, Some(span_rect));
        assert_eq!(span_plan.logical_bounds, span_rect);

        // 9. Non-finite and non-positive regions fail fast with InvalidInput.
        for bad in [
            (f64::NAN, 0.0, 100.0, 100.0),
            (0.0, f64::NEG_INFINITY, 100.0, 100.0),
            (2000.0, 100.0, 0.0, 100.0),
            (2000.0, 100.0, 100.0, -10.0),
            (f64::MAX, 0.0, f64::MAX, 100.0),
        ] {
            let err = plan_grim_capture(
                &ScreenshotTarget::Region {
                    x: bad.0,
                    y: bad.1,
                    width: bad.2,
                    height: bad.3,
                    display: Some(9),
                },
                &multi_mons,
                &[],
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidInput, "bad: {bad:?}");
        }
    }

    #[test]
    fn dispatcher_prefers_lua_falls_back_with_double_dash_and_propagates_timeout() {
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

        // 2. Classic Hyprland (pre-0.57) rejects `eval` (any non-`ok` reply) and falls back with `--`.
        let mut calls = Vec::new();
        let dialect = dispatch_lua_or_classic_with(
            "hl.dispatch(hl.dsp.cursor.move({ x = -500, y = 200 }))",
            &["movecursor", "-500", "200"],
            |args| {
                calls.push(args.join(" "));
                if args[0] == "eval" {
                    Ok("Unknown request\n".into())
                } else {
                    Ok("ok\n".into())
                }
            },
        )
        .unwrap();
        assert_eq!(dialect, HyprlandDialect::Classic);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1], "-- dispatch movecursor -500 200");

        // 3. Exit-0 Lua/classic errors like `No such window found` are NOT treated as success.
        let err = dispatch_lua_or_classic_with(
            "hl.dispatch(hl.dsp.focus({ window = \"address:0x1\" }))",
            &["focuswindow", "address:0x1"],
            |_| Ok("No such window found\n".into()),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);

        // 4. Timeout on `eval` propagates immediately without retrying classic fallback.
        let mut timeout_calls = 0usize;
        let err = dispatch_lua_or_classic_with(
            "hl.dispatch(hl.dsp.dpms({ action = \"enable\" }))",
            &["dpms", "on"],
            |_| {
                timeout_calls += 1;
                Err(RpcError::new(ErrorCode::Timeout, "hyprctl timed out"))
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert_eq!(timeout_calls, 1);
    }

    #[test]
    fn move_window_rejects_background_focus_mode() {
        let err = move_window(
            1,
            Some(Point { x: 0.0, y: 0.0 }),
            None,
            FocusMode::Background,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::RequiresFocus);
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

    #[test]
    fn stacking_order_maps_pinned_floating_tiled_layers_and_app_at_point() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        // Give tiled a smaller hashed ID (`0x10`) than floating (`0x20`) and pinned (`0x30`),
        // and mark the tiled window as focused so layer ordering must beat both focused and id.
        let clients_json = r#"[
          {
            "address": "0x10",
            "mapped": true,
            "hidden": false,
            "at": [0, 0],
            "size": [1920, 1080],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "google-chrome",
            "initialClass": "google-chrome",
            "title": "Tiled Browser",
            "pid": 0,
            "floating": false,
            "pinned": false,
            "focusHistoryID": 0
          },
          {
            "address": "0x20",
            "mapped": true,
            "hidden": false,
            "at": [100, 100],
            "size": [600, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "polkit-dialog",
            "initialClass": "polkit-dialog",
            "title": "Authenticate",
            "pid": 0,
            "floating": true,
            "pinned": false,
            "focusHistoryID": 1
          },
          {
            "address": "0x30",
            "mapped": true,
            "hidden": false,
            "at": [200, 200],
            "size": [300, 200],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "pip-player",
            "initialClass": "pip-player",
            "title": "Picture in Picture",
            "pid": 0,
            "floating": true,
            "pinned": true,
            "focusHistoryID": 2
          },
          {
            "address": "0x40",
            "mapped": true,
            "hidden": false,
            "at": [0, 0],
            "size": [1920, 1080],
            "workspace": { "id": 1, "name": "1" },
            "monitor": 1,
            "class": "offscreen-pinned",
            "initialClass": "offscreen-pinned",
            "title": "Inactive Workspace Pinned",
            "pid": 0,
            "floating": true,
            "pinned": true,
            "focusHistoryID": 0
          }
        ]"#;
        let clients = parse_clients_json(clients_json).unwrap();
        assert_eq!(clients[0].focus_history_id, 0);
        assert_eq!(clients[1].focus_history_id, 1);
        assert_eq!(clients[2].focus_history_id, 2);
        assert!(clients[2].pinned);

        let (wins, _) = windows_from_clients(&clients, &mons, Some("0x10"), None);
        let names: Vec<&str> = wins.iter().map(|w| w.app.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "pip-player",
                "polkit-dialog",
                "google-chrome",
                "offscreen-pinned"
            ]
        );
        assert_eq!(wins[0].layer, LAYER_PINNED);
        assert_eq!(wins[1].layer, LAYER_FLOATING);
        assert_eq!(wins[2].layer, LAYER_TILED);
        assert!(wins[2].focused);
        assert!(!wins[3].on_screen);

        // Inside pinned ∩ floating ∩ tiled => pinned wins app_at_point.
        assert_eq!(
            crate::app_at_point_in_windows(&wins, Point { x: 250.0, y: 250.0 }).map(|a| a.name),
            Some("pip-player".to_string())
        );
        // Inside floating ∩ tiled (outside pinned) => floating beats focused tiled window.
        assert_eq!(
            crate::app_at_point_in_windows(&wins, Point { x: 150.0, y: 150.0 }).map(|a| a.name),
            Some("polkit-dialog".to_string())
        );
        // Outside floating and pinned => focused tiled window wins (never offscreen pinned).
        assert_eq!(
            crate::app_at_point_in_windows(&wins, Point { x: 50.0, y: 50.0 }).map(|a| a.name),
            Some("google-chrome".to_string())
        );

        // Pinned still beats a focused floating window.
        let (wins_focused_float, _) = windows_from_clients(&clients, &mons, Some("0x20"), None);
        assert_eq!(wins_focused_float[0].app.name, "pip-player");
        assert_eq!(wins_focused_float[1].app.name, "polkit-dialog");
        assert!(wins_focused_float[1].focused);
    }

    #[test]
    fn overlapping_floating_windows_order_by_focus_history_and_focused_tiebreak() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        // Older floating window has a smaller address ID (`0x11`) than newer (`0x99`);
        // negative/missing focusHistoryID windows sort below valid non-negative history IDs.
        let clients_json = r#"[
          {
            "address": "0x10",
            "mapped": true,
            "hidden": false,
            "at": [0, 0],
            "size": [1920, 1080],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "tiled-focused",
            "initialClass": "tiled-focused",
            "title": "Tiled",
            "pid": 0,
            "floating": false,
            "focusHistoryID": 0
          },
          {
            "address": "0x11",
            "mapped": true,
            "hidden": false,
            "at": [100, 100],
            "size": [500, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "float-older",
            "initialClass": "float-older",
            "title": "Older Floating",
            "pid": 0,
            "floating": true,
            "focusHistoryID": 3
          },
          {
            "address": "0x99",
            "mapped": true,
            "hidden": false,
            "at": [100, 100],
            "size": [500, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "float-newer",
            "initialClass": "float-newer",
            "title": "Newer Floating",
            "pid": 0,
            "floating": true,
            "focusHistoryID": 1
          },
          {
            "address": "0x12",
            "mapped": true,
            "hidden": false,
            "at": [100, 100],
            "size": [500, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "float-never-focused",
            "initialClass": "float-never-focused",
            "title": "Negative History",
            "pid": 0,
            "floating": true,
            "focusHistoryID": -1
          },
          {
            "address": "0x13",
            "mapped": true,
            "hidden": false,
            "at": [100, 100],
            "size": [500, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "float-missing-history",
            "initialClass": "float-missing-history",
            "title": "Omitted History",
            "pid": 0,
            "floating": true
          },
          {
            "address": "0x14",
            "mapped": true,
            "hidden": false,
            "at": [100, 100],
            "size": [500, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "float-camel-alias",
            "initialClass": "float-camel-alias",
            "title": "CamelCase Alias History",
            "pid": 0,
            "floating": true,
            "focusHistoryId": 2
          }
        ]"#;
        let clients = parse_clients_json(clients_json).unwrap();
        assert_eq!(clients[4].focus_history_id, -1);
        assert_eq!(clients[5].focus_history_id, 2);

        // When tiled window (`0x10`) is active, unfocused floating windows sort by valid
        // focus_history_id ascending (1, 2, 3), then negative/omitted by id asc, then tiled.
        let (wins, _) = windows_from_clients(&clients, &mons, Some("0x10"), None);
        let names: Vec<&str> = wins.iter().map(|w| w.app.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "float-newer",
                "float-camel-alias",
                "float-older",
                "float-never-focused",
                "float-missing-history",
                "tiled-focused",
            ]
        );
        assert_eq!(
            crate::app_at_point_in_windows(&wins, Point { x: 200.0, y: 200.0 }).map(|a| a.name),
            Some("float-newer".to_string())
        );

        // When two windows tie on focus_history_id (both negative/omitted), `focused` breaks the tie
        // before `id` asc (`0x13` focused beats `0x12` unfocused despite larger id).
        let (tie_wins, _) = windows_from_clients(&clients[3..5], &mons, Some("0x13"), None);
        assert_eq!(tie_wins[0].app.name, "float-missing-history");
        assert!(tie_wins[0].focused);
        assert_eq!(tie_wins[1].app.name, "float-never-focused");
        assert!(!tie_wins[1].focused);

        // With active_address = None, omitted focusHistoryID (-1) is NOT spuriously marked focused.
        let (no_active, _) = windows_from_clients(&clients[3..5], &mons, None, None);
        assert!(no_active.iter().all(|w| !w.focused));
    }

    #[test]
    fn app_filter_preserves_match_rank_precedence_over_stacking_order() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let clients_json = r#"[
          {
            "address": "0x10",
            "mapped": true,
            "hidden": false,
            "at": [0, 0],
            "size": [1200, 800],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "code",
            "initialClass": "code",
            "title": "Exact Tiled",
            "pid": 0,
            "floating": false,
            "pinned": false,
            "focusHistoryID": 4
          },
          {
            "address": "0x15",
            "mapped": true,
            "hidden": false,
            "at": [50, 50],
            "size": [600, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "code",
            "initialClass": "code",
            "title": "Exact Floating",
            "pid": 0,
            "floating": true,
            "pinned": false,
            "focusHistoryID": 2
          },
          {
            "address": "0x20",
            "mapped": true,
            "hidden": false,
            "at": [100, 100],
            "size": [600, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "code-insiders",
            "initialClass": "code-insiders",
            "title": "WordPrefix Pinned Focused",
            "pid": 0,
            "floating": true,
            "pinned": true,
            "focusHistoryID": 0
          },
          {
            "address": "0x30",
            "mapped": true,
            "hidden": false,
            "at": [120, 120],
            "size": [600, 400],
            "workspace": { "id": 2, "name": "2" },
            "monitor": 1,
            "class": "mycode",
            "initialClass": "mycode",
            "title": "Substring Floating",
            "pid": 0,
            "floating": true,
            "pinned": false,
            "focusHistoryID": 1
          }
        ]"#;
        let clients = parse_clients_json(clients_json).unwrap();
        let (wins, _) = windows_from_clients(&clients, &mons, Some("0x20"), Some("code"));
        let titles: Vec<&str> = wins.iter().map(|w| w.title.as_str()).collect();
        // Exact matches come first (with floating ordered above tiled inside the Exact bucket),
        // followed by WordPrefix, then Substring — even though WordPrefix is pinned and focused.
        assert_eq!(
            titles,
            vec![
                "Exact Floating",
                "Exact Tiled",
                "WordPrefix Pinned Focused",
                "Substring Floating",
            ]
        );
    }

    #[test]
    fn foreground_focus_mode_focuses_off_workspace_window_and_uses_refreshed_bounds() {
        let initial_mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let initial_clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        let (initial_wins, _) = windows_from_clients(
            &initial_clients,
            &initial_mons,
            Some("0x55d6df410f00"),
            None,
        );
        let foot = initial_wins
            .iter()
            .find(|w| w.app.name == "foot")
            .unwrap()
            .clone();
        assert!(!foot.on_screen);

        let refreshed_bounds = Rect {
            x: 24.0,
            y: 52.0,
            width: 1872.0,
            height: 1004.0,
        };
        let mut post_mons = initial_mons.clone();
        post_mons[0].active_workspace = HyprWorkspaceRef {
            id: 1,
            name: "1".into(),
        };
        let mut post_wins = initial_wins.clone();
        for w in &mut post_wins {
            if w.id == foot.id {
                w.on_screen = true;
                w.focused = true;
                w.bounds = refreshed_bounds;
            } else {
                w.on_screen = false;
                w.focused = false;
            }
        }

        let events = std::cell::RefCell::new(Vec::<String>::new());
        let focused = std::cell::Cell::new(false);

        let plan = resolve_grim_capture_plan_with(
            &ScreenshotTarget::Window { window_id: foot.id },
            FocusMode::Foreground,
            || {
                events.borrow_mut().push("monitors".into());
                Ok(if focused.get() {
                    post_mons.clone()
                } else {
                    initial_mons.clone()
                })
            },
            || {
                events.borrow_mut().push("windows".into());
                Ok(if focused.get() {
                    post_wins.clone()
                } else {
                    initial_wins.clone()
                })
            },
            |id| {
                events.borrow_mut().push(format!("focus:{id}"));
                assert_eq!(id, foot.id);
                focused.set(true);
                Ok(post_wins.iter().find(|w| w.id == id).unwrap().clone())
            },
            || {
                events.borrow_mut().push("settle".into());
            },
        )
        .unwrap();

        assert_eq!(plan.output, None);
        assert_eq!(plan.region, Some(refreshed_bounds));
        assert_eq!(plan.logical_bounds, refreshed_bounds);
        assert_eq!(
            *events.borrow(),
            vec![
                "monitors".to_string(),
                "windows".to_string(),
                format!("focus:{}", foot.id),
                "settle".to_string(),
                "monitors".to_string(),
                "windows".to_string(),
            ]
        );
    }

    #[test]
    fn foreground_focus_mode_focuses_off_workspace_and_occluded_app_targets() {
        let initial_mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let initial_clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        let (initial_wins, _) = windows_from_clients(
            &initial_clients,
            &initial_mons,
            Some("0x55d6df410f00"),
            None,
        );
        let foot = initial_wins
            .iter()
            .find(|w| w.app.name == "foot")
            .unwrap()
            .clone();
        let chrome = initial_wins
            .iter()
            .find(|w| w.app.name == "google-chrome")
            .unwrap()
            .clone();
        assert!(!foot.on_screen);
        assert!(chrome.on_screen);

        // 1. Off-workspace App target focuses its window, switches workspace, and uses new bounds.
        let foot_post_bounds = Rect {
            x: 16.0,
            y: 40.0,
            width: 1888.0,
            height: 1024.0,
        };
        let mut foot_post_mons = initial_mons.clone();
        foot_post_mons[0].active_workspace = HyprWorkspaceRef {
            id: 1,
            name: "1".into(),
        };
        let mut foot_post_wins = initial_wins.clone();
        for w in &mut foot_post_wins {
            if w.id == foot.id {
                w.on_screen = true;
                w.focused = true;
                w.bounds = foot_post_bounds;
            } else {
                w.on_screen = false;
                w.focused = false;
            }
        }
        let focused_ids = std::cell::RefCell::new(Vec::<u32>::new());
        let settled = std::cell::Cell::new(0usize);
        let app_plan = resolve_grim_capture_plan_with(
            &ScreenshotTarget::App { app: "foot".into() },
            FocusMode::Foreground,
            || {
                Ok(if focused_ids.borrow().is_empty() {
                    initial_mons.clone()
                } else {
                    foot_post_mons.clone()
                })
            },
            || {
                Ok(if focused_ids.borrow().is_empty() {
                    initial_wins.clone()
                } else {
                    foot_post_wins.clone()
                })
            },
            |id| {
                focused_ids.borrow_mut().push(id);
                Ok(foot_post_wins.iter().find(|w| w.id == id).unwrap().clone())
            },
            || settled.set(settled.get() + 1),
        )
        .unwrap();
        assert_eq!(*focused_ids.borrow(), vec![foot.id]);
        assert_eq!(settled.get(), 1);
        assert_eq!(app_plan.region, Some(foot_post_bounds));
        assert_eq!(app_plan.logical_bounds, foot_post_bounds);

        // 2. On-screen but occluded App / Window targets still focus/raise and pick refreshed bounds.
        let chrome_raised_bounds = Rect {
            x: 0.0,
            y: 32.0,
            width: 1920.0,
            height: 1048.0,
        };
        let mut chrome_post_wins = initial_wins.clone();
        for w in &mut chrome_post_wins {
            if w.id == chrome.id {
                w.bounds = chrome_raised_bounds;
                w.focused = true;
                w.on_screen = true;
            }
        }
        for target in [
            ScreenshotTarget::App {
                app: "google-chrome".into(),
            },
            ScreenshotTarget::Window {
                window_id: chrome.id,
            },
        ] {
            let calls = std::cell::RefCell::new(Vec::<u32>::new());
            let plan = resolve_grim_capture_plan_with(
                &target,
                FocusMode::Foreground,
                || Ok(initial_mons.clone()),
                || {
                    Ok(if calls.borrow().is_empty() {
                        initial_wins.clone()
                    } else {
                        chrome_post_wins.clone()
                    })
                },
                |id| {
                    calls.borrow_mut().push(id);
                    Ok(chrome_post_wins
                        .iter()
                        .find(|w| w.id == id)
                        .unwrap()
                        .clone())
                },
                || {},
            )
            .unwrap();
            assert_eq!(*calls.borrow(), vec![chrome.id]);
            assert_eq!(plan.region, Some(chrome_raised_bounds));
            assert_eq!(plan.logical_bounds, chrome_raised_bounds);
        }
    }

    #[test]
    fn auto_and_background_focus_modes_never_focus_and_reject_off_workspace_windows() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        let (wins, _) = windows_from_clients(&clients, &mons, Some("0x55d6df410f00"), None);
        let foot = wins.iter().find(|w| w.app.name == "foot").unwrap();
        let chrome = wins.iter().find(|w| w.app.name == "google-chrome").unwrap();

        for mode in [FocusMode::Auto, FocusMode::Background] {
            // Off-workspace Window and App targets must fail with the existing BackendError + Next hint
            // and never invoke focus_window or settle.
            for target in [
                ScreenshotTarget::Window { window_id: foot.id },
                ScreenshotTarget::App { app: "foot".into() },
            ] {
                let mon_calls = std::cell::Cell::new(0usize);
                let win_calls = std::cell::Cell::new(0usize);
                let err = resolve_grim_capture_plan_with(
                    &target,
                    mode,
                    || {
                        mon_calls.set(mon_calls.get() + 1);
                        Ok(mons.clone())
                    },
                    || {
                        win_calls.set(win_calls.get() + 1);
                        Ok(wins.clone())
                    },
                    |_| panic!("focus_window must not be called in {mode:?}"),
                    || panic!("settle must not be called in {mode:?}"),
                )
                .unwrap_err();
                assert_eq!(err.code, ErrorCode::BackendError);
                assert!(err.message.contains("active Hyprland workspace"));
                assert!(
                    err.next
                        .as_deref()
                        .is_some_and(|n| n.contains("act(focus_window)"))
                );
                assert_eq!(mon_calls.get(), 1);
                assert_eq!(win_calls.get(), 1);
            }

            // On-screen Window and App targets succeed without focusing.
            for target in [
                ScreenshotTarget::Window {
                    window_id: chrome.id,
                },
                ScreenshotTarget::App {
                    app: "google-chrome".into(),
                },
            ] {
                let plan = resolve_grim_capture_plan_with(
                    &target,
                    mode,
                    || Ok(mons.clone()),
                    || Ok(wins.clone()),
                    |_| panic!("focus_window must not be called in {mode:?}"),
                    || panic!("settle must not be called in {mode:?}"),
                )
                .unwrap();
                assert_eq!(plan.region, Some(chrome.bounds));
            }
        }
    }

    #[test]
    fn display_and_region_targets_never_focus_in_any_focus_mode() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let targets = [
            ScreenshotTarget::Display { index: None },
            ScreenshotTarget::Display { index: Some(0) },
            ScreenshotTarget::Region {
                x: 10.0,
                y: 20.0,
                width: 400.0,
                height: 300.0,
                display: Some(0),
            },
        ];

        for mode in [
            FocusMode::Auto,
            FocusMode::Background,
            FocusMode::Foreground,
        ] {
            for target in &targets {
                let mon_calls = std::cell::Cell::new(0usize);
                let plan = resolve_grim_capture_plan_with(
                    target,
                    mode,
                    || {
                        mon_calls.set(mon_calls.get() + 1);
                        Ok(mons.clone())
                    },
                    || panic!("fetch_windows must not be called for {target:?}"),
                    |_| panic!("focus_window must not be called for {target:?} in {mode:?}"),
                    || panic!("settle must not be called for {target:?} in {mode:?}"),
                )
                .unwrap();
                assert_eq!(mon_calls.get(), 1);
                match target {
                    ScreenshotTarget::Display { .. } => {
                        assert_eq!(plan.output.as_deref(), Some("HEADLESS-1"));
                    }
                    ScreenshotTarget::Region { .. } => {
                        assert_eq!(plan.output, None);
                        assert!(plan.region.is_some());
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn foreground_focus_mode_short_circuits_on_lock_dpms_missing_target_and_focus_errors() {
        let mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        let (wins, _) = windows_from_clients(&clients, &mons, Some("0x55d6df410f00"), None);
        let foot = wins.iter().find(|w| w.app.name == "foot").unwrap();

        // 1. Locked monitor fails before fetching windows or focusing.
        let mut locked = mons.clone();
        locked[0].solitary_blocked_by.push("LOCK".into());
        let err = resolve_grim_capture_plan_with(
            &ScreenshotTarget::Window { window_id: foot.id },
            FocusMode::Foreground,
            || Ok(locked.clone()),
            || panic!("fetch_windows must not run when session is locked"),
            |_| panic!("focus_window must not run when session is locked"),
            || panic!("settle must not run when session is locked"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::ScreenLocked);

        // 2. All DPMS-off monitors fail before fetching windows or focusing.
        let mut asleep = mons.clone();
        asleep[0].dpms_status = false;
        let err = resolve_grim_capture_plan_with(
            &ScreenshotTarget::App { app: "foot".into() },
            FocusMode::Foreground,
            || Ok(asleep.clone()),
            || panic!("fetch_windows must not run when all displays have DPMS off"),
            |_| panic!("focus_window must not run when all displays have DPMS off"),
            || panic!("settle must not run when all displays have DPMS off"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);

        // 3. Missing window / app fails with NotFound before focusing.
        let err = resolve_grim_capture_plan_with(
            &ScreenshotTarget::Window { window_id: 999_999 },
            FocusMode::Foreground,
            || Ok(mons.clone()),
            || Ok(wins.clone()),
            |_| panic!("focus_window must not run for nonexistent window"),
            || panic!("settle must not run for nonexistent window"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);

        let err = resolve_grim_capture_plan_with(
            &ScreenshotTarget::App {
                app: "nonexistent-app".into(),
            },
            FocusMode::Foreground,
            || Ok(mons.clone()),
            || Ok(wins.clone()),
            |_| panic!("focus_window must not run for nonexistent app"),
            || panic!("settle must not run for nonexistent app"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);

        // 4. Focus error propagates immediately without settling or re-querying.
        let mon_calls = std::cell::Cell::new(0usize);
        let err = resolve_grim_capture_plan_with(
            &ScreenshotTarget::Window { window_id: foot.id },
            FocusMode::Foreground,
            || {
                mon_calls.set(mon_calls.get() + 1);
                Ok(mons.clone())
            },
            || Ok(wins.clone()),
            |_| Err(RpcError::new(ErrorCode::Timeout, "hyprctl focus timed out")),
            || panic!("settle must not run after focus error"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert_eq!(mon_calls.get(), 1);

        // 5. If window remains off-screen after focusing, post-focus planning still rejects cleanly.
        let err = resolve_grim_capture_plan_with(
            &ScreenshotTarget::Window { window_id: foot.id },
            FocusMode::Foreground,
            || Ok(mons.clone()),
            || Ok(wins.clone()),
            |_| Ok(foot.clone()),
            || {},
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("active Hyprland workspace"));
    }

    #[test]
    fn parses_cursor_pos_json_valid_negative_fractional_and_rejects_malformed() {
        assert_eq!(
            parse_cursor_pos_json(r#"{"x": 960, "y": 540}"#).unwrap(),
            Point { x: 960.0, y: 540.0 }
        );
        assert_eq!(
            parse_cursor_pos_json("{\n  \"x\": -1920,\n  \"y\": -42\n}\n").unwrap(),
            Point {
                x: -1920.0,
                y: -42.0
            }
        );
        assert_eq!(
            parse_cursor_pos_json(r#"{"x": 123.5, "y": 456.25, "extra": true}"#).unwrap(),
            Point {
                x: 123.5,
                y: 456.25
            }
        );

        for bad in [
            "",
            "{}",
            r#"{"x": 10}"#,
            r#"{"y": 20}"#,
            r#"{"x": "10", "y": 20}"#,
            "960, 540",
        ] {
            let err = parse_cursor_pos_json(bad).unwrap_err();
            assert_eq!(err.code, ErrorCode::BackendError, "input: {bad:?}");
        }
    }

    #[test]
    fn window_address_exists_in_clients_checks_mapped_case_insensitively() {
        let mut clients = parse_clients_json(SAMPLE_CLIENTS).unwrap();
        assert!(window_address_exists_in_clients(&clients, "0x55d6df410f00"));
        assert!(window_address_exists_in_clients(&clients, "0x55D6DF410F00"));
        assert!(!window_address_exists_in_clients(&clients, "0xdeadbeef"));
        assert!(!window_address_exists_in_clients(
            &clients,
            "not-an-address"
        ));

        // Unmapped client is treated as no longer existing.
        clients[1].mapped = false;
        assert!(!window_address_exists_in_clients(
            &clients,
            "0x55d6df410f00"
        ));
    }

    #[test]
    fn headless_output_create_polls_rejects_duplicates_and_rolls_back_on_missing_or_timeout() {
        let base_mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();
        let new_mon = HyprMonitor {
            id: 2,
            name: "AD-worker1".into(),
            make: None,
            model: None,
            description: None,
            width: 1920,
            height: 1080,
            x: 1920,
            y: 0,
            scale: 1.0,
            transform: 0,
            focused: false,
            dpms_status: true,
            disabled: false,
            active_workspace: HyprWorkspaceRef {
                id: 10,
                name: "10".into(),
            },
            solitary_blocked_by: vec![],
        };

        // 1. Succeeds when monitor appears on second poll after `output create headless`.
        let mut cmds = Vec::new();
        let mut poll_count = 0usize;
        let mut sleeps = 0usize;
        let created = create_headless_output_with(
            "AD-worker1",
            |args| {
                cmds.push(args.join(" "));
                Ok("ok\n".into())
            },
            || {
                poll_count += 1;
                if poll_count >= 3 {
                    let mut all = base_mons.clone();
                    all.push(new_mon.clone());
                    Ok(all)
                } else {
                    Ok(base_mons.clone())
                }
            },
            5,
            || sleeps += 1,
        )
        .unwrap();
        assert_eq!(created.name, "AD-worker1");
        assert_eq!(created.id, 2);
        assert_eq!(cmds, vec!["output create headless AD-worker1"]);
        assert_eq!(sleeps, 1);

        // 2. Rejects already-existing output name before invoking `hyprctl output create`.
        let mut dup_cmds = Vec::new();
        let dup_err = create_headless_output_with(
            "headless-1",
            |args| {
                dup_cmds.push(args.join(" "));
                Ok("ok\n".into())
            },
            || Ok(base_mons.clone()),
            3,
            || {},
        )
        .unwrap_err();
        assert_eq!(dup_err.code, ErrorCode::LeaseBusy);
        assert!(dup_cmds.is_empty());

        // 3. Rejects unsafe output names without invoking `hyprctl`.
        let bad_err = create_headless_output_with(
            "-bad;cmd",
            |_| panic!("hyprctl must not run for invalid output_name"),
            || Ok(base_mons.clone()),
            1,
            || {},
        )
        .unwrap_err();
        assert_eq!(bad_err.code, ErrorCode::InvalidInput);

        // 4. Rolls back with `output remove` if the created output never appears in `monitors -j`.
        let mut rollback_cmds = Vec::new();
        let miss_err = create_headless_output_with(
            "AD-ghost",
            |args| {
                rollback_cmds.push(args.join(" "));
                Ok("ok\n".into())
            },
            || Ok(base_mons.clone()),
            2,
            || {},
        )
        .unwrap_err();
        assert_eq!(miss_err.code, ErrorCode::BackendError);
        assert_eq!(
            rollback_cmds,
            vec!["output create headless AD-ghost", "output remove AD-ghost"]
        );

        // 5. Rolls back and propagates Timeout if a follow-up `monitors -j` poll times out.
        let mut to_cmds = Vec::new();
        let mut to_calls = 0usize;
        let to_err = create_headless_output_with(
            "AD-timeout",
            |args| {
                to_cmds.push(args.join(" "));
                Ok("ok\n".into())
            },
            || {
                to_calls += 1;
                if to_calls == 1 {
                    Ok(base_mons.clone())
                } else {
                    Err(RpcError::new(ErrorCode::Timeout, "hyprctl timed out"))
                }
            },
            3,
            || {},
        )
        .unwrap_err();
        assert_eq!(to_err.code, ErrorCode::Timeout);
        assert_eq!(
            to_cmds,
            vec![
                "output create headless AD-timeout",
                "output remove AD-timeout"
            ]
        );
    }

    #[test]
    fn headless_output_remove_is_idempotent_and_registry_cleans_up_on_drop() {
        let base_mons = parse_monitors_json(SAMPLE_MONITORS).unwrap();

        // 1. Normal `ok` reply succeeds.
        let mut cmds = Vec::new();
        remove_headless_output_with(
            "AD-w1",
            |args| {
                cmds.push(args.join(" "));
                Ok("ok\n".into())
            },
            || Ok(base_mons.clone()),
        )
        .unwrap();
        assert_eq!(cmds, vec!["output remove AD-w1"]);

        // 2. Missing output reply is treated as idempotent success.
        remove_headless_output_with(
            "AD-gone",
            |_| Ok("Output AD-gone not found\n".into()),
            || Ok(base_mons.clone()),
        )
        .unwrap();

        // 3. Non-ok error when output is already absent from `monitors -j` still succeeds.
        remove_headless_output_with(
            "AD-already-gone",
            |_| Err(RpcError::new(ErrorCode::BackendError, "generic error")),
            || Ok(base_mons.clone()),
        )
        .unwrap();

        // 4. Timeout propagates cleanly.
        let to_err = remove_headless_output_with(
            "AD-w1",
            |_| Err(RpcError::new(ErrorCode::Timeout, "timed out")),
            || Ok(base_mons.clone()),
        )
        .unwrap_err();
        assert_eq!(to_err.code, ErrorCode::Timeout);

        // 5. HyprlandOutputRegistry removes explicitly and cleans remaining entries on Drop.
        let removed = Arc::new(Mutex::new(Vec::<String>::new()));
        let removed_ref = Arc::clone(&removed);
        {
            let registry = HyprlandOutputRegistry::with_remover(Arc::new(move |name| {
                removed_ref.lock().unwrap().push(name.to_string());
                Ok(())
            }));
            registry.register("AD-one");
            registry.register("AD-two");
            registry.register("AD-three");
            assert_eq!(registry.len(), 3);
            assert!(registry.contains("AD-two"));

            registry.remove("AD-two").unwrap();
            assert!(!registry.contains("AD-two"));
            // Second remove is a no-op.
            registry.remove("AD-two").unwrap();
            assert_eq!(*removed.lock().unwrap(), vec!["AD-two".to_string()]);
        }
        let mut all_removed = removed.lock().unwrap().clone();
        all_removed.sort();
        assert_eq!(all_removed, vec!["AD-one", "AD-three", "AD-two"]);
    }

    #[test]
    fn isolated_output_queries_and_grim_plan_isolate_concurrent_sessions() {
        let monitors = vec![
            HyprMonitor {
                id: 0,
                name: "HEADLESS-1".into(),
                make: None,
                model: None,
                description: None,
                width: 1920,
                height: 1080,
                x: 0,
                y: 0,
                scale: 1.0,
                transform: 0,
                focused: false,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 1,
                    name: "1".into(),
                },
                solitary_blocked_by: vec![],
            },
            HyprMonitor {
                id: 10,
                name: "AD-workerA".into(),
                make: None,
                model: None,
                description: None,
                width: 1920,
                height: 1080,
                x: 1920,
                y: 0,
                scale: 1.0,
                transform: 0,
                focused: false,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 10,
                    name: "10".into(),
                },
                solitary_blocked_by: vec![],
            },
            HyprMonitor {
                id: 11,
                name: "AD-workerB".into(),
                make: None,
                model: None,
                description: None,
                width: 1920,
                height: 1080,
                x: 3840,
                y: 0,
                scale: 1.0,
                transform: 0,
                focused: true,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 11,
                    name: "11".into(),
                },
                solitary_blocked_by: vec![],
            },
        ];
        let clients = vec![
            HyprClient {
                address: "0xaaa1".into(),
                mapped: true,
                hidden: false,
                at: [1932, 38],
                size: [1896, 1030],
                workspace: HyprWorkspaceRef {
                    id: 10,
                    name: "10".into(),
                },
                monitor: 10,
                class: "google-chrome".into(),
                initial_class: "google-chrome".into(),
                title: "Worker A Browser".into(),
                pid: 0,
                floating: false,
                pinned: false,
                focus_history_id: 1,
            },
            HyprClient {
                address: "0xbbb1".into(),
                mapped: true,
                hidden: false,
                at: [3852, 38],
                size: [1896, 1030],
                workspace: HyprWorkspaceRef {
                    id: 11,
                    name: "11".into(),
                },
                monitor: 11,
                class: "google-chrome".into(),
                initial_class: "google-chrome".into(),
                title: "Worker B Browser".into(),
                pid: 0,
                floating: false,
                pinned: false,
                focus_history_id: 0,
            },
        ];
        let out_a = SessionOutput {
            name: "AD-workerA".into(),
            monitor_id: Some(10),
            display_index: Some(0),
            workspace_id: Some(10),
            workspace_name: Some("10".into()),
            bounds: Some(Rect {
                x: 1920.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
        };
        let out_b = SessionOutput {
            name: "AD-workerB".into(),
            monitor_id: Some(11),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: Some(Rect {
                x: 3840.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
        };

        // Displays are session-scoped (`index: 0, main: true`) with real global bounds.
        let disp_a = displays_from_monitors_for_output(&monitors, &out_a).unwrap();
        let disp_b = displays_from_monitors_for_output(&monitors, &out_b).unwrap();
        assert_eq!(disp_a.len(), 1);
        assert_eq!(disp_a[0].index, 0);
        assert!(disp_a[0].main);
        assert_eq!(disp_a[0].bounds.x, 1920.0);
        assert_eq!(disp_b[0].index, 0);
        assert_eq!(disp_b[0].bounds.x, 3840.0);

        // Even while global focus is on Worker B (`0xbbb1`), Worker A sees ONLY its own window
        // and `select_focused_window_on_output` selects Worker A's Chrome window.
        let (wins_a, _) =
            windows_from_clients_for_output(&clients, &monitors, &out_a, Some("0xbbb1"), None)
                .unwrap();
        let (wins_b, _) =
            windows_from_clients_for_output(&clients, &monitors, &out_b, Some("0xbbb1"), None)
                .unwrap();
        assert_eq!(wins_a.len(), 1);
        assert_eq!(wins_a[0].title, "Worker A Browser");
        assert_eq!(wins_a[0].display_index, Some(0));
        assert_eq!(
            select_focused_window_on_output(&wins_a)
                .as_ref()
                .map(|w| w.title.as_str()),
            Some("Worker A Browser")
        );
        assert_eq!(wins_b.len(), 1);
        assert_eq!(wins_b[0].title, "Worker B Browser");
        assert!(wins_b[0].focused);

        // `grim` capture plans stay strictly on each session's own output and reject sibling displays.
        let mon_a = resolve_session_monitor(&monitors, &out_a).unwrap().clone();
        let plan_a = plan_grim_capture(
            &ScreenshotTarget::Display { index: None },
            std::slice::from_ref(&mon_a),
            &wins_a,
        )
        .unwrap();
        assert_eq!(plan_a.output.as_deref(), Some("AD-workerA"));
        assert_eq!(plan_a.logical_bounds.x, 1920.0);

        let err_sibling = plan_grim_capture(
            &ScreenshotTarget::Display { index: Some(1) },
            std::slice::from_ref(&mon_a),
            &wins_a,
        )
        .unwrap_err();
        assert_eq!(err_sibling.code, ErrorCode::NotFound);

        // Removing AD-workerA never breaks AD-workerB's display index or bounds.
        let remaining_mons = vec![monitors[0].clone(), monitors[2].clone()];
        let disp_b_after = displays_from_monitors_for_output(&remaining_mons, &out_b).unwrap();
        assert_eq!(disp_b_after[0].index, 0);
        assert_eq!(disp_b_after[0].bounds.x, 3840.0);
        assert_eq!(
            displays_from_monitors_for_output(&remaining_mons, &out_a)
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );
    }

    #[test]
    fn workspace_exec_rule_quotes_safely_and_validates_inputs() {
        assert_eq!(shell_quote_posix("chromium"), "'chromium'");
        assert_eq!(
            shell_quote_posix("https://example.com/a'b$(id)"),
            "'https://example.com/a'\\''b$(id)'"
        );
        assert_eq!(
            build_workspace_exec_rule(10, "xdg-open", &["https://example.com/q?a=1&b=2"]),
            "[workspace 10 silent] 'xdg-open' 'https://example.com/q?a=1&b=2'"
        );

        let mut invoked = Vec::new();
        launch_on_workspace_with(10, "firefox", &["--new-window"], |args| {
            invoked.push(args.join(" "));
            Ok("ok\n".into())
        })
        .unwrap();
        assert_eq!(
            invoked,
            vec!["-- dispatch exec [workspace 10 silent] 'firefox' '--new-window'"]
        );

        assert_eq!(
            launch_on_workspace_with(0, "firefox", &[], |_| Ok("ok".into()))
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            launch_on_workspace_with(10, "   ", &[], |_| Ok("ok".into()))
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn focus_and_move_window_on_output_return_session_scoped_display_index() {
        let monitors = vec![
            HyprMonitor {
                id: 0,
                name: "HEADLESS-1".into(),
                make: None,
                model: None,
                description: None,
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale: 1.0,
                transform: 0,
                focused: true,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 1,
                    name: "1".into(),
                },
                solitary_blocked_by: vec![],
            },
            HyprMonitor {
                id: 2,
                name: "AD-worker-b".into(),
                make: None,
                model: None,
                description: None,
                x: 3840,
                y: 0,
                width: 1920,
                height: 1080,
                scale: 1.0,
                transform: 0,
                focused: false,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 11,
                    name: "11".into(),
                },
                solitary_blocked_by: vec![],
            },
        ];
        let clients = vec![
            HyprClient {
                address: "0xaaa1".into(),
                mapped: true,
                hidden: false,
                at: [10, 10],
                size: [800, 600],
                workspace: HyprWorkspaceRef {
                    id: 1,
                    name: "1".into(),
                },
                floating: false,
                pinned: false,
                focus_history_id: 1,
                monitor: 0,
                class: "chromium".into(),
                initial_class: "chromium".into(),
                title: "Main Chromium".into(),
                pid: 1001,
            },
            HyprClient {
                address: "0xbbb2".into(),
                mapped: true,
                hidden: false,
                at: [3850, 20],
                size: [1000, 700],
                workspace: HyprWorkspaceRef {
                    id: 11,
                    name: "11".into(),
                },
                floating: false,
                pinned: false,
                focus_history_id: 0,
                monitor: 2,
                class: "chromium".into(),
                initial_class: "chromium".into(),
                title: "Worker B Chromium".into(),
                pid: 2002,
            },
        ];
        let out_b = SessionOutput {
            name: "AD-worker-b".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: Some(Rect {
                x: 3840.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
        };

        let wid_a = window_id_from_address("0xaaa1");
        let wid_b = window_id_from_address("0xbbb2");

        // Sanity check: global query reports display_index = Some(1) for monitor index 1.
        let (global_wins, _) = windows_from_clients(&clients, &monitors, Some("0xbbb2"), None);
        assert_eq!(
            global_wins
                .iter()
                .find(|w| w.id == wid_b)
                .unwrap()
                .display_index,
            Some(1)
        );

        let query_out_b = || {
            windows_from_clients_for_output(&clients, &monitors, &out_b, Some("0xbbb2"), None)
                .map(|(wins, _)| wins)
        };
        let query_out_b_state = || {
            let (wins, _) =
                windows_from_clients_for_output(&clients, &monitors, &out_b, Some("0xbbb2"), None)?;
            let displays = displays_from_monitors_for_output(&monitors, &out_b)?;
            Ok((wins, displays[0].bounds))
        };

        // Focus rejects sibling window and returns display_index: Some(0) for own window.
        let err = focus_window_on_output_with(wid_a, &out_b, query_out_b, |_| Ok(())).unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);

        let focused = focus_window_on_output_with(wid_b, &out_b, query_out_b, |wid| {
            assert_eq!(wid, wid_b);
            Ok(())
        })
        .unwrap();
        assert_eq!(focused.id, wid_b);
        assert_eq!(focused.display_index, Some(0));

        // Move rejects sibling window and returns display_index: Some(0) for own window.
        let err = move_window_on_output_with(
            wid_a,
            &out_b,
            Some(Point { x: 3900.0, y: 50.0 }),
            None,
            query_out_b_state,
            |_, _, _| panic!("dispatch must not run for sibling window"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);

        let (moved, used_bg) = move_window_on_output_with(
            wid_b,
            &out_b,
            Some(Point { x: 3900.0, y: 50.0 }),
            Some((900.0, 600.0)),
            query_out_b_state,
            |wid, pos, sz| {
                assert_eq!(wid, wid_b);
                assert_eq!(pos, Some(Point { x: 3900.0, y: 50.0 }));
                assert_eq!(sz, Some((900.0, 600.0)));
                Ok(())
            },
        )
        .unwrap();
        assert!(!used_bg);
        assert_eq!(moved.id, wid_b);
        assert_eq!(moved.display_index, Some(0));
    }

    #[test]
    fn move_window_on_output_confines_position_and_target_center_to_output_bounds() {
        let monitors = vec![
            HyprMonitor {
                id: 0,
                name: "eDP-1".into(),
                make: None,
                model: None,
                description: None,
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale: 1.0,
                transform: 0,
                focused: true,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 1,
                    name: "1".into(),
                },
                solitary_blocked_by: vec![],
            },
            HyprMonitor {
                id: 2,
                name: "AD-worker-b".into(),
                make: None,
                model: None,
                description: None,
                x: 3840,
                y: 0,
                width: 1920,
                height: 1080,
                scale: 1.0,
                transform: 0,
                focused: false,
                dpms_status: true,
                disabled: false,
                active_workspace: HyprWorkspaceRef {
                    id: 11,
                    name: "11".into(),
                },
                solitary_blocked_by: vec![],
            },
        ];
        let clients = vec![HyprClient {
            address: "0xbbb2".into(),
            mapped: true,
            hidden: false,
            at: [3850, 20],
            size: [1000, 700],
            workspace: HyprWorkspaceRef {
                id: 11,
                name: "11".into(),
            },
            floating: true,
            pinned: false,
            focus_history_id: 0,
            monitor: 2,
            class: "chromium".into(),
            initial_class: "chromium".into(),
            title: "Worker B Chromium".into(),
            pid: 2002,
        }];
        let out_b = SessionOutput {
            name: "AD-worker-b".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: Some(Rect {
                x: 3840.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
        };
        let wid_b = window_id_from_address("0xbbb2");
        let query_state = || {
            let (wins, _) =
                windows_from_clients_for_output(&clients, &monitors, &out_b, Some("0xbbb2"), None)?;
            let displays = displays_from_monitors_for_output(&monitors, &out_b)?;
            Ok((wins, displays[0].bounds))
        };

        // 1a. In-bounds move + resize succeeds and returns session-scoped WindowInfo.
        let mut dispatched = Vec::new();
        let (moved, used_bg) = move_window_on_output_with(
            wid_b,
            &out_b,
            Some(Point {
                x: 4000.0,
                y: 120.0,
            }),
            Some((1200.0, 800.0)),
            query_state,
            |wid, pos, sz| {
                dispatched.push((wid, pos, sz));
                Ok(())
            },
        )
        .unwrap();
        assert!(!used_bg);
        assert_eq!(moved.id, wid_b);
        assert_eq!(moved.display_index, Some(0));
        assert_eq!(
            dispatched,
            vec![(
                wid_b,
                Some(Point {
                    x: 4000.0,
                    y: 120.0
                }),
                Some((1200.0, 800.0))
            )]
        );

        // 1b. In-bounds rounding-edge coordinates clamp via confine_point_to_output_bounds before
        //     dispatch when the target window center remains inside output bounds.
        let mut clamped_dispatched = Vec::new();
        let (clamped_win, _) = move_window_on_output_with(
            wid_b,
            &out_b,
            Some(Point {
                x: 5759.6,
                y: 1079.5,
            }),
            Some((1.0, 1.0)),
            query_state,
            |wid, pos, sz| {
                clamped_dispatched.push((wid, pos, sz));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(clamped_win.display_index, Some(0));
        assert_eq!(
            clamped_dispatched,
            vec![(
                wid_b,
                Some(Point {
                    x: 5759.0,
                    y: 1079.0
                }),
                Some((1.0, 1.0))
            )]
        );

        // 2. Out-of-bounds positions (physical display, sibling output, exact max edge, non-finite)
        //    are rejected with InvalidInput + actionable bounds hint and zero dispatch calls.
        for bad_pos in [
            Point { x: 100.0, y: 100.0 },
            Point {
                x: 2500.0,
                y: 200.0,
            },
            Point {
                x: 5760.0,
                y: 100.0,
            },
            Point {
                x: 4000.0,
                y: 1080.0,
            },
            Point {
                x: f64::NAN,
                y: 100.0,
            },
        ] {
            let mut dispatch_calls = 0usize;
            let err = move_window_on_output_with(
                wid_b,
                &out_b,
                Some(bad_pos),
                None,
                query_state,
                |_, _, _| {
                    dispatch_calls += 1;
                    Ok(())
                },
            )
            .unwrap_err();
            assert_eq!(dispatch_calls, 0, "must not dispatch for {bad_pos:?}");
            assert_eq!(err.code, ErrorCode::InvalidInput, "pos: {bad_pos:?}");
            assert!(err.message.contains("AD-worker-b"));
            let next = err.next.as_deref().unwrap_or_default();
            assert!(next.contains("AD-worker-b"), "next: {next}");
            assert!(next.contains("[3840, 5760) x [0, 1080)"), "next: {next}");
        }

        // 3. Edge-straddling position+size (or move keeping current size, or rounding-edge center,
        //    or oversized resize-only) whose target window center spills outside output bounds is
        //    rejected with InvalidInput + actionable bounds hint and zero dispatch calls.
        for (pos, size, label) in [
            (
                Some(Point { x: 5500.0, y: 20.0 }),
                Some((800.0, 600.0)),
                "explicit position+size center past max_x",
            ),
            (
                Some(Point {
                    x: 4000.0,
                    y: 900.0,
                }),
                Some((600.0, 500.0)),
                "explicit position+size center past max_y",
            ),
            (
                Some(Point { x: 5500.0, y: 20.0 }),
                None,
                "position with current 1000px width spills center past max_x",
            ),
            (
                Some(Point { x: 5259.6, y: 20.0 }),
                Some((1000.0, 700.0)),
                "rounded dispatched x=5260 + 500 hits max_x=5760",
            ),
            (
                None,
                Some((4000.0, 700.0)),
                "resize-only pushes window center past max_x",
            ),
        ] {
            let mut dispatch_calls = 0usize;
            let err =
                move_window_on_output_with(wid_b, &out_b, pos, size, query_state, |_, _, _| {
                    dispatch_calls += 1;
                    Ok(())
                })
                .unwrap_err();
            assert_eq!(dispatch_calls, 0, "must not dispatch for {label}");
            assert_eq!(err.code, ErrorCode::InvalidInput, "case: {label}");
            assert!(err.message.contains("AD-worker-b"), "case: {label}");
            let next = err.next.as_deref().unwrap_or_default();
            assert!(next.contains("AD-worker-b"), "case: {label}, next: {next}");
            assert!(
                next.contains("[3840, 5760) x [0, 1080)"),
                "case: {label}, next: {next}"
            );
        }

        // 4. In-bounds resize-only (`position: None`) succeeds and returns display_index: Some(0).
        let mut resize_dispatched = Vec::new();
        let (resized, used_bg) = move_window_on_output_with(
            wid_b,
            &out_b,
            None,
            Some((1200.0, 800.0)),
            query_state,
            |wid, pos, sz| {
                resize_dispatched.push((wid, pos, sz));
                Ok(())
            },
        )
        .unwrap();
        assert!(!used_bg);
        assert_eq!(resized.id, wid_b);
        assert_eq!(resized.display_index, Some(0));
        assert_eq!(
            resize_dispatched,
            vec![(wid_b, None, Some((1200.0, 800.0)))]
        );

        // 5. Invalid non-positive / non-finite size and empty output bounds fail without dispatch.
        for bad_size in [(0.0, 600.0), (-100.0, 600.0), (f64::NAN, 600.0)] {
            let mut dispatch_calls = 0usize;
            let err = move_window_on_output_with(
                wid_b,
                &out_b,
                None,
                Some(bad_size),
                query_state,
                |_, _, _| {
                    dispatch_calls += 1;
                    Ok(())
                },
            )
            .unwrap_err();
            assert_eq!(dispatch_calls, 0);
            assert_eq!(err.code, ErrorCode::InvalidInput);
        }

        let mut empty_dispatch_calls = 0usize;
        let err = move_window_on_output_with(
            wid_b,
            &out_b,
            None,
            Some((800.0, 600.0)),
            || {
                let (wins, _) = windows_from_clients_for_output(
                    &clients,
                    &monitors,
                    &out_b,
                    Some("0xbbb2"),
                    None,
                )?;
                Ok((
                    wins,
                    Rect {
                        x: 3840.0,
                        y: 0.0,
                        width: 0.0,
                        height: 1080.0,
                    },
                ))
            },
            |_, _, _| {
                empty_dispatch_calls += 1;
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(empty_dispatch_calls, 0);
        assert_eq!(err.code, ErrorCode::BackendError);
    }

    #[test]
    fn confine_point_to_output_bounds_validates_bounds_and_clamps_rounding_edge() {
        let out = SessionOutput {
            name: "AD-worker-b".into(),
            monitor_id: Some(2),
            display_index: Some(0),
            workspace_id: Some(11),
            workspace_name: Some("11".into()),
            bounds: None,
        };
        let bounds = Rect {
            x: 1920.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };

        // Interior, origin, and max integer pixels pass unchanged.
        assert_eq!(
            confine_point_to_output_bounds("click", Point { x: 1920.0, y: 0.0 }, &out, bounds)
                .unwrap(),
            Point { x: 1920.0, y: 0.0 }
        );
        assert_eq!(
            confine_point_to_output_bounds(
                "click",
                Point {
                    x: 2500.0,
                    y: 540.0
                },
                &out,
                bounds
            )
            .unwrap(),
            Point {
                x: 2500.0,
                y: 540.0
            }
        );
        assert_eq!(
            confine_point_to_output_bounds(
                "click",
                Point {
                    x: 3839.0,
                    y: 1079.0
                },
                &out,
                bounds
            )
            .unwrap(),
            Point {
                x: 3839.0,
                y: 1079.0
            }
        );

        // In-bounds fractional edge coordinates clamp so `round()` never spills onto x=3840/y=1080.
        assert_eq!(
            confine_point_to_output_bounds(
                "click",
                Point {
                    x: 3839.6,
                    y: 1079.5
                },
                &out,
                bounds
            )
            .unwrap(),
            Point {
                x: 3839.0,
                y: 1079.0
            }
        );

        // Out-of-bounds and non-finite points fail with InvalidInput + actionable bounds hint.
        for bad in [
            Point { x: 500.0, y: 500.0 },
            Point {
                x: 1919.9,
                y: 500.0,
            },
            Point {
                x: 3840.0,
                y: 500.0,
            },
            Point { x: 2000.0, y: -0.1 },
            Point {
                x: 2000.0,
                y: 1080.0,
            },
            Point {
                x: f64::NAN,
                y: 500.0,
            },
            Point {
                x: 2000.0,
                y: f64::INFINITY,
            },
        ] {
            let err = confine_point_to_output_bounds("hover", bad, &out, bounds).unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidInput, "bad point: {bad:?}");
            assert!(err.message.contains("AD-worker-b"));
            assert!(err.message.contains("[1920, 3840) x [0, 1080)"));
            let next = err.next.as_deref().unwrap_or_default();
            assert!(next.contains("[1920, 3840) x [0, 1080)"));
            assert!(next.contains("AD-worker-b"));
        }

        // Empty monitor bounds fail with BackendError.
        let empty = Rect {
            x: 1920.0,
            y: 0.0,
            width: 0.0,
            height: 1080.0,
        };
        let err = confine_point_to_output_bounds("click", Point { x: 1920.0, y: 0.0 }, &out, empty)
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
    }

    #[test]
    fn identifies_orphaned_daemon_headless_outputs_and_preserves_physical_and_user_outputs() {
        // 1. Name pattern matches default_session_output_name outputs strictly.
        assert!(is_daemon_session_output_name(&default_session_output_name(
            "a1b2c3d4-e5f6-4789-abcd-ef0123456789"
        )));
        assert!(is_daemon_session_output_name(&default_session_output_name(
            "---"
        )));
        assert!(is_daemon_session_output_name("AD-a1b2c3d4"));
        assert!(is_daemon_session_output_name("AD-A1B2C3D4"));
        assert!(is_daemon_session_output_name("AD-session"));

        for non_daemon in [
            "HEADLESS-1",
            "eDP-1",
            "DP-1",
            "HDMI-A-1",
            "AD-",
            "AD-short",
            "AD-worker-1",
            "AD-123456789",
            "ad-a1b2c3d4",
            "AD-Session",
            "AD-a1b2c3d!",
        ] {
            assert!(
                !is_daemon_session_output_name(non_daemon),
                "unexpected match for {non_daemon:?}"
            );
        }

        // 2. Metadata confirmation via parsed `hyprctl monitors -j` payloads.
        let json = r#"[
          {
            "id": 0,
            "name": "eDP-1",
            "make": "BOE",
            "model": "0x0893",
            "description": "BOE 0x0893",
            "width": 2880,
            "height": 1800
          },
          {
            "id": 1,
            "name": "HEADLESS-1",
            "make": "",
            "model": "",
            "description": "",
            "width": 1920,
            "height": 1080
          },
          {
            "id": 2,
            "name": "AD-a1b2c3d4",
            "make": "",
            "model": "",
            "description": "",
            "width": 1920,
            "height": 1080
          },
          {
            "id": 3,
            "name": "AD-deadbeef",
            "make": "",
            "model": "",
            "description": "Headless output 3",
            "width": 1920,
            "height": 1080
          },
          {
            "id": 4,
            "name": "AD-session",
            "make": "Headless",
            "model": "Headless",
            "description": "Headless output AD-session",
            "width": 1920,
            "height": 1080
          },
          {
            "id": 5,
            "name": "AD-cafe1234",
            "make": "",
            "model": "",
            "description": "AD-cafe1234",
            "width": 1920,
            "height": 1080
          },
          {
            "id": 6,
            "name": "AD-11111111",
            "make": "Dell Inc.",
            "model": "DELL U2720Q",
            "description": "Dell Inc. DELL U2720Q #1234",
            "width": 3840,
            "height": 2160
          },
          {
            "id": 7,
            "name": "AD-22222222",
            "make": "",
            "model": "",
            "description": "Samsung Display",
            "width": 1920,
            "height": 1080
          },
          {
            "id": 8,
            "name": "AD-33333333",
            "width": 1920,
            "height": 1080
          },
          {
            "id": 9,
            "name": "AD-worker-1",
            "make": "",
            "model": "",
            "description": "Headless output 9",
            "width": 1920,
            "height": 1080
          }
        ]"#;
        let mons = parse_monitors_json(json).unwrap();
        let by_name = |name: &str| mons.iter().find(|m| m.name == name).unwrap();

        // Physical monitor and user-created headless outputs are never matched.
        assert!(!by_name("eDP-1").is_headless_output());
        assert!(!by_name("eDP-1").is_orphaned_daemon_headless_output());
        assert!(by_name("HEADLESS-1").is_headless_output());
        assert!(!by_name("HEADLESS-1").is_orphaned_daemon_headless_output());
        assert!(by_name("AD-worker-1").is_headless_output());
        assert!(!by_name("AD-worker-1").is_orphaned_daemon_headless_output());

        // Orphaned daemon AD-* headless outputs with confirmed metadata are matched.
        for orphan in ["AD-a1b2c3d4", "AD-deadbeef", "AD-session", "AD-cafe1234"] {
            assert!(
                by_name(orphan).is_headless_output(),
                "expected headless: {orphan}"
            );
            assert!(
                by_name(orphan).is_orphaned_daemon_headless_output(),
                "expected orphan match: {orphan}"
            );
        }

        // Physical EDID or missing metadata protects even AD-<8alnum>-named monitors.
        for protected in ["AD-11111111", "AD-22222222", "AD-33333333"] {
            assert!(
                !by_name(protected).is_headless_output(),
                "must not treat {protected} as headless"
            );
            assert!(
                !by_name(protected).is_orphaned_daemon_headless_output(),
                "must protect {protected}"
            );
        }
    }

    #[test]
    fn sweep_orphaned_headless_outputs_removes_only_orphaned_ad_outputs_and_is_non_fatal() {
        let json = r#"[
          {
            "id": 0,
            "name": "eDP-1",
            "make": "BOE",
            "model": "0x0893",
            "description": "BOE 0x0893"
          },
          {
            "id": 1,
            "name": "HEADLESS-1",
            "make": "",
            "model": "",
            "description": ""
          },
          {
            "id": 2,
            "name": "AD-a1b2c3d4",
            "make": "",
            "model": "",
            "description": ""
          },
          {
            "id": 3,
            "name": "AD-deadbeef",
            "make": "",
            "model": "",
            "description": "Headless output 3"
          },
          {
            "id": 4,
            "name": "AD-session",
            "make": "",
            "model": "",
            "description": ""
          },
          {
            "id": 5,
            "name": "AD-11111111",
            "make": "Dell Inc.",
            "model": "U2720Q",
            "description": "Dell Inc. U2720Q"
          }
        ]"#;
        let mons = parse_monitors_json(json).unwrap();

        // 1. Happy path removes only the 3 orphaned daemon headless outputs.
        let mut attempted = Vec::new();
        let removed = sweep_orphaned_headless_outputs_with(
            || Ok(mons.clone()),
            |name| {
                attempted.push(name.to_string());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(attempted, vec!["AD-a1b2c3d4", "AD-deadbeef", "AD-session"]);
        assert_eq!(removed, vec!["AD-a1b2c3d4", "AD-deadbeef", "AD-session"]);

        // 2. Individual removal errors are non-fatal and do not block remaining removals.
        let mut partial_attempted = Vec::new();
        let partial_removed = sweep_orphaned_headless_outputs_with(
            || Ok(mons.clone()),
            |name| {
                partial_attempted.push(name.to_string());
                if name == "AD-deadbeef" {
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        "hyprctl output remove failed",
                    ))
                } else {
                    Ok(())
                }
            },
        )
        .unwrap();
        assert_eq!(
            partial_attempted,
            vec!["AD-a1b2c3d4", "AD-deadbeef", "AD-session"]
        );
        assert_eq!(partial_removed, vec!["AD-a1b2c3d4", "AD-session"]);

        // 3. Timeout on removal stops remaining attempts immediately without failing the sweep.
        let mut timeout_attempted = Vec::new();
        let timeout_removed = sweep_orphaned_headless_outputs_with(
            || Ok(mons.clone()),
            |name| {
                timeout_attempted.push(name.to_string());
                if name == "AD-deadbeef" {
                    Err(RpcError::new(ErrorCode::Timeout, "hyprctl timed out"))
                } else {
                    Ok(())
                }
            },
        )
        .unwrap();
        assert_eq!(timeout_attempted, vec!["AD-a1b2c3d4", "AD-deadbeef"]);
        assert_eq!(timeout_removed, vec!["AD-a1b2c3d4"]);

        // 4. Monitor query failure propagates Err without attempting any removals.
        let err = sweep_orphaned_headless_outputs_with(
            || Err(RpcError::new(ErrorCode::BackendError, "hyprctl failed")),
            |_| panic!("remove_output must not run when monitor query fails"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
    }

    #[test]
    fn output_registry_snapshot_names_reflects_live_registrations() {
        let removed = Arc::new(Mutex::new(Vec::<String>::new()));
        let removed_clone = Arc::clone(&removed);
        let reg = HyprlandOutputRegistry::with_remover(Arc::new(move |name| {
            removed_clone.lock().unwrap().push(name.to_string());
            Ok(())
        }));

        assert!(reg.snapshot_names().is_empty());

        reg.register("AD-a1b2c3d4");
        reg.register("AD-deadbeef");
        let mut snap = reg.snapshot_names();
        assert_eq!(snap.len(), 2);
        assert!(snap.contains("AD-a1b2c3d4"));
        assert!(snap.contains("AD-deadbeef"));

        // Mutating the snapshot must not affect registry state.
        snap.remove("AD-a1b2c3d4");
        assert!(reg.contains("AD-a1b2c3d4"));

        reg.remove("AD-a1b2c3d4").unwrap();
        let after_remove = reg.snapshot_names();
        assert_eq!(after_remove.len(), 1);
        assert!(!after_remove.contains("AD-a1b2c3d4"));
        assert!(after_remove.contains("AD-deadbeef"));

        reg.remove_all();
        assert!(reg.snapshot_names().is_empty());
        assert_eq!(removed.lock().unwrap().len(), 2);
    }

    #[test]
    fn excluded_outputs_filter_monitors_and_displays_case_insensitively() {
        let json = r#"[
          {
            "id": 0,
            "name": "eDP-1",
            "width": 2880,
            "height": 1800,
            "x": 0,
            "y": 0,
            "scale": 2.0,
            "focused": false,
            "dpmsStatus": true,
            "disabled": false,
            "activeWorkspace": { "id": 1, "name": "1" }
          },
          {
            "id": 1,
            "name": "AD-a1b2c3d4",
            "width": 1920,
            "height": 1080,
            "x": 1440,
            "y": 0,
            "scale": 1.0,
            "focused": true,
            "dpmsStatus": true,
            "disabled": false,
            "activeWorkspace": { "id": 2, "name": "2" }
          },
          {
            "id": 2,
            "name": "HEADLESS-1",
            "width": 1920,
            "height": 1080,
            "x": 3360,
            "y": 0,
            "scale": 1.0,
            "focused": false,
            "dpmsStatus": true,
            "disabled": false,
            "activeWorkspace": { "id": 3, "name": "3" }
          }
        ]"#;
        let mons = parse_monitors_json(json).unwrap();
        let excluded = HashSet::from(["ad-A1B2C3D4".to_string()]);

        let visible = filter_excluded_monitors(&mons, &excluded);
        let names: Vec<&str> = visible.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["eDP-1", "HEADLESS-1"]);

        let displays = displays_from_monitors_excluding(&mons, &excluded);
        assert_eq!(displays.len(), 2);
        assert_eq!(displays[0].index, 0);
        assert_eq!(displays[0].id, 0);
        assert!(displays[0].main, "first visible display becomes main");
        assert_eq!(displays[1].index, 1);
        assert_eq!(displays[1].id, 2);
        assert!(!displays[1].main);
    }

    #[test]
    fn screen_state_excluding_preserves_lock_and_user_headless_without_masking_physical_dpms() {
        let excluded = HashSet::from(["ad-a1b2c3d4".to_string()]);

        // 1. Physical DPMS-off + active isolated output -> DisplayAsleep (not masked).
        let asleep_with_isolated = parse_monitors_json(
            r#"[
              { "id": 0, "name": "eDP-1", "dpmsStatus": false, "solitaryBlockedBy": [] },
              { "id": 1, "name": "AD-a1b2c3d4", "dpmsStatus": true, "solitaryBlockedBy": [] }
            ]"#,
        )
        .unwrap();
        assert_eq!(
            screen_state_from_monitors_excluding(&asleep_with_isolated, &excluded),
            ScreenState::DisplayAsleep
        );

        // 2. Physical DPMS-off + user-managed HEADLESS-1 awake + isolated awake -> Unlocked.
        let user_headless_awake = parse_monitors_json(
            r#"[
              { "id": 0, "name": "eDP-1", "dpmsStatus": false, "solitaryBlockedBy": [] },
              { "id": 1, "name": "HEADLESS-1", "dpmsStatus": true, "solitaryBlockedBy": [] },
              { "id": 2, "name": "AD-a1b2c3d4", "dpmsStatus": true, "solitaryBlockedBy": [] }
            ]"#,
        )
        .unwrap();
        assert_eq!(
            screen_state_from_monitors_excluding(&user_headless_awake, &excluded),
            ScreenState::Unlocked
        );

        // 3. Session lock reported only on an excluded isolated output -> still ScreenLocked.
        let locked_on_isolated = parse_monitors_json(
            r#"[
              { "id": 0, "name": "eDP-1", "dpmsStatus": false, "solitaryBlockedBy": [] },
              { "id": 1, "name": "AD-a1b2c3d4", "dpmsStatus": true, "solitaryBlockedBy": ["LOCK"] }
            ]"#,
        )
        .unwrap();
        assert_eq!(
            screen_state_from_monitors_excluding(&locked_on_isolated, &excluded),
            ScreenState::ScreenLocked
        );

        // 4. When no non-excluded monitors are present, falls back to evaluating all monitors.
        let only_isolated_awake = parse_monitors_json(
            r#"[
              { "id": 1, "name": "AD-a1b2c3d4", "dpmsStatus": true, "solitaryBlockedBy": [] }
            ]"#,
        )
        .unwrap();
        assert_eq!(
            screen_state_from_monitors_excluding(&only_isolated_awake, &excluded),
            ScreenState::Unlocked
        );
    }

    #[test]
    fn windows_from_clients_excluding_hides_isolated_windows_and_preserves_user_headless() {
        let mons = parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "eDP-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 1, "name": "1" }
              },
              {
                "id": 1,
                "name": "AD-a1b2c3d4",
                "width": 1920,
                "height": 1080,
                "x": 1920,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" }
              },
              {
                "id": 2,
                "name": "HEADLESS-1",
                "width": 1920,
                "height": 1080,
                "x": 3840,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" }
              }
            ]"#,
        )
        .unwrap();
        let clients = parse_clients_json(
            r#"[
              {
                "address": "0x11110001",
                "mapped": true,
                "hidden": false,
                "at": [10, 20],
                "size": [800, 600],
                "workspace": { "id": 1, "name": "1" },
                "monitor": 0,
                "class": "foot",
                "initialClass": "foot",
                "title": "Physical Terminal",
                "pid": 0,
                "focusHistoryID": 1
              },
              {
                "address": "0x22220002",
                "mapped": true,
                "hidden": false,
                "at": [1930, 20],
                "size": [1000, 700],
                "workspace": { "id": 2, "name": "2" },
                "monitor": 1,
                "class": "isolated-secret-app",
                "initialClass": "isolated-secret-app",
                "title": "Isolated Worker Window",
                "pid": 0,
                "focusHistoryID": 0
              },
              {
                "address": "0x33330003",
                "mapped": true,
                "hidden": false,
                "at": [3850, 20],
                "size": [900, 600],
                "workspace": { "id": 3, "name": "3" },
                "monitor": 2,
                "class": "firefox",
                "initialClass": "firefox",
                "title": "User Headless Browser",
                "pid": 0,
                "focusHistoryID": 2
              }
            ]"#,
        )
        .unwrap();
        let excluded = HashSet::from(["ad-A1B2C3D4".to_string()]);
        let iso_wid = window_id_from_address("0x22220002");

        // Globally focused isolated window is excluded from both windows and focused_window.
        let (wins, addr_map) =
            windows_from_clients_excluding(&clients, &mons, Some("0x22220002"), None, &excluded);
        assert_eq!(wins.len(), 2);
        assert!(!wins.iter().any(|w| w.id == iso_wid));
        assert!(!addr_map.contains_key(&iso_wid));
        assert!(wins.iter().all(|w| !w.focused));
        let phys = wins
            .iter()
            .find(|w| w.title == "Physical Terminal")
            .unwrap();
        let user_hl = wins
            .iter()
            .find(|w| w.title == "User Headless Browser")
            .unwrap();
        assert_eq!(phys.display_index, Some(0));
        assert_eq!(user_hl.display_index, Some(1));

        // App filter targeting an isolated app returns nothing.
        let (filtered, _) = windows_from_clients_excluding(
            &clients,
            &mons,
            Some("0x22220002"),
            Some("isolated-secret-app"),
            &excluded,
        );
        assert!(filtered.is_empty());

        // When the user-managed HEADLESS-1 window is focused, it is reported as focused.
        let (wins_hl_focused, _) =
            windows_from_clients_excluding(&clients, &mons, Some("0x33330003"), None, &excluded);
        let focused = wins_hl_focused.into_iter().find(|w| w.focused).unwrap();
        assert_eq!(focused.title, "User Headless Browser");
        assert_eq!(focused.display_index, Some(1));
    }

    #[test]
    fn capture_plan_excluding_blocks_isolated_outputs_windows_and_straddling_regions() {
        let mons = parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "eDP-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "focused": false,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 1, "name": "1" }
              },
              {
                "id": 1,
                "name": "HEADLESS-1",
                "width": 1920,
                "height": 1080,
                "x": 1920,
                "y": 0,
                "focused": false,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" }
              },
              {
                "id": 2,
                "name": "AD-a1b2c3d4",
                "width": 1920,
                "height": 1080,
                "x": 3840,
                "y": 0,
                "focused": true,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" }
              }
            ]"#,
        )
        .unwrap();
        let clients = parse_clients_json(
            r#"[
              {
                "address": "0x11110001",
                "mapped": true,
                "hidden": false,
                "at": [1950, 40],
                "size": [800, 600],
                "workspace": { "id": 2, "name": "2" },
                "monitor": 1,
                "class": "firefox",
                "initialClass": "firefox",
                "title": "Headless Window",
                "pid": 0,
                "focusHistoryID": 1
              },
              {
                "address": "0x22220002",
                "mapped": true,
                "hidden": false,
                "at": [3860, 40],
                "size": [800, 600],
                "workspace": { "id": 3, "name": "3" },
                "monitor": 2,
                "class": "secret-iso",
                "initialClass": "secret-iso",
                "title": "Isolated Window",
                "pid": 0,
                "focusHistoryID": 0
              }
            ]"#,
        )
        .unwrap();
        let excluded = HashSet::from(["ad-a1b2c3d4".to_string()]);
        let iso_wid = window_id_from_address("0x22220002");
        let (visible_wins, _) =
            windows_from_clients_excluding(&clients, &mons, Some("0x22220002"), None, &excluded);

        // Default display skips the focused isolated output and chooses eDP-1.
        let default_plan = resolve_grim_capture_plan_excluding_with(
            &ScreenshotTarget::Display { index: None },
            FocusMode::Auto,
            &excluded,
            || Ok(mons.clone()),
            || Ok(visible_wins.clone()),
            |_| panic!("display target must not focus"),
            || {},
        )
        .unwrap();
        assert_eq!(default_plan.output.as_deref(), Some("eDP-1"));

        // User-managed HEADLESS-1 remains capturable at display index 1.
        let headless_plan = plan_grim_capture_excluding(
            &ScreenshotTarget::Display { index: Some(1) },
            &mons,
            &visible_wins,
            &excluded,
        )
        .unwrap();
        assert_eq!(headless_plan.output.as_deref(), Some("HEADLESS-1"));

        // Isolated output index 2 is invisible (NotFound).
        let missing_disp = plan_grim_capture_excluding(
            &ScreenshotTarget::Display { index: Some(2) },
            &mons,
            &visible_wins,
            &excluded,
        )
        .unwrap_err();
        assert_eq!(missing_disp.code, ErrorCode::NotFound);

        // Isolated window/app targets fail with NotFound and never invoke focus in Foreground mode.
        for target in [
            ScreenshotTarget::Window { window_id: iso_wid },
            ScreenshotTarget::App {
                app: "secret-iso".into(),
            },
        ] {
            let err = resolve_grim_capture_plan_excluding_with(
                &target,
                FocusMode::Foreground,
                &excluded,
                || Ok(mons.clone()),
                || Ok(visible_wins.clone()),
                |_| panic!("must not focus isolated window for {target:?}"),
                || panic!("must not settle for {target:?}"),
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::NotFound);
        }

        // Region wholly on isolated output or straddling onto isolated output is rejected.
        for region in [
            ScreenshotTarget::Region {
                x: 4000.0,
                y: 100.0,
                width: 300.0,
                height: 200.0,
                display: None,
            },
            ScreenshotTarget::Region {
                x: 3700.0,
                y: 100.0,
                width: 300.0,
                height: 200.0,
                display: None,
            },
        ] {
            let err =
                plan_grim_capture_excluding(&region, &mons, &visible_wins, &excluded).unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidInput);
        }

        // Explicit display=1 clips the straddling region to HEADLESS-1 and succeeds.
        let clipped = plan_grim_capture_excluding(
            &ScreenshotTarget::Region {
                x: 3700.0,
                y: 100.0,
                width: 300.0,
                height: 200.0,
                display: Some(1),
            },
            &mons,
            &visible_wins,
            &excluded,
        )
        .unwrap();
        assert_eq!(
            clipped.region,
            Some(Rect {
                x: 3700.0,
                y: 100.0,
                width: 140.0,
                height: 200.0,
            })
        );

        // Physical DPMS-off + awake isolated output fails fast (does not capture isolated output).
        let asleep_mons = parse_monitors_json(
            r#"[
              { "id": 0, "name": "eDP-1", "width": 1920, "height": 1080, "dpmsStatus": false },
              { "id": 1, "name": "AD-a1b2c3d4", "width": 1920, "height": 1080, "dpmsStatus": true }
            ]"#,
        )
        .unwrap();
        let dpms_err = resolve_grim_capture_plan_excluding_with(
            &ScreenshotTarget::Display { index: None },
            FocusMode::Auto,
            &excluded,
            || Ok(asleep_mons.clone()),
            || Ok(Vec::new()),
            |_| panic!("must not focus when DPMS off"),
            || {},
        )
        .unwrap_err();
        assert_eq!(dpms_err.code, ErrorCode::BackendError);

        // Session lock on an excluded isolated output still returns ScreenLocked.
        let locked_mons = parse_monitors_json(
            r#"[
              { "id": 0, "name": "eDP-1", "width": 1920, "height": 1080, "dpmsStatus": true },
              {
                "id": 1,
                "name": "AD-a1b2c3d4",
                "width": 1920,
                "height": 1080,
                "dpmsStatus": true,
                "solitaryBlockedBy": ["LOCK"]
              }
            ]"#,
        )
        .unwrap();
        let lock_err = resolve_grim_capture_plan_excluding_with(
            &ScreenshotTarget::Display { index: None },
            FocusMode::Auto,
            &excluded,
            || Ok(locked_mons.clone()),
            || Ok(Vec::new()),
            |_| panic!("must not focus when session locked"),
            || {},
        )
        .unwrap_err();
        assert_eq!(lock_err.code, ErrorCode::ScreenLocked);

        // Only excluded outputs present -> BackendError.
        let only_iso = parse_monitors_json(
            r#"[{ "id": 1, "name": "AD-a1b2c3d4", "width": 1920, "height": 1080, "dpmsStatus": true }]"#,
        )
        .unwrap();
        let only_iso_err = plan_grim_capture_excluding(
            &ScreenshotTarget::Display { index: None },
            &only_iso,
            &[],
            &excluded,
        )
        .unwrap_err();
        assert_eq!(only_iso_err.code, ErrorCode::BackendError);
    }

    #[test]
    fn focus_and_move_window_excluding_reject_isolated_windows_before_dispatch() {
        let mons = parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "HEADLESS-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 1, "name": "1" }
              },
              {
                "id": 1,
                "name": "AD-a1b2c3d4",
                "width": 1920,
                "height": 1080,
                "x": 1920,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" }
              }
            ]"#,
        )
        .unwrap();
        let clients = parse_clients_json(
            r#"[
              {
                "address": "0xaaaa0001",
                "mapped": true,
                "hidden": false,
                "at": [50, 60],
                "size": [800, 600],
                "workspace": { "id": 1, "name": "1" },
                "monitor": 0,
                "class": "foot",
                "initialClass": "foot",
                "title": "User Headless Terminal",
                "pid": 0,
                "focusHistoryID": 1
              },
              {
                "address": "0xbbbb0002",
                "mapped": true,
                "hidden": false,
                "at": [2000, 60],
                "size": [800, 600],
                "workspace": { "id": 2, "name": "2" },
                "monitor": 1,
                "class": "secret",
                "initialClass": "secret",
                "title": "Isolated Window",
                "pid": 0,
                "focusHistoryID": 0
              }
            ]"#,
        )
        .unwrap();
        let excluded = HashSet::from(["AD-a1b2c3d4".to_string()]);
        let visible_wid = window_id_from_address("0xaaaa0001");
        let isolated_wid = window_id_from_address("0xbbbb0002");
        let (visible_wins, _) =
            windows_from_clients_excluding(&clients, &mons, Some("0xbbbb0002"), None, &excluded);

        // Focusing an isolated window fails with NotFound + actionable next hint before dispatch.
        let focus_err = focus_window_excluding_with(
            isolated_wid,
            || Ok(visible_wins.clone()),
            |_| panic!("dispatch_focus must not run for an isolated window"),
        )
        .unwrap_err();
        assert_eq!(focus_err.code, ErrorCode::NotFound);
        assert!(
            focus_err
                .next
                .as_deref()
                .is_some_and(|n| n.contains("list_windows"))
        );

        // Focusing a visible user-managed HEADLESS-1 window dispatches and returns WindowInfo.
        let mut focused_ids = Vec::new();
        let focused = focus_window_excluding_with(
            visible_wid,
            || Ok(visible_wins.clone()),
            |wid| {
                focused_ids.push(wid);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(focused_ids, vec![visible_wid]);
        assert_eq!(focused.id, visible_wid);

        // Moving an isolated window fails with NotFound + actionable next hint before dispatch.
        let move_err = move_window_excluding_with(
            isolated_wid,
            Some(Point { x: 100.0, y: 100.0 }),
            None,
            FocusMode::Auto,
            &excluded,
            || Ok((visible_wins.clone(), mons.clone())),
            |_, _, _, _| panic!("dispatch_move must not run for an isolated window"),
        )
        .unwrap_err();
        assert_eq!(move_err.code, ErrorCode::NotFound);
        assert!(
            move_err
                .next
                .as_deref()
                .is_some_and(|n| n.contains("list_windows"))
        );

        // FocusMode::Background still fails fast with RequiresFocus before querying windows.
        let bg_err = move_window_excluding_with(
            visible_wid,
            Some(Point { x: 100.0, y: 100.0 }),
            None,
            FocusMode::Background,
            &excluded,
            || panic!("Background mode must reject before querying windows"),
            |_, _, _, _| panic!("Background mode must reject before dispatch"),
        )
        .unwrap_err();
        assert_eq!(bg_err.code, ErrorCode::RequiresFocus);

        // Moving a visible user-managed HEADLESS-1 window dispatches and returns updated info.
        let mut moved_calls = Vec::new();
        let (moved, used_bg) = move_window_excluding_with(
            visible_wid,
            Some(Point { x: 120.0, y: 140.0 }),
            Some((900.0, 700.0)),
            FocusMode::Auto,
            &excluded,
            || Ok((visible_wins.clone(), mons.clone())),
            |wid, pos, sz, fm| {
                moved_calls.push((wid, pos, sz, fm));
                Ok(())
            },
        )
        .unwrap();
        assert!(!used_bg);
        assert_eq!(moved.id, visible_wid);
        assert_eq!(
            moved_calls,
            vec![(
                visible_wid,
                Some(Point { x: 120.0, y: 140.0 }),
                Some((900.0, 700.0)),
                FocusMode::Auto
            )]
        );
    }

    #[test]
    fn reject_point_on_excluded_monitors_checks_raw_and_rounded_bounds_and_preserves_headless() {
        let mons = parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "eDP-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "scale": 1.0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 1, "name": "1" }
              },
              {
                "id": 1,
                "name": "HEADLESS-1",
                "width": 1920,
                "height": 1080,
                "x": 1920,
                "y": 0,
                "scale": 1.0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" }
              },
              {
                "id": 2,
                "name": "AD-a1b2c3d4",
                "width": 3840,
                "height": 2160,
                "x": 3840,
                "y": 0,
                "scale": 2.0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" }
              },
              {
                "id": 3,
                "name": "AD-vertical",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 1080,
                "scale": 1.0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 4, "name": "4" }
              }
            ]"#,
        )
        .unwrap();
        // Lowercase names verify case-insensitive matching against Hyprland monitor names.
        let excluded = HashSet::from(["ad-a1b2c3d4".to_string(), "ad-vertical".to_string()]);

        // Physical monitor and user-managed HEADLESS-1 points are allowed.
        for ok_pt in [
            Point { x: 0.0, y: 0.0 },
            Point {
                x: 1919.4,
                y: 1079.4,
            },
            Point {
                x: 2000.0,
                y: 500.0,
            },
            Point {
                x: 3839.4,
                y: 500.0,
            },
            Point {
                x: 5760.0,
                y: 500.0,
            },
        ] {
            assert_eq!(
                reject_point_on_excluded_monitors("click", ok_pt, &mons, &excluded).unwrap(),
                ok_pt,
                "point {ok_pt:?} should be allowed"
            );
        }

        // Raw logical points inside AD-a1b2c3d4 [3840, 5760) x [0, 1080), including right edge
        // whose rounded integer spills outside (5759.6 -> 5760), plus left/top rounding edges
        // (3839.5 -> 3840, 1079.5 -> 1080) are all rejected with InvalidInput + actionable next.
        for (bad_pt, expected_output) in [
            (Point { x: 3840.0, y: 0.0 }, "AD-a1b2c3d4"),
            (
                Point {
                    x: 4500.0,
                    y: 500.0,
                },
                "AD-a1b2c3d4",
            ),
            (
                Point {
                    x: 5759.6,
                    y: 500.0,
                },
                "AD-a1b2c3d4",
            ),
            (
                Point {
                    x: 3839.5,
                    y: 500.0,
                },
                "AD-a1b2c3d4",
            ),
            (
                Point {
                    x: 3839.6,
                    y: 500.0,
                },
                "AD-a1b2c3d4",
            ),
            (
                Point {
                    x: 500.0,
                    y: 1079.5,
                },
                "AD-vertical",
            ),
            (
                Point {
                    x: 500.0,
                    y: 1500.0,
                },
                "AD-vertical",
            ),
        ] {
            let err =
                reject_point_on_excluded_monitors("click", bad_pt, &mons, &excluded).unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidInput, "point {bad_pt:?}: {err}");
            assert!(
                err.message.contains(expected_output),
                "missing output {expected_output} in {}",
                err.message
            );
            assert!(
                err.next
                    .as_deref()
                    .is_some_and(|n| n.contains("list_windows(include_displays=true)")),
                "missing actionable next hint: {:?}",
                err.next
            );
        }

        // Non-finite coordinates are rejected cleanly.
        let nan_err = reject_point_on_excluded_monitors(
            "hover",
            Point {
                x: f64::NAN,
                y: 10.0,
            },
            &mons,
            &excluded,
        )
        .unwrap_err();
        assert_eq!(nan_err.code, ErrorCode::InvalidInput);
        assert!(nan_err.next.is_some());

        // Empty excluded set is a zero-overhead pass-through.
        let pt_on_ad = Point {
            x: 4000.0,
            y: 500.0,
        };
        assert_eq!(
            reject_point_on_excluded_monitors("click", pt_on_ad, &mons, &HashSet::new()).unwrap(),
            pt_on_ad
        );
        assert_eq!(
            reject_point_on_excluded_outputs("click", pt_on_ad, &HashSet::new()).unwrap(),
            pt_on_ad
        );
    }

    #[test]
    fn move_window_excluding_rejects_destination_position_and_center_on_isolated_outputs() {
        let mons = parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "eDP-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 1, "name": "1" }
              },
              {
                "id": 1,
                "name": "HEADLESS-1",
                "width": 1920,
                "height": 1080,
                "x": 1920,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" }
              },
              {
                "id": 2,
                "name": "AD-a1b2c3d4",
                "width": 1920,
                "height": 1080,
                "x": 3840,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" }
              }
            ]"#,
        )
        .unwrap();
        let clients = parse_clients_json(
            r#"[
              {
                "address": "0xaaaa0001",
                "mapped": true,
                "hidden": false,
                "at": [100, 100],
                "size": [800, 600],
                "workspace": { "id": 1, "name": "1" },
                "monitor": 0,
                "class": "foot",
                "initialClass": "foot",
                "title": "Primary Terminal",
                "pid": 0,
                "focusHistoryID": 0
              }
            ]"#,
        )
        .unwrap();
        let excluded = HashSet::from(["ad-a1b2c3d4".to_string()]);
        let visible_wid = window_id_from_address("0xaaaa0001");
        let (visible_wins, _) =
            windows_from_clients_excluding(&clients, &mons, Some("0xaaaa0001"), None, &excluded);

        let bad_moves = [
            (
                "raw position inside isolated output",
                Some(Point {
                    x: 3900.0,
                    y: 100.0,
                }),
                None,
            ),
            (
                "rounded position spilling into isolated output",
                Some(Point {
                    x: 3839.5,
                    y: 100.0,
                }),
                Some((100.0, 100.0)),
            ),
            (
                "position on HEADLESS-1 but logical center lands on isolated output",
                Some(Point {
                    x: 3500.0,
                    y: 100.0,
                }),
                None,
            ),
            (
                "logical center 3839.5 rounds to 3840 inside isolated output",
                Some(Point {
                    x: 3440.0,
                    y: 100.0,
                }),
                Some((799.0, 600.0)),
            ),
            (
                "dispatched integer position 3440 + width 800 puts center at 3840",
                Some(Point {
                    x: 3439.6,
                    y: 100.0,
                }),
                Some((800.0, 600.0)),
            ),
            (
                "resize-only pushes window center onto isolated output",
                None,
                Some((7600.0, 600.0)),
            ),
            (
                "non-positive size rejected",
                Some(Point { x: 200.0, y: 200.0 }),
                Some((0.0, 600.0)),
            ),
        ];

        for (label, pos, size) in bad_moves {
            let err = move_window_excluding_with(
                visible_wid,
                pos,
                size,
                FocusMode::Auto,
                &excluded,
                || Ok((visible_wins.clone(), mons.clone())),
                |_, _, _, _| panic!("{label}: dispatch_move must not run"),
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidInput, "{label}: {err}");
            assert!(
                err.next
                    .as_deref()
                    .is_some_and(|n| n.contains("list_windows(include_displays=true)")),
                "{label}: missing actionable next hint: {:?}",
                err.next
            );
        }

        // Moving onto user-managed HEADLESS-1 (outside AD-a1b2c3d4) succeeds and dispatches.
        let mut dispatched = Vec::new();
        let (moved, used_bg) = move_window_excluding_with(
            visible_wid,
            Some(Point {
                x: 2000.0,
                y: 120.0,
            }),
            Some((800.0, 600.0)),
            FocusMode::Auto,
            &excluded,
            || Ok((visible_wins.clone(), mons.clone())),
            |wid, pos, sz, fm| {
                dispatched.push((wid, pos, sz, fm));
                Ok(())
            },
        )
        .unwrap();
        assert!(!used_bg);
        assert_eq!(moved.id, visible_wid);
        assert_eq!(
            dispatched,
            vec![(
                visible_wid,
                Some(Point {
                    x: 2000.0,
                    y: 120.0
                }),
                Some((800.0, 600.0)),
                FocusMode::Auto
            )]
        );
    }

    #[test]
    fn active_window_excluded_output_detects_isolated_focus_and_preserves_non_isolated() {
        let mons = parse_monitors_json(
            r#"[
              {
                "id": 0,
                "name": "eDP-1",
                "width": 1920,
                "height": 1080,
                "x": 0,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 1, "name": "1" }
              },
              {
                "id": 1,
                "name": "HEADLESS-1",
                "width": 1920,
                "height": 1080,
                "x": 1920,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" }
              },
              {
                "id": 2,
                "name": "AD-a1b2c3d4",
                "width": 1920,
                "height": 1080,
                "x": 3840,
                "y": 0,
                "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" }
              }
            ]"#,
        )
        .unwrap();
        let clients = parse_clients_json(
            r#"[
              {
                "address": "0x11110001",
                "mapped": true,
                "hidden": false,
                "at": [10, 10],
                "size": [800, 600],
                "workspace": { "id": 1, "name": "1" },
                "monitor": 0,
                "class": "foot",
                "initialClass": "foot",
                "title": "Physical Terminal",
                "pid": 0
              },
              {
                "address": "0x22220002",
                "mapped": true,
                "hidden": false,
                "at": [2000, 10],
                "size": [800, 600],
                "workspace": { "id": 2, "name": "2" },
                "monitor": 1,
                "class": "firefox",
                "initialClass": "firefox",
                "title": "User Headless Browser",
                "pid": 0
              },
              {
                "address": "0x33330003",
                "mapped": true,
                "hidden": false,
                "at": [3900, 10],
                "size": [800, 600],
                "workspace": { "id": 3, "name": "3" },
                "monitor": 2,
                "class": "secret",
                "initialClass": "secret",
                "title": "Isolated Window",
                "pid": 0
              }
            ]"#,
        )
        .unwrap();
        let excluded = HashSet::from(["ad-a1b2c3d4".to_string()]);

        // 1. Empty excluded set is a zero-overhead no-op (no hyprctl queries called).
        assert_eq!(
            active_window_excluded_output_with(
                &HashSet::new(),
                || panic!("empty excluded_outputs must not query activewindow"),
                || panic!("empty excluded_outputs must not query monitors"),
                || panic!("empty excluded_outputs must not query clients"),
            )
            .unwrap(),
            None
        );

        // 2. activewindow JSON with monitor ID on AD-a1b2c3d4 detects excluded output directly
        //    without querying clients.
        assert_eq!(
            active_window_excluded_output_with(
                &excluded,
                || Ok(r#"{"address":"0x33330003","mapped":true,"monitor":2}"#.into()),
                || Ok(mons.clone()),
                || panic!("clients query not needed when activewindow includes monitor"),
            )
            .unwrap(),
            Some("AD-a1b2c3d4".into())
        );

        // 3. activewindow JSON without monitor ID falls back to clients lookup.
        assert_eq!(
            active_window_excluded_output_with(
                &excluded,
                || Ok(r#"{"address":"0x33330003"}"#.into()),
                || Ok(mons.clone()),
                || Ok(clients.clone()),
            )
            .unwrap(),
            Some("AD-a1b2c3d4".into())
        );

        // 4. Physical eDP-1 and user-managed HEADLESS-1 active windows are allowed.
        for (addr, mon_id) in [("0x11110001", 0), ("0x22220002", 1)] {
            assert_eq!(
                active_window_excluded_output_with(
                    &excluded,
                    || Ok(format!(
                        r#"{{"address":"{addr}","mapped":true,"monitor":{mon_id}}}"#
                    )),
                    || Ok(mons.clone()),
                    || panic!("clients query not needed"),
                )
                .unwrap(),
                None
            );
            assert_eq!(
                active_window_excluded_output_from_clients(&clients, &mons, Some(addr), &excluded),
                None
            );
        }

        // 5. Empty activewindow JSON ({}, e.g. empty workspace) returns None without querying monitors.
        assert_eq!(
            active_window_excluded_output_with(
                &excluded,
                || Ok("{}".into()),
                || panic!("empty activewindow should not query monitors"),
                || panic!("empty activewindow should not query clients"),
            )
            .unwrap(),
            None
        );

        // 6. Query failures and malformed activewindow payloads propagate (fail-closed) when
        //    excluded outputs are active.
        let err = active_window_excluded_output_with(
            &excluded,
            || Err(RpcError::new(ErrorCode::BackendError, "hyprctl failed")),
            || panic!("must fail immediately on activewindow error"),
            || panic!("must fail immediately on activewindow error"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);

        let parse_err = active_window_excluded_output_with(
            &excluded,
            || Ok("not valid json".into()),
            || panic!("must fail immediately on malformed activewindow JSON"),
            || panic!("must fail immediately on malformed activewindow JSON"),
        )
        .unwrap_err();
        assert_eq!(parse_err.code, ErrorCode::BackendError);
    }
}
