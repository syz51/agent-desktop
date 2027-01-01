use std::collections::BTreeMap;
use std::fmt::Write as _;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::rpc::{ErrorCode, RpcError};

/// Screenshot sizing bounds tailored for multimodal vision models:
/// 1568 px long edge and ~1.15 megapixels.
pub const MAX_SCREENSHOT_EDGE: u32 = 1568;
pub const MAX_SCREENSHOT_PIXELS: u64 = 1_150_000;
/// Default JPEG maximum width for LLM vision screenshots (keeps Retina captures compact and crisp
/// without triggering client offload double-trips).
pub const DEFAULT_JPEG_MAX_WIDTH: u32 = 1_280;
/// Default JPEG compression quality (1..=100) balancing sharp UI text with compact payload size.
pub const DEFAULT_JPEG_QUALITY: u8 = 74;

/// Compute scaled screenshot dimensions preserving aspect ratio within vision-model limits.
#[must_use]
pub fn fit_screenshot(width: u32, height: u32) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (1, 1);
    }
    let w = f64::from(width);
    let h = f64::from(height);
    let edge_scale = f64::from(MAX_SCREENSHOT_EDGE) / w.max(h);
    let pixel_scale = (MAX_SCREENSHOT_PIXELS as f64 / (w * h)).sqrt();
    let scale = 1.0_f64.min(edge_scale).min(pixel_scale);
    let out_w = (w * scale).round().max(1.0) as u32;
    let out_h = (h * scale).round().max(1.0) as u32;
    (out_w, out_h)
}

/// Compute scaled screenshot dimensions for `(width, height)` given `format` and optional `max_width`.
///
/// - `max_width == Some(0)`: uncapped full native resolution `(width, height)`.
/// - `max_width == Some(cap)`: caps width to `cap` pixels preserving aspect ratio (never upscales),
///   honored for both JPEG and PNG.
/// - `max_width == None` with [`ImageFormat::Jpeg`]: caps width to [`DEFAULT_JPEG_MAX_WIDTH`]
///   (`1280` px) while also respecting [`MAX_SCREENSHOT_EDGE`] and [`MAX_SCREENSHOT_PIXELS`] for
///   tall portrait displays.
/// - `max_width == None` with [`ImageFormat::Png`]: keeps the existing [`fit_screenshot`] cap
///   (`1568` px long edge / `1.15` MP) so default PNG captures and polled PNG streams stay bounded;
///   pass `max_width: Some(0)` for uncapped native resolution.
#[must_use]
pub fn fit_screenshot_for(
    width: u32,
    height: u32,
    format: ImageFormat,
    max_width: Option<u32>,
) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (1, 1);
    }
    match max_width {
        Some(0) => (width, height),
        Some(cap) => {
            if width <= cap {
                return (width, height);
            }
            let scale = f64::from(cap) / f64::from(width);
            let out_h = (f64::from(height) * scale).round().max(1.0) as u32;
            (cap, out_h)
        }
        None => match format {
            ImageFormat::Png => fit_screenshot(width, height),
            ImageFormat::Jpeg => {
                let w = f64::from(width);
                let h = f64::from(height);
                let width_scale = f64::from(DEFAULT_JPEG_MAX_WIDTH) / w;
                let edge_scale = f64::from(MAX_SCREENSHOT_EDGE) / w.max(h);
                let pixel_scale = (MAX_SCREENSHOT_PIXELS as f64 / (w * h)).sqrt();
                let scale = 1.0_f64.min(width_scale).min(edge_scale).min(pixel_scale);
                let out_w = (w * scale).round().max(1.0) as u32;
                let out_h = (h * scale).round().max(1.0) as u32;
                (out_w, out_h)
            }
        },
    }
}

/// Map a pixel coordinate in a captured image back to global display points.
pub fn screenshot_to_global(
    display_bounds: Rect,
    shot_w: u32,
    shot_h: u32,
    x: f64,
    y: f64,
) -> Result<Point, RpcError> {
    if display_bounds.is_empty() {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "screenshot bounds must be finite and non-empty",
        ));
    }
    if shot_w == 0 || shot_h == 0 {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "screenshot has zero dimensions",
        ));
    }
    let sw = f64::from(shot_w);
    let sh = f64::from(shot_h);
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 || x >= sw || y >= sh {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("({x}, {y}) is outside the {shot_w}x{shot_h} screenshot"),
            "Give coordinates within [0, width) x [0, height) of the screenshot, or use an @eN ref from snapshot.",
        ));
    }
    Ok(Point {
        x: display_bounds.x + (x * display_bounds.width) / sw,
        y: display_bounds.y + (y * display_bounds.height) / sh,
    })
}

/// Map a display-local coordinate `(x, y)` in logical display points within
/// `[0, display_bounds.width) x [0, display_bounds.height)` to global display points.
pub fn display_local_to_global(display_bounds: Rect, x: f64, y: f64) -> Result<Point, RpcError> {
    if display_bounds.is_empty() {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "display bounds must be finite and non-empty",
        ));
    }
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x >= display_bounds.width
        || y >= display_bounds.height
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!(
                "({x}, {y}) is outside display bounds {}x{}",
                display_bounds.width, display_bounds.height
            ),
            "Give display-local coordinates within [0, width) x [0, height) of the display, take a display screenshot first, or use an @eN ref from snapshot.",
        ));
    }
    Ok(Point {
        x: display_bounds.x + x,
        y: display_bounds.y + y,
    })
}

/// Computed target placement for [`ActionStep::MoveWindow`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveWindowPlan {
    pub position: Option<Point>,
    pub size: Option<(f64, f64)>,
    pub target_bounds: Rect,
    pub target_display: Option<u32>,
}

/// Compute target global window position and optional resize dimensions for
/// [`ActionStep::MoveWindow`] given current window bounds and active displays.
pub fn plan_move_window(
    win_bounds: Rect,
    displays: &[DisplayInfo],
    display: Option<u32>,
    x: Option<f64>,
    y: Option<f64>,
    width: Option<f64>,
    height: Option<f64>,
) -> Result<MoveWindowPlan, RpcError> {
    if x.is_some() != y.is_some() {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "move_window requires both x and y when specifying coordinates",
            "Provide both x and y, or omit both and pass display/width/height.",
        ));
    }
    if display.is_none() && x.is_none() && width.is_none() && height.is_none() {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "move_window requires display, x/y coordinates, or width/height",
            "Pass display (e.g. display: 1), x and y, and/or width and height.",
        ));
    }
    if let Some(vx) = x
        && !vx.is_finite()
    {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "move_window x must be finite",
        ));
    }
    if let Some(vy) = y
        && !vy.is_finite()
    {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "move_window y must be finite",
        ));
    }
    if let Some(vw) = width
        && (!vw.is_finite() || vw <= 0.0)
    {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "move_window width must be a positive finite number",
        ));
    }
    if let Some(vh) = height
        && (!vh.is_finite() || vh <= 0.0)
    {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "move_window height must be a positive finite number",
        ));
    }

    let cur_w = if win_bounds.width.is_finite() && win_bounds.width > 0.0 {
        win_bounds.width
    } else {
        800.0
    };
    let cur_h = if win_bounds.height.is_finite() && win_bounds.height > 0.0 {
        win_bounds.height
    } else {
        600.0
    };

    if let Some(idx) = display {
        let dst = displays.iter().find(|d| d.index == idx).ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("display {idx} not found ({} active)", displays.len()),
                "Call list_windows with include_displays=true to inspect active display indices.",
            )
        })?;
        if dst.bounds.is_empty() {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("display {idx} has empty bounds"),
            ));
        }

        let tw = width.unwrap_or_else(|| cur_w.min(dst.bounds.width).max(1.0));
        let th = height.unwrap_or_else(|| cur_h.min(dst.bounds.height).max(1.0));
        let resize_needed = width.is_some()
            || height.is_some()
            || (tw - cur_w).abs() > 0.5
            || (th - cur_h).abs() > 0.5;

        let (tx, ty) = if let (Some(lx), Some(ly)) = (x, y) {
            let pt = display_local_to_global(dst.bounds, lx, ly)?;
            (pt.x, pt.y)
        } else {
            let src = if win_bounds.is_finite() {
                displays
                    .iter()
                    .find(|d| d.bounds.contains(win_bounds.center()))
            } else {
                None
            };
            let (raw_x, raw_y) = match src {
                Some(s)
                    if !s.bounds.is_empty()
                        && win_bounds.x.is_finite()
                        && win_bounds.y.is_finite() =>
                {
                    (
                        dst.bounds.x + (win_bounds.x - s.bounds.x),
                        dst.bounds.y + (win_bounds.y - s.bounds.y),
                    )
                }
                _ => (
                    dst.bounds.x + (dst.bounds.width - tw) * 0.5,
                    dst.bounds.y + (dst.bounds.height - th) * 0.5,
                ),
            };
            let max_x = dst.bounds.x + (dst.bounds.width - tw).max(0.0);
            let max_y = dst.bounds.y + (dst.bounds.height - th).max(0.0);
            (
                raw_x.clamp(dst.bounds.x, max_x),
                raw_y.clamp(dst.bounds.y, max_y),
            )
        };

        let target_bounds = Rect {
            x: tx,
            y: ty,
            width: tw,
            height: th,
        };
        return Ok(MoveWindowPlan {
            position: Some(Point { x: tx, y: ty }),
            size: resize_needed.then_some((tw, th)),
            target_bounds,
            target_display: Some(dst.index),
        });
    }

    let tw = width.unwrap_or(cur_w);
    let th = height.unwrap_or(cur_h);
    let size = (width.is_some() || height.is_some()).then_some((tw, th));
    let position = match (x, y) {
        (Some(gx), Some(gy)) => Some(Point { x: gx, y: gy }),
        _ => None,
    };
    let bx = position.map_or(
        if win_bounds.x.is_finite() {
            win_bounds.x
        } else {
            0.0
        },
        |p| p.x,
    );
    let by = position.map_or(
        if win_bounds.y.is_finite() {
            win_bounds.y
        } else {
            0.0
        },
        |p| p.y,
    );
    let target_bounds = Rect {
        x: bx,
        y: by,
        width: tw,
        height: th,
    };
    let target_display = displays
        .iter()
        .find(|d| d.bounds.contains(target_bounds.center()))
        .map(|d| d.index);
    Ok(MoveWindowPlan {
        position,
        size,
        target_bounds,
        target_display,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
    }

    #[must_use]
    pub fn contains(&self, p: Point) -> bool {
        self.is_finite()
            && p.x.is_finite()
            && p.y.is_finite()
            && p.x >= self.x
            && p.y >= self.y
            && p.x < self.x + self.width
            && p.y < self.y + self.height
    }

    #[must_use]
    pub fn covers(&self, inner: Rect) -> bool {
        self.is_finite()
            && inner.is_finite()
            && self.x <= inner.x
            && self.y <= inner.y
            && self.x + self.width >= inner.x + inner.width
            && self.y + self.height >= inner.y + inner.height
    }

    #[must_use]
    pub fn intersects(&self, other: Rect) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.x < other.x + other.width
            && self.x + self.width > other.x
            && self.y < other.y + other.height
            && self.y + self.height > other.y
    }

    #[must_use]
    pub fn center(&self) -> Point {
        Point {
            x: self.x + self.width * 0.5,
            y: self.y + self.height * 0.5,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        !self.is_finite() || self.width <= 0.0 || self.height <= 0.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayInfo {
    pub index: u32,
    pub id: u32,
    pub main: bool,
    pub bounds: Rect,
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub scale: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppInfo {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default)]
    pub running: bool,
}

/// Specificity rank returned by [`AppInfo::match_rank`].
///
/// Higher variants represent tighter matches so lookup helpers such as `find_app` and
/// `list_windows` prefer exact matches over word-prefix matches and general substrings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AppMatchRank {
    /// Case-insensitive substring match against the app name or `.app` bundle stem.
    Substring = 1,
    /// Case-insensitive word-boundary prefix match against the app name or `.app` bundle stem
    /// (e.g. `"T3 Code"` matching `"T3 Code (Beta)"`).
    WordPrefix = 2,
    /// Exact case-insensitive match on app name, `.app` bundle stem, exact bundle ID,
    /// or explicit trailing-dot bundle ID prefix (e.g. `"com.apple."`).
    Exact = 3,
}

fn is_word_prefix(haystack: &str, needle: &str) -> bool {
    let Some(rest) = haystack.strip_prefix(needle) else {
        return false;
    };
    match rest.chars().next() {
        None => true,
        Some(next) => !next.is_alphanumeric(),
    }
}

impl AppInfo {
    #[must_use]
    pub fn canonical_key(&self) -> String {
        self.bundle_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.name)
            .to_ascii_lowercase()
    }

    /// Rank how closely this app matches a caller-supplied lookup query.
    ///
    /// Returns `None` for empty, whitespace-only, bare `.app`, or dot-only queries.
    /// Trailing-dot queries (e.g. `"com.apple."`) match `bundle_id` prefixes only.
    #[must_use]
    pub fn match_rank(&self, query: &str) -> Option<AppMatchRank> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return None;
        }
        if q.ends_with('.') {
            if q.trim_end_matches('.').is_empty() {
                return None;
            }
            return self
                .bundle_id
                .as_deref()
                .is_some_and(|bid| bid.to_lowercase().starts_with(&q))
                .then_some(AppMatchRank::Exact);
        }

        let q_no_ext = q.strip_suffix(".app").unwrap_or(&q).trim();
        if q_no_ext.is_empty() {
            return None;
        }

        let name_lc = self.name.to_lowercase();
        let stem_lc = self
            .path
            .as_deref()
            .and_then(|path| std::path::Path::new(path).file_stem())
            .and_then(|s| s.to_str())
            .map(str::to_lowercase);

        // 1. Exact match: name, bundle_id, or non-localized `.app` bundle stem.
        if name_lc == q || name_lc == q_no_ext {
            return Some(AppMatchRank::Exact);
        }
        if self
            .bundle_id
            .as_deref()
            .is_some_and(|bid| bid.to_lowercase() == q)
        {
            return Some(AppMatchRank::Exact);
        }
        if stem_lc.as_deref() == Some(q_no_ext) {
            return Some(AppMatchRank::Exact);
        }

        // 2. Word-boundary prefix match (e.g. "T3 Code" -> "T3 Code (Beta)").
        if is_word_prefix(&name_lc, q_no_ext)
            || stem_lc
                .as_deref()
                .is_some_and(|stem| is_word_prefix(stem, q_no_ext))
        {
            return Some(AppMatchRank::WordPrefix);
        }

        // 3. Case-insensitive substring match on name or `.app` bundle stem.
        if name_lc.contains(q_no_ext)
            || stem_lc
                .as_deref()
                .is_some_and(|stem| stem.contains(q_no_ext))
        {
            return Some(AppMatchRank::Substring);
        }

        None
    }

    /// Ergonomic lookup matching for `list_windows`, `find_app`, `snapshot(app=...)`, etc.
    ///
    /// Matches exact name, bundle ID, `.app` stem, trailing-dot bundle prefix,
    /// word-prefix, and case-insensitive substring while rejecting empty/whitespace queries.
    #[must_use]
    pub fn matches_query(&self, query: &str) -> bool {
        self.match_rank(query).is_some()
    }

    /// Strict policy/scope matching for `deny_apps`, `confirm_apps`, and `session_start(apps=...)`.
    ///
    /// Only matches exact app name, exact `.app` bundle stem, exact bundle ID, or an explicit
    /// trailing-dot bundle ID prefix (e.g. `"com.apple."`), avoiding unintended substring matches.
    #[must_use]
    pub fn matches_policy_rule(&self, rule: &str) -> bool {
        self.match_rank(rule) == Some(AppMatchRank::Exact)
    }
}

/// Filter and rank windows against an app query.
///
/// If any window matches with [`AppMatchRank::Exact`], only exact matches are returned
/// (preserving original z-order). Otherwise all matching windows are returned ordered by
/// specificity (`WordPrefix` before `Substring`), preserving original z-order within each rank.
#[must_use]
pub fn filter_windows_by_app(windows: Vec<WindowInfo>, query: &str) -> Vec<WindowInfo> {
    let mut ranked: Vec<(AppMatchRank, WindowInfo)> = windows
        .into_iter()
        .filter_map(|w| w.app.match_rank(query).map(|rank| (rank, w)))
        .collect();
    if ranked.iter().any(|(rank, _)| *rank == AppMatchRank::Exact) {
        ranked.retain(|(rank, _)| *rank == AppMatchRank::Exact);
    } else {
        ranked.sort_by(|(a, _), (b, _)| b.cmp(a));
    }
    ranked.into_iter().map(|(_, w)| w).collect()
}

/// Pick the best single window matching an app query, preferring higher [`AppMatchRank`],
/// normal `layer == 0` windows, and earlier z-order on ties.
#[must_use]
pub fn best_matching_window<'a>(windows: &'a [WindowInfo], query: &str) -> Option<&'a WindowInfo> {
    let mut best: Option<(AppMatchRank, bool, &'a WindowInfo)> = None;
    for w in windows {
        let Some(rank) = w.app.match_rank(query) else {
            continue;
        };
        let is_normal_layer = w.layer == 0;
        let better = match best {
            None => true,
            Some((best_rank, best_normal, _)) => (rank, is_normal_layer) > (best_rank, best_normal),
        };
        if better {
            best = Some((rank, is_normal_layer, w));
        }
    }
    best.map(|(_, _, w)| w)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub id: u32,
    pub title: String,
    pub app: AppInfo,
    pub bounds: Rect,
    pub layer: i32,
    pub alpha: f64,
    pub focused: bool,
    pub minimized: bool,
    pub on_screen: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_index: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusMode {
    /// Try zero-focus background AX/window capture first; fall back to brief focus-and-restore only when needed.
    #[default]
    Auto,
    /// Strictly never focus the app or warp the physical cursor; return `requires_focus` if HID focus is needed.
    Background,
    /// Explicitly activate and raise the target window before acting.
    Foreground,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreenState {
    Unlocked,
    DisplayAsleep,
    ScreenLocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionsStatus {
    pub accessibility: bool,
    pub screen_recording: bool,
}

impl PermissionsStatus {
    #[must_use]
    pub fn all_granted(&self) -> bool {
        self.accessibility && self.screen_recording
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyMode {
    /// Owner-first default: every app is controllable immediately with zero modal dialogs.
    #[default]
    Open,
    /// Require an explicit confirmation dialog for new sessions or listed apps.
    Confirm,
}

pub const DEFAULT_MOUSE_DEADBAND_PX: f64 = 16.0;

/// Opt-in configuration for the Chromium DevTools Protocol (CDP) browser fast lane.
///
/// Disabled by default (`enabled = false`). When enabled in `~/.config/agent-desktop/policy.toml`,
/// `BrowserFastLaneBackend` accelerates supported Chromium browsers (Helium, Google Chrome,
/// Brave, Arc, Chromium, Edge, Vivaldi) via loopback `DevToolsActivePort` or explicit loopback
/// endpoints while enforcing strict origin isolation, least-privilege CDP commands, default-on
/// secret redaction, and transparent fallback to OS Accessibility.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserFastLaneConfig {
    /// Opt-in master toggle for Chromium CDP acceleration (default: `false`).
    #[serde(default)]
    pub enabled: bool,
    /// Optional allowlist of browser app names or bundle IDs permitted to use CDP.
    /// Empty means all built-in supported Chromium browsers.
    #[serde(default)]
    pub browsers: Vec<String>,
    /// Optional explicit loopback CDP endpoints (`ws://` or `http://`) keyed by browser app name
    /// or bundle ID (e.g. `"Helium" = "http://127.0.0.1:9222"`).
    #[serde(default)]
    pub endpoints: BTreeMap<String, String>,
    /// Optional `http://`/`https://` origin allowlist (empty = all non-denied http/https origins).
    /// Supports exact origins (`"https://app.example.com"`), port wildcards
    /// (`"http://localhost:*"`), and subdomain wildcards (`"https://*.example.com"`).
    #[serde(default)]
    pub allow_origins: Vec<String>,
    /// Origin denylist that always refuses CDP attachment and falls back transparently to OS AX.
    #[serde(default)]
    pub deny_origins: Vec<String>,
    /// Redact password inputs, secret `autocomplete` tokens, and sensitive DOM fields over CDP.
    /// Defaults to `true`.
    #[serde(default = "default_true")]
    pub redact_secrets: bool,
    /// Allow CDP attachment on `file://` pages (default: `false`).
    #[serde(default)]
    pub allow_file_origins: bool,
}

impl Default for BrowserFastLaneConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            browsers: Vec::new(),
            endpoints: BTreeMap::new(),
            allow_origins: Vec::new(),
            deny_origins: Vec::new(),
            redact_secrets: true,
            allow_file_origins: false,
        }
    }
}

/// Validate that a configured CDP endpoint uses `ws://` or `http://` strictly on a loopback host
/// (`127.0.0.1`, `[::1]`, or `localhost`) with an explicit non-zero port and no credentials or
/// path traversal.
pub fn validate_cdp_endpoint(raw: &str) -> Result<(), RpcError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 512
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("invalid CDP endpoint {raw:?}"),
            "Use a loopback ws:// or http:// endpoint such as http://127.0.0.1:9222.",
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let rest = if lower.starts_with("ws://") {
        &trimmed[5..]
    } else if lower.starts_with("http://") {
        &trimmed[7..]
    } else {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("CDP endpoint {raw:?} must use ws:// or http://"),
            "Only local loopback ws:// or http:// CDP endpoints are allowed.",
        ));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.contains('@')
        || authority.contains('?')
        || authority.contains('#')
        || path.contains('?')
        || path.contains('#')
        || path.split('/').any(|seg| seg == "..")
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("CDP endpoint {raw:?} contains disallowed credentials, query, or traversal"),
            "Provide a clean loopback endpoint like http://127.0.0.1:9222 or ws://127.0.0.1:9222/devtools/browser/<id>.",
        ));
    }
    let (host, port_str) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after_open.split_once(']') else {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("CDP endpoint {raw:?} has malformed IPv6 authority"),
                "Use [::1]:<port> for IPv6 loopback CDP endpoints.",
            ));
        };
        let Some(port) = tail.strip_prefix(':') else {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("CDP endpoint {raw:?} must include an explicit port"),
                "Include an explicit port such as http://[::1]:9222.",
            ));
        };
        (format!("[{ipv6}]"), port)
    } else {
        let Some((h, p)) = authority.rsplit_once(':') else {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("CDP endpoint {raw:?} must include an explicit port"),
                "Include an explicit port such as http://127.0.0.1:9222.",
            ));
        };
        (h.to_string(), p)
    };
    let host_lc = host.to_ascii_lowercase();
    if !matches!(host_lc.as_str(), "127.0.0.1" | "localhost" | "[::1]") {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("CDP endpoint host {host:?} is not loopback"),
            "CDP fast lane strictly permits loopback hosts (127.0.0.1, localhost, [::1]) only.",
        ));
    }
    let port: u16 = port_str.parse().map_err(|_| {
        RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("CDP endpoint {raw:?} has invalid port {port_str:?}"),
            "Use a port between 1 and 65535.",
        )
    })?;
    if port == 0 {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("CDP endpoint {raw:?} port must be 1..=65535"),
            "Use a non-zero loopback port such as 9222.",
        ));
    }
    Ok(())
}

/// Validate an origin rule in `[browser].allow_origins` or `[browser].deny_origins`.
///
/// Accepts `http://` or `https://` with exact host or leading `*.domain.tld` subdomain wildcard
/// and optional `:port` (`1..=65535`) or `:*`.
pub fn validate_origin_pattern(raw: &str) -> Result<(), RpcError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 256
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("invalid browser origin pattern {raw:?}"),
            "Use http:// or https:// origins like \"https://github.com\" or \"https://*.example.com\".",
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let authority = if let Some(rest) = lower.strip_prefix("https://") {
        rest
    } else if let Some(rest) = lower.strip_prefix("http://") {
        rest
    } else {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("browser origin pattern {raw:?} must start with http:// or https://"),
            "Specify http:// or https:// origins only; internal browser schemes are always denied.",
        ));
    };
    if authority.is_empty()
        || authority.contains('/')
        || authority.contains('?')
        || authority.contains('#')
        || authority.contains('@')
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!(
                "browser origin pattern {raw:?} must contain only scheme, host, and optional port"
            ),
            "Omit paths, queries, fragments, and credentials (e.g. \"https://app.example.com\").",
        ));
    }
    let (host, port_opt) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after_open.split_once(']') else {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("browser origin pattern {raw:?} has malformed IPv6 host"),
                "Use [::1] with optional :port or :*.",
            ));
        };
        if ipv6.is_empty() || ipv6.contains('*') {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("browser origin pattern {raw:?} has invalid IPv6 host"),
                "Provide a valid IPv6 literal without wildcards.",
            ));
        }
        let port = if tail.is_empty() {
            None
        } else if let Some(p) = tail.strip_prefix(':') {
            Some(p)
        } else {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("browser origin pattern {raw:?} has unexpected characters after IPv6 host"),
                "Follow [::1] with nothing, :port, or :*.",
            ));
        };
        (format!("[{ipv6}]"), port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h.to_string(), Some(p))
    } else {
        (authority.to_string(), None)
    };

    if let Some(p) = port_opt
        && p != "*"
    {
        let parsed: u16 = p.parse().map_err(|_| {
            RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("browser origin pattern {raw:?} has invalid port {p:?}"),
                "Use a port 1..=65535 or :*.",
            )
        })?;
        if parsed == 0 {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("browser origin pattern {raw:?} port must be 1..=65535"),
                "Use a non-zero port or :*.",
            ));
        }
    }

    if host.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("browser origin pattern {raw:?} has empty host"),
            "Specify a host such as \"https://example.com\" or \"http://localhost:*\".",
        ));
    }
    if let Some(suffix) = host.strip_prefix("*.") {
        if suffix.is_empty()
            || suffix.contains('*')
            || !suffix.contains('.')
            || suffix.split('.').any(|lbl| lbl.is_empty())
        {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("browser origin pattern {raw:?} has invalid wildcard host"),
                "Wildcard hosts must look like \"*.example.com\" with at least two domain labels.",
            ));
        }
    } else if host.contains('*')
        || (!host.starts_with('[') && host.split('.').any(|l| l.is_empty()))
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("browser origin pattern {raw:?} has invalid host {host:?}"),
            "Use an exact host or a leading subdomain wildcard like \"*.example.com\".",
        ));
    }
    Ok(())
}

impl BrowserFastLaneConfig {
    pub fn validate(&self) -> Result<(), RpcError> {
        for (browser, endpoint) in &self.endpoints {
            if browser.trim().is_empty() {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    "browser.endpoints key must not be empty",
                    "Key browser endpoints by app name or bundle ID (e.g. \"Helium\").",
                ));
            }
            validate_cdp_endpoint(endpoint)?;
        }
        for origin in &self.allow_origins {
            validate_origin_pattern(origin)?;
        }
        for origin in &self.deny_origins {
            validate_origin_pattern(origin)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyConfig {
    #[serde(default)]
    pub mode: PolicyMode,
    /// Optional user-configured list of app names or bundle IDs to block. Empty by default.
    #[serde(default)]
    pub deny_apps: Vec<String>,
    /// Optional user-configured list of app names or bundle IDs that require a dialog. Empty by default.
    #[serde(default)]
    pub confirm_apps: Vec<String>,
    /// Optional password-field masking in AX snapshots (`AXSecureTextField`). False by default.
    #[serde(default)]
    pub redact_passwords: bool,
    /// Show the subtle floating `Double-Esc or Stop` status pill while an agent holds an active
    /// control lease. True by default.
    #[serde(default = "default_true")]
    pub overlay: bool,
    /// Pause active HID control when the human moves the physical mouse past `mouse_deadband_px`
    /// or clicks/types physically (without releasing the lease). True by default.
    #[serde(default = "default_true")]
    pub yield_on_mouse_move: bool,
    /// Euclidean cursor displacement (in display points/px) required for physical mouse movement
    /// to trigger yield-pause. Defaults to `16.0`.
    #[serde(default = "default_mouse_deadband_px")]
    pub mouse_deadband_px: f64,
    /// Opt-in Chromium CDP browser fast lane settings (`enabled = false` by default).
    #[serde(default)]
    pub browser: BrowserFastLaneConfig,
}

fn default_true() -> bool {
    true
}

fn default_mouse_deadband_px() -> f64 {
    DEFAULT_MOUSE_DEADBAND_PX
}

impl PolicyConfig {
    pub fn validate(&self) -> Result<(), RpcError> {
        if !self.mouse_deadband_px.is_finite() || self.mouse_deadband_px < 0.0 {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                "mouse_deadband_px must be a finite non-negative number",
                "Set mouse_deadband_px to a value >= 0.0 (default 16.0).",
            ));
        }
        self.browser.validate()?;
        Ok(())
    }
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            mode: PolicyMode::Open,
            deny_apps: Vec::new(),
            confirm_apps: Vec::new(),
            redact_passwords: false,
            overlay: true,
            yield_on_mouse_move: true,
            mouse_deadband_px: DEFAULT_MOUSE_DEADBAND_PX,
            browser: BrowserFastLaneConfig::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseInfo {
    pub session_id: String,
    pub owner: String,
    pub acquired_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apps: Option<Vec<String>>,
    /// Dynamically created per-session isolated virtual output name (e.g. `"AD-a1b2c3d4"` on
    /// Hyprland), present only when the session was started with `isolated_output: true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_name: Option<String>,
    /// Session-scoped display index for `output_name` when resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_index: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostStatus {
    pub host: String,
    pub os: String,
    pub version: String,
    pub screen_state: ScreenState,
    pub permissions: PermissionsStatus,
    pub policy_mode: PolicyMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_lease: Option<LeaseInfo>,
    pub displays: u32,
    /// Active concurrent per-session isolated virtual output leases (e.g. Hyprland headless outputs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub isolated_sessions: Vec<LeaseInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementAction {
    Press,
    Confirm,
    ShowMenu,
    Raise,
    Focus,
    SetValue,
    Increment,
    Decrement,
}

impl ElementAction {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Press => "press",
            Self::Confirm => "confirm",
            Self::ShowMenu => "show_menu",
            Self::Raise => "raise",
            Self::Focus => "focus",
            Self::SetValue => "set_value",
            Self::Increment => "increment",
            Self::Decrement => "decrement",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiNode {
    pub ref_id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subrole: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Rect>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub focused: bool,
    #[serde(default)]
    pub selected: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<ElementAction>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<UiNode>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub snapshot_id: String,
    pub app: AppInfo,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_bounds: Option<Rect>,
    pub truncated: bool,
    pub total_nodes: usize,
    pub emitted_nodes: usize,
    pub elapsed_ms: u64,
    pub root: UiNode,
}

/// Rendering options for [`Snapshot::render_compact_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SnapshotRenderOptions {
    /// Emit per-element `[x,y wxh]` pixel bounds (default: `false`; header still includes window bounds).
    pub include_bounds: bool,
}

/// Filter raw element actions down to only non-obvious actionable capabilities for compact output.
///
/// Omits ubiquitous `show_menu` / `raise`, implied `press` on canonical clickable controls,
/// Chromium dummy `press` on structural containers and static text/headings, and implied
/// `set_value` / `focus` on text input roles.
#[must_use]
pub fn filter_render_actions(role: &str, actions: &[ElementAction]) -> Vec<ElementAction> {
    let is_implied_press_role = matches!(
        role,
        "button"
            | "link"
            | "menuitem"
            | "tab"
            | "tabbutton"
            | "checkbox"
            | "radio"
            | "switch"
            | "popup"
            | "combobox"
            | "disclosuretriangle"
            | "segmentedcontrol"
    );
    let is_noisy_container_or_text = matches!(
        role,
        "window"
            | "application"
            | "webarea"
            | "scrollarea"
            | "splitgroup"
            | "toolbar"
            | "menubar"
            | "menu"
            | "tabgroup"
            | "list"
            | "table"
            | "tree"
            | "dialog"
            | "panel"
            | "filler"
            | "unknown"
            | "text"
            | "heading"
    );
    let is_text_input = matches!(
        role,
        "textfield" | "textfield:secure" | "textarea" | "searchfield" | "combobox"
    );

    actions
        .iter()
        .copied()
        .filter(|a| match a {
            ElementAction::ShowMenu | ElementAction::Raise => false,
            ElementAction::Press => !is_implied_press_role && !is_noisy_container_or_text,
            ElementAction::SetValue | ElementAction::Focus => !is_text_input,
            ElementAction::Confirm | ElementAction::Increment | ElementAction::Decrement => true,
        })
        .collect()
}

/// Returns true for roles whose `value` carries editable/control state that must stay explicit
/// even when equal to the control's title or label.
#[must_use]
pub fn is_input_value_role(role: &str) -> bool {
    matches!(
        role,
        "textfield"
            | "textfield:secure"
            | "textarea"
            | "searchfield"
            | "combobox"
            | "slider"
            | "incrementor"
            | "stepper"
    )
}

/// Extract the sanitized display name (`title`, falling back to `label`, capped to 80 chars).
#[must_use]
pub fn rendered_display_name(title: Option<&str>, label: Option<&str>) -> Option<String> {
    title
        .map(|s| sanitize_text(s, 80))
        .filter(|s| !s.is_empty())
        .or_else(|| {
            label
                .map(|s| sanitize_text(s, 80))
                .filter(|s| !s.is_empty())
        })
}

/// Append ` actions=[...]` for any non-obvious visible actions after filtering noise.
pub fn write_visible_actions(out: &mut String, role: &str, actions: &[ElementAction]) {
    let visible = filter_render_actions(role, actions);
    if visible.is_empty() {
        return;
    }
    out.push_str(" actions=[");
    for (i, a) in visible.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(a.as_str());
    }
    out.push(']');
}

impl Snapshot {
    /// Render a compact, token-efficient indented representation of the UI tree.
    #[must_use]
    pub fn render_compact(&self) -> String {
        self.render_compact_with_options(SnapshotRenderOptions::default())
    }

    /// Render a compact representation of the UI tree with explicit display options.
    #[must_use]
    pub fn render_compact_with_options(&self, opts: SnapshotRenderOptions) -> String {
        let mut out = String::with_capacity(1024);
        let _ = write!(
            out,
            "snapshot_id: {} · app: {}",
            self.snapshot_id, self.app.name
        );
        if let Some(bid) = &self.app.bundle_id {
            let _ = write!(out, " ({bid})");
        }
        if let Some(wid) = self.window_id {
            let _ = write!(out, " · window: w{wid}");
        }
        if let Some(title) = &self.window_title
            && !title.is_empty()
        {
            let _ = write!(out, " {:?}", sanitize_text(title, 80));
        }
        if let Some(b) = self.window_bounds {
            let _ = write!(
                out,
                " [{:.0},{:.0} {:.0}x{:.0}]",
                b.x, b.y, b.width, b.height
            );
        }
        if self.truncated {
            let _ = write!(
                out,
                " · truncated ({}/{} nodes)",
                self.emitted_nodes, self.total_nodes
            );
        }
        out.push('\n');
        render_node(&self.root, 0, opts, &mut out);
        out
    }
}

fn render_node(node: &UiNode, depth: usize, opts: SnapshotRenderOptions, out: &mut String) {
    for _ in 0..depth {
        out.push(' ');
    }
    let _ = write!(out, "{} {}", node.ref_id, node.role);
    if let Some(sub) = &node.subrole
        && !sub.is_empty()
    {
        let _ = write!(out, ":{sub}");
    }
    let display_name = rendered_display_name(node.title.as_deref(), node.label.as_deref());
    let sanitized_val = node
        .value
        .as_deref()
        .map(|s| sanitize_text(s, 120))
        .filter(|s| !s.is_empty());

    // Fold plain `text`/`heading` value into positional `"..."` when title/label is absent,
    // unifying macOS (AXValue) and Linux (Name) while keeping `value=` explicit on inputs.
    let folded_text_value = display_name.is_none()
        && matches!(node.role.as_str(), "text" | "heading")
        && sanitized_val.is_some();

    if let Some(name) = &display_name {
        let _ = write!(out, " {name:?}");
    } else if folded_text_value && let Some(val) = &sanitized_val {
        let _ = write!(out, " {val:?}");
    }

    if opts.include_bounds
        && let Some(b) = node.bounds
        && !b.is_empty()
    {
        let _ = write!(
            out,
            " [{:.0},{:.0} {:.0}x{:.0}]",
            b.x, b.y, b.width, b.height
        );
    }
    if !node.enabled {
        out.push_str(" disabled");
    }
    if node.focused {
        out.push_str(" focused");
    }
    if node.selected {
        out.push_str(" selected");
    }
    if !folded_text_value && let Some(val) = &sanitized_val {
        let duplicates_name = !is_input_value_role(&node.role)
            && display_name.as_deref().is_some_and(|n| n == val.as_str());
        if !duplicates_name {
            let _ = write!(out, " value={val:?}");
        }
    }
    write_visible_actions(out, &node.role, &node.actions);
    out.push('\n');
    for child in &node.children {
        render_node(child, depth + 1, opts, out);
    }
}

/// Strip control and bidirectional override characters, collapse whitespace runs, and cap length.
#[must_use]
pub fn sanitize_text(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    let mut pending_space = false;
    for ch in raw.chars() {
        if matches!(
            ch,
            '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}'
        ) {
            continue;
        }
        if ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r' {
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if ch.is_control() {
            continue;
        }
        if pending_space {
            if count >= max_chars {
                out.push('…');
                break;
            }
            out.push(' ');
            count += 1;
            pending_space = false;
        }
        if count >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
        count += 1;
    }
    out
}

/// Cap `read_text` output to `max_chars` Unicode scalar values, appending a truncation note when trimmed.
#[must_use]
pub fn truncate_read_text(text: String, max_chars: usize) -> String {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text;
    }
    let split_byte = text
        .char_indices()
        .nth(max_chars)
        .map_or(text.len(), |(idx, _)| idx);
    let dropped = total_chars - max_chars;
    let mut out = String::with_capacity(split_byte + 32);
    out.push_str(&text[..split_byte]);
    let _ = write!(out, "\n... [truncated {dropped} chars]");
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindMatch {
    pub ref_id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Rect>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<ElementAction>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub path: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFormat {
    #[default]
    Jpeg,
    Png,
}

impl ImageFormat {
    #[must_use]
    pub fn mime_type(&self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Png => "image/png",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScreenshotTarget {
    Display {
        #[serde(default)]
        index: Option<u32>,
    },
    Window {
        window_id: u32,
    },
    App {
        app: String,
    },
    Region {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        #[serde(default)]
        display: Option<u32>,
    },
}

impl Default for ScreenshotTarget {
    fn default() -> Self {
        Self::Display { index: None }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenshotResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<String>,
    pub width: u32,
    pub height: u32,
    pub display_bounds: Rect,
    pub mime_type: String,
    pub hash: String,
    pub unchanged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotated_refs: Vec<String>,
    /// Non-fatal warnings surfaced to callers (for example, macOS `layer > 0` overlays such as
    /// Notification Center banners omitted from app/window captures).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScrollDirection {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClickMode {
    #[default]
    Auto,
    Semantic,
    Pointer,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextMethod {
    #[default]
    Auto,
    Ax,
    Paste,
    Type,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Target {
    Ref {
        #[serde(rename = "ref")]
        ref_id: String,
    },
    Point {
        x: f64,
        y: f64,
        #[serde(default)]
        display: Option<u32>,
    },
    /// Dynamic accessibility selector resolved live during `act` execution (in-batch wait + find),
    /// allowing multi-step dropdown, modal, and wizard interactions in a single RPC round-trip.
    Query {
        query: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_ms: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ActionStep {
    Click {
        #[serde(flatten)]
        target: Target,
        #[serde(default)]
        button: MouseButton,
        #[serde(default = "default_one_u8")]
        count: u8,
        #[serde(default)]
        modifiers: Vec<String>,
        #[serde(default)]
        mode: ClickMode,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    Hover {
        #[serde(flatten)]
        target: Target,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    Drag {
        from: Target,
        to: Target,
        #[serde(default)]
        modifiers: Vec<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    Scroll {
        #[serde(flatten)]
        target: Target,
        direction: ScrollDirection,
        #[serde(default = "default_three_u32")]
        amount: u32,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    SetText {
        #[serde(default, rename = "ref")]
        ref_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        query: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_ms: Option<u64>,
        text: String,
        #[serde(default)]
        replace: bool,
        #[serde(default)]
        submit: bool,
        #[serde(default)]
        method: TextMethod,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    Key {
        combo: String,
        #[serde(default = "default_one_u8")]
        repeat: u8,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    OpenApp {
        app: String,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    OpenUrl {
        url: String,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    OpenFile {
        file_path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        reveal: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    FocusWindow {
        window_id: u32,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    MoveWindow {
        window_id: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        x: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        y: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        width: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        height: Option<f64>,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    Menu {
        app: String,
        path: Vec<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    ReadText {
        #[serde(default)]
        mode: ReadTextMode,
        #[serde(default, rename = "ref")]
        ref_id: Option<String>,
        #[serde(default)]
        window_id: Option<u32>,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    SetClipboard {
        text: String,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    Wait {
        until: WaitCondition,
        #[serde(default = "default_wait_ms")]
        timeout_ms: u64,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    Sleep {
        ms: u64,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    Overlay {
        #[serde(default)]
        items: Vec<OverlayItem>,
        #[serde(default, skip_serializing_if = "is_false")]
        clear: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
    SessionEnd {
        #[serde(default, skip_serializing_if = "is_false")]
        confirm: bool,
    },
}

impl ActionStep {
    /// Returns `true` if this step explicitly requests non-blocking user confirmation before running.
    #[must_use]
    pub fn confirm(&self) -> bool {
        match *self {
            Self::Click { confirm, .. }
            | Self::Hover { confirm, .. }
            | Self::Drag { confirm, .. }
            | Self::Scroll { confirm, .. }
            | Self::SetText { confirm, .. }
            | Self::Key { confirm, .. }
            | Self::OpenApp { confirm, .. }
            | Self::OpenUrl { confirm, .. }
            | Self::OpenFile { confirm, .. }
            | Self::FocusWindow { confirm, .. }
            | Self::MoveWindow { confirm, .. }
            | Self::Menu { confirm, .. }
            | Self::ReadText { confirm, .. }
            | Self::SetClipboard { confirm, .. }
            | Self::Wait { confirm, .. }
            | Self::Sleep { confirm, .. }
            | Self::Overlay { confirm, .. }
            | Self::SessionEnd { confirm } => confirm,
        }
    }

    /// Set the explicit per-step confirmation flag.
    #[must_use]
    pub fn with_confirm(mut self, value: bool) -> Self {
        match &mut self {
            Self::Click { confirm, .. }
            | Self::Hover { confirm, .. }
            | Self::Drag { confirm, .. }
            | Self::Scroll { confirm, .. }
            | Self::SetText { confirm, .. }
            | Self::Key { confirm, .. }
            | Self::OpenApp { confirm, .. }
            | Self::OpenUrl { confirm, .. }
            | Self::OpenFile { confirm, .. }
            | Self::FocusWindow { confirm, .. }
            | Self::MoveWindow { confirm, .. }
            | Self::Menu { confirm, .. }
            | Self::ReadText { confirm, .. }
            | Self::SetClipboard { confirm, .. }
            | Self::Wait { confirm, .. }
            | Self::Sleep { confirm, .. }
            | Self::Overlay { confirm, .. }
            | Self::SessionEnd { confirm } => *confirm = value,
        }
        self
    }
}

fn default_one_u8() -> u8 {
    1
}
fn default_three_u32() -> u32 {
    3
}
fn default_wait_ms() -> u64 {
    5000
}
fn default_settled_quiet_ms() -> u64 {
    300
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WaitCondition {
    Exists {
        query: String,
        #[serde(default)]
        role: Option<String>,
        #[serde(default)]
        app: Option<String>,
    },
    Gone {
        #[serde(default, rename = "ref")]
        ref_id: Option<String>,
        #[serde(default)]
        query: Option<String>,
        #[serde(default)]
        app: Option<String>,
    },
    FocusedApp {
        app: String,
    },
    WindowTitleContains {
        text: String,
        #[serde(default)]
        app: Option<String>,
    },
    /// Wait until the target window's title changes from `from` (or from its title when wait starts).
    TitleChanged {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
    },
    /// Wait until the target window's UI stops changing for `quiet_ms` milliseconds.
    Settled {
        #[serde(default = "default_settled_quiet_ms")]
        quiet_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
    },
    /// Wait until any of the nested conditions matches (e.g. OAuth screen OR target editor).
    AnyOf {
        conditions: Vec<WaitCondition>,
    },
    VisualChange {
        #[serde(default)]
        target: ScreenshotTarget,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostAction {
    #[default]
    None,
    Snapshot,
    Diff,
    Screenshot,
    Annotated,
}

/// One added or changed element in a compact [`SnapshotDiff`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotDiffNode {
    pub ref_id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subrole: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default = "default_true_bool")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub focused: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub selected: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<ElementAction>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub path: Vec<String>,
}

fn default_true_bool() -> bool {
    true
}

/// Compact structural delta between two Accessibility snapshots (`after: "diff"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotDiff {
    pub snapshot_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_snapshot_id: Option<String>,
    pub app: AppInfo,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub title_changed: bool,
    pub truncated: bool,
    pub total_nodes: usize,
    pub emitted_nodes: usize,
    pub unchanged_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<SnapshotDiffNode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed: Vec<SnapshotDiffNode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed: Vec<String>,
}

impl SnapshotDiff {
    /// Render a compact, token-efficient structural delta for MCP/CLI consumers.
    #[must_use]
    pub fn render_compact(&self) -> String {
        let mut out = String::new();
        let _ = write!(out, "snapshot_id: {} (diff", self.snapshot_id);
        if let Some(base) = &self.base_snapshot_id {
            let _ = write!(out, " vs {base}");
        }
        let _ = write!(out, ") · app: {}", self.app.name);
        if let Some(wid) = self.window_id {
            let _ = write!(out, " · w{wid}");
        }
        if let Some(title) = &self.window_title {
            let safe = sanitize_text(title, 80);
            if !safe.is_empty() {
                let _ = write!(
                    out,
                    " {safe:?}{}",
                    if self.title_changed { " (changed)" } else { "" }
                );
            }
        }
        let _ = write!(
            out,
            " · +{} ~{} -{} ({} unchanged)",
            self.added.len(),
            self.changed.len(),
            self.removed.len(),
            self.unchanged_count
        );
        if self.truncated {
            out.push_str(" · truncated");
        }
        for (prefix, list) in [('+', &self.added), ('~', &self.changed)] {
            for n in list {
                let _ = write!(out, "\n{prefix} {} {}", n.ref_id, n.role);
                if let Some(sub) = &n.subrole
                    && !sub.is_empty()
                {
                    let _ = write!(out, ":{sub}");
                }
                let display_name = rendered_display_name(n.title.as_deref(), n.label.as_deref());
                let sanitized_val = n
                    .value
                    .as_deref()
                    .map(|s| sanitize_text(s, 120))
                    .filter(|s| !s.is_empty());
                let folded_text_value = display_name.is_none()
                    && matches!(n.role.as_str(), "text" | "heading")
                    && sanitized_val.is_some();
                if let Some(name) = &display_name {
                    let _ = write!(out, " {name:?}");
                } else if folded_text_value && let Some(val) = &sanitized_val {
                    let _ = write!(out, " {val:?}");
                }
                if !n.enabled {
                    out.push_str(" disabled");
                }
                if n.focused {
                    out.push_str(" focused");
                }
                if n.selected {
                    out.push_str(" selected");
                }
                if !folded_text_value && let Some(val) = &sanitized_val {
                    let duplicates_name = !is_input_value_role(&n.role)
                        && display_name.as_deref().is_some_and(|dn| dn == val.as_str());
                    if !duplicates_name {
                        let _ = write!(out, " value={val:?}");
                    }
                }
                write_visible_actions(&mut out, &n.role, &n.actions);
                if !n.path.is_empty() {
                    let keep = n.path.len().saturating_sub(2);
                    let p = n.path[keep..]
                        .iter()
                        .map(|s| sanitize_text(s, 36))
                        .collect::<Vec<_>>()
                        .join(" > ");
                    if !p.is_empty() {
                        let _ = write!(out, " · in {p}");
                    }
                }
            }
        }
        for rem in &self.removed {
            let _ = write!(out, "\n- {rem}");
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepOutcome {
    pub index: usize,
    pub op: String,
    pub ok: bool,
    pub detail: String,
    pub used_background: bool,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Resolved target bounding rect in global display points (populated for spatial `dry_run` steps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_bounds: Option<Rect>,
    /// Resolved target screen coordinate in global display points (populated for spatial `dry_run` steps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_point: Option<Point>,
    /// Outcome of non-blocking per-step confirmation (`Some(true)` = allowed, `Some(false)` = cancelled/stopped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<bool>,
    /// Non-fatal warnings attached to this step (for example, a macOS `layer > 0` overlay that
    /// may have occluded a physical pointer click).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActResult {
    pub completed: usize,
    pub total: usize,
    pub stopped_early: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub paused_early: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused_step: Option<usize>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
    pub duration_ms: u64,
    pub steps: Vec<StepOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<Snapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<SnapshotDiff>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot: Option<ScreenshotResult>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub released: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadTextMode {
    #[default]
    Value,
    Selection,
    Clipboard,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadTextResult {
    pub text: String,
    pub source: String,
}

/// Target geometry for a Guide Mode click-through overlay annotation.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum OverlayTarget {
    /// Accessibility ref (e.g. `"@e5"`) resolved to live screen bounds by the daemon.
    Ref {
        #[serde(rename = "ref")]
        ref_id: String,
    },
    /// Explicit rectangle in global display points (top-left origin).
    Rect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    /// Explicit point in global display points (top-left origin).
    Point { x: f64, y: f64 },
}

impl<'de> Deserialize<'de> for OverlayTarget {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::{self, MapAccess, Visitor};

        const FIELDS: &[&str] = &["ref", "x", "y", "width", "height"];

        struct OverlayTargetVisitor;

        impl<'de> Visitor<'de> for OverlayTargetVisitor {
            type Value = OverlayTarget;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter
                    .write_str("an overlay target object: {ref}, {x, y, width, height}, or {x, y}")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut ref_id: Option<String> = None;
                let mut x: Option<f64> = None;
                let mut y: Option<f64> = None;
                let mut width: Option<f64> = None;
                let mut height: Option<f64> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "ref" => {
                            if ref_id.is_some() {
                                return Err(de::Error::duplicate_field("ref"));
                            }
                            ref_id = Some(map.next_value()?);
                        }
                        "x" => {
                            if x.is_some() {
                                return Err(de::Error::duplicate_field("x"));
                            }
                            x = Some(map.next_value()?);
                        }
                        "y" => {
                            if y.is_some() {
                                return Err(de::Error::duplicate_field("y"));
                            }
                            y = Some(map.next_value()?);
                        }
                        "width" => {
                            if width.is_some() {
                                return Err(de::Error::duplicate_field("width"));
                            }
                            width = Some(map.next_value()?);
                        }
                        "height" => {
                            if height.is_some() {
                                return Err(de::Error::duplicate_field("height"));
                            }
                            height = Some(map.next_value()?);
                        }
                        other => return Err(de::Error::unknown_field(other, FIELDS)),
                    }
                }

                match (ref_id, x, y, width, height) {
                    (Some(ref_id), None, None, None, None) => Ok(OverlayTarget::Ref { ref_id }),
                    (None, Some(x), Some(y), Some(width), Some(height)) => {
                        Ok(OverlayTarget::Rect {
                            x,
                            y,
                            width,
                            height,
                        })
                    }
                    (None, Some(x), Some(y), None, None) => Ok(OverlayTarget::Point { x, y }),
                    (Some(_), ..) => Err(de::Error::custom(
                        "overlay target cannot combine 'ref' with coordinate fields",
                    )),
                    (None, Some(_), Some(_), Some(_), None)
                    | (None, Some(_), Some(_), None, Some(_)) => Err(de::Error::custom(
                        "overlay rect target requires both 'width' and 'height'",
                    )),
                    _ => Err(de::Error::custom(
                        "overlay target must be {ref}, {x, y, width, height}, or {x, y}",
                    )),
                }
            }
        }

        deserializer.deserialize_map(OverlayTargetVisitor)
    }
}

/// Visual rendering style for a Guide Mode overlay item.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayStyle {
    /// Highlighted rounded bounding box around a target region.
    #[default]
    Box,
    /// Pulsing/crisp circular or elliptical halo around a target region or point.
    Circle,
    /// Directional arrow pointing at the target.
    Arrow,
    /// High-visibility pointer / target reticle at the target point or center.
    Pointer,
    /// Floating callout badge with label text anchored near the target.
    Callout,
}

/// Parsed sRGB RGBA color in `[0.0, 1.0]` for Guide Mode overlay rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OverlayColor {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

impl OverlayStyle {
    /// Default high-contrast accent color for this overlay style when no explicit color is passed.
    #[must_use]
    pub fn default_color(self) -> OverlayColor {
        match self {
            Self::Box => OverlayColor {
                r: 0.231,
                g: 0.510,
                b: 0.965,
                a: 1.0,
            }, // #3B82F6 blue
            Self::Circle => OverlayColor {
                r: 0.961,
                g: 0.620,
                b: 0.043,
                a: 1.0,
            }, // #F59E0B amber
            Self::Arrow | Self::Pointer => OverlayColor {
                r: 0.937,
                g: 0.267,
                b: 0.267,
                a: 1.0,
            }, // #EF4444 red
            Self::Callout => OverlayColor {
                r: 0.145,
                g: 0.388,
                b: 0.922,
                a: 1.0,
            }, // #2563EB indigo-blue
        }
    }
}

/// Parse a named color (`red`, `blue`, `green`, `yellow`, `amber`, `orange`, `purple`,
/// `violet`, `magenta`, `pink`, `cyan`, `teal`, `white`, `black`) or hex color
/// (`#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA`) into normalized sRGB components.
pub fn parse_overlay_color(raw: &str) -> Result<OverlayColor, RpcError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "overlay color must not be empty",
            "Pass a named color (e.g. \"red\", \"blue\", \"amber\") or hex (\"#3B82F6\").",
        ));
    }
    if let Some(hex) = s.strip_prefix('#') {
        if !hex.is_ascii() {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("invalid hex overlay color {raw:?}"),
                "Use #RGB, #RGBA, #RRGGBB, #RRGGBBAA, or a named color like \"blue\" or \"red\".",
            ));
        }
        let parse_hex = |slice: &str| u8::from_str_radix(slice, 16).ok();
        let (r, g, b, a) = match hex.len() {
            3 => {
                let r = parse_hex(&hex[0..1]).map(|v| v * 17);
                let g = parse_hex(&hex[1..2]).map(|v| v * 17);
                let b = parse_hex(&hex[2..3]).map(|v| v * 17);
                (r, g, b, Some(255))
            }
            4 => {
                let r = parse_hex(&hex[0..1]).map(|v| v * 17);
                let g = parse_hex(&hex[1..2]).map(|v| v * 17);
                let b = parse_hex(&hex[2..3]).map(|v| v * 17);
                let a = parse_hex(&hex[3..4]).map(|v| v * 17);
                (r, g, b, a)
            }
            6 => (
                parse_hex(&hex[0..2]),
                parse_hex(&hex[2..4]),
                parse_hex(&hex[4..6]),
                Some(255),
            ),
            8 => (
                parse_hex(&hex[0..2]),
                parse_hex(&hex[2..4]),
                parse_hex(&hex[4..6]),
                parse_hex(&hex[6..8]),
            ),
            _ => (None, None, None, None),
        };
        if let (Some(r), Some(g), Some(b), Some(a)) = (r, g, b, a) {
            return Ok(OverlayColor {
                r: f64::from(r) / 255.0,
                g: f64::from(g) / 255.0,
                b: f64::from(b) / 255.0,
                a: f64::from(a) / 255.0,
            });
        }
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("invalid hex overlay color {raw:?}"),
            "Use #RGB, #RGBA, #RRGGBB, #RRGGBBAA, or a named color like \"blue\" or \"red\".",
        ));
    }

    let named = match s.to_ascii_lowercase().as_str() {
        "red" => (0.937, 0.267, 0.267, 1.0),
        "blue" => (0.231, 0.510, 0.965, 1.0),
        "green" => (0.133, 0.773, 0.369, 1.0),
        "yellow" => (0.918, 0.702, 0.031, 1.0),
        "amber" | "orange" => (0.961, 0.620, 0.043, 1.0),
        "purple" | "violet" => (0.659, 0.333, 0.969, 1.0),
        "magenta" | "pink" => (0.925, 0.282, 0.600, 1.0),
        "cyan" | "teal" => (0.024, 0.714, 0.831, 1.0),
        "white" => (1.0, 1.0, 1.0, 1.0),
        "black" => (0.0, 0.0, 0.0, 1.0),
        _ => {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("unknown overlay color {raw:?}"),
                "Use a named color (red, blue, green, yellow, amber, orange, purple, magenta, cyan, white, black) or hex (#RRGGBB).",
            ));
        }
    };
    Ok(OverlayColor {
        r: named.0,
        g: named.1,
        b: named.2,
        a: named.3,
    })
}

/// One live Guide Mode screen annotation item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayItem {
    /// Optional stable caller-assigned ID for updating or replacing an existing overlay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub target: OverlayTarget,
    #[serde(default)]
    pub style: OverlayStyle,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    /// Auto-expire time in milliseconds (1..=300000). Defaults to 15000 ms unless `sticky: true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<u64>,
    /// Keep the overlay persistent until explicitly cleared or dismissed (cannot combine with `ttl_ms`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub sticky: bool,
    /// Allow the user to dismiss a callout badge via a hover close button without stealing focus.
    #[serde(default, skip_serializing_if = "is_false")]
    pub dismissible: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_screenshot_preserves_small_and_caps_retina() {
        assert_eq!(fit_screenshot(800, 600), (800, 600));
        let (w, h) = fit_screenshot(2560, 1664);
        assert!(w <= MAX_SCREENSHOT_EDGE);
        assert!(u64::from(w) * u64::from(h) <= MAX_SCREENSHOT_PIXELS + 2000);
        // Aspect ratio preserved closely.
        let orig_ratio = 2560.0 / 1664.0;
        let new_ratio = f64::from(w) / f64::from(h);
        assert!((orig_ratio - new_ratio).abs() < 0.01);
    }

    #[test]
    fn fit_screenshot_for_handles_jpeg_default_png_native_and_explicit_max_width() {
        // Default JPEG caps Retina 2880x1800 cleanly to 1280x800.
        assert_eq!(
            fit_screenshot_for(2880, 1800, ImageFormat::Jpeg, None),
            (1280, 800)
        );
        // 16" MBP Retina 3456x2234 -> 1280x827.
        assert_eq!(
            fit_screenshot_for(3456, 2234, ImageFormat::Jpeg, None),
            (1280, 827)
        );
        // Small images are never upscaled.
        assert_eq!(
            fit_screenshot_for(800, 600, ImageFormat::Jpeg, None),
            (800, 600)
        );
        // Tall portrait monitors still stay within vision-model pixel/edge bounds on default JPEG.
        let (pw, ph) = fit_screenshot_for(1200, 2400, ImageFormat::Jpeg, None);
        assert!(pw <= DEFAULT_JPEG_MAX_WIDTH);
        assert!(ph <= MAX_SCREENSHOT_EDGE);
        assert!(u64::from(pw) * u64::from(ph) <= MAX_SCREENSHOT_PIXELS + 2000);

        // max_width = Some(0) preserves full native resolution for both JPEG and PNG.
        assert_eq!(
            fit_screenshot_for(2880, 1800, ImageFormat::Jpeg, Some(0)),
            (2880, 1800)
        );
        assert_eq!(
            fit_screenshot_for(2880, 1800, ImageFormat::Png, Some(0)),
            (2880, 1800)
        );

        // PNG with max_width = None keeps the existing fit_screenshot cap (bounded on 5K/6K).
        assert_eq!(
            fit_screenshot_for(2880, 1800, ImageFormat::Png, None),
            fit_screenshot(2880, 1800)
        );

        // Explicit max_width applies to both JPEG and PNG and never upscales.
        assert_eq!(
            fit_screenshot_for(2880, 1800, ImageFormat::Jpeg, Some(960)),
            (960, 600)
        );
        assert_eq!(
            fit_screenshot_for(2880, 1800, ImageFormat::Png, Some(1280)),
            (1280, 800)
        );
        assert_eq!(
            fit_screenshot_for(800, 600, ImageFormat::Jpeg, Some(1280)),
            (800, 600)
        );
        assert_eq!(fit_screenshot_for(0, 100, ImageFormat::Jpeg, None), (1, 1));

        // Coordinate mapping on resized 2880x1800 -> 1280x800 over 1440x900 display points.
        let bounds = Rect {
            x: 0.0,
            y: 0.0,
            width: 1440.0,
            height: 900.0,
        };
        let (sw, sh) = fit_screenshot_for(2880, 1800, ImageFormat::Jpeg, None);
        let center = screenshot_to_global(bounds, sw, sh, 640.0, 400.0).unwrap();
        assert!((center.x - 720.0).abs() < 1e-6);
        assert!((center.y - 450.0).abs() < 1e-6);
        let quarter = screenshot_to_global(bounds, sw, sh, 320.0, 200.0).unwrap();
        assert!((quarter.x - 360.0).abs() < 1e-6);
        assert!((quarter.y - 225.0).abs() < 1e-6);
    }

    #[test]
    fn screenshot_to_global_maps_and_rejects_oob() {
        let display = Rect {
            x: 100.0,
            y: 50.0,
            width: 1440.0,
            height: 900.0,
        };
        let p = screenshot_to_global(display, 720, 450, 360.0, 225.0).unwrap();
        assert!((p.x - 820.0).abs() < 1e-6);
        assert!((p.y - 500.0).abs() < 1e-6);

        assert!(screenshot_to_global(display, 720, 450, -1.0, 10.0).is_err());
        assert!(screenshot_to_global(display, 720, 450, 720.0, 10.0).is_err());
        assert!(screenshot_to_global(display, 720, 450, f64::NAN, 10.0).is_err());
    }

    #[test]
    fn sanitize_text_strips_bidi_collapses_whitespace_and_truncates() {
        let dirty = "Hello\u{202E}World\nNext\x07";
        assert_eq!(sanitize_text(dirty, 50), "HelloWorld Next");
        assert_eq!(sanitize_text("  foo  \n\t  bar  ", 50), "foo bar");
        assert_eq!(sanitize_text("abcdef", 4), "abcd…");
    }

    #[test]
    fn truncate_read_text_caps_unicode_chars() {
        assert_eq!(truncate_read_text("short".into(), 10), "short");
        let capped = truncate_read_text("你好世界abc".into(), 4);
        assert!(capped.starts_with("你好世界\n... [truncated 3 chars]"));
    }

    #[test]
    fn app_info_matches_localized_and_english_bundle_stem() {
        let finder = AppInfo {
            name: "访达".into(),
            bundle_id: Some("com.apple.finder".into()),
            pid: Some(500),
            path: Some("/System/Library/CoreServices/Finder.app".into()),
            running: true,
        };
        assert!(finder.matches_query("访达"));
        assert!(finder.matches_query("Finder"));
        assert!(finder.matches_query("Finder.app"));
        assert!(finder.matches_query("com.apple.finder"));
        assert!(finder.matches_query("com.apple."));
        assert!(!finder.matches_query("Safari"));
        assert!(finder.matches_policy_rule("Finder"));
        assert!(finder.matches_policy_rule("com.apple.finder"));
        assert!(finder.matches_policy_rule("com.apple."));
    }

    #[test]
    fn app_info_ranks_exact_prefix_substring_and_keeps_policy_strict() {
        let t3_beta = AppInfo {
            name: "T3 Code (Beta)".into(),
            bundle_id: Some("com.t3tools.t3code".into()),
            pid: Some(42),
            path: Some("/Applications/T3 Code (Beta).app".into()),
            running: true,
        };
        let t3_exact = AppInfo {
            name: "T3 Code".into(),
            bundle_id: Some("com.t3tools.t3code.release".into()),
            pid: Some(43),
            path: Some("/Applications/T3 Code.app".into()),
            running: true,
        };
        let other_code = AppInfo {
            name: "My T3 Code Helper".into(),
            bundle_id: Some("com.example.helper".into()),
            pid: Some(44),
            path: None,
            running: true,
        };

        // Lookup matching: exact > word-prefix > substring.
        assert_eq!(t3_exact.match_rank("T3 Code"), Some(AppMatchRank::Exact));
        assert_eq!(
            t3_beta.match_rank("T3 Code"),
            Some(AppMatchRank::WordPrefix)
        );
        assert_eq!(
            t3_beta.match_rank("t3 code"),
            Some(AppMatchRank::WordPrefix)
        );
        assert_eq!(
            other_code.match_rank("T3 Code"),
            Some(AppMatchRank::Substring)
        );
        assert_eq!(t3_beta.match_rank("Code"), Some(AppMatchRank::Substring));
        assert_eq!(
            t3_beta.match_rank("com.t3tools.t3code"),
            Some(AppMatchRank::Exact)
        );
        assert!(t3_beta.matches_query("T3 Code"));
        assert!(t3_beta.matches_query("Code"));

        // Policy rules stay exact-only (no unintended substring denials or scope leaks).
        assert!(t3_beta.matches_policy_rule("T3 Code (Beta)"));
        assert!(t3_beta.matches_policy_rule("com.t3tools.t3code"));
        assert!(t3_beta.matches_policy_rule("com.t3tools."));
        assert!(!t3_beta.matches_policy_rule("T3 Code"));
        assert!(!t3_beta.matches_policy_rule("Code"));

        // Empty, whitespace, bare `.app`, and dot-only queries must never match.
        for bad in ["", "   ", ".app", "  .app ", ".", "..."] {
            assert_eq!(
                t3_beta.match_rank(bad),
                None,
                "query {bad:?} must not match"
            );
            assert!(!t3_beta.matches_query(bad));
            assert!(!t3_beta.matches_policy_rule(bad));
        }
        // Trailing-dot bundle prefix queries do not fall back to substring name matching.
        assert_eq!(t3_beta.match_rank("com.apple."), None);

        // Window filtering prefers exact over word-prefix over substring.
        let make_win = |id: u32, app: AppInfo, layer: i32| WindowInfo {
            id,
            title: app.name.clone(),
            app,
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            layer,
            alpha: 1.0,
            focused: false,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };

        // When no exact match exists, WordPrefix comes before Substring.
        let no_exact = filter_windows_by_app(
            vec![
                make_win(1, other_code.clone(), 0),
                make_win(2, t3_beta.clone(), 0),
            ],
            "T3 Code",
        );
        assert_eq!(
            no_exact.iter().map(|w| w.id).collect::<Vec<_>>(),
            vec![2, 1]
        );

        // When an exact match exists, exact wins exclusively.
        let with_exact = filter_windows_by_app(
            vec![
                make_win(1, other_code.clone(), 0),
                make_win(2, t3_beta.clone(), 0),
                make_win(3, t3_exact.clone(), 0),
            ],
            "T3 Code",
        );
        assert_eq!(with_exact.iter().map(|w| w.id).collect::<Vec<_>>(), vec![3]);

        // Empty query returns no windows.
        assert!(filter_windows_by_app(vec![make_win(2, t3_beta.clone(), 0)], "   ").is_empty());

        // `best_matching_window` prefers higher rank and normal `layer == 0` windows.
        let wins = vec![
            make_win(10, t3_beta.clone(), 25),
            make_win(11, t3_beta.clone(), 0),
            make_win(12, other_code, 0),
        ];
        assert_eq!(
            best_matching_window(&wins, "T3 Code").map(|w| w.id),
            Some(11)
        );
        assert_eq!(best_matching_window(&wins, ""), None);
    }

    #[test]
    fn snapshot_compact_render_omits_noise_and_supports_opt_in_bounds() {
        let snap = Snapshot {
            snapshot_id: "s1".into(),
            app: AppInfo {
                name: "Notes".into(),
                bundle_id: Some("com.apple.Notes".into()),
                pid: Some(42),
                path: None,
                running: true,
            },
            window_id: Some(7),
            window_title: Some("Ideas".into()),
            window_bounds: Some(Rect {
                x: 10.0,
                y: 20.0,
                width: 800.0,
                height: 600.0,
            }),
            truncated: false,
            total_nodes: 5,
            emitted_nodes: 5,
            elapsed_ms: 12,
            root: UiNode {
                ref_id: "@e1".into(),
                role: "window".into(),
                subrole: None,
                title: Some("Ideas".into()),
                label: None,
                value: None,
                bounds: Some(Rect {
                    x: 10.0,
                    y: 20.0,
                    width: 800.0,
                    height: 600.0,
                }),
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![ElementAction::Raise, ElementAction::ShowMenu],
                children: vec![
                    UiNode {
                        ref_id: "@e2".into(),
                        role: "button".into(),
                        subrole: None,
                        title: Some("New".into()),
                        label: None,
                        value: None,
                        bounds: Some(Rect {
                            x: 20.0,
                            y: 30.0,
                            width: 40.0,
                            height: 24.0,
                        }),
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::Press, ElementAction::ShowMenu],
                        children: vec![],
                    },
                    UiNode {
                        ref_id: "@e3".into(),
                        role: "text".into(),
                        subrole: None,
                        title: None,
                        label: None,
                        value: Some("  Hello   world  ".into()),
                        bounds: Some(Rect {
                            x: 20.0,
                            y: 60.0,
                            width: 100.0,
                            height: 16.0,
                        }),
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::Press, ElementAction::ShowMenu],
                        children: vec![],
                    },
                    UiNode {
                        ref_id: "@e4".into(),
                        role: "textfield".into(),
                        subrole: None,
                        title: Some("Search".into()),
                        label: None,
                        value: Some("Search".into()),
                        bounds: None,
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::SetValue, ElementAction::ShowMenu],
                        children: vec![],
                    },
                    UiNode {
                        ref_id: "@e5".into(),
                        role: "group".into(),
                        subrole: None,
                        title: Some("Card".into()),
                        label: None,
                        value: None,
                        bounds: None,
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::Press, ElementAction::ShowMenu],
                        children: vec![],
                    },
                ],
            },
        };

        let compact = snap.render_compact();
        assert!(compact.contains("snapshot_id: s1"));
        assert!(compact.contains("[10,20 800x600]")); // header keeps window bounds
        assert!(compact.contains("\n@e1 window \"Ideas\"\n"));
        assert!(compact.contains("\n @e2 button \"New\"\n"));
        assert!(compact.contains("\n @e3 text \"Hello world\"\n"));
        // Input keeps explicit value= even when matching title so caller knows field is non-empty.
        assert!(compact.contains("\n @e4 textfield \"Search\" value=\"Search\"\n"));
        // Non-obvious clickable group keeps actions=[press] (without show_menu).
        assert!(compact.contains("\n @e5 group \"Card\" actions=[press]\n"));
        assert!(!compact.contains("show_menu"));
        assert!(!compact.contains("raise"));
        assert!(!compact.contains("[20,30 40x24]"));

        let with_bounds = snap.render_compact_with_options(SnapshotRenderOptions {
            include_bounds: true,
        });
        assert!(with_bounds.contains("@e2 button \"New\" [20,30 40x24]\n"));
        assert!(with_bounds.contains("@e3 text \"Hello world\" [20,60 100x16]\n"));
    }

    #[test]
    fn rect_is_finite_and_is_empty_guard_non_finite_values() {
        let valid = Rect {
            x: 10.0,
            y: 20.0,
            width: 100.0,
            height: 50.0,
        };
        assert!(valid.is_finite());
        assert!(!valid.is_empty());

        for bad in [
            Rect {
                x: f64::NAN,
                ..valid
            },
            Rect {
                y: f64::INFINITY,
                ..valid
            },
            Rect {
                width: f64::NAN,
                ..valid
            },
            Rect {
                height: f64::NEG_INFINITY,
                ..valid
            },
            Rect {
                x: f64::INFINITY,
                y: f64::INFINITY,
                width: 0.0,
                height: 0.0,
            },
        ] {
            assert!(!bad.is_finite(), "expected non-finite: {bad:?}");
            assert!(
                bad.is_empty(),
                "expected non-finite rect to be empty: {bad:?}"
            );
            assert!(!bad.contains(Point { x: 15.0, y: 25.0 }));
            assert!(!bad.covers(valid));
            assert!(!valid.covers(bad));
        }

        let zero = Rect {
            width: 0.0,
            ..valid
        };
        assert!(zero.is_finite());
        assert!(zero.is_empty());

        // screenshot_to_global must reject non-finite or empty display_bounds.
        assert_eq!(
            screenshot_to_global(zero, 100, 100, 10.0, 10.0)
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            screenshot_to_global(
                Rect {
                    x: f64::NAN,
                    ..valid
                },
                100,
                100,
                10.0,
                10.0
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn browser_fast_lane_config_defaults_and_validation() {
        let def = BrowserFastLaneConfig::default();
        assert!(!def.enabled, "CDP fast lane must be opt-in by default");
        assert!(def.redact_secrets, "CDP secret redaction defaults to true");
        assert!(!def.allow_file_origins);
        def.validate().unwrap();

        // Backward-compatible legacy PolicyConfig without [browser] deserializes cleanly.
        let legacy: PolicyConfig = serde_json::from_str(r#"{"mode":"open"}"#).unwrap();
        assert_eq!(legacy.browser, BrowserFastLaneConfig::default());

        // Valid loopback endpoints and origin patterns pass validation.
        for ok_ep in [
            "http://127.0.0.1:9222",
            "ws://127.0.0.1:9222/devtools/browser/abc-123",
            "ws://localhost:9222/devtools/browser/abc",
            "http://[::1]:9222",
        ] {
            validate_cdp_endpoint(ok_ep).unwrap_or_else(|e| panic!("expected ok {ok_ep}: {e}"));
        }
        for bad_ep in [
            "",
            "http://192.168.1.10:9222",
            "ws://100.64.0.1:9222/devtools/browser/x",
            "http://example.com:9222",
            "wss://127.0.0.1:9222/devtools/browser/x",
            "http://user:pass@127.0.0.1:9222",
            "http://127.0.0.1",
            "http://127.0.0.1:0",
            "ws://127.0.0.1:9222/../etc/passwd",
            "ws://127.0.0.1:9222/devtools/browser/x?token=1",
        ] {
            assert_eq!(
                validate_cdp_endpoint(bad_ep).unwrap_err().code,
                ErrorCode::InvalidInput,
                "expected rejection for endpoint {bad_ep:?}"
            );
        }

        for ok_origin in [
            "https://github.com",
            "https://*.example.com",
            "http://localhost:*",
            "http://127.0.0.1:3000",
            "http://[::1]:8080",
        ] {
            validate_origin_pattern(ok_origin)
                .unwrap_or_else(|e| panic!("expected ok {ok_origin}: {e}"));
        }
        for bad_origin in [
            "",
            "chrome://settings",
            "file:///tmp/a.html",
            "https://example.com/path",
            "https://*",
            "https://*.com",
            "https://sub.*.example.com",
            "https://user@example.com",
            "https://example.com:0",
        ] {
            assert_eq!(
                validate_origin_pattern(bad_origin).unwrap_err().code,
                ErrorCode::InvalidInput,
                "expected rejection for origin {bad_origin:?}"
            );
        }
    }

    #[test]
    fn display_local_to_global_maps_multi_display_and_rejects_oob() {
        let d0 = Rect {
            x: 0.0,
            y: 0.0,
            width: 1728.0,
            height: 1117.0,
        };
        let d1 = Rect {
            x: -1728.0,
            y: -1117.0,
            width: 1728.0,
            height: 1117.0,
        };
        assert_eq!(
            display_local_to_global(d0, 500.0, 300.0).unwrap(),
            Point { x: 500.0, y: 300.0 }
        );
        assert_eq!(
            display_local_to_global(d1, 0.0, 0.0).unwrap(),
            Point {
                x: -1728.0,
                y: -1117.0
            }
        );
        assert_eq!(
            display_local_to_global(d1, 500.0, 300.0).unwrap(),
            Point {
                x: -1228.0,
                y: -817.0
            }
        );
        assert_eq!(
            display_local_to_global(d1, -1.0, 10.0).unwrap_err().code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            display_local_to_global(d1, 1728.0, 10.0).unwrap_err().code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            display_local_to_global(d1, 10.0, 1117.0).unwrap_err().code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            display_local_to_global(d1, f64::NAN, 10.0)
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            display_local_to_global(Rect { width: 0.0, ..d0 }, 10.0, 10.0)
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn plan_move_window_handles_diagonal_displays_clamping_and_overrides() {
        let displays = vec![
            DisplayInfo {
                index: 0,
                id: 1,
                main: true,
                bounds: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1728.0,
                    height: 1117.0,
                },
                pixel_width: 3456,
                pixel_height: 2234,
                scale: 2.0,
            },
            DisplayInfo {
                index: 1,
                id: 2,
                main: false,
                bounds: Rect {
                    x: -1728.0,
                    y: -1117.0,
                    width: 1440.0,
                    height: 900.0,
                },
                pixel_width: 2880,
                pixel_height: 1800,
                scale: 2.0,
            },
        ];

        // 1. Move normal window from d0 to diagonal d1: preserves relative offset, no resize.
        let win = Rect {
            x: 100.0,
            y: 80.0,
            width: 800.0,
            height: 600.0,
        };
        let plan = plan_move_window(win, &displays, Some(1), None, None, None, None).unwrap();
        assert_eq!(
            plan.position,
            Some(Point {
                x: -1628.0,
                y: -1037.0
            })
        );
        assert_eq!(plan.size, None);
        assert_eq!(plan.target_display, Some(1));
        assert!(displays[1].bounds.contains(plan.target_bounds.center()));

        // 2. Oversized window on d0 (1600x1050) moved to smaller d1 (1440x900): clamps size & origin.
        let big = Rect {
            x: 50.0,
            y: 40.0,
            width: 1600.0,
            height: 1050.0,
        };
        let clamped = plan_move_window(big, &displays, Some(1), None, None, None, None).unwrap();
        assert_eq!(
            clamped.position,
            Some(Point {
                x: -1728.0,
                y: -1117.0
            })
        );
        assert_eq!(clamped.size, Some((1440.0, 900.0)));
        assert_eq!(clamped.target_display, Some(1));

        // 2b. Single-dimension override alongside display still clamps the omitted oversized axis.
        let partial_clamp =
            plan_move_window(big, &displays, Some(1), None, None, Some(900.0), None).unwrap();
        assert_eq!(partial_clamp.size, Some((900.0, 900.0)));
        assert_eq!(partial_clamp.target_display, Some(1));
        assert!(
            displays[1]
                .bounds
                .contains(partial_clamp.target_bounds.center())
        );

        // 3. Explicit display-local (x, y) + resize on d1.
        let local = plan_move_window(
            win,
            &displays,
            Some(1),
            Some(120.0),
            Some(60.0),
            Some(900.0),
            Some(700.0),
        )
        .unwrap();
        assert_eq!(
            local.position,
            Some(Point {
                x: -1608.0,
                y: -1057.0
            })
        );
        assert_eq!(local.size, Some((900.0, 700.0)));
        assert_eq!(local.target_display, Some(1));

        // 4. Global (x, y) without display.
        let global = plan_move_window(
            win,
            &displays,
            None,
            Some(-1500.0),
            Some(-900.0),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            global.position,
            Some(Point {
                x: -1500.0,
                y: -900.0
            })
        );
        assert_eq!(global.size, None);
        assert_eq!(global.target_display, Some(1));

        // 5. Resize-only without position or display.
        let resized =
            plan_move_window(win, &displays, None, None, None, Some(1000.0), None).unwrap();
        assert_eq!(resized.position, None);
        assert_eq!(resized.size, Some((1000.0, 600.0)));
        assert_eq!(resized.target_display, Some(0));

        // 6. Unknown display index -> NotFound.
        assert_eq!(
            plan_move_window(win, &displays, Some(3), None, None, None, None)
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );

        // 7. OOB display-local coords -> InvalidInput.
        assert_eq!(
            plan_move_window(
                win,
                &displays,
                Some(1),
                Some(1500.0),
                Some(10.0),
                None,
                None
            )
            .unwrap_err()
            .code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn rect_intersects_handles_overlap_touching_empty_and_non_finite() {
        let a = Rect {
            x: 100.0,
            y: 50.0,
            width: 200.0,
            height: 100.0,
        };
        assert!(a.intersects(Rect {
            x: 250.0,
            y: 120.0,
            width: 100.0,
            height: 80.0,
        }));
        assert!(a.intersects(Rect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        }));
        // Touching edge only (zero area overlap) does not intersect.
        assert!(!a.intersects(Rect {
            x: 300.0,
            y: 50.0,
            width: 100.0,
            height: 100.0,
        }));
        assert!(!a.intersects(Rect {
            x: 100.0,
            y: 150.0,
            width: 200.0,
            height: 100.0,
        }));
        // Empty or non-finite rects never intersect.
        assert!(!a.intersects(Rect {
            x: 150.0,
            y: 80.0,
            width: 0.0,
            height: 20.0,
        }));
        assert!(!a.intersects(Rect {
            x: f64::NAN,
            y: 80.0,
            width: 50.0,
            height: 20.0,
        }));
    }

    #[test]
    fn screenshot_and_step_outcome_warnings_are_backward_compatible() {
        let legacy_shot_json = r#"{
            "width": 1280,
            "height": 720,
            "display_bounds": {"x": 0.0, "y": 0.0, "width": 1280.0, "height": 720.0},
            "mime_type": "image/jpeg",
            "hash": "abc123",
            "unchanged": false
        }"#;
        let shot: ScreenshotResult = serde_json::from_str(legacy_shot_json).unwrap();
        assert!(shot.warnings.is_empty());
        let encoded_empty = serde_json::to_string(&shot).unwrap();
        assert!(!encoded_empty.contains("warnings"));

        let mut warned_shot = shot;
        warned_shot
            .warnings
            .push("layer=23 overlay detected".into());
        let encoded_warned = serde_json::to_string(&warned_shot).unwrap();
        let decoded_warned: ScreenshotResult = serde_json::from_str(&encoded_warned).unwrap();
        assert_eq!(decoded_warned.warnings, vec!["layer=23 overlay detected"]);

        let legacy_step_json = r#"{
            "index": 0,
            "op": "click",
            "ok": true,
            "detail": "clicked (100, 100)",
            "used_background": false,
            "duration_ms": 12
        }"#;
        let step: StepOutcome = serde_json::from_str(legacy_step_json).unwrap();
        assert!(step.warnings.is_empty());
        let step_empty_json = serde_json::to_string(&step).unwrap();
        assert!(!step_empty_json.contains("warnings"));

        let mut warned_step = step;
        warned_step.warnings.push("click may be occluded".into());
        let step_warned_json = serde_json::to_string(&warned_step).unwrap();
        let decoded_step: StepOutcome = serde_json::from_str(&step_warned_json).unwrap();
        assert_eq!(decoded_step.warnings, vec!["click may be occluded"]);
    }
}
