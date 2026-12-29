use std::collections::HashMap;
use std::ffi::OsStr;
use std::process::{Command, ExitStatus};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use desktop_core::{AnnotateBox, RawFrame, RawScreenshot, StepExecInfo};
use desktop_proto::{
    ErrorCode, ImageFormat, KeyCode, KeyCombo, Modifiers, MouseButton, Point, Rect, RpcError,
    ScreenshotTarget, ScrollDirection, TextMethod,
};
use uuid::Uuid;
use zbus::{Connection, OwnedObjectPath, Variant};

use crate::atspi::{block_on_dbus, uncached_proxy};
use crate::hyprland::GrimCapturePlan;
use crate::image_encode::{LinuxRawFrame, decode_to_rgba};
use crate::session::command_exists;
use crate::subprocess::{
    CLIPBOARD_MAX_OUTPUT_BYTES, DEFAULT_MAX_OUTPUT_BYTES, GRIM_MAX_OUTPUT_BYTES, OutputMode,
    SubprocessError, run_command_with_timeout, timeout_rpc_error,
};

const GRIM_TIMEOUT: Duration = Duration::from_secs(5);
const WAYLAND_CLIPBOARD_TIMEOUT: Duration = Duration::from_secs(3);
const WAYLAND_INPUT_TIMEOUT: Duration = Duration::from_secs(5);

/// Diagnostics summary of available Wayland helper capabilities on this host.
#[derive(Debug, Clone)]
pub struct WaylandCapabilities {
    pub has_grim: bool,
    pub has_wl_clipboard: bool,
    pub has_ydotool: bool,
    pub has_wtype: bool,
}

impl WaylandCapabilities {
    #[must_use]
    pub fn probe() -> Self {
        Self {
            has_grim: command_exists("grim"),
            has_wl_clipboard: command_exists("wl-copy") && command_exists("wl-paste"),
            has_ydotool: command_exists("ydotool"),
            has_wtype: command_exists("wtype"),
        }
    }
}

/// Probe whether `org.freedesktop.portal.Desktop` is available on the session D-Bus.
#[must_use]
pub fn is_screenshot_portal_available() -> bool {
    block_on_dbus(async {
        let conn = Connection::session()
            .await
            .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("session bus: {e}")))?;
        let proxy = uncached_proxy(
            &conn,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
        )
        .await?;
        let has_owner: bool = proxy
            .call("NameHasOwner", &("org.freedesktop.portal.Desktop",))
            .await
            .unwrap_or(false);
        Ok(has_owner)
    })
    .unwrap_or(false)
}

/// Capture an unannotated RGBA8 frame on Wayland via `grim` or XDG Screenshot portal.
pub fn capture_wayland_raw(target: &ScreenshotTarget) -> Result<LinuxRawFrame, RpcError> {
    capture_wayland_raw_with_plan(target, None)
}

/// Capture an unannotated RGBA8 frame on Wayland, honoring an optional compositor-resolved
/// [`GrimCapturePlan`] (e.g. Hyprland `-o <output>` / logical bounds).
pub fn capture_wayland_raw_with_plan(
    target: &ScreenshotTarget,
    plan: Option<&GrimCapturePlan>,
) -> Result<LinuxRawFrame, RpcError> {
    capture_wayland_raw_with(
        target,
        || {
            if command_exists("grim") {
                capture_grim_with_plan(OsStr::new("grim"), target, plan, GRIM_TIMEOUT)
            } else {
                Ok(None)
            }
        },
        portal_screenshot_bytes,
    )
}

fn capture_wayland_raw_with<FGrim, FPortal>(
    target: &ScreenshotTarget,
    try_grim: FGrim,
    portal_bytes: FPortal,
) -> Result<LinuxRawFrame, RpcError>
where
    FGrim: FnOnce() -> Result<Option<LinuxRawFrame>, RpcError>,
    FPortal: FnOnce() -> Result<Vec<u8>, RpcError>,
{
    // Fast path 1: `grim` on wlroots compositors (Sway, Hyprland, River, Wayfire).
    if let Some(frame) = try_grim()? {
        return Ok(frame);
    }

    // Fast path 2: XDG Desktop Portal Screenshot (GNOME, KDE, wlroots portal).
    let png_bytes = portal_bytes()?;
    let (rgba, w, h) = decode_to_rgba(&png_bytes)?;
    portal_frame_for_target(rgba, w, h, target)
}

/// Apply `ScreenshotTarget::Region` cropping to a full-screen RGBA8 portal capture.
fn portal_frame_for_target(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    target: &ScreenshotTarget,
) -> Result<LinuxRawFrame, RpcError> {
    match target {
        ScreenshotTarget::Region {
            x,
            y,
            width: req_w,
            height: req_h,
            ..
        } => crop_rgba_region(
            rgba,
            width,
            height,
            Rect {
                x: *x,
                y: *y,
                width: *req_w,
                height: *req_h,
            },
        ),
        _ => Ok(LinuxRawFrame {
            rgba,
            width,
            height,
            display_bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: f64::from(width),
                height: f64::from(height),
            },
        }),
    }
}

/// Clip `region` to `[0, img_w) x [0, img_h)` and crop the RGBA8 pixel buffer to the intersection.
fn crop_rgba_region(
    rgba: Vec<u8>,
    img_w: u32,
    img_h: u32,
    region: Rect,
) -> Result<LinuxRawFrame, RpcError> {
    if !region.x.is_finite()
        || !region.y.is_finite()
        || !region.width.is_finite()
        || !region.height.is_finite()
        || region.width <= 0.0
        || region.height <= 0.0
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "requested capture region requires finite coordinates and positive width/height",
            "Pass a region with finite coordinates and positive width and height overlapping the active display bounds.",
        ));
    }

    let expected_len = (img_w as usize)
        .checked_mul(img_h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("captured frame dimensions overflow RGBA buffer size: {img_w}x{img_h}"),
            )
        })?;
    if rgba.len() < expected_len {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!(
                "short RGBA frame buffer for {img_w}x{img_h}: got {} bytes, expected {expected_len}",
                rgba.len()
            ),
        ));
    }

    let sw = i64::from(img_w);
    let sh = i64::from(img_h);
    let x0 = (region.x.round() as i64).clamp(0, sw);
    let y0 = (region.y.round() as i64).clamp(0, sh);
    let x1 = ((region.x + region.width).round() as i64).clamp(0, sw);
    let y1 = ((region.y + region.height).round() as i64).clamp(0, sh);
    let cw = x1 - x0;
    let ch = y1 - y0;
    if cw <= 0 || ch <= 0 {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "requested capture region lies completely outside the captured Wayland display",
            "Pass a region overlapping the active display bounds.",
        ));
    }

    let cx = x0 as u32;
    let cy = y0 as u32;
    let cw = cw as u32;
    let ch = ch as u32;
    let clipped = Rect {
        x: f64::from(cx),
        y: f64::from(cy),
        width: f64::from(cw),
        height: f64::from(ch),
    };

    if cx == 0 && cy == 0 && cw == img_w && ch == img_h && rgba.len() == expected_len {
        return Ok(LinuxRawFrame {
            rgba,
            width: cw,
            height: ch,
            display_bounds: clipped,
        });
    }

    let src_stride = (img_w as usize) * 4;
    let dst_stride = (cw as usize) * 4;
    let mut cropped = Vec::with_capacity(dst_stride * (ch as usize));
    for row in (cy as usize)..(cy as usize + ch as usize) {
        let start = row * src_stride + (cx as usize) * 4;
        cropped.extend_from_slice(&rgba[start..start + dst_stride]);
    }

    Ok(LinuxRawFrame {
        rgba: cropped,
        width: cw,
        height: ch,
        display_bounds: clipped,
    })
}

#[cfg(test)]
fn capture_grim_with(
    bin: &OsStr,
    target: &ScreenshotTarget,
    timeout: Duration,
) -> Result<Option<LinuxRawFrame>, RpcError> {
    capture_grim_with_plan(bin, target, None, timeout)
}

fn capture_grim_with_plan(
    bin: &OsStr,
    target: &ScreenshotTarget,
    plan: Option<&GrimCapturePlan>,
    timeout: Duration,
) -> Result<Option<LinuxRawFrame>, RpcError> {
    let mut cmd = Command::new(bin);
    cmd.args(["-t", "png"]);
    let mut custom_bounds: Option<Rect> = None;
    if let Some(p) = plan {
        if let Some(out) = p.output.as_deref() {
            cmd.args(["-o", out]);
        }
        if let Some(reg) = p.region {
            cmd.args([
                "-g",
                &format!(
                    "{},{} {}x{}",
                    reg.x.round() as i32,
                    reg.y.round() as i32,
                    reg.width.round().max(1.0) as u32,
                    reg.height.round().max(1.0) as u32
                ),
            ]);
        }
        custom_bounds = Some(p.logical_bounds);
    } else if let ScreenshotTarget::Region {
        x,
        y,
        width,
        height,
        ..
    } = target
    {
        cmd.args([
            "-g",
            &format!(
                "{},{} {}x{}",
                x.round() as i32,
                y.round() as i32,
                width.round().max(1.0) as u32,
                height.round().max(1.0) as u32
            ),
        ]);
        custom_bounds = Some(Rect {
            x: *x,
            y: *y,
            width: *width,
            height: *height,
        });
    }
    cmd.arg("-");
    let out = match run_command_with_timeout(
        cmd,
        None,
        OutputMode::Capture {
            max_bytes: GRIM_MAX_OUTPUT_BYTES,
        },
        timeout,
    ) {
        Ok(out) => out,
        Err(SubprocessError::TimedOut {
            timeout: elapsed,
            pid,
        }) => {
            tracing::warn!(
                tool = "grim",
                pid,
                timeout_ms = elapsed.as_millis(),
                "Wayland screenshot helper timed out"
            );
            return Err(timeout_rpc_error(
                "grim",
                elapsed,
                "Check whether the Wayland compositor is responsive, or retry with XDG screenshot portal / Xvfb.",
            ));
        }
        Err(err) => {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("grim execution failed: {err}"),
            ));
        }
    };
    if out.status.success() && !out.stdout.is_empty() {
        let (rgba, w, h) = decode_to_rgba(&out.stdout)?;
        let bounds = custom_bounds.unwrap_or(Rect {
            x: 0.0,
            y: 0.0,
            width: f64::from(w),
            height: f64::from(h),
        });
        return Ok(Some(LinuxRawFrame {
            rgba,
            width: w,
            height: h,
            display_bounds: bounds,
        }));
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !stderr.trim().is_empty() {
        tracing::debug!(
            status = %out.status,
            stderr = stderr.trim(),
            "grim did not produce a frame; falling back to Wayland screenshot portal"
        );
    }
    Ok(None)
}

/// Capture a screenshot on a pure Wayland session via `grim` (wlroots) or XDG Screenshot portal.
pub fn capture_wayland(
    target: &ScreenshotTarget,
    format: ImageFormat,
    annotate: &[AnnotateBox],
    max_width: Option<u32>,
) -> Result<RawScreenshot, RpcError> {
    capture_wayland_with_plan(target, None, format, annotate, max_width)
}

/// Capture a screenshot on Wayland using an optional compositor-resolved [`GrimCapturePlan`].
pub fn capture_wayland_with_plan(
    target: &ScreenshotTarget,
    plan: Option<&GrimCapturePlan>,
    format: ImageFormat,
    annotate: &[AnnotateBox],
    max_width: Option<u32>,
) -> Result<RawScreenshot, RpcError> {
    let raw = capture_wayland_raw_with_plan(target, plan)?;
    Box::new(raw).finalize(format, annotate, max_width)
}

/// Compute the deterministic XDG Desktop Portal request object path per the portal spec.
#[must_use]
pub fn portal_request_path(unique_name: &str, handle_token: &str) -> String {
    let sender = unique_name.trim_start_matches(':').replace('.', "_");
    format!("/org/freedesktop/portal/desktop/request/{sender}/{handle_token}")
}

/// Decode a `file://` URI (handling percent-encoded UTF-8 bytes such as `%20`).
#[must_use]
pub fn decode_file_uri(uri: &str) -> String {
    let raw = uri
        .strip_prefix("file://localhost")
        .or_else(|| uri.strip_prefix("file://"))
        .unwrap_or(uri);
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn portal_screenshot_bytes() -> Result<Vec<u8>, RpcError> {
    block_on_dbus(async {
        let conn = Connection::session().await.map_err(|e| {
            RpcError::with_next(
                ErrorCode::BackendError,
                format!("session D-Bus unavailable for Wayland screenshot portal: {e}"),
                "Run inside a Wayland session with xdg-desktop-portal, install grim, or run desktopd --xvfb.",
            )
        })?;
        let unique_name = conn
            .unique_name()
            .map(|n| n.as_str().to_string())
            .ok_or_else(|| {
                RpcError::new(
                    ErrorCode::BackendError,
                    "session D-Bus connection has no unique name",
                )
            })?;

        let token = format!("agent_desktop_{}", Uuid::new_v4().simple());
        let expected_path = portal_request_path(&unique_name, &token);

        // Subscribe to Request.Response BEFORE invoking Screenshot to avoid missing fast responses.
        let req_proxy = uncached_proxy(
            &conn,
            "org.freedesktop.portal.Desktop",
            &expected_path,
            "org.freedesktop.portal.Request",
        )
        .await?;
        let mut stream = req_proxy.receive_signal("Response").await.map_err(|e| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("portal signal subscribe error: {e}"),
            )
        })?;

        let proxy = uncached_proxy(
            &conn,
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.Screenshot",
        )
        .await?;

        let mut opts: HashMap<&str, Variant<'_>> = HashMap::new();
        opts.insert("handle_token", Variant::from(token.as_str()));
        opts.insert("interactive", Variant::from(false));

        let actual_path: OwnedObjectPath =
            proxy.call("Screenshot", &("", opts)).await.map_err(|e| {
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("portal Screenshot call failed: {e}"),
                )
            })?;

        // Fallback if an older portal returns a non-standard request path.
        if actual_path.as_str() != expected_path {
            let alt_proxy = uncached_proxy(
                &conn,
                "org.freedesktop.portal.Desktop",
                actual_path.as_str(),
                "org.freedesktop.portal.Request",
            )
            .await?;
            stream = alt_proxy.receive_signal("Response").await.map_err(|e| {
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("portal signal subscribe error: {e}"),
                )
            })?;
        }

        use futures_util::StreamExt as _;
        let sig = tokio::time::timeout(std::time::Duration::from_secs(6), stream.next())
            .await
            .map_err(|_| {
                RpcError::new(
                    ErrorCode::Timeout,
                    "timed out waiting for Wayland screenshot portal response",
                )
            })?
            .ok_or_else(|| {
                RpcError::new(
                    ErrorCode::BackendError,
                    "Wayland screenshot portal stream closed",
                )
            })?;

        let (response, results): (u32, HashMap<String, zbus::OwnedVariant>) =
            sig.body().deserialize().map_err(|e| {
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("decode portal response failed: {e}"),
                )
            })?;
        if response != 0 {
            return Err(RpcError::with_next(
                ErrorCode::PermissionDenied,
                format!("Wayland screenshot portal rejected capture (code {response})"),
                "Allow non-interactive screenshot permission for desktopd in your compositor portal settings.",
            ));
        }

        let uri = results
            .get("uri")
            .and_then(|v| <&str>::try_from(v).ok())
            .ok_or_else(|| {
                RpcError::new(
                    ErrorCode::BackendError,
                    "Wayland screenshot portal returned no image URI",
                )
            })?;
        let path = decode_file_uri(uri);
        let bytes = std::fs::read(&path).map_err(|e| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("failed to read portal screenshot {path}: {e}"),
            )
        })?;
        let _ = std::fs::remove_file(&path);
        Ok(bytes)
    })
}

pub fn read_wayland_clipboard() -> Result<String, RpcError> {
    read_wayland_clipboard_with(OsStr::new("wl-paste"), WAYLAND_CLIPBOARD_TIMEOUT)
}

fn read_wayland_clipboard_with(bin: &OsStr, timeout: Duration) -> Result<String, RpcError> {
    let mut cmd = Command::new(bin);
    cmd.args(["--no-newline", "--type", "text/plain"]);
    let out = match run_command_with_timeout(
        cmd,
        None,
        OutputMode::Capture {
            max_bytes: CLIPBOARD_MAX_OUTPUT_BYTES,
        },
        timeout,
    ) {
        Ok(out) => out,
        Err(SubprocessError::TimedOut {
            timeout: elapsed,
            pid,
        }) => {
            tracing::warn!(
                tool = "wl-paste",
                pid,
                timeout_ms = elapsed.as_millis(),
                "Wayland clipboard read helper timed out"
            );
            return Err(timeout_rpc_error(
                "wl-paste",
                elapsed,
                "The Wayland clipboard owner did not respond in time; check whether the source application is frozen or retry.",
            ));
        }
        Err(err) => {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("wl-paste failed: {err}"),
                "Install wl-clipboard (`sudo apt install wl-clipboard`).",
            ));
        }
    };
    if !out.status.success() {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "wl-paste returned non-zero status (clipboard may be empty or non-text)",
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub fn write_wayland_clipboard(text: &str) -> Result<(), RpcError> {
    write_wayland_clipboard_with(OsStr::new("wl-copy"), text, WAYLAND_CLIPBOARD_TIMEOUT)
}

fn write_wayland_clipboard_with(
    bin: &OsStr,
    text: &str,
    timeout: Duration,
) -> Result<(), RpcError> {
    let mut cmd = Command::new(bin);
    cmd.args(["--type", "text/plain;charset=utf-8"]);
    // Preserve Stdio::null() on stdout/stderr so wl-copy's forked selection-owner child
    // never holds captured pipes open after the parent exits.
    let out = match run_command_with_timeout(cmd, Some(text.as_bytes()), OutputMode::Null, timeout)
    {
        Ok(out) => out,
        Err(SubprocessError::TimedOut {
            timeout: elapsed,
            pid,
        }) => {
            tracing::warn!(
                tool = "wl-copy",
                pid,
                timeout_ms = elapsed.as_millis(),
                "Wayland clipboard write helper timed out"
            );
            return Err(timeout_rpc_error(
                "wl-copy",
                elapsed,
                "The Wayland compositor or wl-copy did not respond in time; verify WAYLAND_DISPLAY is active and retry.",
            ));
        }
        Err(SubprocessError::Spawn(err)) => {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("wl-copy failed: {err}"),
                "Install wl-clipboard (`sudo apt install wl-clipboard`).",
            ));
        }
        Err(SubprocessError::Wait(err)) => {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("wl-copy wait: {err}"),
            ));
        }
    };
    if !out.status.success() {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "wl-copy exited with non-zero status",
        ));
    }
    if let Some(err) = out.stdin_error {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!("wl-copy write failed: {err}"),
        ));
    }
    Ok(())
}

pub fn clear_wayland_clipboard() -> Result<(), RpcError> {
    clear_wayland_clipboard_with(OsStr::new("wl-copy"), WAYLAND_CLIPBOARD_TIMEOUT)
}

fn clear_wayland_clipboard_with(bin: &OsStr, timeout: Duration) -> Result<(), RpcError> {
    let mut cmd = Command::new(bin);
    cmd.arg("--clear");
    let out = match run_command_with_timeout(cmd, None, OutputMode::Null, timeout) {
        Ok(out) => out,
        Err(SubprocessError::TimedOut {
            timeout: elapsed,
            pid,
        }) => {
            tracing::warn!(
                tool = "wl-copy --clear",
                pid,
                timeout_ms = elapsed.as_millis(),
                "Wayland clipboard clear helper timed out"
            );
            return Err(timeout_rpc_error(
                "wl-copy --clear",
                elapsed,
                "The Wayland compositor or wl-copy did not respond in time; verify WAYLAND_DISPLAY is active and retry.",
            ));
        }
        Err(err) => {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("wl-copy --clear failed: {err}"),
                "Install wl-clipboard (`sudo apt install wl-clipboard`).",
            ));
        }
    };
    if !out.status.success() {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "wl-copy --clear exited with non-zero status",
        ));
    }
    Ok(())
}

/// Position the Wayland pointer at exact logical global coordinates: uses Hyprland's native
/// `movecursor` dispatcher when available (propagating real compositor errors instead of silently
/// drifting through `ydotool --absolute`), falling back to `ydotool mousemove --absolute` on other
/// Wayland compositors.
fn position_wayland_cursor(point: Point) -> Result<&'static str, RpcError> {
    if crate::hyprland::is_hyprland() {
        crate::hyprland::move_cursor(point)?;
        return Ok("hyprctl");
    }
    if !command_exists("ydotool") {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland pointer movement requires ydotool (or Hyprland movecursor)",
            "Install and start ydotoold/ydotool, use AT-SPI2 semantic refs, or run `desktopd --xvfb`.",
        ));
    }
    run_ydotool(&[
        "mousemove",
        "--absolute",
        "-x",
        &format!("{}", point.x.round() as i32),
        "-y",
        &format!("{}", point.y.round() as i32),
    ])?;
    Ok("ydotool")
}

/// Linux evdev keycodes for modifier keys pressed around `ydotool` pointer actions.
fn ydotool_modifier_codes(mods: Modifiers) -> Vec<&'static str> {
    let mut codes = Vec::new();
    if mods.ctrl {
        codes.push("29"); // KEY_LEFTCTRL
    }
    if mods.shift {
        codes.push("42"); // KEY_LEFTSHIFT
    }
    if mods.alt {
        codes.push("56"); // KEY_LEFTALT
    }
    if mods.cmd {
        codes.push("125"); // KEY_LEFTMETA
    }
    codes
}

/// Hold `mods` via `ydotool key` across `action`, always releasing any pressed modifiers afterwards.
fn with_ydotool_modifiers<T>(
    mods: Modifiers,
    action: impl FnOnce() -> Result<T, RpcError>,
) -> Result<T, RpcError> {
    let codes = ydotool_modifier_codes(mods);
    if codes.is_empty() {
        return action();
    }
    let mut pressed = Vec::with_capacity(codes.len());
    for code in codes {
        let down = format!("{code}:1");
        if let Err(err) = run_ydotool(&["key", &down]) {
            for p in pressed.into_iter().rev() {
                let up = format!("{p}:0");
                let _ = run_ydotool(&["key", &up]);
            }
            return Err(err);
        }
        pressed.push(code);
    }
    let res = action();
    let mut release_err = None;
    for p in pressed.into_iter().rev() {
        let up = format!("{p}:0");
        if let Err(err) = run_ydotool(&["key", &up])
            && release_err.is_none()
        {
            release_err = Some(err);
        }
    }
    let val = res?;
    if let Some(err) = release_err {
        return Err(err);
    }
    Ok(val)
}

/// Click a point on Wayland via Hyprland cursor placement + `ydotool` button events (or pure `ydotool`).
pub fn wayland_click_point(
    point: Point,
    button: MouseButton,
    count: u8,
    mods: Modifiers,
) -> Result<StepExecInfo, RpcError> {
    if !command_exists("ydotool") {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland pointer injection requires ydotool (or an X11/Xvfb session)",
            "Install and start ydotoold/ydotool, use AT-SPI2 semantic refs, or run `desktopd --xvfb`.",
        ));
    }
    let mover = position_wayland_cursor(point)?;
    let code = match button {
        MouseButton::Left => "0xC0",
        MouseButton::Right => "0xC1",
        MouseButton::Middle => "0xC2",
    };
    with_ydotool_modifiers(mods, || {
        for _ in 0..count.max(1) {
            run_ydotool(&["click", code])?;
        }
        Ok(())
    })?;
    Ok(StepExecInfo {
        detail: format!(
            "{mover}+ydotool clicked ({:.0},{:.0}) x{}",
            point.x,
            point.y,
            count.max(1)
        ),
        used_background: false,
    })
}

pub fn wayland_hover_point(point: Point) -> Result<StepExecInfo, RpcError> {
    let mover = position_wayland_cursor(point)?;
    Ok(StepExecInfo {
        detail: format!("{mover} hovered ({:.0},{:.0})", point.x, point.y),
        used_background: false,
    })
}

pub fn wayland_drag(
    stop: &AtomicBool,
    from: Point,
    to: Point,
    mods: Modifiers,
) -> Result<StepExecInfo, RpcError> {
    crate::check_stop_flag(stop)?;
    if !command_exists("ydotool") {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland pointer drag requires ydotool",
            "Install and start ydotoold/ydotool or run under X11/Xvfb.",
        ));
    }
    let mover = position_wayland_cursor(from)?;
    with_ydotool_modifiers(mods, || {
        run_ydotool(&["click", "0x40"])?; // Left button down
        let drag_res = (|| -> Result<(), RpcError> {
            let steps = 4u32;
            for step in 1..=steps {
                crate::check_stop_flag(stop)?;
                let frac = f64::from(step) / f64::from(steps);
                let pt = Point {
                    x: from.x + (to.x - from.x) * frac,
                    y: from.y + (to.y - from.y) * frac,
                };
                let _ = position_wayland_cursor(pt)?;
                sleep_abortable(stop, Duration::from_millis(12))?;
            }
            Ok(())
        })();
        let release_res = run_ydotool(&["click", "0x80"]); // Always release left button
        drag_res?;
        release_res?;
        Ok(())
    })?;
    Ok(StepExecInfo {
        detail: format!(
            "{mover}+ydotool dragged ({:.0},{:.0}) -> ({:.0},{:.0})",
            from.x, from.y, to.x, to.y
        ),
        used_background: false,
    })
}

pub fn wayland_scroll(
    point: Point,
    direction: ScrollDirection,
    amount: u32,
) -> Result<StepExecInfo, RpcError> {
    if !command_exists("ydotool") {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland scroll requires ydotool",
            "Install ydotool/ydotoold or run under X11/Xvfb.",
        ));
    }
    let mover = position_wayland_cursor(point)?;
    let amt = amount.clamp(1, 50) as i32;
    let (dx, dy) = match direction {
        ScrollDirection::Up => (0, amt),
        ScrollDirection::Down => (0, -amt),
        ScrollDirection::Left => (-amt, 0),
        ScrollDirection::Right => (amt, 0),
    };
    run_ydotool(&[
        "mousemove",
        "--wheel",
        "-x",
        &dx.to_string(),
        "-y",
        &dy.to_string(),
    ])?;
    Ok(StepExecInfo {
        detail: format!("{mover}+ydotool scrolled {:?} x{}", direction, amount),
        used_background: false,
    })
}

pub fn wayland_type_text(text: &str) -> Result<StepExecInfo, RpcError> {
    if command_exists("wtype") {
        let status = run_wtype_with(OsStr::new("wtype"), &["--", text], WAYLAND_INPUT_TIMEOUT)?;
        if status.success() {
            return Ok(StepExecInfo {
                detail: format!("wtype entered {} chars", text.chars().count()),
                used_background: false,
            });
        }
    }
    if command_exists("ydotool") {
        run_ydotool(&["type", "--", text])?;
        return Ok(StepExecInfo {
            detail: format!("ydotool typed {} chars", text.chars().count()),
            used_background: false,
        });
    }
    Err(RpcError::with_next(
        ErrorCode::BackendError,
        "pure Wayland text typing requires wtype or ydotool (or AT-SPI2 EditableText)",
        "Install wtype or ydotool, pass a ref with EditableText support, or run `desktopd --xvfb`.",
    ))
}

fn sleep_abortable(stop: &AtomicBool, dur: Duration) -> Result<(), RpcError> {
    let deadline = Instant::now() + dur;
    loop {
        crate::check_stop_flag(stop)?;
        let now = Instant::now();
        if now >= deadline {
            return Ok(());
        }
        let step = deadline
            .saturating_duration_since(now)
            .min(Duration::from_millis(10));
        std::thread::sleep(step);
    }
}

/// Save clipboard, write `text` via `wl-copy`, send `Ctrl+V` via `wtype`, and restore or clear clipboard.
pub fn wayland_paste_text(stop: &AtomicBool, text: &str) -> Result<StepExecInfo, RpcError> {
    crate::check_stop_flag(stop)?;
    if !command_exists("wl-copy") {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland clipboard paste requires wl-copy (wl-clipboard)",
            "Install wl-clipboard (`sudo apt install wl-clipboard`), use method=\"type\", or run `desktopd --xvfb`.",
        ));
    }
    if !command_exists("wtype") {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland clipboard paste requires wtype to send Ctrl+V",
            "Install wtype, use method=\"type\", or run `desktopd --xvfb`.",
        ));
    }
    wayland_paste_text_with(
        stop,
        text,
        || {
            if command_exists("wl-paste") {
                read_wayland_clipboard().ok()
            } else {
                None
            }
        },
        write_wayland_clipboard,
        clear_wayland_clipboard,
        |combo| wayland_key_combo(combo, 1).map(|_| ()),
        |dur| sleep_abortable(stop, dur),
    )
}

fn wayland_paste_text_with<FRead, FWrite, FClear, FPaste, FSettle>(
    stop: &AtomicBool,
    text: &str,
    read_clip: FRead,
    mut write_clip: FWrite,
    clear_clip: FClear,
    send_paste_combo: FPaste,
    mut settle: FSettle,
) -> Result<StepExecInfo, RpcError>
where
    FRead: FnOnce() -> Option<String>,
    FWrite: FnMut(&str) -> Result<(), RpcError>,
    FClear: FnOnce() -> Result<(), RpcError>,
    FPaste: FnOnce(KeyCombo) -> Result<(), RpcError>,
    FSettle: FnMut(Duration) -> Result<(), RpcError>,
{
    crate::check_stop_flag(stop)?;
    let prev = read_clip();
    write_clip(text)?;
    let paste_res = (|| -> Result<(), RpcError> {
        settle(Duration::from_millis(20))?;
        send_paste_combo(KeyCombo {
            key: KeyCode::V,
            modifiers: Modifiers {
                ctrl: true,
                ..Modifiers::default()
            },
        })?;
        settle(Duration::from_millis(45))?;
        Ok(())
    })();
    if let Some(old) = prev {
        let _ = write_clip(&old);
    } else {
        let _ = clear_clip();
    }
    paste_res?;
    Ok(StepExecInfo {
        detail: format!("wl-clipboard pasted {} chars", text.chars().count()),
        used_background: false,
    })
}

/// Enter text on a pure Wayland session respecting `TextMethod` (`Type`, `Paste`, or `Auto`).
pub fn wayland_enter_text(
    stop: &AtomicBool,
    text: &str,
    method: TextMethod,
) -> Result<StepExecInfo, RpcError> {
    wayland_enter_text_with(
        stop,
        text,
        method,
        || wayland_type_text(text),
        || wayland_paste_text(stop, text),
    )
}

fn wayland_enter_text_with<FType, FPaste>(
    stop: &AtomicBool,
    text: &str,
    method: TextMethod,
    type_text: FType,
    paste_text: FPaste,
) -> Result<StepExecInfo, RpcError>
where
    FType: FnOnce() -> Result<StepExecInfo, RpcError>,
    FPaste: FnOnce() -> Result<StepExecInfo, RpcError>,
{
    crate::check_stop_flag(stop)?;
    let is_short_single_line_ascii =
        text.len() <= 16 && text.is_ascii() && !text.contains('\n') && !text.contains('\r');
    match method {
        TextMethod::Type => type_text(),
        TextMethod::Paste => paste_text(),
        TextMethod::Auto | TextMethod::Ax => {
            if is_short_single_line_ascii {
                type_text()
            } else {
                match paste_text() {
                    Ok(info) => Ok(info),
                    Err(err) if err.code == ErrorCode::StoppedByUser => Err(err),
                    Err(_) => {
                        crate::check_stop_flag(stop)?;
                        type_text()
                    }
                }
            }
        }
    }
}

/// Exact XKB keysym names accepted by `wtype -k <name>`.
#[must_use]
pub fn xkb_keysym_name(key: KeyCode) -> &'static str {
    match key {
        KeyCode::A => "a",
        KeyCode::B => "b",
        KeyCode::C => "c",
        KeyCode::D => "d",
        KeyCode::E => "e",
        KeyCode::F => "f",
        KeyCode::G => "g",
        KeyCode::H => "h",
        KeyCode::I => "i",
        KeyCode::J => "j",
        KeyCode::K => "k",
        KeyCode::L => "l",
        KeyCode::M => "m",
        KeyCode::N => "n",
        KeyCode::O => "o",
        KeyCode::P => "p",
        KeyCode::Q => "q",
        KeyCode::R => "r",
        KeyCode::S => "s",
        KeyCode::T => "t",
        KeyCode::U => "u",
        KeyCode::V => "v",
        KeyCode::W => "w",
        KeyCode::X => "x",
        KeyCode::Y => "y",
        KeyCode::Z => "z",
        KeyCode::Digit0 => "0",
        KeyCode::Digit1 => "1",
        KeyCode::Digit2 => "2",
        KeyCode::Digit3 => "3",
        KeyCode::Digit4 => "4",
        KeyCode::Digit5 => "5",
        KeyCode::Digit6 => "6",
        KeyCode::Digit7 => "7",
        KeyCode::Digit8 => "8",
        KeyCode::Digit9 => "9",
        KeyCode::Minus => "minus",
        KeyCode::Equal => "equal",
        KeyCode::LeftBracket => "bracketleft",
        KeyCode::RightBracket => "bracketright",
        KeyCode::Backslash => "backslash",
        KeyCode::Semicolon => "semicolon",
        KeyCode::Quote => "apostrophe",
        KeyCode::Comma => "comma",
        KeyCode::Period => "period",
        KeyCode::Slash => "slash",
        KeyCode::Grave => "grave",
        KeyCode::Return => "Return",
        KeyCode::Tab => "Tab",
        KeyCode::Space => "space",
        KeyCode::Backspace => "BackSpace",
        KeyCode::Delete => "Delete",
        KeyCode::Escape => "Escape",
        KeyCode::Home => "Home",
        KeyCode::End => "End",
        KeyCode::PageUp => "Page_Up",
        KeyCode::PageDown => "Page_Down",
        KeyCode::Left => "Left",
        KeyCode::Right => "Right",
        KeyCode::Up => "Up",
        KeyCode::Down => "Down",
        KeyCode::F1 => "F1",
        KeyCode::F2 => "F2",
        KeyCode::F3 => "F3",
        KeyCode::F4 => "F4",
        KeyCode::F5 => "F5",
        KeyCode::F6 => "F6",
        KeyCode::F7 => "F7",
        KeyCode::F8 => "F8",
        KeyCode::F9 => "F9",
        KeyCode::F10 => "F10",
        KeyCode::F11 => "F11",
        KeyCode::F12 => "F12",
    }
}

pub fn wayland_key_combo(combo: KeyCombo, repeat: u8) -> Result<StepExecInfo, RpcError> {
    if !command_exists("wtype") {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland key combos require wtype (or X11/XWayland/Xvfb)",
            "Install wtype or run under X11/Xvfb.",
        ));
    }
    let key_name = xkb_keysym_name(combo.key);
    let mut args: Vec<&str> = Vec::new();
    if combo.modifiers.ctrl {
        args.extend(["-M", "ctrl"]);
    }
    if combo.modifiers.alt {
        args.extend(["-M", "alt"]);
    }
    if combo.modifiers.shift {
        args.extend(["-M", "shift"]);
    }
    if combo.modifiers.cmd {
        args.extend(["-M", "logo"]);
    }
    args.extend(["-k", key_name]);
    if combo.modifiers.cmd {
        args.extend(["-m", "logo"]);
    }
    if combo.modifiers.shift {
        args.extend(["-m", "shift"]);
    }
    if combo.modifiers.alt {
        args.extend(["-m", "alt"]);
    }
    if combo.modifiers.ctrl {
        args.extend(["-m", "ctrl"]);
    }

    let count = repeat.max(1);
    for _ in 0..count {
        let status = run_wtype_with(OsStr::new("wtype"), &args, WAYLAND_INPUT_TIMEOUT)?;
        if !status.success() {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("wtype exited with non-zero status for {key_name}"),
            ));
        }
    }
    Ok(StepExecInfo {
        detail: format!("wtype pressed {key_name} x{count}"),
        used_background: false,
    })
}

fn run_wtype_with(bin: &OsStr, args: &[&str], timeout: Duration) -> Result<ExitStatus, RpcError> {
    let mut cmd = Command::new(bin);
    cmd.args(args);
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
                tool = "wtype",
                pid,
                timeout_ms = elapsed.as_millis(),
                "Wayland keyboard helper timed out"
            );
            return Err(timeout_rpc_error(
                "wtype",
                elapsed,
                "Check whether the Wayland compositor supports virtual-keyboard input and is responsive, or retry with ydotool / Xvfb.",
            ));
        }
        Err(err) => {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("wtype failed: {err}"),
            ));
        }
    };
    Ok(out.status)
}

fn run_ydotool(args: &[&str]) -> Result<(), RpcError> {
    run_ydotool_with(OsStr::new("ydotool"), args, WAYLAND_INPUT_TIMEOUT)
}

fn run_ydotool_with(bin: &OsStr, args: &[&str], timeout: Duration) -> Result<(), RpcError> {
    let mut cmd = Command::new(bin);
    cmd.args(args);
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
                tool = "ydotool",
                pid,
                timeout_ms = elapsed.as_millis(),
                "Wayland input helper timed out"
            );
            return Err(timeout_rpc_error(
                "ydotool",
                elapsed,
                "Ensure ydotoold is running and responsive with /dev/uinput access, or run under X11/Xvfb.",
            ));
        }
        Err(err) => {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("ydotool failed: {err}"),
            ));
        }
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let detail = stderr.trim();
        let msg = if detail.is_empty() {
            format!("ydotool {:?} exited with {}", args, out.status)
        } else {
            format!("ydotool {:?} exited with {}: {detail}", args, out.status)
        };
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            msg,
            "Ensure ydotoold is running and your user has access to /dev/uinput.",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_xkb_keysym_names_and_decodes_portal_uris() {
        assert_eq!(xkb_keysym_name(KeyCode::A), "a");
        assert_eq!(xkb_keysym_name(KeyCode::Digit0), "0");
        assert_eq!(xkb_keysym_name(KeyCode::Backspace), "BackSpace");
        assert_eq!(xkb_keysym_name(KeyCode::Space), "space");
        assert_eq!(xkb_keysym_name(KeyCode::PageUp), "Page_Up");
        assert_eq!(xkb_keysym_name(KeyCode::Quote), "apostrophe");

        assert_eq!(
            portal_request_path(":1.42", "tok123"),
            "/org/freedesktop/portal/desktop/request/1_42/tok123"
        );
        assert_eq!(
            decode_file_uri("file:///tmp/Screenshot%20from%202026.png"),
            "/tmp/Screenshot from 2026.png"
        );
        assert_eq!(
            decode_file_uri("file://localhost/tmp/caf%C3%A9.png"),
            "/tmp/café.png"
        );
    }

    #[test]
    fn sleep_abortable_returns_stopped_immediately_when_stop_latched() {
        let stopped = AtomicBool::new(true);
        let t0 = Instant::now();
        let err = sleep_abortable(&stopped, Duration::from_millis(200)).unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(t0.elapsed() < Duration::from_millis(50));

        let running = AtomicBool::new(false);
        sleep_abortable(&running, Duration::from_millis(5)).unwrap();
    }

    #[test]
    fn wayland_paste_saves_pastes_and_restores_clipboard_even_on_error_or_stop() {
        use std::sync::atomic::Ordering;

        let stop = AtomicBool::new(false);
        let log = std::cell::RefCell::new(Vec::new());

        // 1. Happy path: reads previous clipboard, writes text, settles, sends Ctrl+V, settles, restores.
        let info = wayland_paste_text_with(
            &stop,
            "hello café",
            || {
                log.borrow_mut().push("read".into());
                Some("previous".into())
            },
            |s| {
                log.borrow_mut().push(format!("write({s})"));
                Ok(())
            },
            || {
                log.borrow_mut().push("clear".into());
                Ok(())
            },
            |combo| {
                assert_eq!(combo.key, KeyCode::V);
                assert!(combo.modifiers.ctrl);
                log.borrow_mut().push("ctrl+v".into());
                Ok(())
            },
            |dur| {
                log.borrow_mut()
                    .push(format!("sleep({}ms)", dur.as_millis()));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(info.detail, "wl-clipboard pasted 10 chars");
        assert!(!info.used_background);
        assert_eq!(
            log.into_inner(),
            vec![
                "read",
                "write(hello café)",
                "sleep(20ms)",
                "ctrl+v",
                "sleep(45ms)",
                "write(previous)",
            ]
        );

        // 2. Empty/non-text prior clipboard clears pasted text via wl-copy --clear instead of
        //    leaving sensitive text lingering on the clipboard.
        let mut cleared = false;
        let info_empty = wayland_paste_text_with(
            &stop,
            "s3cr3t",
            || None,
            |_| Ok(()),
            || {
                cleared = true;
                Ok(())
            },
            |_| Ok(()),
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(info_empty.detail, "wl-clipboard pasted 6 chars");
        assert!(cleared);

        // 3. Ctrl+V error still restores previous clipboard before propagating Err.
        let writes = std::cell::RefCell::new(Vec::new());
        let err = wayland_paste_text_with(
            &stop,
            "new",
            || Some("orig".into()),
            |s| {
                writes.borrow_mut().push(s.to_string());
                Ok(())
            },
            || unreachable!("should restore previous text, not clear"),
            |_| Err(RpcError::new(ErrorCode::BackendError, "wtype failed")),
            |_| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert_eq!(writes.into_inner(), vec!["new", "orig"]);

        // 4. Stop latched before paste never touches clipboard.
        let stopped = AtomicBool::new(true);
        let err = wayland_paste_text_with(
            &stopped,
            "new",
            || unreachable!("must not read clipboard when stopped"),
            |_| unreachable!("must not write clipboard when stopped"),
            || unreachable!("must not clear clipboard when stopped"),
            |_| unreachable!("must not send Ctrl+V when stopped"),
            |_| unreachable!("must not sleep when stopped"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 5. Stop latched during pre-paste settle aborts before Ctrl+V and still restores clipboard.
        let mid_stop = AtomicBool::new(false);
        let writes_mid = std::cell::RefCell::new(Vec::new());
        let err = wayland_paste_text_with(
            &mid_stop,
            "new",
            || Some("orig".into()),
            |s| {
                writes_mid.borrow_mut().push(s.to_string());
                Ok(())
            },
            || unreachable!("should restore previous text, not clear"),
            |_| unreachable!("must not send Ctrl+V after stop"),
            |_| {
                mid_stop.store(true, Ordering::Release);
                Err(RpcError::new(ErrorCode::StoppedByUser, "stopped"))
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert_eq!(writes_mid.into_inner(), vec!["new", "orig"]);
    }

    #[test]
    fn wayland_enter_text_dispatches_type_paste_and_auto_cleanly() {
        use std::sync::atomic::Ordering;

        let stop = AtomicBool::new(false);
        let mk = |label: &str| {
            Ok(StepExecInfo {
                detail: label.into(),
                used_background: false,
            })
        };

        // 0. Pre-latched stop aborts immediately before type or paste.
        let stopped = AtomicBool::new(true);
        let err = wayland_enter_text_with(
            &stopped,
            "hi",
            TextMethod::Type,
            || unreachable!("must not type when stop is latched"),
            || unreachable!("must not paste when stop is latched"),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 1. Explicit Type never invokes paste, even for long/non-ASCII/multiline text.
        let info = wayland_enter_text_with(
            &stop,
            "long multiline\n🚀 text exceeding sixteen bytes",
            TextMethod::Type,
            || mk("typed"),
            || unreachable!("Type must not paste"),
        )
        .unwrap();
        assert_eq!(info.detail, "typed");

        // 2. Explicit Paste invokes paste and propagates errors without falling back to type.
        let info = wayland_enter_text_with(
            &stop,
            "hi",
            TextMethod::Paste,
            || unreachable!("Paste must not type"),
            || mk("pasted"),
        )
        .unwrap();
        assert_eq!(info.detail, "pasted");

        let err = wayland_enter_text_with(
            &stop,
            "hi",
            TextMethod::Paste,
            || unreachable!("Paste must not fall back to type"),
            || Err(RpcError::new(ErrorCode::BackendError, "wl-copy missing")),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);

        // 3. Auto uses type for short single-line ASCII and paste for long/multiline/Unicode text.
        let short_auto = wayland_enter_text_with(
            &stop,
            "hello world",
            TextMethod::Auto,
            || mk("typed"),
            || unreachable!("short single-line ASCII Auto should type"),
        )
        .unwrap();
        assert_eq!(short_auto.detail, "typed");

        for text in ["line1\nline2", "café", "more than sixteen ascii chars"] {
            let pasted_auto = wayland_enter_text_with(
                &stop,
                text,
                TextMethod::Auto,
                || unreachable!("paste succeeded; should not type"),
                || mk("pasted"),
            )
            .unwrap();
            assert_eq!(pasted_auto.detail, "pasted");

            // Auto falls back to type on BackendError when paste tools are unavailable.
            let fallback_auto = wayland_enter_text_with(
                &stop,
                text,
                TextMethod::Auto,
                || mk("typed-fallback"),
                || Err(RpcError::new(ErrorCode::BackendError, "wl-copy missing")),
            )
            .unwrap();
            assert_eq!(fallback_auto.detail, "typed-fallback");

            // Auto propagates StoppedByUser immediately instead of falling back to type.
            let stopped_auto = wayland_enter_text_with(
                &stop,
                text,
                TextMethod::Auto,
                || unreachable!("must not fall back to type after user stop"),
                || Err(RpcError::new(ErrorCode::StoppedByUser, "stopped")),
            )
            .unwrap_err();
            assert_eq!(stopped_auto.code, ErrorCode::StoppedByUser);

            // Auto re-checks stop after a concurrent BackendError before falling back to type.
            let concurrent_stop = AtomicBool::new(false);
            let concurrent_err = wayland_enter_text_with(
                &concurrent_stop,
                text,
                TextMethod::Auto,
                || unreachable!("must not fall back to type after concurrent stop"),
                || {
                    concurrent_stop.store(true, Ordering::Release);
                    Err(RpcError::new(ErrorCode::BackendError, "wl-copy failed"))
                },
            )
            .unwrap_err();
            assert_eq!(concurrent_err.code, ErrorCode::StoppedByUser);
        }
    }

    #[cfg(unix)]
    fn write_executable_script(
        dir: &std::path::Path,
        name: &str,
        body: &str,
    ) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let path = dir.join(name);
        std::fs::write(&path, body).expect("write test script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod test script");
        path
    }

    #[cfg(unix)]
    #[test]
    fn wayland_helpers_handle_capture_stdin_non_zero_and_timeout_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. grim: valid 1x1 PNG capture, non-zero exit fallback (Ok(None)), and timeout.
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([10, 20, 30, 255]));
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, image::ImageFormat::Png)
                .expect("encode 1x1 png");
        }
        let png_path = dir.path().join("frame.png");
        std::fs::write(&png_path, &png_bytes).expect("write png");

        let grim_ok = write_executable_script(
            dir.path(),
            "grim-ok",
            &format!("#!/bin/sh\ncat '{}'\n", png_path.display()),
        );
        let grim_fail = write_executable_script(dir.path(), "grim-fail", "#!/bin/sh\nexit 1\n");
        let grim_slow =
            write_executable_script(dir.path(), "grim-slow", "#!/bin/sh\nexec sleep 60\n");

        let target = ScreenshotTarget::Display { index: None };
        let frame = capture_grim_with(grim_ok.as_os_str(), &target, Duration::from_secs(2))
            .expect("grim ok")
            .expect("grim frame");
        assert_eq!((frame.width, frame.height), (1, 1));

        let fallback = capture_grim_with(grim_fail.as_os_str(), &target, Duration::from_secs(2))
            .expect("grim non-zero should fall through");
        assert!(fallback.is_none());

        let err =
            match capture_grim_with(grim_slow.as_os_str(), &target, Duration::from_millis(120)) {
                Err(err) => err,
                Ok(_) => panic!("stalled grim must time out"),
            };
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());

        // 2. wl-paste: stdout capture, non-zero exit, and timeout.
        let paste_ok = write_executable_script(
            dir.path(),
            "wl-paste-ok",
            "#!/bin/sh\nprintf 'hello-wayland'\n",
        );
        let paste_fail =
            write_executable_script(dir.path(), "wl-paste-fail", "#!/bin/sh\nexit 1\n");
        let paste_slow =
            write_executable_script(dir.path(), "wl-paste-slow", "#!/bin/sh\nexec sleep 60\n");

        assert_eq!(
            read_wayland_clipboard_with(paste_ok.as_os_str(), Duration::from_secs(2))
                .expect("wl-paste ok"),
            "hello-wayland"
        );
        let err = read_wayland_clipboard_with(paste_fail.as_os_str(), Duration::from_secs(2))
            .expect_err("wl-paste non-zero");
        assert_eq!(err.code, ErrorCode::BackendError);

        let err = read_wayland_clipboard_with(paste_slow.as_os_str(), Duration::from_millis(120))
            .expect_err("wl-paste timeout");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());

        // 3. wl-copy write & --clear: stdin delivery with background fork, non-zero, and timeout.
        let clip_out = dir.path().join("wl-copy.out");
        let bg_pid_file = dir.path().join("wl-copy.bg.pid");
        let copy_ok = write_executable_script(
            dir.path(),
            "wl-copy-ok",
            &format!(
                "#!/bin/sh\nif [ \"$1\" = \"--clear\" ]; then : > '{}'; exit 0; fi\ncat > '{}'\nsleep 30 </dev/null & echo $! > '{}'\nexit 0\n",
                clip_out.display(),
                clip_out.display(),
                bg_pid_file.display()
            ),
        );
        let copy_fail = write_executable_script(dir.path(), "wl-copy-fail", "#!/bin/sh\nexit 1\n");
        let copy_slow =
            write_executable_script(dir.path(), "wl-copy-slow", "#!/bin/sh\nexec sleep 60\n");

        let start = Instant::now();
        write_wayland_clipboard_with(copy_ok.as_os_str(), "copied-text", Duration::from_secs(3))
            .expect("wl-copy write ok");
        if let Ok(bg_pid) = std::fs::read_to_string(&bg_pid_file) {
            let trimmed = bg_pid.trim();
            if !trimmed.is_empty() {
                let _ = Command::new("kill").args(["-9", trimmed]).status();
            }
        }
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(
            std::fs::read_to_string(&clip_out).expect("read copied file"),
            "copied-text"
        );

        clear_wayland_clipboard_with(copy_ok.as_os_str(), Duration::from_secs(2))
            .expect("wl-copy --clear ok");
        assert_eq!(
            std::fs::read_to_string(&clip_out).expect("read cleared file"),
            ""
        );

        let err = write_wayland_clipboard_with(copy_fail.as_os_str(), "x", Duration::from_secs(2))
            .expect_err("wl-copy fail");
        assert_eq!(err.code, ErrorCode::BackendError);

        let err =
            write_wayland_clipboard_with(copy_slow.as_os_str(), "x", Duration::from_millis(120))
                .expect_err("wl-copy write timeout");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());

        let err = clear_wayland_clipboard_with(copy_fail.as_os_str(), Duration::from_secs(2))
            .expect_err("wl-copy --clear fail");
        assert_eq!(err.code, ErrorCode::BackendError);

        let err = clear_wayland_clipboard_with(copy_slow.as_os_str(), Duration::from_millis(120))
            .expect_err("wl-copy --clear timeout");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());

        // 4. wtype & ydotool: normal, non-zero exit, and timeout.
        let tool_ok = write_executable_script(dir.path(), "tool-ok", "#!/bin/sh\nexit 0\n");
        let tool_fail = write_executable_script(dir.path(), "tool-fail", "#!/bin/sh\nexit 2\n");
        let tool_slow =
            write_executable_script(dir.path(), "tool-slow", "#!/bin/sh\nexec sleep 60\n");

        assert!(
            run_wtype_with(tool_ok.as_os_str(), &["--", "hi"], Duration::from_secs(2))
                .expect("wtype ok")
                .success()
        );
        assert!(
            !run_wtype_with(tool_fail.as_os_str(), &["--", "hi"], Duration::from_secs(2))
                .expect("wtype non-zero returns status")
                .success()
        );
        let err = run_wtype_with(
            tool_slow.as_os_str(),
            &["--", "hi"],
            Duration::from_millis(120),
        )
        .expect_err("wtype timeout");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());

        run_ydotool_with(
            tool_ok.as_os_str(),
            &["click", "0xC0"],
            Duration::from_secs(2),
        )
        .expect("ydotool ok");
        let err = run_ydotool_with(
            tool_fail.as_os_str(),
            &["click", "0xC0"],
            Duration::from_secs(2),
        )
        .expect_err("ydotool fail");
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.next.is_some());

        let err = run_ydotool_with(
            tool_slow.as_os_str(),
            &["click", "0xC0"],
            Duration::from_millis(120),
        )
        .expect_err("ydotool timeout");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());
    }

    fn synthetic_pixel(x: u32, y: u32) -> [u8; 4] {
        [
            (x * 17 + 1) as u8,
            (y * 31 + 2) as u8,
            ((x + y) * 13 + 3) as u8,
            255,
        ]
    }

    fn encode_synthetic_png(width: u32, height: u32) -> Vec<u8> {
        let img =
            image::RgbaImage::from_fn(width, height, |x, y| image::Rgba(synthetic_pixel(x, y)));
        let mut png_bytes = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut png_bytes);
        img.write_to(&mut cursor, image::ImageFormat::Png)
            .expect("encode synthetic png");
        png_bytes
    }

    fn assert_cropped_pixels(frame: &LinuxRawFrame, origin_x: u32, origin_y: u32) {
        assert_eq!(
            frame.rgba.len(),
            (frame.width as usize) * (frame.height as usize) * 4
        );
        for dy in 0..frame.height {
            for dx in 0..frame.width {
                let off = ((dy * frame.width + dx) * 4) as usize;
                assert_eq!(
                    &frame.rgba[off..off + 4],
                    &synthetic_pixel(origin_x + dx, origin_y + dy),
                    "pixel mismatch at cropped ({dx}, {dy}) from source ({}, {})",
                    origin_x + dx,
                    origin_y + dy
                );
            }
        }
    }

    #[test]
    fn portal_fallback_crops_in_bounds_and_preserves_full_display_captures() {
        let png = encode_synthetic_png(8, 6);

        // Full display target keeps full frame and bounds.
        let full = capture_wayland_raw_with(
            &ScreenshotTarget::Display { index: None },
            || Ok(None),
            || Ok(png.clone()),
        )
        .expect("full portal capture");
        assert_eq!((full.width, full.height), (8, 6));
        assert_eq!(
            full.display_bounds,
            Rect {
                x: 0.0,
                y: 0.0,
                width: 8.0,
                height: 6.0,
            }
        );
        assert_cropped_pixels(&full, 0, 0);

        // In-bounds region crops exact pixels and updates width, height, and display_bounds.
        let region_target = ScreenshotTarget::Region {
            x: 2.0,
            y: 1.0,
            width: 4.0,
            height: 3.0,
            display: None,
        };
        let cropped = capture_wayland_raw_with(&region_target, || Ok(None), || Ok(png.clone()))
            .expect("in-bounds region crop");
        assert_eq!((cropped.width, cropped.height), (4, 3));
        assert_eq!(
            cropped.display_bounds,
            Rect {
                x: 2.0,
                y: 1.0,
                width: 4.0,
                height: 3.0,
            }
        );
        assert_cropped_pixels(&cropped, 2, 1);

        // Coordinate mapping from cropped screenshot back to global screen coords stays exact.
        let pt = desktop_proto::screenshot_to_global(
            cropped.display_bounds,
            cropped.width,
            cropped.height,
            1.0,
            2.0,
        )
        .expect("map cropped coords");
        assert_eq!(pt, Point { x: 3.0, y: 3.0 });

        // Finalizing the cropped frame encodes the cropped PNG with matching bounds.
        let encoded = Box::new(cropped)
            .finalize(ImageFormat::Png, &[], None)
            .expect("finalize cropped portal frame");
        assert_eq!((encoded.width, encoded.height), (4, 3));
        assert_eq!(
            encoded.display_bounds,
            Rect {
                x: 2.0,
                y: 1.0,
                width: 4.0,
                height: 3.0,
            }
        );

        // When grim succeeds, portal fallback is not invoked.
        let grim_frame = capture_wayland_raw_with(
            &region_target,
            || {
                Ok(Some(LinuxRawFrame {
                    rgba: vec![9, 8, 7, 255],
                    width: 1,
                    height: 1,
                    display_bounds: Rect {
                        x: 2.0,
                        y: 1.0,
                        width: 1.0,
                        height: 1.0,
                    },
                }))
            },
            || unreachable!("portal must not run when grim succeeds"),
        )
        .expect("grim fast path");
        assert_eq!((grim_frame.width, grim_frame.height), (1, 1));
    }

    #[test]
    fn portal_fallback_clips_partially_offscreen_regions() {
        let png = encode_synthetic_png(8, 6);

        // Negative origin partially off top-left: (-2, -1) 5x4 -> (0, 0) 3x3.
        let top_left = capture_wayland_raw_with(
            &ScreenshotTarget::Region {
                x: -2.0,
                y: -1.0,
                width: 5.0,
                height: 4.0,
                display: None,
            },
            || Ok(None),
            || Ok(png.clone()),
        )
        .expect("top-left clipped crop");
        assert_eq!((top_left.width, top_left.height), (3, 3));
        assert_eq!(
            top_left.display_bounds,
            Rect {
                x: 0.0,
                y: 0.0,
                width: 3.0,
                height: 3.0,
            }
        );
        assert_cropped_pixels(&top_left, 0, 0);

        // Overflowing bottom-right: (5, 4) 10x10 -> (5, 4) 3x2.
        let bottom_right = capture_wayland_raw_with(
            &ScreenshotTarget::Region {
                x: 5.0,
                y: 4.0,
                width: 10.0,
                height: 10.0,
                display: None,
            },
            || Ok(None),
            || Ok(png.clone()),
        )
        .expect("bottom-right clipped crop");
        assert_eq!((bottom_right.width, bottom_right.height), (3, 2));
        assert_eq!(
            bottom_right.display_bounds,
            Rect {
                x: 5.0,
                y: 4.0,
                width: 3.0,
                height: 2.0,
            }
        );
        assert_cropped_pixels(&bottom_right, 5, 4);

        // Enclosing full screen: (-5, -5) 20x20 -> (0, 0) 8x6.
        let enclosing = capture_wayland_raw_with(
            &ScreenshotTarget::Region {
                x: -5.0,
                y: -5.0,
                width: 20.0,
                height: 20.0,
                display: None,
            },
            || Ok(None),
            || Ok(png),
        )
        .expect("enclosing clipped crop");
        assert_eq!((enclosing.width, enclosing.height), (8, 6));
        assert_eq!(
            enclosing.display_bounds,
            Rect {
                x: 0.0,
                y: 0.0,
                width: 8.0,
                height: 6.0,
            }
        );
        assert_cropped_pixels(&enclosing, 0, 0);
    }

    #[test]
    fn portal_fallback_rejects_out_of_bounds_and_invalid_regions() {
        let png = encode_synthetic_png(8, 6);

        let out_of_bounds_cases = [
            // Past right edge
            (8.0, 0.0, 4.0, 4.0),
            // Past bottom edge
            (0.0, 6.0, 4.0, 4.0),
            // Completely left of origin
            (-4.0, 0.0, 4.0, 4.0),
            // Completely above origin
            (0.0, -4.0, 4.0, 4.0),
            // Far outside display
            (100.0, 100.0, 10.0, 10.0),
            // Non-positive dimensions
            (1.0, 1.0, 0.0, 2.0),
            (1.0, 1.0, 2.0, -3.0),
            // Non-finite coordinates
            (f64::NAN, 0.0, 2.0, 2.0),
            (0.0, f64::INFINITY, 2.0, 2.0),
        ];

        for (x, y, width, height) in out_of_bounds_cases {
            let err = match capture_wayland_raw_with(
                &ScreenshotTarget::Region {
                    x,
                    y,
                    width,
                    height,
                    display: None,
                },
                || Ok(None),
                || Ok(png.clone()),
            ) {
                Err(err) => err,
                Ok(_) => panic!("expected InvalidInput for ({x}, {y}, {width}, {height})"),
            };
            assert_eq!(
                err.code,
                ErrorCode::InvalidInput,
                "expected InvalidInput for ({x}, {y}, {width}, {height}), got {err:?}"
            );
            assert!(
                err.next.is_some(),
                "expected actionable Next hint for ({x}, {y}, {width}, {height})"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn capture_grim_with_plan_passes_output_flag_and_preserves_logical_bounds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(4, 2, image::Rgba([1, 2, 3, 255]));
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, image::ImageFormat::Png)
                .expect("encode png");
        }
        let png_path = dir.path().join("frame.png");
        let args_path = dir.path().join("args.txt");
        std::fs::write(&png_path, &png_bytes).expect("write png");

        let fake_grim = write_executable_script(
            dir.path(),
            "fake-grim",
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\ncat '{}'\n",
                args_path.display(),
                png_path.display()
            ),
        );
        let plan = GrimCapturePlan {
            output: Some("HEADLESS-1".into()),
            region: None,
            logical_bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            },
        };
        let frame = capture_grim_with_plan(
            fake_grim.as_os_str(),
            &ScreenshotTarget::Display { index: None },
            Some(&plan),
            Duration::from_secs(2),
        )
        .expect("grim plan")
        .expect("frame");
        assert_eq!((frame.width, frame.height), (4, 2));
        assert_eq!(frame.display_bounds, plan.logical_bounds);
        let recorded: Vec<String> = std::fs::read_to_string(&args_path)
            .expect("read args")
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(recorded, vec!["-t", "png", "-o", "HEADLESS-1", "-"]);
    }
}
