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
const WAYLAND_TYPE_MAX_TIMEOUT: Duration = Duration::from_secs(60);
const WAYLAND_PASTE_SETTLE: Duration = Duration::from_millis(150);
const WTYPE_MODIFIER_SETTLE_MS: &str = "20";
const WTYPE_KEY_DELAY_MS: &str = "12";
const YDOTOOL_TYPE_KEY_DELAY_MS: &str = "8";
const YDOTOOL_MODIFIER_RELEASE_TIMEOUT: Duration = Duration::from_millis(500);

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

/// Linux evdev keycodes for modifier keys pressed around `ydotool` pointer and keyboard actions.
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

/// Best-effort evdev key-up for `mods` in reverse order so a failed or timed-out `ydotool`
/// invocation never leaves Ctrl/Shift/Alt/Meta stuck down in the compositor.
fn release_ydotool_modifiers(mods: Modifiers) {
    release_ydotool_modifiers_with(mods, |args| {
        run_ydotool_with_stdin(
            OsStr::new("ydotool"),
            args,
            None,
            YDOTOOL_MODIFIER_RELEASE_TIMEOUT,
        )
    });
}

fn release_ydotool_modifiers_with(
    mods: Modifiers,
    mut run_cmd: impl FnMut(&[&str]) -> Result<(), RpcError>,
) {
    let codes = ydotool_modifier_codes(mods);
    if codes.is_empty() {
        return;
    }
    let mut owned = Vec::with_capacity(1 + codes.len());
    owned.push("key".to_string());
    for code in codes.into_iter().rev() {
        owned.push(format!("{code}:0"));
    }
    let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
    let _ = run_cmd(&refs);
}

fn release_timed_out_ydotool_code(code: &str) {
    let up = format!("{code}:0");
    let _ = run_ydotool_with_stdin(
        OsStr::new("ydotool"),
        &["key", &up],
        None,
        YDOTOOL_MODIFIER_RELEASE_TIMEOUT,
    );
}

/// Hold `mods` via `ydotool key` across `action`, always releasing any pressed modifiers afterwards.
fn with_ydotool_modifiers<T>(
    stop: &AtomicBool,
    mods: Modifiers,
    action: impl FnOnce() -> Result<T, RpcError>,
) -> Result<T, RpcError> {
    with_ydotool_modifiers_with(
        stop,
        mods,
        run_ydotool,
        release_timed_out_ydotool_code,
        |_| action(),
    )
}

fn with_ydotool_modifiers_with<T, F>(
    stop: &AtomicBool,
    mods: Modifiers,
    mut run_cmd: F,
    mut release_timed_out_code: impl FnMut(&str),
    action: impl FnOnce(&mut F) -> Result<T, RpcError>,
) -> Result<T, RpcError>
where
    F: FnMut(&[&str]) -> Result<(), RpcError>,
{
    let codes = ydotool_modifier_codes(mods);
    if codes.is_empty() {
        return action(&mut run_cmd);
    }
    let mut pressed = Vec::with_capacity(codes.len());
    for code in codes {
        if let Err(err) = crate::check_stop_flag(stop) {
            for p in pressed.into_iter().rev() {
                let up = format!("{p}:0");
                let _ = run_cmd(&["key", &up]);
            }
            return Err(err);
        }
        let down = format!("{code}:1");
        if let Err(err) = run_cmd(&["key", &down]) {
            if err.code == ErrorCode::Timeout {
                release_timed_out_code(code);
            }
            for p in pressed.into_iter().rev() {
                let up = format!("{p}:0");
                let _ = run_cmd(&["key", &up]);
            }
            return Err(err);
        }
        pressed.push(code);
    }
    let res = action(&mut run_cmd);
    let mut release_err = None;
    for p in pressed.into_iter().rev() {
        let up = format!("{p}:0");
        if let Err(err) = run_cmd(&["key", &up])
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

struct WaylandClickHooks<FMove, FYdotool, FReleaseTimeout> {
    has_ydotool: bool,
    move_cursor: FMove,
    run_ydotool_cmd: FYdotool,
    release_timed_out_code: FReleaseTimeout,
}

/// Click a point on Wayland via Hyprland cursor placement + `ydotool` button events (or pure `ydotool`).
pub fn wayland_click_point(
    stop: &AtomicBool,
    point: Point,
    button: MouseButton,
    count: u8,
    mods: Modifiers,
) -> Result<StepExecInfo, RpcError> {
    crate::check_stop_flag(stop)?;
    wayland_click_point_with(
        stop,
        point,
        button,
        count,
        mods,
        WaylandClickHooks {
            has_ydotool: command_exists("ydotool"),
            move_cursor: position_wayland_cursor,
            run_ydotool_cmd: run_ydotool,
            release_timed_out_code: release_timed_out_ydotool_code,
        },
    )
}

fn wayland_click_point_with<FMove, FYdotool, FReleaseTimeout>(
    stop: &AtomicBool,
    point: Point,
    button: MouseButton,
    count: u8,
    mods: Modifiers,
    hooks: WaylandClickHooks<FMove, FYdotool, FReleaseTimeout>,
) -> Result<StepExecInfo, RpcError>
where
    FMove: FnOnce(Point) -> Result<&'static str, RpcError>,
    FYdotool: FnMut(&[&str]) -> Result<(), RpcError>,
    FReleaseTimeout: FnMut(&str),
{
    crate::check_stop_flag(stop)?;
    if !hooks.has_ydotool {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland pointer injection requires ydotool (or an X11/Xvfb session)",
            "Install and start ydotoold/ydotool, use AT-SPI2 semantic refs, or run `desktopd --xvfb`.",
        ));
    }
    let mover = (hooks.move_cursor)(point)?;
    crate::check_stop_flag(stop)?;
    let code = match button {
        MouseButton::Left => "0xC0",
        MouseButton::Right => "0xC1",
        MouseButton::Middle => "0xC2",
    };
    with_ydotool_modifiers_with(
        stop,
        mods,
        hooks.run_ydotool_cmd,
        hooks.release_timed_out_code,
        |run_cmd| {
            for _ in 0..count.max(1) {
                crate::check_stop_flag(stop)?;
                run_cmd(&["click", code])?;
            }
            Ok(())
        },
    )?;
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

pub fn wayland_hover_point(stop: &AtomicBool, point: Point) -> Result<StepExecInfo, RpcError> {
    wayland_hover_point_with(stop, point, position_wayland_cursor)
}

fn wayland_hover_point_with<FMove>(
    stop: &AtomicBool,
    point: Point,
    move_cursor: FMove,
) -> Result<StepExecInfo, RpcError>
where
    FMove: FnOnce(Point) -> Result<&'static str, RpcError>,
{
    crate::check_stop_flag(stop)?;
    let mover = move_cursor(point)?;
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
    crate::check_stop_flag(stop)?;
    with_ydotool_modifiers(stop, mods, || {
        crate::check_stop_flag(stop)?;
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
    stop: &AtomicBool,
    point: Point,
    direction: ScrollDirection,
    amount: u32,
) -> Result<StepExecInfo, RpcError> {
    crate::check_stop_flag(stop)?;
    wayland_scroll_with(
        stop,
        point,
        direction,
        amount,
        command_exists("ydotool"),
        position_wayland_cursor,
        run_ydotool,
    )
}

fn wayland_scroll_with<FMove, FYdotool>(
    stop: &AtomicBool,
    point: Point,
    direction: ScrollDirection,
    amount: u32,
    has_ydotool: bool,
    move_cursor: FMove,
    mut run_ydotool_cmd: FYdotool,
) -> Result<StepExecInfo, RpcError>
where
    FMove: FnOnce(Point) -> Result<&'static str, RpcError>,
    FYdotool: FnMut(&[&str]) -> Result<(), RpcError>,
{
    crate::check_stop_flag(stop)?;
    if !has_ydotool {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland scroll requires ydotool",
            "Install ydotool/ydotoold or run under X11/Xvfb.",
        ));
    }
    let mover = move_cursor(point)?;
    crate::check_stop_flag(stop)?;
    let amt = amount.clamp(1, 50) as i32;
    let (dx, dy) = match direction {
        ScrollDirection::Up => (0, amt),
        ScrollDirection::Down => (0, -amt),
        ScrollDirection::Left => (-amt, 0),
        ScrollDirection::Right => (amt, 0),
    };
    run_ydotool_cmd(&[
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

/// Returns `true` when every byte of `text` is printable US-ASCII or standard whitespace
/// (`\t`, `\n`, `\r`) that `ydotool type --file -` can emit faithfully via evdev keycodes.
fn is_ydotool_typeable_ascii(text: &str) -> bool {
    text.bytes()
        .all(|b| matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7e))
}

fn wayland_type_timeout(text: &str) -> Duration {
    let chars = text.chars().count() as u64;
    WAYLAND_INPUT_TIMEOUT
        .max(Duration::from_millis(
            chars.saturating_mul(60).saturating_add(3000),
        ))
        .min(WAYLAND_TYPE_MAX_TIMEOUT)
}

pub fn wayland_type_text(stop: &AtomicBool, text: &str) -> Result<StepExecInfo, RpcError> {
    crate::check_stop_flag(stop)?;
    let timeout = wayland_type_timeout(text);
    wayland_type_text_with(
        stop,
        text,
        command_exists("ydotool"),
        command_exists("wtype"),
        |args, stdin_bytes| {
            run_ydotool_with_stdin(OsStr::new("ydotool"), args, Some(stdin_bytes), timeout)
        },
        |args| run_wtype_with(OsStr::new("wtype"), args, timeout).map(|status| status.success()),
    )
}

fn wayland_type_text_with<FYdotool, FWtype>(
    stop: &AtomicBool,
    text: &str,
    has_ydotool: bool,
    has_wtype: bool,
    mut run_ydotool_type: FYdotool,
    mut run_wtype: FWtype,
) -> Result<StepExecInfo, RpcError>
where
    FYdotool: FnMut(&[&str], &[u8]) -> Result<(), RpcError>,
    FWtype: FnMut(&[&str]) -> Result<bool, RpcError>,
{
    crate::check_stop_flag(stop)?;
    if text.is_empty() {
        return Ok(StepExecInfo {
            detail: "entered 0 chars".into(),
            used_background: false,
        });
    }

    let ascii_typeable = is_ydotool_typeable_ascii(text);
    let mut ydotool_err: Option<RpcError> = None;

    // Prefer `ydotool type --file -` for ASCII text: kernel evdev injection avoids
    // `zwp_virtual_keyboard_v1` conflicts with fcitx5 / Chrome Wayland, disables backslash
    // escape interpretation, and keeps typed text out of `/proc/<pid>/cmdline`.
    if ascii_typeable && has_ydotool {
        match run_ydotool_type(
            &[
                "type",
                "--key-delay",
                YDOTOOL_TYPE_KEY_DELAY_MS,
                "--file",
                "-",
            ],
            text.as_bytes(),
        ) {
            Ok(()) => {
                return Ok(StepExecInfo {
                    detail: format!("ydotool typed {} chars", text.chars().count()),
                    used_background: false,
                });
            }
            Err(err) if err.code == ErrorCode::Timeout || err.code == ErrorCode::StoppedByUser => {
                return Err(err);
            }
            Err(err) => {
                crate::check_stop_flag(stop)?;
                if !has_wtype {
                    return Err(err);
                }
                ydotool_err = Some(err);
            }
        }
    }

    if has_wtype {
        crate::check_stop_flag(stop)?;
        let ok = run_wtype(&["-d", WTYPE_KEY_DELAY_MS, "--", text])?;
        if ok {
            return Ok(StepExecInfo {
                detail: format!("wtype entered {} chars", text.chars().count()),
                used_background: false,
            });
        }
        if let Some(yerr) = ydotool_err {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!(
                    "ydotool type failed ({}) and wtype fallback exited with non-zero status",
                    yerr.message
                ),
                "Ensure ydotoold is running with /dev/uinput access, or use method=\"paste\" with wl-clipboard.",
            ));
        }
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "wtype exited with non-zero status while typing text",
            "Install and start ydotoold/ydotool for ASCII typing, or use method=\"paste\" / method=\"auto\" with wl-clipboard.",
        ));
    }

    if !ascii_typeable && has_ydotool {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "ydotool type only supports ASCII characters and wtype is not installed",
            "Use method=\"paste\" or method=\"auto\" (with wl-clipboard) for Unicode text, or install wtype.",
        ));
    }

    Err(RpcError::with_next(
        ErrorCode::BackendError,
        "pure Wayland text typing requires ydotool or wtype (or AT-SPI2 EditableText)",
        "Install and start ydotoold/ydotool (or wtype), pass a ref with EditableText support, or run `desktopd --xvfb`.",
    ))
}

pub(crate) fn sleep_abortable(stop: &AtomicBool, dur: Duration) -> Result<(), RpcError> {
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

fn check_wayland_paste_tools(
    has_wl_copy: bool,
    has_wtype: bool,
    has_ydotool: bool,
) -> Result<(), RpcError> {
    if !has_wl_copy {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland clipboard paste requires wl-copy (wl-clipboard)",
            "Install wl-clipboard (`sudo apt install wl-clipboard`), use method=\"type\", or run `desktopd --xvfb`.",
        ));
    }
    if !has_wtype && !has_ydotool {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "pure Wayland clipboard paste requires wtype or ydotool to send Ctrl+V",
            "Install wtype or ydotool/ydotoold, use method=\"type\", or run `desktopd --xvfb`.",
        ));
    }
    Ok(())
}

/// Save clipboard, write `text` via `wl-copy`, send `Ctrl+V` via `wtype` or `ydotool`, and
/// restore or clear clipboard.
pub fn wayland_paste_text(stop: &AtomicBool, text: &str) -> Result<StepExecInfo, RpcError> {
    crate::check_stop_flag(stop)?;
    check_wayland_paste_tools(
        command_exists("wl-copy"),
        command_exists("wtype"),
        command_exists("ydotool"),
    )?;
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
        |combo| wayland_key_combo(stop, combo, 1).map(|_| ()),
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
        settle(WAYLAND_PASTE_SETTLE)?;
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
        || wayland_type_text(stop, text),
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

/// Linux evdev keycodes (`linux/input-event-codes.h`) for `ydotool key <code:1|0>`.
#[must_use]
pub fn linux_evdev_keycode(key: KeyCode) -> u16 {
    match key {
        KeyCode::A => 30,
        KeyCode::B => 48,
        KeyCode::C => 46,
        KeyCode::D => 32,
        KeyCode::E => 18,
        KeyCode::F => 33,
        KeyCode::G => 34,
        KeyCode::H => 35,
        KeyCode::I => 23,
        KeyCode::J => 36,
        KeyCode::K => 37,
        KeyCode::L => 38,
        KeyCode::M => 50,
        KeyCode::N => 49,
        KeyCode::O => 24,
        KeyCode::P => 25,
        KeyCode::Q => 16,
        KeyCode::R => 19,
        KeyCode::S => 31,
        KeyCode::T => 20,
        KeyCode::U => 22,
        KeyCode::V => 47,
        KeyCode::W => 17,
        KeyCode::X => 45,
        KeyCode::Y => 21,
        KeyCode::Z => 44,
        KeyCode::Digit0 => 11,
        KeyCode::Digit1 => 2,
        KeyCode::Digit2 => 3,
        KeyCode::Digit3 => 4,
        KeyCode::Digit4 => 5,
        KeyCode::Digit5 => 6,
        KeyCode::Digit6 => 7,
        KeyCode::Digit7 => 8,
        KeyCode::Digit8 => 9,
        KeyCode::Digit9 => 10,
        KeyCode::Minus => 12,
        KeyCode::Equal => 13,
        KeyCode::LeftBracket => 26,
        KeyCode::RightBracket => 27,
        KeyCode::Backslash => 43,
        KeyCode::Semicolon => 39,
        KeyCode::Quote => 40,
        KeyCode::Comma => 51,
        KeyCode::Period => 52,
        KeyCode::Slash => 53,
        KeyCode::Grave => 41,
        KeyCode::Return => 28,
        KeyCode::Tab => 15,
        KeyCode::Space => 57,
        KeyCode::Backspace => 14,
        KeyCode::Delete => 111,
        KeyCode::Escape => 1,
        KeyCode::Home => 102,
        KeyCode::End => 107,
        KeyCode::PageUp => 104,
        KeyCode::PageDown => 109,
        KeyCode::Left => 105,
        KeyCode::Right => 106,
        KeyCode::Up => 103,
        KeyCode::Down => 108,
        KeyCode::F1 => 59,
        KeyCode::F2 => 60,
        KeyCode::F3 => 61,
        KeyCode::F4 => 62,
        KeyCode::F5 => 63,
        KeyCode::F6 => 64,
        KeyCode::F7 => 65,
        KeyCode::F8 => 66,
        KeyCode::F9 => 67,
        KeyCode::F10 => 68,
        KeyCode::F11 => 87,
        KeyCode::F12 => 88,
    }
}

fn build_wtype_key_args(combo: KeyCombo) -> Vec<&'static str> {
    let key_name = xkb_keysym_name(combo.key);
    let has_mods = !combo.modifiers.is_empty();
    let mut args: Vec<&'static str> = Vec::new();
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
    if has_mods {
        args.extend(["-s", WTYPE_MODIFIER_SETTLE_MS]);
    }
    args.extend(["-k", key_name]);
    if has_mods {
        args.extend(["-s", WTYPE_MODIFIER_SETTLE_MS]);
    }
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
    if has_mods {
        // Give the compositor/IME time to process modifier release before wtype tears down its
        // virtual keyboard object on exit.
        args.extend(["-s", WTYPE_MODIFIER_SETTLE_MS]);
    }
    args
}

fn build_ydotool_key_args(combo: KeyCombo, repeat: u8) -> Vec<String> {
    let mod_codes = ydotool_modifier_codes(combo.modifiers);
    let key_code = linux_evdev_keycode(combo.key);
    let key_down = format!("{key_code}:1");
    let key_up = format!("{key_code}:0");
    let count = usize::from(repeat.max(1));

    let mut args = Vec::with_capacity(1 + mod_codes.len() * 2 + count * 2);
    args.push("key".to_string());
    for code in &mod_codes {
        args.push(format!("{code}:1"));
    }
    for _ in 0..count {
        args.push(key_down.clone());
        args.push(key_up.clone());
    }
    for code in mod_codes.into_iter().rev() {
        args.push(format!("{code}:0"));
    }
    args
}

struct WaylandKeyComboHooks<FWtype, FYdotool, FRelease> {
    has_wtype: bool,
    has_ydotool: bool,
    run_wtype: FWtype,
    run_ydotool_cmd: FYdotool,
    release_mods: FRelease,
}

pub fn wayland_key_combo(
    stop: &AtomicBool,
    combo: KeyCombo,
    repeat: u8,
) -> Result<StepExecInfo, RpcError> {
    crate::check_stop_flag(stop)?;
    wayland_key_combo_with(
        stop,
        combo,
        repeat,
        WaylandKeyComboHooks {
            has_wtype: command_exists("wtype"),
            has_ydotool: command_exists("ydotool"),
            run_wtype: |args: &[&str]| {
                run_wtype_with(OsStr::new("wtype"), args, WAYLAND_INPUT_TIMEOUT)
                    .map(|status| status.success())
            },
            run_ydotool_cmd: run_ydotool,
            release_mods: release_ydotool_modifiers,
        },
    )
}

fn wayland_key_combo_with<FWtype, FYdotool, FRelease>(
    stop: &AtomicBool,
    combo: KeyCombo,
    repeat: u8,
    mut hooks: WaylandKeyComboHooks<FWtype, FYdotool, FRelease>,
) -> Result<StepExecInfo, RpcError>
where
    FWtype: FnMut(&[&str]) -> Result<bool, RpcError>,
    FYdotool: FnMut(&[&str]) -> Result<(), RpcError>,
    FRelease: FnMut(Modifiers),
{
    crate::check_stop_flag(stop)?;
    let key_name = xkb_keysym_name(combo.key);
    let count = repeat.max(1);
    let mut ydotool_err: Option<RpcError> = None;

    // Prefer `ydotool key` over `wtype`: real kernel evdev events via ydotoold do not collide
    // with fcitx5 (`zwp_input_method_v2`) or Chrome Wayland's virtual-keyboard modifier handling,
    // preventing dropped Ctrl+V / Ctrl+A combos and stuck seat modifiers.
    if hooks.has_ydotool {
        let owned = build_ydotool_key_args(combo, count);
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        match (hooks.run_ydotool_cmd)(&refs) {
            Ok(()) => {
                return Ok(StepExecInfo {
                    detail: format!("ydotool pressed {key_name} x{count}"),
                    used_background: false,
                });
            }
            Err(err) if err.code == ErrorCode::Timeout || err.code == ErrorCode::StoppedByUser => {
                if !combo.modifiers.is_empty() {
                    (hooks.release_mods)(combo.modifiers);
                }
                return Err(err);
            }
            Err(err) => {
                crate::check_stop_flag(stop)?;
                if !hooks.has_wtype {
                    return Err(err);
                }
                ydotool_err = Some(err);
            }
        }
    }

    if hooks.has_wtype {
        let args = build_wtype_key_args(combo);
        for _ in 0..count {
            crate::check_stop_flag(stop)?;
            if !(hooks.run_wtype)(&args)? {
                if let Some(yerr) = ydotool_err {
                    return Err(RpcError::with_next(
                        ErrorCode::BackendError,
                        format!(
                            "ydotool key failed ({}) and wtype fallback exited with non-zero status for {key_name}",
                            yerr.message
                        ),
                        "Ensure ydotoold is running with /dev/uinput access, or verify compositor virtual-keyboard support.",
                    ));
                }
                return Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    format!("wtype exited with non-zero status for {key_name}"),
                    "Install and start ydotoold/ydotool, check compositor virtual-keyboard support, or run under X11/Xvfb.",
                ));
            }
        }
        return Ok(StepExecInfo {
            detail: format!("wtype pressed {key_name} x{count}"),
            used_background: false,
        });
    }

    Err(RpcError::with_next(
        ErrorCode::BackendError,
        "pure Wayland key combos require wtype or ydotool (or X11/XWayland/Xvfb)",
        "Install and start ydotoold/ydotool (or wtype), or run under X11/Xvfb.",
    ))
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
    run_ydotool_with_stdin(OsStr::new("ydotool"), args, None, WAYLAND_INPUT_TIMEOUT)
}

#[cfg(test)]
fn run_ydotool_with(bin: &OsStr, args: &[&str], timeout: Duration) -> Result<(), RpcError> {
    run_ydotool_with_stdin(bin, args, None, timeout)
}

fn run_ydotool_with_stdin(
    bin: &OsStr,
    args: &[&str],
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
) -> Result<(), RpcError> {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    let out = match run_command_with_timeout(
        cmd,
        stdin_bytes,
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
    if let Some(err) = out.stdin_error {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!("ydotool stdin write failed: {err}"),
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
                "sleep(150ms)",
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

    #[test]
    fn linux_evdev_keycode_maps_all_keycodes_uniquely_and_accurately() {
        use std::collections::HashSet;

        let all_keys = [
            KeyCode::A,
            KeyCode::B,
            KeyCode::C,
            KeyCode::D,
            KeyCode::E,
            KeyCode::F,
            KeyCode::G,
            KeyCode::H,
            KeyCode::I,
            KeyCode::J,
            KeyCode::K,
            KeyCode::L,
            KeyCode::M,
            KeyCode::N,
            KeyCode::O,
            KeyCode::P,
            KeyCode::Q,
            KeyCode::R,
            KeyCode::S,
            KeyCode::T,
            KeyCode::U,
            KeyCode::V,
            KeyCode::W,
            KeyCode::X,
            KeyCode::Y,
            KeyCode::Z,
            KeyCode::Digit0,
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
            KeyCode::Digit5,
            KeyCode::Digit6,
            KeyCode::Digit7,
            KeyCode::Digit8,
            KeyCode::Digit9,
            KeyCode::Minus,
            KeyCode::Equal,
            KeyCode::LeftBracket,
            KeyCode::RightBracket,
            KeyCode::Backslash,
            KeyCode::Semicolon,
            KeyCode::Quote,
            KeyCode::Comma,
            KeyCode::Period,
            KeyCode::Slash,
            KeyCode::Grave,
            KeyCode::Return,
            KeyCode::Tab,
            KeyCode::Space,
            KeyCode::Backspace,
            KeyCode::Delete,
            KeyCode::Escape,
            KeyCode::Home,
            KeyCode::End,
            KeyCode::PageUp,
            KeyCode::PageDown,
            KeyCode::Left,
            KeyCode::Right,
            KeyCode::Up,
            KeyCode::Down,
            KeyCode::F1,
            KeyCode::F2,
            KeyCode::F3,
            KeyCode::F4,
            KeyCode::F5,
            KeyCode::F6,
            KeyCode::F7,
            KeyCode::F8,
            KeyCode::F9,
            KeyCode::F10,
            KeyCode::F11,
            KeyCode::F12,
        ];

        // Every KeyCode maps to a unique non-zero Linux evdev code distinct from modifiers.
        let modifier_codes: HashSet<u16> = [29, 42, 56, 125].into_iter().collect();
        let mut seen = HashSet::with_capacity(all_keys.len());
        for key in all_keys {
            let code = linux_evdev_keycode(key);
            assert_ne!(code, 0, "evdev code for {key:?} must be non-zero");
            assert!(
                !modifier_codes.contains(&code),
                "evdev code {code} for {key:?} collides with a modifier keycode"
            );
            assert!(seen.insert(code), "duplicate evdev code {code} for {key:?}");
        }
        assert_eq!(seen.len(), all_keys.len());

        // Spot-check Linux input-event-codes.h values across every key group.
        let expected = [
            // Letters
            (KeyCode::A, 30),
            (KeyCode::C, 46),
            (KeyCode::Q, 16),
            (KeyCode::V, 47),
            (KeyCode::Z, 44),
            // Digits
            (KeyCode::Digit1, 2),
            (KeyCode::Digit9, 10),
            (KeyCode::Digit0, 11),
            // Control & navigation
            (KeyCode::Escape, 1),
            (KeyCode::Backspace, 14),
            (KeyCode::Tab, 15),
            (KeyCode::Return, 28),
            (KeyCode::Space, 57),
            (KeyCode::Home, 102),
            (KeyCode::Up, 103),
            (KeyCode::PageUp, 104),
            (KeyCode::Left, 105),
            (KeyCode::Right, 106),
            (KeyCode::End, 107),
            (KeyCode::Down, 108),
            (KeyCode::PageDown, 109),
            (KeyCode::Delete, 111),
            // F-keys (F1..F10 contiguous 59..68; F11/F12 are 87/88)
            (KeyCode::F1, 59),
            (KeyCode::F10, 68),
            (KeyCode::F11, 87),
            (KeyCode::F12, 88),
            // Punctuation
            (KeyCode::Minus, 12),
            (KeyCode::Equal, 13),
            (KeyCode::LeftBracket, 26),
            (KeyCode::RightBracket, 27),
            (KeyCode::Semicolon, 39),
            (KeyCode::Quote, 40),
            (KeyCode::Grave, 41),
            (KeyCode::Backslash, 43),
            (KeyCode::Comma, 51),
            (KeyCode::Period, 52),
            (KeyCode::Slash, 53),
        ];
        for (key, evdev) in expected {
            assert_eq!(
                linux_evdev_keycode(key),
                evdev,
                "unexpected evdev code for {key:?}"
            );
        }
    }

    #[test]
    fn build_ydotool_key_args_holds_taps_and_releases_modifiers_in_reverse_order() {
        let plain = build_ydotool_key_args(
            KeyCombo {
                key: KeyCode::Return,
                modifiers: Modifiers::default(),
            },
            0, // clamped to 1
        );
        assert_eq!(plain, vec!["key", "28:1", "28:0"]);

        let ctrl_v = build_ydotool_key_args(
            KeyCombo {
                key: KeyCode::V,
                modifiers: Modifiers {
                    ctrl: true,
                    ..Modifiers::default()
                },
            },
            1,
        );
        assert_eq!(ctrl_v, vec!["key", "29:1", "47:1", "47:0", "29:0"]);

        let all_mods_repeated = build_ydotool_key_args(
            KeyCombo {
                key: KeyCode::A,
                modifiers: Modifiers {
                    cmd: true,
                    ctrl: true,
                    alt: true,
                    shift: true,
                    fn_key: false,
                },
            },
            2,
        );
        assert_eq!(
            all_mods_repeated,
            vec![
                "key", "29:1", "42:1", "56:1", "125:1", "30:1", "30:0", "30:1", "30:0", "125:0",
                "56:0", "42:0", "29:0",
            ]
        );
    }

    #[test]
    fn build_wtype_key_args_paces_modifiers_and_keeps_plain_keys_compact() {
        let plain = build_wtype_key_args(KeyCombo {
            key: KeyCode::Return,
            modifiers: Modifiers::default(),
        });
        assert_eq!(plain, vec!["-k", "Return"]);

        let ctrl_v = build_wtype_key_args(KeyCombo {
            key: KeyCode::V,
            modifiers: Modifiers {
                ctrl: true,
                ..Modifiers::default()
            },
        });
        assert_eq!(
            ctrl_v,
            vec![
                "-M", "ctrl", "-s", "20", "-k", "v", "-s", "20", "-m", "ctrl", "-s", "20"
            ]
        );

        let multi_mod = build_wtype_key_args(KeyCombo {
            key: KeyCode::A,
            modifiers: Modifiers {
                ctrl: true,
                shift: true,
                ..Modifiers::default()
            },
        });
        assert_eq!(
            multi_mod,
            vec![
                "-M", "ctrl", "-M", "shift", "-s", "20", "-k", "a", "-s", "20", "-m", "shift",
                "-m", "ctrl", "-s", "20"
            ]
        );
    }

    #[test]
    fn wayland_key_combo_prefers_ydotool_releases_mods_on_timeout_and_falls_back_to_wtype() {
        let stop = AtomicBool::new(false);
        let ctrl_a = KeyCombo {
            key: KeyCode::A,
            modifiers: Modifiers {
                ctrl: true,
                ..Modifiers::default()
            },
        };

        // 1. Prefers ydotool when both ydotool and wtype are installed (avoids fcitx5/Chrome
        //    virtual-keyboard drops and stuck modifiers).
        let mut ydo_calls = Vec::new();
        let info = wayland_key_combo_with(
            &stop,
            ctrl_a,
            2,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |_: &[&str]| unreachable!("wtype must not run when ydotool succeeds"),
                run_ydotool_cmd: |args: &[&str]| {
                    ydo_calls.push(args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
                    Ok(())
                },
                release_mods: |_: Modifiers| unreachable!("no modifier release needed on success"),
            },
        )
        .expect("ydotool ok");
        assert_eq!(info.detail, "ydotool pressed a x2");
        assert_eq!(
            ydo_calls,
            vec![vec!["key", "29:1", "30:1", "30:0", "30:1", "30:0", "29:0"]]
        );

        // 2. Non-timeout ydotool failure (e.g. ydotoold not running) falls back cleanly to paced wtype.
        let mut wtype_calls = Vec::new();
        let info = wayland_key_combo_with(
            &stop,
            ctrl_a,
            2,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |args: &[&str]| {
                    wtype_calls.push(args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
                    Ok(true)
                },
                run_ydotool_cmd: |_: &[&str]| {
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        "ydotoold unavailable",
                    ))
                },
                release_mods: |_: Modifiers| {
                    unreachable!("non-timeout socket failure should not run release")
                },
            },
        )
        .expect("wtype fallback when ydotoold unavailable");
        assert_eq!(info.detail, "wtype pressed a x2");
        assert_eq!(wtype_calls.len(), 2);
        assert_eq!(
            wtype_calls[0],
            vec![
                "-M", "ctrl", "-s", "20", "-k", "a", "-s", "20", "-m", "ctrl", "-s", "20"
            ]
        );

        // 3. Missing ydotool uses paced wtype directly.
        let mut wtype_calls = Vec::new();
        let info = wayland_key_combo_with(
            &stop,
            ctrl_a,
            1,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: false,
                run_wtype: |args: &[&str]| {
                    wtype_calls.push(args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
                    Ok(true)
                },
                run_ydotool_cmd: |_: &[&str]| unreachable!("ydotool is absent"),
                release_mods: |_: Modifiers| unreachable!(),
            },
        )
        .expect("wtype when ydotool absent");
        assert_eq!(info.detail, "wtype pressed a x1");
        assert_eq!(wtype_calls.len(), 1);

        // 4. Timeout from ydotool releases pressed modifiers and propagates immediately without
        //    falling back to wtype.
        let mut released = Vec::new();
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            1,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |_: &[&str]| {
                    unreachable!("must not fall back to wtype after ydotool Timeout")
                },
                run_ydotool_cmd: |_: &[&str]| {
                    Err(RpcError::new(ErrorCode::Timeout, "ydotool timed out"))
                },
                release_mods: |mods: Modifiers| released.push(mods),
            },
        )
        .expect_err("ydotool timeout must propagate");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert_eq!(released, vec![ctrl_a.modifiers]);

        // 5. Timeout from wtype (when ydotool absent) propagates immediately.
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            1,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: false,
                run_wtype: |_: &[&str]| Err(RpcError::new(ErrorCode::Timeout, "wtype timed out")),
                run_ydotool_cmd: |_: &[&str]| unreachable!(),
                release_mods: |_: Modifiers| unreachable!(),
            },
        )
        .expect_err("wtype timeout must propagate");
        assert_eq!(err.code, ErrorCode::Timeout);

        // 6. Both ydotool and wtype failing returns BackendError mentioning both with next hint.
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            1,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |_: &[&str]| Ok(false),
                run_ydotool_cmd: |_: &[&str]| {
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        "ydotoold unavailable",
                    ))
                },
                release_mods: |_: Modifiers| {},
            },
        )
        .expect_err("both tools failed");
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("ydotool") && err.message.contains("wtype"));
        assert!(err.next.is_some());

        // 7. Non-zero wtype exit with no ydotool returns BackendError with actionable next hint.
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            1,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: false,
                run_wtype: |_: &[&str]| Ok(false),
                run_ydotool_cmd: |_: &[&str]| unreachable!("ydotool is unavailable"),
                release_mods: |_: Modifiers| unreachable!(),
            },
        )
        .expect_err("wtype fail without ydotool");
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.next.is_some());

        // 8. Neither wtype nor ydotool returns BackendError mentioning both tools.
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            1,
            WaylandKeyComboHooks {
                has_wtype: false,
                has_ydotool: false,
                run_wtype: |_: &[&str]| unreachable!(),
                run_ydotool_cmd: |_: &[&str]| unreachable!(),
                release_mods: |_: Modifiers| unreachable!(),
            },
        )
        .expect_err("neither tool available");
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("wtype or ydotool"));
        assert!(err.next.is_some());
    }

    #[test]
    fn release_ydotool_modifiers_with_emits_reverse_key_up_codes() {
        let mut calls = Vec::new();
        release_ydotool_modifiers_with(
            Modifiers {
                ctrl: true,
                shift: true,
                alt: true,
                cmd: true,
                fn_key: false,
            },
            |args| {
                calls.push(args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
                Ok(())
            },
        );
        assert_eq!(calls, vec![vec!["key", "125:0", "56:0", "42:0", "29:0"]]);
    }

    #[test]
    fn wayland_type_text_prefers_ydotool_stdin_for_ascii_and_wtype_for_unicode() {
        let stop = AtomicBool::new(false);

        // 0. Empty text succeeds without spawning any tool.
        let info = wayland_type_text_with(
            &stop,
            "",
            true,
            true,
            |_, _| unreachable!("empty text should not run ydotool"),
            |_| unreachable!("empty text should not run wtype"),
        )
        .expect("empty ok");
        assert_eq!(info.detail, "entered 0 chars");

        // 1. ASCII text (including backslashes and leading dash) prefers ydotool --file - stdin.
        let sample = "-flag C:\\path\\to\\file\n";
        let mut ydo_args = Vec::new();
        let mut ydo_stdin = Vec::new();
        let info = wayland_type_text_with(
            &stop,
            sample,
            true,
            true,
            |args, stdin| {
                ydo_args = args.iter().map(|s| (*s).to_string()).collect();
                ydo_stdin = stdin.to_vec();
                Ok(())
            },
            |_| unreachable!("wtype must not run when ydotool types ASCII"),
        )
        .expect("ydotool typed ascii");
        assert_eq!(info.detail, format!("ydotool typed {} chars", sample.len()));
        assert_eq!(ydo_args, vec!["type", "--key-delay", "8", "--file", "-"]);
        assert_eq!(ydo_stdin, sample.as_bytes());

        // 2. Non-timeout ydotool failure falls back cleanly to paced wtype for ASCII.
        let mut wtype_args = Vec::new();
        let info = wayland_type_text_with(
            &stop,
            "hello",
            true,
            true,
            |_, _| {
                Err(RpcError::new(
                    ErrorCode::BackendError,
                    "ydotoold unavailable",
                ))
            },
            |args| {
                wtype_args = args.iter().map(|s| (*s).to_string()).collect();
                Ok(true)
            },
        )
        .expect("wtype fallback ok");
        assert_eq!(info.detail, "wtype entered 5 chars");
        assert_eq!(wtype_args, vec!["-d", "12", "--", "hello"]);

        // 3. Timeout from ydotool type propagates immediately without double-typing via wtype.
        let err = wayland_type_text_with(
            &stop,
            "hello",
            true,
            true,
            |_, _| Err(RpcError::new(ErrorCode::Timeout, "ydotool timed out")),
            |_| unreachable!("must not double-type via wtype after ydotool timeout"),
        )
        .expect_err("ydotool timeout propagates");
        assert_eq!(err.code, ErrorCode::Timeout);

        // 4. Non-ASCII Unicode text uses wtype directly (ydotool type cannot emit Unicode).
        let mut wtype_args = Vec::new();
        let info = wayland_type_text_with(
            &stop,
            "café 日本語",
            true,
            true,
            |_, _| unreachable!("ydotool type must not be called for non-ASCII Unicode"),
            |args| {
                wtype_args = args.iter().map(|s| (*s).to_string()).collect();
                Ok(true)
            },
        )
        .expect("wtype unicode ok");
        assert_eq!(info.detail, "wtype entered 8 chars");
        assert_eq!(wtype_args, vec!["-d", "12", "--", "café 日本語"]);

        // 5. Non-ASCII Unicode without wtype returns actionable error instead of silently
        //    dropping characters through ydotool type.
        let err = wayland_type_text_with(
            &stop,
            "café",
            true,
            false,
            |_, _| unreachable!("ydotool type must not drop non-ASCII"),
            |_| unreachable!("wtype is absent"),
        )
        .expect_err("unicode without wtype errors cleanly");
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.next.as_deref().unwrap_or("").contains("paste"));
    }

    #[cfg(unix)]
    #[test]
    fn wayland_key_combo_subprocess_timeout_releases_mods_and_does_not_invoke_wtype() {
        let stop = AtomicBool::new(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let ydo_slow =
            write_executable_script(dir.path(), "ydotool-slow", "#!/bin/sh\nexec sleep 60\n");
        let combo = KeyCombo {
            key: KeyCode::V,
            modifiers: Modifiers {
                ctrl: true,
                ..Modifiers::default()
            },
        };

        let mut released_args = Vec::new();
        let err = wayland_key_combo_with(
            &stop,
            combo,
            1,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |_: &[&str]| {
                    unreachable!("must not fall back to wtype after ydotool subprocess Timeout")
                },
                run_ydotool_cmd: |args: &[&str]| {
                    run_ydotool_with_stdin(
                        ydo_slow.as_os_str(),
                        args,
                        None,
                        Duration::from_millis(120),
                    )
                },
                release_mods: |mods: Modifiers| {
                    release_ydotool_modifiers_with(mods, |args| {
                        released_args
                            .push(args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
                        Ok(())
                    });
                },
            },
        )
        .expect_err("stalled ydotool must time out immediately");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.is_some());
        assert_eq!(released_args, vec![vec!["key", "29:0"]]);
    }

    #[cfg(unix)]
    #[test]
    fn wayland_type_text_delivers_stdin_bytes_to_ydotool_subprocess() {
        let stop = AtomicBool::new(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let stdin_out = dir.path().join("typed.txt");
        let args_out = dir.path().join("args.txt");
        let fake_ydo = write_executable_script(
            dir.path(),
            "fake-ydotool",
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\ncat > '{}'\n",
                args_out.display(),
                stdin_out.display()
            ),
        );

        let text = "hello\\nworld --not-a-flag";
        let info = wayland_type_text_with(
            &stop,
            text,
            true,
            true,
            |args, stdin_bytes| {
                run_ydotool_with_stdin(
                    fake_ydo.as_os_str(),
                    args,
                    Some(stdin_bytes),
                    Duration::from_secs(2),
                )
            },
            |_| unreachable!("wtype should not run when ydotool succeeds"),
        )
        .expect("fake ydotool ok");
        assert_eq!(info.detail, format!("ydotool typed {} chars", text.len()));
        assert_eq!(std::fs::read_to_string(&stdin_out).unwrap(), text);
        let args: Vec<String> = std::fs::read_to_string(&args_out)
            .unwrap()
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(args, vec!["type", "--key-delay", "8", "--file", "-"]);
    }

    #[test]
    fn wayland_paste_accepts_wl_copy_plus_ydotool_without_wtype() {
        // Availability check matrix.
        check_wayland_paste_tools(true, false, true).expect("wl-copy + ydotool allowed");
        check_wayland_paste_tools(true, true, false).expect("wl-copy + wtype allowed");
        check_wayland_paste_tools(true, true, true).expect("all tools allowed");

        let missing_clip =
            check_wayland_paste_tools(false, false, true).expect_err("wl-copy required");
        assert_eq!(missing_clip.code, ErrorCode::BackendError);
        assert!(missing_clip.message.contains("wl-copy"));

        let missing_key =
            check_wayland_paste_tools(true, false, false).expect_err("wtype or ydotool required");
        assert_eq!(missing_key.code, ErrorCode::BackendError);
        assert!(missing_key.message.contains("wtype or ydotool"));
        assert!(missing_key.next.is_some());

        // End-to-end paste using ydotool key (preferred even when wtype is present).
        let stop = AtomicBool::new(false);
        let ydo_args = std::cell::RefCell::new(Vec::new());
        let writes = std::cell::RefCell::new(Vec::new());
        let info = wayland_paste_text_with(
            &stop,
            "pasted via ydotool",
            || Some("before".into()),
            |s| {
                writes.borrow_mut().push(s.to_string());
                Ok(())
            },
            || unreachable!("should restore previous clipboard"),
            |combo| {
                wayland_key_combo_with(
                    &stop,
                    combo,
                    1,
                    WaylandKeyComboHooks {
                        has_wtype: true,
                        has_ydotool: true,
                        run_wtype: |_: &[&str]| {
                            unreachable!("ydotool should be preferred over wtype for Ctrl+V")
                        },
                        run_ydotool_cmd: |args: &[&str]| {
                            ydo_args
                                .borrow_mut()
                                .push(args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
                            Ok(())
                        },
                        release_mods: |_: Modifiers| {},
                    },
                )
                .map(|_| ())
            },
            |_| Ok(()),
        )
        .expect("paste succeeds with wl-copy + ydotool");
        assert_eq!(info.detail, "wl-clipboard pasted 18 chars");
        assert_eq!(writes.into_inner(), vec!["pasted via ydotool", "before"]);
        assert_eq!(
            ydo_args.into_inner(),
            vec![vec!["key", "29:1", "47:1", "47:0", "29:0"]]
        );
    }

    #[test]
    fn wayland_click_point_aborts_on_preset_and_mid_loop_stop_and_releases_modifiers() {
        use std::sync::atomic::Ordering;

        let pt = Point { x: 100.0, y: 200.0 };
        let ctrl_shift = Modifiers {
            ctrl: true,
            shift: true,
            ..Modifiers::default()
        };

        // 1. Pre-set stop aborts before tool check, cursor move, or clicks.
        let stop = AtomicBool::new(true);
        let err = wayland_click_point_with(
            &stop,
            pt,
            MouseButton::Left,
            3,
            ctrl_shift,
            WaylandClickHooks {
                has_ydotool: false,
                move_cursor: |_: Point| unreachable!("cursor must not move when stop is pre-set"),
                run_ydotool_cmd: |_: &[&str]| {
                    unreachable!("ydotool must not run when stop is pre-set")
                },
                release_timed_out_code: |_: &str| unreachable!(),
            },
        )
        .expect_err("pre-set stop must abort click");
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 2. Stop triggered during cursor move aborts before pressing modifiers or clicking.
        let stop = AtomicBool::new(false);
        let err = wayland_click_point_with(
            &stop,
            pt,
            MouseButton::Left,
            2,
            ctrl_shift,
            WaylandClickHooks {
                has_ydotool: true,
                move_cursor: |_: Point| {
                    stop.store(true, Ordering::SeqCst);
                    Ok("hyprctl")
                },
                run_ydotool_cmd: |_: &[&str]| {
                    unreachable!("ydotool must not run after stop flips during cursor move")
                },
                release_timed_out_code: |_: &str| unreachable!(),
            },
        )
        .expect_err("post-move stop must abort click");
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 3. Stop triggered mid-modifier-press releases already-pressed modifiers and skips clicks.
        let stop = AtomicBool::new(false);
        let mut calls = Vec::new();
        let err = wayland_click_point_with(
            &stop,
            pt,
            MouseButton::Left,
            2,
            ctrl_shift,
            WaylandClickHooks {
                has_ydotool: true,
                move_cursor: |_: Point| Ok("hyprctl"),
                run_ydotool_cmd: |args: &[&str]| {
                    let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
                    if owned == ["key", "29:1"] {
                        stop.store(true, Ordering::SeqCst);
                    }
                    calls.push(owned);
                    Ok(())
                },
                release_timed_out_code: |_: &str| unreachable!(),
            },
        )
        .expect_err("mid-modifier stop must abort click");
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert_eq!(calls, vec![vec!["key", "29:1"], vec!["key", "29:0"]]);

        // 4. Stop triggered after click 1 of 3 aborts before click 2 and releases held modifiers
        //    in reverse order.
        let stop = AtomicBool::new(false);
        let mut calls = Vec::new();
        let err = wayland_click_point_with(
            &stop,
            pt,
            MouseButton::Left,
            3,
            ctrl_shift,
            WaylandClickHooks {
                has_ydotool: true,
                move_cursor: |_: Point| Ok("hyprctl"),
                run_ydotool_cmd: |args: &[&str]| {
                    let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
                    if owned == ["click", "0xC0"] {
                        stop.store(true, Ordering::SeqCst);
                    }
                    calls.push(owned);
                    Ok(())
                },
                release_timed_out_code: |_: &str| unreachable!(),
            },
        )
        .expect_err("mid-loop stop must abort remaining clicks");
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert_eq!(
            calls,
            vec![
                vec!["key", "29:1"],
                vec!["key", "42:1"],
                vec!["click", "0xC0"],
                vec!["key", "42:0"],
                vec!["key", "29:0"],
            ]
        );

        // 5. Normal multi-click completes all clicks and releases held modifiers.
        let stop = AtomicBool::new(false);
        let mut calls = Vec::new();
        let info = wayland_click_point_with(
            &stop,
            pt,
            MouseButton::Right,
            2,
            Modifiers {
                ctrl: true,
                ..Modifiers::default()
            },
            WaylandClickHooks {
                has_ydotool: true,
                move_cursor: |_: Point| Ok("hyprctl"),
                run_ydotool_cmd: |args: &[&str]| {
                    calls.push(args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
                    Ok(())
                },
                release_timed_out_code: |_: &str| unreachable!(),
            },
        )
        .expect("normal click succeeds");
        assert_eq!(info.detail, "hyprctl+ydotool clicked (100,200) x2");
        assert_eq!(
            calls,
            vec![
                vec!["key", "29:1"],
                vec!["click", "0xC1"],
                vec!["click", "0xC1"],
                vec!["key", "29:0"],
            ]
        );
    }

    #[test]
    fn wayland_hover_point_aborts_on_preset_stop() {
        let pt = Point { x: 42.0, y: 84.0 };

        let stop = AtomicBool::new(true);
        let err = wayland_hover_point_with(&stop, pt, |_| {
            unreachable!("cursor must not move when stop is pre-set")
        })
        .expect_err("pre-set stop must abort hover");
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        let stop = AtomicBool::new(false);
        let info = wayland_hover_point_with(&stop, pt, |_| Ok("hyprctl")).expect("hover succeeds");
        assert_eq!(info.detail, "hyprctl hovered (42,84)");
    }

    #[test]
    fn wayland_scroll_aborts_on_preset_and_post_move_stop() {
        use std::sync::atomic::Ordering;

        let pt = Point { x: 10.0, y: 20.0 };

        // 1. Pre-set stop aborts before tool check, cursor move, or wheel scroll.
        let stop = AtomicBool::new(true);
        let err = wayland_scroll_with(
            &stop,
            pt,
            ScrollDirection::Down,
            5,
            false,
            |_| unreachable!("cursor must not move when stop is pre-set"),
            |_| unreachable!("ydotool must not run when stop is pre-set"),
        )
        .expect_err("pre-set stop must abort scroll");
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 2. Stop triggered during cursor move aborts before injecting wheel event.
        let stop = AtomicBool::new(false);
        let err = wayland_scroll_with(
            &stop,
            pt,
            ScrollDirection::Up,
            3,
            true,
            |_| {
                stop.store(true, Ordering::SeqCst);
                Ok("hyprctl")
            },
            |_| unreachable!("ydotool wheel must not run after stop flips during cursor move"),
        )
        .expect_err("post-move stop must abort scroll");
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 3. Normal scroll moves cursor and invokes ydotool mousemove --wheel.
        let stop = AtomicBool::new(false);
        let mut calls = Vec::new();
        let info = wayland_scroll_with(
            &stop,
            pt,
            ScrollDirection::Up,
            3,
            true,
            |_| Ok("hyprctl"),
            |args| {
                calls.push(args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
                Ok(())
            },
        )
        .expect("normal scroll succeeds");
        assert_eq!(info.detail, "hyprctl+ydotool scrolled Up x3");
        assert_eq!(
            calls,
            vec![vec!["mousemove", "--wheel", "-x", "0", "-y", "3"]]
        );
    }

    #[test]
    fn wayland_type_text_aborts_on_preset_stop_and_skips_wtype_fallback_after_stop() {
        use std::sync::atomic::Ordering;

        // 1. Pre-set stop aborts immediately even for empty text or without tools.
        let stop = AtomicBool::new(true);
        for sample in ["", "hello", "café"] {
            let err = wayland_type_text_with(
                &stop,
                sample,
                true,
                true,
                |_, _| unreachable!("ydotool must not run when stop is pre-set"),
                |_| unreachable!("wtype must not run when stop is pre-set"),
            )
            .expect_err("pre-set stop must abort type_text");
            assert_eq!(err.code, ErrorCode::StoppedByUser);
        }

        // 2. StoppedByUser from ydotool propagates directly without falling back to wtype.
        let stop = AtomicBool::new(false);
        let err = wayland_type_text_with(
            &stop,
            "hello",
            true,
            true,
            |_, _| Err(RpcError::new(ErrorCode::StoppedByUser, "stopped")),
            |_| unreachable!("must not fall back to wtype after StoppedByUser"),
        )
        .expect_err("StoppedByUser must propagate");
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 3. Stop flipped during a failing ydotool call aborts before falling back to wtype.
        let stop = AtomicBool::new(false);
        let err = wayland_type_text_with(
            &stop,
            "hello",
            true,
            true,
            |_, _| {
                stop.store(true, Ordering::SeqCst);
                Err(RpcError::new(
                    ErrorCode::BackendError,
                    "ydotoold unavailable",
                ))
            },
            |_| unreachable!("must not fall back to wtype once stop_flag is set"),
        )
        .expect_err("stop before fallback must abort");
        assert_eq!(err.code, ErrorCode::StoppedByUser);
    }

    #[test]
    fn wayland_key_combo_aborts_on_preset_fallback_and_mid_wtype_repeat_stop() {
        use std::sync::atomic::Ordering;

        let ctrl_a = KeyCombo {
            key: KeyCode::A,
            modifiers: Modifiers {
                ctrl: true,
                ..Modifiers::default()
            },
        };

        // 1. Pre-set stop aborts before invoking ydotool, wtype, or modifier release.
        let stop = AtomicBool::new(true);
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            3,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |_: &[&str]| unreachable!("wtype must not run when stop is pre-set"),
                run_ydotool_cmd: |_: &[&str]| {
                    unreachable!("ydotool must not run when stop is pre-set")
                },
                release_mods: |_: Modifiers| {
                    unreachable!("release_mods must not run when nothing was pressed")
                },
            },
        )
        .expect_err("pre-set stop must abort key combo");
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 2. StoppedByUser from ydotool releases held modifiers and does not fall back to wtype.
        let stop = AtomicBool::new(false);
        let mut released = Vec::new();
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            1,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |_: &[&str]| {
                    unreachable!("must not fall back to wtype after StoppedByUser")
                },
                run_ydotool_cmd: |_: &[&str]| {
                    Err(RpcError::new(ErrorCode::StoppedByUser, "stopped"))
                },
                release_mods: |mods: Modifiers| released.push(mods),
            },
        )
        .expect_err("StoppedByUser from ydotool must propagate");
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert_eq!(released, vec![ctrl_a.modifiers]);

        // 3. Stop flipped during a failing ydotool call aborts before falling back to wtype.
        let stop = AtomicBool::new(false);
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            2,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |_: &[&str]| {
                    unreachable!("must not fall back to wtype once stop_flag is set")
                },
                run_ydotool_cmd: |_: &[&str]| {
                    stop.store(true, Ordering::SeqCst);
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        "ydotoold unavailable",
                    ))
                },
                release_mods: |_: Modifiers| unreachable!(),
            },
        )
        .expect_err("stop before wtype fallback must abort");
        assert_eq!(err.code, ErrorCode::StoppedByUser);

        // 4. Stop flipped mid-repeat in direct wtype loop aborts remaining iterations.
        let stop = AtomicBool::new(false);
        let mut wtype_calls = 0usize;
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            3,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: false,
                run_wtype: |_: &[&str]| {
                    wtype_calls += 1;
                    stop.store(true, Ordering::SeqCst);
                    Ok(true)
                },
                run_ydotool_cmd: |_: &[&str]| unreachable!("ydotool is absent"),
                release_mods: |_: Modifiers| unreachable!(),
            },
        )
        .expect_err("mid-repeat stop must abort wtype loop");
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert_eq!(wtype_calls, 1);

        // 5. Stop flipped mid-repeat in ydotool->wtype fallback loop aborts remaining iterations.
        let stop = AtomicBool::new(false);
        let mut wtype_calls = 0usize;
        let err = wayland_key_combo_with(
            &stop,
            ctrl_a,
            4,
            WaylandKeyComboHooks {
                has_wtype: true,
                has_ydotool: true,
                run_wtype: |_: &[&str]| {
                    wtype_calls += 1;
                    if wtype_calls == 2 {
                        stop.store(true, Ordering::SeqCst);
                    }
                    Ok(true)
                },
                run_ydotool_cmd: |_: &[&str]| {
                    Err(RpcError::new(
                        ErrorCode::BackendError,
                        "ydotoold unavailable",
                    ))
                },
                release_mods: |_: Modifiers| unreachable!(),
            },
        )
        .expect_err("mid-repeat fallback stop must abort wtype loop");
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert_eq!(wtype_calls, 2);
    }

    #[test]
    fn wayland_public_hid_entrypoints_abort_immediately_when_stop_is_preset() {
        let stop = AtomicBool::new(true);
        let pt = Point { x: 10.0, y: 20.0 };

        assert_eq!(
            wayland_click_point(&stop, pt, MouseButton::Left, 2, Modifiers::default())
                .expect_err("click_point must abort")
                .code,
            ErrorCode::StoppedByUser
        );
        assert_eq!(
            wayland_hover_point(&stop, pt)
                .expect_err("hover_point must abort")
                .code,
            ErrorCode::StoppedByUser
        );
        assert_eq!(
            wayland_scroll(&stop, pt, ScrollDirection::Down, 3)
                .expect_err("scroll must abort")
                .code,
            ErrorCode::StoppedByUser
        );
        assert_eq!(
            wayland_type_text(&stop, "hello")
                .expect_err("type_text must abort")
                .code,
            ErrorCode::StoppedByUser
        );
        assert_eq!(
            wayland_key_combo(
                &stop,
                KeyCombo {
                    key: KeyCode::Return,
                    modifiers: Modifiers::default(),
                },
                2,
            )
            .expect_err("key_combo must abort")
            .code,
            ErrorCode::StoppedByUser
        );
    }
}
