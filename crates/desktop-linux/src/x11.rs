use std::collections::HashMap;
use std::ffi::OsStr;
use std::io::ErrorKind;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use desktop_core::{AnnotateBox, RawFrame, RawScreenshot, StepExecInfo};
use desktop_proto::{
    AppMatchRank, DisplayInfo, ErrorCode, FocusMode, ImageFormat, KeyCombo, Modifiers, MouseButton,
    Point, Rect, RpcError, ScreenState, ScreenshotTarget, ScrollDirection, WindowInfo,
    char_to_x11_keysym,
};
use x11rb::CURRENT_TIME;
use x11rb::connection::Connection as _;
use x11rb::errors::{ConnectError, ConnectionError, ReplyError};
use x11rb::protocol::composite;
use x11rb::protocol::randr::{self, Connection as RandrConnection};
use x11rb::protocol::screensaver;
use x11rb::protocol::xproto::{
    self, Atom, AtomEnum, ClientMessageData, ClientMessageEvent, ConfigureWindowAux,
    ConnectionExt as _, EventMask, ImageFormat as X11ImageFormat, ImageOrder, InputFocus, MapState,
    StackMode, Visualid, Window,
};
use x11rb::protocol::xtest;
use x11rb::rust_connection::{DefaultStream, RustConnection};

use crate::image_encode::{LinuxRawFrame, ZPixmapFormat, zpixmap_to_rgba};
use crate::session::app_info_from_pid;
use crate::subprocess::{
    CLIPBOARD_MAX_OUTPUT_BYTES, OutputMode, SubprocessError, run_command_with_timeout,
    timeout_rpc_error,
};

const X11_CLIPBOARD_TIMEOUT: Duration = Duration::from_secs(3);
const X11_PRE_PASTE_SETTLE: Duration = Duration::from_millis(20);
const X11_POST_PASTE_SETTLE: Duration = Duration::from_millis(45);

const XK_SHIFT_L: u32 = 0xffe1;
const XK_CONTROL_L: u32 = 0xffe3;
const XK_ALT_L: u32 = 0xffe9;
const XK_SUPER_L: u32 = 0xffeb;

const XTEST_KEY_PRESS: u8 = 2;
const XTEST_KEY_RELEASE: u8 = 3;
const XTEST_BUTTON_PRESS: u8 = 4;
const XTEST_BUTTON_RELEASE: u8 = 5;
const XTEST_MOTION_NOTIFY: u8 = 6;

const X11_CONNECT_RETRY_DELAYS_MS: &[u64] = &[15, 30, 50, 80, 120];

struct ConnectAttemptError {
    error: RpcError,
    transient: bool,
}

fn is_transient_io_error(kind: ErrorKind) -> bool {
    matches!(
        kind,
        ErrorKind::ConnectionReset
            | ErrorKind::ConnectionRefused
            | ErrorKind::BrokenPipe
            | ErrorKind::UnexpectedEof
            | ErrorKind::Interrupted
            | ErrorKind::WouldBlock
    )
}

fn is_transient_connect_error(err: &ConnectError) -> bool {
    match err {
        ConnectError::IoError(io_err) => is_transient_io_error(io_err.kind()),
        ConnectError::Incomplete { .. } => true,
        _ => false,
    }
}

fn is_transient_connection_error(err: &ConnectionError) -> bool {
    matches!(err, ConnectionError::IoError(io_err) if is_transient_io_error(io_err.kind()))
}

fn is_transient_reply_error(err: &ReplyError) -> bool {
    matches!(err, ReplyError::ConnectionError(c) if is_transient_connection_error(c))
}

fn retry_transient_connect<T>(
    delays_ms: &[u64],
    mut attempt: impl FnMut() -> Result<T, ConnectAttemptError>,
) -> Result<T, RpcError> {
    let mut retry_iter = delays_ms.iter().copied();
    loop {
        match attempt() {
            Ok(value) => return Ok(value),
            Err(err) if err.transient => {
                let Some(delay_ms) = retry_iter.next() else {
                    return Err(err.error);
                };
                if delay_ms > 0 {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
            }
            Err(err) => return Err(err.error),
        }
    }
}

/// Interned EWMH/ICCCM atoms cached per X11 connection.
struct Atoms {
    net_client_list_stacking: Atom,
    net_client_list: Atom,
    net_active_window: Atom,
    net_moveresize_window: Atom,
    net_wm_name: Atom,
    utf8_string: Atom,
    net_wm_pid: Atom,
    net_wm_state: Atom,
    net_wm_state_hidden: Atom,
    net_wm_window_type: Atom,
    net_wm_window_type_desktop: Atom,
    net_wm_window_type_dock: Atom,
}

impl Atoms {
    fn intern(conn: &RustConnection) -> Result<Self, ConnectAttemptError> {
        let intern_one = |name: &[u8]| -> Result<Atom, ConnectAttemptError> {
            let cookie = conn.intern_atom(false, name).map_err(|err| {
                let transient = is_transient_connection_error(&err);
                ConnectAttemptError {
                    error: x11_err(err),
                    transient,
                }
            })?;
            cookie.reply().map(|r| r.atom).map_err(|err| {
                let transient = is_transient_reply_error(&err);
                ConnectAttemptError {
                    error: x11_reply_err(err),
                    transient,
                }
            })
        };
        Ok(Self {
            net_client_list_stacking: intern_one(b"_NET_CLIENT_LIST_STACKING")?,
            net_client_list: intern_one(b"_NET_CLIENT_LIST")?,
            net_active_window: intern_one(b"_NET_ACTIVE_WINDOW")?,
            net_moveresize_window: intern_one(b"_NET_MOVERESIZE_WINDOW")?,
            net_wm_name: intern_one(b"_NET_WM_NAME")?,
            utf8_string: intern_one(b"UTF8_STRING")?,
            net_wm_pid: intern_one(b"_NET_WM_PID")?,
            net_wm_state: intern_one(b"_NET_WM_STATE")?,
            net_wm_state_hidden: intern_one(b"_NET_WM_STATE_HIDDEN")?,
            net_wm_window_type: intern_one(b"_NET_WM_WINDOW_TYPE")?,
            net_wm_window_type_desktop: intern_one(b"_NET_WM_WINDOW_TYPE_DESKTOP")?,
            net_wm_window_type_dock: intern_one(b"_NET_WM_WINDOW_TYPE_DOCK")?,
        })
    }
}

/// Pure-Rust X11 client wrapping `x11rb::rust_connection::RustConnection`.
pub struct X11Session {
    conn: RustConnection,
    screen_num: usize,
    atoms: Atoms,
}

impl X11Session {
    pub fn connect(display: &str, auth_cookie: Option<&[u8]>) -> Result<Self, RpcError> {
        retry_transient_connect(X11_CONNECT_RETRY_DELAYS_MS, || {
            let (conn, screen_num) = if let Some(cookie) = auth_cookie {
                connect_with_cookie(display, cookie)?
            } else {
                RustConnection::connect(Some(display)).map_err(|err| {
                    let transient = is_transient_connect_error(&err);
                    ConnectAttemptError {
                        error: RpcError::with_next(
                            ErrorCode::BackendError,
                            format!("failed to connect to X11 display {display:?}: {err}"),
                            "Verify DISPLAY is active or start desktopd with --xvfb for headless operation.",
                        ),
                        transient,
                    }
                })?
            };
            let atoms = Atoms::intern(&conn)?;
            Ok(Self {
                conn,
                screen_num,
                atoms,
            })
        })
    }

    /// Verify that the underlying X11 connection is still responsive.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.conn
            .get_input_focus()
            .ok()
            .and_then(|cookie| cookie.reply().ok())
            .is_some()
    }

    fn root(&self) -> Window {
        self.conn.setup().roots[self.screen_num].root
    }

    fn screen(&self) -> &xproto::Screen {
        &self.conn.setup().roots[self.screen_num]
    }

    fn msb_first(&self) -> bool {
        self.conn.setup().image_byte_order == ImageOrder::MSB_FIRST
    }

    fn visual_masks(&self, visual_id: Visualid) -> (u32, u32, u32) {
        for depth in &self.screen().allowed_depths {
            for vis in &depth.visuals {
                if vis.visual_id == visual_id {
                    return (vis.red_mask, vis.green_mask, vis.blue_mask);
                }
            }
        }
        (0x00ff_0000, 0x0000_ff00, 0x0000_00ff)
    }

    fn bits_per_pixel_for_depth(&self, depth: u8) -> u8 {
        self.conn
            .setup()
            .pixmap_formats
            .iter()
            .find(|f| f.depth == depth)
            .map_or(32, |f| f.bits_per_pixel)
    }

    /// Query monitors via RandR, falling back cleanly to the root screen (e.g., `Xvfb`).
    pub fn displays(&self) -> Result<Vec<DisplayInfo>, RpcError> {
        let root = self.root();
        let primary_output = randr::get_output_primary(&self.conn, root)
            .ok()
            .and_then(|c| c.reply().ok())
            .map(|r| r.output);

        if let Ok(cookie) = randr::get_screen_resources_current(&self.conn, root)
            && let Ok(res) = cookie.reply()
        {
            let mut displays = Vec::new();
            for output in res.outputs {
                let Ok(out_cookie) =
                    randr::get_output_info(&self.conn, output, res.config_timestamp)
                else {
                    continue;
                };
                let Ok(out_info) = out_cookie.reply() else {
                    continue;
                };
                if out_info.connection != RandrConnection::CONNECTED || out_info.crtc == 0 {
                    continue;
                }
                let Ok(crtc_cookie) =
                    randr::get_crtc_info(&self.conn, out_info.crtc, res.config_timestamp)
                else {
                    continue;
                };
                let Ok(crtc) = crtc_cookie.reply() else {
                    continue;
                };
                if crtc.width == 0 || crtc.height == 0 {
                    continue;
                }
                let idx = displays.len() as u32;
                let main = primary_output.map_or(idx == 0, |p| p == output);
                displays.push(DisplayInfo {
                    index: idx,
                    id: output,
                    bounds: Rect {
                        x: f64::from(crtc.x),
                        y: f64::from(crtc.y),
                        width: f64::from(crtc.width),
                        height: f64::from(crtc.height),
                    },
                    pixel_width: u32::from(crtc.width),
                    pixel_height: u32::from(crtc.height),
                    scale: 1.0,
                    main,
                });
            }
            if !displays.is_empty() {
                if !displays.iter().any(|d| d.main) {
                    displays[0].main = true;
                }
                return Ok(displays);
            }
        }

        // Fallback to X11 root screen dimensions (standard for Xvfb without RandR outputs).
        let screen = self.screen();
        let w = u32::from(screen.width_in_pixels);
        let h = u32::from(screen.height_in_pixels);
        Ok(vec![DisplayInfo {
            index: 0,
            id: root,
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: f64::from(w),
                height: f64::from(h),
            },
            pixel_width: w,
            pixel_height: h,
            scale: 1.0,
            main: true,
        }])
    }

    /// List visible top-level windows using EWMH `_NET_CLIENT_LIST_STACKING`, with WM-less fallback.
    pub fn windows(&self, app_filter: Option<&str>) -> Result<Vec<WindowInfo>, RpcError> {
        if let Some(filter) = app_filter {
            let q = filter.trim().to_lowercase();
            let q_no_ext = q.strip_suffix(".app").unwrap_or(&q).trim();
            if q.is_empty()
                || q_no_ext.is_empty()
                || (q.ends_with('.') && q.trim_end_matches('.').is_empty())
            {
                return Ok(Vec::new());
            }
        }
        let root = self.root();
        let displays = self.displays()?;
        let active_window = self.active_window_id();

        // Try EWMH stacking order (bottom-to-top -> reverse to front-to-back).
        let mut window_ids = self.read_window_list_prop(root, self.atoms.net_client_list_stacking);
        if window_ids.is_empty() {
            window_ids = self.read_window_list_prop(root, self.atoms.net_client_list);
        } else {
            window_ids.reverse();
        }

        // Fallback for WM-less Xvfb: direct mapped children of root.
        if window_ids.is_empty()
            && let Ok(tree) = self.conn.query_tree(root).map_err(x11_err)?.reply()
        {
            window_ids = tree.children.into_iter().rev().collect();
        }

        let mut ranked_out: Vec<(u8, WindowInfo)> = Vec::new();
        for wid in window_ids {
            let Ok(attrs) = self.conn.get_window_attributes(wid).map(|c| c.reply()) else {
                continue;
            };
            let Ok(attrs) = attrs else {
                continue;
            };
            if attrs.map_state != MapState::VIEWABLE || attrs.override_redirect {
                continue;
            }
            if self.is_ignored_window_type(wid) || self.is_hidden_state(wid) {
                continue;
            }

            let Some(bounds) = self.window_screen_bounds(wid) else {
                continue;
            };
            if bounds.width < 2.0 || bounds.height < 2.0 {
                continue;
            }

            let pid = self.read_u32_prop(wid, self.atoms.net_wm_pid).unwrap_or(0);
            let wm_class = self.read_wm_class(wid);
            let app = app_info_from_pid(
                pid,
                wm_class
                    .as_ref()
                    .map(|(inst, cls)| (inst.as_str(), cls.as_str())),
            );
            let title = self.read_window_title(wid).unwrap_or_default();

            let match_score = if let Some(filter) = app_filter {
                let trimmed = filter.trim();
                if let Some(rank) = app.match_rank(trimmed) {
                    match rank {
                        AppMatchRank::Exact => 4,
                        AppMatchRank::WordPrefix => 3,
                        AppMatchRank::Substring => 2,
                    }
                } else if !trimmed.ends_with('.')
                    && title.to_lowercase().contains(&trimmed.to_lowercase())
                {
                    1
                } else {
                    continue;
                }
            } else {
                4
            };

            let center = bounds.center();
            let display_index = displays
                .iter()
                .find(|d| d.bounds.contains(center))
                .map(|d| d.index);

            ranked_out.push((
                match_score,
                WindowInfo {
                    id: wid,
                    app,
                    title,
                    bounds,
                    layer: 0,
                    alpha: 1.0,
                    display_index,
                    focused: active_window == Some(wid),
                    minimized: false,
                    on_screen: true,
                },
            ));
        }
        if app_filter.is_some() {
            if ranked_out.iter().any(|(score, _)| *score == 4) {
                ranked_out.retain(|(score, _)| *score == 4);
            } else {
                ranked_out.sort_by(|(a, _), (b, _)| b.cmp(a));
            }
        }
        Ok(ranked_out.into_iter().map(|(_, w)| w).collect())
    }

    pub fn focused_window(&self) -> Result<Option<WindowInfo>, RpcError> {
        let wins = self.windows(None)?;
        if let Some(w) = wins.iter().find(|w| w.focused) {
            return Ok(Some(w.clone()));
        }
        Ok(wins.into_iter().next())
    }

    /// Dispatch EWMH `_NET_ACTIVE_WINDOW`, raise, and `SetInputFocus` for `window_id` without
    /// enumerating all windows afterwards.
    pub fn focus_window_raw(&self, window_id: u32) -> Result<(), RpcError> {
        let root = self.root();
        let data = ClientMessageData::from([1u32, CURRENT_TIME, 0, 0, 0]);
        let event = ClientMessageEvent {
            response_type: xproto::CLIENT_MESSAGE_EVENT,
            format: 32,
            sequence: 0,
            window: window_id,
            type_: self.atoms.net_active_window,
            data,
        };
        let _ = self.conn.send_event(
            false,
            root,
            EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
            event,
        );
        let _ = self.conn.configure_window(
            window_id,
            &ConfigureWindowAux::new().stack_mode(StackMode::ABOVE),
        );
        let _ = self
            .conn
            .set_input_focus(InputFocus::PARENT, window_id, CURRENT_TIME);
        self.conn.flush().map_err(x11_err)?;
        Ok(())
    }

    pub fn focus_window(&self, window_id: u32) -> Result<WindowInfo, RpcError> {
        self.focus_window_raw(window_id)?;

        let wins = self.windows(None)?;
        wins.into_iter().find(|w| w.id == window_id).ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{window_id} not found on X11 display"),
                "Call list_windows to inspect currently open windows.",
            )
        })
    }

    /// Query the current pointer coordinates relative to the X11 root window.
    pub fn query_pointer(&self) -> Result<Point, RpcError> {
        let reply = self
            .conn
            .query_pointer(self.root())
            .map_err(x11_err)?
            .reply()
            .map_err(x11_reply_err)?;
        Ok(Point {
            x: f64::from(reply.root_x),
            y: f64::from(reply.root_y),
        })
    }

    /// Return `true` if `window_id` still exists, is viewable, and is not hidden on this display.
    #[must_use]
    pub fn window_exists(&self, window_id: u32) -> bool {
        let Ok(cookie) = self.conn.get_window_attributes(window_id) else {
            return false;
        };
        let Ok(attrs) = cookie.reply() else {
            return false;
        };
        attrs.map_state == MapState::VIEWABLE && !self.is_hidden_state(window_id)
    }

    pub fn move_window(
        &self,
        window_id: u32,
        position: Option<Point>,
        size: Option<(f64, f64)>,
        focus_mode: FocusMode,
    ) -> Result<(WindowInfo, bool), RpcError> {
        let win = self
            .windows(None)?
            .into_iter()
            .find(|w| w.id == window_id)
            .ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("window w{window_id} not found on X11 display"),
                    "Call list_windows to inspect currently open windows.",
                )
            })?;

        let clamped_pos = position.map(|pos| {
            let xi = pos
                .x
                .round()
                .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i32;
            let yi = pos
                .y
                .round()
                .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i32;
            (xi, yi)
        });
        let clamped_size = size.map(|(w, h)| {
            let wi = w.round().clamp(1.0, f64::from(u16::MAX)) as u32;
            let hi = h.round().clamp(1.0, f64::from(u16::MAX)) as u32;
            (wi, hi)
        });

        // Send EWMH _NET_MOVERESIZE_WINDOW for reparenting window managers, and also issue a
        // checked ConfigureWindow request (which handles bare Xvfb and catches BadWindow/BadValue).
        let mut flags: u32 = 1 | (2 << 12); // NorthWest gravity (1), source = pager/tool (2)
        let mut aux = ConfigureWindowAux::new();
        let (msg_x, msg_y) = if let Some((xi, yi)) = clamped_pos {
            flags |= (1 << 8) | (1 << 9);
            aux = aux.x(xi).y(yi);
            (xi as u32, yi as u32)
        } else {
            (0, 0)
        };
        let (msg_w, msg_h) = if let Some((wi, hi)) = clamped_size {
            flags |= (1 << 10) | (1 << 11);
            aux = aux.width(wi).height(hi);
            (wi, hi)
        } else {
            (0, 0)
        };

        let root = self.root();
        let event = ClientMessageEvent {
            response_type: xproto::CLIENT_MESSAGE_EVENT,
            format: 32,
            sequence: 0,
            window: window_id,
            type_: self.atoms.net_moveresize_window,
            data: ClientMessageData::from([flags, msg_x, msg_y, msg_w, msg_h]),
        };
        let _ = self.conn.send_event(
            false,
            root,
            EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
            event,
        );
        self.conn
            .configure_window(window_id, &aux)
            .map_err(x11_err)?
            .check()
            .map_err(x11_reply_err)?;
        self.conn.flush().map_err(x11_err)?;

        let used_background = focus_mode != FocusMode::Foreground;
        if !used_background {
            let _ = self.focus_window(window_id);
        }

        // Brief bounded poll so async reparenting EWMH window managers have a chance to apply the
        // move/resize before we report the updated bounds (exits immediately on bare Xvfb).
        let mut latest = None;
        for attempt in 0..5 {
            let fresh = self
                .windows(None)?
                .into_iter()
                .find(|w| w.id == window_id)
                .ok_or_else(|| {
                    RpcError::with_next(
                        ErrorCode::NotFound,
                        format!("window w{window_id} closed during move_window"),
                        "Call list_windows to inspect currently open windows.",
                    )
                })?;
            let pos_ok = clamped_pos.is_none_or(|(xi, yi)| {
                (fresh.bounds.x - f64::from(xi)).abs() <= 4.0
                    && (fresh.bounds.y - f64::from(yi)).abs() <= 4.0
            });
            let size_ok = clamped_size.is_none_or(|(wi, hi)| {
                (fresh.bounds.width - f64::from(wi)).abs() <= 4.0
                    && (fresh.bounds.height - f64::from(hi)).abs() <= 4.0
            });
            let changed = fresh.bounds != win.bounds;
            latest = Some(fresh);
            if (pos_ok && size_ok) || (attempt > 0 && changed) {
                break;
            }
            if attempt < 4 {
                std::thread::sleep(Duration::from_millis(15));
            }
        }
        Ok((latest.unwrap_or(win), used_background))
    }

    pub fn screen_state(&self) -> ScreenState {
        let root = self.root();
        if let Ok(cookie) = screensaver::query_info(&self.conn, root)
            && let Ok(reply) = cookie.reply()
        {
            // ScreenSaver state 1 = On (blanked/locked); 0 = Off; 3 = Disabled.
            if reply.state == 1 {
                return ScreenState::DisplayAsleep;
            }
        }
        ScreenState::Unlocked
    }

    pub fn wake_display(&self) -> Result<bool, RpcError> {
        let _ = self.conn.force_screen_saver(xproto::ScreenSaver::RESET);
        self.conn.flush().map_err(x11_err)?;
        Ok(true)
    }

    /// Capture a display, background/foreground window, app, or region in memory via X11 ZPixmap.
    pub fn capture(
        &self,
        target: &ScreenshotTarget,
        format: ImageFormat,
        annotate: &[AnnotateBox],
        focus_mode: FocusMode,
        max_width: Option<u32>,
    ) -> Result<RawScreenshot, RpcError> {
        let raw = self.capture_raw(target, focus_mode)?;
        Box::new(raw).finalize(format, annotate, max_width)
    }

    /// Grab an unannotated X11 RGBA8 frame so `DesktopEngine` can overlap X11 capture with AT-SPI2
    /// snapshots before Set-of-Marks drawing and image encoding.
    pub fn capture_raw(
        &self,
        target: &ScreenshotTarget,
        focus_mode: FocusMode,
    ) -> Result<LinuxRawFrame, RpcError> {
        let root = self.root();
        let displays = self.displays()?;

        match target {
            ScreenshotTarget::Display { index } => {
                let disp = match index {
                    Some(i) => displays.get(*i as usize).ok_or_else(|| {
                        RpcError::new(
                            ErrorCode::NotFound,
                            format!("display {i} not found ({} active)", displays.len()),
                        )
                    })?,
                    None => displays
                        .iter()
                        .find(|d| d.main)
                        .or_else(|| displays.first())
                        .ok_or_else(|| RpcError::new(ErrorCode::NotFound, "no active displays"))?,
                };
                let x = disp.bounds.x.round() as i16;
                let y = disp.bounds.y.round() as i16;
                let w = disp.pixel_width.clamp(1, u32::from(u16::MAX)) as u16;
                let h = disp.pixel_height.clamp(1, u32::from(u16::MAX)) as u16;
                let rgba = self.grab_drawable_rgba(root, x, y, w, h)?;
                Ok(LinuxRawFrame {
                    rgba,
                    width: u32::from(w),
                    height: u32::from(h),
                    display_bounds: disp.bounds,
                })
            }
            ScreenshotTarget::Region {
                x,
                y,
                width,
                height,
                display,
            } => {
                let screen = self.screen();
                let req = Rect {
                    x: *x,
                    y: *y,
                    width: *width,
                    height: *height,
                };
                let (rx, ry, rw, rh, clipped) = resolve_x11_region_capture(
                    &displays,
                    req,
                    *display,
                    screen.width_in_pixels,
                    screen.height_in_pixels,
                )?;
                let rgba = self.grab_drawable_rgba(root, rx, ry, rw, rh)?;
                Ok(LinuxRawFrame {
                    rgba,
                    width: u32::from(rw),
                    height: u32::from(rh),
                    display_bounds: clipped,
                })
            }
            ScreenshotTarget::Window { window_id } => {
                self.capture_window_raw(*window_id, focus_mode)
            }
            ScreenshotTarget::App { app } => {
                let wins = self.windows(Some(app))?;
                let first = wins.first().ok_or_else(|| {
                    RpcError::with_next(
                        ErrorCode::NotFound,
                        format!("no visible window found for app {app:?}"),
                        "Open the app or call list_windows to inspect available windows.",
                    )
                })?;
                self.capture_window_raw(first.id, focus_mode)
            }
        }
    }

    fn capture_window_raw(
        &self,
        window_id: u32,
        focus_mode: FocusMode,
    ) -> Result<LinuxRawFrame, RpcError> {
        if focus_mode == FocusMode::Foreground {
            let _ = self.focus_window(window_id);
            std::thread::sleep(Duration::from_millis(40));
        }

        let bounds = self.window_screen_bounds(window_id).ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{window_id} not found or has empty geometry"),
                "Call list_windows to check active window IDs.",
            )
        })?;
        let w = bounds.width.round().clamp(1.0, f64::from(u16::MAX)) as u16;
        let h = bounds.height.round().clamp(1.0, f64::from(u16::MAX)) as u16;

        // Try direct window drawable capture first (works on occluded/background windows when
        // Composite redirection is active!). If X11 returns BadMatch (e.g. partially offscreen
        // or unredirected window), fall back cleanly to the clipped intersection on root.
        let _ = composite::query_version(&self.conn, 0, 4);
        let (rgba, final_w, final_h, final_bounds) = match self
            .grab_drawable_rgba(window_id, 0, 0, w, h)
        {
            Ok(px) => (px, u32::from(w), u32::from(h), bounds),
            Err(_) => {
                let root = self.root();
                let screen = self.screen();
                let (cx, cy, cw, ch, clipped) =
                    clip_rect_to_screen(bounds, screen.width_in_pixels, screen.height_in_pixels)
                        .ok_or_else(|| {
                            RpcError::with_next(
                                ErrorCode::NotFound,
                                format!(
                                    "window w{window_id} lies completely outside the X11 screen"
                                ),
                                "Move or focus the window onto a visible display before capturing.",
                            )
                        })?;
                let px = self.grab_drawable_rgba(root, cx, cy, cw, ch)?;
                (px, u32::from(cw), u32::from(ch), clipped)
            }
        };

        Ok(LinuxRawFrame {
            rgba,
            width: final_w,
            height: final_h,
            display_bounds: final_bounds,
        })
    }

    fn grab_drawable_rgba(
        &self,
        drawable: Window,
        x: i16,
        y: i16,
        width: u16,
        height: u16,
    ) -> Result<Vec<u8>, RpcError> {
        let reply = self
            .conn
            .get_image(X11ImageFormat::Z_PIXMAP, drawable, x, y, width, height, !0)
            .map_err(x11_err)?
            .reply()
            .map_err(x11_reply_err)?;

        let bpp = self.bits_per_pixel_for_depth(reply.depth);
        let (rm, gm, bm) = self.visual_masks(reply.visual);
        zpixmap_to_rgba(
            &reply.data,
            ZPixmapFormat {
                width: u32::from(width),
                height: u32::from(height),
                bits_per_pixel: bpp,
                red_mask: rm,
                green_mask: gm,
                blue_mask: bm,
                msb_first: self.msb_first(),
            },
        )
    }

    // ---- XTest synthetic input ----

    pub fn hover_point(
        &self,
        stop_flag: &AtomicBool,
        point: Point,
    ) -> Result<StepExecInfo, RpcError> {
        check_stopped(stop_flag)?;
        self.warp_pointer(point)?;
        Ok(StepExecInfo {
            detail: format!("xtest hovered ({:.0},{:.0})", point.x, point.y),
            used_background: false,
        })
    }

    pub fn click_point(
        &self,
        stop_flag: &AtomicBool,
        point: Point,
        button: MouseButton,
        count: u8,
        mods: Modifiers,
    ) -> Result<StepExecInfo, RpcError> {
        check_stopped(stop_flag)?;
        let btn = x11_mouse_button(button);
        let mod_codes = self.resolve_modifier_keycodes(mods)?;
        self.warp_pointer(point)?;
        self.press_keycodes(&mod_codes, true)?;
        let res = (|| -> Result<(), RpcError> {
            for i in 0..count.max(1) {
                check_stopped(stop_flag)?;
                self.fake_button(btn, true)?;
                std::thread::sleep(Duration::from_millis(12));
                self.fake_button(btn, false)?;
                if i + 1 < count {
                    std::thread::sleep(Duration::from_millis(45));
                }
            }
            Ok(())
        })();
        let _ = self.press_keycodes_rev(&mod_codes, false);
        res?;
        Ok(StepExecInfo {
            detail: format!(
                "xtest clicked ({:.0},{:.0}) {:?} x{}",
                point.x,
                point.y,
                button,
                count.max(1)
            ),
            used_background: false,
        })
    }

    pub fn drag(
        &self,
        stop_flag: &AtomicBool,
        from: Point,
        to: Point,
        mods: Modifiers,
    ) -> Result<StepExecInfo, RpcError> {
        check_stopped(stop_flag)?;
        let mod_codes = self.resolve_modifier_keycodes(mods)?;
        self.warp_pointer(from)?;
        self.press_keycodes(&mod_codes, true)?;
        let mut button_down = false;
        let res = (|| -> Result<(), RpcError> {
            self.fake_button(1, true)?;
            button_down = true;
            let steps = 12usize;
            for i in 1..=steps {
                check_stopped(stop_flag)?;
                let t = i as f64 / steps as f64;
                let p = Point {
                    x: from.x + (to.x - from.x) * t,
                    y: from.y + (to.y - from.y) * t,
                };
                self.warp_pointer(p)?;
                std::thread::sleep(Duration::from_millis(8));
            }
            Ok(())
        })();
        if button_down {
            let _ = self.fake_button(1, false);
        }
        let _ = self.press_keycodes_rev(&mod_codes, false);
        res?;
        Ok(StepExecInfo {
            detail: format!(
                "xtest dragged ({:.0},{:.0}) -> ({:.0},{:.0})",
                from.x, from.y, to.x, to.y
            ),
            used_background: false,
        })
    }

    pub fn scroll(
        &self,
        stop_flag: &AtomicBool,
        point: Point,
        direction: ScrollDirection,
        amount: u32,
    ) -> Result<StepExecInfo, RpcError> {
        check_stopped(stop_flag)?;
        self.warp_pointer(point)?;
        let btn = match direction {
            ScrollDirection::Up => 4,
            ScrollDirection::Down => 5,
            ScrollDirection::Left => 6,
            ScrollDirection::Right => 7,
        };
        let clicks = amount.clamp(1, 50);
        for _ in 0..clicks {
            check_stopped(stop_flag)?;
            self.fake_button(btn, true)?;
            self.fake_button(btn, false)?;
            std::thread::sleep(Duration::from_millis(6));
        }
        Ok(StepExecInfo {
            detail: format!(
                "xtest scrolled {:?} x{} at ({:.0},{:.0})",
                direction, clicks, point.x, point.y
            ),
            used_background: false,
        })
    }

    pub fn press_key_combo(
        &self,
        stop_flag: &AtomicBool,
        combo: KeyCombo,
        repeat: u8,
    ) -> Result<StepExecInfo, RpcError> {
        check_stopped(stop_flag)?;
        let keymap = self.load_keymap()?;
        let (keycode, extra_shift) = keymap.lookup(combo.key.x11_keysym()).ok_or_else(|| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("X11 keymap has no keycode for {:?}", combo.key),
            )
        })?;
        let mut mods = combo.modifiers;
        if extra_shift {
            mods.shift = true;
        }
        let mod_codes = keymap.modifier_keycodes(mods);
        self.press_keycodes(&mod_codes, true)?;
        let res = (|| -> Result<(), RpcError> {
            for i in 0..repeat.max(1) {
                check_stopped(stop_flag)?;
                self.fake_key(keycode, true)?;
                std::thread::sleep(Duration::from_millis(8));
                self.fake_key(keycode, false)?;
                if i + 1 < repeat {
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            Ok(())
        })();
        let _ = self.press_keycodes_rev(&mod_codes, false);
        res?;
        Ok(StepExecInfo {
            detail: format!("xtest pressed {:?} x{}", combo.key, repeat.max(1)),
            used_background: false,
        })
    }

    /// Type ASCII/mapped characters directly via XTest key events, always releasing Shift on error.
    pub fn type_text(&self, stop_flag: &AtomicBool, text: &str) -> Result<usize, RpcError> {
        let keymap = self.load_keymap()?;
        let shift_code = keymap.lookup(XK_SHIFT_L).map(|(kc, _)| kc);
        let mut typed = 0usize;
        for ch in text.chars() {
            check_stopped(stop_flag)?;
            let Some(keysym) = char_to_x11_keysym(ch) else {
                continue;
            };
            let Some((keycode, needs_shift)) = keymap.lookup(keysym) else {
                return Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    format!("character {ch:?} is not mapped in the current X11 keymap"),
                    "Install xclip or xsel so agent-desktop can paste Unicode text via clipboard.",
                ));
            };
            let shift_pressed = if needs_shift && let Some(sc) = shift_code {
                self.fake_key(sc, true)?;
                Some(sc)
            } else {
                None
            };
            let step_res = (|| -> Result<(), RpcError> {
                self.fake_key(keycode, true)?;
                self.fake_key(keycode, false)?;
                Ok(())
            })();
            if let Some(sc) = shift_pressed {
                let _ = self.fake_key(sc, false);
            }
            step_res?;
            typed += 1;
            std::thread::sleep(Duration::from_millis(4));
        }
        Ok(typed)
    }

    /// Save clipboard, write `text` via `xclip`/`xsel`, send `Ctrl+V`, and restore or clear clipboard.
    pub fn paste_text_via_clipboard(
        &self,
        stop_flag: &AtomicBool,
        display: &str,
        xauth_path: Option<&Path>,
        text: &str,
    ) -> Result<(), RpcError> {
        paste_text_via_clipboard_with(
            stop_flag,
            text,
            || read_x11_clipboard(display, xauth_path).ok(),
            |val| write_x11_clipboard(display, xauth_path, val),
            || clear_x11_clipboard(display, xauth_path),
            |combo| self.press_key_combo(stop_flag, combo, 1).map(|_| ()),
            |dur| crate::wayland::sleep_abortable(stop_flag, dur),
        )
    }

    // ---- Internal helpers ----

    pub fn warp_pointer(&self, point: Point) -> Result<(), RpcError> {
        let root = self.root();
        let x = point
            .x
            .round()
            .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
        let y = point
            .y
            .round()
            .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
        xtest::fake_input(
            &self.conn,
            XTEST_MOTION_NOTIFY,
            0,
            CURRENT_TIME,
            root,
            x,
            y,
            0,
        )
        .map_err(x11_err)?;
        self.conn.flush().map_err(x11_err)?;
        Ok(())
    }

    fn fake_button(&self, button: u8, press: bool) -> Result<(), RpcError> {
        let ty = if press {
            XTEST_BUTTON_PRESS
        } else {
            XTEST_BUTTON_RELEASE
        };
        xtest::fake_input(&self.conn, ty, button, CURRENT_TIME, x11rb::NONE, 0, 0, 0)
            .map_err(x11_err)?;
        self.conn.flush().map_err(x11_err)?;
        Ok(())
    }

    fn fake_key(&self, keycode: u8, press: bool) -> Result<(), RpcError> {
        let ty = if press {
            XTEST_KEY_PRESS
        } else {
            XTEST_KEY_RELEASE
        };
        xtest::fake_input(&self.conn, ty, keycode, CURRENT_TIME, x11rb::NONE, 0, 0, 0)
            .map_err(x11_err)?;
        self.conn.flush().map_err(x11_err)?;
        Ok(())
    }

    fn press_keycodes(&self, codes: &[u8], press: bool) -> Result<(), RpcError> {
        for &kc in codes {
            self.fake_key(kc, press)?;
        }
        Ok(())
    }

    fn press_keycodes_rev(&self, codes: &[u8], press: bool) -> Result<(), RpcError> {
        for &kc in codes.iter().rev() {
            self.fake_key(kc, press)?;
        }
        Ok(())
    }

    fn resolve_modifier_keycodes(&self, mods: Modifiers) -> Result<Vec<u8>, RpcError> {
        if mods.is_empty() {
            return Ok(Vec::new());
        }
        let km = self.load_keymap()?;
        Ok(km.modifier_keycodes(mods))
    }

    fn load_keymap(&self) -> Result<X11Keymap, RpcError> {
        let min_kc = self.conn.setup().min_keycode;
        let max_kc = self.conn.setup().max_keycode;
        let count = max_kc.saturating_sub(min_kc).saturating_add(1);
        let reply = self
            .conn
            .get_keyboard_mapping(min_kc, count)
            .map_err(x11_err)?
            .reply()
            .map_err(x11_reply_err)?;
        Ok(X11Keymap::from_mapping(
            min_kc,
            reply.keysyms_per_keycode,
            &reply.keysyms,
        ))
    }

    #[must_use]
    pub fn active_window_id(&self) -> Option<Window> {
        if let Some(wid) = self.read_u32_prop(self.root(), self.atoms.net_active_window)
            && wid != 0
        {
            return Some(wid);
        }
        self.conn
            .get_input_focus()
            .ok()
            .and_then(|c| c.reply().ok())
            .map(|r| r.focus)
            .filter(|&w| w != 0 && w != 1 && w != self.root())
    }

    fn read_window_list_prop(&self, win: Window, prop: Atom) -> Vec<Window> {
        let Ok(cookie) = self
            .conn
            .get_property(false, win, prop, AtomEnum::WINDOW, 0, 4096)
        else {
            return Vec::new();
        };
        let Ok(reply) = cookie.reply() else {
            return Vec::new();
        };
        reply
            .value32()
            .map(|iter| iter.collect())
            .unwrap_or_default()
    }

    fn read_u32_prop(&self, win: Window, prop: Atom) -> Option<u32> {
        let reply = self
            .conn
            .get_property(false, win, prop, AtomEnum::ANY, 0, 4)
            .ok()?
            .reply()
            .ok()?;
        reply.value32()?.next()
    }

    fn read_atoms_prop(&self, win: Window, prop: Atom) -> Vec<Atom> {
        let Ok(cookie) = self
            .conn
            .get_property(false, win, prop, AtomEnum::ATOM, 0, 64)
        else {
            return Vec::new();
        };
        let Ok(reply) = cookie.reply() else {
            return Vec::new();
        };
        reply
            .value32()
            .map(|iter| iter.collect())
            .unwrap_or_default()
    }

    fn is_ignored_window_type(&self, win: Window) -> bool {
        let types = self.read_atoms_prop(win, self.atoms.net_wm_window_type);
        types.iter().any(|&a| {
            a == self.atoms.net_wm_window_type_desktop || a == self.atoms.net_wm_window_type_dock
        })
    }

    fn is_hidden_state(&self, win: Window) -> bool {
        let states = self.read_atoms_prop(win, self.atoms.net_wm_state);
        states.contains(&self.atoms.net_wm_state_hidden)
    }

    fn read_window_title(&self, win: Window) -> Option<String> {
        if let Ok(reply) = self
            .conn
            .get_property(
                false,
                win,
                self.atoms.net_wm_name,
                self.atoms.utf8_string,
                0,
                1024,
            )
            .map(|c| c.reply())
            && let Ok(reply) = reply
            && !reply.value.is_empty()
            && let Ok(s) = String::from_utf8(reply.value)
        {
            return Some(s);
        }
        let reply = self
            .conn
            .get_property(false, win, AtomEnum::WM_NAME, AtomEnum::ANY, 0, 1024)
            .ok()?
            .reply()
            .ok()?;
        if reply.value.is_empty() {
            return None;
        }
        Some(String::from_utf8_lossy(&reply.value).into_owned())
    }

    fn read_wm_class(&self, win: Window) -> Option<(String, String)> {
        let reply = self
            .conn
            .get_property(false, win, AtomEnum::WM_CLASS, AtomEnum::STRING, 0, 256)
            .ok()?
            .reply()
            .ok()?;
        if reply.value.is_empty() {
            return None;
        }
        let mut parts = reply.value.split(|&b| b == 0);
        let inst = parts
            .next()
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .unwrap_or_default();
        let cls = parts
            .next()
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .unwrap_or_default();
        if inst.is_empty() && cls.is_empty() {
            None
        } else {
            Some((inst, cls))
        }
    }

    fn window_screen_bounds(&self, win: Window) -> Option<Rect> {
        let geom = self.conn.get_geometry(win).ok()?.reply().ok()?;
        let trans = self
            .conn
            .translate_coordinates(win, self.root(), 0, 0)
            .ok()?
            .reply()
            .ok()?;
        Some(Rect {
            x: f64::from(trans.dst_x),
            y: f64::from(trans.dst_y),
            width: f64::from(geom.width),
            height: f64::from(geom.height),
        })
    }
}

/// Connect to an X11 display using an explicit `MIT-MAGIC-COOKIE-1` without mutating process env.
fn connect_with_cookie(
    display: &str,
    cookie: &[u8],
) -> Result<(RustConnection, usize), ConnectAttemptError> {
    use std::os::unix::net::UnixStream;

    let trimmed = display.trim().trim_start_matches(':');
    let (dpy_str, screen_str) = trimmed
        .split_once('.')
        .map_or((trimmed, "0"), |(d, s)| (d, s));
    let dpy_num: u32 = dpy_str.parse().map_err(|_| ConnectAttemptError {
        error: RpcError::new(
            ErrorCode::BackendError,
            format!("invalid X11 display {display:?}"),
        ),
        transient: false,
    })?;
    let screen: usize = screen_str.parse().unwrap_or(0);
    let sock_path = format!("/tmp/.X11-unix/X{dpy_num}");
    let unix = UnixStream::connect(&sock_path).map_err(|err| ConnectAttemptError {
        transient: is_transient_io_error(err.kind()),
        error: RpcError::new(
            ErrorCode::BackendError,
            format!("failed to connect to X11 Unix socket {sock_path}: {err}"),
        ),
    })?;
    let (stream, _) = DefaultStream::from_unix_stream(unix).map_err(|err| ConnectAttemptError {
        transient: is_transient_io_error(err.kind()),
        error: RpcError::new(
            ErrorCode::BackendError,
            format!("failed to wrap X11 Unix stream {sock_path}: {err}"),
        ),
    })?;
    let conn = RustConnection::connect_to_stream_with_auth_info(
        stream,
        screen,
        b"MIT-MAGIC-COOKIE-1".to_vec(),
        cookie.to_vec(),
    )
    .map_err(|err| ConnectAttemptError {
        transient: is_transient_connect_error(&err),
        error: RpcError::new(
            ErrorCode::BackendError,
            format!("X11 auth handshake failed on {display:?}: {err}"),
        ),
    })?;
    Ok((conn, screen))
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

/// Validate and resolve an X11 [`ScreenshotTarget::Region`] against active `displays` and the
/// root X11 screen `[0, screen_w) x [0, screen_h)`.
pub fn resolve_x11_region_capture(
    displays: &[DisplayInfo],
    region: Rect,
    display: Option<u32>,
    screen_w: u16,
    screen_h: u16,
) -> Result<(i16, i16, u16, u16, Rect), RpcError> {
    if region.is_empty()
        || !(region.x + region.width).is_finite()
        || !(region.y + region.height).is_finite()
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "requested capture region requires finite coordinates and positive width/height",
            "Pass a region with finite coordinates and positive width and height overlapping an active display.",
        ));
    }

    let target_rect = match display {
        Some(idx) => {
            let disp = displays.get(idx as usize).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("display {idx} not found ({} active)", displays.len()),
                    "Call list_windows with include_displays=true to inspect active displays.",
                )
            })?;
            intersect_rect(region, disp.bounds).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!("requested capture region does not overlap display {idx}"),
                    "Pass a region overlapping the target display's bounds, or omit display to capture across the X11 screen.",
                )
            })?
        }
        None => region,
    };

    clip_rect_to_screen(target_rect, screen_w, screen_h).ok_or_else(|| {
        let message = match display {
            Some(idx) => {
                format!("requested capture region on display {idx} lies outside the X11 screen")
            }
            None => "requested capture region lies completely outside the X11 screen".to_string(),
        };
        RpcError::with_next(
            ErrorCode::InvalidInput,
            message,
            "Pass a region overlapping the active display bounds.",
        )
    })
}

/// Intersect a requested rectangle with the root X11 screen `[0, screen_w) x [0, screen_h)`.
#[must_use]
pub fn clip_rect_to_screen(
    rect: Rect,
    screen_w: u16,
    screen_h: u16,
) -> Option<(i16, i16, u16, u16, Rect)> {
    if rect.is_empty() || !(rect.x + rect.width).is_finite() || !(rect.y + rect.height).is_finite()
    {
        return None;
    }
    let sw = i32::from(screen_w);
    let sh = i32::from(screen_h);
    let x0 = (rect.x.round() as i32).clamp(0, sw);
    let y0 = (rect.y.round() as i32).clamp(0, sh);
    let x1 = ((rect.x + rect.width).round() as i32).clamp(0, sw);
    let y1 = ((rect.y + rect.height).round() as i32).clamp(0, sh);
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 0 || h <= 0 {
        return None;
    }
    let clipped = Rect {
        x: f64::from(x0),
        y: f64::from(y0),
        width: f64::from(w),
        height: f64::from(h),
    };
    Some((x0 as i16, y0 as i16, w as u16, h as u16, clipped))
}

struct ClipboardTool<'a> {
    bin: &'a OsStr,
    args: &'a [&'a str],
    timeout: Duration,
}

/// Read X11 clipboard text using `xclip` or `xsel`.
pub fn read_x11_clipboard(display: &str, xauth_path: Option<&Path>) -> Result<String, RpcError> {
    read_x11_clipboard_with(
        display,
        xauth_path,
        &[
            ClipboardTool {
                bin: OsStr::new("xclip"),
                args: &["-o", "-selection", "clipboard"],
                timeout: X11_CLIPBOARD_TIMEOUT,
            },
            ClipboardTool {
                bin: OsStr::new("xsel"),
                args: &["-ob"],
                timeout: X11_CLIPBOARD_TIMEOUT,
            },
        ],
    )
}

fn read_x11_clipboard_with(
    display: &str,
    xauth_path: Option<&Path>,
    tools: &[ClipboardTool<'_>],
) -> Result<String, RpcError> {
    let mut last_timeout: Option<RpcError> = None;
    for tool in tools {
        let mut cmd = Command::new(tool.bin);
        cmd.args(tool.args).env("DISPLAY", display);
        if let Some(auth) = xauth_path {
            cmd.env("XAUTHORITY", auth);
        }
        match run_command_with_timeout(
            cmd,
            None,
            OutputMode::Capture {
                max_bytes: CLIPBOARD_MAX_OUTPUT_BYTES,
            },
            tool.timeout,
        ) {
            Ok(out) if out.status.success() => {
                return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
            }
            Err(SubprocessError::TimedOut {
                timeout: elapsed,
                pid,
            }) => {
                let tool_name = tool.bin.to_string_lossy();
                tracing::warn!(
                    tool = %tool_name,
                    pid,
                    timeout_ms = elapsed.as_millis(),
                    "X11 clipboard read helper timed out"
                );
                last_timeout = Some(timeout_rpc_error(
                    &tool_name,
                    elapsed,
                    "The X11 clipboard owner did not respond in time; check whether the source application is frozen or retry.",
                ));
            }
            Ok(_) | Err(SubprocessError::Spawn(_) | SubprocessError::Wait(_)) => {}
        }
    }
    if let Some(timeout_err) = last_timeout {
        return Err(timeout_err);
    }
    Err(RpcError::with_next(
        ErrorCode::BackendError,
        "unable to read X11 clipboard (neither xclip nor xsel succeeded)",
        "Install xclip (`sudo apt install xclip`) or xsel.",
    ))
}

/// Write X11 clipboard text using `xclip` or `xsel`.
pub fn write_x11_clipboard(
    display: &str,
    xauth_path: Option<&Path>,
    text: &str,
) -> Result<(), RpcError> {
    write_x11_clipboard_with(
        display,
        xauth_path,
        text,
        &[
            ClipboardTool {
                bin: OsStr::new("xclip"),
                args: &["-i", "-selection", "clipboard"],
                timeout: X11_CLIPBOARD_TIMEOUT,
            },
            ClipboardTool {
                bin: OsStr::new("xsel"),
                args: &["-ib"],
                timeout: X11_CLIPBOARD_TIMEOUT,
            },
        ],
    )
}

fn write_x11_clipboard_with(
    display: &str,
    xauth_path: Option<&Path>,
    text: &str,
    tools: &[ClipboardTool<'_>],
) -> Result<(), RpcError> {
    let mut last_timeout: Option<RpcError> = None;
    for tool in tools {
        let mut cmd = Command::new(tool.bin);
        cmd.args(tool.args).env("DISPLAY", display);
        if let Some(auth) = xauth_path {
            cmd.env("XAUTHORITY", auth);
        }
        // Preserve Stdio::null() on stdout/stderr so xclip/xsel's forked selection-owner child
        // does not hold captured pipes open after the parent exits.
        match run_command_with_timeout(cmd, Some(text.as_bytes()), OutputMode::Null, tool.timeout) {
            Ok(out) if out.status.success() && out.stdin_error.is_none() => {
                return Ok(());
            }
            Err(SubprocessError::TimedOut {
                timeout: elapsed,
                pid,
            }) => {
                let tool_name = tool.bin.to_string_lossy();
                tracing::warn!(
                    tool = %tool_name,
                    pid,
                    timeout_ms = elapsed.as_millis(),
                    "X11 clipboard write helper timed out"
                );
                last_timeout = Some(timeout_rpc_error(
                    &tool_name,
                    elapsed,
                    "The X11 server or clipboard helper did not respond in time; verify DISPLAY is responsive and retry.",
                ));
            }
            Ok(_) | Err(SubprocessError::Spawn(_) | SubprocessError::Wait(_)) => {}
        }
    }
    if let Some(timeout_err) = last_timeout {
        return Err(timeout_err);
    }
    Err(RpcError::with_next(
        ErrorCode::BackendError,
        "unable to write X11 clipboard (neither xclip nor xsel succeeded)",
        "Install xclip (`sudo apt install xclip`) or xsel.",
    ))
}

struct ClipboardClearTool<'a> {
    bin: &'a OsStr,
    args: &'a [&'a str],
    stdin: Option<&'a [u8]>,
    timeout: Duration,
}

/// Clear X11 clipboard contents using `xsel -cb` or empty-stdin `xclip -i -selection clipboard`.
pub fn clear_x11_clipboard(display: &str, xauth_path: Option<&Path>) -> Result<(), RpcError> {
    clear_x11_clipboard_with(
        display,
        xauth_path,
        &[
            ClipboardClearTool {
                bin: OsStr::new("xsel"),
                args: &["-cb"],
                stdin: None,
                timeout: X11_CLIPBOARD_TIMEOUT,
            },
            ClipboardClearTool {
                bin: OsStr::new("xclip"),
                args: &["-i", "-selection", "clipboard"],
                stdin: Some(b"".as_slice()),
                timeout: X11_CLIPBOARD_TIMEOUT,
            },
        ],
    )
}

fn clear_x11_clipboard_with(
    display: &str,
    xauth_path: Option<&Path>,
    tools: &[ClipboardClearTool<'_>],
) -> Result<(), RpcError> {
    let mut last_timeout: Option<RpcError> = None;
    for tool in tools {
        let mut cmd = Command::new(tool.bin);
        cmd.args(tool.args).env("DISPLAY", display);
        if let Some(auth) = xauth_path {
            cmd.env("XAUTHORITY", auth);
        }
        // Preserve Stdio::null() on stdout/stderr so xclip's forked selection-owner child
        // does not hold captured pipes open after the parent exits.
        match run_command_with_timeout(cmd, tool.stdin, OutputMode::Null, tool.timeout) {
            Ok(out) if out.status.success() && out.stdin_error.is_none() => {
                return Ok(());
            }
            Err(SubprocessError::TimedOut {
                timeout: elapsed,
                pid,
            }) => {
                let tool_name = tool.bin.to_string_lossy();
                tracing::warn!(
                    tool = %tool_name,
                    pid,
                    timeout_ms = elapsed.as_millis(),
                    "X11 clipboard clear helper timed out"
                );
                last_timeout = Some(timeout_rpc_error(
                    &tool_name,
                    elapsed,
                    "The X11 server or clipboard helper did not respond in time; verify DISPLAY is responsive and retry.",
                ));
            }
            Ok(_) | Err(SubprocessError::Spawn(_) | SubprocessError::Wait(_)) => {}
        }
    }
    if let Some(timeout_err) = last_timeout {
        return Err(timeout_err);
    }
    Err(RpcError::with_next(
        ErrorCode::BackendError,
        "unable to clear X11 clipboard (neither xsel nor xclip succeeded)",
        "Install xsel or xclip (`sudo apt install xclip`).",
    ))
}

fn paste_text_via_clipboard_with<FRead, FWrite, FClear, FPaste, FSettle>(
    stop_flag: &AtomicBool,
    text: &str,
    read_clip: FRead,
    mut write_clip: FWrite,
    clear_clip: FClear,
    send_paste_combo: FPaste,
    mut settle: FSettle,
) -> Result<(), RpcError>
where
    FRead: FnOnce() -> Option<String>,
    FWrite: FnMut(&str) -> Result<(), RpcError>,
    FClear: FnOnce() -> Result<(), RpcError>,
    FPaste: FnOnce(KeyCombo) -> Result<(), RpcError>,
    FSettle: FnMut(Duration) -> Result<(), RpcError>,
{
    check_stopped(stop_flag)?;
    let prev = read_clip();
    write_clip(text)?;
    let paste_res = (|| -> Result<(), RpcError> {
        settle(X11_PRE_PASTE_SETTLE)?;
        send_paste_combo(KeyCombo {
            key: desktop_proto::KeyCode::V,
            modifiers: Modifiers {
                ctrl: true,
                ..Modifiers::default()
            },
        })?;
        settle(X11_POST_PASTE_SETTLE)?;
        Ok(())
    })();
    if let Some(old) = prev {
        let _ = write_clip(&old);
    } else {
        let _ = clear_clip();
    }
    paste_res
}

struct X11Keymap {
    map: HashMap<u32, (u8, bool)>,
}

impl X11Keymap {
    /// Two-pass X11 keymap index: unshifted column-0 always takes precedence over shifted column-1.
    fn from_mapping(min_kc: u8, per_keycode: u8, keysyms: &[u32]) -> Self {
        let mut map = HashMap::new();
        let stride = usize::from(per_keycode.max(1));

        // Pass 1: column 0 (unshifted).
        for (idx, chunk) in keysyms.chunks(stride).enumerate() {
            let Some(kc) = min_kc.checked_add(idx as u8) else {
                break;
            };
            if let Some(&sym0) = chunk.first()
                && sym0 != 0
            {
                map.entry(sym0).or_insert((kc, false));
            }
        }

        // Pass 2: column 1 (shifted) only when not already mapped unshifted.
        for (idx, chunk) in keysyms.chunks(stride).enumerate() {
            let Some(kc) = min_kc.checked_add(idx as u8) else {
                break;
            };
            if let Some(&sym1) = chunk.get(1)
                && sym1 != 0
            {
                map.entry(sym1).or_insert((kc, true));
            }
        }
        Self { map }
    }

    fn lookup(&self, keysym: u32) -> Option<(u8, bool)> {
        if let Some(found) = self.map.get(&keysym).copied() {
            return Some(found);
        }
        // Standard X11 core protocol rule: if a keycode only lists lowercase `[XK_a, 0]`,
        // Shift + that keycode produces uppercase `XK_A`.
        if (u32::from(b'A')..=u32::from(b'Z')).contains(&keysym) {
            let lower = keysym + 32;
            if let Some((kc, _)) = self.map.get(&lower).copied() {
                return Some((kc, true));
            }
        }
        None
    }

    fn modifier_keycodes(&self, mods: Modifiers) -> Vec<u8> {
        let mut codes = Vec::new();
        if mods.ctrl
            && let Some((kc, _)) = self.lookup(XK_CONTROL_L)
        {
            codes.push(kc);
        }
        if mods.alt
            && let Some((kc, _)) = self.lookup(XK_ALT_L)
        {
            codes.push(kc);
        }
        if mods.cmd
            && let Some((kc, _)) = self.lookup(XK_SUPER_L)
        {
            codes.push(kc);
        }
        if mods.shift
            && let Some((kc, _)) = self.lookup(XK_SHIFT_L)
        {
            codes.push(kc);
        }
        codes
    }
}

fn x11_mouse_button(button: MouseButton) -> u8 {
    match button {
        MouseButton::Left => 1,
        MouseButton::Middle => 2,
        MouseButton::Right => 3,
    }
}

fn check_stopped(stop_flag: &AtomicBool) -> Result<(), RpcError> {
    if stop_flag.load(Ordering::SeqCst) {
        return Err(RpcError::with_next(
            ErrorCode::StoppedByUser,
            "action interrupted by stop signal",
            "Start a new session when ready to continue.",
        ));
    }
    Ok(())
}

fn x11_err(err: impl std::fmt::Display) -> RpcError {
    RpcError::new(
        ErrorCode::BackendError,
        format!("X11 connection error: {err}"),
    )
}

fn x11_reply_err(err: impl std::fmt::Display) -> RpcError {
    RpcError::new(
        ErrorCode::BackendError,
        format!("X11 protocol error: {err}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keymap_prefers_unshifted_and_handles_implicit_uppercase() {
        // Keycode 38 -> ['a', 0] (minimal Xvfb style without explicit 'A' in col 1)
        // Keycode 39 -> ['1', '!']
        // Keycode 40 -> ['!', '@'] (unshifted '!' on later keycode should win over shifted col 1)
        let km = X11Keymap::from_mapping(
            38,
            2,
            &[
                u32::from(b'a'),
                0,
                u32::from(b'1'),
                u32::from(b'!'),
                u32::from(b'!'),
                u32::from(b'@'),
                XK_SHIFT_L,
                XK_SHIFT_L,
            ],
        );
        assert_eq!(km.lookup(u32::from(b'a')), Some((38, false)));
        assert_eq!(km.lookup(u32::from(b'A')), Some((38, true)));
        assert_eq!(km.lookup(u32::from(b'!')), Some((40, false)));
        assert_eq!(km.lookup(u32::from(b'@')), Some((40, true)));
        assert_eq!(
            km.modifier_keycodes(Modifiers {
                shift: true,
                ..Modifiers::default()
            }),
            vec![41]
        );
    }

    #[test]
    fn clips_partially_offscreen_and_negative_origin_windows_accurately() {
        // Partially below bottom edge: 800x600 at y=500 on 1280x800 -> 800x300 at (0,500)
        let (x, y, w, h, bounds) = clip_rect_to_screen(
            Rect {
                x: 0.0,
                y: 500.0,
                width: 800.0,
                height: 600.0,
            },
            1280,
            800,
        )
        .unwrap();
        assert_eq!((x, y, w, h), (0, 500, 800, 300));
        assert_eq!(bounds.height, 300.0);

        // Negative origin: 400x300 at (-100, -50) -> 300x250 at (0, 0)
        let (x, y, w, h, bounds) = clip_rect_to_screen(
            Rect {
                x: -100.0,
                y: -50.0,
                width: 400.0,
                height: 300.0,
            },
            1280,
            800,
        )
        .unwrap();
        assert_eq!((x, y, w, h), (0, 0, 300, 250));
        assert_eq!(bounds.x, 0.0);
        assert_eq!(bounds.width, 300.0);

        // Completely offscreen -> None
        assert!(
            clip_rect_to_screen(
                Rect {
                    x: 1500.0,
                    y: 0.0,
                    width: 200.0,
                    height: 200.0,
                },
                1280,
                800,
            )
            .is_none()
        );

        // Non-finite or non-positive rectangles -> None
        for bad in [
            Rect {
                x: f64::NAN,
                y: 0.0,
                width: 100.0,
                height: 100.0,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 100.0,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: -10.0,
            },
            Rect {
                x: f64::MAX,
                y: 0.0,
                width: f64::MAX,
                height: 100.0,
            },
        ] {
            assert!(clip_rect_to_screen(bad, 1280, 800).is_none());
        }
    }

    #[test]
    fn resolve_x11_region_capture_validates_display_and_clips_bounds() {
        let displays = vec![
            DisplayInfo {
                index: 0,
                id: 1,
                main: true,
                bounds: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
                pixel_width: 1920,
                pixel_height: 1080,
                scale: 1.0,
            },
            DisplayInfo {
                index: 1,
                id: 2,
                main: false,
                bounds: Rect {
                    x: 1920.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
                pixel_width: 1920,
                pixel_height: 1080,
                scale: 1.0,
            },
        ];

        // 1. Valid region wholly inside display 1 passes through unchanged.
        let (x, y, w, h, clipped) = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 2000.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            },
            Some(1),
            3840,
            1080,
        )
        .unwrap();
        assert_eq!((x, y, w, h), (2000, 100, 400, 300));
        assert_eq!(
            clipped,
            Rect {
                x: 2000.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            }
        );

        // 2. Partial overhang across display 0 and display 1 clips cleanly to display 1.
        let (x, y, w, h, clipped) = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 1800.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            },
            Some(1),
            3840,
            1080,
        )
        .unwrap();
        assert_eq!((x, y, w, h), (1920, 100, 280, 300));
        assert_eq!(
            clipped,
            Rect {
                x: 1920.0,
                y: 100.0,
                width: 280.0,
                height: 300.0,
            }
        );

        // 3. Partial overhang on display 0 clips to display 0 and root screen.
        let (x, y, w, h, clipped) = resolve_x11_region_capture(
            &displays,
            Rect {
                x: -50.0,
                y: 900.0,
                width: 200.0,
                height: 300.0,
            },
            Some(0),
            3840,
            1080,
        )
        .unwrap();
        assert_eq!((x, y, w, h), (0, 900, 150, 180));
        assert_eq!(
            clipped,
            Rect {
                x: 0.0,
                y: 900.0,
                width: 150.0,
                height: 180.0,
            }
        );

        // 4. Out-of-range display index returns NotFound with actionable next.
        let err = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 100.0,
                y: 100.0,
                width: 200.0,
                height: 200.0,
            },
            Some(99),
            3840,
            1080,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.message.contains("display 99 not found"));
        assert!(err.next.is_some());

        // 5. Region wholly on display 0 with display: Some(1) returns InvalidInput.
        let err = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 100.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            },
            Some(1),
            3840,
            1080,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert!(err.message.contains("does not overlap display 1"));
        assert!(err.next.is_some());

        // 6. Edge-touching region with zero overlap on display 1 returns InvalidInput.
        let err = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 1520.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            },
            Some(1),
            3840,
            1080,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);

        // 7. display: None preserves multi-monitor spanning regions and clips to root screen.
        let (x, y, w, h, clipped) = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 1800.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            },
            None,
            3840,
            1080,
        )
        .unwrap();
        assert_eq!((x, y, w, h), (1800, 100, 400, 300));
        assert_eq!(clipped.width, 400.0);

        // 8. display: None rejects completely off-screen regions with InvalidInput.
        let err = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 4000.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
            },
            None,
            3840,
            1080,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert!(err.next.is_some());

        // 9. Non-finite and non-positive regions fail fast with InvalidInput (even before display lookup).
        for bad in [
            Rect {
                x: f64::NAN,
                y: 0.0,
                width: 100.0,
                height: 100.0,
            },
            Rect {
                x: 0.0,
                y: f64::INFINITY,
                width: 100.0,
                height: 100.0,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 100.0,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: -5.0,
            },
            Rect {
                x: f64::MAX,
                y: 0.0,
                width: f64::MAX,
                height: 100.0,
            },
        ] {
            let err = resolve_x11_region_capture(&displays, bad, Some(99), 3840, 1080).unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidInput, "bad rect: {bad:?}");
        }

        // 10. Sub-pixel overlap that rounds to 0 pixels returns InvalidInput.
        let err = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 1920.0,
                y: 100.0,
                width: 0.3,
                height: 100.0,
            },
            Some(1),
            3840,
            1080,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);

        // 11. Display bounds extending beyond root screen still clip cleanly to root screen.
        let (x, y, w, h, _) = resolve_x11_region_capture(
            &displays,
            Rect {
                x: 1920.0,
                y: 100.0,
                width: 1920.0,
                height: 300.0,
            },
            Some(1),
            2560,
            1080,
        )
        .unwrap();
        assert_eq!((x, y, w, h), (1920, 100, 640, 300));
    }

    #[test]
    fn transient_connect_retry_recovers_and_fails_fast_on_permanent_errors() {
        assert!(is_transient_io_error(ErrorKind::ConnectionReset));
        assert!(is_transient_io_error(ErrorKind::ConnectionRefused));
        assert!(is_transient_io_error(ErrorKind::BrokenPipe));
        assert!(is_transient_io_error(ErrorKind::UnexpectedEof));
        assert!(!is_transient_io_error(ErrorKind::NotFound));
        assert!(!is_transient_io_error(ErrorKind::PermissionDenied));
        assert!(is_transient_connect_error(&ConnectError::Incomplete {
            expected: 8,
            received: 0,
        }));
        assert!(!is_transient_connect_error(&ConnectError::InvalidScreen));

        // Recovers after two transient resets (e.g. Xvfb server reset window).
        let mut attempts = 0usize;
        let val = retry_transient_connect(&[0, 0, 0], || {
            attempts += 1;
            if attempts < 3 {
                Err(ConnectAttemptError {
                    error: RpcError::new(ErrorCode::BackendError, "connection reset"),
                    transient: true,
                })
            } else {
                Ok("connected")
            }
        })
        .unwrap();
        assert_eq!(val, "connected");
        assert_eq!(attempts, 3);

        // Permanent error fails immediately without consuming retries.
        let mut permanent_attempts = 0usize;
        let err = retry_transient_connect::<()>(&[0, 0, 0], || {
            permanent_attempts += 1;
            Err(ConnectAttemptError {
                error: RpcError::new(ErrorCode::BackendError, "socket not found"),
                transient: false,
            })
        })
        .unwrap_err();
        assert_eq!(permanent_attempts, 1);
        assert!(err.message.contains("socket not found"));

        // Exhausting retries returns the last transient error.
        let mut exhausted_attempts = 0usize;
        let err = retry_transient_connect::<()>(&[0, 0], || {
            exhausted_attempts += 1;
            Err(ConnectAttemptError {
                error: RpcError::new(
                    ErrorCode::BackendError,
                    format!("attempt {exhausted_attempts} reset"),
                ),
                transient: true,
            })
        })
        .unwrap_err();
        assert_eq!(exhausted_attempts, 3);
        assert!(err.message.contains("attempt 3 reset"));
    }

    #[cfg(unix)]
    fn write_executable_script(dir: &Path, name: &str, body: &str) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let path = dir.join(name);
        std::fs::write(&path, body).expect("write test script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod test script");
        path
    }

    #[cfg(unix)]
    #[test]
    fn x11_clipboard_helpers_pass_env_bound_timeouts_and_fall_through_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let xauth = dir.path().join("xauth.cookie");

        let read_ok = write_executable_script(
            dir.path(),
            "xclip-read-ok",
            "#!/bin/sh\nprintf '%s|%s' \"$DISPLAY\" \"$XAUTHORITY\"\n",
        );
        let read_fail = write_executable_script(dir.path(), "xclip-fail", "#!/bin/sh\nexit 1\n");
        let read_slow =
            write_executable_script(dir.path(), "xclip-slow", "#!/bin/sh\nexec sleep 60\n");

        // 1. Normal read passes DISPLAY + XAUTHORITY and captures stdout.
        let got = read_x11_clipboard_with(
            ":99",
            Some(&xauth),
            &[ClipboardTool {
                bin: read_ok.as_os_str(),
                args: &["-o"],
                timeout: Duration::from_secs(5),
            }],
        )
        .expect("x11 read ok");
        assert_eq!(got, format!(":99|{}", xauth.display()));

        // 2. Primary tool timeout falls through cleanly to working fallback tool.
        //    Decouple per-tool timeouts so the slow primary times out quickly while the fallback
        //    script has ample headroom under parallel CI CPU contention.
        let start = std::time::Instant::now();
        let got_fallback = read_x11_clipboard_with(
            ":99",
            Some(&xauth),
            &[
                ClipboardTool {
                    bin: read_slow.as_os_str(),
                    args: &["-o"],
                    timeout: Duration::from_millis(120),
                },
                ClipboardTool {
                    bin: read_ok.as_os_str(),
                    args: &["-ob"],
                    timeout: Duration::from_secs(5),
                },
            ],
        )
        .expect("xsel fallback should succeed after xclip timeout");
        assert_eq!(got_fallback, format!(":99|{}", xauth.display()));
        assert!(start.elapsed() < Duration::from_secs(10));

        // 3. Timeout with no succeeding fallback maps to ErrorCode::Timeout with actionable next.
        let err = read_x11_clipboard_with(
            ":99",
            None,
            &[
                ClipboardTool {
                    bin: read_slow.as_os_str(),
                    args: &["-o"],
                    timeout: Duration::from_millis(120),
                },
                ClipboardTool {
                    bin: read_fail.as_os_str(),
                    args: &["-ob"],
                    timeout: Duration::from_secs(5),
                },
            ],
        )
        .expect_err("read timeout without working fallback should return Timeout");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(
            err.message.contains("xclip-slow"),
            "expected timeout from primary tool, got: {}",
            err.message
        );
        assert!(err.next.is_some());

        // 4. All tools failing non-zero without timeout preserves BackendError.
        let err = read_x11_clipboard_with(
            ":99",
            None,
            &[ClipboardTool {
                bin: read_fail.as_os_str(),
                args: &["-o"],
                timeout: Duration::from_secs(5),
            }],
        )
        .expect_err("non-zero read failure should return BackendError");
        assert_eq!(err.code, ErrorCode::BackendError);

        // 5. Write delivers stdin, passes env, and does not hang on forked background owner.
        let clip_out = dir.path().join("x11-clip.out");
        let bg_pid_file = dir.path().join("x11-clip.bg.pid");
        let write_ok = write_executable_script(
            dir.path(),
            "xclip-write-ok",
            &format!(
                "#!/bin/sh\nprintf '%s|' \"$DISPLAY\" > '{}'\ncat >> '{}'\nsleep 30 </dev/null & echo $! > '{}'\nexit 0\n",
                clip_out.display(),
                clip_out.display(),
                bg_pid_file.display()
            ),
        );

        let start = std::time::Instant::now();
        write_x11_clipboard_with(
            ":42",
            Some(&xauth),
            "hello-x11",
            &[ClipboardTool {
                bin: write_ok.as_os_str(),
                args: &["-i"],
                timeout: Duration::from_secs(5),
            }],
        )
        .expect("x11 write ok");
        if let Ok(bg_pid) = std::fs::read_to_string(&bg_pid_file) {
            let trimmed = bg_pid.trim();
            if !trimmed.is_empty() {
                let _ = Command::new("kill").args(["-9", trimmed]).status();
            }
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_eq!(
            std::fs::read_to_string(&clip_out).expect("read x11 clip out"),
            ":42|hello-x11"
        );

        // 6. Write timeout falls through to working fallback, and reports Timeout if none work.
        let start = std::time::Instant::now();
        write_x11_clipboard_with(
            ":42",
            None,
            "fallback-x11",
            &[
                ClipboardTool {
                    bin: read_slow.as_os_str(),
                    args: &["-i"],
                    timeout: Duration::from_millis(120),
                },
                ClipboardTool {
                    bin: write_ok.as_os_str(),
                    args: &["-ib"],
                    timeout: Duration::from_secs(5),
                },
            ],
        )
        .expect("xsel write fallback after xclip timeout");
        if let Ok(bg_pid) = std::fs::read_to_string(&bg_pid_file) {
            let trimmed = bg_pid.trim();
            if !trimmed.is_empty() {
                let _ = Command::new("kill").args(["-9", trimmed]).status();
            }
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_eq!(
            std::fs::read_to_string(&clip_out).expect("read x11 fallback clip out"),
            ":42|fallback-x11"
        );

        let err = write_x11_clipboard_with(
            ":42",
            None,
            "timeout-x11",
            &[
                ClipboardTool {
                    bin: read_slow.as_os_str(),
                    args: &["-i"],
                    timeout: Duration::from_millis(120),
                },
                ClipboardTool {
                    bin: read_fail.as_os_str(),
                    args: &["-ib"],
                    timeout: Duration::from_secs(5),
                },
            ],
        )
        .expect_err("write timeout without working fallback should return Timeout");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(
            err.message.contains("xclip-slow"),
            "expected timeout from primary tool, got: {}",
            err.message
        );
        assert!(err.next.is_some());
    }

    #[cfg(unix)]
    #[test]
    fn x11_clear_clipboard_passes_env_bounds_timeouts_and_falls_through() {
        let dir = tempfile::tempdir().expect("tempdir");
        let xauth = dir.path().join("xauth.cookie");
        let clear_out = dir.path().join("clear.out");
        let bg_pid_file = dir.path().join("clear.bg.pid");

        let xsel_ok = write_executable_script(
            dir.path(),
            "xsel-clear-ok",
            &format!(
                "#!/bin/sh\nprintf '%s|%s|%s' \"$DISPLAY\" \"$XAUTHORITY\" \"$*\" > '{}'\n",
                clear_out.display()
            ),
        );
        let xclip_empty_ok = write_executable_script(
            dir.path(),
            "xclip-clear-ok",
            &format!(
                "#!/bin/sh\nprintf '%s|' \"$DISPLAY\" > '{}'\ncat >> '{}'\nsleep 30 </dev/null & echo $! > '{}'\nexit 0\n",
                clear_out.display(),
                clear_out.display(),
                bg_pid_file.display()
            ),
        );
        let clear_fail = write_executable_script(dir.path(), "clear-fail", "#!/bin/sh\nexit 1\n");
        let clear_slow =
            write_executable_script(dir.path(), "clear-slow", "#!/bin/sh\nexec sleep 60\n");

        // 1. Primary xsel-style clear passes DISPLAY + XAUTHORITY and args without stdin.
        clear_x11_clipboard_with(
            ":99",
            Some(&xauth),
            &[ClipboardClearTool {
                bin: xsel_ok.as_os_str(),
                args: &["-cb"],
                stdin: None,
                timeout: Duration::from_secs(5),
            }],
        )
        .expect("xsel clear ok");
        assert_eq!(
            std::fs::read_to_string(&clear_out).expect("read clear out"),
            format!(":99|{}|-cb", xauth.display())
        );

        // 2. Empty-stdin xclip clear passes DISPLAY + empty stdin and does not hang on a forked
        //    selection-owner child.
        let start = std::time::Instant::now();
        clear_x11_clipboard_with(
            ":42",
            None,
            &[ClipboardClearTool {
                bin: xclip_empty_ok.as_os_str(),
                args: &["-i", "-selection", "clipboard"],
                stdin: Some(b"".as_slice()),
                timeout: Duration::from_secs(5),
            }],
        )
        .expect("xclip empty-stdin clear ok");
        if let Ok(bg_pid) = std::fs::read_to_string(&bg_pid_file) {
            let trimmed = bg_pid.trim();
            if !trimmed.is_empty() {
                let _ = Command::new("kill").args(["-9", trimmed]).status();
            }
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_eq!(
            std::fs::read_to_string(&clear_out).expect("read xclip clear out"),
            ":42|"
        );

        // 3. Primary tool timeout falls through cleanly to working fallback tool.
        //    Decouple per-tool timeouts so the slow primary times out quickly while the fallback
        //    script has ample headroom under parallel CI CPU contention.
        let start = std::time::Instant::now();
        clear_x11_clipboard_with(
            ":43",
            None,
            &[
                ClipboardClearTool {
                    bin: clear_slow.as_os_str(),
                    args: &["-cb"],
                    stdin: None,
                    timeout: Duration::from_millis(200),
                },
                ClipboardClearTool {
                    bin: xclip_empty_ok.as_os_str(),
                    args: &["-i", "-selection", "clipboard"],
                    stdin: Some(b"".as_slice()),
                    timeout: Duration::from_secs(5),
                },
            ],
        )
        .expect("xclip empty-stdin fallback after xsel timeout");
        if let Ok(bg_pid) = std::fs::read_to_string(&bg_pid_file) {
            let trimmed = bg_pid.trim();
            if !trimmed.is_empty() {
                let _ = Command::new("kill").args(["-9", trimmed]).status();
            }
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_eq!(
            std::fs::read_to_string(&clear_out).expect("read xclip fallback clear out"),
            ":43|"
        );

        // 4. Timeout with no working fallback maps to ErrorCode::Timeout with actionable next.
        let err = clear_x11_clipboard_with(
            ":42",
            None,
            &[
                ClipboardClearTool {
                    bin: clear_slow.as_os_str(),
                    args: &["-cb"],
                    stdin: None,
                    timeout: Duration::from_millis(120),
                },
                ClipboardClearTool {
                    bin: clear_fail.as_os_str(),
                    args: &["-i", "-selection", "clipboard"],
                    stdin: Some(b"".as_slice()),
                    timeout: Duration::from_secs(5),
                },
            ],
        )
        .expect_err("clear timeout without working fallback should return Timeout");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(
            err.message.contains("clear-slow"),
            "expected timeout from primary tool, got: {}",
            err.message
        );
        assert!(err.next.is_some());

        // 5. All tools failing non-zero without timeout returns BackendError with actionable next.
        let err = clear_x11_clipboard_with(
            ":42",
            None,
            &[ClipboardClearTool {
                bin: clear_fail.as_os_str(),
                args: &["-cb"],
                stdin: None,
                timeout: Duration::from_secs(5),
            }],
        )
        .expect_err("clear non-zero failure should return BackendError");
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.next.is_some());
    }

    #[test]
    fn x11_paste_saves_pastes_restores_clears_and_honors_stop_flag() {
        let stop = AtomicBool::new(false);
        let log = std::cell::RefCell::new(Vec::new());

        // 1. Happy path with prior clipboard: reads, writes, settles 20ms, Ctrl+V, settles 45ms,
        //    and restores prior clipboard without calling clear.
        paste_text_via_clipboard_with(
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
                assert_eq!(combo.key, desktop_proto::KeyCode::V);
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

        // 2. Empty/absent prior clipboard clears pasted text instead of leaking it on clipboard.
        let mut cleared = false;
        paste_text_via_clipboard_with(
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
        assert!(cleared);

        // 3. Ctrl+V error still restores prior clipboard when Some and skips post-paste settle.
        let writes = std::cell::RefCell::new(Vec::new());
        let mut settle_calls = 0usize;
        let err = paste_text_via_clipboard_with(
            &stop,
            "new",
            || Some("orig".into()),
            |s| {
                writes.borrow_mut().push(s.to_string());
                Ok(())
            },
            || unreachable!("should restore previous text, not clear"),
            |_| Err(RpcError::new(ErrorCode::BackendError, "xtest failed")),
            |_| {
                settle_calls += 1;
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert_eq!(settle_calls, 1);
        assert_eq!(writes.into_inner(), vec!["new", "orig"]);

        // 4. Ctrl+V error still clears clipboard when prior clipboard was absent (None).
        let mut cleared_on_err = false;
        let err = paste_text_via_clipboard_with(
            &stop,
            "secret-on-err",
            || None,
            |_| Ok(()),
            || {
                cleared_on_err = true;
                Ok(())
            },
            |_| Err(RpcError::new(ErrorCode::BackendError, "xtest failed")),
            |_| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(cleared_on_err);

        // 5. Stop latched before paste never touches clipboard or sleeps.
        let stopped = AtomicBool::new(true);
        let err = paste_text_via_clipboard_with(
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

        // 6. Stop latched during pre-paste settle aborts before Ctrl+V and restores prior value
        //    using real sleep_abortable.
        let pre_stop = AtomicBool::new(false);
        let pre_writes = std::cell::RefCell::new(Vec::new());
        let err = paste_text_via_clipboard_with(
            &pre_stop,
            "new",
            || Some("orig".into()),
            |s| {
                pre_writes.borrow_mut().push(s.to_string());
                if s == "new" {
                    pre_stop.store(true, Ordering::Release);
                }
                Ok(())
            },
            || unreachable!("should restore previous text, not clear"),
            |_| unreachable!("must not send Ctrl+V after pre-paste stop"),
            |dur| crate::wayland::sleep_abortable(&pre_stop, dur),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert_eq!(pre_writes.into_inner(), vec!["new", "orig"]);

        // 7. Stop latched during post-paste settle aborts and still clears empty prior clipboard
        //    using real sleep_abortable.
        let post_stop = AtomicBool::new(false);
        let mut post_cleared = false;
        let err = paste_text_via_clipboard_with(
            &post_stop,
            "secret-post-stop",
            || None,
            |_| Ok(()),
            || {
                post_cleared = true;
                Ok(())
            },
            |_| {
                post_stop.store(true, Ordering::Release);
                Ok(())
            },
            |dur| crate::wayland::sleep_abortable(&post_stop, dur),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(post_cleared);
    }
}
