use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use desktop_proto::{
    AppInfo, ClickMode, ElementAction, ErrorCode, Modifiers, MouseButton, Point, ReadTextMode,
    Rect, RpcError, ScrollDirection, Snapshot, SnapshotParams, UiNode, WindowInfo,
};
use serde_json::{Value, json};

use crate::browser::security::{
    CdpEndpoint, CdpTargetInfo, SECRET_REDACTED_VALUE, is_secret_autocomplete, is_secret_ax_node,
    parse_cdp_endpoint,
};
use crate::browser::ws::{LoopbackWsClient, resolve_http_version_ws_url_with_stop};
use crate::tree::{AxNodeData, RecordOutcome, SnapshotWalkBuilder, WalkBudget};

const CONNECT_TIMEOUT: Duration = Duration::from_millis(400);
/// Handshake wait budget for Chromium M144+'s `chrome://inspect/#remote-debugging` consent prompt
/// ("Allow remote debugging?"), which holds the HTTP 101 WebSocket Upgrade until the user clicks Allow.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
const IO_TIMEOUT: Duration = Duration::from_millis(2_500);
const DISCOVERY_TIMEOUT: Duration = Duration::from_millis(350);

/// Strict least-privilege CDP command allowlist.
///
/// Cookie, storage, network interception, debugger, and arbitrary caller JS execution commands
/// are intentionally excluded and rejected even if an internal call site attempts them.
pub const ALLOWED_CDP_METHODS: &[&str] = &[
    "Target.getTargets",
    "Target.attachToTarget",
    "Target.detachFromTarget",
    "Accessibility.getFullAXTree",
    "DOMSnapshot.captureSnapshot",
    "DOM.focus",
    "DOM.scrollIntoViewIfNeeded",
    "DOM.getContentQuads",
    "DOM.resolveNode",
    "Input.dispatchMouseEvent",
    "Input.insertText",
    "Input.dispatchKeyEvent",
    "Runtime.evaluate",
    "Runtime.callFunctionOn",
];

/// Fixed, non-interpolated expression reading browser chrome insets so viewport CSS rects map
/// accurately to global screen coordinates for Set-of-Marks and overlays.
const VIEWPORT_METRICS_EXPR: &str = "(() => ({ \
    outerWidth: Number(window.outerWidth) || 0, \
    outerHeight: Number(window.outerHeight) || 0, \
    innerWidth: Number(window.innerWidth) || 0, \
    innerHeight: Number(window.innerHeight) || 0 \
}))()";

/// Fixed, non-interpolated helper selecting all editable contents on the resolved DOM node
/// prior to `Backspace` + `Input.insertText` when `replace: true`.
const SELECT_ALL_FN: &str = "function() { \
    if (!this) return false; \
    if (typeof this.focus === 'function') this.focus(); \
    if (typeof this.select === 'function') { this.select(); return true; } \
    if (this.isContentEditable) { \
        const sel = window.getSelection(); \
        if (sel) { sel.selectAllChildren(this); return true; } \
    } \
    return false; \
}";

/// Fixed, non-interpolated helper reading text value or selection while enforcing live DOM
/// secret/password detection (`type="password"`, secret `autocomplete`, `data-sensitive`/`data-secret`).
const READ_TEXT_FN: &str = "function(mode, redactSecrets) { \
    const el = this; \
    const secretTokens = new Set([ \
        'current-password', 'new-password', 'one-time-code', \
        'cc-number', 'cc-csc', 'cc-exp', 'cc-exp-month', 'cc-exp-year' \
    ]); \
    const isSensitive = (node) => { \
        if (!node || typeof node.getAttribute !== 'function') return false; \
        const t = (node.type || node.getAttribute('type') || '').toLowerCase(); \
        if (t === 'password') return true; \
        const ac = (node.getAttribute('autocomplete') || '').toLowerCase().split(/\\s+/); \
        if (ac.some((tok) => secretTokens.has(tok))) return true; \
        const ds = node.getAttribute('data-sensitive'); \
        if (ds !== null && ds.toLowerCase() !== 'false') return true; \
        const sec = node.getAttribute('data-secret'); \
        if (sec !== null && sec.toLowerCase() !== 'false') return true; \
        return false; \
    }; \
    if (redactSecrets && isSensitive(el)) { \
        return { secret: true, text: '' }; \
    } \
    if (mode === 'selection') { \
        if (el && typeof el.selectionStart === 'number' && typeof el.selectionEnd === 'number' && typeof el.value === 'string') { \
            return { secret: false, text: el.value.slice(el.selectionStart, el.selectionEnd) }; \
        } \
        const sel = window.getSelection(); \
        return { secret: false, text: sel ? sel.toString() : '' }; \
    } \
    if (el && typeof el.value === 'string' && ('value' in el) && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT')) { \
        return { secret: false, text: el.value }; \
    } \
    return { secret: false, text: (el && (el.innerText || el.textContent)) ? String(el.innerText || el.textContent) : '' }; \
}";

/// Stored handle for a live `@bN` element ref backed by a Chromium CDP DOM node.
#[derive(Debug, Clone)]
pub struct CdpRefEntry {
    pub endpoint: CdpEndpoint,
    pub target_id: String,
    pub origin: String,
    pub backend_dom_node_id: Option<i64>,
    pub ax_node_id: String,
    pub role: String,
    pub app: AppInfo,
    pub window_id: Option<u32>,
    pub window_bounds: Option<Rect>,
    pub viewport_inset: Point,
    pub bounds: Option<Rect>,
    pub actions: Vec<ElementAction>,
    pub is_secret: bool,
}

/// Persistent single-flight Chromium CDP JSON-RPC connection over loopback WebSocket.
pub struct CdpConnection {
    ws: LoopbackWsClient,
    next_id: u64,
    sessions: HashMap<String, String>,
    io_timeout: Duration,
    /// Set to `true` only on transport/socket/timeout failure (never on valid CDP JSON-RPC
    /// protocol errors such as detached DOM nodes), so callers know whether to recycle the socket.
    transport_broken: bool,
}

/// Layout rects (converted from document coordinates to viewport coordinates via `scrollOffsetX`/
/// `scrollOffsetY`) and HTML-attribute-derived secret `backendDOMNodeId`s captured in one
/// `DOMSnapshot.captureSnapshot` RPC.
#[derive(Debug, Default)]
pub struct DomSnapshotInfo {
    pub viewport_bounds: HashMap<i64, Rect>,
    pub secret_node_ids: HashSet<i64>,
    pub password_node_ids: HashSet<i64>,
}

impl CdpConnection {
    /// Connect to a validated loopback [`CdpEndpoint`] (resolving `GET /json/version` first
    /// when configured as an HTTP discovery port).
    pub fn connect(
        endpoint: &CdpEndpoint,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<Self, RpcError> {
        Self::connect_with_timeouts(endpoint, HANDSHAKE_TIMEOUT, IO_TIMEOUT, stop_flag)
    }

    pub fn connect_with_timeouts(
        endpoint: &CdpEndpoint,
        handshake_timeout: Duration,
        io_timeout: Duration,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<Self, RpcError> {
        if stop_flag.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(RpcError::with_next(
                ErrorCode::StoppedByUser,
                "CDP connect aborted by user stop signal",
                "Start a fresh session after the user is ready.",
            ));
        }
        let resolved = match endpoint {
            CdpEndpoint::Ws { .. } => endpoint.clone(),
            CdpEndpoint::HttpDiscovery { host, port } => {
                let ws_url = resolve_http_version_ws_url_with_stop(
                    host,
                    *port,
                    DISCOVERY_TIMEOUT,
                    stop_flag,
                )?;
                parse_cdp_endpoint(&ws_url).ok_or_else(|| {
                    RpcError::new(
                        ErrorCode::InvalidInput,
                        format!("invalid discovered CDP WebSocket URL {ws_url:?}"),
                    )
                })?
            }
        };
        let CdpEndpoint::Ws { host, port, path } = resolved else {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                "CDP discovery did not yield a ws:// endpoint",
            ));
        };
        let mut ws = LoopbackWsClient::connect(
            &host,
            port,
            &path,
            CONNECT_TIMEOUT,
            handshake_timeout,
            stop_flag,
        )?;
        ws.set_io_timeout(io_timeout);
        Ok(Self {
            ws,
            next_id: 1,
            sessions: HashMap::new(),
            io_timeout,
            transport_broken: false,
        })
    }

    #[must_use]
    pub fn is_transport_broken(&self) -> bool {
        self.transport_broken
    }

    /// Execute an allowlisted CDP JSON-RPC command on the browser root or an attached target
    /// session.
    pub fn call(
        &mut self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
    ) -> Result<Value, RpcError> {
        if !ALLOWED_CDP_METHODS.contains(&method) {
            return Err(RpcError::new(
                ErrorCode::PolicyDenied,
                format!("CDP command {method:?} is not in the least-privilege allowlist"),
            ));
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);

        let mut req = json!({
            "id": id,
            "method": method,
            "params": params,
        });
        if let Some(sid) = session_id {
            req["sessionId"] = Value::String(sid.to_string());
        }
        let encoded = serde_json::to_string(&req).map_err(|e| {
            RpcError::new(ErrorCode::Internal, format!("serialize CDP request: {e}"))
        })?;
        if let Err(err) = self.ws.send_text(&encoded) {
            self.transport_broken = true;
            return Err(err);
        }

        // Read frames until the matching JSON-RPC response arrives (ignoring async CDP events).
        let deadline = Instant::now() + self.io_timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                self.transport_broken = true;
                return Err(RpcError::new(
                    ErrorCode::Timeout,
                    format!("CDP command {method} timed out"),
                ));
            }
            self.ws
                .set_io_timeout(deadline.saturating_duration_since(now));
            let text = match self.ws.recv_text() {
                Ok(t) => t,
                Err(err) => {
                    self.transport_broken = true;
                    return Err(err);
                }
            };
            let msg: Value = match serde_json::from_str(&text) {
                Ok(v) => v,
                Err(e) => {
                    self.transport_broken = true;
                    return Err(RpcError::new(
                        ErrorCode::BackendError,
                        format!("invalid CDP JSON: {e}"),
                    ));
                }
            };
            let Some(msg_id) = msg.get("id").and_then(Value::as_u64) else {
                // Async CDP event; discard cleanly.
                continue;
            };
            if msg_id != id {
                continue;
            }
            if let Some(err) = msg.get("error") {
                let code = err.get("code").and_then(Value::as_i64).unwrap_or(0);
                let message = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown CDP error");
                // Valid CDP JSON-RPC protocol error: keep transport_broken = false so the
                // persistent WebSocket stays healthy for subsequent calls.
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    format!("CDP {method} failed ({code}): {message}"),
                ));
            }
            return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    pub fn get_targets(&mut self) -> Result<Vec<CdpTargetInfo>, RpcError> {
        let res = self.call(None, "Target.getTargets", json!({}))?;
        let infos = res
            .get("targetInfos")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::with_capacity(infos.len());
        for item in infos {
            let Some(target_id) = item.get("targetId").and_then(Value::as_str) else {
                continue;
            };
            let target_type = item
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let title = item
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let url = item
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let attached = item
                .get("attached")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            out.push(CdpTargetInfo {
                target_id: target_id.to_string(),
                target_type,
                title,
                url,
                attached,
            });
        }
        Ok(out)
    }

    pub fn attach_target(&mut self, target_id: &str) -> Result<String, RpcError> {
        if let Some(existing) = self.sessions.get(target_id) {
            return Ok(existing.clone());
        }
        let res = self.call(
            None,
            "Target.attachToTarget",
            json!({
                "targetId": target_id,
                "flatten": true,
            }),
        )?;
        let sid = res
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                RpcError::new(
                    ErrorCode::BackendError,
                    "CDP Target.attachToTarget returned no sessionId",
                )
            })?
            .to_string();
        self.sessions.insert(target_id.to_string(), sid.clone());
        Ok(sid)
    }

    /// Detach Chromium's CDP session for `target_id` (best-effort `Target.detachFromTarget`) and
    /// remove it from the local session cache (e.g. when a tab navigates to a disallowed or
    /// different origin).
    pub fn detach_target(&mut self, target_id: &str) {
        if let Some(sid) = self.sessions.remove(target_id) {
            let _ = self.call(None, "Target.detachFromTarget", json!({ "sessionId": sid }));
        }
    }

    /// Best-effort fetch of `(inset_x, inset_y)` between OS window bounds and the web viewport.
    pub fn viewport_inset(&mut self, session_id: &str) -> Point {
        let res = self.call(
            Some(session_id),
            "Runtime.evaluate",
            json!({
                "expression": VIEWPORT_METRICS_EXPR,
                "returnByValue": true,
            }),
        );
        let Ok(val) = res else {
            return Point { x: 0.0, y: 0.0 };
        };
        let obj = val.pointer("/result/value");
        let outer_w = obj
            .and_then(|v| v.get("outerWidth"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let inner_w = obj
            .and_then(|v| v.get("innerWidth"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let outer_h = obj
            .and_then(|v| v.get("outerHeight"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let inner_h = obj
            .and_then(|v| v.get("innerHeight"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let inset_x = ((outer_w - inner_w) * 0.5).max(0.0);
        let inset_y = (outer_h - inner_h).max(0.0);
        if inset_x.is_finite() && inset_y.is_finite() {
            Point {
                x: inset_x,
                y: inset_y,
            }
        } else {
            Point { x: 0.0, y: 0.0 }
        }
    }

    /// Best-effort single-RPC capture of viewport-relative bounding rects (converting document
    /// coordinates via `scrollOffsetX`/`scrollOffsetY`) and HTML-attribute-derived secret
    /// `backendDOMNodeId`s (`type="password"`, secret `autocomplete`, `data-sensitive`,
    /// `data-secret`) so `snapshot`/`find` redact real Chromium pages even when
    /// `Accessibility.getFullAXTree` omits those DOM attributes.
    pub fn capture_dom_snapshot_info(&mut self, session_id: &str) -> DomSnapshotInfo {
        let Ok(res) = self.call(
            Some(session_id),
            "DOMSnapshot.captureSnapshot",
            json!({ "computedStyles": [] }),
        ) else {
            return DomSnapshotInfo::default();
        };
        let mut info = DomSnapshotInfo::default();
        let strings: Vec<&str> = res
            .get("strings")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(|v| v.as_str().unwrap_or_default()).collect())
            .unwrap_or_default();
        let Some(docs) = res.get("documents").and_then(Value::as_array) else {
            return info;
        };
        let Some(doc) = docs.first() else {
            return info;
        };
        let scroll_x = doc
            .get("scrollOffsetX")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let scroll_y = doc
            .get("scrollOffsetY")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);

        let Some(backend_ids) = doc
            .pointer("/nodes/backendNodeId")
            .and_then(Value::as_array)
        else {
            return info;
        };

        // 1. Parse HTML attributes per node to identify secret/password DOM inputs.
        if let Some(attrs_list) = doc.pointer("/nodes/attributes").and_then(Value::as_array) {
            for (node_idx, attr_arr) in attrs_list.iter().enumerate() {
                let Some(backend_id) = backend_ids.get(node_idx).and_then(Value::as_i64) else {
                    continue;
                };
                let Some(indices) = attr_arr.as_array() else {
                    continue;
                };
                for [name_idx_val, val_idx_val] in indices.as_chunks::<2>().0 {
                    let Some(name) = name_idx_val
                        .as_u64()
                        .and_then(|i| strings.get(i as usize).copied())
                    else {
                        continue;
                    };
                    let val = val_idx_val
                        .as_u64()
                        .and_then(|i| strings.get(i as usize).copied())
                        .unwrap_or_default();
                    if name.eq_ignore_ascii_case("type") && val.eq_ignore_ascii_case("password") {
                        info.password_node_ids.insert(backend_id);
                        info.secret_node_ids.insert(backend_id);
                    } else if (name.eq_ignore_ascii_case("autocomplete")
                        && is_secret_autocomplete(val))
                        || ((name.eq_ignore_ascii_case("data-sensitive")
                            || name.eq_ignore_ascii_case("data-secret"))
                            && !val.eq_ignore_ascii_case("false"))
                    {
                        info.secret_node_ids.insert(backend_id);
                    }
                }
            }
        }

        // 2. Parse layout rects, converting document-space bounds to viewport-relative bounds.
        if let (Some(node_indices), Some(bounds_arr)) = (
            doc.pointer("/layout/nodeIndex").and_then(Value::as_array),
            doc.pointer("/layout/bounds").and_then(Value::as_array),
        ) {
            for (idx_val, rect_val) in node_indices.iter().zip(bounds_arr.iter()) {
                let Some(node_idx) = idx_val.as_u64().map(|v| v as usize) else {
                    continue;
                };
                let Some(backend_id) = backend_ids.get(node_idx).and_then(Value::as_i64) else {
                    continue;
                };
                let Some(nums) = rect_val.as_array() else {
                    continue;
                };
                if nums.len() < 4 {
                    continue;
                }
                let (Some(x), Some(y), Some(w), Some(h)) = (
                    nums[0].as_f64(),
                    nums[1].as_f64(),
                    nums[2].as_f64(),
                    nums[3].as_f64(),
                ) else {
                    continue;
                };
                let rect = Rect {
                    x: x - scroll_x,
                    y: y - scroll_y,
                    width: w,
                    height: h,
                };
                if !rect.is_empty() {
                    info.viewport_bounds.insert(backend_id, rect);
                }
            }
        }
        info
    }

    /// Fetch the live viewport rect of a `backendDOMNodeId` via `DOM.getContentQuads`.
    pub fn node_viewport_rect(
        &mut self,
        session_id: &str,
        backend_dom_node_id: i64,
    ) -> Result<Rect, RpcError> {
        let res = match self.call(
            Some(session_id),
            "DOM.getContentQuads",
            json!({ "backendNodeId": backend_dom_node_id }),
        ) {
            Ok(v) => v,
            Err(err) => {
                if !self.is_transport_broken() && err.code == ErrorCode::BackendError {
                    return Err(RpcError::with_next(
                        ErrorCode::StaleRef,
                        format!("CDP element is detached or not laid out: {}", err.message),
                        "Take a fresh snapshot or find — the element may have scrolled away or detached.",
                    ));
                }
                return Err(err);
            }
        };
        let quads = res.get("quads").and_then(Value::as_array).ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                "CDP element has no visible layout quads",
                "Take a fresh snapshot or find — the element may have scrolled away or detached.",
            )
        })?;
        for quad in quads {
            let Some(pts) = quad.as_array() else {
                continue;
            };
            if pts.len() < 8 {
                continue;
            }
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for [px_val, py_val] in pts.as_chunks::<2>().0 {
                let (Some(px), Some(py)) = (px_val.as_f64(), py_val.as_f64()) else {
                    continue;
                };
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
            let rect = Rect {
                x: min_x,
                y: min_y,
                width: max_x - min_x,
                height: max_y - min_y,
            };
            if !rect.is_empty() {
                return Ok(rect);
            }
        }
        Err(RpcError::with_next(
            ErrorCode::StaleRef,
            "CDP element has empty layout quads",
            "Take a fresh snapshot or find — the element is hidden or detached.",
        ))
    }

    pub fn scroll_into_view(&mut self, session_id: &str, backend_dom_node_id: i64) {
        let _ = self.call(
            Some(session_id),
            "DOM.scrollIntoViewIfNeeded",
            json!({ "backendNodeId": backend_dom_node_id }),
        );
    }

    pub fn click_node(
        &mut self,
        session_id: &str,
        backend_dom_node_id: i64,
        button: MouseButton,
        count: u8,
        mods: Modifiers,
        _click_mode: ClickMode,
    ) -> Result<Point, RpcError> {
        self.scroll_into_view(session_id, backend_dom_node_id);
        let rect = self.node_viewport_rect(session_id, backend_dom_node_id)?;
        let center = rect.center();
        let cdp_btn = match button {
            MouseButton::Left => "left",
            MouseButton::Right => "right",
            MouseButton::Middle => "middle",
        };
        let cdp_mods = cdp_modifiers_mask(mods);

        self.call(
            Some(session_id),
            "Input.dispatchMouseEvent",
            json!({
                "type": "mouseMoved",
                "x": center.x,
                "y": center.y,
                "modifiers": cdp_mods,
            }),
        )?;
        for click_idx in 1..=count.max(1) {
            self.call(
                Some(session_id),
                "Input.dispatchMouseEvent",
                json!({
                    "type": "mousePressed",
                    "x": center.x,
                    "y": center.y,
                    "button": cdp_btn,
                    "clickCount": click_idx,
                    "modifiers": cdp_mods,
                }),
            )?;
            self.call(
                Some(session_id),
                "Input.dispatchMouseEvent",
                json!({
                    "type": "mouseReleased",
                    "x": center.x,
                    "y": center.y,
                    "button": cdp_btn,
                    "clickCount": click_idx,
                    "modifiers": cdp_mods,
                }),
            )?;
        }
        Ok(center)
    }

    pub fn scroll_node(
        &mut self,
        session_id: &str,
        backend_dom_node_id: i64,
        direction: ScrollDirection,
        amount: u32,
    ) -> Result<Point, RpcError> {
        let rect = self.node_viewport_rect(session_id, backend_dom_node_id)?;
        let center = rect.center();
        let px = f64::from(amount.max(1)) * 40.0;
        let (dx, dy) = match direction {
            ScrollDirection::Up => (0.0, -px),
            ScrollDirection::Down => (0.0, px),
            ScrollDirection::Left => (-px, 0.0),
            ScrollDirection::Right => (px, 0.0),
        };
        self.call(
            Some(session_id),
            "Input.dispatchMouseEvent",
            json!({
                "type": "mouseWheel",
                "x": center.x,
                "y": center.y,
                "deltaX": dx,
                "deltaY": dy,
            }),
        )?;
        Ok(center)
    }

    pub fn set_text_node(
        &mut self,
        session_id: &str,
        backend_dom_node_id: i64,
        text: &str,
        replace: bool,
        submit: bool,
    ) -> Result<(), RpcError> {
        self.scroll_into_view(session_id, backend_dom_node_id);
        self.call(
            Some(session_id),
            "DOM.focus",
            json!({ "backendNodeId": backend_dom_node_id }),
        )
        .map_err(|_| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                "CDP element could not be focused (detached or non-focusable)",
                "Take a fresh snapshot or click the input first.",
            )
        })?;

        if replace {
            if let Ok(resolved) = self.call(
                Some(session_id),
                "DOM.resolveNode",
                json!({ "backendNodeId": backend_dom_node_id }),
            ) && let Some(object_id) =
                resolved.pointer("/object/objectId").and_then(Value::as_str)
            {
                let _ = self.call(
                    Some(session_id),
                    "Runtime.callFunctionOn",
                    json!({
                        "objectId": object_id,
                        "functionDeclaration": SELECT_ALL_FN,
                        "returnByValue": true,
                    }),
                );
            }
            self.dispatch_named_key(session_id, "Backspace", "Backspace", 8, None)?;
        }

        if !text.is_empty() {
            self.call(
                Some(session_id),
                "Input.insertText",
                json!({ "text": text }),
            )?;
        }

        if submit {
            // Blink requires a `char` ("\r") event between `rawKeyDown` and `keyUp` to trigger
            // implicit HTML form submission and keypress handlers.
            self.dispatch_named_key(session_id, "Enter", "Enter", 13, Some("\r"))?;
        }
        Ok(())
    }

    fn dispatch_named_key(
        &mut self,
        session_id: &str,
        key: &str,
        code: &str,
        vk: u32,
        char_text: Option<&str>,
    ) -> Result<(), RpcError> {
        self.call(
            Some(session_id),
            "Input.dispatchKeyEvent",
            json!({
                "type": "rawKeyDown",
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
            }),
        )?;
        if let Some(ch) = char_text {
            self.call(
                Some(session_id),
                "Input.dispatchKeyEvent",
                json!({
                    "type": "char",
                    "key": key,
                    "code": code,
                    "text": ch,
                    "unmodifiedText": ch,
                    "windowsVirtualKeyCode": vk,
                    "nativeVirtualKeyCode": vk,
                }),
            )?;
        }
        self.call(
            Some(session_id),
            "Input.dispatchKeyEvent",
            json!({
                "type": "keyUp",
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
            }),
        )?;
        Ok(())
    }

    pub fn read_text_node(
        &mut self,
        session_id: &str,
        backend_dom_node_id: i64,
        mode: ReadTextMode,
        redact_secrets: bool,
    ) -> Result<(bool, String), RpcError> {
        let resolved = self
            .call(
                Some(session_id),
                "DOM.resolveNode",
                json!({ "backendNodeId": backend_dom_node_id }),
            )
            .map_err(|_| {
                RpcError::with_next(
                    ErrorCode::StaleRef,
                    "CDP element is no longer attached to the DOM",
                    "Take a fresh snapshot or find to get current @bN refs.",
                )
            })?;
        let object_id = resolved
            .pointer("/object/objectId")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::StaleRef,
                    "CDP DOM.resolveNode returned no objectId",
                    "Take a fresh snapshot or find to get current @bN refs.",
                )
            })?;
        let mode_str = match mode {
            ReadTextMode::Selection => "selection",
            ReadTextMode::Value | ReadTextMode::Clipboard => "value",
        };
        let res = self.call(
            Some(session_id),
            "Runtime.callFunctionOn",
            json!({
                "objectId": object_id,
                "functionDeclaration": READ_TEXT_FN,
                "arguments": [
                    { "value": mode_str },
                    { "value": redact_secrets },
                ],
                "returnByValue": true,
            }),
        )?;
        let val = res.pointer("/result/value");
        let is_secret = val
            .and_then(|v| v.get("secret"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let text = val
            .and_then(|v| v.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        Ok((is_secret, text))
    }

    /// Capture a Chromium AX tree via `Accessibility.getFullAXTree` + optional layout bounds and
    /// run it through `desktop-core`'s shared `SnapshotWalkBuilder` emitting `@bN` refs.
    #[allow(clippy::too_many_arguments)]
    pub fn build_snapshot<F>(
        &mut self,
        session_id: &str,
        endpoint: &CdpEndpoint,
        target: &CdpTargetInfo,
        canonical_origin: &str,
        window: &WindowInfo,
        params: &SnapshotParams,
        root_ax_node_id: Option<&str>,
        redact_secrets: bool,
        snapshot_id: String,
        alloc_start: F,
    ) -> Result<(Snapshot, HashMap<String, CdpRefEntry>), RpcError>
    where
        F: FnOnce(usize) -> usize,
    {
        let start = Instant::now();
        let max_depth = params.max_depth.unwrap_or(12);
        let max_nodes = params.max_nodes.unwrap_or(250);
        // When drilling into a specific `root_ref` subtree, omit `depth` from `getFullAXTree` so
        // nodes deeper than `max_depth + 4` from the document root are still reachable; `WalkBudget`
        // bounds the subtree walk cleanly from `root_ax_node_id`.
        let ax_params = if root_ax_node_id.is_some() {
            json!({})
        } else {
            let depth_cap = max_depth.saturating_add(4).min(48);
            json!({ "depth": depth_cap })
        };
        let ax_res = self.call(Some(session_id), "Accessibility.getFullAXTree", ax_params)?;
        let raw_nodes = ax_res
            .get("nodes")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                RpcError::new(
                    ErrorCode::BackendError,
                    "CDP Accessibility.getFullAXTree returned no nodes",
                )
            })?;
        if raw_nodes.is_empty() {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP Accessibility.getFullAXTree returned an empty tree",
            ));
        }

        let inset = self.viewport_inset(session_id);
        let dom_info = self.capture_dom_snapshot_info(session_id);

        let mut parsed_nodes: HashMap<String, ParsedCdpAxNode> =
            HashMap::with_capacity(raw_nodes.len());
        let mut first_id: Option<String> = None;
        for raw in raw_nodes {
            if let Some(node) = parse_cdp_ax_node(raw) {
                if first_id.is_none() {
                    first_id = Some(node.node_id.clone());
                }
                parsed_nodes.insert(node.node_id.clone(), node);
            }
        }

        let start_id = if let Some(requested_root) = root_ax_node_id {
            if parsed_nodes.contains_key(requested_root) {
                requested_root.to_string()
            } else {
                return Err(RpcError::with_next(
                    ErrorCode::StaleRef,
                    "requested browser root_ref is no longer in the accessibility tree",
                    "Take a fresh snapshot without root_ref to get current @bN refs.",
                ));
            }
        } else {
            first_id.ok_or_else(|| {
                RpcError::new(
                    ErrorCode::BackendError,
                    "CDP Accessibility.getFullAXTree contained no parseable nodes",
                )
            })?
        };

        let budget = WalkBudget::new(max_depth, max_nodes);
        let mut builder: SnapshotWalkBuilder<String, CdpRefEntry> =
            SnapshotWalkBuilder::new(start_id, budget);
        let mut visited: HashSet<String> = HashSet::with_capacity(parsed_nodes.len().min(1024));

        while let Some(pending) = builder.next_pending() {
            let (node_id, meta) = pending.into_parts();
            if !visited.insert(node_id.clone()) {
                continue;
            }
            let Some(node) = parsed_nodes.get(&node_id) else {
                continue;
            };
            let (data, is_secret) =
                to_ax_node_data(node, window.bounds, inset, &dom_info, redact_secrets);
            let stored = CdpRefEntry {
                endpoint: endpoint.clone(),
                target_id: target.target_id.clone(),
                origin: canonical_origin.to_string(),
                backend_dom_node_id: node.backend_dom_node_id,
                ax_node_id: node.node_id.clone(),
                role: data.role.clone(),
                app: window.app.clone(),
                window_id: Some(window.id),
                window_bounds: Some(window.bounds),
                viewport_inset: inset,
                bounds: data.bounds,
                actions: data.actions.clone(),
                is_secret,
            };
            match builder.record_node(meta, data, Some(stored)) {
                RecordOutcome::Expand(parent_idx) => {
                    // Never descend into user-agent shadow-DOM children of redacted secret inputs
                    // (Chromium emits plaintext StaticText/InlineTextBox nodes inside <input>).
                    if !(is_secret && redact_secrets) {
                        let children: Vec<String> = node
                            .child_ids
                            .iter()
                            .filter(|cid| {
                                parsed_nodes.get(*cid).is_some_and(|child| {
                                    !child.raw_role.eq_ignore_ascii_case("inlinetextbox")
                                })
                            })
                            .cloned()
                            .collect();
                        builder.enqueue_children(parent_idx, meta.depth() + 1, children);
                    }
                }
                RecordOutcome::CheckChildrenForTruncation => {
                    if !(is_secret && redact_secrets)
                        && node.child_ids.iter().any(|cid| {
                            parsed_nodes.get(cid).is_some_and(|child| {
                                !child.raw_role.eq_ignore_ascii_case("inlinetextbox")
                            })
                        })
                    {
                        builder.mark_truncated();
                    }
                }
                RecordOutcome::Done => {}
            }
        }

        let fallback_root = UiNode {
            ref_id: "@b1".into(),
            role: "webarea".into(),
            subrole: None,
            title: Some(target.title.clone()),
            label: None,
            value: None,
            bounds: Some(window.bounds),
            enabled: true,
            focused: window.focused,
            selected: false,
            actions: Vec::new(),
            children: Vec::new(),
        };
        let out = builder.finish_with_prefix(fallback_root, "@b", alloc_start);
        let snapshot = Snapshot {
            snapshot_id,
            app: window.app.clone(),
            window_id: Some(window.id),
            window_title: if target.title.is_empty() {
                Some(window.title.clone())
            } else {
                Some(target.title.clone())
            },
            window_bounds: Some(window.bounds),
            truncated: out.truncated,
            total_nodes: out.total_visited,
            emitted_nodes: out.emitted_nodes,
            elapsed_ms: start.elapsed().as_millis() as u64,
            root: out.root,
        };
        Ok((snapshot, out.refs))
    }
}

#[derive(Debug)]
struct ParsedCdpAxNode {
    node_id: String,
    ignored: bool,
    raw_role: String,
    name: Option<String>,
    description: Option<String>,
    value: Option<String>,
    backend_dom_node_id: Option<i64>,
    child_ids: Vec<String>,
    disabled: bool,
    focused: bool,
    selected: bool,
    multiline: bool,
    editable: bool,
    is_password: bool,
    autocomplete: Option<String>,
}

fn ax_value_str(v: Option<&Value>) -> Option<String> {
    let val = v?.get("value")?;
    match val {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn parse_cdp_ax_node(raw: &Value) -> Option<ParsedCdpAxNode> {
    let node_id = raw.get("nodeId").and_then(Value::as_str)?.to_string();
    let ignored = raw.get("ignored").and_then(Value::as_bool).unwrap_or(false);
    let raw_role = ax_value_str(raw.get("role")).unwrap_or_else(|| "generic".into());
    let name = ax_value_str(raw.get("name"));
    let description = ax_value_str(raw.get("description"));
    let value = ax_value_str(raw.get("value"));
    let backend_dom_node_id = raw.get("backendDOMNodeId").and_then(Value::as_i64);
    let child_ids = raw
        .get("childIds")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let mut disabled = false;
    let mut focused = false;
    let mut selected = false;
    let mut multiline = false;
    let mut editable = false;
    let mut is_password = false;
    let mut autocomplete: Option<String> = None;

    if let Some(props) = raw.get("properties").and_then(Value::as_array) {
        for prop in props {
            let Some(pname) = prop.get("name").and_then(Value::as_str) else {
                continue;
            };
            let pval = prop.get("value").and_then(|v| v.get("value"));
            match pname {
                "disabled" => {
                    disabled = pval.and_then(Value::as_bool).unwrap_or(false);
                }
                "focused" => {
                    focused = pval.and_then(Value::as_bool).unwrap_or(false);
                }
                "selected" => {
                    selected = pval.and_then(Value::as_bool).unwrap_or(false);
                }
                "multiline" => {
                    multiline = pval.and_then(Value::as_bool).unwrap_or(false);
                }
                "editable" => {
                    editable = pval
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.eq_ignore_ascii_case("none") && !s.is_empty())
                        || pval.and_then(Value::as_bool).unwrap_or(false);
                }
                "isPassword" | "password" => {
                    if pval.and_then(Value::as_bool).unwrap_or(false) {
                        is_password = true;
                    }
                }
                "inputType" => {
                    if pval
                        .and_then(Value::as_str)
                        .is_some_and(|s| s.eq_ignore_ascii_case("password"))
                    {
                        is_password = true;
                    }
                }
                "autocomplete" => {
                    if let Some(s) = pval.and_then(Value::as_str)
                        && !s.is_empty()
                    {
                        autocomplete = Some(s.to_string());
                    }
                }
                _ => {}
            }
        }
    }

    Some(ParsedCdpAxNode {
        node_id,
        ignored,
        raw_role,
        name,
        description,
        value,
        backend_dom_node_id,
        child_ids,
        disabled,
        focused,
        selected,
        multiline,
        editable,
        is_password,
        autocomplete,
    })
}

fn map_cdp_role(node: &ParsedCdpAxNode) -> &'static str {
    if node.ignored {
        return "generic";
    }
    match node.raw_role.to_ascii_lowercase().as_str() {
        "rootwebarea" | "webarea" => "webarea",
        "button" | "togglebutton" | "menubutton" => "button",
        "link" => "link",
        "textbox" | "textfield" => {
            if node.is_password {
                "textfield:secure"
            } else if node.multiline {
                "textarea"
            } else {
                "textfield"
            }
        }
        "searchbox" => "searchfield",
        "combobox"
        | "comboboxgrouping"
        | "comboboxmenubutton"
        | "popupbutton"
        | "menulistpopup"
        | "textfieldwithcombobox" => "combobox",
        "checkbox" => "checkbox",
        "radio" | "radiobutton" => "radio",
        "switch" => "switch",
        "tab" => "tab",
        "tablist" => "tabgroup",
        "menuitem" | "menuitemcheckbox" | "menuitemradio" => "menuitem",
        "menu" | "menubar" => "menu",
        "heading" => "heading",
        "statictext" => "text",
        "list" | "listbox" => "list",
        "listitem" => "listitem",
        "listboxoption" | "menulistoption" | "option" => "option",
        "row" => "row",
        "cell" | "gridcell" | "columnheader" | "rowheader" => "cell",
        "table" | "grid" | "treegrid" => "table",
        "tree" => "tree",
        "treeitem" => "treeitem",
        "dialog" | "alertdialog" => "dialog",
        "toolbar" => "toolbar",
        "slider" => "slider",
        "spinbutton" => "incrementor",
        "group" | "region" | "main" | "navigation" | "form" | "article" | "banner"
        | "complementary" | "contentinfo" | "search" => "group",
        "genericcontainer" | "generic" | "none" | "presentation" | "inlinetextbox"
        | "layouttable" | "layouttablerow" | "layouttablecell" | "paragraph" => "generic",
        _ => "generic",
    }
}

fn to_ax_node_data(
    node: &ParsedCdpAxNode,
    window_bounds: Rect,
    inset: Point,
    dom_info: &DomSnapshotInfo,
    redact_secrets: bool,
) -> (AxNodeData, bool) {
    let dom_is_password = node
        .backend_dom_node_id
        .is_some_and(|id| dom_info.password_node_ids.contains(&id));
    let dom_is_secret = node
        .backend_dom_node_id
        .is_some_and(|id| dom_info.secret_node_ids.contains(&id));
    let mut role = map_cdp_role(node).to_string();
    if dom_is_password && role == "textfield" {
        role = "textfield:secure".to_string();
    }
    let is_secret = dom_is_secret
        || is_secret_ax_node(
            &role,
            node.is_password || dom_is_password,
            node.autocomplete.as_deref(),
        );

    let value = if is_secret && redact_secrets {
        node.value
            .as_ref()
            .filter(|s| !s.is_empty())
            .map(|_| SECRET_REDACTED_VALUE.to_string())
    } else {
        node.value.clone()
    };

    let mut actions = Vec::new();
    if matches!(
        role.as_str(),
        "button"
            | "link"
            | "checkbox"
            | "radio"
            | "switch"
            | "tab"
            | "menuitem"
            | "combobox"
            | "option"
            | "treeitem"
    ) {
        actions.push(ElementAction::Press);
    }
    if node.editable
        || matches!(
            role.as_str(),
            "textfield" | "textfield:secure" | "textarea" | "searchfield" | "combobox"
        )
    {
        actions.push(ElementAction::SetValue);
        actions.push(ElementAction::Focus);
    }

    let bounds = node
        .backend_dom_node_id
        .and_then(|id| dom_info.viewport_bounds.get(&id).copied())
        .map(|vp| viewport_to_global_rect(vp, window_bounds, inset));

    let data = AxNodeData {
        role,
        subrole: None,
        title: if node.ignored {
            None
        } else {
            node.name.clone()
        },
        label: if node.ignored {
            None
        } else {
            node.description.clone()
        },
        value: if node.ignored { None } else { value },
        bounds,
        enabled: !node.disabled,
        focused: node.focused,
        selected: node.selected,
        actions,
    };
    (data, is_secret)
}

#[must_use]
pub fn viewport_to_global_rect(vp: Rect, window_bounds: Rect, inset: Point) -> Rect {
    Rect {
        x: window_bounds.x + inset.x + vp.x,
        y: window_bounds.y + inset.y + vp.y,
        width: vp.width,
        height: vp.height,
    }
}

fn cdp_modifiers_mask(mods: Modifiers) -> u32 {
    let mut mask = 0u32;
    if mods.alt {
        mask |= 1;
    }
    if mods.ctrl {
        mask |= 2;
    }
    if mods.cmd {
        mask |= 4;
    }
    if mods.shift {
        mask |= 8;
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_forbids_cookie_storage_network_and_debugger_domains() {
        for forbidden in [
            "Network.getCookies",
            "Network.getAllCookies",
            "Storage.getCookies",
            "Storage.getStorageKeyForFrame",
            "Fetch.enable",
            "Debugger.enable",
            "Page.navigate",
        ] {
            assert!(
                !ALLOWED_CDP_METHODS.contains(&forbidden),
                "forbidden CDP command {forbidden} must not be allowlisted"
            );
        }
        assert!(ALLOWED_CDP_METHODS.contains(&"Accessibility.getFullAXTree"));
        assert!(ALLOWED_CDP_METHODS.contains(&"Input.insertText"));
    }

    #[test]
    fn viewport_to_global_rect_applies_window_and_chrome_inset() {
        let win = Rect {
            x: 100.0,
            y: 40.0,
            width: 1200.0,
            height: 800.0,
        };
        let inset = Point { x: 0.0, y: 80.0 };
        let vp = Rect {
            x: 12.0,
            y: 24.0,
            width: 150.0,
            height: 36.0,
        };
        assert_eq!(
            viewport_to_global_rect(vp, win, inset),
            Rect {
                x: 112.0,
                y: 144.0,
                width: 150.0,
                height: 36.0,
            }
        );
    }

    #[test]
    fn handshake_timeout_decouples_m144_consent_wait_from_post_handshake_io_timeout() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::thread;

        use crate::browser::ws::compute_ws_accept;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            for idx in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream);
                let mut key = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((n, v)) = line.split_once(':')
                        && n.trim().eq_ignore_ascii_case("sec-websocket-key")
                    {
                        key = v.trim().to_string();
                    }
                }
                // Delay 350 ms to simulate Chromium M144+ waiting for user Allow click.
                thread::sleep(Duration::from_millis(350));
                let accept = compute_ws_accept(&key);
                let resp = format!(
                    "HTTP/1.1 101 WebSocket Protocol Handshake\r\n\
                     Upgrade: WebSocket\r\n\
                     Connection: Upgrade\r\n\
                     Sec-WebSocket-Accept: {accept}\r\n\r\n"
                );
                let _ = reader.get_mut().write_all(resp.as_bytes());
                let _ = reader.get_mut().flush();
                if idx == 1 {
                    // Hold socket open without replying to Target.getTargets so post-handshake
                    // io_timeout (120 ms) is exercised distinctly from handshake_timeout (1.5 s).
                    let _ = done_rx.recv_timeout(Duration::from_secs(3));
                }
            }
        });

        let ep = CdpEndpoint::Ws {
            host: "127.0.0.1".into(),
            port,
            path: "/devtools/browser/consent-test".into(),
        };

        // 1. Short handshake_timeout (100 ms < 350 ms delay) fails promptly with Timeout.
        let t0 = Instant::now();
        let err = CdpConnection::connect_with_timeouts(
            &ep,
            Duration::from_millis(100),
            Duration::from_millis(500),
            None,
        )
        .err()
        .expect("short handshake_timeout must time out before 350 ms server delay");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(t0.elapsed() < Duration::from_millis(300));

        // 2. Generous handshake_timeout (1.5 s > 350 ms) succeeds, and subsequent RPC honors the
        //    shorter post-handshake io_timeout (120 ms), NOT the 1.5 s handshake timeout.
        let mut conn = CdpConnection::connect_with_timeouts(
            &ep,
            Duration::from_millis(1_500),
            Duration::from_millis(120),
            None,
        )
        .expect("generous handshake_timeout must wait for delayed 101 approval");
        assert!(!conn.is_transport_broken());

        let t1 = Instant::now();
        let rpc_err = conn.get_targets().unwrap_err();
        assert!(matches!(
            rpc_err.code,
            ErrorCode::Timeout | ErrorCode::BackendError
        ));
        assert!(
            t1.elapsed() < Duration::from_millis(500),
            "post-handshake RPC must use short io_timeout (120 ms), took {:?}",
            t1.elapsed()
        );
        assert!(conn.is_transport_broken());

        let _ = done_tx.send(());
        server.join().unwrap();
    }

    #[test]
    fn cdp_connect_aborts_stalled_handshake_when_stop_flag_becomes_true() {
        use std::io::Read;
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = [0u8; 512];
            let _ = s.read(&mut req);
            // Hold HTTP 101 upgrade open until client aborts.
            let _ = done_rx.recv_timeout(Duration::from_secs(3));
        });

        let ep = CdpEndpoint::Ws {
            host: "127.0.0.1".into(),
            port,
            path: "/devtools/browser/stop-test".into(),
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            stop_bg.store(true, Ordering::Release);
        });

        let t0 = Instant::now();
        let err = CdpConnection::connect(&ep, Some(stop.as_ref()))
            .err()
            .expect("stalled CDP handshake must abort on stop_flag");
        let elapsed = t0.elapsed();
        assert_eq!(err.code, ErrorCode::StoppedByUser);
        assert!(
            elapsed < Duration::from_millis(500),
            "CDP handshake abort took {elapsed:?}, expected < 500ms"
        );

        trigger.join().unwrap();
        let _ = done_tx.send(());
        server.join().unwrap();
    }
}
