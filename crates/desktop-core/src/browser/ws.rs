use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use desktop_proto::{ErrorCode, RpcError, validate_cdp_endpoint};
use serde_json::Value;
use uuid::Uuid;

const WS_MAGIC_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 256 * 1024;
const MAX_WS_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum socket read slice while polling `stop_flag` during a CDP handshake so user Stop
/// interrupts a stalled Chromium consent modal promptly (`<= 200ms` per slice).
const STOP_POLL_SLICE: Duration = Duration::from_millis(100);

/// Minimal pure-Rust RFC 3174 SHA-1 used exclusively for RFC 6455 `Sec-WebSocket-Accept`
/// handshake verification.
pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in padded.as_chunks::<64>().0 {
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

#[must_use]
pub fn compute_ws_accept(client_key: &str) -> String {
    let mut input = String::with_capacity(client_key.len() + WS_MAGIC_GUID.len());
    input.push_str(client_key);
    input.push_str(WS_MAGIC_GUID);
    BASE64.encode(sha1_digest(input.as_bytes()))
}

fn connect_loopback(host: &str, port: u16, timeout: Duration) -> Result<TcpStream, RpcError> {
    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<SocketAddr> = (clean_host, port)
        .to_socket_addrs()
        .map_err(|err| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("CDP resolve {host}:{port}: {err}"),
            )
        })?
        .filter(|addr| addr.ip().is_loopback())
        .collect();
    if addrs.is_empty() {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            format!("CDP host {host} did not resolve to a loopback address"),
        ));
    }
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(timeout));
                let _ = stream.set_write_timeout(Some(timeout));
                return Ok(stream);
            }
            Err(err) => last_err = Some(err),
        }
    }
    Err(RpcError::new(
        ErrorCode::BackendError,
        format!(
            "CDP connect {host}:{port}: {}",
            last_err.map_or_else(|| "no loopback addresses".into(), |e| e.to_string())
        ),
    ))
}

fn remaining_deadline(deadline: Instant, op: &str) -> Result<Duration, RpcError> {
    let now = Instant::now();
    if now >= deadline {
        return Err(RpcError::new(
            ErrorCode::Timeout,
            format!("CDP {op} timed out"),
        ));
    }
    Ok(deadline.saturating_duration_since(now))
}

fn check_stopped(stop_flag: Option<&AtomicBool>, label: &str) -> Result<(), RpcError> {
    if stop_flag.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(RpcError::with_next(
            ErrorCode::StoppedByUser,
            format!("CDP {label} aborted by user stop signal"),
            "Start a fresh session after the user is ready.",
        ));
    }
    Ok(())
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
    deadline: Instant,
    label: &str,
    stop_flag: Option<&AtomicBool>,
) -> Result<String, RpcError> {
    let mut buf = Vec::new();
    loop {
        check_stopped(stop_flag, label)?;
        let rem = remaining_deadline(deadline, label)?;
        let slice = match stop_flag {
            Some(_) => rem.min(STOP_POLL_SLICE),
            None => rem,
        };
        let _ = reader
            .get_ref()
            .set_read_timeout(Some(slice.max(Duration::from_millis(1))));
        let remaining_budget = (max_bytes + 1).saturating_sub(buf.len());
        match reader
            .by_ref()
            .take(remaining_budget as u64)
            .read_until(b'\n', &mut buf)
        {
            Ok(_) => {
                if buf.len() > max_bytes {
                    return Err(RpcError::new(
                        ErrorCode::BackendError,
                        format!("CDP {label} exceeded byte limit"),
                    ));
                }
                return String::from_utf8(buf).map_err(|_| {
                    RpcError::new(
                        ErrorCode::BackendError,
                        format!("CDP {label} was not valid UTF-8"),
                    )
                });
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                // Re-check stop_flag and overall deadline at the top of the loop.
                continue;
            }
            Err(e) => {
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    format!("CDP {label}: {e}"),
                ));
            }
        }
    }
}

fn read_exact_bounded(
    reader: &mut BufReader<TcpStream>,
    len: usize,
    deadline: Instant,
) -> Result<Vec<u8>, RpcError> {
    let mut buf = vec![0u8; len];
    let mut filled = 0usize;
    while filled < len {
        let rem = remaining_deadline(deadline, "/json/version body")?;
        let _ = reader.get_ref().set_read_timeout(Some(rem));
        let n = reader.read(&mut buf[filled..]).map_err(|e| {
            RpcError::new(ErrorCode::BackendError, format!("CDP discovery body: {e}"))
        })?;
        if n == 0 {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version closed before sending complete body",
            ));
        }
        filled += n;
    }
    Ok(buf)
}

fn read_chunked_body(
    reader: &mut BufReader<TcpStream>,
    deadline: Instant,
    stop_flag: Option<&AtomicBool>,
) -> Result<Vec<u8>, RpcError> {
    let mut out = Vec::new();
    loop {
        let size_line = read_bounded_line(reader, 128, deadline, "chunk size", stop_flag)?;
        if size_line.is_empty() {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version chunked body truncated",
            ));
        }
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("CDP /json/version invalid chunk size {hex_part:?}"),
            )
        })?;
        if chunk_len == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                let line = read_bounded_line(
                    reader,
                    MAX_HTTP_HEADER_BYTES.saturating_sub(trailer_bytes).max(1),
                    deadline,
                    "chunk trailer",
                    stop_flag,
                )?;
                trailer_bytes = trailer_bytes.saturating_add(line.len());
                if line.is_empty() || line == "\r\n" || line == "\n" {
                    break;
                }
            }
            return Ok(out);
        }
        if out.len().saturating_add(chunk_len) > MAX_HTTP_BODY_BYTES {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version chunked body exceeded safety limit",
            ));
        }
        let chunk = read_exact_bounded(reader, chunk_len, deadline)?;
        out.extend_from_slice(&chunk);
        let crlf = read_bounded_line(reader, 4, deadline, "chunk terminator", stop_flag)?;
        if crlf != "\r\n" && crlf != "\n" {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version malformed chunk terminator",
            ));
        }
    }
}

/// Resolve a loopback `http://127.0.0.1:<port>/json/version` discovery endpoint into its
/// validated loopback `webSocketDebuggerUrl`.
pub fn resolve_http_version_ws_url(
    host: &str,
    port: u16,
    timeout: Duration,
) -> Result<String, RpcError> {
    resolve_http_version_ws_url_with_stop(host, port, timeout, None)
}

pub(crate) fn resolve_http_version_ws_url_with_stop(
    host: &str,
    port: u16,
    timeout: Duration,
    stop_flag: Option<&AtomicBool>,
) -> Result<String, RpcError> {
    check_stopped(stop_flag, "/json/version discovery")?;
    let deadline = Instant::now() + timeout;
    let mut stream = connect_loopback(
        host,
        port,
        remaining_deadline(deadline, "/json/version discovery")?,
    )?;
    check_stopped(stop_flag, "/json/version discovery")?;
    let req =
        format!("GET /json/version HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    let _ = stream.set_write_timeout(Some(remaining_deadline(
        deadline,
        "/json/version discovery",
    )?));
    stream
        .write_all(req.as_bytes())
        .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("CDP discovery write: {e}")))?;

    // Chromium's DevTools HTTP server ignores `Connection: close` and keeps HTTP/1.1 keep-alive
    // sockets open after writing the response body. Parse headers with strict pre-read bounds and
    // honor `Transfer-Encoding: chunked` / `Content-Length` directly under one wall-clock deadline.
    let mut reader = BufReader::new(stream);
    let status_line = read_bounded_line(
        &mut reader,
        MAX_HTTP_HEADER_BYTES,
        deadline,
        "status",
        stop_flag,
    )?;
    if status_line.is_empty() {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "CDP /json/version closed before sending headers",
        ));
    }
    let mut status_parts = status_line.split_ascii_whitespace();
    let http_ver = status_parts.next().unwrap_or("");
    let status_code = status_parts.next().unwrap_or("");
    if !http_ver.starts_with("HTTP/") || status_code != "200" {
        let preview: String = status_line.trim().chars().take(120).collect();
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!("CDP /json/version returned {preview:?}"),
        ));
    }

    let mut total_hdr = status_line.len();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        let remaining_hdr = MAX_HTTP_HEADER_BYTES.saturating_sub(total_hdr);
        if remaining_hdr == 0 {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version headers exceeded limit",
            ));
        }
        let line = read_bounded_line(&mut reader, remaining_hdr, deadline, "header", stop_flag)?;
        if line.is_empty() {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version returned incomplete HTTP headers",
            ));
        }
        total_hdr = total_hdr.saturating_add(line.len());
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, val)) = line.split_once(':') {
            let name_t = name.trim();
            let val_t = val.trim();
            if name_t.eq_ignore_ascii_case("transfer-encoding") {
                if val_t
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
                {
                    is_chunked = true;
                }
            } else if name_t.eq_ignore_ascii_case("content-length") {
                if val_t.is_empty() || !val_t.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(RpcError::new(
                        ErrorCode::BackendError,
                        format!("CDP /json/version invalid Content-Length {val_t:?}"),
                    ));
                }
                let len: usize = val_t.parse().map_err(|_| {
                    RpcError::new(
                        ErrorCode::BackendError,
                        format!("CDP /json/version invalid Content-Length {val_t:?}"),
                    )
                })?;
                if len > MAX_HTTP_BODY_BYTES {
                    return Err(RpcError::new(
                        ErrorCode::BackendError,
                        format!("CDP /json/version body length {len} exceeds safety limit"),
                    ));
                }
                if let Some(prev) = content_length
                    && prev != len
                {
                    return Err(RpcError::new(
                        ErrorCode::BackendError,
                        "CDP /json/version sent conflicting Content-Length headers",
                    ));
                }
                content_length = Some(len);
            }
        }
    }

    let body = if is_chunked {
        read_chunked_body(&mut reader, deadline, stop_flag)?
    } else if let Some(len) = content_length {
        read_exact_bounded(&mut reader, len, deadline)?
    } else {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let rem = remaining_deadline(deadline, "/json/version body")?;
            let _ = reader.get_ref().set_read_timeout(Some(rem));
            let n = reader.read(&mut chunk).map_err(|e| {
                RpcError::new(ErrorCode::BackendError, format!("CDP discovery body: {e}"))
            })?;
            if n == 0 {
                break;
            }
            if buf.len().saturating_add(n) > MAX_HTTP_BODY_BYTES {
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    "CDP /json/version body exceeded safety limit",
                ));
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        buf
    };

    let parsed: Value = serde_json::from_slice(&body).map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("CDP /json/version JSON parse error: {e}"),
        )
    })?;
    let ws_url = parsed
        .get("webSocketDebuggerUrl")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version response missing webSocketDebuggerUrl",
            )
        })?;
    validate_cdp_endpoint(ws_url)?;
    if !ws_url.to_ascii_lowercase().starts_with("ws://") {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            format!("CDP /json/version returned non-ws URL {ws_url:?}"),
        ));
    }
    Ok(ws_url.to_string())
}

/// Minimal pure-Rust RFC 6455 loopback WebSocket client for Chrome DevTools Protocol JSON-RPC.
pub struct LoopbackWsClient {
    reader: BufReader<TcpStream>,
}

impl LoopbackWsClient {
    /// Open a loopback RFC 6455 WebSocket connection to `ws://<host>:<port><path>` enforcing a
    /// single overall wall-clock `handshake_timeout` across the entire HTTP 101 upgrade exchange
    /// while polling an optional `stop_flag` in bounded slices (`<= 200ms`).
    pub fn connect(
        host: &str,
        port: u16,
        path: &str,
        connect_timeout: Duration,
        handshake_timeout: Duration,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<Self, RpcError> {
        check_stopped(stop_flag, "WebSocket handshake")?;
        let mut stream = connect_loopback(host, port, connect_timeout)?;
        check_stopped(stop_flag, "WebSocket handshake")?;
        let deadline = Instant::now() + handshake_timeout;
        let _ =
            stream.set_write_timeout(Some(remaining_deadline(deadline, "WebSocket handshake")?));

        let key = BASE64.encode(Uuid::new_v4().as_bytes());
        let expected_accept = compute_ws_accept(&key);
        let req = format!(
            "GET {path} HTTP/1.1\r\n\
             Host: {host}:{port}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: {key}\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).map_err(|e| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("CDP WebSocket handshake write: {e}"),
            )
        })?;

        let mut reader = BufReader::new(stream);
        let status_line = read_bounded_line(
            &mut reader,
            MAX_HTTP_HEADER_BYTES,
            deadline,
            "WebSocket handshake status",
            stop_flag,
        )?;
        if status_line.is_empty() {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP WebSocket closed before handshake status",
            ));
        }
        let mut parts = status_line.split_ascii_whitespace();
        let http_ver = parts.next().unwrap_or("");
        let status_code = parts.next().unwrap_or("");
        if !http_ver.starts_with("HTTP/") || status_code != "101" {
            let preview: String = status_line.trim().chars().take(120).collect();
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("CDP WebSocket upgrade rejected: {preview}"),
            ));
        }

        let mut total_hdr = status_line.len();
        let mut accept_ok = false;
        loop {
            let remaining_hdr = MAX_HTTP_HEADER_BYTES.saturating_sub(total_hdr);
            if remaining_hdr == 0 {
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    "CDP WebSocket handshake headers exceeded limit",
                ));
            }
            let line = read_bounded_line(
                &mut reader,
                remaining_hdr,
                deadline,
                "WebSocket handshake header",
                stop_flag,
            )?;
            if line.is_empty() {
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    "CDP WebSocket closed before handshake completed",
                ));
            }
            total_hdr = total_hdr.saturating_add(line.len());
            if line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, val)) = line.split_once(':')
                && name.trim().eq_ignore_ascii_case("sec-websocket-accept")
                && val.trim() == expected_accept
            {
                accept_ok = true;
            }
        }
        if !accept_ok {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP WebSocket handshake failed Sec-WebSocket-Accept verification",
            ));
        }
        Ok(Self { reader })
    }

    pub fn set_io_timeout(&mut self, timeout: Duration) {
        let stream = self.reader.get_ref();
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
    }

    pub fn send_text(&mut self, text: &str) -> Result<(), RpcError> {
        self.write_frame(0x1, text.as_bytes())
    }

    fn write_frame(&mut self, opcode: u8, payload: &[u8]) -> Result<(), RpcError> {
        let mask_bytes = Uuid::new_v4();
        let mask = &mask_bytes.as_bytes()[..4];

        let mut header = Vec::with_capacity(14);
        header.push(0x80 | (opcode & 0x0F));
        let len = payload.len();
        if len < 126 {
            header.push(0x80 | (len as u8));
        } else if len <= u16::MAX as usize {
            header.push(0x80 | 126);
            header.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            header.push(0x80 | 127);
            header.extend_from_slice(&(len as u64).to_be_bytes());
        }
        header.extend_from_slice(mask);

        let mut masked = Vec::with_capacity(len);
        for (i, &b) in payload.iter().enumerate() {
            masked.push(b ^ mask[i & 3]);
        }

        let stream = self.reader.get_mut();
        stream.write_all(&header).map_err(|e| {
            RpcError::new(ErrorCode::BackendError, format!("CDP WS write header: {e}"))
        })?;
        stream.write_all(&masked).map_err(|e| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("CDP WS write payload: {e}"),
            )
        })?;
        stream
            .flush()
            .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("CDP WS flush: {e}")))?;
        Ok(())
    }

    pub fn recv_text(&mut self) -> Result<String, RpcError> {
        let mut msg: Vec<u8> = Vec::new();
        let mut in_text = false;

        loop {
            let mut head = [0u8; 2];
            self.reader.read_exact(&mut head).map_err(|e| {
                RpcError::new(ErrorCode::BackendError, format!("CDP WS read header: {e}"))
            })?;
            let fin = (head[0] & 0x80) != 0;
            let opcode = head[0] & 0x0F;
            let masked = (head[1] & 0x80) != 0;
            let mut payload_len = u64::from(head[1] & 0x7F);
            if payload_len == 126 {
                let mut ext = [0u8; 2];
                self.reader.read_exact(&mut ext).map_err(|e| {
                    RpcError::new(ErrorCode::BackendError, format!("CDP WS read len16: {e}"))
                })?;
                payload_len = u64::from(u16::from_be_bytes(ext));
            } else if payload_len == 127 {
                let mut ext = [0u8; 8];
                self.reader.read_exact(&mut ext).map_err(|e| {
                    RpcError::new(ErrorCode::BackendError, format!("CDP WS read len64: {e}"))
                })?;
                payload_len = u64::from_be_bytes(ext);
            }
            if payload_len > MAX_WS_MESSAGE_BYTES as u64 {
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    format!("CDP WS frame length {payload_len} exceeds safety limit"),
                ));
            }
            let mask_key = if masked {
                let mut m = [0u8; 4];
                self.reader.read_exact(&mut m).map_err(|e| {
                    RpcError::new(ErrorCode::BackendError, format!("CDP WS read mask: {e}"))
                })?;
                Some(m)
            } else {
                None
            };

            let len = payload_len as usize;
            let mut payload = vec![0u8; len];
            if len > 0 {
                self.reader.read_exact(&mut payload).map_err(|e| {
                    RpcError::new(ErrorCode::BackendError, format!("CDP WS read payload: {e}"))
                })?;
            }
            if let Some(m) = mask_key {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= m[i & 3];
                }
            }

            match opcode {
                0x8 => {
                    // Close frame: echo close best-effort and report disconnected.
                    let _ = self.write_frame(0x8, &[]);
                    return Err(RpcError::new(
                        ErrorCode::BackendError,
                        "CDP WebSocket closed by browser",
                    ));
                }
                0x9 => {
                    // Ping -> respond with Pong carrying same payload.
                    self.write_frame(0xA, &payload)?;
                }
                0xA => {
                    // Unsolicited Pong -> ignore.
                }
                0x1 => {
                    if in_text {
                        return Err(RpcError::new(
                            ErrorCode::BackendError,
                            "CDP WS received unexpected nested text frame",
                        ));
                    }
                    in_text = true;
                    msg = payload;
                    if fin {
                        return String::from_utf8(msg).map_err(|e| {
                            RpcError::new(
                                ErrorCode::BackendError,
                                format!("CDP WS invalid UTF-8 payload: {e}"),
                            )
                        });
                    }
                }
                0x0 => {
                    if !in_text {
                        return Err(RpcError::new(
                            ErrorCode::BackendError,
                            "CDP WS received unexpected continuation frame",
                        ));
                    }
                    if msg.len().saturating_add(payload.len()) > MAX_WS_MESSAGE_BYTES {
                        return Err(RpcError::new(
                            ErrorCode::BackendError,
                            "CDP WS fragmented message exceeds safety limit",
                        ));
                    }
                    msg.extend_from_slice(&payload);
                    if fin {
                        return String::from_utf8(msg).map_err(|e| {
                            RpcError::new(
                                ErrorCode::BackendError,
                                format!("CDP WS invalid UTF-8 payload: {e}"),
                            )
                        });
                    }
                }
                other => {
                    return Err(RpcError::new(
                        ErrorCode::BackendError,
                        format!("CDP WS unsupported opcode 0x{other:x}"),
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    #[test]
    fn sha1_and_rfc6455_accept_match_standard_vectors() {
        // FIPS 180-4 SHA-1 vector for "abc".
        let digest = sha1_digest(b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "a9993e364706816aba3e25717850c26c9cd0d89d");

        // RFC 6455 Section 1.3 handshake accept vector.
        assert_eq!(
            compute_ws_accept("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    fn write_server_frame(stream: &mut TcpStream, fin: bool, opcode: u8, payload: &[u8]) {
        let mut head = Vec::new();
        head.push(if fin { 0x80 } else { 0x00 } | (opcode & 0x0F));
        let len = payload.len();
        if len < 126 {
            head.push(len as u8);
        } else if len <= u16::MAX as usize {
            head.push(126);
            head.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            head.push(127);
            head.extend_from_slice(&(len as u64).to_be_bytes());
        }
        stream.write_all(&head).unwrap();
        stream.write_all(payload).unwrap();
        stream.flush().unwrap();
    }

    fn read_client_frame(reader: &mut BufReader<TcpStream>) -> (u8, Vec<u8>) {
        let mut h = [0u8; 2];
        reader.read_exact(&mut h).unwrap();
        let opcode = h[0] & 0x0F;
        let masked = (h[1] & 0x80) != 0;
        assert!(masked, "RFC 6455 client frames must be masked");
        let mut len = u64::from(h[1] & 0x7F);
        if len == 126 {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext).unwrap();
            len = u64::from(u16::from_be_bytes(ext));
        } else if len == 127 {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext).unwrap();
            len = u64::from_be_bytes(ext);
        }
        let mut mask = [0u8; 4];
        reader.read_exact(&mut mask).unwrap();
        let mut buf = vec![0u8; len as usize];
        reader.read_exact(&mut buf).unwrap();
        for (i, b) in buf.iter_mut().enumerate() {
            *b ^= mask[i & 3];
        }
        (opcode, buf)
    }

    #[test]
    fn loopback_ws_handles_ping_pong_and_fragmented_frames() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            let mut key = String::new();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some((n, v)) = line.split_once(':')
                    && n.trim().eq_ignore_ascii_case("sec-websocket-key")
                {
                    key = v.trim().to_string();
                }
            }
            let accept = compute_ws_accept(&key);
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            reader.get_mut().write_all(resp.as_bytes()).unwrap();

            let (op, data) = read_client_frame(&mut reader);
            assert_eq!(op, 0x1);
            assert_eq!(std::str::from_utf8(&data).unwrap(), r#"{"id":1}"#);

            // Send Ping first, then fragmented text reply.
            write_server_frame(reader.get_mut(), true, 0x9, b"hb");
            let (pong_op, pong_data) = read_client_frame(&mut reader);
            assert_eq!(pong_op, 0xA);
            assert_eq!(pong_data, b"hb");

            let big_part = "x".repeat(300);
            write_server_frame(reader.get_mut(), false, 0x1, b"{\"ok\":");
            write_server_frame(
                reader.get_mut(),
                true,
                0x0,
                format!("\"{big_part}\"}}").as_bytes(),
            );
        });

        let mut client = LoopbackWsClient::connect(
            "127.0.0.1",
            port,
            "/devtools/browser/test",
            Duration::from_secs(2),
            Duration::from_secs(2),
            None,
        )
        .unwrap();
        client.send_text(r#"{"id":1}"#).unwrap();
        let reply = client.recv_text().unwrap();
        assert!(reply.starts_with("{\"ok\":\"xxx"));
        assert!(reply.ends_with("\"}"));
        server.join().unwrap();
    }

    #[test]
    fn http_version_discovery_resolves_loopback_ws_and_rejects_remote_redirect() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            for body in [
                format!(
                    r#"{{"webSocketDebuggerUrl":"ws://127.0.0.1:{port}/devtools/browser/ok"}}"#
                ),
                r#"{"webSocketDebuggerUrl":"ws://192.168.1.50:9222/devtools/browser/evil"}"#
                    .to_string(),
            ] {
                let (mut s, _) = listener.accept().unwrap();
                let mut req = [0u8; 512];
                let _ = s.read(&mut req);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                s.write_all(resp.as_bytes()).unwrap();
            }
        });

        let ok = resolve_http_version_ws_url("127.0.0.1", port, Duration::from_secs(2)).unwrap();
        assert_eq!(ok, format!("ws://127.0.0.1:{port}/devtools/browser/ok"));

        let err =
            resolve_http_version_ws_url("127.0.0.1", port, Duration::from_secs(2)).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        server.join().unwrap();
    }

    #[test]
    fn http_version_discovery_honors_content_length_on_keep_alive_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = [0u8; 512];
            let _ = s.read(&mut req);
            let body = format!(
                r#"{{"webSocketDebuggerUrl":"ws://127.0.0.1:{port}/devtools/browser/ka"}}"#
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            s.write_all(resp.as_bytes()).unwrap();
            s.flush().unwrap();
            // Deliberately hold socket open (like Chromium's DevTools HTTP server) until client finishes.
            let _ = done_rx.recv_timeout(Duration::from_secs(3));
        });

        let start = std::time::Instant::now();
        let ok =
            resolve_http_version_ws_url("127.0.0.1", port, Duration::from_millis(500)).unwrap();
        assert_eq!(ok, format!("ws://127.0.0.1:{port}/devtools/browser/ka"));
        assert!(
            start.elapsed() < Duration::from_millis(400),
            "keep-alive /json/version must return immediately via Content-Length, took {:?}",
            start.elapsed()
        );
        let _ = done_tx.send(());
        server.join().unwrap();
    }

    #[test]
    fn http_version_discovery_handles_chunked_eof_status_and_framing_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let body =
            format!(r#"{{"webSocketDebuggerUrl":"ws://127.0.0.1:{port}/devtools/browser/ok"}}"#);
        let chunked_resp = format!(
            "HTTP/1.1 200\r\nTransfer-Encoding: chunked\r\nContent-Length: 99999\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            body.len(),
            body
        );
        let eof_resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{body}");
        let bad_status_resp = format!(
            "HTTP/1.1 502 Upstream 200 ms\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let dup_cl_resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Length: 400\r\n\r\n{body}",
            body.len()
        );
        let signed_cl_resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: +{}\r\n\r\n{body}",
            body.len()
        );
        let huge_hdr_resp = format!(
            "HTTP/1.1 200 OK\r\nX-Pad: {}\r\n\r\n",
            "a".repeat(MAX_HTTP_HEADER_BYTES + 64)
        );

        let (ka_tx, ka_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let responses = [
                (chunked_resp, true),
                (eof_resp, false),
                (bad_status_resp, false),
                (dup_cl_resp, false),
                (signed_cl_resp, false),
                (huge_hdr_resp, false),
            ];
            for (resp, hold_open) in responses {
                let (mut s, _) = listener.accept().unwrap();
                let mut req = [0u8; 512];
                let _ = s.read(&mut req);
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
                if hold_open {
                    let _ = ka_rx.recv_timeout(Duration::from_secs(3));
                }
            }
        });

        let ok_chunked =
            resolve_http_version_ws_url("127.0.0.1", port, Duration::from_millis(500)).unwrap();
        assert_eq!(
            ok_chunked,
            format!("ws://127.0.0.1:{port}/devtools/browser/ok")
        );
        let _ = ka_tx.send(());

        let ok_eof =
            resolve_http_version_ws_url("127.0.0.1", port, Duration::from_millis(500)).unwrap();
        assert_eq!(ok_eof, format!("ws://127.0.0.1:{port}/devtools/browser/ok"));

        for _ in 0..4 {
            assert_eq!(
                resolve_http_version_ws_url("127.0.0.1", port, Duration::from_millis(500))
                    .unwrap_err()
                    .code,
                ErrorCode::BackendError
            );
        }

        server.join().unwrap();
    }

    #[test]
    fn ws_handshake_timeout_reports_websocket_handshake_label() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            // 1. Stall before sending status line (simulates M144+ consent modal held open).
            let (mut s1, _) = listener.accept().unwrap();
            let mut req = [0u8; 512];
            let _ = s1.read(&mut req);
            let _ = done_rx.recv_timeout(Duration::from_secs(2));
            drop(s1);

            // 2. Send 101 status line, then stall before finishing headers.
            let (mut s2, _) = listener.accept().unwrap();
            let _ = s2.read(&mut req);
            let _ = s2.write_all(b"HTTP/1.1 101 Switching Protocols\r\n");
            let _ = s2.flush();
            let _ = done_rx.recv_timeout(Duration::from_secs(2));
            drop(s2);
        });

        let status_err = LoopbackWsClient::connect(
            "127.0.0.1",
            port,
            "/devtools/browser/test",
            Duration::from_millis(400),
            Duration::from_millis(60),
            None,
        )
        .err()
        .expect("stalled status line must time out");
        assert_eq!(status_err.code, ErrorCode::Timeout);
        assert!(
            status_err
                .message
                .starts_with("CDP WebSocket handshake status"),
            "unexpected status timeout message: {}",
            status_err.message
        );
        assert!(!status_err.message.contains("/json/version"));
        let _ = done_tx.send(());

        let header_err = LoopbackWsClient::connect(
            "127.0.0.1",
            port,
            "/devtools/browser/test",
            Duration::from_millis(400),
            Duration::from_millis(60),
            None,
        )
        .err()
        .expect("stalled header must time out");
        assert_eq!(header_err.code, ErrorCode::Timeout);
        assert!(
            header_err
                .message
                .starts_with("CDP WebSocket handshake header"),
            "unexpected header timeout message: {}",
            header_err.message
        );
        assert!(!header_err.message.contains("/json/version"));
        let _ = done_tx.send(());

        server.join().unwrap();
    }

    #[test]
    fn ws_handshake_aborts_promptly_when_stop_flag_becomes_true() {
        use std::sync::Arc;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let mut req = [0u8; 512];
            // 1. Stall before sending status line (simulates Chromium M144+ consent modal).
            let (mut s1, _) = listener.accept().unwrap();
            let _ = s1.read(&mut req);
            let _ = done_rx.recv_timeout(Duration::from_secs(3));
            drop(s1);

            // 2. Send 101 status line, then stall before finishing headers.
            let (mut s2, _) = listener.accept().unwrap();
            let _ = s2.read(&mut req);
            let _ = s2.write_all(b"HTTP/1.1 101 Switching Protocols\r\n");
            let _ = s2.flush();
            let _ = done_rx.recv_timeout(Duration::from_secs(3));
            drop(s2);
        });

        // 0. Pre-set stop_flag aborts immediately without dialing the server.
        let pre_stopped = AtomicBool::new(true);
        let pre_err = LoopbackWsClient::connect(
            "127.0.0.1",
            port,
            "/devtools/browser/test",
            Duration::from_millis(400),
            Duration::from_secs(15),
            Some(&pre_stopped),
        )
        .err()
        .expect("pre-set stop_flag must abort immediately");
        assert_eq!(pre_err.code, ErrorCode::StoppedByUser);

        // 1. Mid-handshake stop during status line wait aborts within <= 500ms.
        let stop1 = Arc::new(AtomicBool::new(false));
        let stop1_bg = Arc::clone(&stop1);
        let trigger1 = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            stop1_bg.store(true, Ordering::Release);
        });
        let t0 = Instant::now();
        let status_err = LoopbackWsClient::connect(
            "127.0.0.1",
            port,
            "/devtools/browser/test",
            Duration::from_millis(400),
            Duration::from_secs(15),
            Some(stop1.as_ref()),
        )
        .err()
        .expect("stalled status line must abort on stop_flag");
        let elapsed1 = t0.elapsed();
        assert_eq!(status_err.code, ErrorCode::StoppedByUser);
        assert!(
            elapsed1 < Duration::from_millis(500),
            "status handshake abort took {elapsed1:?}, expected < 500ms"
        );
        trigger1.join().unwrap();
        let _ = done_tx.send(());

        // 2. Mid-handshake stop during header wait aborts within <= 500ms.
        let stop2 = Arc::new(AtomicBool::new(false));
        let stop2_bg = Arc::clone(&stop2);
        let trigger2 = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            stop2_bg.store(true, Ordering::Release);
        });
        let t1 = Instant::now();
        let header_err = LoopbackWsClient::connect(
            "127.0.0.1",
            port,
            "/devtools/browser/test",
            Duration::from_millis(400),
            Duration::from_secs(15),
            Some(stop2.as_ref()),
        )
        .err()
        .expect("stalled header must abort on stop_flag");
        let elapsed2 = t1.elapsed();
        assert_eq!(header_err.code, ErrorCode::StoppedByUser);
        assert!(
            elapsed2 < Duration::from_millis(500),
            "header handshake abort took {elapsed2:?}, expected < 500ms"
        );
        trigger2.join().unwrap();
        let _ = done_tx.send(());

        server.join().unwrap();
    }

    #[test]
    fn ws_handshake_preserves_partial_lines_across_stop_poll_slices() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            let mut key = String::new();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some((n, v)) = line.split_once(':')
                    && n.trim().eq_ignore_ascii_case("sec-websocket-key")
                {
                    key = v.trim().to_string();
                }
            }
            let accept = compute_ws_accept(&key);
            let s = reader.get_mut();
            // Send a partial status line, sleep longer than STOP_POLL_SLICE, then send the rest.
            s.write_all(b"HTTP/1.1 101").unwrap();
            s.flush().unwrap();
            thread::sleep(STOP_POLL_SLICE + Duration::from_millis(60));
            let rest = format!(
                " Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            s.write_all(rest.as_bytes()).unwrap();
            s.flush().unwrap();
        });

        let stop = AtomicBool::new(false);
        let client = LoopbackWsClient::connect(
            "127.0.0.1",
            port,
            "/devtools/browser/test",
            Duration::from_millis(400),
            Duration::from_secs(2),
            Some(&stop),
        );
        assert!(
            client.is_ok(),
            "partial line split across poll slices must still succeed: {:?}",
            client.err()
        );
        server.join().unwrap();
    }
}
