use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use desktop_proto::{ErrorCode, RpcError, validate_cdp_endpoint};
use serde_json::Value;
use uuid::Uuid;

const WS_MAGIC_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 256 * 1024;
const MAX_WS_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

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

/// Resolve a loopback `http://127.0.0.1:<port>/json/version` discovery endpoint into its
/// validated loopback `webSocketDebuggerUrl`.
pub fn resolve_http_version_ws_url(
    host: &str,
    port: u16,
    timeout: Duration,
) -> Result<String, RpcError> {
    let mut stream = connect_loopback(host, port, timeout)?;
    let req =
        format!("GET /json/version HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("CDP discovery write: {e}")))?;

    // Chromium's DevTools HTTP server ignores `Connection: close` and keeps HTTP/1.1 keep-alive
    // sockets open after writing the response body. Parse headers and honor `Content-Length`
    // directly so discovery finishes in <1 ms instead of waiting for read timeout.
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let mut total_hdr = reader.read_line(&mut status_line).map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("CDP discovery status: {e}"),
        )
    })?;
    if total_hdr == 0 {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "CDP /json/version closed before sending headers",
        ));
    }
    if !status_line.contains(" 200 ") {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!("CDP /json/version returned {:?}", status_line.trim()),
        ));
    }
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("CDP discovery header: {e}"),
            )
        })?;
        if n == 0 {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version returned incomplete HTTP headers",
            ));
        }
        total_hdr += n;
        if total_hdr > MAX_HTTP_HEADER_BYTES {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                "CDP /json/version headers exceeded limit",
            ));
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            let len: usize = val.trim().parse().map_err(|_| {
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("CDP /json/version invalid Content-Length {:?}", val.trim()),
                )
            })?;
            if len > MAX_HTTP_BODY_BYTES {
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    format!("CDP /json/version body length {len} exceeds safety limit"),
                ));
            }
            content_length = Some(len);
        }
    }

    let body = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).map_err(|e| {
            RpcError::new(ErrorCode::BackendError, format!("CDP discovery body: {e}"))
        })?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .take(MAX_HTTP_BODY_BYTES as u64)
            .read_to_end(&mut buf)
            .map_err(|e| {
                RpcError::new(ErrorCode::BackendError, format!("CDP discovery body: {e}"))
            })?;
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
    /// Open a loopback RFC 6455 WebSocket connection to `ws://<host>:<port><path>`.
    pub fn connect(
        host: &str,
        port: u16,
        path: &str,
        connect_timeout: Duration,
        io_timeout: Duration,
    ) -> Result<Self, RpcError> {
        let mut stream = connect_loopback(host, port, connect_timeout)?;
        let _ = stream.set_read_timeout(Some(io_timeout));
        let _ = stream.set_write_timeout(Some(io_timeout));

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
        let mut status_line = String::new();
        let n = reader.read_line(&mut status_line).map_err(|e| {
            RpcError::new(
                ErrorCode::BackendError,
                format!("CDP WebSocket handshake read: {e}"),
            )
        })?;
        if n == 0 || !status_line.contains(" 101 ") {
            return Err(RpcError::new(
                ErrorCode::BackendError,
                format!("CDP WebSocket upgrade rejected: {}", status_line.trim()),
            ));
        }

        let mut total_hdr = n;
        let mut accept_ok = false;
        loop {
            let mut line = String::new();
            let read = reader.read_line(&mut line).map_err(|e| {
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("CDP WebSocket header read: {e}"),
                )
            })?;
            if read == 0 {
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    "CDP WebSocket closed before handshake completed",
                ));
            }
            total_hdr += read;
            if total_hdr > MAX_HTTP_HEADER_BYTES {
                return Err(RpcError::new(
                    ErrorCode::BackendError,
                    "CDP WebSocket handshake headers exceeded limit",
                ));
            }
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
}
