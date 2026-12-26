//! Local `t3` and `board` CLI runner plus shared process-lifecycle and
//! bounded-output utilities for `desktop-copilot`.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::types::{
    CliCommandOutput, CopilotConfig, CopilotError, DEFAULT_CLI_MAX_OUTPUT_BYTES,
    DEFAULT_CLI_TIMEOUT_SECS, HostCapabilities, HostInfo, ThreadRunner, ThreadSummary,
    resolve_default_board, resolve_default_t3,
};

/// Polling cadence when waiting for a child process while monitoring `stop`.
const POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Grace period to finish draining stdout/stderr reader threads after child exit.
const READER_JOIN_GRACE: Duration = Duration::from_millis(250);

/// Minimum per-stream capture cap so bounded readers never drop short error details.
const MIN_STREAM_CAPTURE_CAP: usize = 64 * 1024;

/// Safety cap for `t3 --json` / `board host --json` responses (default 1 MiB).
pub(crate) const DEFAULT_T3_MAX_OUTPUT_BYTES: usize = 1024 * 1024;

/// Number of recent messages requested by `t3 thread show --messages <N>` /
/// `board host read --messages <N>`.
pub(crate) const DEFAULT_T3_SHOW_MESSAGES: usize = 5;

/// Run a synchronous/blocking closure without starving worker threads when
/// executing on a multi-threaded Tokio runtime, while remaining safe on
/// `current_thread` runtimes (such as default `#[tokio::test]`).
pub(crate) fn run_blocking_aware<R>(f: impl FnOnce() -> R) -> R {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(f)
        }
        _ => f(),
    }
}

// ---------------------------------------------------------------------------
// Bounded head+tail truncation & safe streaming subprocess runner
// ---------------------------------------------------------------------------

/// Truncate arbitrary bytes into a valid UTF-8 string of at most `max_bytes`
/// bytes, retaining both the head and tail when truncation occurs.
///
/// Returns `(text, truncated)` where `truncated` is `true` iff the output had
/// to be truncated to fit within `max_bytes`.
#[must_use]
pub fn truncate_head_tail(bytes: &[u8], max_bytes: usize) -> (String, bool) {
    if bytes.is_empty() {
        return (String::new(), false);
    }
    if bytes.len() <= max_bytes {
        let lossy = String::from_utf8_lossy(bytes);
        if lossy.len() <= max_bytes {
            return (lossy.into_owned(), false);
        }
    }
    if max_bytes == 0 {
        return (String::new(), true);
    }
    let formatted = format_truncated_head_tail(bytes, bytes, bytes.len(), max_bytes);
    (formatted, true)
}

fn format_truncated_head_tail(
    head_raw: &[u8],
    tail_raw: &[u8],
    total_bytes: usize,
    max_bytes: usize,
) -> String {
    if max_bytes == 0 {
        return String::new();
    }
    let upper_marker = format!("\n... [truncated {total_bytes} bytes] ...\n");
    if max_bytes <= upper_marker.len() + 2 {
        let raw_prefix = &head_raw[..head_raw.len().min(max_bytes)];
        let clean_prefix = if head_raw.len() > max_bytes || total_bytes > head_raw.len() {
            strip_incomplete_trailing_utf8(raw_prefix)
        } else {
            raw_prefix
        };
        let lossy = String::from_utf8_lossy(clean_prefix);
        let end = floor_utf8_boundary(&lossy, max_bytes);
        return lossy[..end].to_string();
    }

    let payload_budget = max_bytes - upper_marker.len();
    let head_budget = payload_budget / 2;
    let tail_budget = payload_budget - head_budget;

    let head_cut = head_raw.len() > head_budget || total_bytes > head_raw.len();
    let head_raw_slice = &head_raw[..head_raw.len().min(head_budget)];
    let head_clean = if head_cut {
        strip_incomplete_trailing_utf8(head_raw_slice)
    } else {
        head_raw_slice
    };
    let head_lossy = String::from_utf8_lossy(head_clean);
    let head_end = floor_utf8_boundary(&head_lossy, head_budget);
    let head_str = &head_lossy[..head_end];

    let tail_cut = tail_raw.len() > tail_budget || total_bytes > tail_raw.len();
    let tail_start_raw = tail_raw.len().saturating_sub(tail_budget);
    let tail_raw_slice = &tail_raw[tail_start_raw..];
    let tail_clean = if tail_cut {
        strip_leading_utf8_continuations(tail_raw_slice)
    } else {
        tail_raw_slice
    };
    let tail_lossy = String::from_utf8_lossy(tail_clean);
    let tail_start = ceil_utf8_boundary(&tail_lossy, tail_lossy.len().saturating_sub(tail_budget));
    let tail_str = &tail_lossy[tail_start..];

    let omitted = total_bytes.saturating_sub(head_str.len() + tail_str.len());
    let marker = format!("\n... [truncated {omitted} bytes] ...\n");

    let mut out = String::with_capacity(head_str.len() + marker.len() + tail_str.len());
    out.push_str(head_str);
    out.push_str(&marker);
    out.push_str(tail_str);
    debug_assert!(out.len() <= max_bytes);
    out
}

fn strip_incomplete_trailing_utf8(bytes: &[u8]) -> &[u8] {
    let len = bytes.len();
    if len == 0 {
        return bytes;
    }
    let mut cont = 0usize;
    while cont < 3 && cont < len && (bytes[len - 1 - cont] & 0xC0) == 0x80 {
        cont += 1;
    }
    if cont == len {
        return bytes;
    }
    let lead_idx = len - 1 - cont;
    let lead = bytes[lead_idx];
    let expected_len = if lead < 0x80 {
        1
    } else if (lead & 0xE0) == 0xC0 {
        2
    } else if (lead & 0xF0) == 0xE0 {
        3
    } else if (lead & 0xF8) == 0xF0 {
        4
    } else {
        return bytes;
    };
    if cont + 1 < expected_len {
        &bytes[..lead_idx]
    } else {
        bytes
    }
}

fn strip_leading_utf8_continuations(bytes: &[u8]) -> &[u8] {
    let mut start = 0usize;
    while start < bytes.len() && start < 3 && (bytes[start] & 0xC0) == 0x80 {
        start += 1;
    }
    &bytes[start..]
}

fn floor_utf8_boundary(s: &str, max_index: usize) -> usize {
    let mut idx = max_index.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_utf8_boundary(s: &str, min_index: usize) -> usize {
    let mut idx = min_index.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

#[derive(Debug, Default)]
pub(crate) struct BoundedStreamCapture {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total_bytes: usize,
    overflowed: bool,
}

impl BoundedStreamCapture {
    fn read_from<R: Read>(mut reader: R, cap: usize) -> Self {
        let cap = cap.max(1);
        let mut capture = Self {
            head: Vec::new(),
            tail: VecDeque::new(),
            total_bytes: 0,
            overflowed: false,
        };
        let mut buf = [0u8; 8192];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let chunk = &buf[..n];
                    capture.total_bytes = capture.total_bytes.saturating_add(n);
                    if !capture.overflowed {
                        let remaining_head = cap.saturating_sub(capture.head.len());
                        if n <= remaining_head {
                            capture.head.extend_from_slice(chunk);
                        } else {
                            capture.head.extend_from_slice(&chunk[..remaining_head]);
                            capture.overflowed = true;
                            capture.tail.reserve(cap);
                            let seed_start = capture.head.len().saturating_sub(cap);
                            push_tail(&mut capture.tail, &capture.head[seed_start..], cap);
                            push_tail(&mut capture.tail, &chunk[remaining_head..], cap);
                        }
                    } else {
                        push_tail(&mut capture.tail, chunk, cap);
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        capture
    }

    pub(crate) fn into_truncated(mut self, max_bytes: usize) -> (String, bool) {
        if !self.overflowed {
            return truncate_head_tail(&self.head, max_bytes);
        }
        if max_bytes == 0 {
            return (String::new(), true);
        }
        let tail_slice = self.tail.make_contiguous();
        let formatted =
            format_truncated_head_tail(&self.head, tail_slice, self.total_bytes, max_bytes);
        (formatted, true)
    }

    pub(crate) fn into_full_lossy_if_fits(self) -> (String, bool) {
        if !self.overflowed {
            (String::from_utf8_lossy(&self.head).into_owned(), false)
        } else {
            let cap = self.head.len();
            self.into_truncated(cap)
        }
    }
}

fn push_tail(tail: &mut VecDeque<u8>, data: &[u8], cap: usize) {
    if data.len() >= cap {
        tail.clear();
        tail.extend(&data[data.len() - cap..]);
    } else {
        let needed = (tail.len() + data.len()).saturating_sub(cap);
        if needed > 0 {
            tail.drain(..needed);
        }
        tail.extend(data);
    }
}

#[derive(Debug)]
pub(crate) enum ProcessError {
    Spawn(String),
    Cancelled,
    TimedOut(Duration),
    Wait(String),
}

pub(crate) struct RawProcessOutput {
    pub(crate) exit_code: i32,
    pub(crate) stdout: BoundedStreamCapture,
    pub(crate) stderr: BoundedStreamCapture,
    pub(crate) duration_ms: u64,
}

pub(crate) fn run_process(
    program: &Path,
    args: &[OsString],
    cwd: Option<&Path>,
    stdin_data: Option<Vec<u8>>,
    timeout: Duration,
    stream_cap: usize,
    stop: &AtomicBool,
) -> Result<RawProcessOutput, ProcessError> {
    if stop.load(Ordering::Relaxed) {
        return Err(ProcessError::Cancelled);
    }

    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(if stdin_data.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        });
    #[cfg(unix)]
    {
        // Isolate the child in its own process group so cancellation/timeout can
        // terminate the entire subtree without unsafe code.
        cmd.process_group(0);
    }
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }

    let started = Instant::now();
    let mut child = cmd.spawn().map_err(|err| {
        ProcessError::Spawn(format!("failed to spawn {}: {err}", program.display()))
    })?;

    if let Some(payload) = stdin_data
        && let Some(mut stdin) = child.stdin.take()
    {
        thread::spawn(move || {
            let _ = stdin.write_all(&payload);
            let _ = stdin.flush();
        });
    }

    let cap = stream_cap.max(MIN_STREAM_CAPTURE_CAP);
    let (stdout_tx, stdout_rx) = mpsc::channel();
    if let Some(stdout) = child.stdout.take() {
        thread::spawn(move || {
            let _ = stdout_tx.send(BoundedStreamCapture::read_from(stdout, cap));
        });
    } else {
        let _ = stdout_tx.send(BoundedStreamCapture::default());
    }

    let (stderr_tx, stderr_rx) = mpsc::channel();
    if let Some(stderr) = child.stderr.take() {
        thread::spawn(move || {
            let _ = stderr_tx.send(BoundedStreamCapture::read_from(stderr, cap));
        });
    } else {
        let _ = stderr_tx.send(BoundedStreamCapture::default());
    }

    let deadline = started + timeout;
    let status = loop {
        if stop.load(Ordering::Relaxed) {
            terminate_child_tree(&mut child);
            return Err(ProcessError::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    terminate_child_tree(&mut child);
                    return Err(ProcessError::TimedOut(timeout));
                }
                let remaining = deadline.saturating_duration_since(now);
                thread::sleep(POLL_INTERVAL.min(remaining));
            }
            Err(err) => {
                terminate_child_tree(&mut child);
                return Err(ProcessError::Wait(format!(
                    "failed waiting on {}: {err}",
                    program.display()
                )));
            }
        }
    };

    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let stdout = stdout_rx
        .recv_timeout(READER_JOIN_GRACE)
        .unwrap_or_default();
    let stderr = stderr_rx
        .recv_timeout(READER_JOIN_GRACE)
        .unwrap_or_default();

    Ok(RawProcessOutput {
        exit_code: status.code().unwrap_or(-1),
        stdout,
        stderr,
        duration_ms,
    })
}

/// Terminate an isolated child process group cleanly (TERM -> grace -> KILL) and reap it.
pub(crate) fn terminate_child_tree(child: &mut std::process::Child) {
    // If the child has already been reaped, never signal `-pgid` (the PID may
    // have been recycled by the OS for an unrelated process group).
    if matches!(child.try_wait(), Ok(Some(_))) {
        return;
    }
    #[cfg(unix)]
    {
        let pgid = child.id();
        if pgid > 0 {
            let target = format!("-{pgid}");
            let _ = Command::new("kill")
                .args(["-s", "TERM", "--", &target])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let grace_deadline = Instant::now() + Duration::from_millis(120);
            loop {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    return;
                }
                if Instant::now() >= grace_deadline {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            let _ = Command::new("kill")
                .args(["-s", "KILL", "--", &target])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn split_combined_budget(
    stdout_bytes: usize,
    stderr_bytes: usize,
    max_bytes: usize,
) -> (usize, usize) {
    if stdout_bytes.saturating_add(stderr_bytes) <= max_bytes {
        return (stdout_bytes, stderr_bytes);
    }
    let half = max_bytes / 2;
    if stdout_bytes <= half {
        (stdout_bytes, max_bytes.saturating_sub(stdout_bytes))
    } else if stderr_bytes <= max_bytes.saturating_sub(half) {
        (max_bytes.saturating_sub(stderr_bytes), stderr_bytes)
    } else {
        (half, max_bytes.saturating_sub(half))
    }
}

pub(crate) fn finalize_cli_output(raw: RawProcessOutput, max_bytes: usize) -> CliCommandOutput {
    let (stdout_budget, stderr_budget) =
        split_combined_budget(raw.stdout.total_bytes, raw.stderr.total_bytes, max_bytes);
    let (stdout, stdout_trunc) = raw.stdout.into_truncated(stdout_budget);
    let (stderr, stderr_trunc) = raw.stderr.into_truncated(stderr_budget);
    CliCommandOutput {
        exit_code: raw.exit_code,
        stdout,
        stderr,
        truncated: stdout_trunc || stderr_trunc,
        duration_ms: raw.duration_ms,
    }
}

// ---------------------------------------------------------------------------
// LocalT3Runner
// ---------------------------------------------------------------------------

/// Local executor wrapping `t3` (`t3 thread list/start/send/show/interrupt`)
/// and `board` (resolved from configured paths, `PATH`, or standard install
/// locations) with bounded output, timeouts, and structured parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalT3Runner {
    pub t3_bin: PathBuf,
    pub board_bin: PathBuf,
    pub timeout: Duration,
    pub max_output_bytes: usize,
    pub default_cwd: Option<PathBuf>,
}

impl Default for LocalT3Runner {
    fn default() -> Self {
        Self::from_config(&CopilotConfig::default())
    }
}

impl LocalT3Runner {
    /// Create a local T3 + board runner with explicit binary paths.
    #[must_use]
    pub fn new(t3_bin: impl Into<PathBuf>, board_bin: impl Into<PathBuf>) -> Self {
        Self {
            t3_bin: t3_bin.into(),
            board_bin: board_bin.into(),
            timeout: Duration::from_secs(DEFAULT_CLI_TIMEOUT_SECS),
            max_output_bytes: DEFAULT_CLI_MAX_OUTPUT_BYTES,
            default_cwd: None,
        }
    }

    /// Construct a runner from [`CopilotConfig`], resolving `t3` and `board` via `PATH`
    /// and standard install locations when the default paths are missing.
    #[must_use]
    pub fn from_config(config: &CopilotConfig) -> Self {
        Self {
            t3_bin: resolve_default_t3(&config.t3_bin),
            board_bin: resolve_default_board(&config.board_bin),
            timeout: config.cli_timeout(),
            max_output_bytes: config.cli_max_output_bytes,
            default_cwd: None,
        }
    }

    /// Override per-command execution timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Override maximum retained stdout/stderr bytes.
    #[must_use]
    pub fn with_max_output_bytes(mut self, max_bytes: usize) -> Self {
        self.max_output_bytes = max_bytes;
        self
    }

    /// Optional default working directory for `t3` / `board` subprocesses.
    #[must_use]
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.default_cwd = Some(cwd.into());
        self
    }

    /// Interrupt a running T3 thread (`t3 thread interrupt --json <thread_id>`).
    pub fn interrupt_thread(
        &self,
        thread_id: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        <Self as ThreadRunner>::interrupt_thread(self, thread_id, host, stop)
    }

    /// Execute `t3 thread show <thread_id> --messages <n> --json` and return raw stdout.
    pub(crate) fn show_thread_raw(
        &self,
        thread_id: &str,
        messages: usize,
        stop: &AtomicBool,
    ) -> Result<String, CopilotError> {
        let thread_id = require_non_empty("thread_id", thread_id)?;
        let args = build_t3_show_args(thread_id, messages);
        self.run_t3(&args, None, stop)
    }

    fn run_t3(
        &self,
        args: &[OsString],
        stdin_data: Option<Vec<u8>>,
        stop: &AtomicBool,
    ) -> Result<String, CopilotError> {
        if self.timeout.is_zero() {
            return Err(CopilotError::Config(
                "t3 runner timeout must be greater than 0".into(),
            ));
        }
        let capture_cap = self.max_output_bytes.max(DEFAULT_T3_MAX_OUTPUT_BYTES);
        let raw = run_process(
            &self.t3_bin,
            args,
            self.default_cwd.as_deref(),
            stdin_data,
            self.timeout,
            capture_cap,
            stop,
        )
        .map_err(|err| match err {
            ProcessError::Cancelled => {
                CopilotError::Cancelled("t3 command cancelled by stop flag".into())
            }
            ProcessError::TimedOut(d) => {
                CopilotError::T3(format!("t3 command timed out after {} ms", d.as_millis()))
            }
            ProcessError::Spawn(msg) | ProcessError::Wait(msg) => CopilotError::T3(msg),
        })?;

        let (stdout, stdout_truncated) = raw.stdout.into_full_lossy_if_fits();
        let (stderr, _) = raw.stderr.into_truncated(4096);

        if raw.exit_code != 0 {
            let detail = if !stderr.trim().is_empty() {
                stderr.trim().to_string()
            } else {
                stdout.trim().chars().take(500).collect()
            };
            return Err(CopilotError::T3(format!(
                "t3 exited with code {}: {}",
                raw.exit_code, detail
            )));
        }
        if stdout_truncated {
            return Err(CopilotError::T3(format!(
                "t3 output exceeded {capture_cap} byte safety cap"
            )));
        }
        Ok(stdout)
    }
}

fn ensure_local_host(host: Option<&str>) -> Result<(), CopilotError> {
    if let Some(h) = host {
        let trimmed = h.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("local") {
            return Err(CopilotError::T3(format!(
                "LocalT3Runner only targets the local T3 server; remote host {trimmed:?} is unsupported"
            )));
        }
    }
    Ok(())
}

pub(crate) fn require_non_empty<'a>(field: &str, value: &'a str) -> Result<&'a str, CopilotError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::InvalidInput(format!(
            "{field} must not be empty"
        )));
    }
    Ok(trimmed)
}

/// Build CLI args for `t3 thread list [--project <project>] --json`.
#[must_use]
pub fn build_t3_list_args(project: Option<&str>) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("thread"),
        OsString::from("list"),
        OsString::from("--json"),
    ];
    if let Some(proj) = project.map(str::trim).filter(|s| !s.is_empty()) {
        args.push(OsString::from("--project"));
        args.push(OsString::from(proj));
    }
    args
}

/// Build CLI args for `t3 thread start [--title <topic>] --json <project> -`.
///
/// The prompt body is passed via stdin (`-`) to avoid `ARG_MAX` and flag injection.
#[must_use]
pub fn build_t3_start_args(project: &str, topic: Option<&str>) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("thread"),
        OsString::from("start"),
        OsString::from("--json"),
    ];
    if let Some(title) = topic.map(str::trim).filter(|s| !s.is_empty()) {
        args.push(OsString::from("--title"));
        args.push(OsString::from(title));
    }
    args.push(OsString::from(project));
    args.push(OsString::from("-"));
    args
}

/// Build CLI args for `t3 thread send --json <thread_id> -`.
#[must_use]
pub fn build_t3_send_args(thread_id: &str) -> Vec<OsString> {
    vec![
        OsString::from("thread"),
        OsString::from("send"),
        OsString::from("--json"),
        OsString::from(thread_id),
        OsString::from("-"),
    ]
}

/// Build CLI args for `t3 thread show --messages <N> --json <thread_id>`.
#[must_use]
pub fn build_t3_show_args(thread_id: &str, messages: usize) -> Vec<OsString> {
    vec![
        OsString::from("thread"),
        OsString::from("show"),
        OsString::from("--messages"),
        OsString::from(messages.to_string()),
        OsString::from("--json"),
        OsString::from(thread_id),
    ]
}

/// Build CLI args for `t3 thread interrupt --json <thread_id>`.
#[must_use]
pub fn build_t3_interrupt_args(thread_id: &str) -> Vec<OsString> {
    vec![
        OsString::from("thread"),
        OsString::from("interrupt"),
        OsString::from("--json"),
        OsString::from(thread_id),
    ]
}

impl ThreadRunner for LocalT3Runner {
    fn host_info(&self, host: Option<&str>, stop: &AtomicBool) -> Result<HostInfo, CopilotError> {
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "host_info cancelled by stop flag".into(),
            ));
        }
        ensure_local_host(host)?;
        Ok(HostInfo {
            kind: "t3".to_string(),
            device: Some("local".to_string()),
            available: self.t3_bin.is_file(),
            capabilities: HostCapabilities {
                supports_steer: false,
                supports_interrupt: true,
                supports_pr_link: false,
                supports_worktree_create: true,
            },
        })
    }

    fn list_threads(
        &self,
        project: Option<&str>,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<Vec<ThreadSummary>, CopilotError> {
        ensure_local_host(host)?;
        let args = build_t3_list_args(project);
        let out = self.run_t3(&args, None, stop)?;
        parse_t3_thread_list(&out)
    }

    fn start_thread(
        &self,
        project: &str,
        prompt: &str,
        host: Option<&str>,
        topic: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        ensure_local_host(host)?;
        let project = require_non_empty("project", project)?;
        let prompt = require_non_empty("prompt", prompt)?;
        let args = build_t3_start_args(project, topic);
        let out = self.run_t3(&args, Some(prompt.as_bytes().to_vec()), stop)?;
        parse_t3_thread_start(&out, project, topic)
    }

    fn send_thread(
        &self,
        thread_id: &str,
        message: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        ensure_local_host(host)?;
        let thread_id = require_non_empty("thread_id", thread_id)?;
        let message = require_non_empty("message", message)?;
        let args = build_t3_send_args(thread_id);
        let out = self.run_t3(&args, Some(message.as_bytes().to_vec()), stop)?;
        parse_t3_thread_send(&out, thread_id, message)
    }

    fn show_thread(
        &self,
        thread_id: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        ensure_local_host(host)?;
        let out = self.show_thread_raw(thread_id, DEFAULT_T3_SHOW_MESSAGES, stop)?;
        parse_t3_thread_show(&out, thread_id.trim())
    }

    fn interrupt_thread(
        &self,
        thread_id: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        ensure_local_host(host)?;
        let thread_id = require_non_empty("thread_id", thread_id)?;
        let args = build_t3_interrupt_args(thread_id);
        let out = self.run_t3(&args, None, stop)?;
        parse_t3_thread_show(&out, thread_id)
    }

    fn run_board(
        &self,
        args: &[String],
        stop: &AtomicBool,
    ) -> Result<CliCommandOutput, CopilotError> {
        run_board_cli(
            &self.board_bin,
            args,
            self.default_cwd.as_deref(),
            self.timeout,
            self.max_output_bytes,
            stop,
        )
    }
}

pub(crate) fn run_board_cli(
    board_bin: &Path,
    args: &[String],
    default_cwd: Option<&Path>,
    timeout: Duration,
    max_output_bytes: usize,
    stop: &AtomicBool,
) -> Result<CliCommandOutput, CopilotError> {
    if args.is_empty() {
        return Err(CopilotError::InvalidInput(
            "board command requires at least one argument".into(),
        ));
    }
    if timeout.is_zero() {
        return Err(CopilotError::Config(
            "board runner timeout must be greater than 0".into(),
        ));
    }
    let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
    let raw = run_process(
        board_bin,
        &os_args,
        default_cwd,
        None,
        timeout,
        max_output_bytes,
        stop,
    )
    .map_err(|err| match err {
        ProcessError::Cancelled => {
            CopilotError::Cancelled("board command cancelled by stop flag".into())
        }
        ProcessError::TimedOut(d) => CopilotError::Cli(format!(
            "board command timed out after {} ms",
            d.as_millis()
        )),
        ProcessError::Spawn(msg) | ProcessError::Wait(msg) => CopilotError::Cli(msg),
    })?;

    Ok(finalize_cli_output(raw, max_output_bytes))
}

// ---------------------------------------------------------------------------
// Pure T3 CLI output parsers (JSON + tabular/plain text fallback)
// ---------------------------------------------------------------------------

/// Parse `t3 thread list` output (either `--json` array/envelope or tabular text).
pub fn parse_t3_thread_list(raw: &str) -> Result<Vec<ThreadSummary>, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        let val = serde_json::from_str::<Value>(trimmed)
            .map_err(|err| CopilotError::T3(format!("invalid JSON from t3 thread list: {err}")))?;
        let items = match &val {
            Value::Array(arr) => Some(arr.as_slice()),
            Value::Object(map) => map
                .get("threads")
                .and_then(Value::as_array)
                .map(Vec::as_slice),
            _ => None,
        };
        if let Some(items) = items {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let raw_item = serde_json::to_string(item).unwrap_or_default();
                if let Some(summary) = parse_thread_object(item, None, None, None, &raw_item) {
                    out.push(summary);
                }
            }
            return Ok(out);
        }
        return Err(CopilotError::T3(
            "unexpected JSON structure from t3 thread list".into(),
        ));
    }

    // Tabular text fallback: `<thread_id>  <status>  <title>`
    let mut out = Vec::new();
    for line in trimmed.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("ID ") || line.starts_with("THREAD") {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(thread_id) = parts.next() else {
            continue;
        };
        let status = parts.next().unwrap_or("unknown");
        let after_id = line[thread_id.len()..].trim_start();
        let title = after_id.strip_prefix(status).unwrap_or("").trim();
        out.push(ThreadSummary {
            thread_id: thread_id.to_string(),
            status: status.to_string(),
            title: title.to_string(),
            last_message: None,
            raw_output: line.to_string(),
            host_kind: Some("t3".to_string()),
            ..ThreadSummary::default()
        });
    }
    Ok(out)
}

/// Parse `t3 thread start` output (either `--json` or plain thread-id text).
pub fn parse_t3_thread_start(
    raw: &str,
    fallback_project: &str,
    fallback_topic: Option<&str>,
) -> Result<ThreadSummary, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::T3(
            "t3 thread start returned empty output".into(),
        ));
    }
    let default_title = fallback_topic
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_project);

    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        let val = serde_json::from_str::<Value>(trimmed)
            .map_err(|err| CopilotError::T3(format!("invalid JSON from t3 thread start: {err}")))?;
        if let Some(summary) =
            parse_thread_envelope(&val, None, Some("running"), Some(default_title), trimmed)
        {
            return Ok(summary);
        }
        return Err(CopilotError::T3(
            "t3 thread start JSON response missing threadId".into(),
        ));
    }

    let first_line = trimmed.lines().next().unwrap_or("").trim();
    let thread_id = first_line
        .strip_prefix("threadId:")
        .or_else(|| first_line.strip_prefix("thread_id:"))
        .or_else(|| first_line.strip_prefix("id:"))
        .map(str::trim)
        .unwrap_or_else(|| first_line.split_whitespace().next().unwrap_or(""));
    if thread_id.is_empty() {
        return Err(CopilotError::T3(format!(
            "could not extract thread id from t3 thread start output: {first_line}"
        )));
    }
    Ok(ThreadSummary {
        thread_id: thread_id.to_string(),
        status: "running".to_string(),
        title: default_title.to_string(),
        last_message: None,
        raw_output: trimmed.to_string(),
        host_kind: Some("t3".to_string()),
        ..ThreadSummary::default()
    })
}

/// Parse `t3 thread send` output (either `--json` or plain confirmation text).
pub fn parse_t3_thread_send(
    raw: &str,
    thread_id: &str,
    sent_message: &str,
) -> Result<ThreadSummary, CopilotError> {
    let trimmed = raw.trim();
    if !trimmed.is_empty()
        && let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && let Some(mut summary) =
            parse_thread_envelope(&val, Some(thread_id), Some("running"), None, trimmed)
    {
        if summary.last_message.is_none() {
            summary.last_message = Some(sent_message.to_string());
        }
        return Ok(summary);
    }

    Ok(ThreadSummary {
        thread_id: thread_id.to_string(),
        status: "running".to_string(),
        title: String::new(),
        last_message: Some(if trimmed.is_empty() {
            sent_message.to_string()
        } else {
            trimmed.to_string()
        }),
        raw_output: trimmed.to_string(),
        host_kind: Some("t3".to_string()),
        ..ThreadSummary::default()
    })
}

/// Parse `t3 thread show` output (either `--json` `{thread, messages, error}` or plain text).
pub fn parse_t3_thread_show(
    raw: &str,
    fallback_thread_id: &str,
) -> Result<ThreadSummary, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::T3(
            "t3 thread show returned empty output".into(),
        ));
    }

    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        let val = serde_json::from_str::<Value>(trimmed)
            .map_err(|err| CopilotError::T3(format!("invalid JSON from t3 thread show: {err}")))?;
        if let Some(err_str) = val.get("error").and_then(Value::as_str)
            && !err_str.trim().is_empty()
        {
            return Err(CopilotError::T3(format!("t3 thread show error: {err_str}")));
        }
        if let Some(summary) = parse_thread_envelope(
            &val,
            Some(fallback_thread_id),
            Some("unknown"),
            None,
            trimmed,
        ) {
            return Ok(summary);
        }
        return Err(CopilotError::T3(
            "unexpected JSON structure from t3 thread show".into(),
        ));
    }

    // Plain-text fallback: look for key/value headers (`id:`, `status:`, `title:`).
    let mut thread_id = fallback_thread_id.to_string();
    let mut status = "unknown".to_string();
    let mut title = String::new();
    let mut body_lines = Vec::new();
    for line in trimmed.lines() {
        let l = line.trim();
        if let Some((k, v)) = l.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "id" | "thread" | "thread_id" | "threadid" if !v.trim().is_empty() => {
                    thread_id = v.trim().to_string();
                    continue;
                }
                "status" | "state" if !v.trim().is_empty() => {
                    status = v.trim().to_string();
                    continue;
                }
                "title" if !v.trim().is_empty() => {
                    title = v.trim().to_string();
                    continue;
                }
                _ => {}
            }
        }
        if !l.is_empty() {
            body_lines.push(l);
        }
    }
    let last_message = if body_lines.is_empty() {
        None
    } else {
        Some(body_lines.join("\n"))
    };
    Ok(ThreadSummary {
        thread_id,
        status,
        title,
        last_message,
        raw_output: trimmed.to_string(),
        host_kind: Some("t3".to_string()),
        ..ThreadSummary::default()
    })
}

fn parse_thread_envelope(
    val: &Value,
    fallback_id: Option<&str>,
    fallback_status: Option<&str>,
    fallback_title: Option<&str>,
    raw_output: &str,
) -> Option<ThreadSummary> {
    let thread_obj = val.get("thread").filter(|v| v.is_object()).unwrap_or(val);
    let mut summary = parse_thread_object(
        thread_obj,
        fallback_id,
        fallback_status,
        fallback_title,
        raw_output,
    )?;

    if summary.last_message.is_none() {
        summary.last_message =
            extract_last_message(val).or_else(|| extract_last_message(thread_obj));
    }
    Some(summary)
}

fn parse_thread_object(
    obj: &Value,
    fallback_id: Option<&str>,
    fallback_status: Option<&str>,
    fallback_title: Option<&str>,
    raw_output: &str,
) -> Option<ThreadSummary> {
    let map = obj.as_object()?;
    let thread_id = first_non_empty_str(map, &["threadId", "thread_id", "id"])
        .or(fallback_id)
        .map(ToOwned::to_owned)?;
    let status = first_non_empty_str(map, &["status", "workState", "work_state", "state"])
        .or(fallback_status)
        .unwrap_or("unknown")
        .to_string();
    let title = first_non_empty_str(map, &["title", "topic", "name"])
        .or(fallback_title)
        .unwrap_or("")
        .to_string();
    let last_message = first_non_empty_str(
        map,
        &["lastMessage", "last_message", "reply", "output", "message"],
    )
    .map(ToOwned::to_owned)
    .or_else(|| extract_last_message(obj));

    let (bounded_raw, _) = truncate_head_tail(raw_output.as_bytes(), 4096);
    Some(ThreadSummary {
        thread_id,
        status,
        title,
        last_message,
        raw_output: bounded_raw,
        host_kind: Some("t3".to_string()),
        ..ThreadSummary::default()
    })
}

pub(crate) fn first_non_empty_str<'a>(
    map: &'a serde_json::Map<String, Value>,
    keys: &[&str],
) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| map.get(*k).and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub(crate) fn extract_last_message(val: &Value) -> Option<String> {
    let messages = val.get("messages").and_then(Value::as_array)?;
    for msg in messages.iter().rev() {
        if let Some(s) = msg.as_str() {
            let t = s.trim();
            if !t.is_empty() {
                let (bounded, _) = truncate_head_tail(t.as_bytes(), 2048);
                return Some(bounded);
            }
        }
        if let Some(map) = msg.as_object()
            && let Some(text) = first_non_empty_str(map, &["text", "content", "body", "message"])
        {
            let (bounded, _) = truncate_head_tail(text.as_bytes(), 2048);
            return Some(bounded);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    #[cfg(unix)]
    fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, body).expect("write script");
        let mut perms = fs::metadata(&path).expect("script metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x script");
        path
    }

    #[test]
    fn truncate_head_tail_preserves_utf8_and_bounds_length() {
        let short = b"hello world";
        assert_eq!(
            truncate_head_tail(short, 64),
            ("hello world".to_string(), false)
        );

        let long = "HEAD-".repeat(20) + &"MIDDLE-".repeat(100) + &"-TAIL".repeat(20);
        let (out, trunc) = truncate_head_tail(long.as_bytes(), 120);
        assert!(trunc);
        assert!(out.len() <= 120);
        assert!(out.starts_with("HEAD-"));
        assert!(out.ends_with("-TAIL"));
        assert!(out.contains("truncated"));

        // Multi-byte UTF-8 boundary safety
        let emoji = "🦀".repeat(50);
        let (out_u8, trunc_u8) = truncate_head_tail(emoji.as_bytes(), 80);
        assert!(trunc_u8);
        assert!(out_u8.len() <= 80);
        assert!(out_u8.is_char_boundary(out_u8.len()));
    }

    #[test]
    fn t3_arg_builders_and_parsers_handle_json_and_text_formats() {
        // Arg builders
        assert_eq!(
            build_t3_list_args(Some("agent-desktop"))
                .iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect::<Vec<_>>(),
            vec!["thread", "list", "--json", "--project", "agent-desktop"]
        );
        assert_eq!(
            build_t3_start_args("agent-desktop", Some("Router task"))
                .iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect::<Vec<_>>(),
            vec![
                "thread",
                "start",
                "--json",
                "--title",
                "Router task",
                "agent-desktop",
                "-"
            ]
        );
        assert_eq!(
            build_t3_send_args("thread-123")
                .iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect::<Vec<_>>(),
            vec!["thread", "send", "--json", "thread-123", "-"]
        );
        assert_eq!(
            build_t3_show_args("thread-123", 5)
                .iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect::<Vec<_>>(),
            vec!["thread", "show", "--messages", "5", "--json", "thread-123"]
        );

        // Parse JSON list (matching real `t3 thread list --json` shape with placeholder values)
        let list_json = r#"[
            {"threadId":"t-001","status":"waiting","title":"Feature gap analysis"},
            {"threadId":"t-002","status":"completed","title":"Fix build script"}
        ]"#;
        let threads = parse_t3_thread_list(list_json).expect("parse list json");
        assert_eq!(threads.len(), 2);
        assert_eq!(threads[0].thread_id, "t-001");
        assert_eq!(threads[0].status, "waiting");
        assert_eq!(threads[0].title, "Feature gap analysis");
        assert_eq!(threads[1].thread_id, "t-002");

        // Parse tabular text list fallback (including thread_id containing the status substring)
        let list_text = "t-003  running      Implement router\nidle-01  idle  Fix HUD\n";
        let threads = parse_t3_thread_list(list_text).expect("parse list text");
        assert_eq!(threads.len(), 2);
        assert_eq!(threads[0].thread_id, "t-003");
        assert_eq!(threads[0].status, "running");
        assert_eq!(threads[0].title, "Implement router");
        assert_eq!(threads[1].thread_id, "idle-01");
        assert_eq!(threads[1].status, "idle");
        assert_eq!(threads[1].title, "Fix HUD");

        // Malformed/truncated JSON does not silently fall through to text parsing.
        assert!(matches!(
            parse_t3_thread_list("[{\"threadId\":\"t-1\"... [truncated"),
            Err(CopilotError::T3(_))
        ));
        assert!(matches!(
            parse_t3_thread_show("{\"thread\":{\"threadId\":\"t-1\"", "t-1"),
            Err(CopilotError::T3(_))
        ));

        // Parse JSON start
        let start_json = r#"{"threadId":"t-009","status":"running","title":"Wave 1 Track 3"}"#;
        let started = parse_t3_thread_start(start_json, "agent-desktop", Some("Wave 1 Track 3"))
            .expect("parse start json");
        assert_eq!(started.thread_id, "t-009");
        assert_eq!(started.status, "running");
        assert_eq!(started.title, "Wave 1 Track 3");

        // Parse plain-text start fallback
        let started_txt = parse_t3_thread_start("t-010\n", "agent-desktop", Some("Fallback topic"))
            .expect("parse start text");
        assert_eq!(started_txt.thread_id, "t-010");
        assert_eq!(started_txt.title, "Fallback topic");

        // Parse JSON show (matching real `t3 thread show --messages 5 --json` shape)
        let show_json = r#"{
            "thread": {
                "threadId": "t-001",
                "status": "waiting",
                "title": "Feature gap analysis"
            },
            "messages": [
                {"role": "user", "text": "Please inspect"},
                {"role": "assistant", "text": "All checks passed."}
            ],
            "error": null
        }"#;
        let shown = parse_t3_thread_show(show_json, "t-001").expect("parse show json");
        assert_eq!(shown.thread_id, "t-001");
        assert_eq!(shown.status, "waiting");
        assert_eq!(shown.title, "Feature gap analysis");
        assert_eq!(shown.last_message.as_deref(), Some("All checks passed."));

        // Parse JSON show with camelCase `workState`, snake_case `work_state`, and `mcp:<uuid>` IDs.
        let show_work_state_camel = r#"{
            "thread": {
                "threadId": "mcp:7cf0a061-1111-2222-3333-444444444444",
                "workState": "preparing",
                "title": "Camel workState"
            }
        }"#;
        let shown_camel = parse_t3_thread_show(
            show_work_state_camel,
            "mcp:7cf0a061-1111-2222-3333-444444444444",
        )
        .expect("parse camelCase workState");
        assert_eq!(
            shown_camel.thread_id,
            "mcp:7cf0a061-1111-2222-3333-444444444444"
        );
        assert_eq!(shown_camel.status, "preparing");

        let show_work_state_snake = r#"{
            "thread": {
                "threadId": "mcp:7cf0a061-1111-2222-3333-444444444444",
                "work_state": "completed",
                "title": "Snake work_state"
            }
        }"#;
        let shown_snake = parse_t3_thread_show(
            show_work_state_snake,
            "mcp:7cf0a061-1111-2222-3333-444444444444",
        )
        .expect("parse snake_case work_state");
        assert_eq!(shown_snake.status, "completed");

        // Parse plain-text show fallback
        let show_text = "threadId: t-011\nstatus: completed\ntitle: Demo\nFinished cleanly.\n";
        let shown_txt = parse_t3_thread_show(show_text, "t-011").expect("parse show text");
        assert_eq!(shown_txt.status, "completed");
        assert_eq!(shown_txt.title, "Demo");
        assert_eq!(shown_txt.last_message.as_deref(), Some("Finished cleanly."));

        // Parse send
        let send_json = r#"{"threadId":"t-001","status":"running","title":"Feature gap analysis"}"#;
        let sent = parse_t3_thread_send(send_json, "t-001", "Run tests").expect("parse send json");
        assert_eq!(sent.thread_id, "t-001");
        assert_eq!(sent.last_message.as_deref(), Some("Run tests"));
    }

    #[cfg(unix)]
    #[test]
    fn local_t3_runner_invokes_fake_t3_and_board_binaries_end_to_end() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake_t3 = write_executable_script(
            dir.path(),
            "fake-t3",
            r#"#!/bin/sh
set -eu
case "$1 $2" in
  "thread list")
    printf '%s\n' '[{"threadId":"t-100","status":"waiting","title":"Demo thread"}]'
    ;;
  "thread start")
    PROMPT=$(cat)
    printf '{"threadId":"t-101","status":"running","title":"Started","lastMessage":"%s"}\n' "$PROMPT"
    ;;
  "thread send")
    MSG=$(cat)
    printf '{"threadId":"%s","status":"running","title":"Started","lastMessage":"%s"}\n' "$4" "$MSG"
    ;;
  "thread show")
    printf '%s\n' '{"thread":{"threadId":"t-101","status":"completed","title":"Started"},"messages":[{"role":"assistant","text":"Done!"}],"error":null}'
    ;;
  *)
    echo "unexpected args: $*" >&2
    exit 2
    ;;
esac
"#,
        );
        let fake_board = write_executable_script(
            dir.path(),
            "fake-board",
            "#!/bin/sh\nprintf 'board:%s\\n' \"$*\"\n",
        );

        let runner = LocalT3Runner::new(&fake_t3, &fake_board);
        let stop = AtomicBool::new(false);

        let list = runner
            .list_threads(Some("agent-desktop"), Some("local"), &stop)
            .expect("list threads");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].thread_id, "t-100");

        let started = runner
            .start_thread(
                "agent-desktop",
                "implement router",
                None,
                Some("Router"),
                &stop,
            )
            .expect("start thread");
        assert_eq!(started.thread_id, "t-101");
        assert_eq!(started.last_message.as_deref(), Some("implement router"));

        let sent = runner
            .send_thread("t-101", "add tests", None, &stop)
            .expect("send thread");
        assert_eq!(sent.last_message.as_deref(), Some("add tests"));

        let shown = runner
            .show_thread("t-101", None, &stop)
            .expect("show thread");
        assert_eq!(shown.status, "completed");
        assert_eq!(shown.last_message.as_deref(), Some("Done!"));

        let board_out = runner
            .run_board(&["status".into(), "--json".into()], &stop)
            .expect("run board");
        assert_eq!(board_out.exit_code, 0);
        assert_eq!(board_out.stdout.trim(), "board:status --json");

        // Reject remote hosts on LocalT3Runner cleanly.
        let remote_err = runner
            .list_threads(None, Some("peer-mac"), &stop)
            .expect_err("remote host must fail");
        assert!(matches!(remote_err, CopilotError::T3(_)));
    }

    #[cfg(unix)]
    #[test]
    fn resolve_executable_prefers_existing_configured_over_path_and_candidates() {
        let dir = tempfile::tempdir().expect("tempdir");
        let configured_dir = dir.path().join("configured");
        let path_dir = dir.path().join("path-bin");
        let candidate_dir = dir.path().join("homebrew-bin");
        fs::create_dir_all(&configured_dir).expect("create configured dir");
        fs::create_dir_all(&path_dir).expect("create path dir");
        fs::create_dir_all(&candidate_dir).expect("create candidate dir");

        let configured_t3 = write_executable_script(&configured_dir, "t3", "#!/bin/sh\n");
        let _path_t3 = write_executable_script(&path_dir, "t3", "#!/bin/sh\n");
        let candidate_t3 = write_executable_script(&candidate_dir, "t3", "#!/bin/sh\n");

        let path_env = std::env::join_paths([&path_dir]).expect("join PATH");
        let resolved = crate::types::resolve_executable_with_path(
            &configured_t3,
            "t3",
            Some(path_env.as_os_str()),
            &[candidate_t3],
        );
        assert_eq!(resolved, configured_t3);

        // Existing explicit custom override (file_name != "t3") also wins as-is.
        let custom_override =
            write_executable_script(&configured_dir, "my-custom-t3", "#!/bin/sh\n");
        let resolved_custom = crate::types::resolve_executable_with_path(
            &custom_override,
            "t3",
            Some(path_env.as_os_str()),
            &[candidate_dir.join("t3")],
        );
        assert_eq!(resolved_custom, custom_override);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_executable_falls_back_to_path_then_extra_candidates_for_default_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing_default = dir.path().join(".local").join("bin").join("t3");

        // Directory named `t3` and non-executable `t3` in earlier PATH dirs must be skipped.
        let bad_dir = dir.path().join("bad-dir");
        fs::create_dir_all(bad_dir.join("t3")).expect("create dir named t3");

        let non_exec_dir = dir.path().join("non-exec");
        fs::create_dir_all(&non_exec_dir).expect("create non-exec dir");
        fs::write(non_exec_dir.join("t3"), "#!/bin/sh\n").expect("write non-exec file");

        let good_path_dir = dir.path().join("path-bin");
        fs::create_dir_all(&good_path_dir).expect("create path-bin");
        let path_t3 = write_executable_script(&good_path_dir, "t3", "#!/bin/sh\n");

        let homebrew_dir = dir.path().join("homebrew-bin");
        let t3_home_dir = dir.path().join("t3-home");
        fs::create_dir_all(&homebrew_dir).expect("create homebrew-bin");
        fs::create_dir_all(&t3_home_dir).expect("create t3-home");
        let real_t3 = write_executable_script(&t3_home_dir, "t3", "#!/bin/sh\n");
        let symlink_t3 = homebrew_dir.join("t3");
        std::os::unix::fs::symlink(&real_t3, &symlink_t3).expect("symlink t3");

        // 1. Missing default ~/.local/bin/t3 falls back to PATH first (skipping empty segments,
        //    relative entries, directories, and non-executable files).
        let mut path_os = OsString::from(":.:");
        path_os.push(
            std::env::join_paths([&bad_dir, &non_exec_dir, &good_path_dir]).expect("join PATH"),
        );
        let from_path = crate::types::resolve_executable_with_path(
            &missing_default,
            "t3",
            Some(path_os.as_os_str()),
            std::slice::from_ref(&symlink_t3),
        );
        assert_eq!(from_path, path_t3);

        // 2. When absent from PATH, falls back to extra_candidates (including symlink targets).
        let empty_path = std::env::join_paths([&bad_dir, &non_exec_dir]).expect("join PATH");
        let from_candidates = crate::types::resolve_executable_with_path(
            &missing_default,
            "t3",
            Some(empty_path.as_os_str()),
            &[dir.path().join("missing-candidate/t3"), symlink_t3.clone()],
        );
        assert_eq!(from_candidates, symlink_t3);

        // 3. When nothing exists anywhere, returns configured path so spawn errors stay clear.
        let none_found = crate::types::resolve_executable_with_path(
            &missing_default,
            "t3",
            Some(empty_path.as_os_str()),
            &[dir.path().join("also-missing/t3")],
        );
        assert_eq!(none_found, missing_default);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_executable_does_not_hijack_missing_custom_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path_dir = dir.path().join("bin");
        fs::create_dir_all(&path_dir).expect("create bin dir");
        let real_t3 = write_executable_script(&path_dir, "t3", "#!/bin/sh\n");
        let path_env = std::env::join_paths([&path_dir]).expect("join PATH");

        let custom_missing = dir.path().join("missing-custom-bin");
        let resolved = crate::types::resolve_executable_with_path(
            &custom_missing,
            "t3",
            Some(path_env.as_os_str()),
            std::slice::from_ref(&real_t3),
        );
        assert_eq!(resolved, custom_missing);

        // Also verify from_config runtime safety nets never replace explicit custom missing test
        // paths with real host binaries.
        let mut cfg = CopilotConfig::with_memory_dir(dir.path().join("mem"));
        cfg.t3_bin = dir.path().join("missing-fake-t3");
        cfg.board_bin = dir.path().join("missing-fake-board");

        let t3 = LocalT3Runner::from_config(&cfg);
        assert_eq!(t3.t3_bin, cfg.t3_bin);
        assert_eq!(t3.board_bin, cfg.board_bin);
    }
}
