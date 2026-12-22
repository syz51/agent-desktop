//! 4-rung router primitives, headless Gemini 4 Neon (`agy-run`) LLM adapter,
//! effort escalation policy, and bounded local CLI / T3 / board executors.
//!
//! All LLM invocations route strictly through `agy-run` (defaulting to
//! `~/.local/bin/agy-run` with `PATH` and standard-location fallback) with
//! Gemini 4 Neon (`gemini-4-neon`). Subprocess runners enforce strict timeouts,
//! `AtomicBool` cancellation, RAII temporary file cleanup, and bounded
//! head+tail output capture so huge command outputs never blow prompt budgets.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use uuid::Uuid;

use crate::types::{
    CliCommandOutput, CliRunner, CopilotAction, CopilotConfig, CopilotError,
    DEFAULT_CLI_MAX_OUTPUT_BYTES, DEFAULT_CLI_TIMEOUT_SECS, ExecutionRung, LlmBackend, LlmEffort,
    LlmTurnRequest, LlmTurnResponse, T3Runner, T3ThreadSummary, resolve_default_agy_run,
    resolve_default_board, resolve_default_t3,
};

/// Default model slug passed to `agy-run` (Gemini 4 Neon via Antigravity).
pub const DEFAULT_AGY_MODEL: &str = "gemini-4-neon";

/// Hard upper bound on stdout/stderr bytes captured from an `agy-run` invocation (2 MiB).
pub const DEFAULT_LLM_MAX_OUTPUT_BYTES: usize = 2 * 1024 * 1024;

/// Default number of recent messages requested from `t3 thread show`.
pub const DEFAULT_T3_SHOW_MESSAGES: usize = 5;

const POLL_INTERVAL: Duration = Duration::from_millis(15);
const READER_JOIN_GRACE: Duration = Duration::from_millis(500);
const MIN_STREAM_CAPTURE_CAP: usize = 1024;

// ---------------------------------------------------------------------------
// JSON Schema for structured LlmTurnResponse output
// ---------------------------------------------------------------------------

/// Build a concise, valid JSON Schema describing [`LlmTurnResponse`] and all
/// 13 [`CopilotAction`] variants for `agy-run --json-schema`.
#[must_use]
pub fn copilot_response_json_schema() -> Value {
    let overlay_target_schema = json!({
        "oneOf": [
            {
                "type": "object",
                "required": ["ref"],
                "properties": { "ref": { "type": "string" } },
                "additionalProperties": false
            },
            {
                "type": "object",
                "required": ["x", "y", "width", "height"],
                "properties": {
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "width": { "type": "number" },
                    "height": { "type": "number" }
                },
                "additionalProperties": false
            },
            {
                "type": "object",
                "required": ["x", "y"],
                "properties": {
                    "x": { "type": "number" },
                    "y": { "type": "number" }
                },
                "additionalProperties": false
            }
        ]
    });

    let overlay_item_schema = json!({
        "type": "object",
        "required": ["target"],
        "properties": {
            "id": { "type": "string" },
            "target": overlay_target_schema,
            "label": { "type": "string" },
            "color": { "type": "string" },
            "style": {
                "type": "string",
                "enum": ["box", "circle", "arrow", "pointer", "callout"]
            },
            "ttl_ms": { "type": "integer", "minimum": 1 },
            "dismissible": { "type": "boolean" }
        },
        "additionalProperties": false
    });

    let action_variants: Vec<Value> = vec![
        json!({
            "type": "object",
            "required": ["kind", "command"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["run_cli"] },
                "command": { "type": "string" },
                "cwd": { "type": "string" },
                "confirm": { "type": "boolean" }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "method"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["desktop_rpc"] },
                "host": { "type": "string" },
                "method": {
                    "oneOf": [
                        {
                            "type": "object",
                            "required": ["method"],
                            "additionalProperties": false,
                            "properties": {
                                "method": {
                                    "type": "string",
                                    "enum": [
                                        "status",
                                        "request_permissions",
                                        "session_end",
                                        "stop",
                                        "resume",
                                        "policy_get"
                                    ]
                                }
                            }
                        },
                        {
                            "type": "object",
                            "required": ["method", "params"],
                            "additionalProperties": false,
                            "properties": {
                                "method": {
                                    "type": "string",
                                    "enum": [
                                        "list_windows",
                                        "session_start",
                                        "snapshot",
                                        "find",
                                        "screenshot",
                                        "act",
                                        "read_text",
                                        "menu",
                                        "wait",
                                        "overlay",
                                        "policy_set",
                                        "stream"
                                    ]
                                },
                                "params": { "type": "object" }
                            }
                        }
                    ]
                }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "params"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["guide_overlay"] },
                "host": { "type": "string" },
                "params": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": overlay_item_schema
                        },
                        "clear": { "type": "boolean" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "params"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["dry_run_act"] },
                "host": { "type": "string" },
                "params": {
                    "type": "object",
                    "required": ["steps"],
                    "properties": {
                        "steps": {
                            "type": "array",
                            "items": { "type": "object" }
                        },
                        "after": {
                            "type": "string",
                            "enum": ["none", "snapshot", "screenshot", "annotated"]
                        },
                        "expect_snapshot": { "type": "string" },
                        "focus_mode": {
                            "type": "string",
                            "enum": ["auto", "background", "foreground"]
                        },
                        "release_after": { "type": "boolean" },
                        "dry_run": { "type": "boolean" }
                    }
                }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "project", "prompt"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["start_t3_thread"] },
                "project": { "type": "string" },
                "prompt": { "type": "string" },
                "host": { "type": "string" },
                "topic": { "type": "string" }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "thread_id", "message"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["send_t3_thread"] },
                "thread_id": { "type": "string" },
                "message": { "type": "string" },
                "host": { "type": "string" }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "thread_id"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["check_t3_thread"] },
                "thread_id": { "type": "string" },
                "host": { "type": "string" }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["list_t3_threads"] },
                "project": { "type": "string" },
                "host": { "type": "string" }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "args"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["board_command"] },
                "args": {
                    "type": "array",
                    "items": { "type": "string" }
                }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "rule"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["update_profile"] },
                "rule": { "type": "string" }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "slug", "content"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["save_playbook"] },
                "slug": { "type": "string" },
                "content": { "type": "string" }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "query"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["memory_search"] },
                "query": { "type": "string" },
                "app": { "type": "string" },
                "host": { "type": "string" },
                "limit": { "type": "integer", "minimum": 1 }
            }
        }),
        json!({
            "type": "object",
            "required": ["kind", "message"],
            "additionalProperties": false,
            "properties": {
                "kind": { "type": "string", "enum": ["respond"] },
                "message": { "type": "string" },
                "keep_overlays": { "type": "boolean" }
            }
        }),
    ];

    json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "LlmTurnResponse",
        "type": "object",
        "required": ["rung", "action"],
        "additionalProperties": false,
        "properties": {
            "thought": {
                "type": "string",
                "description": "Brief internal reasoning for the selected rung and action."
            },
            "rung": {
                "type": "string",
                "enum": [
                    "cli",
                    "background_ax",
                    "visual_guide",
                    "async_agent",
                    "memory",
                    "direct_reply"
                ]
            },
            "escalate_effort": {
                "type": "boolean",
                "description": "Set true only when the next step requires high-effort reasoning."
            },
            "action": {
                "oneOf": action_variants
            }
        }
    })
}

// ---------------------------------------------------------------------------
// 4-rung router helpers & effort escalation policy
// ---------------------------------------------------------------------------

/// Pure policy deciding the Gemini 4 Neon reasoning effort for each turn step.
///
/// Defaults to `default_effort` (`LlmEffort::Low`) and escalates to
/// `LlmEffort::High` (bounded by `max_effort <= High`) when:
/// - the previous model response set `escalate_effort: true`,
/// - `consecutive_failures >= 1`, or
/// - the user prompt explicitly asks for deep analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffortPolicy {
    pub default_effort: LlmEffort,
    pub max_effort: LlmEffort,
}

impl Default for EffortPolicy {
    fn default() -> Self {
        Self {
            default_effort: LlmEffort::Low,
            max_effort: LlmEffort::High,
        }
    }
}

impl EffortPolicy {
    /// Construct an [`EffortPolicy`] from [`CopilotConfig`].
    #[must_use]
    pub fn from_config(config: &CopilotConfig) -> Self {
        Self {
            default_effort: config.default_effort,
            max_effort: LlmEffort::High,
        }
    }

    /// Construct an [`EffortPolicy`] with explicit default and upper-bound efforts
    /// (always clamped to `<= LlmEffort::High`).
    #[must_use]
    pub fn new(default_effort: LlmEffort, max_effort: LlmEffort) -> Self {
        let clamped_max = max_effort.min(LlmEffort::High);
        Self {
            default_effort: default_effort.min(clamped_max),
            max_effort: clamped_max,
        }
    }

    /// Decide the effort tier for the upcoming router step.
    #[must_use]
    pub fn effort_for_step(
        &self,
        user_prompt: &str,
        prev_response: Option<&LlmTurnResponse>,
        consecutive_failures: usize,
    ) -> LlmEffort {
        let escalate = prev_response.is_some_and(|resp| resp.escalate_effort)
            || consecutive_failures >= 1
            || Self::prompt_requests_deep_analysis(user_prompt);
        let chosen = if escalate {
            LlmEffort::High
        } else {
            self.default_effort
        };
        chosen.min(self.max_effort).min(LlmEffort::High)
    }

    /// Heuristic checking whether the user explicitly asked for deep/thorough analysis.
    #[must_use]
    pub fn prompt_requests_deep_analysis(user_prompt: &str) -> bool {
        let lower = user_prompt.to_ascii_lowercase();
        const ENGLISH_CUES: &[&str] = &[
            "deep dive",
            "deep-dive",
            "deep analysis",
            "deeply analyze",
            "deeply analyse",
            "think deeply",
            "think hard",
            "thorough analysis",
            "thorough review",
            "root cause analysis",
            "root-cause analysis",
            "architectural review",
            "security audit",
            "high effort",
            "analyze carefully",
            "analyse carefully",
            "debug thoroughly",
        ];
        if ENGLISH_CUES.iter().any(|cue| lower.contains(cue)) {
            return true;
        }
        const CJK_CUES: &[&str] = &["深度分析", "深入分析", "仔细分析", "彻底排查"];
        CJK_CUES.iter().any(|cue| user_prompt.contains(cue))
    }
}

/// Canonical execution rung for a model response (anchored to the action variant
/// so a mismatched `rung` field cannot misclassify execution or audit logs).
#[must_use]
pub const fn effective_rung(response: &LlmTurnResponse) -> ExecutionRung {
    response.action.default_rung()
}

/// Returns `true` when an action should prompt for user confirmation before
/// execution — either because the model requested confirmation or because a
/// `RunCli` command matches [`is_destructive_cli_command`].
#[must_use]
pub fn action_requires_confirmation(action: &CopilotAction) -> bool {
    match action {
        CopilotAction::RunCli {
            command, confirm, ..
        } => *confirm || is_destructive_cli_command(command),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// RAII temp file guard
// ---------------------------------------------------------------------------

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn create(prefix: &str, ext: &str, contents: &[u8]) -> Result<Self, CopilotError> {
        let path =
            std::env::temp_dir().join(format!("desktop-copilot-{prefix}-{}.{ext}", Uuid::new_v4()));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            opts.mode(0o600);
        }
        let mut file = opts.open(&path).map_err(|err| {
            CopilotError::Llm(format!(
                "failed to create temp file {}: {err}",
                path.display()
            ))
        })?;
        let guard = Self { path };
        file.write_all(contents).map_err(|err| {
            CopilotError::Llm(format!(
                "failed to write temp file {}: {err}",
                guard.path.display()
            ))
        })?;
        file.flush().map_err(|err| {
            CopilotError::Llm(format!(
                "failed to flush temp file {}: {err}",
                guard.path.display()
            ))
        })?;
        Ok(guard)
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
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
struct BoundedStreamCapture {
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
                            // Seed tail from the tail of head + current chunk.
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

    fn into_truncated(mut self, max_bytes: usize) -> (String, bool) {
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

    fn into_full_lossy_if_fits(self) -> (String, bool) {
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
enum ProcessError {
    Spawn(String),
    Cancelled,
    TimedOut(Duration),
    Wait(String),
}

struct RawProcessOutput {
    exit_code: i32,
    stdout: BoundedStreamCapture,
    stderr: BoundedStreamCapture,
    duration_ms: u64,
}

fn run_process(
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
        // terminate the entire subtree (e.g. `sh` -> child or `agy-run` -> `agy`).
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

fn finalize_cli_output(raw: RawProcessOutput, max_bytes: usize) -> CliCommandOutput {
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
// AgyRunBackend (Gemini 4 Neon via agy-run)
// ---------------------------------------------------------------------------

/// Headless Gemini 4 Neon LLM adapter backed exclusively by `agy-run`
/// (resolved from configured path, `PATH`, or standard install locations).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgyRunBackend {
    pub agy_run_path: PathBuf,
    pub model: String,
    pub cwd: Option<PathBuf>,
    pub max_output_bytes: usize,
}

impl Default for AgyRunBackend {
    fn default() -> Self {
        Self::from_config(&CopilotConfig::default())
    }
}

impl AgyRunBackend {
    /// Create a backend targeting `agy_run_path` with the default `"gemini-4-neon"` model.
    #[must_use]
    pub fn new(agy_run_path: impl Into<PathBuf>) -> Self {
        Self {
            agy_run_path: agy_run_path.into(),
            model: DEFAULT_AGY_MODEL.to_string(),
            cwd: None,
            max_output_bytes: DEFAULT_LLM_MAX_OUTPUT_BYTES,
        }
    }

    /// Construct a backend from [`CopilotConfig`], resolving `agy-run` via `PATH`
    /// and standard install locations when the default path is missing.
    #[must_use]
    pub fn from_config(config: &CopilotConfig) -> Self {
        Self::new(resolve_default_agy_run(&config.agy_run_path))
    }

    /// Override the Gemini model slug (must remain a `gemini-*` model).
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Optional working directory passed when spawning `agy-run`.
    #[must_use]
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Validate that `agy_run_path` and `model` obey the Gemini-only contract.
    pub fn validate(&self) -> Result<(), CopilotError> {
        if self.agy_run_path.as_os_str().is_empty()
            || self
                .agy_run_path
                .to_str()
                .is_some_and(|s| s.trim().is_empty())
        {
            return Err(CopilotError::Config(
                "agy_run_path must not be empty".into(),
            ));
        }
        let model_trimmed = self.model.trim();
        if model_trimmed.is_empty() {
            return Err(CopilotError::Config(
                "agy-run model must not be empty".into(),
            ));
        }
        let lower = model_trimmed.to_ascii_lowercase();
        if !lower.starts_with("gemini-") {
            return Err(CopilotError::Config(format!(
                "unsupported model {model_trimmed:?}: desktop-copilot only supports Gemini models via agy-run (default {DEFAULT_AGY_MODEL:?})"
            )));
        }
        Ok(())
    }
}

/// Pure helper constructing the exact `agy-run` CLI argument list.
///
/// The dynamic prompt suffix is sent via `stdin` (no positional prompt arg) so
/// large prompts never hit OS `ARG_MAX` limits.
#[must_use]
pub fn build_agy_run_args(
    model: &str,
    effort: LlmEffort,
    system_file: Option<&Path>,
    schema_file: &Path,
    timeout_ms: u64,
    image_paths: &[PathBuf],
) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("--model"),
        OsString::from(model),
        OsString::from("--effort"),
        OsString::from(effort.as_str()),
    ];
    if let Some(sys) = system_file {
        args.push(OsString::from("--system-file"));
        args.push(sys.as_os_str().to_os_string());
    }
    let mut schema_arg = OsString::from("@");
    schema_arg.push(schema_file.as_os_str());
    args.push(OsString::from("--json-schema"));
    args.push(schema_arg);
    args.push(OsString::from("--output-format"));
    args.push(OsString::from("json"));
    args.push(OsString::from("--no-tools"));
    args.push(OsString::from("--timeout"));
    args.push(OsString::from(timeout_ms.to_string()));
    for image in image_paths {
        args.push(OsString::from("--image"));
        args.push(image.as_os_str().to_os_string());
    }
    args
}

impl LlmBackend for AgyRunBackend {
    fn complete(
        &self,
        req: &LlmTurnRequest,
        stop: &AtomicBool,
    ) -> Result<LlmTurnResponse, CopilotError> {
        self.validate()?;
        if req.timeout_ms == 0 {
            return Err(CopilotError::InvalidInput(
                "llm request timeout_ms must be greater than 0".into(),
            ));
        }
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "llm request cancelled before spawn".into(),
            ));
        }

        // Write static system prefix and JSON schema to 0600 RAII temp files
        // cleaned up automatically on every return, cancellation, or panic.
        let system_file =
            TempFileGuard::create("system", "txt", req.prompt.static_prefix.as_bytes())?;
        let schema_bytes = serde_json::to_vec(&copilot_response_json_schema()).map_err(|err| {
            CopilotError::Llm(format!("failed to serialize response schema: {err}"))
        })?;
        let schema_file = TempFileGuard::create("schema", "json", &schema_bytes)?;

        let existing_images: Vec<PathBuf> = req
            .prompt
            .image_paths
            .iter()
            .filter(|path| {
                if path.is_file() {
                    true
                } else {
                    tracing::warn!(
                        path = %path.display(),
                        "skipping missing visual frame image path for agy-run"
                    );
                    false
                }
            })
            .cloned()
            .collect();

        let args = build_agy_run_args(
            self.model.trim(),
            req.effort,
            Some(system_file.path()),
            schema_file.path(),
            req.timeout_ms,
            &existing_images,
        );

        let raw = run_process(
            &self.agy_run_path,
            &args,
            self.cwd.as_deref(),
            Some(req.prompt.dynamic_suffix.as_bytes().to_vec()),
            Duration::from_millis(req.timeout_ms),
            self.max_output_bytes,
            stop,
        )
        .map_err(|err| match err {
            ProcessError::Cancelled => {
                CopilotError::Cancelled("agy-run invocation cancelled by stop flag".into())
            }
            ProcessError::TimedOut(d) => {
                CopilotError::Llm(format!("agy-run timed out after {} ms", d.as_millis()))
            }
            ProcessError::Spawn(msg) | ProcessError::Wait(msg) => CopilotError::Llm(msg),
        })?;

        let (stdout, stdout_truncated) = raw.stdout.into_full_lossy_if_fits();
        let (stderr, _) = raw.stderr.into_truncated(4096);

        if raw.exit_code != 0 {
            let detail = if !stderr.trim().is_empty() {
                stderr.trim().to_string()
            } else {
                stdout.trim().chars().take(500).collect()
            };
            return Err(CopilotError::Llm(format!(
                "agy-run exited with code {}: {}",
                raw.exit_code, detail
            )));
        }
        if stdout_truncated {
            return Err(CopilotError::Llm(format!(
                "agy-run output exceeded {} byte safety cap",
                self.max_output_bytes
            )));
        }

        parse_agy_run_response(&stdout)
    }
}

/// Parse stdout from `agy-run --output-format json` into an [`LlmTurnResponse`].
///
/// Accepts:
/// - `agy-run` JSON envelopes (`{ "is_error": false, "structured_output": ... }`),
/// - `{ "result": ... }` or `{ "text": ... }` wrappers (object or JSON string),
/// - direct [`LlmTurnResponse`] JSON objects,
/// - accidental markdown code fences or surrounding prose around a JSON object.
pub fn parse_agy_run_response(raw_stdout: &str) -> Result<LlmTurnResponse, CopilotError> {
    let trimmed = raw_stdout.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::Llm("agy-run returned empty stdout".into()));
    }

    let top_value = parse_json_value_flexible(trimmed)?;
    if let Some(obj) = top_value.as_object() {
        if obj.get("is_error").and_then(Value::as_bool) == Some(true) {
            let detail = obj
                .get("error")
                .or_else(|| obj.get("result"))
                .or_else(|| obj.get("text"))
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            return Err(CopilotError::Llm(format!(
                "agy-run reported error: {detail}"
            )));
        }

        // 1. Direct LlmTurnResponse (has "rung" and "action").
        if obj.contains_key("action") && obj.contains_key("rung") {
            return serde_json::from_value(top_value)
                .map_err(|err| CopilotError::Llm(format!("invalid LlmTurnResponse JSON: {err}")));
        }

        // 2. Wrapped envelope fields in priority order.
        for key in ["structured_output", "result", "text"] {
            if let Some(inner) = obj.get(key)
                && !inner.is_null()
            {
                return decode_turn_response_value(inner);
            }
        }
    }

    serde_json::from_value(top_value)
        .map_err(|err| CopilotError::Llm(format!("failed to decode agy-run response: {err}")))
}

fn decode_turn_response_value(val: &Value) -> Result<LlmTurnResponse, CopilotError> {
    match val {
        Value::String(s) => {
            let inner = parse_json_value_flexible(s)?;
            serde_json::from_value(inner).map_err(|err| {
                CopilotError::Llm(format!(
                    "invalid LlmTurnResponse inside string payload: {err}"
                ))
            })
        }
        other => serde_json::from_value(other.clone())
            .map_err(|err| CopilotError::Llm(format!("invalid LlmTurnResponse object: {err}"))),
    }
}

fn parse_json_value_flexible(input: &str) -> Result<Value, CopilotError> {
    let trimmed = input.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Ok(v);
    }
    if let Some(unfenced) = strip_markdown_code_fence(trimmed)
        && let Ok(v) = serde_json::from_str::<Value>(unfenced)
    {
        return Ok(v);
    }
    if let Some(extracted) = extract_balanced_json_object(trimmed)
        && let Ok(v) = serde_json::from_str::<Value>(extracted)
    {
        return Ok(v);
    }
    let preview: String = trimmed.chars().take(240).collect();
    Err(CopilotError::Llm(format!(
        "could not parse JSON from agy-run output: {preview}"
    )))
}

fn strip_markdown_code_fence(s: &str) -> Option<&str> {
    let start_fence = s.find("```")?;
    let after_fence = &s[start_fence + 3..];
    let body_start_rel = after_fence.find('\n')? + 1;
    let body_and_rest = &after_fence[body_start_rel..];
    let end_fence = body_and_rest.rfind("```")?;
    Some(body_and_rest[..end_fence].trim())
}

fn extract_balanced_json_object(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut start_idx: Option<usize> = None;
    let mut last_valid: Option<&str> = None;

    for (idx, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' if depth > 0 => in_string = true,
            b'{' => {
                if depth == 0 {
                    start_idx = Some(idx);
                }
                depth += 1;
            }
            b'}' if depth > 0 => {
                depth -= 1;
                if depth == 0
                    && let Some(start) = start_idx.take()
                {
                    let slice = &s[start..=idx];
                    if serde_json::from_str::<Value>(slice).is_ok() {
                        last_valid = Some(slice);
                    }
                }
            }
            _ => {}
        }
    }
    last_valid
}

// ---------------------------------------------------------------------------
// Destructive CLI heuristic & LocalCliRunner (Rung 1)
// ---------------------------------------------------------------------------

/// Pure heuristic flagging clearly destructive shell commands so the copilot
/// engine can require confirmation even when the model forgot `confirm: true`.
///
/// Inspects every shell pipeline/list segment (skipping leading `sudo`/`env`/
/// env assignments and descending into `sh -c` / `bash -c` / `zsh -c`).
#[must_use]
pub fn is_destructive_cli_command(cmd: &str) -> bool {
    for segment in split_shell_segments(cmd) {
        let tokens = tokenize_shell_segment(&segment);
        if is_destructive_tokens(&tokens) {
            return true;
        }
    }
    false
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut cur = String::new();
    let mut chars = cmd.chars().peekable();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    while let Some(ch) = chars.next() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            cur.push(ch);
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
                cur.push(ch);
                continue;
            }
            if ch == '"' {
                in_double = false;
                cur.push(ch);
                continue;
            }
            // Extract command substitutions executed inside double quotes (`"$(...)"`, `` "`...`" ``).
            if ch == '$' && chars.peek() == Some(&'(') {
                chars.next();
                let mut inner = String::new();
                let mut paren_depth = 1usize;
                for c in chars.by_ref() {
                    if c == '(' {
                        paren_depth += 1;
                        inner.push(c);
                    } else if c == ')' {
                        paren_depth -= 1;
                        if paren_depth == 0 {
                            break;
                        }
                        inner.push(c);
                    } else {
                        inner.push(c);
                    }
                }
                segments.extend(split_shell_segments(&inner));
                continue;
            }
            if ch == '`' {
                let mut inner = String::new();
                for c in chars.by_ref() {
                    if c == '`' {
                        break;
                    }
                    inner.push(c);
                }
                segments.extend(split_shell_segments(&inner));
                continue;
            }
            cur.push(ch);
            continue;
        }

        match ch {
            '\\' => {
                escaped = true;
                cur.push(ch);
            }
            '\'' => {
                in_single = true;
                cur.push(ch);
            }
            '"' => {
                in_double = true;
                cur.push(ch);
            }
            '$' if chars.peek() == Some(&'(') => {
                chars.next();
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            ';' | '\n' | '(' | ')' | '{' | '}' | '`' => {
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            '&' => {
                if chars.peek() == Some(&'&') {
                    chars.next();
                }
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            '|' => {
                if chars.peek() == Some(&'|') {
                    chars.next();
                }
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        segments.push(cur);
    }
    segments
}

fn tokenize_shell_segment(segment: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut has_token = false;

    for ch in segment.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            has_token = true;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            has_token = true;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            } else {
                cur.push(ch);
            }
            has_token = true;
            continue;
        }

        match ch {
            '\\' => {
                escaped = true;
                has_token = true;
            }
            '\'' => {
                in_single = true;
                has_token = true;
            }
            '"' => {
                in_double = true;
                has_token = true;
            }
            c if c.is_whitespace() => {
                if has_token {
                    tokens.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            c => {
                cur.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        tokens.push(cur);
    }
    tokens
}

fn is_env_assignment(token: &str) -> bool {
    let Some((key, _)) = token.split_once('=') else {
        return false;
    };
    !key.is_empty()
        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !key.starts_with(|c: char| c.is_ascii_digit())
}

fn strip_command_wrappers(tokens: &[String]) -> &[String] {
    let mut idx = 0;
    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if is_env_assignment(tok)
            || matches!(
                tok,
                "if" | "then" | "elif" | "else" | "do" | "fi" | "done" | "!"
            )
        {
            idx += 1;
            continue;
        }
        let bin = command_basename(tok);
        match bin {
            "sudo" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let flag = tokens[idx].as_str();
                    idx += 1;
                    // Flags that consume a separate argument.
                    if matches!(flag, "-u" | "-g" | "-C" | "-h" | "-p" | "-r" | "-t" | "-T")
                        && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "env" => {
                idx += 1;
                while idx < tokens.len()
                    && (tokens[idx].starts_with('-') || is_env_assignment(&tokens[idx]))
                {
                    let flag = tokens[idx].as_str();
                    idx += 1;
                    if matches!(flag, "-u" | "-C" | "-S") && idx < tokens.len() {
                        idx += 1;
                    }
                }
            }
            "xargs" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let flag = tokens[idx].as_str();
                    idx += 1;
                    if flag == "--" {
                        break;
                    }
                    if matches!(
                        flag,
                        "-n" | "-L" | "-I" | "-J" | "-P" | "-s" | "-E" | "-d" | "-a" | "-R"
                    ) && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "command" | "nohup" | "time" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    idx += 1;
                }
            }
            "nice" => {
                idx += 1;
                if idx < tokens.len() && tokens[idx] == "-n" {
                    idx += 2;
                }
            }
            _ => break,
        }
    }
    &tokens[idx.min(tokens.len())..]
}

fn command_basename(token: &str) -> &str {
    token.rsplit('/').next().unwrap_or(token)
}

fn is_destructive_tokens(raw_tokens: &[String]) -> bool {
    let tokens = strip_command_wrappers(raw_tokens);
    let Some((first, rest)) = tokens.split_first() else {
        return false;
    };
    let bin = command_basename(first).to_ascii_lowercase();

    // Recurse into nested shell invocations (`sh -c "..."`, `sh -c -- "..."`, `bash -lc "..."`).
    if matches!(bin.as_str(), "sh" | "bash" | "zsh" | "dash") {
        for (i, arg) in rest.iter().enumerate() {
            if arg == "--" {
                break;
            }
            if arg == "-c" || (arg.starts_with('-') && !arg.starts_with("--") && arg.contains('c'))
            {
                let mut cmd_idx = i + 1;
                if rest.get(cmd_idx).map(String::as_str) == Some("--") {
                    cmd_idx += 1;
                }
                if let Some(inner) = rest.get(cmd_idx)
                    && is_destructive_cli_command(inner)
                {
                    return true;
                }
            }
        }
        return false;
    }

    // `rm` with both recursive and force flags (`rm -rf`, `rm -fr`, `rm -R -f`, `rm --recursive --force`).
    if bin == "rm" {
        let mut recursive = false;
        let mut force = false;
        for arg in rest {
            if arg == "--" {
                break;
            }
            if arg == "--recursive" {
                recursive = true;
            } else if arg == "--force" {
                force = true;
            } else if arg.starts_with('-') && !arg.starts_with("--") {
                for ch in arg.chars().skip(1) {
                    if ch == 'r' || ch == 'R' {
                        recursive = true;
                    } else if ch == 'f' {
                        force = true;
                    }
                }
            }
        }
        return recursive && force;
    }

    // `git` destructive subcommands (handles global flags like `git -C <path> ...`).
    if bin == "git" {
        let mut i = 0;
        while i < rest.len() && rest[i].starts_with('-') {
            let flag = rest[i].as_str();
            i += 1;
            if matches!(flag, "-C" | "-c" | "--git-dir" | "--work-tree") && i < rest.len() {
                i += 1;
            }
        }
        let Some(subcmd) = rest.get(i).map(|s| s.to_ascii_lowercase()) else {
            return false;
        };
        let sub_args = &rest[i + 1..];
        match subcmd.as_str() {
            "push" => {
                return sub_args.iter().any(|a| {
                    a == "--force"
                        || a == "--mirror"
                        || (a.starts_with('-')
                            && !a.starts_with("--")
                            && a.chars().skip(1).any(|c| c == 'f'))
                });
            }
            "reset" => {
                return sub_args.iter().any(|a| a == "--hard");
            }
            "clean" => {
                let mut force = false;
                let mut dirs_or_ignored = false;
                for arg in sub_args {
                    if arg == "--force" {
                        force = true;
                    } else if arg.starts_with('-') && !arg.starts_with("--") {
                        for ch in arg.chars().skip(1) {
                            if ch == 'f' {
                                force = true;
                            } else if matches!(ch, 'd' | 'x' | 'X') {
                                dirs_or_ignored = true;
                            }
                        }
                    }
                }
                return force && dirs_or_ignored;
            }
            _ => return false,
        }
    }

    // Filesystem formatting / raw block writes.
    if bin == "mkfs" || bin.starts_with("mkfs.") || bin.starts_with("newfs_") {
        return true;
    }
    if bin == "dd" {
        return rest
            .iter()
            .any(|a| a.starts_with("if=") || a.starts_with("of=/dev/"));
    }

    // Machine power state changes.
    if matches!(bin.as_str(), "shutdown" | "reboot" | "halt" | "poweroff") {
        return true;
    }

    // macOS launchd service removal.
    if bin == "launchctl" {
        return rest
            .first()
            .is_some_and(|sub| matches!(sub.to_ascii_lowercase().as_str(), "remove" | "bootout"));
    }

    // macOS disk erasure.
    if bin == "diskutil" {
        return rest.first().is_some_and(|sub| {
            matches!(
                sub.to_ascii_lowercase().as_str(),
                "erasedisk" | "erasevolume" | "zeroDisk" | "zerodisk"
            )
        });
    }

    false
}

/// Safe local Rung 1 shell runner executing `/bin/sh -c <command>` with strict
/// timeout, `AtomicBool` cancellation, and bounded head+tail output capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalCliRunner {
    pub shell: PathBuf,
}

impl Default for LocalCliRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalCliRunner {
    /// Create a local CLI runner using `/bin/sh`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shell: PathBuf::from("/bin/sh"),
        }
    }

    /// Construct from [`CopilotConfig`] (symmetry helper).
    #[must_use]
    pub fn from_config(_config: &CopilotConfig) -> Self {
        Self::new()
    }

    /// Override the shell binary (useful for testing or platform customization).
    #[must_use]
    pub fn with_shell(mut self, shell: impl Into<PathBuf>) -> Self {
        self.shell = shell.into();
        self
    }
}

impl CliRunner for LocalCliRunner {
    fn run(
        &self,
        command: &str,
        cwd: Option<&str>,
        timeout: Duration,
        max_bytes: usize,
        stop: &AtomicBool,
    ) -> Result<CliCommandOutput, CopilotError> {
        if command.trim().is_empty() {
            return Err(CopilotError::InvalidInput(
                "cli command must not be empty".into(),
            ));
        }
        if timeout.is_zero() {
            return Err(CopilotError::InvalidInput(
                "cli timeout must be greater than 0".into(),
            ));
        }
        let cwd_path = match cwd {
            Some(dir) => {
                let trimmed = dir.trim();
                if trimmed.is_empty() {
                    return Err(CopilotError::InvalidInput(
                        "cli cwd must not be empty when provided".into(),
                    ));
                }
                Some(PathBuf::from(trimmed))
            }
            None => None,
        };

        let args = vec![OsString::from("-c"), OsString::from(command)];
        let raw = run_process(
            &self.shell,
            &args,
            cwd_path.as_deref(),
            None,
            timeout,
            max_bytes,
            stop,
        )
        .map_err(|err| match err {
            ProcessError::Cancelled => {
                CopilotError::Cancelled("cli command cancelled by stop flag".into())
            }
            ProcessError::TimedOut(d) => {
                CopilotError::Cli(format!("cli command timed out after {} ms", d.as_millis()))
            }
            ProcessError::Spawn(msg) | ProcessError::Wait(msg) => CopilotError::Cli(msg),
        })?;

        Ok(finalize_cli_output(raw, max_bytes))
    }
}

// ---------------------------------------------------------------------------
// LocalT3Runner (Rung 4 Async T3 Code & agent-board CLI executor)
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
    ) -> Result<T3ThreadSummary, CopilotError> {
        ensure_local_host(host)?;
        let thread_id = require_non_empty("thread_id", thread_id)?;
        let args = build_t3_interrupt_args(thread_id);
        let out = self.run_t3(&args, None, stop)?;
        parse_t3_thread_show(&out, thread_id)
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
        let capture_cap = self.max_output_bytes.max(DEFAULT_LLM_MAX_OUTPUT_BYTES);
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

fn require_non_empty<'a>(field: &str, value: &'a str) -> Result<&'a str, CopilotError> {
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

impl T3Runner for LocalT3Runner {
    fn list_threads(
        &self,
        project: Option<&str>,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<Vec<T3ThreadSummary>, CopilotError> {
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
    ) -> Result<T3ThreadSummary, CopilotError> {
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
    ) -> Result<T3ThreadSummary, CopilotError> {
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
    ) -> Result<T3ThreadSummary, CopilotError> {
        ensure_local_host(host)?;
        let thread_id = require_non_empty("thread_id", thread_id)?;
        let args = build_t3_show_args(thread_id, DEFAULT_T3_SHOW_MESSAGES);
        let out = self.run_t3(&args, None, stop)?;
        parse_t3_thread_show(&out, thread_id)
    }

    fn run_board(
        &self,
        args: &[String],
        stop: &AtomicBool,
    ) -> Result<CliCommandOutput, CopilotError> {
        if args.is_empty() {
            return Err(CopilotError::InvalidInput(
                "board command requires at least one argument".into(),
            ));
        }
        if self.timeout.is_zero() {
            return Err(CopilotError::Config(
                "board runner timeout must be greater than 0".into(),
            ));
        }
        let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
        let raw = run_process(
            &self.board_bin,
            &os_args,
            self.default_cwd.as_deref(),
            None,
            self.timeout,
            self.max_output_bytes,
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

        Ok(finalize_cli_output(raw, self.max_output_bytes))
    }
}

// ---------------------------------------------------------------------------
// Pure T3 CLI output parsers (JSON + tabular/plain text fallback)
// ---------------------------------------------------------------------------

/// Parse `t3 thread list` output (either `--json` array/envelope or tabular text).
pub fn parse_t3_thread_list(raw: &str) -> Result<Vec<T3ThreadSummary>, CopilotError> {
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
        out.push(T3ThreadSummary {
            thread_id: thread_id.to_string(),
            status: status.to_string(),
            title: title.to_string(),
            last_message: None,
            raw_output: line.to_string(),
        });
    }
    Ok(out)
}

/// Parse `t3 thread start` output (either `--json` or plain thread-id text).
pub fn parse_t3_thread_start(
    raw: &str,
    fallback_project: &str,
    fallback_topic: Option<&str>,
) -> Result<T3ThreadSummary, CopilotError> {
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
    Ok(T3ThreadSummary {
        thread_id: thread_id.to_string(),
        status: "running".to_string(),
        title: default_title.to_string(),
        last_message: None,
        raw_output: trimmed.to_string(),
    })
}

/// Parse `t3 thread send` output (either `--json` or plain confirmation text).
pub fn parse_t3_thread_send(
    raw: &str,
    thread_id: &str,
    sent_message: &str,
) -> Result<T3ThreadSummary, CopilotError> {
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

    Ok(T3ThreadSummary {
        thread_id: thread_id.to_string(),
        status: "running".to_string(),
        title: String::new(),
        last_message: Some(if trimmed.is_empty() {
            sent_message.to_string()
        } else {
            trimmed.to_string()
        }),
        raw_output: trimmed.to_string(),
    })
}

/// Parse `t3 thread show` output (either `--json` `{thread, messages, error}` or plain text).
pub fn parse_t3_thread_show(
    raw: &str,
    fallback_thread_id: &str,
) -> Result<T3ThreadSummary, CopilotError> {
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
    Ok(T3ThreadSummary {
        thread_id,
        status,
        title,
        last_message,
        raw_output: trimmed.to_string(),
    })
}

fn parse_thread_envelope(
    val: &Value,
    fallback_id: Option<&str>,
    fallback_status: Option<&str>,
    fallback_title: Option<&str>,
    raw_output: &str,
) -> Option<T3ThreadSummary> {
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
) -> Option<T3ThreadSummary> {
    let map = obj.as_object()?;
    let thread_id = first_non_empty_str(map, &["threadId", "thread_id", "id"])
        .or(fallback_id)
        .map(ToOwned::to_owned)?;
    let status = first_non_empty_str(map, &["status", "state"])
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
    Some(T3ThreadSummary {
        thread_id,
        status,
        title,
        last_message,
        raw_output: bounded_raw,
    })
}

fn first_non_empty_str<'a>(
    map: &'a serde_json::Map<String, Value>,
    keys: &[&str],
) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| map.get(*k).and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn extract_last_message(val: &Value) -> Option<String> {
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
    use std::sync::{Arc, Mutex};

    use desktop_proto::{
        ActParams, ActionStep, OverlayItem, OverlayParams, OverlayTarget, RpcMethod,
        SnapshotParams, Target,
    };

    use super::*;
    use crate::types::{SlidingPrompt, TokenBudgetEstimate};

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
    fn copilot_response_json_schema_covers_all_rungs_and_13_actions() {
        let schema = copilot_response_json_schema();
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], false);

        let rungs: Vec<&str> = schema["properties"]["rung"]["enum"]
            .as_array()
            .expect("rung enum")
            .iter()
            .map(|v| v.as_str().expect("string"))
            .collect();
        assert_eq!(
            rungs,
            vec![
                "cli",
                "background_ax",
                "visual_guide",
                "async_agent",
                "memory",
                "direct_reply"
            ]
        );

        let variants = schema["properties"]["action"]["oneOf"]
            .as_array()
            .expect("action oneOf array");
        assert_eq!(variants.len(), 13);

        let kinds: Vec<&str> = variants
            .iter()
            .map(|v| {
                v["properties"]["kind"]["enum"][0]
                    .as_str()
                    .expect("variant kind")
            })
            .collect();
        for expected in [
            "run_cli",
            "desktop_rpc",
            "guide_overlay",
            "dry_run_act",
            "start_t3_thread",
            "send_t3_thread",
            "check_t3_thread",
            "list_t3_threads",
            "board_command",
            "update_profile",
            "save_playbook",
            "memory_search",
            "respond",
        ] {
            assert!(
                kinds.contains(&expected),
                "schema missing CopilotAction variant {expected}"
            );
        }

        // Verify desktop_rpc method schema splits unit vs parameterized RpcMethod variants.
        let desktop_rpc = variants
            .iter()
            .find(|v| v["properties"]["kind"]["enum"][0] == "desktop_rpc")
            .expect("desktop_rpc variant");
        let method_branches = desktop_rpc["properties"]["method"]["oneOf"]
            .as_array()
            .expect("desktop_rpc.method oneOf");
        assert_eq!(method_branches.len(), 2);
        assert_eq!(method_branches[0]["required"], json!(["method"]));
        assert_eq!(method_branches[1]["required"], json!(["method", "params"]));

        // Verify matching unit and parameterized RpcMethod serde shapes.
        let unit_ok: LlmTurnResponse = serde_json::from_value(json!({
            "rung": "background_ax",
            "action": { "kind": "desktop_rpc", "method": { "method": "status" } }
        }))
        .expect("unit RpcMethod without params deserializes");
        assert_eq!(effective_rung(&unit_ok), ExecutionRung::BackgroundAx);
        assert!(
            serde_json::from_value::<LlmTurnResponse>(json!({
                "rung": "background_ax",
                "action": { "kind": "desktop_rpc", "method": { "method": "status", "params": {} } }
            }))
            .is_err(),
            "unit RpcMethod with params must fail serde"
        );
        let param_ok: LlmTurnResponse = serde_json::from_value(json!({
            "rung": "background_ax",
            "action": { "kind": "desktop_rpc", "method": { "method": "snapshot", "params": {} } }
        }))
        .expect("parameterized RpcMethod with params deserializes");
        assert_eq!(effective_rung(&param_ok), ExecutionRung::BackgroundAx);
    }

    #[test]
    fn build_agy_run_args_includes_all_required_flags_and_images() {
        let sys = Path::new("/tmp/sys-prefix.txt");
        let schema = Path::new("/tmp/response-schema.json");
        let images = vec![
            PathBuf::from("/tmp/frame-1.png"),
            PathBuf::from("/tmp/frame-2.jpg"),
        ];
        let args: Vec<String> = build_agy_run_args(
            DEFAULT_AGY_MODEL,
            LlmEffort::High,
            Some(sys),
            schema,
            45_000,
            &images,
        )
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();

        assert_eq!(
            args,
            vec![
                "--model",
                "gemini-4-neon",
                "--effort",
                "high",
                "--system-file",
                "/tmp/sys-prefix.txt",
                "--json-schema",
                "@/tmp/response-schema.json",
                "--output-format",
                "json",
                "--no-tools",
                "--timeout",
                "45000",
                "--image",
                "/tmp/frame-1.png",
                "--image",
                "/tmp/frame-2.jpg",
            ]
        );
    }

    #[test]
    fn agy_run_backend_rejects_non_gemini_models() {
        let ok = AgyRunBackend::default();
        assert_eq!(ok.model, "gemini-4-neon");
        ok.validate().expect("default gemini model valid");

        for bad_model in ["", "   ", "claude-3-7-sonnet", "gpt-5", "codex-mini"] {
            let backend = AgyRunBackend::new("/usr/bin/true").with_model(bad_model);
            assert!(
                matches!(backend.validate(), Err(CopilotError::Config(_))),
                "expected non-gemini model {bad_model:?} to be rejected"
            );
        }
    }

    #[test]
    fn parse_agy_run_response_handles_all_wrapper_formats_and_fences() {
        // 1. agy-run structured_output envelope
        let wrapped = r#"{
            "is_error": false,
            "text": "ignored when structured_output present",
            "structured_output": {
                "thought": "Run git status",
                "rung": "cli",
                "escalate_effort": false,
                "action": { "kind": "run_cli", "command": "git status -sb", "confirm": false }
            }
        }"#;
        let parsed = parse_agy_run_response(wrapped).expect("parse structured_output");
        assert_eq!(parsed.rung, ExecutionRung::Cli);
        assert_eq!(effective_rung(&parsed), ExecutionRung::Cli);
        assert!(matches!(
            parsed.action,
            CopilotAction::RunCli { ref command, .. } if command == "git status -sb"
        ));

        // 2. result string with markdown code fences
        let fenced_result = json!({
            "result": "```json\n{\"thought\":\"answer directly\",\"rung\":\"direct_reply\",\"escalate_effort\":true,\"action\":{\"kind\":\"respond\",\"message\":\"Done.\",\"keep_overlays\":false}}\n```"
        })
        .to_string();
        let parsed = parse_agy_run_response(&fenced_result).expect("parse fenced result");
        assert!(parsed.escalate_effort);
        assert!(matches!(
            parsed.action,
            CopilotAction::Respond { ref message, .. } if message == "Done."
        ));

        // 3. text string with surrounding prose
        let prose_text = json!({
            "text": "Sure, here is the JSON:\n{\"rung\":\"memory\",\"action\":{\"kind\":\"memory_search\",\"query\":\"overlay\"}}"
        })
        .to_string();
        let parsed = parse_agy_run_response(&prose_text).expect("parse prose text");
        assert_eq!(parsed.rung, ExecutionRung::Memory);
        assert!(matches!(
            parsed.action,
            CopilotAction::MemorySearch { ref query, .. } if query == "overlay"
        ));

        // 4. direct JSON LlmTurnResponse
        let direct = r#"{"rung":"direct_reply","action":{"kind":"respond","message":"Direct"}}"#;
        let parsed = parse_agy_run_response(direct).expect("parse direct json");
        assert_eq!(parsed.rung, ExecutionRung::DirectReply);

        // 5. prose with an unpaired double quote before the JSON object still parses cleanly.
        let unpaired_quote = "Detected 27\" display:\n{\"rung\":\"direct_reply\",\"action\":{\"kind\":\"respond\",\"message\":\"ok\"}}";
        let parsed =
            parse_agy_run_response(unpaired_quote).expect("parse prose with unpaired quote");
        assert_eq!(parsed.rung, ExecutionRung::DirectReply);
        assert!(matches!(
            parsed.action,
            CopilotAction::Respond { ref message, .. } if message == "ok"
        ));

        // 6. is_error envelope surfaces CopilotError::Llm
        let err_payload = r#"{"is_error":true,"error":"quota exceeded"}"#;
        let err = parse_agy_run_response(err_payload).expect_err("is_error should fail");
        assert!(matches!(err, CopilotError::Llm(msg) if msg.contains("quota exceeded")));
    }

    #[cfg(unix)]
    #[test]
    fn agy_run_backend_executes_fake_cli_passes_stdin_and_cleans_up_temp_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let args_log = dir.path().join("captured_args.txt");
        let stdin_log = dir.path().join("captured_stdin.txt");
        let sys_copy = dir.path().join("captured_system.txt");
        let paths_log = dir.path().join("captured_temp_paths.txt");
        let existing_img = dir.path().join("frame1.png");
        fs::write(&existing_img, b"fake-png-bytes").expect("write dummy image");
        let missing_img = dir.path().join("missing.png");

        let script = format!(
            r#"#!/bin/sh
set -eu
printf '%s\n' "$@" > "{args_log}"
cat > "{stdin_log}"
SYS_FILE=""
SCHEMA_FILE=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --system-file) SYS_FILE="$2"; shift 2 ;;
    --json-schema) SCHEMA_FILE="${{2#@}}"; shift 2 ;;
    *) shift ;;
  esac
done
cp "$SYS_FILE" "{sys_copy}"
printf '%s\n%s\n' "$SYS_FILE" "$SCHEMA_FILE" > "{paths_log}"
printf '%s\n' '{{"is_error":false,"structured_output":{{"thought":"ok","rung":"direct_reply","escalate_effort":false,"action":{{"kind":"respond","message":"hello from fake agy","keep_overlays":false}}}}}}'
"#,
            args_log = args_log.display(),
            stdin_log = stdin_log.display(),
            sys_copy = sys_copy.display(),
            paths_log = paths_log.display(),
        );
        let fake_agy = write_executable_script(dir.path(), "fake-agy-run", &script);

        let backend = AgyRunBackend::new(&fake_agy);
        let req = LlmTurnRequest {
            prompt: SlidingPrompt {
                static_prefix: "STATIC_SYSTEM_PREFIX".into(),
                dynamic_suffix: "DYNAMIC_USER_PROMPT_PAYLOAD".into(),
                image_paths: vec![existing_img.clone(), missing_img.clone()],
                budget: TokenBudgetEstimate::default(),
            },
            effort: LlmEffort::Medium,
            timeout_ms: 5_000,
        };
        let stop = AtomicBool::new(false);
        let resp = backend.complete(&req, &stop).expect("fake agy succeeds");
        assert!(matches!(
            resp.action,
            CopilotAction::Respond { ref message, .. } if message == "hello from fake agy"
        ));

        // Verify stdin prompt and system file content.
        assert_eq!(
            fs::read_to_string(&stdin_log).expect("read stdin log"),
            "DYNAMIC_USER_PROMPT_PAYLOAD"
        );
        assert_eq!(
            fs::read_to_string(&sys_copy).expect("read system copy"),
            "STATIC_SYSTEM_PREFIX"
        );

        // Verify only the existing image was forwarded, not the missing one.
        let captured_args = fs::read_to_string(&args_log).expect("read args log");
        assert!(captured_args.contains("--model\ngemini-4-neon"));
        assert!(captured_args.contains("--effort\nmedium"));
        assert!(captured_args.contains("--no-tools"));
        assert!(captured_args.contains(&existing_img.display().to_string()));
        assert!(!captured_args.contains(&missing_img.display().to_string()));

        // Verify RAII temp files (system + schema) were deleted after complete() returned.
        let temp_paths = fs::read_to_string(&paths_log).expect("read temp paths");
        let lines: Vec<&str> = temp_paths.lines().collect();
        assert_eq!(lines.len(), 2);
        for tmp_path in lines {
            assert!(
                !Path::new(tmp_path).exists(),
                "temp file {tmp_path} should have been cleaned up on drop"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn agy_run_backend_cancels_on_stop_flag_and_cleans_up_temp_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths_log = dir.path().join("cancel_paths.txt");
        let script = format!(
            r#"#!/bin/sh
SYS_FILE=""
SCHEMA_FILE=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --system-file) SYS_FILE="$2"; shift 2 ;;
    --json-schema) SCHEMA_FILE="${{2#@}}"; shift 2 ;;
    *) shift ;;
  esac
done
printf '%s\n%s\n' "$SYS_FILE" "$SCHEMA_FILE" > "{paths_log}"
exec sleep 30
"#,
            paths_log = paths_log.display(),
        );
        let fake_agy = write_executable_script(dir.path(), "slow-agy-run", &script);
        let backend = AgyRunBackend::new(&fake_agy);
        let req = LlmTurnRequest {
            prompt: SlidingPrompt {
                static_prefix: "prefix".into(),
                dynamic_suffix: "prompt".into(),
                image_paths: vec![],
                budget: TokenBudgetEstimate::default(),
            },
            effort: LlmEffort::Low,
            timeout_ms: 10_000,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_trigger = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            stop_trigger.store(true, Ordering::Relaxed);
        });

        let started = Instant::now();
        let err = backend
            .complete(&req, &stop)
            .expect_err("stop flag should cancel agy-run");
        handle.join().expect("join stop trigger");
        assert!(matches!(err, CopilotError::Cancelled(_)));
        assert!(started.elapsed() < Duration::from_secs(3));

        if let Ok(paths) = fs::read_to_string(&paths_log) {
            for tmp_path in paths.lines() {
                assert!(
                    !Path::new(tmp_path).exists(),
                    "temp file {tmp_path} leaked after cancellation"
                );
            }
        }
    }

    #[test]
    fn effort_policy_defaults_low_and_escalates_cleanly() {
        let policy = EffortPolicy::from_config(&CopilotConfig::default());
        assert_eq!(policy.default_effort, LlmEffort::Low);
        assert_eq!(policy.max_effort, LlmEffort::High);

        // Routine prompt on step 0 stays Low.
        assert_eq!(
            policy.effort_for_step("check git status", None, 0),
            LlmEffort::Low
        );

        // Previous response requesting escalation moves to High.
        let prev_escalate = LlmTurnResponse {
            thought: None,
            rung: ExecutionRung::Cli,
            escalate_effort: true,
            action: CopilotAction::RunCli {
                command: "cargo test".into(),
                cwd: None,
                confirm: false,
            },
        };
        assert_eq!(
            policy.effort_for_step("check git status", Some(&prev_escalate), 0),
            LlmEffort::High
        );

        // Any consecutive failure >= 1 escalates to High and stays bounded.
        assert_eq!(
            policy.effort_for_step("click Save", None, 1),
            LlmEffort::High
        );
        assert_eq!(
            policy.effort_for_step("click Save", Some(&prev_escalate), 5),
            LlmEffort::High
        );

        // Explicit deep analysis request escalates to High on step 0.
        assert_eq!(
            policy.effort_for_step("Please do a deep analysis of this crash", None, 0),
            LlmEffort::High
        );
        assert_eq!(
            policy.effort_for_step("请深度分析一下这个死锁", None, 0),
            LlmEffort::High
        );

        // Bounded by max_effort when configured lower.
        let capped = EffortPolicy::new(LlmEffort::Low, LlmEffort::Medium);
        assert_eq!(
            capped.effort_for_step("deep dive into logs", None, 2),
            LlmEffort::Medium
        );
    }

    #[test]
    fn truncate_head_tail_preserves_bounds_and_utf8_boundaries() {
        let small = b"hello world";
        let (out, trunc) = truncate_head_tail(small, 64);
        assert!(!trunc);
        assert_eq!(out, "hello world");

        // Exact fit does not truncate.
        let (out, trunc) = truncate_head_tail(small, small.len());
        assert!(!trunc);
        assert_eq!(out, "hello world");

        // Zero budget returns empty string with truncated=true for non-empty input.
        let (out, trunc) = truncate_head_tail(small, 0);
        assert!(trunc);
        assert!(out.is_empty());

        // Large ASCII input keeps both head and tail within max_bytes.
        let mut big = String::new();
        big.push_str("HEAD_SENTINEL_");
        for _ in 0..5000 {
            big.push('x');
        }
        big.push_str("_TAIL_SENTINEL");
        let (out, trunc) = truncate_head_tail(big.as_bytes(), 200);
        assert!(trunc);
        assert!(out.len() <= 200, "len {} exceeded 200", out.len());
        assert!(out.starts_with("HEAD_SENTINEL_"));
        assert!(out.ends_with("_TAIL_SENTINEL"));
        assert!(out.contains("truncated"));

        // Multi-byte UTF-8 never panics, exceeds max_bytes, or injects spurious U+FFFD.
        let utf8 = "你好世界🚀".repeat(200);
        for limit in [0, 1, 2, 3, 5, 16, 40, 63, 80, 150] {
            let (out, trunc) = truncate_head_tail(utf8.as_bytes(), limit);
            assert!(trunc);
            assert!(
                out.len() <= limit,
                "utf8 output len {} exceeded limit {limit}",
                out.len()
            );
            assert!(
                !out.contains('\u{FFFD}'),
                "valid utf8 truncated at limit {limit} injected spurious U+FFFD: {out:?}"
            );
        }

        // Invalid UTF-8 whose lossy expansion exceeds max_bytes still obeys max_bytes strictly.
        let invalid = b"\xff\xfe\xfd";
        let (out, trunc) = truncate_head_tail(invalid, 4);
        assert!(trunc);
        assert!(
            out.len() <= 4,
            "invalid utf8 expansion {} exceeded max_bytes 4",
            out.len()
        );
    }

    #[test]
    fn is_destructive_cli_command_flags_risky_patterns_without_false_positives() {
        for risky in [
            "rm -rf /tmp/build",
            "rm -fr ./dist",
            "rm -R -f old_dir",
            "rm --recursive --force data/",
            "sudo rm -rf /var/tmp/x",
            "cd /tmp && rm -rf foo",
            "git push --force origin main",
            "git push -f",
            "git -C /tmp/repo push origin feat --force",
            "git reset --hard HEAD~1",
            "git -C . reset --hard",
            "git clean -fdx",
            "mkfs.ext4 /dev/sdb1",
            "sudo mkfs -t ext4 /dev/sdb1",
            "dd if=/dev/zero of=/tmp/disk.img bs=1M count=1",
            "shutdown -h now",
            "sudo reboot",
            "launchctl remove com.example.agent",
            "sh -c 'rm -rf /tmp/nested'",
            "sh -c -- 'rm -rf /tmp/data'",
            "if [ -d dist ]; then rm -rf dist; fi",
            "(rm -rf /tmp/data)",
            "{ rm -rf /tmp/data; }",
            "echo $(rm -rf /tmp/data)",
            "echo \"$(rm -rf /tmp/data)\"",
            "find . -name '*.tmp' | xargs rm -rf",
            "find . -name '*.tmp' | xargs -0 -n 1 rm -rf",
            "git push -fu origin main",
        ] {
            assert!(
                is_destructive_cli_command(risky),
                "expected destructive heuristic to flag: {risky}"
            );
        }

        for safe in [
            "git status -sb",
            "git push origin feat/copilot-router",
            "git reset --soft HEAD~1",
            "cargo test --workspace",
            "ls -la",
            "rm notes.txt",
            "grep -rn \"shutdown\" src/",
            "rg \"rm -rf\" docs/",
            "launchctl list",
            "echo \"git reset --hard\"",
        ] {
            assert!(
                !is_destructive_cli_command(safe),
                "unexpected false positive on safe command: {safe}"
            );
        }

        assert!(action_requires_confirmation(&CopilotAction::RunCli {
            command: "rm -rf /tmp/demo".into(),
            cwd: None,
            confirm: false,
        }));
        assert!(action_requires_confirmation(&CopilotAction::RunCli {
            command: "echo ok".into(),
            cwd: None,
            confirm: true,
        }));
        assert!(!action_requires_confirmation(&CopilotAction::RunCli {
            command: "git status".into(),
            cwd: None,
            confirm: false,
        }));
    }

    #[cfg(unix)]
    #[test]
    fn local_cli_runner_bounds_output_enforces_timeout_and_honors_stop() {
        let runner = LocalCliRunner::new();
        let stop = AtomicBool::new(false);

        // Basic stdout + stderr + exit code + cwd.
        let dir = tempfile::tempdir().expect("tempdir");
        let out = runner
            .run(
                "pwd && echo err_msg >&2",
                Some(dir.path().to_str().expect("utf8 path")),
                Duration::from_secs(5),
                4096,
                &stop,
            )
            .expect("basic cli run");
        assert_eq!(out.exit_code, 0);
        assert!(!out.truncated);
        assert!(out.stderr.contains("err_msg"));

        // Non-zero exit code returns Ok(CliCommandOutput) with exit_code preserved.
        let nonzero = runner
            .run(
                "echo nope; exit 7",
                None,
                Duration::from_secs(5),
                4096,
                &stop,
            )
            .expect("nonzero exit is Ok");
        assert_eq!(nonzero.exit_code, 7);
        assert!(nonzero.stdout.contains("nope"));

        // Huge output is bounded to <= max_bytes with head & tail retained.
        let huge = runner
            .run(
                "printf 'START_'; head -c 50000 /dev/zero | tr '\\0' 'A'; printf '_END'",
                None,
                Duration::from_secs(5),
                512,
                &stop,
            )
            .expect("huge output bounded");
        assert!(huge.truncated);
        assert!(huge.stdout.len() + huge.stderr.len() <= 512);
        assert!(huge.stdout.starts_with("START_"));
        assert!(huge.stdout.ends_with("_END"));

        // Timeout terminates cleanly without hanging.
        let started = Instant::now();
        let err = runner
            .run(
                "exec sleep 30",
                None,
                Duration::from_millis(100),
                1024,
                &stop,
            )
            .expect_err("should time out");
        assert!(matches!(err, CopilotError::Cli(msg) if msg.contains("timed out")));
        assert!(started.elapsed() < Duration::from_secs(3));

        // Stop flag cancels cleanly and kills non-exec grandchild process trees too.
        let child_pid_file = dir.path().join("grandchild.pid");
        let stop_arc = Arc::new(AtomicBool::new(false));
        let stop_trigger = Arc::clone(&stop_arc);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            stop_trigger.store(true, Ordering::Relaxed);
        });
        let cmd = format!(
            "sleep 30 & echo $! > \"{}\"; wait",
            child_pid_file.display()
        );
        let err = runner
            .run(&cmd, None, Duration::from_secs(10), 1024, &stop_arc)
            .expect_err("should cancel");
        handle.join().expect("join");
        assert!(matches!(err, CopilotError::Cancelled(_)));
        if let Ok(pid_str) = fs::read_to_string(&child_pid_file) {
            let pid_trimmed = pid_str.trim();
            if !pid_trimmed.is_empty() {
                let alive = Command::new("kill")
                    .args(["-0", pid_trimmed])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                assert!(
                    !alive,
                    "grandchild pid {pid_trimmed} should have been terminated on cancellation"
                );
            }
        }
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

        // Also verify public resolve_executable and from_config runtime safety nets never
        // replace explicit custom missing test paths with real host binaries.
        let mut cfg = CopilotConfig::with_memory_dir(dir.path().join("mem"));
        cfg.agy_run_path = dir.path().join("missing-fake-agy-run");
        cfg.t3_bin = dir.path().join("missing-fake-t3");
        cfg.board_bin = dir.path().join("missing-fake-board");

        let llm = AgyRunBackend::from_config(&cfg);
        let t3 = LocalT3Runner::from_config(&cfg);
        assert_eq!(llm.agy_run_path, cfg.agy_run_path);
        assert_eq!(t3.t3_bin, cfg.t3_bin);
        assert_eq!(t3.board_bin, cfg.board_bin);

        // Public resolve_executable falls back to extra_candidates for a synthetic binary name
        // not present in the host's PATH.
        let synthetic_name = "agent-desktop-unit-test-only-bin";
        let synthetic_default = dir.path().join(".local").join("bin").join(synthetic_name);
        let synthetic_candidate = write_executable_script(&path_dir, synthetic_name, "#!/bin/sh\n");
        let resolved_public = crate::types::resolve_executable(
            &synthetic_default,
            synthetic_name,
            std::slice::from_ref(&synthetic_candidate),
        );
        assert_eq!(resolved_public, synthetic_candidate);
    }

    // -----------------------------------------------------------------------
    // 4-rung dispatch & escalation tests with mocks
    // -----------------------------------------------------------------------

    struct MockLlmBackend {
        responses: Mutex<VecDeque<Result<LlmTurnResponse, CopilotError>>>,
        observed_efforts: Mutex<Vec<LlmEffort>>,
    }

    impl MockLlmBackend {
        fn new(responses: Vec<Result<LlmTurnResponse, CopilotError>>) -> Self {
            Self {
                responses: Mutex::new(responses.into()),
                observed_efforts: Mutex::new(Vec::new()),
            }
        }
    }

    impl LlmBackend for MockLlmBackend {
        fn complete(
            &self,
            req: &LlmTurnRequest,
            stop: &AtomicBool,
        ) -> Result<LlmTurnResponse, CopilotError> {
            if stop.load(Ordering::Relaxed) {
                return Err(CopilotError::Cancelled("stopped".into()));
            }
            self.observed_efforts
                .lock()
                .expect("efforts lock")
                .push(req.effort);
            self.responses
                .lock()
                .expect("responses lock")
                .pop_front()
                .unwrap_or_else(|| Err(CopilotError::Llm("mock queue exhausted".into())))
        }
    }

    struct MockCliRunner {
        outputs: Mutex<VecDeque<Result<CliCommandOutput, CopilotError>>>,
    }

    impl CliRunner for MockCliRunner {
        fn run(
            &self,
            _command: &str,
            _cwd: Option<&str>,
            _timeout: Duration,
            _max_bytes: usize,
            _stop: &AtomicBool,
        ) -> Result<CliCommandOutput, CopilotError> {
            self.outputs
                .lock()
                .expect("cli outputs lock")
                .pop_front()
                .unwrap_or_else(|| Err(CopilotError::Cli("mock cli exhausted".into())))
        }
    }

    struct MockT3Runner;

    impl T3Runner for MockT3Runner {
        fn list_threads(
            &self,
            _project: Option<&str>,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<Vec<T3ThreadSummary>, CopilotError> {
            Ok(vec![T3ThreadSummary {
                thread_id: "t-mock-1".into(),
                status: "waiting".into(),
                title: "Mock".into(),
                last_message: None,
                raw_output: String::new(),
            }])
        }

        fn start_thread(
            &self,
            project: &str,
            _prompt: &str,
            _host: Option<&str>,
            topic: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            Ok(T3ThreadSummary {
                thread_id: "t-mock-2".into(),
                status: "running".into(),
                title: topic.unwrap_or(project).to_string(),
                last_message: None,
                raw_output: String::new(),
            })
        }

        fn send_thread(
            &self,
            thread_id: &str,
            message: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            Ok(T3ThreadSummary {
                thread_id: thread_id.into(),
                status: "running".into(),
                title: "Mock".into(),
                last_message: Some(message.into()),
                raw_output: String::new(),
            })
        }

        fn show_thread(
            &self,
            thread_id: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            Ok(T3ThreadSummary {
                thread_id: thread_id.into(),
                status: "completed".into(),
                title: "Mock".into(),
                last_message: Some("Mock done".into()),
                raw_output: String::new(),
            })
        }

        fn run_board(
            &self,
            args: &[String],
            _stop: &AtomicBool,
        ) -> Result<CliCommandOutput, CopilotError> {
            Ok(CliCommandOutput {
                exit_code: 0,
                stdout: args.join(" "),
                stderr: String::new(),
                truncated: false,
                duration_ms: 1,
            })
        }
    }

    #[test]
    fn four_rung_mock_loop_exercises_all_rungs_escalation_and_error_propagation() {
        let llm = MockLlmBackend::new(vec![
            // Step 1 (Rung 1 CLI) — fails, triggering High effort on Step 2.
            Ok(LlmTurnResponse {
                thought: Some("Check workspace".into()),
                rung: ExecutionRung::Cli,
                escalate_effort: false,
                action: CopilotAction::RunCli {
                    command: "git status -sb".into(),
                    cwd: None,
                    confirm: false,
                },
            }),
            // Step 2 (Rung 2 BackgroundAx) — runs at High due to prior failure.
            Ok(LlmTurnResponse {
                thought: Some("Inspect active window".into()),
                rung: ExecutionRung::BackgroundAx,
                escalate_effort: false,
                action: CopilotAction::DesktopRpc {
                    host: Some("local".into()),
                    method: RpcMethod::Snapshot(SnapshotParams::default()),
                },
            }),
            // Step 3 (Rung 3 VisualGuide) — requests explicit escalation.
            Ok(LlmTurnResponse {
                thought: Some("Point out export button".into()),
                rung: ExecutionRung::VisualGuide,
                escalate_effort: true,
                action: CopilotAction::GuideOverlay {
                    host: None,
                    params: OverlayParams {
                        items: vec![OverlayItem {
                            id: Some("hint-1".into()),
                            target: OverlayTarget::Ref {
                                ref_id: "@e2".into(),
                            },
                            label: Some("Click Export".into()),
                            color: None,
                            style: Default::default(),
                            ttl_ms: Some(5_000),
                            dismissible: true,
                        }],
                        clear: false,
                    },
                },
            }),
            // Step 4 (Rung 4 AsyncAgent) — runs at High because Step 3 set escalate_effort=true.
            Ok(LlmTurnResponse {
                thought: Some("Delegate long refactor".into()),
                rung: ExecutionRung::AsyncAgent,
                escalate_effort: false,
                action: CopilotAction::StartT3Thread {
                    project: "agent-desktop".into(),
                    prompt: "Refactor overlay renderer".into(),
                    host: None,
                    topic: Some("overlay-refactor".into()),
                },
            }),
            // Step 5 (VisualGuide DryRunAct)
            Ok(LlmTurnResponse {
                thought: Some("Preview click".into()),
                rung: ExecutionRung::VisualGuide,
                escalate_effort: false,
                action: CopilotAction::DryRunAct {
                    host: None,
                    params: ActParams {
                        steps: vec![ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e2".into(),
                            },
                            button: Default::default(),
                            count: 1,
                            modifiers: vec![],
                            mode: Default::default(),
                            confirm: false,
                        }],
                        dry_run: true,
                        ..ActParams::default()
                    },
                },
            }),
            // Step 6 (DirectReply)
            Ok(LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::DirectReply,
                escalate_effort: false,
                action: CopilotAction::Respond {
                    message: "All four rungs exercised.".into(),
                    keep_overlays: true,
                },
            }),
        ]);

        let cli = MockCliRunner {
            outputs: Mutex::new(VecDeque::from([Err(CopilotError::Cli(
                "transient cli failure".into(),
            ))])),
        };
        let t3 = MockT3Runner;
        let policy = EffortPolicy::default();
        let stop = AtomicBool::new(false);

        let mut prev: Option<LlmTurnResponse> = None;
        let mut consecutive_failures = 0usize;
        let mut rungs_seen = Vec::new();
        let mut final_reply = None;

        for _ in 0..6 {
            let effort =
                policy.effort_for_step("help with export", prev.as_ref(), consecutive_failures);
            let req = LlmTurnRequest {
                prompt: SlidingPrompt::default(),
                effort,
                timeout_ms: 5_000,
            };
            let resp = llm.complete(&req, &stop).expect("mock llm step");
            let rung = effective_rung(&resp);
            rungs_seen.push(rung);

            match &resp.action {
                CopilotAction::RunCli { command, cwd, .. } => {
                    match cli.run(command, cwd.as_deref(), Duration::from_secs(5), 4096, &stop) {
                        Ok(_) => consecutive_failures = 0,
                        Err(CopilotError::Cli(_)) => consecutive_failures += 1,
                        Err(other) => panic!("unexpected cli error: {other:?}"),
                    }
                }
                CopilotAction::StartT3Thread {
                    project,
                    prompt,
                    host,
                    topic,
                } => {
                    let started = t3
                        .start_thread(project, prompt, host.as_deref(), topic.as_deref(), &stop)
                        .expect("mock t3 start");
                    assert_eq!(started.thread_id, "t-mock-2");
                    consecutive_failures = 0;
                }
                CopilotAction::Respond { message, .. } => {
                    final_reply = Some(message.clone());
                    break;
                }
                _ => {
                    consecutive_failures = 0;
                }
            }
            prev = Some(resp);
        }

        assert_eq!(final_reply.as_deref(), Some("All four rungs exercised."));
        assert_eq!(
            rungs_seen,
            vec![
                ExecutionRung::Cli,
                ExecutionRung::BackgroundAx,
                ExecutionRung::VisualGuide,
                ExecutionRung::AsyncAgent,
                ExecutionRung::VisualGuide,
                ExecutionRung::DirectReply,
            ]
        );
        let efforts = llm.observed_efforts.lock().expect("efforts").clone();
        assert_eq!(
            efforts,
            vec![
                LlmEffort::Low,  // step 1: routine start
                LlmEffort::High, // step 2: escalated after step 1 failure
                LlmEffort::Low,  // step 3: back to low after step 2 succeeded
                LlmEffort::High, // step 4: escalated because step 3 set escalate_effort=true
                LlmEffort::Low,  // step 5: back to low
                LlmEffort::Low,  // step 6: direct reply
            ]
        );
    }
}
