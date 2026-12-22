//! Warm persistent `agy --input-format stream-json --output-format stream-json`
//! session engine for Tier 2 `desktop-copilot`.
//!
//! Guarantees:
//! - **Zero idle token burn & lazy spawn:** [`AgyStreamSession::new`] spawns no
//!   child process. The warm `agy` process is spawned lazily on the first
//!   [`AgyStreamSession::send_turn`] call and stays parked blocked on `stdin`
//!   between turns (0 tokens, 0% CPU, instant follow-up turns with server-side
//!   KV cache hits).
//! - **Native setup inheritance:** `agy` runs without `--no-tools`, inheriting
//!   `~/.gemini/config/GEMINI.md`, repo `AGENTS.md`, skills, and configured MCP
//!   servers (`desktop`, `board`, `gemini-notebook`).
//! - **Real-time streaming progress & true token usage:** parses `agy` NDJSON
//!   `init`, `step_update`, and `result` frames into typed [`StreamTurnEvent`]
//!   callbacks, tracking both cumulative session totals and live single-step
//!   `context_tokens` (`input_tokens + cache_read_tokens`).
//! - **Deterministic lifecycle & leak-free cancellation:** supports injectable
//!   [`Clock`] for idle auto-reset, live `context_tokens` auto-reset, hot model
//!   and effort switching, `AtomicBool` hard stop with Unix process-group
//!   termination, and RAII cleanup on future cancellation or [`Drop`].

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::fmt;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use desktop_core::Clock;
use desktop_proto::sanitize_text;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver};
use tokio::sync::oneshot;

use crate::memory::MemoryStore;
use crate::t3_runner::{run_blocking_aware, terminate_child_tree};
use crate::types::{
    CopilotConfig, CopilotError, EpisodicRecord, ExecutionRung, LlmEffort, MemoryBundle,
    RuntimeIdentity, display_model_name, resolve_default_agy, validate_gemini_model,
};

/// Default scoped permissions passed to official `agy` via `--settings` when
/// [`CopilotConfig::unsafe_skip_permissions`] is `false` (the default).
///
/// Keeps `--mode auto` and the OS terminal sandbox intact while allowing the
/// `desktop`, `board`, and `gemini-notebook` MCP tools plus `t3` CLI calls.
pub const DEFAULT_AGY_PERMISSIONS_SETTINGS: &str = r#"{"permissions":{"allow":["mcp(desktop/*)","mcp(board/*)","mcp(gemini-notebook/*)","command(t3)"]}}"#;

/// Default timeout for a single streaming turn (5 minutes).
pub const DEFAULT_STREAM_TURN_TIMEOUT_MS: u64 = 300_000;

/// Polling cadence for checking `stop: &AtomicBool` and turn deadlines while waiting on stdout.
const STOP_POLL_INTERVAL: Duration = Duration::from_millis(25);

/// Maximum bytes retained from the child's stderr tail for error diagnostics.
const MAX_STDERR_TAIL_BYTES: usize = 16_384;

/// Maximum character length of a formatted 1-line tool detail summary.
const MAX_TOOL_DETAIL_CHARS: usize = 72;

/// Maximum characters included in recorded episodic prompt/reply snippets.
const MAX_EPISODE_SNIPPET_CHARS: usize = 160;

/// Maximum characters for a `DeskState` action log summary.
const MAX_ACTION_SUMMARY_CHARS: usize = 140;

/// Optional callback invoked in real time as [`StreamTurnEvent`]s arrive.
pub type StreamEventCallback = Arc<dyn Fn(StreamTurnEvent) + Send + Sync>;

/// Live token usage and context window telemetry for a warm `agy` session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionUsage {
    /// Cumulative input tokens billed across turns in this warm session.
    pub input_tokens: u64,
    /// Cumulative output tokens emitted across turns in this warm session.
    pub output_tokens: u64,
    /// Cumulative thinking tokens across turns in this warm session.
    pub thinking_tokens: u64,
    /// Cumulative cache-read tokens across turns in this warm session.
    pub cache_read_tokens: u64,
    /// Cumulative total tokens reported across turns in this warm session.
    pub total_tokens: u64,
    /// Latest step's live context window occupancy (`input_tokens + cache_read_tokens`).
    pub context_tokens: u64,
    /// Number of completed turns in this warm session.
    pub turn_count: usize,
}

/// Typed live streaming events emitted during [`AgyStreamSession::send_turn`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StreamTurnEvent {
    Phase(String),
    Init {
        conversation_id: String,
        model: String,
        tool_count: usize,
    },
    ToolStart {
        step_index: usize,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    ToolDone {
        step_index: usize,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_secs: Option<f64>,
        failed: bool,
    },
    TextDelta(String),
    Usage(SessionUsage),
    TurnDone {
        reply: String,
        usage: SessionUsage,
        duration_secs: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        conversation_id: Option<String>,
    },
    Error(String),
}

/// Per-turn execution options passed to [`AgyStreamSession::send_turn`].
#[derive(Clone, Default)]
pub struct StreamTurnOptions {
    /// Target desktop host alias (`None` falls back to `config.default_host`).
    pub host: Option<String>,
    /// Focused application name (used for `[desktop-context]` and lazy playbook lookup).
    pub focused_app: Option<String>,
    /// Focused application bundle identifier (used for lazy playbook lookup).
    pub focused_bundle_id: Option<String>,
    /// Focused window title (used for `[desktop-context]`).
    pub focused_window: Option<String>,
    /// Focused window numeric ID (used for `[desktop-context]` so tools can target it directly).
    pub focused_window_id: Option<u32>,
    /// Grounded runtime machine/fleet identity injected into the Turn 1 preamble.
    pub runtime_identity: Option<RuntimeIdentity>,
    /// Working directory for spawning a fresh `agy` process (`None` falls back to `$HOME` then `current_dir`).
    pub cwd: Option<PathBuf>,
    /// Per-turn timeout in milliseconds (`None` uses [`DEFAULT_STREAM_TURN_TIMEOUT_MS`]).
    pub timeout_ms: Option<u64>,
    /// Optional live progress event callback.
    pub on_event: Option<StreamEventCallback>,
}

impl fmt::Debug for StreamTurnOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamTurnOptions")
            .field("host", &self.host)
            .field("focused_app", &self.focused_app)
            .field("focused_bundle_id", &self.focused_bundle_id)
            .field("focused_window", &self.focused_window)
            .field("focused_window_id", &self.focused_window_id)
            .field("runtime_identity", &self.runtime_identity)
            .field("cwd", &self.cwd)
            .field("timeout_ms", &self.timeout_ms)
            .field("has_on_event", &self.on_event.is_some())
            .finish()
    }
}

/// Final summary returned after [`AgyStreamSession::send_turn`] succeeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamTurnOutcome {
    pub reply: String,
    pub model: String,
    pub effort: LlmEffort,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
    pub usage: SessionUsage,
    pub duration_secs: f64,
    #[serde(default)]
    pub tools_used: Vec<String>,
    /// `true` when this turn spawned a fresh `agy` process (first turn or after reset).
    pub session_restarted: bool,
}

// ---------------------------------------------------------------------------
// CLI argument builder & formatting helpers
// ---------------------------------------------------------------------------

/// Build the exact CLI argument list for spawning a warm `agy` streaming process.
///
/// By default (`unsafe_skip_permissions == false`), launches official `agy` with
/// `--mode auto --disable-slash-commands --settings <DEFAULT_AGY_PERMISSIONS_SETTINGS>`
/// so the OS terminal sandbox remains intact, plus `--add-dir <memory_dir>` when
/// provided so Copilot can read/update its own memory files without bypassing the
/// sandbox. Only passes `--dangerously-skip-permissions` when the caller explicitly
/// opts in.
#[must_use]
pub fn build_agy_stream_args(
    model: &str,
    effort: LlmEffort,
    unsafe_skip_permissions: bool,
    memory_dir: Option<&Path>,
) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("--input-format"),
        OsString::from("stream-json"),
        OsString::from("--output-format"),
        OsString::from("stream-json"),
        OsString::from("--model"),
        OsString::from(model),
        OsString::from("--effort"),
        OsString::from(effort.as_str()),
        OsString::from("--mode"),
        OsString::from("auto"),
        OsString::from("--disable-slash-commands"),
    ];
    if let Some(dir) = memory_dir
        && !dir.as_os_str().is_empty()
    {
        args.push(OsString::from("--add-dir"));
        args.push(dir.as_os_str().to_os_string());
    }
    if unsafe_skip_permissions {
        args.push(OsString::from("--dangerously-skip-permissions"));
    } else {
        args.push(OsString::from("--settings"));
        args.push(OsString::from(DEFAULT_AGY_PERMISSIONS_SETTINGS));
    }
    args
}

/// Format a crisp single-line tool activity status for HUD/CLI display.
///
/// Examples:
/// - In progress: `"⠋ run_command: git status -sb"`
/// - Succeeded: `"✓ run_command: git status -sb (0.3s)"`
/// - Failed: `"✗ run_command: git status -sb (1.2s)"`
#[must_use]
pub fn format_tool_activity_line(
    name: &str,
    detail: Option<&str>,
    done: bool,
    failed: bool,
    duration_secs: Option<f64>,
) -> String {
    let icon = if !done {
        "⠋"
    } else if failed {
        "✗"
    } else {
        "✓"
    };
    let clean_name = sanitize_single_line(name);
    let display_name = if clean_name.is_empty() {
        "tool"
    } else {
        clean_name.as_str()
    };

    let mut line = format!("{icon} {display_name}");
    if let Some(raw_detail) = detail {
        let clean_detail = truncate_chars(&sanitize_single_line(raw_detail), MAX_TOOL_DETAIL_CHARS);
        if !clean_detail.is_empty() {
            let _ = write!(line, ": {clean_detail}");
        }
    }
    if done
        && let Some(secs) = duration_secs
        && secs.is_finite()
        && secs >= 0.0
    {
        let _ = write!(line, " ({secs:.1}s)");
    }
    line
}

fn short_model_phase_name(model: &str) -> String {
    let display = display_model_name(model);
    display
        .split(" (")
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&display)
        .to_string()
}

/// Build the compact 1-line `[desktop-context]` header prepended to every turn
/// when focused-window information is available (zero vision tokens).
#[must_use]
pub(crate) fn build_desktop_context_header(
    host: &str,
    focused_app: Option<&str>,
    focused_window: Option<&str>,
    focused_window_id: Option<u32>,
) -> Option<String> {
    const MAX_HOST_CHARS: usize = 64;
    const MAX_APP_CHARS: usize = 64;
    const MAX_WINDOW_CHARS: usize = 160;

    let app = focused_app
        .map(|s| sanitize_text(s, MAX_APP_CHARS))
        .filter(|s| !s.is_empty());
    let window = focused_window
        .map(|s| sanitize_text(s, MAX_WINDOW_CHARS))
        .filter(|s| !s.is_empty());
    if app.is_none() && window.is_none() && focused_window_id.is_none() {
        return None;
    }

    let clean_host = sanitize_text(host, MAX_HOST_CHARS);
    let host_part = if clean_host.is_empty() {
        "local"
    } else {
        clean_host.as_str()
    };

    let mut out = format!("[desktop-context] host={host_part}");
    if let Some(app_name) = app {
        let _ = write!(out, " app={app_name}");
    }
    if let Some(wid) = focused_window_id {
        let _ = write!(out, " w={wid}");
    }
    if let Some(title) = window {
        let escaped = title.replace('"', "\\\"");
        let _ = write!(out, " window=\"{escaped}\"");
    }
    Some(out)
}

fn resolve_local_hostname_fallback() -> Option<String> {
    for key in ["HOSTNAME", "HOST", "COMPUTERNAME"] {
        if let Some(val) = std::env::var_os(key) {
            let s = val.to_string_lossy().trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    Command::new("hostname")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn resolve_effective_identity(
    explicit: Option<&RuntimeIdentity>,
    target_host: &str,
    spawn_cwd: &Path,
) -> RuntimeIdentity {
    let mut id = explicit.cloned().unwrap_or_default();
    if id
        .local_hostname
        .as_deref()
        .is_none_or(|s| s.trim().is_empty())
    {
        id.local_hostname = resolve_local_hostname_fallback();
    }
    if id.platform.trim().is_empty() {
        id.platform = std::env::consts::OS.to_string();
    }
    if id.username.as_deref().is_none_or(|s| s.trim().is_empty()) {
        id.username = std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    if id.home_dir.is_none() {
        id.home_dir = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
    }
    if id.cwd.is_none() {
        id.cwd = Some(spawn_cwd.to_path_buf());
    }
    if id.target_host.trim().is_empty() {
        id.target_host = target_host.to_string();
    }
    id
}

/// Build the lean Copilot behavior preamble sent once on Turn 1 of each fresh
/// warm `agy` session, including grounded runtime identity, materialized memory
/// paths, standing `profile.md`, matching lazy `playbooks/*.md`, and non-empty
/// `DeskState` threads / recent actions.
#[must_use]
pub(crate) fn build_turn1_preamble(
    memory: &MemoryBundle,
    config: &CopilotConfig,
    identity: Option<&RuntimeIdentity>,
) -> String {
    let mut out = String::from(
        "[copilot-session]\n\
You are desktop-copilot, an always-on OS collaborator displayed in a compact HUD.\n\
- Keep replies concise, direct, and HUD-friendly.\n\
- Avoid printing \"Open items:\" footers unless actually managing work-board tasks.\n\
- Treat `## Runtime` below as ground truth for which machine you are running on (`local`). Never guess or agree that you are on another machine without verifying via tools.\n\
- Prefer CLI and MCP tools over stealing keyboard/mouse focus; read lazy MCP `.json` schemas before calling unfamiliar MCP tools.\n\
- Use the `desktop` MCP `overlay` tool for Guide Mode visual highlights when guiding the user on screen.\n\
- To inspect or update your own Copilot memory, read/edit `profile_path` or `playbooks_dir` directly (writable inside the sandbox via `--add-dir`), or read `desk_state_path` / query `history_db_path`.\n\
- For T3 threads, use `t3 thread list --json`, `t3 thread show <id>`, `t3 thread start`, or `t3 thread send`.\n\
- Follow standing user profile rules and any matched playbooks below.",
    );

    out.push_str("\n\n## Runtime");
    if let Some(id) = identity {
        if let Some(host) = id
            .local_hostname
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let _ = write!(
                out,
                "\n- local_machine: {} ({})",
                sanitize_single_line(host),
                sanitize_single_line(&id.platform)
            );
        } else {
            let _ = write!(out, "\n- platform: {}", sanitize_single_line(&id.platform));
        }
        let target = if id.target_host.trim().is_empty() {
            "local"
        } else {
            id.target_host.trim()
        };
        let _ = write!(out, "\n- target_host: {}", sanitize_single_line(target));
        if let Some(user) = id.username.as_deref().filter(|s| !s.trim().is_empty()) {
            let _ = write!(out, "\n- user: {}", sanitize_single_line(user));
        }
        if let Some(home) = &id.home_dir {
            let _ = write!(out, "\n- home: {}", home.display());
        }
        if let Some(cwd) = &id.cwd {
            let _ = write!(out, "\n- cwd: {}", cwd.display());
        }
        if !id.fleet_peers.is_empty() {
            let peers: Vec<String> = id
                .fleet_peers
                .iter()
                .map(|p| {
                    let status = if p.online { "online" } else { "offline" };
                    match p.host_name.as_deref().filter(|s| !s.trim().is_empty()) {
                        Some(hn) => format!(
                            "{} ({}, {status})",
                            sanitize_single_line(&p.name),
                            sanitize_single_line(hn)
                        ),
                        None => format!("{} ({status})", sanitize_single_line(&p.name)),
                    }
                })
                .collect();
            let _ = write!(out, "\n- fleet: {}", peers.join(", "));
        }
    }
    let _ = write!(
        out,
        "\n- memory_dir: {}\n- profile_path: {}\n- playbooks_dir: {}\n- desk_state_path: {}\n- history_db_path: {}",
        config.memory_dir.display(),
        config.profile_path.display(),
        config.playbooks_dir.display(),
        config.desk_state_path.display(),
        config.history_db_path.display(),
    );

    let profile = memory.profile.trim();
    if !profile.is_empty() {
        out.push_str("\n\n## Standing Profile\n");
        out.push_str(profile);
    }

    if !memory.playbooks.is_empty() {
        out.push_str("\n\n## Matched Playbooks");
        for pb in &memory.playbooks {
            let _ = write!(
                out,
                "\n### {} ({})\n{}",
                sanitize_single_line(&pb.slug),
                sanitize_single_line(&pb.trigger),
                pb.content.trim()
            );
        }
    }

    let ds = &memory.desk_state;
    if !ds.active_threads.is_empty() || !ds.recent_actions.is_empty() {
        out.push_str("\n\n## Desk State");
        if !ds.active_threads.is_empty() {
            out.push_str("\nTracked T3 Threads:");
            for t in &ds.active_threads {
                let _ = write!(
                    out,
                    "\n- {} [{}] {} ({}): {}",
                    sanitize_single_line(&t.thread_id),
                    sanitize_single_line(&t.status),
                    sanitize_single_line(&t.project),
                    sanitize_single_line(&t.host),
                    sanitize_single_line(&t.topic),
                );
            }
        }
        if !ds.recent_actions.is_empty() {
            out.push_str("\nRecent Actions:");
            for a in ds.recent_actions.iter().rev().take(5).rev() {
                let status = if a.ok { "ok" } else { "err" };
                let _ = write!(
                    out,
                    "\n- [{}] ({}): {}",
                    a.rung,
                    status,
                    sanitize_single_line(&a.summary),
                );
            }
        }
    }

    out
}

fn compose_turn_payload(
    is_first_turn: bool,
    memory_bundle: Option<&MemoryBundle>,
    config: &CopilotConfig,
    identity: Option<&RuntimeIdentity>,
    context_header: Option<&str>,
    user_prompt: &str,
) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(3);
    if is_first_turn && let Some(bundle) = memory_bundle {
        parts.push(build_turn1_preamble(bundle, config, identity));
    }
    if let Some(header) = context_header
        && !header.trim().is_empty()
    {
        parts.push(header.trim().to_string());
    }
    parts.push(user_prompt.trim().to_string());
    parts.join("\n\n")
}

// ---------------------------------------------------------------------------
// NDJSON wire parser (matches `agy 1.6.2 --output-format stream-json`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub(crate) struct WireUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub thinking_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

impl WireUsage {
    fn is_non_zero(&self) -> bool {
        self.input_tokens > 0
            || self.output_tokens > 0
            || self.thinking_tokens > 0
            || self.cache_read_tokens > 0
            || self.total_tokens > 0
    }

    fn context_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.cache_read_tokens)
    }

    fn effective_total(&self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens.saturating_add(self.output_tokens)
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub(crate) struct WireToolInfo {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
    #[serde(default)]
    pub output: Option<Value>,
    #[serde(default)]
    pub error: Option<Value>,
}

impl WireToolInfo {
    fn has_error(&self) -> bool {
        match &self.error {
            None | Some(Value::Null) | Some(Value::Bool(false)) => false,
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(Value::Array(arr)) => !arr.is_empty(),
            Some(Value::Object(map)) => !map.is_empty(),
            Some(_) => true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ParsedWireEvent {
    Init {
        conversation_id: String,
        model: String,
        tool_count: usize,
    },
    StepUpdate {
        conversation_id: Option<String>,
        step_index: usize,
        state: String,
        step_type: String,
        text_delta: Option<String>,
        tool_name: Option<String>,
        duration_seconds: Option<f64>,
        tool_info: Option<WireToolInfo>,
        usage: Option<WireUsage>,
    },
    Result {
        conversation_id: Option<String>,
        status: String,
        response: String,
        duration_seconds: Option<f64>,
        num_turns: usize,
        usage: Option<WireUsage>,
        error: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
struct RawWireEnvelope {
    event: String,
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    init: Option<RawInitPayload>,
    #[serde(default)]
    step_update: Option<RawStepUpdatePayload>,
    #[serde(default)]
    result: Option<RawResultPayload>,
}

#[derive(Debug, Default, Deserialize)]
struct RawInitPayload {
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    tools: Vec<Value>,
}

#[derive(Debug, Default, Deserialize)]
struct RawStepUpdatePayload {
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    step_index: usize,
    #[serde(default)]
    state: String,
    #[serde(default)]
    step_type: String,
    #[serde(default)]
    text_delta: Option<String>,
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default)]
    duration_seconds: Option<f64>,
    #[serde(default)]
    tool_info: Option<WireToolInfo>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Debug, Default, Deserialize)]
struct RawResultPayload {
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    status: String,
    #[serde(default)]
    response: String,
    #[serde(default)]
    duration_seconds: Option<f64>,
    #[serde(default)]
    num_turns: usize,
    #[serde(default)]
    usage: Option<WireUsage>,
    #[serde(default)]
    error: Option<String>,
}

/// Parse one NDJSON line emitted by `agy --output-format stream-json`.
///
/// Returns `None` for blank lines, non-JSON noise/warnings, or unknown event types.
#[must_use]
pub(crate) fn parse_agy_stream_line(line: &str) -> Option<ParsedWireEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') {
        return None;
    }

    let env: RawWireEnvelope = match serde_json::from_str(trimmed) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::debug!(error = %err, line = %truncate_chars(trimmed, 120), "ignoring non-protocol agy stdout line");
            return None;
        }
    };

    match env.event.as_str() {
        "init" => {
            let init = env.init.unwrap_or_default();
            let conversation_id = env
                .conversation_id
                .or(init.conversation_id)
                .unwrap_or_default();
            let model = init.model.unwrap_or_default();
            Some(ParsedWireEvent::Init {
                conversation_id,
                model,
                tool_count: init.tools.len(),
            })
        }
        "step_update" => {
            let step = env.step_update?;
            Some(ParsedWireEvent::StepUpdate {
                conversation_id: step.conversation_id.or(env.conversation_id),
                step_index: step.step_index,
                state: step.state,
                step_type: step.step_type,
                text_delta: step.text_delta,
                tool_name: step.tool_name,
                duration_seconds: step.duration_seconds,
                tool_info: step.tool_info,
                usage: step.usage,
            })
        }
        "result" => {
            let res = env.result?;
            Some(ParsedWireEvent::Result {
                conversation_id: res.conversation_id.or(env.conversation_id),
                status: res.status,
                response: res.response,
                duration_seconds: res.duration_seconds,
                num_turns: res.num_turns,
                usage: res.usage,
                error: res.error,
            })
        }
        other => {
            tracing::debug!(event = other, "ignoring unrecognized agy stream event");
            None
        }
    }
}

/// Extract a crisp, sanitized 1-line detail snippet (~72 chars) from tool parameters.
#[must_use]
pub(crate) fn extract_tool_detail(parameters: Option<&Value>) -> Option<String> {
    let map = parameters?.as_object()?;

    const PRIORITY_KEYS: &[&str] = &[
        "CommandLine",
        "command",
        "cmd",
        "Path",
        "path",
        "file_path",
        "query",
        "Query",
        "method",
        "url",
        "Url",
        "target",
        "Target",
        "ToolName",
        "tool",
        "pattern",
        "SearchPath",
        "DirectoryPath",
        "app",
        "args",
    ];

    for key in PRIORITY_KEYS {
        if let Some(val) = map.get(*key)
            && let Some(snippet) = value_to_detail_snippet(val)
        {
            return Some(truncate_chars(&snippet, MAX_TOOL_DETAIL_CHARS));
        }
    }

    // Check nested `Arguments` object (common for MCP `call_mcp_tool` invocations).
    if let Some(args_obj) = map.get("Arguments").or_else(|| map.get("arguments"))
        && let Some(nested) = extract_tool_detail(Some(args_obj))
    {
        return Some(nested);
    }

    None
}

fn value_to_detail_snippet(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => {
            let clean = sanitize_single_line(s);
            if clean.is_empty() { None } else { Some(clean) }
        }
        Value::Array(items) => {
            let joined = items
                .iter()
                .filter_map(|item| match item {
                    Value::String(s) => Some(sanitize_single_line(s)),
                    Value::Number(n) => Some(n.to_string()),
                    Value::Bool(b) => Some(b.to_string()),
                    _ => None,
                })
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if joined.is_empty() {
                None
            } else {
                Some(joined)
            }
        }
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Warm child process wrapper & RAII cleanup
// ---------------------------------------------------------------------------

enum StdoutMsg {
    Line(String),
    Eof,
    ReadErr(String),
}

type StdinRequest = (String, oneshot::Sender<Result<(), String>>);

struct WarmProcess {
    child: Child,
    pid: u32,
    stdin_tx: Option<std_mpsc::SyncSender<StdinRequest>>,
    stdout_rx: UnboundedReceiver<StdoutMsg>,
    stderr_tail: Arc<Mutex<String>>,
    model: String,
    effort: LlmEffort,
    turns_completed: usize,
}

impl WarmProcess {
    fn spawn(
        agy_bin: &Path,
        model: &str,
        effort: LlmEffort,
        unsafe_skip_permissions: bool,
        memory_dir: Option<&Path>,
        cwd: &Path,
    ) -> Result<Self, CopilotError> {
        let args = build_agy_stream_args(model, effort, unsafe_skip_permissions, memory_dir);
        let mut cmd = Command::new(agy_bin);
        cmd.args(&args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            // Isolate child in its own process group so stop/timeout/drop can
            // cleanly terminate the entire subtree without unsafe code.
            cmd.process_group(0);
        }

        let mut child = cmd.spawn().map_err(|err| {
            CopilotError::Llm(format!(
                "failed to spawn agy stream session ({}): {err}",
                agy_bin.display()
            ))
        })?;

        let pid = child.id();
        let mut stdin = child.stdin.take().ok_or_else(|| {
            terminate_child_tree(&mut child);
            CopilotError::Llm("failed to attach stdin pipe to agy process".into())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            terminate_child_tree(&mut child);
            CopilotError::Llm("failed to attach stdout pipe to agy process".into())
        })?;
        let stderr = child.stderr.take();

        // Dedicated stdin writer thread so large payloads never block a Tokio
        // worker and remain cancellable via `stop` / `timeout_ms`.
        let (stdin_tx, stdin_rx) = std_mpsc::sync_channel::<StdinRequest>(1);
        let _ = thread::Builder::new()
            .name(format!("agy-stdin-{pid}"))
            .spawn(move || {
                while let Ok((line, ack_tx)) = stdin_rx.recv() {
                    let res = stdin
                        .write_all(line.as_bytes())
                        .and_then(|()| stdin.flush())
                        .map_err(|err| format!("failed writing turn to agy stdin: {err}"));
                    let failed = res.is_err();
                    let _ = ack_tx.send(res);
                    if failed {
                        break;
                    }
                }
            });

        let (stdout_tx, stdout_rx) = mpsc::unbounded_channel();
        let _ = thread::Builder::new()
            .name(format!("agy-stdout-{pid}"))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut buf = String::new();
                loop {
                    buf.clear();
                    match reader.read_line(&mut buf) {
                        Ok(0) => {
                            let _ = stdout_tx.send(StdoutMsg::Eof);
                            break;
                        }
                        Ok(_) => {
                            let line = buf.trim_end_matches(['\r', '\n']).to_string();
                            if stdout_tx.send(StdoutMsg::Line(line)).is_err() {
                                break;
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            let _ = stdout_tx.send(StdoutMsg::ReadErr(err.to_string()));
                            break;
                        }
                    }
                }
            });

        let stderr_tail = Arc::new(Mutex::new(String::new()));
        if let Some(mut stderr_pipe) = stderr {
            let tail_ref = Arc::clone(&stderr_tail);
            let _ = thread::Builder::new()
                .name(format!("agy-stderr-{pid}"))
                .spawn(move || {
                    let mut buf = [0u8; 4096];
                    loop {
                        match stderr_pipe.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                let chunk = String::from_utf8_lossy(&buf[..n]);
                                if let Ok(mut guard) = tail_ref.lock() {
                                    guard.push_str(&chunk);
                                    if guard.len() > MAX_STDERR_TAIL_BYTES {
                                        let excess = guard.len() - MAX_STDERR_TAIL_BYTES;
                                        let mut cut = excess;
                                        while cut < guard.len() && !guard.is_char_boundary(cut) {
                                            cut += 1;
                                        }
                                        guard.drain(..cut);
                                    }
                                }
                            }
                            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(_) => break,
                        }
                    }
                });
        }

        Ok(Self {
            child,
            pid,
            stdin_tx: Some(stdin_tx),
            stdout_rx,
            stderr_tail,
            model: model.to_string(),
            effort,
            turns_completed: 0,
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn start_write_user_message(
        &self,
        content: &str,
    ) -> Result<oneshot::Receiver<Result<(), String>>, String> {
        let Some(stdin_tx) = self.stdin_tx.as_ref() else {
            return Err("agy stdin pipe is closed".to_string());
        };
        let payload = json!({
            "event": "user",
            "message": {
                "role": "user",
                "content": content,
            }
        });
        let mut line = serde_json::to_string(&payload)
            .map_err(|err| format!("failed to encode agy user message: {err}"))?;
        line.push('\n');
        let (ack_tx, ack_rx) = oneshot::channel();
        stdin_tx
            .try_send((line, ack_tx))
            .map_err(|err| format!("failed queueing turn to agy stdin: {err}"))?;
        Ok(ack_rx)
    }

    fn stderr_snippet(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|guard| sanitize_text(guard.trim(), 400))
            .unwrap_or_default()
    }

    fn terminate(mut self) {
        // Drop stdin channel first so the writer thread closes stdin cleanly
        // before signaling the process group.
        drop(self.stdin_tx.take());
        terminate_child_tree(&mut self.child);
    }
}

/// RAII guard ensuring an in-flight [`WarmProcess`] is always terminated,
/// reaped, and its dead session metadata cleared if `send_turn` returns early,
/// panics, or its future is aborted/dropped.
struct ActiveWarmGuard<'a> {
    session: &'a AgyStreamSession,
    generation: u64,
    warm: Option<WarmProcess>,
}

impl<'a> ActiveWarmGuard<'a> {
    fn new(session: &'a AgyStreamSession, generation: u64, warm: WarmProcess) -> Self {
        Self {
            session,
            generation,
            warm: Some(warm),
        }
    }

    fn as_mut(&mut self) -> &mut WarmProcess {
        self.warm
            .as_mut()
            .expect("ActiveWarmGuard accessed after disarm")
    }

    fn disarm(mut self) -> WarmProcess {
        self.warm
            .take()
            .expect("ActiveWarmGuard disarmed more than once")
    }
}

impl Drop for ActiveWarmGuard<'_> {
    fn drop(&mut self) {
        if let Some(warm) = self.warm.take() {
            run_blocking_aware(move || warm.terminate());
            self.session
                .clear_session_state_if_generation(self.generation);
        }
    }
}

// ---------------------------------------------------------------------------
// AgyStreamSession
// ---------------------------------------------------------------------------

struct SessionState {
    model: String,
    effort: LlmEffort,
    warm: Option<WarmProcess>,
    conversation_id: Option<String>,
    usage: SessionUsage,
    last_turn_at: Option<DateTime<Utc>>,
    generation: u64,
}

/// Warm persistent `agy --input-format stream-json --output-format stream-json`
/// session manager for Tier 2 `desktop-copilot`.
pub struct AgyStreamSession {
    config: CopilotConfig,
    clock: Arc<dyn Clock>,
    memory: Arc<MemoryStore>,
    state: Mutex<SessionState>,
    turn_lock: tokio::sync::Mutex<()>,
}

impl fmt::Debug for AgyStreamSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (model, effort, conversation_id, usage, pid) = self
            .state
            .lock()
            .map(|s| {
                (
                    s.model.clone(),
                    s.effort,
                    s.conversation_id.clone(),
                    s.usage.clone(),
                    s.warm.as_ref().map(|w| w.pid),
                )
            })
            .unwrap_or_else(|_| {
                (
                    self.config.model.clone(),
                    self.config.default_effort,
                    None,
                    SessionUsage::default(),
                    None,
                )
            });
        f.debug_struct("AgyStreamSession")
            .field("agy_bin", &self.config.agy_bin)
            .field("model", &model)
            .field("effort", &effort)
            .field("conversation_id", &conversation_id)
            .field("usage", &usage)
            .field("child_pid", &pid)
            .finish()
    }
}

impl Drop for AgyStreamSession {
    fn drop(&mut self) {
        let warm = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.warm.take()
        };
        if let Some(warm) = warm {
            run_blocking_aware(move || warm.terminate());
        }
    }
}

impl AgyStreamSession {
    /// Create a new lazy [`AgyStreamSession`].
    ///
    /// Does NOT spawn any child process until the first [`Self::send_turn`] call
    /// (zero idle token burn, zero idle CPU).
    #[must_use]
    pub fn new(config: CopilotConfig, clock: Arc<dyn Clock>, memory: Arc<MemoryStore>) -> Self {
        let model = config.model.trim().to_string();
        let effort = config.default_effort;
        Self {
            config,
            clock,
            memory,
            state: Mutex::new(SessionState {
                model,
                effort,
                warm: None,
                conversation_id: None,
                usage: SessionUsage::default(),
                last_turn_at: None,
                generation: 0,
            }),
            turn_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Borrow the base [`CopilotConfig`].
    #[must_use]
    pub fn config(&self) -> &CopilotConfig {
        &self.config
    }

    /// Borrow the persistent [`MemoryStore`].
    #[must_use]
    pub fn memory(&self) -> &Arc<MemoryStore> {
        &self.memory
    }

    /// Active Gemini model slug for the session.
    #[must_use]
    pub fn model(&self) -> String {
        self.state
            .lock()
            .map(|s| s.model.clone())
            .unwrap_or_else(|_| self.config.model.clone())
    }

    /// Active reasoning effort level for the session.
    #[must_use]
    pub fn effort(&self) -> LlmEffort {
        self.state
            .lock()
            .map(|s| s.effort)
            .unwrap_or(self.config.default_effort)
    }

    /// Snapshot of cumulative and live context token usage for the current warm session.
    #[must_use]
    pub fn usage(&self) -> SessionUsage {
        self.state
            .lock()
            .map(|s| s.usage.clone())
            .unwrap_or_default()
    }

    /// Current warm session conversation ID reported by `agy`, if any.
    #[must_use]
    pub fn conversation_id(&self) -> Option<String> {
        self.state
            .lock()
            .ok()
            .and_then(|s| s.conversation_id.clone())
    }

    /// Returns `true` if a warm `agy` child process is currently alive and parked.
    #[must_use]
    pub fn is_warm(&self) -> bool {
        let Ok(mut guard) = self.state.lock() else {
            return false;
        };
        if guard.warm.as_mut().is_some_and(WarmProcess::is_alive) {
            true
        } else {
            // Drop any already-reaped child immediately so its PID is never
            // retained after OS recycling.
            guard.warm = None;
            false
        }
    }

    /// OS process ID of the currently parked warm `agy` child, if running.
    #[must_use]
    pub fn child_pid(&self) -> Option<u32> {
        let mut guard = self.state.lock().ok()?;
        if let Some(warm) = guard.warm.as_mut() {
            if warm.is_alive() {
                return Some(warm.pid);
            }
            guard.warm = None;
        }
        None
    }

    /// Validate and switch the active Gemini model slug.
    ///
    /// If the model changes, any live warm child process is cleanly terminated
    /// and session usage is reset so the next turn launches with the new model.
    pub fn set_model(&self, model: impl Into<String>) -> Result<(), CopilotError> {
        let validated = validate_gemini_model("model", &model.into())?;
        let old_warm = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.model == validated {
                return Ok(());
            }
            guard.model = validated;
            guard.generation = guard.generation.saturating_add(1);
            guard.conversation_id = None;
            guard.usage = SessionUsage::default();
            guard.last_turn_at = None;
            guard.warm.take()
        };
        if let Some(warm) = old_warm {
            run_blocking_aware(move || warm.terminate());
        }
        Ok(())
    }

    /// Switch the active reasoning effort tier.
    ///
    /// If the effort changes, any live warm child process is cleanly terminated
    /// so the next turn launches with the updated `--effort` flag.
    pub fn set_effort(&self, effort: LlmEffort) -> Result<(), CopilotError> {
        let old_warm = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.effort == effort {
                return Ok(());
            }
            guard.effort = effort;
            guard.generation = guard.generation.saturating_add(1);
            guard.conversation_id = None;
            guard.usage = SessionUsage::default();
            guard.last_turn_at = None;
            guard.warm.take()
        };
        if let Some(warm) = old_warm {
            run_blocking_aware(move || warm.terminate());
        }
        Ok(())
    }

    /// Terminate any warm `agy` child process, zero session usage and
    /// conversation state, and clear transient pointers in [`MemoryStore`].
    pub fn reset(&self) -> Result<(), CopilotError> {
        let old_warm = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            guard.generation = guard.generation.saturating_add(1);
            guard.conversation_id = None;
            guard.usage = SessionUsage::default();
            guard.last_turn_at = None;
            guard.warm.take()
        };
        if let Some(warm) = old_warm {
            run_blocking_aware(move || warm.terminate());
        }
        let _ = self.memory.clear_transient_pointers()?;
        Ok(())
    }

    /// Send one user prompt turn through the warm persistent `agy` process,
    /// streaming real-time [`StreamTurnEvent`]s to `opts.on_event`.
    pub async fn send_turn(
        &self,
        prompt: &str,
        opts: StreamTurnOptions,
        stop: &AtomicBool,
    ) -> Result<StreamTurnOutcome, CopilotError> {
        let trimmed_prompt = prompt.trim();
        if trimmed_prompt.is_empty() {
            return Err(CopilotError::InvalidInput(
                "prompt must not be empty".into(),
            ));
        }
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "turn cancelled before start".into(),
            ));
        }

        let _turn_guard = self.turn_lock.lock().await;
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "turn cancelled before start".into(),
            ));
        }

        let emit = |event: StreamTurnEvent| {
            if let Some(cb) = &opts.on_event {
                cb(event);
            }
        };

        let target_host = opts
            .host
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.config.default_host)
            .to_string();

        let timeout = Duration::from_millis(
            opts.timeout_ms
                .unwrap_or(DEFAULT_STREAM_TURN_TIMEOUT_MS)
                .max(100),
        );
        let turn_started = Instant::now();
        let deadline = turn_started + timeout;

        // Evaluate idle/context/model/liveness resets and check out the warm process.
        let (stale_warm, maybe_warm, model, effort, base_usage, known_conv_id, turn_generation) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            let now = self.clock.now();

            let idle_expired = guard.last_turn_at.is_some_and(|last| {
                let threshold = i64::try_from(self.config.idle_reset_secs)
                    .ok()
                    .and_then(ChronoDuration::try_seconds)
                    .unwrap_or(ChronoDuration::MAX);
                now.signed_duration_since(last) >= threshold
            });
            let context_exceeded =
                guard.usage.context_tokens >= self.config.auto_reset_context_tokens as u64;
            let config_mismatch = guard
                .warm
                .as_ref()
                .is_some_and(|w| w.model != guard.model || w.effort != guard.effort);
            let child_dead = guard.warm.as_mut().is_some_and(|w| !w.is_alive());

            let stale = if idle_expired || context_exceeded || config_mismatch || child_dead {
                guard.conversation_id = None;
                guard.usage = SessionUsage::default();
                guard.last_turn_at = None;
                guard.warm.take()
            } else {
                None
            };

            let warm = guard.warm.take();
            (
                stale,
                warm,
                guard.model.clone(),
                guard.effort,
                guard.usage.clone(),
                guard.conversation_id.clone(),
                guard.generation,
            )
        };

        if let Some(old) = stale_warm {
            run_blocking_aware(move || old.terminate());
        }

        // Validate model and resolve agy binary + cwd.
        let validated_model = validate_gemini_model("model", &model)?;
        let agy_bin = resolve_default_agy(&self.config.agy_bin);
        let spawn_cwd = resolve_session_cwd(opts.cwd.as_deref());
        let effective_identity =
            resolve_effective_identity(opts.runtime_identity.as_ref(), &target_host, &spawn_cwd);
        let memory_dir_for_agy = match self.memory.ensure_layout() {
            Ok(()) => Some(self.config.memory_dir.as_path()),
            Err(err) => {
                tracing::warn!(error = %err, "failed materializing copilot memory layout before spawn");
                self.config
                    .memory_dir
                    .is_dir()
                    .then_some(self.config.memory_dir.as_path())
            }
        };

        let (mut guard_warm, session_restarted, mut base_usage, mut conversation_id) =
            match maybe_warm {
                Some(warm) => (
                    ActiveWarmGuard::new(self, turn_generation, warm),
                    false,
                    base_usage,
                    known_conv_id,
                ),
                None => {
                    emit(StreamTurnEvent::Phase(format!(
                        "Starting {} session…",
                        short_model_phase_name(&validated_model)
                    )));
                    let spawned = match run_blocking_aware(|| {
                        WarmProcess::spawn(
                            &agy_bin,
                            &validated_model,
                            effort,
                            self.config.unsafe_skip_permissions,
                            memory_dir_for_agy,
                            &spawn_cwd,
                        )
                    }) {
                        Ok(w) => w,
                        Err(err) => {
                            self.clear_session_state_if_generation(turn_generation);
                            emit(StreamTurnEvent::Error(err.to_string()));
                            return Err(err);
                        }
                    };
                    (
                        ActiveWarmGuard::new(self, turn_generation, spawned),
                        true,
                        SessionUsage::default(),
                        None,
                    )
                }
            };

        let context_header = build_desktop_context_header(
            &target_host,
            opts.focused_app.as_deref(),
            opts.focused_window.as_deref(),
            opts.focused_window_id,
        );

        let load_bundle = || -> MemoryBundle {
            match self.memory.load_bundle(
                opts.focused_app.as_deref(),
                opts.focused_bundle_id.as_deref(),
                trimmed_prompt,
            ) {
                Ok(bundle) => bundle,
                Err(err) => {
                    tracing::warn!(error = %err, "failed loading memory bundle for turn 1 preamble");
                    MemoryBundle::default()
                }
            }
        };

        let is_first_turn = guard_warm.as_mut().turns_completed == 0;
        let memory_bundle = if is_first_turn {
            Some(load_bundle())
        } else {
            None
        };
        let mut payload = compose_turn_payload(
            is_first_turn,
            memory_bundle.as_ref(),
            &self.config,
            Some(&effective_identity),
            context_header.as_deref(),
            trimmed_prompt,
        );

        // Write turn to stdin via the dedicated writer thread with stop/timeout
        // monitoring; if a previously parked warm child died between liveness
        // check and write, transparently respawn once before reading.
        let mut session_restarted = session_restarted;
        if let Err(first_err) =
            write_turn_with_cancel(guard_warm.as_mut(), &payload, stop, deadline, timeout).await
        {
            match first_err {
                WriteTurnError::Cancelled => {
                    drop(guard_warm);
                    return Err(CopilotError::Cancelled(
                        "turn cancelled by stop flag".into(),
                    ));
                }
                WriteTurnError::TimedOut(msg) => {
                    drop(guard_warm);
                    emit(StreamTurnEvent::Error(msg.clone()));
                    return Err(CopilotError::Llm(msg));
                }
                WriteTurnError::Io(err_msg) => {
                    if !session_restarted {
                        tracing::debug!(error = %err_msg, "warm agy pipe closed; respawning fresh session");
                        drop(guard_warm);
                        session_restarted = true;
                        base_usage = SessionUsage::default();
                        conversation_id = None;

                        emit(StreamTurnEvent::Phase(format!(
                            "Starting {} session…",
                            short_model_phase_name(&validated_model)
                        )));
                        let spawned = match run_blocking_aware(|| {
                            WarmProcess::spawn(
                                &agy_bin,
                                &validated_model,
                                effort,
                                self.config.unsafe_skip_permissions,
                                memory_dir_for_agy,
                                &spawn_cwd,
                            )
                        }) {
                            Ok(w) => w,
                            Err(err) => {
                                self.clear_session_state_if_generation(turn_generation);
                                emit(StreamTurnEvent::Error(err.to_string()));
                                return Err(err);
                            }
                        };
                        guard_warm = ActiveWarmGuard::new(self, turn_generation, spawned);
                        let fresh_bundle = load_bundle();
                        payload = compose_turn_payload(
                            true,
                            Some(&fresh_bundle),
                            &self.config,
                            Some(&effective_identity),
                            context_header.as_deref(),
                            trimmed_prompt,
                        );
                        if let Err(second_err) = write_turn_with_cancel(
                            guard_warm.as_mut(),
                            &payload,
                            stop,
                            deadline,
                            timeout,
                        )
                        .await
                        {
                            drop(guard_warm);
                            return match second_err {
                                WriteTurnError::Cancelled => Err(CopilotError::Cancelled(
                                    "turn cancelled by stop flag".into(),
                                )),
                                WriteTurnError::TimedOut(msg) | WriteTurnError::Io(msg) => {
                                    emit(StreamTurnEvent::Error(msg.clone()));
                                    Err(CopilotError::Llm(msg))
                                }
                            };
                        }
                    } else {
                        drop(guard_warm);
                        emit(StreamTurnEvent::Error(err_msg.clone()));
                        return Err(CopilotError::Llm(err_msg));
                    }
                }
            }
        }

        let mut last_phase = String::from("Thinking…");
        emit(StreamTurnEvent::Phase(last_phase.clone()));

        let mut streamed_reply = String::new();
        let mut active_tools: HashMap<usize, (String, Option<String>)> = HashMap::new();
        let mut tools_used: Vec<String> = Vec::new();
        let mut step_usages: BTreeMap<usize, WireUsage> = BTreeMap::new();
        let mut latest_step_context_tokens: Option<u64> = None;
        let mut live_usage = base_usage.clone();

        loop {
            if stop.load(Ordering::Relaxed) {
                drop(guard_warm);
                self.clear_session_state_if_generation(turn_generation);
                return Err(CopilotError::Cancelled(
                    "turn cancelled by stop flag".into(),
                ));
            }
            let now_instant = Instant::now();
            if now_instant >= deadline {
                let msg = format!("agy stream turn timed out after {}ms", timeout.as_millis());
                drop(guard_warm);
                self.clear_session_state_if_generation(turn_generation);
                emit(StreamTurnEvent::Error(msg.clone()));
                return Err(CopilotError::Llm(msg));
            }

            let sleep_for = STOP_POLL_INTERVAL.min(deadline.saturating_duration_since(now_instant));
            let next_msg = tokio::select! {
                biased;
                maybe = guard_warm.as_mut().stdout_rx.recv() => Some(maybe),
                () = tokio::time::sleep(sleep_for) => None,
            };

            let Some(maybe_msg) = next_msg else {
                continue;
            };

            let line = match maybe_msg {
                Some(StdoutMsg::Line(line)) => line,
                Some(StdoutMsg::Eof) | None => {
                    let stderr_note = guard_warm.as_mut().stderr_snippet();
                    drop(guard_warm);
                    self.clear_session_state_if_generation(turn_generation);
                    let msg = if stderr_note.is_empty() {
                        "agy stream process exited before emitting a result".to_string()
                    } else {
                        format!("agy stream process exited before emitting a result: {stderr_note}")
                    };
                    emit(StreamTurnEvent::Error(msg.clone()));
                    return Err(CopilotError::Llm(msg));
                }
                Some(StdoutMsg::ReadErr(err)) => {
                    drop(guard_warm);
                    self.clear_session_state_if_generation(turn_generation);
                    let msg = format!("error reading agy stream stdout: {err}");
                    emit(StreamTurnEvent::Error(msg.clone()));
                    return Err(CopilotError::Llm(msg));
                }
            };

            let Some(parsed) = parse_agy_stream_line(&line) else {
                continue;
            };

            match parsed {
                ParsedWireEvent::Init {
                    conversation_id: init_cid,
                    model: init_model,
                    tool_count,
                } => {
                    if !init_cid.is_empty() {
                        conversation_id = Some(init_cid.clone());
                    }
                    let reported_model = if init_model.is_empty() {
                        validated_model.clone()
                    } else {
                        init_model
                    };
                    emit(StreamTurnEvent::Init {
                        conversation_id: init_cid,
                        model: reported_model,
                        tool_count,
                    });
                }
                ParsedWireEvent::StepUpdate {
                    conversation_id: step_cid,
                    step_index,
                    state,
                    step_type,
                    text_delta,
                    tool_name,
                    duration_seconds,
                    tool_info,
                    usage,
                } => {
                    if let Some(cid) = step_cid
                        && !cid.is_empty()
                    {
                        conversation_id = Some(cid);
                    }

                    let state_upper = state.to_ascii_uppercase();
                    let type_lower = step_type.to_ascii_lowercase();

                    match type_lower.as_str() {
                        "thought" => {
                            if state_upper == "ACTIVE" && last_phase != "Thinking…" {
                                last_phase = "Thinking…".to_string();
                                emit(StreamTurnEvent::Phase(last_phase.clone()));
                            }
                        }
                        "agent_response" => {
                            if let Some(delta) = text_delta
                                && !delta.is_empty()
                            {
                                last_phase.clear();
                                streamed_reply.push_str(&delta);
                                emit(StreamTurnEvent::TextDelta(delta));
                            }
                        }
                        "tool" => {
                            let resolved_name = tool_name
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .or_else(|| {
                                    tool_info
                                        .as_ref()
                                        .and_then(|ti| ti.name.as_deref())
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                })
                                .map(ToString::to_string)
                                .or_else(|| active_tools.get(&step_index).map(|(n, _)| n.clone()))
                                .unwrap_or_else(|| "tool".to_string());

                            let parsed_detail = tool_info
                                .as_ref()
                                .and_then(|ti| extract_tool_detail(ti.parameters.as_ref()));

                            if state_upper == "ACTIVE" {
                                let should_emit = match active_tools.get(&step_index) {
                                    None => true,
                                    Some((_, None)) if parsed_detail.is_some() => true,
                                    Some(_) => false,
                                };
                                let detail_to_store = parsed_detail.clone().or_else(|| {
                                    active_tools.get(&step_index).and_then(|(_, d)| d.clone())
                                });
                                active_tools.insert(
                                    step_index,
                                    (resolved_name.clone(), detail_to_store.clone()),
                                );
                                if should_emit {
                                    last_phase.clear();
                                    emit(StreamTurnEvent::ToolStart {
                                        step_index,
                                        name: resolved_name,
                                        detail: detail_to_store,
                                    });
                                }
                            } else if matches!(
                                state_upper.as_str(),
                                "DONE" | "COMPLETED" | "FAILED" | "ERROR"
                            ) {
                                let prev = active_tools.remove(&step_index);
                                let final_detail =
                                    parsed_detail.or_else(|| prev.and_then(|(_, d)| d));
                                let failed = matches!(state_upper.as_str(), "FAILED" | "ERROR")
                                    || tool_info.as_ref().is_some_and(WireToolInfo::has_error);
                                if !tools_used.contains(&resolved_name) {
                                    tools_used.push(resolved_name.clone());
                                }
                                last_phase.clear();
                                emit(StreamTurnEvent::ToolDone {
                                    step_index,
                                    name: resolved_name,
                                    detail: final_detail,
                                    duration_secs: duration_seconds,
                                    failed,
                                });
                            }
                        }
                        _ => {}
                    }

                    if let Some(step_usage) = usage
                        && step_usage.is_non_zero()
                    {
                        let step_ctx = step_usage.context_tokens();
                        if step_ctx > 0 {
                            latest_step_context_tokens = Some(step_ctx);
                        }
                        step_usages.insert(step_index, step_usage);
                        live_usage = compute_live_usage(
                            &base_usage,
                            &step_usages,
                            latest_step_context_tokens.unwrap_or(base_usage.context_tokens),
                        );
                        emit(StreamTurnEvent::Usage(live_usage.clone()));
                    }
                }
                ParsedWireEvent::Result {
                    conversation_id: res_cid,
                    status,
                    response,
                    duration_seconds,
                    num_turns,
                    usage,
                    error,
                } => {
                    if let Some(cid) = res_cid
                        && !cid.is_empty()
                    {
                        conversation_id = Some(cid);
                    }

                    let ok = status.eq_ignore_ascii_case("SUCCESS");
                    if !ok {
                        let err_msg = error
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string)
                            .unwrap_or_else(|| {
                                let stderr_note = guard_warm.as_mut().stderr_snippet();
                                if stderr_note.is_empty() {
                                    format!("agy turn failed with status {status:?}")
                                } else {
                                    format!("agy turn failed with status {status:?}: {stderr_note}")
                                }
                            });
                        drop(guard_warm);
                        self.clear_session_state_if_generation(turn_generation);
                        emit(StreamTurnEvent::Error(err_msg.clone()));
                        return Err(CopilotError::Llm(err_msg));
                    }

                    let reply = if !response.trim().is_empty() {
                        response.trim().to_string()
                    } else {
                        streamed_reply.trim().to_string()
                    };

                    let duration_secs = duration_seconds
                        .filter(|d| d.is_finite() && *d > 0.0)
                        .unwrap_or_else(|| turn_started.elapsed().as_secs_f64());

                    let final_usage = finalize_turn_usage(
                        &base_usage,
                        &live_usage,
                        usage.as_ref(),
                        latest_step_context_tokens,
                        num_turns,
                    );

                    emit(StreamTurnEvent::Usage(final_usage.clone()));
                    emit(StreamTurnEvent::TurnDone {
                        reply: reply.clone(),
                        usage: final_usage.clone(),
                        duration_secs,
                        conversation_id: conversation_id.clone(),
                    });

                    // Persist DeskState action log + FTS5 episodic history best-effort.
                    self.record_turn_memory(
                        &target_host,
                        opts.focused_app.as_deref(),
                        opts.focused_window.as_deref(),
                        &validated_model,
                        trimmed_prompt,
                        &tools_used,
                        &reply,
                    );

                    // Park warm child back if no reset / model switch occurred mid-turn.
                    let mut warm = guard_warm.disarm();
                    warm.turns_completed = warm.turns_completed.saturating_add(1);
                    let obsolete_warm = {
                        let mut guard = self
                            .state
                            .lock()
                            .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
                        if guard.generation != turn_generation
                            || guard.model != warm.model
                            || guard.effort != warm.effort
                        {
                            Some(warm)
                        } else {
                            guard.conversation_id.clone_from(&conversation_id);
                            guard.usage = final_usage.clone();
                            guard.last_turn_at = Some(self.clock.now());
                            guard.warm = Some(warm);
                            None
                        }
                    };
                    if let Some(stale) = obsolete_warm {
                        run_blocking_aware(move || stale.terminate());
                    }

                    return Ok(StreamTurnOutcome {
                        reply,
                        model: validated_model,
                        effort,
                        conversation_id,
                        usage: final_usage,
                        duration_secs,
                        tools_used,
                        session_restarted,
                    });
                }
            }
        }
    }

    fn clear_session_state_if_generation(&self, expected_generation: u64) {
        if let Ok(mut guard) = self.state.lock()
            && guard.generation == expected_generation
        {
            guard.conversation_id = None;
            guard.usage = SessionUsage::default();
            guard.last_turn_at = None;
            guard.warm = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_turn_memory(
        &self,
        host: &str,
        focused_app: Option<&str>,
        focused_window: Option<&str>,
        model: &str,
        prompt: &str,
        tools_used: &[String],
        reply: &str,
    ) {
        let pointer_window = match (
            focused_app.map(str::trim).filter(|s| !s.is_empty()),
            focused_window.map(str::trim).filter(|s| !s.is_empty()),
        ) {
            (Some(app), Some(title)) => Some(format!("{app}: {title}")),
            (Some(app), None) => Some(app.to_string()),
            (None, Some(title)) => Some(title.to_string()),
            (None, None) => None,
        };
        if pointer_window.is_some() || !host.is_empty() {
            let _ =
                self.memory
                    .set_last_pointers(Some(host), pointer_window.as_deref(), None, None);
        }

        let rung = if tools_used.is_empty() {
            ExecutionRung::DirectReply
        } else {
            ExecutionRung::Cli
        };
        let tool_tag = if tools_used.is_empty() {
            String::new()
        } else {
            format!(" [{}]", tools_used.join(", "))
        };
        let action_summary = sanitize_text(
            &format!("agy ({model}){tool_tag}: {prompt}"),
            MAX_ACTION_SUMMARY_CHARS,
        );
        if !action_summary.is_empty()
            && let Err(err) = self.memory.record_action(rung, action_summary, true)
        {
            tracing::warn!(error = %err, "failed recording stream turn action in DeskState");
        }

        let last_pr = self.memory.load_desk_state().ok().and_then(|ds| ds.last_pr);
        let tools_text = if tools_used.is_empty() {
            "none".to_string()
        } else {
            tools_used.join(", ")
        };
        let episode_summary = format!(
            "Prompt: {} | Tools: {} | Reply: {}",
            sanitize_text(prompt, MAX_EPISODE_SNIPPET_CHARS),
            sanitize_text(&tools_text, 120),
            sanitize_text(reply, MAX_EPISODE_SNIPPET_CHARS),
        );
        let record = EpisodicRecord {
            id: 0,
            timestamp: self.clock.now(),
            app: focused_app.map(ToString::to_string),
            host: host.to_string(),
            summary: episode_summary,
            thread_id: None,
            pr_url: last_pr,
            board_id: None,
        };
        if let Err(err) = self.memory.record_episode(&record) {
            tracing::warn!(error = %err, "failed recording stream turn episode in history.db");
        }
    }
}

enum WriteTurnError {
    Cancelled,
    TimedOut(String),
    Io(String),
}

async fn write_turn_with_cancel(
    warm: &WarmProcess,
    payload: &str,
    stop: &AtomicBool,
    deadline: Instant,
    timeout: Duration,
) -> Result<(), WriteTurnError> {
    if stop.load(Ordering::Relaxed) {
        return Err(WriteTurnError::Cancelled);
    }
    let mut ack_rx = warm
        .start_write_user_message(payload)
        .map_err(WriteTurnError::Io)?;
    loop {
        if stop.load(Ordering::Relaxed) {
            return Err(WriteTurnError::Cancelled);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(WriteTurnError::TimedOut(format!(
                "agy stream turn timed out after {}ms while writing stdin",
                timeout.as_millis()
            )));
        }
        let sleep_for = STOP_POLL_INTERVAL.min(deadline.saturating_duration_since(now));
        tokio::select! {
            biased;
            res = &mut ack_rx => {
                return match res {
                    Ok(Ok(())) => Ok(()),
                    Ok(Err(err)) => Err(WriteTurnError::Io(err)),
                    Err(_) => Err(WriteTurnError::Io("agy stdin writer exited unexpectedly".into())),
                };
            }
            () = tokio::time::sleep(sleep_for) => {}
        }
    }
}

fn compute_live_usage(
    base: &SessionUsage,
    step_usages: &BTreeMap<usize, WireUsage>,
    latest_context_tokens: u64,
) -> SessionUsage {
    let mut out = base.clone();
    for step in step_usages.values() {
        out.input_tokens = out.input_tokens.saturating_add(step.input_tokens);
        out.output_tokens = out.output_tokens.saturating_add(step.output_tokens);
        out.thinking_tokens = out.thinking_tokens.saturating_add(step.thinking_tokens);
        out.cache_read_tokens = out.cache_read_tokens.saturating_add(step.cache_read_tokens);
        out.total_tokens = out.total_tokens.saturating_add(step.effective_total());
    }
    out.context_tokens = latest_context_tokens;
    out
}

fn finalize_turn_usage(
    base: &SessionUsage,
    live: &SessionUsage,
    result_usage: Option<&WireUsage>,
    latest_step_context_tokens: Option<u64>,
    result_num_turns: usize,
) -> SessionUsage {
    let mut out = match result_usage {
        Some(res) if res.is_non_zero() => SessionUsage {
            input_tokens: res.input_tokens,
            output_tokens: res.output_tokens,
            thinking_tokens: res.thinking_tokens,
            cache_read_tokens: res.cache_read_tokens,
            total_tokens: res.effective_total(),
            context_tokens: latest_step_context_tokens.unwrap_or_else(|| res.context_tokens()),
            turn_count: base.turn_count,
        },
        _ => live.clone(),
    };
    let next_turn = base.turn_count.saturating_add(1);
    out.turn_count = result_num_turns.max(next_turn);
    out
}

fn resolve_session_cwd(override_cwd: Option<&Path>) -> PathBuf {
    if let Some(dir) = override_cwd
        && dir.is_dir()
    {
        return dir.to_path_buf();
    }
    if let Some(home) = dirs::home_dir()
        && home.is_dir()
    {
        return home;
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/tmp"))
}

fn sanitize_single_line(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = false;
    for ch in input.trim().chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = input.chars().count();
    if count <= max_chars {
        return input.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let prefix: String = input.chars().take(max_chars - 1).collect();
    format!("{prefix}…")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt as _;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use chrono::{TimeZone, Utc};
    use tempfile::TempDir;

    use super::*;
    use crate::MockClock;
    use crate::types::{
        COPILOT_MODEL_CHOICES, DEFAULT_COPILOT_MODEL, DEFAULT_SMART_COPILOT_MODEL,
        display_model_name,
    };

    fn sample_time() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 23, 4, 0, 0)
            .single()
            .expect("valid sample timestamp")
    }

    #[cfg(unix)]
    fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("create fake agy script");
        file.write_all(body.as_bytes()).expect("write script");
        file.flush().expect("flush script");
        let mut perms = fs::metadata(&path).expect("script metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x script");
        path
    }

    #[cfg(unix)]
    fn fake_agy_script(args_log: &Path, stdin_log: &Path, pid_log: &Path) -> String {
        format!(
            r###"#!/bin/sh
set -u
PID=$$
printf '%s\n' "$PID" >> "{pid_log}"
printf '%s\n' "$*" >> "{args_log}"

MODEL="gemini-4-hydrogen"
PREV=""
for arg in "$@"; do
  if [ "$PREV" = "--model" ]; then
    MODEL="$arg"
  fi
  PREV="$arg"
done

CONV_ID="conv-$PID"
printf '{{"event":"init","conversation_id":"%s","init":{{"model":"%s","cwd":"/tmp","tools":["run_command","view_file","desktop_overlay"]}}}}\n' "$CONV_ID" "$MODEL"

TURN=0
CUM_IN=0
CUM_OUT=0
CUM_THINK=0
CUM_CACHE=0
CUM_TOTAL=0

while IFS= read -r line; do
  [ -z "$line" ] && continue
  printf '%s\n' "$line" >> "{stdin_log}"
  TURN=$((TURN + 1))

  case "$line" in
    *"SLEEP_LONG"*)
      printf '{{"event":"step_update","step_update":{{"conversation_id":"%s","step_index":1,"state":"ACTIVE","step_type":"thought"}}}}\n' "$CONV_ID"
      sleep 30
      ;;
    *"HIGH_CONTEXT"*)
      STEP_IN=150000
      STEP_CACHE=5000
      STEP_OUT=40
      STEP_THINK=10
      STEP_TOTAL=150040
      ;;
    *)
      if [ "$TURN" -eq 1 ]; then
        STEP_IN=10000
        STEP_CACHE=0
      else
        STEP_IN=1200
        STEP_CACHE=9500
      fi
      STEP_OUT=25
      STEP_THINK=12
      STEP_TOTAL=$((STEP_IN + STEP_OUT))
      ;;
  esac

  CUM_IN=$((CUM_IN + STEP_IN))
  CUM_OUT=$((CUM_OUT + STEP_OUT))
  CUM_THINK=$((CUM_THINK + STEP_THINK))
  CUM_CACHE=$((CUM_CACHE + STEP_CACHE))
  CUM_TOTAL=$((CUM_TOTAL + STEP_TOTAL))

  printf '{{"event":"step_update","step_update":{{"conversation_id":"%s","step_index":%d,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{{"name":"run_command","parameters":{{"CommandLine":"git status -sb"}}}}}}}}\n' "$CONV_ID" "$((TURN * 10 + 1))"
  printf '{{"event":"step_update","step_update":{{"conversation_id":"%s","step_index":%d,"state":"DONE","step_type":"tool","tool_name":"run_command","duration_seconds":0.27,"tool_info":{{"name":"run_command","parameters":{{"CommandLine":"git status -sb"}},"output":"## main"}}}}}}\n' "$CONV_ID" "$((TURN * 10 + 1))"
  printf '{{"event":"step_update","step_update":{{"conversation_id":"%s","step_index":%d,"state":"ACTIVE","step_type":"agent_response","text_delta":"Turn %d "}}}}\n' "$CONV_ID" "$((TURN * 10 + 2))" "$TURN"
  printf '{{"event":"step_update","step_update":{{"conversation_id":"%s","step_index":%d,"state":"DONE","step_type":"agent_response","text_delta":"on %s (pid=%s)","duration_seconds":0.42,"usage":{{"input_tokens":%d,"output_tokens":%d,"thinking_tokens":%d,"cache_read_tokens":%d,"total_tokens":%d}}}}}}\n' "$CONV_ID" "$((TURN * 10 + 2))" "$MODEL" "$PID" "$STEP_IN" "$STEP_OUT" "$STEP_THINK" "$STEP_CACHE" "$STEP_TOTAL"
  printf '{{"event":"result","result":{{"conversation_id":"%s","status":"SUCCESS","response":"Turn %d on %s (pid=%s)\\n","duration_seconds":0.75,"num_turns":%d,"usage":{{"input_tokens":%d,"output_tokens":%d,"thinking_tokens":%d,"cache_read_tokens":%d,"total_tokens":%d}}}}}}\n' "$CONV_ID" "$TURN" "$MODEL" "$PID" "$TURN" "$CUM_IN" "$CUM_OUT" "$CUM_THINK" "$CUM_CACHE" "$CUM_TOTAL"
done
"###,
            pid_log = pid_log.display(),
            args_log = args_log.display(),
            stdin_log = stdin_log.display(),
        )
    }

    #[cfg(unix)]
    fn process_is_running(pid: u32) -> bool {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    #[test]
    fn model_choices_and_display_names() {
        assert_eq!(DEFAULT_COPILOT_MODEL, "gemini-4-hydrogen");
        assert_eq!(DEFAULT_SMART_COPILOT_MODEL, "gemini-4-neon");
        assert_eq!(COPILOT_MODEL_CHOICES.len(), 4);
        assert_eq!(display_model_name("gemini-4-hydrogen"), "Hydrogen (Fast)");
        assert_eq!(display_model_name("gemini-helium"), "Helium (Fast)");
        assert_eq!(display_model_name("gemini-helium-low"), "Helium Low");
        assert_eq!(display_model_name("gemini-helium-high"), "Helium High");
        assert_eq!(display_model_name("gemini-4-carbon"), "Carbon");
        assert_eq!(display_model_name("gemini-4-neon"), "Neon (Smart)");
        assert_eq!(display_model_name("gemini-4-helium-pro"), "Helium Pro");
        assert_eq!(display_model_name("gemini-3-flash"), "gemini-3-flash");
    }

    #[test]
    fn parse_ndjson_protocol_events_and_noise() {
        // Blank and non-JSON noise lines are ignored.
        assert_eq!(parse_agy_stream_line(""), None);
        assert_eq!(parse_agy_stream_line("   "), None);
        assert_eq!(
            parse_agy_stream_line("warning: ignoring unsupported stream input"),
            None
        );
        assert_eq!(parse_agy_stream_line("{not valid json"), None);
        assert_eq!(parse_agy_stream_line(r#"{"event":"unknown_ping"}"#), None);

        // init
        let init_line = r#"{"event":"init","conversation_id":"cid-1","init":{"model":"gemini-4-hydrogen","cwd":"/tmp","tools":["run_command","view_file"]}}"#;
        assert_eq!(
            parse_agy_stream_line(init_line),
            Some(ParsedWireEvent::Init {
                conversation_id: "cid-1".into(),
                model: "gemini-4-hydrogen".into(),
                tool_count: 2,
            })
        );

        // step_update: agent_response delta + usage
        let delta_line = r#"{"event":"step_update","step_update":{"step_index":2,"state":"DONE","step_type":"agent_response","text_delta":"Hello","duration_seconds":0.4,"usage":{"input_tokens":1200,"output_tokens":30,"thinking_tokens":10,"cache_read_tokens":9000,"total_tokens":1230}}}"#;
        match parse_agy_stream_line(delta_line) {
            Some(ParsedWireEvent::StepUpdate {
                step_index,
                state,
                step_type,
                text_delta,
                usage,
                ..
            }) => {
                assert_eq!(step_index, 2);
                assert_eq!(state, "DONE");
                assert_eq!(step_type, "agent_response");
                assert_eq!(text_delta.as_deref(), Some("Hello"));
                let usage = usage.expect("usage present");
                assert_eq!(usage.context_tokens(), 10_200);
                assert_eq!(usage.total_tokens, 1230);
            }
            other => panic!("unexpected parsed event: {other:?}"),
        }

        // step_update: tool error
        let tool_err_line = r#"{"event":"step_update","step_update":{"step_index":3,"state":"DONE","step_type":"tool","tool_name":"run_command","duration_seconds":0.15,"tool_info":{"name":"run_command","parameters":{"CommandLine":"false"},"error":"exit code 1"}}}"#;
        match parse_agy_stream_line(tool_err_line) {
            Some(ParsedWireEvent::StepUpdate {
                tool_name,
                tool_info,
                ..
            }) => {
                assert_eq!(tool_name.as_deref(), Some("run_command"));
                let ti = tool_info.expect("tool_info present");
                assert!(ti.has_error());
                assert_eq!(
                    extract_tool_detail(ti.parameters.as_ref()).as_deref(),
                    Some("false")
                );
            }
            other => panic!("unexpected parsed event: {other:?}"),
        }

        // result: success
        let result_ok = r#"{"event":"result","result":{"conversation_id":"cid-1","status":"SUCCESS","response":"All good.\n","duration_seconds":1.2,"num_turns":2,"usage":{"input_tokens":5000,"output_tokens":80,"thinking_tokens":20,"cache_read_tokens":4000,"total_tokens":5080}}}"#;
        match parse_agy_stream_line(result_ok) {
            Some(ParsedWireEvent::Result {
                conversation_id,
                status,
                response,
                num_turns,
                error,
                ..
            }) => {
                assert_eq!(conversation_id.as_deref(), Some("cid-1"));
                assert_eq!(status, "SUCCESS");
                assert_eq!(response, "All good.\n");
                assert_eq!(num_turns, 2);
                assert_eq!(error, None);
            }
            other => panic!("unexpected parsed event: {other:?}"),
        }

        // result: failure
        let result_err = r#"{"event":"result","result":{"conversation_id":"cid-1","status":"ERROR","response":"","error":"quota exceeded","duration_seconds":0.1,"num_turns":0}}"#;
        match parse_agy_stream_line(result_err) {
            Some(ParsedWireEvent::Result { status, error, .. }) => {
                assert_eq!(status, "ERROR");
                assert_eq!(error.as_deref(), Some("quota exceeded"));
            }
            other => panic!("unexpected parsed event: {other:?}"),
        }
    }

    #[test]
    fn format_tool_activity_line_and_detail_truncation() {
        assert_eq!(
            format_tool_activity_line("run_command", Some("git status -sb"), false, false, None),
            "⠋ run_command: git status -sb"
        );
        assert_eq!(
            format_tool_activity_line(
                "run_command",
                Some("git status -sb"),
                true,
                false,
                Some(0.27)
            ),
            "✓ run_command: git status -sb (0.3s)"
        );
        assert_eq!(
            format_tool_activity_line("run_command", Some("git push"), true, true, Some(1.42)),
            "✗ run_command: git push (1.4s)"
        );
        assert_eq!(
            format_tool_activity_line("list_dir", None, true, false, None),
            "✓ list_dir"
        );

        let long_cmd = "a".repeat(120);
        let detail = extract_tool_detail(Some(&json!({ "CommandLine": long_cmd })))
            .expect("detail extracted");
        assert_eq!(detail.chars().count(), MAX_TOOL_DETAIL_CHARS);
        assert!(detail.ends_with('…'));

        let nested = extract_tool_detail(Some(&json!({
            "ServerName": "desktop",
            "Arguments": { "query": "Save\nButton" }
        })))
        .expect("nested detail extracted");
        assert_eq!(nested, "Save Button");
    }

    #[test]
    fn build_agy_stream_args_uses_scoped_settings_by_default_and_opts_in_to_unsafe() {
        let mem_dir = Path::new("/tmp/copilot-mem");
        let default_args: Vec<String> =
            build_agy_stream_args("gemini-4-hydrogen", LlmEffort::Low, false, Some(mem_dir))
                .into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
        assert!(default_args.contains(&"--mode".to_string()));
        assert!(default_args.contains(&"auto".to_string()));
        assert!(default_args.contains(&"--disable-slash-commands".to_string()));
        assert!(default_args.contains(&"--add-dir".to_string()));
        assert!(default_args.contains(&"/tmp/copilot-mem".to_string()));
        assert!(default_args.contains(&"--settings".to_string()));
        assert!(default_args.contains(&DEFAULT_AGY_PERMISSIONS_SETTINGS.to_string()));
        assert!(DEFAULT_AGY_PERMISSIONS_SETTINGS.contains("command(t3)"));
        assert!(!DEFAULT_AGY_PERMISSIONS_SETTINGS.contains("command(desktop)"));
        assert!(!default_args.contains(&"--dangerously-skip-permissions".to_string()));

        let unsafe_args: Vec<String> =
            build_agy_stream_args("gemini-4-neon", LlmEffort::High, true, None)
                .into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
        assert!(unsafe_args.contains(&"--dangerously-skip-permissions".to_string()));
        assert!(!unsafe_args.contains(&"--settings".to_string()));
        assert!(!unsafe_args.contains(&"--add-dir".to_string()));
        assert!(unsafe_args.contains(&"gemini-4-neon".to_string()));
        assert!(unsafe_args.contains(&"high".to_string()));
    }

    #[test]
    fn desktop_context_header_and_preamble_formatting() {
        assert_eq!(
            build_desktop_context_header("local", None, None, None),
            None
        );
        assert_eq!(
            build_desktop_context_header("local", Some("Safari"), Some("PR #42"), Some(4210)),
            Some(r#"[desktop-context] host=local app=Safari w=4210 window="PR #42""#.to_string())
        );

        let cfg = CopilotConfig::with_memory_dir("/tmp/example-copilot");
        let bundle = MemoryBundle {
            profile: "- Prefer concise answers.".into(),
            playbooks: vec![],
            desk_state: Default::default(),
        };
        let identity = RuntimeIdentity {
            local_hostname: Some("Workstation-Pro".into()),
            platform: "macos".into(),
            username: Some("alice".into()),
            home_dir: Some(PathBuf::from("/Users/alice")),
            cwd: Some(PathBuf::from("/Users/alice")),
            target_host: "local".into(),
            fleet_peers: vec![
                crate::types::FleetPeerSummary {
                    name: "local".into(),
                    host_name: Some("Workstation-Pro".into()),
                    online: true,
                },
                crate::types::FleetPeerSummary {
                    name: "laptop".into(),
                    host_name: Some("Laptop-Air".into()),
                    online: true,
                },
            ],
        };
        let preamble = build_turn1_preamble(&bundle, &cfg, Some(&identity));
        assert!(preamble.contains("[copilot-session]"));
        assert!(preamble.contains("## Runtime"));
        assert!(preamble.contains("local_machine: Workstation-Pro (macos)"));
        assert!(
            preamble
                .contains("fleet: local (Workstation-Pro, online), laptop (Laptop-Air, online)")
        );
        assert!(preamble.contains("profile_path: /tmp/example-copilot/profile.md"));
        assert!(preamble.contains("writable inside the sandbox via `--add-dir`"));
        assert!(preamble.contains("t3 thread list --json"));
        assert!(preamble.contains("Standing Profile"));
        assert!(preamble.contains("Prefer concise answers."));
        assert!(!preamble.contains("Matched Playbooks"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn warm_session_lazy_spawn_multi_turn_reuse_events_and_memory() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy.sh",
            &fake_agy_script(&args_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        memory
            .append_profile_rule("Prefer Guide Mode over clicking")
            .expect("append profile rule");

        let session = AgyStreamSession::new(cfg, clock, memory.clone());

        // Lazy spawn: no process before Turn 1.
        assert!(!session.is_warm());
        assert_eq!(session.child_pid(), None);
        assert!(!pid_log.exists());

        let events: Arc<Mutex<Vec<StreamTurnEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let events_cb = Arc::clone(&events);
        let stop = AtomicBool::new(false);

        let opts1 = StreamTurnOptions {
            host: Some("local".into()),
            focused_app: Some("Terminal".into()),
            focused_window: Some("cargo test".into()),
            cwd: Some(tmp.path().to_path_buf()),
            timeout_ms: Some(10_000),
            on_event: Some(Arc::new(move |ev| {
                events_cb.lock().expect("events lock").push(ev);
            })),
            ..StreamTurnOptions::default()
        };

        let out1 = session
            .send_turn("Check git status", opts1, &stop)
            .await
            .expect("turn 1 succeeds");
        assert!(out1.session_restarted);
        assert_eq!(out1.model, DEFAULT_COPILOT_MODEL);
        assert_eq!(out1.usage.turn_count, 1);
        assert_eq!(out1.usage.context_tokens, 10_000);
        assert_eq!(out1.tools_used, vec!["run_command".to_string()]);

        let pid1 = session.child_pid().expect("warm child alive after turn 1");
        assert!(session.is_warm());

        // Verify Turn 1 streamed Init, ToolStart, ToolDone, TextDelta, Usage, TurnDone.
        {
            let recorded = events.lock().expect("events lock");
            assert!(recorded.iter().any(|e| matches!(
                e,
                StreamTurnEvent::Init { model, tool_count: 3, .. } if model == "gemini-4-hydrogen"
            )));
            assert!(recorded.iter().any(|e| matches!(
                e,
                StreamTurnEvent::ToolStart { name, detail: Some(d), .. }
                    if name == "run_command" && d == "git status -sb"
            )));
            assert!(recorded.iter().any(|e| matches!(
                e,
                StreamTurnEvent::ToolDone { name, failed: false, .. } if name == "run_command"
            )));
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, StreamTurnEvent::TextDelta(_)))
            );
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, StreamTurnEvent::Usage(_)))
            );
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, StreamTurnEvent::TurnDone { .. }))
            );
        }

        // Turn 2 reuses the exact same warm child PID and sees KV cache context tokens.
        let out2 = session
            .send_turn(
                "Follow up",
                StreamTurnOptions {
                    focused_app: Some("Terminal".into()),
                    focused_window: Some("cargo test".into()),
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 2 succeeds");
        assert!(!out2.session_restarted);
        assert_eq!(session.child_pid(), Some(pid1));
        assert_eq!(out2.usage.turn_count, 2);
        // Step 2 had 1200 input + 9500 cache_read = 10700 live context tokens (not cumulative 20700).
        assert_eq!(out2.usage.context_tokens, 10_700);
        assert_eq!(out2.usage.cache_read_tokens, 9_500);
        assert_eq!(out2.usage.input_tokens, 11_200);

        // Verify only 1 process was spawned across both turns.
        let pids: Vec<String> = fs::read_to_string(&pid_log)
            .expect("read pid log")
            .lines()
            .map(ToString::to_string)
            .collect();
        assert_eq!(pids.len(), 1);
        assert_eq!(pids[0], pid1.to_string());

        // Verify Turn 1 included the preamble + profile + desktop-context, while Turn 2 only sent desktop-context.
        let stdin_lines: Vec<String> = fs::read_to_string(&stdin_log)
            .expect("read stdin log")
            .lines()
            .map(ToString::to_string)
            .collect();
        assert_eq!(stdin_lines.len(), 2);
        assert!(stdin_lines[0].contains("[copilot-session]"));
        assert!(stdin_lines[0].contains("Prefer Guide Mode over clicking"));
        assert!(stdin_lines[0].contains("[desktop-context]"));
        assert!(!stdin_lines[1].contains("[copilot-session]"));
        assert!(stdin_lines[1].contains("[desktop-context]"));

        // Verify DeskState action log and SQLite FTS5 episodic history were recorded.
        let ds = memory.load_desk_state().expect("load desk state");
        assert_eq!(ds.recent_actions.len(), 2);
        let hits = memory
            .search_episodes("run_command", None, None, 5)
            .expect("search episodes");
        assert!(!hits.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn idle_auto_reset_and_context_threshold_spawn_fresh_pid() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy.sh",
            &fake_agy_script(&args_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        cfg.idle_reset_secs = 60;
        cfg.auto_reset_context_tokens = 120_000;

        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock.clone(), memory);
        let stop = AtomicBool::new(false);

        let opts = || StreamTurnOptions {
            cwd: Some(tmp.path().to_path_buf()),
            timeout_ms: Some(10_000),
            ..StreamTurnOptions::default()
        };

        let out1 = session
            .send_turn("Turn one", opts(), &stop)
            .await
            .expect("turn 1");
        assert!(out1.session_restarted);
        let pid1 = session.child_pid().expect("pid 1");

        // Advance MockClock past idle_reset_secs -> next turn must spawn a fresh PID.
        clock.advance(chrono::Duration::seconds(61));
        let out2 = session
            .send_turn("HIGH_CONTEXT prompt", opts(), &stop)
            .await
            .expect("turn 2");
        assert!(out2.session_restarted);
        let pid2 = session.child_pid().expect("pid 2");
        assert_ne!(pid1, pid2);
        assert!(out2.usage.context_tokens >= 120_000);

        // Next turn exceeds auto_reset_context_tokens -> spawns a third fresh PID.
        let out3 = session
            .send_turn("After high context", opts(), &stop)
            .await
            .expect("turn 3");
        assert!(out3.session_restarted);
        let pid3 = session.child_pid().expect("pid 3");
        assert_ne!(pid2, pid3);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn set_model_recycles_warm_process_and_passes_new_model_flag() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy.sh",
            &fake_agy_script(&args_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory);
        let stop = AtomicBool::new(false);

        let opts = || StreamTurnOptions {
            cwd: Some(tmp.path().to_path_buf()),
            timeout_ms: Some(10_000),
            ..StreamTurnOptions::default()
        };

        let out1 = session
            .send_turn("Hello hydrogen", opts(), &stop)
            .await
            .expect("turn 1");
        assert_eq!(out1.model, "gemini-4-hydrogen");
        let pid1 = session.child_pid().expect("pid 1");

        // Invalid non-Gemini model is rejected without killing the warm process.
        assert!(matches!(
            session.set_model("gpt-5"),
            Err(CopilotError::Config(_))
        ));
        assert_eq!(session.child_pid(), Some(pid1));

        // Valid model switch terminates warm child and launches with --model gemini-4-neon.
        session
            .set_model("gemini-4-neon")
            .expect("switch to gemini-4-neon");
        assert!(!session.is_warm());
        assert_eq!(session.model(), "gemini-4-neon");

        let out2 = session
            .send_turn("Hello neon", opts(), &stop)
            .await
            .expect("turn 2");
        assert!(out2.session_restarted);
        assert_eq!(out2.model, "gemini-4-neon");
        let pid2 = session.child_pid().expect("pid 2");
        assert_ne!(pid1, pid2);

        let args_lines: Vec<String> = fs::read_to_string(&args_log)
            .expect("read args log")
            .lines()
            .map(ToString::to_string)
            .collect();
        assert_eq!(args_lines.len(), 2);
        assert!(args_lines[0].contains("--model gemini-4-hydrogen"));
        assert!(args_lines[0].contains("--settings"));
        assert!(!args_lines[0].contains("--dangerously-skip-permissions"));
        assert!(args_lines[1].contains("--model gemini-4-neon"));
        assert!(args_lines[1].contains("--settings"));
        assert!(!args_lines[1].contains("--dangerously-skip-permissions"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn reset_terminates_warm_process_and_zeroes_usage() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy.sh",
            &fake_agy_script(&args_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory.clone());
        let stop = AtomicBool::new(false);

        session
            .send_turn(
                "Populate session",
                StreamTurnOptions {
                    focused_window: Some("Editor".into()),
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 1");

        let pid = session.child_pid().expect("pid running");
        assert!(process_is_running(pid));
        assert!(session.usage().total_tokens > 0);
        assert!(session.conversation_id().is_some());

        session.reset().expect("reset session");
        assert!(!session.is_warm());
        assert_eq!(session.child_pid(), None);
        assert_eq!(session.usage(), SessionUsage::default());
        assert_eq!(session.conversation_id(), None);
        assert!(!process_is_running(pid));

        let ds = memory.load_desk_state().expect("desk state after reset");
        assert_eq!(ds.last_window, None);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stop_flag_cancels_in_flight_turn_quickly_and_recovers() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy.sh",
            &fake_agy_script(&args_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = Arc::new(AgyStreamSession::new(cfg, clock, memory));

        let stop = Arc::new(AtomicBool::new(false));
        let stop_trigger = Arc::clone(&stop);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            stop_trigger.store(true, Ordering::Relaxed);
        });

        let started = Instant::now();
        let res = session
            .send_turn(
                "SLEEP_LONG please",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(15_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await;
        assert!(
            matches!(res, Err(CopilotError::Cancelled(_))),
            "expected Cancelled, got {res:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "cancellation took too long: {:?}",
            started.elapsed()
        );
        assert!(!session.is_warm());

        // Subsequent turn with cleared stop flag spawns fresh and succeeds.
        let fresh_stop = AtomicBool::new(false);
        let recovered = session
            .send_turn(
                "Back to normal",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &fresh_stop,
            )
            .await
            .expect("recovery turn succeeds");
        assert!(recovered.session_restarted);
        assert_eq!(recovered.usage.turn_count, 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drop_cleans_up_warm_child_process() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy.sh",
            &fake_agy_script(&args_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let stop = AtomicBool::new(false);

        let pid = {
            let session = AgyStreamSession::new(cfg, clock, memory);
            session
                .send_turn(
                    "Stay warm until drop",
                    StreamTurnOptions {
                        cwd: Some(tmp.path().to_path_buf()),
                        timeout_ms: Some(10_000),
                        ..StreamTurnOptions::default()
                    },
                    &stop,
                )
                .await
                .expect("turn 1");
            let pid = session.child_pid().expect("pid alive");
            assert!(process_is_running(pid));
            pid
        };

        // After Drop, the warm child process must be gone (no orphan process).
        assert!(!process_is_running(pid));
    }

    #[test]
    fn desktop_context_header_strips_bidi_and_caps_length() {
        let evil_title = format!("Tab \u{202E}spoofed\u{2066} {}", "x".repeat(300));
        let header =
            build_desktop_context_header("local", Some("Browser"), Some(&evil_title), None)
                .expect("header present");
        assert!(!header.contains('\u{202E}'));
        assert!(!header.contains('\u{2066}'));
        assert!(header.len() < 260);
    }

    #[test]
    fn finalize_usage_preserves_nonzero_step_context_across_output_only_step() {
        let base = SessionUsage::default();
        let live = SessionUsage {
            input_tokens: 130_000,
            output_tokens: 45,
            thinking_tokens: 10,
            cache_read_tokens: 0,
            total_tokens: 130_045,
            context_tokens: 130_000,
            turn_count: 0,
        };
        let result_usage = WireUsage {
            input_tokens: 130_000,
            output_tokens: 45,
            thinking_tokens: 10,
            cache_read_tokens: 0,
            total_tokens: 130_045,
        };
        // Non-zero step context tokens win over cumulative result usage, while
        // an output-only step (input=0, cache_read=0) never overwrites it with 0.
        let finalized = finalize_turn_usage(&base, &live, Some(&result_usage), Some(130_000), 1);
        assert_eq!(finalized.context_tokens, 130_000);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn trimmed_config_model_reuses_warm_child_and_resets_state_on_abort() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy.sh",
            &fake_agy_script(&args_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        cfg.model = " gemini-4-hydrogen ".to_string();
        cfg.validate().expect("trimmed model passes validation");

        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = Arc::new(AgyStreamSession::new(cfg, clock, memory));
        let stop = AtomicBool::new(false);

        let out1 = session
            .send_turn(
                "Turn 1",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 1");
        let pid1 = session.child_pid().expect("warm child parked after turn 1");
        assert_eq!(out1.model, "gemini-4-hydrogen");

        let out2 = session
            .send_turn(
                "Turn 2",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 2");
        assert!(!out2.session_restarted);
        assert_eq!(session.child_pid(), Some(pid1));

        // Dropping an in-flight turn future (e.g. via tokio::time::timeout)
        // must both kill the child and clear stale usage/conversation_id.
        let timed = tokio::time::timeout(
            Duration::from_millis(120),
            session.send_turn(
                "SLEEP_LONG abort test",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(15_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            ),
        )
        .await;
        assert!(timed.is_err(), "outer timeout should abort send_turn");
        assert!(!session.is_warm());
        assert_eq!(session.usage(), SessionUsage::default());
        assert_eq!(session.conversation_id(), None);
        assert!(!process_is_running(pid1));
    }
}
