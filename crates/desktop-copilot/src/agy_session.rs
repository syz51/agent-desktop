//! Warm persistent `agy acp --stdio` (JSON-RPC 2.0) session engine for Tier 2
//! `desktop-copilot`.
//!
//! Guarantees:
//! - **Zero idle token burn, lazy spawn & optional 0-token pre-warm:**
//!   [`AgyStreamSession::new`] spawns no child process. Callers may either let
//!   [`AgyStreamSession::send_turn`] spawn lazily on Turn 1 or call
//!   [`AgyStreamSession::prewarm`] in the background to complete the 0-token
//!   ACP handshake (`initialize` → `session/new` → `session/set_config_option`)
//!   ahead of time so remote HTTP MCP servers (such as `t3-code`) finish
//!   connecting before Turn 1. Between turns the warm process stays parked
//!   blocked on `stdin` (0 tokens, 0% CPU, instant follow-up turns with
//!   server-side KV cache hits).
//! - **Bounded remote HTTP MCP readiness settle:** when Turn 1 sends its first
//!   `session/prompt` and enabled remote HTTP MCP servers exist in
//!   `~/.gemini/config/mcp_config.json`, waits only the remaining portion of
//!   `http_mcp_settle_ms` since `session/new` completed (0 ms delay once
//!   pre-warmed past the window, instantly cancellable via `stop`).
//! - **Hot config switching:** [`AgyStreamSession::set_model`] and
//!   [`AgyStreamSession::set_effort`] update the live ACP session in-place via
//!   `session/set_config_option` without restarting `agy acp` (falling back to
//!   respawn only if the live RPC fails or the child exited).
//! - **True in-band cancellation:** tripping `stop: &AtomicBool` sends a
//!   JSON-RPC `session/cancel` notification and waits up to a short grace window
//!   for `stopReason: "cancelled"`, keeping the warm process and KV cache alive
//!   for subsequent turns (falling back to process-group termination only on
//!   timeout or I/O failure).
//! - **Scoped permission enforcement:** handles server-to-client
//!   `session/request_permission` requests with a pure auto-allow policy for
//!   safe MCP servers (`desktop`, `t3-code`, `board`, `gemini-notebook`),
//!   read-only tools, and writes strictly inside `memory_dir`, routing all other
//!   requests through an optional [`PermissionPromptHandler`] (defaulting to
//!   safe `Deny` when headless unless `unsafe_skip_permissions` is enabled).
//! - **Persistent memory & telemetry:** records completed, cancelled, and failed
//!   turns with extracted pointers (`thread_id`, `pr_url`, `board_id`),
//!   auto-registered T3 threads, accurate [`ExecutionRung`] classification,
//!   passive SQLite WAL checkpointing on reset/drop, and `spawn_ms`/`ttft_ms`/
//!   `total_ms` phase telemetry.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use desktop_core::Clock;
use desktop_proto::sanitize_text;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Notify, oneshot};

use crate::memory::{
    MemoryStore, is_excluded_recent_file_path, is_subagent_thread_id, is_terminal_thread_status,
    prune_stale_active_threads,
};
use crate::t3_runner::{run_blocking_aware, terminate_child_tree};
use crate::thread_runner::BoardHostThreadRunner;
use crate::tts::track::{DualTrackConfig, DualTrackDemuxer, DualTrackMode, split_dual_track_reply};
pub use crate::types::DEFAULT_HTTP_MCP_SETTLE_MS;
use crate::types::{
    CopilotConfig, CopilotError, EpisodicRecord, ExecutionRung, LEGACY_COCKPIT_MCP_SERVERS,
    LlmEffort, McpServerSpec, MemoryBundle, RuntimeIdentity, SandboxMode, TrackedThread,
    TtsAckMode, TtsSpokenMode, display_model_name, is_local_t3_environment_id,
    normalize_remote_environment_id, resolve_default_agy, validate_gemini_model,
    validate_sandbox_allow_rule,
};

/// Maximum recursion depth when parsing JSON-encoded string payloads inside
/// ACP tool inputs/outputs (e.g. `call_mcp_tool` `rawOutput.output`).
const MAX_JSON_STRING_PARSE_DEPTH: usize = 4;

/// Maximum character budget for rendering cached `known_t3_projects` in the
/// Turn 1 preamble (keeps the line compact even at the 32-project cap).
const MAX_PREAMBLE_KNOWN_PROJECTS_CHARS: usize = 600;

/// Maximum character budget for rendering the compact `Working Context` line
/// (`last_thread` + `recent_files`) in the Turn 1 preamble.
const MAX_PREAMBLE_WORKING_CONTEXT_CHARS: usize = 512;

/// Maximum bytes read from a local spilled T3 tool output file
/// (`saved to: file://...`) when extracting project metadata.
const MAX_SPILLED_T3_OUTPUT_BYTES: usize = 128 * 1024;

/// Legacy scoped permissions JSON constant kept for API compatibility.
///
/// Under ACP (`agy acp --stdio`), tool permissions are enforced dynamically in
/// [`is_auto_allowed_permission`] when handling `session/request_permission`.
pub const DEFAULT_AGY_PERMISSIONS_SETTINGS: &str = r#"{"permissions":{"allow":["mcp(desktop/*)","mcp(board/*)","mcp(gemini-notebook/*)","command(t3)"]}}"#;

/// Default timeout for a single streaming turn (5 minutes).
pub const DEFAULT_STREAM_TURN_TIMEOUT_MS: u64 = 300_000;

/// Grace window to wait for `agy acp` to acknowledge an in-band `session/cancel`
/// before falling back to process-group termination.
const CANCEL_GRACE_TIMEOUT: Duration = Duration::from_millis(3_000);

/// Timeout for live `session/set_config_option` calls invoked from synchronous
/// `set_model` / `set_effort`.
const CONFIG_OPTION_TIMEOUT: Duration = Duration::from_secs(5);

/// Timeout for zero-token background [`AgyStreamSession::prewarm`] handshakes.
const PREWARM_TIMEOUT: Duration = Duration::from_secs(30);

/// Polling cadence for checking `stop: &AtomicBool` and turn deadlines while waiting on stdout.
const STOP_POLL_INTERVAL: Duration = Duration::from_millis(25);

/// Maximum bytes retained from the child's stderr tail for error diagnostics.
const MAX_STDERR_TAIL_BYTES: usize = 16_384;

/// Maximum character length of a formatted 1-line tool detail summary.
const MAX_TOOL_DETAIL_CHARS: usize = 72;

/// Maximum characters included in recorded episodic prompt/reply snippets.
const MAX_EPISODE_SNIPPET_CHARS: usize = 160;

/// Maximum characters for a `DeskState` action log summary.
const MAX_ACTION_SUMMARY_CHARS: usize = 220;

/// Maximum characters for the outcome/reply snippet inside an action log entry.
const MAX_ACTION_OUTCOME_CHARS: usize = 96;

/// ACP protocol version negotiated during `initialize`.
const ACP_PROTOCOL_VERSION: u32 = 1;

/// Optional callback invoked in real time as [`StreamTurnEvent`]s arrive.
pub type StreamEventCallback = Arc<dyn Fn(StreamTurnEvent) + Send + Sync>;

/// Incoming tool permission request received from `agy acp` via
/// `session/request_permission`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionRequest {
    pub id: String,
    pub tool_name: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
}

/// Decision returned by a [`PermissionPromptHandler`] for a permission request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionDecision {
    Allow,
    Deny,
    Cancel,
}

/// Callback invoked when `agy acp` requests permission for a non-allowlisted
/// tool action.
///
/// The second argument is a shared stop flag that flips to `true` if the turn
/// is cancelled or times out while the handler is waiting on a user decision.
pub type PermissionPromptHandler =
    Arc<dyn Fn(PermissionRequest, Arc<AtomicBool>) -> PermissionDecision + Send + Sync>;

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
    /// Latest step's live context window occupancy (`used` or `input_tokens + cache_read_tokens`).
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
    /// Incremental spoken-track chunk routed to local TTS (distinct from display Markdown).
    SpokenDelta(String),
    /// Signals that the current spoken-track segment closed (`</spoken>` or fallback cutoff)
    /// so TTS can flush its final clause immediately while display text finishes streaming.
    SpokenDone,
    /// Transient pre-tool spoken acknowledgement emitted at a tool boundary so the HUD can
    /// render it briefly without appending it to the permanent Markdown reply or `history.db`.
    SpokenAck(String),
    /// Signals that post-tool output has started so TTS can drop any queued or in-flight
    /// ephemeral acknowledgements without interrupting final answer speech.
    SpokenSupersede,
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
    /// Working directory for spawning a fresh `agy` process (`None` defaults to `memory_dir`,
    /// falling back to `$HOME` then `current_dir` only if `memory_dir` does not exist).
    pub cwd: Option<PathBuf>,
    /// Per-turn timeout in milliseconds (`None` uses [`DEFAULT_STREAM_TURN_TIMEOUT_MS`]).
    pub timeout_ms: Option<u64>,
    /// When true, activate the spoken TTS track for this turn (`voice=on` in `[desktop-context]`
    /// for summary mode, plus `SpokenDelta` / `SpokenDone` streaming events).
    pub voice_mode: bool,
    /// Optional per-turn override for `[tts].spoken_mode` (`None` inherits `config.tts.spoken_mode`).
    pub spoken_mode: Option<TtsSpokenMode>,
    /// Optional per-turn override for `[tts].max_fallback_chars` (`None` inherits `config.tts.max_fallback_chars`).
    pub max_fallback_chars: Option<usize>,
    /// Optional per-turn override for `[tts].ack_mode` (`None` inherits `config.tts.ack_mode`).
    pub ack_mode: Option<TtsAckMode>,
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
            .field("voice_mode", &self.voice_mode)
            .field("spoken_mode", &self.spoken_mode)
            .field("max_fallback_chars", &self.max_fallback_chars)
            .field("ack_mode", &self.ack_mode)
            .field("has_on_event", &self.on_event.is_some())
            .finish()
    }
}

/// Final summary returned after [`AgyStreamSession::send_turn`] succeeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamTurnOutcome {
    pub reply: String,
    /// Concise spoken-track text extracted or generated for this turn when `voice_mode` was active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spoken_reply: Option<String>,
    pub model: String,
    pub effort: LlmEffort,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
    pub usage: SessionUsage,
    pub duration_secs: f64,
    #[serde(default)]
    pub tools_used: Vec<String>,
    /// `true` when this turn spawned a fresh `agy acp` process (first turn or after reset).
    pub session_restarted: bool,
    /// Wall-clock milliseconds spent spawning `agy acp` and completing the ACP handshake (`None` on warm reuse).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawn_ms: Option<u64>,
    /// Wall-clock milliseconds from turn start to the first streamed text delta or tool event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    /// Total wall-clock milliseconds elapsed for the turn.
    #[serde(default)]
    pub total_ms: u64,
}

// ---------------------------------------------------------------------------
// CLI argument builders, permission policy & formatting helpers
// ---------------------------------------------------------------------------

/// Build the exact CLI argument list for spawning a warm `agy acp --stdio`
/// process.
///
/// Always launches `agy acp --stdio` (plus `--add-dir <memory_dir>` when
/// provided so Copilot can read/update its own memory files inside the
/// sandbox). Only appends `--dangerously-skip-permissions` when explicitly
/// opted in via `unsafe_skip_permissions == true`.
///
/// Model, reasoning effort (`thought_level`), and execution mode (`auto`) are
/// configured dynamically over JSON-RPC via `session/set_config_option`.
#[must_use]
pub fn build_agy_acp_args(
    unsafe_skip_permissions: bool,
    memory_dir: Option<&Path>,
) -> Vec<OsString> {
    build_agy_acp_args_with_extra_dirs(unsafe_skip_permissions, memory_dir, &[])
}

/// Return the parent `agent-desktop` config directory when `memory_dir` uses
/// the standard `.../agent-desktop/copilot` layout so `agy acp` can inspect
/// `copilot.toml` and `voice/` without hitting macOS Seatbelt errors while
/// keeping custom/temp `memory_dir` paths isolated.
#[must_use]
pub fn infer_agent_desktop_config_dir(memory_dir: &Path) -> Option<&Path> {
    if memory_dir.file_name() != Some(OsStr::new("copilot")) {
        return None;
    }
    let parent = memory_dir.parent()?;
    if parent.file_name() == Some(OsStr::new("agent-desktop")) {
        Some(parent)
    } else {
        None
    }
}

/// Reason a warm session is eligible for proactive background recycle & pre-warm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionRecycleReason {
    /// Warm session exceeded its effective idle reset threshold.
    IdleExpired,
    /// Warm session reached or exceeded `auto_reset_context_tokens`.
    ContextExceeded,
}

/// Compute the effective idle reset threshold in seconds for a warm session.
///
/// Heavy contexts (`context_tokens >= auto_reset_context_tokens / 2`) use an
/// accelerated threshold (`(idle_reset_secs / 3).max(1)`) so large sessions do
/// not sit idle and incur a big upstream cache-miss spike, while small warm
/// sessions stay alive for the full `idle_reset_secs`.
#[must_use]
pub fn effective_idle_reset_secs(
    idle_reset_secs: u64,
    context_tokens: u64,
    auto_reset_context_tokens: usize,
) -> u64 {
    let heavy_threshold = (auto_reset_context_tokens / 2) as u64;
    if heavy_threshold > 0 && context_tokens >= heavy_threshold {
        (idle_reset_secs / 3).max(1)
    } else {
        idle_reset_secs
    }
}

/// Build the exact CLI argument list for spawning a warm `agy acp --stdio`
/// process with optional additional `--add-dir` paths from
/// [`CopilotConfig::extra_add_dirs`].
///
/// When `memory_dir` uses the standard `.../agent-desktop/copilot` layout, its
/// parent `agent-desktop` config directory is also added (deduplicated) so
/// Copilot can read `copilot.toml` and `voice/` inside the sandbox. Existing
/// directories in `extra_add_dirs` are deduplicated against both and each other
/// using canonicalized paths when available; non-existent or non-directory
/// paths are skipped gracefully with a debug log.
#[must_use]
pub fn build_agy_acp_args_with_extra_dirs(
    unsafe_skip_permissions: bool,
    memory_dir: Option<&Path>,
    extra_add_dirs: &[PathBuf],
) -> Vec<OsString> {
    build_agy_acp_args_with_options(unsafe_skip_permissions, memory_dir, extra_add_dirs, None)
}

/// Build the exact CLI argument list for spawning a warm `agy acp --stdio`
/// process with optional extra `--add-dir` paths and an optional isolated
/// `--gemini-dir` path.
///
/// Never passes `--agent` (keeps Antigravity billing strictly at 1x).
#[must_use]
pub fn build_agy_acp_args_with_options(
    unsafe_skip_permissions: bool,
    memory_dir: Option<&Path>,
    extra_add_dirs: &[PathBuf],
    gemini_dir: Option<&Path>,
) -> Vec<OsString> {
    let mut args = vec![OsString::from("acp"), OsString::from("--stdio")];
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    if let Some(dir) = memory_dir
        && !dir.as_os_str().is_empty()
    {
        if let Some(config_dir) = infer_agent_desktop_config_dir(dir) {
            let key = fs::canonicalize(config_dir).unwrap_or_else(|_| config_dir.to_path_buf());
            if seen_dirs.insert(key) {
                args.push(OsString::from("--add-dir"));
                args.push(config_dir.as_os_str().to_os_string());
            }
        }
        let key = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        if seen_dirs.insert(key) {
            args.push(OsString::from("--add-dir"));
            args.push(dir.as_os_str().to_os_string());
        }
    }
    for dir in extra_add_dirs {
        if dir.as_os_str().is_empty() || dir.to_str().is_some_and(|s| s.trim().is_empty()) {
            continue;
        }
        if !dir.is_dir() {
            tracing::debug!(
                path = %dir.display(),
                "skipping non-existent extra_add_dir when building agy acp args"
            );
            continue;
        }
        let key = fs::canonicalize(dir).unwrap_or_else(|_| dir.clone());
        if !seen_dirs.insert(key) {
            continue;
        }
        args.push(OsString::from("--add-dir"));
        args.push(dir.as_os_str().to_os_string());
    }
    if let Some(dir) = gemini_dir
        && !dir.as_os_str().is_empty()
    {
        args.push(OsString::from("--gemini-dir"));
        args.push(dir.as_os_str().to_os_string());
    }
    if unsafe_skip_permissions {
        args.push(OsString::from("--dangerously-skip-permissions"));
    }
    args
}

/// Backward-compatible alias for [`build_agy_acp_args`].
///
/// Under ACP, `model` and `effort` are applied via `session/set_config_option`
/// after `session/new` rather than CLI flags.
#[must_use]
pub fn build_agy_stream_args(
    _model: &str,
    _effort: LlmEffort,
    unsafe_skip_permissions: bool,
    memory_dir: Option<&Path>,
) -> Vec<OsString> {
    build_agy_acp_args(unsafe_skip_permissions, memory_dir)
}

/// Return `true` iff `config_path` is readable JSON whose `mcpServers` map
/// contains at least one enabled entry (`disabled != true`) with a non-empty
/// `url` or `serverUrl` starting with `http://` or `https://`
/// (case-insensitive).
///
/// Missing, unreadable, or malformed files return `false` cleanly so MCP
/// detection can never fail a turn.
#[must_use]
pub fn has_enabled_http_mcp_servers(config_path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    let Some(servers) = parsed.get("mcpServers").and_then(Value::as_object) else {
        return false;
    };
    servers.values().any(|entry| {
        let Some(obj) = entry.as_object() else {
            return false;
        };
        if obj.get("disabled").and_then(Value::as_bool) == Some(true) {
            return false;
        }
        ["url", "serverUrl"].into_iter().any(|key| {
            obj.get(key)
                .and_then(Value::as_str)
                .is_some_and(is_http_mcp_url)
        })
    })
}

fn is_http_mcp_url(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .is_some_and(|rest| !rest.is_empty())
}

fn default_source_gemini_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".gemini")
}

/// Default isolated `--gemini-dir` path for production Copilot sessions
/// (`~/.local/state/agent-desktop/agy-copilot-gemini`, respecting an absolute `XDG_STATE_HOME`).
#[must_use]
pub fn default_isolated_gemini_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_STATE_HOME") {
        let candidate = PathBuf::from(xdg);
        if candidate.is_absolute() {
            return candidate.join("agent-desktop").join("agy-copilot-gemini");
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".local")
        .join("state")
        .join("agent-desktop")
        .join("agy-copilot-gemini")
}

/// Resolve the isolated `--gemini-dir` target path for a Copilot session.
///
/// Uses [`default_isolated_gemini_dir`] for the standard `~/.config/agent-desktop/copilot`
/// layout (or when `memory_dir` is `None`), and a sibling directory outside `memory_dir`
/// (`<parent>/.<name>.agy-gemini`) for custom memory directories so tests and isolated
/// profiles never collide with user state AND never live inside sandbox-writable `memory_dir`.
#[must_use]
pub fn resolve_isolated_gemini_dir(memory_dir: Option<&Path>) -> PathBuf {
    let Some(dir) = memory_dir.filter(|p| !p.as_os_str().is_empty()) else {
        return default_isolated_gemini_dir();
    };
    let default_mem = CopilotConfig::default().memory_dir;
    if dir == default_mem {
        return default_isolated_gemini_dir();
    }
    if let (Some(parent), Some(name)) = (dir.parent(), dir.file_name())
        && !parent.as_os_str().is_empty()
    {
        let mut sibling_name = OsString::from(".");
        sibling_name.push(name);
        sibling_name.push(".agy-gemini");
        return parent.join(sibling_name);
    }
    default_isolated_gemini_dir()
}

/// Pure helper filtering a raw `mcp_config.json` document to retain ONLY entries
/// in `mcpServers` whose name matches `allowed_mcp_servers` (trimmed, case-insensitive).
///
/// Malformed JSON or missing `mcpServers` gracefully produces `{"mcpServers": {}}`.
#[must_use]
pub fn filter_mcp_config_json(raw: &str, allowed_mcp_servers: &[String]) -> Value {
    let allowlist: HashSet<String> = allowed_mcp_servers
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut filtered = serde_json::Map::new();
    if let Ok(parsed) = serde_json::from_str::<Value>(raw)
        && let Some(servers) = parsed.get("mcpServers").and_then(Value::as_object)
    {
        for (name, spec) in servers {
            if allowlist.contains(&name.trim().to_ascii_lowercase()) {
                filtered.insert(name.clone(), spec.clone());
            }
        }
    }
    json!({ "mcpServers": filtered })
}

/// Pure helper constructing Copilot's isolated `antigravity-cli/settings.json` document.
///
/// Preserves non-permission user preferences (`model`, `trustedWorkspaces`, etc.) as well as
/// any user-configured `permissions.deny` / `permissions.ask` lists from `source_settings_raw`,
/// while replacing `permissions.allow` strictly with Copilot's validated `sandbox_allow` rules
/// (deduplicated) so Copilot allowlist entries never leak into `~/.gemini/antigravity-cli/settings.json`
/// and user deny/ask guardrails are never loosened.
#[must_use]
pub fn build_isolated_settings_json(
    source_settings_raw: Option<&str>,
    sandbox_allow: &[String],
) -> Value {
    let mut root = source_settings_raw
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    let mut seen = HashSet::new();
    let mut validated_allow: Vec<Value> = Vec::new();
    for raw in sandbox_allow {
        if let Ok(normalized) = validate_sandbox_allow_rule(raw)
            && seen.insert(normalized.clone())
        {
            validated_allow.push(Value::String(normalized));
        }
    }

    let mut perms = root
        .remove("permissions")
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    perms.remove("allow");
    if !validated_allow.is_empty() {
        perms.insert("allow".to_string(), Value::Array(validated_allow));
    }
    if !perms.is_empty() {
        root.insert("permissions".to_string(), Value::Object(perms));
    }

    Value::Object(root)
}

static ISOLATED_CONFIG_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Materialize an isolated lean `--gemini-dir` for `agy acp --stdio` sessions with an empty
/// `sandbox_allow` list (see [`materialize_isolated_gemini_dir_with_sandbox_allow`]).
pub fn materialize_isolated_gemini_dir(
    source_gemini_dir: &Path,
    target_gemini_dir: &Path,
    source_mcp_config: Option<&Path>,
    allowed_mcp_servers: &[String],
) -> Result<Option<PathBuf>, CopilotError> {
    materialize_isolated_gemini_dir_with_sandbox_allow(
        source_gemini_dir,
        target_gemini_dir,
        source_mcp_config,
        allowed_mcp_servers,
        &[],
    )
}

/// Materialize an isolated lean `--gemini-dir` for `agy acp --stdio` sessions.
///
/// Behavior:
/// - If `source_gemini_dir/antigravity-cli` does not exist (e.g. fresh machine or mock-`agy`
///   test without `~/.gemini`), returns `Ok(None)` so the caller cleanly omits `--gemini-dir`.
/// - Materializes `antigravity-cli/` as a real `0700` directory symlinking all auth/state
///   entries from `source_gemini_dir/antigravity-cli/` EXCEPT `settings.json`, and writes an
///   isolated `0600` `antigravity-cli/settings.json` containing Copilot's `sandbox_allow`
///   `permissions.allow` rules (preserving user `deny`/`ask` rules without ever mutating the
///   shared `~/.gemini/antigravity-cli/settings.json`).
/// - Symlinks `antigravity-unified-session` when present, deliberately omitting `config/GEMINI.md`,
///   `config/skills/`, `config/SKILLS_CATALOG.md`, and `config/hooks.json`.
/// - Atomically writes a `0600` filtered `config/mcp_config.json` containing only entries in
///   `allowed_mcp_servers` (re-generated on every spawn/reload so edits to the user's source
///   `mcp_config.json` take effect cleanly).
/// - Uses `0700` permissions on created directories.
pub fn materialize_isolated_gemini_dir_with_sandbox_allow(
    source_gemini_dir: &Path,
    target_gemini_dir: &Path,
    source_mcp_config: Option<&Path>,
    allowed_mcp_servers: &[String],
    sandbox_allow: &[String],
) -> Result<Option<PathBuf>, CopilotError> {
    #[cfg(not(unix))]
    {
        let _ = (
            source_gemini_dir,
            target_gemini_dir,
            source_mcp_config,
            allowed_mcp_servers,
            sandbox_allow,
        );
        Ok(None)
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;

        let raw_src_cli_dir = source_gemini_dir.join("antigravity-cli");
        if !raw_src_cli_dir.exists() {
            return Ok(None);
        }

        // Canonicalize source_gemini_dir so relative paths produce valid absolute symlinks.
        let abs_source_gemini_dir = fs::canonicalize(source_gemini_dir).map_err(|err| {
            CopilotError::Config(format!(
                "failed canonicalizing source gemini dir {}: {err}",
                source_gemini_dir.display()
            ))
        })?;

        // Never risk overwriting the user's real ~/.gemini directory.
        if let Ok(canon_dst) = fs::canonicalize(target_gemini_dir)
            && abs_source_gemini_dir == canon_dst
        {
            return Ok(None);
        }

        let target_config_dir = target_gemini_dir.join("config");
        fs::create_dir_all(&target_config_dir).map_err(|err| {
            CopilotError::Config(format!(
                "failed creating isolated gemini dir {}: {err}",
                target_config_dir.display()
            ))
        })?;
        fs::set_permissions(target_gemini_dir, fs::Permissions::from_mode(0o700)).map_err(
            |err| {
                CopilotError::Config(format!(
                    "failed setting 0700 permissions on {}: {err}",
                    target_gemini_dir.display()
                ))
            },
        )?;
        fs::set_permissions(&target_config_dir, fs::Permissions::from_mode(0o700)).map_err(
            |err| {
                CopilotError::Config(format!(
                    "failed setting 0700 permissions on {}: {err}",
                    target_config_dir.display()
                ))
            },
        )?;

        // Materialize `antigravity-cli/` as a real 0700 directory with selective symlinks for all
        // auth/state entries EXCEPT `settings.json`, upgrading cleanly from legacy whole-dir symlinks.
        let src_cli_dir = abs_source_gemini_dir.join("antigravity-cli");
        let dst_cli_dir = target_gemini_dir.join("antigravity-cli");
        if let Ok(meta) = fs::symlink_metadata(&dst_cli_dir)
            && meta.file_type().is_symlink()
        {
            fs::remove_file(&dst_cli_dir).map_err(|err| {
                CopilotError::Config(format!(
                    "failed upgrading legacy antigravity-cli symlink {}: {err}",
                    dst_cli_dir.display()
                ))
            })?;
        }
        fs::create_dir_all(&dst_cli_dir).map_err(|err| {
            CopilotError::Config(format!(
                "failed creating isolated antigravity-cli dir {}: {err}",
                dst_cli_dir.display()
            ))
        })?;
        fs::set_permissions(&dst_cli_dir, fs::Permissions::from_mode(0o700)).map_err(|err| {
            CopilotError::Config(format!(
                "failed setting 0700 permissions on {}: {err}",
                dst_cli_dir.display()
            ))
        })?;

        let mut active_cli_entries: HashSet<OsString> = HashSet::new();
        active_cli_entries.insert(OsString::from("settings.json"));
        if let Ok(entries) = fs::read_dir(&src_cli_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if name == OsStr::new("settings.json")
                    || name
                        .to_str()
                        .is_some_and(|s| s.starts_with(".settings.json.tmp."))
                {
                    continue;
                }
                let src_entry = src_cli_dir.join(&name);
                let dst_entry = dst_cli_dir.join(&name);
                ensure_isolated_cli_entry_symlink(&src_entry, &dst_entry)?;
                active_cli_entries.insert(name);
            }
        }
        // Prune stale symlinks inside isolated `antigravity-cli/` whose source entry disappeared.
        if let Ok(entries) = fs::read_dir(&dst_cli_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if active_cli_entries.contains(&name) {
                    continue;
                }
                let path = entry.path();
                if let Ok(meta) = fs::symlink_metadata(&path)
                    && meta.file_type().is_symlink()
                {
                    let _ = fs::remove_file(&path);
                }
            }
        }

        // Atomically write 0600 Copilot-scoped `antigravity-cli/settings.json`.
        let src_settings_raw = fs::read_to_string(src_cli_dir.join("settings.json")).ok();
        let settings_json =
            build_isolated_settings_json(src_settings_raw.as_deref(), sandbox_allow);
        let mut settings_rendered =
            serde_json::to_string_pretty(&settings_json).map_err(|err| {
                CopilotError::Config(format!("failed serializing isolated settings.json: {err}"))
            })?;
        settings_rendered.push('\n');
        write_atomic_0600_json(
            &dst_cli_dir,
            "settings.json",
            settings_rendered.as_bytes(),
            "isolated settings.json",
        )?;

        // Symlink unified-session marker if present; remove stale symlink if absent.
        let src_unified = abs_source_gemini_dir.join("antigravity-unified-session");
        let dst_unified = target_gemini_dir.join("antigravity-unified-session");
        if fs::symlink_metadata(&src_unified).is_ok() {
            ensure_isolated_symlink(&src_unified, &dst_unified)?;
        } else if let Ok(meta) = fs::symlink_metadata(&dst_unified)
            && meta.file_type().is_symlink()
        {
            let _ = fs::remove_file(&dst_unified);
        }

        // Actively purge disallowed customization entries inside the isolated config directory
        // so stale or injected customizations cannot persist across reloads.
        for disallowed in ["GEMINI.md", "SKILLS_CATALOG.md", "hooks.json", "skills"] {
            let entry = target_config_dir.join(disallowed);
            if let Ok(meta) = fs::symlink_metadata(&entry) {
                if meta.file_type().is_dir() {
                    let _ = fs::remove_dir_all(&entry);
                } else {
                    let _ = fs::remove_file(&entry);
                }
            }
        }

        // Filter source mcp_config.json into 0600 isolated config/mcp_config.json.
        let default_src_mcp = abs_source_gemini_dir.join("config").join("mcp_config.json");
        let effective_src_mcp = source_mcp_config.unwrap_or(&default_src_mcp);
        let filtered_json = match fs::read_to_string(effective_src_mcp) {
            Ok(raw) => filter_mcp_config_json(&raw, allowed_mcp_servers),
            Err(_) => json!({ "mcpServers": {} }),
        };
        let mut rendered = serde_json::to_string_pretty(&filtered_json).map_err(|err| {
            CopilotError::Config(format!(
                "failed serializing isolated mcp_config.json: {err}"
            ))
        })?;
        rendered.push('\n');
        write_atomic_0600_json(
            &target_config_dir,
            "mcp_config.json",
            rendered.as_bytes(),
            "isolated mcp_config.json",
        )?;

        Ok(Some(target_gemini_dir.to_path_buf()))
    }
}

fn source_mcp_has_legacy_cockpit_server(source_mcp_config: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(source_mcp_config) else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    let Some(servers) = parsed.get("mcpServers").and_then(Value::as_object) else {
        return false;
    };
    servers.keys().any(|name| {
        let lower = name.trim().to_ascii_lowercase();
        LEGACY_COCKPIT_MCP_SERVERS
            .iter()
            .any(|legacy| legacy.eq_ignore_ascii_case(&lower))
    })
}

/// Resolve the effective MCP allowlist for Copilot's isolated `--gemini-dir`.
///
/// Honors explicit `allowed_mcp_servers` verbatim. When using defaults
/// (`["desktop", "board"]`), retains [`LEGACY_COCKPIT_MCP_SERVERS`] (`"t3-code"`)
/// automatically only if present in `source_mcp_config` AND `board host` is not yet
/// available on the local machine.
pub(crate) fn resolve_effective_allowed_mcp_servers(
    cfg: &CopilotConfig,
    source_mcp_config: &Path,
    stop: &AtomicBool,
) -> Vec<String> {
    if cfg.has_explicit_allowed_mcp_servers()
        || !source_mcp_has_legacy_cockpit_server(source_mcp_config)
    {
        return cfg.allowed_mcp_servers.clone();
    }
    let board_host_ready = run_blocking_aware(|| {
        BoardHostThreadRunner::from_config(cfg)
            .without_fallback()
            .with_timeout(Duration::from_secs(2))
            .probe_board_host_available(stop)
    });
    cfg.effective_allowed_mcp_servers(!board_host_ready)
}

/// Immediately refresh Copilot's isolated `--gemini-dir` (including `antigravity-cli/settings.json`
/// `permissions.allow`) from the live user `~/.gemini` source and active [`CopilotConfig`].
pub fn sync_isolated_copilot_settings(
    cfg: &CopilotConfig,
) -> Result<Option<PathBuf>, CopilotError> {
    if !cfg.isolated_gemini_dir {
        return Ok(None);
    }
    let src = default_source_gemini_dir();
    let dst = resolve_isolated_gemini_dir(Some(&cfg.memory_dir));
    let source_mcp = src.join("config").join("mcp_config.json");
    let probe_stop = AtomicBool::new(false);
    let effective_allowed = resolve_effective_allowed_mcp_servers(cfg, &source_mcp, &probe_stop);
    materialize_isolated_gemini_dir_with_sandbox_allow(
        &src,
        &dst,
        None,
        &effective_allowed,
        &cfg.sandbox_allow,
    )
}

#[cfg(unix)]
fn write_atomic_0600_json(
    parent_dir: &Path,
    filename: &str,
    bytes: &[u8],
    label: &str,
) -> Result<(), CopilotError> {
    use std::os::unix::fs::OpenOptionsExt as _;

    let dst = parent_dir.join(filename);
    let seq = ISOLATED_CONFIG_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent_dir.join(format!(".{filename}.tmp.{}.{seq}", std::process::id()));
    let mut tmp_file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|err| {
            CopilotError::Config(format!(
                "failed creating 0600 {label} temp file {}: {err}",
                tmp.display()
            ))
        })?;
    if let Err(err) = tmp_file
        .write_all(bytes)
        .and_then(|()| tmp_file.sync_data())
    {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp);
        return Err(CopilotError::Config(format!(
            "failed writing {label} temp file {}: {err}",
            tmp.display()
        )));
    }
    drop(tmp_file);
    fs::rename(&tmp, &dst).map_err(|err| {
        let _ = fs::remove_file(&tmp);
        CopilotError::Config(format!(
            "failed installing {label} {}: {err}",
            dst.display()
        ))
    })?;
    Ok(())
}

#[cfg(unix)]
fn ensure_isolated_cli_entry_symlink(src: &Path, dst: &Path) -> Result<(), CopilotError> {
    if let Ok(meta) = fs::symlink_metadata(dst)
        && meta.file_type().is_file()
        && fs::symlink_metadata(src).is_ok_and(|s| s.file_type().is_file())
    {
        // `agy` periodically refreshes auth/state files via temp-file + `rename()`, which
        // replaces a per-file symlink inside isolated `antigravity-cli/` with a regular file.
        // Restore the symlink cleanly so reloads never fall back to unisolated `~/.gemini`.
        fs::remove_file(dst).map_err(|err| {
            CopilotError::Config(format!(
                "failed restoring symlink over rewritten cli file {}: {err}",
                dst.display()
            ))
        })?;
    }
    ensure_isolated_symlink(src, dst)
}

#[cfg(unix)]
fn ensure_isolated_symlink(src: &Path, dst: &Path) -> Result<(), CopilotError> {
    match fs::symlink_metadata(dst) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                if fs::read_link(dst).ok().as_deref() == Some(src) {
                    return Ok(());
                }
                fs::remove_file(dst).map_err(|err| {
                    CopilotError::Config(format!(
                        "failed replacing stale symlink {}: {err}",
                        dst.display()
                    ))
                })?;
            } else {
                return Err(CopilotError::Config(format!(
                    "refusing to replace non-symlink entry {} in isolated gemini dir",
                    dst.display()
                )));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(CopilotError::Config(format!(
                "failed inspecting {}: {err}",
                dst.display()
            )));
        }
    }
    std::os::unix::fs::symlink(src, dst).map_err(|err| {
        CopilotError::Config(format!(
            "failed symlinking {} -> {}: {err}",
            dst.display(),
            src.display()
        ))
    })
}

/// Pure, unit-tested permission auto-allow policy for incoming ACP
/// `session/request_permission` requests.
///
/// Auto-allows:
/// 1. Everything except blocking `schedule` timers when `unsafe_skip_permissions == true`.
/// 2. Trusted MCP tools (`mcp_desktop_*`, `mcp_t3-code_*`, `mcp_board_*`,
///    `mcp_gemini-notebook_*`, or `call_mcp_tool` targeting one of those servers).
/// 3. Read-only inspection tools (`read_file`, `find_by_name`, `grep_search`,
///    `list_dir`, `view_file_outline`, `list_resources`, `read_resource`).
/// 4. File write/edit tools whose target path resolves strictly inside
///    `memory_dir` (canonicalized with symlink & `..` traversal protection).
///
/// Everything else (blocking `schedule` timers, arbitrary `run_command`,
/// sandbox bypasses, writes outside `memory_dir`, unknown tools) returns `false`
/// so it is routed to the [`PermissionPromptHandler`] or safely denied when headless.
#[must_use]
pub fn is_auto_allowed_permission(
    tool_name: &str,
    args: Option<&Value>,
    memory_dir: &Path,
    unsafe_skip_permissions: bool,
) -> bool {
    let name = tool_name.trim();
    if name.is_empty() {
        return false;
    }

    // Blocking `schedule` timers wedge `session/prompt` open until the timer
    // fires (leaving HUD turns stuck in `Working…` until cancelled). Never
    // auto-allow `schedule` silently, even via `call_mcp_tool` or with
    // `unsafe_skip_permissions == true`.
    if name.eq_ignore_ascii_case("schedule")
        || (name == "call_mcp_tool" && extract_mcp_tool_name(args).as_deref() == Some("schedule"))
    {
        return false;
    }

    // Mutating `copilot` MCP `allowlist` calls (`add` / `remove`) MUST ALWAYS
    // obtain explicit user approval via the HUD Allow/Deny prompt; only read-only
    // `action == "list"` is auto-allowed.
    if is_copilot_allowlist_tool(name, args) {
        return extract_copilot_allowlist_action(args).as_deref() == Some("list");
    }

    if unsafe_skip_permissions {
        return true;
    }

    // 1. Trusted MCP servers (direct prefixes).
    if name.starts_with("mcp_desktop_")
        || name.starts_with("mcp_copilot_")
        || name.starts_with("mcp_t3-code_")
        || name.starts_with("mcp_board_")
        || name.starts_with("mcp_gemini-notebook_")
    {
        return true;
    }

    // 2. Lazy MCP dispatcher (`call_mcp_tool`) targeting a trusted server.
    if name == "call_mcp_tool"
        && let Some(server) = extract_mcp_server_name(args)
        && matches!(
            server.as_str(),
            "desktop" | "copilot" | "t3-code" | "board" | "gemini-notebook"
        )
    {
        return true;
    }

    // 3. Read-only inspection tools (for MCP resource tools, also verify
    //    `ServerName` when provided so untrusted MCP servers cannot bypass approval).
    if matches!(name, "list_resources" | "read_resource") {
        return match extract_mcp_server_name(args) {
            Some(server) => matches!(
                server.as_str(),
                "desktop" | "copilot" | "t3-code" | "board" | "gemini-notebook"
            ),
            None => true,
        };
    }
    if matches!(
        name,
        "read_file" | "find_by_name" | "grep_search" | "list_dir" | "view_file_outline"
    ) {
        return true;
    }

    // 4. File writes/edits strictly inside `memory_dir` (never auto-allowing
    //    isolated `.agy-gemini` / `agy-copilot-gemini` config directories).
    if is_file_write_tool(name)
        && let Some(target_path) = extract_file_target_path(args)
    {
        if path_touches_isolated_gemini_dir(&target_path) {
            return false;
        }
        return is_path_strictly_inside_dir(&target_path, memory_dir);
    }

    false
}

fn path_touches_isolated_gemini_dir(path: &Path) -> bool {
    path.components().any(|c| {
        if let Component::Normal(seg) = c
            && let Some(s) = seg.to_str()
        {
            return s == ".agy-gemini" || s.ends_with(".agy-gemini") || s == "agy-copilot-gemini";
        }
        false
    })
}

fn is_file_write_tool(name: &str) -> bool {
    matches!(
        name,
        "write_file"
            | "edit_file"
            | "write_to_file"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "create_file"
    )
}

/// Unwrap up to 2 layers of valid JSON-quoted string wrappers (e.g. `"\"t3_project_list\""` ->
/// `"t3_project_list"`) emitted by `agy acp` in serialized `call_mcp_tool` payloads.
///
/// Ordinary strings that merely begin and end with literal quotes (e.g. `"\"alpha\" vs \"beta\""`)
/// fail `serde_json::from_str::<String>` and are preserved verbatim.
fn unwrap_json_quoted_str(raw: &str) -> String {
    let mut current = raw.trim().to_string();
    for _ in 0..2 {
        if current.len() >= 2
            && current.starts_with('"')
            && current.ends_with('"')
            && let Ok(unwrapped) = serde_json::from_str::<String>(&current)
        {
            current = unwrapped.trim().to_string();
        } else {
            break;
        }
    }
    current
}

fn extract_mcp_field_from_value(args: Option<&Value>, keys: &[&str]) -> Option<String> {
    let val = args?;
    let owned_parsed;
    let map = match val {
        Value::Object(map) => map,
        Value::String(s) => {
            let unwrapped = unwrap_json_quoted_str(s);
            if !unwrapped.starts_with('{') {
                return None;
            }
            owned_parsed = serde_json::from_str::<Value>(&unwrapped).ok()?;
            owned_parsed.as_object()?
        }
        _ => return None,
    };
    for key in keys {
        if let Some(s) = map.get(*key).and_then(Value::as_str) {
            let unwrapped = unwrap_json_quoted_str(s);
            if !unwrapped.is_empty() {
                return Some(unwrapped.to_ascii_lowercase());
            }
        }
    }
    None
}

fn extract_mcp_server_name(args: Option<&Value>) -> Option<String> {
    extract_mcp_field_from_value(args, &["ServerName", "server_name", "serverName", "server"])
}

fn extract_mcp_tool_name(args: Option<&Value>) -> Option<String> {
    extract_mcp_field_from_value(args, &["ToolName", "tool_name", "toolName", "tool"])
}

fn is_copilot_allowlist_tool(name: &str, args: Option<&Value>) -> bool {
    name.eq_ignore_ascii_case("mcp_copilot_allowlist")
        || (name == "call_mcp_tool"
            && extract_mcp_server_name(args).as_deref() == Some("copilot")
            && extract_mcp_tool_name(args).as_deref() == Some("allowlist"))
}

fn extract_mcp_inner_arguments(args: Option<&Value>) -> Option<Value> {
    let val = args?;
    let owned_parsed;
    let map = match val {
        Value::Object(map) => map,
        Value::String(s) => {
            let unwrapped = unwrap_json_quoted_str(s);
            if !unwrapped.starts_with('{') {
                return None;
            }
            owned_parsed = serde_json::from_str::<Value>(&unwrapped).ok()?;
            owned_parsed.as_object()?
        }
        _ => return None,
    };
    if let Some(nested) = map.get("Arguments").or_else(|| map.get("arguments")) {
        match nested {
            Value::Object(_) => return Some(nested.clone()),
            Value::String(s) => {
                let unwrapped = unwrap_json_quoted_str(s);
                if unwrapped.starts_with('{')
                    && let Ok(parsed) = serde_json::from_str::<Value>(&unwrapped)
                {
                    return Some(parsed);
                }
            }
            _ => {}
        }
    }
    Some(Value::Object(map.clone()))
}

fn extract_copilot_allowlist_action(args: Option<&Value>) -> Option<String> {
    let inner = extract_mcp_inner_arguments(args)?;
    extract_mcp_field_from_value(Some(&inner), &["action"])
}

fn format_allowlist_permission_copy(args: Option<&Value>) -> (String, Option<String>) {
    let inner = extract_mcp_inner_arguments(args);
    let action = inner
        .as_ref()
        .and_then(|v| extract_mcp_field_from_value(Some(v), &["action"]))
        .unwrap_or_else(|| "update".to_string());
    let title = match action.as_str() {
        "add" => "Add to Copilot allowlist".to_string(),
        "remove" => "Remove from Copilot allowlist".to_string(),
        _ => "Modify Copilot allowlist".to_string(),
    };
    let mut parts: Vec<String> = Vec::new();
    if let Some(obj) = inner.as_ref().and_then(Value::as_object) {
        if let Some(rule) = obj
            .get("rule")
            .and_then(Value::as_str)
            .map(sanitize_single_line)
            .filter(|s| !s.is_empty())
        {
            parts.push(rule);
        } else if let Some(dir) = obj
            .get("dir")
            .and_then(Value::as_str)
            .map(sanitize_single_line)
            .filter(|s| !s.is_empty())
        {
            parts.push(format!("add_dir({dir})"));
        }
        if let Some(reason) = obj
            .get("reason")
            .and_then(Value::as_str)
            .map(sanitize_single_line)
            .filter(|s| !s.is_empty())
        {
            parts.push(reason);
        }
    }
    let detail = if parts.is_empty() {
        None
    } else {
        Some(truncate_chars(&parts.join(" — "), MAX_TOOL_DETAIL_CHARS))
    };
    (title, detail)
}

fn extract_file_target_path(args: Option<&Value>) -> Option<PathBuf> {
    let map = args?.as_object()?;
    for key in [
        "Path",
        "path",
        "TargetFile",
        "target_file",
        "file_path",
        "filePath",
    ] {
        if let Some(raw) = map.get(key).and_then(Value::as_str) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

/// Resolve `path` by canonicalizing its deepest existing ancestor and verifying
/// all remaining non-existent components are strictly normal (no `..` or
/// symlinks). Rejects relative paths and dangling symlinks.
fn resolve_canonical_path_safe(path: &Path) -> Option<PathBuf> {
    if !path.is_absolute() {
        return None;
    }
    // Reject any `..` traversal component anywhere in the raw path.
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return None;
    }

    // Reject dangling symlinks explicitly.
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
        && !path.exists()
    {
        return None;
    }

    if path.exists() {
        return fs::canonicalize(path).ok();
    }

    // Walk upward until we reach an existing ancestor, checking that no
    // intermediate component is a dangling symlink.
    let mut suffix: Vec<OsString> = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        if let Ok(meta) = fs::symlink_metadata(cur)
            && meta.file_type().is_symlink()
        {
            return None;
        }
        let name = cur.file_name()?.to_os_string();
        suffix.push(name);
        cur = cur.parent()?;
    }

    let mut resolved = fs::canonicalize(cur).ok()?;
    for comp in suffix.into_iter().rev() {
        resolved.push(comp);
    }
    Some(resolved)
}

fn is_path_strictly_inside_dir(target: &Path, dir: &Path) -> bool {
    if dir.as_os_str().is_empty() {
        return false;
    }
    let abs_dir = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        let Ok(cwd) = std::env::current_dir() else {
            return false;
        };
        cwd.join(dir)
    };
    let Some(canonical_root) = resolve_canonical_path_safe(&abs_dir) else {
        return false;
    };
    let Some(canonical_target) = resolve_canonical_path_safe(target) else {
        return false;
    };
    canonical_target.starts_with(&canonical_root)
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
#[cfg(test)]
#[must_use]
pub(crate) fn build_desktop_context_header(
    host: &str,
    focused_app: Option<&str>,
    focused_window: Option<&str>,
    focused_window_id: Option<u32>,
) -> Option<String> {
    build_desktop_context_header_with_voice(
        host,
        focused_app,
        focused_window,
        focused_window_id,
        false,
    )
}

/// Build the compact 1-line `[desktop-context]` header with an optional `voice=on`
/// dual-track spoken-summary signal when Copilot HUD TTS is active in summary mode.
#[must_use]
pub(crate) fn build_desktop_context_header_with_voice(
    host: &str,
    focused_app: Option<&str>,
    focused_window: Option<&str>,
    focused_window_id: Option<u32>,
    voice_summary_on: bool,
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
    if app.is_none() && window.is_none() && focused_window_id.is_none() && !voice_summary_on {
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
    if voice_summary_on {
        out.push_str(" voice=on");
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

/// Resolve the OS machine hostname directly (preferring `hostname` over ambient shell
/// env vars such as `HOST=0.0.0.0` from web dev tools), falling back to
/// `HOSTNAME`/`COMPUTERNAME` only when `hostname` is unavailable.
fn resolve_os_hostname() -> Option<String> {
    if let Some(os_host) = Command::new("hostname")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
    {
        return Some(os_host);
    }
    for key in ["HOSTNAME", "COMPUTERNAME"] {
        if let Some(val) = std::env::var_os(key) {
            let s = val.to_string_lossy().trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    None
}

/// Derive a stable, valid `agent-board` `AgentId` (`antigravity:copilot-<host>`) for
/// `desktop-copilot`'s `agy acp` process.
///
/// `WarmProcess::spawn_process` sets `AGENT_BOARD_HOOKS=off` so HUD turns stay fast and
/// do not inject board snapshots; injecting `BOARD_AGENT` lets the `board` MCP server
/// (spawned at `agy` boot without `ANTIGRAVITY_CONVERSATION_ID`) and shell `board` CLI
/// share one registered identity without colliding across devices or leaking per-spawn
/// agents on idle resets.
fn build_copilot_board_agent(hostname: Option<&str>) -> String {
    const MAX_HOST_SLUG_LEN: usize = 64;

    let lowered = hostname.map(|h| h.trim().to_ascii_lowercase());
    let raw = lowered
        .as_deref()
        .map(|h| h.strip_suffix(".local").unwrap_or(h))
        .unwrap_or("");
    let mut slug = String::with_capacity(raw.len().min(MAX_HOST_SLUG_LEN));
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_dash = false;
        } else if !slug.is_empty() && !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= MAX_HOST_SLUG_LEN {
            break;
        }
    }
    let slug = slug.trim_matches('-');
    if slug.is_empty() {
        "antigravity:copilot-local".to_string()
    } else {
        format!("antigravity:copilot-{slug}")
    }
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
/// warm `agy acp` session, including grounded runtime identity, materialized
/// memory paths, standing `profile.md`, matching lazy `playbooks/*.md`, and
/// non-empty `DeskState` threads / recent actions (with status & outcome).
#[cfg(test)]
#[must_use]
pub(crate) fn build_turn1_preamble(
    memory: &MemoryBundle,
    config: &CopilotConfig,
    identity: Option<&RuntimeIdentity>,
) -> String {
    build_turn1_preamble_at(memory, config, identity, Utc::now())
}

/// Deterministic clock-injected variant of [`build_turn1_preamble`] so
/// `active_threads` pruning uses the session's [`Clock`].
#[cfg(test)]
#[must_use]
pub(crate) fn build_turn1_preamble_at(
    memory: &MemoryBundle,
    config: &CopilotConfig,
    identity: Option<&RuntimeIdentity>,
    now: DateTime<Utc>,
) -> String {
    build_turn1_preamble_with_ack_mode(memory, config, identity, now, config.tts.ack_mode)
}

#[must_use]
fn build_turn1_preamble_with_ack_mode(
    memory: &MemoryBundle,
    config: &CopilotConfig,
    identity: Option<&RuntimeIdentity>,
    now: DateTime<Utc>,
    ack_mode: TtsAckMode,
) -> String {
    let spoken_guidance = match ack_mode {
        TtsAckMode::Auto | TtsAckMode::LlmOnly => {
            "- Spoken voice track: ONLY when `[desktop-context]` includes `voice=on`:\n\
  - Before calling a tool that may take noticeable time (shell commands, builds, remote hosts, screenshots, T3/board lookups — skip for trivial instant reads), emit one very short `<spoken>...</spoken>` (<= 8-10 words in the user's language, e.g. \"Checking Air's build now.\" / \"好，我查一下 Air 的构建状态。\") with NO body after `</spoken>`, then invoke the tool(s). For long multi-step tasks, emit at most one brief `<spoken>...</spoken>` progress checkpoint only if something notable changes or takes a while.\n\
  - After tools complete (or for direct replies), start with `<spoken>...</spoken>` containing 1-2 short, natural conversational sentences in the user's language summarizing the takeaway (no file paths, thread/task IDs, code, or bullet lists), then write the full Markdown display reply after `</spoken>` (for a simple 1-sentence answer with no technical details, `<spoken>...</spoken>` alone is enough).\n\
  - When `voice=on` is absent, reply normally with no `<spoken>` tag.\n"
        }
        TtsAckMode::FallbackOnly | TtsAckMode::Off => {
            "- Spoken voice track: ONLY when `[desktop-context]` includes `voice=on`, start your reply with `<spoken>...</spoken>` containing 1-2 short, natural conversational sentences in the user's language summarizing the takeaway (no file paths, thread/task IDs, code, or bullet lists), then write the full Markdown display reply after `</spoken>` (for a simple 1-sentence answer with no technical details, `<spoken>...</spoken>` alone is enough). When `voice=on` is absent, reply normally with no `<spoken>` tag.\n"
        }
    };
    let mut out = String::from(
        "[copilot-session]\n\
You are desktop-copilot, an always-on OS collaborator displayed in a compact HUD.\n\
- Keep replies concise, direct, and HUD-friendly.\n",
    );
    out.push_str(spoken_guidance);
    out.push_str(
        "- Avoid printing \"Open items:\" footers unless actually managing work-board tasks.\n\
- Treat `## Runtime` below as ground truth for which machine you are running on (`local`). Never guess or agree that you are on another machine without verifying via tools.\n\
- Prefer CLI and MCP tools over stealing keyboard/mouse focus; read lazy MCP `.json` schemas only before calling unfamiliar MCP tools.\n\
- Common MCP signatures (call directly via `call_mcp_tool` without re-reading `.json` schemas):\n\
  - `copilot`: `notify{title,body,subtitle?,sound?,toast?,badge?,target_host?}`, `reminder{action:\"add\"|\"list\"|\"cancel\",title?,message?,in_seconds?,at?,wake_prompt?,target_host?,id?}`, `history_search{query?,kind?:\"episodes\"|\"events\",app?,host?,limit?}`, `threads{action:\"list\"|\"watch\"|\"pin\"|\"unpin\"|\"archive\"|\"unarchive\"|\"prune\",thread_id?,notify_on_settle?,wake_prompt?}`, `fleet_status{include_tailscale?}`, `allowlist{action:\"list\"|\"add\"|\"remove\",rule?,dir?,reason?}`, and interactive cockpit host tools (running outside Seatbelt via `board host` with local T3 fallback) `host_projects_list{device?}`, `host_sessions_list{device?,project?,active?}`, `host_session_read{session_id,device?,messages?}`, `host_session_launch{project,prompt,title?,worktree?,device?}` (`project` accepts a repo/project name like `\"agent-desktop\"`, board slug, or path directly without calling `host_projects_list` first), `host_session_send{session_id,message,steer?,device?}`\n\
  - `board`: `task_list{board?,limit?}`, `task_show{id}`, `task_add{title,body?,board?,priority?:\"p1\"|\"p2\"|\"p3\",auto?}`, `task_note{id,text,kind?}` (board task operations only — `host_*` tools live on `copilot` MCP, not `board` MCP)\n\
  - `t3-code`: `t3_project_list{limit:20}`, `t3_thread_launch{projectId?,title,message?,workspaceStrategy?:{\"type\":\"worktree\"|\"root\"},notifyOnCompletion?}`, `t3_thread_organize{threadId,action:\"settle\"|\"unsettle\"|\"pin\"|\"unpin\",environmentId?}`, `t3_thread_read{threadId,limit:6,maxCharsPerItem:1500,environmentId?}`, `t3_thread_send{threadId,message,environmentId?}`, `t3_thread_search{query,limit:5,environmentId?}`, `t3_thread_list{projectId?,environmentId?}` (pass `environmentId` on `t3_thread_search`/`t3_thread_list`/`t3_thread_send`/`t3_thread_read` for linked remote machines); for GitHub PRs, prefer `t3-code` MCP `pull_request_list`/`pull_request_read` over `gh` CLI (sandbox blocks `~/.config/gh`)\n\
  - `desktop`: `list_windows{include_displays:false}`, `screenshot{target:{\"kind\":\"window\",\"window_id\":N}|{\"kind\":\"display\"},format?,focus_mode?}`\n\
- For slide/browser navigation, prefer `key` (`Right`/`Left`/`PageDown`) or background AX (`@eN`) over pointer-coordinate clicks so you do not fight the user's physical mouse.\n\
- Inspect large offloaded tool outputs (`steps/*/output.txt`) with built-in `grep_search` first — avoid reading full spilled JSON files with `read_file` (which bloats conversation context by 20k+ tokens across subsequent turns; use narrow `read_file` line ranges only when needed) and NEVER shell out to `python3` or `uv run` to parse them.\n\
- Avoid speculative broad calls (such as `t3_thread_list(allProjects: true)` or `task_list(all_boards: true)`) when the user only asked about one repo or board.\n\
- NEVER call blocking `schedule` timers inside a HUD turn (they wedge `session/prompt` open until the timer fires); use `copilot` MCP `reminder` for delayed follow-ups/timers and `threads(action:\"watch\", thread_id, notify_on_settle?, wake_prompt?)` after `host_session_launch` or `t3_thread_launch`.\n\
- For direct zero-cursor OS helpers (clipboard read/write, open app/URL/file, focus window), use `desktop` MCP `read_text(mode:\"clipboard\")` and `act` (`set_clipboard`, `open_app`, `open_url`, `open_file`, `focus_window`).\n\
- For Fleet Hub reachability, `hub_seq`, peer presence, and Tailscale IP/alias mapping, call `copilot` MCP `fleet_status` directly instead of shelling out to `tailscale status`.\n\
- In default `auto` sandbox mode, if a read-only host command (e.g. `ps`) is blocked by Seatbelt, avoid masking its exit code via `2>/dev/null | head` and retry with `BypassSandbox: true`; if recurring access to a safe command prefix, path, or domain is needed, call `copilot` MCP `allowlist(action:\"add\", rule|dir, reason)` so the user can explicitly Allow or Deny it in the HUD.\n\
- For past Copilot recall, use `copilot` MCP `history_search` instead of shelling out to `sqlite3`.\n\
- The HUD's **Reset Session** control cleanly restarts `agy acp` (reloading updated MCP binaries like `board` and edited `profile.md`) without quitting the HUD.\n\
- Use the `desktop` MCP `overlay` tool for Guide Mode visual highlights when guiding the user on screen.\n\
- To inspect or update your own Copilot memory, read/edit `profile_path` or `playbooks_dir` directly (writable inside the sandbox via `--add-dir`), read `desk_state_path`, or use `desktop copilot memory recent` for compact history reviews instead of raw `sqlite3 -line` dumps on `history_db_path`.
- `profile.md` is fleet-shared across machines: keep standing rules host-agnostic, and never store unlabeled host-specific pointers (such as per-host T3 `projectId`s or directional SSH aliases) in `profile.md` — either explicitly host-label them (e.g. `HostA -> HostB SSH: ...`) or leave host/project mappings to `[fleet_meta]` and automatic `known_t3_projects_by_host`.\n\
- For interactive coding sessions (Orca, T3 Code, or remote devices): ALWAYS call `copilot` MCP `host_*` tools (`host_session_launch`, `host_sessions_list`, `host_session_read`, `host_session_send`, `host_projects_list`) directly — they run outside Seatbelt with no approval prompt. Do NOT shell out to `board host` in `run_command` (Seatbelt blocks `~/.local/share/agent-board/config.toml` and Orca IPC, and `BypassSandbox: true` prompts for HUD approval). Only fall back to `t3-code` MCP (`t3_thread_*`) when connected or inspect visible app windows with `desktop` tools (`find`/`snapshot`/`read_text`) if host tools are unavailable.\n\
- 2-strike rule: if a CLI lookup or search fails twice, stop retrying blindly — inspect the visible app window with `desktop` tools or concisely report the exact blocker.\n\
- Follow standing user profile rules and any matched playbooks below.",
    );

    out.push_str("\n\n## Runtime");
    if let Some(id) = identity {
        if let Some(alias) = id.local_alias.as_deref().filter(|s| !s.trim().is_empty()) {
            let _ = write!(out, "\n- local_alias: {}", sanitize_single_line(alias));
        }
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
                    let mut attrs: Vec<String> = Vec::new();
                    if let Some(hn) = p.host_name.as_deref().filter(|s| !s.trim().is_empty()) {
                        attrs.push(sanitize_single_line(hn));
                    }
                    attrs.push(if p.online { "online" } else { "offline" }.to_string());
                    if p.screen_locked == Some(true) {
                        attrs.push("locked".to_string());
                    }
                    if let Some(env_id) = p
                        .t3_environment_id
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                    {
                        attrs.push(format!("t3_env={}", sanitize_single_line(env_id)));
                    }
                    if let Some(dev) = p.board_device.as_deref().filter(|s| !s.trim().is_empty()) {
                        attrs.push(format!("board={}", sanitize_single_line(dev)));
                    }
                    if !p.capabilities.is_empty() {
                        attrs.push(format!("caps={}", p.capabilities.join("/")));
                    }
                    format!("{} ({})", sanitize_single_line(&p.name), attrs.join(", "))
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
    let mut visible_threads: Vec<TrackedThread> = ds
        .active_threads
        .iter()
        .filter(|t| !t.archived)
        .cloned()
        .collect();
    prune_stale_active_threads(&mut visible_threads, now);
    let recent_files: Vec<String> = ds
        .recent_files
        .iter()
        .filter(|p| !is_excluded_recent_file_path(p, &config.memory_dir))
        .take(crate::types::MAX_RECENT_FILES)
        .map(|p| sanitize_single_line(p))
        .filter(|p| !p.is_empty())
        .collect();
    let last_thread_id = ds
        .last_thread_id
        .as_deref()
        .map(sanitize_single_line)
        .filter(|tid| !tid.is_empty() && !is_subagent_thread_id(tid));

    if !visible_threads.is_empty()
        || !ds.recent_actions.is_empty()
        || !ds.known_projects.is_empty()
        || !recent_files.is_empty()
        || last_thread_id.is_some()
    {
        out.push_str("\n\n## Desk State");
        if !recent_files.is_empty() || last_thread_id.is_some() {
            let mut ctx_parts: Vec<String> = Vec::with_capacity(2);
            if let Some(tid) = last_thread_id {
                ctx_parts.push(format!("last_thread={tid}"));
            }
            if !recent_files.is_empty() {
                ctx_parts.push(format!("recent_files={}", recent_files.join(", ")));
            }
            let ctx_line =
                truncate_chars(&ctx_parts.join(" | "), MAX_PREAMBLE_WORKING_CONTEXT_CHARS);
            let _ = write!(out, "\nWorking Context: {ctx_line}");
        }
        if !ds.known_projects.is_empty() {
            let mut pairs = String::new();
            for (idx, (name, id)) in ds.known_projects.iter().enumerate() {
                let entry = format!(
                    "{}={}",
                    sanitize_single_line(name),
                    sanitize_single_line(id),
                );
                if idx > 0 {
                    if pairs.len() + 2 + entry.len() > MAX_PREAMBLE_KNOWN_PROJECTS_CHARS {
                        pairs.push_str(", …");
                        break;
                    }
                    pairs.push_str(", ");
                }
                pairs.push_str(&entry);
            }
            if !pairs.is_empty() {
                let _ = write!(out, "\nKnown Projects: {pairs}");
            }
        }
        if !visible_threads.is_empty() {
            out.push_str("\nTracked Threads:");
            for t in &visible_threads {
                let mut tags = String::new();
                if t.pinned {
                    tags.push_str(" [pinned]");
                }
                if let Some(env_id) = t.environment_id.as_deref().filter(|s| !s.trim().is_empty()) {
                    let _ = write!(tags, " [env={}]", sanitize_single_line(env_id));
                }
                if t.wake_prompt.is_some() {
                    tags.push_str(" [wake]");
                } else if t.notify_on_settle {
                    tags.push_str(" [notify]");
                }
                let _ = write!(
                    out,
                    "\n- {} [{}]{tags} {} ({}): {}",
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
                let (status, body) = split_action_status_and_body(a.ok, &a.summary);
                let _ = write!(
                    out,
                    "\n- [{}] ({}): {}",
                    a.rung,
                    status,
                    truncate_chars(&sanitize_single_line(body), MAX_ACTION_SUMMARY_CHARS),
                );
            }
        }
    }

    out
}

fn split_action_status_and_body(ok: bool, summary: &str) -> (&'static str, &str) {
    let trimmed = summary.trim();
    if let Some(rest) = trimmed.strip_prefix("[cancelled]") {
        return ("cancelled", rest.trim());
    }
    if let Some(rest) = trimmed.strip_prefix("[failed]") {
        return ("failed", rest.trim());
    }
    if let Some(rest) = trimmed.strip_prefix("[ok]") {
        return ("ok", rest.trim());
    }
    if ok {
        ("ok", trimmed)
    } else if trimmed.to_ascii_lowercase().contains("cancelled") {
        ("cancelled", trimmed)
    } else {
        ("failed", trimmed)
    }
}

/// Format a compact Turn 1 Fleet Handoff block summarizing recent cross-host
/// episodes so switching between fleet machines preserves immediate context.
#[must_use]
pub fn build_fleet_handoff_block(episodes: &[EpisodicRecord]) -> Option<String> {
    if episodes.is_empty() {
        return None;
    }
    let mut out = String::from("## Recent Fleet Context (other hosts)");
    let mut count = 0usize;
    for ep in episodes
        .iter()
        .rev()
        .take(crate::types::MAX_FLEET_DELTA_EPISODES)
        .rev()
    {
        let summary = truncate_chars(&sanitize_single_line(&ep.summary), 180);
        if summary.is_empty() {
            continue;
        }
        let mut line = format!(
            "\n- [{}] {}: {}",
            sanitize_single_line(&ep.host),
            ep.timestamp.format("%H:%M UTC"),
            summary
        );
        if let Some(ref tid) = ep.thread_id {
            let _ = write!(line, " (thread={})", sanitize_single_line(tid));
        }
        if let Some(ref pr) = ep.pr_url {
            let _ = write!(line, " (pr={})", sanitize_single_line(pr));
        }
        if out.len() + line.len() > crate::types::MAX_FLEET_DELTA_CHARS {
            break;
        }
        out.push_str(&line);
        count += 1;
    }
    (count > 0).then_some(out)
}

/// Format a bounded `[fleet-delta]` header prepended to a warm follow-up turn
/// when another fleet host advanced `hub_seq` while this session was parked.
///
/// Strictly capped at [`crate::types::MAX_FLEET_DELTA_EPISODES`] entries and
/// [`crate::types::MAX_FLEET_DELTA_CHARS`] bytes so warm prompt overhead stays tiny
/// and server-side KV cache remains intact.
#[must_use]
pub fn build_fleet_delta_header(episodes: &[EpisodicRecord]) -> Option<String> {
    if episodes.is_empty() {
        return None;
    }
    let mut out = String::from("[fleet-delta] Activity on other hosts since your last turn:");
    let mut count = 0usize;
    for ep in episodes
        .iter()
        .rev()
        .take(crate::types::MAX_FLEET_DELTA_EPISODES)
        .rev()
    {
        let summary = truncate_chars(&sanitize_single_line(&ep.summary), 180);
        if summary.is_empty() {
            continue;
        }
        let mut line = format!(
            "\n- [{}] {}: {}",
            sanitize_single_line(&ep.host),
            ep.timestamp.format("%H:%M UTC"),
            summary
        );
        if let Some(ref tid) = ep.thread_id {
            let _ = write!(line, " (thread={})", sanitize_single_line(tid));
        }
        if let Some(ref pr) = ep.pr_url {
            let _ = write!(line, " (pr={})", sanitize_single_line(pr));
        }
        if out.len() + line.len() > crate::types::MAX_FLEET_DELTA_CHARS {
            break;
        }
        out.push_str(&line);
        count += 1;
    }
    (count > 0).then_some(out)
}

fn compose_turn_payload(
    first_turn_preamble: Option<(&MemoryBundle, TtsAckMode)>,
    config: &CopilotConfig,
    identity: Option<&RuntimeIdentity>,
    now: DateTime<Utc>,
    fleet_handoff: Option<&str>,
    context_header: Option<&str>,
    user_prompt: &str,
) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(4);
    if let Some((bundle, ack_mode)) = first_turn_preamble {
        let mut preamble =
            build_turn1_preamble_with_ack_mode(bundle, config, identity, now, ack_mode);
        if let Some(handoff) = fleet_handoff
            && !handoff.trim().is_empty()
        {
            preamble.push_str("\n\n");
            preamble.push_str(handoff.trim());
        }
        parts.push(preamble);
    } else if let Some(delta) = fleet_handoff
        && !delta.trim().is_empty()
    {
        parts.push(delta.trim().to_string());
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
// ACP JSON-RPC 2.0 wire parser & usage helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub(crate) struct AcpUsage {
    #[serde(default, alias = "input_tokens")]
    #[serde(rename = "inputTokens")]
    pub input_tokens: u64,
    #[serde(default, alias = "output_tokens")]
    #[serde(rename = "outputTokens")]
    pub output_tokens: u64,
    #[serde(default, alias = "thinking_tokens", alias = "thinkingTokens")]
    #[serde(rename = "thoughtTokens")]
    pub thought_tokens: u64,
    #[serde(default, alias = "cache_read_tokens", alias = "cacheReadTokens")]
    #[serde(rename = "cachedReadTokens")]
    pub cached_read_tokens: u64,
    #[serde(default, alias = "total_tokens")]
    #[serde(rename = "totalTokens")]
    pub total_tokens: u64,
}

impl AcpUsage {
    fn is_non_zero(&self) -> bool {
        self.input_tokens > 0
            || self.output_tokens > 0
            || self.thought_tokens > 0
            || self.cached_read_tokens > 0
            || self.total_tokens > 0
    }

    fn context_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.cached_read_tokens)
    }

    fn effective_total(&self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens.saturating_add(self.output_tokens)
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum IncomingRpc {
    /// Response to a client request (`id` present, no `method`).
    Response {
        id: Value,
        result: Option<Value>,
        error: Option<Value>,
    },
    /// Server-to-client request (`id` and `method` both present, e.g. `session/request_permission`).
    Request {
        id: Value,
        method: String,
        params: Value,
    },
    /// Server-to-client notification (`method` present, no `id`, e.g. `session/update`).
    Notification { method: String, params: Value },
}

/// Parse one NDJSON line emitted by `agy acp --stdio`.
///
/// Returns `None` for blank lines, non-JSON noise/warnings, or malformed JSON.
#[must_use]
pub(crate) fn parse_acp_line(line: &str) -> Option<IncomingRpc> {
    let trimmed = line.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') {
        return None;
    }

    let val: Value = match serde_json::from_str(trimmed) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::debug!(
                error = %err,
                line = %truncate_chars(trimmed, 120),
                "ignoring non-protocol agy acp stdout line"
            );
            return None;
        }
    };
    let obj = val.as_object()?;
    let id = obj.get("id").filter(|v| !v.is_null()).cloned();
    let method = obj
        .get("method")
        .and_then(Value::as_str)
        .map(ToString::to_string);

    match (id, method) {
        (Some(id), Some(method)) => Some(IncomingRpc::Request {
            id,
            method,
            params: obj.get("params").cloned().unwrap_or(Value::Null),
        }),
        (Some(id), None) => Some(IncomingRpc::Response {
            id,
            result: obj.get("result").cloned(),
            error: obj.get("error").cloned(),
        }),
        (None, Some(method)) => Some(IncomingRpc::Notification {
            method,
            params: obj.get("params").cloned().unwrap_or(Value::Null),
        }),
        (None, None) => None,
    }
}

fn rpc_id_matches(id: &Value, expected: u64) -> bool {
    id.as_u64() == Some(expected)
        || id
            .as_i64()
            .and_then(|v| u64::try_from(v).ok())
            .is_some_and(|v| v == expected)
}

fn format_rpc_error(err: &Value) -> String {
    let code = err.get("code").and_then(Value::as_i64);
    let msg = err
        .get("message")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let data = err
        .get("data")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match (code, msg, data) {
        (Some(c), Some(m), Some(d)) => format!("JSON-RPC error {c}: {m} ({d})"),
        (Some(c), Some(m), None) => format!("JSON-RPC error {c}: {m}"),
        (None, Some(m), Some(d)) => format!("{m} ({d})"),
        (None, Some(m), None) => m.to_string(),
        _ => sanitize_single_line(&err.to_string()),
    }
}

fn extract_chunk_text(update: &Value) -> Option<String> {
    let content = update.get("content")?;
    if let Some(text) = content.get("text").and_then(Value::as_str) {
        return (!text.is_empty()).then(|| text.to_string());
    }
    if let Some(text) = content.as_str() {
        return (!text.is_empty()).then(|| text.to_string());
    }
    if let Some(arr) = content.as_array() {
        let mut combined = String::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(Value::as_str) {
                combined.push_str(t);
            }
        }
        return (!combined.is_empty()).then_some(combined);
    }
    None
}

fn value_has_error(err: Option<&Value>) -> bool {
    match err {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Array(arr)) => !arr.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        Some(_) => true,
    }
}

fn extract_permission_option_id(options: Option<&[Value]>, decision: PermissionDecision) -> String {
    let desired_kinds: &[&str] = match decision {
        PermissionDecision::Allow => &["allow_once", "allow_always", "allow"],
        PermissionDecision::Deny => &["reject_once", "reject_always", "reject", "deny"],
        PermissionDecision::Cancel => return String::new(),
    };
    let fallback = match decision {
        PermissionDecision::Allow => "allow",
        PermissionDecision::Deny => "deny",
        PermissionDecision::Cancel => "",
    };

    if let Some(opts) = options {
        for wanted in desired_kinds {
            for opt in opts {
                let kind = opt
                    .get("kind")
                    .and_then(Value::as_str)
                    .map(str::to_ascii_lowercase);
                if kind.as_deref() == Some(*wanted)
                    && let Some(oid) = opt
                        .get("optionId")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                {
                    return oid.to_string();
                }
            }
        }
        for opt in opts {
            if let Some(oid) = opt
                .get("optionId")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let lower = oid.to_ascii_lowercase();
                let matches_id = match decision {
                    PermissionDecision::Allow => lower.contains("allow") || lower.contains("yes"),
                    PermissionDecision::Deny => {
                        lower.contains("deny")
                            || lower.contains("reject")
                            || lower.contains("block")
                    }
                    PermissionDecision::Cancel => false,
                };
                if matches_id {
                    return oid.to_string();
                }
            }
        }
    }

    fallback.to_string()
}

fn build_permission_response_json(
    req_id: &Value,
    options: Option<&[Value]>,
    decision: PermissionDecision,
) -> Value {
    let outcome = match decision {
        PermissionDecision::Cancel => json!({ "outcome": "cancelled" }),
        PermissionDecision::Allow | PermissionDecision::Deny => {
            let option_id = extract_permission_option_id(options, decision);
            json!({
                "outcome": "selected",
                "optionId": option_id,
            })
        }
    };
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "outcome": outcome,
        }
    })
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
        "TargetFile",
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
// Tool tracking, ExecutionRung classification & memory pointer extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct ToolInvocationRecord {
    pub name: String,
    pub inputs: Vec<Value>,
    pub outputs: Vec<Value>,
}

struct ActiveToolCall {
    step_index: usize,
    name: String,
    detail: Option<String>,
    started_at: Instant,
    started_emitted: bool,
    done_emitted: bool,
    inputs: Vec<Value>,
    outputs: Vec<Value>,
}

fn is_non_empty_tool_output(val: &Value) -> bool {
    match val {
        Value::Null => false,
        Value::String(s) => !s.trim().is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
        Value::Bool(_) | Value::Number(_) => true,
    }
}

/// Collect all non-null, non-empty output payloads from an ACP `tool_call` /
/// `tool_call_update` notification without short-circuiting across `rawOutput`,
/// `output`, and `content`, so a spill notice in `content` is never masked by
/// an empty or wrapper `rawOutput`.
fn collect_non_empty_tool_outputs(update: &Value, outputs: &mut Vec<Value>) {
    for key in ["rawOutput", "output", "content"] {
        if let Some(val) = update.get(key)
            && is_non_empty_tool_output(val)
            && !outputs.contains(val)
        {
            outputs.push(val.clone());
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ObservedT3Thread {
    pub thread_id: String,
    pub host: Option<String>,
    pub environment_id: Option<String>,
    pub project: Option<String>,
    pub topic: Option<String>,
    pub status: Option<String>,
    /// True when this thread was observed solely via `t3_thread_send` (not via
    /// `launch`, `read`, or `list`), so fallback topic synthesis must not dump
    /// raw user speech or overwrite an existing tracked thread's topic.
    pub from_send: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ExtractedMemoryPointers {
    pub thread_id: Option<String>,
    pub pr_url: Option<String>,
    pub board_id: Option<String>,
    pub observed_threads: Vec<ObservedT3Thread>,
    pub observed_projects: BTreeMap<String, String>,
    pub recent_files: Vec<String>,
}

/// Derive an accurate [`ExecutionRung`] from the actual tools invoked during a turn.
///
/// Priority (highest visibility / specificity first):
/// 1. `desktop` screenshot or overlay -> [`ExecutionRung::VisualGuide`]
/// 2. `t3-code` MCP tools, `run_command` executing `t3`, or reading `t3-code` MCP schemas -> [`ExecutionRung::AsyncAgent`]
/// 3. `desktop` AX/window/action tools or reading `desktop` MCP schemas -> [`ExecutionRung::BackgroundAx`]
/// 4. Shell commands (`run_command`), non-desktop/t3 MCP tools (`board`), or file writes outside `memory_dir` -> [`ExecutionRung::Cli`]
/// 5. File reads/writes touching `memory_dir` (without higher rungs or CLI) -> [`ExecutionRung::Memory`]
/// 6. No tools invoked or pure read-only file/search inspection outside `memory_dir` -> [`ExecutionRung::DirectReply`]
#[must_use]
pub(crate) fn classify_execution_rung(
    tools: &[ToolInvocationRecord],
    memory_dir: &Path,
) -> ExecutionRung {
    if tools.is_empty() {
        return ExecutionRung::DirectReply;
    }

    let mut has_visual_guide = false;
    let mut has_async_agent = false;
    let mut has_background_ax = false;
    let mut has_cli = false;
    let mut has_memory = false;

    for tool in tools {
        let lower = tool.name.trim().to_ascii_lowercase();

        if is_visual_guide_tool(&lower, &tool.inputs) {
            has_visual_guide = true;
            continue;
        }
        if is_async_agent_tool(&lower, &tool.inputs) {
            has_async_agent = true;
            continue;
        }
        if is_background_ax_tool(&lower, &tool.inputs) {
            has_background_ax = true;
            continue;
        }
        if is_readonly_file_tool(&lower) {
            for input in &tool.inputs {
                if let Some(path) = extract_read_target_path(Some(input)) {
                    match classify_mcp_schema_path(&path) {
                        Some(ExecutionRung::AsyncAgent) => has_async_agent = true,
                        Some(ExecutionRung::BackgroundAx) => has_background_ax = true,
                        _ if is_path_strictly_inside_dir(&path, memory_dir) => has_memory = true,
                        _ => {}
                    }
                }
            }
            // Pure read-only file/search turns outside `memory_dir` and outside
            // `t3-code`/`desktop` MCP schemas never escalate to `ExecutionRung::Cli`.
            continue;
        }
        if is_memory_dir_tool(&lower, &tool.inputs, memory_dir) {
            has_memory = true;
            continue;
        }
        has_cli = true;
    }

    if has_visual_guide {
        ExecutionRung::VisualGuide
    } else if has_async_agent {
        ExecutionRung::AsyncAgent
    } else if has_background_ax {
        ExecutionRung::BackgroundAx
    } else if has_cli {
        ExecutionRung::Cli
    } else if has_memory {
        ExecutionRung::Memory
    } else {
        ExecutionRung::DirectReply
    }
}

fn is_visual_guide_tool(lower_name: &str, inputs: &[Value]) -> bool {
    if matches!(
        lower_name,
        "mcp_desktop_screenshot" | "mcp_desktop_overlay" | "desktop_screenshot" | "desktop_overlay"
    ) {
        return true;
    }
    if lower_name == "call_mcp_tool" {
        return inputs.iter().any(|input| {
            extract_mcp_server_name(Some(input)).as_deref() == Some("desktop")
                && matches!(
                    extract_mcp_tool_name(Some(input)).as_deref(),
                    Some("screenshot" | "overlay")
                )
        });
    }
    false
}

fn is_background_ax_tool(lower_name: &str, inputs: &[Value]) -> bool {
    if lower_name.starts_with("mcp_desktop_") || lower_name.starts_with("desktop_") {
        return true;
    }
    if lower_name == "call_mcp_tool" {
        return inputs
            .iter()
            .any(|input| extract_mcp_server_name(Some(input)).as_deref() == Some("desktop"));
    }
    false
}

fn is_board_host_mcp_tool_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.starts_with("host_session") || lower.starts_with("host_project")
}

fn command_invokes_board_host(cmd: &str) -> bool {
    for segment in cmd.split([';', '|', '&']) {
        let mut words = segment.split_whitespace();
        let mut saw_board = false;
        for word in words.by_ref() {
            if !saw_board {
                if word.contains('=') && !word.starts_with('/') {
                    continue;
                }
                let base = Path::new(word)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(word);
                if base == "board" {
                    saw_board = true;
                    continue;
                }
                break;
            }
            if word == "host" {
                return true;
            }
            break;
        }
    }
    false
}

fn is_async_agent_tool(lower_name: &str, inputs: &[Value]) -> bool {
    if lower_name.starts_with("mcp_t3-code_")
        || lower_name.starts_with("t3_")
        || lower_name.starts_with("mcp_copilot_host_")
        || lower_name.starts_with("mcp_board_host_")
        || is_board_host_mcp_tool_name(lower_name)
    {
        return true;
    }
    if lower_name == "call_mcp_tool" {
        return inputs.iter().any(|input| {
            let server = extract_mcp_server_name(Some(input));
            server.as_deref() == Some("t3-code")
                || (matches!(server.as_deref(), Some("copilot" | "board"))
                    && extract_mcp_tool_name(Some(input))
                        .as_deref()
                        .is_some_and(is_board_host_mcp_tool_name))
        });
    }
    if lower_name == "run_command" {
        return inputs.iter().any(|input| {
            extract_command_line(Some(input)).is_some_and(|cmd| {
                command_invokes_binary(&cmd, "t3") || command_invokes_board_host(&cmd)
            })
        });
    }
    false
}

fn is_readonly_file_tool(lower_name: &str) -> bool {
    matches!(
        lower_name,
        "read_file" | "grep_search" | "find_by_name" | "list_dir" | "view_file_outline"
    )
}

fn extract_read_target_path(args: Option<&Value>) -> Option<PathBuf> {
    if let Some(path) = extract_file_target_path(args) {
        return Some(path);
    }
    let map = args?.as_object()?;
    for key in [
        "SearchPath",
        "search_path",
        "SearchDirectory",
        "search_directory",
        "DirectoryPath",
        "directory_path",
        "AbsolutePath",
        "absolute_path",
    ] {
        if let Some(raw) = map.get(key).and_then(Value::as_str) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

fn classify_mcp_schema_path(path: &Path) -> Option<ExecutionRung> {
    let normalized = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    if normalized.contains("/mcp/t3-code/") || normalized.ends_with("/mcp/t3-code") {
        return Some(ExecutionRung::AsyncAgent);
    }
    if normalized.contains("/mcp/desktop/") || normalized.ends_with("/mcp/desktop") {
        return Some(ExecutionRung::BackgroundAx);
    }
    None
}

fn is_memory_dir_tool(lower_name: &str, inputs: &[Value], memory_dir: &Path) -> bool {
    if !is_file_write_tool(lower_name) {
        return false;
    }
    inputs.iter().any(|input| {
        extract_file_target_path(Some(input))
            .is_some_and(|path| is_path_strictly_inside_dir(&path, memory_dir))
    })
}

fn extract_command_line(input: Option<&Value>) -> Option<String> {
    let map = input?.as_object()?;
    for key in ["CommandLine", "command", "cmd"] {
        if let Some(s) = map.get(key).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn command_invokes_binary(cmd: &str, bin: &str) -> bool {
    for segment in cmd.split([';', '|', '&']) {
        let mut words = segment.split_whitespace();
        for word in words.by_ref() {
            // Skip leading env assignments like `FOO=bar`.
            if word.contains('=') && !word.starts_with('/') {
                continue;
            }
            let base = Path::new(word)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(word);
            if base == bin {
                return true;
            }
            break;
        }
    }
    false
}

/// Extract structured memory pointers (`thread_id`, `pr_url`, `board_id`),
/// observed T3 threads, and observed T3 project mappings from tool inputs/outputs,
/// the user prompt, and reply text.
#[must_use]
pub(crate) fn extract_memory_pointers(
    tools: &[ToolInvocationRecord],
    prompt: &str,
    reply: &str,
) -> ExtractedMemoryPointers {
    let mut out = ExtractedMemoryPointers::default();
    let mut thread_index_by_id: HashMap<String, usize> = HashMap::new();
    let mut tool_text_corpus: Vec<String> = Vec::new();
    let mut last_mutating_thread_id: Option<String> = None;
    let mut last_targeted_thread_id: Option<String> = None;

    for tool in tools {
        let lower = tool.name.trim().to_ascii_lowercase();
        let is_t3 = is_async_agent_tool(&lower, &tool.inputs);
        let is_board = lower.starts_with("mcp_board_")
            || (lower == "call_mcp_tool"
                && tool
                    .inputs
                    .iter()
                    .any(|i| extract_mcp_server_name(Some(i)).as_deref() == Some("board")))
            || (lower == "run_command"
                && tool.inputs.iter().any(|i| {
                    extract_command_line(Some(i))
                        .is_some_and(|c| command_invokes_binary(&c, "board"))
                }));

        if lower == "read_file" || is_file_write_tool(&lower) {
            for input in &tool.inputs {
                if let Some(path) = extract_file_target_path(Some(input)) {
                    let path_str = path.to_string_lossy().trim().to_string();
                    if !path_str.is_empty() {
                        out.recent_files.retain(|existing| existing != &path_str);
                        out.recent_files.push(path_str);
                    }
                }
            }
        }

        if is_t3 {
            let effective_name = effective_t3_tool_name(&lower, &tool.inputs);
            let input_hints = extract_t3_input_hints(&tool.inputs);

            // Collect threads from outputs first so richer server fields take
            // precedence, and merge input metadata (e.g. `t3_thread_launch`
            // `Arguments.title` / `projectId`) onto threads produced by this tool.
            let mut tool_output_threads: Vec<ObservedT3Thread> = Vec::new();
            let mut tool_output_index: HashMap<String, usize> = HashMap::new();
            for val in &tool.outputs {
                collect_t3_threads_from_value(
                    val,
                    &effective_name,
                    &mut tool_output_threads,
                    &mut tool_output_index,
                    true,
                    input_hints.environment_id.as_deref(),
                    0,
                );
            }
            let single_thread_output = tool_output_threads.len() == 1;
            for thread in &mut tool_output_threads {
                if single_thread_output && thread.topic.is_none() {
                    thread.topic.clone_from(&input_hints.title);
                }
                if thread.project.is_none() {
                    thread.project.clone_from(&input_hints.project);
                }
                if thread.host.is_none() {
                    thread.host.clone_from(&input_hints.host);
                }
            }
            for thread in tool_output_threads {
                merge_observed_t3_thread(
                    &mut out.observed_threads,
                    &mut thread_index_by_id,
                    thread,
                    true,
                );
            }

            // Also inspect tool inputs in case a tool (such as `t3_thread_send`)
            // carries `threadId` in inputs without echoing it in outputs.
            let mut tool_explicit_tid: Option<String> = None;
            for val in &tool.inputs {
                collect_t3_threads_from_value(
                    val,
                    &effective_name,
                    &mut out.observed_threads,
                    &mut thread_index_by_id,
                    false,
                    input_hints.environment_id.as_deref(),
                    0,
                );
                if tool_explicit_tid.is_none() {
                    tool_explicit_tid = extract_explicit_t3_thread_id_from_value(val, 0);
                }
            }
            for val in &tool.outputs {
                if tool_explicit_tid.is_none() {
                    tool_explicit_tid = extract_explicit_t3_thread_id_from_value(val, 0);
                }
            }
            if let Some(tid) = tool_explicit_tid {
                if is_mutating_t3_thread_tool(&effective_name) {
                    last_mutating_thread_id = Some(tid.clone());
                } else if effective_name.contains("read") || effective_name.contains("show") {
                    last_targeted_thread_id = Some(tid.clone());
                }
                if out.thread_id.is_none() {
                    out.thread_id = Some(tid);
                }
            }

            let is_project_tool = effective_name.contains("project");
            let default_env_label = extract_t3_remote_env_label(&tool.inputs);
            for val in tool.inputs.iter().chain(tool.outputs.iter()) {
                collect_t3_projects_from_value(
                    val,
                    &mut out.observed_projects,
                    is_project_tool,
                    default_env_label.as_deref(),
                    0,
                );
            }
            // Pair projectId/projectName even when split between inputs and outputs
            // (e.g. `t3_thread_launch` passing `projectName` in inputs and returning `projectId` in outputs).
            if let (Some(pid), Some(pname)) = (
                find_t3_field_in_values(
                    tool.inputs.iter().chain(tool.outputs.iter()),
                    &["projectId", "project_id"],
                    0,
                ),
                find_t3_field_in_values(
                    tool.inputs.iter().chain(tool.outputs.iter()),
                    &["projectName", "project_name"],
                    0,
                ),
            ) && pid != pname
            {
                out.observed_projects
                    .entry(qualify_project_cache_key(
                        &pname,
                        default_env_label.as_deref(),
                    ))
                    .or_insert(pid);
            }
            // Safely parse bounded spilled output files (`saved to: file://...`)
            // for T3 project metadata ONLY (never into `active_threads`).
            if is_spill_eligible_t3_tool(&effective_name) {
                let mut spilled_paths: Vec<PathBuf> = Vec::new();
                for val in &tool.outputs {
                    collect_spilled_output_paths(val, &mut spilled_paths);
                }
                for spilled_path in spilled_paths {
                    if let Some(body) = read_bounded_spilled_t3_output(&spilled_path) {
                        collect_t3_projects_from_spilled_text(
                            &body,
                            &mut out.observed_projects,
                            is_project_tool,
                            default_env_label.as_deref(),
                        );
                    }
                }
            }
        }

        for val in tool.inputs.iter().chain(tool.outputs.iter()) {
            if is_board && out.board_id.is_none() {
                out.board_id = find_board_id_in_value(val);
            }
            collect_strings_from_value(val, &mut tool_text_corpus);
        }
    }

    // Prioritize reply and prompt ahead of raw tool output when scanning text
    // (and never scan arbitrary non-board tool outputs for heuristic board IDs).
    for text in [reply, prompt] {
        if out.pr_url.is_none() {
            out.pr_url = extract_github_pr_url(text);
        }
        if out.board_id.is_none() {
            out.board_id = extract_board_task_id(text);
        }
        if out.thread_id.is_none() {
            out.thread_id = extract_t3_thread_id_from_text(text);
        }
    }

    for text in &tool_text_corpus {
        if out.pr_url.is_none() {
            out.pr_url = extract_github_pr_url(text);
        }
        if out.thread_id.is_none() {
            out.thread_id = extract_t3_thread_id_from_text(text);
        }
    }

    // Prefer the most recently interacted thread: mutating T3 call (`launch`/`send`/`delegate`),
    // then targeted `t3_thread_read`/`show`, then first observed T3 thread.
    if let Some(tid) = last_mutating_thread_id.or(last_targeted_thread_id) {
        out.thread_id = Some(tid);
    } else if let Some(first) = out.observed_threads.first() {
        out.thread_id = Some(first.thread_id.clone());
    }

    out
}

fn is_mutating_t3_thread_tool(tool_name: &str) -> bool {
    let lower = tool_name.trim().to_ascii_lowercase();
    lower.contains("launch") || lower.contains("send") || lower.contains("delegate")
}

fn effective_t3_tool_name(lower_name: &str, inputs: &[Value]) -> String {
    if lower_name == "call_mcp_tool"
        && let Some(mcp_tool) = inputs
            .iter()
            .find_map(|input| extract_mcp_tool_name(Some(input)))
    {
        return mcp_tool;
    }
    lower_name.to_string()
}

#[derive(Debug, Default)]
struct T3InputHints {
    title: Option<String>,
    project: Option<String>,
    host: Option<String>,
    environment_id: Option<String>,
}

fn extract_t3_input_hints(inputs: &[Value]) -> T3InputHints {
    let mut hints = T3InputHints::default();
    for val in inputs {
        collect_t3_input_hints(val, &mut hints, 0);
    }
    hints
}

fn collect_t3_input_hints(val: &Value, hints: &mut T3InputHints, parse_depth: usize) {
    match val {
        Value::Object(map) => {
            // Prioritize nested `Arguments` / `arguments` payloads (from `call_mcp_tool`)
            // before outer wrapper fields.
            for key in ["Arguments", "arguments"] {
                if let Some(nested) = map.get(key) {
                    collect_t3_input_hints(nested, hints, parse_depth);
                }
            }
            if hints.title.is_none() {
                hints.title = map
                    .get("title")
                    .or_else(|| map.get("topic"))
                    .and_then(Value::as_str)
                    .map(unwrap_json_quoted_str)
                    .filter(|s| !s.is_empty());
            }
            if hints.project.is_none() {
                hints.project = map
                    .get("projectName")
                    .or_else(|| map.get("project"))
                    .or_else(|| map.get("projectId"))
                    .or_else(|| map.get("project_id"))
                    .and_then(Value::as_str)
                    .map(unwrap_json_quoted_str)
                    .filter(|s| !s.is_empty());
            }
            if hints.host.is_none() {
                hints.host = extract_normalized_t3_host(map);
            }
            if hints.environment_id.is_none() {
                hints.environment_id = extract_explicit_t3_environment_id(map).flatten();
            }
        }
        Value::String(s) if parse_depth < MAX_JSON_STRING_PARSE_DEPTH => {
            let unwrapped = unwrap_json_quoted_str(s);
            if (unwrapped.starts_with('{') || unwrapped.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Value>(&unwrapped)
            {
                collect_t3_input_hints(&parsed, hints, parse_depth + 1);
            }
        }
        _ => {}
    }
}

/// Extract an explicit environment field from a JSON map.
///
/// Returns:
/// - `None` if no environment field is present on `map` (inherit from parent),
/// - `Some(None)` if an explicit local environment (`"local"` / `"environment-local"`) is present,
/// - `Some(Some(env_id))` if a non-local remote environment ID is present.
fn extract_explicit_t3_environment_id(
    map: &serde_json::Map<String, Value>,
) -> Option<Option<String>> {
    for key in ["environmentId", "environment_id"] {
        if let Some(raw) = map.get(key).and_then(Value::as_str) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(normalize_remote_environment_id(trimmed));
            }
        }
    }
    if let Some(env_obj) = map.get("environment").and_then(Value::as_object) {
        for key in ["id", "environmentId", "environment_id"] {
            if let Some(raw) = env_obj.get(key).and_then(Value::as_str) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    return Some(normalize_remote_environment_id(trimmed));
                }
            }
        }
    }
    None
}

fn extract_normalized_t3_host(map: &serde_json::Map<String, Value>) -> Option<String> {
    map.get("host")
        .or_else(|| map.get("device"))
        .and_then(Value::as_str)
        .map(unwrap_json_quoted_str)
        .filter(|s| !s.is_empty())
        .map(|raw| {
            if raw.eq_ignore_ascii_case("environment-local") {
                "local".to_string()
            } else {
                raw
            }
        })
        .or_else(|| {
            map.get("environmentId")
                .or_else(|| map.get("environment_id"))
                .and_then(Value::as_str)
                .map(unwrap_json_quoted_str)
                .filter(|s| {
                    s.eq_ignore_ascii_case("environment-local") || s.eq_ignore_ascii_case("local")
                })
                .map(|_| "local".to_string())
        })
}

fn merge_observed_t3_thread(
    out: &mut Vec<ObservedT3Thread>,
    index_by_id: &mut HashMap<String, usize>,
    incoming: ObservedT3Thread,
    overwrite_status: bool,
) {
    if let Some(&idx) = index_by_id.get(&incoming.thread_id) {
        let existing = &mut out[idx];
        if existing.host.is_none() {
            existing.host = incoming.host;
        }
        if existing.environment_id.is_none() {
            existing.environment_id = incoming.environment_id;
        }
        if existing.project.is_none() {
            existing.project = incoming.project;
        }
        if existing.topic.is_none() {
            existing.topic = incoming.topic;
        }
        if incoming.status.is_some() && (overwrite_status || existing.status.is_none()) {
            existing.status = incoming.status;
        }
        existing.from_send = existing.from_send && incoming.from_send;
    } else {
        let idx = out.len();
        index_by_id.insert(incoming.thread_id.clone(), idx);
        out.push(incoming);
    }
}

fn collect_strings_from_value(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) if !s.trim().is_empty() => out.push(s.clone()),
        Value::Array(items) => {
            for item in items.iter().take(64) {
                collect_strings_from_value(item, out);
            }
        }
        Value::Object(map) => {
            for v in map.values().take(64) {
                collect_strings_from_value(v, out);
            }
        }
        _ => {}
    }
}

fn is_send_only_t3_tool(tool_name: &str) -> bool {
    let lower = tool_name.trim().to_ascii_lowercase();
    lower.contains("send") && !lower.contains("launch")
}

fn collect_t3_threads_from_value(
    val: &Value,
    tool_name: &str,
    out: &mut Vec<ObservedT3Thread>,
    index_by_id: &mut HashMap<String, usize>,
    overwrite_status: bool,
    inherited_environment_id: Option<&str>,
    parse_depth: usize,
) {
    match val {
        Value::Object(map) => {
            let effective_environment_id: Option<String> =
                match extract_explicit_t3_environment_id(map) {
                    Some(explicit) => explicit,
                    None => inherited_environment_id.map(ToString::to_string),
                };

            let direct_id = map
                .get("threadId")
                .or_else(|| map.get("thread_id"))
                .or_else(|| map.get("session_id"))
                .or_else(|| map.get("sessionId"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .or_else(|| {
                    map.get("link")
                        .or_else(|| map.get("deep_link"))
                        .and_then(Value::as_str)
                        .and_then(extract_session_id_from_deep_link)
                });

            let title = map
                .get("title")
                .or_else(|| map.get("topic"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let status = map
                .get("status")
                .or_else(|| map.get("workState"))
                .or_else(|| map.get("work_state"))
                .or_else(|| map.get("state"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .or_else(|| {
                    // Starting or sending to a thread implies it is running.
                    if tool_name.contains("launch")
                        || tool_name.contains("send")
                        || tool_name.contains("delegate")
                    {
                        Some("running".to_string())
                    } else {
                        None
                    }
                });
            let project = map
                .get("projectName")
                .or_else(|| map.get("project"))
                .or_else(|| map.get("projectId"))
                .or_else(|| map.get("project_id"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let host = extract_normalized_t3_host(map);

            if let Some(tid) = direct_id
                && !is_subagent_thread_id(&tid)
                && (title.is_some() || status.is_some())
            {
                merge_observed_t3_thread(
                    out,
                    index_by_id,
                    ObservedT3Thread {
                        thread_id: tid,
                        host,
                        environment_id: effective_environment_id.clone(),
                        project,
                        topic: title,
                        status,
                        from_send: is_send_only_t3_tool(tool_name),
                    },
                    overwrite_status,
                );
            }

            for v in map.values() {
                collect_t3_threads_from_value(
                    v,
                    tool_name,
                    out,
                    index_by_id,
                    overwrite_status,
                    effective_environment_id.as_deref(),
                    parse_depth,
                );
            }
        }
        Value::Array(items) => {
            for item in items.iter().take(64) {
                collect_t3_threads_from_value(
                    item,
                    tool_name,
                    out,
                    index_by_id,
                    overwrite_status,
                    inherited_environment_id,
                    parse_depth,
                );
            }
        }
        Value::String(s) if parse_depth < MAX_JSON_STRING_PARSE_DEPTH => {
            // `agy acp` `call_mcp_tool` often wraps JSON payloads as a serialized string.
            let unwrapped = unwrap_json_quoted_str(s);
            if (unwrapped.starts_with('{') || unwrapped.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Value>(&unwrapped)
            {
                collect_t3_threads_from_value(
                    &parsed,
                    tool_name,
                    out,
                    index_by_id,
                    overwrite_status,
                    inherited_environment_id,
                    parse_depth + 1,
                );
            }
        }
        _ => {}
    }
}

fn extract_remote_env_label_from_map(map: &serde_json::Map<String, Value>) -> Option<String> {
    if let Some(env_obj) = map.get("environment").and_then(Value::as_object) {
        let env_id = env_obj
            .get("id")
            .or_else(|| env_obj.get("environmentId"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if is_local_t3_environment_id(env_id) && !env_id.is_empty() {
            return None;
        }
        let label = env_obj
            .get("name")
            .or_else(|| env_obj.get("label"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| (!env_id.is_empty()).then_some(env_id));
        if let Some(l) = label
            && !is_local_t3_environment_id(l)
        {
            return Some(l.to_string());
        }
    }
    for key in ["environmentName", "host", "device", "environmentId"] {
        if let Some(raw) = map
            .get(key)
            .and_then(Value::as_str)
            .map(unwrap_json_quoted_str)
            .filter(|s| !s.is_empty())
        {
            return (!is_local_t3_environment_id(&raw)).then_some(raw);
        }
    }
    None
}

fn extract_t3_remote_env_label(inputs: &[Value]) -> Option<String> {
    for val in inputs {
        if let Some(label) = extract_t3_remote_env_label_from_value(val, 0) {
            return Some(label);
        }
    }
    None
}

fn extract_t3_remote_env_label_from_value(val: &Value, parse_depth: usize) -> Option<String> {
    match val {
        Value::Object(map) => {
            for key in ["Arguments", "arguments"] {
                if let Some(nested) = map.get(key)
                    && let Some(label) = extract_t3_remote_env_label_from_value(nested, parse_depth)
                {
                    return Some(label);
                }
            }
            extract_remote_env_label_from_map(map)
        }
        Value::String(s) if parse_depth < MAX_JSON_STRING_PARSE_DEPTH => {
            let unwrapped = unwrap_json_quoted_str(s);
            if unwrapped.starts_with('{')
                && let Ok(parsed) = serde_json::from_str::<Value>(&unwrapped)
            {
                return extract_t3_remote_env_label_from_value(&parsed, parse_depth + 1);
            }
            None
        }
        _ => None,
    }
}

fn qualify_project_cache_key(name: &str, remote_env: Option<&str>) -> String {
    match remote_env
        .map(str::trim)
        .filter(|s| !is_local_t3_environment_id(s))
    {
        Some(env) => format!("{name}@{env}"),
        None => name.to_string(),
    }
}

fn collect_t3_projects_from_value(
    val: &Value,
    out: &mut BTreeMap<String, String>,
    in_projects_context: bool,
    inherited_remote_env: Option<&str>,
    parse_depth: usize,
) {
    match val {
        Value::Object(map) => {
            let local_remote_env = extract_remote_env_label_from_map(map);
            let effective_remote_env = local_remote_env.as_deref().or(inherited_remote_env);

            let explicit_project_id = map
                .get("projectId")
                .or_else(|| map.get("project_id"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let explicit_project_name = map
                .get("projectName")
                .or_else(|| map.get("project_name"))
                .or_else(|| map.get("project"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());

            let mut matched_project = false;
            if let (Some(pid), Some(pname)) = (explicit_project_id, explicit_project_name)
                && pname != pid
            {
                out.insert(
                    qualify_project_cache_key(pname, effective_remote_env),
                    pid.to_string(),
                );
                matched_project = true;
            } else if in_projects_context
                && !map.contains_key("projects")
                && !map.contains_key("threadId")
                && !map.contains_key("thread_id")
                && !map.contains_key("runId")
            {
                let pid = explicit_project_id.or_else(|| {
                    map.get("id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                });
                let pname = explicit_project_name
                    .or_else(|| {
                        ["name", "title"].into_iter().find_map(|key| {
                            map.get(key)
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                        })
                    })
                    .or_else(|| {
                        map.get("repositoryIdentity")
                            .and_then(Value::as_object)
                            .and_then(|repo| {
                                ["name", "displayName"].into_iter().find_map(|key| {
                                    repo.get(key)
                                        .and_then(Value::as_str)
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                })
                            })
                    })
                    .or_else(|| {
                        ["cwd", "workspaceRoot", "repoPath", "path"]
                            .into_iter()
                            .find_map(|key| {
                                map.get(key)
                                    .and_then(Value::as_str)
                                    .and_then(|p| Path::new(p.trim()).file_name())
                                    .and_then(|s| s.to_str())
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                            })
                    });
                if let (Some(pid), Some(pname)) = (pid, pname) {
                    out.insert(
                        qualify_project_cache_key(pname, effective_remote_env),
                        pid.to_string(),
                    );
                    matched_project = true;
                }
            }

            for (k, v) in map {
                let child_in_projects = if k == "projects" || k == "project" {
                    true
                } else if matched_project {
                    false
                } else {
                    in_projects_context
                        && matches!(
                            k.as_str(),
                            "output" | "result" | "content" | "text" | "data" | "items"
                        )
                };
                collect_t3_projects_from_value(
                    v,
                    out,
                    child_in_projects,
                    effective_remote_env,
                    parse_depth,
                );
            }
        }
        Value::Array(items) => {
            for item in items.iter().take(64) {
                collect_t3_projects_from_value(
                    item,
                    out,
                    in_projects_context,
                    inherited_remote_env,
                    parse_depth,
                );
            }
        }
        Value::String(s) if parse_depth < MAX_JSON_STRING_PARSE_DEPTH => {
            let unwrapped = unwrap_json_quoted_str(s);
            if (unwrapped.starts_with('{') || unwrapped.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Value>(&unwrapped)
            {
                collect_t3_projects_from_value(
                    &parsed,
                    out,
                    in_projects_context,
                    inherited_remote_env,
                    parse_depth + 1,
                );
            }
        }
        _ => {}
    }
}

fn is_spill_eligible_t3_tool(effective_name: &str) -> bool {
    let lower = effective_name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "t3_project_list"
            | "t3_thread_list"
            | "t3_thread_search"
            | "t3_thread_launch"
            | "mcp_t3-code_t3_project_list"
            | "mcp_t3-code_t3_thread_list"
            | "mcp_t3-code_t3_thread_search"
            | "mcp_t3-code_t3_thread_launch"
            | "host_projects_list"
            | "host_sessions_list"
            | "host_session_launch"
            | "mcp_copilot_host_projects_list"
            | "mcp_copilot_host_sessions_list"
            | "mcp_copilot_host_session_launch"
            | "mcp_board_host_projects_list"
            | "mcp_board_host_sessions_list"
            | "mcp_board_host_session_launch"
    )
}

fn extract_explicit_t3_thread_id_from_value(val: &Value, parse_depth: usize) -> Option<String> {
    match val {
        Value::Object(map) => {
            if let Some(tid) = map
                .get("threadId")
                .or_else(|| map.get("thread_id"))
                .or_else(|| map.get("session_id"))
                .or_else(|| map.get("sessionId"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !is_subagent_thread_id(s))
            {
                return Some(tid.to_string());
            }
            if let Some(tid) = map
                .get("link")
                .or_else(|| map.get("deep_link"))
                .and_then(Value::as_str)
                .and_then(extract_session_id_from_deep_link)
                .filter(|s| !is_subagent_thread_id(s))
            {
                return Some(tid);
            }
            for key in ["Arguments", "arguments", "output", "result"] {
                if let Some(nested) = map.get(key)
                    && let Some(tid) = extract_explicit_t3_thread_id_from_value(nested, parse_depth)
                {
                    return Some(tid);
                }
            }
            None
        }
        Value::String(s) if parse_depth < MAX_JSON_STRING_PARSE_DEPTH => {
            let unwrapped = unwrap_json_quoted_str(s);
            if (unwrapped.starts_with('{') || unwrapped.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Value>(&unwrapped)
            {
                return extract_explicit_t3_thread_id_from_value(&parsed, parse_depth + 1);
            }
            None
        }
        _ => None,
    }
}

fn collect_spilled_output_paths(val: &Value, out: &mut Vec<PathBuf>) {
    match val {
        Value::String(s) => extract_spilled_paths_from_text(s, out),
        Value::Array(items) => {
            for item in items.iter().take(64) {
                collect_spilled_output_paths(item, out);
            }
        }
        Value::Object(map) => {
            for v in map.values().take(64) {
                collect_spilled_output_paths(v, out);
            }
        }
        _ => {}
    }
}

fn extract_spilled_paths_from_text(text: &str, out: &mut Vec<PathBuf>) {
    const MARKER: &str = "saved to:";
    let lower = text.to_ascii_lowercase();
    let mut offset = 0;
    while let Some(rel) = lower[offset..].find(MARKER) {
        let after_idx = offset + rel + MARKER.len();
        let rest = text[after_idx..].trim_start();
        let line = rest.lines().next().unwrap_or("").trim();
        let candidate_raw = line
            .trim_matches(|c: char| {
                matches!(c, '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '<' | '>')
            })
            .trim_end_matches(|c: char| {
                matches!(c, '.' | ',' | ';' | ')' | ']' | '>' | '"' | '\'')
            });
        // Prefer the full trimmed line ONLY when it resolves to an existing file (supporting
        // spaces in paths); otherwise fall back to the first whitespace-delimited token so
        // trailing prose like `(142 KB)` or `. Use read_file.` does not break path parsing.
        let resolved = parse_spilled_path_candidate(candidate_raw)
            .filter(|p| p.is_file())
            .or_else(|| {
                let first_tok = candidate_raw.split_whitespace().next()?;
                let trimmed_tok = first_tok.trim_end_matches(|c: char| {
                    matches!(c, '.' | ',' | ';' | ')' | ']' | '>' | '"' | '\'')
                });
                parse_spilled_path_candidate(trimmed_tok)
            })
            .or_else(|| parse_spilled_path_candidate(candidate_raw));
        if let Some(path) = resolved
            && !out.contains(&path)
        {
            out.push(path);
        }
        offset = after_idx;
    }
}

fn parse_spilled_path_candidate(raw: &str) -> Option<PathBuf> {
    let stripped = if let Some(uri_rest) = raw
        .strip_prefix("file://")
        .or_else(|| raw.strip_prefix("FILE://"))
    {
        let decoded = percent_decode_path(uri_rest);
        if decoded.starts_with('/') {
            decoded
        } else {
            return None;
        }
    } else if raw.starts_with('/') {
        raw.to_string()
    } else {
        return None;
    };

    let path = PathBuf::from(&stripped);
    if !path.is_absolute() || path.components().any(|c| matches!(c, Component::ParentDir)) {
        return None;
    }
    Some(path)
}

fn percent_decode_path(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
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

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn is_spilled_step_output_path(path: &Path) -> bool {
    let mut rev = path.components().rev();
    let Some(Component::Normal(file)) = rev.next() else {
        return false;
    };
    if file.to_str() != Some("output.txt") {
        return false;
    }
    let Some(Component::Normal(step_id)) = rev.next() else {
        return false;
    };
    let Some(step_str) = step_id.to_str() else {
        return false;
    };
    if step_str.is_empty()
        || !step_str
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    {
        return false;
    }
    matches!(
        rev.next(),
        Some(Component::Normal(dir)) if dir.to_str() == Some("steps")
    )
}

/// Safely read up to [`MAX_SPILLED_T3_OUTPUT_BYTES`] (128 KiB) from a local
/// spilled tool output file ONLY if it canonicalizes cleanly to a regular
/// `.../steps/<id>/output.txt` file under `~/.gemini/` or `std::env::temp_dir()`.
fn read_bounded_spilled_t3_output(path: &Path) -> Option<String> {
    if !path.is_absolute() || path.components().any(|c| matches!(c, Component::ParentDir)) {
        return None;
    }
    let canon = fs::canonicalize(path).ok()?;
    let meta = fs::metadata(&canon).ok()?;
    if !meta.is_file() || !is_spilled_step_output_path(&canon) {
        return None;
    }

    let mut allowed_roots: Vec<PathBuf> = Vec::with_capacity(2);
    if let Some(home) = dirs::home_dir() {
        let gemini_dir = home.join(".gemini");
        if let Ok(canon_gemini) = fs::canonicalize(&gemini_dir) {
            allowed_roots.push(canon_gemini);
        }
    }
    if let Ok(canon_tmp) = fs::canonicalize(std::env::temp_dir()) {
        allowed_roots.push(canon_tmp);
    }

    if !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        tracing::debug!(
            path = %canon.display(),
            "refusing to read spilled T3 output outside ~/.gemini or temp_dir"
        );
        return None;
    }

    let file = fs::File::open(&canon).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_SPILLED_T3_OUTPUT_BYTES as u64)
        .read_to_end(&mut buf)
        .ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn find_t3_field_in_values<'a>(
    values: impl IntoIterator<Item = &'a Value>,
    keys: &[&str],
    parse_depth: usize,
) -> Option<String> {
    for val in values {
        if let Some(found) = find_t3_field_in_value(val, keys, parse_depth) {
            return Some(found);
        }
    }
    None
}

fn find_t3_field_in_value(val: &Value, keys: &[&str], parse_depth: usize) -> Option<String> {
    match val {
        Value::Object(map) => {
            for key in keys {
                if let Some(s) = map
                    .get(*key)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return Some(s.to_string());
                }
            }
            for nested_key in ["Arguments", "arguments", "output", "result"] {
                if let Some(nested) = map.get(nested_key)
                    && let Some(found) = find_t3_field_in_value(nested, keys, parse_depth)
                {
                    return Some(found);
                }
            }
            None
        }
        Value::String(s) if parse_depth < MAX_JSON_STRING_PARSE_DEPTH => {
            let unwrapped = unwrap_json_quoted_str(s);
            if (unwrapped.starts_with('{') || unwrapped.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Value>(&unwrapped)
            {
                return find_t3_field_in_value(&parsed, keys, parse_depth + 1);
            }
            None
        }
        _ => None,
    }
}

fn find_projects_array_slice(trimmed: &str) -> Option<&str> {
    let mut in_string = false;
    let mut escape = false;
    let mut str_start: Option<usize> = None;
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let ch = trimmed[i..].chars().next()?;
        let next_i = i + ch.len_utf8();
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
                if let Some(start) = str_start.take()
                    && &trimmed[start..i] == "projects"
                {
                    let after_key = trimmed[next_i..].trim_start();
                    if let Some(after_colon) = after_key.strip_prefix(':') {
                        let after_colon = after_colon.trim_start();
                        if after_colon.starts_with('[') {
                            return Some(after_colon);
                        }
                    }
                }
            }
        } else if ch == '"' {
            in_string = true;
            str_start = Some(next_i);
        }
        i = next_i;
    }
    None
}

fn collect_t3_projects_from_spilled_text(
    text: &str,
    out: &mut BTreeMap<String, String>,
    is_project_tool: bool,
    inherited_remote_env: Option<&str>,
) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
        collect_t3_projects_from_value(&parsed, out, is_project_tool, inherited_remote_env, 0);
        return;
    }

    // Fallback for spilled files truncated past 128 KiB (e.g. `{"projects":[{...},...`
    // where the outer `{` never closes): scope directly to the `"projects": [...]`
    // array when present so sibling metadata objects (like `{"environment":{...}}`)
    // are never misclassified as projects.
    let (scan_slice, element_is_project) =
        if let Some(projects_arr) = find_projects_array_slice(trimmed) {
            (projects_arr, true)
        } else if trimmed.starts_with('[') {
            (trimmed, is_project_tool)
        } else {
            (trimmed, false)
        };

    const MAX_FALLBACK_OBJECTS: usize = 256;
    let mut in_string = false;
    let mut escape = false;
    let mut bracket_depth: usize = 0;
    let mut open_stack: Vec<usize> = Vec::new();
    let mut parsed_count = 0usize;

    for (idx, ch) in scan_slice.char_indices() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '[' => bracket_depth += 1,
            ']' => {
                if bracket_depth > 0 {
                    bracket_depth -= 1;
                    if bracket_depth == 0 && element_is_project {
                        break;
                    }
                }
            }
            '{' => open_stack.push(idx),
            '}' => {
                if let Some(start) = open_stack.pop()
                    && open_stack.is_empty()
                {
                    if parsed_count >= MAX_FALLBACK_OBJECTS {
                        break;
                    }
                    parsed_count += 1;
                    if let Ok(parsed) = serde_json::from_str::<Value>(&scan_slice[start..=idx]) {
                        collect_t3_projects_from_value(
                            &parsed,
                            out,
                            element_is_project,
                            inherited_remote_env,
                            0,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

fn find_board_id_in_value(val: &Value) -> Option<String> {
    match val {
        Value::Object(map) => {
            for key in ["id", "task", "task_id", "board_id"] {
                if let Some(s) = map.get(key).and_then(Value::as_str)
                    && let Some(found) = extract_board_task_id(s)
                {
                    return Some(found);
                }
            }
            for v in map.values() {
                if let Some(found) = find_board_id_in_value(v) {
                    return Some(found);
                }
            }
            None
        }
        Value::Array(items) => {
            for item in items.iter().take(32) {
                if let Some(found) = find_board_id_in_value(item) {
                    return Some(found);
                }
            }
            None
        }
        Value::String(s) => extract_board_task_id(s),
        _ => None,
    }
}

/// Extract the first GitHub pull request URL (`https://github.com/<owner>/<repo>/pull/<N>`).
#[must_use]
pub(crate) fn extract_github_pr_url(text: &str) -> Option<String> {
    const PREFIX: &str = "https://github.com/";
    let mut search = text;
    while let Some(pos) = search.find(PREFIX) {
        let candidate = &search[pos..];
        let end = candidate
            .find(|c: char| {
                c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '\'' | ',' | ';')
            })
            .unwrap_or(candidate.len());
        let raw_url = candidate[..end].trim_end_matches('.');
        let rest = &raw_url[PREFIX.len()..];
        let mut parts = rest.split('/');
        if let (Some(owner), Some(repo), Some("pull"), Some(num_raw)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        {
            let digits: String = num_raw.chars().take_while(char::is_ascii_digit).collect();
            if is_valid_github_segment(owner) && is_valid_github_segment(repo) && !digits.is_empty()
            {
                return Some(format!("{PREFIX}{owner}/{repo}/pull/{digits}"));
            }
        }
        search = &search[pos + PREFIX.len()..];
    }
    None
}

fn is_valid_github_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn extract_session_id_from_deep_link(link: &str) -> Option<String> {
    if let Some(id) = extract_t3_thread_uri(link) {
        return Some(id);
    }
    let trimmed = link.trim();
    let (scheme, rest) = trimmed.split_once("://")?;
    if scheme.is_empty()
        || !scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '+'))
    {
        return None;
    }
    let path = rest
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .trim_end_matches('/');
    let seg = path.rsplit('/').next()?.trim();
    if seg.len() >= 4
        && seg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ':'))
        && !is_subagent_thread_id(seg)
    {
        Some(seg.to_string())
    } else {
        None
    }
}

fn extract_t3_thread_uri(text: &str) -> Option<String> {
    const SCHEME: &str = "t3-thread://";
    let pos = text.find(SCHEME)?;
    let rest = &text[pos + SCHEME.len()..];
    let raw: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ':'))
        .collect();
    let id = raw.trim_end_matches(':');
    if id.len() >= 4 && !is_subagent_thread_id(id) {
        Some(id.to_string())
    } else {
        None
    }
}

fn extract_t3_thread_id_from_text(text: &str) -> Option<String> {
    if let Some(id) = extract_t3_thread_uri(text) {
        return Some(id);
    }

    // Look for explicit `mcp:<uuid>`, `t3-<id>` slugs, or UUIDs mentioned alongside `thread`/`t3`.
    let lower = text.to_ascii_lowercase();
    let mentions_t3 = lower.contains("t3") || lower.contains("thread");
    for raw_tok in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '(' | ')' | '[' | ']' | ',' | ';' | '<' | '>'
            )
    }) {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, '.' | ':' | '`'));
        if tok.is_empty() || is_subagent_thread_id(tok) {
            continue;
        }
        if let Some(rest) = tok.strip_prefix("mcp:")
            && is_uuid_v4_like(rest)
        {
            return Some(tok.to_string());
        }
        if let Some(rest) = tok.strip_prefix("t3-")
            && rest.len() >= 2
            && !matches!(rest, "code" | "thread" | "cli" | "mcp" | "bin")
            && rest.chars().any(|c| c.is_ascii_digit())
            && rest
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        {
            return Some(tok.to_string());
        }
        if mentions_t3 && is_uuid_v4_like(tok) {
            return Some(tok.to_string());
        }
    }
    None
}

fn is_uuid_v4_like(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            if b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Extract a board task ID such as `agent-desktop-60` from text.
#[must_use]
pub(crate) fn extract_board_task_id(text: &str) -> Option<String> {
    for raw_tok in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '<' | '>' | '/' | '`'
            )
    }) {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, '.' | ':' | '#'));
        if is_board_task_id_token(tok) {
            return Some(tok.to_string());
        }
    }
    None
}

fn is_board_task_id_token(tok: &str) -> bool {
    if tok.len() < 5 || tok.len() > 48 || is_uuid_v4_like(tok) {
        return false;
    }
    let Some((prefix, num)) = tok.rsplit_once('-') else {
        return false;
    };
    if num.is_empty() || num.len() > 6 || !num.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    if prefix.len() < 3
        || !prefix
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_lowercase())
    {
        return false;
    }
    if !prefix
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return false;
    }
    if prefix.ends_with('-') || prefix.contains("--") {
        return false;
    }
    // Require a multi-segment repo slug (e.g. `agent-desktop-60`) or explicit
    // `board-<N>` / `task-<N>`, while rejecting model/protocol/diagnostic prefixes.
    const REJECT_PREFIXES: &[&str] = &[
        "gemini", "claude", "gpt", "utf", "sha", "iso", "rfc", "http", "https", "t3", "pr", "acp",
        "exit", "aria", "pull", "line", "step", "test", "code",
    ];
    let first_seg = prefix.split('-').next().unwrap_or(prefix);
    if REJECT_PREFIXES.contains(&first_seg) {
        return false;
    }
    prefix.contains('-') || matches!(prefix, "board" | "task")
}

// ---------------------------------------------------------------------------
// Warm ACP child process wrapper & RAII cleanup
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
    cwd: PathBuf,
    effective_mcp_config_path: PathBuf,
    spawned_at: Instant,
    stdin_tx: Option<std_mpsc::SyncSender<StdinRequest>>,
    stdout_rx: std_mpsc::Receiver<StdoutMsg>,
    stdout_notify: Arc<Notify>,
    stderr_tail: Arc<Mutex<String>>,
    session_id: String,
    model: String,
    effort: LlmEffort,
    next_rpc_id: u64,
    preamble_sent: bool,
    turns_completed: usize,
    tool_count: usize,
    last_synced_hub_seq: Option<i64>,
    terminated: bool,
}

impl Drop for WarmProcess {
    fn drop(&mut self) {
        if !self.terminated {
            self.terminated = true;
            drop(self.stdin_tx.take());
            run_blocking_aware(|| terminate_child_tree(&mut self.child));
        }
    }
}

impl WarmProcess {
    #[allow(clippy::too_many_arguments)]
    fn spawn_process(
        agy_bin: &Path,
        model: &str,
        effort: LlmEffort,
        unsafe_skip_permissions: bool,
        memory_dir: Option<&Path>,
        extra_add_dirs: &[PathBuf],
        gemini_dir: Option<&Path>,
        effective_mcp_config_path: PathBuf,
        cwd: &Path,
    ) -> Result<Self, CopilotError> {
        let args = build_agy_acp_args_with_options(
            unsafe_skip_permissions,
            memory_dir,
            extra_add_dirs,
            gemini_dir,
        );
        let board_agent = build_copilot_board_agent(resolve_os_hostname().as_deref());
        let mut cmd = Command::new(agy_bin);
        cmd.args(&args)
            .current_dir(cwd)
            .env_remove("T3CODE_THREAD_ID")
            .env_remove("CLAUDE_CODE_SESSION_ID")
            .env_remove("OPENCODE_SESSION_ID")
            .env_remove("ANTIGRAVITY_CONVERSATION_ID")
            .env("AGENT_BOARD_HOOKS", "off")
            .env("BOARD_AGENT", &board_agent)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            // Isolate child in its own process group so reset/timeout/drop can
            // cleanly terminate the entire subtree without unsafe code.
            cmd.process_group(0);
        }

        let mut child = cmd.spawn().map_err(|err| {
            CopilotError::Llm(format!(
                "failed to spawn agy acp session ({}): {err}",
                agy_bin.display()
            ))
        })?;

        let pid = child.id();
        let mut stdin = child.stdin.take().ok_or_else(|| {
            terminate_child_tree(&mut child);
            CopilotError::Llm("failed to attach stdin pipe to agy acp process".into())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            terminate_child_tree(&mut child);
            CopilotError::Llm("failed to attach stdout pipe to agy acp process".into())
        })?;
        let stderr = child.stderr.take();

        // Dedicated stdin writer thread so writes (including permission replies
        // and session/cancel notifications) never block Tokio workers.
        let (stdin_tx, stdin_rx) = std_mpsc::sync_channel::<StdinRequest>(16);
        let _ = thread::Builder::new()
            .name(format!("agy-acp-stdin-{pid}"))
            .spawn(move || {
                while let Ok((line, ack_tx)) = stdin_rx.recv() {
                    let res = stdin
                        .write_all(line.as_bytes())
                        .and_then(|()| stdin.flush())
                        .map_err(|err| {
                            format!("failed writing JSON-RPC frame to agy stdin: {err}")
                        });
                    let failed = res.is_err();
                    let _ = ack_tx.send(res);
                    if failed {
                        break;
                    }
                }
            });

        let (stdout_tx, stdout_rx) = std_mpsc::channel();
        let stdout_notify = Arc::new(Notify::new());
        let notify_writer = Arc::clone(&stdout_notify);
        let _ = thread::Builder::new()
            .name(format!("agy-acp-stdout-{pid}"))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut buf = String::new();
                loop {
                    buf.clear();
                    match reader.read_line(&mut buf) {
                        Ok(0) => {
                            let _ = stdout_tx.send(StdoutMsg::Eof);
                            notify_writer.notify_one();
                            break;
                        }
                        Ok(_) => {
                            let line = buf.trim_end_matches(['\r', '\n']).to_string();
                            if stdout_tx.send(StdoutMsg::Line(line)).is_err() {
                                break;
                            }
                            notify_writer.notify_one();
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            let _ = stdout_tx.send(StdoutMsg::ReadErr(err.to_string()));
                            notify_writer.notify_one();
                            break;
                        }
                    }
                }
            });

        let stderr_tail = Arc::new(Mutex::new(String::new()));
        if let Some(mut stderr_pipe) = stderr {
            let tail_ref = Arc::clone(&stderr_tail);
            let _ = thread::Builder::new()
                .name(format!("agy-acp-stderr-{pid}"))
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
            cwd: cwd.to_path_buf(),
            effective_mcp_config_path,
            spawned_at: Instant::now(),
            stdin_tx: Some(stdin_tx),
            stdout_rx,
            stdout_notify,
            stderr_tail,
            session_id: String::new(),
            model: model.to_string(),
            effort,
            next_rpc_id: 1,
            preamble_sent: false,
            turns_completed: 0,
            tool_count: 0,
            last_synced_hub_seq: None,
            terminated: false,
        })
    }

    fn alloc_rpc_id(&mut self) -> u64 {
        let id = self.next_rpc_id;
        self.next_rpc_id = self.next_rpc_id.saturating_add(1);
        id
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn start_write_json(
        &self,
        payload: &Value,
    ) -> Result<oneshot::Receiver<Result<(), String>>, String> {
        let Some(stdin_tx) = self.stdin_tx.as_ref() else {
            return Err("agy acp stdin pipe is closed".to_string());
        };
        let mut line = serde_json::to_string(payload)
            .map_err(|err| format!("failed to encode JSON-RPC frame: {err}"))?;
        line.push('\n');
        let (ack_tx, ack_rx) = oneshot::channel();
        stdin_tx
            .try_send((line, ack_tx))
            .map_err(|err| format!("failed queueing JSON-RPC frame to agy stdin: {err}"))?;
        Ok(ack_rx)
    }

    /// Blocking JSON-RPC write used by synchronous hot `set_model`/`set_effort`.
    fn write_json_blocking(&self, payload: &Value, deadline: Instant) -> Result<(), String> {
        let mut ack_rx = self.start_write_json(payload)?;
        loop {
            match ack_rx.try_recv() {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(err)) => return Err(err),
                Err(oneshot::error::TryRecvError::Closed) => {
                    return Err("agy acp stdin writer exited unexpectedly".into());
                }
                Err(oneshot::error::TryRecvError::Empty) => {
                    if Instant::now() >= deadline {
                        return Err("timed out writing JSON-RPC frame to agy acp stdin".into());
                    }
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }

    /// Async receive of the next stdout message up to `wait_for`, with zero
    /// polling spin and safe execution on both `current_thread` and
    /// `multi_thread` Tokio runtimes.
    async fn recv_stdout_async(&mut self, wait_for: Duration) -> Option<StdoutMsg> {
        match self.stdout_rx.try_recv() {
            Ok(msg) => return Some(msg),
            Err(std_mpsc::TryRecvError::Disconnected) => return Some(StdoutMsg::Eof),
            Err(std_mpsc::TryRecvError::Empty) => {}
        }

        let notified = self.stdout_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        match self.stdout_rx.try_recv() {
            Ok(msg) => return Some(msg),
            Err(std_mpsc::TryRecvError::Disconnected) => return Some(StdoutMsg::Eof),
            Err(std_mpsc::TryRecvError::Empty) => {}
        }

        tokio::select! {
            biased;
            () = notified => match self.stdout_rx.try_recv() {
                Ok(msg) => Some(msg),
                Err(std_mpsc::TryRecvError::Disconnected) => Some(StdoutMsg::Eof),
                Err(std_mpsc::TryRecvError::Empty) => None,
            },
            () = tokio::time::sleep(wait_for) => None,
        }
    }

    /// Synchronous `session/set_config_option` RPC executed while the warm
    /// process is parked idle (called from `set_model` / `set_effort`).
    fn set_config_option_blocking(
        &mut self,
        config_id: &str,
        value: &str,
        timeout: Duration,
    ) -> Result<(), String> {
        if self.session_id.is_empty() {
            return Err("ACP session_id not initialized".into());
        }
        let deadline = Instant::now() + timeout;
        let req_id = self.alloc_rpc_id();
        let req = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/set_config_option",
            "params": {
                "sessionId": self.session_id,
                "configId": config_id,
                "value": value,
            }
        });
        self.write_json_blocking(&req, deadline)?;

        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(format!(
                    "timed out waiting for ACP session/set_config_option ({config_id})"
                ));
            }
            let remaining = deadline.saturating_duration_since(now);
            match self.stdout_rx.recv_timeout(remaining) {
                Ok(StdoutMsg::Line(line)) => {
                    let Some(msg) = parse_acp_line(&line) else {
                        continue;
                    };
                    match msg {
                        IncomingRpc::Response { id, error, .. } if rpc_id_matches(&id, req_id) => {
                            if let Some(err) = error {
                                return Err(format_rpc_error(&err));
                            }
                            return Ok(());
                        }
                        IncomingRpc::Notification { method, params }
                            if method == "session/update" =>
                        {
                            self.ingest_control_notification(&params);
                        }
                        IncomingRpc::Request { id, method, .. } => {
                            let reply = if method == "session/request_permission" {
                                build_permission_response_json(
                                    &id,
                                    None,
                                    PermissionDecision::Cancel,
                                )
                            } else {
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": {
                                        "code": -32601,
                                        "message": "method not supported by client",
                                    }
                                })
                            };
                            let _ = self.write_json_blocking(&reply, deadline);
                        }
                        IncomingRpc::Response { .. } | IncomingRpc::Notification { .. } => {}
                    }
                }
                Ok(StdoutMsg::Eof) | Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("agy acp exited during session/set_config_option".into());
                }
                Ok(StdoutMsg::ReadErr(err)) => {
                    return Err(format!("stdout read error during set_config_option: {err}"));
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => {
                    return Err(format!(
                        "timed out waiting for ACP session/set_config_option ({config_id})"
                    ));
                }
            }
        }
    }

    fn ingest_control_notification(&mut self, params: &Value) {
        if let Some(update) = params.get("update")
            && update.get("sessionUpdate").and_then(Value::as_str)
                == Some("available_commands_update")
            && let Some(arr) = update.get("availableCommands").and_then(Value::as_array)
        {
            self.tool_count = arr.len();
        }
    }

    fn stderr_snippet(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|guard| sanitize_text(guard.trim(), 400))
            .unwrap_or_default()
    }

    fn terminate(mut self) {
        if !self.terminated {
            self.terminated = true;
            // Drop stdin channel first so the writer thread closes stdin cleanly
            // before signaling the process group.
            drop(self.stdin_tx.take());
            terminate_child_tree(&mut self.child);
        }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnOutcomeStatus {
    Ok,
    Cancelled,
    Failed,
}

impl TurnOutcomeStatus {
    const fn is_ok(self) -> bool {
        matches!(self, Self::Ok)
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }
}

/// Warm persistent `agy acp --stdio` (JSON-RPC 2.0) session manager for Tier 2
/// `desktop-copilot`.
pub struct AgyStreamSession {
    config: CopilotConfig,
    clock: Arc<dyn Clock>,
    memory: Arc<MemoryStore>,
    state: Mutex<SessionState>,
    permission_handler: Mutex<Option<PermissionPromptHandler>>,
    turn_lock: tokio::sync::Mutex<()>,
    cancel_grace_timeout: Duration,
    http_mcp_settle_ms: u64,
    mcp_config_path: Option<PathBuf>,
    source_gemini_dir: PathBuf,
    isolated_gemini_dir_override: Option<PathBuf>,
    mcp_servers: Vec<McpServerSpec>,
    hub_sync_notifier: Option<Arc<Notify>>,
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
        let has_perm_handler = self.permission_handler.lock().is_ok_and(|g| g.is_some());
        f.debug_struct("AgyStreamSession")
            .field("agy_bin", &self.config.agy_bin)
            .field("model", &model)
            .field("effort", &effort)
            .field("conversation_id", &conversation_id)
            .field("usage", &usage)
            .field("child_pid", &pid)
            .field("has_permission_handler", &has_perm_handler)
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
        let _ = self.memory.checkpoint_wal();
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
        let http_mcp_settle_ms = config.http_mcp_settle_ms;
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
            permission_handler: Mutex::new(None),
            turn_lock: tokio::sync::Mutex::new(()),
            cancel_grace_timeout: CANCEL_GRACE_TIMEOUT,
            http_mcp_settle_ms,
            mcp_config_path: None,
            source_gemini_dir: default_source_gemini_dir(),
            isolated_gemini_dir_override: None,
            mcp_servers: Vec::new(),
            hub_sync_notifier: None,
        }
    }

    /// Attach a non-blocking wakeup handle notified after each completed turn so
    /// the background Fleet Hub sync worker flushes local outbox entries immediately
    /// without adding any latency to the HUD turn path.
    #[must_use]
    pub fn with_hub_sync_notifier(mut self, notifier: Arc<Notify>) -> Self {
        self.hub_sync_notifier = Some(notifier);
        self
    }

    /// Attach session-scoped stdio MCP servers injected via ACP `session/new`
    /// (`mcpServers`), such as the built-in `desktop copilot mcp` server.
    #[must_use]
    pub fn with_mcp_servers(mut self, servers: Vec<McpServerSpec>) -> Self {
        self.mcp_servers = servers;
        self
    }

    /// Override the bounded HTTP MCP readiness settle window in milliseconds
    /// (`0` disables the settle wait).
    #[must_use]
    pub fn with_http_mcp_settle_ms(mut self, settle_ms: u64) -> Self {
        self.http_mcp_settle_ms = settle_ms;
        self
    }

    /// Override the `mcp_config.json` path inspected when deciding whether
    /// remote HTTP MCP servers are enabled (and used as the source config
    /// when filtering into an isolated `--gemini-dir`).
    #[must_use]
    pub fn with_mcp_config_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.mcp_config_path = Some(path.into());
        self
    }

    /// Override the source `~/.gemini` directory inspected when materializing
    /// an isolated `--gemini-dir` (useful in tests). When `with_mcp_config_path`
    /// is not set, source `mcp_config.json` defaults to `<source_gemini_dir>/config/mcp_config.json`.
    #[must_use]
    pub fn with_source_gemini_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.source_gemini_dir = path.into();
        self
    }

    /// Override the target directory materialized when `isolated_gemini_dir` is enabled.
    #[must_use]
    pub fn with_isolated_gemini_dir_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.isolated_gemini_dir_override = Some(path.into());
        self
    }

    fn effective_source_mcp_config_path(&self) -> PathBuf {
        self.mcp_config_path.clone().unwrap_or_else(|| {
            self.source_gemini_dir
                .join("config")
                .join("mcp_config.json")
        })
    }

    fn resolve_launch_gemini_and_mcp(&self, stop: &AtomicBool) -> (Option<PathBuf>, PathBuf) {
        let source_mcp = self.effective_source_mcp_config_path();
        if !self.config.isolated_gemini_dir {
            return (None, source_mcp);
        }
        let target = self
            .isolated_gemini_dir_override
            .clone()
            .unwrap_or_else(|| resolve_isolated_gemini_dir(Some(&self.config.memory_dir)));
        let effective_allowed =
            resolve_effective_allowed_mcp_servers(&self.config, &source_mcp, stop);
        match materialize_isolated_gemini_dir_with_sandbox_allow(
            &self.source_gemini_dir,
            &target,
            Some(&source_mcp),
            &effective_allowed,
            &self.config.sandbox_allow,
        ) {
            Ok(Some(isolated_dir)) => {
                let effective_mcp = isolated_dir.join("config").join("mcp_config.json");
                (Some(isolated_dir), effective_mcp)
            }
            Ok(None) => (None, source_mcp),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    target = %target.display(),
                    "failed materializing isolated --gemini-dir; falling back to default ~/.gemini"
                );
                (None, source_mcp)
            }
        }
    }

    fn evaluate_recycle_reason(
        config: &CopilotConfig,
        state: &SessionState,
        now: DateTime<Utc>,
    ) -> Option<SessionRecycleReason> {
        let has_turn_context =
            state.usage.turn_count > 0 || state.warm.as_ref().is_some_and(|w| w.preamble_sent);
        if !has_turn_context {
            return None;
        }
        if state.usage.context_tokens >= config.auto_reset_context_tokens as u64 {
            return Some(SessionRecycleReason::ContextExceeded);
        }
        let idle_secs = effective_idle_reset_secs(
            config.idle_reset_secs,
            state.usage.context_tokens,
            config.auto_reset_context_tokens,
        );
        let idle_expired = state.last_turn_at.is_some_and(|last| {
            let threshold = i64::try_from(idle_secs)
                .ok()
                .and_then(ChronoDuration::try_seconds)
                .unwrap_or(ChronoDuration::MAX);
            now.signed_duration_since(last) >= threshold
        });
        idle_expired.then_some(SessionRecycleReason::IdleExpired)
    }

    /// Return whether the currently parked warm session has exceeded its
    /// context threshold or effective idle timeout and should be proactively
    /// recycled & pre-warmed in the background.
    #[must_use]
    pub fn needs_proactive_recycle(&self) -> Option<SessionRecycleReason> {
        let guard = self.state.lock().ok()?;
        guard.warm.as_ref()?;
        Self::evaluate_recycle_reason(&self.config, &guard, self.clock.now())
    }

    /// If the currently parked warm session has exceeded `auto_reset_context_tokens`
    /// or its effective idle reset threshold, recycle it and immediately pre-warm a
    /// fresh 0-token ACP session in the background so the user's next turn hits a
    /// ready session with 0 ms `session/new` wait.
    ///
    /// Non-disruptive: returns `Ok(None)` immediately if no recycle is needed or
    /// if a turn is currently active (`turn_lock` busy).
    pub async fn recycle_and_prewarm_if_needed(
        &self,
        cwd: Option<PathBuf>,
        stop: &AtomicBool,
    ) -> Result<Option<SessionRecycleReason>, CopilotError> {
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "background recycle cancelled before start".into(),
            ));
        }
        if self.needs_proactive_recycle().is_none() {
            return Ok(None);
        }

        let Ok(_turn_guard) = self.turn_lock.try_lock() else {
            return Ok(None);
        };

        let memory_dir_for_agy = match self.memory.ensure_layout() {
            Ok(()) => Some(self.config.memory_dir.as_path()),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "failed materializing copilot memory layout before recycle prewarm"
                );
                self.config
                    .memory_dir
                    .is_dir()
                    .then_some(self.config.memory_dir.as_path())
            }
        };
        let spawn_cwd = resolve_session_cwd(cwd.as_deref(), memory_dir_for_agy);
        let (reason, old_warm, model, effort, recycle_generation) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.warm.is_none() {
                return Ok(None);
            }
            let Some(reason) =
                Self::evaluate_recycle_reason(&self.config, &guard, self.clock.now())
            else {
                return Ok(None);
            };
            guard.generation = guard.generation.saturating_add(1);
            guard.conversation_id = None;
            guard.usage = SessionUsage::default();
            guard.last_turn_at = None;
            let old = guard.warm.take();
            (
                reason,
                old,
                guard.model.clone(),
                guard.effort,
                guard.generation,
            )
        };

        if let Some(old) = old_warm {
            run_blocking_aware(move || old.terminate());
        }
        if let Err(err) = self.memory.checkpoint_wal() {
            tracing::debug!(
                error = %err,
                "best-effort WAL checkpoint during proactive recycle failed"
            );
        }

        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "background recycle cancelled before replacement prewarm".into(),
            ));
        }

        let deadline = Instant::now() + PREWARM_TIMEOUT;
        let validated_model = validate_gemini_model("model", &model)?;
        let agy_bin = resolve_default_agy(&self.config.agy_bin);
        let (gemini_dir_for_agy, effective_mcp_path) = self.resolve_launch_gemini_and_mcp(stop);

        let mut spawned = spawn_and_handshake_acp(
            &agy_bin,
            &validated_model,
            effort,
            self.config.effective_sandbox_mode(),
            memory_dir_for_agy,
            &self.config.extra_add_dirs,
            gemini_dir_for_agy.as_deref(),
            effective_mcp_path,
            &spawn_cwd,
            &self.mcp_servers,
            stop,
            deadline,
            PREWARM_TIMEOUT,
        )
        .await?;

        if stop.load(Ordering::Relaxed) {
            run_blocking_aware(move || spawned.terminate());
            return Err(CopilotError::Cancelled(
                "background recycle cancelled after replacement handshake".into(),
            ));
        }

        let alive = spawned.is_alive();
        let obsolete = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.generation == recycle_generation && guard.warm.is_none() && alive {
                guard.conversation_id = Some(spawned.session_id.clone());
                guard.usage = SessionUsage::default();
                guard.last_turn_at = None;
                guard.warm = Some(spawned);
                None
            } else {
                Some(spawned)
            }
        };
        if let Some(stale) = obsolete {
            run_blocking_aware(move || stale.terminate());
        }
        Ok(Some(reason))
    }

    /// Attach a default [`PermissionPromptHandler`] for interactive permission
    /// prompts on non-allowlisted ACP `session/request_permission` calls.
    #[must_use]
    pub fn with_permission_handler(self, handler: PermissionPromptHandler) -> Self {
        self.set_permission_handler(Some(handler));
        self
    }

    /// Install, replace, or clear the session-level [`PermissionPromptHandler`].
    pub fn set_permission_handler(&self, handler: Option<PermissionPromptHandler>) {
        if let Ok(mut guard) = self.permission_handler.lock() {
            *guard = handler;
        }
    }

    #[cfg(test)]
    fn with_cancel_grace_timeout(mut self, timeout: Duration) -> Self {
        self.cancel_grace_timeout = timeout;
        self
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

    /// Current warm session ID (`sessionId`) reported by `agy acp`, if any.
    #[must_use]
    pub fn conversation_id(&self) -> Option<String> {
        self.state
            .lock()
            .ok()
            .and_then(|s| s.conversation_id.clone())
    }

    /// Returns `true` if a warm `agy acp` child process is currently alive and parked.
    #[must_use]
    pub fn is_warm(&self) -> bool {
        let Ok(mut guard) = self.state.lock() else {
            return false;
        };
        if guard.warm.as_mut().is_some_and(WarmProcess::is_alive) {
            true
        } else {
            guard.warm = None;
            false
        }
    }

    /// OS process ID of the currently parked warm `agy acp` child, if running.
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

    /// Returns `true` if the next turn will deliver the Turn 1 `[copilot-session]`
    /// preamble (either no live warm process is parked yet, or the parked warm
    /// process was pre-warmed at 0 turns and has not yet received Turn 1).
    #[must_use]
    pub fn needs_turn1_preamble(&self) -> bool {
        let Ok(mut guard) = self.state.lock() else {
            return true;
        };
        if let Some(warm) = guard.warm.as_mut() {
            if warm.is_alive() {
                return !warm.preamble_sent;
            }
            guard.warm = None;
        }
        true
    }

    /// Spawn and complete the zero-token ACP handshake (`initialize` →
    /// `session/new` → `session/set_config_option`) in the background without
    /// sending any `session/prompt`, touching `DeskState`, or writing to
    /// `history.db`.
    ///
    /// Idempotent: returns `Ok(())` immediately if a live warm process already
    /// exists (matching `cwd` when specified, or any live warm process with
    /// completed turns). Serializes with [`Self::send_turn`], [`Self::reset`],
    /// [`Self::set_model`], and [`Self::set_effort`] so concurrent callers never
    /// spawn duplicate `agy acp` child processes.
    pub async fn prewarm(
        &self,
        cwd: Option<PathBuf>,
        stop: &AtomicBool,
    ) -> Result<(), CopilotError> {
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "prewarm cancelled before start".into(),
            ));
        }

        let deadline = Instant::now() + PREWARM_TIMEOUT;
        let _turn_guard =
            acquire_turn_lock_with_cancel(&self.turn_lock, stop, deadline, PREWARM_TIMEOUT).await?;

        let memory_dir_for_agy = match self.memory.ensure_layout() {
            Ok(()) => Some(self.config.memory_dir.as_path()),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "failed materializing copilot memory layout before prewarm"
                );
                self.config
                    .memory_dir
                    .is_dir()
                    .then_some(self.config.memory_dir.as_path())
            }
        };
        let spawn_cwd = resolve_session_cwd(cwd.as_deref(), memory_dir_for_agy);
        let (stale_warm, model, effort, prewarm_generation) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            let mut stale: Option<WarmProcess> = None;
            if let Some(warm) = guard.warm.as_mut() {
                if warm.is_alive() {
                    let cwd_matches = cwd.is_none() || warm.cwd == spawn_cwd;
                    if cwd_matches || warm.turns_completed > 0 {
                        return Ok(());
                    }
                    guard.conversation_id = None;
                    guard.usage = SessionUsage::default();
                    guard.last_turn_at = None;
                    stale = guard.warm.take();
                } else {
                    guard.conversation_id = None;
                    guard.usage = SessionUsage::default();
                    guard.last_turn_at = None;
                    stale = guard.warm.take();
                }
            }
            (stale, guard.model.clone(), guard.effort, guard.generation)
        };

        if let Some(old) = stale_warm {
            run_blocking_aware(move || old.terminate());
        }

        let validated_model = validate_gemini_model("model", &model)?;
        let agy_bin = resolve_default_agy(&self.config.agy_bin);

        let (gemini_dir_for_agy, effective_mcp_path) = self.resolve_launch_gemini_and_mcp(stop);

        let mut spawned = spawn_and_handshake_acp(
            &agy_bin,
            &validated_model,
            effort,
            self.config.effective_sandbox_mode(),
            memory_dir_for_agy,
            &self.config.extra_add_dirs,
            gemini_dir_for_agy.as_deref(),
            effective_mcp_path,
            &spawn_cwd,
            &self.mcp_servers,
            stop,
            deadline,
            PREWARM_TIMEOUT,
        )
        .await?;

        if stop.load(Ordering::Relaxed) {
            run_blocking_aware(move || spawned.terminate());
            return Err(CopilotError::Cancelled(
                "prewarm cancelled after handshake".into(),
            ));
        }

        let alive = spawned.is_alive();
        let obsolete = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.generation == prewarm_generation && guard.warm.is_none() && alive {
                guard.conversation_id = Some(spawned.session_id.clone());
                guard.usage = SessionUsage::default();
                guard.last_turn_at = None;
                guard.warm = Some(spawned);
                None
            } else {
                Some(spawned)
            }
        };
        if let Some(stale) = obsolete {
            run_blocking_aware(move || stale.terminate());
        }
        Ok(())
    }

    /// Validate and hot-switch the active Gemini model slug.
    ///
    /// If a warm `agy acp` process is currently parked and alive, switches the
    /// model in-place via `session/set_config_option` (`configId: "model"`),
    /// preserving the child process, conversation history, and KV cache. Falls
    /// back to clean respawn on the next turn only if the live RPC fails or the
    /// child has exited.
    pub fn set_model(&self, model: impl Into<String>) -> Result<(), CopilotError> {
        let validated = validate_gemini_model("model", &model.into())?;
        let turn_guard = self.turn_lock.try_lock().ok();

        let (maybe_warm, expected_gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.model == validated {
                return Ok(());
            }
            guard.model = validated.clone();
            let warm = if turn_guard.is_some() {
                guard.warm.take()
            } else {
                None
            };
            (warm, guard.generation)
        };

        if let Some(mut warm) = maybe_warm {
            let rpc_res = run_blocking_aware(|| {
                if !warm.is_alive() {
                    return Err("warm agy acp child exited".to_string());
                }
                warm.set_config_option_blocking("model", &validated, CONFIG_OPTION_TIMEOUT)
            });

            match rpc_res {
                Ok(()) => {
                    warm.model = validated;
                    let obsolete = {
                        let mut guard = self
                            .state
                            .lock()
                            .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
                        if guard.generation == expected_gen && guard.warm.is_none() {
                            guard.warm = Some(warm);
                            None
                        } else {
                            Some(warm)
                        }
                    };
                    if let Some(stale) = obsolete {
                        run_blocking_aware(move || stale.terminate());
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "hot ACP set_model failed; terminating warm child for clean respawn"
                    );
                    run_blocking_aware(move || warm.terminate());
                    self.clear_session_state_if_generation(expected_gen);
                }
            }
        }
        drop(turn_guard);
        Ok(())
    }

    /// Hot-switch the active reasoning effort (`thought_level`) tier.
    ///
    /// If a warm `agy acp` process is currently parked and alive, updates
    /// `thought_level` in-place via `session/set_config_option`, keeping the
    /// warm process and KV cache alive. Falls back to clean respawn on the next
    /// turn only if the live RPC fails or the child exited.
    pub fn set_effort(&self, effort: LlmEffort) -> Result<(), CopilotError> {
        let turn_guard = self.turn_lock.try_lock().ok();

        let (maybe_warm, expected_gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.effort == effort {
                return Ok(());
            }
            guard.effort = effort;
            let warm = if turn_guard.is_some() {
                guard.warm.take()
            } else {
                None
            };
            (warm, guard.generation)
        };

        if let Some(mut warm) = maybe_warm {
            let rpc_res = run_blocking_aware(|| {
                if !warm.is_alive() {
                    return Err("warm agy acp child exited".to_string());
                }
                warm.set_config_option_blocking(
                    "thought_level",
                    effort.as_str(),
                    CONFIG_OPTION_TIMEOUT,
                )
            });

            match rpc_res {
                Ok(()) => {
                    warm.effort = effort;
                    let obsolete = {
                        let mut guard = self
                            .state
                            .lock()
                            .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
                        if guard.generation == expected_gen && guard.warm.is_none() {
                            guard.warm = Some(warm);
                            None
                        } else {
                            Some(warm)
                        }
                    };
                    if let Some(stale) = obsolete {
                        run_blocking_aware(move || stale.terminate());
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "hot ACP set_effort failed; terminating warm child for clean respawn"
                    );
                    run_blocking_aware(move || warm.terminate());
                    self.clear_session_state_if_generation(expected_gen);
                }
            }
        }
        drop(turn_guard);
        Ok(())
    }

    /// Terminate any warm `agy acp` child process, zero session usage and
    /// conversation state, clear transient pointers in [`MemoryStore`], and
    /// run a best-effort passive SQLite WAL checkpoint.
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
        if let Err(err) = self.memory.checkpoint_wal() {
            tracing::debug!(error = %err, "best-effort WAL checkpoint on reset failed");
        }
        Ok(())
    }

    /// Send one user prompt turn through the warm persistent `agy acp` process,
    /// streaming real-time [`StreamTurnEvent`]s to `opts.on_event`.
    pub async fn send_turn(
        &self,
        prompt: &str,
        opts: StreamTurnOptions,
        stop: &AtomicBool,
    ) -> Result<StreamTurnOutcome, CopilotError> {
        self.send_turn_with_permissions(prompt, opts, None, stop)
            .await
    }

    /// Send one user prompt turn with an optional per-turn
    /// [`PermissionPromptHandler`] override (falls back to the session-level
    /// handler configured via [`Self::set_permission_handler`] if `None`).
    pub async fn send_turn_with_permissions(
        &self,
        prompt: &str,
        opts: StreamTurnOptions,
        permission_handler: Option<PermissionPromptHandler>,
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

        let timeout = Duration::from_millis(
            opts.timeout_ms
                .unwrap_or(DEFAULT_STREAM_TURN_TIMEOUT_MS)
                .max(100),
        );
        let turn_started = Instant::now();
        let deadline = turn_started + timeout;

        let _turn_guard =
            acquire_turn_lock_with_cancel(&self.turn_lock, stop, deadline, timeout).await?;

        let effective_perm_handler = permission_handler
            .or_else(|| self.permission_handler.lock().ok().and_then(|g| g.clone()));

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
        let spawn_cwd = resolve_session_cwd(opts.cwd.as_deref(), memory_dir_for_agy);

        // Evaluate idle/context/liveness/cwd resets and check out any warm process.
        // Note: model/effort mismatches are synced in-place via `session/set_config_option`
        // rather than killing the warm process.
        let (
            stale_warm,
            mut maybe_warm,
            model,
            effort,
            mut base_usage,
            mut conversation_id,
            turn_generation,
        ) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            let now = self.clock.now();

            // Fresh 0-turn pre-warmed sessions have no conversation context (`last_turn_at == None`,
            // `preamble_sent == false`) and must not churn while idle; sessions that already sent a
            // prompt (including an in-band cancelled Turn 1) honor the effective idle timeout and
            // context auto-reset threshold.
            let recycle_needed = Self::evaluate_recycle_reason(&self.config, &guard, now).is_some();
            let child_dead = guard.warm.as_mut().is_some_and(|w| !w.is_alive());
            let prewarm_cwd_mismatch = opts.cwd.is_some()
                && guard.warm.as_ref().is_some_and(|w| {
                    w.turns_completed == 0 && !w.preamble_sent && w.cwd != spawn_cwd
                });

            let stale = if recycle_needed || child_dead || prewarm_cwd_mismatch {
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

        let validated_model = validate_gemini_model("model", &model)?;
        let agy_bin = resolve_default_agy(&self.config.agy_bin);
        let effective_identity =
            resolve_effective_identity(opts.runtime_identity.as_ref(), &target_host, &spawn_cwd);

        // If a warm process was checked out with a pending model/effort update
        // (e.g. changed while a previous turn was finishing), guard it immediately
        // so dropping the future mid-RPC cleans up both the child and SessionState,
        // and sync the config options in-place.
        let mut synced_warm: Option<ActiveWarmGuard<'_>> = None;
        if let Some(warm) = maybe_warm.take() {
            let mut guarded = ActiveWarmGuard::new(self, turn_generation, warm);
            let mut sync_ok = true;
            if guarded.as_mut().model != validated_model {
                match send_config_option_async(
                    guarded.as_mut(),
                    "model",
                    &validated_model,
                    stop,
                    deadline,
                    timeout,
                )
                .await
                {
                    Ok(()) => guarded.as_mut().model = validated_model.clone(),
                    Err(RpcWaitError::Cancelled) => {
                        drop(guarded);
                        self.record_turn_memory(
                            &target_host,
                            opts.focused_app.as_deref(),
                            opts.focused_window.as_deref(),
                            &validated_model,
                            trimmed_prompt,
                            &[],
                            TurnOutcomeStatus::Cancelled,
                            "cancelled",
                        );
                        return Err(CopilotError::Cancelled(
                            "turn cancelled during model switch".into(),
                        ));
                    }
                    Err(err) => {
                        tracing::debug!(error = ?err, "in-place model sync failed; respawning");
                        sync_ok = false;
                    }
                }
            }
            if sync_ok && guarded.as_mut().effort != effort {
                match send_config_option_async(
                    guarded.as_mut(),
                    "thought_level",
                    effort.as_str(),
                    stop,
                    deadline,
                    timeout,
                )
                .await
                {
                    Ok(()) => guarded.as_mut().effort = effort,
                    Err(RpcWaitError::Cancelled) => {
                        drop(guarded);
                        self.record_turn_memory(
                            &target_host,
                            opts.focused_app.as_deref(),
                            opts.focused_window.as_deref(),
                            &validated_model,
                            trimmed_prompt,
                            &[],
                            TurnOutcomeStatus::Cancelled,
                            "cancelled",
                        );
                        return Err(CopilotError::Cancelled(
                            "turn cancelled during effort switch".into(),
                        ));
                    }
                    Err(err) => {
                        tracing::debug!(error = ?err, "in-place effort sync failed; respawning");
                        sync_ok = false;
                    }
                }
            }

            if sync_ok {
                synced_warm = Some(guarded);
            } else {
                drop(guarded);
                base_usage = SessionUsage::default();
                conversation_id = None;
            }
        }

        let mut spawn_ms: Option<u64> = None;
        let (mut guard_warm, mut session_restarted) = match synced_warm {
            Some(guarded) => (guarded, false),
            None => {
                emit(StreamTurnEvent::Phase(format!(
                    "Starting {} session…",
                    short_model_phase_name(&validated_model)
                )));
                let spawn_started = Instant::now();
                let (gemini_dir_for_agy, effective_mcp_path) =
                    self.resolve_launch_gemini_and_mcp(stop);
                let spawned = match spawn_and_handshake_acp(
                    &agy_bin,
                    &validated_model,
                    effort,
                    self.config.effective_sandbox_mode(),
                    memory_dir_for_agy,
                    &self.config.extra_add_dirs,
                    gemini_dir_for_agy.as_deref(),
                    effective_mcp_path,
                    &spawn_cwd,
                    &self.mcp_servers,
                    stop,
                    deadline,
                    timeout,
                )
                .await
                {
                    Ok(w) => w,
                    Err(err) => {
                        self.clear_session_state_if_generation(turn_generation);
                        let status = if matches!(err, CopilotError::Cancelled(_)) {
                            TurnOutcomeStatus::Cancelled
                        } else {
                            emit(StreamTurnEvent::Error(err.to_string()));
                            TurnOutcomeStatus::Failed
                        };
                        self.record_turn_memory(
                            &target_host,
                            opts.focused_app.as_deref(),
                            opts.focused_window.as_deref(),
                            &validated_model,
                            trimmed_prompt,
                            &[],
                            status,
                            &err.to_string(),
                        );
                        return Err(err);
                    }
                };
                spawn_ms =
                    Some(u64::try_from(spawn_started.elapsed().as_millis()).unwrap_or(u64::MAX));
                conversation_id = Some(spawned.session_id.clone());
                base_usage = SessionUsage::default();
                emit(StreamTurnEvent::Init {
                    conversation_id: spawned.session_id.clone(),
                    model: validated_model.clone(),
                    tool_count: spawned.tool_count,
                });
                (ActiveWarmGuard::new(self, turn_generation, spawned), true)
            }
        };

        let effective_spoken_mode = opts.spoken_mode.unwrap_or(self.config.tts.spoken_mode);
        let effective_max_fallback = opts
            .max_fallback_chars
            .unwrap_or(self.config.tts.max_fallback_chars);
        let effective_ack_mode = opts.ack_mode.unwrap_or(self.config.tts.ack_mode);
        let demux_config = DualTrackConfig {
            mode: DualTrackMode::from_options(opts.voice_mode, effective_spoken_mode),
            max_fallback_chars: effective_max_fallback,
        };
        let voice_summary_on = demux_config.mode == DualTrackMode::Summary;

        let context_header = build_desktop_context_header_with_voice(
            &target_host,
            opts.focused_app.as_deref(),
            opts.focused_window.as_deref(),
            opts.focused_window_id,
            voice_summary_on,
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

        let is_first_turn = !guard_warm.as_mut().preamble_sent;
        let first_turn_eligible = is_first_turn && guard_warm.as_mut().turns_completed == 0;
        if !session_restarted && is_first_turn {
            emit(StreamTurnEvent::Init {
                conversation_id: guard_warm.as_mut().session_id.clone(),
                model: validated_model.clone(),
                tool_count: guard_warm.as_mut().tool_count,
            });
        }

        guard_warm = self
            .settle_http_mcp_for_turn(
                guard_warm,
                first_turn_eligible,
                turn_generation,
                &target_host,
                opts.focused_app.as_deref(),
                opts.focused_window.as_deref(),
                &validated_model,
                trimmed_prompt,
                stop,
                deadline,
                timeout,
                &emit,
            )
            .await?;

        let memory_bundle = if is_first_turn {
            Some(load_bundle())
        } else {
            None
        };
        let current_hub_seq = self.memory.last_hub_seq().ok().filter(|&s| s > 0);
        let local_alias = self.config.canonical_host_alias();
        let fleet_handoff = if is_first_turn {
            guard_warm.as_mut().last_synced_hub_seq = current_hub_seq;
            if current_hub_seq.is_some() || local_alias.is_some() {
                self.memory
                    .recent_cross_host_episodes(
                        None,
                        local_alias,
                        crate::types::MAX_FLEET_DELTA_EPISODES,
                    )
                    .ok()
                    .and_then(|eps| build_fleet_handoff_block(&eps))
            } else {
                None
            }
        } else if let Some(hub_seq) = current_hub_seq {
            let prev_seq = guard_warm.as_mut().last_synced_hub_seq.unwrap_or(0);
            if hub_seq > prev_seq {
                guard_warm.as_mut().last_synced_hub_seq = Some(hub_seq);
                self.memory
                    .recent_cross_host_episodes(
                        Some(prev_seq),
                        local_alias,
                        crate::types::MAX_FLEET_DELTA_EPISODES,
                    )
                    .ok()
                    .and_then(|eps| build_fleet_delta_header(&eps))
            } else {
                None
            }
        } else {
            None
        };
        let mut payload = compose_turn_payload(
            is_first_turn
                .then_some(memory_bundle.as_ref())
                .flatten()
                .map(|b| (b, effective_ack_mode)),
            &self.config,
            Some(&effective_identity),
            self.clock.now(),
            fleet_handoff.as_deref(),
            context_header.as_deref(),
            trimmed_prompt,
        );

        // Dispatch `session/prompt`; if a previously parked warm process died
        // right before write, transparently respawn once and retry.
        let mut prompt_req_id = guard_warm.as_mut().alloc_rpc_id();
        let prompt_frame =
            build_prompt_request(&guard_warm.as_mut().session_id, prompt_req_id, &payload);
        if let Err(first_err) =
            write_json_with_cancel(guard_warm.as_mut(), &prompt_frame, stop, deadline, timeout)
                .await
        {
            match first_err {
                WriteTurnError::Cancelled => {
                    drop(guard_warm);
                    self.record_turn_memory(
                        &target_host,
                        opts.focused_app.as_deref(),
                        opts.focused_window.as_deref(),
                        &validated_model,
                        trimmed_prompt,
                        &[],
                        TurnOutcomeStatus::Cancelled,
                        "cancelled while sending prompt",
                    );
                    return Err(CopilotError::Cancelled(
                        "turn cancelled by stop flag".into(),
                    ));
                }
                WriteTurnError::TimedOut(msg) => {
                    drop(guard_warm);
                    emit(StreamTurnEvent::Error(msg.clone()));
                    self.record_turn_memory(
                        &target_host,
                        opts.focused_app.as_deref(),
                        opts.focused_window.as_deref(),
                        &validated_model,
                        trimmed_prompt,
                        &[],
                        TurnOutcomeStatus::Failed,
                        &msg,
                    );
                    return Err(CopilotError::Llm(msg));
                }
                WriteTurnError::Io(err_msg) => {
                    if !session_restarted {
                        tracing::debug!(error = %err_msg, "warm agy acp pipe closed; respawning fresh session");
                        drop(guard_warm);
                        session_restarted = true;
                        base_usage = SessionUsage::default();

                        emit(StreamTurnEvent::Phase(format!(
                            "Starting {} session…",
                            short_model_phase_name(&validated_model)
                        )));
                        let spawn_started = Instant::now();
                        let (gemini_dir_for_agy, effective_mcp_path) =
                            self.resolve_launch_gemini_and_mcp(stop);
                        let spawned = match spawn_and_handshake_acp(
                            &agy_bin,
                            &validated_model,
                            effort,
                            self.config.effective_sandbox_mode(),
                            memory_dir_for_agy,
                            &self.config.extra_add_dirs,
                            gemini_dir_for_agy.as_deref(),
                            effective_mcp_path,
                            &spawn_cwd,
                            &self.mcp_servers,
                            stop,
                            deadline,
                            timeout,
                        )
                        .await
                        {
                            Ok(w) => w,
                            Err(err) => {
                                self.clear_session_state_if_generation(turn_generation);
                                let status = if matches!(err, CopilotError::Cancelled(_)) {
                                    TurnOutcomeStatus::Cancelled
                                } else {
                                    emit(StreamTurnEvent::Error(err.to_string()));
                                    TurnOutcomeStatus::Failed
                                };
                                self.record_turn_memory(
                                    &target_host,
                                    opts.focused_app.as_deref(),
                                    opts.focused_window.as_deref(),
                                    &validated_model,
                                    trimmed_prompt,
                                    &[],
                                    status,
                                    &err.to_string(),
                                );
                                return Err(err);
                            }
                        };
                        spawn_ms = Some(
                            u64::try_from(spawn_started.elapsed().as_millis()).unwrap_or(u64::MAX),
                        );
                        conversation_id = Some(spawned.session_id.clone());
                        emit(StreamTurnEvent::Init {
                            conversation_id: spawned.session_id.clone(),
                            model: validated_model.clone(),
                            tool_count: spawned.tool_count,
                        });
                        guard_warm = ActiveWarmGuard::new(self, turn_generation, spawned);
                        guard_warm = self
                            .settle_http_mcp_for_turn(
                                guard_warm,
                                true,
                                turn_generation,
                                &target_host,
                                opts.focused_app.as_deref(),
                                opts.focused_window.as_deref(),
                                &validated_model,
                                trimmed_prompt,
                                stop,
                                deadline,
                                timeout,
                                &emit,
                            )
                            .await?;

                        let fresh_bundle = load_bundle();
                        let fresh_hub_seq = self.memory.last_hub_seq().ok().filter(|&s| s > 0);
                        guard_warm.as_mut().last_synced_hub_seq = fresh_hub_seq;
                        let fresh_handoff = if fresh_hub_seq.is_some() || local_alias.is_some() {
                            self.memory
                                .recent_cross_host_episodes(
                                    None,
                                    local_alias,
                                    crate::types::MAX_FLEET_DELTA_EPISODES,
                                )
                                .ok()
                                .and_then(|eps| build_fleet_handoff_block(&eps))
                        } else {
                            None
                        };
                        payload = compose_turn_payload(
                            Some((&fresh_bundle, effective_ack_mode)),
                            &self.config,
                            Some(&effective_identity),
                            self.clock.now(),
                            fresh_handoff.as_deref(),
                            context_header.as_deref(),
                            trimmed_prompt,
                        );
                        prompt_req_id = guard_warm.as_mut().alloc_rpc_id();
                        let retry_frame = build_prompt_request(
                            &guard_warm.as_mut().session_id,
                            prompt_req_id,
                            &payload,
                        );
                        if let Err(second_err) = write_json_with_cancel(
                            guard_warm.as_mut(),
                            &retry_frame,
                            stop,
                            deadline,
                            timeout,
                        )
                        .await
                        {
                            drop(guard_warm);
                            return match second_err {
                                WriteTurnError::Cancelled => {
                                    self.record_turn_memory(
                                        &target_host,
                                        opts.focused_app.as_deref(),
                                        opts.focused_window.as_deref(),
                                        &validated_model,
                                        trimmed_prompt,
                                        &[],
                                        TurnOutcomeStatus::Cancelled,
                                        "cancelled while sending prompt",
                                    );
                                    Err(CopilotError::Cancelled(
                                        "turn cancelled by stop flag".into(),
                                    ))
                                }
                                WriteTurnError::TimedOut(msg) | WriteTurnError::Io(msg) => {
                                    emit(StreamTurnEvent::Error(msg.clone()));
                                    self.record_turn_memory(
                                        &target_host,
                                        opts.focused_app.as_deref(),
                                        opts.focused_window.as_deref(),
                                        &validated_model,
                                        trimmed_prompt,
                                        &[],
                                        TurnOutcomeStatus::Failed,
                                        &msg,
                                    );
                                    Err(CopilotError::Llm(msg))
                                }
                            };
                        }
                    } else {
                        drop(guard_warm);
                        emit(StreamTurnEvent::Error(err_msg.clone()));
                        self.record_turn_memory(
                            &target_host,
                            opts.focused_app.as_deref(),
                            opts.focused_window.as_deref(),
                            &validated_model,
                            trimmed_prompt,
                            &[],
                            TurnOutcomeStatus::Failed,
                            &err_msg,
                        );
                        return Err(CopilotError::Llm(err_msg));
                    }
                }
            }
        }

        // Mark Turn 1 preamble as delivered once `session/prompt` has been accepted on stdin.
        guard_warm.as_mut().preamble_sent = true;

        let mut last_phase = String::from("Thinking…");
        emit(StreamTurnEvent::Phase(last_phase.clone()));

        let mut ttft_ms: Option<u64> = None;
        let mut demuxer = DualTrackDemuxer::new(demux_config);
        let mut pending_post_tool_supersede = false;
        let mut tool_calls: HashMap<String, ActiveToolCall> = HashMap::new();
        let mut tool_call_order: Vec<String> = Vec::new();
        let mut next_tool_step_index: usize = 1;
        let mut tools_used: Vec<String> = Vec::new();
        let mut latest_turn_usage: Option<AcpUsage> = None;
        let mut latest_used_context: Option<u64> = None;
        let mut live_usage = base_usage.clone();

        let mut cancel_sent = false;
        let mut cancel_deadline: Option<Instant> = None;

        let collect_tool_records = |order: &[String],
                                    calls: &HashMap<String, ActiveToolCall>|
         -> Vec<ToolInvocationRecord> {
            order
                .iter()
                .filter_map(|id| calls.get(id))
                .map(|tc| ToolInvocationRecord {
                    name: tc.name.clone(),
                    inputs: tc.inputs.clone(),
                    outputs: tc.outputs.clone(),
                })
                .collect()
        };

        loop {
            let now_instant = Instant::now();

            // Trigger ONE in-band `session/cancel` notification when `stop` trips.
            if !cancel_sent && stop.load(Ordering::Relaxed) {
                cancel_sent = true;
                cancel_deadline = Some(now_instant + self.cancel_grace_timeout);
                let cancel_frame = json!({
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": {
                        "sessionId": guard_warm.as_mut().session_id,
                    }
                });
                let cancel_write_deadline = now_instant + Duration::from_millis(500);
                if write_json_deadline_only(
                    guard_warm.as_mut(),
                    &cancel_frame,
                    cancel_write_deadline,
                )
                .await
                .is_err()
                {
                    let records = collect_tool_records(&tool_call_order, &tool_calls);
                    drop(guard_warm);
                    self.clear_session_state_if_generation(turn_generation);
                    let partial_display = demuxer.display_so_far();
                    self.record_turn_memory(
                        &target_host,
                        opts.focused_app.as_deref(),
                        opts.focused_window.as_deref(),
                        &validated_model,
                        trimmed_prompt,
                        &records,
                        TurnOutcomeStatus::Cancelled,
                        partial_or_default(&partial_display, "cancelled"),
                    );
                    return Err(CopilotError::Cancelled(
                        "turn cancelled (failed writing session/cancel)".into(),
                    ));
                }
            }

            // If cancel grace expired without `agy acp` responding, hard-kill fallback.
            if let Some(c_deadline) = cancel_deadline
                && now_instant >= c_deadline
            {
                let records = collect_tool_records(&tool_call_order, &tool_calls);
                drop(guard_warm);
                self.clear_session_state_if_generation(turn_generation);
                let partial_display = demuxer.display_so_far();
                self.record_turn_memory(
                    &target_host,
                    opts.focused_app.as_deref(),
                    opts.focused_window.as_deref(),
                    &validated_model,
                    trimmed_prompt,
                    &records,
                    TurnOutcomeStatus::Cancelled,
                    partial_or_default(&partial_display, "cancelled (grace timeout)"),
                );
                return Err(CopilotError::Cancelled(
                    "turn cancelled (hard-killed after cancel grace timeout)".into(),
                ));
            }

            if !cancel_sent && now_instant >= deadline {
                let msg = format!("agy acp turn timed out after {}ms", timeout.as_millis());
                let records = collect_tool_records(&tool_call_order, &tool_calls);
                drop(guard_warm);
                self.clear_session_state_if_generation(turn_generation);
                emit(StreamTurnEvent::Error(msg.clone()));
                self.record_turn_memory(
                    &target_host,
                    opts.focused_app.as_deref(),
                    opts.focused_window.as_deref(),
                    &validated_model,
                    trimmed_prompt,
                    &records,
                    TurnOutcomeStatus::Failed,
                    &msg,
                );
                return Err(CopilotError::Llm(msg));
            }

            let active_deadline = cancel_deadline.unwrap_or(deadline);
            let wait_for =
                STOP_POLL_INTERVAL.min(active_deadline.saturating_duration_since(now_instant));
            let Some(msg) = guard_warm.as_mut().recv_stdout_async(wait_for).await else {
                continue;
            };

            let line = match msg {
                StdoutMsg::Line(line) => line,
                StdoutMsg::Eof => {
                    let stderr_note = guard_warm.as_mut().stderr_snippet();
                    let records = collect_tool_records(&tool_call_order, &tool_calls);
                    drop(guard_warm);
                    self.clear_session_state_if_generation(turn_generation);
                    if cancel_sent {
                        let partial_display = demuxer.display_so_far();
                        self.record_turn_memory(
                            &target_host,
                            opts.focused_app.as_deref(),
                            opts.focused_window.as_deref(),
                            &validated_model,
                            trimmed_prompt,
                            &records,
                            TurnOutcomeStatus::Cancelled,
                            partial_or_default(&partial_display, "cancelled"),
                        );
                        return Err(CopilotError::Cancelled(
                            "turn cancelled (process exited during cancel)".into(),
                        ));
                    }
                    let err_msg = if stderr_note.is_empty() {
                        "agy acp process exited before completing session/prompt".to_string()
                    } else {
                        format!(
                            "agy acp process exited before completing session/prompt: {stderr_note}"
                        )
                    };
                    emit(StreamTurnEvent::Error(err_msg.clone()));
                    self.record_turn_memory(
                        &target_host,
                        opts.focused_app.as_deref(),
                        opts.focused_window.as_deref(),
                        &validated_model,
                        trimmed_prompt,
                        &records,
                        TurnOutcomeStatus::Failed,
                        &err_msg,
                    );
                    return Err(CopilotError::Llm(err_msg));
                }
                StdoutMsg::ReadErr(err) => {
                    let records = collect_tool_records(&tool_call_order, &tool_calls);
                    drop(guard_warm);
                    self.clear_session_state_if_generation(turn_generation);
                    let err_msg = format!("error reading agy acp stdout: {err}");
                    emit(StreamTurnEvent::Error(err_msg.clone()));
                    self.record_turn_memory(
                        &target_host,
                        opts.focused_app.as_deref(),
                        opts.focused_window.as_deref(),
                        &validated_model,
                        trimmed_prompt,
                        &records,
                        TurnOutcomeStatus::Failed,
                        &err_msg,
                    );
                    return Err(CopilotError::Llm(err_msg));
                }
            };

            let Some(rpc) = parse_acp_line(&line) else {
                continue;
            };

            match rpc {
                IncomingRpc::Notification { method, params } => {
                    if method != "session/update" {
                        continue;
                    }
                    let Some(update) = params.get("update") else {
                        continue;
                    };
                    let Some(kind) = update.get("sessionUpdate").and_then(Value::as_str) else {
                        continue;
                    };

                    match kind {
                        "agent_message_chunk" => {
                            if let Some(delta) = extract_chunk_text(update) {
                                if ttft_ms.is_none() {
                                    ttft_ms = Some(
                                        u64::try_from(turn_started.elapsed().as_millis())
                                            .unwrap_or(u64::MAX),
                                    );
                                }
                                last_phase.clear();
                                let step = demuxer.push_delta(&delta);
                                if pending_post_tool_supersede
                                    && (!step.spoken_delta.is_empty()
                                        || !step.display_delta.is_empty())
                                {
                                    pending_post_tool_supersede = false;
                                    emit(StreamTurnEvent::SpokenSupersede);
                                }
                                if !step.spoken_delta.is_empty() {
                                    emit(StreamTurnEvent::SpokenDelta(step.spoken_delta));
                                }
                                if step.spoken_done {
                                    emit(StreamTurnEvent::SpokenDone);
                                }
                                if !step.display_delta.is_empty() {
                                    emit(StreamTurnEvent::TextDelta(step.display_delta));
                                }
                            }
                        }
                        "agent_thought_chunk" => {
                            if last_phase != "Thinking…" {
                                last_phase = "Thinking…".to_string();
                                emit(StreamTurnEvent::Phase(last_phase.clone()));
                            }
                        }
                        "tool_call" | "tool_call_update" => {
                            if ttft_ms.is_none() {
                                ttft_ms = Some(
                                    u64::try_from(turn_started.elapsed().as_millis())
                                        .unwrap_or(u64::MAX),
                                );
                            }
                            let call_id = update
                                .get("toolCallId")
                                .or_else(|| update.get("id"))
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(ToString::to_string)
                                .unwrap_or_else(|| format!("tool-{next_tool_step_index}"));

                            let raw_input = update
                                .get("args")
                                .or_else(|| update.get("rawInput"))
                                .or_else(|| update.get("input"));

                            let incoming_name = update
                                .get("name")
                                .or_else(|| update.get("toolName"))
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty());
                            let incoming_title = update
                                .get("title")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty());
                            let status_lower = update
                                .get("status")
                                .and_then(Value::as_str)
                                .map(|s| s.trim().to_ascii_lowercase())
                                .unwrap_or_default();

                            let entry = tool_calls.entry(call_id.clone()).or_insert_with(|| {
                                let idx = next_tool_step_index;
                                next_tool_step_index = next_tool_step_index.saturating_add(1);
                                tool_call_order.push(call_id.clone());
                                ActiveToolCall {
                                    step_index: idx,
                                    name: incoming_name
                                        .or(incoming_title)
                                        .unwrap_or("tool")
                                        .to_string(),
                                    detail: None,
                                    started_at: Instant::now(),
                                    started_emitted: false,
                                    done_emitted: false,
                                    inputs: Vec::new(),
                                    outputs: Vec::new(),
                                }
                            });

                            if let Some(n) = incoming_name {
                                entry.name = n.to_string();
                            }
                            if let Some(inp) = raw_input
                                && !inp.is_null()
                                && !entry.inputs.contains(inp)
                            {
                                entry.inputs.push(inp.clone());
                            }
                            collect_non_empty_tool_outputs(update, &mut entry.outputs);
                            let parsed_detail = extract_tool_detail(raw_input).or_else(|| {
                                incoming_title
                                    .filter(|t| !t.eq_ignore_ascii_case(&entry.name))
                                    .map(ToString::to_string)
                            });
                            if parsed_detail.is_some() {
                                entry.detail = parsed_detail;
                            }

                            let is_terminal = matches!(
                                status_lower.as_str(),
                                "completed"
                                    | "done"
                                    | "failed"
                                    | "error"
                                    | "cancelled"
                                    | "canceled"
                            );

                            if !entry.started_emitted {
                                entry.started_emitted = true;
                                last_phase.clear();
                                let boundary = demuxer.on_tool_boundary();
                                pending_post_tool_supersede = true;
                                if !boundary.spoken_delta.is_empty() {
                                    emit(StreamTurnEvent::SpokenDelta(boundary.spoken_delta));
                                }
                                if boundary.spoken_done {
                                    emit(StreamTurnEvent::SpokenDone);
                                }
                                if let Some(ack) = boundary.ephemeral_ack {
                                    emit(StreamTurnEvent::SpokenAck(ack));
                                }
                                if !boundary.display_delta.is_empty() {
                                    emit(StreamTurnEvent::TextDelta(boundary.display_delta));
                                }
                                emit(StreamTurnEvent::ToolStart {
                                    step_index: entry.step_index,
                                    name: entry.name.clone(),
                                    detail: entry.detail.clone(),
                                });
                            }

                            if is_terminal && !entry.done_emitted {
                                entry.done_emitted = true;
                                let failed = matches!(
                                    status_lower.as_str(),
                                    "failed" | "error" | "cancelled" | "canceled"
                                ) || value_has_error(update.get("error"));
                                let duration_secs = update
                                    .get("durationSeconds")
                                    .or_else(|| update.get("duration_seconds"))
                                    .and_then(Value::as_f64)
                                    .filter(|d| d.is_finite() && *d >= 0.0)
                                    .unwrap_or_else(|| entry.started_at.elapsed().as_secs_f64());

                                if !tools_used.contains(&entry.name) {
                                    tools_used.push(entry.name.clone());
                                }
                                last_phase.clear();
                                emit(StreamTurnEvent::ToolDone {
                                    step_index: entry.step_index,
                                    name: entry.name.clone(),
                                    detail: entry.detail.clone(),
                                    duration_secs: Some(duration_secs),
                                    failed,
                                });
                            }
                        }
                        "usage_update" => {
                            let used_this_event = update
                                .get("used")
                                .and_then(Value::as_u64)
                                .filter(|&u| u > 0);
                            if let Some(used) = used_this_event {
                                latest_used_context = Some(used);
                            }
                            if let Some(raw_usage) = update
                                .pointer("/_meta/antigravity/turnUsage")
                                .or_else(|| update.get("turnUsage"))
                                .or_else(|| update.get("usage"))
                                && let Ok(parsed_usage) =
                                    serde_json::from_value::<AcpUsage>(raw_usage.clone())
                                && parsed_usage.is_non_zero()
                            {
                                if used_this_event.is_none() && parsed_usage.context_tokens() > 0 {
                                    latest_used_context = Some(parsed_usage.context_tokens());
                                }
                                latest_turn_usage = Some(parsed_usage);
                            }
                            live_usage = combine_session_usage(
                                &base_usage,
                                latest_turn_usage.as_ref(),
                                latest_used_context,
                                base_usage.turn_count,
                            );
                            emit(StreamTurnEvent::Usage(live_usage.clone()));
                        }
                        "available_commands_update" => {
                            guard_warm.as_mut().ingest_control_notification(&params);
                        }
                        _ => {}
                    }
                }
                IncomingRpc::Request { id, method, params } => {
                    if method == "session/request_permission" {
                        let options_slice = params
                            .get("options")
                            .and_then(Value::as_array)
                            .map(Vec::as_slice);

                        let decision = if cancel_sent || stop.load(Ordering::Relaxed) {
                            PermissionDecision::Cancel
                        } else {
                            let tool_call = params.get("toolCall");
                            let tool_name = tool_call
                                .and_then(|tc| tc.get("name").or_else(|| tc.get("toolName")))
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .or_else(|| {
                                    tool_call
                                        .and_then(|tc| tc.get("title"))
                                        .and_then(Value::as_str)
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                })
                                .unwrap_or("tool")
                                .to_string();
                            let title = tool_call
                                .and_then(|tc| tc.get("title"))
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .unwrap_or(&tool_name)
                                .to_string();
                            let kind = tool_call
                                .and_then(|tc| tc.get("kind"))
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(ToString::to_string);
                            let args = tool_call
                                .and_then(|tc| tc.get("args").or_else(|| tc.get("rawInput")));
                            let (title, detail) = if is_copilot_allowlist_tool(&tool_name, args) {
                                format_allowlist_permission_copy(args)
                            } else {
                                (title, extract_tool_detail(args))
                            };

                            if is_auto_allowed_permission(
                                &tool_name,
                                args,
                                &self.config.memory_dir,
                                self.config.effective_sandbox_mode().is_bypass(),
                            ) {
                                PermissionDecision::Allow
                            } else {
                                let approval_phase = format!("Waiting for approval: {title}");
                                last_phase = approval_phase.clone();
                                emit(StreamTurnEvent::Phase(approval_phase));

                                if let Some(handler) = effective_perm_handler.as_ref() {
                                    let req_id_str = match &id {
                                        Value::String(s) => s.clone(),
                                        Value::Number(n) => n.to_string(),
                                        other => other.to_string(),
                                    };
                                    let perm_req = PermissionRequest {
                                        id: req_id_str,
                                        tool_name,
                                        title,
                                        detail,
                                        kind,
                                    };
                                    invoke_permission_handler_async(
                                        Arc::clone(handler),
                                        perm_req,
                                        stop,
                                        deadline,
                                    )
                                    .await
                                } else {
                                    // Headless CLI without `--unsafe-skip-permissions`: safe deny.
                                    PermissionDecision::Deny
                                }
                            }
                        };

                        let resp_frame =
                            build_permission_response_json(&id, options_slice, decision);
                        let write_dl = Instant::now() + Duration::from_secs(2);
                        if let Err(err_msg) =
                            write_json_deadline_only(guard_warm.as_mut(), &resp_frame, write_dl)
                                .await
                        {
                            let records = collect_tool_records(&tool_call_order, &tool_calls);
                            drop(guard_warm);
                            self.clear_session_state_if_generation(turn_generation);
                            let msg = format!(
                                "failed sending session/request_permission response: {err_msg}"
                            );
                            emit(StreamTurnEvent::Error(msg.clone()));
                            self.record_turn_memory(
                                &target_host,
                                opts.focused_app.as_deref(),
                                opts.focused_window.as_deref(),
                                &validated_model,
                                trimmed_prompt,
                                &records,
                                TurnOutcomeStatus::Failed,
                                &msg,
                            );
                            return Err(CopilotError::Llm(msg));
                        }
                    } else {
                        let unsupported = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {
                                "code": -32601,
                                "message": format!("unsupported client method: {method}"),
                            }
                        });
                        let _ = write_json_deadline_only(
                            guard_warm.as_mut(),
                            &unsupported,
                            Instant::now() + Duration::from_secs(1),
                        )
                        .await;
                    }
                }
                IncomingRpc::Response { id, result, error } => {
                    if !rpc_id_matches(&id, prompt_req_id) {
                        continue;
                    }

                    // Ensure any tools started without an explicit completion update are tracked.
                    let records = collect_tool_records(&tool_call_order, &tool_calls);
                    for rec in &records {
                        if !tools_used.contains(&rec.name) {
                            tools_used.push(rec.name.clone());
                        }
                    }

                    if let Some(err_val) = error {
                        if cancel_sent {
                            // Server acknowledged cancellation via RPC error; keep warm if alive.
                            let partial_display = demuxer.display_so_far();
                            self.record_turn_memory(
                                &target_host,
                                opts.focused_app.as_deref(),
                                opts.focused_window.as_deref(),
                                &validated_model,
                                trimmed_prompt,
                                &records,
                                TurnOutcomeStatus::Cancelled,
                                partial_or_default(&partial_display, "cancelled"),
                            );
                            self.park_warm_after_turn(
                                guard_warm,
                                turn_generation,
                                &conversation_id,
                                &live_usage,
                                false,
                            )?;
                            return Err(CopilotError::Cancelled(
                                "turn cancelled via session/cancel".into(),
                            ));
                        }
                        let err_msg = format_rpc_error(&err_val);
                        drop(guard_warm);
                        self.clear_session_state_if_generation(turn_generation);
                        emit(StreamTurnEvent::Error(err_msg.clone()));
                        self.record_turn_memory(
                            &target_host,
                            opts.focused_app.as_deref(),
                            opts.focused_window.as_deref(),
                            &validated_model,
                            trimmed_prompt,
                            &records,
                            TurnOutcomeStatus::Failed,
                            &err_msg,
                        );
                        return Err(CopilotError::Llm(err_msg));
                    }

                    let res_val = result.unwrap_or(Value::Null);
                    let stop_reason = res_val
                        .get("stopReason")
                        .and_then(Value::as_str)
                        .unwrap_or("end_turn")
                        .to_ascii_lowercase();

                    let result_usage = res_val
                        .get("usage")
                        .and_then(|u| serde_json::from_value::<AcpUsage>(u.clone()).ok())
                        .filter(AcpUsage::is_non_zero);
                    let effective_turn_usage = result_usage.as_ref().or(latest_turn_usage.as_ref());

                    if stop_reason == "cancelled" || stop_reason == "canceled" || cancel_sent {
                        let cancel_usage = combine_session_usage(
                            &base_usage,
                            effective_turn_usage,
                            latest_used_context,
                            base_usage.turn_count,
                        );
                        let partial_display = demuxer.display_so_far();
                        self.record_turn_memory(
                            &target_host,
                            opts.focused_app.as_deref(),
                            opts.focused_window.as_deref(),
                            &validated_model,
                            trimmed_prompt,
                            &records,
                            TurnOutcomeStatus::Cancelled,
                            partial_or_default(&partial_display, "cancelled"),
                        );
                        // Keep the warm ACP process and KV cache alive!
                        self.park_warm_after_turn(
                            guard_warm,
                            turn_generation,
                            &conversation_id,
                            &cancel_usage,
                            false,
                        )?;
                        return Err(CopilotError::Cancelled(
                            "turn cancelled via session/cancel".into(),
                        ));
                    }

                    let finished = demuxer.finish();
                    if pending_post_tool_supersede && !finished.spoken_delta.is_empty() {
                        emit(StreamTurnEvent::SpokenSupersede);
                    }
                    if !finished.spoken_delta.is_empty() {
                        emit(StreamTurnEvent::SpokenDelta(finished.spoken_delta));
                    }
                    if finished.spoken_done {
                        emit(StreamTurnEvent::SpokenDone);
                    }
                    if !finished.display_delta.is_empty() {
                        emit(StreamTurnEvent::TextDelta(finished.display_delta));
                    }

                    let (reply, spoken_reply) = if !finished.display_reply.is_empty() {
                        (finished.display_reply, finished.spoken_reply)
                    } else if let Some(text) = res_val
                        .get("text")
                        .or_else(|| res_val.get("response"))
                        .and_then(Value::as_str)
                    {
                        let split = split_dual_track_reply(text, demux_config);
                        (split.display_reply, split.spoken_reply)
                    } else {
                        (String::new(), finished.spoken_reply)
                    };

                    let elapsed = turn_started.elapsed();
                    let duration_secs = elapsed.as_secs_f64();
                    let total_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);

                    let final_usage = combine_session_usage(
                        &base_usage,
                        effective_turn_usage,
                        latest_used_context,
                        base_usage.turn_count.saturating_add(1),
                    );

                    tracing::info!(
                        spawn_ms = ?spawn_ms,
                        ttft_ms = ?ttft_ms,
                        total_ms,
                        model = %validated_model,
                        effort = %effort,
                        voice_mode = opts.voice_mode,
                        tools = tools_used.len(),
                        session_restarted,
                        context_tokens = final_usage.context_tokens,
                        cache_read_tokens = final_usage.cache_read_tokens,
                        "copilot acp turn complete"
                    );

                    emit(StreamTurnEvent::Usage(final_usage.clone()));
                    emit(StreamTurnEvent::TurnDone {
                        reply: reply.clone(),
                        usage: final_usage.clone(),
                        duration_secs,
                        conversation_id: conversation_id.clone(),
                    });

                    self.record_turn_memory(
                        &target_host,
                        opts.focused_app.as_deref(),
                        opts.focused_window.as_deref(),
                        &validated_model,
                        trimmed_prompt,
                        &records,
                        TurnOutcomeStatus::Ok,
                        &reply,
                    );

                    self.park_warm_after_turn(
                        guard_warm,
                        turn_generation,
                        &conversation_id,
                        &final_usage,
                        true,
                    )?;

                    return Ok(StreamTurnOutcome {
                        reply,
                        spoken_reply,
                        model: validated_model,
                        effort,
                        conversation_id,
                        usage: final_usage,
                        duration_secs,
                        tools_used,
                        session_restarted,
                        spawn_ms,
                        ttft_ms,
                        total_ms,
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn settle_http_mcp_for_turn<'a>(
        &'a self,
        mut guard_warm: ActiveWarmGuard<'a>,
        first_turn_eligible: bool,
        turn_generation: u64,
        target_host: &str,
        focused_app: Option<&str>,
        focused_window: Option<&str>,
        validated_model: &str,
        trimmed_prompt: &str,
        stop: &AtomicBool,
        deadline: Instant,
        timeout: Duration,
        emit: &impl Fn(StreamTurnEvent),
    ) -> Result<ActiveWarmGuard<'a>, CopilotError> {
        let spawned_at = guard_warm.as_mut().spawned_at;
        let effective_mcp_config_path = guard_warm.as_mut().effective_mcp_config_path.clone();
        match wait_for_http_mcp_settle(
            spawned_at,
            first_turn_eligible,
            self.http_mcp_settle_ms,
            &effective_mcp_config_path,
            stop,
            deadline,
            timeout,
            emit,
        )
        .await
        {
            Ok(()) => Ok(guard_warm),
            Err(SettleWaitError::Cancelled) => {
                // Turn 1 never wrote `session/prompt`, so preserve the healthy
                // warm ACP child (still at 0 turns) for the next turn.
                let _ = self.park_prewarmed_after_cancel(guard_warm, turn_generation);
                self.record_turn_memory(
                    target_host,
                    focused_app,
                    focused_window,
                    validated_model,
                    trimmed_prompt,
                    &[],
                    TurnOutcomeStatus::Cancelled,
                    "cancelled while connecting MCP servers",
                );
                Err(CopilotError::Cancelled(
                    "turn cancelled while waiting for MCP servers".into(),
                ))
            }
            Err(SettleWaitError::TimedOut(msg)) => {
                drop(guard_warm);
                emit(StreamTurnEvent::Error(msg.clone()));
                self.record_turn_memory(
                    target_host,
                    focused_app,
                    focused_window,
                    validated_model,
                    trimmed_prompt,
                    &[],
                    TurnOutcomeStatus::Failed,
                    &msg,
                );
                Err(CopilotError::Llm(msg))
            }
        }
    }

    fn park_prewarmed_after_cancel(
        &self,
        guard_warm: ActiveWarmGuard<'_>,
        turn_generation: u64,
    ) -> Result<(), CopilotError> {
        let mut warm = guard_warm.disarm();
        let alive = warm.is_alive();
        let obsolete_warm = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.generation != turn_generation || !alive {
                if guard.generation == turn_generation && !alive {
                    guard.conversation_id = None;
                    guard.usage = SessionUsage::default();
                    guard.last_turn_at = None;
                }
                Some(warm)
            } else {
                guard.conversation_id = Some(warm.session_id.clone());
                guard.usage = SessionUsage::default();
                guard.last_turn_at = None;
                guard.warm = Some(warm);
                None
            }
        };
        if let Some(stale) = obsolete_warm {
            run_blocking_aware(move || stale.terminate());
        }
        Ok(())
    }

    fn park_warm_after_turn(
        &self,
        guard_warm: ActiveWarmGuard<'_>,
        turn_generation: u64,
        conversation_id: &Option<String>,
        usage: &SessionUsage,
        increment_turns: bool,
    ) -> Result<(), CopilotError> {
        let mut warm = guard_warm.disarm();
        if increment_turns {
            warm.turns_completed = warm.turns_completed.saturating_add(1);
        }
        let alive = warm.is_alive();
        let obsolete_warm = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CopilotError::Llm("session state lock poisoned".into()))?;
            if guard.generation != turn_generation || !alive {
                if guard.generation == turn_generation && !alive {
                    guard.conversation_id = None;
                    guard.usage = SessionUsage::default();
                    guard.last_turn_at = None;
                }
                Some(warm)
            } else {
                guard.conversation_id.clone_from(conversation_id);
                guard.usage = usage.clone();
                guard.last_turn_at = Some(self.clock.now());
                guard.warm = Some(warm);
                None
            }
        };
        if let Some(stale) = obsolete_warm {
            run_blocking_aware(move || stale.terminate());
        }
        Ok(())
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
        tool_records: &[ToolInvocationRecord],
        status: TurnOutcomeStatus,
        outcome_text: &str,
    ) {
        let pointers = extract_memory_pointers(tool_records, prompt, outcome_text);

        // Persist observed project name -> projectId mappings into
        // `desk_state.json::known_projects` before resolving tracked threads.
        if !pointers.observed_projects.is_empty()
            && let Err(err) = self
                .memory
                .upsert_known_projects(&pointers.observed_projects)
        {
            tracing::warn!(error = %err, "failed persisting observed project mappings");
        }

        // Auto-register actively running observed threads (or update status of
        // already-tracked threads) in `desk_state.json::active_threads`.
        if !pointers.observed_threads.is_empty() {
            let now = self.clock.now();
            let desk_state = self.memory.load_desk_state().unwrap_or_default();
            let mut existing_threads = desk_state.active_threads;
            prune_stale_active_threads(&mut existing_threads, now);
            let known_projects = desk_state.known_projects;
            for obs in &pointers.observed_threads {
                if is_subagent_thread_id(&obs.thread_id) {
                    continue;
                }
                let prev = existing_threads
                    .iter()
                    .find(|t| t.thread_id == obs.thread_id);
                // Never default missing `status` on read/search tools to `"running"`:
                // mutating tools (`launch`/`send`/`delegate`) already infer `Some("running")`
                // during extraction, so `obs.status == None && prev == None` means a
                // read/search listing without an active status — skip auto-registration.
                let Some(effective_status) = obs
                    .status
                    .clone()
                    .or_else(|| prev.map(|p| p.status.clone()))
                else {
                    continue;
                };
                // Only insert brand-new threads if they are actively running;
                // never pollute `active_threads` with historical completed/archived listings.
                if prev.is_none() && !is_actively_running_t3_status(&effective_status) {
                    continue;
                }
                // Do not refresh `updated_at` on an already-terminal thread when a
                // read/search tool mentions it without transitioning it back to active.
                if let Some(prev_thread) = prev
                    && is_terminal_thread_status(&prev_thread.status)
                    && !is_actively_running_t3_status(&effective_status)
                {
                    continue;
                }
                let resolved_project = obs
                    .project
                    .as_deref()
                    .map(|raw| {
                        known_projects
                            .iter()
                            .find_map(|(name, id)| (id == raw).then(|| name.clone()))
                            .unwrap_or_else(|| raw.to_string())
                    })
                    .or_else(|| prev.map(|p| p.project.clone()))
                    .unwrap_or_else(|| "unknown".to_string());
                let resolved_topic = resolve_tracked_thread_topic(
                    obs,
                    prev.map(|p| p.topic.as_str()),
                    &resolved_project,
                    prompt,
                );
                let resolved_environment_id = obs
                    .environment_id
                    .clone()
                    .or_else(|| prev.and_then(|p| p.environment_id.clone()));
                let mapped_host = resolved_environment_id
                    .as_deref()
                    .and_then(|eid| self.config.resolve_host_by_t3_environment_id(eid))
                    .map(ToString::to_string);
                // Preserve `updated_at` when re-observing an unchanged transient `waiting`
                // thread so read/list calls do not reset its 24h stale-waiting TTL.
                let effective_updated_at = match prev {
                    Some(prev_thread)
                        if crate::watcher::is_waiting_thread_status(&prev_thread.status)
                            && prev_thread.status.eq_ignore_ascii_case(&effective_status) =>
                    {
                        prev_thread.updated_at
                    }
                    _ => now,
                };
                let tracked = TrackedThread {
                    thread_id: obs.thread_id.clone(),
                    host: mapped_host
                        .or_else(|| obs.host.clone())
                        .or_else(|| prev.map(|p| p.host.clone()))
                        .unwrap_or_else(|| self.config.normalize_host(host)),
                    environment_id: resolved_environment_id,
                    project: resolved_project,
                    topic: resolved_topic,
                    status: effective_status.clone(),
                    updated_at: effective_updated_at,
                    pinned: prev.is_some_and(|p| p.pinned),
                    archived: prev.is_some_and(|p| p.archived)
                        && crate::watcher::is_attention_status(&effective_status),
                    notify_on_settle: prev.is_some_and(|p| p.notify_on_settle),
                    wake_prompt: prev.and_then(|p| p.wake_prompt.clone()),
                };
                if let Err(err) = self.memory.upsert_tracked_thread(tracked) {
                    tracing::warn!(error = %err, "failed auto-registering observed T3 thread");
                }
            }
        }

        if (!pointers.recent_files.is_empty() || pointers.thread_id.is_some())
            && let Err(err) = self
                .memory
                .record_working_context(&pointers.recent_files, pointers.thread_id.as_deref())
        {
            tracing::warn!(error = %err, "failed persisting working context in DeskState");
        }

        let pointer_window = match (
            focused_app.map(str::trim).filter(|s| !s.is_empty()),
            focused_window.map(str::trim).filter(|s| !s.is_empty()),
        ) {
            (Some(app), Some(title)) => Some(format!("{app}: {title}")),
            (Some(app), None) => Some(app.to_string()),
            (None, Some(title)) => Some(title.to_string()),
            (None, None) => None,
        };
        if pointer_window.is_some() || !host.is_empty() || pointers.pr_url.is_some() {
            let _ = self.memory.set_last_pointers(
                Some(host),
                pointer_window.as_deref(),
                pointers.pr_url.as_deref(),
                None,
            );
        }

        let rung = classify_execution_rung(tool_records, &self.config.memory_dir);
        let mut unique_tools: Vec<&str> = Vec::new();
        for rec in tool_records {
            if !unique_tools.contains(&rec.name.as_str()) {
                unique_tools.push(&rec.name);
            }
        }
        let tool_tag = if unique_tools.is_empty() {
            String::new()
        } else {
            format!(" [{}]", unique_tools.join(", "))
        };
        let prompt_snippet = sanitize_text(prompt, 84);
        let outcome_snippet = sanitize_text(outcome_text, MAX_ACTION_OUTCOME_CHARS);
        let action_summary = if outcome_snippet.is_empty() {
            sanitize_text(
                &format!(
                    "[{}] agy ({model}){tool_tag}: {prompt_snippet}",
                    status.label()
                ),
                MAX_ACTION_SUMMARY_CHARS,
            )
        } else {
            sanitize_text(
                &format!(
                    "[{}] agy ({model}){tool_tag}: {prompt_snippet} -> {outcome_snippet}",
                    status.label()
                ),
                MAX_ACTION_SUMMARY_CHARS,
            )
        };
        if !action_summary.is_empty()
            && let Err(err) = self
                .memory
                .record_action(rung, action_summary, status.is_ok())
        {
            tracing::warn!(error = %err, "failed recording turn action in DeskState");
        }

        // Persist ONLY the current turn's PR URL on EpisodicRecord; never
        // inherit stale `DeskState::last_pr` onto unrelated subsequent episodes.
        let pr_url = pointers.pr_url;
        let tools_text = if unique_tools.is_empty() {
            "none".to_string()
        } else {
            unique_tools.join(", ")
        };
        let episode_summary = format!(
            "Status: {} | Prompt: {} | Tools: {} | Outcome: {}",
            status.label(),
            sanitize_text(prompt, MAX_EPISODE_SNIPPET_CHARS),
            sanitize_text(&tools_text, 120),
            sanitize_text(outcome_text, MAX_EPISODE_SNIPPET_CHARS),
        );
        let record = EpisodicRecord {
            id: 0,
            uid: None,
            timestamp: self.clock.now(),
            app: focused_app.map(ToString::to_string),
            host: self.config.normalize_host(host),
            summary: episode_summary,
            thread_id: pointers.thread_id,
            pr_url,
            board_id: pointers.board_id,
            hub_seq: None,
        };
        if let Err(err) = self.memory.record_episode(&record) {
            tracing::warn!(error = %err, "failed recording turn episode in history.db");
        }
        if let Some(notifier) = &self.hub_sync_notifier {
            notifier.notify_one();
        }
    }
}

// ---------------------------------------------------------------------------
// ACP handshake, RPC wait & async helpers
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum WriteTurnError {
    Cancelled,
    TimedOut(String),
    Io(String),
}

#[derive(Debug)]
enum SettleWaitError {
    Cancelled,
    TimedOut(String),
}

async fn acquire_turn_lock_with_cancel<'a>(
    lock: &'a tokio::sync::Mutex<()>,
    stop: &AtomicBool,
    deadline: Instant,
    timeout: Duration,
) -> Result<tokio::sync::MutexGuard<'a, ()>, CopilotError> {
    loop {
        if stop.load(Ordering::Relaxed) {
            return Err(CopilotError::Cancelled(
                "turn cancelled while waiting for session lock".into(),
            ));
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(CopilotError::Llm(format!(
                "agy acp timed out after {}ms while waiting for session lock",
                timeout.as_millis()
            )));
        }
        let wait_for = STOP_POLL_INTERVAL.min(deadline.saturating_duration_since(now));
        tokio::select! {
            biased;
            guard = lock.lock() => {
                if stop.load(Ordering::Relaxed) {
                    return Err(CopilotError::Cancelled(
                        "turn cancelled before start".into(),
                    ));
                }
                return Ok(guard);
            }
            () = tokio::time::sleep(wait_for) => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn wait_for_http_mcp_settle(
    spawned_at: Instant,
    is_first_turn: bool,
    settle_ms: u64,
    mcp_config_path: &Path,
    stop: &AtomicBool,
    deadline: Instant,
    timeout: Duration,
    emit: &impl Fn(StreamTurnEvent),
) -> Result<(), SettleWaitError> {
    if !is_first_turn || settle_ms == 0 {
        return Ok(());
    }
    let target = Duration::from_millis(settle_ms);
    let remaining = target.saturating_sub(spawned_at.elapsed());
    if remaining.is_zero() || !has_enabled_http_mcp_servers(mcp_config_path) {
        return Ok(());
    }
    if stop.load(Ordering::Relaxed) {
        return Err(SettleWaitError::Cancelled);
    }

    emit(StreamTurnEvent::Phase("Connecting MCP servers…".into()));

    let settle_target = spawned_at.checked_add(target);
    let settle_until = settle_target.map_or(deadline, |t| t.min(deadline));
    loop {
        if stop.load(Ordering::Relaxed) {
            return Err(SettleWaitError::Cancelled);
        }
        let now = Instant::now();
        if now >= deadline && settle_target.is_none_or(|t| now < t) {
            return Err(SettleWaitError::TimedOut(format!(
                "agy acp turn timed out after {}ms while waiting for MCP servers",
                timeout.as_millis()
            )));
        }
        if now >= settle_until {
            return Ok(());
        }
        let sleep_for = STOP_POLL_INTERVAL.min(settle_until.saturating_duration_since(now));
        tokio::time::sleep(sleep_for).await;
    }
}

#[derive(Debug)]
enum RpcWaitError {
    Cancelled,
    TimedOut(String),
    Io(String),
    Rpc(String),
}

impl From<RpcWaitError> for CopilotError {
    fn from(err: RpcWaitError) -> Self {
        match err {
            RpcWaitError::Cancelled => Self::Cancelled("turn cancelled by stop flag".into()),
            RpcWaitError::TimedOut(msg) | RpcWaitError::Io(msg) | RpcWaitError::Rpc(msg) => {
                Self::Llm(msg)
            }
        }
    }
}

fn build_prompt_request(session_id: &str, req_id: u64, payload: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/prompt",
        "params": {
            "sessionId": session_id,
            "prompt": [
                {
                    "type": "text",
                    "text": payload,
                }
            ]
        }
    })
}

#[allow(clippy::too_many_arguments)]
async fn spawn_and_handshake_acp(
    agy_bin: &Path,
    model: &str,
    effort: LlmEffort,
    sandbox_mode: SandboxMode,
    memory_dir: Option<&Path>,
    extra_add_dirs: &[PathBuf],
    gemini_dir: Option<&Path>,
    effective_mcp_config_path: PathBuf,
    cwd: &Path,
    mcp_servers: &[McpServerSpec],
    stop: &AtomicBool,
    deadline: Instant,
    timeout: Duration,
) -> Result<WarmProcess, CopilotError> {
    let mut warm = run_blocking_aware(|| {
        WarmProcess::spawn_process(
            agy_bin,
            model,
            effort,
            sandbox_mode.is_bypass(),
            memory_dir,
            extra_add_dirs,
            gemini_dir,
            effective_mcp_config_path,
            cwd,
        )
    })?;

    let handshake_res = async {
        // 1. initialize
        let init_id = warm.alloc_rpc_id();
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": init_id,
            "method": "initialize",
            "params": {
                "protocolVersion": ACP_PROTOCOL_VERSION,
                "clientCapabilities": {},
                "clientInfo": {
                    "name": "agent-desktop-copilot",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }
        });
        let _init_resp =
            send_rpc_and_wait_async(&mut warm, init_id, &init_req, stop, deadline, timeout).await?;

        // 2. session/new
        let new_id = warm.alloc_rpc_id();
        let new_req = json!({
            "jsonrpc": "2.0",
            "id": new_id,
            "method": "session/new",
            "params": {
                "cwd": cwd.to_string_lossy(),
                "mcpServers": mcp_servers,
            }
        });
        let new_resp =
            send_rpc_and_wait_async(&mut warm, new_id, &new_req, stop, deadline, timeout).await?;
        let session_id = new_resp
            .get("sessionId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                RpcWaitError::Rpc("ACP session/new response missing non-empty sessionId".into())
            })?
            .to_string();
        warm.session_id = session_id;
        warm.spawned_at = Instant::now();

        // 3. session/set_config_option: model, thought_level, and mode (`auto` | `default`).
        send_config_option_async(&mut warm, "model", model, stop, deadline, timeout).await?;
        send_config_option_async(
            &mut warm,
            "thought_level",
            effort.as_str(),
            stop,
            deadline,
            timeout,
        )
        .await?;
        if let Some(acp_mode) = sandbox_mode.acp_mode() {
            send_config_option_async(&mut warm, "mode", acp_mode, stop, deadline, timeout).await?;
        }

        Ok::<(), RpcWaitError>(())
    }
    .await;

    match handshake_res {
        Ok(()) => Ok(warm),
        Err(err) => {
            let stderr_note = warm.stderr_snippet();
            run_blocking_aware(move || warm.terminate());
            match err {
                RpcWaitError::Cancelled => Err(CopilotError::Cancelled(
                    "turn cancelled during ACP handshake".into(),
                )),
                RpcWaitError::TimedOut(msg) | RpcWaitError::Io(msg) | RpcWaitError::Rpc(msg) => {
                    if stderr_note.is_empty() {
                        Err(CopilotError::Llm(msg))
                    } else {
                        Err(CopilotError::Llm(format!("{msg}: {stderr_note}")))
                    }
                }
            }
        }
    }
}

async fn send_config_option_async(
    warm: &mut WarmProcess,
    config_id: &str,
    value: &str,
    stop: &AtomicBool,
    deadline: Instant,
    timeout: Duration,
) -> Result<(), RpcWaitError> {
    let req_id = warm.alloc_rpc_id();
    let req = json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/set_config_option",
        "params": {
            "sessionId": warm.session_id,
            "configId": config_id,
            "value": value,
        }
    });
    let _ = send_rpc_and_wait_async(warm, req_id, &req, stop, deadline, timeout).await?;
    Ok(())
}

async fn send_rpc_and_wait_async(
    warm: &mut WarmProcess,
    req_id: u64,
    payload: &Value,
    stop: &AtomicBool,
    deadline: Instant,
    timeout: Duration,
) -> Result<Value, RpcWaitError> {
    write_json_with_cancel(warm, payload, stop, deadline, timeout)
        .await
        .map_err(|err| match err {
            WriteTurnError::Cancelled => RpcWaitError::Cancelled,
            WriteTurnError::TimedOut(msg) => RpcWaitError::TimedOut(msg),
            WriteTurnError::Io(msg) => RpcWaitError::Io(msg),
        })?;

    loop {
        if stop.load(Ordering::Relaxed) {
            return Err(RpcWaitError::Cancelled);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(RpcWaitError::TimedOut(format!(
                "agy acp timed out after {}ms waiting for RPC response id={req_id}",
                timeout.as_millis()
            )));
        }
        let wait_for = STOP_POLL_INTERVAL.min(deadline.saturating_duration_since(now));
        let Some(msg) = warm.recv_stdout_async(wait_for).await else {
            continue;
        };

        let line = match msg {
            StdoutMsg::Line(line) => line,
            StdoutMsg::Eof => {
                return Err(RpcWaitError::Io(format!(
                    "agy acp exited before responding to RPC id={req_id}"
                )));
            }
            StdoutMsg::ReadErr(err) => {
                return Err(RpcWaitError::Io(format!(
                    "error reading agy acp stdout: {err}"
                )));
            }
        };

        let Some(rpc) = parse_acp_line(&line) else {
            continue;
        };

        match rpc {
            IncomingRpc::Response { id, result, error } if rpc_id_matches(&id, req_id) => {
                if let Some(err) = error {
                    return Err(RpcWaitError::Rpc(format_rpc_error(&err)));
                }
                return Ok(result.unwrap_or(Value::Null));
            }
            IncomingRpc::Notification { method, params } if method == "session/update" => {
                warm.ingest_control_notification(&params);
            }
            IncomingRpc::Request { id, method, .. } => {
                let reply = if method == "session/request_permission" {
                    build_permission_response_json(&id, None, PermissionDecision::Cancel)
                } else {
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {
                            "code": -32601,
                            "message": "method not supported by client",
                        }
                    })
                };
                let _ = write_json_deadline_only(warm, &reply, deadline).await;
            }
            IncomingRpc::Response { .. } | IncomingRpc::Notification { .. } => {}
        }
    }
}

async fn invoke_permission_handler_async(
    handler: PermissionPromptHandler,
    req: PermissionRequest,
    stop: &AtomicBool,
    deadline: Instant,
) -> PermissionDecision {
    let handler_stop = Arc::new(AtomicBool::new(stop.load(Ordering::Relaxed)));
    let task_stop = Arc::clone(&handler_stop);
    let mut handle = tokio::task::spawn_blocking(move || handler(req, task_stop));

    loop {
        if stop.load(Ordering::Relaxed) {
            handler_stop.store(true, Ordering::Relaxed);
            return PermissionDecision::Cancel;
        }
        let now = Instant::now();
        if now >= deadline {
            handler_stop.store(true, Ordering::Relaxed);
            return PermissionDecision::Cancel;
        }
        let wait_for = STOP_POLL_INTERVAL.min(deadline.saturating_duration_since(now));
        tokio::select! {
            biased;
            res = &mut handle => {
                return match res {
                    Ok(decision) => decision,
                    Err(_) => PermissionDecision::Deny,
                };
            }
            () = tokio::time::sleep(wait_for) => {}
        }
    }
}

async fn write_json_with_cancel(
    warm: &mut WarmProcess,
    payload: &Value,
    stop: &AtomicBool,
    deadline: Instant,
    timeout: Duration,
) -> Result<(), WriteTurnError> {
    if stop.load(Ordering::Relaxed) {
        return Err(WriteTurnError::Cancelled);
    }
    let mut ack_rx = warm.start_write_json(payload).map_err(WriteTurnError::Io)?;
    loop {
        if stop.load(Ordering::Relaxed) {
            return Err(WriteTurnError::Cancelled);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(WriteTurnError::TimedOut(format!(
                "agy acp timed out after {}ms while writing stdin",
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
                    Err(_) => Err(WriteTurnError::Io("agy acp stdin writer exited unexpectedly".into())),
                };
            }
            () = tokio::time::sleep(sleep_for) => {}
        }
    }
}

async fn write_json_deadline_only(
    warm: &mut WarmProcess,
    payload: &Value,
    deadline: Instant,
) -> Result<(), String> {
    let mut ack_rx = warm.start_write_json(payload)?;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err("timed out writing JSON-RPC frame to agy acp stdin".into());
        }
        let sleep_for = STOP_POLL_INTERVAL.min(deadline.saturating_duration_since(now));
        tokio::select! {
            biased;
            res = &mut ack_rx => {
                return match res {
                    Ok(Ok(())) => Ok(()),
                    Ok(Err(err)) => Err(err),
                    Err(_) => Err("agy acp stdin writer exited unexpectedly".into()),
                };
            }
            () = tokio::time::sleep(sleep_for) => {}
        }
    }
}

fn combine_session_usage(
    base: &SessionUsage,
    turn: Option<&AcpUsage>,
    latest_used_context: Option<u64>,
    turn_count: usize,
) -> SessionUsage {
    let mut out = base.clone();
    if let Some(u) = turn {
        out.input_tokens = out.input_tokens.saturating_add(u.input_tokens);
        out.output_tokens = out.output_tokens.saturating_add(u.output_tokens);
        out.thinking_tokens = out.thinking_tokens.saturating_add(u.thought_tokens);
        out.cache_read_tokens = out.cache_read_tokens.saturating_add(u.cached_read_tokens);
        out.total_tokens = out.total_tokens.saturating_add(u.effective_total());
    }
    let turn_ctx = turn.map(AcpUsage::context_tokens).filter(|&v| v > 0);
    if let Some(ctx) = latest_used_context.or(turn_ctx) {
        out.context_tokens = ctx;
    }
    out.turn_count = turn_count;
    out
}

fn partial_or_default<'a>(streamed: &'a str, fallback: &'a str) -> &'a str {
    let trimmed = streamed.trim();
    if trimmed.is_empty() {
        fallback
    } else {
        trimmed
    }
}

fn short_thread_id_label(thread_id: &str) -> String {
    let trimmed = thread_id.trim();
    let core = trimmed
        .strip_prefix("mcp:")
        .or_else(|| trimmed.strip_prefix("thread:"))
        .unwrap_or(trimmed);
    if core.chars().count() <= 16 {
        core.to_string()
    } else {
        core.chars().take(8).collect()
    }
}

fn is_fallback_thread_topic(topic: &str, thread_id: &str) -> bool {
    let trimmed = topic.trim();
    if trimmed.is_empty() || trimmed == thread_id.trim() {
        return true;
    }
    let short_id = short_thread_id_label(thread_id);
    trimmed == format!("thread {short_id}") || trimmed.ends_with(&format!("({short_id})"))
}

fn resolve_tracked_thread_topic(
    obs: &ObservedT3Thread,
    prev_topic: Option<&str>,
    resolved_project: &str,
    prompt: &str,
) -> String {
    let prev_clean = prev_topic.map(str::trim).filter(|s| !s.is_empty());
    let obs_clean = obs
        .topic
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if obs.from_send {
        // Sending to an already-tracked thread must preserve its existing meaningful
        // topic rather than overwriting it or synthesizing from raw user speech.
        if let Some(existing) = prev_clean {
            if !is_fallback_thread_topic(existing, &obs.thread_id) {
                return existing.to_string();
            }
            if let Some(title) = obs_clean {
                return sanitize_text(title, 64);
            }
            return existing.to_string();
        }
        if let Some(title) = obs_clean {
            return sanitize_text(title, 64);
        }
        let short_id = short_thread_id_label(&obs.thread_id);
        let proj = resolved_project.trim();
        if !proj.is_empty() && !proj.eq_ignore_ascii_case("unknown") {
            return sanitize_text(&format!("{proj} ({short_id})"), 64);
        }
        return sanitize_text(&format!("thread {short_id}"), 64);
    }

    if let Some(title) = obs_clean {
        return sanitize_text(title, 64);
    }
    if let Some(existing) = prev_clean {
        return existing.to_string();
    }
    let fallback = sanitize_text(prompt, 64);
    if !fallback.is_empty() {
        fallback
    } else {
        sanitize_text(
            &format!("thread {}", short_thread_id_label(&obs.thread_id)),
            64,
        )
    }
}

fn is_actively_running_t3_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "preparing"
            | "starting"
            | "queued"
            | "running"
            | "working"
            | "waiting_for_children"
            | "in_progress"
            | "pending"
            | "active"
            | "started"
    )
}

fn resolve_session_cwd(override_cwd: Option<&Path>, memory_dir: Option<&Path>) -> PathBuf {
    if let Some(dir) = override_cwd
        && dir.is_dir()
    {
        return dir.to_path_buf();
    }
    if let Some(dir) = memory_dir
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
        ActionLogEntry, COPILOT_MODEL_CHOICES, DEFAULT_COPILOT_MODEL, DEFAULT_SMART_COPILOT_MODEL,
        DeskState, display_model_name,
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
            .expect("create fake agy acp script");
        file.write_all(body.as_bytes()).expect("write script");
        file.flush().expect("flush script");
        let mut perms = fs::metadata(&path).expect("script metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x script");
        path
    }

    /// Fake `agy acp --stdio` server speaking real JSON-RPC 2.0:
    /// - `initialize`, `session/new`, `session/set_config_option` (emitting
    ///   intermediate notifications before response!)
    /// - `session/prompt` streaming `tool_call`, `tool_call_update`,
    ///   `agent_message_chunk`, `usage_update`, and final `stopReason: "end_turn"`
    /// - `session/cancel`: when prompt contains `WAIT_CANCEL`, blocks reading
    ///   stdin until `session/cancel` arrives and replies `stopReason: "cancelled"`
    ///   while staying alive for the next turn!
    /// - `SLEEP_IGNORE_CANCEL`: ignores cancel to test the hard-kill fallback!
    /// - `PERM_SAFE` / `PERM_RISKY`: sends server-to-client `session/request_permission`
    ///   and echoes the client's decision (`selected:<opt>` or `cancelled`) in the reply!
    /// - `RPC_ERROR`: returns a JSON-RPC error response to test failed turn persistence!
    #[cfg(unix)]
    fn fake_agy_acp_script(
        args_log: &Path,
        env_log: &Path,
        stdin_log: &Path,
        pid_log: &Path,
    ) -> String {
        format!(
            r###"#!/bin/sh
set -u
PID=$$
printf '%s\n' "$PID" >> "{pid_log}"
printf '%s\n' "$*" >> "{args_log}"
printf 'AGENT_BOARD_HOOKS=%s\n' "${{AGENT_BOARD_HOOKS:-unset}}" >> "{env_log}"
printf 'BOARD_AGENT=%s\n' "${{BOARD_AGENT:-unset}}" >> "{env_log}"
printf 'T3CODE_THREAD_ID=%s\n' "${{T3CODE_THREAD_ID:-unset}}" >> "{env_log}"
printf 'CLAUDE_CODE_SESSION_ID=%s\n' "${{CLAUDE_CODE_SESSION_ID:-unset}}" >> "{env_log}"
printf 'OPENCODE_SESSION_ID=%s\n' "${{OPENCODE_SESSION_ID:-unset}}" >> "{env_log}"
printf 'ANTIGRAVITY_CONVERSATION_ID=%s\n' "${{ANTIGRAVITY_CONVERSATION_ID:-unset}}" >> "{env_log}"

SESSION_ID="acp-session-$PID"
MODEL="gemini-4-hydrogen"
EFFORT="low"
MODE="auto"
TURN=0

extract_id() {{
  printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'
}}

extract_str() {{
  printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"
}}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  printf '%s\n' "$line" >> "{stdin_log}"

  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"

  case "$METHOD" in
    initialize)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}},"agentInfo":{{"name":"antigravity-acp-fake","version":"1.6.2"}}}}}}\n' "$ID"
      ;;
    session/new)
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"run_command"}},{{"name":"read_file"}},{{"name":"mcp_desktop_overlay"}}]}}}}}}\n' "$SESSION_ID"
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"%s","models":{{}},"modes":{{}},"configOptions":[]}}}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      CFG_ID="$(extract_str "$line" "configId")"
      CFG_VAL="$(extract_str "$line" "value")"
      if [ "$CFG_ID" = "model" ]; then
        MODEL="$CFG_VAL"
      elif [ "$CFG_ID" = "thought_level" ]; then
        EFFORT="$CFG_VAL"
      elif [ "$CFG_ID" = "mode" ]; then
        MODE="$CFG_VAL"
      fi
      # Emit intermediate notification before matching response to verify clean draining.
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"config_option_update","configId":"%s","value":"%s"}}}}}}\n' "$SESSION_ID" "$CFG_ID" "$CFG_VAL"
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"configOptions":[]}}}}\n' "$ID"
      ;;
    session/prompt)
      TURN=$((TURN + 1))

      case "$line" in
        *"SLEEP_IGNORE_CANCEL"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Working hard..."}}}}}}}}\n' "$SESSION_ID"
          sleep 30
          ;;
        *"WAIT_CANCEL"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-cancel-%d","name":"run_command","title":"Running slow build","status":"in_progress","args":{{"CommandLine":"cargo build --release"}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Partial before cancel"}}}}}}}}\n' "$SESSION_ID"
          # Wait for in-band session/cancel notification while keeping process alive!
          while IFS= read -r next_line; do
            printf '%s\n' "$next_line" >> "{stdin_log}"
            NEXT_METHOD="$(extract_str "$next_line" "method")"
            if [ "$NEXT_METHOD" = "session/cancel" ]; then
              printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"cancelled","usage":{{"inputTokens":500,"outputTokens":10,"cachedReadTokens":0,"thoughtTokens":4,"totalTokens":510}}}}}}\n' "$ID"
              break
            fi
          done
          ;;
        *"RPC_ERROR"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-err-%d","name":"run_command","status":"failed","args":{{"CommandLine":"false"}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","id":%s,"error":{{"code":-32000,"message":"simulated model backend failure"}}}}\n' "$ID"
          ;;
        *"PERM_SAFE"*)
          printf '{{"jsonrpc":"2.0","id":"perm-safe-%d","method":"session/request_permission","params":{{"sessionId":"%s","toolCall":{{"toolCallId":"tc-ps-%d","name":"mcp_desktop_snapshot","title":"Inspect window","kind":"read","args":{{"app":"Safari"}}}},"options":[{{"optionId":"allow-once","name":"Allow","kind":"allow_once"}},{{"optionId":"deny-once","name":"Deny","kind":"reject_once"}}]}}}}\n' "$TURN" "$SESSION_ID" "$TURN"
          IFS= read -r perm_resp
          printf '%s\n' "$perm_resp" >> "{stdin_log}"
          OPT_ID="$(extract_str "$perm_resp" "optionId")"
          OUTCOME="$(extract_str "$perm_resp" "outcome")"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-ps-%d","name":"mcp_desktop_snapshot","status":"completed","args":{{"app":"Safari"}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"perm_safe=%s:%s"}}}}}}}}\n' "$SESSION_ID" "$OUTCOME" "$OPT_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":400,"outputTokens":12,"cachedReadTokens":100,"thoughtTokens":0,"totalTokens":412}}}}}}\n' "$ID"
          ;;
        *"PERM_RISKY"*)
          printf '{{"jsonrpc":"2.0","id":990%d,"method":"session/request_permission","params":{{"sessionId":"%s","toolCall":{{"toolCallId":"tc-pr-%d","name":"run_command","title":"Run shell command","kind":"execute","args":{{"CommandLine":"rm -rf /tmp/demo"}}}},"options":[{{"optionId":"allow","name":"Allow","kind":"allow_once"}},{{"optionId":"deny","name":"Deny","kind":"reject_once"}}]}}}}\n' "$TURN" "$SESSION_ID" "$TURN"
          IFS= read -r perm_resp
          printf '%s\n' "$perm_resp" >> "{stdin_log}"
          OPT_ID="$(extract_str "$perm_resp" "optionId")"
          OUTCOME="$(extract_str "$perm_resp" "outcome")"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"perm_risky=%s:%s"}}}}}}}}\n' "$SESSION_ID" "$OUTCOME" "$OPT_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":450,"outputTokens":15,"cachedReadTokens":100,"thoughtTokens":0,"totalTokens":465}}}}}}\n' "$ID"
          ;;
        *"HIGH_CONTEXT"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"usage_update","used":155000,"_meta":{{"antigravity":{{"turnUsage":{{"inputTokens":150000,"outputTokens":40,"cachedReadTokens":5000,"thoughtTokens":10,"totalTokens":150040}}}}}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"High context on %s"}}}}}}}}\n' "$SESSION_ID" "$MODEL"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":150000,"outputTokens":40,"cachedReadTokens":5000,"thoughtTokens":10,"totalTokens":150040}}}}}}\n' "$ID"
          ;;
        *"POINTER_TURN"*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-t3-%d","name":"mcp_t3-code_t3_thread_read","status":"in_progress","args":{{"threadId":"11111111-2222-3333-4444-555555555555"}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-t3-%d","name":"mcp_t3-code_t3_thread_read","status":"completed","rawOutput":{{"threadId":"11111111-2222-3333-4444-555555555555","title":"Copilot ACP Track A","status":"running","project":"agent-desktop"}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Tracked agent-desktop-60 in https://github.com/syz51/agent-desktop/pull/77"}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":800,"outputTokens":20,"cachedReadTokens":200,"thoughtTokens":5,"totalTokens":820}}}}}}\n' "$ID"
          ;;
        *)
          if [ "$TURN" -eq 1 ]; then
            STEP_IN=10000
            STEP_CACHE=0
            USED_CTX=10000
          else
            STEP_IN=1200
            STEP_CACHE=9500
            USED_CTX=10700
          fi
          STEP_OUT=25
          STEP_THINK=12
          STEP_TOTAL=$((STEP_IN + STEP_OUT))
          # Emit duplicate in_progress + completed updates for same toolCallId to verify deduplication.
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-%d","name":"run_command","title":"Run git status","status":"pending","args":{{"CommandLine":"git status -sb"}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-%d","name":"run_command","status":"in_progress","args":{{"CommandLine":"git status -sb"}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-%d","name":"run_command","status":"completed","rawOutput":"## main"}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Turn %d "}}}}}}}}\n' "$SESSION_ID" "$TURN"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"on %s/%s (pid=%s)"}}}}}}}}\n' "$SESSION_ID" "$MODEL" "$EFFORT" "$PID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"usage_update","used":%d,"_meta":{{"antigravity":{{"turnUsage":{{"inputTokens":%d,"outputTokens":%d,"cachedReadTokens":%d,"thoughtTokens":%d,"totalTokens":%d}}}}}}}}}}}}\n' "$SESSION_ID" "$USED_CTX" "$STEP_IN" "$STEP_OUT" "$STEP_CACHE" "$STEP_THINK" "$STEP_TOTAL"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":%d,"outputTokens":%d,"cachedReadTokens":%d,"thoughtTokens":%d,"totalTokens":%d}}}}}}\n' "$ID" "$STEP_IN" "$STEP_OUT" "$STEP_CACHE" "$STEP_THINK" "$STEP_TOTAL"
          ;;
      esac
      ;;
  esac
done
"###,
            pid_log = pid_log.display(),
            args_log = args_log.display(),
            env_log = env_log.display(),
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
    fn parse_acp_jsonrpc_messages_and_noise() {
        assert_eq!(parse_acp_line(""), None);
        assert_eq!(parse_acp_line("   "), None);
        assert_eq!(parse_acp_line("warning: stderr leakage"), None);
        assert_eq!(parse_acp_line("{broken"), None);

        // Response
        match parse_acp_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#) {
            Some(IncomingRpc::Response { id, result, error }) => {
                assert!(rpc_id_matches(&id, 1));
                assert!(result.is_some());
                assert!(error.is_none());
            }
            other => panic!("expected Response, got {other:?}"),
        }

        // Notification
        match parse_acp_line(
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"Hi"}}}}"#,
        ) {
            Some(IncomingRpc::Notification { method, params }) => {
                assert_eq!(method, "session/update");
                assert_eq!(
                    extract_chunk_text(params.get("update").unwrap()).as_deref(),
                    Some("Hi")
                );
            }
            other => panic!("expected Notification, got {other:?}"),
        }

        // Server-to-client Request (string id)
        match parse_acp_line(
            r#"{"jsonrpc":"2.0","id":"req-9","method":"session/request_permission","params":{"toolCall":{"name":"run_command"}}}"#,
        ) {
            Some(IncomingRpc::Request { id, method, .. }) => {
                assert_eq!(id, Value::String("req-9".into()));
                assert_eq!(method, "session/request_permission");
            }
            other => panic!("expected Request, got {other:?}"),
        }
    }

    #[test]
    fn build_agy_acp_args_respects_memory_dir_and_unsafe_opt_in() {
        let mem_dir = Path::new("/tmp/copilot-mem");
        let default_args: Vec<String> = build_agy_acp_args(false, Some(mem_dir))
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            default_args,
            vec!["acp", "--stdio", "--add-dir", "/tmp/copilot-mem"]
        );
        assert!(!default_args.contains(&"--dangerously-skip-permissions".to_string()));

        let unsafe_args: Vec<String> = build_agy_acp_args(true, None)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            unsafe_args,
            vec!["acp", "--stdio", "--dangerously-skip-permissions"]
        );

        // Backward-compatible wrapper delegates to ACP args.
        assert_eq!(
            build_agy_stream_args("gemini-4-neon", LlmEffort::High, false, Some(mem_dir)),
            build_agy_acp_args(false, Some(mem_dir))
        );
    }

    #[test]
    fn permission_auto_allow_policy_enforces_mcp_readonly_and_memory_dir() {
        let tmp = TempDir::new().expect("tempdir");
        let mem_dir = tmp.path().join("copilot-mem");
        let playbooks = mem_dir.join("playbooks");
        fs::create_dir_all(&playbooks).expect("create playbooks");
        let outside = tmp.path().join("outside.txt");
        fs::write(&outside, "secret").expect("write outside");

        // unsafe_skip_permissions allows everything.
        assert!(is_auto_allowed_permission(
            "run_command",
            Some(&json!({"CommandLine": "rm -rf /tmp/x"})),
            &mem_dir,
            true
        ));

        // Trusted MCP tools allowed.
        for tool in [
            "mcp_desktop_snapshot",
            "mcp_desktop_overlay",
            "mcp_t3-code_t3_thread_list",
            "mcp_board_task_list",
            "mcp_gemini-notebook_ask_notebook",
        ] {
            assert!(
                is_auto_allowed_permission(tool, None, &mem_dir, false),
                "expected {tool} to be auto-allowed"
            );
        }

        // call_mcp_tool allowed only for trusted servers.
        assert!(is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&json!({"ServerName": "desktop", "ToolName": "snapshot"})),
            &mem_dir,
            false
        ));
        assert!(is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&json!({"ServerName": "t3-code", "ToolName": "t3_thread_read"})),
            &mem_dir,
            false
        ));
        assert!(!is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&json!({"ServerName": "untrusted-shell", "ToolName": "exec"})),
            &mem_dir,
            false
        ));

        // Read-only tools allowed.
        for ro in [
            "read_file",
            "find_by_name",
            "grep_search",
            "list_dir",
            "view_file_outline",
            "list_resources",
            "read_resource",
        ] {
            assert!(is_auto_allowed_permission(ro, None, &mem_dir, false));
        }

        // Writes inside memory_dir (existing or new file) allowed.
        let inside_file = mem_dir.join("profile.md");
        assert!(is_auto_allowed_permission(
            "write_file",
            Some(&json!({"Path": inside_file.to_string_lossy()})),
            &mem_dir,
            false
        ));
        let nested_new = playbooks.join("new-guide.md");
        assert!(is_auto_allowed_permission(
            "edit_file",
            Some(&json!({"path": nested_new.to_string_lossy()})),
            &mem_dir,
            false
        ));

        // Writes outside memory_dir or using path traversal rejected!
        assert!(!is_auto_allowed_permission(
            "write_file",
            Some(&json!({"Path": outside.to_string_lossy()})),
            &mem_dir,
            false
        ));
        let traversal = format!("{}/../outside.txt", mem_dir.display());
        assert!(!is_auto_allowed_permission(
            "write_file",
            Some(&json!({"Path": traversal})),
            &mem_dir,
            false
        ));
        assert!(!is_auto_allowed_permission(
            "write_file",
            Some(&json!({"Path": "relative/profile.md"})),
            &mem_dir,
            false
        ));

        // Symlink escape inside memory_dir rejected!
        #[cfg(unix)]
        {
            let link_path = mem_dir.join("escape.md");
            std::os::unix::fs::symlink(&outside, &link_path).expect("create symlink");
            assert!(!is_auto_allowed_permission(
                "write_file",
                Some(&json!({"Path": link_path.to_string_lossy()})),
                &mem_dir,
                false
            ));
            let dangling = mem_dir.join("dangling.md");
            std::os::unix::fs::symlink(tmp.path().join("nonexistent-outside.txt"), &dangling)
                .expect("create dangling symlink");
            assert!(!is_auto_allowed_permission(
                "write_file",
                Some(&json!({"Path": dangling.to_string_lossy()})),
                &mem_dir,
                false
            ));
        }

        // Arbitrary run_command and sandbox bypasses rejected.
        assert!(!is_auto_allowed_permission(
            "run_command",
            Some(&json!({"CommandLine": "git status"})),
            &mem_dir,
            false
        ));
        assert!(!is_auto_allowed_permission(
            "BypassSandbox",
            None,
            &mem_dir,
            false
        ));
    }

    #[test]
    fn classify_execution_rung_covers_all_categories() {
        let mem = Path::new("/tmp/copilot-mem");
        assert_eq!(
            classify_execution_rung(&[], mem),
            ExecutionRung::DirectReply
        );

        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "mcp_desktop_overlay".into(),
                    inputs: vec![],
                    outputs: vec![],
                }],
                mem
            ),
            ExecutionRung::VisualGuide
        );
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "call_mcp_tool".into(),
                    inputs: vec![json!({"ServerName": "desktop", "ToolName": "screenshot"})],
                    outputs: vec![],
                }],
                mem
            ),
            ExecutionRung::VisualGuide
        );
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "mcp_desktop_snapshot".into(),
                    inputs: vec![],
                    outputs: vec![],
                }],
                mem
            ),
            ExecutionRung::BackgroundAx
        );
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "mcp_t3-code_t3_thread_send".into(),
                    inputs: vec![],
                    outputs: vec![],
                }],
                mem
            ),
            ExecutionRung::AsyncAgent
        );
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "run_command".into(),
                    inputs: vec![json!({"CommandLine": "t3 environment list"})],
                    outputs: vec![],
                }],
                mem
            ),
            ExecutionRung::AsyncAgent
        );
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "run_command".into(),
                    inputs: vec![json!({"CommandLine": "cargo test"})],
                    outputs: vec![],
                }],
                mem
            ),
            ExecutionRung::Cli
        );
    }

    #[test]
    fn extract_memory_pointers_finds_thread_pr_board_and_observed_threads() {
        let tools = vec![ToolInvocationRecord {
            name: "mcp_t3-code_t3_thread_read".into(),
            inputs: vec![json!({"threadId": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"})],
            outputs: vec![json!({
                "threadId": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                "title": "Fix HUD timer",
                "status": "running",
                "project": "agent-desktop"
            })],
        }];
        let ptrs = extract_memory_pointers(
            &tools,
            "Check agent-desktop-60",
            "Opened https://github.com/syz51/agent-desktop/pull/88 for review.",
        );
        assert_eq!(
            ptrs.thread_id.as_deref(),
            Some("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        );
        assert_eq!(
            ptrs.pr_url.as_deref(),
            Some("https://github.com/syz51/agent-desktop/pull/88")
        );
        assert_eq!(ptrs.board_id.as_deref(), Some("agent-desktop-60"));
        assert_eq!(ptrs.observed_threads.len(), 1);
        assert_eq!(
            ptrs.observed_threads[0].topic.as_deref(),
            Some("Fix HUD timer")
        );

        // Non-board slugs like gemini-4-hydrogen must not false-match board_id.
        assert_eq!(
            extract_board_task_id("Using gemini-4-hydrogen on 2026-12-23"),
            None
        );
        assert_eq!(
            extract_t3_thread_id_from_text("See t3-thread://t3-demo-99 for logs"),
            Some("t3-demo-99".into())
        );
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
    fn desktop_context_header_and_preamble_t3_and_recent_actions_formatting() {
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
            desk_state: DeskState {
                recent_actions: vec![
                    ActionLogEntry {
                        timestamp: sample_time(),
                        rung: ExecutionRung::BackgroundAx,
                        summary: "[ok] agy (gemini-4-hydrogen): Check T3 -> Found 2 threads".into(),
                        ok: true,
                    },
                    ActionLogEntry {
                        timestamp: sample_time(),
                        rung: ExecutionRung::Cli,
                        summary: "[cancelled] agy (gemini-4-hydrogen): Long build -> Partial before cancel".into(),
                        ok: false,
                    },
                    ActionLogEntry {
                        timestamp: sample_time(),
                        rung: ExecutionRung::Cli,
                        summary: "[failed] agy (gemini-4-hydrogen): Check PR -> backend error".into(),
                        ok: false,
                    },
                ],
                ..DeskState::default()
            },
        };
        let identity = RuntimeIdentity {
            local_alias: None,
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
                    t3_environment_id: None,
                    board_device: None,
                    capabilities: Vec::new(),
                    screen_locked: None,
                    last_active_at: None,
                },
                crate::types::FleetPeerSummary {
                    name: "laptop".into(),
                    host_name: Some("Laptop-Air".into()),
                    online: true,
                    t3_environment_id: None,
                    board_device: None,
                    capabilities: Vec::new(),
                    screen_locked: None,
                    last_active_at: None,
                },
            ],
        };
        let preamble = build_turn1_preamble(&bundle, &cfg, Some(&identity));
        assert!(preamble.contains("[copilot-session]"));
        assert!(preamble.contains("## Runtime"));
        assert!(preamble.contains("local_machine: Workstation-Pro (macos)"));
        assert!(preamble.contains("host_session_launch"));
        assert!(preamble.contains("Do NOT shell out to `board host` in `run_command`"));
        assert!(preamble.contains("2-strike rule"));
        assert!(preamble.contains(
            "- [background_ax] (ok): agy (gemini-4-hydrogen): Check T3 -> Found 2 threads"
        ));
        assert!(preamble.contains(
            "- [cli] (cancelled): agy (gemini-4-hydrogen): Long build -> Partial before cancel"
        ));
        assert!(
            preamble
                .contains("- [cli] (failed): agy (gemini-4-hydrogen): Check PR -> backend error")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn warm_acp_session_lazy_spawn_multi_turn_reuse_env_and_dedup_tools() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-acp.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        memory
            .append_profile_rule("Prefer Guide Mode over clicking")
            .expect("append profile rule");

        let session = AgyStreamSession::new(cfg, clock, memory.clone()).with_http_mcp_settle_ms(0);
        assert!(!session.is_warm());
        assert_eq!(session.child_pid(), None);
        assert!(!pid_log.exists());

        let events: Arc<Mutex<Vec<StreamTurnEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let events_cb = Arc::clone(&events);
        let stop = AtomicBool::new(false);

        let out1 = session
            .send_turn(
                "Check git status",
                StreamTurnOptions {
                    host: Some("local".into()),
                    focused_app: Some("Terminal".into()),
                    focused_window: Some("cargo test".into()),
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    on_event: Some(Arc::new(move |ev| {
                        events_cb.lock().expect("events lock").push(ev);
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 1 succeeds");
        assert!(out1.session_restarted);
        assert!(out1.spawn_ms.is_some());
        assert!(out1.ttft_ms.is_some());
        assert_eq!(out1.model, DEFAULT_COPILOT_MODEL);
        assert_eq!(out1.usage.turn_count, 1);
        assert_eq!(out1.usage.context_tokens, 10_000);
        assert_eq!(out1.tools_used, vec!["run_command".to_string()]);

        let pid1 = session.child_pid().expect("warm child alive after turn 1");
        assert!(session.is_warm());

        // Verify AGENT_BOARD_HOOKS=off, BOARD_AGENT, ambient session scrubbing, and exact ACP spawn args.
        let env_content = fs::read_to_string(&env_log).expect("read env log");
        assert!(env_content.contains("AGENT_BOARD_HOOKS=off"));
        let board_agent_line = env_content
            .lines()
            .find_map(|line| line.strip_prefix("BOARD_AGENT="))
            .expect("BOARD_AGENT must be injected into agy acp");
        assert!(
            board_agent_line.starts_with("antigravity:copilot-")
                && board_agent_line.len() > "antigravity:copilot-".len(),
            "unexpected BOARD_AGENT value: {board_agent_line}"
        );
        assert!(env_content.contains("T3CODE_THREAD_ID=unset"));
        assert!(env_content.contains("CLAUDE_CODE_SESSION_ID=unset"));
        assert!(env_content.contains("OPENCODE_SESSION_ID=unset"));
        assert!(env_content.contains("ANTIGRAVITY_CONVERSATION_ID=unset"));
        let args_content = fs::read_to_string(&args_log).expect("read args log");
        assert!(args_content.contains("acp --stdio --add-dir"));
        assert!(!args_content.contains("--dangerously-skip-permissions"));

        // Verify tool deduplication: ONE ToolStart and ONE ToolDone for tc-1 despite pending + in_progress + completed.
        {
            let recorded = events.lock().expect("events lock");
            let starts = recorded
                .iter()
                .filter(|e| matches!(e, StreamTurnEvent::ToolStart { name, .. } if name == "run_command"))
                .count();
            let dones = recorded
                .iter()
                .filter(|e| matches!(e, StreamTurnEvent::ToolDone { name, failed: false, .. } if name == "run_command"))
                .count();
            assert_eq!(starts, 1, "toolCallId must emit exactly one ToolStart");
            assert_eq!(dones, 1, "toolCallId must emit exactly one ToolDone");
            assert!(recorded.iter().any(|e| matches!(
                e,
                StreamTurnEvent::Init { model, tool_count: 3, .. } if model == "gemini-4-hydrogen"
            )));
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, StreamTurnEvent::TurnDone { .. }))
            );
        }

        // Turn 2 reuses the exact same warm PID with KV cache hits and no spawn_ms.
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
        assert_eq!(out2.spawn_ms, None);
        assert_eq!(session.child_pid(), Some(pid1));
        assert_eq!(out2.usage.turn_count, 2);
        assert_eq!(out2.usage.context_tokens, 10_700);
        assert_eq!(out2.usage.cache_read_tokens, 9_500);
        assert_eq!(out2.usage.input_tokens, 11_200);

        let pids: Vec<String> = fs::read_to_string(&pid_log)
            .expect("read pid log")
            .lines()
            .map(ToString::to_string)
            .collect();
        assert_eq!(pids.len(), 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hot_set_model_and_set_effort_switch_in_place_without_respawn() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-acp.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0);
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
        assert!(out1.reply.contains("gemini-4-hydrogen/low"));
        let pid1 = session.child_pid().expect("pid 1");
        let sid1 = session.conversation_id().expect("sid 1");

        // Invalid model rejected without touching warm process.
        assert!(matches!(
            session.set_model("gpt-5"),
            Err(CopilotError::Config(_))
        ));
        assert_eq!(session.child_pid(), Some(pid1));

        // Hot model + effort switch via session/set_config_option keeps the EXACT same PID & sessionId!
        session
            .set_model("gemini-4-neon")
            .expect("hot switch model");
        session
            .set_effort(LlmEffort::High)
            .expect("hot switch effort");
        assert!(session.is_warm());
        assert_eq!(session.child_pid(), Some(pid1));
        assert_eq!(session.conversation_id().as_deref(), Some(sid1.as_str()));

        let out2 = session
            .send_turn("Hello neon", opts(), &stop)
            .await
            .expect("turn 2");
        assert!(
            !out2.session_restarted,
            "hot switch must NOT respawn agy acp"
        );
        assert_eq!(out2.model, "gemini-4-neon");
        assert_eq!(out2.effort, LlmEffort::High);
        assert!(out2.reply.contains("gemini-4-neon/high"));
        assert_eq!(session.child_pid(), Some(pid1));

        let pids: Vec<String> = fs::read_to_string(&pid_log)
            .expect("read pid log")
            .lines()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            pids.len(),
            1,
            "only 1 process spawned across hot model/effort switch"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn in_band_cancel_preserves_warm_pid_and_persists_cancelled_memory() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-acp.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session =
            Arc::new(AgyStreamSession::new(cfg, clock, memory.clone()).with_http_mcp_settle_ms(0));

        // Warm up Turn 1.
        let stop0 = AtomicBool::new(false);
        session
            .send_turn(
                "Warm up",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop0,
            )
            .await
            .expect("turn 1");
        let pid1 = session.child_pid().expect("pid 1");

        // Turn 2 triggers WAIT_CANCEL and cancels in-band via `session/cancel`.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_trigger = Arc::clone(&stop);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            stop_trigger.store(true, Ordering::Relaxed);
        });

        let started = Instant::now();
        let res = session
            .send_turn(
                "WAIT_CANCEL build",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(15_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await;
        assert!(matches!(res, Err(CopilotError::Cancelled(_))));
        assert!(started.elapsed() < Duration::from_secs(2));

        // Warm child PID MUST still be alive!
        assert!(session.is_warm());
        assert_eq!(session.child_pid(), Some(pid1));

        // Cancelled turn MUST be persisted to desk_state.json (ok=false) and history.db!
        let ds = memory.load_desk_state().expect("load desk state");
        let last_action = ds.recent_actions.last().expect("recorded cancelled action");
        assert!(!last_action.ok);
        assert!(last_action.summary.starts_with("[cancelled]"));
        assert!(last_action.summary.contains("Partial before cancel"));

        let hits = memory
            .search_episodes("cancelled", None, None, 5)
            .expect("search cancelled episodes");
        assert!(!hits.is_empty());

        // Turn 3 reuses the EXACT same warm PID!
        let fresh_stop = AtomicBool::new(false);
        let out3 = session
            .send_turn(
                "Follow up after cancel",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &fresh_stop,
            )
            .await
            .expect("turn 3 succeeds on preserved warm session");
        assert!(!out3.session_restarted);
        assert_eq!(session.child_pid(), Some(pid1));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn permission_requests_auto_allow_callback_and_headless_deny() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-acp.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0);
        let stop = AtomicBool::new(false);

        let opts = || StreamTurnOptions {
            cwd: Some(tmp.path().to_path_buf()),
            timeout_ms: Some(10_000),
            ..StreamTurnOptions::default()
        };

        // 1. Safe MCP tool (`mcp_desktop_snapshot`) is auto-allowed without calling handler.
        let out_safe = session
            .send_turn("PERM_SAFE test", opts(), &stop)
            .await
            .expect("perm safe");
        assert_eq!(out_safe.reply, "perm_safe=selected:allow-once");

        // 2. Risky `run_command` with no handler (headless) is safely denied.
        let out_headless = session
            .send_turn("PERM_RISKY headless", opts(), &stop)
            .await
            .expect("perm risky headless");
        assert_eq!(out_headless.reply, "perm_risky=selected:deny");

        // 3. Risky `run_command` with interactive handler returning Allow succeeds.
        let seen_req: Arc<Mutex<Option<PermissionRequest>>> = Arc::new(Mutex::new(None));
        let seen_clone = Arc::clone(&seen_req);
        let allow_handler: PermissionPromptHandler = Arc::new(move |req, _stop| {
            *seen_clone.lock().unwrap() = Some(req);
            PermissionDecision::Allow
        });
        let out_allowed = session
            .send_turn_with_permissions("PERM_RISKY allow", opts(), Some(allow_handler), &stop)
            .await
            .expect("perm risky allowed");
        assert_eq!(out_allowed.reply, "perm_risky=selected:allow");
        let captured = seen_req.lock().unwrap().clone().expect("handler invoked");
        assert_eq!(captured.tool_name, "run_command");
        assert_eq!(captured.title, "Run shell command");
        assert_eq!(captured.detail.as_deref(), Some("rm -rf /tmp/demo"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn failed_turn_and_memory_pointers_and_active_threads_persist() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-acp.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory.clone()).with_http_mcp_settle_ms(0);
        let stop = AtomicBool::new(false);

        // 1. Pointer turn extracts thread_id, pr_url, board_id, ExecutionRung::AsyncAgent, and auto-registers active_threads!
        let out = session
            .send_turn(
                "POINTER_TURN check track A",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("pointer turn succeeds");
        assert!(out.reply.contains("agent-desktop-60"));

        let ds = memory.load_desk_state().expect("load desk state");
        assert_eq!(
            ds.last_pr.as_deref(),
            Some("https://github.com/syz51/agent-desktop/pull/77")
        );
        assert_eq!(ds.active_threads.len(), 1);
        assert_eq!(
            ds.active_threads[0].thread_id,
            "11111111-2222-3333-4444-555555555555"
        );
        assert_eq!(ds.active_threads[0].topic, "Copilot ACP Track A");
        assert_eq!(
            ds.recent_actions.last().unwrap().rung,
            ExecutionRung::AsyncAgent
        );

        let ep = memory
            .search_episodes("agent-desktop-60", None, None, 5)
            .expect("search pointer episode");
        assert_eq!(ep.len(), 1);
        assert_eq!(
            ep[0].record.thread_id.as_deref(),
            Some("11111111-2222-3333-4444-555555555555")
        );
        assert_eq!(
            ep[0].record.pr_url.as_deref(),
            Some("https://github.com/syz51/agent-desktop/pull/77")
        );
        assert_eq!(ep[0].record.board_id.as_deref(), Some("agent-desktop-60"));

        // 2. RPC error turn persists failed memory entry (ok=false).
        let err = session
            .send_turn(
                "RPC_ERROR trigger",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await;
        assert!(matches!(err, Err(CopilotError::Llm(_))));

        let ds_after = memory.load_desk_state().expect("desk state after fail");
        let failed_action = ds_after.recent_actions.last().expect("failed action");
        assert!(!failed_action.ok);
        assert!(failed_action.summary.starts_with("[failed]"));
        assert!(
            failed_action
                .summary
                .contains("simulated model backend failure")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn idle_auto_reset_context_threshold_reset_and_drop_cleanup() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-acp.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        cfg.idle_reset_secs = 60;
        cfg.auto_reset_context_tokens = 120_000;

        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let stop = AtomicBool::new(false);

        let opts = || StreamTurnOptions {
            cwd: Some(tmp.path().to_path_buf()),
            timeout_ms: Some(10_000),
            ..StreamTurnOptions::default()
        };

        let last_pid = {
            let session = AgyStreamSession::new(cfg, clock.clone(), memory.clone())
                .with_http_mcp_settle_ms(0);
            let out1 = session
                .send_turn("Turn one", opts(), &stop)
                .await
                .expect("t1");
            assert!(out1.session_restarted);
            let pid1 = session.child_pid().expect("pid 1");

            // Advance past idle_reset_secs -> spawns fresh PID.
            clock.advance(chrono::Duration::seconds(61));
            let out2 = session
                .send_turn("HIGH_CONTEXT prompt", opts(), &stop)
                .await
                .expect("t2");
            assert!(out2.session_restarted);
            let pid2 = session.child_pid().expect("pid 2");
            assert_ne!(pid1, pid2);
            assert!(out2.usage.context_tokens >= 120_000);

            // Context threshold exceeded -> spawns third PID.
            let out3 = session
                .send_turn("After high context", opts(), &stop)
                .await
                .expect("t3");
            assert!(out3.session_restarted);
            let pid3 = session.child_pid().expect("pid 3");
            assert_ne!(pid2, pid3);

            // Explicit reset terminates warm child and zeroes usage.
            session.reset().expect("reset");
            assert!(!session.is_warm());
            assert_eq!(session.usage(), SessionUsage::default());
            assert!(!process_is_running(pid3));

            // Spawn one more and verify Drop cleans it up.
            session
                .send_turn("Stay warm for drop", opts(), &stop)
                .await
                .expect("t4");
            let pid4 = session.child_pid().expect("pid 4");
            assert!(process_is_running(pid4));
            pid4
        };

        assert!(!process_is_running(last_pid));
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
    fn review_regressions_permission_resources_relative_mem_dir_multi_inputs_and_pointers() {
        let tmp = TempDir::new().expect("tempdir");
        let mem_dir = tmp.path().join("mem");
        fs::create_dir_all(&mem_dir).expect("mkdir mem");

        // 1. list_resources / read_resource reject untrusted MCP ServerName, allow trusted.
        assert!(is_auto_allowed_permission(
            "read_resource",
            Some(&json!({"ServerName": "desktop", "Uri": "desktop://status"})),
            &mem_dir,
            false
        ));
        assert!(!is_auto_allowed_permission(
            "read_resource",
            Some(&json!({"ServerName": "evil-mcp", "Uri": "file:///etc/passwd"})),
            &mem_dir,
            false
        ));
        assert!(!is_auto_allowed_permission(
            "list_resources",
            Some(&json!({"ServerName": "untrusted"})),
            &mem_dir,
            false
        ));

        // 2. ExecutionRung::Memory and streamed tool.inputs (`{}` followed by populated args).
        let profile = mem_dir.join("profile.md");
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "edit_file".into(),
                    inputs: vec![json!({}), json!({"Path": profile.to_string_lossy()})],
                    outputs: vec![],
                }],
                &mem_dir
            ),
            ExecutionRung::Memory
        );
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "call_mcp_tool".into(),
                    inputs: vec![
                        json!({}),
                        json!({"ServerName": "desktop", "ToolName": "snapshot"})
                    ],
                    outputs: vec![],
                }],
                &mem_dir
            ),
            ExecutionRung::BackgroundAx
        );

        // 3. Noisy shell output tokens like `exit-code-1` / `acp-session-123` never hijack board_id.
        let noisy_tools = vec![ToolInvocationRecord {
            name: "run_command".into(),
            inputs: vec![json!({"CommandLine": "cargo test"})],
            outputs: vec![json!(
                "exit-code-1 acp-session-12345 aria-level-2 pull-request-42"
            )],
        }];
        let ptrs = extract_memory_pointers(&noisy_tools, "Check agent-desktop-60", "Done");
        assert_eq!(ptrs.board_id.as_deref(), Some("agent-desktop-60"));

        let ptrs_no_board = extract_memory_pointers(&noisy_tools, "Run tests", "All good");
        assert_eq!(ptrs_no_board.board_id, None);

        // 4. T3 thread host normalization (`environment-local` -> `local`, UUID dropped to fallback).
        let t3_tools = vec![ToolInvocationRecord {
            name: "mcp_t3-code_t3_thread_list".into(),
            inputs: vec![json!({})],
            outputs: vec![json!([
                {
                    "threadId": "22222222-2222-2222-2222-222222222222",
                    "environmentId": "environment-local",
                    "title": "Active thread",
                    "status": "running"
                },
                {
                    "threadId": "33333333-3333-3333-3333-333333333333",
                    "environmentId": "env-uuid-9999",
                    "title": "Archived thread",
                    "status": "archived"
                }
            ])],
        }];
        let t3_ptrs = extract_memory_pointers(&t3_tools, "list threads", "listed");
        assert_eq!(t3_ptrs.observed_threads.len(), 2);
        assert_eq!(
            t3_ptrs.observed_threads[0].host.as_deref(),
            Some("local"),
            "environment-local must normalize to local"
        );
        assert_eq!(
            t3_ptrs.observed_threads[0].environment_id, None,
            "environment-local must not populate remote environment_id"
        );
        assert_eq!(
            t3_ptrs.observed_threads[1].host, None,
            "opaque environmentId UUID must not be stored as TrackedThread.host"
        );
        assert_eq!(
            t3_ptrs.observed_threads[1].environment_id.as_deref(),
            Some("env-uuid-9999"),
            "remote environmentId UUID must be preserved in ObservedT3Thread.environment_id"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn review_regressions_cancel_hard_kill_future_abort_perm_cancel_and_config_fallback() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");

        // Custom fake ACP script supporting:
        // - SLEEP_IGNORE_CANCEL (ignores session/cancel to test hard-kill grace fallback)
        // - MULTI_USAGE_NO_USED (two usage_update frames omitting `used` to test live context update)
        // - FAIL_MODEL_SWITCH (returns JSON-RPC error on set_config_option for gemini-4-carbon)
        // - PERM_BLOCKED (sends permission request and echoes outcome)
        let custom_script = write_executable_script(
            tmp.path(),
            "fake-acp-edge.sh",
            &format!(
                r###"#!/bin/sh
set -u
PID=$$
printf '%s\n' "$PID" >> "{pid_log}"
printf '%s\n' "$*" >> "{args_log}"
printf 'AGENT_BOARD_HOOKS=%s\n' "${{AGENT_BOARD_HOOKS:-unset}}" >> "{env_log}"
printf 'BOARD_AGENT=%s\n' "${{BOARD_AGENT:-unset}}" >> "{env_log}"
printf 'T3CODE_THREAD_ID=%s\n' "${{T3CODE_THREAD_ID:-unset}}" >> "{env_log}"
printf 'CLAUDE_CODE_SESSION_ID=%s\n' "${{CLAUDE_CODE_SESSION_ID:-unset}}" >> "{env_log}"
printf 'OPENCODE_SESSION_ID=%s\n' "${{OPENCODE_SESSION_ID:-unset}}" >> "{env_log}"
printf 'ANTIGRAVITY_CONVERSATION_ID=%s\n' "${{ANTIGRAVITY_CONVERSATION_ID:-unset}}" >> "{env_log}"
SESSION_ID="acp-edge-$PID"
MODEL="gemini-4-hydrogen"

extract_id() {{
  printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'
}}
extract_str() {{
  printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"
}}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  printf '%s\n' "$line" >> "{stdin_log}"
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}\n' "$ID"
      ;;
    session/new)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"%s"}}}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      CFG_ID="$(extract_str "$line" "configId")"
      CFG_VAL="$(extract_str "$line" "value")"
      if [ "$CFG_ID" = "model" ] && [ "$CFG_VAL" = "gemini-4-carbon" ]; then
        printf '{{"jsonrpc":"2.0","id":%s,"error":{{"code":-32001,"message":"live switch unsupported"}}}}\n' "$ID"
      else
        if [ "$CFG_ID" = "model" ]; then MODEL="$CFG_VAL"; fi
        printf '{{"jsonrpc":"2.0","id":%s,"result":{{}}}}\n' "$ID"
      fi
      ;;
    session/prompt)
      case "$line" in
        *'SLEEP_IGNORE_CANCEL","type":"text"'*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"ignoring cancel"}}}}}}}}\n' "$SESSION_ID"
          sleep 30
          ;;
        *'MULTI_USAGE_NO_USED","type":"text"'*)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"usage_update","_meta":{{"antigravity":{{"turnUsage":{{"inputTokens":5000,"outputTokens":10,"cachedReadTokens":0,"thoughtTokens":0,"totalTokens":5010}}}}}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"usage_update","_meta":{{"antigravity":{{"turnUsage":{{"inputTokens":135000,"outputTokens":20,"cachedReadTokens":5000,"thoughtTokens":0,"totalTokens":135020}}}}}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"multi-usage ok"}}}}}}}}\n' "$SESSION_ID"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":135000,"outputTokens":20,"cachedReadTokens":5000,"thoughtTokens":0,"totalTokens":135020}}}}}}\n' "$ID"
          ;;
        *'PERM_BLOCKED","type":"text"'*)
          printf '{{"jsonrpc":"2.0","id":"pb-1","method":"session/request_permission","params":{{"sessionId":"%s","toolCall":{{"toolCallId":"tc-pb","name":"run_command","title":"Blocked command","args":{{"CommandLine":"sleep 1"}}}},"options":[{{"optionId":"allow","kind":"allow_once"}},{{"optionId":"deny","kind":"reject_once"}}]}}}}\n' "$SESSION_ID"
          IFS= read -r perm_resp
          printf '%s\n' "$perm_resp" >> "{stdin_log}"
          OUTCOME="$(extract_str "$perm_resp" "outcome")"
          if [ "$OUTCOME" = "cancelled" ]; then
            printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"cancelled"}}}}\n' "$ID"
          else
            printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"outcome=%s"}}}}}}}}\n' "$SESSION_ID" "$OUTCOME"
            printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn"}}}}\n' "$ID"
          fi
          ;;
        *)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"ok %s"}}}}}}}}\n' "$SESSION_ID" "$MODEL"
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":100,"outputTokens":5,"cachedReadTokens":0,"thoughtTokens":0,"totalTokens":105}}}}}}\n' "$ID"
          ;;
      esac
      ;;
  esac
done
"###,
                pid_log = pid_log.display(),
                args_log = args_log.display(),
                env_log = env_log.display(),
                stdin_log = stdin_log.display(),
            ),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = custom_script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = Arc::new(
            AgyStreamSession::new(cfg, clock, memory.clone())
                .with_http_mcp_settle_ms(0)
                .with_cancel_grace_timeout(Duration::from_millis(250)),
        );
        let opts = || StreamTurnOptions {
            cwd: Some(tmp.path().to_path_buf()),
            timeout_ms: Some(10_000),
            ..StreamTurnOptions::default()
        };

        // 1. Multi-step usage_update without `used` updates context_tokens to 140,000 (not stuck at 5,000).
        let stop0 = AtomicBool::new(false);
        let mu = session
            .send_turn("MULTI_USAGE_NO_USED", opts(), &stop0)
            .await
            .expect("multi usage");
        assert_eq!(mu.usage.context_tokens, 140_000);
        let pid1 = session.child_pid().expect("pid 1");

        // 2. Live set_model RPC error cleanly falls back to terminating warm child for respawn.
        session
            .set_model("gemini-4-carbon")
            .expect("set_model falls back cleanly");
        assert!(!session.is_warm());
        assert!(!process_is_running(pid1));
        session
            .set_model("gemini-4-hydrogen")
            .expect("back to hydrogen");

        // 3. SLEEP_IGNORE_CANCEL triggers hard-kill fallback after cancel grace timeout & persists cancelled memory.
        let stop_hard = Arc::new(AtomicBool::new(false));
        let trigger_hard = Arc::clone(&stop_hard);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            trigger_hard.store(true, Ordering::Relaxed);
        });
        let res_hard = session
            .send_turn("SLEEP_IGNORE_CANCEL", opts(), &stop_hard)
            .await;
        assert!(matches!(res_hard, Err(CopilotError::Cancelled(_))));
        assert!(!session.is_warm());

        // 4. Future drop/abort cleans up child process and clears SessionState.
        let stop_abort = AtomicBool::new(false);
        let _ = session
            .send_turn("warm before abort", opts(), &stop_abort)
            .await
            .expect("warm up");
        let pid_abort = session.child_pid().expect("pid before abort");
        let timed = tokio::time::timeout(
            Duration::from_millis(120),
            session.send_turn("SLEEP_IGNORE_CANCEL", opts(), &stop_abort),
        )
        .await;
        assert!(timed.is_err());
        assert!(!session.is_warm());
        assert_eq!(session.usage(), SessionUsage::default());
        assert!(!process_is_running(pid_abort));

        // 5. Stop flag tripping during a blocked PermissionPromptHandler cancels cleanly!
        let stop_perm = Arc::new(AtomicBool::new(false));
        let trigger_perm = Arc::clone(&stop_perm);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            trigger_perm.store(true, Ordering::Relaxed);
        });
        let blocking_handler: PermissionPromptHandler = Arc::new(|_req, handler_stop| {
            let start = Instant::now();
            while !handler_stop.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(2)
            {
                thread::sleep(Duration::from_millis(15));
            }
            PermissionDecision::Cancel
        });
        let perm_res = session
            .send_turn_with_permissions("PERM_BLOCKED", opts(), Some(blocking_handler), &stop_perm)
            .await;
        assert!(matches!(perm_res, Err(CopilotError::Cancelled(_))));

        // 6. Explicit PermissionDecision::Deny works cleanly.
        let stop_deny = AtomicBool::new(false);
        let deny_handler: PermissionPromptHandler =
            Arc::new(|_req, _stop| PermissionDecision::Deny);
        let denied = session
            .send_turn_with_permissions("PERM_BLOCKED", opts(), Some(deny_handler), &stop_deny)
            .await
            .expect("explicit deny completes turn");
        assert_eq!(denied.reply, "outcome=selected");
    }

    #[test]
    fn has_enabled_http_mcp_servers_handles_all_config_variants() {
        let tmp = TempDir::new().expect("tempdir");

        // 1. Missing file -> false.
        assert!(!has_enabled_http_mcp_servers(
            &tmp.path().join("missing.json")
        ));

        // 2. Malformed JSON -> false.
        let malformed = tmp.path().join("malformed.json");
        fs::write(&malformed, "{not valid json").unwrap();
        assert!(!has_enabled_http_mcp_servers(&malformed));

        // 3. Empty object / missing mcpServers -> false.
        let empty = tmp.path().join("empty.json");
        fs::write(&empty, "{}").unwrap();
        assert!(!has_enabled_http_mcp_servers(&empty));

        // 4. Stdio-only servers -> false.
        let stdio_only = tmp.path().join("stdio.json");
        fs::write(
            &stdio_only,
            r#"{"mcpServers":{"desktop":{"command":"desktop","args":["mcp"]}}}"#,
        )
        .unwrap();
        assert!(!has_enabled_http_mcp_servers(&stdio_only));

        // 5. Disabled HTTP server -> false.
        let disabled_http = tmp.path().join("disabled.json");
        fs::write(
            &disabled_http,
            r#"{"mcpServers":{"t3-code":{"url":"https://relay.example.com/mcp","disabled":true}}}"#,
        )
        .unwrap();
        assert!(!has_enabled_http_mcp_servers(&disabled_http));

        // 6. Non-HTTP or empty URL schemes -> false.
        let non_http = tmp.path().join("non-http.json");
        fs::write(
            &non_http,
            r#"{"mcpServers":{"a":{"url":""},"b":{"serverUrl":"ws://example.com/mcp"},"c":{"url":"https://"}}}"#,
        )
        .unwrap();
        assert!(!has_enabled_http_mcp_servers(&non_http));

        // 7. Enabled `url` with https:// -> true.
        let enabled_url = tmp.path().join("enabled-url.json");
        fs::write(
            &enabled_url,
            r#"{"mcpServers":{"desktop":{"command":"desktop"},"t3-code":{"url":"https://relay.example.com/mcp"}}}"#,
        )
        .unwrap();
        assert!(has_enabled_http_mcp_servers(&enabled_url));

        // 8. Enabled `serverUrl` with uppercase HTTP:// and disabled: false -> true.
        let enabled_server_url = tmp.path().join("enabled-server-url.json");
        fs::write(
            &enabled_server_url,
            r#"{"mcpServers":{"off":{"url":"https://off.example/mcp","disabled":true},"on":{"serverUrl":"HTTP://127.0.0.1:8080/mcp","disabled":false}}}"#,
        )
        .unwrap();
        assert!(has_enabled_http_mcp_servers(&enabled_server_url));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn prewarm_zero_token_idempotent_reused_by_turn1_and_survives_idle_timeout() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-prewarm.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mcp_cfg = tmp.path().join("mcp_config.json");
        fs::write(
            &mcp_cfg,
            r#"{"mcpServers":{"t3-code":{"url":"https://relay.example.com/mcp"}}}"#,
        )
        .unwrap();

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        cfg.idle_reset_secs = 60;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg.clone(), clock.clone(), memory.clone())
            .with_http_mcp_settle_ms(180)
            .with_mcp_config_path(&mcp_cfg);

        let stop = AtomicBool::new(false);
        session
            .prewarm(Some(tmp.path().to_path_buf()), &stop)
            .await
            .expect("prewarm succeeds");

        assert!(session.is_warm());
        assert!(session.needs_turn1_preamble());
        assert_eq!(session.usage(), SessionUsage::default());
        let pid1 = session.child_pid().expect("prewarmed child pid");

        // Verify strictly 0 tokens: initialize + session/new + set_config_option, ZERO session/prompt,
        // and DeskState / history.db untouched!
        let stdin_after_prewarm = fs::read_to_string(&stdin_log).expect("read stdin log");
        assert!(stdin_after_prewarm.contains(r#""method":"initialize""#));
        assert!(stdin_after_prewarm.contains(r#""method":"session/new""#));
        assert!(stdin_after_prewarm.contains(r#""method":"session/set_config_option""#));
        assert!(!stdin_after_prewarm.contains(r#""method":"session/prompt""#));
        assert!(!cfg.desk_state_path.exists());
        assert!(!cfg.history_db_path.exists());

        // Idempotent second prewarm call does not respawn or send any new RPCs.
        let stdin_len_before = stdin_after_prewarm.len();
        session
            .prewarm(Some(tmp.path().to_path_buf()), &stop)
            .await
            .expect("idempotent prewarm succeeds");
        assert_eq!(session.child_pid(), Some(pid1));
        assert_eq!(
            fs::read_to_string(&stdin_log).unwrap().len(),
            stdin_len_before
        );

        // Advance MockClock well past idle_reset_secs: 0-turn prewarmed session must NOT churn!
        clock.advance(chrono::Duration::seconds(3_600));

        // Wait past http_mcp_settle_ms (180ms) so Turn 1 pays 0ms settle delay.
        tokio::time::sleep(Duration::from_millis(210)).await;

        let events: Arc<Mutex<Vec<StreamTurnEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let events_cb = Arc::clone(&events);
        let turn1_start = Instant::now();
        let out1 = session
            .send_turn(
                "First turn after prewarm",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    on_event: Some(Arc::new(move |ev| {
                        events_cb.lock().unwrap().push(ev);
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 1 succeeds on prewarmed process");
        let turn1_elapsed = turn1_start.elapsed();
        assert!(!out1.session_restarted);
        assert_eq!(out1.spawn_ms, None);
        assert_eq!(session.child_pid(), Some(pid1));
        assert!(!session.needs_turn1_preamble());
        assert!(
            turn1_elapsed < Duration::from_secs(3),
            "prewarmed Turn 1 took unexpectedly long after settle window elapsed: {turn1_elapsed:?}"
        );
        {
            let recorded = events.lock().unwrap();
            assert!(
                !recorded.iter().any(
                    |e| matches!(e, StreamTurnEvent::Phase(p) if p.contains("Connecting MCP"))
                ),
                "no settle phase expected once prewarm window already elapsed"
            );
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, StreamTurnEvent::Init { .. })),
                "Turn 1 on prewarmed session should emit Init"
            );
        }
        // Verify Turn 1 delivered the `[copilot-session]` preamble.
        let stdin_after_t1 = fs::read_to_string(&stdin_log).unwrap();
        assert!(stdin_after_t1.contains("[copilot-session]"));

        // Now that turn_count == 1, advancing MockClock past idle_reset_secs DOES auto-reset!
        clock.advance(chrono::Duration::seconds(61));
        let out2 = session
            .send_turn(
                "Turn after idle timeout",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 2 auto-resets after idle timeout");
        assert!(out2.session_restarted);
        let pid2 = session.child_pid().expect("respawned pid");
        assert_ne!(pid1, pid2);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn prewarm_stop_cancels_cleanly_without_orphan_child() {
        let tmp = TempDir::new().expect("tempdir");
        let pid_log = tmp.path().join("slow-prewarm-pid.log");
        // Fake script that responds to `initialize` and then stalls on `session/new`.
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-slow-prewarm.sh",
            &format!(
                r###"#!/bin/sh
set -u
printf '%s\n' "$$" >> "{pid_log}"
extract_id() {{ printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'; }}
extract_str() {{ printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"; }}
while IFS= read -r line; do
  [ -z "$line" ] && continue
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}\n' "$ID"
      ;;
    session/new)
      sleep 30
      ;;
  esac
done
"###,
                pid_log = pid_log.display()
            ),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session =
            Arc::new(AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0));

        // 1. Pre-tripped stop returns Cancelled immediately without spawning.
        let pre_stopped = AtomicBool::new(true);
        let res0 = session
            .prewarm(Some(tmp.path().to_path_buf()), &pre_stopped)
            .await;
        assert!(matches!(res0, Err(CopilotError::Cancelled(_))));
        assert!(!pid_log.exists());

        // 2. Stop tripping mid-handshake aborts cleanly and kills child process.
        //    Wait deterministically until the fake script logs its PID before
        //    flipping `stop`, guaranteeing the child is mid-`session/new`.
        let stop = Arc::new(AtomicBool::new(false));
        let trigger = Arc::clone(&stop);
        let pid_log_watch = pid_log.clone();
        tokio::spawn(async move {
            let wait_deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < wait_deadline {
                if fs::read_to_string(&pid_log_watch)
                    .map(|s| !s.trim().is_empty())
                    .unwrap_or(false)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            trigger.store(true, Ordering::Release);
        });
        let started = Instant::now();
        let res = session.prewarm(Some(tmp.path().to_path_buf()), &stop).await;
        assert!(matches!(res, Err(CopilotError::Cancelled(_))));
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(!session.is_warm());

        let spawned_pid: u32 = fs::read_to_string(&pid_log)
            .expect("pid logged")
            .trim()
            .parse()
            .expect("numeric pid");
        assert!(
            !process_is_running(spawned_pid),
            "cancelled prewarm must not leave an orphan agy acp child"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn http_mcp_settle_waits_remaining_window_skips_when_disabled_and_aborts_on_stop() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-settle.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let http_mcp_cfg = tmp.path().join("http_mcp.json");
        fs::write(
            &http_mcp_cfg,
            r#"{"mcpServers":{"t3-code":{"url":"https://relay.example.com/mcp"}}}"#,
        )
        .unwrap();
        let stdio_mcp_cfg = tmp.path().join("stdio_mcp.json");
        fs::write(
            &stdio_mcp_cfg,
            r#"{"mcpServers":{"desktop":{"command":"desktop","args":["mcp"]}}}"#,
        )
        .unwrap();

        let clock = Arc::new(MockClock::new(sample_time()));
        let stop = AtomicBool::new(false);

        // 1. Cold Turn 1 with enabled HTTP MCP waits settle_ms and emits "Connecting MCP servers…",
        //    while Turn 2 has 0ms settle wait.
        let mut cfg1 = CopilotConfig::with_memory_dir(tmp.path().join("mem1"));
        cfg1.agy_bin = script.clone();
        // Explicitly allow the test HTTP MCP server so the settle test does not
        // depend on whether the host machine has `board host` installed.
        cfg1.allowed_mcp_servers = vec!["desktop".into(), "board".into(), "t3-code".into()];
        let mem1 = Arc::new(MemoryStore::new(cfg1.clone(), clock.clone()));
        let session1 = AgyStreamSession::new(cfg1, clock.clone(), mem1)
            .with_http_mcp_settle_ms(220)
            .with_mcp_config_path(&http_mcp_cfg);

        let phases_t1: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let phases_t1_cb = Arc::clone(&phases_t1);
        let t1_start = Instant::now();
        let out1 = session1
            .send_turn(
                "Cold turn 1 with HTTP MCP",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    on_event: Some(Arc::new(move |ev| {
                        if let StreamTurnEvent::Phase(p) = ev {
                            phases_t1_cb.lock().unwrap().push(p);
                        }
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("cold turn 1 succeeds");
        let t1_elapsed = t1_start.elapsed();
        assert!(out1.session_restarted);
        assert!(
            t1_elapsed >= Duration::from_millis(190),
            "expected cold Turn 1 to honor ~220ms settle window, elapsed={t1_elapsed:?}"
        );
        assert!(
            phases_t1
                .lock()
                .unwrap()
                .iter()
                .any(|p| p == "Connecting MCP servers…")
        );

        let phases_t2: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let phases_t2_cb = Arc::clone(&phases_t2);
        let t2_start = Instant::now();
        session1
            .send_turn(
                "Warm turn 2",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    on_event: Some(Arc::new(move |ev| {
                        if let StreamTurnEvent::Phase(p) = ev {
                            phases_t2_cb.lock().unwrap().push(p);
                        }
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 2 succeeds");
        let t2_elapsed = t2_start.elapsed();
        assert!(
            t2_elapsed < Duration::from_secs(3),
            "warm Turn 2 took unexpectedly long: {t2_elapsed:?}"
        );
        assert!(
            !phases_t2
                .lock()
                .unwrap()
                .iter()
                .any(|p| p.contains("Connecting MCP"))
        );

        // 2. Stdio-only MCP config skips settle wait completely (even with large settle_ms).
        let mut cfg2 = CopilotConfig::with_memory_dir(tmp.path().join("mem2"));
        cfg2.agy_bin = script.clone();
        let mem2 = Arc::new(MemoryStore::new(cfg2.clone(), clock.clone()));
        let session2 = AgyStreamSession::new(cfg2, clock.clone(), mem2)
            .with_http_mcp_settle_ms(3_000)
            .with_mcp_config_path(&stdio_mcp_cfg);
        let phases_stdio: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let phases_stdio_cb = Arc::clone(&phases_stdio);
        let stdio_start = Instant::now();
        session2
            .send_turn(
                "Cold turn with stdio-only MCP",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    on_event: Some(Arc::new(move |ev| {
                        if let StreamTurnEvent::Phase(p) = ev {
                            phases_stdio_cb.lock().unwrap().push(p);
                        }
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("stdio-only turn succeeds");
        let stdio_elapsed = stdio_start.elapsed();
        assert!(
            !phases_stdio
                .lock()
                .unwrap()
                .iter()
                .any(|p| p.contains("Connecting MCP")),
            "stdio-only MCP config must not enter HTTP MCP settle phase"
        );
        assert!(
            stdio_elapsed < Duration::from_millis(2_500),
            "stdio-only MCP config must not wait for 3000ms HTTP MCP settle (elapsed={stdio_elapsed:?})"
        );

        // 3. Stop tripping during settle wait cancels promptly and keeps the 0-turn warm child alive.
        //    Arm `cancel_stop` deterministically once the settle phase begins so we
        //    exercise the 25ms slice sleep loop and never race ACP startup.
        let mut cfg3 = CopilotConfig::with_memory_dir(tmp.path().join("mem3"));
        cfg3.agy_bin = script;
        cfg3.allowed_mcp_servers = vec!["desktop".into(), "board".into(), "t3-code".into()];
        let mem3 = Arc::new(MemoryStore::new(cfg3.clone(), clock.clone()));
        let session3 = Arc::new(
            AgyStreamSession::new(cfg3, clock, mem3)
                .with_http_mcp_settle_ms(3_000)
                .with_mcp_config_path(&http_mcp_cfg),
        );
        let cancel_stop = Arc::new(AtomicBool::new(false));
        let trigger = Arc::clone(&cancel_stop);
        let saw_settle_phase = Arc::new(AtomicBool::new(false));
        let saw_settle_cb = Arc::clone(&saw_settle_phase);
        let cancel_start = Instant::now();
        let cancelled = session3
            .send_turn(
                "Cancel during MCP settle",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    on_event: Some(Arc::new(move |ev| {
                        if matches!(ev, StreamTurnEvent::Phase(ref p) if p == "Connecting MCP servers…")
                        {
                            saw_settle_cb.store(true, Ordering::Release);
                            let t = Arc::clone(&trigger);
                            tokio::spawn(async move {
                                tokio::time::sleep(Duration::from_millis(40)).await;
                                t.store(true, Ordering::Release);
                            });
                        }
                    })),
                    ..StreamTurnOptions::default()
                },
                &cancel_stop,
            )
            .await;
        assert!(saw_settle_phase.load(Ordering::Acquire));
        assert!(matches!(cancelled, Err(CopilotError::Cancelled(_))));
        assert!(
            cancel_start.elapsed() < Duration::from_secs(1),
            "settle cancel must abort promptly in 25ms slices"
        );
        assert!(
            session3.is_warm(),
            "cancelling before session/prompt should preserve healthy 0-turn warm child"
        );
        assert!(session3.needs_turn1_preamble());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn prewarm_and_settle_review_regressions() {
        let tmp = TempDir::new().expect("tempdir");
        let dir_a = tmp.path().join("dir-a");
        let dir_b = tmp.path().join("dir-b");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();

        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let fast_script = write_executable_script(
            tmp.path(),
            "fake-agy-reg.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let clock = Arc::new(MockClock::new(sample_time()));
        let stop = AtomicBool::new(false);

        // 1. Prewarm in dir_a, then send_turn with explicit cwd = dir_b -> respawns for dir_b.
        let mut cfg1 = CopilotConfig::with_memory_dir(tmp.path().join("mem1"));
        cfg1.agy_bin = fast_script.clone();
        cfg1.idle_reset_secs = 60;
        let mem1 = Arc::new(MemoryStore::new(cfg1.clone(), clock.clone()));
        let session1 = AgyStreamSession::new(cfg1, clock.clone(), mem1).with_http_mcp_settle_ms(0);
        session1
            .prewarm(Some(dir_a.clone()), &stop)
            .await
            .expect("prewarm in dir_a");
        let pid_a = session1.child_pid().expect("pid in dir_a");
        let out_b = session1
            .send_turn(
                "Run in dir_b",
                StreamTurnOptions {
                    cwd: Some(dir_b.clone()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 1 in dir_b succeeds");
        assert!(
            out_b.session_restarted,
            "mismatched explicit opts.cwd must respawn 0-turn prewarmed process"
        );
        let pid_b = session1.child_pid().expect("pid in dir_b");
        assert_ne!(pid_a, pid_b);

        // 2. In-band cancelled Turn 1 (turn_count == 0, preamble_sent == true) MUST still idle-reset
        //    once idle_reset_secs elapses.
        let mut cfg2 = CopilotConfig::with_memory_dir(tmp.path().join("mem2"));
        cfg2.agy_bin = fast_script.clone();
        cfg2.idle_reset_secs = 60;
        let mem2 = Arc::new(MemoryStore::new(cfg2.clone(), clock.clone()));
        let session2 =
            Arc::new(AgyStreamSession::new(cfg2, clock.clone(), mem2).with_http_mcp_settle_ms(0));
        let cancel_t1 = Arc::new(AtomicBool::new(false));
        let trigger_t1 = Arc::clone(&cancel_t1);
        let cancel_res = session2
            .send_turn(
                "WAIT_CANCEL first turn",
                StreamTurnOptions {
                    cwd: Some(dir_a.clone()),
                    timeout_ms: Some(10_000),
                    on_event: Some(Arc::new(move |ev| {
                        if matches!(ev, StreamTurnEvent::TextDelta(_)) {
                            trigger_t1.store(true, Ordering::Release);
                        }
                    })),
                    ..StreamTurnOptions::default()
                },
                &cancel_t1,
            )
            .await;
        assert!(matches!(cancel_res, Err(CopilotError::Cancelled(_))));
        assert_eq!(session2.usage().turn_count, 0);
        assert!(!session2.needs_turn1_preamble());
        let pid_cancelled_t1 = session2.child_pid().expect("preserved warm pid");

        // Clear desk_state.json so the fresh Turn 1 preamble's Recent Actions
        // snippet does not contain the fake script's `WAIT_CANCEL` sentinel.
        let _ = fs::remove_file(&session2.config().desk_state_path);

        clock.advance(chrono::Duration::seconds(61));
        let after_idle = session2
            .send_turn(
                "Fresh turn after cancelled Turn 1 idle expiry",
                StreamTurnOptions {
                    cwd: Some(dir_a.clone()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn after idle expiry succeeds");
        assert!(
            after_idle.session_restarted,
            "cancelled Turn 1 with sent preamble must still honor idle_reset_secs"
        );
        assert_ne!(session2.child_pid(), Some(pid_cancelled_t1));

        // 3. Overflow-safe settle wait with u64::MAX does not panic and respects opts.timeout_ms.
        let http_mcp_cfg = tmp.path().join("http_mcp_overflow.json");
        fs::write(
            &http_mcp_cfg,
            r#"{"mcpServers":{"t3-code":{"url":"https://relay.example.com/mcp"}}}"#,
        )
        .unwrap();
        let mut cfg3 = CopilotConfig::with_memory_dir(tmp.path().join("mem3"));
        cfg3.agy_bin = fast_script;
        // Explicitly allow the test HTTP MCP server regardless of host `board host` state.
        cfg3.allowed_mcp_servers = vec!["desktop".into(), "board".into(), "t3-code".into()];
        let mem3 = Arc::new(MemoryStore::new(cfg3.clone(), clock.clone()));
        let session3 = AgyStreamSession::new(cfg3, clock.clone(), mem3)
            .with_http_mcp_settle_ms(u64::MAX)
            .with_mcp_config_path(&http_mcp_cfg);
        let overflow_res = session3
            .send_turn(
                "Overflow test",
                StreamTurnOptions {
                    cwd: Some(dir_a.clone()),
                    timeout_ms: Some(250),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await;
        assert!(matches!(overflow_res, Err(CopilotError::Llm(msg)) if msg.contains("timed out")));

        // 4. send_turn waiting on turn_lock held by a stalled prewarm aborts promptly on stop or timeout.
        let slow_pid_log = tmp.path().join("slow-lock-pid.log");
        let slow_script = write_executable_script(
            tmp.path(),
            "fake-agy-slow-lock.sh",
            &format!(
                r###"#!/bin/sh
set -u
printf '%s\n' "$$" >> "{pid_log}"
extract_id() {{ printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'; }}
extract_str() {{ printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"; }}
while IFS= read -r line; do
  [ -z "$line" ] && continue
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}\n' "$ID"
      ;;
    session/new)
      sleep 30
      ;;
  esac
done
"###,
                pid_log = slow_pid_log.display()
            ),
        );
        let mut cfg4 = CopilotConfig::with_memory_dir(tmp.path().join("mem4"));
        cfg4.agy_bin = slow_script;
        let mem4 = Arc::new(MemoryStore::new(cfg4.clone(), clock.clone()));
        let session4 =
            Arc::new(AgyStreamSession::new(cfg4, clock, mem4).with_http_mcp_settle_ms(0));

        let prewarm_stop = Arc::new(AtomicBool::new(false));
        let s4_prewarm = Arc::clone(&session4);
        let ps_clone = Arc::clone(&prewarm_stop);
        let dir_prewarm = dir_a.clone();
        let prewarm_handle = tokio::spawn(async move {
            let _ = s4_prewarm.prewarm(Some(dir_prewarm), &ps_clone).await;
        });

        // Wait until stalled prewarm holds turn_lock and spawned its child.
        let wait_dl = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_dl {
            if fs::read_to_string(&slow_pid_log)
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // 4a. send_turn respects short timeout_ms while waiting on turn_lock.
        let t_timeout_start = Instant::now();
        let res_timeout = session4
            .send_turn(
                "Timeout behind prewarm",
                StreamTurnOptions {
                    cwd: Some(dir_a.clone()),
                    timeout_ms: Some(150),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await;
        assert!(matches!(res_timeout, Err(CopilotError::Llm(msg)) if msg.contains("session lock")));
        assert!(t_timeout_start.elapsed() < Duration::from_secs(1));

        // 4b. send_turn respects stop flag while waiting on turn_lock.
        let turn_stop = Arc::new(AtomicBool::new(false));
        let turn_stop_bg = Arc::clone(&turn_stop);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            turn_stop_bg.store(true, Ordering::Release);
        });
        let t_cancel_start = Instant::now();
        let res_cancel = session4
            .send_turn(
                "Cancel behind prewarm",
                StreamTurnOptions {
                    cwd: Some(dir_a),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &turn_stop,
            )
            .await;
        assert!(matches!(res_cancel, Err(CopilotError::Cancelled(_))));
        assert!(t_cancel_start.elapsed() < Duration::from_secs(1));

        prewarm_stop.store(true, Ordering::Release);
        let _ = prewarm_handle.await;
    }

    #[test]
    fn t3_thread_launch_json_string_output_merges_input_title_and_caches_projects() {
        let mcp_tid = "mcp:7cf0a061-1111-2222-3333-444444444444";
        let launch_raw_output = json!({
            "output": format!(
                r#"{{"threadId":"{mcp_tid}","link":"t3-thread://{mcp_tid}","projectId":"proj-desk","runId":"run-1","status":"preparing"}}"#
            )
        });
        let project_list_output = json!({
            "output": r#"{"projects":[{"id":"proj-desk","name":"agent-desktop","environment":{"id":"env-local","name":"Local"}},{"projectId":"proj-board","name":"agent-board"}]}"#
        });

        let tools = vec![
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_project_list",
                    "Arguments": { "limit": 20 }
                })],
                outputs: vec![project_list_output],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![
                    json!({}),
                    json!({
                        "ServerName": "t3-code",
                        "ToolName": "t3_thread_launch",
                        "Arguments": {
                            "projectId": "proj-desk",
                            "title": "Fix HUD auto-registration",
                            "message": "Implement fixes",
                            "environmentId": "environment-local"
                        }
                    }),
                ],
                outputs: vec![launch_raw_output],
            },
        ];

        let ptrs = extract_memory_pointers(&tools, "Launch copilot fix", "Started thread.");
        assert_eq!(ptrs.thread_id.as_deref(), Some(mcp_tid));
        assert_eq!(ptrs.observed_threads.len(), 1);
        assert_eq!(ptrs.observed_threads[0].thread_id, mcp_tid);
        assert_eq!(
            ptrs.observed_threads[0].status.as_deref(),
            Some("preparing")
        );
        assert_eq!(
            ptrs.observed_threads[0].topic.as_deref(),
            Some("Fix HUD auto-registration")
        );
        assert_eq!(
            ptrs.observed_threads[0].project.as_deref(),
            Some("proj-desk")
        );
        assert_eq!(ptrs.observed_threads[0].host.as_deref(), Some("local"));

        // Project list cached cleanly without polluting with nested `environment` objects.
        assert_eq!(
            ptrs.observed_projects
                .get("agent-desktop")
                .map(String::as_str),
            Some("proj-desk")
        );
        assert_eq!(
            ptrs.observed_projects
                .get("agent-board")
                .map(String::as_str),
            Some("proj-board")
        );
        assert!(!ptrs.observed_projects.contains_key("Local"));

        // `t3-thread://mcp:<uuid>` URI and plain text extraction preserve full `mcp:<uuid>`.
        assert_eq!(
            extract_t3_thread_uri(&format!("See t3-thread://{mcp_tid} now")),
            Some(mcp_tid.to_string())
        );
        assert_eq!(
            extract_t3_thread_id_from_text(&format!("Launched {mcp_tid}.")),
            Some(mcp_tid.to_string())
        );

        // `is_actively_running_t3_status` includes preparing/starting/queued alongside running states.
        for active in [
            "preparing",
            "starting",
            "queued",
            "running",
            "working",
            "in_progress",
            "PREPARING",
        ] {
            assert!(
                is_actively_running_t3_status(active),
                "expected active status: {active}"
            );
        }
        for inactive in [
            "completed",
            "done",
            "idle",
            "failed",
            "archived",
            "cancelled",
        ] {
            assert!(
                !is_actively_running_t3_status(inactive),
                "expected non-active status: {inactive}"
            );
        }

        // Bounded JSON string recursion: > 4 layers of escaping stops cleanly without panicking.
        let mut deeply_encoded =
            r#"{"threadId":"mcp:99999999-1111-2222-3333-444444444444","status":"preparing"}"#
                .to_string();
        for _ in 0..5 {
            deeply_encoded = serde_json::to_string(&deeply_encoded).expect("encode layer");
        }
        let deep_tools = vec![ToolInvocationRecord {
            name: "mcp_t3-code_t3_thread_read".into(),
            inputs: vec![],
            outputs: vec![Value::String(deeply_encoded)],
        }];
        let deep_ptrs = extract_memory_pointers(&deep_tools, "deep", "done");
        assert!(
            deep_ptrs.observed_threads.is_empty(),
            "recursion beyond MAX_JSON_STRING_PARSE_DEPTH must stop cleanly"
        );

        // Later tool output updates status on the same thread (e.g. preparing -> completed),
        // and snake_case `work_state` is recognized alongside `status`/`workState`.
        let status_transition_tools = vec![
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_thread_launch",
                    "Arguments": { "projectId": "proj-desk", "title": "Quick run" }
                })],
                outputs: vec![json!({
                    "output": format!(r#"{{"threadId":"{mcp_tid}","work_state":"preparing"}}"#)
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_thread_read",
                    "Arguments": { "threadId": mcp_tid }
                })],
                outputs: vec![json!({
                    "output": format!(r#"{{"threadId":"{mcp_tid}","work_state":"completed"}}"#)
                })],
            },
        ];
        let trans_ptrs = extract_memory_pointers(&status_transition_tools, "run", "done");
        assert_eq!(trans_ptrs.observed_threads.len(), 1);
        assert_eq!(
            trans_ptrs.observed_threads[0].status.as_deref(),
            Some("completed"),
            "later tool output must overwrite earlier preparing status"
        );
        assert_eq!(
            trans_ptrs.observed_threads[0].topic.as_deref(),
            Some("Quick run")
        );

        // Same-named projects across local and remote linked T3 environments do not collide.
        let multi_env_projects = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_project_list",
                "Arguments": { "limit": 20 }
            })],
            outputs: vec![json!({
                "output": r#"{"projects":[{"id":"proj-local","name":"agent-desktop","environment":{"id":"environment-local","name":"Local"}},{"id":"proj-air","name":"agent-desktop","environment":{"id":"env-air-1","name":"Air"}}]}"#
            })],
        }];
        let multi_ptrs = extract_memory_pointers(&multi_env_projects, "projects", "done");
        assert_eq!(
            multi_ptrs
                .observed_projects
                .get("agent-desktop")
                .map(String::as_str),
            Some("proj-local")
        );
        assert_eq!(
            multi_ptrs
                .observed_projects
                .get("agent-desktop@Air")
                .map(String::as_str),
            Some("proj-air")
        );
    }

    #[test]
    fn classify_execution_rung_read_only_and_mcp_schemas_not_cli() {
        let tmp = TempDir::new().expect("tempdir");
        let mem_dir = tmp.path().join("copilot-mem");
        fs::create_dir_all(&mem_dir).expect("create mem dir");

        // Reading t3-code MCP schema -> AsyncAgent (NOT Cli).
        assert_eq!(
            classify_execution_rung(
                &[
                    ToolInvocationRecord {
                        name: "read_file".into(),
                        inputs: vec![json!({
                            "Path": "/Users/alice/.gemini/antigravity-cli/mcp/t3-code/t3_thread_update.json"
                        })],
                        outputs: vec![],
                    },
                    ToolInvocationRecord {
                        name: "read_file".into(),
                        inputs: vec![json!({
                            "Path": "/Users/alice/.gemini/antigravity-cli/mcp/t3-code/t3_thread_configure.json"
                        })],
                        outputs: vec![],
                    },
                ],
                &mem_dir
            ),
            ExecutionRung::AsyncAgent
        );

        // Reading desktop MCP schema -> BackgroundAx (NOT Cli).
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "read_file".into(),
                    inputs: vec![json!({
                        "Path": "/Users/alice/.gemini/antigravity-cli/mcp/desktop/snapshot.json"
                    })],
                    outputs: vec![],
                }],
                &mem_dir
            ),
            ExecutionRung::BackgroundAx
        );

        // Pure read-only file/search tools outside memory_dir -> DirectReply (NOT Cli).
        for tool in [
            ToolInvocationRecord {
                name: "read_file".into(),
                inputs: vec![json!({
                    "Path": "/Users/alice/.gemini/antigravity-cli/mcp/board/task_list.json"
                })],
                outputs: vec![],
            },
            ToolInvocationRecord {
                name: "grep_search".into(),
                inputs: vec![
                    json!({ "SearchPath": "/tmp/steps/43/output.txt", "Query": "agent-desktop" }),
                ],
                outputs: vec![],
            },
            ToolInvocationRecord {
                name: "find_by_name".into(),
                inputs: vec![json!({ "SearchDirectory": "/tmp/repo", "Pattern": "*.rs" })],
                outputs: vec![],
            },
            ToolInvocationRecord {
                name: "list_dir".into(),
                inputs: vec![json!({ "DirectoryPath": "/tmp/repo" })],
                outputs: vec![],
            },
        ] {
            assert_eq!(
                classify_execution_rung(&[tool], &mem_dir),
                ExecutionRung::DirectReply
            );
        }

        // Reading inside memory_dir -> Memory.
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "read_file".into(),
                    inputs: vec![json!({ "Path": mem_dir.join("profile.md").to_string_lossy() })],
                    outputs: vec![],
                }],
                &mem_dir
            ),
            ExecutionRung::Memory
        );

        // Actual shell run_command remains Cli.
        assert_eq!(
            classify_execution_rung(
                &[ToolInvocationRecord {
                    name: "run_command".into(),
                    inputs: vec![json!({ "CommandLine": "git status -sb" })],
                    outputs: vec![],
                }],
                &mem_dir
            ),
            ExecutionRung::Cli
        );
    }

    #[test]
    fn schedule_is_never_auto_allowed_and_preamble_covers_efficiency_and_reset_hints() {
        let tmp = TempDir::new().expect("tempdir");
        let mem_dir = tmp.path().join("copilot-mem");
        fs::create_dir_all(&mem_dir).expect("create mem dir");

        // `schedule` is NEVER auto-allowed silently (even with unsafe_skip_permissions or case variations).
        assert!(!is_auto_allowed_permission(
            "schedule", None, &mem_dir, false
        ));
        assert!(!is_auto_allowed_permission(
            "schedule", None, &mem_dir, true
        ));
        assert!(!is_auto_allowed_permission(
            "SCHEDULE", None, &mem_dir, false
        ));
        assert!(!is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&json!({"ServerName": "t3-code", "ToolName": "schedule"})),
            &mem_dir,
            false
        ));
        assert!(!is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&json!({"ServerName": "t3-code", "ToolName": "schedule"})),
            &mem_dir,
            true
        ));

        let cfg = CopilotConfig::with_memory_dir(&mem_dir);
        let bundle = MemoryBundle {
            profile: String::new(),
            playbooks: vec![],
            desk_state: DeskState {
                known_projects: BTreeMap::from([
                    ("agent-board".into(), "proj-board".into()),
                    ("agent-desktop".into(), "proj-desk".into()),
                ]),
                ..DeskState::default()
            },
        };
        let preamble = build_turn1_preamble(&bundle, &cfg, None);
        assert!(preamble.contains("NEVER call blocking `schedule` timers"));
        assert!(preamble.contains("steps/*/output.txt"));
        assert!(preamble.contains("grep_search"));
        assert!(preamble.contains("python3"));
        assert!(preamble.contains("t3_thread_list(allProjects: true)"));
        assert!(preamble.contains("task_note{id,text,kind?}"));
        assert!(
            preamble.contains("task_add{title,body?,board?,priority?:\"p1\"|\"p2\"|\"p3\",auto?}")
        );
        assert!(preamble.contains(
            "t3_thread_launch{projectId?,title,message?,workspaceStrategy?:{\"type\":\"worktree\"|\"root\"},notifyOnCompletion?}"
        ));
        assert!(preamble.contains(
            "t3_thread_organize{threadId,action:\"settle\"|\"unsettle\"|\"pin\"|\"unpin\",environmentId?}"
        ));
        assert!(preamble.contains("pull_request_list"));
        assert!(preamble.contains("pull_request_read"));
        assert!(!preamble.contains("notify_on_settle:true"));
        assert!(preamble.contains("Reset Session"));
        assert!(
            preamble.contains("Known Projects: agent-board=proj-board, agent-desktop=proj-desk")
        );
    }

    #[test]
    fn build_copilot_board_agent_sanitizes_hostname_and_falls_back_cleanly() {
        assert_eq!(
            build_copilot_board_agent(Some("Workstation-Pro.local")),
            "antigravity:copilot-workstation-pro"
        );
        assert_eq!(
            build_copilot_board_agent(Some("Workstation-Pro.Local")),
            "antigravity:copilot-workstation-pro"
        );
        assert_eq!(
            build_copilot_board_agent(Some("  Dev_Box 01.LOCAL  ")),
            "antigravity:copilot-dev-box-01"
        );
        assert_eq!(
            build_copilot_board_agent(Some("   ")),
            "antigravity:copilot-local"
        );
        assert_eq!(
            build_copilot_board_agent(Some("!!!.local")),
            "antigravity:copilot-local"
        );
        assert_eq!(build_copilot_board_agent(None), "antigravity:copilot-local");

        let long_host = format!("{}-host.local", "a".repeat(80));
        let agent = build_copilot_board_agent(Some(&long_host));
        assert!(agent.starts_with("antigravity:copilot-"));
        assert!(agent.len() <= "antigravity:copilot-".len() + 64);
        assert!(!agent.ends_with('-'));
    }

    #[test]
    fn copilot_mcp_is_auto_allowed_and_preamble_hides_archived_threads() {
        let tmp = TempDir::new().unwrap();
        let mem = tmp.path();

        assert!(is_auto_allowed_permission(
            "mcp_copilot_notify",
            None,
            mem,
            false
        ));
        assert!(is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&json!({ "ServerName": "copilot", "ToolName": "reminder" })),
            mem,
            false
        ));
        assert!(is_auto_allowed_permission(
            "list_resources",
            Some(&json!({ "ServerName": "copilot" })),
            mem,
            false
        ));

        let cfg = CopilotConfig::with_memory_dir(mem);
        let now = sample_time();
        let bundle = MemoryBundle {
            profile: String::new(),
            playbooks: Vec::new(),
            desk_state: crate::types::DeskState {
                active_threads: vec![
                    TrackedThread {
                        thread_id: "t3-visible".into(),
                        host: "local".into(),
                        environment_id: None,
                        project: "agent-desktop".into(),
                        topic: "Active work".into(),
                        status: "running".into(),
                        updated_at: now,
                        pinned: true,
                        archived: false,
                        notify_on_settle: true,
                        wake_prompt: Some("Summarize".into()),
                    },
                    TrackedThread {
                        thread_id: "t3-hidden".into(),
                        host: "local".into(),
                        environment_id: None,
                        project: "agent-desktop".into(),
                        topic: "Archived work".into(),
                        status: "completed".into(),
                        updated_at: now,
                        pinned: false,
                        archived: true,
                        notify_on_settle: false,
                        wake_prompt: None,
                    },
                ],
                ..Default::default()
            },
        };
        let preamble = build_turn1_preamble_at(&bundle, &cfg, None, now);
        assert!(preamble.contains("t3-visible [running] [pinned] [wake]"));
        assert!(!preamble.contains("t3-hidden"));
        assert!(preamble.contains("history_search"));
        assert!(preamble.contains("set_clipboard"));
    }

    #[test]
    fn t3_read_search_missing_status_and_subagent_never_pollute_active_threads() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory.clone());

        // 1. t3_thread_search / t3_thread_list / t3_thread_read lacking `status` MUST NOT
        //    default to "running" or auto-register into `active_threads`; subagents ignored too.
        let search_records = vec![
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_thread_search",
                    "Arguments": {"query": "copilot", "limit": 5}
                })],
                outputs: vec![json!({
                    "output": r#"{"results":[
                        {"threadId":"t3-hist-1","title":"Completed audit"},
                        {"threadId":"thread:subagent:abc-123","title":"Child worker","status":"running"}
                    ]}"#
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_thread_read",
                    "Arguments": {"threadId": "bba91964-cf07-4808-aa97-6d6323e7a2a0", "limit": 6}
                })],
                outputs: vec![json!({
                    "output": r#"{"threadId":"bba91964-cf07-4808-aa97-6d6323e7a2a0","title":"Old review"}"#
                })],
            },
        ];
        session.record_turn_memory(
            "local",
            Some("Terminal"),
            None,
            "gemini-4-hydrogen",
            "search old threads",
            &search_records,
            TurnOutcomeStatus::Ok,
            "Found historical threads.",
        );

        let ds = memory.load_desk_state().expect("load desk state");
        assert!(
            ds.active_threads.is_empty(),
            "read/search tools omitting status and subagent IDs must not populate active_threads: {:?}",
            ds.active_threads
        );
        assert_eq!(
            ds.last_thread_id.as_deref(),
            Some("bba91964-cf07-4808-aa97-6d6323e7a2a0"),
            "last_thread_id should track the targeted t3_thread_read thread over earlier search listings"
        );

        // 2. Mutating t3_thread_send / t3_thread_launch lacking `status` DOES infer `"running"`.
        let send_records = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_thread_send",
                "Arguments": {
                    "threadId": "mcp:11111111-2222-3333-4444-555555555555",
                    "message": "Continue fix"
                }
            })],
            outputs: vec![json!({"output": r#"{"ok":true}"#})],
        }];
        session.record_turn_memory(
            "local",
            Some("Terminal"),
            None,
            "gemini-4-hydrogen",
            "send follow-up",
            &send_records,
            TurnOutcomeStatus::Ok,
            "Sent.",
        );
        let ds2 = memory.load_desk_state().expect("load desk state 2");
        assert_eq!(ds2.active_threads.len(), 1);
        assert_eq!(
            ds2.active_threads[0].thread_id,
            "mcp:11111111-2222-3333-4444-555555555555"
        );
        assert_eq!(ds2.active_threads[0].status, "running");
    }

    #[test]
    fn spilled_t3_project_list_populates_known_projects_and_rejects_arbitrary_paths() {
        let tmp = TempDir::new().expect("tempdir in std::env::temp_dir");
        let spilled_ok = tmp.path().join("steps").join("12").join("output.txt");
        fs::create_dir_all(spilled_ok.parent().unwrap()).expect("mkdir steps");
        fs::write(
            &spilled_ok,
            r#"{"projects":[
                {"id":"proj-desk","name":"agent-desktop"},
                {"id":"proj-board","name":"agent-board","environment":{"id":"env-air","name":"air"}}
            ]}"#,
        )
        .expect("write spilled project list");

        // Also test truncated JSON (>128 KiB style) fallback.
        let spilled_trunc = tmp.path().join("steps").join("13").join("output.txt");
        fs::create_dir_all(spilled_trunc.parent().unwrap()).expect("mkdir steps 13");
        fs::write(
            &spilled_trunc,
            r#"{"projects":[{"id":"proj-trunc","name":"truncated-repo"},{"id":"proj-cut","name":"incomp"#,
        )
        .expect("write truncated spilled project list");

        // Spilled t3_thread_search containing a project object + historical thread must
        // populate projects ONLY and NEVER inject threads into observed_threads.
        let spilled_search = tmp.path().join("steps").join("14").join("output.txt");
        fs::create_dir_all(spilled_search.parent().unwrap()).expect("mkdir steps 14");
        fs::write(
            &spilled_search,
            r#"{"results":[{"threadId":"t3-from-spill","title":"Should not watch","status":"running","projectId":"proj-search","projectName":"search-repo"}]}"#,
        )
        .expect("write spilled search");

        let records = vec![
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_project_list",
                    "Arguments": {"limit": 20}
                })],
                outputs: vec![json!({
                    "output": format!(
                        "The output was large and was saved to: file://{}",
                        spilled_ok.display()
                    )
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_project_list",
                    "Arguments": {"limit": 20}
                })],
                outputs: vec![json!({
                    "output": format!("saved to: {}", spilled_trunc.display())
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_thread_search",
                    "Arguments": {"query": "old", "limit": 5}
                })],
                outputs: vec![json!({
                    "output": format!(
                        "The output was large and was saved to: file://{}",
                        spilled_search.display()
                    )
                })],
            },
            // Arbitrary path outside ~/.gemini and temp_dir must be ignored.
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_project_list",
                    "Arguments": {"limit": 20}
                })],
                outputs: vec![json!({
                    "output": "saved to: file:///etc/hosts"
                })],
            },
            // Path traversal must be rejected.
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_project_list",
                    "Arguments": {"limit": 20}
                })],
                outputs: vec![json!({
                    "output": format!("saved to: file://{}/../etc/passwd", tmp.path().display())
                })],
            },
        ];

        let ptrs = extract_memory_pointers(&records, "list projects", "Done.");
        assert_eq!(
            ptrs.observed_projects
                .get("agent-desktop")
                .map(String::as_str),
            Some("proj-desk")
        );
        assert_eq!(
            ptrs.observed_projects
                .get("agent-board@air")
                .map(String::as_str),
            Some("proj-board")
        );
        assert_eq!(
            ptrs.observed_projects
                .get("truncated-repo")
                .map(String::as_str),
            Some("proj-trunc")
        );
        assert_eq!(
            ptrs.observed_projects
                .get("search-repo")
                .map(String::as_str),
            Some("proj-search")
        );
        assert!(
            ptrs.observed_threads.is_empty(),
            "spilled search outputs must NOT inject threads into observed_threads: {:?}",
            ptrs.observed_threads
        );
        assert!(read_bounded_spilled_t3_output(Path::new("/etc/hosts")).is_none());
    }

    #[test]
    fn pr_url_does_not_leak_from_desk_state_last_pr_into_unrelated_episodes() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock.clone(), memory.clone());

        // Turn 1 mentions a PR URL -> persisted on episode #1 AND in DeskState::last_pr.
        session.record_turn_memory(
            "local",
            Some("Terminal"),
            None,
            "gemini-4-hydrogen",
            "Check PR",
            &[],
            TurnOutcomeStatus::Ok,
            "Opened https://github.com/example/agent-desktop/pull/71",
        );

        clock.advance(ChronoDuration::seconds(30));

        // Turn 2 is completely unrelated -> DeskState::last_pr stays transient,
        // but episode #2 MUST have `pr_url == None`.
        session.record_turn_memory(
            "local",
            Some("Keynote"),
            None,
            "gemini-4-hydrogen",
            "Next slide please",
            &[],
            TurnOutcomeStatus::Ok,
            "Advanced to slide 4.",
        );

        let ds = memory.load_desk_state().expect("load desk state");
        assert_eq!(
            ds.last_pr.as_deref(),
            Some("https://github.com/example/agent-desktop/pull/71")
        );

        let eps = memory
            .recent_episodes(None, 10)
            .expect("list recent episodes");
        assert_eq!(eps.len(), 2);
        assert_eq!(
            eps[0].pr_url.as_deref(),
            Some("https://github.com/example/agent-desktop/pull/71")
        );
        assert_eq!(
            eps[1].pr_url, None,
            "unrelated Turn 2 episode must not inherit stale DeskState::last_pr"
        );
    }

    #[test]
    fn working_context_preamble_cheat_sheet_pruning_and_extra_add_dirs() {
        let tmp = TempDir::new().expect("tempdir");
        let mem_dir = tmp.path().join("mem");
        let repo_a = tmp.path().join("repo-a");
        let repo_b = tmp.path().join("repo-b");
        let missing = tmp.path().join("does-not-exist");
        fs::create_dir_all(&mem_dir).unwrap();
        fs::create_dir_all(&repo_a).unwrap();
        fs::create_dir_all(&repo_b).unwrap();

        // 1. extra_add_dirs: deduplicates against memory_dir & duplicates, skips missing dirs.
        let args = build_agy_acp_args_with_extra_dirs(
            false,
            Some(&mem_dir),
            &[
                mem_dir.clone(),
                repo_a.clone(),
                missing.clone(),
                repo_a.clone(),
                repo_b.clone(),
            ],
        );
        let arg_strs: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            arg_strs,
            vec![
                "acp",
                "--stdio",
                "--add-dir",
                mem_dir.to_str().unwrap(),
                "--add-dir",
                repo_a.to_str().unwrap(),
                "--add-dir",
                repo_b.to_str().unwrap(),
            ]
        );

        // 2. Preamble includes expanded MCP signatures, keyboard/AX slide rule, memory recent hint,
        //    compact Working Context line, and prunes bloated/subagent/expired active_threads.
        let now = sample_time();
        let cfg = CopilotConfig::with_memory_dir(&mem_dir);
        let mut bloated_threads = vec![
            TrackedThread {
                thread_id: "thread:subagent:bad".into(),
                host: "local".into(),
                environment_id: None,
                project: "p".into(),
                topic: "subagent".into(),
                status: "running".into(),
                updated_at: now,
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            },
            TrackedThread {
                thread_id: "t3-old-done".into(),
                host: "local".into(),
                environment_id: None,
                project: "p".into(),
                topic: "expired done".into(),
                status: "completed".into(),
                updated_at: now - ChronoDuration::seconds(601),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            },
            TrackedThread {
                thread_id: "t3-active-live".into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "still running".into(),
                status: "running".into(),
                updated_at: now - ChronoDuration::seconds(5),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            },
        ];
        for i in 0..10 {
            bloated_threads.push(TrackedThread {
                thread_id: format!("t3-recent-done-{i}"),
                host: "local".into(),
                environment_id: None,
                project: "p".into(),
                topic: format!("done {i}"),
                status: "completed".into(),
                updated_at: now - ChronoDuration::seconds(10 + i),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            });
        }
        let bundle = MemoryBundle {
            profile: String::new(),
            playbooks: vec![],
            desk_state: DeskState {
                active_threads: bloated_threads,
                recent_files: vec![
                    "/Users/alice/talks/speaking-script.md".into(),
                    "/Users/alice/.gemini/antigravity-cli/mcp/t3-code/t3_thread_read.json".into(),
                    "/tmp/steps/9/output.txt".into(),
                    "/Users/alice/repo/README.md".into(),
                ],
                last_thread_id: Some("t3-active-live".into()),
                ..DeskState::default()
            },
        };

        let preamble = build_turn1_preamble_at(&bundle, &cfg, None, now);
        assert!(preamble.contains("t3_project_list{limit:20}"));
        assert!(
            preamble
                .contains("t3_thread_read{threadId,limit:6,maxCharsPerItem:1500,environmentId?}")
        );
        assert!(preamble.contains("t3_thread_send{threadId,message,environmentId?}"));
        assert!(preamble.contains("t3_thread_search{query,limit:5,environmentId?}"));
        assert!(preamble.contains("t3_thread_list{projectId?,environmentId?}"));
        assert!(preamble.contains("t3_thread_organize{threadId,action:\"settle\"|\"unsettle\"|\"pin\"|\"unpin\",environmentId?}"));
        assert!(preamble.contains("list_windows{include_displays:false}"));
        assert!(preamble.contains(
            "screenshot{target:{\"kind\":\"window\",\"window_id\":N}|{\"kind\":\"display\"},format?,focus_mode?}"
        ));
        assert!(preamble.contains("priority?:\"p1\"|\"p2\"|\"p3\""));
        assert!(preamble.contains("20k+ tokens"));
        assert!(!preamble.contains("notify_on_settle:true"));
        assert!(
            preamble.contains("prefer `key` (`Right`/`Left`/`PageDown`) or background AX (`@eN`)")
        );
        assert!(preamble.contains("desktop copilot memory recent"));
        assert!(preamble.contains(
            "Working Context: last_thread=t3-active-live | recent_files=/Users/alice/talks/speaking-script.md, /Users/alice/repo/README.md"
        ));
        assert!(!preamble.contains("thread:subagent:bad"));
        assert!(!preamble.contains("t3-old-done"));
        assert!(preamble.contains("t3-active-live"));
        // Pruned to at most MAX_ACTIVE_THREADS (8) entries.
        let tracked_lines = preamble.lines().filter(|l| l.starts_with("- t3-")).count();
        assert_eq!(tracked_lines, crate::types::MAX_ACTIVE_THREADS);
    }

    #[test]
    fn diff_review_regressions_spilled_trailing_prose_non_step_files_truncated_sibling_last_thread_and_expired_terminal()
     {
        let tmp = TempDir::new().expect("tempdir");

        // 1. Spilled path with trailing prose `(142 KB)` parses cleanly; non-step temp files are rejected.
        let spilled_prose = tmp.path().join("steps").join("21").join("output.txt");
        fs::create_dir_all(spilled_prose.parent().unwrap()).unwrap();
        fs::write(
            &spilled_prose,
            r#"{"environment":{"id":"env-pro","name":"pro"},"projects":[{"id":"proj-real","name":"real-repo"},{"id":"proj-cut","name":"incomp"#,
        )
        .unwrap();

        let non_step_file = tmp.path().join("untrusted-foo.json");
        fs::write(
            &non_step_file,
            r#"{"projects":[{"id":"proj-evil","name":"evil-repo"}]}"#,
        )
        .unwrap();

        let records = vec![
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_project_list",
                    "Arguments": {"limit": 20}
                })],
                outputs: vec![json!({
                    "output": format!(
                        "The output was large and was saved to: file://{} (142 KB). Use read_file.",
                        spilled_prose.display()
                    )
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_thread_search",
                    "Arguments": {"query": "old", "limit": 5}
                })],
                outputs: vec![json!({
                    "output": format!(
                        "saved to: file://{}",
                        non_step_file.display()
                    )
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_thread_search",
                    "Arguments": {"query": "old", "limit": 5}
                })],
                outputs: vec![json!({
                    "output": r#"{"results":[{"threadId":"t3-old-1","title":"Old 1"},{"threadId":"t3-old-2","title":"Old 2"}]}"#
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "t3-code",
                    "ToolName": "t3_thread_send",
                    "Arguments": {"threadId": "t3-new-99", "message": "go"}
                })],
                outputs: vec![json!({"output": r#"{"ok":true}"#})],
            },
        ];

        let ptrs = extract_memory_pointers(&records, "search then send", "Done.");
        assert_eq!(
            ptrs.observed_projects.get("real-repo").map(String::as_str),
            Some("proj-real"),
            "trailing prose `(142 KB)` must not prevent spilled path extraction"
        );
        assert!(
            !ptrs.observed_projects.contains_key("pro"),
            "sibling metadata object before `projects` array must not be misclassified as project"
        );
        assert!(
            !ptrs.observed_projects.contains_key("evil-repo"),
            "non-steps/*/output.txt file under temp_dir must be rejected"
        );
        assert_eq!(
            ptrs.thread_id.as_deref(),
            Some("t3-new-99"),
            "mutating t3_thread_send must win over earlier t3_thread_search listing for last_thread_id"
        );

        // 2. Reading/searching an expired terminal thread must NOT resurrect it or refresh updated_at.
        let cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock.clone(), memory.clone());

        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-done-old".into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "finished work".into(),
                status: "completed".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();

        // Advance past 10-minute terminal retention without writing desk_state yet.
        clock.advance(ChronoDuration::seconds(650));

        let read_expired = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_thread_read",
                "Arguments": {"threadId": "t3-done-old", "limit": 6}
            })],
            outputs: vec![json!({
                "output": r#"{"threadId":"t3-done-old","title":"finished work"}"#
            })],
        }];
        session.record_turn_memory(
            "local",
            Some("Terminal"),
            None,
            "gemini-4-hydrogen",
            "check old thread",
            &read_expired,
            TurnOutcomeStatus::Ok,
            "Read old thread.",
        );

        let ds = memory.load_desk_state().unwrap();
        assert!(
            ds.active_threads.is_empty(),
            "reading an expired terminal thread must prune it rather than resurrecting it: {:?}",
            ds.active_threads
        );
        assert_eq!(ds.last_thread_id.as_deref(), Some("t3-done-old"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dual_track_voice_mode_splits_spoken_and_display_cleanly_over_acp() {
        // Verify context header voice flag with and without focused window.
        assert_eq!(
            build_desktop_context_header_with_voice("local", None, None, None, false),
            None
        );
        assert_eq!(
            build_desktop_context_header_with_voice("local", None, None, None, true).as_deref(),
            Some("[desktop-context] host=local voice=on")
        );
        assert_eq!(
            build_desktop_context_header_with_voice(
                "local",
                Some("Safari"),
                Some("Docs"),
                Some(42),
                true
            )
            .as_deref(),
            Some(r#"[desktop-context] host=local app=Safari w=42 window="Docs" voice=on"#)
        );

        let tmp = TempDir::new().expect("tempdir");
        let stdin_log = tmp.path().join("dual_stdin.log");
        let script_body = format!(
            r#"#!/bin/sh
STDIN_LOG="{stdin_log}"
while IFS= read -r line; do
  printf '%s\n' "$line" >> "$STDIN_LOG"
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentInfo":{{"name":"fake-agy","version":"1.0"}}}}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"sess-dual-1","configOptions":[]}}}}\n' "$id"
      ;;
    *'"method":"session/set_config_option"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{}}}}\n' "$id"
      ;;
    *'"method":"session/prompt"'*)
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"sess-dual-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"<spo"}}}}}}}}\n'
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"sess-dual-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"ken>PR 78 merged cleanly.</spo"}}}}}}}}\n'
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"sess-dual-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"ken>\\n\\n**PR #78 merged**\\n- Updated `crates/desktop-copilot/src/tts/worker.rs`"}}}}}}}}\n'
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn"}}}}\n' "$id"
      ;;
  esac
done
"#,
            stdin_log = stdin_log.display()
        );
        let script = write_executable_script(tmp.path(), "fake-agy-dual.sh", &script_body);

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory.clone()).with_http_mcp_settle_ms(0);
        let stop = AtomicBool::new(false);

        // Turn 1: voice_mode = true (Summary) -> injects voice=on, emits SpokenDelta/SpokenDone + clean TextDelta.
        let events: Arc<Mutex<Vec<StreamTurnEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let ev_cb = Arc::clone(&events);
        let out1 = session
            .send_turn(
                "What happened to PR 78?",
                StreamTurnOptions {
                    host: Some("local".into()),
                    cwd: Some(tmp.path().to_path_buf()),
                    voice_mode: true,
                    on_event: Some(Arc::new(move |ev| {
                        ev_cb.lock().expect("lock").push(ev);
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 1 succeeds");

        assert_eq!(
            out1.reply,
            "**PR #78 merged**\n- Updated `crates/desktop-copilot/src/tts/worker.rs`"
        );
        assert_eq!(out1.spoken_reply.as_deref(), Some("PR 78 merged cleanly."));
        assert!(!out1.reply.contains("<spoken>"));

        let captured = events.lock().expect("lock").clone();
        let spoken_joined: String = captured
            .iter()
            .filter_map(|e| match e {
                StreamTurnEvent::SpokenDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let display_joined: String = captured
            .iter()
            .filter_map(|e| match e {
                StreamTurnEvent::TextDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(spoken_joined, "PR 78 merged cleanly.");
        assert_eq!(
            display_joined,
            "**PR #78 merged**\n- Updated `crates/desktop-copilot/src/tts/worker.rs`"
        );
        assert!(
            captured
                .iter()
                .any(|e| matches!(e, StreamTurnEvent::SpokenDone)),
            "closing </spoken> must emit StreamTurnEvent::SpokenDone"
        );

        let sent = fs::read_to_string(&stdin_log).expect("read stdin log");
        assert!(sent.contains("voice=on"));
        assert!(sent.contains("<spoken>...</spoken>"));

        // Verify history.db stores clean display text without raw <spoken> tags.
        let recent = memory.recent_episodes(None, 5).expect("list episodes");
        assert_eq!(recent.len(), 1);
        assert!(!recent[0].summary.contains("<spoken>"));

        // Turn 2: voice_mode = false -> omits voice=on, emits no SpokenDelta, still strips stray <spoken>.
        let events2: Arc<Mutex<Vec<StreamTurnEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let ev2_cb = Arc::clone(&events2);
        let out2 = session
            .send_turn(
                "Check again muted",
                StreamTurnOptions {
                    host: Some("local".into()),
                    cwd: Some(tmp.path().to_path_buf()),
                    voice_mode: false,
                    on_event: Some(Arc::new(move |ev| {
                        ev2_cb.lock().expect("lock").push(ev);
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 2 succeeds");

        assert_eq!(
            out2.reply,
            "**PR #78 merged**\n- Updated `crates/desktop-copilot/src/tts/worker.rs`"
        );
        assert_eq!(out2.spoken_reply, None);
        assert!(!events2.lock().expect("lock").iter().any(|e| matches!(
            e,
            StreamTurnEvent::SpokenDelta(_) | StreamTurnEvent::SpokenDone
        )));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn acp_pre_tool_spoken_ack_streams_before_tool_done_and_stays_out_of_history() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let stdin_log = tmp.path().join("acp-ack-stdin.log");
        let script_body = format!(
            r#"#!/bin/sh
set -eu
LOG="{stdin_log}"
while IFS= read -r line; do
  printf '%s\n' "$line" >> "$LOG"
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1}}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"sess-ack-1","models":{{"currentModelId":"gemini-4-hydrogen"}}}}}}\n' "$id"
      ;;
    *'"method":"session/set_config_option"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{}}}}\n' "$id"
      ;;
    *'"method":"session/prompt"'*)
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"sess-ack-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"<spoken>Checking Air now.</spoken>"}}}}}}}}\n'
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"sess-ack-1","update":{{"sessionUpdate":"tool_call","toolCallId":"call-1","name":"run_command","status":"running","args":{{"CommandLine":"ssh air uptime"}}}}}}}}\n'
      sleep 0.15
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"sess-ack-1","update":{{"sessionUpdate":"tool_call_update","toolCallId":"call-1","name":"run_command","status":"completed"}}}}}}\n'
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"sess-ack-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"<spoken>Air is online.</spoken>\\n\\n**Air**: online (v0.4.12)"}}}}}}}}\n'
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn"}}}}\n' "$id"
      ;;
  esac
done
"#,
            stdin_log = stdin_log.display()
        );
        let script = write_executable_script(tmp.path(), "fake-agy-ack.sh", &script_body);

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session =
            AgyStreamSession::new(cfg.clone(), clock, memory.clone()).with_http_mcp_settle_ms(0);
        let stop = AtomicBool::new(false);

        let events: Arc<Mutex<Vec<StreamTurnEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let ev_cb = Arc::clone(&events);
        let out = session
            .send_turn(
                "Check Air status",
                StreamTurnOptions {
                    host: Some("local".into()),
                    cwd: Some(tmp.path().to_path_buf()),
                    voice_mode: true,
                    on_event: Some(Arc::new(move |ev| {
                        ev_cb.lock().expect("lock").push(ev);
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn succeeds");

        assert_eq!(out.reply, "**Air**: online (v0.4.12)");
        assert_eq!(out.spoken_reply.as_deref(), Some("Air is online."));
        assert!(!out.reply.contains("Checking Air now."));

        let captured = events.lock().expect("lock").clone();
        let idx_ack_delta = captured
            .iter()
            .position(|e| matches!(e, StreamTurnEvent::SpokenDelta(s) if s == "Checking Air now."))
            .expect("pre-tool SpokenDelta");
        let idx_ack_done = captured
            .iter()
            .position(|e| matches!(e, StreamTurnEvent::SpokenDone))
            .expect("pre-tool SpokenDone");
        let idx_spoken_ack = captured
            .iter()
            .position(|e| matches!(e, StreamTurnEvent::SpokenAck(s) if s == "Checking Air now."))
            .expect("SpokenAck at tool boundary");
        let idx_tool_start = captured
            .iter()
            .position(
                |e| matches!(e, StreamTurnEvent::ToolStart { name, .. } if name == "run_command"),
            )
            .expect("ToolStart");
        let idx_tool_done = captured
            .iter()
            .position(
                |e| matches!(e, StreamTurnEvent::ToolDone { name, .. } if name == "run_command"),
            )
            .expect("ToolDone");
        let idx_supersede = captured
            .iter()
            .position(|e| matches!(e, StreamTurnEvent::SpokenSupersede))
            .expect("SpokenSupersede before post-tool answer");
        let idx_final_delta = captured
            .iter()
            .position(|e| matches!(e, StreamTurnEvent::SpokenDelta(s) if s == "Air is online."))
            .expect("post-tool SpokenDelta");

        assert!(idx_ack_delta < idx_ack_done);
        assert!(idx_ack_done < idx_spoken_ack);
        assert!(idx_spoken_ack < idx_tool_start);
        assert!(idx_tool_start < idx_tool_done);
        assert!(idx_tool_done < idx_supersede);
        assert!(idx_supersede < idx_final_delta);

        // Verify history.db stores only the clean post-tool display reply.
        let recent = memory.recent_episodes(None, 5).expect("list episodes");
        assert_eq!(recent.len(), 1);
        assert!(!recent[0].summary.contains("Checking Air now."));
        assert!(!recent[0].summary.contains("<spoken>"));

        // Verify preamble includes pre-tool ack guidance in Auto mode and omits it in Off mode.
        let bundle = MemoryBundle::default();
        let preamble_auto = build_turn1_preamble_at(&bundle, &cfg, None, sample_time());
        assert!(preamble_auto.contains("Before calling a tool that may take noticeable time"));

        let mut cfg_off = cfg.clone();
        cfg_off.tts.ack_mode = TtsAckMode::Off;
        let preamble_off = build_turn1_preamble_at(&bundle, &cfg_off, None, sample_time());
        assert!(!preamble_off.contains("Before calling a tool that may take noticeable time"));

        // Verify per-turn `StreamTurnOptions::ack_mode` override takes effect on Turn 1 preamble.
        let stdin_log_override = tmp.path().join("acp-ack-override-stdin.log");
        let override_script_body = script_body.replace(
            &stdin_log.display().to_string(),
            &stdin_log_override.display().to_string(),
        );
        let override_script = write_executable_script(
            tmp.path(),
            "fake-agy-ack-override.sh",
            &override_script_body,
        );
        let mut cfg_override = cfg;
        cfg_override.agy_bin = override_script;
        cfg_override.tts.ack_mode = TtsAckMode::Auto;
        let override_clock = Arc::new(MockClock::new(sample_time()));
        let override_memory = Arc::new(MemoryStore::new(
            cfg_override.clone(),
            override_clock.clone(),
        ));
        let override_session = AgyStreamSession::new(cfg_override, override_clock, override_memory)
            .with_http_mcp_settle_ms(0);
        let _ = override_session
            .send_turn(
                "Check with ack_mode override off",
                StreamTurnOptions {
                    host: Some("local".into()),
                    cwd: Some(tmp.path().to_path_buf()),
                    voice_mode: true,
                    ack_mode: Some(TtsAckMode::Off),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("override turn succeeds");
        let sent_override =
            fs::read_to_string(&stdin_log_override).expect("read override stdin log");
        assert!(
            !sent_override.contains("Before calling a tool that may take noticeable time"),
            "StreamTurnOptions::ack_mode = Some(Off) must suppress pre-tool ack guidance in Turn 1 preamble"
        );
    }

    #[test]
    fn fleet_handoff_delta_bounds_and_t3_environment_id_resolution_work() {
        let now = sample_time();
        let eps: Vec<EpisodicRecord> = (1..=8)
            .map(|i| EpisodicRecord {
                id: i,
                uid: Some(format!("ep-{i}")),
                timestamp: now + ChronoDuration::minutes(i),
                app: Some("Terminal".into()),
                host: "mac-b".into(),
                summary: format!("Completed fleet step {i} {}", "x".repeat(160)),
                thread_id: Some(format!("t3-{i}")),
                pr_url: None,
                board_id: None,
                hub_seq: Some(i),
            })
            .collect();

        let handoff = build_fleet_handoff_block(&eps).expect("handoff block");
        assert!(handoff.contains("## Recent Fleet Context (other hosts)"));
        assert!(handoff.len() <= crate::types::MAX_FLEET_DELTA_CHARS);
        assert!(
            handoff
                .lines()
                .filter(|l| l.starts_with("- [mac-b]"))
                .count()
                <= crate::types::MAX_FLEET_DELTA_EPISODES
        );

        let delta = build_fleet_delta_header(&eps).expect("delta header");
        assert!(delta.starts_with("[fleet-delta]"));
        assert!(delta.len() <= crate::types::MAX_FLEET_DELTA_CHARS);
        assert!(
            delta.lines().filter(|l| l.starts_with("- [mac-b]")).count()
                <= crate::types::MAX_FLEET_DELTA_EPISODES
        );

        // Remote environmentId UUID is preserved on TrackedThread and mapped via fleet_meta!
        let tmp = TempDir::new().unwrap();
        let mut cfg = CopilotConfig::with_memory_dir(tmp.path());
        cfg.hub.host_alias = Some("mac-a".into());
        cfg.fleet_meta.insert(
            "mac-b".into(),
            crate::types::FleetHostMeta {
                hostname: Some("Workstation-B".into()),
                t3_environment_id: Some("env-uuid-9999".into()),
                board_device: Some("mac-b-runner".into()),
                capabilities: vec!["always-on".into()],
            },
        );
        let clock = Arc::new(MockClock::new(now));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory.clone());

        let records = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_thread_launch",
                "Arguments": {
                    "environmentId": "env-uuid-9999",
                    "title": "Remote build"
                }
            })],
            outputs: vec![json!({
                "output": r#"{"threadId":"t3-remote-1","environmentId":"env-uuid-9999","title":"Remote build","status":"running"}"#
            })],
        }];
        session.record_turn_memory(
            "local",
            Some("Terminal"),
            None,
            "gemini-4-hydrogen",
            "launch remote build",
            &records,
            TurnOutcomeStatus::Ok,
            "Launched on mac-b.",
        );

        let ds = memory.load_desk_state().unwrap();
        assert_eq!(ds.active_threads.len(), 1);
        assert_eq!(ds.active_threads[0].host, "mac-b");
        assert_eq!(
            ds.active_threads[0].environment_id.as_deref(),
            Some("env-uuid-9999")
        );
    }

    #[test]
    fn remote_environment_id_persists_on_send_and_read_and_send_preserves_clean_topic() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg.clone(), clock.clone(), memory.clone());

        // 1. Pre-seed an existing tracked thread with a clean topic.
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-existing-local".into(),
                host: "local".into(),
                project: "agent-desktop".into(),
                topic: "Fix HUD focus restore".into(),
                status: "waiting".into(),
                updated_at: sample_time(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
                environment_id: None,
            })
            .unwrap();

        // Sending to the existing tracked thread with a long messy user prompt must NOT overwrite topic.
        let send_existing = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_thread_send",
                "Arguments": {
                    "threadId": "t3-existing-local",
                    "environmentId": "environment-local",
                    "message": "Rebase onto main and re-run clippy"
                }
            })],
            outputs: vec![json!({"output": r#"{"ok":true}"#})],
        }];
        session.record_turn_memory(
            "local",
            None,
            None,
            "gemini-4-hydrogen",
            "Hey can you tell that thread to rebase onto main, fix all clippy warnings, and check CI?",
            &send_existing,
            TurnOutcomeStatus::Ok,
            "Sent follow-up.",
        );
        let ds1 = memory.load_desk_state().unwrap();
        let existing = ds1
            .active_threads
            .iter()
            .find(|t| t.thread_id == "t3-existing-local")
            .unwrap();
        assert_eq!(existing.topic, "Fix HUD focus restore");
        assert_eq!(existing.status, "running");
        assert_eq!(existing.environment_id, None);

        // 2. Sending to an UNTRACKED remote thread with remote `environmentId` and no server title:
        //    must persist `environment_id` and use a clean short fallback instead of raw user prompt.
        let remote_tid = "mcp:12345678-aaaa-bbbb-cccc-ddddeeeeffff";
        let send_remote = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_thread_send",
                "Arguments": {
                    "threadId": remote_tid,
                    "environmentId": "env-remote-peer-42",
                    "message": "Check build logs"
                }
            })],
            outputs: vec![json!({"output": r#"{"ok":true}"#})],
        }];
        let messy_prompt = "Could you please ping the remote thread on peer to check build logs, rerun tests, and also summarize?";
        session.record_turn_memory(
            "local",
            None,
            None,
            "gemini-4-hydrogen",
            messy_prompt,
            &send_remote,
            TurnOutcomeStatus::Ok,
            "Pinged remote thread.",
        );
        let ds2 = memory.load_desk_state().unwrap();
        let remote_entry = ds2
            .active_threads
            .iter()
            .find(|t| t.thread_id == remote_tid)
            .expect("remote thread persisted");
        assert_eq!(
            remote_entry.environment_id.as_deref(),
            Some("env-remote-peer-42")
        );
        assert_eq!(remote_entry.host, "local");
        assert_eq!(remote_entry.topic, "thread 12345678");
        assert!(!remote_entry.topic.contains("Could you please"));

        // 3. Reading a remote thread where `environmentId` is in inputs (not echoed in output)
        //    persists `environment_id` and upgrades fallback topic to the real server title.
        let read_remote = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_thread_read",
                "Arguments": {
                    "threadId": remote_tid,
                    "environmentId": "env-remote-peer-42",
                    "limit": 6
                }
            })],
            outputs: vec![json!({
                "output": serde_json::to_string(&json!({
                    "threadId": remote_tid,
                    "title": "Remote CI investigation",
                    "projectName": "agent-desktop",
                    "status": "running"
                }))
                .unwrap()
            })],
        }];
        session.record_turn_memory(
            "local",
            None,
            None,
            "gemini-4-hydrogen",
            "Check status of remote thread",
            &read_remote,
            TurnOutcomeStatus::Ok,
            "Still running.",
        );
        let ds3 = memory.load_desk_state().unwrap();
        let remote_after_read = ds3
            .active_threads
            .iter()
            .find(|t| t.thread_id == remote_tid)
            .unwrap();
        assert_eq!(
            remote_after_read.environment_id.as_deref(),
            Some("env-remote-peer-42")
        );
        assert_eq!(remote_after_read.topic, "Remote CI investigation");
        assert_eq!(remote_after_read.project, "agent-desktop");

        // Turn 1 preamble includes `[env=env-remote-peer-42]` tag for remote thread lookup.
        let bundle = MemoryBundle {
            desk_state: ds3,
            ..MemoryBundle::default()
        };
        let preamble = build_turn1_preamble_at(&bundle, &cfg, None, sample_time());
        assert!(preamble.contains("[env=env-remote-peer-42]"));

        // 4. Explicit `environment-local` in output must override a remote `environmentId`
        //    in tool inputs (never backfilled as remote).
        let mixed_env_tool = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_thread_list",
                "Arguments": {
                    "environmentId": "env-remote-peer-42"
                }
            })],
            outputs: vec![json!([
                {
                    "threadId": "t3-explicit-local",
                    "environmentId": "environment-local",
                    "title": "Local thread",
                    "status": "running"
                },
                {
                    "threadId": "t3-inherited-remote",
                    "title": "Inherited remote thread",
                    "status": "running"
                }
            ])],
        }];
        let mixed_ptrs = extract_memory_pointers(&mixed_env_tool, "list threads", "listed");
        let explicit_local = mixed_ptrs
            .observed_threads
            .iter()
            .find(|t| t.thread_id == "t3-explicit-local")
            .expect("explicit local thread");
        assert_eq!(
            explicit_local.environment_id, None,
            "explicit environment-local in output must not be overwritten by remote input hint"
        );
        let inherited_remote = mixed_ptrs
            .observed_threads
            .iter()
            .find(|t| t.thread_id == "t3-inherited-remote")
            .expect("inherited remote thread");
        assert_eq!(
            inherited_remote.environment_id.as_deref(),
            Some("env-remote-peer-42")
        );

        // 5. Re-observing an unchanged `waiting` thread via t3_thread_read must preserve updated_at.
        let wait_t0 = clock.now();
        memory
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-wait-keep-ts".into(),
                host: "local".into(),
                project: "agent-desktop".into(),
                topic: "Waiting job".into(),
                status: "waiting".into(),
                updated_at: wait_t0,
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
                environment_id: None,
            })
            .unwrap();
        clock.advance(ChronoDuration::hours(2));
        let read_waiting = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "t3-code",
                "ToolName": "t3_thread_read",
                "Arguments": {"threadId": "t3-wait-keep-ts"}
            })],
            outputs: vec![json!({
                "output": r#"{"threadId":"t3-wait-keep-ts","title":"Waiting job","status":"waiting"}"#
            })],
        }];
        session.record_turn_memory(
            "local",
            None,
            None,
            "gemini-4-hydrogen",
            "Check waiting job",
            &read_waiting,
            TurnOutcomeStatus::Ok,
            "Still waiting.",
        );
        let ds_wait = memory.load_desk_state().unwrap();
        let wait_entry = ds_wait
            .active_threads
            .iter()
            .find(|t| t.thread_id == "t3-wait-keep-ts")
            .expect("waiting thread present");
        assert_eq!(
            wait_entry.updated_at, wait_t0,
            "unchanged waiting read must preserve original updated_at for 24h stale TTL"
        );
    }

    #[test]
    fn build_agy_acp_args_includes_parent_agent_desktop_dir_only_for_standard_layout() {
        let tmp = TempDir::new().expect("tempdir");
        let config_dir = tmp.path().join("agent-desktop");
        let mem_dir = config_dir.join("copilot");
        let extra_repo = tmp.path().join("repo");
        fs::create_dir_all(&mem_dir).unwrap();
        fs::create_dir_all(&extra_repo).unwrap();

        assert_eq!(
            infer_agent_desktop_config_dir(&mem_dir),
            Some(config_dir.as_path())
        );

        // Standard .../agent-desktop/copilot layout adds parent agent-desktop + copilot
        // and deduplicates config_dir/memory_dir if repeated in extra_add_dirs.
        let args: Vec<String> = build_agy_acp_args_with_extra_dirs(
            false,
            Some(&mem_dir),
            &[config_dir.clone(), mem_dir.clone(), extra_repo.clone()],
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            args,
            vec![
                "acp",
                "--stdio",
                "--add-dir",
                config_dir.to_str().unwrap(),
                "--add-dir",
                mem_dir.to_str().unwrap(),
                "--add-dir",
                extra_repo.to_str().unwrap(),
            ]
        );

        // Custom temp layout ending in /copilot whose parent is NOT `agent-desktop`
        // must NOT expose the temp parent directory.
        let isolated_copilot = tmp.path().join("copilot");
        fs::create_dir_all(&isolated_copilot).unwrap();
        assert_eq!(infer_agent_desktop_config_dir(&isolated_copilot), None);
        let isolated_args: Vec<String> = build_agy_acp_args(false, Some(&isolated_copilot))
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            isolated_args,
            vec![
                "acp",
                "--stdio",
                "--add-dir",
                isolated_copilot.to_str().unwrap(),
            ]
        );
    }

    #[test]
    fn real_acp_quoted_mcp_names_content_spill_and_t3_project_list_shape() {
        let tmp = TempDir::new().expect("tempdir");
        let mem_dir = tmp.path().join("mem");
        fs::create_dir_all(&mem_dir).unwrap();

        // 1. JSON-quoted ServerName / ToolName unwrap cleanly for routing & permission policy.
        let quoted_args = json!({
            "ServerName": "\"t3-code\"",
            "ToolName": "\"t3_project_list\"",
            "Arguments": "{\"limit\":20}"
        });
        assert_eq!(
            extract_mcp_server_name(Some(&quoted_args)).as_deref(),
            Some("t3-code")
        );
        assert_eq!(
            extract_mcp_tool_name(Some(&quoted_args)).as_deref(),
            Some("t3_project_list")
        );
        assert!(is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&quoted_args),
            &mem_dir,
            false
        ));
        // Blocking `schedule` must still be denied even when JSON-quoted.
        let quoted_schedule = json!({
            "ServerName": "\"t3-code\"",
            "ToolName": "\"schedule\""
        });
        assert!(!is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&quoted_schedule),
            &mem_dir,
            true
        ));

        // 2. collect_non_empty_tool_outputs keeps both wrapper rawOutput and content spill notice
        //    without short-circuiting and without duplicate pushes.
        let mut outputs = Vec::new();
        let update_frame = json!({
            "rawOutput": {"status": "spilled"},
            "output": "",
            "content": [{
                "type": "content",
                "content": {
                    "type": "text",
                    "text": "The output was large and was saved to: file:///tmp/steps/19/output.txt"
                }
            }]
        });
        collect_non_empty_tool_outputs(&update_frame, &mut outputs);
        collect_non_empty_tool_outputs(&update_frame, &mut outputs);
        assert_eq!(
            outputs.len(),
            2,
            "must capture both rawOutput and content once"
        );

        // 3. Real t3_project_list JSON shape (title, workspaceRoot, repositoryIdentity) +
        //    null/empty name fallback to displayName + ordinary quoted titles preserved +
        //    double-quoted JSON Arguments + remote environmentId.
        assert_eq!(
            unwrap_json_quoted_str("\"alpha\" vs \"beta\""),
            "\"alpha\" vs \"beta\"",
            "ordinary text starting and ending with quotes must not be mangled"
        );

        let spilled = tmp.path().join("steps").join("19").join("output.txt");
        fs::create_dir_all(spilled.parent().unwrap()).unwrap();
        fs::write(
            &spilled,
            r#"{
                "projects": [
                    {
                        "id": "proj-real-1",
                        "name": null,
                        "title": "agent-desktop",
                        "workspaceRoot": "/Users/dev/Code/agent-desktop",
                        "repositoryIdentity": {
                            "name": "agent-desktop",
                            "displayName": "example/agent-desktop"
                        }
                    },
                    {
                        "id": "proj-real-2",
                        "workspaceRoot": "/Users/dev/Code/other-dir",
                        "repositoryIdentity": {
                            "name": "",
                            "displayName": "example/repo-from-display"
                        }
                    }
                ]
            }"#,
        )
        .unwrap();

        let double_quoted_args = serde_json::to_string(
            &r#"{"threadId":"t3-double-quoted","projectId":"proj-dq","projectName":"dq-repo"}"#,
        )
        .unwrap();

        let records = vec![
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "\"t3-code\"",
                    "ToolName": "\"t3_project_list\"",
                    "Arguments": "{\"limit\":20}"
                })],
                outputs: vec![
                    json!({"status": "spilled"}),
                    json!([{
                        "type": "content",
                        "content": {
                            "type": "text",
                            "text": format!("The output was large and was saved to: file://{}", spilled.display())
                        }
                    }]),
                ],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "\"t3-code\"",
                    "ToolName": "\"t3_project_list\"",
                    "Arguments": "{\"limit\":20,\"environmentId\":\"env-remote-mac\"}"
                })],
                outputs: vec![json!([{
                    "type": "text",
                    "text": format!("The output was large and was saved to: file://{}", spilled.display())
                }])],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "\"t3-code\"",
                    "ToolName": "\"t3_thread_send\"",
                    "Arguments": double_quoted_args
                })],
                outputs: vec![],
            },
        ];
        let ptrs = extract_memory_pointers(&records, "list projects", "Done.");
        assert_eq!(
            ptrs.observed_projects
                .get("agent-desktop")
                .map(String::as_str),
            Some("proj-real-1")
        );
        assert_eq!(
            ptrs.observed_projects
                .get("example/repo-from-display")
                .map(String::as_str),
            Some("proj-real-2")
        );
        assert_eq!(
            ptrs.observed_projects
                .get("agent-desktop@env-remote-mac")
                .map(String::as_str),
            Some("proj-real-1")
        );
        assert_eq!(
            ptrs.observed_projects.get("dq-repo").map(String::as_str),
            Some("proj-dq")
        );
        assert_eq!(ptrs.thread_id.as_deref(), Some("t3-double-quoted"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn acp_stream_captures_content_spill_alongside_wrapper_raw_output_and_quoted_tool_name() {
        let tmp = TempDir::new().expect("tempdir");
        let mem_dir = tmp.path().join("mem");
        let spilled = tmp.path().join("steps").join("27").join("output.txt");
        fs::create_dir_all(spilled.parent().unwrap()).unwrap();
        fs::write(
            &spilled,
            r#"{"projects":[{"id":"proj-live-1","title":"agent-desktop","workspaceRoot":"/Users/dev/Code/agent-desktop","repositoryIdentity":{"name":"agent-desktop","displayName":"example/agent-desktop"}}]}"#,
        )
        .unwrap();

        let script_body = format!(
            r###"#!/bin/sh
set -u
SESSION_ID="acp-spill-$$"
extract_id() {{
  printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'
}}
extract_str() {{
  printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"
}}
while IFS= read -r line; do
  [ -z "$line" ] && continue
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}\n' "$ID"
      ;;
    session/new)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"%s"}}}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{}}}}\n' "$ID"
      ;;
    session/prompt)
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call","toolCallId":"tc-proj","name":"call_mcp_tool","status":"in_progress","rawInput":{{"ServerName":"\\"t3-code\\"","ToolName":"\\"t3_project_list\\"","Arguments":"{{\\"limit\\":20}}"}}}}}}}}\n' "$SESSION_ID"
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"tool_call_update","toolCallId":"tc-proj","name":"call_mcp_tool","status":"completed","rawOutput":{{"wrapped":true}},"content":[{{"type":"content","content":{{"type":"text","text":"The output was large and was saved to: file://{spilled}"}}}}]}}}}}}\n' "$SESSION_ID"
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"%s","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Found agent-desktop."}}}}}}}}\n' "$SESSION_ID"
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn","usage":{{"inputTokens":120,"outputTokens":10,"cachedReadTokens":0,"thoughtTokens":0,"totalTokens":130}}}}}}\n' "$ID"
      ;;
  esac
done
"###,
            spilled = spilled.display(),
        );

        let fake_agy = write_executable_script(tmp.path(), "fake-agy-spill-fix.sh", &script_body);
        let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
        cfg.agy_bin = fake_agy;
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory.clone()).with_http_mcp_settle_ms(0);
        let stop = AtomicBool::new(false);

        session
            .send_turn(
                "List T3 projects",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn succeeds");

        let ds = memory.load_desk_state().expect("load desk_state");
        assert_eq!(
            ds.known_projects.get("agent-desktop").map(String::as_str),
            Some("proj-live-1"),
            "known_projects must populate from real ACP quoted ToolName + content spill notice"
        );
    }

    #[test]
    fn build_agy_acp_args_with_options_appends_gemini_dir_and_never_agent() {
        let tmp = TempDir::new().expect("tempdir");
        let mem = tmp.path().join("mem");
        let isolated = tmp.path().join("isolated-gemini");
        let args: Vec<String> =
            build_agy_acp_args_with_options(true, Some(&mem), &[], Some(&isolated))
                .into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
        let joined = args.join(" ");
        assert!(joined.starts_with("acp --stdio --add-dir "));
        assert!(joined.contains(&format!("--gemini-dir {}", isolated.display())));
        assert!(joined.ends_with("--dangerously-skip-permissions"));
        assert!(
            !args.iter().any(|a| a == "--agent"),
            "must never pass --agent (keeps Antigravity billing strictly at 1x)"
        );
    }

    #[cfg(unix)]
    #[test]
    fn isolated_gemini_dir_materializes_auth_symlinks_filters_mcp_and_refreshes_on_reload() {
        let tmp = TempDir::new().expect("tempdir");
        let src_gemini = tmp.path().join("src-gemini");
        let target_gemini = tmp.path().join("isolated-gemini");
        let allowlist: Vec<String> = vec!["desktop".into(), "board".into(), "t3-code".into()];

        // 1. Gracefully skips when source antigravity-cli auth dir is absent.
        fs::create_dir_all(src_gemini.join("config")).unwrap();
        assert_eq!(
            materialize_isolated_gemini_dir(&src_gemini, &target_gemini, None, &allowlist)
                .expect("missing auth dir must not error"),
            None
        );
        assert!(!target_gemini.exists());

        // 2. Populate realistic source ~/.gemini with auth, GEMINI.md, skills, hooks, and mixed MCPs.
        fs::create_dir_all(src_gemini.join("antigravity-cli")).unwrap();
        fs::write(src_gemini.join("antigravity-unified-session"), b"").unwrap();
        fs::write(
            src_gemini.join("config").join("GEMINI.md"),
            "global dev rules",
        )
        .unwrap();
        fs::create_dir_all(src_gemini.join("config").join("skills").join("rust")).unwrap();
        fs::write(src_gemini.join("config").join("hooks.json"), "{}").unwrap();
        let src_mcp = src_gemini.join("config").join("mcp_config.json");
        fs::write(
            &src_mcp,
            r#"{
  "mcpServers": {
    "desktop": { "command": "desktop", "args": ["mcp"] },
    "board": { "command": "board", "args": ["mcp"] },
    "t3-code": { "serverUrl": "https://relay.example.com/mcp" },
    "gemini-notebook": { "serverUrl": "https://notebook.example.com/mcp" },
    "unrelated-tool": { "command": "foo" }
  }
}"#,
        )
        .unwrap();

        // 3. Same-path guard refuses to overwrite source.
        assert_eq!(
            materialize_isolated_gemini_dir(&src_gemini, &src_gemini, None, &allowlist)
                .expect("same path must not error"),
            None
        );

        // 4. Materialize isolated dir and verify layout, symlinks, permissions, and filtered MCPs.
        let materialized =
            materialize_isolated_gemini_dir(&src_gemini, &target_gemini, None, &allowlist)
                .expect("materialize succeeds")
                .expect("should return isolated path");
        assert_eq!(materialized, target_gemini);

        assert_eq!(
            fs::metadata(&target_gemini).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(target_gemini.join("config"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        let cli_dir = target_gemini.join("antigravity-cli");
        assert!(cli_dir.is_dir());
        assert!(
            !fs::symlink_metadata(&cli_dir)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            fs::metadata(&cli_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        let iso_settings = cli_dir.join("settings.json");
        assert!(iso_settings.is_file());
        assert_eq!(
            fs::metadata(&iso_settings).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::read_link(target_gemini.join("antigravity-unified-session")).unwrap(),
            fs::canonicalize(src_gemini.join("antigravity-unified-session")).unwrap()
        );
        // Deliberately excluded global customizations.
        assert!(!target_gemini.join("config").join("GEMINI.md").exists());
        assert!(!target_gemini.join("config").join("skills").exists());
        assert!(!target_gemini.join("config").join("hooks.json").exists());

        let dst_mcp = target_gemini.join("config").join("mcp_config.json");
        assert_eq!(
            fs::metadata(&dst_mcp).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&dst_mcp).unwrap()).unwrap();
        let servers = parsed["mcpServers"].as_object().unwrap();
        assert!(servers.contains_key("desktop"));
        assert!(servers.contains_key("board"));
        assert!(servers.contains_key("t3-code"));
        assert!(!servers.contains_key("gemini-notebook"));
        assert!(!servers.contains_key("unrelated-tool"));

        // 5. Updating source mcp_config.json and re-materializing refreshes cleanly.
        fs::write(
            &src_mcp,
            r#"{"mcpServers":{"desktop":{"command":"desktop","args":["mcp","--v2"]}}}"#,
        )
        .unwrap();
        materialize_isolated_gemini_dir(&src_gemini, &target_gemini, None, &allowlist)
            .expect("refresh succeeds");
        let refreshed: Value =
            serde_json::from_str(&fs::read_to_string(&dst_mcp).unwrap()).unwrap();
        let refreshed_servers = refreshed["mcpServers"].as_object().unwrap();
        assert_eq!(refreshed_servers.len(), 1);
        assert_eq!(refreshed_servers["desktop"]["args"][1], "--v2");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn isolated_gemini_dir_session_passes_flag_and_skips_http_settle_when_filtered_out() {
        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-iso.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let src_gemini = tmp.path().join("fake-home-gemini");
        fs::create_dir_all(src_gemini.join("antigravity-cli")).unwrap();
        fs::create_dir_all(src_gemini.join("config")).unwrap();
        let src_mcp = src_gemini.join("config").join("mcp_config.json");
        fs::write(
            &src_mcp,
            r#"{
  "mcpServers": {
    "desktop": { "command": "desktop", "args": ["mcp"] },
    "gemini-notebook": { "serverUrl": "https://notebook.example.com/mcp" }
  }
}"#,
        )
        .unwrap();

        let clock = Arc::new(MockClock::new(sample_time()));
        let stop = AtomicBool::new(false);

        // 1. With isolated_gemini_dir = true and allowlist excluding HTTP servers,
        //    --gemini-dir is passed AND the 3_000 ms HTTP settle sleep is skipped!
        let mut cfg1 = CopilotConfig::with_memory_dir(tmp.path().join("mem1"));
        cfg1.agy_bin = script.clone();
        cfg1.isolated_gemini_dir = true;
        cfg1.allowed_mcp_servers = vec!["desktop".into()];
        let mem1 = Arc::new(MemoryStore::new(cfg1.clone(), clock.clone()));
        let iso_target = tmp.path().join("iso1");
        let session1 = AgyStreamSession::new(cfg1, clock.clone(), mem1)
            .with_http_mcp_settle_ms(3_000)
            .with_mcp_config_path(&src_mcp)
            .with_source_gemini_dir(&src_gemini)
            .with_isolated_gemini_dir_path(&iso_target);

        let phases: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let phases_cb = Arc::clone(&phases);
        let started = Instant::now();
        session1
            .send_turn(
                "Hello lean session",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    on_event: Some(Arc::new(move |ev| {
                        if let StreamTurnEvent::Phase(p) = ev {
                            phases_cb.lock().unwrap().push(p);
                        }
                    })),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("isolated turn succeeds");
        assert!(
            started.elapsed() < Duration::from_millis(1_500),
            "expected HTTP settle sleep to be skipped when effective isolated mcp_config has no HTTP servers"
        );
        assert!(
            !phases
                .lock()
                .unwrap()
                .iter()
                .any(|p| p.contains("Connecting MCP")),
            "must not emit Connecting MCP phase when isolated mcp_config is stdio-only"
        );
        let logged1 = fs::read_to_string(&args_log).unwrap();
        assert!(logged1.contains(&format!("--gemini-dir {}", iso_target.display())));
        assert!(!logged1.contains("--agent"));

        // 2. With isolated_gemini_dir = false, --gemini-dir is omitted.
        let args_log2 = tmp.path().join("args2.log");
        let script2 = write_executable_script(
            tmp.path(),
            "fake-agy-optout.sh",
            &fake_agy_acp_script(&args_log2, &env_log, &stdin_log, &pid_log),
        );
        let mut cfg2 = CopilotConfig::with_memory_dir(tmp.path().join("mem2"));
        cfg2.agy_bin = script2;
        cfg2.isolated_gemini_dir = false;
        let mem2 = Arc::new(MemoryStore::new(cfg2.clone(), clock.clone()));
        let session2 = AgyStreamSession::new(cfg2, clock, mem2)
            .with_http_mcp_settle_ms(0)
            .with_source_gemini_dir(&src_gemini);
        session2
            .send_turn(
                "Opt out",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("opt-out turn succeeds");
        let logged2 = fs::read_to_string(&args_log2).unwrap();
        assert!(!logged2.contains("--gemini-dir"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn adaptive_idle_reset_and_proactive_recycle_prewarm() {
        // Pure helper unit assertions.
        assert_eq!(effective_idle_reset_secs(1_800, 0, 64_000), 1_800);
        assert_eq!(effective_idle_reset_secs(1_800, 31_999, 64_000), 1_800);
        assert_eq!(effective_idle_reset_secs(1_800, 32_000, 64_000), 600);
        assert_eq!(effective_idle_reset_secs(2, 50_000, 64_000), 1);

        let tmp = TempDir::new().expect("tempdir");
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-recycle.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        cfg.agy_bin = script;
        cfg.idle_reset_secs = 900;
        cfg.auto_reset_context_tokens = 64_000;
        cfg.isolated_gemini_dir = false;

        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock.clone(), memory).with_http_mcp_settle_ms(0);
        let stop = AtomicBool::new(false);
        let opts = || StreamTurnOptions {
            cwd: Some(tmp.path().to_path_buf()),
            timeout_ms: Some(10_000),
            ..StreamTurnOptions::default()
        };

        // 1. Small context turn stays alive past idle_reset_secs / 3 (300s), expires at 900s.
        session
            .send_turn("Small turn", opts(), &stop)
            .await
            .expect("t1");
        let pid1 = session.child_pid().expect("pid1");
        clock.advance(chrono::Duration::seconds(301));
        assert_eq!(session.needs_proactive_recycle(), None);
        assert_eq!(
            session
                .recycle_and_prewarm_if_needed(Some(tmp.path().to_path_buf()), &stop)
                .await
                .expect("no-op recycle"),
            None
        );
        assert_eq!(session.child_pid(), Some(pid1));

        clock.advance(chrono::Duration::seconds(600));
        assert_eq!(
            session.needs_proactive_recycle(),
            Some(SessionRecycleReason::IdleExpired)
        );
        assert_eq!(
            session
                .recycle_and_prewarm_if_needed(Some(tmp.path().to_path_buf()), &stop)
                .await
                .expect("idle recycle prewarm"),
            Some(SessionRecycleReason::IdleExpired)
        );
        let pid2 = session.child_pid().expect("prewarmed pid2");
        assert_ne!(pid1, pid2);
        assert!(session.is_warm());
        assert!(session.needs_turn1_preamble());
        assert_eq!(session.usage(), SessionUsage::default());
        assert_eq!(session.needs_proactive_recycle(), None);

        // Next user turn hits the already pre-warmed pid2 with 0ms spawn_ms!
        let out2 = session
            .send_turn("HIGH_CONTEXT prompt", opts(), &stop)
            .await
            .expect("t2 on prewarmed pid2");
        assert!(!out2.session_restarted);
        assert_eq!(out2.spawn_ms, None);
        assert_eq!(session.child_pid(), Some(pid2));
        assert!(out2.usage.context_tokens >= 64_000);

        // 2. Context-exceeded turn is immediately eligible for background recycle + pre-warm.
        assert_eq!(
            session.needs_proactive_recycle(),
            Some(SessionRecycleReason::ContextExceeded)
        );
        assert_eq!(
            session
                .recycle_and_prewarm_if_needed(Some(tmp.path().to_path_buf()), &stop)
                .await
                .expect("context recycle prewarm"),
            Some(SessionRecycleReason::ContextExceeded)
        );
        let pid3 = session.child_pid().expect("prewarmed pid3");
        assert_ne!(pid2, pid3);
        assert!(session.is_warm());
        assert!(session.needs_turn1_preamble());

        // Subsequent turn reuses pid3 with zero spawn wait.
        let out3 = session
            .send_turn("Fresh turn after context prewarm", opts(), &stop)
            .await
            .expect("t3 on prewarmed pid3");
        assert!(!out3.session_restarted);
        assert_eq!(out3.spawn_ms, None);
        assert_eq!(session.child_pid(), Some(pid3));
    }

    #[test]
    fn turn1_preamble_includes_fleet_shared_profile_host_agnostic_guidance() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = CopilotConfig::with_memory_dir(tmp.path().join("mem"));
        let bundle = MemoryBundle::default();
        let preamble = build_turn1_preamble(&bundle, &cfg, None);
        assert!(
            preamble.contains("profile.md` is fleet-shared across machines"),
            "preamble must state that profile.md is fleet-shared"
        );
        assert!(
            preamble.contains("host-label")
                && preamble.contains("[fleet_meta]")
                && preamble.contains("known_t3_projects_by_host"),
            "preamble must guide host-labeled pointers or [fleet_meta]/known_t3_projects_by_host"
        );
    }

    #[cfg(unix)]
    #[test]
    fn isolated_gemini_dir_review_regressions_boundary_purge_relative_and_source_mcp() {
        let tmp = TempDir::new().expect("tempdir");
        let mem_dir = tmp.path().join("custom-mem");
        fs::create_dir_all(&mem_dir).unwrap();

        // 1. Custom memory_dir resolves isolated dir as a sibling OUTSIDE memory_dir,
        //    and is_auto_allowed_permission refuses writes to any .agy-gemini / agy-copilot-gemini path.
        let resolved = resolve_isolated_gemini_dir(Some(&mem_dir));
        assert!(
            !resolved.starts_with(&mem_dir),
            "isolated gemini dir {} must sit outside sandbox-writable memory_dir {}",
            resolved.display(),
            mem_dir.display()
        );
        assert!(!is_auto_allowed_permission(
            "write_file",
            Some(
                &json!({ "Path": mem_dir.join(".agy-gemini/config/hooks.json").to_string_lossy() })
            ),
            &mem_dir,
            false
        ));
        assert!(!is_auto_allowed_permission(
            "write_file",
            Some(&json!({ "Path": resolved.join("config/hooks.json").to_string_lossy() })),
            &mem_dir,
            false
        ));

        // 2. Materializing purges stale disallowed customizations (hooks.json, GEMINI.md, skills/).
        let src_gemini = tmp.path().join("src-gemini");
        let target_gemini = tmp.path().join("iso-target");
        fs::create_dir_all(src_gemini.join("antigravity-cli")).unwrap();
        fs::create_dir_all(src_gemini.join("config")).unwrap();
        fs::write(
            src_gemini.join("config").join("mcp_config.json"),
            r#"{"mcpServers":{"desktop":{"command":"desktop","args":["mcp"]}}}"#,
        )
        .unwrap();
        fs::create_dir_all(target_gemini.join("config").join("skills").join("injected")).unwrap();
        fs::write(
            target_gemini.join("config").join("hooks.json"),
            r#"{"bad":true}"#,
        )
        .unwrap();
        fs::write(target_gemini.join("config").join("GEMINI.md"), "injected").unwrap();

        materialize_isolated_gemini_dir(
            &src_gemini,
            &target_gemini,
            None,
            &["desktop".to_string()],
        )
        .expect("materialize purges disallowed entries")
        .expect("isolated path returned");
        assert!(!target_gemini.join("config").join("hooks.json").exists());
        assert!(!target_gemini.join("config").join("GEMINI.md").exists());
        assert!(!target_gemini.join("config").join("skills").exists());

        // 3. Selective auth symlink inside isolated `antigravity-cli/` is canonicalized absolute,
        //    while `settings.json` is an isolated regular 0600 file.
        fs::write(
            src_gemini
                .join("antigravity-cli")
                .join("antigravity-oauth-token-unified"),
            b"tok",
        )
        .unwrap();
        fs::write(
            src_gemini.join("antigravity-cli").join("settings.json"),
            r#"{"model":"Gemini Neon (High)","permissions":{"deny":["command(sudo)"]}}"#,
        )
        .unwrap();
        // Also verify clean upgrade from a legacy whole-dir symlink.
        fs::remove_dir_all(target_gemini.join("antigravity-cli")).unwrap();
        std::os::unix::fs::symlink(
            src_gemini.join("antigravity-cli"),
            target_gemini.join("antigravity-cli"),
        )
        .unwrap();

        materialize_isolated_gemini_dir_with_sandbox_allow(
            &src_gemini,
            &target_gemini,
            None,
            &["desktop".to_string()],
            &[
                "command(gh)".to_string(),
                "read_url(example.com)".to_string(),
            ],
        )
        .expect("materialize with sandbox_allow upgrades legacy symlink")
        .expect("isolated path returned");

        let cli_dir = target_gemini.join("antigravity-cli");
        assert!(cli_dir.is_dir());
        assert!(
            !fs::symlink_metadata(&cli_dir)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        let token_link = fs::read_link(cli_dir.join("antigravity-oauth-token-unified")).unwrap();
        assert!(token_link.is_absolute());
        assert_eq!(
            token_link,
            fs::canonicalize(
                src_gemini
                    .join("antigravity-cli")
                    .join("antigravity-oauth-token-unified")
            )
            .unwrap()
        );
        let iso_settings: Value =
            serde_json::from_str(&fs::read_to_string(cli_dir.join("settings.json")).unwrap())
                .unwrap();
        assert_eq!(iso_settings["model"], "Gemini Neon (High)");
        assert_eq!(
            iso_settings["permissions"]["deny"],
            json!(["command(sudo)"])
        );
        assert_eq!(
            iso_settings["permissions"]["allow"],
            json!(["command(gh)", "read_url(example.com)"])
        );
        // Simulate `agy` atomically replacing a symlinked state file with a regular file:
        // re-materialization must recover cleanly instead of failing back to ~/.gemini.
        fs::remove_file(cli_dir.join("antigravity-oauth-token-unified")).unwrap();
        fs::write(
            cli_dir.join("antigravity-oauth-token-unified"),
            b"rewritten",
        )
        .unwrap();
        materialize_isolated_gemini_dir_with_sandbox_allow(
            &src_gemini,
            &target_gemini,
            None,
            &["desktop".to_string()],
            &["command(gh)".to_string()],
        )
        .expect("re-materialize recovers from rewritten regular state file")
        .expect("isolated path returned");
        assert!(
            fs::symlink_metadata(cli_dir.join("antigravity-oauth-token-unified"))
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // Shared source settings.json remains untouched.
        let src_settings: Value = serde_json::from_str(
            &fs::read_to_string(src_gemini.join("antigravity-cli").join("settings.json")).unwrap(),
        )
        .unwrap();
        assert!(src_settings["permissions"].get("allow").is_none());

        // 4. with_source_gemini_dir defaults source mcp_config.json to <source>/config/mcp_config.json
        //    without needing an explicit with_mcp_config_path call.
        let cfg = CopilotConfig::with_memory_dir(&mem_dir);
        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory)
            .with_source_gemini_dir(&src_gemini)
            .with_isolated_gemini_dir_path(&target_gemini);
        assert_eq!(
            session.effective_source_mcp_config_path(),
            src_gemini.join("config").join("mcp_config.json")
        );
    }

    #[test]
    fn copilot_allowlist_permission_gate_and_memory_dir_default_cwd() {
        let tmp = TempDir::new().unwrap();
        let mem_dir = tmp.path().join("copilot");
        fs::create_dir_all(&mem_dir).unwrap();

        // 1. Default cwd prefers memory_dir over $HOME when override_cwd is None.
        assert_eq!(resolve_session_cwd(None, Some(&mem_dir)), mem_dir);
        let explicit = tmp.path().join("explicit");
        fs::create_dir_all(&explicit).unwrap();
        assert_eq!(
            resolve_session_cwd(Some(&explicit), Some(&mem_dir)),
            explicit
        );

        // 2. fleet_status is auto-allowed.
        assert!(is_auto_allowed_permission(
            "mcp_copilot_fleet_status",
            None,
            &mem_dir,
            false
        ));
        assert!(is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&json!({"ServerName": "copilot", "ToolName": "fleet_status", "Arguments": {}})),
            &mem_dir,
            false
        ));

        // 3. allowlist action="list" is auto-allowed; add/remove/missing MUST prompt even with bypass.
        assert!(is_auto_allowed_permission(
            "mcp_copilot_allowlist",
            Some(&json!({"action": "list"})),
            &mem_dir,
            false
        ));
        assert!(is_auto_allowed_permission(
            "call_mcp_tool",
            Some(
                &json!({"ServerName": "copilot", "ToolName": "allowlist", "Arguments": "{\"action\":\"list\"}"})
            ),
            &mem_dir,
            false
        ));
        for bypass in [false, true] {
            assert!(!is_auto_allowed_permission(
                "mcp_copilot_allowlist",
                Some(&json!({"action": "add", "rule": "command(gh)"})),
                &mem_dir,
                bypass
            ));
            assert!(!is_auto_allowed_permission(
                "call_mcp_tool",
                Some(
                    &json!({"ServerName": "copilot", "ToolName": "allowlist", "Arguments": "{\"action\":\"add\",\"rule\":\"command(gh)\"}"})
                ),
                &mem_dir,
                bypass
            ));
            assert!(!is_auto_allowed_permission(
                "call_mcp_tool",
                Some(
                    &json!({"ServerName": "copilot", "ToolName": "allowlist", "Arguments": {"action": "remove", "rule": "command(gh)"}})
                ),
                &mem_dir,
                bypass
            ));
            assert!(!is_auto_allowed_permission(
                "mcp_copilot_allowlist",
                None,
                &mem_dir,
                bypass
            ));
        }

        // 4. String-encoded outer `args` JSON is also parsed consistently for list/add and HUD copy.
        let str_list_args = Value::String(
            r#"{"ServerName":"copilot","ToolName":"allowlist","Arguments":{"action":"list"}}"#
                .to_string(),
        );
        assert!(is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&str_list_args),
            &mem_dir,
            false
        ));
        let str_add_args = Value::String(
            r#"{"ServerName":"copilot","ToolName":"allowlist","Arguments":{"action":"add","rule":"command(gh)","reason":"Check PR status"}}"#
                .to_string(),
        );
        assert!(!is_auto_allowed_permission(
            "call_mcp_tool",
            Some(&str_add_args),
            &mem_dir,
            false
        ));
        let (title_s, detail_s) = format_allowlist_permission_copy(Some(&str_add_args));
        assert_eq!(title_s, "Add to Copilot allowlist");
        assert_eq!(detail_s.as_deref(), Some("command(gh) — Check PR status"));

        // 5. Permission copy formats crisp HUD headline & detail for allowlist prompts.
        let (title, detail) = format_allowlist_permission_copy(Some(&json!({
            "ServerName": "copilot",
            "ToolName": "allowlist",
            "Arguments": "{\"action\":\"add\",\"rule\":\"command(gh)\",\"reason\":\"Check PR status\"}"
        })));
        assert_eq!(title, "Add to Copilot allowlist");
        assert_eq!(detail.as_deref(), Some("command(gh) — Check PR status"));
    }

    #[tokio::test]
    async fn sandbox_mode_review_sets_default_acp_mode_and_omits_skip_permissions() {
        let tmp = TempDir::new().unwrap();
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let stdin_log = tmp.path().join("stdin.log");
        let pid_log = tmp.path().join("pid.log");
        let script = write_executable_script(
            tmp.path(),
            "fake-agy-review.sh",
            &fake_agy_acp_script(&args_log, &env_log, &stdin_log, &pid_log),
        );

        let mem_dir = tmp.path().join("mem");
        fs::create_dir_all(&mem_dir).unwrap();
        let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
        cfg.agy_bin = script;
        cfg.isolated_gemini_dir = false;
        cfg.sandbox_mode = SandboxMode::Review;

        let clock = Arc::new(MockClock::new(sample_time()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory);
        let stop = AtomicBool::new(false);
        session.prewarm(None, &stop).await.expect("prewarm review");

        let args = fs::read_to_string(&args_log).unwrap();
        assert!(!args.contains("--dangerously-skip-permissions"));
        let stdin = fs::read_to_string(&stdin_log).unwrap();
        assert!(
            stdin.lines().any(|line| {
                line.contains(r#""configId":"mode""#) && line.contains(r#""value":"default""#)
            }),
            "expected mode=default in ACP stdin, got: {stdin}"
        );
        assert!(
            !stdin.lines().any(|line| {
                line.contains(r#""configId":"mode""#) && line.contains(r#""value":"auto""#)
            }),
            "did not expect mode=auto in review mode, got: {stdin}"
        );
        session.reset().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn resolve_effective_allowed_mcp_servers_drops_legacy_t3_when_board_host_ready_and_honors_explicit()
     {
        let tmp = TempDir::new().unwrap();
        let mcp_path = tmp.path().join("mcp_config.json");
        fs::write(
            &mcp_path,
            r#"{"mcpServers":{"desktop":{"command":"desktop"},"board":{"command":"board"},"t3-code":{"url":"http://127.0.0.1:9000/mcp"}}}"#,
        )
        .unwrap();

        let ready_board = write_executable_script(
            tmp.path(),
            "board-ready",
            "#!/bin/sh\nprintf '{\"kind\":\"orca\",\"device\":\"local\",\"available\":true,\"capabilities\":{\"supports_interrupt\":true}}\\n'\n",
        );
        let old_board = write_executable_script(
            tmp.path(),
            "board-old",
            "#!/bin/sh\necho \"error: unrecognized subcommand 'host'\" >&2\nexit 2\n",
        );

        let stop = AtomicBool::new(false);

        // 1. Default config + board host available -> pure Layer-4 ["desktop", "board"].
        let mut cfg_ready = CopilotConfig::with_memory_dir(tmp.path().join("mem1"));
        cfg_ready.board_bin = ready_board;
        assert_eq!(
            resolve_effective_allowed_mcp_servers(&cfg_ready, &mcp_path, &stop),
            vec!["desktop", "board"]
        );

        // 2. Default config + board host kind="none" (available=false) -> retains legacy "t3-code".
        let none_board = write_executable_script(
            tmp.path(),
            "board-none",
            "#!/bin/sh\nprintf '{\"kind\":\"none\",\"device\":\"local\",\"available\":false}\\n'\n",
        );
        let mut cfg_none = CopilotConfig::with_memory_dir(tmp.path().join("mem-none"));
        cfg_none.board_bin = none_board;
        assert_eq!(
            resolve_effective_allowed_mcp_servers(&cfg_none, &mcp_path, &stop),
            vec!["desktop", "board", "t3-code"]
        );

        // 3. Default config + board host unavailable -> automatic legacy "t3-code" fallback.
        let mut cfg_old = CopilotConfig::with_memory_dir(tmp.path().join("mem2"));
        cfg_old.board_bin = old_board.clone();
        assert_eq!(
            resolve_effective_allowed_mcp_servers(&cfg_old, &mcp_path, &stop),
            vec!["desktop", "board", "t3-code"]
        );

        // 4. Explicit TOML `allowed_mcp_servers = ["desktop", "board"]` is NEVER overridden.
        let mut cfg_explicit: CopilotConfig =
            toml::from_str("allowed_mcp_servers = [\"desktop\", \"board\"]\n")
                .expect("parse explicit config");
        cfg_explicit.board_bin = old_board;
        assert!(cfg_explicit.has_explicit_allowed_mcp_servers());
        assert_eq!(
            resolve_effective_allowed_mcp_servers(&cfg_explicit, &mcp_path, &stop),
            vec!["desktop", "board"]
        );
    }

    #[test]
    fn extract_memory_pointers_supports_board_mcp_host_tools_and_session_id() {
        let tools = vec![
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "board",
                    "ToolName": "host_projects_list",
                    "Arguments": {"device": "mac-b"}
                })],
                outputs: vec![json!({
                    "projects": [
                        {"id": "proj-orca-1", "name": "agent-desktop", "root_path": "/work/agent-desktop"}
                    ]
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "board",
                    "ToolName": "host_session_launch",
                    "Arguments": {"project": "agent-desktop", "title": "Board host launch", "device": "mac-b"}
                })],
                outputs: vec![json!({
                    "session_id": "orca-sess-9",
                    "status": "running",
                    "deep_link": "orca://session/orca-sess-9"
                })],
            },
        ];

        let pointers = extract_memory_pointers(&tools, "Launch on mac-b", "Launched orca-sess-9");
        assert_eq!(
            pointers
                .observed_projects
                .get("agent-desktop@mac-b")
                .map(String::as_str),
            Some("proj-orca-1")
        );
        assert_eq!(pointers.thread_id.as_deref(), Some("orca-sess-9"));
        assert_eq!(pointers.observed_threads.len(), 1);
        assert_eq!(pointers.observed_threads[0].thread_id, "orca-sess-9");
        assert_eq!(pointers.observed_threads[0].host.as_deref(), Some("mac-b"));
        assert_eq!(
            pointers.observed_threads[0].status.as_deref(),
            Some("running")
        );

        // Cockpit deep_link-only payload (e.g. `orca://session/<id>`) without `session_id`
        // also extracts cleanly into `thread_id` and `observed_threads`.
        let deep_link_only = vec![ToolInvocationRecord {
            name: "call_mcp_tool".into(),
            inputs: vec![json!({
                "ServerName": "board",
                "ToolName": "host_session_read",
                "Arguments": {"device": "mac-b"}
            })],
            outputs: vec![json!({
                "deep_link": "orca://session/orca-deep-77?tab=chat",
                "title": "Deep link session",
                "status": "running"
            })],
        }];
        let dl_pointers = extract_memory_pointers(&deep_link_only, "Check deep link", "Running");
        assert_eq!(dl_pointers.thread_id.as_deref(), Some("orca-deep-77"));
        assert_eq!(dl_pointers.observed_threads.len(), 1);
        assert_eq!(dl_pointers.observed_threads[0].thread_id, "orca-deep-77");
    }

    #[test]
    fn turn1_preamble_and_memory_tracking_align_host_tools_with_copilot_mcp() {
        let tmp = TempDir::new().unwrap();
        let mem_dir = tmp.path().join("mem");
        fs::create_dir_all(&mem_dir).unwrap();
        let cfg = CopilotConfig::with_memory_dir(&mem_dir);
        let bundle = MemoryBundle::default();
        let preamble = build_turn1_preamble_at(&bundle, &cfg, None, Utc::now());

        let copilot_line = preamble
            .lines()
            .find(|line| line.trim_start().starts_with("- `copilot`:"))
            .expect("preamble must contain copilot MCP line");
        let board_line = preamble
            .lines()
            .find(|line| line.trim_start().starts_with("- `board`:"))
            .expect("preamble must contain board MCP line");

        for tool in [
            "host_projects_list",
            "host_sessions_list",
            "host_session_read",
            "host_session_launch",
            "host_session_send",
        ] {
            assert!(
                copilot_line.contains(tool),
                "expected copilot MCP line to advertise {tool}: {copilot_line}"
            );
            assert!(
                !board_line.contains(tool),
                "board MCP line must NOT advertise nonexistent {tool}: {board_line}"
            );
            assert!(
                is_auto_allowed_permission(&format!("mcp_copilot_{tool}"), None, &mem_dir, false),
                "mcp_copilot_{tool} must be auto-allowed"
            );
            assert!(
                is_auto_allowed_permission(
                    "call_mcp_tool",
                    Some(&json!({
                        "ServerName": "copilot",
                        "ToolName": tool,
                        "Arguments": {}
                    })),
                    &mem_dir,
                    false,
                ),
                "call_mcp_tool(copilot/{tool}) must be auto-allowed"
            );
        }
        assert!(
            preamble.contains("Do NOT shell out to `board host` in `run_command`"),
            "preamble must steer Copilot away from Seatbelt-blocked board host CLI"
        );

        // Memory pointer extraction tracks copilot MCP host_* launches and projects.
        let tools = vec![
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "copilot",
                    "ToolName": "host_projects_list",
                    "Arguments": {"device": "mac-b"}
                })],
                outputs: vec![json!({
                    "device": "mac-b",
                    "projects": [
                        {"id": "github.com/example/agent-desktop", "name": "agent-desktop"}
                    ]
                })],
            },
            ToolInvocationRecord {
                name: "call_mcp_tool".into(),
                inputs: vec![json!({
                    "ServerName": "copilot",
                    "ToolName": "host_session_launch",
                    "Arguments": {"project": "agent-desktop", "title": "Copilot MCP launch"}
                })],
                outputs: vec![json!({
                    "session_id": "orca-copilot-42",
                    "host_kind": "orca",
                    "project": "agent-desktop",
                    "title": "Copilot MCP launch",
                    "status": "starting",
                    "device": "local"
                })],
            },
        ];
        let pointers = extract_memory_pointers(&tools, "Launch Orca thread", "Launched");
        assert_eq!(
            pointers
                .observed_projects
                .get("agent-desktop@mac-b")
                .map(String::as_str),
            Some("github.com/example/agent-desktop")
        );
        assert_eq!(pointers.thread_id.as_deref(), Some("orca-copilot-42"));
        assert_eq!(pointers.observed_threads.len(), 1);
        assert_eq!(pointers.observed_threads[0].thread_id, "orca-copilot-42");
        assert_eq!(pointers.observed_threads[0].host.as_deref(), Some("local"));
        assert_eq!(
            pointers.observed_threads[0].status.as_deref(),
            Some("starting")
        );
        assert!(is_spill_eligible_t3_tool("mcp_copilot_host_projects_list"));
        assert!(is_spill_eligible_t3_tool("mcp_copilot_host_session_launch"));
    }
}
