//! Shared domain types, configuration, error contracts, and mockable trait
//! boundaries for Tier 2 `desktop-copilot` subsystems (`agy_session`, `memory`,
//! `t3_runner`, and `watcher`).

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt;
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use chrono::{DateTime, Utc};
use desktop_proto::{RpcError, RpcMethod, RpcResult};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default idle duration before resetting a warm `agy` session (30 minutes for small contexts;
/// heavy contexts `>= auto_reset_context_tokens / 2` reset after `idle_reset_secs / 3`).
pub const DEFAULT_IDLE_RESET_SECS: u64 = 1_800;
/// Default maximum number of recent action log entries retained in desk state.
pub const DEFAULT_MAX_ACTION_LOG: usize = 10;
/// Maximum number of cached interactive cockpit project name -> project ID entries
/// retained in desk state.
pub const MAX_KNOWN_PROJECTS: usize = 32;
/// Backwards-compatible alias for [`MAX_KNOWN_PROJECTS`].
pub const MAX_KNOWN_T3_PROJECTS: usize = MAX_KNOWN_PROJECTS;
/// Maximum number of tracked T3 threads retained in `DeskState::active_threads`.
pub const MAX_ACTIVE_THREADS: usize = 8;
/// Retention window (seconds) for terminal threads in `DeskState::active_threads` (10 minutes).
pub const TERMINAL_THREAD_RETENTION_SECS: u64 = 10 * 60;
/// Maximum age (seconds) a non-pinned thread may remain unchanged in transient `"waiting"` status
/// before automatic stale expiration and polling stop (24 hours).
pub const WAITING_THREAD_STALE_TTL_SECS: u64 = 24 * 60 * 60;
/// Maximum number of recently touched working files retained in `DeskState::recent_files`.
pub const MAX_RECENT_FILES: usize = 5;
/// Maximum number of extra `--add-dir` paths permitted in [`CopilotConfig::extra_add_dirs`].
pub const MAX_EXTRA_ADD_DIRS: usize = 16;
/// Maximum number of validated Antigravity `permissions.allow` rules permitted in
/// [`CopilotConfig::sandbox_allow`].
pub const MAX_SANDBOX_ALLOW_RULES: usize = 64;
/// Default desktop target host alias.
pub const DEFAULT_HOST: &str = "local";
/// Default global hotkey for summoning the copilot HUD (`Option+Space` / `⌥Space`).
pub const DEFAULT_HOTKEY: &str = "option+space";
/// Default TCP port for the Tailscale Fleet Copilot Hub (`desktop copilot hub`).
pub const DEFAULT_HUB_PORT: u16 = 9488;
/// Default connect timeout (ms) for spoke-to-hub HTTP calls (tolerates Tailscale DERP-relayed
/// TCP + TLS handshakes without stalling offline failures; interactive HUD turns never block on
/// Hub I/O).
pub const DEFAULT_HUB_CONNECT_TIMEOUT_MS: u64 = 5_000;
/// Minimum allowed spoke-to-hub connect timeout (ms).
pub const MIN_HUB_CONNECT_TIMEOUT_MS: u64 = 100;
/// Maximum allowed spoke-to-hub connect timeout (ms).
pub const MAX_HUB_CONNECT_TIMEOUT_MS: u64 = 10_000;
/// Default periodic fallback reconciliation interval (seconds) alongside live NDJSON push.
pub const DEFAULT_HUB_SYNC_INTERVAL_SECS: u64 = 30;
/// Minimum allowed periodic fallback reconciliation interval (seconds).
pub const MIN_HUB_SYNC_INTERVAL_SECS: u64 = 5;
/// Maximum allowed periodic fallback reconciliation interval (seconds).
pub const MAX_HUB_SYNC_INTERVAL_SECS: u64 = 3_600;
/// Maximum number of cross-host episodes injected into a warm `[fleet-delta]` turn header.
pub const MAX_FLEET_DELTA_EPISODES: usize = 5;
/// Maximum character length of a warm `[fleet-delta]` turn header (bounds prompt overhead).
pub const MAX_FLEET_DELTA_CHARS: usize = 1_200;
/// Default reminder delivery target (`"active"` routes to the most recently active unlocked host).
pub const DEFAULT_REMINDER_TARGET_HOST: &str = "active";
/// File name for synced shared Copilot preferences (`~/.config/agent-desktop/copilot.shared.toml`).
pub const SHARED_CONFIG_FILENAME: &str = "copilot.shared.toml";
/// File name for host-local Copilot overrides (`~/.config/agent-desktop/copilot.local.toml`).
pub const LOCAL_CONFIG_FILENAME: &str = "copilot.local.toml";
/// Legacy monolithic Copilot config file name (`~/.config/agent-desktop/copilot.toml`).
pub const LEGACY_CONFIG_FILENAME: &str = "copilot.toml";
/// Default timeout for a single `t3`/`board` CLI invocation.
pub const DEFAULT_CLI_TIMEOUT_SECS: u64 = 30;
/// Default maximum combined byte capture for `t3`/`board` command output.
pub const DEFAULT_CLI_MAX_OUTPUT_BYTES: usize = 16_384;
/// Default fast/light Gemini 4 model for warm persistent copilot sessions.
pub const DEFAULT_COPILOT_MODEL: &str = "gemini-4-hydrogen";
/// Default smart Gemini 4 model for complex copilot tasks.
pub const DEFAULT_SMART_COPILOT_MODEL: &str = "gemini-4-neon";
/// Default live context window token count that triggers automatic session reset.
pub const DEFAULT_AUTO_RESET_CONTEXT_TOKENS: usize = 64_000;
/// Minimum allowed value for [`CopilotConfig::auto_reset_context_tokens`].
pub const MIN_AUTO_RESET_CONTEXT_TOKENS: usize = 8_000;
/// Default Layer-3-agnostic allowlisted MCP server names copied into the isolated
/// Copilot `--gemini-dir` `mcp_config.json` (`copilot` MCP is injected separately
/// via ACP `session/new` `mcpServers`).
///
/// Cockpit-specific MCP servers (such as legacy `"t3-code"`) are no longer required
/// once `board` MCP exposes generic `host_*` tools; users can still configure
/// `allowed_mcp_servers` explicitly in `copilot.local.toml`, and `AgyStreamSession`
/// automatically retains [`LEGACY_COCKPIT_MCP_SERVERS`] as a fallback only when
/// `allowed_mcp_servers` is not explicitly configured and `board host` is unavailable.
pub const DEFAULT_ALLOWED_MCP_SERVERS: &[&str] = &["desktop", "board"];
/// Optional legacy Layer-3 cockpit MCP server names included automatically as a
/// fallback when `allowed_mcp_servers` is not explicitly configured and `board host`
/// is unavailable on the local machine.
pub const LEGACY_COCKPIT_MCP_SERVERS: &[&str] = &["t3-code"];
/// Maximum number of entries permitted in [`CopilotConfig::allowed_mcp_servers`].
pub const MAX_ALLOWED_MCP_SERVERS: usize = 32;
/// Default bounded readiness settle window (ms) after `session/new` before Turn 1's
/// `session/prompt` when remote HTTP MCP servers are enabled.
pub const DEFAULT_HTTP_MCP_SETTLE_MS: u64 = 2_500;
/// Maximum allowed value for [`CopilotConfig::http_mcp_settle_ms`] (30 seconds).
pub const MAX_HTTP_MCP_SETTLE_MS: u64 = 30_000;
/// Default HuggingFace MLX model repo for local OmniVoice 4-bit TTS.
pub const DEFAULT_TTS_MODEL: &str = "mlx-community/OmniVoice-bf16";
/// Default diffusion inference steps for OmniVoice 4-bit TTS (verified M3 sweet spot).
pub const DEFAULT_TTS_STEPS: u32 = 8;
/// Maximum allowed diffusion inference steps for OmniVoice TTS.
pub const MAX_TTS_STEPS: u32 = 32;
/// Default idle unload timeout (seconds) for the OmniVoice MLX sidecar worker (10 minutes).
pub const DEFAULT_TTS_IDLE_UNLOAD_SECS: u64 = 600;
/// Default minimum clause length (chars) before flushing a streaming TTS clause.
pub const DEFAULT_TTS_MIN_CLAUSE_CHARS: usize = 12;
/// Maximum allowed `min_clause_chars` threshold for streaming TTS clause coalescing.
pub const MAX_TTS_MIN_CLAUSE_CHARS: usize = 200;
/// Default output PCM sample rate (Hz) emitted by OmniVoice.
pub const DEFAULT_TTS_SAMPLE_RATE: u32 = 24_000;
/// Default Python minor version pinned for `uv run` so MLX wheels resolve cleanly.
pub const DEFAULT_TTS_PYTHON_VERSION: &str = "3.12";
/// Default maximum characters spoken when the model omits `<spoken>` in summary mode.
pub const DEFAULT_TTS_MAX_FALLBACK_CHARS: usize = 220;
/// Minimum allowed `max_fallback_chars` threshold for fallback spoken truncation.
pub const MIN_TTS_MAX_FALLBACK_CHARS: usize = 40;
/// Maximum allowed `max_fallback_chars` threshold for fallback spoken truncation.
pub const MAX_TTS_MAX_FALLBACK_CHARS: usize = 2_000;
/// Default delay (ms) before speaking a deterministic tool-status fallback cue when the
/// model starts a tool without emitting pre-tool speech (`0` disables the timer).
pub const DEFAULT_TTS_ACK_FALLBACK_DELAY_MS: u64 = 1_800;
/// Minimum non-zero `ack_fallback_delay_ms` threshold (ms).
pub const MIN_TTS_ACK_FALLBACK_DELAY_MS: u64 = 200;
/// Maximum allowed `ack_fallback_delay_ms` threshold (ms).
pub const MAX_TTS_ACK_FALLBACK_DELAY_MS: u64 = 15_000;
/// Default staleness TTL (ms) after which a queued ephemeral ack is dropped instead of spoken.
pub const DEFAULT_TTS_ACK_MAX_AGE_MS: u64 = 2_500;
/// Minimum allowed `ack_max_age_ms` threshold (ms).
pub const MIN_TTS_ACK_MAX_AGE_MS: u64 = 200;
/// Maximum allowed `ack_max_age_ms` threshold (ms).
pub const MAX_TTS_ACK_MAX_AGE_MS: u64 = 30_000;
/// Default minimum cooldown (seconds) between mid-chain ephemeral progress utterances.
pub const DEFAULT_TTS_PROGRESS_COOLDOWN_SECS: u64 = 8;
/// Maximum allowed `progress_cooldown_secs` threshold (seconds).
pub const MAX_TTS_PROGRESS_COOLDOWN_SECS: u64 = 120;
/// Default maximum character count for a single ephemeral acknowledgement utterance.
pub const DEFAULT_TTS_MAX_ACK_CHARS: usize = 90;
/// Default OmniVoice Voice Design instruction used when no private cloning clips are configured.
pub const DEFAULT_TTS_VOICE_DESIGN_INSTRUCT: &str = "female, young adult, clear, warm, natural";
/// Default global background voice input hotkey (double-tap `Option` / `Alt`, displayed as `⌥⌥`).
pub const DEFAULT_STT_HOTKEY: &str = "double_option";
/// Default global hotkey for standalone system-wide dictation (double-tap `Control`, displayed as `⌃⌃`).
pub const DEFAULT_DICTATION_HOTKEY: &str = "double_control";
/// Default settle delay (ms) after `Cmd+V` before restoring the previous clipboard string.
pub const DEFAULT_DICTATION_PASTE_SETTLE_MS: u64 = 180;
/// Minimum permitted `dictation.paste_settle_ms`.
pub const MIN_DICTATION_PASTE_SETTLE_MS: u64 = 50;
/// Maximum permitted `dictation.paste_settle_ms`.
pub const MAX_DICTATION_PASTE_SETTLE_MS: u64 = 1_500;
/// Default filename for standalone dictation history JSONL in the state directory.
pub const DEFAULT_DICTATION_HISTORY_FILENAME: &str = "dictation-history.jsonl";
/// Environment variable overriding the standalone dictation history JSONL path.
pub const DESKTOP_DICTATION_HISTORY_PATH_ENV: &str = "DESKTOP_DICTATION_HISTORY_PATH";
/// Default maximum number of recent standalone dictation entries retained on disk.
pub const DEFAULT_DICTATION_HISTORY_MAX_ENTRIES: usize = 200;
/// Maximum permitted `dictation.history_max_entries`.
pub const MAX_DICTATION_HISTORY_MAX_ENTRIES: usize = 5_000;
/// Default retention window (days) for standalone dictation history.
pub const DEFAULT_DICTATION_HISTORY_RETENTION_DAYS: u32 = 30;
/// Maximum permitted `dictation.history_retention_days`.
pub const MAX_DICTATION_HISTORY_RETENTION_DAYS: u32 = 3_650;
/// Default idle unload timeout (seconds) for local SenseVoice + Silero VAD ONNX models (10 minutes).
pub const DEFAULT_STT_IDLE_UNLOAD_SECS: u64 = 600;
/// Default ONNX Runtime CPU thread count for SenseVoice decoding.
pub const DEFAULT_STT_THREADS: u32 = 4;
/// Maximum permitted ONNX Runtime CPU threads for SenseVoice decoding.
pub const MAX_STT_THREADS: u32 = 16;
/// Default Silero VAD probability threshold expressed as integer percent (`30` => `0.30`).
pub const DEFAULT_STT_VAD_THRESHOLD_PERCENT: u8 = 30;
/// Default Silero VAD minimum trailing silence duration (ms) before closing a speech segment
/// (`750 ms` keeps natural mid-sentence breaths and clause pauses inside one contiguous segment
/// while avoiding sluggish endpointing on crisp utterances).
pub const DEFAULT_STT_MIN_SILENCE_MS: u32 = 750;
/// Default post-segment continuation grace window (ms) in hands-free toggle mode (`auto_stop_on_pause`)
/// before auto-finalizing, so users can resume speaking after a thinking pause or `max_speech_ms` split
/// (`350 ms` combined with `750 ms` VAD silence yields `1100 ms` total pause tolerance; `0` finalizes
/// immediately when Silero VAD closes a segment).
pub const DEFAULT_STT_PAUSE_GRACE_MS: u32 = 350;
/// Default Silero VAD minimum speech duration (ms) to accept an utterance.
pub const DEFAULT_STT_MIN_SPEECH_MS: u32 = 200;
/// Default Silero VAD maximum single-segment speech duration (ms).
pub const DEFAULT_STT_MAX_SPEECH_MS: u32 = 15_000;
/// Default onset pre-roll ring buffer duration (ms) prepended at VAD onset (`400 ms` = 6,400 samples @ 16 kHz).
pub const DEFAULT_STT_PREROLL_MS: u32 = 400;
/// Environment variable overriding the local STT ONNX models directory.
pub const DESKTOP_COPILOT_MODELS_DIR_ENV: &str = "DESKTOP_COPILOT_MODELS_DIR";
/// Environment variable overriding the persistent OmniVoice HuggingFace Hub cache directory
/// (`HF_HUB_CACHE` passed to the worker process).
pub const DESKTOP_COPILOT_TTS_HF_CACHE_DIR_ENV: &str = "DESKTOP_COPILOT_TTS_HF_CACHE_DIR";
/// Standard HuggingFace Hub cache environment variable also respected as a fallback override.
pub const HF_HUB_CACHE_ENV: &str = "HF_HUB_CACHE";
/// SenseVoice multilingual INT8 model directory name inside `models_dir`.
pub const DEFAULT_STT_SENSEVOICE_DIR_NAME: &str =
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17";
/// Silero VAD ONNX file name inside `models_dir`.
pub const DEFAULT_STT_SILERO_VAD_FILE_NAME: &str = "silero_vad.onnx";

/// Activation gesture mode for Copilot HUD local voice input (`[stt].mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SttInputMode {
    /// Short tap (`< 350 ms`) toggles listening until pause or second tap; holding (`>= 350 ms`)
    /// acts as push-to-talk and transcribes immediately on release.
    #[default]
    Hybrid,
    /// Press once to start listening (auto-finishes on pause or second press).
    Toggle,
    /// Hold hotkey while speaking; release to finalize and transcribe.
    PushToTalk,
}

/// Spoken-track strategy for Copilot HUD TTS talk-back (`[tts].spoken_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsSpokenMode {
    /// Separate spoken track (`<spoken>...</spoken>`) with concise natural talk-back
    /// while the HUD displays full Markdown, plus a bounded fallback with a brief cue
    /// if the model omits `<spoken>`.
    #[default]
    Summary,
    /// Legacy literal read-aloud of the full sanitized display reply.
    Verbatim,
}

/// Pre-tool spoken acknowledgement strategy (`[tts].ack_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsAckMode {
    /// Prompt-guided LLM pre-tool `<spoken>` acknowledgement backed by a deterministic
    /// delayed tool-status fallback cue when the model jumps straight to a tool call.
    #[default]
    Auto,
    /// Prompt-guided LLM pre-tool `<spoken>` acknowledgement only (no deterministic fallback timer).
    LlmOnly,
    /// Deterministic delayed tool-status fallback cue only (omit LLM pre-tool ack guidance).
    FallbackOnly,
    /// Disable pre-tool spoken acknowledgements, fallback cues, and approval spoken cues.
    Off,
}

/// Curated Gemini 4 Antigravity model choices `(slug, display_label)`.
pub const COPILOT_MODEL_CHOICES: &[(&str, &str)] = &[
    ("gemini-4-hydrogen", "Hydrogen (Fast)"),
    ("gemini-helium", "Helium (Fast)"),
    ("gemini-4-carbon", "Carbon"),
    ("gemini-4-neon", "Neon (Smart)"),
];

/// Return a human-readable display name for a Gemini model slug.
#[must_use]
pub fn display_model_name(model: &str) -> String {
    let trimmed = model.trim();
    if let Some((_, label)) = COPILOT_MODEL_CHOICES
        .iter()
        .find(|(slug, _)| slug.eq_ignore_ascii_case(trimmed))
    {
        return (*label).to_string();
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("gemini-4-")
        && !rest.is_empty()
    {
        return title_case_slug(rest);
    }
    if let Some(rest) = lower.strip_prefix("gemini-helium-")
        && !rest.is_empty()
    {
        return format!("Helium {}", title_case_slug(rest));
    }
    if trimmed.is_empty() {
        "Unknown".to_string()
    } else {
        trimmed.to_string()
    }
}

fn title_case_slug(slug: &str) -> String {
    slug.split(['-', '_'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Validate that a model slug is non-empty, well-formed, and targets a Gemini model.
pub(crate) fn validate_gemini_model(field: &str, model: &str) -> Result<String, CopilotError> {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::Config(format!("{field} must not be empty")));
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err(CopilotError::Config(format!(
            "{field} {trimmed:?} must not contain whitespace or control characters"
        )));
    }
    let lower = trimmed.to_ascii_lowercase();
    if !lower.starts_with("gemini-") || lower.len() <= "gemini-".len() {
        return Err(CopilotError::Config(format!(
            "unsupported {field} {trimmed:?}: desktop-copilot only supports Gemini 4 Antigravity models (e.g. {DEFAULT_COPILOT_MODEL:?}, {DEFAULT_SMART_COPILOT_MODEL:?})"
        )));
    }
    Ok(trimmed.to_string())
}

/// Terminal sandbox & permission policy for `desktop-copilot`'s `agy acp` session.
///
/// Configured host-locally via `sandbox_mode` in `copilot.local.toml` (never synced across
/// fleet machines via `copilot.shared.toml`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    /// Default: OS terminal sandbox enabled (`mode = "auto"`). Commands run inside Seatbelt /
    /// namespaces by default; `agy` auto-evaluates safe read-only `BypassSandbox: true` commands
    /// and prompts via the HUD Allow/Deny strip for risky or irreversible actions.
    #[default]
    Auto,
    /// Strict review: OS terminal sandbox enabled (`mode = "default"`). Every command outside
    /// the sandbox prompts for explicit HUD approval unless covered by `sandbox_allow`.
    Review,
    /// Opt-in full bypass (`--dangerously-skip-permissions`): disables the OS terminal sandbox
    /// and permission prompts (blocking `schedule` timers remain hard-denied). Shows a visible
    /// HUD warning indicator.
    Bypass,
}

impl SandboxMode {
    /// Canonical lowercase string representation (`"auto"`, `"review"`, `"bypass"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Review => "review",
            Self::Bypass => "bypass",
        }
    }

    /// Corresponding ACP `session/set_config_option` `mode` value (`None` when `Bypass` passes
    /// `--dangerously-skip-permissions` instead).
    #[must_use]
    pub const fn acp_mode(self) -> Option<&'static str> {
        match self {
            Self::Auto => Some("auto"),
            Self::Review => Some("default"),
            Self::Bypass => None,
        }
    }

    /// Returns `true` iff this mode disables the OS terminal sandbox.
    #[must_use]
    pub const fn is_bypass(self) -> bool {
        matches!(self, Self::Bypass)
    }
}

impl fmt::Display for SandboxMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SandboxMode {
    type Err = CopilotError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "review" | "default" | "sandbox" => Ok(Self::Review),
            "bypass" => Ok(Self::Bypass),
            other => Err(CopilotError::Config(format!(
                "invalid sandbox_mode {other:?}; expected \"auto\", \"review\", or \"bypass\""
            ))),
        }
    }
}

/// Provenance marker tracking whether a defaulted config field (such as
/// `allowed_mcp_servers`) was explicitly set in config files without breaking
/// structural `PartialEq` round-trips on [`CopilotConfig`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ExplicitConfigFlag(pub(crate) bool);

impl PartialEq for ExplicitConfigFlag {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for ExplicitConfigFlag {}

/// Configuration for the Tier 2 desktop copilot runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "CopilotConfigDef")]
pub struct CopilotConfig {
    /// Root directory holding persistent copilot memory files.
    pub memory_dir: PathBuf,
    /// Markdown file storing standing user preferences and profile rules.
    pub profile_path: PathBuf,
    /// Directory storing reusable markdown playbooks (`<slug>.md`).
    pub playbooks_dir: PathBuf,
    /// JSON file storing live desk state (tracked threads, recent actions, last target).
    pub desk_state_path: PathBuf,
    /// SQLite database storing FTS5-indexed episodic memory records.
    pub history_db_path: PathBuf,
    /// Seconds of inactivity after which a parked warm `agy` session resets.
    pub idle_reset_secs: u64,
    /// Maximum number of recent action entries kept in `DeskState`.
    pub max_action_log: usize,
    /// Default reasoning effort level (`thought_level`) configured on `agy acp`.
    pub default_effort: LlmEffort,
    /// Default desktop host alias (`"local"` or a configured fleet peer).
    pub default_host: String,
    /// Optional global hotkey binding for summoning the copilot HUD.
    pub hotkey: Option<String>,
    /// Path to the official unmodified `agy` CLI binary used for warm `agy acp --stdio` sessions.
    pub agy_bin: PathBuf,
    /// Host-local sandbox & permission mode (`auto`, `review`, or `bypass`; default `auto`).
    #[serde(default)]
    pub sandbox_mode: SandboxMode,
    /// Legacy opt-in alias for `sandbox_mode = "bypass"` (passes `--dangerously-skip-permissions`
    /// to `agy`; never enabled by default).
    pub unsafe_skip_permissions: bool,
    /// Host-local list of validated Antigravity `permissions.allow` rules written exclusively into
    /// Copilot's isolated `antigravity-cli/settings.json` (e.g. `"command(gh)"`,
    /// `"read_file(/var/log/app)"`, `"write_file(/tmp/out)"`, `"read_url(example.com)"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sandbox_allow: Vec<String>,
    /// Primary Gemini 4 model slug for copilot sessions (default `"gemini-4-hydrogen"`).
    pub model: String,
    /// Smart Gemini 4 model slug for heavier reasoning (default `"gemini-4-neon"`).
    pub smart_model: String,
    /// Live context token threshold at which a warm session automatically resets.
    pub auto_reset_context_tokens: usize,
    /// Bounded readiness settle window (ms) after `session/new` before Turn 1
    /// when enabled remote HTTP MCP servers are configured (`0` disables).
    pub http_mcp_settle_ms: u64,
    /// Path to the `t3` CLI binary for monitoring/managing async coding threads.
    pub t3_bin: PathBuf,
    /// Path to the `board` CLI binary for work-board operations.
    pub board_bin: PathBuf,
    /// Per-command execution timeout for `t3`/`board` subprocesses, in seconds.
    pub cli_timeout_secs: u64,
    /// Maximum byte size retained from `t3`/`board` stdout/stderr before truncation.
    pub cli_max_output_bytes: usize,
    /// Emit non-blocking native OS notifications + HUD unread badge when tracked T3 threads
    /// settle or require user input (never steals focus or interrupts HUD chat).
    pub notify_on_thread_events: bool,
    /// Optional additional directories passed via `--add-dir` to `agy acp --stdio`
    /// (deduplicated against `memory_dir`; non-existent directories are skipped gracefully).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_add_dirs: Vec<PathBuf>,
    /// Launch `agy acp --stdio` against an isolated lean `--gemini-dir` (symlinking auth state
    /// only, omitting global developer `GEMINI.md`/skills, and filtering `mcp_config.json` to
    /// [`Self::allowed_mcp_servers`]) when `~/.gemini` auth state is present. Host-local setting.
    #[serde(default = "default_true")]
    pub isolated_gemini_dir: bool,
    /// Allowlist of MCP server names retained in the isolated `--gemini-dir` `mcp_config.json`
    /// (default `["desktop", "board"]`; `copilot` MCP is injected via ACP `session/new`).
    /// Host-local setting.
    #[serde(default = "default_allowed_mcp_servers")]
    pub allowed_mcp_servers: Vec<String>,
    /// Tracks whether `allowed_mcp_servers` was explicitly provided in config TOML so
    /// explicit overrides (such as `["desktop", "board"]`) are never augmented by
    /// legacy cockpit MCP fallback.
    #[serde(skip)]
    pub(crate) allowed_mcp_servers_explicit: ExplicitConfigFlag,
    /// Local OmniVoice 4-bit MLX Text-to-Speech talk-back configuration (`[tts]` in `copilot.toml`).
    #[serde(default)]
    pub tts: TtsConfig,
    /// Local SenseVoice + Silero VAD Speech-to-Text voice input configuration (`[stt]` in `copilot.toml`).
    #[serde(default)]
    pub stt: SttConfig,
    /// Standalone system-wide speech-to-text dictation configuration (`[dictation]` in `copilot.toml`).
    #[serde(default)]
    pub dictation: DictationConfig,
    /// Background thread watcher preferences (`[watcher]` in `copilot.toml`).
    #[serde(default)]
    pub watcher: CopilotWatcherConfig,
    /// Fleet Hub synchronization & server role configuration (`[hub]` in `copilot.local.toml`).
    #[serde(default)]
    pub hub: HubConfig,
    /// Canonical fleet host directory mapping host aliases to hostnames, T3 environment IDs,
    /// board device names, and capabilities (`[fleet_meta.<alias>]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fleet_meta: BTreeMap<String, FleetHostMeta>,
}

/// Background T3 thread watcher preferences (`[watcher]` in `copilot.toml`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotWatcherConfig {
    /// Default value for `notify_on_settle` when `threads(action:"watch")` omits
    /// `notify_on_settle` (default `false`).
    #[serde(default)]
    pub notify_on_settle_default: bool,
}

/// Strategy used by standalone dictation to insert transcribed text at the focused cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DictationInsertMethod {
    /// Write text to clipboard, send `Cmd+V`, wait `paste_settle_ms`, and optionally restore the
    /// previous clipboard string. Fastest and most reliable across CJK, Unicode, Electron, and
    /// native macOS apps.
    #[default]
    Paste,
    /// Inject text directly as chunked Unicode `CGEvent` keystrokes without touching the clipboard.
    Type,
}

/// Configuration for standalone system-wide dictation (`[dictation]` in `copilot.toml`).
///
/// Shares the lazy local SenseVoice + Silero VAD STT pipeline (`[stt]`) without loading a second
/// model copy, while keeping its hotkey, visual indicator, and output target completely separate
/// from the Copilot HUD conversation flow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DictationConfig {
    /// Whether standalone system-wide dictation is enabled (`0 MB` idle RAM).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Dedicated global hotkey to trigger system-wide dictation without conflicting with Copilot
    /// HUD (`option+space`) or Copilot Voice (`double_option`). Set `""` / `"none"` to disable.
    #[serde(
        default = "default_dictation_hotkey",
        deserialize_with = "deserialize_optional_stt_hotkey"
    )]
    pub hotkey: Option<String>,
    /// Gesture mode for the global dictation hotkey (`"hybrid"`, `"toggle"`, or `"push_to_talk"`).
    #[serde(default)]
    pub mode: SttInputMode,
    /// Text insertion mechanism at the focused cursor (`"paste"` or `"type"`).
    #[serde(default)]
    pub insert_method: DictationInsertMethod,
    /// Restore the previous plain-text clipboard contents after `Cmd+V` settles (`paste` mode).
    #[serde(default = "default_true")]
    pub restore_clipboard: bool,
    /// Delay (ms) after posting `Cmd+V` before restoring the clipboard (`50..=1500`; default `180`).
    #[serde(default = "default_dictation_paste_settle_ms")]
    pub paste_settle_ms: u64,
    /// Append a single trailing space after each non-empty dictated insertion.
    #[serde(default)]
    pub trailing_space: bool,
    /// Maximum number of recent standalone dictation entries retained on disk (`0..=5000`,
    /// default `200`; `0` disables history persistence).
    #[serde(default = "default_dictation_history_max_entries")]
    pub history_max_entries: usize,
    /// Retention window in days for standalone dictation history (`0..=3650`, default `30`;
    /// `0` disables age-based pruning).
    #[serde(default = "default_dictation_history_retention_days")]
    pub history_retention_days: u32,
    /// Optional host-local override path for `dictation-history.jsonl` (defaults to
    /// `~/.local/state/agent-desktop/dictation-history.jsonl`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_expanded_path"
    )]
    pub history_path: Option<PathBuf>,
}

fn default_dictation_hotkey() -> Option<String> {
    Some(DEFAULT_DICTATION_HOTKEY.to_string())
}

const fn default_dictation_paste_settle_ms() -> u64 {
    DEFAULT_DICTATION_PASTE_SETTLE_MS
}

const fn default_dictation_history_max_entries() -> usize {
    DEFAULT_DICTATION_HISTORY_MAX_ENTRIES
}

const fn default_dictation_history_retention_days() -> u32 {
    DEFAULT_DICTATION_HISTORY_RETENTION_DAYS
}

impl Default for DictationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            hotkey: default_dictation_hotkey(),
            mode: SttInputMode::Hybrid,
            insert_method: DictationInsertMethod::Paste,
            restore_clipboard: true,
            paste_settle_ms: DEFAULT_DICTATION_PASTE_SETTLE_MS,
            trailing_space: false,
            history_max_entries: DEFAULT_DICTATION_HISTORY_MAX_ENTRIES,
            history_retention_days: DEFAULT_DICTATION_HISTORY_RETENTION_DAYS,
            history_path: None,
        }
    }
}

impl DictationConfig {
    /// Validate standalone dictation configuration invariants at config-load boundaries.
    pub fn validate(&self) -> Result<(), CopilotError> {
        if let Some(hotkey) = normalize_optional_stt_hotkey(self.hotkey.clone())
            && parse_double_tap_modifier_hotkey(&hotkey).is_none()
        {
            desktop_proto::parse_key_combo(&hotkey, cfg!(target_os = "macos")).map_err(|err| {
                CopilotError::Config(format!("invalid dictation.hotkey {hotkey:?}: {err}"))
            })?;
        }
        if !(MIN_DICTATION_PASTE_SETTLE_MS..=MAX_DICTATION_PASTE_SETTLE_MS)
            .contains(&self.paste_settle_ms)
        {
            return Err(CopilotError::Config(format!(
                "dictation.paste_settle_ms must be within {MIN_DICTATION_PASTE_SETTLE_MS}..={MAX_DICTATION_PASTE_SETTLE_MS} (got {})",
                self.paste_settle_ms
            )));
        }
        if self.history_max_entries > MAX_DICTATION_HISTORY_MAX_ENTRIES {
            return Err(CopilotError::Config(format!(
                "dictation.history_max_entries must be <= {MAX_DICTATION_HISTORY_MAX_ENTRIES} (got {})",
                self.history_max_entries
            )));
        }
        if self.history_retention_days > MAX_DICTATION_HISTORY_RETENTION_DAYS {
            return Err(CopilotError::Config(format!(
                "dictation.history_retention_days must be <= {MAX_DICTATION_HISTORY_RETENTION_DAYS} (got {})",
                self.history_retention_days
            )));
        }
        if let Some(path) = &self.history_path
            && path.as_os_str().to_string_lossy().trim().is_empty()
        {
            return Err(CopilotError::Config(
                "dictation.history_path must not be empty or whitespace".to_string(),
            ));
        }
        Ok(())
    }
}

/// Return `true` when two user-facing hotkey specs resolve to the exact same trigger
/// (handling aliases such as `"alt+space"` vs `"option+space"` and `"double_opt"` vs `"double-alt"`).
#[must_use]
pub fn hotkeys_conflict(lhs: &str, rhs: &str) -> bool {
    if let (Some(a), Some(b)) = (
        parse_double_tap_modifier_hotkey(lhs),
        parse_double_tap_modifier_hotkey(rhs),
    ) {
        return a == b;
    }
    if let (Ok(a), Ok(b)) = (
        desktop_proto::parse_key_combo(lhs, cfg!(target_os = "macos")),
        desktop_proto::parse_key_combo(rhs, cfg!(target_os = "macos")),
    ) {
        return a == b;
    }
    false
}

/// Normalize a recognized dictation utterance prior to cursor insertion.
///
/// Trims leading/trailing whitespace, returns `None` when nothing remains, and optionally
/// appends a single trailing space when `trailing_space` is enabled.
#[must_use]
pub fn format_dictated_text(raw: &str, trailing_space: bool) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trailing_space {
        Some(format!("{trimmed} "))
    } else {
        Some(trimmed.to_string())
    }
}

/// Participation role for fleet-wide Copilot memory and state synchronization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubRole {
    /// Host-local Copilot only (default; zero network sync).
    #[default]
    Standalone,
    /// Always-on canonical Hub serving `/v1/copilot/*` over Tailscale HTTP + NDJSON.
    Hub,
    /// Offline-first spoke mirroring the Hub locally and syncing via write-through outbox + NDJSON.
    Spoke,
}

impl HubRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standalone => "standalone",
            Self::Hub => "hub",
            Self::Spoke => "spoke",
        }
    }
}

impl fmt::Display for HubRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for fleet-wide Copilot Hub / Spoke operation (`[hub]` in `copilot.local.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubConfig {
    /// Fleet role (`standalone`, `hub`, or `spoke`).
    #[serde(default)]
    pub role: HubRole,
    /// Canonical fleet alias for this machine (e.g. `"mac-a"`, `"mac-b"`, `"hub"`).
    /// Used to normalize `"local"` before writing shared state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_alias: Option<String>,
    /// Hub base URL or `host[:port]` for `spoke` mode (e.g. `"http://100.64.0.2:9488"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Bind address for `hub` mode (`"tailscale"` or an explicit Tailscale/loopback IP).
    #[serde(default = "default_hub_bind")]
    pub bind: String,
    /// TCP port for `hub` mode (default `9488`).
    #[serde(default = "default_hub_port")]
    pub port: u16,
    /// Inline bearer token (prefer `token_file` with `0600` permissions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    /// Path to a `0600` file containing the bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_file: Option<String>,
    /// Verify remote Tailscale peers belong to our own tailnet via `tailscale whois`.
    #[serde(default = "default_true")]
    pub require_tailscale: bool,
    /// Refuse binding non-Tailscale / non-loopback addresses unless explicitly set `true`.
    #[serde(default)]
    pub allow_non_tailscale: bool,
    /// Optional explicit SQLite path for `hub.db` in `hub` mode.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_expanded_path"
    )]
    pub db_path: Option<PathBuf>,
    /// Connect timeout (ms) for spoke-to-hub HTTP calls (default `5000`).
    #[serde(default = "default_hub_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
    /// Periodic fallback reconciliation interval (seconds) when the NDJSON stream is disconnected
    /// (default `30`); relaxed to `(sync_interval_secs * 10).clamp(300, 3600)` while connected.
    #[serde(default = "default_hub_sync_interval_secs")]
    pub sync_interval_secs: u64,
}

impl Default for HubConfig {
    fn default() -> Self {
        Self {
            role: HubRole::Standalone,
            host_alias: None,
            url: None,
            bind: default_hub_bind(),
            port: DEFAULT_HUB_PORT,
            token: None,
            token_file: None,
            require_tailscale: true,
            allow_non_tailscale: false,
            db_path: None,
            connect_timeout_ms: DEFAULT_HUB_CONNECT_TIMEOUT_MS,
            sync_interval_secs: DEFAULT_HUB_SYNC_INTERVAL_SECS,
        }
    }
}

impl HubConfig {
    /// Normalized `http://host:port` base URL when `url` is configured.
    #[must_use]
    pub fn normalized_url(&self) -> Option<String> {
        let raw = self.url.as_deref()?.trim().trim_end_matches('/');
        if raw.is_empty() {
            return None;
        }
        if raw.starts_with("http://") || raw.starts_with("https://") {
            return Some(raw.to_string());
        }
        let has_port = (raw.contains(':') && !raw.starts_with('['))
            || (raw.starts_with('[') && raw.contains("]:"));
        if has_port {
            Some(format!("http://{raw}"))
        } else {
            Some(format!("http://{raw}:{DEFAULT_HUB_PORT}"))
        }
    }

    /// Resolve the canonical host alias if explicitly set and non-empty.
    #[must_use]
    pub fn canonical_host_alias(&self) -> Option<&str> {
        self.host_alias
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("local"))
    }

    /// Resolve `hub.db` storage path (explicit `db_path` or `<memory_dir>/hub.db`).
    #[must_use]
    pub fn effective_db_path(&self, memory_dir: &Path) -> PathBuf {
        self.db_path
            .clone()
            .unwrap_or_else(|| memory_dir.join("hub.db"))
    }

    /// Validate Hub/Spoke configuration invariants.
    pub fn validate(&self) -> Result<(), CopilotError> {
        if let Some(alias) = self.host_alias.as_deref() {
            let trimmed = alias.trim();
            if trimmed.is_empty()
                || trimmed.len() > 64
                || !trimmed
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            {
                return Err(CopilotError::Config(format!(
                    "hub.host_alias {alias:?} must be 1..=64 ASCII alphanumeric/dash/underscore/dot characters"
                )));
            }
        }
        if self.port == 0 {
            return Err(CopilotError::Config(
                "hub.port must be within 1..=65535".into(),
            ));
        }
        if !(MIN_HUB_CONNECT_TIMEOUT_MS..=MAX_HUB_CONNECT_TIMEOUT_MS)
            .contains(&self.connect_timeout_ms)
        {
            return Err(CopilotError::Config(format!(
                "hub.connect_timeout_ms must be within {MIN_HUB_CONNECT_TIMEOUT_MS}..={MAX_HUB_CONNECT_TIMEOUT_MS} (got {})",
                self.connect_timeout_ms
            )));
        }
        if !(MIN_HUB_SYNC_INTERVAL_SECS..=MAX_HUB_SYNC_INTERVAL_SECS)
            .contains(&self.sync_interval_secs)
        {
            return Err(CopilotError::Config(format!(
                "hub.sync_interval_secs must be within {MIN_HUB_SYNC_INTERVAL_SECS}..={MAX_HUB_SYNC_INTERVAL_SECS} (got {})",
                self.sync_interval_secs
            )));
        }
        if self.role == HubRole::Spoke && self.normalized_url().is_none() {
            return Err(CopilotError::Config(
                "hub.role = \"spoke\" requires a non-empty hub.url".into(),
            ));
        }
        if self.role == HubRole::Hub && self.bind.trim().is_empty() {
            return Err(CopilotError::Config(
                "hub.bind must not be empty when hub.role = \"hub\"".into(),
            ));
        }
        Ok(())
    }
}

/// Canonical fleet metadata for a single host alias (`[fleet_meta.<alias>]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetHostMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t3_environment_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_device: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
}

fn default_hub_bind() -> String {
    "tailscale".to_string()
}

const fn default_hub_port() -> u16 {
    DEFAULT_HUB_PORT
}

const fn default_hub_connect_timeout_ms() -> u64 {
    DEFAULT_HUB_CONNECT_TIMEOUT_MS
}

const fn default_hub_sync_interval_secs() -> u64 {
    DEFAULT_HUB_SYNC_INTERVAL_SECS
}

fn deserialize_optional_expanded_path<'de, D>(deserializer: D) -> Result<Option<PathBuf>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Option::<PathBuf>::deserialize(deserializer)?;
    Ok(raw.map(expand_tilde_path))
}

/// Configuration for local SenseVoice + Silero VAD voice input (`[stt]` in `copilot.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttConfig {
    /// Whether local voice input controls & hotkey are enabled (0 MB RAM & 0% CPU until invoked).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// When `true` (default), transcribed utterances dispatch directly into `AgyStreamSession`;
    /// when `false`, fills the HUD composer box for review before pressing Enter.
    #[serde(default = "default_true")]
    pub auto_submit: bool,
    /// When `true` (default), ignore trivial hesitation/filler-only utterances (e.g. `"呃。"`,
    /// `"嗯."`, `"um..."`) instead of dispatching them to the LLM or composer, while keeping
    /// genuine short confirmations (`"好"`, `"对"`, `"yes"`, `"ok"`, `"stop"`) intact.
    #[serde(default = "default_true")]
    pub filter_filler_utterances: bool,
    /// Global background hotkey to trigger voice input even when HUD is hidden/unfocused
    /// (set `hotkey = ""` in `copilot.toml` to disable).
    #[serde(
        default = "default_stt_hotkey",
        deserialize_with = "deserialize_optional_stt_hotkey"
    )]
    pub hotkey: Option<String>,
    /// Gesture mode for the global voice hotkey (`"hybrid"`, `"toggle"`, or `"push_to_talk"`).
    #[serde(default)]
    pub mode: SttInputMode,
    /// Directory containing SenseVoice INT8 folder and `silero_vad.onnx`
    /// (default `~/.local/share/agent-desktop/models`, overridable via `DESKTOP_COPILOT_MODELS_DIR`).
    #[serde(
        default = "default_stt_models_dir",
        deserialize_with = "deserialize_expanded_path"
    )]
    pub models_dir: PathBuf,
    /// ONNX Runtime CPU threads used by SenseVoice (`1..=16`, default `4`).
    #[serde(default = "default_stt_threads")]
    pub threads: u32,
    /// Idle timeout (seconds) before unloading SenseVoice + Silero VAD to reclaim ~570 MB RSS.
    #[serde(default = "default_stt_idle_unload_secs")]
    pub idle_unload_secs: u64,
    /// Silero VAD speech probability threshold in percent (`1..=99`; default `30` => `0.30`).
    #[serde(default = "default_stt_vad_threshold_percent")]
    pub vad_threshold_percent: u8,
    /// Trailing silence duration (ms) before Silero VAD closes a speech segment (default `1000`).
    #[serde(default = "default_stt_min_silence_ms")]
    pub min_silence_ms: u32,
    /// Post-segment continuation grace window (ms) in hands-free toggle mode before auto-sending
    /// (`0..=5000`; default `600`, cancelled automatically if speech resumes).
    #[serde(default = "default_stt_pause_grace_ms")]
    pub pause_grace_ms: u32,
    /// Minimum speech duration (ms) for Silero VAD to emit a segment (default `200`).
    #[serde(default = "default_stt_min_speech_ms")]
    pub min_speech_ms: u32,
    /// Maximum single-segment duration (ms) before Silero VAD forces a split (default `15000`).
    #[serde(default = "default_stt_max_speech_ms")]
    pub max_speech_ms: u32,
    /// Pre-roll ring buffer duration (ms) prepended at VAD onset (default `400` = 6,400 samples @ 16 kHz).
    #[serde(default = "default_stt_preroll_ms")]
    pub preroll_ms: u32,
}

fn default_stt_hotkey() -> Option<String> {
    Some(DEFAULT_STT_HOTKEY.to_string())
}

fn deserialize_optional_stt_hotkey<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw: Option<String> = Option::deserialize(deserializer)?;
    Ok(normalize_optional_stt_hotkey(raw))
}

fn normalize_optional_stt_hotkey(raw: Option<String>) -> Option<String> {
    let trimmed = raw?.trim().to_string();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("off")
    {
        None
    } else {
        Some(trimmed)
    }
}

fn deserialize_expanded_path<'de, D>(deserializer: D) -> Result<PathBuf, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = PathBuf::deserialize(deserializer)?;
    Ok(expand_tilde_path(raw))
}

/// Expand a leading `~` or `~/` against the user's home directory so copied TOML config
/// examples like `"~/.local/share/agent-desktop/models"` resolve cleanly even when launched
/// from `/` under `launchd`.
#[must_use]
pub(crate) fn expand_tilde_path(path: PathBuf) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path;
    };
    let trimmed = raw.trim();
    if trimmed == "~" {
        return default_home_dir();
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        return default_home_dir().join(rest);
    }
    path
}

/// Resolve the default local STT models directory (`DESKTOP_COPILOT_MODELS_DIR` if set,
/// else `~/.local/share/agent-desktop/models`).
#[must_use]
pub fn default_stt_models_dir() -> PathBuf {
    if let Ok(raw) = std::env::var(DESKTOP_COPILOT_MODELS_DIR_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return expand_tilde_path(PathBuf::from(trimmed));
        }
    }
    default_home_dir()
        .join(".local")
        .join("share")
        .join("agent-desktop")
        .join("models")
}

const fn default_stt_threads() -> u32 {
    DEFAULT_STT_THREADS
}

const fn default_stt_idle_unload_secs() -> u64 {
    DEFAULT_STT_IDLE_UNLOAD_SECS
}

const fn default_stt_vad_threshold_percent() -> u8 {
    DEFAULT_STT_VAD_THRESHOLD_PERCENT
}

const fn default_stt_min_silence_ms() -> u32 {
    DEFAULT_STT_MIN_SILENCE_MS
}

const fn default_stt_pause_grace_ms() -> u32 {
    DEFAULT_STT_PAUSE_GRACE_MS
}

const fn default_stt_min_speech_ms() -> u32 {
    DEFAULT_STT_MIN_SPEECH_MS
}

const fn default_stt_max_speech_ms() -> u32 {
    DEFAULT_STT_MAX_SPEECH_MS
}

const fn default_stt_preroll_ms() -> u32 {
    DEFAULT_STT_PREROLL_MS
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            auto_submit: true,
            filter_filler_utterances: true,
            hotkey: default_stt_hotkey(),
            mode: SttInputMode::Hybrid,
            models_dir: default_stt_models_dir(),
            threads: DEFAULT_STT_THREADS,
            idle_unload_secs: DEFAULT_STT_IDLE_UNLOAD_SECS,
            vad_threshold_percent: DEFAULT_STT_VAD_THRESHOLD_PERCENT,
            min_silence_ms: DEFAULT_STT_MIN_SILENCE_MS,
            pause_grace_ms: DEFAULT_STT_PAUSE_GRACE_MS,
            min_speech_ms: DEFAULT_STT_MIN_SPEECH_MS,
            max_speech_ms: DEFAULT_STT_MAX_SPEECH_MS,
            preroll_ms: DEFAULT_STT_PREROLL_MS,
        }
    }
}

/// Bare modifier key supported as a double-tap global voice trigger (e.g. `double_option` / `⌥⌥`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoubleTapModifier {
    Option,
    Command,
    Control,
    Shift,
}

/// Parse a double-tap bare modifier trigger string (e.g. `"double_option"`, `"double-alt"`,
/// `"option+option"`, `"double_command"`, `"double_control"`, `"double_shift"`).
///
/// Shared by [`SttConfig::validate`] and the macOS HUD trigger parser so config validation
/// and runtime keybind parsing never diverge.
#[must_use]
pub fn parse_double_tap_modifier_hotkey(raw: &str) -> Option<DoubleTapModifier> {
    let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "double_option" | "double_opt" | "double_alt" | "option+option" | "opt+opt" | "alt+alt" => {
            Some(DoubleTapModifier::Option)
        }
        "double_command" | "double_cmd" | "command+command" | "cmd+cmd" => {
            Some(DoubleTapModifier::Command)
        }
        "double_control" | "double_ctrl" | "control+control" | "ctrl+ctrl" => {
            Some(DoubleTapModifier::Control)
        }
        "double_shift" | "shift+shift" => Some(DoubleTapModifier::Shift),
        _ => None,
    }
}

impl SttConfig {
    /// Idle unload timeout as a [`Duration`].
    #[must_use]
    pub fn idle_unload_duration(&self) -> Duration {
        Duration::from_secs(self.idle_unload_secs)
    }

    /// Silero VAD probability threshold as `f32` (`0.01..=0.99`).
    #[must_use]
    pub fn vad_threshold(&self) -> f32 {
        f32::from(self.vad_threshold_percent) / 100.0
    }

    /// Minimum silence duration in seconds (`min_silence_ms / 1000.0`).
    #[must_use]
    pub fn min_silence_secs(&self) -> f32 {
        (self.min_silence_ms as f32) / 1000.0
    }

    /// Post-segment continuation grace window as a [`Duration`].
    #[must_use]
    pub fn pause_grace_duration(&self) -> Duration {
        Duration::from_millis(u64::from(self.pause_grace_ms))
    }

    /// Minimum speech duration in seconds (`min_speech_ms / 1000.0`).
    #[must_use]
    pub fn min_speech_secs(&self) -> f32 {
        (self.min_speech_ms as f32) / 1000.0
    }

    /// Maximum single-segment speech duration in seconds (`max_speech_ms / 1000.0`).
    #[must_use]
    pub fn max_speech_secs(&self) -> f32 {
        (self.max_speech_ms as f32) / 1000.0
    }

    /// Pre-roll ring buffer length in 16 kHz mono samples (`400 ms` => `6,400`).
    #[must_use]
    pub fn preroll_samples(&self) -> usize {
        ((u64::from(self.preroll_ms) * 16_000) / 1_000) as usize
    }

    /// Validate STT configuration invariants at startup or config-load boundaries.
    pub fn validate(&self) -> Result<(), CopilotError> {
        validate_non_empty_path("stt.models_dir", &self.models_dir)?;
        if let Some(hotkey) = normalize_optional_stt_hotkey(self.hotkey.clone())
            && parse_double_tap_modifier_hotkey(&hotkey).is_none()
        {
            desktop_proto::parse_key_combo(&hotkey, cfg!(target_os = "macos")).map_err(|err| {
                CopilotError::Config(format!("invalid stt.hotkey {hotkey:?}: {err}"))
            })?;
        }
        if self.threads == 0 || self.threads > MAX_STT_THREADS {
            return Err(CopilotError::Config(format!(
                "stt.threads must be within 1..={MAX_STT_THREADS} (got {})",
                self.threads
            )));
        }
        if self.idle_unload_secs == 0 {
            return Err(CopilotError::Config(
                "stt.idle_unload_secs must be greater than 0".into(),
            ));
        }
        if !(1..=99).contains(&self.vad_threshold_percent) {
            return Err(CopilotError::Config(format!(
                "stt.vad_threshold_percent must be within 1..=99 (got {})",
                self.vad_threshold_percent
            )));
        }
        if !(50..=5_000).contains(&self.min_silence_ms) {
            return Err(CopilotError::Config(format!(
                "stt.min_silence_ms must be within 50..=5000 (got {})",
                self.min_silence_ms
            )));
        }
        if self.pause_grace_ms > 5_000 {
            return Err(CopilotError::Config(format!(
                "stt.pause_grace_ms must be within 0..=5000 (got {})",
                self.pause_grace_ms
            )));
        }
        if !(50..=5_000).contains(&self.min_speech_ms) {
            return Err(CopilotError::Config(format!(
                "stt.min_speech_ms must be within 50..=5000 (got {})",
                self.min_speech_ms
            )));
        }
        if !(1_000..=60_000).contains(&self.max_speech_ms)
            || self.max_speech_ms <= self.min_speech_ms
        {
            return Err(CopilotError::Config(format!(
                "stt.max_speech_ms must be within 1000..=60000 and > min_speech_ms (got {})",
                self.max_speech_ms
            )));
        }
        if self.preroll_ms > 2_000 {
            return Err(CopilotError::Config(format!(
                "stt.preroll_ms must be <= 2000 (got {})",
                self.preroll_ms
            )));
        }
        Ok(())
    }
}

/// Configuration for local OmniVoice 4-bit MLX TTS talk-back (`[tts]` in `copilot.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsConfig {
    /// Whether Copilot HUD automatically speaks streamed replies aloud (toggled by Speak/Mute).
    #[serde(default)]
    pub enabled: bool,
    /// HuggingFace MLX model repo loaded by the OmniVoice worker.
    #[serde(default = "default_tts_model")]
    pub model: String,
    /// Number of OmniVoice diffusion steps (`1..=32`; default `8` for sub-second TTFA on M3).
    #[serde(default = "default_tts_steps")]
    pub steps: u32,
    /// Normalize digits, versions (`v0.4.2`), and percentages into spoken language words before TTS.
    #[serde(default = "default_true")]
    pub normalize_digits: bool,
    /// Idle timeout in seconds before shutting down the OmniVoice MLX worker (returning idle RSS to 0 MB).
    #[serde(default = "default_tts_idle_unload_secs")]
    pub idle_unload_secs: u64,
    /// Private directory holding optional `voice-refs.json`, `ref-en.wav`, and `ref-zh.wav` clips.
    #[serde(default = "default_tts_voice_dir")]
    pub voice_dir: PathBuf,
    /// Voice Design fallback instruction when private reference clips are absent.
    #[serde(default = "default_tts_voice_design_instruct")]
    pub voice_design_instruct: String,
    /// Path to `uv` used to launch/provision the Python 3.12 MLX OmniVoice worker.
    #[serde(default = "default_uv_bin")]
    pub uv_bin: PathBuf,
    /// Optional path to the persistent Python virtual environment for OmniVoice MLX
    /// (default `~/.local/share/agent-desktop/tts-venv`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_expanded_path"
    )]
    pub venv_dir: Option<PathBuf>,
    /// Optional path to the persistent HuggingFace Hub cache directory passed as
    /// `HF_HUB_CACHE` to the OmniVoice worker (default `~/.local/share/agent-desktop/models/hf-cache`,
    /// overridable via `DESKTOP_COPILOT_TTS_HF_CACHE_DIR` or `HF_HUB_CACHE`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_expanded_path"
    )]
    pub hf_cache_dir: Option<PathBuf>,
    /// Python version passed to `uv venv` / `uv run --python <version>` (default `"3.12"`).
    #[serde(default = "default_tts_python_version")]
    pub python_version: String,
    /// Coalesce streaming clauses shorter than this many characters before synthesizing.
    #[serde(default = "default_tts_min_clause_chars")]
    pub min_clause_chars: usize,
    /// Expected PCM sample rate (Hz) produced by OmniVoice (default `24_000`).
    #[serde(default = "default_tts_sample_rate")]
    pub sample_rate: u32,
    /// Spoken-track strategy (`"summary"` dual-track vs `"verbatim"` full read-aloud).
    #[serde(default)]
    pub spoken_mode: TtsSpokenMode,
    /// Maximum characters mirrored to speech in `"summary"` mode when the model omits `<spoken>`.
    #[serde(default = "default_tts_max_fallback_chars")]
    pub max_fallback_chars: usize,
    /// Pre-tool spoken acknowledgement mode (`"auto"`, `"llm_only"`, `"fallback_only"`, `"off"`).
    #[serde(default)]
    pub ack_mode: TtsAckMode,
    /// Delay (ms) before emitting a deterministic tool-status fallback cue if the model
    /// emits no pre-tool speech (`0` disables the timer; otherwise `200..=15_000`).
    #[serde(default = "default_tts_ack_fallback_delay_ms")]
    pub ack_fallback_delay_ms: u64,
    /// Staleness TTL (ms) after which a queued ephemeral ack is dropped instead of spoken.
    #[serde(default = "default_tts_ack_max_age_ms")]
    pub ack_max_age_ms: u64,
    /// Minimum cooldown (seconds) between mid-chain ephemeral progress utterances.
    #[serde(default = "default_tts_progress_cooldown_secs")]
    pub progress_cooldown_secs: u64,
}

fn default_tts_model() -> String {
    DEFAULT_TTS_MODEL.to_string()
}

const fn default_tts_steps() -> u32 {
    DEFAULT_TTS_STEPS
}

const fn default_true() -> bool {
    true
}

const fn default_tts_idle_unload_secs() -> u64 {
    DEFAULT_TTS_IDLE_UNLOAD_SECS
}

fn default_tts_voice_dir() -> PathBuf {
    default_home_dir()
        .join(".config")
        .join("agent-desktop")
        .join("voice")
}

fn default_tts_voice_design_instruct() -> String {
    DEFAULT_TTS_VOICE_DESIGN_INSTRUCT.to_string()
}

fn default_uv_candidates(home: &Path) -> [PathBuf; 4] {
    [
        home.join(".local").join("bin").join("uv"),
        home.join(".cargo").join("bin").join("uv"),
        PathBuf::from("/opt/homebrew/bin/uv"),
        PathBuf::from("/usr/local/bin/uv"),
    ]
}

fn default_uv_bin() -> PathBuf {
    let home = default_home_dir();
    let configured = home.join(".local").join("bin").join("uv");
    resolve_executable(&configured, "uv", &default_uv_candidates(&home))
}

/// Resolve the default persistent OmniVoice TTS Python virtual environment directory
/// (`~/.local/share/agent-desktop/tts-venv`), consistent with [`default_stt_models_dir`].
#[must_use]
pub fn default_tts_venv_dir() -> PathBuf {
    default_home_dir()
        .join(".local")
        .join("share")
        .join("agent-desktop")
        .join("tts-venv")
}

/// Resolve the default persistent HuggingFace Hub cache directory for OmniVoice weights:
/// `DESKTOP_COPILOT_TTS_HF_CACHE_DIR` if set, else `HF_HUB_CACHE` if set, else
/// `~/.local/share/agent-desktop/models/hf-cache`.
#[must_use]
pub fn default_tts_hf_cache_dir() -> PathBuf {
    let custom_env = std::env::var(DESKTOP_COPILOT_TTS_HF_CACHE_DIR_ENV).ok();
    let hf_env = std::env::var(HF_HUB_CACHE_ENV).ok();
    resolve_tts_hf_cache_dir(
        None,
        custom_env.as_deref(),
        hf_env.as_deref(),
        &default_home_dir(),
    )
}

/// Resolve the legacy generic HuggingFace Hub cache directory (`~/.cache/huggingface/hub`,
/// or `$XDG_CACHE_HOME/huggingface/hub` when `XDG_CACHE_HOME` is set).
#[must_use]
pub fn default_legacy_hf_hub_cache_dir() -> PathBuf {
    if let Ok(raw) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return expand_tilde_path(PathBuf::from(trimmed))
                .join("huggingface")
                .join("hub");
        }
    }
    default_home_dir()
        .join(".cache")
        .join("huggingface")
        .join("hub")
}

/// Deterministic helper resolving OmniVoice's effective `HF_HUB_CACHE` directory:
/// explicit `TtsConfig::hf_cache_dir` -> `DESKTOP_COPILOT_TTS_HF_CACHE_DIR` -> `HF_HUB_CACHE`
/// -> `<home_dir>/.local/share/agent-desktop/models/hf-cache`.
#[must_use]
pub fn resolve_tts_hf_cache_dir(
    configured: Option<&Path>,
    custom_env: Option<&str>,
    hf_env: Option<&str>,
    home_dir: &Path,
) -> PathBuf {
    if let Some(path) = configured {
        return expand_tilde_path(path.to_path_buf());
    }
    for env_val in [custom_env, hf_env].into_iter().flatten() {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return expand_tilde_path(PathBuf::from(trimmed));
        }
    }
    home_dir
        .join(".local")
        .join("share")
        .join("agent-desktop")
        .join("models")
        .join("hf-cache")
}

fn default_tts_python_version() -> String {
    DEFAULT_TTS_PYTHON_VERSION.to_string()
}

const fn default_tts_min_clause_chars() -> usize {
    DEFAULT_TTS_MIN_CLAUSE_CHARS
}

const fn default_tts_sample_rate() -> u32 {
    DEFAULT_TTS_SAMPLE_RATE
}

const fn default_tts_max_fallback_chars() -> usize {
    DEFAULT_TTS_MAX_FALLBACK_CHARS
}

const fn default_tts_ack_fallback_delay_ms() -> u64 {
    DEFAULT_TTS_ACK_FALLBACK_DELAY_MS
}

const fn default_tts_ack_max_age_ms() -> u64 {
    DEFAULT_TTS_ACK_MAX_AGE_MS
}

const fn default_tts_progress_cooldown_secs() -> u64 {
    DEFAULT_TTS_PROGRESS_COOLDOWN_SECS
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model: default_tts_model(),
            steps: DEFAULT_TTS_STEPS,
            normalize_digits: true,
            idle_unload_secs: DEFAULT_TTS_IDLE_UNLOAD_SECS,
            voice_dir: default_tts_voice_dir(),
            voice_design_instruct: default_tts_voice_design_instruct(),
            uv_bin: default_uv_bin(),
            venv_dir: None,
            hf_cache_dir: None,
            python_version: default_tts_python_version(),
            min_clause_chars: DEFAULT_TTS_MIN_CLAUSE_CHARS,
            sample_rate: DEFAULT_TTS_SAMPLE_RATE,
            spoken_mode: TtsSpokenMode::Summary,
            max_fallback_chars: DEFAULT_TTS_MAX_FALLBACK_CHARS,
            ack_mode: TtsAckMode::Auto,
            ack_fallback_delay_ms: DEFAULT_TTS_ACK_FALLBACK_DELAY_MS,
            ack_max_age_ms: DEFAULT_TTS_ACK_MAX_AGE_MS,
            progress_cooldown_secs: DEFAULT_TTS_PROGRESS_COOLDOWN_SECS,
        }
    }
}

impl TtsConfig {
    /// Resolve the persistent OmniVoice TTS virtual environment directory (`venv_dir`
    /// if configured, else [`default_tts_venv_dir`]).
    #[must_use]
    pub fn effective_venv_dir(&self) -> PathBuf {
        self.venv_dir.clone().unwrap_or_else(default_tts_venv_dir)
    }

    /// Resolve the persistent HuggingFace Hub cache directory passed as `HF_HUB_CACHE`
    /// to the OmniVoice worker (`hf_cache_dir` -> `DESKTOP_COPILOT_TTS_HF_CACHE_DIR` ->
    /// `HF_HUB_CACHE` -> `~/.local/share/agent-desktop/models/hf-cache`).
    #[must_use]
    pub fn effective_hf_cache_dir(&self) -> PathBuf {
        let custom_env = std::env::var(DESKTOP_COPILOT_TTS_HF_CACHE_DIR_ENV).ok();
        let hf_env = std::env::var(HF_HUB_CACHE_ENV).ok();
        resolve_tts_hf_cache_dir(
            self.hf_cache_dir.as_deref(),
            custom_env.as_deref(),
            hf_env.as_deref(),
            &default_home_dir(),
        )
    }

    /// Idle unload timeout as a [`Duration`].
    #[must_use]
    pub fn idle_unload_duration(&self) -> Duration {
        Duration::from_secs(self.idle_unload_secs)
    }

    /// Ephemeral ack staleness TTL as a [`Duration`].
    #[must_use]
    pub fn ack_max_age_duration(&self) -> Duration {
        Duration::from_millis(self.ack_max_age_ms)
    }

    /// Mid-chain ephemeral progress cooldown as a [`Duration`].
    #[must_use]
    pub fn progress_cooldown_duration(&self) -> Duration {
        Duration::from_secs(self.progress_cooldown_secs)
    }

    /// Validate TTS configuration invariants at startup or config-load boundaries.
    pub fn validate(&self) -> Result<(), CopilotError> {
        let model = self.model.trim();
        if model.is_empty()
            || model
                .chars()
                .any(|ch| ch.is_whitespace() || ch.is_control())
        {
            return Err(CopilotError::Config(format!(
                "tts.model {:?} must be non-empty without whitespace or control characters",
                self.model
            )));
        }
        if self.steps == 0 || self.steps > MAX_TTS_STEPS {
            return Err(CopilotError::Config(format!(
                "tts.steps must be within 1..={MAX_TTS_STEPS} (got {})",
                self.steps
            )));
        }
        if self.idle_unload_secs == 0 {
            return Err(CopilotError::Config(
                "tts.idle_unload_secs must be greater than 0".into(),
            ));
        }
        validate_non_empty_path("tts.voice_dir", &self.voice_dir)?;
        validate_non_empty_path("tts.uv_bin", &self.uv_bin)?;
        if let Some(ref venv_dir) = self.venv_dir {
            validate_non_empty_path("tts.venv_dir", venv_dir)?;
        }
        if let Some(ref hf_cache_dir) = self.hf_cache_dir {
            validate_non_empty_path("tts.hf_cache_dir", hf_cache_dir)?;
        }
        if self.voice_design_instruct.trim().is_empty() {
            return Err(CopilotError::Config(
                "tts.voice_design_instruct must not be empty".into(),
            ));
        }
        let py = self.python_version.trim();
        if py.is_empty() || py.chars().any(|ch| ch.is_whitespace() || ch.is_control()) {
            return Err(CopilotError::Config(format!(
                "tts.python_version {:?} must be non-empty without whitespace or control characters",
                self.python_version
            )));
        }
        if self.min_clause_chars == 0 || self.min_clause_chars > MAX_TTS_MIN_CLAUSE_CHARS {
            return Err(CopilotError::Config(format!(
                "tts.min_clause_chars must be within 1..={MAX_TTS_MIN_CLAUSE_CHARS} (got {})",
                self.min_clause_chars
            )));
        }
        if !(8_000..=96_000).contains(&self.sample_rate) {
            return Err(CopilotError::Config(format!(
                "tts.sample_rate must be within 8000..=96000 (got {})",
                self.sample_rate
            )));
        }
        if !(MIN_TTS_MAX_FALLBACK_CHARS..=MAX_TTS_MAX_FALLBACK_CHARS)
            .contains(&self.max_fallback_chars)
        {
            return Err(CopilotError::Config(format!(
                "tts.max_fallback_chars must be within {MIN_TTS_MAX_FALLBACK_CHARS}..={MAX_TTS_MAX_FALLBACK_CHARS} (got {})",
                self.max_fallback_chars
            )));
        }
        if self.ack_fallback_delay_ms != 0
            && !(MIN_TTS_ACK_FALLBACK_DELAY_MS..=MAX_TTS_ACK_FALLBACK_DELAY_MS)
                .contains(&self.ack_fallback_delay_ms)
        {
            return Err(CopilotError::Config(format!(
                "tts.ack_fallback_delay_ms must be 0 or within {MIN_TTS_ACK_FALLBACK_DELAY_MS}..={MAX_TTS_ACK_FALLBACK_DELAY_MS} (got {})",
                self.ack_fallback_delay_ms
            )));
        }
        if !(MIN_TTS_ACK_MAX_AGE_MS..=MAX_TTS_ACK_MAX_AGE_MS).contains(&self.ack_max_age_ms) {
            return Err(CopilotError::Config(format!(
                "tts.ack_max_age_ms must be within {MIN_TTS_ACK_MAX_AGE_MS}..={MAX_TTS_ACK_MAX_AGE_MS} (got {})",
                self.ack_max_age_ms
            )));
        }
        if self.progress_cooldown_secs > MAX_TTS_PROGRESS_COOLDOWN_SECS {
            return Err(CopilotError::Config(format!(
                "tts.progress_cooldown_secs must be within 0..={MAX_TTS_PROGRESS_COOLDOWN_SECS} (got {})",
                self.progress_cooldown_secs
            )));
        }
        Ok(())
    }
}

const fn is_false_bool(v: &bool) -> bool {
    !*v
}

fn default_allowed_mcp_servers() -> Vec<String> {
    DEFAULT_ALLOWED_MCP_SERVERS
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

impl Default for CopilotConfig {
    fn default() -> Self {
        let home = default_home_dir();
        let memory_dir = home.join(".config").join("agent-desktop").join("copilot");
        let agy_default = home.join(".local").join("bin").join("agy");
        let t3_default = home.join(".local").join("bin").join("t3");
        let board_default = home.join(".cargo").join("bin").join("board");
        Self {
            profile_path: memory_dir.join("profile.md"),
            playbooks_dir: memory_dir.join("playbooks"),
            desk_state_path: memory_dir.join("desk_state.json"),
            history_db_path: memory_dir.join("history.db"),
            memory_dir,
            idle_reset_secs: DEFAULT_IDLE_RESET_SECS,
            max_action_log: DEFAULT_MAX_ACTION_LOG,
            default_effort: LlmEffort::Low,
            default_host: DEFAULT_HOST.to_string(),
            hotkey: Some(DEFAULT_HOTKEY.to_string()),
            agy_bin: resolve_executable(&agy_default, "agy", &default_agy_candidates(&home)),
            sandbox_mode: SandboxMode::Auto,
            unsafe_skip_permissions: false,
            sandbox_allow: Vec::new(),
            model: DEFAULT_COPILOT_MODEL.to_string(),
            smart_model: DEFAULT_SMART_COPILOT_MODEL.to_string(),
            auto_reset_context_tokens: DEFAULT_AUTO_RESET_CONTEXT_TOKENS,
            http_mcp_settle_ms: DEFAULT_HTTP_MCP_SETTLE_MS,
            t3_bin: resolve_executable(&t3_default, "t3", &default_t3_candidates(&home)),
            board_bin: resolve_executable(
                &board_default,
                "board",
                &default_board_candidates(&home),
            ),
            cli_timeout_secs: DEFAULT_CLI_TIMEOUT_SECS,
            cli_max_output_bytes: DEFAULT_CLI_MAX_OUTPUT_BYTES,
            notify_on_thread_events: true,
            extra_add_dirs: Vec::new(),
            isolated_gemini_dir: true,
            allowed_mcp_servers: default_allowed_mcp_servers(),
            allowed_mcp_servers_explicit: ExplicitConfigFlag(false),
            tts: TtsConfig::default(),
            stt: SttConfig::default(),
            dictation: DictationConfig::default(),
            watcher: CopilotWatcherConfig::default(),
            hub: HubConfig::default(),
            fleet_meta: BTreeMap::new(),
        }
    }
}

impl CopilotConfig {
    /// Construct a default configuration rooted at a custom `memory_dir`.
    #[must_use]
    pub fn with_memory_dir(memory_dir: impl Into<PathBuf>) -> Self {
        let memory_dir = memory_dir.into();
        Self {
            profile_path: memory_dir.join("profile.md"),
            playbooks_dir: memory_dir.join("playbooks"),
            desk_state_path: memory_dir.join("desk_state.json"),
            history_db_path: memory_dir.join("history.db"),
            memory_dir,
            ..Self::default()
        }
    }

    /// Effective sandbox mode, honoring both `sandbox_mode` and the legacy
    /// `unsafe_skip_permissions` boolean alias.
    #[must_use]
    pub const fn effective_sandbox_mode(&self) -> SandboxMode {
        if self.sandbox_mode.is_bypass() || self.unsafe_skip_permissions {
            SandboxMode::Bypass
        } else {
            self.sandbox_mode
        }
    }

    /// Idle reset timeout as a [`Duration`].
    #[must_use]
    pub fn idle_reset_duration(&self) -> Duration {
        Duration::from_secs(self.idle_reset_secs)
    }

    /// CLI command timeout as a [`Duration`].
    #[must_use]
    pub fn cli_timeout(&self) -> Duration {
        Duration::from_secs(self.cli_timeout_secs)
    }

    /// Validate configuration invariants at startup or config-load boundaries.
    pub fn validate(&self) -> Result<(), CopilotError> {
        validate_non_empty_path("memory_dir", &self.memory_dir)?;
        validate_non_empty_path("profile_path", &self.profile_path)?;
        validate_non_empty_path("playbooks_dir", &self.playbooks_dir)?;
        validate_non_empty_path("desk_state_path", &self.desk_state_path)?;
        validate_non_empty_path("history_db_path", &self.history_db_path)?;
        validate_non_empty_path("agy_bin", &self.agy_bin)?;
        validate_non_empty_path("t3_bin", &self.t3_bin)?;
        validate_non_empty_path("board_bin", &self.board_bin)?;
        validate_gemini_model("model", &self.model)?;
        validate_gemini_model("smart_model", &self.smart_model)?;

        if self.auto_reset_context_tokens < MIN_AUTO_RESET_CONTEXT_TOKENS {
            return Err(CopilotError::Config(format!(
                "auto_reset_context_tokens must be at least {MIN_AUTO_RESET_CONTEXT_TOKENS}"
            )));
        }
        if self.http_mcp_settle_ms > MAX_HTTP_MCP_SETTLE_MS {
            return Err(CopilotError::Config(format!(
                "http_mcp_settle_ms must be at most {MAX_HTTP_MCP_SETTLE_MS}"
            )));
        }

        if self.idle_reset_secs == 0 {
            return Err(CopilotError::Config(
                "idle_reset_secs must be greater than 0".into(),
            ));
        }
        if self.default_host.trim().is_empty() {
            return Err(CopilotError::Config(
                "default_host must not be empty".into(),
            ));
        }
        if let Some(hotkey) = &self.hotkey {
            desktop_proto::parse_key_combo(hotkey, cfg!(target_os = "macos"))
                .map_err(|err| CopilotError::Config(format!("invalid hotkey {hotkey:?}: {err}")))?;
        }
        if self.cli_timeout_secs == 0 {
            return Err(CopilotError::Config(
                "cli_timeout_secs must be greater than 0".into(),
            ));
        }
        if self.cli_max_output_bytes == 0 {
            return Err(CopilotError::Config(
                "cli_max_output_bytes must be greater than 0".into(),
            ));
        }
        if self.extra_add_dirs.len() > MAX_EXTRA_ADD_DIRS {
            return Err(CopilotError::Config(format!(
                "extra_add_dirs may contain at most {MAX_EXTRA_ADD_DIRS} entries"
            )));
        }
        for (idx, dir) in self.extra_add_dirs.iter().enumerate() {
            validate_non_empty_path(&format!("extra_add_dirs[{idx}]"), dir)?;
        }
        if self.sandbox_allow.len() > MAX_SANDBOX_ALLOW_RULES {
            return Err(CopilotError::Config(format!(
                "sandbox_allow may contain at most {MAX_SANDBOX_ALLOW_RULES} entries"
            )));
        }
        for (idx, rule) in self.sandbox_allow.iter().enumerate() {
            validate_sandbox_allow_rule(rule).map_err(|err| {
                CopilotError::Config(format!("invalid sandbox_allow[{idx}]: {err}"))
            })?;
        }
        if self.allowed_mcp_servers.len() > MAX_ALLOWED_MCP_SERVERS {
            return Err(CopilotError::Config(format!(
                "allowed_mcp_servers may contain at most {MAX_ALLOWED_MCP_SERVERS} entries"
            )));
        }
        for (idx, server) in self.allowed_mcp_servers.iter().enumerate() {
            let trimmed = server.trim();
            if trimmed.is_empty()
                || trimmed
                    .chars()
                    .any(|ch| ch.is_whitespace() || ch.is_control() || matches!(ch, '/' | '\\'))
            {
                return Err(CopilotError::Config(format!(
                    "allowed_mcp_servers[{idx}] {server:?} must be non-empty without whitespace, path separators, or control characters"
                )));
            }
        }
        self.tts.validate()?;
        self.stt.validate()?;
        self.dictation.validate()?;
        if self.dictation.enabled
            && let Some(dict_hotkey) = normalize_optional_stt_hotkey(self.dictation.hotkey.clone())
        {
            if let Some(hud_hotkey) = self.hotkey.as_deref()
                && hotkeys_conflict(&dict_hotkey, hud_hotkey)
            {
                return Err(CopilotError::Config(format!(
                    "dictation.hotkey {dict_hotkey:?} conflicts with Copilot HUD hotkey {hud_hotkey:?}"
                )));
            }
            if self.stt.enabled
                && let Some(stt_hotkey) = normalize_optional_stt_hotkey(self.stt.hotkey.clone())
                && hotkeys_conflict(&dict_hotkey, &stt_hotkey)
            {
                return Err(CopilotError::Config(format!(
                    "dictation.hotkey {dict_hotkey:?} conflicts with stt.hotkey {stt_hotkey:?}"
                )));
            }
        }
        self.hub.validate()?;
        Ok(())
    }

    /// Return this machine's canonical fleet host alias when configured.
    #[must_use]
    pub fn canonical_host_alias(&self) -> Option<&str> {
        self.hub.canonical_host_alias()
    }

    /// Normalize a host string so bare `"local"` resolves to this machine's
    /// configured canonical `hub.host_alias` (if set), never storing ambiguous
    /// `"local"` labels in fleet-shared state.
    #[must_use]
    pub fn normalize_host(&self, host: &str) -> String {
        let trimmed = host.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("local") {
            if let Some(alias) = self.canonical_host_alias() {
                return alias.to_string();
            }
            return DEFAULT_HOST.to_string();
        }
        trimmed.to_string()
    }

    /// Resolve the fleet alias corresponding to a T3 `environment_id`, if mapped in `fleet_meta`.
    #[must_use]
    pub fn resolve_host_by_t3_environment_id(&self, env_id: &str) -> Option<&str> {
        let needle = env_id.trim();
        if needle.is_empty() {
            return None;
        }
        self.fleet_meta.iter().find_map(|(alias, meta)| {
            meta.t3_environment_id
                .as_deref()
                .map(str::trim)
                .filter(|id| *id == needle)
                .map(|_| alias.as_str())
        })
    }

    /// Return `true` when the user explicitly configured `allowed_mcp_servers`
    /// (either via TOML or by mutating [`Self::allowed_mcp_servers`] away from
    /// [`DEFAULT_ALLOWED_MCP_SERVERS`]).
    #[must_use]
    pub fn has_explicit_allowed_mcp_servers(&self) -> bool {
        self.allowed_mcp_servers_explicit.0
            || self.allowed_mcp_servers != default_allowed_mcp_servers()
    }

    /// Compute the effective MCP server allowlist for Copilot's isolated `--gemini-dir`.
    ///
    /// When `include_legacy_cockpit` is `true` and `allowed_mcp_servers` was not
    /// explicitly overridden, appends [`LEGACY_COCKPIT_MCP_SERVERS`] (deduplicated
    /// case-insensitively) so legacy T3 Code setups continue working seamlessly until
    /// `board host` is available.
    #[must_use]
    pub fn effective_allowed_mcp_servers(&self, include_legacy_cockpit: bool) -> Vec<String> {
        let mut servers = self.allowed_mcp_servers.clone();
        if !include_legacy_cockpit || self.has_explicit_allowed_mcp_servers() {
            return servers;
        }
        for legacy in LEGACY_COCKPIT_MCP_SERVERS {
            if !servers
                .iter()
                .any(|existing| existing.trim().eq_ignore_ascii_case(legacy))
            {
                servers.push((*legacy).to_string());
            }
        }
        servers
    }

    /// Return the configured local T3 `environment_id` for this machine, if present in `fleet_meta`.
    #[must_use]
    pub fn local_t3_environment_id(&self) -> Option<&str> {
        let alias = self.canonical_host_alias()?;
        self.fleet_meta
            .get(alias)
            .and_then(|m| m.t3_environment_id.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

/// Validate and normalize one Antigravity `permissions.allow` rule stored in
/// [`CopilotConfig::sandbox_allow`] (and accepted by `copilot` MCP `allowlist`).
///
/// Supported forms:
/// - `command(<prefix>)` — non-empty command prefix without wildcards, shell metacharacters,
///   or high-risk interpreters/privilege-escalation tools (`sudo`, `rm`, `sh`, `bash`, `zsh`, etc.)
/// - `read_file(<abs-path>)` — absolute path (expands leading `~/`), no `..` or `*`, not `/`
/// - `write_file(<abs-path>)` — same as `read_file`, plus rejects `$HOME` root and sensitive
///   credential/config roots (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.gemini`, `.agy-gemini`)
/// - `read_url(<domain>)` — hostname/domain (or `localhost:<port>` / IPv4), no wildcards or schemes
pub fn validate_sandbox_allow_rule(raw: &str) -> Result<String, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 320 {
        return Err(CopilotError::InvalidInput(
            "allowlist rule must be 1..=320 characters".into(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(CopilotError::InvalidInput(
            "allowlist rule must not contain control characters".into(),
        ));
    }
    let Some(open_idx) = trimmed.find('(') else {
        return Err(CopilotError::InvalidInput(format!(
            "allowlist rule {trimmed:?} must use action(target) syntax: command(...), read_file(...), write_file(...), or read_url(...)"
        )));
    };
    if !trimmed.ends_with(')') {
        return Err(CopilotError::InvalidInput(format!(
            "allowlist rule {trimmed:?} must end with ')'"
        )));
    }
    let action = trimmed[..open_idx].trim().to_ascii_lowercase();
    let target = trimmed[open_idx + 1..trimmed.len() - 1].trim();
    if target.is_empty() {
        return Err(CopilotError::InvalidInput(format!(
            "allowlist rule {trimmed:?} has an empty target"
        )));
    }
    if target.contains('*') {
        return Err(CopilotError::InvalidInput(format!(
            "wildcard '*' is not allowed in {trimmed:?}; specify a concrete command, path, or domain"
        )));
    }

    match action.as_str() {
        "command" => {
            if target.to_ascii_lowercase().starts_with("regex:") {
                return Err(CopilotError::InvalidInput(
                    "regex: command rules are not accepted in sandbox_allow; specify a literal command prefix".into(),
                ));
            }
            if target.len() > 256
                || target.chars().any(|ch| {
                    matches!(
                        ch,
                        ';' | '&'
                            | '|'
                            | '`'
                            | '$'
                            | '('
                            | ')'
                            | '<'
                            | '>'
                            | '"'
                            | '\''
                            | '\\'
                            | '\n'
                            | '\r'
                    )
                })
            {
                return Err(CopilotError::InvalidInput(format!(
                    "command allowlist target {target:?} contains disallowed shell metacharacters or quotes"
                )));
            }
            let normalized = target.split_whitespace().collect::<Vec<_>>().join(" ");
            let first = normalized.split_whitespace().next().unwrap_or("");
            if first.contains('=') {
                return Err(CopilotError::InvalidInput(format!(
                    "command({normalized}) must start with a command binary, not an environment variable assignment"
                )));
            }
            let bin = Path::new(first)
                .file_name()
                .and_then(OsStr::to_str)
                .unwrap_or(first)
                .to_ascii_lowercase();
            const DISALLOWED_COMMAND_BINS: &[&str] = &[
                "sudo",
                "su",
                "doas",
                "rm",
                "rmdir",
                "sh",
                "bash",
                "zsh",
                "fish",
                "dash",
                "ksh",
                "csh",
                "tcsh",
                "pwsh",
                "powershell",
                "cmd",
                "env",
                "launchctl",
                "diskutil",
                "dd",
                "mkfs",
                "chmod",
                "chown",
                "shutdown",
                "reboot",
                "halt",
                "kill",
                "killall",
                "pkill",
            ];
            if DISALLOWED_COMMAND_BINS.contains(&bin.as_str()) {
                return Err(CopilotError::InvalidInput(format!(
                    "command({normalized}) is refused for permanent allowlisting; use explicit one-time approval or sandbox_mode = \"bypass\" instead"
                )));
            }
            Ok(format!("command({normalized})"))
        }
        "read_file" => {
            let path = validate_allowlist_path(target, false)?;
            Ok(format!("read_file({})", path.display()))
        }
        "write_file" => {
            let path = validate_allowlist_path(target, true)?;
            Ok(format!("write_file({})", path.display()))
        }
        "read_url" => {
            let domain = validate_allowlist_domain(target)?;
            Ok(format!("read_url({domain})"))
        }
        other => Err(CopilotError::InvalidInput(format!(
            "unsupported allowlist action {other:?}; expected command, read_file, write_file, or read_url"
        ))),
    }
}

/// Validate a directory path for `extra_add_dirs` allowlisting (expands leading `~/`).
///
/// Refuses relative paths, `..` traversal, wildcards, root `/`, `$HOME` itself, and sensitive
/// credential/config roots (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.gemini`, `.agy-gemini`).
pub fn validate_allowlist_dir(raw: &str) -> Result<PathBuf, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) || trimmed.contains('*') {
        return Err(CopilotError::InvalidInput(format!(
            "invalid allowlist directory {raw:?}"
        )));
    }
    validate_allowlist_path(trimmed, true)
}

fn resolve_canonical_with_missing_tail(path: &Path) -> Option<PathBuf> {
    const MAX_SYMLINK_HOPS: usize = 16;

    let mut current = path.to_path_buf();
    for _ in 0..MAX_SYMLINK_HOPS {
        let mut existing = current.clone();
        let mut tail = Vec::new();
        let mut symlink_target: Option<PathBuf> = None;

        loop {
            match std::fs::symlink_metadata(&existing) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    let link = std::fs::read_link(&existing).ok()?;
                    let resolved_link = if link.is_absolute() {
                        link
                    } else {
                        existing.parent()?.join(link)
                    };
                    symlink_target = Some(resolved_link);
                    break;
                }
                Ok(_) => break,
                Err(_) => {
                    let name = existing.file_name()?.to_os_string();
                    tail.push(name);
                    existing = existing.parent()?.to_path_buf();
                }
            }
        }

        if let Some(mut next) = symlink_target {
            for seg in tail.into_iter().rev() {
                next.push(seg);
            }
            current = next;
            continue;
        }

        let mut canonical = std::fs::canonicalize(&existing).ok()?;
        for seg in tail.into_iter().rev() {
            canonical.push(seg);
        }
        return Some(canonical);
    }
    None
}

fn check_sensitive_write_target(candidate: &Path) -> Result<(), CopilotError> {
    if candidate == Path::new("/") {
        return Err(CopilotError::InvalidInput(
            "allowlist path must not resolve to filesystem root '/'".into(),
        ));
    }
    if let Some(home) = dirs::home_dir() {
        let canon_home = std::fs::canonicalize(&home).unwrap_or_else(|_| home.clone());
        for home_root in [&home, &canon_home] {
            if candidate == home_root || home_root.starts_with(candidate) {
                return Err(CopilotError::InvalidInput(
                    "write/add_dir allowlist must not grant $HOME or an ancestor of $HOME; pick a specific subdirectory".into(),
                ));
            }
            for sensitive in [".ssh", ".aws", ".gnupg", ".gemini"] {
                let root = home_root.join(sensitive);
                if candidate == root || candidate.starts_with(&root) || root.starts_with(candidate)
                {
                    return Err(CopilotError::InvalidInput(format!(
                        "write/add_dir allowlist refuses sensitive directory {}",
                        root.display()
                    )));
                }
            }
        }
    }
    let isolated_gemini = crate::agy_session::default_isolated_gemini_dir();
    let canon_isolated = resolve_canonical_with_missing_tail(&isolated_gemini)
        .unwrap_or_else(|| isolated_gemini.clone());
    for iso_root in [&isolated_gemini, &canon_isolated] {
        if candidate == iso_root
            || candidate.starts_with(iso_root)
            || iso_root.starts_with(candidate)
        {
            return Err(CopilotError::InvalidInput(
                "write/add_dir allowlist must not target or encompass Copilot's isolated gemini config directory"
                    .into(),
            ));
        }
    }
    let touches_isolated = candidate.components().any(|c| {
        matches!(
            c,
            Component::Normal(seg)
                if seg.to_str().is_some_and(|s| {
                    s == ".agy-gemini"
                        || s.ends_with(".agy-gemini")
                        || s == "agy-copilot-gemini"
                })
        )
    });
    if touches_isolated {
        return Err(CopilotError::InvalidInput(
            "write/add_dir allowlist must not target Copilot's isolated gemini config directory"
                .into(),
        ));
    }
    Ok(())
}

fn validate_allowlist_path(
    raw: &str,
    block_sensitive_write: bool,
) -> Result<PathBuf, CopilotError> {
    let expanded = expand_tilde_path(PathBuf::from(raw));
    if !expanded.is_absolute() {
        return Err(CopilotError::InvalidInput(format!(
            "allowlist path {raw:?} must be an absolute path (or start with ~/)"
        )));
    }
    if expanded
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(CopilotError::InvalidInput(format!(
            "allowlist path {raw:?} must not contain '..' traversal segments"
        )));
    }
    if expanded == Path::new("/") {
        return Err(CopilotError::InvalidInput(
            "allowlist path must not be filesystem root '/'".into(),
        ));
    }
    if block_sensitive_write {
        check_sensitive_write_target(&expanded)?;
        if let Some(canonical) = resolve_canonical_with_missing_tail(&expanded) {
            check_sensitive_write_target(&canonical)?;
        }
    }
    Ok(expanded)
}

fn validate_allowlist_domain(raw: &str) -> Result<String, CopilotError> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed.len() > 253 {
        return Err(CopilotError::InvalidInput(
            "read_url domain must be 1..=253 characters".into(),
        ));
    }
    if trimmed.contains("://") || trimmed.contains('/') || trimmed.chars().any(char::is_whitespace)
    {
        return Err(CopilotError::InvalidInput(format!(
            "read_url target {raw:?} must be a bare hostname/domain (e.g. read_url(api.github.com)), without scheme or path"
        )));
    }
    let (host, port_opt) = match trimmed.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed.as_str(), None),
    };
    if host.is_empty()
        || host.starts_with('.')
        || host.ends_with('.')
        || host.contains("..")
        || !host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'))
    {
        return Err(CopilotError::InvalidInput(format!(
            "invalid read_url domain {raw:?}"
        )));
    }
    if let Some(port) = port_opt {
        let parsed: u16 = port.parse().map_err(|_| {
            CopilotError::InvalidInput(format!("invalid port {port:?} in read_url({raw})"))
        })?;
        if parsed == 0 {
            return Err(CopilotError::InvalidInput(format!(
                "port must be 1..=65535 in read_url({raw})"
            )));
        }
    }
    Ok(trimmed)
}

/// Validate a reminder or notification `target_host` boundary parameter.
///
/// Accepts:
/// - `"active"` (case-insensitive, normalized to lowercase `"active"`) for follow-me routing
/// - A valid host alias: trimmed length `1..=64`, starting with an ASCII alphanumeric character,
///   containing only ASCII alphanumeric characters, `-`, `_`, or `.` (no whitespace, slashes,
///   or control characters).
pub fn validate_target_host(raw: &str) -> Result<String, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::InvalidInput(
            "target_host must not be empty; use \"active\" or a host alias".into(),
        ));
    }
    if trimmed.eq_ignore_ascii_case(DEFAULT_REMINDER_TARGET_HOST) {
        return Ok(DEFAULT_REMINDER_TARGET_HOST.to_string());
    }
    if trimmed.len() > 64 {
        return Err(CopilotError::InvalidInput(format!(
            "target_host {trimmed:?} exceeds maximum length of 64 characters"
        )));
    }
    if !trimmed.as_bytes()[0].is_ascii_alphanumeric() {
        return Err(CopilotError::InvalidInput(format!(
            "target_host {trimmed:?} must start with an ASCII alphanumeric character"
        )));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(CopilotError::InvalidInput(format!(
            "target_host {trimmed:?} may only contain ASCII alphanumeric characters, '-', '_', or '.'"
        )));
    }
    Ok(trimmed.to_string())
}

/// Resolved layered Copilot TOML config file paths for a given optional `memory_dir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopilotConfigPaths {
    pub config_root: PathBuf,
    pub legacy_path: PathBuf,
    pub legacy_in_memory_dir: Option<PathBuf>,
    pub shared_path: PathBuf,
    pub local_path: PathBuf,
}

/// Resolve the config root and all layered Copilot TOML paths (`copilot.toml`,
/// `copilot.shared.toml`, `copilot.local.toml`) consistently across config loading,
/// local persistence, and `desktop copilot fleet init`.
#[must_use]
pub fn resolve_copilot_config_paths(memory_dir_override: Option<&Path>) -> CopilotConfigPaths {
    let default_mem = CopilotConfig::default().memory_dir;
    let config_root = resolve_config_root(memory_dir_override, &default_mem);
    let legacy_path = config_root.join(LEGACY_CONFIG_FILENAME);
    let legacy_in_memory_dir = match memory_dir_override {
        Some(dir) => (dir != config_root)
            .then(|| dir.join(LEGACY_CONFIG_FILENAME))
            .filter(|p| p != &legacy_path),
        None => Some(default_mem.join(LEGACY_CONFIG_FILENAME)).filter(|p| p != &legacy_path),
    };
    CopilotConfigPaths {
        shared_path: config_root.join(SHARED_CONFIG_FILENAME),
        local_path: config_root.join(LOCAL_CONFIG_FILENAME),
        legacy_path,
        legacy_in_memory_dir,
        config_root,
    }
}

const SHARED_TOP_LEVEL_KEYS: &[&str] = &[
    "idle_reset_secs",
    "max_action_log",
    "default_effort",
    "model",
    "smart_model",
    "auto_reset_context_tokens",
    "http_mcp_settle_ms",
    "cli_timeout_secs",
    "cli_max_output_bytes",
    "notify_on_thread_events",
];

const SHARED_WATCHER_KEYS: &[&str] = &["notify_on_settle_default"];

const SHARED_TTS_KEYS: &[&str] = &[
    "spoken_mode",
    "max_fallback_chars",
    "normalize_digits",
    "ack_mode",
    "ack_fallback_delay_ms",
    "ack_max_age_ms",
    "progress_cooldown_secs",
    "voice_design_instruct",
    "min_clause_chars",
];

const SHARED_STT_KEYS: &[&str] = &[
    "mode",
    "auto_submit",
    "filter_filler_utterances",
    "vad_threshold_percent",
    "min_silence_ms",
    "pause_grace_ms",
    "min_speech_ms",
    "max_speech_ms",
    "preroll_ms",
];

const SHARED_DICTATION_KEYS: &[&str] = &[
    "mode",
    "insert_method",
    "restore_clipboard",
    "paste_settle_ms",
    "trailing_space",
    "history_max_entries",
    "history_retention_days",
];

/// Split a legacy monolithic `copilot.toml` table into `(shared, local)` tables
/// corresponding to `copilot.shared.toml` (fleet-synced portable preferences) and
/// `copilot.local.toml` (host-local paths, hotkeys, hardware tuning, `[hub]`, `[fleet_meta]`).
///
/// Any unknown top-level or sub-table keys are preserved in `local` so nothing is ever
/// silently dropped. Merging `local` over `shared` reproduces the original `legacy` table.
#[must_use]
pub fn split_legacy_copilot_toml(legacy: &toml::Table) -> (toml::Table, toml::Table) {
    let mut shared = toml::Table::new();
    let mut local = toml::Table::new();

    for (key, value) in legacy {
        match (key.as_str(), value) {
            ("watcher", toml::Value::Table(tbl)) => {
                split_subtable("watcher", tbl, SHARED_WATCHER_KEYS, &mut shared, &mut local);
            }
            ("tts", toml::Value::Table(tbl)) => {
                split_subtable("tts", tbl, SHARED_TTS_KEYS, &mut shared, &mut local);
            }
            ("stt", toml::Value::Table(tbl)) => {
                split_subtable("stt", tbl, SHARED_STT_KEYS, &mut shared, &mut local);
            }
            ("dictation", toml::Value::Table(tbl)) => {
                split_subtable(
                    "dictation",
                    tbl,
                    SHARED_DICTATION_KEYS,
                    &mut shared,
                    &mut local,
                );
            }
            (k, v) if SHARED_TOP_LEVEL_KEYS.contains(&k) => {
                shared.insert(k.to_string(), v.clone());
            }
            (k, v) => {
                local.insert(k.to_string(), v.clone());
            }
        }
    }

    (shared, local)
}

fn split_subtable(
    section: &str,
    tbl: &toml::Table,
    shared_keys: &[&str],
    shared: &mut toml::Table,
    local: &mut toml::Table,
) {
    let mut shared_sub = toml::Table::new();
    let mut local_sub = toml::Table::new();
    for (k, v) in tbl {
        if shared_keys.contains(&k.as_str()) {
            shared_sub.insert(k.clone(), v.clone());
        } else {
            local_sub.insert(k.clone(), v.clone());
        }
    }
    if !shared_sub.is_empty() {
        shared.insert(section.to_string(), toml::Value::Table(shared_sub));
    }
    if !local_sub.is_empty() {
        local.insert(section.to_string(), toml::Value::Table(local_sub));
    }
}

/// Deep-merge `overlay` into `base` (nested TOML tables merge key-by-key; scalar/array
/// values in `overlay` replace `base`).
pub fn merge_toml_tables(base: &mut toml::Table, overlay: toml::Table) {
    for (k, v) in overlay {
        match (base.get_mut(&k), v) {
            (Some(toml::Value::Table(base_tbl)), toml::Value::Table(overlay_tbl)) => {
                merge_toml_tables(base_tbl, overlay_tbl);
            }
            (_, replacement) => {
                base.insert(k, replacement);
            }
        }
    }
}

/// Result of loading layered Copilot TOML configuration files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayeredConfigLoad {
    pub config: CopilotConfig,
    /// Source files loaded, in precedence order (lowest to highest).
    pub loaded_paths: Vec<PathBuf>,
    /// Shared config path (`copilot.shared.toml`) in the active config directory.
    pub shared_path: PathBuf,
    /// Host-local override path (`copilot.local.toml`) in the active config directory.
    pub local_path: PathBuf,
}

/// Load Copilot TOML configuration using layered precedence:
/// `copilot.toml` (legacy base, if present) → `copilot.shared.toml` (synced preferences)
/// → `copilot.local.toml` (host-local overrides, always wins).
///
/// When `memory_dir_override` is `Some(dir)`, looks inside `dir` directly.
/// Otherwise looks in the parent of the default `memory_dir` (`~/.config/agent-desktop/`)
/// as well as `<memory_dir>/` for legacy `copilot.toml`.
pub fn load_layered_copilot_config(
    memory_dir_override: Option<&Path>,
) -> Result<Option<LayeredConfigLoad>, CopilotError> {
    let paths = resolve_copilot_config_paths(memory_dir_override);

    let mut candidate_layers: Vec<PathBuf> = Vec::with_capacity(4);
    if let Some(p) = paths.legacy_in_memory_dir {
        candidate_layers.push(p);
    }
    candidate_layers.push(paths.legacy_path);
    candidate_layers.push(paths.shared_path.clone());
    candidate_layers.push(paths.local_path.clone());

    let mut merged = toml::Table::new();
    let mut loaded_paths = Vec::new();
    for path in candidate_layers {
        if !path.is_file() {
            continue;
        }
        let raw = std::fs::read_to_string(&path).map_err(|err| {
            CopilotError::Config(format!("failed reading {}: {err}", path.display()))
        })?;
        let parsed: toml::Table = toml::from_str(&raw).map_err(|err| {
            CopilotError::Config(format!("failed parsing {}: {err}", path.display()))
        })?;
        merge_toml_tables(&mut merged, parsed);
        loaded_paths.push(path);
    }

    if loaded_paths.is_empty() {
        return Ok(None);
    }

    let serialized = toml::to_string(&merged).map_err(|err| {
        CopilotError::Config(format!("failed re-serializing merged config: {err}"))
    })?;
    let mut config: CopilotConfig = toml::from_str(&serialized)
        .map_err(|err| CopilotError::Config(format!("invalid merged copilot config: {err}")))?;
    if let Some(dir) = memory_dir_override {
        let dir_buf = dir.to_path_buf();
        if config.memory_dir != dir_buf {
            let rerooted = CopilotConfig::with_memory_dir(&dir_buf);
            config.memory_dir = rerooted.memory_dir;
            config.profile_path = rerooted.profile_path;
            config.playbooks_dir = rerooted.playbooks_dir;
            config.desk_state_path = rerooted.desk_state_path;
            config.history_db_path = rerooted.history_db_path;
        }
    }

    Ok(Some(LayeredConfigLoad {
        config,
        loaded_paths,
        shared_path: paths.shared_path,
        local_path: paths.local_path,
    }))
}

/// Resolve the target file to update when persisting a host-local toggle (such as
/// `[tts].enabled`). Prefers `copilot.local.toml` whenever split config files exist
/// (or when a legacy file does not yet exist); falls back to an existing legacy
/// `copilot.toml` only when split files are not in use.
#[must_use]
pub fn resolve_local_config_write_path(memory_dir_override: Option<&Path>) -> PathBuf {
    let paths = resolve_copilot_config_paths(memory_dir_override);
    if paths.local_path.is_file() || paths.shared_path.is_file() {
        return paths.local_path;
    }
    if let Some(legacy_mem) = paths.legacy_in_memory_dir
        && legacy_mem.is_file()
    {
        return legacy_mem;
    }
    if paths.legacy_path.is_file() {
        return paths.legacy_path;
    }
    paths.local_path
}

/// Resolve the synced shared config path (`copilot.shared.toml`) using the exact
/// same config-root inference as [`load_layered_copilot_config`] (including parent
/// `agent-desktop/` for standard `.../agent-desktop/copilot` layouts).
#[must_use]
pub fn resolve_shared_config_path(memory_dir_override: Option<&Path>) -> PathBuf {
    resolve_copilot_config_paths(memory_dir_override).shared_path
}

fn resolve_config_root(memory_dir_override: Option<&Path>, default_mem: &Path) -> PathBuf {
    match memory_dir_override {
        Some(dir) => crate::agy_session::infer_agent_desktop_config_dir(dir)
            .map(Path::to_path_buf)
            .unwrap_or_else(|| dir.to_path_buf()),
        None => default_mem
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| default_mem.to_path_buf()),
    }
}

fn validate_non_empty_path(field: &str, path: &Path) -> Result<(), CopilotError> {
    if path.as_os_str().is_empty() || path.to_str().is_some_and(|s| s.trim().is_empty()) {
        return Err(CopilotError::Config(format!("{field} must not be empty")));
    }
    Ok(())
}

/// Raw deserialization representation so overriding `memory_dir` cleanly re-roots
/// any omitted memory paths instead of falling back to the live user home dir.
#[derive(Debug, Deserialize)]
struct CopilotConfigDef {
    #[serde(default)]
    memory_dir: Option<PathBuf>,
    #[serde(default)]
    profile_path: Option<PathBuf>,
    #[serde(default)]
    playbooks_dir: Option<PathBuf>,
    #[serde(default)]
    desk_state_path: Option<PathBuf>,
    #[serde(default)]
    history_db_path: Option<PathBuf>,
    #[serde(default)]
    idle_reset_secs: Option<u64>,
    #[serde(default)]
    max_action_log: Option<usize>,
    #[serde(default)]
    default_effort: Option<LlmEffort>,
    #[serde(default)]
    default_host: Option<String>,
    #[serde(default, deserialize_with = "deserialize_present_option")]
    hotkey: Option<Option<String>>,
    #[serde(default)]
    agy_bin: Option<PathBuf>,
    #[serde(default)]
    sandbox_mode: Option<SandboxMode>,
    #[serde(default)]
    unsafe_skip_permissions: Option<bool>,
    #[serde(default)]
    sandbox_allow: Option<Vec<String>>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    smart_model: Option<String>,
    #[serde(default)]
    auto_reset_context_tokens: Option<usize>,
    #[serde(default)]
    http_mcp_settle_ms: Option<u64>,
    #[serde(default)]
    t3_bin: Option<PathBuf>,
    #[serde(default)]
    board_bin: Option<PathBuf>,
    #[serde(default)]
    cli_timeout_secs: Option<u64>,
    #[serde(default)]
    cli_max_output_bytes: Option<usize>,
    #[serde(default)]
    notify_on_thread_events: Option<bool>,
    #[serde(default)]
    extra_add_dirs: Option<Vec<PathBuf>>,
    #[serde(default)]
    isolated_gemini_dir: Option<bool>,
    #[serde(default)]
    allowed_mcp_servers: Option<Vec<String>>,
    #[serde(default)]
    tts: Option<TtsConfig>,
    #[serde(default)]
    stt: Option<SttConfig>,
    #[serde(default)]
    dictation: Option<DictationConfig>,
    #[serde(default)]
    watcher: Option<CopilotWatcherConfig>,
    #[serde(default)]
    hub: Option<HubConfig>,
    #[serde(default)]
    fleet_meta: Option<BTreeMap<String, FleetHostMeta>>,
}

fn deserialize_present_option<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

impl From<CopilotConfigDef> for CopilotConfig {
    fn from(raw: CopilotConfigDef) -> Self {
        let mut cfg = match raw.memory_dir {
            Some(dir) => Self::with_memory_dir(dir),
            None => Self::default(),
        };
        if let Some(profile_path) = raw.profile_path {
            cfg.profile_path = profile_path;
        }
        if let Some(playbooks_dir) = raw.playbooks_dir {
            cfg.playbooks_dir = playbooks_dir;
        }
        if let Some(desk_state_path) = raw.desk_state_path {
            cfg.desk_state_path = desk_state_path;
        }
        if let Some(history_db_path) = raw.history_db_path {
            cfg.history_db_path = history_db_path;
        }
        if let Some(idle_reset_secs) = raw.idle_reset_secs {
            cfg.idle_reset_secs = idle_reset_secs;
        }
        if let Some(max_action_log) = raw.max_action_log {
            cfg.max_action_log = max_action_log;
        }
        if let Some(default_effort) = raw.default_effort {
            cfg.default_effort = default_effort;
        }
        if let Some(default_host) = raw.default_host {
            cfg.default_host = default_host;
        }
        if let Some(hotkey) = raw.hotkey {
            cfg.hotkey = hotkey;
        }
        if let Some(agy_bin) = raw.agy_bin {
            cfg.agy_bin = agy_bin;
        }
        if let Some(sandbox_mode) = raw.sandbox_mode {
            cfg.sandbox_mode = sandbox_mode;
            cfg.unsafe_skip_permissions = sandbox_mode.is_bypass();
        } else if let Some(unsafe_skip_permissions) = raw.unsafe_skip_permissions {
            cfg.unsafe_skip_permissions = unsafe_skip_permissions;
            if unsafe_skip_permissions {
                cfg.sandbox_mode = SandboxMode::Bypass;
            }
        }
        if let Some(sandbox_allow) = raw.sandbox_allow {
            cfg.sandbox_allow = sandbox_allow;
        }
        if let Some(model) = raw.model {
            cfg.model = model;
        }
        if let Some(smart_model) = raw.smart_model {
            cfg.smart_model = smart_model;
        }
        if let Some(auto_reset_context_tokens) = raw.auto_reset_context_tokens {
            cfg.auto_reset_context_tokens = auto_reset_context_tokens;
        }
        if let Some(http_mcp_settle_ms) = raw.http_mcp_settle_ms {
            cfg.http_mcp_settle_ms = http_mcp_settle_ms;
        }
        if let Some(t3_bin) = raw.t3_bin {
            cfg.t3_bin = t3_bin;
        }
        if let Some(board_bin) = raw.board_bin {
            cfg.board_bin = board_bin;
        }
        if let Some(cli_timeout_secs) = raw.cli_timeout_secs {
            cfg.cli_timeout_secs = cli_timeout_secs;
        }
        if let Some(cli_max_output_bytes) = raw.cli_max_output_bytes {
            cfg.cli_max_output_bytes = cli_max_output_bytes;
        }
        if let Some(notify_on_thread_events) = raw.notify_on_thread_events {
            cfg.notify_on_thread_events = notify_on_thread_events;
        }
        if let Some(extra_add_dirs) = raw.extra_add_dirs {
            cfg.extra_add_dirs = extra_add_dirs;
        }
        if let Some(isolated_gemini_dir) = raw.isolated_gemini_dir {
            cfg.isolated_gemini_dir = isolated_gemini_dir;
        }
        if let Some(allowed_mcp_servers) = raw.allowed_mcp_servers {
            cfg.allowed_mcp_servers = allowed_mcp_servers;
            cfg.allowed_mcp_servers_explicit = ExplicitConfigFlag(true);
        }
        if let Some(tts) = raw.tts {
            cfg.tts = tts;
        }
        if let Some(stt) = raw.stt {
            cfg.stt = stt;
        }
        if let Some(dictation) = raw.dictation {
            cfg.dictation = dictation;
        }
        if let Some(watcher) = raw.watcher {
            cfg.watcher = watcher;
        }
        if let Some(hub) = raw.hub {
            cfg.hub = hub;
        }
        if let Some(fleet_meta) = raw.fleet_meta {
            cfg.fleet_meta = fleet_meta;
        }
        cfg
    }
}

fn default_home_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("/tmp"))
}

/// Resolve an external CLI executable path with `PATH` and standard-location fallbacks.
///
/// Resolution order:
/// 1. If `configured` already exists as a file (following symlinks), return it as-is.
/// 2. Only when `configured`'s file name equals `name` (i.e. a standard binary name rather
///    than an explicit custom override such as a test path `/nonexistent/fake-t3`), search
///    `PATH` for an executable file named `name`, then check `extra_candidates` in order.
/// 3. If nothing matches, return `configured` unchanged so downstream spawn errors still
///    report the expected configured path.
#[must_use]
pub fn resolve_executable(configured: &Path, name: &str, extra_candidates: &[PathBuf]) -> PathBuf {
    let path_env = std::env::var_os("PATH");
    resolve_executable_with_path(configured, name, path_env.as_deref(), extra_candidates)
}

/// Pure, testable core of [`resolve_executable`] taking an explicit `PATH` value.
#[must_use]
pub(crate) fn resolve_executable_with_path(
    configured: &Path,
    name: &str,
    path_env: Option<&OsStr>,
    extra_candidates: &[PathBuf],
) -> PathBuf {
    if configured.is_file() {
        return configured.to_path_buf();
    }

    if !is_single_file_name(name) || configured.file_name() != Some(OsStr::new(name)) {
        return configured.to_path_buf();
    }

    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            if !dir.is_absolute() {
                continue;
            }
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                return candidate;
            }
        }
    }

    for candidate in extra_candidates {
        if is_executable_file(candidate) {
            return candidate.clone();
        }
    }

    configured.to_path_buf()
}

fn is_single_file_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

pub(crate) fn default_agy_candidates(home: &Path) -> [PathBuf; 3] {
    [
        home.join(".local").join("bin").join("agy"),
        PathBuf::from("/opt/homebrew/bin/agy"),
        PathBuf::from("/usr/local/bin/agy"),
    ]
}

pub(crate) fn default_t3_candidates(home: &Path) -> [PathBuf; 4] {
    [
        home.join(".local").join("bin").join("t3"),
        home.join(".t3").join("bin").join("t3"),
        PathBuf::from("/opt/homebrew/bin/t3"),
        PathBuf::from("/usr/local/bin/t3"),
    ]
}

pub(crate) fn default_board_candidates(home: &Path) -> [PathBuf; 4] {
    [
        home.join(".cargo").join("bin").join("board"),
        home.join(".local").join("bin").join("board"),
        PathBuf::from("/opt/homebrew/bin/board"),
        PathBuf::from("/usr/local/bin/board"),
    ]
}

pub(crate) fn resolve_default_agy(configured: &Path) -> PathBuf {
    let home = default_home_dir();
    resolve_executable(configured, "agy", &default_agy_candidates(&home))
}

pub(crate) fn resolve_default_t3(configured: &Path) -> PathBuf {
    let home = default_home_dir();
    resolve_executable(configured, "t3", &default_t3_candidates(&home))
}

pub(crate) fn resolve_default_board(configured: &Path) -> PathBuf {
    let home = default_home_dir();
    resolve_executable(configured, "board", &default_board_candidates(&home))
}

// ---------------------------------------------------------------------------
// Memory types
// ---------------------------------------------------------------------------

/// Returns `true` when `raw` represents the local T3 environment (empty,
/// `"local"`, or `"environment-local"`).
#[must_use]
pub fn is_local_t3_environment_id(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("local")
        || trimmed.eq_ignore_ascii_case("environment-local")
}

/// Normalize an optional T3 `environmentId`, returning `None` for local/empty
/// values and `Some(trimmed)` for remote linked environments.
#[must_use]
pub(crate) fn normalize_remote_environment_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if is_local_t3_environment_id(trimmed) {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Summary of an active or recently touched asynchronous coding thread (e.g. T3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackedThread {
    pub thread_id: String,
    pub host: String,
    /// Optional T3 Code environment UUID owning this thread (prevents local CLI polling of remote threads).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_id: Option<String>,
    pub project: String,
    pub topic: String,
    pub status: String,
    pub updated_at: DateTime<Utc>,
    /// Keep this thread pinned in `DeskState` so pruning never removes or archives it.
    #[serde(default, skip_serializing_if = "is_false_bool")]
    pub pinned: bool,
    /// Hide this thread from Turn 1 context and stop `ThreadWatcher` polling.
    #[serde(default, skip_serializing_if = "is_false_bool")]
    pub archived: bool,
    /// Explicitly notify the user when this thread settles or needs input.
    #[serde(default, skip_serializing_if = "is_false_bool")]
    pub notify_on_settle: bool,
    /// Optional follow-up prompt sent automatically to Copilot when this thread settles or needs input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wake_prompt: Option<String>,
}

/// Summary returned by [`crate::MemoryStore::prune_tracked_threads`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PruneThreadsReport {
    pub archived_ids: Vec<String>,
    pub removed_ids: Vec<String>,
    pub remaining_active: usize,
    pub remaining_archived: usize,
}

/// Lifecycle state of a daemon-backed reminder stored in `history.db::reminders`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReminderStatus {
    Pending,
    Fired,
    Cancelled,
}

impl ReminderStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Fired => "fired",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, CopilotError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "fired" => Ok(Self::Fired),
            "cancelled" | "canceled" => Ok(Self::Cancelled),
            other => Err(CopilotError::Memory(format!(
                "unknown reminder status {other:?}"
            ))),
        }
    }
}

impl fmt::Display for ReminderStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Input parameters for scheduling a new daemon-backed reminder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReminderInput {
    pub title: String,
    pub message: String,
    pub fire_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wake_prompt: Option<String>,
    /// Delivery target host: `"active"` (default, follow-me) or a canonical host alias.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_host: Option<String>,
}

/// Persisted daemon-backed reminder row stored in `history.db::reminders`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReminderRecord {
    pub id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uid: Option<String>,
    pub created_at: DateTime<Utc>,
    pub fire_at: DateTime<Utc>,
    pub title: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wake_prompt: Option<String>,
    pub status: ReminderStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fired_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_host: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_host: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hub_seq: Option<i64>,
}

/// Environment variable pair for an ACP stdio MCP server specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpEnvVar {
    pub name: String,
    pub value: String,
}

/// Stdio MCP server passed in ACP `session/new` `mcpServers`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerSpec {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: Vec<McpEnvVar>,
}

/// Compact audit entry recorded for each executed copilot action step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionLogEntry {
    pub timestamp: DateTime<Utc>,
    pub rung: ExecutionRung,
    pub summary: String,
    pub ok: bool,
}

/// Persistent snapshot of live desk state across turns.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeskState {
    #[serde(default)]
    pub active_threads: Vec<TrackedThread>,
    #[serde(default)]
    pub recent_actions: Vec<ActionLogEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_host: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_window: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_pr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_file: Option<String>,
    /// User-selected Gemini model slug persisted from the HUD across restarts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_model: Option<String>,
    /// Cached mapping of local interactive cockpit project name -> project ID
    /// (capped at [`MAX_KNOWN_PROJECTS`]).
    ///
    /// Serialized under the stable `known_t3_projects` JSON key for backward
    /// compatibility with existing `desk_state.json` files while also accepting
    /// `known_projects`.
    #[serde(
        default,
        rename = "known_t3_projects",
        alias = "known_projects",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub known_projects: BTreeMap<String, String>,
    /// Host-scoped interactive cockpit project maps (`host_alias -> (project_name -> project_id)`)
    /// so per-host project IDs never collide across fleet hosts.
    ///
    /// Serialized under the stable `known_t3_projects_by_host` JSON key for backward
    /// compatibility with existing `desk_state.json` and `/v1/copilot` (`sai:9488`)
    /// payloads while also accepting `known_projects_by_host`.
    #[serde(
        default,
        rename = "known_t3_projects_by_host",
        alias = "known_projects_by_host",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub known_projects_by_host: BTreeMap<String, BTreeMap<String, String>>,
    /// Rolling list of recently read/edited working files (most-recent-first,
    /// capped at [`MAX_RECENT_FILES`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_files: Vec<String>,
    /// Most recently observed or interacted T3 thread ID across turns/reloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_thread_id: Option<String>,
    /// Last applied monotonic sequence number from the Fleet Copilot Hub.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_hub_seq: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<DateTime<Utc>>,
}

/// Summary of one configured desktop fleet host (local or remote Tailscale peer).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetPeerSummary {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_name: Option<String>,
    pub online: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t3_environment_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_device: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_locked: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_active_at: Option<DateTime<Utc>>,
}

/// Grounded machine, workspace, and fleet identity injected on Turn 1 of a fresh
/// warm `agy` session so the model always knows which machine it is running on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeIdentity {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_alias: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_hostname: Option<String>,
    #[serde(default)]
    pub platform: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub username: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub target_host: String,
    #[serde(default)]
    pub fleet_peers: Vec<FleetPeerSummary>,
}

impl Default for RuntimeIdentity {
    fn default() -> Self {
        Self {
            local_alias: None,
            local_hostname: None,
            platform: std::env::consts::OS.to_string(),
            username: None,
            home_dir: None,
            cwd: None,
            target_host: DEFAULT_HOST.to_string(),
            fleet_peers: Vec::new(),
        }
    }
}

/// Reusable markdown playbook loaded from `playbooks_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedPlaybook {
    pub slug: String,
    pub trigger: String,
    pub content: String,
}

/// Materialized memory snapshot injected into a fresh warm `agy` session preamble.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBundle {
    #[serde(default)]
    pub profile: String,
    #[serde(default)]
    pub playbooks: Vec<LoadedPlaybook>,
    #[serde(default)]
    pub desk_state: DeskState,
}

/// Single episodic history row stored in `history.db` (SQLite + FTS5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodicRecord {
    #[serde(default)]
    pub id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uid: Option<String>,
    pub timestamp: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    pub host: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pr_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hub_seq: Option<i64>,
}

/// Ranked FTS5 search hit from episodic history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySearchHit {
    pub record: EpisodicRecord,
    pub rank: f64,
}

/// Structured background event persisted in `history.db` (`events` table)
/// so background status updates (e.g. T3 thread transitions, milestones) stay
/// internal to Copilot's state and remain queryable later without disrupting
/// the user's HUD chat transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundEventRecord {
    #[serde(default)]
    pub id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uid: Option<String>,
    pub timestamp: DateTime<Utc>,
    /// Event category (e.g. `"t3_thread_status"`, `"milestone"`).
    pub kind: String,
    /// Producer name (e.g. `"thread_watcher"`).
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    pub title: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hub_seq: Option<i64>,
}

// ---------------------------------------------------------------------------
// Execution category & effort types
// ---------------------------------------------------------------------------

/// High-level execution category recorded in `DeskState::recent_actions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionRung {
    /// Local CLI, MCP tool, or board command execution.
    Cli,
    /// Background Accessibility / non-intrusive desktop RPC.
    BackgroundAx,
    /// Visual Guide Mode overlays or dry-run preview actions.
    VisualGuide,
    /// Asynchronous coding agent thread (T3).
    AsyncAgent,
    /// Memory read/write operation (profile, playbooks, episodic FTS5).
    Memory,
    /// Direct natural-language answer without tool execution.
    DirectReply,
}

impl ExecutionRung {
    /// Stable snake_case label matching the wire representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::BackgroundAx => "background_ax",
            Self::VisualGuide => "visual_guide",
            Self::AsyncAgent => "async_agent",
            Self::Memory => "memory",
            Self::DirectReply => "direct_reply",
        }
    }
}

impl fmt::Display for ExecutionRung {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reasoning effort budget (`thought_level`) configured on `agy acp`.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum LlmEffort {
    #[default]
    Low,
    Medium,
    High,
}

impl LlmEffort {
    /// Stable lowercase label matching CLI flags and wire JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Return the next higher effort tier, clamping at [`LlmEffort::High`].
    #[must_use]
    pub const fn escalate(self) -> Self {
        match self {
            Self::Low => Self::Medium,
            Self::Medium | Self::High => Self::High,
        }
    }
}

impl fmt::Display for LlmEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Captured result of running a local `board` or utility CLI command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliCommandOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub duration_ms: u64,
}

/// Capabilities reported by an interactive cockpit host (`board host info`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCapabilities {
    #[serde(default)]
    pub supports_steer: bool,
    #[serde(default)]
    pub supports_interrupt: bool,
    #[serde(default)]
    pub supports_pr_link: bool,
    #[serde(default)]
    pub supports_worktree_create: bool,
}

/// Metadata reported by `board host info [--device <alias>] --json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostInfo {
    /// Active interactive host kind (`"t3"`, `"orca"`, `"herdr"`, `"none"`, etc.).
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default)]
    pub available: bool,
    #[serde(default)]
    pub capabilities: HostCapabilities,
}

/// Normalized project entry returned by `board host projects [--device <alias>] --json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostProject {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_branch: Option<String>,
}

/// Normalized summary of an interactive coding session/thread across any Layer-3 cockpit
/// (`t3`, `orca`, `herdr`, etc.).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadSummary {
    pub thread_id: String,
    pub status: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_message: Option<String>,
    #[serde(default)]
    pub raw_output: String,
    /// Optional cockpit host kind (`"t3"`, `"orca"`, `"herdr"`, etc.) reported by `board host`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_kind: Option<String>,
    /// Optional project name or ID associated with this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Optional working directory for this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Optional board agent ID associated with this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// Optional cockpit deep link (`t3://...`, `orca://...`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deep_link: Option<String>,
    /// Optional timestamp string (`updated_at`) reported by `board host`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

/// Backwards-compatible alias for [`ThreadSummary`].
pub type T3ThreadSummary = ThreadSummary;

// ---------------------------------------------------------------------------
// Error contract
// ---------------------------------------------------------------------------

/// Typed error contract shared across all `desktop-copilot` components.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CopilotError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("memory error: {0}")]
    Memory(String),
    #[error("llm error: {0}")]
    Llm(String),
    #[error("cli error: {0}")]
    Cli(String),
    #[error("desktop rpc error: {0}")]
    Desktop(String),
    #[error("t3 error: {0}")]
    T3(String),
    #[error("tts error: {0}")]
    Tts(String),
    #[error("stt error: {0}")]
    Stt(String),
    #[error("hub error: {0}")]
    Hub(String),
    #[error("cancelled: {0}")]
    Cancelled(String),
    #[error("policy denied: {0}")]
    PolicyDenied(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
}

impl From<RpcError> for CopilotError {
    fn from(err: RpcError) -> Self {
        match err.code {
            desktop_proto::ErrorCode::StoppedByUser | desktop_proto::ErrorCode::PausedByUser => {
                Self::Cancelled(err.to_string())
            }
            desktop_proto::ErrorCode::PolicyDenied => Self::PolicyDenied(err.to_string()),
            desktop_proto::ErrorCode::InvalidInput => Self::InvalidInput(err.to_string()),
            _ => Self::Desktop(err.to_string()),
        }
    }
}

impl From<rusqlite::Error> for CopilotError {
    fn from(err: rusqlite::Error) -> Self {
        Self::Memory(err.to_string())
    }
}

// ---------------------------------------------------------------------------
// Mockable trait boundaries (zero platform dependencies)
// ---------------------------------------------------------------------------

/// Boxed future returned by [`DesktopTransport::call`].
pub type DesktopCallFuture<'a> =
    Pin<Box<dyn Future<Output = Result<RpcResult, RpcError>> + Send + 'a>>;

/// Transport abstraction decoupling `desktop-copilot` from `desktop::client::DesktopClient`.
///
/// Used by [`crate::ThreadWatcher`] for optional non-blocking Guide Mode callouts.
pub trait DesktopTransport: Send + Sync {
    fn call<'a>(&'a self, host: Option<&'a str>, method: RpcMethod) -> DesktopCallFuture<'a>;
}

/// Layer-3-agnostic runner bridging interactive coding sessions (`board host`
/// across T3, Orca, Herdr, etc., or legacy `t3` fallback) and work-board CLI commands.
pub trait ThreadRunner: Send + Sync {
    /// Query active interactive host metadata and capabilities (`board host info`).
    fn host_info(&self, _host: Option<&str>, _stop: &AtomicBool) -> Result<HostInfo, CopilotError> {
        Err(CopilotError::Cli(
            "host_info is not supported by this thread runner".into(),
        ))
    }

    /// List registered projects on the target host (`board host projects`).
    fn list_projects(
        &self,
        _host: Option<&str>,
        _stop: &AtomicBool,
    ) -> Result<Vec<HostProject>, CopilotError> {
        Err(CopilotError::Cli(
            "list_projects is not supported by this thread runner".into(),
        ))
    }

    /// List interactive sessions/threads (`board host sessions` / `t3 thread list`).
    fn list_threads(
        &self,
        project: Option<&str>,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<Vec<ThreadSummary>, CopilotError>;

    /// Start a new interactive session/thread (`board host launch` / `t3 thread start`).
    fn start_thread(
        &self,
        project: &str,
        prompt: &str,
        host: Option<&str>,
        topic: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError>;

    /// Send a follow-up message to an existing session/thread (`board host send` / `t3 thread send`).
    fn send_thread(
        &self,
        thread_id: &str,
        message: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError>;

    /// Read bounded status & recent messages of a session/thread (`board host read` / `t3 thread show`).
    fn show_thread(
        &self,
        thread_id: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError>;

    /// Interrupt an active turn cleanly (`board host interrupt` / `t3 thread interrupt`).
    fn interrupt_thread(
        &self,
        _thread_id: &str,
        _host: Option<&str>,
        _stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        Err(CopilotError::Cli(
            "interrupt_thread is not supported by this thread runner".into(),
        ))
    }

    /// Run an arbitrary `board` CLI subcommand.
    fn run_board(
        &self,
        args: &[String],
        stop: &AtomicBool,
    ) -> Result<CliCommandOutput, CopilotError>;

    /// Returns `true` when this runner can target remote hosts/devices (e.g. via
    /// `board host ... --device <alias>`).
    fn supports_remote_hosts(&self) -> bool {
        false
    }
}
