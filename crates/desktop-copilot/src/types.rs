//! Shared domain types, configuration, error contracts, and mockable trait
//! boundaries for Tier 2 `desktop-copilot` subsystems (`memory`, `context`,
//! `router`, watcher/engine, and HUD bridges).

use std::ffi::OsStr;
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default idle duration before resetting sliding visual/context state (10 minutes).
pub const DEFAULT_IDLE_RESET_SECS: u64 = 600;
/// Default maximum number of recent visual frames retained in the sliding prompt.
pub const DEFAULT_MAX_VISUAL_FRAMES: usize = 2;
/// Default maximum number of recent action log entries retained in desk state.
pub const DEFAULT_MAX_ACTION_LOG: usize = 10;
/// Default maximum router loop steps executed per user turn.
pub const DEFAULT_MAX_STEPS_PER_TURN: usize = 8;
/// Default desktop target host alias.
pub const DEFAULT_HOST: &str = "local";
/// Default global activation hotkey for the copilot HUD.
pub const DEFAULT_HOTKEY: &str = "cmd+shift+space";
/// Default timeout for a single CLI rung command invocation.
pub const DEFAULT_CLI_TIMEOUT_SECS: u64 = 30;
/// Default maximum combined byte capture for CLI command output.
pub const DEFAULT_CLI_MAX_OUTPUT_BYTES: usize = 16_384;
/// Default fast/light Gemini 4 model for warm persistent copilot sessions.
pub const DEFAULT_COPILOT_MODEL: &str = "gemini-4-hydrogen";
/// Default smart Gemini 4 model for complex copilot tasks.
pub const DEFAULT_SMART_COPILOT_MODEL: &str = "gemini-4-neon";
/// Default live context window token count that triggers automatic session reset.
pub const DEFAULT_AUTO_RESET_CONTEXT_TOKENS: usize = 120_000;
/// Minimum allowed value for [`CopilotConfig::auto_reset_context_tokens`].
pub const MIN_AUTO_RESET_CONTEXT_TOKENS: usize = 8_000;

/// Curated Gemini 4 Antigravity model choices `(slug, display_label)`.
pub const COPILOT_MODEL_CHOICES: &[(&str, &str)] = &[
    ("gemini-4-hydrogen", "Hydrogen (Fast)"),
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
    /// Seconds of inactivity after which volatile sliding context resets.
    pub idle_reset_secs: u64,
    /// Maximum number of recent visual frames attached to an LLM prompt.
    pub max_visual_frames: usize,
    /// Maximum number of recent action entries kept in `DeskState`.
    pub max_action_log: usize,
    /// Maximum number of tool/action steps allowed within a single user turn.
    pub max_steps_per_turn: usize,
    /// Default reasoning effort level used on the first step of a turn.
    pub default_effort: LlmEffort,
    /// Default desktop host alias (`"local"` or a configured fleet peer).
    pub default_host: String,
    /// Optional global hotkey binding for summoning the copilot HUD.
    pub hotkey: Option<String>,
    /// Path to the `agy` CLI binary used for warm `stream-json` sessions.
    pub agy_bin: PathBuf,
    /// Path to the `agy-run` headless LLM CLI binary.
    pub agy_run_path: PathBuf,
    /// Primary Gemini 4 model slug for copilot sessions (default `"gemini-4-hydrogen"`).
    pub model: String,
    /// Smart Gemini 4 model slug for heavier reasoning (default `"gemini-4-neon"`).
    pub smart_model: String,
    /// Live context token threshold at which a warm session automatically resets.
    pub auto_reset_context_tokens: usize,
    /// Path to the `t3` CLI binary for managing async coding threads.
    pub t3_bin: PathBuf,
    /// Path to the `board` CLI binary for work-board operations.
    pub board_bin: PathBuf,
    /// Per-command execution timeout for the CLI rung, in seconds.
    pub cli_timeout_secs: u64,
    /// Maximum byte size retained from CLI stdout/stderr before truncation.
    pub cli_max_output_bytes: usize,
}

impl Default for CopilotConfig {
    fn default() -> Self {
        let home = default_home_dir();
        let memory_dir = home.join(".config").join("agent-desktop").join("copilot");
        let agy_default = home.join(".local").join("bin").join("agy");
        let agy_run_default = home.join(".local").join("bin").join("agy-run");
        let t3_default = home.join(".local").join("bin").join("t3");
        let board_default = home.join(".cargo").join("bin").join("board");
        Self {
            profile_path: memory_dir.join("profile.md"),
            playbooks_dir: memory_dir.join("playbooks"),
            desk_state_path: memory_dir.join("desk_state.json"),
            history_db_path: memory_dir.join("history.db"),
            memory_dir,
            idle_reset_secs: DEFAULT_IDLE_RESET_SECS,
            max_visual_frames: DEFAULT_MAX_VISUAL_FRAMES,
            max_action_log: DEFAULT_MAX_ACTION_LOG,
            max_steps_per_turn: DEFAULT_MAX_STEPS_PER_TURN,
            default_effort: LlmEffort::Low,
            default_host: DEFAULT_HOST.to_string(),
            hotkey: Some(DEFAULT_HOTKEY.to_string()),
            agy_bin: resolve_executable(&agy_default, "agy", &default_agy_candidates(&home)),
            agy_run_path: resolve_executable(
                &agy_run_default,
                "agy-run",
                &default_agy_run_candidates(&home),
            ),
            model: DEFAULT_COPILOT_MODEL.to_string(),
            smart_model: DEFAULT_SMART_COPILOT_MODEL.to_string(),
            auto_reset_context_tokens: DEFAULT_AUTO_RESET_CONTEXT_TOKENS,
            t3_bin: resolve_executable(&t3_default, "t3", &default_t3_candidates(&home)),
            board_bin: resolve_executable(
                &board_default,
                "board",
                &default_board_candidates(&home),
            ),
            cli_timeout_secs: DEFAULT_CLI_TIMEOUT_SECS,
            cli_max_output_bytes: DEFAULT_CLI_MAX_OUTPUT_BYTES,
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
        validate_non_empty_path("agy_run_path", &self.agy_run_path)?;
        validate_non_empty_path("t3_bin", &self.t3_bin)?;
        validate_non_empty_path("board_bin", &self.board_bin)?;
        validate_gemini_model("model", &self.model)?;
        validate_gemini_model("smart_model", &self.smart_model)?;

        if self.auto_reset_context_tokens < MIN_AUTO_RESET_CONTEXT_TOKENS {
            return Err(CopilotError::Config(format!(
                "auto_reset_context_tokens must be at least {MIN_AUTO_RESET_CONTEXT_TOKENS}"
            )));
        }

        if self.idle_reset_secs == 0 {
            return Err(CopilotError::Config(
                "idle_reset_secs must be greater than 0".into(),
            ));
        }
        if self.max_visual_frames == 0 {
            return Err(CopilotError::Config(
                "max_visual_frames must be greater than 0".into(),
            ));
        }
        if self.max_steps_per_turn == 0 {
            return Err(CopilotError::Config(
                "max_steps_per_turn must be greater than 0".into(),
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
        Ok(())
    }
}

fn validate_non_empty_path(field: &str, path: &std::path::Path) -> Result<(), CopilotError> {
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
    max_visual_frames: Option<usize>,
    #[serde(default)]
    max_action_log: Option<usize>,
    #[serde(default)]
    max_steps_per_turn: Option<usize>,
    #[serde(default)]
    default_effort: Option<LlmEffort>,
    #[serde(default)]
    default_host: Option<String>,
    #[serde(default, deserialize_with = "deserialize_present_option")]
    hotkey: Option<Option<String>>,
    #[serde(default)]
    agy_bin: Option<PathBuf>,
    #[serde(default)]
    agy_run_path: Option<PathBuf>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    smart_model: Option<String>,
    #[serde(default)]
    auto_reset_context_tokens: Option<usize>,
    #[serde(default)]
    t3_bin: Option<PathBuf>,
    #[serde(default)]
    board_bin: Option<PathBuf>,
    #[serde(default)]
    cli_timeout_secs: Option<u64>,
    #[serde(default)]
    cli_max_output_bytes: Option<usize>,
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
        if let Some(max_visual_frames) = raw.max_visual_frames {
            cfg.max_visual_frames = max_visual_frames;
        }
        if let Some(max_action_log) = raw.max_action_log {
            cfg.max_action_log = max_action_log;
        }
        if let Some(max_steps_per_turn) = raw.max_steps_per_turn {
            cfg.max_steps_per_turn = max_steps_per_turn;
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
        if let Some(agy_run_path) = raw.agy_run_path {
            cfg.agy_run_path = agy_run_path;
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

pub(crate) fn default_agy_run_candidates(home: &Path) -> [PathBuf; 3] {
    [
        home.join(".local").join("bin").join("agy-run"),
        PathBuf::from("/opt/homebrew/bin/agy-run"),
        PathBuf::from("/usr/local/bin/agy-run"),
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

pub(crate) fn resolve_default_agy_run(configured: &Path) -> PathBuf {
    let home = default_home_dir();
    resolve_executable(configured, "agy-run", &default_agy_run_candidates(&home))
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

/// Summary of an active or recently touched asynchronous coding thread (e.g. T3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackedThread {
    pub thread_id: String,
    pub host: String,
    pub project: String,
    pub topic: String,
    pub status: String,
    pub updated_at: DateTime<Utc>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<DateTime<Utc>>,
}

/// Reusable markdown playbook loaded from `playbooks_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedPlaybook {
    pub slug: String,
    pub trigger: String,
    pub content: String,
}

/// Materialized memory snapshot injected into the sliding prompt builder.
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
}

/// Ranked FTS5 search hit from episodic history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySearchHit {
    pub record: EpisodicRecord,
    pub rank: f64,
}

// ---------------------------------------------------------------------------
// Sliding context types
// ---------------------------------------------------------------------------

/// Reference to a captured desktop visual frame retained in the sliding window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualFrameRef {
    pub id: String,
    pub captured_at: DateTime<Utc>,
    pub host: String,
    pub app: String,
    pub window_title: String,
    pub image_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_text: Option<String>,
    pub estimated_vision_tokens: usize,
}

/// Estimated token usage split across cacheable prefix, dynamic text, and vision frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenBudgetEstimate {
    pub prefix_tokens: usize,
    pub dynamic_text_tokens: usize,
    pub vision_tokens: usize,
    pub total_tokens: usize,
}

impl TokenBudgetEstimate {
    /// Compute an estimate from its three components using saturating addition.
    #[must_use]
    pub const fn from_parts(
        prefix_tokens: usize,
        dynamic_text_tokens: usize,
        vision_tokens: usize,
    ) -> Self {
        let total_tokens = prefix_tokens
            .saturating_add(dynamic_text_tokens)
            .saturating_add(vision_tokens);
        Self {
            prefix_tokens,
            dynamic_text_tokens,
            vision_tokens,
            total_tokens,
        }
    }
}

/// Prompt assembled by the sliding context manager for one LLM router step.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlidingPrompt {
    pub static_prefix: String,
    pub dynamic_suffix: String,
    #[serde(default)]
    pub image_paths: Vec<PathBuf>,
    #[serde(default)]
    pub budget: TokenBudgetEstimate,
}

// ---------------------------------------------------------------------------
// Router & 4-rung execution ladder types
// ---------------------------------------------------------------------------

/// Execution rung chosen by the router for a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionRung {
    /// Rung 1: direct local shell/CLI or board command.
    Cli,
    /// Rung 2: background Accessibility / non-intrusive desktop RPC.
    BackgroundAx,
    /// Rung 3: visual Guide Mode overlays or dry-run preview actions.
    VisualGuide,
    /// Rung 4: delegate to or inspect an async coding agent thread (T3).
    AsyncAgent,
    /// Memory read/write operation (profile, playbooks, episodic FTS5).
    Memory,
    /// Direct natural-language answer without further tool execution.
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

/// Reasoning effort budget passed to the LLM backend.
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

/// Tagged union of all actions the copilot router can request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CopilotAction {
    RunCli {
        command: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<String>,
        #[serde(default)]
        confirm: bool,
    },
    DesktopRpc {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
        method: desktop_proto::RpcMethod,
    },
    GuideOverlay {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
        params: desktop_proto::OverlayParams,
    },
    /// Non-mutating dry-run desktop action preview (`params.dry_run` is forced
    /// to `true` on deserialization so an LLM cannot bypass preview mode).
    DryRunAct {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
        #[serde(deserialize_with = "deserialize_dry_run_act_params")]
        params: desktop_proto::ActParams,
    },
    StartT3Thread {
        project: String,
        prompt: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        topic: Option<String>,
    },
    SendT3Thread {
        thread_id: String,
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
    },
    CheckT3Thread {
        thread_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
    },
    ListT3Threads {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        project: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
    },
    BoardCommand {
        args: Vec<String>,
    },
    UpdateProfile {
        rule: String,
    },
    SavePlaybook {
        slug: String,
        content: String,
    },
    MemorySearch {
        query: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limit: Option<usize>,
    },
    Respond {
        message: String,
        #[serde(default)]
        keep_overlays: bool,
    },
}

impl CopilotAction {
    /// Natural execution rung corresponding to this action variant.
    #[must_use]
    pub const fn default_rung(&self) -> ExecutionRung {
        match self {
            Self::RunCli { .. } | Self::BoardCommand { .. } => ExecutionRung::Cli,
            Self::DesktopRpc { .. } => ExecutionRung::BackgroundAx,
            Self::GuideOverlay { .. } | Self::DryRunAct { .. } => ExecutionRung::VisualGuide,
            Self::StartT3Thread { .. }
            | Self::SendT3Thread { .. }
            | Self::CheckT3Thread { .. }
            | Self::ListT3Threads { .. } => ExecutionRung::AsyncAgent,
            Self::UpdateProfile { .. } | Self::SavePlaybook { .. } | Self::MemorySearch { .. } => {
                ExecutionRung::Memory
            }
            Self::Respond { .. } => ExecutionRung::DirectReply,
        }
    }
}

/// Request handed to an [`LlmBackend`] for one router decision step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmTurnRequest {
    pub prompt: SlidingPrompt,
    pub effort: LlmEffort,
    pub timeout_ms: u64,
}

/// Structured decision returned by an [`LlmBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmTurnResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought: Option<String>,
    pub rung: ExecutionRung,
    #[serde(default)]
    pub escalate_effort: bool,
    pub action: CopilotAction,
}

/// Final summary returned after a complete copilot turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotTurnOutcome {
    pub reply: String,
    pub steps_executed: usize,
    pub rungs_used: Vec<ExecutionRung>,
    pub escalated: bool,
    pub budget: TokenBudgetEstimate,
    #[serde(default)]
    pub tracked_threads_delta: Vec<TrackedThread>,
}

/// Captured result of running a local CLI or board command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliCommandOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub duration_ms: u64,
}

/// Normalized summary of an async T3 coding thread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct T3ThreadSummary {
    pub thread_id: String,
    pub status: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_message: Option<String>,
    #[serde(default)]
    pub raw_output: String,
}

// ---------------------------------------------------------------------------
// HUD bridge message types
// ---------------------------------------------------------------------------

/// Command sent from a platform HUD (e.g. macOS floating panel) to the copilot runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HudCommand {
    SubmitPrompt {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
    },
    CancelTurn,
    ClearOverlays,
    ResetContext,
    ToggleVisibility,
    Shutdown,
}

/// Status update published from the copilot runtime to the platform HUD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HudStatus {
    Idle,
    Thinking {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rung: Option<ExecutionRung>,
        effort: LlmEffort,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    StepUpdate {
        step: usize,
        rung: ExecutionRung,
        summary: String,
    },
    Reply {
        message: String,
        #[serde(default)]
        rungs_used: Vec<ExecutionRung>,
        #[serde(default)]
        budget: TokenBudgetEstimate,
    },
    Error {
        message: String,
    },
}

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
    #[error("cancelled: {0}")]
    Cancelled(String),
    #[error("policy denied: {0}")]
    PolicyDenied(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
}

impl From<desktop_proto::RpcError> for CopilotError {
    fn from(err: desktop_proto::RpcError) -> Self {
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

fn deserialize_dry_run_act_params<'de, D>(
    deserializer: D,
) -> Result<desktop_proto::ActParams, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let mut params = desktop_proto::ActParams::deserialize(deserializer)?;
    params.dry_run = true;
    Ok(params)
}

impl From<rusqlite::Error> for CopilotError {
    fn from(err: rusqlite::Error) -> Self {
        Self::Memory(err.to_string())
    }
}

// ---------------------------------------------------------------------------
// Mockable trait boundaries (zero platform dependencies)
// ---------------------------------------------------------------------------

/// Backend responsible for turning a [`SlidingPrompt`] into a structured [`LlmTurnResponse`].
pub trait LlmBackend: Send + Sync {
    fn complete(
        &self,
        req: &LlmTurnRequest,
        stop: &AtomicBool,
    ) -> Result<LlmTurnResponse, CopilotError>;
}

/// Runner executing bounded local shell commands for Rung 1 (`ExecutionRung::Cli`).
pub trait CliRunner: Send + Sync {
    fn run(
        &self,
        command: &str,
        cwd: Option<&str>,
        timeout: Duration,
        max_bytes: usize,
        stop: &AtomicBool,
    ) -> Result<CliCommandOutput, CopilotError>;
}

/// Runner bridging async coding threads (`t3`) and work-board CLI commands (`board`).
pub trait T3Runner: Send + Sync {
    fn list_threads(
        &self,
        project: Option<&str>,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<Vec<T3ThreadSummary>, CopilotError>;

    fn start_thread(
        &self,
        project: &str,
        prompt: &str,
        host: Option<&str>,
        topic: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<T3ThreadSummary, CopilotError>;

    fn send_thread(
        &self,
        thread_id: &str,
        message: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<T3ThreadSummary, CopilotError>;

    fn show_thread(
        &self,
        thread_id: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<T3ThreadSummary, CopilotError>;

    fn run_board(
        &self,
        args: &[String],
        stop: &AtomicBool,
    ) -> Result<CliCommandOutput, CopilotError>;
}

/// Platform-neutral bridge connecting a UI HUD to the copilot loop.
pub trait HudBridge: Send + Sync {
    fn publish_status(&self, status: HudStatus) -> Result<(), CopilotError>;

    fn try_recv_command(&self) -> Result<Option<HudCommand>, CopilotError>;
}
