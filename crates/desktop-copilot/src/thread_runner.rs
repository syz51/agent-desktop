//! Layer-3-agnostic [`ThreadRunner`] implementation backed by `board host`
//! (`agent-board-1064`, Contract A) with automatic local fallback to
//! [`LocalT3Runner`] when `board host` is unavailable.
//!
//! Invokes:
//! - `board host info [--device <alias>] --json`
//! - `board host projects [--device <alias>] --json`
//! - `board host sessions [--device <alias>] [--project <p>] [--active] --json`
//! - `board host launch [--device <alias>] --project <p> --prompt <text> [--title <t>] [--worktree <mode>] --json`
//! - `board host send [--device <alias>] <session-id> --message <text> [--steer] --json`
//! - `board host read [--device <alias>] <session-id> [--messages <n>] --json`
//! - `board host interrupt [--device <alias>] <session-id> --json`

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use serde_json::Value;

use crate::t3_runner::{
    DEFAULT_T3_MAX_OUTPUT_BYTES, DEFAULT_T3_SHOW_MESSAGES, LocalT3Runner, ProcessError,
    extract_last_message, first_non_empty_str, parse_t3_thread_show, require_non_empty,
    run_board_cli, run_process, truncate_head_tail,
};
use crate::types::{
    CliCommandOutput, CopilotConfig, CopilotError, DEFAULT_CLI_MAX_OUTPUT_BYTES,
    DEFAULT_CLI_TIMEOUT_SECS, HostCapabilities, HostInfo, HostProject, ThreadRunner, ThreadSummary,
    resolve_default_board,
};

/// Result of attempting a `board host` CLI subprocess call before fallback handling.
enum BoardHostExecError {
    /// `board` binary is missing or is an older version lacking the `host` subcommand.
    Unavailable(String),
    /// A real execution/domain error from `board host` (must NOT fall back to `LocalT3Runner`).
    Error(CopilotError),
}

/// Layer-3-agnostic [`ThreadRunner`] backed by `board host` CLI (`agent-board-1064`)
/// with automatic local fallback to [`LocalT3Runner`] when `board host` is unavailable.
///
/// Works identically across T3 Code, Orca, Herdr, or pure ACP (`kind = "none"`) with
/// zero `t3` binary installed, and supports remote hosts via `--device <alias>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoardHostThreadRunner {
    pub board_bin: PathBuf,
    pub fallback: Option<LocalT3Runner>,
    pub local_host_alias: Option<String>,
    /// Optional mapping from fleet host alias (lowercased) -> `board --device` name
    /// populated from `[fleet_meta.<alias>].board_device`.
    pub device_aliases: BTreeMap<String, String>,
    pub timeout: Duration,
    pub max_output_bytes: usize,
    pub default_cwd: Option<PathBuf>,
}

impl Default for BoardHostThreadRunner {
    fn default() -> Self {
        Self::from_config(&CopilotConfig::default())
    }
}

impl BoardHostThreadRunner {
    /// Create a `board host` runner without legacy `LocalT3Runner` fallback.
    #[must_use]
    pub fn new(board_bin: impl Into<PathBuf>) -> Self {
        Self {
            board_bin: board_bin.into(),
            fallback: None,
            local_host_alias: None,
            device_aliases: BTreeMap::new(),
            timeout: Duration::from_secs(DEFAULT_CLI_TIMEOUT_SECS),
            max_output_bytes: DEFAULT_CLI_MAX_OUTPUT_BYTES,
            default_cwd: None,
        }
    }

    /// Construct a runner from [`CopilotConfig`], resolving `board` and attaching
    /// [`LocalT3Runner::from_config`] as an automatic local-only fallback when
    /// `board host` is not yet available on the machine.
    #[must_use]
    pub fn from_config(config: &CopilotConfig) -> Self {
        let mut device_aliases = BTreeMap::new();
        for (alias, meta) in &config.fleet_meta {
            if let Some(dev) = meta
                .board_device
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                device_aliases.insert(alias.trim().to_ascii_lowercase(), dev.to_string());
            }
        }
        Self {
            board_bin: resolve_default_board(&config.board_bin),
            fallback: Some(LocalT3Runner::from_config(config)),
            local_host_alias: config.canonical_host_alias().map(ToString::to_string),
            device_aliases,
            timeout: config.cli_timeout(),
            max_output_bytes: config.cli_max_output_bytes,
            default_cwd: None,
        }
    }

    /// Attach a [`LocalT3Runner`] used automatically for local calls when `board host`
    /// is unavailable (missing `board` binary or older `board` without `host` subcommand).
    #[must_use]
    pub fn with_fallback(mut self, fallback: LocalT3Runner) -> Self {
        self.fallback = Some(fallback);
        self
    }

    /// Disable legacy [`LocalT3Runner`] fallback (require `board host` strictly).
    #[must_use]
    pub fn without_fallback(mut self) -> Self {
        self.fallback = None;
        self
    }

    /// Set this machine's canonical fleet host alias so calls targeting it omit `--device`.
    #[must_use]
    pub fn with_local_host_alias(mut self, alias: impl Into<String>) -> Self {
        let trimmed = alias.into();
        let trimmed = trimmed.trim().to_string();
        self.local_host_alias = (!trimmed.is_empty()).then_some(trimmed);
        self
    }

    /// Map a fleet host alias (case-insensitive) to a specific `board --device` name.
    #[must_use]
    pub fn with_device_alias(
        mut self,
        host_alias: impl Into<String>,
        board_device: impl Into<String>,
    ) -> Self {
        let key = host_alias.into().trim().to_ascii_lowercase();
        let val = board_device.into().trim().to_string();
        if !key.is_empty() && !val.is_empty() {
            self.device_aliases.insert(key, val);
        }
        self
    }

    /// Override per-command execution timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Override maximum retained stdout/stderr bytes for `run_board`.
    #[must_use]
    pub fn with_max_output_bytes(mut self, max_bytes: usize) -> Self {
        self.max_output_bytes = max_bytes;
        self
    }

    /// Optional default working directory for `board` subprocesses.
    #[must_use]
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.default_cwd = Some(cwd.into());
        self
    }

    /// Return `true` iff the local `board` binary exposes a live, available
    /// `board host` backend (`board host info --json` succeeds and reports `available: true`).
    #[must_use]
    pub fn probe_board_host_available(&self, stop: &AtomicBool) -> bool {
        let args = build_board_host_info_args(None);
        match self.run_board_host_raw(&args, stop) {
            Ok(out) => parse_board_host_info(&out).is_ok_and(|info| info.available),
            Err(BoardHostExecError::Unavailable(_)) | Err(BoardHostExecError::Error(_)) => false,
        }
    }

    /// List sessions with explicit `--active` filtering support.
    pub fn list_threads_with_options(
        &self,
        project: Option<&str>,
        host: Option<&str>,
        active_only: bool,
        stop: &AtomicBool,
    ) -> Result<Vec<ThreadSummary>, CopilotError> {
        let device = self.resolve_device(host)?;
        let args = build_board_host_sessions_args(device.as_deref(), project, active_only);
        match self.run_board_host_raw(&args, stop) {
            Ok(out) => parse_board_host_sessions(&out),
            Err(BoardHostExecError::Unavailable(reason)) => {
                self.fallback_or_err(device.as_deref(), reason, |t3| {
                    let mut list = t3.list_threads(project, None, stop)?;
                    if active_only {
                        list.retain(|s| !crate::watcher::is_attention_status(&s.status));
                    }
                    Ok(list)
                })
            }
            Err(BoardHostExecError::Error(err)) => Err(err),
        }
    }

    /// Launch a new interactive session with optional `--worktree <mode>`.
    pub fn start_thread_with_options(
        &self,
        project: &str,
        prompt: &str,
        host: Option<&str>,
        topic: Option<&str>,
        worktree: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        let device = self.resolve_device(host)?;
        let project = require_non_empty("project", project)?;
        let prompt = require_non_empty("prompt", prompt)?;
        let args =
            build_board_host_launch_args(device.as_deref(), project, prompt, topic, worktree);
        match self.run_board_host_raw(&args, stop) {
            Ok(out) => parse_board_host_launch(&out, project, topic),
            Err(BoardHostExecError::Unavailable(reason)) => {
                self.fallback_or_err(device.as_deref(), reason, |t3| {
                    t3.start_thread(project, prompt, None, topic, stop)
                })
            }
            Err(BoardHostExecError::Error(err)) => Err(err),
        }
    }

    /// Send a follow-up message to an existing session with optional `--steer`.
    pub fn send_thread_with_options(
        &self,
        thread_id: &str,
        message: &str,
        host: Option<&str>,
        steer: bool,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        let device = self.resolve_device(host)?;
        let session_id = validate_session_id(thread_id)?;
        let message = require_non_empty("message", message)?;
        let args = build_board_host_send_args(device.as_deref(), session_id, message, steer);
        match self.run_board_host_raw(&args, stop) {
            Ok(out) => parse_board_host_send(&out, session_id, message),
            Err(BoardHostExecError::Unavailable(reason)) => {
                self.fallback_or_err(device.as_deref(), reason, |t3| {
                    t3.send_thread(session_id, message, None, stop)
                })
            }
            Err(BoardHostExecError::Error(err)) => Err(err),
        }
    }

    /// Read bounded session state and up to `messages` recent messages.
    pub fn show_thread_with_messages(
        &self,
        thread_id: &str,
        host: Option<&str>,
        messages: Option<usize>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        self.show_thread_with_recent_messages(thread_id, host, messages, stop)
            .map(|(summary, _)| summary)
    }

    /// Read bounded session state together with structured bounded recent message
    /// items (when returned by `board host read --json` or `t3 thread show --json`).
    pub fn show_thread_with_recent_messages(
        &self,
        thread_id: &str,
        host: Option<&str>,
        messages: Option<usize>,
        stop: &AtomicBool,
    ) -> Result<(ThreadSummary, Vec<Value>), CopilotError> {
        let device = self.resolve_device(host)?;
        let session_id = validate_session_id(thread_id)?;
        let limit = messages.unwrap_or(DEFAULT_T3_SHOW_MESSAGES).clamp(1, 50);
        let args = build_board_host_read_args(device.as_deref(), session_id, messages);
        match self.run_board_host_raw(&args, stop) {
            Ok(out) => parse_board_host_read_with_messages(&out, session_id, limit),
            Err(BoardHostExecError::Unavailable(reason)) => {
                self.fallback_or_err(device.as_deref(), reason, |t3| {
                    let out = t3.show_thread_raw(session_id, limit, stop)?;
                    let summary = parse_t3_thread_show(&out, session_id)?;
                    let recent = serde_json::from_str::<Value>(out.trim())
                        .map(|val| extract_bounded_read_messages(&val, limit))
                        .unwrap_or_default();
                    Ok((summary, recent))
                })
            }
            Err(BoardHostExecError::Error(err)) => Err(err),
        }
    }

    /// Resolve `host: Option<&str>` into `None` (local host, omit `--device`) or
    /// `Some(device_alias)` (remote host, pass `--device <device_alias>`).
    fn resolve_device(&self, host: Option<&str>) -> Result<Option<String>, CopilotError> {
        let Some(raw) = host.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        if raw.eq_ignore_ascii_case("local") {
            return Ok(None);
        }
        if let Some(local_alias) = self.local_host_alias.as_deref() {
            if raw.eq_ignore_ascii_case(local_alias) {
                return Ok(None);
            }
            if let Some(local_dev) = self.device_aliases.get(&local_alias.to_ascii_lowercase())
                && raw.eq_ignore_ascii_case(local_dev)
            {
                return Ok(None);
            }
        }
        let mapped = self
            .device_aliases
            .get(&raw.to_ascii_lowercase())
            .map(String::as_str)
            .unwrap_or(raw);
        let validated = validate_device_alias(mapped)?;
        Ok(Some(validated.to_string()))
    }

    fn fallback_or_err<T>(
        &self,
        device: Option<&str>,
        unavailable_reason: String,
        fallback_fn: impl FnOnce(&LocalT3Runner) -> Result<T, CopilotError>,
    ) -> Result<T, CopilotError> {
        if let Some(dev) = device {
            return Err(CopilotError::Cli(format!(
                "board host is unavailable ({unavailable_reason}) and remote host {dev:?} requires `board host --device`"
            )));
        }
        if let Some(ref local_t3) = self.fallback {
            tracing::debug!(
                reason = %unavailable_reason,
                "board host unavailable; falling back to LocalT3Runner"
            );
            return fallback_fn(local_t3);
        }
        Err(CopilotError::Cli(format!(
            "board host is unavailable: {unavailable_reason}"
        )))
    }

    fn run_board_host_raw(
        &self,
        args: &[OsString],
        stop: &AtomicBool,
    ) -> Result<String, BoardHostExecError> {
        if self.timeout.is_zero() {
            return Err(BoardHostExecError::Error(CopilotError::Config(
                "board host runner timeout must be greater than 0".into(),
            )));
        }
        let capture_cap = self.max_output_bytes.max(DEFAULT_T3_MAX_OUTPUT_BYTES);
        let raw = run_process(
            &self.board_bin,
            args,
            self.default_cwd.as_deref(),
            None,
            self.timeout,
            capture_cap,
            stop,
        )
        .map_err(|err| match err {
            ProcessError::Cancelled => BoardHostExecError::Error(CopilotError::Cancelled(
                "board host command cancelled by stop flag".into(),
            )),
            ProcessError::TimedOut(d) => BoardHostExecError::Error(CopilotError::Cli(format!(
                "board host command timed out after {} ms",
                d.as_millis()
            ))),
            ProcessError::Spawn(msg) => BoardHostExecError::Unavailable(msg),
            ProcessError::Wait(msg) => BoardHostExecError::Error(CopilotError::Cli(msg)),
        })?;

        let (stdout, stdout_truncated) = raw.stdout.into_full_lossy_if_fits();
        let (stderr, _) = raw.stderr.into_truncated(4096);

        if raw.exit_code != 0 {
            let detail = extract_cli_failure_detail(&stdout, &stderr);
            if is_board_host_subcommand_unavailable(raw.exit_code, &stderr, &stdout) {
                return Err(BoardHostExecError::Unavailable(detail));
            }
            return Err(BoardHostExecError::Error(CopilotError::Cli(format!(
                "board host exited with code {}: {}",
                raw.exit_code, detail
            ))));
        }
        if stdout_truncated {
            return Err(BoardHostExecError::Error(CopilotError::Cli(format!(
                "board host output exceeded {capture_cap} byte safety cap"
            ))));
        }
        Ok(stdout)
    }
}

impl ThreadRunner for BoardHostThreadRunner {
    fn host_info(&self, host: Option<&str>, stop: &AtomicBool) -> Result<HostInfo, CopilotError> {
        let device = self.resolve_device(host)?;
        let args = build_board_host_info_args(device.as_deref());
        match self.run_board_host_raw(&args, stop) {
            Ok(out) => parse_board_host_info(&out),
            Err(BoardHostExecError::Unavailable(reason)) => {
                self.fallback_or_err(device.as_deref(), reason, |t3| t3.host_info(None, stop))
            }
            Err(BoardHostExecError::Error(err)) => Err(err),
        }
    }

    fn list_projects(
        &self,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<Vec<HostProject>, CopilotError> {
        let device = self.resolve_device(host)?;
        let args = build_board_host_projects_args(device.as_deref());
        match self.run_board_host_raw(&args, stop) {
            Ok(out) => parse_board_host_projects(&out),
            Err(BoardHostExecError::Unavailable(reason)) => {
                self.fallback_or_err(device.as_deref(), reason, |t3| t3.list_projects(None, stop))
            }
            Err(BoardHostExecError::Error(err)) => Err(err),
        }
    }

    fn list_threads(
        &self,
        project: Option<&str>,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<Vec<ThreadSummary>, CopilotError> {
        self.list_threads_with_options(project, host, false, stop)
    }

    fn start_thread(
        &self,
        project: &str,
        prompt: &str,
        host: Option<&str>,
        topic: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        self.start_thread_with_options(project, prompt, host, topic, None, stop)
    }

    fn send_thread(
        &self,
        thread_id: &str,
        message: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        self.send_thread_with_options(thread_id, message, host, false, stop)
    }

    fn show_thread(
        &self,
        thread_id: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        self.show_thread_with_messages(thread_id, host, Some(DEFAULT_T3_SHOW_MESSAGES), stop)
    }

    fn interrupt_thread(
        &self,
        thread_id: &str,
        host: Option<&str>,
        stop: &AtomicBool,
    ) -> Result<ThreadSummary, CopilotError> {
        let device = self.resolve_device(host)?;
        let session_id = validate_session_id(thread_id)?;
        let args = build_board_host_interrupt_args(device.as_deref(), session_id);
        match self.run_board_host_raw(&args, stop) {
            Ok(out) => parse_board_host_interrupt(&out, session_id),
            Err(BoardHostExecError::Unavailable(reason)) => {
                self.fallback_or_err(device.as_deref(), reason, |t3| {
                    t3.interrupt_thread(session_id, None, stop)
                })
            }
            Err(BoardHostExecError::Error(err)) => Err(err),
        }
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

    fn supports_remote_hosts(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Boundary validation & fallback classification
// ---------------------------------------------------------------------------

fn validate_session_id(raw: &str) -> Result<&str, CopilotError> {
    let trimmed = require_non_empty("session_id", raw)?;
    if trimmed.starts_with('-')
        || trimmed
            .chars()
            .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err(CopilotError::InvalidInput(format!(
            "session_id {trimmed:?} must not start with '-' or contain whitespace/control characters"
        )));
    }
    Ok(trimmed)
}

fn validate_device_alias(raw: &str) -> Result<&str, CopilotError> {
    let trimmed = require_non_empty("device", raw)?;
    if trimmed.starts_with('-')
        || trimmed
            .chars()
            .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err(CopilotError::InvalidInput(format!(
            "device {trimmed:?} must not start with '-' or contain whitespace/control characters"
        )));
    }
    Ok(trimmed)
}

fn push_flag_value(args: &mut Vec<OsString>, flag: &str, value: &str) {
    if value.starts_with('-') {
        args.push(OsString::from(format!("{flag}={value}")));
    } else {
        args.push(OsString::from(flag));
        args.push(OsString::from(value));
    }
}

fn push_optional_device(args: &mut Vec<OsString>, device: Option<&str>) {
    if let Some(dev) = device.map(str::trim).filter(|s| !s.is_empty()) {
        args.push(OsString::from("--device"));
        args.push(OsString::from(dev));
    }
}

/// Returns `true` when a non-zero `board host ...` exit clearly indicates that the
/// installed `board` CLI does not yet recognize the `host` subcommand (as opposed
/// to a real domain/runtime error returned by `board host`).
pub(crate) fn is_board_host_subcommand_unavailable(
    exit_code: i32,
    stderr: &str,
    stdout: &str,
) -> bool {
    if exit_code == 127 {
        return true;
    }
    let combined = format!("{stderr}\n{stdout}").to_ascii_lowercase();
    [
        "unrecognized subcommand 'host'",
        "unrecognized subcommand \"host\"",
        "unknown subcommand 'host'",
        "unknown subcommand \"host\"",
        "invalid subcommand 'host'",
        "unexpected argument 'host'",
        "no such subcommand: host",
        "not a board command: host",
    ]
    .iter()
    .any(|needle| combined.contains(needle))
}

fn extract_cli_failure_detail(stdout: &str, stderr: &str) -> String {
    for raw in [stdout.trim(), stderr.trim()] {
        if (raw.starts_with('{') || raw.starts_with('['))
            && let Ok(val) = serde_json::from_str::<Value>(raw)
            && let Some(msg) = extract_api_error_detail(&val)
        {
            return msg;
        }
    }
    if !stderr.trim().is_empty() {
        stderr.trim().to_string()
    } else {
        stdout.trim().chars().take(500).collect()
    }
}

fn extract_api_error_detail(val: &Value) -> Option<String> {
    let map = val.as_object()?;
    if let Some(err_val) = map.get("error") {
        if let Some(s) = err_val.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            return Some(s.to_string());
        }
        if let Some(err_map) = err_val.as_object() {
            return format_structured_error(err_map);
        }
    }
    if map.contains_key("code") && map.contains_key("message") {
        return format_structured_error(map);
    }
    None
}

fn format_structured_error(map: &serde_json::Map<String, Value>) -> Option<String> {
    let code = first_non_empty_str(map, &["code"]);
    let message = first_non_empty_str(map, &["message", "error"]);
    let next = first_non_empty_str(map, &["next", "hint"]);
    let mut parts = Vec::new();
    if let Some(c) = code {
        parts.push(c.to_string());
    }
    if let Some(m) = message {
        parts.push(m.to_string());
    }
    if parts.is_empty() {
        return None;
    }
    let mut rendered = parts.join(": ");
    if let Some(n) = next {
        rendered.push_str(" (next: ");
        rendered.push_str(n);
        rendered.push(')');
    }
    Some(rendered)
}

// ---------------------------------------------------------------------------
// Pure `board host` CLI argument builders (Contract A / agent-board-1064)
// ---------------------------------------------------------------------------

/// Build CLI args for `board host info [--device <alias>] --json`.
#[must_use]
pub fn build_board_host_info_args(device: Option<&str>) -> Vec<OsString> {
    let mut args = vec![OsString::from("host"), OsString::from("info")];
    push_optional_device(&mut args, device);
    args.push(OsString::from("--json"));
    args
}

/// Build CLI args for `board host projects [--device <alias>] --json`.
#[must_use]
pub fn build_board_host_projects_args(device: Option<&str>) -> Vec<OsString> {
    let mut args = vec![OsString::from("host"), OsString::from("projects")];
    push_optional_device(&mut args, device);
    args.push(OsString::from("--json"));
    args
}

/// Build CLI args for `board host sessions [--device <alias>] [--project <p>] [--active] --json`.
#[must_use]
pub fn build_board_host_sessions_args(
    device: Option<&str>,
    project: Option<&str>,
    active_only: bool,
) -> Vec<OsString> {
    let mut args = vec![OsString::from("host"), OsString::from("sessions")];
    push_optional_device(&mut args, device);
    if let Some(proj) = project.map(str::trim).filter(|s| !s.is_empty()) {
        push_flag_value(&mut args, "--project", proj);
    }
    if active_only {
        args.push(OsString::from("--active"));
    }
    args.push(OsString::from("--json"));
    args
}

/// Build CLI args for
/// `board host launch [--device <alias>] --project <p> --prompt <text> [--title <t>] [--worktree <mode>] --json`.
#[must_use]
pub fn build_board_host_launch_args(
    device: Option<&str>,
    project: &str,
    prompt: &str,
    title: Option<&str>,
    worktree: Option<&str>,
) -> Vec<OsString> {
    let mut args = vec![OsString::from("host"), OsString::from("launch")];
    push_optional_device(&mut args, device);
    push_flag_value(&mut args, "--project", project);
    push_flag_value(&mut args, "--prompt", prompt);
    if let Some(t) = title.map(str::trim).filter(|s| !s.is_empty()) {
        push_flag_value(&mut args, "--title", t);
    }
    if let Some(wt) = worktree.map(str::trim).filter(|s| !s.is_empty()) {
        push_flag_value(&mut args, "--worktree", wt);
    }
    args.push(OsString::from("--json"));
    args
}

/// Build CLI args for
/// `board host send [--device <alias>] <session-id> --message <text> [--steer] --json`.
#[must_use]
pub fn build_board_host_send_args(
    device: Option<&str>,
    session_id: &str,
    message: &str,
    steer: bool,
) -> Vec<OsString> {
    let mut args = vec![OsString::from("host"), OsString::from("send")];
    push_optional_device(&mut args, device);
    args.push(OsString::from(session_id));
    push_flag_value(&mut args, "--message", message);
    if steer {
        args.push(OsString::from("--steer"));
    }
    args.push(OsString::from("--json"));
    args
}

/// Build CLI args for
/// `board host read [--device <alias>] <session-id> [--messages <n>] --json`.
#[must_use]
pub fn build_board_host_read_args(
    device: Option<&str>,
    session_id: &str,
    messages: Option<usize>,
) -> Vec<OsString> {
    let mut args = vec![OsString::from("host"), OsString::from("read")];
    push_optional_device(&mut args, device);
    args.push(OsString::from(session_id));
    if let Some(n) = messages {
        args.push(OsString::from("--messages"));
        args.push(OsString::from(n.to_string()));
    }
    args.push(OsString::from("--json"));
    args
}

/// Build CLI args for `board host interrupt [--device <alias>] <session-id> --json`.
#[must_use]
pub fn build_board_host_interrupt_args(device: Option<&str>, session_id: &str) -> Vec<OsString> {
    let mut args = vec![OsString::from("host"), OsString::from("interrupt")];
    push_optional_device(&mut args, device);
    args.push(OsString::from(session_id));
    args.push(OsString::from("--json"));
    args
}

// ---------------------------------------------------------------------------
// Pure `board host` JSON response parsers (Contract A / agent-board-1064)
// ---------------------------------------------------------------------------

/// Parse `board host info --json` output:
/// `{ kind, device?, available, capabilities?: { supports_steer, supports_interrupt, supports_pr_link, supports_worktree_create } }`.
pub fn parse_board_host_info(raw: &str) -> Result<HostInfo, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::Cli(
            "board host info returned empty output".into(),
        ));
    }
    let val = serde_json::from_str::<Value>(trimmed)
        .map_err(|err| CopilotError::Cli(format!("invalid JSON from board host info: {err}")))?;
    if let Some(err_detail) = extract_api_error_detail(&val) {
        return Err(CopilotError::Cli(format!(
            "board host info error: {err_detail}"
        )));
    }
    let map = val
        .as_object()
        .ok_or_else(|| CopilotError::Cli("board host info JSON must be an object".into()))?;
    let kind = first_non_empty_str(map, &["kind", "host_kind"])
        .ok_or_else(|| CopilotError::Cli("board host info JSON missing kind".into()))?
        .to_string();
    let device = first_non_empty_str(map, &["device"]).map(ToOwned::to_owned);
    let available = map
        .get("available")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let caps_obj = map.get("capabilities").and_then(Value::as_object);
    let capabilities = HostCapabilities {
        supports_steer: caps_obj
            .and_then(|c| c.get("supports_steer"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        supports_interrupt: caps_obj
            .and_then(|c| c.get("supports_interrupt"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        supports_pr_link: caps_obj
            .and_then(|c| c.get("supports_pr_link"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        supports_worktree_create: caps_obj
            .and_then(|c| c.get("supports_worktree_create"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };
    Ok(HostInfo {
        kind,
        device,
        available,
        capabilities,
    })
}

/// Parse `board host projects --json` output:
/// `[{ id, name, root_path?, default_branch? }]` (or `{ projects: [...] }`).
pub fn parse_board_host_projects(raw: &str) -> Result<Vec<HostProject>, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let val = serde_json::from_str::<Value>(trimmed).map_err(|err| {
        CopilotError::Cli(format!("invalid JSON from board host projects: {err}"))
    })?;
    if let Some(err_detail) = extract_api_error_detail(&val) {
        return Err(CopilotError::Cli(format!(
            "board host projects error: {err_detail}"
        )));
    }
    let items = match &val {
        Value::Array(arr) => arr.as_slice(),
        Value::Object(map) => map
            .get("projects")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                CopilotError::Cli("unexpected JSON structure from board host projects".into())
            })?,
        _ => {
            return Err(CopilotError::Cli(
                "unexpected JSON structure from board host projects".into(),
            ));
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(map) = item.as_object() else {
            continue;
        };
        let Some(id) = first_non_empty_str(map, &["id", "project_id", "projectId"]) else {
            continue;
        };
        let name = first_non_empty_str(map, &["name", "title"])
            .unwrap_or(id)
            .to_string();
        out.push(HostProject {
            id: id.to_string(),
            name,
            root_path: first_non_empty_str(map, &["root_path", "rootPath", "path"])
                .map(ToOwned::to_owned),
            default_branch: first_non_empty_str(map, &["default_branch", "defaultBranch"])
                .map(ToOwned::to_owned),
        });
    }
    Ok(out)
}

/// Parse `board host sessions --json` output:
/// `[{ session_id, agent_id?, host_kind?, project?, cwd?, title?, status?, updated_at?, deep_link? }]`
/// (or `{ sessions: [...] }`).
pub fn parse_board_host_sessions(raw: &str) -> Result<Vec<ThreadSummary>, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let val = serde_json::from_str::<Value>(trimmed).map_err(|err| {
        CopilotError::Cli(format!("invalid JSON from board host sessions: {err}"))
    })?;
    if let Some(err_detail) = extract_api_error_detail(&val) {
        return Err(CopilotError::Cli(format!(
            "board host sessions error: {err_detail}"
        )));
    }
    let items = match &val {
        Value::Array(arr) => arr.as_slice(),
        Value::Object(map) => map
            .get("sessions")
            .or_else(|| map.get("threads"))
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                CopilotError::Cli("unexpected JSON structure from board host sessions".into())
            })?,
        _ => {
            return Err(CopilotError::Cli(
                "unexpected JSON structure from board host sessions".into(),
            ));
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let raw_item = serde_json::to_string(item).unwrap_or_default();
        if let Some(summary) = parse_host_session_object(item, None, None, None, None, &raw_item) {
            out.push(summary);
        }
    }
    Ok(out)
}

/// Parse `board host launch --json` output:
/// `{ session_id, agent_id?, deep_link?, status?, title?, host_kind?, project?, cwd?, updated_at? }`.
pub fn parse_board_host_launch(
    raw: &str,
    fallback_project: &str,
    fallback_title: Option<&str>,
) -> Result<ThreadSummary, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::Cli(
            "board host launch returned empty output".into(),
        ));
    }
    let val = serde_json::from_str::<Value>(trimmed)
        .map_err(|err| CopilotError::Cli(format!("invalid JSON from board host launch: {err}")))?;
    if let Some(err_detail) = extract_api_error_detail(&val) {
        return Err(CopilotError::Cli(format!(
            "board host launch error: {err_detail}"
        )));
    }
    let default_title = fallback_title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_project);
    parse_host_session_envelope(
        &val,
        None,
        Some("running"),
        Some(default_title),
        Some(fallback_project),
        trimmed,
    )
    .ok_or_else(|| CopilotError::Cli("board host launch JSON response missing session_id".into()))
}

/// Parse `board host send --json` output:
/// `{ session_id?, delivered?, request_id?, status?, title?, last_message?, ... }`.
pub fn parse_board_host_send(
    raw: &str,
    fallback_session_id: &str,
    sent_message: &str,
) -> Result<ThreadSummary, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::Cli(
            "board host send returned empty output".into(),
        ));
    }
    let val = serde_json::from_str::<Value>(trimmed)
        .map_err(|err| CopilotError::Cli(format!("invalid JSON from board host send: {err}")))?;
    if let Some(err_detail) = extract_api_error_detail(&val) {
        return Err(CopilotError::Cli(format!(
            "board host send error: {err_detail}"
        )));
    }
    if val.get("delivered").and_then(Value::as_bool) == Some(false) {
        return Err(CopilotError::Cli(format!(
            "board host send reported delivered=false for session {fallback_session_id}"
        )));
    }
    let mut summary = parse_host_session_envelope(
        &val,
        Some(fallback_session_id),
        Some("running"),
        None,
        None,
        trimmed,
    )
    .ok_or_else(|| CopilotError::Cli("unexpected JSON structure from board host send".into()))?;
    if summary.last_message.is_none() {
        summary.last_message = Some(sent_message.to_string());
    }
    Ok(summary)
}

/// Parse `board host read --json` output:
/// `{ session_id?, status?, title?, cwd?, host_kind?, project?, agent_id?, deep_link?, updated_at?, messages?: [...] }`.
pub fn parse_board_host_read(
    raw: &str,
    fallback_session_id: &str,
) -> Result<ThreadSummary, CopilotError> {
    parse_board_host_read_with_messages(raw, fallback_session_id, 0).map(|(summary, _)| summary)
}

/// Single-pass parser for `board host read --json` returning both the normalized
/// [`ThreadSummary`] and up to `max_messages` bounded recent message items.
fn parse_board_host_read_with_messages(
    raw: &str,
    fallback_session_id: &str,
    max_messages: usize,
) -> Result<(ThreadSummary, Vec<Value>), CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::Cli(
            "board host read returned empty output".into(),
        ));
    }
    let val = serde_json::from_str::<Value>(trimmed)
        .map_err(|err| CopilotError::Cli(format!("invalid JSON from board host read: {err}")))?;
    if let Some(err_detail) = extract_api_error_detail(&val) {
        return Err(CopilotError::Cli(format!(
            "board host read error: {err_detail}"
        )));
    }
    let summary = parse_host_session_envelope(
        &val,
        Some(fallback_session_id),
        Some("unknown"),
        None,
        None,
        trimmed,
    )
    .ok_or_else(|| CopilotError::Cli("unexpected JSON structure from board host read".into()))?;
    let recent = extract_bounded_read_messages(&val, max_messages);
    Ok((summary, recent))
}

/// Parse `board host interrupt --json` output:
/// `{ session_id?, interrupted?, status?, title?, ... }`.
pub fn parse_board_host_interrupt(
    raw: &str,
    fallback_session_id: &str,
) -> Result<ThreadSummary, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::Cli(
            "board host interrupt returned empty output".into(),
        ));
    }
    let val = serde_json::from_str::<Value>(trimmed).map_err(|err| {
        CopilotError::Cli(format!("invalid JSON from board host interrupt: {err}"))
    })?;
    if let Some(err_detail) = extract_api_error_detail(&val) {
        return Err(CopilotError::Cli(format!(
            "board host interrupt error: {err_detail}"
        )));
    }
    let default_status = match val.get("interrupted").and_then(Value::as_bool) {
        Some(true) => "interrupted",
        _ => "unknown",
    };
    parse_host_session_envelope(
        &val,
        Some(fallback_session_id),
        Some(default_status),
        None,
        None,
        trimmed,
    )
    .ok_or_else(|| CopilotError::Cli("unexpected JSON structure from board host interrupt".into()))
}

fn parse_host_session_envelope(
    val: &Value,
    fallback_id: Option<&str>,
    fallback_status: Option<&str>,
    fallback_title: Option<&str>,
    fallback_project: Option<&str>,
    raw_output: &str,
) -> Option<ThreadSummary> {
    let session_obj = val
        .get("session")
        .or_else(|| val.get("thread"))
        .filter(|v| v.is_object())
        .unwrap_or(val);
    let mut summary = parse_host_session_object(
        session_obj,
        fallback_id,
        fallback_status,
        fallback_title,
        fallback_project,
        raw_output,
    )?;
    if summary.last_message.is_none() {
        summary.last_message =
            extract_last_message(val).or_else(|| extract_last_message(session_obj));
    }
    Some(summary)
}

fn parse_host_session_object(
    obj: &Value,
    fallback_id: Option<&str>,
    fallback_status: Option<&str>,
    fallback_title: Option<&str>,
    fallback_project: Option<&str>,
    raw_output: &str,
) -> Option<ThreadSummary> {
    let map = obj.as_object()?;
    let thread_id = first_non_empty_str(
        map,
        &["session_id", "sessionId", "thread_id", "threadId", "id"],
    )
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
        &["last_message", "lastMessage", "reply", "output", "message"],
    )
    .map(ToOwned::to_owned)
    .or_else(|| extract_last_message(obj));
    let host_kind = first_non_empty_str(map, &["host_kind", "hostKind"]).map(ToOwned::to_owned);
    let project = first_non_empty_str(map, &["project", "project_name", "projectName"])
        .or(fallback_project)
        .map(ToOwned::to_owned);
    let cwd = first_non_empty_str(map, &["cwd"]).map(ToOwned::to_owned);
    let agent_id = first_non_empty_str(map, &["agent_id", "agentId"]).map(ToOwned::to_owned);
    let deep_link =
        first_non_empty_str(map, &["deep_link", "deepLink", "link"]).map(ToOwned::to_owned);
    let updated_at = first_non_empty_str(map, &["updated_at", "updatedAt"]).map(ToOwned::to_owned);

    let (bounded_raw, _) = truncate_head_tail(raw_output.as_bytes(), 4096);
    Some(ThreadSummary {
        thread_id,
        status,
        title,
        last_message,
        raw_output: bounded_raw,
        host_kind,
        project,
        cwd,
        agent_id,
        deep_link,
        updated_at,
    })
}

const MAX_RECENT_MESSAGE_BYTES: usize = 1500;

/// Extract bounded recent message entries from a `board host read --json` payload
/// so callers such as `copilot` MCP `host_session_read` can return up to `max_messages`
/// recent turns even when the full raw JSON exceeds `ThreadSummary::raw_output`'s 4 KiB cap.
pub(crate) fn extract_bounded_read_messages(val: &Value, max_messages: usize) -> Vec<Value> {
    if max_messages == 0 {
        return Vec::new();
    }
    let items = val.get("messages").and_then(Value::as_array).or_else(|| {
        val.get("session")
            .or_else(|| val.get("thread"))
            .and_then(|s| s.get("messages"))
            .and_then(Value::as_array)
    });
    let Some(items) = items else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len().min(max_messages));
    // Scan backwards past non-text/empty entries so trailing tool-call records
    // never crowd out earlier user/assistant messages, then restore chronological order.
    for item in items.iter().rev() {
        if out.len() >= max_messages {
            break;
        }
        if let Some(s) = item.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                let (bounded, _) = truncate_head_tail(trimmed.as_bytes(), MAX_RECENT_MESSAGE_BYTES);
                out.push(serde_json::json!({ "text": bounded }));
            }
            continue;
        }
        let Some(map) = item.as_object() else {
            continue;
        };
        let Some(text) = first_non_empty_str(map, &["text", "content", "body", "message"]) else {
            continue;
        };
        let (bounded, _) = truncate_head_tail(text.as_bytes(), MAX_RECENT_MESSAGE_BYTES);
        let mut obj = serde_json::Map::new();
        if let Some(role) = first_non_empty_str(map, &["role", "author", "sender"]) {
            obj.insert("role".to_string(), Value::String(role.to_string()));
        }
        obj.insert("text".to_string(), Value::String(bounded));
        if let Some(at) = first_non_empty_str(map, &["at", "timestamp", "created_at", "createdAt"])
        {
            obj.insert("at".to_string(), Value::String(at.to_string()));
        }
        out.push(Value::Object(obj));
    }
    out.reverse();
    out
}

// ---------------------------------------------------------------------------
// Unit & stubbed CLI tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;

    use super::*;
    use crate::types::FleetHostMeta;

    #[cfg(unix)]
    fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, body).expect("write script");
        let mut perms = fs::metadata(&path).expect("script metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x script");
        path
    }

    fn args_to_strings(args: &[OsString]) -> Vec<String> {
        args.iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn board_host_arg_builders_match_contract_a_flags() {
        assert_eq!(
            args_to_strings(&build_board_host_info_args(None)),
            vec!["host", "info", "--json"]
        );
        assert_eq!(
            args_to_strings(&build_board_host_info_args(Some("mac-b"))),
            vec!["host", "info", "--device", "mac-b", "--json"]
        );
        assert_eq!(
            args_to_strings(&build_board_host_projects_args(Some("mac-b"))),
            vec!["host", "projects", "--device", "mac-b", "--json"]
        );
        assert_eq!(
            args_to_strings(&build_board_host_sessions_args(
                Some("mac-b"),
                Some("agent-desktop"),
                true
            )),
            vec![
                "host",
                "sessions",
                "--device",
                "mac-b",
                "--project",
                "agent-desktop",
                "--active",
                "--json",
            ]
        );
        assert_eq!(
            args_to_strings(&build_board_host_launch_args(
                Some("mac-b"),
                "agent-desktop",
                "Fix tests",
                Some("Test fix"),
                Some("worktree"),
            )),
            vec![
                "host",
                "launch",
                "--device",
                "mac-b",
                "--project",
                "agent-desktop",
                "--prompt",
                "Fix tests",
                "--title",
                "Test fix",
                "--worktree",
                "worktree",
                "--json",
            ]
        );
        // Leading-hyphen prompt/message uses `--flag=<val>` to avoid clap flag ambiguity.
        assert_eq!(
            args_to_strings(&build_board_host_launch_args(
                None,
                "agent-desktop",
                "-check failing lint",
                None,
                None,
            )),
            vec![
                "host",
                "launch",
                "--project",
                "agent-desktop",
                "--prompt=-check failing lint",
                "--json",
            ]
        );
        assert_eq!(
            args_to_strings(&build_board_host_send_args(
                Some("mac-b"),
                "sess-42",
                "Please rebase",
                true,
            )),
            vec![
                "host",
                "send",
                "--device",
                "mac-b",
                "sess-42",
                "--message",
                "Please rebase",
                "--steer",
                "--json",
            ]
        );
        assert_eq!(
            args_to_strings(&build_board_host_send_args(
                None,
                "sess-42",
                "-retry now",
                false,
            )),
            vec!["host", "send", "sess-42", "--message=-retry now", "--json"]
        );
        assert_eq!(
            args_to_strings(&build_board_host_read_args(
                Some("mac-b"),
                "sess-42",
                Some(5),
            )),
            vec![
                "host",
                "read",
                "--device",
                "mac-b",
                "sess-42",
                "--messages",
                "5",
                "--json",
            ]
        );
        assert_eq!(
            args_to_strings(&build_board_host_interrupt_args(Some("mac-b"), "sess-42")),
            vec![
                "host",
                "interrupt",
                "--device",
                "mac-b",
                "sess-42",
                "--json"
            ]
        );
    }

    #[test]
    fn board_host_parsers_handle_contract_a_payloads_and_errors() {
        let info = parse_board_host_info(
            r#"{
                "kind": "orca",
                "device": "mac-a",
                "available": true,
                "capabilities": {
                    "supports_steer": true,
                    "supports_interrupt": true,
                    "supports_pr_link": true,
                    "supports_worktree_create": true
                }
            }"#,
        )
        .expect("parse host info");
        assert_eq!(info.kind, "orca");
        assert_eq!(info.device.as_deref(), Some("mac-a"));
        assert!(info.available);
        assert!(info.capabilities.supports_steer);
        assert!(info.capabilities.supports_interrupt);
        assert!(info.capabilities.supports_pr_link);
        assert!(info.capabilities.supports_worktree_create);

        let none_info = parse_board_host_info(r#"{"kind":"none","available":false}"#)
            .expect("parse kind=none info");
        assert_eq!(none_info.kind, "none");
        assert!(!none_info.available);
        assert!(!none_info.capabilities.supports_interrupt);

        let projects = parse_board_host_projects(
            r#"[
                {"id":"proj-1","name":"agent-desktop","root_path":"/tmp/agent-desktop","default_branch":"main"},
                {"id":"proj-2","name":"agent-board"}
            ]"#,
        )
        .expect("parse projects");
        assert_eq!(projects.len(), 2);
        assert_eq!(projects[0].id, "proj-1");
        assert_eq!(projects[0].name, "agent-desktop");
        assert_eq!(projects[0].root_path.as_deref(), Some("/tmp/agent-desktop"));
        assert_eq!(projects[0].default_branch.as_deref(), Some("main"));
        assert_eq!(projects[1].id, "proj-2");

        let sessions = parse_board_host_sessions(
            r#"[
                {
                    "session_id": "orca-001",
                    "agent_id": "orca:001",
                    "host_kind": "orca",
                    "project": "agent-desktop",
                    "cwd": "/tmp/agent-desktop",
                    "title": "Thread runner refactor",
                    "status": "running",
                    "updated_at": "2026-12-26T00:00:00Z",
                    "deep_link": "orca://session/orca-001"
                }
            ]"#,
        )
        .expect("parse sessions");
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].thread_id, "orca-001");
        assert_eq!(sessions[0].agent_id.as_deref(), Some("orca:001"));
        assert_eq!(sessions[0].host_kind.as_deref(), Some("orca"));
        assert_eq!(sessions[0].project.as_deref(), Some("agent-desktop"));
        assert_eq!(sessions[0].cwd.as_deref(), Some("/tmp/agent-desktop"));
        assert_eq!(sessions[0].title, "Thread runner refactor");
        assert_eq!(sessions[0].status, "running");
        assert_eq!(
            sessions[0].deep_link.as_deref(),
            Some("orca://session/orca-001")
        );

        let launched = parse_board_host_launch(
            r#"{"session_id":"orca-002","agent_id":"orca:002","deep_link":"orca://session/orca-002","status":"running"}"#,
            "agent-desktop",
            Some("New task"),
        )
        .expect("parse launch");
        assert_eq!(launched.thread_id, "orca-002");
        assert_eq!(launched.status, "running");
        assert_eq!(launched.title, "New task");
        assert_eq!(launched.project.as_deref(), Some("agent-desktop"));

        let sent = parse_board_host_send(
            r#"{"session_id":"orca-002","delivered":true,"request_id":"req-9"}"#,
            "orca-002",
            "Check clippy",
        )
        .expect("parse send");
        assert_eq!(sent.thread_id, "orca-002");
        assert_eq!(sent.status, "running");
        assert_eq!(sent.last_message.as_deref(), Some("Check clippy"));

        let send_failed = parse_board_host_send(
            r#"{"session_id":"orca-002","delivered":false}"#,
            "orca-002",
            "Check clippy",
        )
        .expect_err("delivered=false must error");
        assert!(matches!(send_failed, CopilotError::Cli(_)));

        let read = parse_board_host_read(
            r#"{
                "session_id": "orca-002",
                "status": "completed",
                "title": "New task",
                "cwd": "/tmp/agent-desktop",
                "host_kind": "orca",
                "messages": [
                    {"role": "user", "text": "Run tests"},
                    {"role": "assistant", "text": "All workspace tests green."}
                ]
            }"#,
            "orca-002",
        )
        .expect("parse read");
        assert_eq!(read.thread_id, "orca-002");
        assert_eq!(read.status, "completed");
        assert_eq!(read.host_kind.as_deref(), Some("orca"));
        assert_eq!(
            read.last_message.as_deref(),
            Some("All workspace tests green.")
        );

        let interrupted = parse_board_host_interrupt(
            r#"{"session_id":"orca-002","interrupted":true}"#,
            "orca-002",
        )
        .expect("parse interrupt");
        assert_eq!(interrupted.thread_id, "orca-002");
        assert_eq!(interrupted.status, "interrupted");

        let api_err = parse_board_host_read(
            r#"{"error":{"code":"session_not_found","message":"no such session","next":"run board host sessions"}}"#,
            "orca-404",
        )
        .expect_err("structured api error must fail");
        let err_msg = api_err.to_string();
        assert!(err_msg.contains("session_not_found"));
        assert!(err_msg.contains("run board host sessions"));
    }

    #[test]
    fn validation_rejects_flag_like_session_id_and_device() {
        let runner = BoardHostThreadRunner::new("/nonexistent/board");
        let stop = AtomicBool::new(false);
        assert!(matches!(
            runner.show_thread("--evil", None, &stop),
            Err(CopilotError::InvalidInput(_))
        ));
        assert!(matches!(
            runner.show_thread("sess 1", None, &stop),
            Err(CopilotError::InvalidInput(_))
        ));
        assert!(matches!(
            runner.host_info(Some("--device-inject"), &stop),
            Err(CopilotError::InvalidInput(_))
        ));
        assert!(matches!(
            runner.host_info(Some("mac b"), &stop),
            Err(CopilotError::InvalidInput(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn board_host_runner_local_and_remote_device_work_with_zero_t3_binary() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_file = dir.path().join("board-invocations.log");
        let fake_board = write_executable_script(
            dir.path(),
            "fake-board",
            &format!(
                r#"#!/bin/sh
set -eu
printf '%s\n' "$*" >> "{log}"
if [ "$1" != "host" ]; then
  printf 'board:%s\n' "$*"
  exit 0
fi
SUB="$2"
shift 2
DEVICE="local"
PROJECT=""
ACTIVE="0"
PROMPT=""
TITLE=""
WORKTREE=""
MESSAGE=""
STEER="0"
SESSION_ID=""
MESSAGES=""
while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --project=*) PROJECT="${{1#*=}}"; shift ;;
    --active) ACTIVE="1"; shift ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --prompt=*) PROMPT="${{1#*=}}"; shift ;;
    --title) TITLE="$2"; shift 2 ;;
    --title=*) TITLE="${{1#*=}}"; shift ;;
    --worktree) WORKTREE="$2"; shift 2 ;;
    --worktree=*) WORKTREE="${{1#*=}}"; shift ;;
    --message) MESSAGE="$2"; shift 2 ;;
    --message=*) MESSAGE="${{1#*=}}"; shift ;;
    --steer) STEER="1"; shift ;;
    --messages) MESSAGES="$2"; shift 2 ;;
    --json) shift ;;
    *) SESSION_ID="$1"; shift ;;
  esac
done
case "$SUB" in
  info)
    printf '{{"kind":"orca","device":"%s","available":true,"capabilities":{{"supports_steer":true,"supports_interrupt":true,"supports_pr_link":true,"supports_worktree_create":true}}}}\n' "$DEVICE"
    ;;
  projects)
    printf '[{{"id":"p-%s-1","name":"agent-desktop","root_path":"/work/agent-desktop","default_branch":"main"}}]\n' "$DEVICE"
    ;;
  sessions)
    printf '[{{"session_id":"s-%s-1","agent_id":"orca:%s","host_kind":"orca","project":"%s","cwd":"/work/agent-desktop","title":"active=%s","status":"running","updated_at":"2026-12-26T00:00:00Z","deep_link":"orca://%s/s-1"}}]\n' "$DEVICE" "$DEVICE" "$PROJECT" "$ACTIVE" "$DEVICE"
    ;;
  launch)
    printf '{{"session_id":"s-%s-new","agent_id":"orca:new","deep_link":"orca://%s/new","status":"running","title":"%s","host_kind":"orca","project":"%s","last_message":"%s|%s"}}\n' "$DEVICE" "$DEVICE" "$TITLE" "$PROJECT" "$PROMPT" "$WORKTREE"
    ;;
  send)
    printf '{{"session_id":"%s","delivered":true,"request_id":"req-1","host_kind":"orca","last_message":"%s|steer=%s"}}\n' "$SESSION_ID" "$MESSAGE" "$STEER"
    ;;
  read)
    printf '{{"session_id":"%s","status":"completed","title":"Read %s","cwd":"/work/agent-desktop","host_kind":"orca","messages":[{{"role":"assistant","text":"device=%s msgs=%s"}}]}}\n' "$SESSION_ID" "$DEVICE" "$DEVICE" "$MESSAGES"
    ;;
  interrupt)
    printf '{{"session_id":"%s","interrupted":true,"host_kind":"orca"}}\n' "$SESSION_ID"
    ;;
  *)
    echo "unexpected subcommand: $SUB" >&2
    exit 2
    ;;
esac
"#,
                log = log_file.display()
            ),
        );

        let mut cfg = CopilotConfig::with_memory_dir(dir.path().join("mem"));
        cfg.board_bin = fake_board;
        // Intentionally point t3_bin to a non-existent path: zero t3 binary installed!
        cfg.t3_bin = dir.path().join("nonexistent-t3");
        cfg.hub.host_alias = Some("mac-a".to_string());
        cfg.fleet_meta.insert(
            "mac-b".to_string(),
            FleetHostMeta {
                board_device: Some("peer-device-b".to_string()),
                ..FleetHostMeta::default()
            },
        );

        let runner = BoardHostThreadRunner::from_config(&cfg);
        assert!(runner.supports_remote_hosts());
        let stop = AtomicBool::new(false);
        assert!(runner.probe_board_host_available(&stop));

        // 1. Local info (None, "local", and own local_host_alias "mac-a" all omit --device)
        let local_info = runner.host_info(None, &stop).expect("local info");
        assert_eq!(local_info.kind, "orca");
        assert_eq!(local_info.device.as_deref(), Some("local"));
        assert!(local_info.available);
        let own_alias_info = runner.host_info(Some("mac-a"), &stop).expect("own alias");
        assert_eq!(own_alias_info.device.as_deref(), Some("local"));

        // 2. Remote info via fleet_meta board_device mapping ("mac-b" -> "peer-device-b")
        let remote_info = runner.host_info(Some("mac-b"), &stop).expect("remote info");
        assert_eq!(remote_info.device.as_deref(), Some("peer-device-b"));

        // 3. Projects (remote)
        let projects = runner
            .list_projects(Some("mac-b"), &stop)
            .expect("remote projects");
        assert_eq!(projects.len(), 1);
        assert_eq!(projects[0].id, "p-peer-device-b-1");
        assert_eq!(projects[0].name, "agent-desktop");

        // 4. Sessions (with --active and --project)
        let sessions = runner
            .list_threads_with_options(Some("agent-desktop"), Some("mac-b"), true, &stop)
            .expect("remote sessions");
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].thread_id, "s-peer-device-b-1");
        assert_eq!(sessions[0].title, "active=1");
        assert_eq!(sessions[0].host_kind.as_deref(), Some("orca"));

        // 5. Launch (local + --worktree + leading-hyphen prompt)
        let launched = runner
            .start_thread_with_options(
                "agent-desktop",
                "-fix lint",
                None,
                Some("Lint fix"),
                Some("worktree"),
                &stop,
            )
            .expect("launch");
        assert_eq!(launched.thread_id, "s-local-new");
        assert_eq!(launched.last_message.as_deref(), Some("-fix lint|worktree"));

        // 6. Send (remote unmapped device "peer-c" + --steer + leading-hyphen message)
        let sent = runner
            .send_thread_with_options("s-peer-c-1", "-please rebase", Some("peer-c"), true, &stop)
            .expect("send");
        assert_eq!(sent.thread_id, "s-peer-c-1");
        assert_eq!(sent.last_message.as_deref(), Some("-please rebase|steer=1"));

        // 7. Read (remote mapped device)
        let read = runner
            .show_thread("s-peer-device-b-1", Some("mac-b"), &stop)
            .expect("read");
        assert_eq!(read.status, "completed");
        assert_eq!(
            read.last_message.as_deref(),
            Some("device=peer-device-b msgs=5")
        );

        // 8. Interrupt (remote mapped device)
        let interrupted = runner
            .interrupt_thread("s-peer-device-b-1", Some("mac-b"), &stop)
            .expect("interrupt");
        assert_eq!(interrupted.status, "interrupted");

        // 9. Plain run_board still invokes board directly
        let board_out = runner
            .run_board(&["status".into(), "--json".into()], &stop)
            .expect("run_board");
        assert_eq!(board_out.exit_code, 0);
        assert_eq!(board_out.stdout.trim(), "board:status --json");
    }

    #[cfg(unix)]
    #[test]
    fn board_host_runner_falls_back_to_local_t3_when_board_host_unavailable_and_not_on_domain_errors()
     {
        let dir = tempfile::tempdir().expect("tempdir");
        let t3_calls_log = dir.path().join("t3-calls.log");

        let fake_t3 = write_executable_script(
            dir.path(),
            "fake-t3",
            &format!(
                r#"#!/bin/sh
set -eu
printf '%s\n' "$*" >> "{log}"
case "$1 $2" in
  "thread list")
    printf '%s\n' '[{{"threadId":"t3-fb-1","status":"running","title":"Fallback list"}},{{"threadId":"t3-fb-done","status":"completed","title":"Completed item"}}]'
    ;;
  "thread start")
    PROMPT=$(cat)
    printf '{{"threadId":"t3-fb-new","status":"running","title":"Fallback start","lastMessage":"%s"}}\n' "$PROMPT"
    ;;
  "thread send")
    MSG=$(cat)
    printf '{{"threadId":"%s","status":"running","title":"Fallback send","lastMessage":"%s"}}\n' "$4" "$MSG"
    ;;
  "thread show")
    printf '%s\n' '{{"thread":{{"threadId":"t3-fb-1","status":"completed","title":"Fallback show"}},"messages":[{{"role":"assistant","text":"From local t3"}}],"error":null}}'
    ;;
  "thread interrupt")
    printf '%s\n' '{{"thread":{{"threadId":"t3-fb-1","status":"interrupted","title":"Fallback interrupt"}},"error":null}}'
    ;;
  *)
    echo "unexpected t3 args: $*" >&2
    exit 2
    ;;
esac
"#,
                log = t3_calls_log.display()
            ),
        );

        // Old `board` CLI that predates `agent-board-1064` (clap exit 2 on `host`).
        let old_board = write_executable_script(
            dir.path(),
            "old-board",
            "#!/bin/sh\necho \"error: unrecognized subcommand 'host'\" >&2\nexit 2\n",
        );

        let fallback = LocalT3Runner::new(&fake_t3, &old_board);
        let runner = BoardHostThreadRunner::new(&old_board).with_fallback(fallback.clone());
        let stop = AtomicBool::new(false);

        assert!(!runner.probe_board_host_available(&stop));

        // Every local ThreadRunner method falls back cleanly to LocalT3Runner.
        let info = runner.host_info(None, &stop).expect("fallback host_info");
        assert_eq!(info.kind, "t3");
        assert!(info.available);

        let list = runner
            .list_threads(Some("agent-desktop"), None, &stop)
            .expect("fallback list");
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].thread_id, "t3-fb-1");

        // `active_only = true` filters out terminal/attention threads even on LocalT3Runner fallback.
        let active_list = runner
            .list_threads_with_options(Some("agent-desktop"), None, true, &stop)
            .expect("fallback active list");
        assert_eq!(active_list.len(), 1);
        assert_eq!(active_list[0].thread_id, "t3-fb-1");

        let started = runner
            .start_thread("agent-desktop", "build feature", None, Some("Feat"), &stop)
            .expect("fallback start");
        assert_eq!(started.thread_id, "t3-fb-new");
        assert_eq!(started.last_message.as_deref(), Some("build feature"));

        let sent = runner
            .send_thread("t3-fb-1", "ping", None, &stop)
            .expect("fallback send");
        assert_eq!(sent.last_message.as_deref(), Some("ping"));

        let shown = runner
            .show_thread("t3-fb-1", None, &stop)
            .expect("fallback show");
        assert_eq!(shown.status, "completed");
        assert_eq!(shown.last_message.as_deref(), Some("From local t3"));

        let interrupted = runner
            .interrupt_thread("t3-fb-1", None, &stop)
            .expect("fallback interrupt");
        assert_eq!(interrupted.status, "interrupted");

        // Remote host does NOT silently fall back to local t3.
        let remote_err = runner
            .show_thread("t3-fb-1", Some("mac-b"), &stop)
            .expect_err("remote must fail when board host unavailable");
        assert!(remote_err.to_string().contains("mac-b"));

        // Missing `board` binary also falls back cleanly for local calls.
        let missing_board_runner =
            BoardHostThreadRunner::new(dir.path().join("missing-board")).with_fallback(fallback);
        assert!(!missing_board_runner.probe_board_host_available(&stop));
        let shown_missing = missing_board_runner
            .show_thread("t3-fb-1", None, &stop)
            .expect("missing board falls back to local t3");
        assert_eq!(shown_missing.status, "completed");

        // `without_fallback()` surfaces the unavailable error directly.
        let strict_runner = BoardHostThreadRunner::new(&old_board);
        assert!(strict_runner.show_thread("t3-fb-1", None, &stop).is_err());

        // Real `board host` domain error (e.g. session_not_found / kind=none) MUST NOT fall back to t3!
        let _ = fs::remove_file(&t3_calls_log);
        let domain_err_board = write_executable_script(
            dir.path(),
            "domain-err-board",
            r#"#!/bin/sh
printf '%s\n' '{"error":{"code":"session_not_found","message":"session s-404 missing","next":"run board host sessions"}}'
exit 1
"#,
        );
        let domain_runner = BoardHostThreadRunner::new(&domain_err_board)
            .with_fallback(LocalT3Runner::new(&fake_t3, &domain_err_board));
        let err = domain_runner
            .show_thread("s-404", None, &stop)
            .expect_err("domain error must propagate");
        assert!(err.to_string().contains("session_not_found"));
        assert!(err.to_string().contains("run board host sessions"));
        assert!(
            !t3_calls_log.exists(),
            "real board host domain error must NEVER fall back to LocalT3Runner"
        );

        // `board host info` returning `available: false` (e.g. `kind = "none"`) must cause
        // `probe_board_host_available` to return `false`.
        let none_board = write_executable_script(
            dir.path(),
            "none-board",
            "#!/bin/sh\nprintf '{\"kind\":\"none\",\"device\":\"local\",\"available\":false}\\n'\n",
        );
        let none_runner = BoardHostThreadRunner::new(&none_board);
        assert!(!none_runner.probe_board_host_available(&stop));
    }

    #[cfg(unix)]
    #[test]
    fn show_thread_with_recent_messages_extracts_bounded_messages_past_raw_output_cap() {
        let dir = tempfile::TempDir::new().unwrap();
        let big_board = write_executable_script(
            dir.path(),
            "big-read-board",
            r#"#!/bin/sh
pad=$(printf 'a%.0s' $(seq 1 2500))
printf '{"session_id":"sess-big","status":"running","title":"Long thread","messages":[{"role":"user","text":"first"},{"role":"assistant","text":"%s"},{"role":"assistant","text":"%s"},{"role":"assistant","text":"latest reply"}]}\n' "$pad" "$pad"
"#,
        );
        let runner = BoardHostThreadRunner::new(&big_board);
        let stop = AtomicBool::new(false);
        let (summary, recent) = runner
            .show_thread_with_recent_messages("sess-big", None, Some(3), &stop)
            .expect("show_thread_with_recent_messages");
        assert_eq!(summary.thread_id, "sess-big");
        assert_eq!(summary.last_message.as_deref(), Some("latest reply"));
        assert_eq!(recent.len(), 3, "only last 3 messages retained");
        assert_eq!(recent[2]["text"], "latest reply");
        assert!(
            recent[0]["text"].as_str().unwrap().len() <= MAX_RECENT_MESSAGE_BYTES + 64,
            "oversized message entry must be bounded"
        );

        // Trailing non-text/empty items must not crowd out earlier text messages.
        let trailing_non_text = serde_json::json!({
            "messages": [
                {"role": "user", "text": "question"},
                {"role": "assistant", "text": "answer"},
                {"role": "tool", "tool_call": {"name": "read_file"}},
                {"role": "tool", "text": "   "},
                {"role": "tool", "tool_call": {"name": "grep_search"}}
            ]
        });
        let extracted = extract_bounded_read_messages(&trailing_non_text, 2);
        assert_eq!(extracted.len(), 2);
        assert_eq!(extracted[0]["text"], "question");
        assert_eq!(extracted[1]["text"], "answer");

        // Fallback to LocalT3Runner preserves requested `messages` count and extracts recent messages.
        let old_board = write_executable_script(
            dir.path(),
            "old-board-read",
            "#!/bin/sh\necho \"error: unrecognized subcommand 'host'\" >&2\nexit 2\n",
        );
        let t3_args_log = dir.path().join("t3-show-args.log");
        let fake_t3 = write_executable_script(
            dir.path(),
            "fake-t3-read",
            &format!(
                r#"#!/bin/sh
printf '%s\n' "$*" > {log}
printf '%s\n' '{{"id":"t3-fb-read","status":"running","title":"Fallback T3","messages":[{{"role":"user","text":"hello"}},{{"role":"assistant","text":"working on it"}}]}}'
"#,
                log = t3_args_log.display()
            ),
        );
        let fb_runner = BoardHostThreadRunner::new(&old_board)
            .with_fallback(LocalT3Runner::new(&fake_t3, &old_board));
        let (fb_summary, fb_recent) = fb_runner
            .show_thread_with_recent_messages("t3-fb-read", None, Some(12), &stop)
            .expect("fallback show_thread_with_recent_messages");
        assert_eq!(fb_summary.thread_id, "t3-fb-read");
        assert_eq!(fb_recent.len(), 2);
        assert_eq!(fb_recent[1]["text"], "working on it");
        let recorded = fs::read_to_string(&t3_args_log).unwrap();
        assert!(
            recorded.contains("--messages 12"),
            "expected fallback t3 show to pass --messages 12, got: {recorded}"
        );
    }
}
