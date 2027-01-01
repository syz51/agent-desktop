use std::collections::{BTreeMap, HashSet};
use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zeroize::Zeroize;

use crate::stream::StreamParams;
use crate::types::{
    ActResult, ActionStep, DisplayInfo, FindMatch, FocusMode, HostStatus, ImageFormat, LeaseInfo,
    OverlayItem, OverlayTarget, PolicyConfig, PostAction, ReadTextMode, ReadTextResult,
    ScreenshotResult, ScreenshotTarget, Snapshot, SnapshotDiff, Target, WaitCondition, WindowInfo,
    parse_overlay_color,
};

pub const MAX_BATCH_STEPS: usize = 25;
pub const MAX_TEXT_CHARS: usize = 100_000;
pub const MAX_READ_TEXT_CHARS: usize = 16_384;
pub const MAX_SLEEP_MS: u64 = 5_000;
pub const MAX_WAIT_TIMEOUT_MS: u64 = 15_000;
pub const DEFAULT_QUERY_TARGET_TIMEOUT_MS: u64 = 3_000;
pub const MIN_SETTLED_QUIET_MS: u64 = 50;
pub const MAX_SETTLED_QUIET_MS: u64 = 5_000;
pub const MAX_ANY_OF_CONDITIONS: usize = 8;
pub const MAX_SNAPSHOT_DEPTH: usize = 32;
pub const MAX_SNAPSHOT_NODES: usize = 1_000;
pub const MAX_OVERLAY_ITEMS: usize = 32;
pub const MAX_OVERLAY_LABEL_CHARS: usize = 200;
pub const MAX_OVERLAY_ID_CHARS: usize = 64;
pub const MAX_OVERLAY_TTL_MS: u64 = 300_000;
pub const DEFAULT_OVERLAY_TTL_MS: u64 = 15_000;
pub const DEFAULT_DRY_RUN_OVERLAY_TTL_MS: u64 = 5_000;
pub const MAX_OPEN_URL_CHARS: usize = 2_048;
pub const MAX_OPEN_FILE_PATH_CHARS: usize = 4_096;
pub const MAX_EXCLUDED_WINDOWS: usize = 32;
pub const MIN_SCREENSHOT_MAX_WIDTH: u32 = 64;
pub const MAX_SCREENSHOT_MAX_WIDTH: u32 = 8_192;
pub const MAX_SECRET_REQUEST_ID_CHARS: usize = 128;
pub const MAX_SECRET_LABEL_CHARS: usize = 160;
pub const MAX_SECRET_REASON_CHARS: usize = 1_024;
pub const MAX_SECRET_AGENT_ID_CHARS: usize = 128;
pub const MAX_SECRET_FIELDS: usize = 8;
pub const MAX_SECRET_FIELD_NAME_CHARS: usize = 64;
pub const MAX_SECRET_FIELD_LABEL_CHARS: usize = 128;
pub const MAX_OUTPUT_NAME_CHARS: usize = 48;
/// Maximum allowed secret prompt lifetime (24 h + 5 min clock-skew allowance).
pub const MAX_SECRET_PROMPT_TTL_SECS: i64 = 86_400 + 300;
/// Key used in `SecretPromptResult.values` when `fields` is omitted or empty.
pub const DEFAULT_SECRET_FIELD_NAME: &str = "value";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    InvalidInput,
    NotFound,
    StaleRef,
    PermissionDenied,
    ScreenLocked,
    LeaseBusy,
    StoppedByUser,
    PausedByUser,
    RequiresFocus,
    PolicyDenied,
    Timeout,
    BackendError,
    Internal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub struct RpcError {
    pub code: ErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
}

impl fmt::Display for RpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{:?}] {}", self.code, self.message)?;
        if let Some(next) = &self.next {
            write!(f, " Next: {next}")?;
        }
        Ok(())
    }
}

impl RpcError {
    #[must_use]
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            next: None,
        }
    }

    #[must_use]
    pub fn with_next(code: ErrorCode, message: impl Into<String>, next: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            next: Some(next.into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcRequest {
    pub id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caller: Option<String>,
    pub method: RpcMethod,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcResponse {
    pub id: u64,
    #[serde(flatten)]
    pub payload: RpcPayload,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "ok", rename_all = "snake_case")]
pub enum RpcPayload {
    Ok { result: Box<RpcResult> },
    Err { error: RpcError },
}

impl RpcResponse {
    #[must_use]
    pub fn ok(id: u64, result: RpcResult) -> Self {
        Self {
            id,
            payload: RpcPayload::Ok {
                result: Box::new(result),
            },
        }
    }

    #[must_use]
    pub fn err(id: u64, error: RpcError) -> Self {
        Self {
            id,
            payload: RpcPayload::Err { error },
        }
    }

    pub fn into_result(self) -> Result<RpcResult, RpcError> {
        match self.payload {
            RpcPayload::Ok { result } => Ok(*result),
            RpcPayload::Err { error } => Err(error),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", content = "params", rename_all = "snake_case")]
pub enum RpcMethod {
    Status,
    RequestPermissions,
    ListWindows(ListWindowsParams),
    SessionStart(SessionStartParams),
    SessionEnd,
    Snapshot(SnapshotParams),
    Find(FindParams),
    Screenshot(ScreenshotParams),
    Act(ActParams),
    ReadText(ReadTextParams),
    Menu(MenuParams),
    Wait(WaitParams),
    Overlay(OverlayParams),
    Stop,
    Resume,
    PolicyGet,
    PolicySet(PolicyConfig),
    Stream(StreamParams),
    SetExcludedWindows(ExcludeWindowsParams),
    RequestSecretPrompt(RequestSecretPromptParams),
    CancelSecretPrompt(CancelSecretPromptParams),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecretFieldSpec {
    pub name: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub optional: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestSecretPromptParams {
    pub request_id: String,
    pub label: String,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<SecretFieldSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    pub agent_id: String,
    pub expires_at: DateTime<Utc>,
}

impl RequestSecretPromptParams {
    /// Validate static field bounds, identifier safety, uniqueness, and optional `http(s)` URL.
    pub fn validate(&self) -> Result<(), RpcError> {
        validate_secret_request_id(&self.request_id)?;

        let label = self.label.trim();
        if label.is_empty()
            || label.chars().count() > MAX_SECRET_LABEL_CHARS
            || label.chars().any(char::is_control)
        {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "label must be 1..={MAX_SECRET_LABEL_CHARS} printable characters without control chars"
                ),
                "Pass a concise single-line title describing the secret being requested.",
            ));
        }

        let reason = self.reason.trim();
        if reason.is_empty()
            || reason.chars().count() > MAX_SECRET_REASON_CHARS
            || reason
                .chars()
                .any(|c| c == '\0' || (c.is_control() && c != '\n'))
        {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "reason must be 1..={MAX_SECRET_REASON_CHARS} characters without NUL or control chars"
                ),
                "Explain briefly why the agent needs this secret.",
            ));
        }

        let agent_id = self.agent_id.trim();
        if agent_id.is_empty()
            || agent_id.chars().count() > MAX_SECRET_AGENT_ID_CHARS
            || agent_id.chars().any(char::is_control)
        {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "agent_id must be 1..={MAX_SECRET_AGENT_ID_CHARS} printable characters without control chars"
                ),
                "Pass the requesting agent identifier (e.g. \"antigravity:t3-1234\").",
            ));
        }

        if self.fields.len() > MAX_SECRET_FIELDS {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("fields accepts at most {MAX_SECRET_FIELDS} entries"),
                "Request at most 8 secret fields per card.",
            ));
        }
        let mut seen = HashSet::with_capacity(self.fields.len());
        for (idx, field) in self.fields.iter().enumerate() {
            let name = field.name.trim();
            if name.is_empty()
                || name.chars().count() > MAX_SECRET_FIELD_NAME_CHARS
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
            {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!(
                        "fields[{idx}].name must be 1..={MAX_SECRET_FIELD_NAME_CHARS} ASCII [A-Za-z0-9_.-] characters"
                    ),
                    "Use short identifier keys like \"password\", \"api_key\", or \"token\".",
                ));
            }
            if !seen.insert(name.to_string()) {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!("fields[{idx}].name {name:?} is duplicated"),
                    "Ensure every field name in fields[] is unique.",
                ));
            }
            let flabel = field.label.trim();
            if flabel.is_empty()
                || flabel.chars().count() > MAX_SECRET_FIELD_LABEL_CHARS
                || flabel.chars().any(char::is_control)
            {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!(
                        "fields[{idx}].label must be 1..={MAX_SECRET_FIELD_LABEL_CHARS} printable characters"
                    ),
                    "Pass a human-readable single-line label for each field.",
                ));
            }
        }

        if let Some(url) = &self.url {
            validate_open_url(url).map_err(|err| RpcError {
                code: err.code,
                message: format!("url: {}", err.message),
                next: err.next,
            })?;
        }

        Ok(())
    }

    /// Return the normalized non-empty list of fields to render on the card.
    ///
    /// When `fields` is omitted or empty, synthesizes one required field keyed under
    /// [`DEFAULT_SECRET_FIELD_NAME`] (`"value"`).
    #[must_use]
    pub fn effective_fields(&self) -> Vec<SecretFieldSpec> {
        if self.fields.is_empty() {
            vec![SecretFieldSpec {
                name: DEFAULT_SECRET_FIELD_NAME.to_string(),
                label: self.label.trim().to_string(),
                optional: false,
            }]
        } else {
            self.fields
                .iter()
                .map(|f| SecretFieldSpec {
                    name: f.name.trim().to_string(),
                    label: f.label.trim().to_string(),
                    optional: f.optional,
                })
                .collect()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CancelSecretPromptParams {
    pub request_id: String,
}

impl CancelSecretPromptParams {
    pub fn validate(&self) -> Result<(), RpcError> {
        validate_secret_request_id(&self.request_id)
    }
}

fn validate_secret_request_id(request_id: &str) -> Result<(), RpcError> {
    let trimmed = request_id.trim();
    if trimmed.is_empty()
        || trimmed.chars().count() > MAX_SECRET_REQUEST_ID_CHARS
        || trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!(
                "request_id must be 1..={MAX_SECRET_REQUEST_ID_CHARS} non-whitespace printable characters"
            ),
            "Pass a unique non-empty request_id (e.g. UUID or ULID).",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecretPromptStatus {
    Saved,
    Declined,
    Cancelled,
    TimedOut,
}

/// In-memory map of entered secret values with redacted `Debug` and automatic `Zeroize` on drop.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SecretValues(BTreeMap<String, String>);

impl SecretValues {
    #[must_use]
    pub fn new() -> Self {
        Self(BTreeMap::new())
    }

    pub fn insert(&mut self, name: String, value: String) {
        self.0.insert(name, value);
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0.get(name).map(String::as_str)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }
}

impl Zeroize for SecretValues {
    fn zeroize(&mut self) {
        let map = std::mem::take(&mut self.0);
        for (mut k, mut v) in map {
            k.zeroize();
            v.zeroize();
        }
    }
}

impl Drop for SecretValues {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl fmt::Debug for SecretValues {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[REDACTED {} field(s)]", self.0.len())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretPromptResult {
    pub request_id: String,
    pub status: SecretPromptStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<SecretValues>,
}

impl SecretPromptResult {
    #[must_use]
    pub fn saved(request_id: impl Into<String>, values: SecretValues) -> Self {
        Self {
            request_id: request_id.into(),
            status: SecretPromptStatus::Saved,
            values: Some(values),
        }
    }

    #[must_use]
    pub fn declined(request_id: impl Into<String>) -> Self {
        Self {
            request_id: request_id.into(),
            status: SecretPromptStatus::Declined,
            values: None,
        }
    }

    #[must_use]
    pub fn cancelled(request_id: impl Into<String>) -> Self {
        Self {
            request_id: request_id.into(),
            status: SecretPromptStatus::Cancelled,
            values: None,
        }
    }

    #[must_use]
    pub fn timed_out(request_id: impl Into<String>) -> Self {
        Self {
            request_id: request_id.into(),
            status: SecretPromptStatus::TimedOut,
            values: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExcludeWindowsParams {
    #[serde(default)]
    pub window_ids: Vec<u32>,
}

impl ExcludeWindowsParams {
    pub fn validate(&self) -> Result<(), RpcError> {
        if self.window_ids.len() > MAX_EXCLUDED_WINDOWS {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("window_ids accepts at most {MAX_EXCLUDED_WINDOWS} entries"),
                "Pass only currently visible companion HUD/overlay window IDs.",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListWindowsParams {
    #[serde(default)]
    pub app: Option<String>,
    #[serde(default = "default_true")]
    pub include_displays: bool,
}

/// Validate a compositor headless output name (e.g. `"AD-a1b2c3d4"` or `"worker-1"`).
///
/// Requires `1..=48` ASCII `[A-Za-z0-9_-]` characters starting with an ASCII alphanumeric
/// character so the name can never be parsed as a CLI flag or inject shell/Lua syntax.
pub fn validate_output_name(raw: &str) -> Result<String, RpcError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_OUTPUT_NAME_CHARS
        || !trimmed
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric())
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!(
                "output_name {raw:?} must be 1..={MAX_OUTPUT_NAME_CHARS} ASCII [A-Za-z0-9_-] chars starting with a letter or digit"
            ),
            "Pass a safe output name such as \"worker-1\" or omit output_name to auto-generate one.",
        ));
    }
    Ok(trimmed.to_string())
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStartParams {
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub apps: Option<Vec<String>>,
    #[serde(default)]
    pub wait_for_lease_ms: Option<u64>,
    /// Request a dedicated per-session isolated headless virtual output (Linux/Hyprland:
    /// `hyprctl output create headless <name>`), allowing concurrent sessions without focus
    /// or window collisions. Cleaned up automatically on session end, disconnect, or timeout.
    #[serde(default, skip_serializing_if = "is_false")]
    pub isolated_output: bool,
    /// Optional explicit output name for the isolated headless output (implies
    /// `isolated_output = true`; auto-generated as `AD-<short>` if omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_name: Option<String>,
}

impl SessionStartParams {
    /// Returns `true` when the caller requested a dedicated per-session isolated output.
    #[must_use]
    pub fn wants_isolated_output(&self) -> bool {
        self.isolated_output || self.output_name.is_some()
    }

    /// Validate optional isolated output parameters.
    pub fn validate(&self) -> Result<(), RpcError> {
        if let Some(name) = self.output_name.as_deref() {
            validate_output_name(name)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotParams {
    #[serde(default)]
    pub app: Option<String>,
    #[serde(default)]
    pub window_id: Option<u32>,
    #[serde(default)]
    pub root_ref: Option<String>,
    #[serde(default)]
    pub max_depth: Option<usize>,
    #[serde(default)]
    pub max_nodes: Option<usize>,
    #[serde(default)]
    pub focus_mode: FocusMode,
    /// Include per-element `[x,y wxh]` pixel bounds in compact snapshot text (omitted by default).
    #[serde(default, skip_serializing_if = "is_false")]
    pub include_bounds: bool,
}

impl SnapshotParams {
    pub fn validate(&self) -> Result<(), RpcError> {
        if let Some(d) = self.max_depth
            && (d == 0 || d > MAX_SNAPSHOT_DEPTH)
        {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("max_depth must be between 1 and {MAX_SNAPSHOT_DEPTH}"),
            ));
        }
        if let Some(n) = self.max_nodes
            && (n == 0 || n > MAX_SNAPSHOT_NODES)
        {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("max_nodes must be between 1 and {MAX_SNAPSHOT_NODES}"),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FindParams {
    pub query: String,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub app: Option<String>,
    #[serde(default)]
    pub window_id: Option<u32>,
    #[serde(default = "default_find_limit")]
    pub limit: usize,
}

impl FindParams {
    pub fn validate(&self) -> Result<(), RpcError> {
        if self.query.trim().is_empty() && self.role.as_deref().unwrap_or("").trim().is_empty() {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                "find requires a non-empty query or role",
                "Pass query (e.g. \"Save\") and/or role (e.g. \"button\").",
            ));
        }
        if self.limit == 0 || self.limit > 200 {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                "limit must be between 1 and 200",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScreenshotParams {
    #[serde(default)]
    pub target: ScreenshotTarget,
    #[serde(default)]
    pub annotate: bool,
    #[serde(default)]
    pub format: ImageFormat,
    #[serde(default)]
    pub if_changed_since: Option<String>,
    #[serde(default)]
    pub focus_mode: FocusMode,
    /// Optional maximum output width in pixels:
    /// - `None`: default smart sizing (`1280` px JPEG cap; existing `1568` px / `1.15` MP cap for PNG).
    /// - `Some(0)`: uncapped full native capture resolution.
    /// - `Some(w)` (`64..=8192`): cap output width to `w` px preserving aspect ratio (never upscales).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_width: Option<u32>,
}

impl ScreenshotParams {
    pub fn validate(&self) -> Result<(), RpcError> {
        if let ScreenshotTarget::Region {
            x,
            y,
            width,
            height,
            ..
        } = self.target
            && (!x.is_finite()
                || !y.is_finite()
                || !width.is_finite()
                || !height.is_finite()
                || width <= 0.0
                || height <= 0.0)
        {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                "region requires finite coordinates and positive width/height",
            ));
        }
        if let Some(w) = self.max_width
            && w != 0
            && !(MIN_SCREENSHOT_MAX_WIDTH..=MAX_SCREENSHOT_MAX_WIDTH).contains(&w)
        {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "max_width must be 0 (native) or between {MIN_SCREENSHOT_MAX_WIDTH} and {MAX_SCREENSHOT_MAX_WIDTH}"
                ),
                "Omit max_width for default sizing (1280px JPEG), pass 0 for full native resolution, or pass a width in 64..=8192.",
            ));
        }
        Ok(())
    }
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_post_action_none(v: &PostAction) -> bool {
    *v == PostAction::None
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActParams {
    pub steps: Vec<ActionStep>,
    #[serde(default)]
    pub after: PostAction,
    #[serde(default)]
    pub expect_snapshot: Option<String>,
    #[serde(default)]
    pub focus_mode: FocusMode,
    #[serde(default, skip_serializing_if = "is_false")]
    pub release_after: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub dry_run: bool,
}

impl ActParams {
    pub fn validate(&self, is_macos: bool) -> Result<(), RpcError> {
        if self.steps.is_empty() || self.steps.len() > MAX_BATCH_STEPS {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("steps must contain 1 to {MAX_BATCH_STEPS} operations"),
                "Split larger sequences into multiple act calls.",
            ));
        }
        let total = self.steps.len();
        for (idx, step) in self.steps.iter().enumerate() {
            validate_step(idx, total, step, is_macos)?;
        }
        Ok(())
    }
}

fn validate_target(idx: usize, target: &Target) -> Result<(), RpcError> {
    match target {
        Target::Ref { ref_id } => {
            if ref_id.trim().is_empty() {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: ref must not be empty"),
                ));
            }
        }
        Target::Point { x, y, .. } => {
            if !x.is_finite() || !y.is_finite() {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: point coordinates must be finite"),
                ));
            }
        }
        Target::Query {
            query,
            role,
            timeout_ms,
            ..
        } => {
            if query.trim().is_empty() && role.as_deref().unwrap_or("").trim().is_empty() {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: query target requires a non-empty query or role"),
                    "Pass query (e.g. \"Save\") and/or role (e.g. \"button\").",
                ));
            }
            if let Some(ms) = timeout_ms
                && (*ms == 0 || *ms > MAX_WAIT_TIMEOUT_MS)
            {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: query timeout_ms must be 1..={MAX_WAIT_TIMEOUT_MS}"),
                ));
            }
        }
    }
    Ok(())
}

pub fn validate_wait_condition(cond: &WaitCondition, depth: usize) -> Result<(), RpcError> {
    match cond {
        WaitCondition::Exists { query, role, .. } => {
            if query.trim().is_empty() && role.as_deref().unwrap_or("").trim().is_empty() {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    "wait exists requires a non-empty query or role",
                ));
            }
        }
        WaitCondition::Gone { ref_id, query, .. } => {
            if ref_id.as_deref().unwrap_or("").trim().is_empty()
                && query.as_deref().unwrap_or("").trim().is_empty()
            {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    "wait gone requires a non-empty ref or query",
                ));
            }
        }
        WaitCondition::FocusedApp { app } => {
            if app.trim().is_empty() {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    "wait focused_app requires a non-empty app",
                ));
            }
        }
        WaitCondition::WindowTitleContains { text, .. } => {
            if text.trim().is_empty() {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    "wait window_title_contains requires non-empty text",
                ));
            }
        }
        WaitCondition::TitleChanged { .. } | WaitCondition::VisualChange { .. } => {}
        WaitCondition::Settled { quiet_ms, .. } => {
            if *quiet_ms < MIN_SETTLED_QUIET_MS || *quiet_ms > MAX_SETTLED_QUIET_MS {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!(
                        "wait settled quiet_ms must be {MIN_SETTLED_QUIET_MS}..={MAX_SETTLED_QUIET_MS}"
                    ),
                ));
            }
        }
        WaitCondition::AnyOf { conditions } => {
            if depth >= 1 {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    "wait any_of cannot nest another any_of condition",
                ));
            }
            if conditions.is_empty() || conditions.len() > MAX_ANY_OF_CONDITIONS {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("wait any_of requires 1..={MAX_ANY_OF_CONDITIONS} conditions"),
                ));
            }
            for child in conditions {
                validate_wait_condition(child, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn validate_step(
    idx: usize,
    total: usize,
    step: &ActionStep,
    is_macos: bool,
) -> Result<(), RpcError> {
    match step {
        ActionStep::Click {
            target,
            count,
            modifiers,
            ..
        } => {
            validate_target(idx, target)?;
            if *count == 0 || *count > 3 {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: click count must be 1..=3"),
                ));
            }
            crate::keys::parse_modifiers(modifiers, is_macos)?;
        }
        ActionStep::Hover { target, .. } => {
            validate_target(idx, target)?;
        }
        ActionStep::Drag {
            from,
            to,
            modifiers,
            ..
        } => {
            validate_target(idx, from)?;
            validate_target(idx, to)?;
            crate::keys::parse_modifiers(modifiers, is_macos)?;
        }
        ActionStep::Scroll { target, amount, .. } => {
            validate_target(idx, target)?;
            if *amount == 0 || *amount > 100 {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: scroll amount must be 1..=100"),
                ));
            }
        }
        ActionStep::SetText {
            ref_id,
            query,
            role,
            app,
            window_id,
            timeout_ms,
            text,
            ..
        } => {
            if ref_id.is_some() && query.is_some() {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: set_text cannot combine both ref and query"),
                    "Pass either ref (e.g. \"@e5\") or query (e.g. \"Search\"), not both.",
                ));
            }
            if query.is_none()
                && (role.is_some() || app.is_some() || window_id.is_some() || timeout_ms.is_some())
            {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: set_text role/app/window_id/timeout_ms require query"),
                    "Pass query (e.g. {\"op\":\"set_text\",\"query\":\"Search\",\"role\":\"textfield\",\"text\":\"...\"}) or omit query filters to type into the focused element.",
                ));
            }
            if let Some(q) = query
                && q.trim().is_empty()
                && role.as_deref().unwrap_or("").trim().is_empty()
            {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: set_text query must not be empty"),
                ));
            }
            if let Some(ms) = timeout_ms
                && (*ms == 0 || *ms > MAX_WAIT_TIMEOUT_MS)
            {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: set_text timeout_ms must be 1..={MAX_WAIT_TIMEOUT_MS}"),
                ));
            }
            if text.chars().count() > MAX_TEXT_CHARS {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: text exceeds {MAX_TEXT_CHARS} characters"),
                ));
            }
        }
        ActionStep::Key { combo, repeat, .. } => {
            if *repeat == 0 || *repeat > 50 {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: key repeat must be 1..=50"),
                ));
            }
            crate::keys::parse_key_combo(combo, is_macos)?;
        }
        ActionStep::OpenApp { app, .. } => {
            if app.trim().is_empty() {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: open_app requires non-empty app name or bundle id"),
                ));
            }
        }
        ActionStep::OpenUrl { url, .. } => {
            validate_open_url(url).map_err(|err| RpcError {
                code: err.code,
                message: format!("step {idx}: {}", err.message),
                next: err.next,
            })?;
        }
        ActionStep::OpenFile {
            file_path,
            app,
            reveal,
            ..
        } => {
            validate_open_file_path(file_path).map_err(|err| RpcError {
                code: err.code,
                message: format!("step {idx}: {}", err.message),
                next: err.next,
            })?;
            if let Some(app_name) = app {
                if app_name.trim().is_empty() {
                    return Err(RpcError::new(
                        ErrorCode::InvalidInput,
                        format!("step {idx}: open_file app must not be empty when provided"),
                    ));
                }
                if *reveal {
                    return Err(RpcError::with_next(
                        ErrorCode::InvalidInput,
                        format!("step {idx}: open_file cannot combine reveal: true with app"),
                        "Pass either reveal: true (to reveal in Finder/file manager) or app (to open with a specific app).",
                    ));
                }
            }
        }
        ActionStep::SetClipboard { text, .. } => {
            if text.chars().count() > MAX_TEXT_CHARS {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: clipboard text exceeds {MAX_TEXT_CHARS} characters"),
                ));
            }
        }
        ActionStep::Menu { app, path, .. } => {
            if app.trim().is_empty() || path.is_empty() {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: menu requires non-empty app and path"),
                ));
            }
        }
        ActionStep::Wait {
            until, timeout_ms, ..
        } => {
            validate_wait_condition(until, 0).map_err(|err| RpcError {
                code: err.code,
                message: format!("step {idx}: {}", err.message),
                next: err.next,
            })?;
            if *timeout_ms == 0 || *timeout_ms > MAX_WAIT_TIMEOUT_MS {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: wait timeout_ms must be 1..={MAX_WAIT_TIMEOUT_MS}"),
                ));
            }
        }
        ActionStep::Sleep { ms, .. } => {
            if *ms > MAX_SLEEP_MS {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: sleep ms must be 0..={MAX_SLEEP_MS}"),
                ));
            }
        }
        ActionStep::Overlay { items, clear, .. } => {
            validate_overlay_items(items, *clear).map_err(|err| RpcError {
                code: err.code,
                message: format!("step {idx}: {}", err.message),
                next: err.next,
            })?;
        }
        ActionStep::SessionEnd { .. } => {
            if idx + 1 != total {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: session_end must be the final step in an act batch"),
                    "Place session_end as the last step or set release_after: true.",
                ));
            }
        }
        ActionStep::MoveWindow {
            display,
            x,
            y,
            width,
            height,
            ..
        } => {
            if x.is_some() != y.is_some() {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!(
                        "step {idx}: move_window requires both x and y when specifying coordinates"
                    ),
                    "Provide both x and y, or omit both and pass display/width/height.",
                ));
            }
            if display.is_none() && x.is_none() && width.is_none() && height.is_none() {
                return Err(RpcError::with_next(
                    ErrorCode::InvalidInput,
                    format!(
                        "step {idx}: move_window requires display, x/y coordinates, or width/height"
                    ),
                    "Pass display (e.g. display: 1), x and y, and/or width and height.",
                ));
            }
            if let (Some(vx), Some(vy)) = (*x, *y) {
                if !vx.is_finite() || !vy.is_finite() {
                    return Err(RpcError::new(
                        ErrorCode::InvalidInput,
                        format!("step {idx}: move_window coordinates must be finite"),
                    ));
                }
                if display.is_some() && (vx < 0.0 || vy < 0.0) {
                    return Err(RpcError::with_next(
                        ErrorCode::InvalidInput,
                        format!(
                            "step {idx}: move_window display-local coordinates must be non-negative"
                        ),
                        "Give non-negative display-local x, y within the target display, or omit display for global coordinates.",
                    ));
                }
            }
            if let Some(vw) = *width
                && (!vw.is_finite() || vw <= 0.0)
            {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: move_window width must be a positive finite number"),
                ));
            }
            if let Some(vh) = *height
                && (!vh.is_finite() || vh <= 0.0)
            {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!("step {idx}: move_window height must be a positive finite number"),
                ));
            }
        }
        ActionStep::FocusWindow { .. } | ActionStep::ReadText { .. } => {}
    }
    Ok(())
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadTextParams {
    #[serde(default, rename = "ref")]
    pub ref_id: Option<String>,
    #[serde(default)]
    pub window_id: Option<u32>,
    #[serde(default)]
    pub mode: ReadTextMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MenuParams {
    pub app: String,
    pub path: Vec<String>,
}

impl MenuParams {
    pub fn validate(&self) -> Result<(), RpcError> {
        if self.app.trim().is_empty() || self.path.is_empty() {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                "menu requires non-empty app and path",
                "Example: app=\"Notes\", path=[\"File\", \"New Note\"].",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaitParams {
    pub condition: WaitCondition,
    #[serde(default = "default_wait_ms")]
    pub timeout_ms: u64,
    #[serde(default, skip_serializing_if = "is_post_action_none")]
    pub after: PostAction,
}

impl WaitParams {
    pub fn validate(&self) -> Result<(), RpcError> {
        validate_wait_condition(&self.condition, 0)?;
        if self.timeout_ms == 0 || self.timeout_ms > MAX_WAIT_TIMEOUT_MS {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("timeout_ms must be 1..={MAX_WAIT_TIMEOUT_MS}"),
            ));
        }
        Ok(())
    }
}

/// Validate a URL for `ActionStep::OpenUrl`, returning the trimmed URL slice when valid.
///
/// Strictly permits `http://` and `https://` URLs with a non-empty host, length <= 2048 chars,
/// and no control or whitespace characters.
pub fn validate_open_url(url: &str) -> Result<&str, RpcError> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "open_url requires a non-empty http:// or https:// URL",
            "Pass an explicit http:// or https:// URL (e.g. \"https://example.com\").",
        ));
    }
    if trimmed.chars().count() > MAX_OPEN_URL_CHARS {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("open_url URL exceeds {MAX_OPEN_URL_CHARS} characters"),
            "Shorten the URL to at most 2048 characters.",
        ));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "open_url URL must not contain whitespace or control characters",
            "Percent-encode spaces and remove control characters before calling open_url.",
        ));
    }
    let rest = if trimmed
        .as_bytes()
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"http://"))
    {
        &trimmed[7..]
    } else if trimmed
        .as_bytes()
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"https://"))
    {
        &trimmed[8..]
    } else {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "open_url only accepts http:// or https:// URLs",
            "Use an http:// or https:// URL; local files, javascript:, data:, and custom schemes are rejected.",
        ));
    };

    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host_part)| host_part);
    let host = if let Some(after_open) = host_port.strip_prefix('[') {
        let Some((ipv6_host, after_close)) = after_open.split_once(']') else {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                "open_url URL has an unclosed IPv6 host bracket",
                "Pass a valid http:// or https:// URL (e.g. \"https://[::1]:8080/\").",
            ));
        };
        if !after_close.is_empty()
            && !after_close
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                "open_url URL has an invalid port after IPv6 host",
                "Pass a valid numeric port (e.g. \"https://[::1]:8080/\").",
            ));
        }
        ipv6_host
    } else {
        match host_port.split_once(':') {
            Some((h, port)) => {
                if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(RpcError::with_next(
                        ErrorCode::InvalidInput,
                        "open_url URL has an invalid port",
                        "Pass a valid numeric port (e.g. \"http://localhost:3000/\").",
                    ));
                }
                h
            }
            None => host_port,
        }
    };

    if host.is_empty() || host.starts_with('-') {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "open_url URL requires a non-empty host after http:// or https://",
            "Pass a full URL with a host (e.g. \"https://example.com\").",
        ));
    }

    Ok(trimmed)
}

/// Validate a local file or directory path for `ActionStep::OpenFile`, returning the trimmed slice.
///
/// Requires an absolute path (`/...`) or tilde-prefixed home path (`~/...`), length <= 4096 chars,
/// and no NUL or control characters.
pub fn validate_open_file_path(path: &str) -> Result<&str, RpcError> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "open_file requires a non-empty file or directory path",
            "Pass an absolute path (e.g. \"/Users/alice/Documents/notes.pdf\") or \"~/...\".",
        ));
    }
    if trimmed.chars().count() > MAX_OPEN_FILE_PATH_CHARS {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("open_file path exceeds {MAX_OPEN_FILE_PATH_CHARS} characters"),
            "Shorten the file path to at most 4096 characters.",
        ));
    }
    if trimmed.chars().any(|c| c == '\0' || c.is_control()) {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "open_file path must not contain NUL or control characters",
            "Remove control characters from the file path before calling open_file.",
        ));
    }
    if !(trimmed.starts_with('/') || trimmed == "~" || trimmed.starts_with("~/")) {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "open_file requires an absolute path (starting with '/' or '~/')",
            "Pass an absolute path such as \"/tmp/report.pdf\" or \"~/Desktop/file.txt\".",
        ));
    }
    Ok(trimmed)
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayParams {
    #[serde(default)]
    pub items: Vec<OverlayItem>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub clear: bool,
}

impl OverlayParams {
    pub fn validate(&self) -> Result<(), RpcError> {
        validate_overlay_items(&self.items, self.clear)
    }
}

fn validate_overlay_items(items: &[OverlayItem], clear: bool) -> Result<(), RpcError> {
    if !clear && items.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            "overlay requires at least one item or clear: true",
            "Pass {\"items\":[{\"target\":{\"ref\":\"@e1\"}|{\"x\":0,\"y\":0,\"width\":200,\"height\":80}|{\"x\":100,\"y\":100},\"style\":\"box\",\"label\":\"...\"}]} or {\"clear\":true}.",
        ));
    }
    if items.len() > MAX_OVERLAY_ITEMS {
        return Err(RpcError::with_next(
            ErrorCode::InvalidInput,
            format!("overlay accepts at most {MAX_OVERLAY_ITEMS} items"),
            "Reduce the number of simultaneous annotations or clear older items first.",
        ));
    }
    for (idx, item) in items.iter().enumerate() {
        if let Some(id) = &item.id {
            let trimmed = id.trim();
            if trimmed.is_empty() || trimmed.chars().count() > MAX_OVERLAY_ID_CHARS {
                return Err(RpcError::new(
                    ErrorCode::InvalidInput,
                    format!(
                        "item {idx}: id must be 1..={MAX_OVERLAY_ID_CHARS} non-whitespace characters"
                    ),
                ));
            }
        }
        match &item.target {
            OverlayTarget::Ref { ref_id } => {
                if ref_id.trim().is_empty() {
                    return Err(RpcError::with_next(
                        ErrorCode::InvalidInput,
                        format!("item {idx}: target ref must not be empty"),
                        "Pass an @eN ref from snapshot or find.",
                    ));
                }
            }
            OverlayTarget::Rect {
                x,
                y,
                width,
                height,
            } => {
                if !x.is_finite()
                    || !y.is_finite()
                    || !width.is_finite()
                    || !height.is_finite()
                    || *width <= 0.0
                    || *height <= 0.0
                {
                    return Err(RpcError::new(
                        ErrorCode::InvalidInput,
                        format!(
                            "item {idx}: rect target requires finite coordinates and positive width/height"
                        ),
                    ));
                }
            }
            OverlayTarget::Point { x, y } => {
                if !x.is_finite() || !y.is_finite() {
                    return Err(RpcError::new(
                        ErrorCode::InvalidInput,
                        format!("item {idx}: point target requires finite coordinates"),
                    ));
                }
            }
        }
        if let Some(label) = &item.label
            && label.chars().count() > MAX_OVERLAY_LABEL_CHARS
        {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("item {idx}: label exceeds {MAX_OVERLAY_LABEL_CHARS} characters"),
            ));
        }
        if let Some(color) = &item.color {
            parse_overlay_color(color).map_err(|err| RpcError {
                code: err.code,
                message: format!("item {idx}: {}", err.message),
                next: err.next,
            })?;
        }
        if let Some(ttl_ms) = item.ttl_ms
            && (ttl_ms == 0 || ttl_ms > MAX_OVERLAY_TTL_MS)
        {
            return Err(RpcError::new(
                ErrorCode::InvalidInput,
                format!("item {idx}: ttl_ms must be 1..={MAX_OVERLAY_TTL_MS}"),
            ));
        }
        if item.sticky && item.ttl_ms.is_some() {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("item {idx}: sticky: true cannot be combined with ttl_ms"),
                "Pass either ttl_ms (1..=300000) for a timed overlay or sticky: true without ttl_ms for a persistent overlay.",
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RpcResult {
    Status(HostStatus),
    Windows {
        displays: Vec<DisplayInfo>,
        windows: Vec<WindowInfo>,
    },
    Session {
        lease: LeaseInfo,
        woke_display: bool,
    },
    Released {
        message: String,
    },
    Snapshot(Box<Snapshot>),
    Find {
        snapshot_id: String,
        matches: Vec<FindMatch>,
    },
    Screenshot(Box<ScreenshotResult>),
    Act(Box<ActResult>),
    ReadText(ReadTextResult),
    Menu {
        detail: String,
    },
    Wait {
        matched: bool,
        elapsed_ms: u64,
        detail: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot: Option<Box<Snapshot>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diff: Option<Box<SnapshotDiff>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        screenshot: Option<Box<ScreenshotResult>>,
    },
    Overlay {
        active: usize,
        ids: Vec<String>,
        cleared: bool,
    },
    Stopped {
        had_active_session: bool,
    },
    Resumed {
        was_paused: bool,
        message: String,
    },
    Policy(PolicyConfig),
    StreamStarted {
        subscriber_id: u64,
        target: ScreenshotTarget,
        max_fps: u8,
        format: ImageFormat,
        metadata_only: bool,
    },
    ExcludedWindows {
        count: usize,
    },
    SecretPrompt(SecretPromptResult),
    SecretPromptCancelled {
        request_id: String,
        cancelled: bool,
    },
}

fn default_true() -> bool {
    true
}
fn default_find_limit() -> usize {
    25
}
fn default_wait_ms() -> u64 {
    5000
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ClickMode, MouseButton, Target};

    #[test]
    fn validates_act_bounds() {
        let empty = ActParams {
            steps: vec![],
            after: PostAction::None,
            expect_snapshot: None,
            focus_mode: FocusMode::Auto,
            release_after: false,
            dry_run: false,
        };
        assert!(empty.validate(true).is_err());

        let ok = ActParams {
            steps: vec![ActionStep::Click {
                target: Target::Ref {
                    ref_id: "@e1".into(),
                },
                button: MouseButton::Left,
                count: 1,
                modifiers: vec!["mod".into()],
                mode: ClickMode::Auto,
                confirm: false,
            }],
            after: PostAction::Snapshot,
            expect_snapshot: None,
            focus_mode: FocusMode::Background,
            release_after: false,
            dry_run: false,
        };
        assert!(ok.validate(true).is_ok());

        let too_long_sleep = ActParams {
            steps: vec![ActionStep::Sleep {
                ms: MAX_SLEEP_MS + 1,
                confirm: false,
            }],
            after: PostAction::None,
            expect_snapshot: None,
            focus_mode: FocusMode::Auto,
            release_after: false,
            dry_run: false,
        };
        assert!(too_long_sleep.validate(true).is_err());
    }

    #[test]
    fn validates_compound_act_steps_and_v1_backward_compat() {
        // Legacy /v1 ActParams without release_after still deserializes cleanly.
        let legacy_act: ActParams =
            serde_json::from_str(r#"{"steps":[{"op":"open_app","app":"Notes"}]}"#).unwrap();
        assert!(!legacy_act.release_after);
        assert!(!legacy_act.dry_run);
        assert!(!legacy_act.steps[0].confirm());
        assert_eq!(legacy_act.focus_mode, FocusMode::Auto);
        assert!(legacy_act.validate(true).is_ok());
        // Default release_after=false and dry_run=false are omitted on the wire for older daemons.
        let encoded_legacy = serde_json::to_value(&legacy_act).unwrap();
        assert!(encoded_legacy.get("release_after").is_none());
        assert!(encoded_legacy.get("dry_run").is_none());
        assert!(encoded_legacy["steps"][0].get("confirm").is_none());

        // dry_run + per-step confirm roundtrip cleanly across variants.
        let dry_confirm: ActParams = serde_json::from_str(
            r#"{
                "dry_run": true,
                "steps": [
                    {"op": "click", "ref": "@e3", "confirm": true},
                    {"op": "key", "combo": "mod+Backspace", "confirm": true},
                    {"op": "session_end", "confirm": true}
                ]
            }"#,
        )
        .unwrap();
        assert!(dry_confirm.dry_run);
        assert!(dry_confirm.steps.iter().all(ActionStep::confirm));
        assert!(dry_confirm.validate(true).is_ok());
        let dry_val = serde_json::to_value(&dry_confirm).unwrap();
        assert_eq!(dry_val["dry_run"], serde_json::Value::Bool(true));
        assert_eq!(
            dry_val["steps"][0]["confirm"],
            serde_json::Value::Bool(true)
        );
        assert_eq!(
            dry_val["steps"][2]["confirm"],
            serde_json::Value::Bool(true)
        );
        let dry_rt: ActParams = serde_json::from_value(dry_val).unwrap();
        assert_eq!(dry_rt, dry_confirm);

        // Compound batch: read_text (default + explicit) + session_end at the end.
        let compound: ActParams = serde_json::from_str(
            r#"{
                "steps": [
                    {"op": "read_text"},
                    {"op": "read_text", "mode": "clipboard"},
                    {"op": "read_text", "mode": "selection", "ref": "@e2", "window_id": 42},
                    {"op": "session_end"}
                ],
                "release_after": true
            }"#,
        )
        .unwrap();
        assert!(compound.release_after);
        assert!(compound.validate(true).is_ok());
        let roundtrip: ActParams =
            serde_json::from_str(&serde_json::to_string(&compound).unwrap()).unwrap();
        assert_eq!(roundtrip, compound);

        // session_end must be the final step in a batch.
        let mid_end = ActParams {
            steps: vec![
                ActionStep::SessionEnd { confirm: false },
                ActionStep::Sleep {
                    ms: 10,
                    confirm: false,
                },
            ],
            after: PostAction::None,
            expect_snapshot: None,
            focus_mode: FocusMode::Auto,
            release_after: false,
            dry_run: false,
        };
        let err = mid_end.validate(true).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert!(err.next.is_some());

        // Legacy /v1 ActResult & StepOutcome without text/released/dry_run/preview/confirmed still deserialize cleanly.
        let legacy_result: ActResult = serde_json::from_str(
            r#"{
                "completed": 1,
                "total": 1,
                "stopped_early": false,
                "duration_ms": 5,
                "steps": [{
                    "index": 0,
                    "op": "click",
                    "ok": true,
                    "detail": "pressed @e1",
                    "used_background": true,
                    "duration_ms": 5
                }]
            }"#,
        )
        .unwrap();
        assert!(!legacy_result.released);
        assert!(!legacy_result.dry_run);
        assert!(legacy_result.steps[0].text.is_none());
        assert!(legacy_result.steps[0].preview_bounds.is_none());
        assert!(legacy_result.steps[0].preview_point.is_none());
        assert!(legacy_result.steps[0].confirmed.is_none());
        let encoded_res = serde_json::to_value(&legacy_result).unwrap();
        assert!(encoded_res.get("released").is_none());
        assert!(encoded_res.get("dry_run").is_none());
        assert!(encoded_res["steps"][0].get("text").is_none());
        assert!(encoded_res["steps"][0].get("preview_bounds").is_none());
        assert!(encoded_res["steps"][0].get("preview_point").is_none());
        assert!(encoded_res["steps"][0].get("confirmed").is_none());

        // Legacy /v1 SnapshotParams without include_bounds still deserializes cleanly,
        // and default false is omitted on the wire for older daemons.
        let legacy_snap: SnapshotParams = serde_json::from_str(r#"{"app":"Notes"}"#).unwrap();
        assert!(!legacy_snap.include_bounds);
        let encoded_snap = serde_json::to_value(&legacy_snap).unwrap();
        assert!(encoded_snap.get("include_bounds").is_none());

        let with_bounds: SnapshotParams =
            serde_json::from_str(r#"{"app":"Notes","include_bounds":true}"#).unwrap();
        assert!(with_bounds.include_bounds);
        assert_eq!(
            serde_json::to_value(&with_bounds).unwrap()["include_bounds"],
            serde_json::Value::Bool(true)
        );
    }

    #[test]
    fn yield_pause_policy_and_resume_rpc_roundtrip() {
        // Default PolicyConfig enables yield_on_mouse_move with 16.0 px deadband.
        let def = PolicyConfig::default();
        assert!(def.yield_on_mouse_move);
        assert!((def.mouse_deadband_px - crate::DEFAULT_MOUSE_DEADBAND_PX).abs() < f64::EPSILON);
        assert!(def.validate().is_ok());

        // Legacy policy TOML/JSON without yield fields defaults cleanly.
        let legacy_policy: PolicyConfig = serde_json::from_str(r#"{"mode":"open"}"#).unwrap();
        assert!(legacy_policy.yield_on_mouse_move);
        assert!((legacy_policy.mouse_deadband_px - 16.0).abs() < f64::EPSILON);

        // Custom policy config round-trips cleanly.
        let custom = PolicyConfig {
            yield_on_mouse_move: false,
            mouse_deadband_px: 24.5,
            ..PolicyConfig::default()
        };
        assert!(custom.validate().is_ok());
        let roundtrip: PolicyConfig =
            serde_json::from_str(&serde_json::to_string(&custom).unwrap()).unwrap();
        assert_eq!(roundtrip, custom);

        // Invalid deadband values fail validation.
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let invalid = PolicyConfig {
                mouse_deadband_px: bad,
                ..PolicyConfig::default()
            };
            assert_eq!(
                invalid.validate().unwrap_err().code,
                ErrorCode::InvalidInput
            );
        }

        // ErrorCode::PausedByUser, RpcMethod::Resume, RpcResult::Resumed, and paused ActResult.
        let err_json = serde_json::to_string(&ErrorCode::PausedByUser).unwrap();
        assert_eq!(err_json, "\"paused_by_user\"");

        let req_method: RpcMethod =
            serde_json::from_str(&serde_json::to_string(&RpcMethod::Resume).unwrap()).unwrap();
        assert_eq!(req_method, RpcMethod::Resume);

        let resumed = RpcResult::Resumed {
            was_paused: true,
            message: "Resumed paused desktop session.".into(),
        };
        let resumed_rt: RpcResult =
            serde_json::from_str(&serde_json::to_string(&resumed).unwrap()).unwrap();
        assert_eq!(resumed_rt, resumed);

        let paused_act = ActResult {
            completed: 1,
            total: 3,
            stopped_early: false,
            paused_early: true,
            paused_step: Some(1),
            dry_run: false,
            error: Some(RpcError::with_next(
                ErrorCode::PausedByUser,
                "paused by user",
                "Call resume when ready.",
            )),
            duration_ms: 42,
            steps: vec![],
            snapshot: None,
            diff: None,
            screenshot: None,
            released: false,
        };
        let paused_val = serde_json::to_value(&paused_act).unwrap();
        assert_eq!(paused_val["paused_early"], serde_json::Value::Bool(true));
        assert_eq!(paused_val["paused_step"], serde_json::json!(1));
        let paused_rt: ActResult = serde_json::from_value(paused_val).unwrap();
        assert_eq!(paused_rt, paused_act);
    }

    #[test]
    fn validates_overlay_params_colors_and_roundtrips() {
        use crate::types::{OverlayItem, OverlayStyle, OverlayTarget, parse_overlay_color};

        // Empty items without clear is invalid.
        assert_eq!(
            OverlayParams::default().validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
        // Empty items WITH clear=true is valid.
        assert!(
            OverlayParams {
                items: vec![],
                clear: true
            }
            .validate()
            .is_ok()
        );

        // Full JSON roundtrip covering ref, rect, point, all 5 styles, colors, ttl_ms, dismissible.
        let params: OverlayParams = serde_json::from_str(
            r##"{
                "clear": true,
                "items": [
                    {"id": "step-1", "target": {"ref": "@e3"}, "style": "box", "label": "Click Save", "color": "#3B82F6", "ttl_ms": 5000},
                    {"target": {"x": 10, "y": 20, "width": 120, "height": 40}, "style": "circle", "color": "amber"},
                    {"target": {"x": 50, "y": 60}, "style": "arrow", "color": "#f00"},
                    {"target": {"x": 80, "y": 90}, "style": "pointer", "color": "#112233cc"},
                    {"target": {"ref": "@e2"}, "style": "callout", "label": "Enter title", "dismissible": true}
                ]
            }"##,
        )
        .unwrap();
        assert!(params.validate().is_ok());
        assert_eq!(params.items.len(), 5);
        assert!(matches!(params.items[0].target, OverlayTarget::Ref { .. }));
        assert!(matches!(params.items[1].target, OverlayTarget::Rect { .. }));
        assert!(matches!(
            params.items[2].target,
            OverlayTarget::Point { .. }
        ));
        assert_eq!(params.items[4].style, OverlayStyle::Callout);
        assert!(params.items[4].dismissible);
        let roundtrip: OverlayParams =
            serde_json::from_str(&serde_json::to_string(&params).unwrap()).unwrap();
        assert_eq!(roundtrip, params);

        // Color parsing edge cases.
        let c3 = parse_overlay_color("#0f8").unwrap();
        assert!((c3.r - 0.0).abs() < 1e-6 && (c3.g - 1.0).abs() < 1e-6);
        let c4 = parse_overlay_color("#f008").unwrap();
        assert!((c4.a - (0x88 as f64 / 255.0)).abs() < 1e-6);
        assert!(parse_overlay_color("CYAN").is_ok());
        assert!(parse_overlay_color("not-a-color").is_err());
        assert!(parse_overlay_color("#12345").is_err());
        // Multi-byte UTF-8 hex candidates (3, 4, 6 bytes) must return InvalidInput without panicking.
        for non_ascii in ["#红", "#🎨", "#中文", "#🔴🟢"] {
            assert_eq!(
                parse_overlay_color(non_ascii).unwrap_err().code,
                ErrorCode::InvalidInput
            );
        }

        // Validation rejections: zero ttl, excessive ttl, sticky+ttl_ms, bad rect, non-finite point, empty ref, bad id.
        let invalid_cases = vec![
            OverlayItem {
                id: Some("   ".into()),
                target: OverlayTarget::Point { x: 1.0, y: 2.0 },
                style: OverlayStyle::Pointer,
                label: None,
                color: None,
                ttl_ms: None,
                sticky: false,
                dismissible: false,
            },
            OverlayItem {
                id: None,
                target: OverlayTarget::Ref {
                    ref_id: "  ".into(),
                },
                style: OverlayStyle::Box,
                label: None,
                color: None,
                ttl_ms: None,
                sticky: false,
                dismissible: false,
            },
            OverlayItem {
                id: None,
                target: OverlayTarget::Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 0.0,
                    height: 10.0,
                },
                style: OverlayStyle::Box,
                label: None,
                color: None,
                ttl_ms: None,
                sticky: false,
                dismissible: false,
            },
            OverlayItem {
                id: None,
                target: OverlayTarget::Point {
                    x: f64::NAN,
                    y: 5.0,
                },
                style: OverlayStyle::Pointer,
                label: None,
                color: None,
                ttl_ms: None,
                sticky: false,
                dismissible: false,
            },
            OverlayItem {
                id: None,
                target: OverlayTarget::Point { x: 1.0, y: 2.0 },
                style: OverlayStyle::Box,
                label: None,
                color: Some("#xyz".into()),
                ttl_ms: None,
                sticky: false,
                dismissible: false,
            },
            OverlayItem {
                id: None,
                target: OverlayTarget::Point { x: 1.0, y: 2.0 },
                style: OverlayStyle::Box,
                label: None,
                color: None,
                ttl_ms: Some(0),
                sticky: false,
                dismissible: false,
            },
            OverlayItem {
                id: None,
                target: OverlayTarget::Point { x: 1.0, y: 2.0 },
                style: OverlayStyle::Box,
                label: None,
                color: None,
                ttl_ms: Some(MAX_OVERLAY_TTL_MS + 1),
                sticky: false,
                dismissible: false,
            },
            OverlayItem {
                id: None,
                target: OverlayTarget::Point { x: 1.0, y: 2.0 },
                style: OverlayStyle::Box,
                label: None,
                color: None,
                ttl_ms: Some(5_000),
                sticky: true,
                dismissible: false,
            },
            OverlayItem {
                id: None,
                target: OverlayTarget::Point { x: 1.0, y: 2.0 },
                style: OverlayStyle::Callout,
                label: Some("x".repeat(MAX_OVERLAY_LABEL_CHARS + 1)),
                color: None,
                ttl_ms: None,
                sticky: false,
                dismissible: false,
            },
        ];
        for bad in invalid_cases {
            let err = OverlayParams {
                items: vec![bad],
                clear: false,
            }
            .validate()
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidInput);
        }

        // sticky: true without ttl_ms is valid and omits false on the wire.
        let sticky_item: OverlayParams =
            serde_json::from_str(r#"{"items":[{"target":{"x":10,"y":20},"sticky":true}]}"#)
                .unwrap();
        assert!(sticky_item.validate().is_ok());
        assert!(sticky_item.items[0].sticky);
        assert_eq!(sticky_item.items[0].ttl_ms, None);
        let default_item: OverlayParams =
            serde_json::from_str(r#"{"items":[{"target":{"x":10,"y":20}}]}"#).unwrap();
        assert!(!default_item.items[0].sticky);
        assert!(
            serde_json::to_value(&default_item).unwrap()["items"][0]
                .get("sticky")
                .is_none()
        );

        // Strict unknown-field rejection on OverlayParams, OverlayItem, and OverlayTarget.
        let strict_rejects = [
            // Unknown top-level field (durationMs)
            r#"{"durationMs":4000,"items":[{"target":{"x":10,"y":20}}]}"#,
            // Shorthand w/h in target must NOT silently fall through to Point { x, y }
            r#"{"items":[{"target":{"x":489,"y":182,"w":1467,"h":1004}}]}"#,
            // Exact combined payload observed in live run
            r#"{"durationMs":4000,"items":[{"target":{"x":489,"y":182,"w":1467,"h":1004}}]}"#,
            // Unknown field inside OverlayItem
            r#"{"items":[{"target":{"x":10,"y":20},"duration_ms":4000}]}"#,
            // Extra field on ref target
            r#"{"items":[{"target":{"ref":"@e1","extra":true}}]}"#,
            // Extra field on rect target
            r#"{"items":[{"target":{"x":10,"y":20,"width":100,"height":50,"extra":1}}]}"#,
            // Mixed ref + coordinates
            r#"{"items":[{"target":{"ref":"@e1","x":10,"y":20}}]}"#,
            // Partial rect missing height
            r#"{"items":[{"target":{"x":10,"y":20,"width":100}}]}"#,
        ];
        for raw in strict_rejects {
            assert!(
                serde_json::from_str::<OverlayParams>(raw).is_err(),
                "expected strict rejection for {raw}"
            );
        }

        // Exceeding MAX_OVERLAY_ITEMS fails validation.
        let too_many = OverlayParams {
            items: (0..=MAX_OVERLAY_ITEMS)
                .map(|_| OverlayItem {
                    id: None,
                    target: OverlayTarget::Point { x: 1.0, y: 2.0 },
                    style: OverlayStyle::Pointer,
                    label: None,
                    color: None,
                    ttl_ms: None,
                    sticky: false,
                    dismissible: false,
                })
                .collect(),
            clear: false,
        };
        assert_eq!(
            too_many.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn validates_open_url_action_step() {
        for valid in [
            "https://www.youtube.com",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42#top",
            "http://localhost:3000/api",
            "HTTP://EXAMPLE.COM/Path",
            "https://[::1]:8080/health",
            "  https://example.com  ",
        ] {
            let trimmed = validate_open_url(valid).unwrap_or_else(|e| panic!("{valid:?}: {e}"));
            assert_eq!(trimmed, valid.trim());
        }

        for invalid in [
            "",
            "   ",
            "https://",
            "http://",
            "https:///path-without-host",
            "https://:8080/path",
            "https://user@",
            "https://example.com:abc/",
            "https://[::1/bad",
            "https://[::1]extra/",
            "https://-flag.example.com",
            "https://example.com/has space",
            "https://example.com/has\nnewline",
            "https://example.com/has\x07bell",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,<h1>hi</h1>",
            "ssh://user@host",
            "apple-script://run",
            "ftp://example.com/file",
            "example.com",
            // Multi-byte UTF-8 inputs where byte offset 7 or 8 falls mid-character must not panic.
            "中文测试",
            "café12é",
            "🚀🎉🔥",
        ] {
            let err = validate_open_url(invalid)
                .expect_err(&format!("expected invalid URL {invalid:?} to be rejected"));
            assert_eq!(err.code, ErrorCode::InvalidInput);
            assert!(err.next.is_some());
        }

        // Max length enforcement (> 2048 chars rejected, exact 2048 accepted).
        let exact = format!(
            "https://example.com/{}",
            "a".repeat(MAX_OPEN_URL_CHARS - 20)
        );
        assert_eq!(exact.chars().count(), MAX_OPEN_URL_CHARS);
        assert!(validate_open_url(&exact).is_ok());
        let too_long = format!("{exact}b");
        assert_eq!(
            validate_open_url(&too_long).unwrap_err().code,
            ErrorCode::InvalidInput
        );

        // ActParams roundtrip & validation for ActionStep::OpenUrl.
        let act: ActParams = serde_json::from_str(
            r#"{"steps":[{"op":"open_url","url":"https://www.youtube.com"},{"op":"open_url","url":"http://localhost:8080","confirm":true}]}"#,
        )
        .unwrap();
        assert!(act.validate(true).is_ok());
        assert!(!act.steps[0].confirm());
        assert!(act.steps[1].confirm());
        let rt: ActParams = serde_json::from_str(&serde_json::to_string(&act).unwrap()).unwrap();
        assert_eq!(rt, act);

        let bad_act: ActParams =
            serde_json::from_str(r#"{"steps":[{"op":"open_url","url":"file:///etc/passwd"}]}"#)
                .unwrap();
        let err = bad_act.validate(true).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert!(err.message.contains("step 0:"));
    }

    #[test]
    fn validates_open_file_and_set_clipboard_v1_wire_contract() {
        // Valid open_file (absolute and ~/ paths) and skip_serializing_if wire compaction.
        let open_abs: ActParams =
            serde_json::from_str(r#"{"steps":[{"op":"open_file","file_path":"/tmp/report.pdf"}]}"#)
                .unwrap();
        open_abs.validate(true).unwrap();
        let encoded = serde_json::to_value(&open_abs.steps[0]).unwrap();
        assert_eq!(encoded["op"], "open_file");
        assert_eq!(encoded["file_path"], "/tmp/report.pdf");
        assert!(encoded.get("app").is_none());
        assert!(encoded.get("reveal").is_none());
        assert!(encoded.get("confirm").is_none());

        let open_tilde: ActParams = serde_json::from_str(
            r#"{"steps":[{"op":"open_file","file_path":"~/Desktop/notes.txt","app":"TextEdit"}]}"#,
        )
        .unwrap();
        open_tilde.validate(true).unwrap();

        let open_reveal: ActParams = serde_json::from_str(
            r#"{"steps":[{"op":"open_file","file_path":"~","reveal":true,"confirm":true}]}"#,
        )
        .unwrap();
        open_reveal.validate(true).unwrap();

        // Reject invalid paths, control characters, overlong paths, empty app, and reveal+app.
        for bad_path in [
            "",
            "   ",
            "relative/file.txt",
            "~other/file",
            "/tmp/a\0b",
            "/tmp/a\nb",
        ] {
            assert_eq!(
                validate_open_file_path(bad_path).unwrap_err().code,
                ErrorCode::InvalidInput,
                "expected InvalidInput for {bad_path:?}"
            );
        }
        let too_long = format!("/{}", "a".repeat(MAX_OPEN_FILE_PATH_CHARS));
        assert_eq!(
            validate_open_file_path(&too_long).unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let empty_app: ActParams = serde_json::from_str(
            r#"{"steps":[{"op":"open_file","file_path":"/tmp/a.txt","app":"   "}]}"#,
        )
        .unwrap();
        assert_eq!(
            empty_app.validate(true).unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let reveal_and_app: ActParams = serde_json::from_str(
            r#"{"steps":[{"op":"open_file","file_path":"/tmp/a.txt","app":"Preview","reveal":true}]}"#,
        )
        .unwrap();
        assert_eq!(
            reveal_and_app.validate(true).unwrap_err().code,
            ErrorCode::InvalidInput
        );

        // SetClipboard validates MAX_TEXT_CHARS and round-trips cleanly.
        let set_cb: ActParams =
            serde_json::from_str(r#"{"steps":[{"op":"set_clipboard","text":"hello clipboard"}]}"#)
                .unwrap();
        set_cb.validate(true).unwrap();
        let cb_json = serde_json::to_value(&set_cb.steps[0]).unwrap();
        assert_eq!(cb_json["op"], "set_clipboard");
        assert!(cb_json.get("confirm").is_none());

        let oversized_cb = ActParams {
            steps: vec![ActionStep::SetClipboard {
                text: "x".repeat(MAX_TEXT_CHARS + 1),
                confirm: false,
            }],
            ..ActParams::default()
        };
        assert_eq!(
            oversized_cb.validate(true).unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn validates_wait_after_and_inline_overlay_step_v1_compat() {
        // Legacy /v1 WaitParams without `after` defaults to PostAction::None and omits it on wire.
        let legacy_wait: WaitParams = serde_json::from_str(
            r#"{"condition":{"kind":"focused_app","app":"Notes"},"timeout_ms":1000}"#,
        )
        .unwrap();
        assert_eq!(legacy_wait.after, PostAction::None);
        assert!(legacy_wait.validate().is_ok());
        let encoded_legacy = serde_json::to_value(&legacy_wait).unwrap();
        assert!(encoded_legacy.get("after").is_none());

        // Explicit `after` round-trips cleanly.
        let with_after: WaitParams = serde_json::from_str(
            r#"{"condition":{"kind":"visual_change"},"timeout_ms":2000,"after":"annotated"}"#,
        )
        .unwrap();
        assert_eq!(with_after.after, PostAction::Annotated);
        let encoded_after = serde_json::to_value(&with_after).unwrap();
        assert_eq!(encoded_after["after"], serde_json::json!("annotated"));
        assert_eq!(
            serde_json::from_value::<WaitParams>(encoded_after).unwrap(),
            with_after
        );

        // Legacy /v1 RpcResult::Wait without snapshot/screenshot deserializes cleanly and omits None fields.
        let legacy_wait_res: RpcResult = serde_json::from_str(
            r#"{"kind":"wait","matched":true,"elapsed_ms":12,"detail":"matched"}"#,
        )
        .unwrap();
        assert!(matches!(
            legacy_wait_res,
            RpcResult::Wait {
                matched: true,
                elapsed_ms: 12,
                snapshot: None,
                screenshot: None,
                ..
            }
        ));
        let encoded_wait_res = serde_json::to_value(&legacy_wait_res).unwrap();
        assert!(encoded_wait_res.get("snapshot").is_none());
        assert!(encoded_wait_res.get("screenshot").is_none());

        // Inline ActionStep::Overlay validates and round-trips (items, clear, confirm).
        let act_overlay: ActParams = serde_json::from_str(
            r##"{
                "steps": [
                    {
                        "op": "overlay",
                        "items": [
                            {"id": "step-hint", "target": {"ref": "@e3"}, "style": "callout", "label": "Click Save", "color": "#3B82F6", "ttl_ms": 3000}
                        ],
                        "confirm": true
                    },
                    {"op": "overlay", "clear": true}
                ]
            }"##,
        )
        .unwrap();
        assert!(act_overlay.validate(true).is_ok());
        assert!(act_overlay.steps[0].confirm());
        assert!(!act_overlay.steps[1].confirm());
        let rt: ActParams =
            serde_json::from_str(&serde_json::to_string(&act_overlay).unwrap()).unwrap();
        assert_eq!(rt, act_overlay);

        // Empty inline overlay without clear fails validation with step index prefix.
        let bad_overlay: ActParams =
            serde_json::from_str(r#"{"steps":[{"op":"overlay"}]}"#).unwrap();
        let err = bad_overlay.validate(true).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidInput);
        assert!(err.message.contains("step 0:"));
    }

    #[test]
    fn validates_and_roundtrips_set_excluded_windows_rpc() {
        let empty = ExcludeWindowsParams::default();
        assert!(empty.validate().is_ok());

        let max_valid = ExcludeWindowsParams {
            window_ids: (1..=(MAX_EXCLUDED_WINDOWS as u32)).collect(),
        };
        assert!(max_valid.validate().is_ok());

        let too_many = ExcludeWindowsParams {
            window_ids: (1..=((MAX_EXCLUDED_WINDOWS + 1) as u32)).collect(),
        };
        assert_eq!(
            too_many.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let method = RpcMethod::SetExcludedWindows(ExcludeWindowsParams {
            window_ids: vec![42, 99],
        });
        let encoded = serde_json::to_string(&method).unwrap();
        assert!(encoded.contains("\"set_excluded_windows\""));
        let decoded: RpcMethod = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, method);

        let result = RpcResult::ExcludedWindows { count: 2 };
        let res_json = serde_json::to_string(&result).unwrap();
        assert!(res_json.contains("\"excluded_windows\""));
        let res_rt: RpcResult = serde_json::from_str(&res_json).unwrap();
        assert_eq!(res_rt, result);
    }

    #[test]
    fn validates_and_roundtrips_screenshot_max_width() {
        // Default omits max_width on wire for /v1 backward compatibility.
        let default_params = ScreenshotParams::default();
        assert_eq!(default_params.max_width, None);
        assert!(default_params.validate().is_ok());
        let encoded = serde_json::to_string(&default_params).unwrap();
        assert!(!encoded.contains("max_width"));
        let decoded: ScreenshotParams = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, default_params);

        // Old clients omitting max_width deserialize cleanly.
        let legacy: ScreenshotParams =
            serde_json::from_str(r#"{"format":"jpeg","annotate":false}"#).unwrap();
        assert_eq!(legacy.max_width, None);
        assert!(legacy.validate().is_ok());

        // Valid bounds: Some(0) = native, 64..=8192 = explicit cap.
        for valid in [Some(0), Some(64), Some(1280), Some(8192)] {
            let p = ScreenshotParams {
                max_width: valid,
                ..ScreenshotParams::default()
            };
            assert!(p.validate().is_ok(), "max_width={valid:?} should be valid");
            let json = serde_json::to_string(&p).unwrap();
            assert!(json.contains("max_width"));
            let rt: ScreenshotParams = serde_json::from_str(&json).unwrap();
            assert_eq!(rt.max_width, valid);
        }

        // Out-of-range values fail with InvalidInput + actionable next hint.
        for invalid in [Some(1), Some(32), Some(63), Some(8193), Some(99_999)] {
            let p = ScreenshotParams {
                max_width: invalid,
                ..ScreenshotParams::default()
            };
            let err = p
                .validate()
                .expect_err(&format!("max_width={invalid:?} must fail"));
            assert_eq!(err.code, ErrorCode::InvalidInput);
            assert!(err.next.is_some());
        }
    }

    #[test]
    fn validates_pillar1_query_targets_wait_conditions_and_post_diff() {
        // 1. Target::Query in Click, Hover, Scroll, Drag, and SetText round-trip & validate.
        let act: ActParams = serde_json::from_str(
            r#"{
                "steps": [
                    {"op": "click", "query": "Save", "role": "button", "timeout_ms": 2000},
                    {"op": "set_text", "query": "Search", "role": "textfield", "text": "hello", "replace": true},
                    {"op": "hover", "query": "More", "app": "Notes"},
                    {"op": "scroll", "query": "List", "direction": "down", "amount": 3},
                    {"op": "drag", "from": {"query": "Item A"}, "to": {"query": "Item B"}}
                ],
                "after": "diff"
            }"#,
        )
        .unwrap();
        act.validate(true).unwrap();
        assert_eq!(act.after, PostAction::Diff);
        let rt: ActParams = serde_json::from_str(&serde_json::to_string(&act).unwrap()).unwrap();
        assert_eq!(rt, act);

        // Reject blank query, invalid timeout_ms, and SetText with both ref and query.
        for bad_json in [
            r#"{"steps":[{"op":"click","query":"   "}]}"#,
            r#"{"steps":[{"op":"click","query":"Save","timeout_ms":0}]}"#,
            r#"{"steps":[{"op":"click","query":"Save","timeout_ms":99999}]}"#,
            r#"{"steps":[{"op":"set_text","ref":"@e2","query":"Search","text":"x"}]}"#,
            r#"{"steps":[{"op":"set_text","query":"   ","text":"x"}]}"#,
            r#"{"steps":[{"op":"set_text","role":"textfield","text":"x"}]}"#,
        ] {
            let parsed: ActParams = serde_json::from_str(bad_json).unwrap();
            assert_eq!(
                parsed.validate(true).unwrap_err().code,
                ErrorCode::InvalidInput,
                "expected InvalidInput for {bad_json}"
            );
        }

        // 2. New WaitConditions: title_changed, settled, any_of.
        for ok_wait in [
            r#"{"condition":{"kind":"title_changed","app":"Helium"},"timeout_ms":3000,"after":"diff"}"#,
            r#"{"condition":{"kind":"title_changed","from":"Old Title","window_id":101},"timeout_ms":3000}"#,
            r#"{"condition":{"kind":"settled","quiet_ms":250,"app":"Helium"},"timeout_ms":3000}"#,
            r#"{"condition":{"kind":"settled"},"timeout_ms":3000}"#,
            r#"{"condition":{"kind":"any_of","conditions":[{"kind":"exists","query":"Done"},{"kind":"title_changed"}]},"timeout_ms":4000}"#,
        ] {
            let parsed: WaitParams = serde_json::from_str(ok_wait).unwrap();
            parsed
                .validate()
                .unwrap_or_else(|e| panic!("{ok_wait}: {e}"));
            let rt: WaitParams =
                serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
            assert_eq!(rt, parsed);
        }

        // Reject invalid settled quiet_ms, empty/too-large/nested any_of.
        for bad_wait in [
            r#"{"condition":{"kind":"settled","quiet_ms":10},"timeout_ms":3000}"#,
            r#"{"condition":{"kind":"settled","quiet_ms":6000},"timeout_ms":3000}"#,
            r#"{"condition":{"kind":"any_of","conditions":[]},"timeout_ms":3000}"#,
            r#"{"condition":{"kind":"any_of","conditions":[{"kind":"any_of","conditions":[{"kind":"settled"}]}]},"timeout_ms":3000}"#,
        ] {
            let parsed: WaitParams = serde_json::from_str(bad_wait).unwrap();
            assert_eq!(
                parsed.validate().unwrap_err().code,
                ErrorCode::InvalidInput,
                "expected InvalidInput for {bad_wait}"
            );
        }
    }

    #[test]
    fn validates_and_roundtrips_move_window_step() {
        for ok_json in [
            r#"{"steps":[{"op":"move_window","window_id":42,"display":1}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"display":1,"x":100,"y":50}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"x":-1500,"y":-900}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"width":1000,"height":700,"confirm":true}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"display":0,"width":900}]}"#,
        ] {
            let parsed: ActParams = serde_json::from_str(ok_json).unwrap();
            parsed
                .validate(true)
                .unwrap_or_else(|e| panic!("{ok_json}: {e}"));
            let rt: ActParams =
                serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
            assert_eq!(rt, parsed);
        }

        for bad_json in [
            r#"{"steps":[{"op":"move_window","window_id":42}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"x":100}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"y":100}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"display":1,"x":-10,"y":20}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"width":0}]}"#,
            r#"{"steps":[{"op":"move_window","window_id":42,"height":-50}]}"#,
        ] {
            let parsed: ActParams = serde_json::from_str(bad_json).unwrap();
            assert_eq!(
                parsed.validate(true).unwrap_err().code,
                ErrorCode::InvalidInput,
                "expected InvalidInput for {bad_json}"
            );
        }
    }

    #[test]
    fn validates_and_roundtrips_secret_prompt_rpc_and_redacts_debug() {
        let expires_at = DateTime::parse_from_rfc3339("2026-12-26T08:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let params = RequestSecretPromptParams {
            request_id: "sec-req-01".into(),
            label: "API Token".into(),
            reason: "Authenticate CLI tool against staging API".into(),
            fields: vec![
                SecretFieldSpec {
                    name: "token".into(),
                    label: "Personal Access Token".into(),
                    optional: false,
                },
                SecretFieldSpec {
                    name: "org".into(),
                    label: "Org Slug".into(),
                    optional: true,
                },
            ],
            url: Some("https://example.com/settings/tokens".into()),
            agent_id: "antigravity:t3-1234".into(),
            expires_at,
        };
        params.validate().unwrap();
        assert_eq!(params.effective_fields().len(), 2);

        let method = RpcMethod::RequestSecretPrompt(params.clone());
        let encoded = serde_json::to_string(&method).unwrap();
        assert!(encoded.contains("\"request_secret_prompt\""));
        let decoded: RpcMethod = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, method);

        // Omitting fields defaults to a single required "value" field.
        let single_json = r#"{
            "request_id": "sec-req-02",
            "label": "Sudo password",
            "reason": "Install LaunchAgent",
            "agent_id": "antigravity:t3-9999",
            "expires_at": "2026-12-26T08:00:00Z"
        }"#;
        let single: RequestSecretPromptParams = serde_json::from_str(single_json).unwrap();
        single.validate().unwrap();
        let eff = single.effective_fields();
        assert_eq!(eff.len(), 1);
        assert_eq!(eff[0].name, DEFAULT_SECRET_FIELD_NAME);
        assert_eq!(eff[0].label, "Sudo password");
        assert!(!eff[0].optional);

        // Reject unsafe URL schemes, duplicate field names, empty IDs, and too many fields.
        let mut bad_url = single.clone();
        bad_url.url = Some("javascript:alert(1)".into());
        assert_eq!(
            bad_url.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let mut bad_file_url = single.clone();
        bad_file_url.url = Some("file:///etc/passwd".into());
        assert_eq!(
            bad_file_url.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let mut dup_fields = single.clone();
        dup_fields.fields = vec![
            SecretFieldSpec {
                name: "k".into(),
                label: "Key 1".into(),
                optional: false,
            },
            SecretFieldSpec {
                name: "k".into(),
                label: "Key 2".into(),
                optional: false,
            },
        ];
        assert_eq!(
            dup_fields.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let mut too_many = single.clone();
        too_many.fields = (0..=MAX_SECRET_FIELDS)
            .map(|i| SecretFieldSpec {
                name: format!("f{i}"),
                label: format!("Field {i}"),
                optional: false,
            })
            .collect();
        assert_eq!(
            too_many.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        // SecretValues Debug never leaks plaintext and zeroize empties the map.
        let mut vals = SecretValues::new();
        vals.insert("token".into(), "super-secret-value-999".into());
        let res = RpcResult::SecretPrompt(SecretPromptResult::saved("sec-req-01", vals));
        let debug_str = format!("{res:?}");
        assert!(!debug_str.contains("super-secret-value-999"));
        assert!(debug_str.contains("REDACTED"));

        let wire = serde_json::to_string(&res).unwrap();
        assert!(wire.contains("\"secret_prompt\""));
        assert!(wire.contains("\"saved\""));
        let res_rt: RpcResult = serde_json::from_str(&wire).unwrap();
        assert_eq!(res_rt, res);

        // Declined result omits values on the wire.
        let declined = RpcResult::SecretPrompt(SecretPromptResult::declined("sec-req-01"));
        let dec_wire = serde_json::to_string(&declined).unwrap();
        assert!(!dec_wire.contains("values"));
        assert_eq!(
            serde_json::from_str::<RpcResult>(&dec_wire).unwrap(),
            declined
        );

        // CancelSecretPrompt roundtrip + validation.
        let cancel = RpcMethod::CancelSecretPrompt(CancelSecretPromptParams {
            request_id: "sec-req-01".into(),
        });
        let cancel_wire = serde_json::to_string(&cancel).unwrap();
        assert!(cancel_wire.contains("\"cancel_secret_prompt\""));
        assert_eq!(
            serde_json::from_str::<RpcMethod>(&cancel_wire).unwrap(),
            cancel
        );
        assert_eq!(
            CancelSecretPromptParams {
                request_id: "bad id".into(),
            }
            .validate()
            .unwrap_err()
            .code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn session_start_isolated_output_validation_and_backward_compat() {
        // Legacy `/v1` JSON without `isolated_output` / `output_name` decodes cleanly.
        let legacy: SessionStartParams =
            serde_json::from_str(r#"{"reason":"test","apps":["Firefox"]}"#).unwrap();
        assert!(!legacy.wants_isolated_output());
        legacy.validate().unwrap();
        let legacy_wire = serde_json::to_string(&legacy).unwrap();
        assert!(!legacy_wire.contains("isolated_output"));
        assert!(!legacy_wire.contains("output_name"));

        // Explicit `output_name` implies `wants_isolated_output()`.
        let named = SessionStartParams {
            output_name: Some("worker-1".into()),
            ..SessionStartParams::default()
        };
        assert!(named.wants_isolated_output());
        named.validate().unwrap();
        assert_eq!(
            validate_output_name("  AD_worker-2  ").unwrap(),
            "AD_worker-2"
        );

        // Reject unsafe or flag-like output names.
        for bad in [
            "",
            "   ",
            "-flag",
            "_leading",
            "has space",
            "semi;colon",
            "quote\"bad",
            "slash/bad",
            &"a".repeat(MAX_OUTPUT_NAME_CHARS + 1),
        ] {
            assert_eq!(
                validate_output_name(bad).unwrap_err().code,
                ErrorCode::InvalidInput,
                "should reject {bad:?}"
            );
            let p = SessionStartParams {
                output_name: Some(bad.into()),
                ..SessionStartParams::default()
            };
            assert_eq!(p.validate().unwrap_err().code, ErrorCode::InvalidInput);
        }

        // Legacy LeaseInfo / HostStatus JSON without new optional fields decodes cleanly.
        let lease: LeaseInfo = serde_json::from_str(
            r#"{
                "session_id": "s1",
                "owner": "agent",
                "acquired_at": "2027-01-01T00:00:00Z",
                "expires_at": "2027-01-01T00:10:00Z"
            }"#,
        )
        .unwrap();
        assert_eq!(lease.output_name, None);
        assert_eq!(lease.display_index, None);
        let lease_wire = serde_json::to_string(&lease).unwrap();
        assert!(!lease_wire.contains("output_name"));
        assert!(!lease_wire.contains("display_index"));
    }
}
