#![forbid(unsafe_code)]

pub mod fleet;
pub mod keys;
pub mod rpc;
pub mod stream;
pub mod types;

pub const PROTOCOL_VERSION: u32 = 1;

pub use fleet::{
    DEFAULT_CONNECT_TIMEOUT_MS, DEFAULT_HTTPS_CONNECT_TIMEOUT_MS, DEFAULT_REMOTE_PORT, FleetConfig,
    HostEntryStatus, ListenConfig, PeerHostConfig, expand_tilde, is_tailscale_ip, resolve_token,
    validate_bind_ip,
};

pub use keys::{
    KeyCode, KeyCombo, Modifiers, char_to_x11_keysym, parse_key_combo, parse_modifiers,
};
pub use rpc::{
    ActParams, CancelSecretPromptParams, DEFAULT_DRY_RUN_OVERLAY_TTL_MS, DEFAULT_OVERLAY_TTL_MS,
    DEFAULT_QUERY_TARGET_TIMEOUT_MS, DEFAULT_SECRET_FIELD_NAME, ErrorCode, ExcludeWindowsParams,
    FindParams, ListWindowsParams, MAX_ANY_OF_CONDITIONS, MAX_EXCLUDED_WINDOWS,
    MAX_OPEN_FILE_PATH_CHARS, MAX_OPEN_URL_CHARS, MAX_OUTPUT_NAME_CHARS, MAX_OVERLAY_ID_CHARS,
    MAX_OVERLAY_ITEMS, MAX_OVERLAY_LABEL_CHARS, MAX_OVERLAY_TTL_MS, MAX_READ_TEXT_CHARS,
    MAX_SCREENSHOT_MAX_WIDTH, MAX_SECRET_AGENT_ID_CHARS, MAX_SECRET_FIELD_LABEL_CHARS,
    MAX_SECRET_FIELD_NAME_CHARS, MAX_SECRET_FIELDS, MAX_SECRET_LABEL_CHARS,
    MAX_SECRET_PROMPT_TTL_SECS, MAX_SECRET_REASON_CHARS, MAX_SECRET_REQUEST_ID_CHARS,
    MAX_SETTLED_QUIET_MS, MIN_SCREENSHOT_MAX_WIDTH, MIN_SETTLED_QUIET_MS, MenuParams,
    OverlayParams, ReadTextParams, RequestSecretPromptParams, RpcError, RpcMethod, RpcPayload,
    RpcRequest, RpcResponse, RpcResult, ScreenshotParams, SecretFieldSpec, SecretPromptResult,
    SecretPromptStatus, SecretValues, SessionStartParams, SnapshotParams, WaitParams,
    validate_open_file_path, validate_open_url, validate_output_name, validate_wait_condition,
};
pub use stream::{
    DEFAULT_STREAM_FPS, DEFAULT_STREAM_HEARTBEAT_MS, DEFAULT_STREAM_MIN_DELTA, MAX_STREAM_FPS,
    MAX_STREAM_HEARTBEAT_MS, MIN_STREAM_FPS, MIN_STREAM_HEARTBEAT_MS, StreamEvent, StreamFrame,
    StreamParams,
};
pub use types::{
    ActResult, ActionStep, AppInfo, AppMatchRank, BrowserFastLaneConfig, ClickMode,
    DEFAULT_JPEG_MAX_WIDTH, DEFAULT_JPEG_QUALITY, DEFAULT_MOUSE_DEADBAND_PX, DisplayInfo,
    ElementAction, FindMatch, FocusMode, HostStatus, ImageFormat, LeaseInfo, MouseButton,
    MoveWindowPlan, OverlayColor, OverlayItem, OverlayStyle, OverlayTarget, PermissionsStatus,
    Point, PolicyConfig, PolicyMode, PostAction, ReadTextMode, ReadTextResult, Rect, ScreenState,
    ScreenshotResult, ScreenshotTarget, ScrollDirection, Snapshot, SnapshotDiff, SnapshotDiffNode,
    SnapshotRenderOptions, StepOutcome, Target, TextMethod, UiNode, WaitCondition, WindowInfo,
    best_matching_window, display_local_to_global, filter_render_actions, filter_windows_by_app,
    fit_screenshot, fit_screenshot_for, is_input_value_role, parse_overlay_color, plan_move_window,
    rendered_display_name, sanitize_text, screenshot_to_global, truncate_read_text,
    validate_cdp_endpoint, validate_origin_pattern, write_visible_actions,
};
