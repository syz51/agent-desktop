#![forbid(unsafe_code)]

pub mod fleet;
pub mod keys;
pub mod rpc;
pub mod types;

pub const PROTOCOL_VERSION: u32 = 1;

pub use fleet::{
    DEFAULT_CONNECT_TIMEOUT_MS, DEFAULT_REMOTE_PORT, FleetConfig, HostEntryStatus, ListenConfig,
    PeerHostConfig, expand_tilde, is_tailscale_ip, resolve_token, validate_bind_ip,
};

pub use keys::{
    KeyCode, KeyCombo, Modifiers, char_to_x11_keysym, parse_key_combo, parse_modifiers,
};
pub use rpc::{
    ActParams, ErrorCode, FindParams, ListWindowsParams, MAX_OVERLAY_ID_CHARS, MAX_OVERLAY_ITEMS,
    MAX_OVERLAY_LABEL_CHARS, MAX_OVERLAY_TTL_MS, MAX_READ_TEXT_CHARS, MenuParams, OverlayParams,
    ReadTextParams, RpcError, RpcMethod, RpcRequest, RpcResponse, RpcResult, ScreenshotParams,
    SessionStartParams, SnapshotParams, WaitParams,
};
pub use types::{
    ActResult, ActionStep, AppInfo, AppMatchRank, ClickMode, DisplayInfo, ElementAction, FindMatch,
    FocusMode, HostStatus, ImageFormat, LeaseInfo, MouseButton, OverlayColor, OverlayItem,
    OverlayStyle, OverlayTarget, PermissionsStatus, Point, PolicyConfig, PolicyMode, PostAction,
    ReadTextMode, ReadTextResult, Rect, ScreenState, ScreenshotResult, ScreenshotTarget,
    ScrollDirection, Snapshot, SnapshotRenderOptions, StepOutcome, Target, TextMethod, UiNode,
    WaitCondition, WindowInfo, best_matching_window, filter_render_actions, filter_windows_by_app,
    fit_screenshot, is_input_value_role, parse_overlay_color, rendered_display_name, sanitize_text,
    screenshot_to_global, truncate_read_text, write_visible_actions,
};
