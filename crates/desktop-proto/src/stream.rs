use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::rpc::{ErrorCode, RpcError};
use crate::types::{AppInfo, FocusMode, ImageFormat, LeaseInfo, Rect, ScreenshotTarget};

/// Minimum allowed live stream frame rate cap (frames per second).
pub const MIN_STREAM_FPS: u8 = 1;
/// Maximum allowed live stream frame rate cap (frames per second).
pub const MAX_STREAM_FPS: u8 = 10;
/// Default live stream frame rate cap when omitted.
pub const DEFAULT_STREAM_FPS: u8 = 4;
/// Default minimum 8x8 luma delta (0..=255) required to emit a new stream frame.
pub const DEFAULT_STREAM_MIN_DELTA: u8 = 6;
/// Default heartbeat interval in milliseconds when `heartbeat_ms` is omitted.
pub const DEFAULT_STREAM_HEARTBEAT_MS: u64 = 5_000;
/// Minimum non-zero heartbeat interval in milliseconds.
pub const MIN_STREAM_HEARTBEAT_MS: u64 = 50;
/// Maximum allowed heartbeat interval in milliseconds.
pub const MAX_STREAM_HEARTBEAT_MS: u64 = 60_000;

fn default_stream_fps() -> u8 {
    DEFAULT_STREAM_FPS
}

fn default_stream_min_delta() -> u8 {
    DEFAULT_STREAM_MIN_DELTA
}

fn default_true() -> bool {
    true
}

fn default_stream_focus_mode() -> FocusMode {
    FocusMode::Background
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Subscription configuration for a live change-gated screen and UI-event stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamParams {
    /// Target display, window, app, or screen region to stream.
    #[serde(default)]
    pub target: ScreenshotTarget,
    /// Maximum frames per second to emit (`1..=10`).
    #[serde(default = "default_stream_fps")]
    pub max_fps: u8,
    /// Encoded image format (`jpeg` or `png`) when `metadata_only` is `false`.
    #[serde(default)]
    pub format: ImageFormat,
    /// Minimum 8x8 luma visual delta (`0..=255`) required to emit a subsequent frame.
    /// `0` emits frames on every arrival up to `max_fps` even when pixels are unchanged.
    #[serde(default = "default_stream_min_delta")]
    pub min_delta: u8,
    /// Include lightweight UI-state events (`window_changed`, `lease_changed`, `stopped_by_user`).
    #[serde(default = "default_true")]
    pub include_events: bool,
    /// When `true`, emit `frame` events with metadata/hash/delta only and omit `data_base64`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub metadata_only: bool,
    /// Heartbeat interval in milliseconds (`Some(0)` disables heartbeats; `None` defaults to 5000 ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heartbeat_ms: Option<u64>,
    /// Focus behavior for fallback captures (`background` by default so streaming never steals focus).
    #[serde(default = "default_stream_focus_mode")]
    pub focus_mode: FocusMode,
}

impl Default for StreamParams {
    fn default() -> Self {
        Self {
            target: ScreenshotTarget::default(),
            max_fps: DEFAULT_STREAM_FPS,
            format: ImageFormat::Jpeg,
            min_delta: DEFAULT_STREAM_MIN_DELTA,
            include_events: true,
            metadata_only: false,
            heartbeat_ms: None,
            focus_mode: FocusMode::Background,
        }
    }
}

impl StreamParams {
    /// Effective heartbeat interval in milliseconds, or `None` if explicitly disabled (`Some(0)`).
    #[must_use]
    pub fn effective_heartbeat_ms(&self) -> Option<u64> {
        match self.heartbeat_ms {
            Some(0) => None,
            Some(ms) => Some(ms),
            None => Some(DEFAULT_STREAM_HEARTBEAT_MS),
        }
    }

    pub fn validate(&self) -> Result<(), RpcError> {
        if !(MIN_STREAM_FPS..=MAX_STREAM_FPS).contains(&self.max_fps) {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!("max_fps must be between {MIN_STREAM_FPS} and {MAX_STREAM_FPS}"),
                "Pass --fps / max_fps in the range 1..=10.",
            ));
        }
        if let Some(ms) = self.heartbeat_ms
            && ms != 0
            && !(MIN_STREAM_HEARTBEAT_MS..=MAX_STREAM_HEARTBEAT_MS).contains(&ms)
        {
            return Err(RpcError::with_next(
                ErrorCode::InvalidInput,
                format!(
                    "heartbeat_ms must be 0 (disabled) or between {MIN_STREAM_HEARTBEAT_MS} and {MAX_STREAM_HEARTBEAT_MS}"
                ),
                "Omit heartbeat_ms for the 5000 ms default, pass 0 to disable, or choose 50..=60000.",
            ));
        }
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
        Ok(())
    }
}

/// One change-gated frame pushed over a live desktop stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamFrame {
    pub seq: u64,
    pub timestamp: DateTime<Utc>,
    pub width: u32,
    pub height: u32,
    pub display_bounds: Rect,
    pub mime_type: String,
    pub hash: String,
    /// Maximum 8x8 luma delta vs the previous emitted frame (`None` on the first frame or when
    /// comparing by content hash fallback).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visual_delta: Option<u8>,
    /// Encoded image byte length (`0` when `metadata_only` skips encoding).
    pub bytes_len: usize,
    /// Base64-encoded image bytes (`None` when `metadata_only` is `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_base64: Option<String>,
}

/// NDJSON push event emitted by `desktopd` over UDS and HTTP `/v1/stream`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StreamEvent {
    Frame(StreamFrame),
    WindowChanged {
        timestamp: DateTime<Utc>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app: Option<AppInfo>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_bounds: Option<Rect>,
    },
    LeaseChanged {
        timestamp: DateTime<Utc>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_lease: Option<LeaseInfo>,
        reason: String,
    },
    StoppedByUser {
        timestamp: DateTime<Utc>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        reason: String,
    },
    Heartbeat {
        timestamp: DateTime<Utc>,
        active_subscribers: usize,
        frames_emitted: u64,
    },
    Error {
        timestamp: DateTime<Utc>,
        error: RpcError,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_params_defaults_and_validation() {
        let def: StreamParams = serde_json::from_str("{}").unwrap();
        assert_eq!(def.max_fps, DEFAULT_STREAM_FPS);
        assert_eq!(def.format, ImageFormat::Jpeg);
        assert_eq!(def.min_delta, DEFAULT_STREAM_MIN_DELTA);
        assert!(def.include_events);
        assert!(!def.metadata_only);
        assert_eq!(def.focus_mode, FocusMode::Background);
        assert_eq!(
            def.effective_heartbeat_ms(),
            Some(DEFAULT_STREAM_HEARTBEAT_MS)
        );
        assert!(def.validate().is_ok());

        let zero_fps = StreamParams {
            max_fps: 0,
            ..StreamParams::default()
        };
        assert_eq!(
            zero_fps.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let too_fast = StreamParams {
            max_fps: 11,
            ..StreamParams::default()
        };
        assert_eq!(
            too_fast.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let disabled_hb = StreamParams {
            heartbeat_ms: Some(0),
            ..StreamParams::default()
        };
        assert!(disabled_hb.validate().is_ok());
        assert_eq!(disabled_hb.effective_heartbeat_ms(), None);

        let tiny_hb = StreamParams {
            heartbeat_ms: Some(10),
            ..StreamParams::default()
        };
        assert_eq!(
            tiny_hb.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let bad_region = StreamParams {
            target: ScreenshotTarget::Region {
                x: 0.0,
                y: 0.0,
                width: -5.0,
                height: 100.0,
                display: None,
            },
            ..StreamParams::default()
        };
        assert_eq!(
            bad_region.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn stream_event_wire_roundtrip() {
        let now = Utc::now();
        let events = vec![
            StreamEvent::Frame(StreamFrame {
                seq: 1,
                timestamp: now,
                width: 1280,
                height: 800,
                display_bounds: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1280.0,
                    height: 800.0,
                },
                mime_type: "image/jpeg".into(),
                hash: "0123456789abcdef".into(),
                visual_delta: Some(18),
                bytes_len: 1024,
                data_base64: Some("AAAA".into()),
            }),
            StreamEvent::WindowChanged {
                timestamp: now,
                app: Some(AppInfo {
                    name: "Notes".into(),
                    bundle_id: Some("com.apple.Notes".into()),
                    pid: Some(42),
                    path: None,
                    running: true,
                }),
                window_id: Some(101),
                window_title: Some("Ideas".into()),
                window_bounds: Some(Rect {
                    x: 10.0,
                    y: 20.0,
                    width: 800.0,
                    height: 600.0,
                }),
            },
            StreamEvent::LeaseChanged {
                timestamp: now,
                active_lease: None,
                reason: "released".into(),
            },
            StreamEvent::StoppedByUser {
                timestamp: now,
                session_id: Some("sid-1".into()),
                reason: "stopped_by_user".into(),
            },
            StreamEvent::Heartbeat {
                timestamp: now,
                active_subscribers: 2,
                frames_emitted: 7,
            },
            StreamEvent::Error {
                timestamp: now,
                error: RpcError::new(ErrorCode::ScreenLocked, "screen locked"),
            },
        ];

        for ev in events {
            let line = serde_json::to_string(&ev).unwrap();
            assert!(
                !line.contains('\n'),
                "NDJSON line must not contain newlines"
            );
            let back: StreamEvent = serde_json::from_str(&line).unwrap();
            assert_eq!(back, ev);
        }
    }
}
