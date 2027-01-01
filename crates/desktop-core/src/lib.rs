#![forbid(unsafe_code)]

pub mod annotate;
pub mod audit;
pub mod backend;
pub mod browser;
pub mod clock;
pub mod engine;
pub mod frame_ring;
pub mod kill_switch;
pub mod menu;
#[cfg(any(test, feature = "testing"))]
pub mod mock;
pub mod policy;
pub mod ref_store;
pub mod stream_hub;
pub mod tailscale;
pub mod tree;

pub use annotate::{draw_annotations_bgra, draw_annotations_rgba};
pub use audit::AuditLog;
pub use backend::{
    ActionBatchGuard, AnnotateBox, FastFindResult, OccludingOverlay, PlatformBackend, RawFrame,
    RawScreenshot, ResolvedOverlayGeometry, ResolvedOverlayItem, ResolvedRef, SecretPromptCancel,
    SessionOutput, SessionOutputScopeGuard, StepExecInfo, Timestamp, VisualSample, VisualSource,
    current_session_output, enter_session_output_scope,
};
pub use browser::BrowserFastLaneBackend;
pub use clock::{Clock, SystemClock};
pub use engine::{DesktopEngine, EXPLICIT_STOP_COOLDOWN_SECS, MAX_ISOLATED_OUTPUTS};
pub use frame_ring::{
    FrameKey, FrameRing, has_visual_change, max_visual_delta, visual_signature_from_pixels,
};
pub use kill_switch::{DOUBLE_ESC_WINDOW, EscKillSwitch, PauseReason, YieldPause, YieldState};
pub use policy::PolicyStore;
pub use ref_store::{DEFAULT_REF_SNAPSHOT_CAPACITY, SnapshotRefLru};
pub use stream_hub::{
    FrameDecision, FrameGate, LiveFrameSink, LiveStreamHandle, PushedFrame,
    RawScreenshotPushedFrame, StreamHub, StreamSubscription,
};
