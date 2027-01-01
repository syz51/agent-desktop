#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context as _, Result};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use clap::{Parser, Subcommand, ValueEnum};
use desktop::client::{DesktopClient, default_fleet_path, default_socket_path};
use desktop_copilot::{LlmEffort, SandboxMode, StreamTurnOptions};
use desktop_proto::{
    ActParams, ActionStep, DEFAULT_REMOTE_PORT, DEFAULT_STREAM_FPS, DEFAULT_STREAM_MIN_DELTA,
    FindParams, FocusMode, HostEntryStatus, HostStatus, ImageFormat, ListWindowsParams,
    MAX_SCREENSHOT_MAX_WIDTH, MIN_SCREENSHOT_MAX_WIDTH, MenuParams, OverlayItem, OverlayParams,
    OverlayStyle, OverlayTarget, PolicyMode, PostAction, ReadTextMode, ReadTextParams, RpcMethod,
    RpcResult, ScreenshotParams, ScreenshotTarget, SnapshotParams, SnapshotRenderOptions,
    StreamEvent, StreamParams, WaitCondition, WaitParams,
};
use rand::RngExt as _;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "desktop",
    version,
    about = "Fast Rust computer-use CLI and MCP server"
)]
struct Cli {
    /// Target host ("local" or configured Tailscale peer name).
    #[arg(long, global = true)]
    host: Option<String>,
    /// Target explicit session ID (e.g. an active isolated session shown by `desktop status`).
    #[arg(
        long,
        global = true,
        env = "DESKTOP_SESSION_ID",
        value_parser = parse_non_empty_session
    )]
    session: Option<String>,
    /// Override local desktopd Unix socket path.
    #[arg(long, global = true, env = "DESKTOP_SOCKET")]
    socket: Option<PathBuf>,
    /// Override fleet.toml path.
    #[arg(long, global = true, env = "DESKTOP_FLEET")]
    fleet: Option<PathBuf>,
    /// Emit raw JSON output where supported.
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the thin stdio MCP server (14 lean tools).
    Mcp,
    /// List local and configured Tailscale fleet hosts with live status and latency.
    Hosts,
    /// Initialize or inspect Tailscale fleet config and bearer token.
    Fleet {
        #[command(subcommand)]
        action: FleetAction,
    },
    /// Show daemon status, TCC permissions, screen state, and active lease.
    Status,
    /// List active displays and visible windows.
    Windows {
        #[arg(long)]
        app: Option<String>,
    },
    /// Take a compact Accessibility tree snapshot with @eN element refs.
    Snapshot {
        #[arg(long)]
        app: Option<String>,
        #[arg(long)]
        window: Option<u32>,
        #[arg(long)]
        root: Option<String>,
        #[arg(long)]
        max_depth: Option<usize>,
        #[arg(long)]
        max_nodes: Option<usize>,
        #[arg(long, value_enum, default_value = "auto")]
        focus: CliFocusMode,
        /// Include per-element `[x,y wxh]` pixel bounds in compact output.
        #[arg(long, alias = "include-bounds")]
        bounds: bool,
    },
    /// Search UI elements in the Accessibility tree.
    Find {
        query: String,
        #[arg(long)]
        role: Option<String>,
        #[arg(long)]
        app: Option<String>,
        #[arg(long)]
        window: Option<u32>,
        #[arg(long, default_value_t = 25)]
        limit: usize,
    },
    /// Capture a screenshot of a display, window, app, or region.
    Screenshot {
        #[arg(long)]
        display: Option<u32>,
        #[arg(long)]
        window: Option<u32>,
        #[arg(long)]
        app: Option<String>,
        #[arg(long)]
        annotate: bool,
        #[arg(long, value_enum, default_value = "jpeg")]
        format: CliImageFormat,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "auto")]
        focus: CliFocusMode,
        /// Optional maximum output width in pixels (0 = full native resolution, 64..=8192 = cap width; omit for 1280px JPEG default).
        #[arg(long, value_parser = parse_screenshot_max_width)]
        max_width: Option<u32>,
    },
    /// Stream live change-gated screen frames and UI events as NDJSON (or write frames to --out-dir).
    Stream {
        /// Target spec: `display`, `display:<index>`, `window:<id>`, `app:<name>`, or `region:<x,y,w,h>`.
        #[arg(long, value_parser = parse_stream_target, conflicts_with_all = ["display", "window", "app"])]
        target: Option<ScreenshotTarget>,
        /// Shorthand display index to stream.
        #[arg(long, conflicts_with_all = ["target", "window", "app"])]
        display: Option<u32>,
        /// Shorthand window ID to stream.
        #[arg(long, conflicts_with_all = ["target", "display", "app"])]
        window: Option<u32>,
        /// Shorthand app name or bundle ID to stream.
        #[arg(long, conflicts_with_all = ["target", "display", "window"])]
        app: Option<String>,
        /// Maximum frames per second to emit (1..=10).
        #[arg(long, default_value_t = DEFAULT_STREAM_FPS, value_parser = clap::value_parser!(u8).range(1..=10))]
        fps: u8,
        /// Encoded frame image format.
        #[arg(long, value_enum, default_value = "jpeg")]
        format: CliImageFormat,
        /// Minimum 8x8 luma visual delta (0..=255) required to emit a new frame.
        #[arg(long, default_value_t = DEFAULT_STREAM_MIN_DELTA)]
        min_delta: u8,
        /// Write decoded frame images into this directory (`frame-000001.jpg`/`.png`) while printing metadata NDJSON to stdout.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Emit frame metadata only without base64 image payloads.
        #[arg(long)]
        metadata_only: bool,
        /// Suppress UI state events (`window_changed`, `lease_changed`, `stopped_by_user`).
        #[arg(long)]
        no_events: bool,
        /// Heartbeat interval in milliseconds (0 disables heartbeats; default 5000 ms).
        #[arg(long)]
        heartbeat_ms: Option<u64>,
        /// Stop cleanly after emitting this many events.
        #[arg(long)]
        max_events: Option<usize>,
    },
    /// Execute one or more UI action steps from a JSON array (click, set_text, key, open_app, open_url, ...).
    Act {
        /// JSON array of ActionStep objects (e.g. '[{"op":"open_url","url":"https://example.com"}]').
        steps_json: String,
        #[arg(long, value_enum, default_value = "none")]
        after: CliPostAction,
        #[arg(long, value_enum, default_value = "auto")]
        focus: CliFocusMode,
        /// Release the control lease after the batch completes.
        #[arg(long)]
        release_after: bool,
        /// Preview planned steps with numbered live on-screen overlays without mutating desktop state.
        #[arg(long)]
        dry_run: bool,
    },
    /// Read text from an element ref, selection, or clipboard.
    ReadText {
        #[arg(long = "ref")]
        ref_id: Option<String>,
        #[arg(long, value_enum, default_value = "value")]
        mode: CliReadTextMode,
    },
    /// Invoke a native application menu-bar item by path (e.g. `desktop menu Notes File "New Note"`).
    Menu {
        app: String,
        #[arg(required = true)]
        path: Vec<String>,
    },
    /// Wait for a UI condition (element exists/gone, focused app, window title, or visual change).
    Wait {
        /// Maximum time to wait in milliseconds (1..=15000).
        #[arg(long, global = true, default_value_t = 5000)]
        timeout_ms: u64,
        /// Optional post-wait observation to capture in the same RPC once matched.
        #[arg(long, global = true, value_enum, default_value = "none")]
        after: CliPostAction,
        #[command(subcommand)]
        condition: WaitAction,
    },
    /// Show or clear live Guide Mode click-through screen overlays.
    Overlay {
        /// Clear existing overlays (use alone to clear all, or with items to replace).
        #[arg(long)]
        clear: bool,
        /// JSON array of OverlayItem objects (for multiple overlays in one call).
        #[arg(long, conflicts_with_all = ["ref_id", "rect", "point"])]
        items_json: Option<String>,
        /// Optional stable ID for a single overlay item.
        #[arg(long)]
        id: Option<String>,
        /// Target an Accessibility @eN ref (resolved to live screen bounds).
        #[arg(long = "ref", conflicts_with_all = ["rect", "point"])]
        ref_id: Option<String>,
        /// Target a rectangle in global display points: `x,y,width,height`.
        #[arg(
            long,
            allow_hyphen_values = true,
            value_parser = parse_region_arg,
            conflicts_with_all = ["ref_id", "point"]
        )]
        rect: Option<(f64, f64, f64, f64)>,
        /// Target a point in global display points: `x,y`.
        #[arg(
            long,
            allow_hyphen_values = true,
            value_parser = parse_point_arg,
            conflicts_with_all = ["ref_id", "rect"]
        )]
        point: Option<(f64, f64)>,
        /// Visual style for the single overlay item.
        #[arg(long, value_enum, default_value = "box")]
        style: CliOverlayStyle,
        /// Optional text label or callout caption.
        #[arg(long)]
        label: Option<String>,
        /// Named color (red, blue, green, amber, ...) or hex (#RRGGBB).
        #[arg(long)]
        color: Option<String>,
        /// Auto-expire after this many milliseconds (1..=300000; default 15000 unless --sticky).
        #[arg(long)]
        ttl_ms: Option<u64>,
        /// Keep the overlay visible until explicitly cleared or dismissed (cannot combine with --ttl-ms).
        #[arg(long, conflicts_with = "ttl_ms")]
        sticky: bool,
        /// Show a small non-activating close button so the user can dismiss the overlay.
        #[arg(long)]
        dismissible: bool,
    },
    /// Release an active desktop control session lease without triggering a stop cooldown.
    #[command(alias = "session-end")]
    Release,
    /// Immediately stop any active desktop control session.
    Stop,
    /// Resume a yield-paused desktop control session without re-acquiring the lease.
    Resume,
    /// Show or update opt-in policy mode.
    Policy {
        #[command(subcommand)]
        action: Option<PolicyAction>,
    },
    /// Ask macOS to register AgentDesktop.app in Accessibility & Screen Recording lists.
    Grant,
    /// Diagnose daemon connectivity, permissions, lock state, and AgentDesktop.app signing.
    Doctor,
    /// Benchmark end-to-end latency for status, windows, snapshot, screenshot, and find.
    Bench {
        /// Number of timed iterations per operation.
        #[arg(long, default_value_t = 10)]
        iterations: usize,
        /// Optional app filter for snapshot/find benchmarks.
        #[arg(long)]
        app: Option<String>,
    },
    /// Profile read-only MCP token & byte overhead across schema, discovery, perception, and action stages.
    Profile {
        /// Optional app filter for list_windows, snapshot, and find profiling.
        #[arg(long)]
        app: Option<String>,
        /// Optional query string for the find stage (default: "New").
        #[arg(long)]
        query: Option<String>,
        /// Also capture a background annotated screenshot to include screenshot metadata & image KB.
        #[arg(long)]
        screenshot: bool,
    },
    /// Tier 2 always-on OS Copilot (ask, native macOS HUD, start/stop/restart, desk state, reset, and tiered memory).
    Copilot {
        /// Override copilot memory root directory (`~/.config/agent-desktop/copilot`).
        #[arg(long, global = true, env = "DESKTOP_COPILOT_DIR")]
        memory_dir: Option<PathBuf>,
        #[command(subcommand)]
        action: CopilotSubcommand,
    },
    /// Standalone system-wide speech-to-text dictation (records locally via SenseVoice + Silero VAD
    /// and inserts recognized text directly at the focused cursor without touching Copilot HUD),
    /// plus local dictation history & clipboard recovery (`history`, `copy`, `clear`).
    Dictate {
        /// Optional dictation history / recovery subcommand (`history`, `copy`, `clear`).
        #[command(subcommand)]
        action: Option<DictateSubcommand>,
        /// Print standalone dictation config, history summary, and local STT model readiness without recording.
        #[arg(long)]
        status: bool,
        /// Transcribe speech and print it to stdout without pasting/typing or saving to history.
        #[arg(long)]
        dry_run: bool,
        /// Recording duration in seconds for one-shot CLI capture (`1..=60`, default `5`).
        #[arg(long = "duration")]
        duration_secs: Option<u64>,
        /// Override cursor insertion strategy (`paste` or `type`).
        #[arg(long, value_enum)]
        method: Option<CliDictationMethod>,
        /// Leave the dictated text on the clipboard instead of restoring the previous clipboard.
        #[arg(long)]
        no_restore_clipboard: bool,
        /// Append a single trailing space after non-empty inserted text.
        #[arg(long)]
        trailing_space: bool,
        /// Override local STT ONNX models directory (`~/.local/share/agent-desktop/models`).
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Override copilot config directory (`~/.config/agent-desktop/copilot`).
        #[arg(long, global = true, env = "DESKTOP_COPILOT_DIR")]
        memory_dir: Option<PathBuf>,
        /// Override standalone dictation history JSONL path (`~/.local/state/agent-desktop/dictation-history.jsonl`).
        #[arg(
            long,
            global = true,
            env = "DESKTOP_DICTATION_HISTORY_PATH",
            value_parser = parse_non_empty_path
        )]
        history_path: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum DictateSubcommand {
    /// List recent persisted standalone dictations (newest first).
    #[command(alias = "list", alias = "ls")]
    History {
        /// Maximum number of recent entries to display (`1..=500`, default `20`).
        #[arg(
            long,
            default_value_t = 20,
            value_parser = clap::value_parser!(u16).range(1..=500)
        )]
        limit: u16,
        /// Optional case-insensitive substring filter across text, app, bundle ID, or window title.
        #[arg(long, short = 'q', alias = "query")]
        search: Option<String>,
        /// Print full untruncated text instead of compact single-line previews.
        #[arg(long)]
        full: bool,
    },
    /// Copy the most recent dictation (or a specific entry `#ID`) to the system clipboard.
    #[command(alias = "last")]
    Copy {
        /// Optional entry ID from `desktop dictate history` (omit to copy the most recent entry).
        id: Option<u64>,
        /// Print the raw text to stdout instead of writing to the system clipboard.
        #[arg(long, alias = "print")]
        stdout: bool,
    },
    /// Clear all persisted standalone dictation history entries.
    Clear,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDictationMethod {
    Paste,
    Type,
}

impl From<CliDictationMethod> for desktop_copilot::DictationInsertMethod {
    fn from(v: CliDictationMethod) -> Self {
        match v {
            CliDictationMethod::Paste => Self::Paste,
            CliDictationMethod::Type => Self::Type,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSandboxMode {
    Auto,
    Review,
    Bypass,
}

impl From<CliSandboxMode> for SandboxMode {
    fn from(value: CliSandboxMode) -> Self {
        match value {
            CliSandboxMode::Auto => Self::Auto,
            CliSandboxMode::Review => Self::Review,
            CliSandboxMode::Bypass => Self::Bypass,
        }
    }
}

#[derive(Debug, Subcommand)]
enum CopilotSubcommand {
    /// Run a single Copilot turn through the official `agy acp --stdio` session.
    Ask {
        /// Natural-language instruction or question for the Copilot.
        prompt: String,
        /// Gemini model slug (e.g. `gemini-4-hydrogen`, `gemini-helium`, `gemini-4-carbon`, `gemini-4-neon`).
        #[arg(long)]
        model: Option<String>,
        /// Reasoning effort tier (`low`, `medium`, `high`).
        #[arg(long, value_enum)]
        effort: Option<CliEffort>,
        /// Override path to the official `agy` CLI binary.
        #[arg(long)]
        agy_bin: Option<PathBuf>,
        /// Override working directory for the `agy` session.
        #[arg(long)]
        cwd: Option<PathBuf>,
        /// Host-local sandbox policy (`auto`, `review`, or `bypass`).
        #[arg(long, value_enum)]
        sandbox_mode: Option<CliSandboxMode>,
        /// Legacy alias for `--sandbox-mode bypass` (passes `--dangerously-skip-permissions` to
        /// `agy`, disabling the OS terminal sandbox; never use with `GEMINI_API_KEY`/BYOK).
        #[arg(long)]
        unsafe_skip_permissions: bool,
        /// Per-turn timeout in milliseconds (default: 300000).
        #[arg(long)]
        timeout_ms: Option<u64>,
        /// Skip focused-window context inspection via `desktopd`.
        #[arg(long)]
        no_visual: bool,
    },
    /// Launch the native macOS Menu-Bar + Global Hotkey Floating Copilot HUD.
    Hud {
        /// Global toggle hotkey combo (default on macOS: Option+Space, e.g. `alt+space`, `option+space`, `cmd+shift+space`).
        #[arg(long)]
        hotkey: Option<String>,
        /// Initial Gemini model slug (e.g. `gemini-4-hydrogen`, `gemini-helium`, `gemini-4-carbon`, `gemini-4-neon`).
        #[arg(long)]
        model: Option<String>,
        /// Default reasoning effort tier (`low`, `medium`, `high`).
        #[arg(long, value_enum)]
        effort: Option<CliEffort>,
        /// Override path to the official `agy` CLI binary.
        #[arg(long)]
        agy_bin: Option<PathBuf>,
        /// Override working directory for the warm `agy` session.
        #[arg(long)]
        cwd: Option<PathBuf>,
        /// Host-local sandbox policy (`auto`, `review`, or `bypass`).
        #[arg(long, value_enum)]
        sandbox_mode: Option<CliSandboxMode>,
        /// Legacy alias for `--sandbox-mode bypass` (passes `--dangerously-skip-permissions` to
        /// `agy`, disabling the OS terminal sandbox; never use with `GEMINI_API_KEY`/BYOK).
        #[arg(long)]
        unsafe_skip_permissions: bool,
    },
    /// Start the macOS Copilot HUD LaunchAgent (`com.syz.agent-desktop-copilot`).
    Start,
    /// Stop (boot out) the macOS Copilot HUD LaunchAgent without removing its plist.
    Stop,
    /// Restart the macOS Copilot HUD LaunchAgent (`kickstart -k`, or bootstrap if unloaded).
    Restart,
    /// Inspect persistent DeskState (tracked threads, recent actions, model, and resolved binaries).
    State,
    /// Clear ephemeral copilot context and transient DeskState pointers.
    Reset,
    /// Soft-reload the running Copilot HUD session (recycles `agy acp`, MCPs, `copilot.toml`,
    /// and `profile.md` while preserving tracked threads), or hard-restart with `--restart`.
    Reload {
        /// Hard-restart the Copilot HUD process instead of a soft session reload.
        #[arg(long)]
        restart: bool,
    },
    /// Run the built-in stdio MCP server (`notify`, `reminder`, `history_search`, `threads`,
    /// `fleet_status`, `allowlist`) injected into Copilot's warm `agy acp` session.
    Mcp {
        /// Optional override for the running HUD's local control socket.
        #[arg(long)]
        control_socket: Option<PathBuf>,
    },
    /// Send a non-blocking macOS/OS notification and update the HUD unread badge/optional toast.
    Notify {
        /// Short notification title (sanitized, required non-empty).
        #[arg(long)]
        title: String,
        /// Notification message body (sanitized, required non-empty).
        #[arg(long)]
        body: String,
        /// Optional subtitle (sanitized).
        #[arg(long)]
        subtitle: Option<String>,
        /// Play the default macOS notification chime (`Glass`).
        #[arg(long)]
        sound: bool,
        /// Also show a brief non-activating HUD toast banner if the HUD daemon is running.
        #[arg(long)]
        toast: bool,
        /// Do not increment the HUD menu-bar unread badge.
        #[arg(long)]
        no_badge: bool,
    },
    /// Manage daemon-backed non-blocking reminders and scheduled Copilot follow-up turns.
    Reminder {
        #[command(subcommand)]
        action: CopilotReminderSubcommand,
    },
    /// Inspect, watch (notify/wake on settle), pin/unpin, archive, or prune tracked T3 threads.
    Threads {
        #[command(subcommand)]
        action: CopilotThreadsSubcommand,
    },
    /// Inspect, update, or search Tiered Copilot Memory (`profile.md`, playbooks, SQLite FTS5 history).
    Memory {
        #[command(subcommand)]
        action: CopilotMemorySubcommand,
    },
    /// Provision, inspect, and test local voice input (SenseVoice STT) and talk-back (OmniVoice TTS).
    Voice {
        #[command(subcommand)]
        action: CopilotVoiceSubcommand,
    },
    /// Run the always-on Tailscale Fleet Copilot Hub HTTP + NDJSON server (`hub.db`).
    Hub {
        /// Bind address (`"tailscale"` or an explicit Tailscale/loopback IP).
        #[arg(long)]
        bind: Option<String>,
        /// TCP port (default: 9488).
        #[arg(long)]
        port: Option<u16>,
        /// Explicit SQLite path for `hub.db`.
        #[arg(long)]
        db: Option<PathBuf>,
        /// Path to a `0600` file containing the bearer token.
        #[arg(long)]
        token_file: Option<String>,
        /// Allow binding a non-Tailscale/non-loopback IP address (opt-in only).
        #[arg(long)]
        allow_non_tailscale: bool,
        /// Disable `tailscale whois` peer check (keeps bearer token auth).
        #[arg(long)]
        no_require_tailscale: bool,
    },
    /// Inspect, initialize, or manually trigger Fleet Copilot Hub synchronization (`status` / `sync` / `init`).
    Fleet {
        #[command(subcommand)]
        action: CopilotFleetSubcommand,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CopilotHubRoleArg {
    Hub,
    Spoke,
    Standalone,
}

impl From<CopilotHubRoleArg> for desktop_copilot::HubRole {
    fn from(value: CopilotHubRoleArg) -> Self {
        match value {
            CopilotHubRoleArg::Hub => Self::Hub,
            CopilotHubRoleArg::Spoke => Self::Spoke,
            CopilotHubRoleArg::Standalone => Self::Standalone,
        }
    }
}

#[derive(Debug, Subcommand)]
enum CopilotFleetSubcommand {
    /// Show Fleet Copilot role, config layers, sync cursor, outbox depth, and live Hub/peer presence.
    Status,
    /// Run a single deterministic spoke-to-hub push/pull sync pass now.
    Sync,
    /// Initialize Fleet Copilot config and safely split any legacy `copilot.toml` into
    /// `copilot.shared.toml` + `copilot.local.toml`.
    Init {
        /// Fleet participation role (`hub`, `spoke`, or `standalone`; defaults to `spoke` when `--hub-url` is provided).
        #[arg(long, value_enum)]
        role: Option<CopilotHubRoleArg>,
        /// Hub base URL (`http://...` or `https://...`) for `--role spoke`.
        #[arg(long)]
        hub_url: Option<String>,
        /// Canonical fleet host alias for this machine (cannot be `"active"` or `"local"`).
        #[arg(long)]
        host_alias: Option<String>,
        /// Path to a `0600` bearer token file.
        #[arg(long)]
        token_file: Option<String>,
        /// Bind address for `--role hub` (`"tailscale"` or an IP address).
        #[arg(long)]
        bind: Option<String>,
        /// TCP port for `--role hub` (default: 9488).
        #[arg(long)]
        port: Option<u16>,
        /// Disable `tailscale whois` peer check in `[hub]` (keeps bearer token auth; useful for local testing).
        #[arg(long)]
        no_require_tailscale: bool,
        /// Print planned `copilot.shared.toml` and `copilot.local.toml` without modifying disk.
        #[arg(long)]
        dry_run: bool,
        /// Allow overwriting conflicting existing `[hub]` settings or re-splitting an existing config.
        #[arg(long)]
        force: bool,
    },
}

#[derive(Debug, Subcommand)]
enum CopilotVoiceSubcommand {
    /// Provision and verify local OmniVoice 4-bit MLX TTS and SenseVoice INT8 + Silero VAD STT models.
    Setup {
        /// Check local runtimes/directories without downloading or loading model weights.
        #[arg(long)]
        skip_model_download: bool,
        /// Inspect local runtimes, persistent TTS venv, and models without creating or modifying files.
        #[arg(long)]
        check_only: bool,
        /// Force recreating and reinstalling the persistent OmniVoice `tts-venv`.
        #[arg(long, conflicts_with_all = ["check_only", "skip_model_download", "stt_only"])]
        force: bool,
        /// Only provision/verify local STT (SenseVoice INT8 + Silero VAD ONNX models).
        #[arg(long, conflicts_with = "tts_only")]
        stt_only: bool,
        /// Only provision/verify local TTS (OmniVoice 4-bit MLX runtime and voice refs).
        #[arg(long, conflicts_with = "stt_only")]
        tts_only: bool,
        /// Override local STT ONNX models directory (`~/.local/share/agent-desktop/models`).
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// Test local voice pipelines: TTS synthesis (`--tts-text`), deterministic WAV STT (`--wav`), or live mic STT (`--mic`).
    Test {
        /// Text to synthesize through the full OmniVoice TTS pipeline.
        #[arg(long, conflicts_with_all = ["wav", "mic"])]
        tts_text: Option<String>,
        /// Path to a WAV file to transcribe through the SenseVoice + Silero VAD pipeline.
        #[arg(long, conflicts_with_all = ["tts_text", "mic"])]
        wav: Option<PathBuf>,
        /// Capture live audio from the default macOS microphone and transcribe via SenseVoice.
        #[arg(long, conflicts_with_all = ["tts_text", "wav"])]
        mic: bool,
        /// Capture duration in seconds for `--mic` mode (`1..=60`, default `5`).
        #[arg(long = "duration")]
        duration_secs: Option<u64>,
        /// Override local STT ONNX models directory for `--wav` or `--mic`.
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Override OmniVoice diffusion inference steps (`1..=32`, default from `copilot.toml` or `8`).
        #[arg(long)]
        steps: Option<u32>,
        /// Disable language-aware digit/version/percentage normalization for this TTS test run.
        #[arg(long)]
        no_normalize_digits: bool,
        /// Skip speaker playback (useful for headless checks or `--out-wav` capture).
        #[arg(long)]
        no_audio: bool,
        /// Optional path to write the synthesized 24 kHz mono 16-bit WAV file.
        #[arg(long)]
        out_wav: Option<PathBuf>,
    },
    /// Show current local TTS & STT configuration, compiled features, and model readiness.
    Status,
    /// Immediately stop/cancel active TTS playback on the running Copilot HUD without muting.
    Stop,
}

#[derive(Debug, Subcommand)]
enum CopilotReminderSubcommand {
    /// Schedule a non-blocking daemon-backed reminder (using `--in-seconds` or `--at`).
    Add {
        /// Short reminder title.
        #[arg(long)]
        title: String,
        /// Detailed reminder message (defaults to title).
        #[arg(long)]
        message: Option<String>,
        /// Delay in seconds from now (1..=31536000).
        #[arg(long, conflicts_with = "at")]
        in_seconds: Option<i64>,
        /// Absolute RFC3339 timestamp (e.g. `2026-12-23T18:00:00Z`).
        #[arg(long, conflicts_with = "in_seconds")]
        at: Option<String>,
        /// Optional follow-up prompt run automatically by Copilot in the HUD daemon when due.
        #[arg(long)]
        wake_prompt: Option<String>,
    },
    /// List pending (or all) reminders stored in `history.db`.
    List {
        /// Include already fired and cancelled reminders.
        #[arg(long)]
        all: bool,
        /// Maximum number of reminders to return.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Cancel a pending reminder by numeric ID.
    Cancel {
        /// Reminder ID to cancel.
        id: i64,
    },
}

#[derive(Debug, Subcommand)]
enum CopilotThreadsSubcommand {
    /// List tracked T3 threads in `desk_state.json`.
    List {
        /// Include archived threads.
        #[arg(long)]
        all: bool,
    },
    /// Register/watch a T3 thread with settle notification and optional Copilot wakeup.
    Watch {
        /// T3 thread ID (e.g. `mcp:<uuid>` or `<uuid>`).
        thread_id: String,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        topic: Option<String>,
        #[arg(long)]
        status: Option<String>,
        /// Disable automatic settle notification for this thread.
        #[arg(long)]
        no_notify: bool,
        /// Optional follow-up prompt sent to Copilot automatically when the thread settles or needs input.
        #[arg(long)]
        wake_prompt: Option<String>,
    },
    /// Pin a tracked thread so pruning never archives or removes it.
    Pin { thread_id: String },
    /// Unpin a tracked thread.
    Unpin { thread_id: String },
    /// Archive a tracked thread (hides it from Turn 1 context and stops polling).
    Archive { thread_id: String },
    /// Unarchive a previously archived tracked thread.
    Unarchive { thread_id: String },
    /// Archive (or remove with `--remove`) stale non-pinned terminal threads from `desk_state.json`.
    Prune {
        /// Only prune settled threads older than this many hours (default: prune all non-pinned settled threads).
        #[arg(long)]
        max_age_hours: Option<u64>,
        /// Permanently delete archived non-pinned threads from `desk_state.json`.
        #[arg(long)]
        remove: bool,
    },
}

#[derive(Debug, Subcommand)]
enum CopilotMemorySubcommand {
    /// Print `profile.md` and available lazy playbooks.
    Show,
    /// Append a standing user rule to `profile.md` and print the unified diff.
    AddRule {
        /// Standing preference or operating rule to append.
        rule: String,
    },
    /// List available lazy playbooks in `playbooks/`.
    Playbooks,
    /// Search SQLite FTS5 episodic history on demand.
    Search {
        /// Full-text search query.
        query: String,
        /// Optional case-insensitive app filter.
        #[arg(long)]
        app: Option<String>,
        /// Maximum number of ranked results to return.
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Inspect persisted background events (`history.db` `events` table).
    Events {
        /// Optional case-insensitive event kind filter (e.g. `t3_thread_status`).
        #[arg(long)]
        kind: Option<String>,
        /// Optional tracked thread ID filter.
        #[arg(long)]
        thread_id: Option<String>,
        /// Maximum number of recent events to return.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Show recent episodic history in compact 1-line-per-episode format.
    Recent {
        /// Return only episodes with ID strictly greater than this value (>= 0).
        #[arg(long, allow_hyphen_values = true)]
        since_id: Option<i64>,
        /// Maximum number of recent episodes to return (1..=200).
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEffort {
    Low,
    Medium,
    High,
}

impl From<CliEffort> for LlmEffort {
    fn from(v: CliEffort) -> Self {
        match v {
            CliEffort::Low => Self::Low,
            CliEffort::Medium => Self::Medium,
            CliEffort::High => Self::High,
        }
    }
}

#[derive(Debug, Subcommand)]
enum WaitAction {
    /// Wait until an Accessibility element matching query (and optional role/app) appears.
    Exists {
        query: String,
        #[arg(long)]
        role: Option<String>,
        #[arg(long)]
        app: Option<String>,
    },
    /// Wait until a referenced element or query match disappears.
    Gone {
        #[arg(
            long = "ref",
            required_unless_present = "query",
            conflicts_with_all = ["query", "app"]
        )]
        ref_id: Option<String>,
        #[arg(long, required_unless_present = "ref_id", conflicts_with = "ref_id")]
        query: Option<String>,
        #[arg(long, conflicts_with = "ref_id")]
        app: Option<String>,
    },
    /// Wait until the specified app becomes frontmost/focused.
    FocusedApp { app: String },
    /// Wait until any window title (optionally filtered by app) contains the given text.
    #[command(alias = "window-title-contains")]
    WindowTitle {
        text: String,
        #[arg(long)]
        app: Option<String>,
    },
    /// Wait until a window title changes (from an optional baseline title).
    TitleChanged {
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        app: Option<String>,
        #[arg(long)]
        window_id: Option<u32>,
    },
    /// Wait until the window's AX tree stays structurally stable for `quiet_ms`.
    Settled {
        #[arg(long, default_value_t = 300)]
        quiet_ms: u64,
        #[arg(long)]
        app: Option<String>,
        #[arg(long)]
        window_id: Option<u32>,
    },
    /// Wait until any of the JSON-encoded conditions matches first.
    AnyOf {
        /// JSON array of WaitCondition objects.
        #[arg(value_parser = parse_wait_conditions_json)]
        conditions: WaitConditionsArg,
    },
    /// Wait until a display, window, app, or screen region visually changes.
    VisualChange {
        #[arg(long, conflicts_with_all = ["window", "app"])]
        display: Option<u32>,
        #[arg(long, conflicts_with_all = ["display", "app", "region"])]
        window: Option<u32>,
        #[arg(long, conflicts_with_all = ["display", "window", "region"])]
        app: Option<String>,
        /// Capture region as `x,y,width,height` in display points.
        #[arg(
            long,
            allow_hyphen_values = true,
            value_parser = parse_region_arg,
            conflicts_with_all = ["window", "app"]
        )]
        region: Option<(f64, f64, f64, f64)>,
    },
}

fn parse_non_empty_session(raw: &str) -> std::result::Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--session cannot be empty".to_string());
    }
    Ok(trimmed.to_string())
}

fn parse_non_empty_path(raw: &str) -> std::result::Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("path must not be empty or whitespace".to_string());
    }
    Ok(PathBuf::from(trimmed))
}

fn parse_screenshot_max_width(raw: &str) -> std::result::Result<u32, String> {
    let value: u32 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid --max-width {raw:?}; expected an integer"))?;
    if value != 0 && !(MIN_SCREENSHOT_MAX_WIDTH..=MAX_SCREENSHOT_MAX_WIDTH).contains(&value) {
        return Err(format!(
            "--max-width must be 0 (native) or between {MIN_SCREENSHOT_MAX_WIDTH} and {MAX_SCREENSHOT_MAX_WIDTH}"
        ));
    }
    Ok(value)
}

fn parse_stream_target(raw: &str) -> std::result::Result<ScreenshotTarget, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("display") {
        return Ok(ScreenshotTarget::Display { index: None });
    }
    if let Some((kind, value)) = trimmed.split_once(':') {
        let kind_lc = kind.trim().to_ascii_lowercase();
        let val = value.trim();
        match kind_lc.as_str() {
            "display" => {
                if val.is_empty() {
                    return Ok(ScreenshotTarget::Display { index: None });
                }
                let index: u32 = val
                    .parse()
                    .map_err(|_| format!("invalid display index {val:?}"))?;
                Ok(ScreenshotTarget::Display { index: Some(index) })
            }
            "window" => {
                let num = val
                    .strip_prefix('w')
                    .or_else(|| val.strip_prefix('W'))
                    .unwrap_or(val);
                let window_id: u32 = num
                    .parse()
                    .map_err(|_| format!("invalid window ID {val:?}"))?;
                Ok(ScreenshotTarget::Window { window_id })
            }
            "app" => {
                if val.is_empty() {
                    return Err("app target requires a non-empty app name or bundle ID".into());
                }
                Ok(ScreenshotTarget::App {
                    app: val.to_string(),
                })
            }
            "region" => {
                let (x, y, width, height) = parse_region_arg(val)?;
                Ok(ScreenshotTarget::Region {
                    x,
                    y,
                    width,
                    height,
                    display: None,
                })
            }
            _ => Err(format!(
                "unknown target kind {kind:?}; expected display, display:<index>, window:<id>, app:<name>, or region:<x,y,w,h>"
            )),
        }
    } else {
        Err(format!(
            "invalid target {trimmed:?}; expected display, display:<index>, window:<id>, app:<name>, or region:<x,y,w,h>"
        ))
    }
}

fn parse_region_arg(raw: &str) -> std::result::Result<(f64, f64, f64, f64), String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err("region must be four comma-separated numbers: x,y,width,height".into());
    }
    let x: f64 = parts[0]
        .parse()
        .map_err(|_| format!("invalid region x {:?}", parts[0]))?;
    let y: f64 = parts[1]
        .parse()
        .map_err(|_| format!("invalid region y {:?}", parts[1]))?;
    let width: f64 = parts[2]
        .parse()
        .map_err(|_| format!("invalid region width {:?}", parts[2]))?;
    let height: f64 = parts[3]
        .parse()
        .map_err(|_| format!("invalid region height {:?}", parts[3]))?;
    if !x.is_finite()
        || !y.is_finite()
        || !width.is_finite()
        || !height.is_finite()
        || width <= 0.0
        || height <= 0.0
    {
        return Err("region requires finite x,y and positive width,height".into());
    }
    Ok((x, y, width, height))
}

fn parse_point_arg(raw: &str) -> std::result::Result<(f64, f64), String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 2 {
        return Err("point must be two comma-separated numbers: x,y".into());
    }
    let x: f64 = parts[0]
        .parse()
        .map_err(|_| format!("invalid point x {:?}", parts[0]))?;
    let y: f64 = parts[1]
        .parse()
        .map_err(|_| format!("invalid point y {:?}", parts[1]))?;
    if !x.is_finite() || !y.is_finite() {
        return Err("point requires finite x,y coordinates".into());
    }
    Ok((x, y))
}

#[derive(Debug, Clone)]
struct WaitConditionsArg(Vec<WaitCondition>);

fn parse_wait_conditions_json(raw: &str) -> std::result::Result<WaitConditionsArg, String> {
    serde_json::from_str::<Vec<WaitCondition>>(raw)
        .map(WaitConditionsArg)
        .map_err(|err| format!("invalid wait conditions JSON array: {err}"))
}

impl From<WaitAction> for WaitCondition {
    fn from(action: WaitAction) -> Self {
        match action {
            WaitAction::Exists { query, role, app } => Self::Exists { query, role, app },
            WaitAction::Gone { ref_id, query, app } => Self::Gone { ref_id, query, app },
            WaitAction::FocusedApp { app } => Self::FocusedApp { app },
            WaitAction::WindowTitle { text, app } => Self::WindowTitleContains { text, app },
            WaitAction::TitleChanged {
                from,
                app,
                window_id,
            } => Self::TitleChanged {
                from,
                app,
                window_id,
            },
            WaitAction::Settled {
                quiet_ms,
                app,
                window_id,
            } => Self::Settled {
                quiet_ms,
                app,
                window_id,
            },
            WaitAction::AnyOf { conditions } => Self::AnyOf {
                conditions: conditions.0,
            },
            WaitAction::VisualChange {
                display,
                window,
                app,
                region,
            } => {
                let target = if let Some(window_id) = window {
                    ScreenshotTarget::Window { window_id }
                } else if let Some(app) = app {
                    ScreenshotTarget::App { app }
                } else if let Some((x, y, width, height)) = region {
                    ScreenshotTarget::Region {
                        x,
                        y,
                        width,
                        height,
                        display,
                    }
                } else {
                    ScreenshotTarget::Display { index: display }
                };
                Self::VisualChange { target }
            }
        }
    }
}

#[derive(Debug, Subcommand)]
enum FleetAction {
    /// Generate a 0600 bearer token and starter Tailscale fleet.toml on this machine.
    Init {
        #[arg(long, default_value_t = DEFAULT_REMOTE_PORT)]
        port: u16,
        #[arg(long)]
        force: bool,
    },
}

#[derive(Debug, Subcommand)]
enum PolicyAction {
    Show,
    SetMode {
        #[arg(value_enum)]
        mode: CliPolicyMode,
    },
    /// Enable, disable, or inspect the opt-in Chromium CDP browser fast lane in policy.toml.
    Browser {
        /// Enable the Chromium CDP fast lane (`[browser].enabled = true`).
        #[arg(long, conflicts_with = "disable")]
        enable: bool,
        /// Disable the Chromium CDP fast lane (`[browser].enabled = false`).
        #[arg(long, conflicts_with = "enable")]
        disable: bool,
        /// Toggle CDP secret/password redaction (`true` or `false`).
        #[arg(long)]
        redact_secrets: Option<bool>,
        /// Add an allowed origin pattern (e.g. `https://github.com`, `http://localhost:*`).
        #[arg(long = "allow-origin")]
        allow_origins: Vec<String>,
        /// Add a denied origin pattern (e.g. `https://*.bank.example`).
        #[arg(long = "deny-origin")]
        deny_origins: Vec<String>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFocusMode {
    Auto,
    Background,
    Foreground,
}

impl From<CliFocusMode> for FocusMode {
    fn from(v: CliFocusMode) -> Self {
        match v {
            CliFocusMode::Auto => Self::Auto,
            CliFocusMode::Background => Self::Background,
            CliFocusMode::Foreground => Self::Foreground,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliImageFormat {
    Jpeg,
    Png,
}

impl From<CliImageFormat> for ImageFormat {
    fn from(v: CliImageFormat) -> Self {
        match v {
            CliImageFormat::Jpeg => Self::Jpeg,
            CliImageFormat::Png => Self::Png,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPostAction {
    None,
    Snapshot,
    Diff,
    Screenshot,
    Annotated,
}

impl From<CliPostAction> for PostAction {
    fn from(v: CliPostAction) -> Self {
        match v {
            CliPostAction::None => Self::None,
            CliPostAction::Snapshot => Self::Snapshot,
            CliPostAction::Diff => Self::Diff,
            CliPostAction::Screenshot => Self::Screenshot,
            CliPostAction::Annotated => Self::Annotated,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliReadTextMode {
    Value,
    Selection,
    Clipboard,
}

impl From<CliReadTextMode> for ReadTextMode {
    fn from(v: CliReadTextMode) -> Self {
        match v {
            CliReadTextMode::Value => Self::Value,
            CliReadTextMode::Selection => Self::Selection,
            CliReadTextMode::Clipboard => Self::Clipboard,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPolicyMode {
    Open,
    Confirm,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliOverlayStyle {
    Box,
    Circle,
    Arrow,
    Pointer,
    Callout,
}

impl From<CliOverlayStyle> for OverlayStyle {
    fn from(v: CliOverlayStyle) -> Self {
        match v {
            CliOverlayStyle::Box => Self::Box,
            CliOverlayStyle::Circle => Self::Circle,
            CliOverlayStyle::Arrow => Self::Arrow,
            CliOverlayStyle::Pointer => Self::Pointer,
            CliOverlayStyle::Callout => Self::Callout,
        }
    }
}

const DEFAULT_CLI_LOG_FILTER: &str = "warn";
const DEFAULT_COPILOT_HUD_LOG_FILTER: &str = "warn,desktop=info,desktop_copilot=info";

fn default_log_filter_for_command(command: &Command) -> &'static str {
    if matches!(
        command,
        Command::Copilot {
            action: CopilotSubcommand::Hud { .. },
            ..
        }
    ) {
        DEFAULT_COPILOT_HUD_LOG_FILTER
    } else {
        DEFAULT_CLI_LOG_FILTER
    }
}

fn build_env_filter(rust_log_override: Option<&str>, command: &Command) -> EnvFilter {
    let default_directive = default_log_filter_for_command(command);
    match rust_log_override {
        Some(raw) if !raw.trim().is_empty() => {
            EnvFilter::try_new(raw).unwrap_or_else(|_| EnvFilter::new(default_directive))
        }
        _ => EnvFilter::new(default_directive),
    }
}

async fn apply_explicit_session(
    client: &DesktopClient,
    host: Option<&str>,
    session: Option<&str>,
) -> Result<bool> {
    let Some(raw) = session else {
        return Ok(false);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("--session cannot be empty");
    }
    client.set_session_id(host, trimmed.to_string()).await;
    Ok(true)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let env_filter = build_env_filter(std::env::var("RUST_LOG").ok().as_deref(), &cli.command);
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_writer(std::io::stderr)
        .init();

    let socket = cli.socket.unwrap_or_else(default_socket_path);
    let fleet = cli.fleet.unwrap_or_else(default_fleet_path);
    let explicit_host = cli.host.clone();
    let target_host = explicit_host.as_deref().unwrap_or("local").to_string();
    let explicit_session = cli.session.clone();

    // Launch native macOS HUD directly on the process main thread (AppKit requirement),
    // with the Tokio runtime hosted on a dedicated background thread inside `run_hud`.
    if let Command::Copilot {
        memory_dir,
        action:
            CopilotSubcommand::Hud {
                hotkey,
                model,
                effort,
                agy_bin,
                cwd,
                sandbox_mode,
                unsafe_skip_permissions,
            },
    } = cli.command
    {
        let overrides = desktop::copilot::CopilotConfigOverrides {
            memory_dir,
            model,
            effort: effort.map(Into::into),
            agy_bin,
            sandbox_mode: sandbox_mode.map(Into::into),
            unsafe_skip_permissions,
        };
        let cfg = desktop::copilot::build_copilot_config(overrides.clone())?;
        let cwd = desktop::copilot::validate_explicit_cwd(cwd)?;
        return desktop::copilot::run_hud(socket, fleet, cfg, overrides, target_host, hotkey, cwd);
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        if matches!(cli.command, Command::Mcp) {
            return desktop::mcp::serve_stdio(socket, fleet).await;
        }

        let client = Arc::new(DesktopClient::new_with_fleet(
            socket.clone(),
            fleet.clone(),
            "cli",
        ));
        let has_explicit_session = apply_explicit_session(
            &client,
            Some(target_host.as_str()),
            explicit_session.as_deref(),
        )
        .await?;
        let result = run_cli_command(
            &client,
            cli.json,
            cli.command,
            Some(target_host.as_str()),
            explicit_host.as_deref(),
            has_explicit_session,
        )
        .await;
        client.disconnect_all_remotes().await;
        result
    })
}

fn format_hosts(hosts: &[HostEntryStatus]) -> String {
    let mut out = String::new();
    for (i, h) in hosts.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if let Some(st) = &h.status {
            let _ = write!(
                out,
                "{:<10} ONLINE  ({:>3} ms)  {:<22}  {:<13}  ax={} sc={}  lease={}",
                h.alias,
                h.latency_ms,
                st.host,
                format!("{:?}", st.screen_state),
                st.permissions.accessibility,
                st.permissions.screen_recording,
                st.active_lease
                    .as_ref()
                    .map_or("none", |l| l.owner.as_str())
            );
            if !st.isolated_sessions.is_empty() {
                let _ = write!(out, "  isolated={}", st.isolated_sessions.len());
            }
        } else {
            let _ = write!(
                out,
                "{:<10} OFFLINE ({:>3} ms)  {}  ({})",
                h.alias,
                h.latency_ms,
                h.addr,
                h.error.as_deref().unwrap_or("unreachable")
            );
        }
    }
    out
}

fn format_status(st: &HostStatus) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "host: {} ({}) · desktopd {}",
        st.host, st.os, st.version
    );
    let _ = writeln!(
        out,
        "screen: {:?} · displays: {}",
        st.screen_state, st.displays
    );
    let _ = writeln!(
        out,
        "permissions: accessibility={}, screen_recording={}",
        st.permissions.accessibility, st.permissions.screen_recording
    );
    let _ = writeln!(out, "policy: {:?}", st.policy_mode);
    if let Some(lease) = &st.active_lease {
        let _ = write!(out, "active lease: {} ({})", lease.owner, lease.session_id);
    } else {
        let _ = write!(out, "active lease: none");
    }
    if !st.isolated_sessions.is_empty() {
        let _ = write!(out, "\nisolated sessions: {}", st.isolated_sessions.len());
        for iso in &st.isolated_sessions {
            let _ = write!(out, "\n  - {} ({})", iso.owner, iso.session_id);
            if let Some(output) = &iso.output_name {
                let _ = write!(out, " · output={output}");
                if let Some(di) = iso.display_index {
                    let _ = write!(out, " (d{di})");
                }
            }
        }
    }
    out
}

async fn run_cli_command(
    client: &Arc<DesktopClient>,
    json_out: bool,
    command: Command,
    host: Option<&str>,
    explicit_host: Option<&str>,
    has_explicit_session: bool,
) -> Result<()> {
    match command {
        Command::Mcp => unreachable!(),
        Command::Hosts => {
            let hosts = client.list_hosts().await;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&hosts)?);
            } else {
                let out = format_hosts(&hosts);
                if !out.is_empty() {
                    println!("{out}");
                }
            }
        }
        Command::Fleet {
            action: FleetAction::Init { port, force },
        } => {
            init_fleet(client.fleet_path(), port, force)?;
        }
        Command::Status => {
            let res = client.call(host, RpcMethod::Status).await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::Status(st) = res {
                println!("{}", format_status(&st));
            }
        }
        Command::Windows { app } => {
            let res = client
                .call(
                    host,
                    RpcMethod::ListWindows(ListWindowsParams {
                        app,
                        include_displays: true,
                    }),
                )
                .await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::Windows { displays, windows } = res {
                for d in displays {
                    println!(
                        "display {} (id={}{}) {:.0}x{:.0} pts ({}x{} px, scale {:.1}x)",
                        d.index,
                        d.id,
                        if d.main { ", main" } else { "" },
                        d.bounds.width,
                        d.bounds.height,
                        d.pixel_width,
                        d.pixel_height,
                        d.scale
                    );
                }
                for w in windows {
                    println!(
                        "w{} [{}] {:?} ({:.0},{:.0} {:.0}x{:.0}){}",
                        w.id,
                        w.app.name,
                        w.title,
                        w.bounds.x,
                        w.bounds.y,
                        w.bounds.width,
                        w.bounds.height,
                        if w.focused { " *focused*" } else { "" }
                    );
                }
            }
        }
        Command::Snapshot {
            app,
            window,
            root,
            max_depth,
            max_nodes,
            focus,
            bounds,
        } => {
            let res = client
                .call(
                    host,
                    RpcMethod::Snapshot(SnapshotParams {
                        app,
                        window_id: window,
                        root_ref: root,
                        max_depth,
                        max_nodes,
                        focus_mode: focus.into(),
                        include_bounds: bounds,
                    }),
                )
                .await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::Snapshot(snap) = res {
                print!(
                    "{}",
                    snap.render_compact_with_options(SnapshotRenderOptions {
                        include_bounds: bounds,
                    })
                );
            }
        }
        Command::Find {
            query,
            role,
            app,
            window,
            limit,
        } => {
            let res = client
                .call(
                    host,
                    RpcMethod::Find(FindParams {
                        query,
                        role,
                        app,
                        window_id: window,
                        limit,
                    }),
                )
                .await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::Find {
                snapshot_id,
                matches,
            } = res
            {
                println!("snapshot_id: {snapshot_id} · {} match(es)", matches.len());
                for m in matches {
                    println!(
                        "  {} {} {:?} path={}",
                        m.ref_id,
                        m.role,
                        m.title.or(m.label).unwrap_or_default(),
                        m.path.join(" > ")
                    );
                }
            }
        }
        Command::Screenshot {
            display,
            window,
            app,
            annotate,
            format,
            out,
            focus,
            max_width,
        } => {
            let target = if let Some(window_id) = window {
                ScreenshotTarget::Window { window_id }
            } else if let Some(app) = app {
                ScreenshotTarget::App { app }
            } else {
                ScreenshotTarget::Display { index: display }
            };
            let res = client
                .call(
                    host,
                    RpcMethod::Screenshot(ScreenshotParams {
                        target,
                        annotate,
                        format: format.into(),
                        if_changed_since: None,
                        focus_mode: focus.into(),
                        max_width,
                    }),
                )
                .await?;
            if let RpcResult::Screenshot(shot) = res {
                if let Some(path) = out {
                    let b64 = shot.data_base64.as_deref().unwrap_or("");
                    let bytes = BASE64.decode(b64).context("decode screenshot base64")?;
                    std::fs::write(&path, &bytes)
                        .with_context(|| format!("write {}", path.display()))?;
                    println!(
                        "saved {} ({}x{}, {} bytes, hash={})",
                        path.display(),
                        shot.width,
                        shot.height,
                        bytes.len(),
                        shot.hash
                    );
                    for warning in &shot.warnings {
                        eprintln!("warning: {warning}");
                    }
                } else if json_out {
                    println!("{}", serde_json::to_string_pretty(&shot)?);
                } else {
                    println!(
                        "captured {}x{} ({}, hash={}, annotated={})",
                        shot.width,
                        shot.height,
                        shot.mime_type,
                        shot.hash,
                        shot.annotated_refs.len()
                    );
                    for warning in &shot.warnings {
                        println!("warning: {warning}");
                    }
                }
            }
        }
        Command::Stream {
            target,
            display,
            window,
            app,
            fps,
            format,
            min_delta,
            out_dir,
            metadata_only,
            no_events,
            heartbeat_ms,
            max_events,
        } => {
            let resolved_target = if let Some(t) = target {
                t
            } else if let Some(window_id) = window {
                ScreenshotTarget::Window { window_id }
            } else if let Some(app) = app {
                ScreenshotTarget::App { app }
            } else {
                ScreenshotTarget::Display { index: display }
            };
            let params = StreamParams {
                target: resolved_target,
                max_fps: fps,
                format: format.into(),
                min_delta,
                include_events: !no_events,
                metadata_only,
                heartbeat_ms,
                focus_mode: FocusMode::Background,
            };
            if let Some(ref dir) = out_dir {
                std::fs::create_dir_all(dir)
                    .with_context(|| format!("create out-dir {}", dir.display()))?;
            }
            let mut stream = client.subscribe_stream(host, params).await?;
            let mut emitted = 0usize;
            let mut stdout = std::io::stdout().lock();

            loop {
                if max_events.is_some_and(|limit| emitted >= limit) {
                    break;
                }
                let next = tokio::select! {
                    biased;
                    _ = tokio::signal::ctrl_c() => break,
                    ev = stream.next_event() => ev?,
                };
                let Some(event) = next else {
                    break;
                };
                match (out_dir.as_ref(), event) {
                    (Some(dir), StreamEvent::Frame(mut frame)) => {
                        let saved_path = if let Some(b64) = frame.data_base64.take() {
                            let bytes =
                                BASE64.decode(&b64).context("decode stream frame base64")?;
                            let ext = if frame.mime_type.contains("png") {
                                "png"
                            } else {
                                "jpg"
                            };
                            let path = dir.join(format!("frame-{:06}.{ext}", frame.seq));
                            std::fs::write(&path, &bytes)
                                .with_context(|| format!("write {}", path.display()))?;
                            Some(path)
                        } else {
                            None
                        };
                        let mut val = serde_json::to_value(StreamEvent::Frame(frame))?;
                        if let Some(path) = saved_path
                            && let Some(obj) = val.as_object_mut()
                        {
                            obj.insert(
                                "file".into(),
                                serde_json::Value::String(path.display().to_string()),
                            );
                        }
                        writeln!(stdout, "{}", serde_json::to_string(&val)?)?;
                    }
                    (_, other) => {
                        writeln!(stdout, "{}", serde_json::to_string(&other)?)?;
                    }
                }
                stdout.flush()?;
                emitted += 1;
            }
        }
        Command::Act {
            steps_json,
            after,
            focus,
            release_after,
            dry_run,
        } => {
            let steps: Vec<ActionStep> =
                serde_json::from_str(&steps_json).context("parse steps JSON array")?;
            let res = client
                .call(
                    host,
                    RpcMethod::Act(ActParams {
                        steps,
                        after: after.into(),
                        expect_snapshot: None,
                        focus_mode: focus.into(),
                        release_after,
                        dry_run,
                    }),
                )
                .await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Command::ReadText { ref_id, mode } => {
            let res = client
                .call(
                    host,
                    RpcMethod::ReadText(ReadTextParams {
                        ref_id,
                        window_id: None,
                        mode: mode.into(),
                    }),
                )
                .await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::ReadText(rt) = res {
                println!("{}", rt.text);
            }
        }
        Command::Menu { app, path } => {
            let res = client
                .call(host, RpcMethod::Menu(MenuParams { app, path }))
                .await?;
            if let RpcResult::Menu { detail } = res {
                println!("{detail}");
            }
        }
        Command::Wait {
            timeout_ms,
            after,
            condition,
        } => {
            let res = client
                .call(
                    host,
                    RpcMethod::Wait(WaitParams {
                        condition: condition.into(),
                        timeout_ms,
                        after: after.into(),
                    }),
                )
                .await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::Wait {
                matched,
                elapsed_ms,
                ref detail,
                ref snapshot,
                ref diff,
                ref screenshot,
            } = res
            {
                let state = if matched { "matched" } else { "timed out" };
                println!("wait: {state} in {elapsed_ms}ms ({detail})");
                if let Some(diff) = diff {
                    println!("{}", diff.render_compact());
                }
                if let Some(snap) = snapshot {
                    print!("{}", snap.render_compact());
                }
                if let Some(shot) = screenshot {
                    println!(
                        "captured {}x{} ({}, hash={}, annotated={})",
                        shot.width,
                        shot.height,
                        shot.mime_type,
                        shot.hash,
                        shot.annotated_refs.len()
                    );
                }
            }
            if let RpcResult::Wait {
                matched: false,
                elapsed_ms,
                detail,
                ..
            } = res
            {
                anyhow::bail!("wait timed out after {elapsed_ms} ms ({detail})");
            }
        }
        Command::Overlay {
            clear,
            items_json,
            id,
            ref_id,
            rect,
            point,
            style,
            label,
            color,
            ttl_ms,
            sticky,
            dismissible,
        } => {
            let items = if let Some(raw_json) = items_json {
                serde_json::from_str::<Vec<OverlayItem>>(&raw_json)
                    .context("parse --items-json array")?
            } else if let Some(target) = if let Some(ref_id) = ref_id {
                Some(OverlayTarget::Ref { ref_id })
            } else if let Some((x, y, width, height)) = rect {
                Some(OverlayTarget::Rect {
                    x,
                    y,
                    width,
                    height,
                })
            } else {
                point.map(|(x, y)| OverlayTarget::Point { x, y })
            } {
                vec![OverlayItem {
                    id,
                    target,
                    style: style.into(),
                    label,
                    color,
                    ttl_ms,
                    sticky,
                    dismissible,
                }]
            } else {
                Vec::new()
            };
            let res = client
                .call(host, RpcMethod::Overlay(OverlayParams { items, clear }))
                .await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::Overlay {
                active,
                ids,
                cleared,
            } = res
            {
                if active == 0 {
                    println!("overlay: cleared");
                } else if cleared {
                    println!("overlay: replaced ({active} active: {})", ids.join(", "));
                } else {
                    println!("overlay: {active} active ({})", ids.join(", "));
                }
            }
        }
        Command::Release => {
            if !has_explicit_session
                && let RpcResult::Status(st) = client.call(host, RpcMethod::Status).await?
                && let Some(lease) = st.active_lease
            {
                // A fresh CLI process has a new client_id, so look up the currently active lease
                // ID before calling SessionEnd when `--session` is omitted.
                client.set_session_id(host, lease.session_id).await;
            }
            let res = client.call(host, RpcMethod::SessionEnd).await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::Released { message } = res {
                println!("{message}");
            }
        }
        Command::Stop => {
            let res = client.call(host, RpcMethod::Stop).await?;
            if let RpcResult::Stopped { had_active_session } = res {
                println!(
                    "{}",
                    if had_active_session {
                        "Stopped active desktop session."
                    } else {
                        "No active desktop session."
                    }
                );
            }
        }
        Command::Resume => {
            if !has_explicit_session
                && let RpcResult::Status(st) = client.call(host, RpcMethod::Status).await?
                && let Some(lease) = st.active_lease
            {
                // A fresh CLI process has a new client_id, so look up the currently active lease
                // ID before calling Resume when `--session` is omitted.
                client.set_session_id(host, lease.session_id).await;
            }
            let res = client.call(host, RpcMethod::Resume).await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if let RpcResult::Resumed { message, .. } = res {
                println!("{message}");
            }
        }
        Command::Policy { action } => match action.unwrap_or(PolicyAction::Show) {
            PolicyAction::Show => {
                let res = client.call(host, RpcMethod::PolicyGet).await?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            PolicyAction::SetMode { mode } => {
                let mut cfg = match client.call(host, RpcMethod::PolicyGet).await? {
                    RpcResult::Policy(c) => c,
                    _ => unreachable!(),
                };
                cfg.mode = match mode {
                    CliPolicyMode::Open => PolicyMode::Open,
                    CliPolicyMode::Confirm => PolicyMode::Confirm,
                };
                let res = client.call(host, RpcMethod::PolicySet(cfg)).await?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            PolicyAction::Browser {
                enable,
                disable,
                redact_secrets,
                allow_origins,
                deny_origins,
            } => {
                let mut cfg = match client.call(host, RpcMethod::PolicyGet).await? {
                    RpcResult::Policy(c) => c,
                    _ => unreachable!(),
                };
                let mutated = enable
                    || disable
                    || redact_secrets.is_some()
                    || !allow_origins.is_empty()
                    || !deny_origins.is_empty();
                if enable {
                    cfg.browser.enabled = true;
                } else if disable {
                    cfg.browser.enabled = false;
                }
                if let Some(redact) = redact_secrets {
                    cfg.browser.redact_secrets = redact;
                }
                for origin in allow_origins {
                    if !cfg.browser.allow_origins.contains(&origin) {
                        cfg.browser.allow_origins.push(origin);
                    }
                }
                for origin in deny_origins {
                    if !cfg.browser.deny_origins.contains(&origin) {
                        cfg.browser.deny_origins.push(origin);
                    }
                }
                if mutated {
                    let res = client.call(host, RpcMethod::PolicySet(cfg)).await?;
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!("{}", serde_json::to_string_pretty(&cfg.browser)?);
                }
            }
        },
        Command::Grant => {
            let res = client.call(host, RpcMethod::RequestPermissions).await?;
            if let RpcResult::Status(st) = res {
                if st.os == "macos" {
                    println!(
                        "Requested macOS TCC registration for AgentDesktop.app (accessibility={}, screen_recording={}).",
                        st.permissions.accessibility, st.permissions.screen_recording
                    );
                    println!(
                        "Toggle AgentDesktop on in System Settings > Privacy & Security, then restart:"
                    );
                    println!("  launchctl kickstart -k \"gui/$(id -u)/com.syz.agent-desktop\"");
                } else {
                    println!(
                        "{} does not require macOS TCC grants (accessibility={}, screen_recording={}).",
                        st.os, st.permissions.accessibility, st.permissions.screen_recording
                    );
                }
            }
        }
        Command::Doctor => {
            println!("socket: {}", client.socket_path().display());
            match client.call(host, RpcMethod::Status).await {
                Ok(RpcResult::Status(st)) => {
                    println!(
                        "daemon: reachable (desktopd {}, host={})",
                        st.version, st.host
                    );
                    println!(
                        "accessibility: {}",
                        if st.permissions.accessibility {
                            "OK"
                        } else {
                            "MISSING"
                        }
                    );
                    println!(
                        "screen_recording: {}",
                        if st.permissions.screen_recording {
                            "OK"
                        } else {
                            "MISSING"
                        }
                    );
                    println!(
                        "screen_state: {:?} (displays={})",
                        st.screen_state, st.displays
                    );
                    println!("policy_mode: {:?}", st.policy_mode);
                }
                Ok(_) => {}
                Err(err) => {
                    println!("daemon: NOT REACHABLE ({err})");
                }
            }
            #[cfg(target_os = "macos")]
            {
                let app_path = std::path::Path::new("/Applications/AgentDesktop.app");
                if app_path.exists() {
                    let sig = std::process::Command::new("codesign")
                        .args(["-dv", "--verbose=2", "/Applications/AgentDesktop.app"])
                        .output();
                    match sig {
                        Ok(out) => {
                            let info = String::from_utf8_lossy(&out.stderr);
                            let auth = info
                                .lines()
                                .find(|l| {
                                    l.starts_with("Authority=") || l.starts_with("Signature=")
                                })
                                .unwrap_or("unknown signature");
                            println!("bundle: /Applications/AgentDesktop.app ({auth})");
                        }
                        Err(e) => println!("bundle: codesign check failed ({e})"),
                    }
                } else {
                    println!(
                        "bundle: /Applications/AgentDesktop.app not installed yet (run ./packaging/macos/build-app.sh)"
                    );
                }
            }
            #[cfg(target_os = "linux")]
            {
                let dpy = std::env::var("DISPLAY").unwrap_or_else(|_| "(unset)".into());
                let wl = std::env::var("WAYLAND_DISPLAY").unwrap_or_else(|_| "(unset)".into());
                let session =
                    std::env::var("XDG_SESSION_TYPE").unwrap_or_else(|_| "unknown".into());
                println!("linux_session: type={session} DISPLAY={dpy} WAYLAND_DISPLAY={wl}");
                let tools: Vec<&str> = [
                    "Xvfb", "xclip", "xsel", "grim", "wl-copy", "ydotool", "wtype",
                ]
                .into_iter()
                .filter(|bin| {
                    std::env::var_os("PATH")
                        .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file()))
                })
                .collect();
                println!(
                    "linux_tools: {}",
                    if tools.is_empty() {
                        "none detected".into()
                    } else {
                        tools.join(", ")
                    }
                );
            }
        }
        Command::Bench { iterations, app } => {
            run_bench(client, host, iterations.clamp(1, 200), app, json_out).await?;
        }
        Command::Profile {
            app,
            query,
            screenshot,
        } => {
            let report =
                desktop::profile::run_live_profile(client, host, app, query, screenshot).await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", desktop::profile::render_report_table(&report));
            }
        }
        Command::Copilot { memory_dir, action } => match action {
            CopilotSubcommand::Ask {
                prompt,
                model,
                effort,
                agy_bin,
                cwd,
                sandbox_mode,
                unsafe_skip_permissions,
                timeout_ms,
                no_visual,
            } => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        model,
                        effort: effort.map(Into::into),
                        agy_bin,
                        sandbox_mode: sandbox_mode.map(Into::into),
                        unsafe_skip_permissions,
                    },
                )?;
                let cwd = desktop::copilot::validate_explicit_cwd(cwd)?;
                let opts = StreamTurnOptions {
                    host: explicit_host.map(ToString::to_string),
                    cwd,
                    timeout_ms,
                    ..StreamTurnOptions::default()
                };
                desktop::copilot::run_ask(
                    Arc::clone(client),
                    cfg,
                    prompt,
                    opts,
                    no_visual,
                    json_out,
                )
                .await?;
            }
            CopilotSubcommand::Hud { .. } => unreachable!("handled on main thread"),
            CopilotSubcommand::Start => {
                desktop::copilot::run_copilot_lifecycle(
                    desktop::copilot::CopilotLifecycleAction::Start,
                    explicit_host,
                    json_out,
                )?;
            }
            CopilotSubcommand::Stop => {
                desktop::copilot::run_copilot_lifecycle(
                    desktop::copilot::CopilotLifecycleAction::Stop,
                    explicit_host,
                    json_out,
                )?;
            }
            CopilotSubcommand::Restart => {
                desktop::copilot::run_copilot_lifecycle(
                    desktop::copilot::CopilotLifecycleAction::Restart,
                    explicit_host,
                    json_out,
                )?;
            }
            CopilotSubcommand::State => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        ..Default::default()
                    },
                )?;
                desktop::copilot::run_state(&cfg, json_out)?;
            }
            CopilotSubcommand::Reset => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        ..Default::default()
                    },
                )?;
                desktop::copilot::run_reset(&cfg, json_out)?;
            }
            CopilotSubcommand::Reload { restart } => {
                desktop::copilot::run_reload(restart, json_out).await?;
            }
            CopilotSubcommand::Mcp { control_socket } => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        ..Default::default()
                    },
                )?;
                desktop::copilot_mcp::serve_stdio(cfg, control_socket).await?;
            }
            CopilotSubcommand::Notify {
                title,
                body,
                subtitle,
                sound,
                toast,
                no_badge,
            } => {
                desktop::copilot::run_notify(
                    desktop_copilot::NotificationRequest {
                        title,
                        body,
                        subtitle,
                        sound,
                        toast,
                        badge: !no_badge,
                    },
                    explicit_host,
                    json_out,
                )
                .await?;
            }
            CopilotSubcommand::Reminder { action } => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        ..Default::default()
                    },
                )?;
                match action {
                    CopilotReminderSubcommand::Add {
                        title,
                        message,
                        in_seconds,
                        at,
                        wake_prompt,
                    } => {
                        desktop::copilot::run_reminder_add(
                            &cfg,
                            title,
                            message,
                            in_seconds,
                            at,
                            wake_prompt,
                            json_out,
                        )
                        .await?;
                    }
                    CopilotReminderSubcommand::List { all, limit } => {
                        desktop::copilot::run_reminder_list(&cfg, all, limit, json_out)?;
                    }
                    CopilotReminderSubcommand::Cancel { id } => {
                        desktop::copilot::run_reminder_cancel(&cfg, id, json_out).await?;
                    }
                }
            }
            CopilotSubcommand::Threads { action } => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        ..Default::default()
                    },
                )?;
                match action {
                    CopilotThreadsSubcommand::List { all } => {
                        desktop::copilot::run_threads_list(&cfg, all, json_out)?;
                    }
                    CopilotThreadsSubcommand::Watch {
                        thread_id,
                        project,
                        topic,
                        status,
                        no_notify,
                        wake_prompt,
                    } => {
                        desktop::copilot::run_threads_watch(
                            &cfg,
                            &thread_id,
                            explicit_host,
                            project.as_deref(),
                            topic.as_deref(),
                            status.as_deref(),
                            !no_notify,
                            wake_prompt.as_deref(),
                            json_out,
                        )
                        .await?;
                    }
                    CopilotThreadsSubcommand::Pin { thread_id } => {
                        desktop::copilot::run_threads_pin(&cfg, &thread_id, true, json_out).await?;
                    }
                    CopilotThreadsSubcommand::Unpin { thread_id } => {
                        desktop::copilot::run_threads_pin(&cfg, &thread_id, false, json_out)
                            .await?;
                    }
                    CopilotThreadsSubcommand::Archive { thread_id } => {
                        desktop::copilot::run_threads_archive(&cfg, &thread_id, true, json_out)
                            .await?;
                    }
                    CopilotThreadsSubcommand::Unarchive { thread_id } => {
                        desktop::copilot::run_threads_archive(&cfg, &thread_id, false, json_out)
                            .await?;
                    }
                    CopilotThreadsSubcommand::Prune {
                        max_age_hours,
                        remove,
                    } => {
                        desktop::copilot::run_threads_prune(&cfg, max_age_hours, remove, json_out)
                            .await?;
                    }
                }
            }
            CopilotSubcommand::Memory { action } => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        ..Default::default()
                    },
                )?;
                match action {
                    CopilotMemorySubcommand::Show => {
                        desktop::copilot::run_memory_show(&cfg, json_out)?;
                    }
                    CopilotMemorySubcommand::AddRule { rule } => {
                        desktop::copilot::run_memory_add_rule(&cfg, &rule, json_out)?;
                    }
                    CopilotMemorySubcommand::Playbooks => {
                        desktop::copilot::run_memory_playbooks(&cfg, json_out)?;
                    }
                    CopilotMemorySubcommand::Search { query, app, limit } => {
                        desktop::copilot::run_memory_search(
                            &cfg,
                            &query,
                            app.as_deref(),
                            explicit_host,
                            limit,
                            json_out,
                        )?;
                    }
                    CopilotMemorySubcommand::Events {
                        kind,
                        thread_id,
                        limit,
                    } => {
                        desktop::copilot::run_memory_events(
                            &cfg,
                            kind.as_deref(),
                            thread_id.as_deref(),
                            limit,
                            json_out,
                        )?;
                    }
                    CopilotMemorySubcommand::Recent { since_id, limit } => {
                        desktop::copilot::run_memory_recent(&cfg, since_id, limit, json_out)?;
                    }
                }
            }
            CopilotSubcommand::Voice { action } => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        ..Default::default()
                    },
                )?;
                match action {
                    CopilotVoiceSubcommand::Setup {
                        skip_model_download,
                        check_only,
                        force,
                        stt_only,
                        tts_only,
                        models_dir,
                    } => {
                        desktop::copilot::run_voice_setup(
                            &cfg,
                            skip_model_download,
                            check_only,
                            force,
                            stt_only,
                            tts_only,
                            models_dir.as_deref(),
                            json_out,
                        )?;
                    }
                    CopilotVoiceSubcommand::Test {
                        tts_text,
                        wav,
                        mic,
                        duration_secs,
                        models_dir,
                        steps,
                        no_normalize_digits,
                        no_audio,
                        out_wav,
                    } => {
                        desktop::copilot::run_voice_test(
                            &cfg,
                            tts_text.as_deref(),
                            wav.as_deref(),
                            mic,
                            duration_secs,
                            models_dir.as_deref(),
                            steps,
                            no_normalize_digits,
                            no_audio,
                            out_wav.as_deref(),
                            json_out,
                        )?;
                    }
                    CopilotVoiceSubcommand::Status => {
                        desktop::copilot::run_voice_status(&cfg, json_out)?;
                    }
                    CopilotVoiceSubcommand::Stop => {
                        desktop::copilot::run_voice_stop(json_out).await?;
                    }
                }
            }
            CopilotSubcommand::Hub {
                bind,
                port,
                db,
                token_file,
                allow_non_tailscale,
                no_require_tailscale,
            } => {
                let cfg = desktop::copilot::build_copilot_config(
                    desktop::copilot::CopilotConfigOverrides {
                        memory_dir,
                        ..Default::default()
                    },
                )?;
                desktop::copilot::run_copilot_hub(
                    cfg,
                    bind,
                    port,
                    db,
                    token_file,
                    allow_non_tailscale,
                    no_require_tailscale,
                )
                .await?;
            }
            CopilotSubcommand::Fleet { action } => match action {
                CopilotFleetSubcommand::Status => {
                    let cfg = desktop::copilot::build_copilot_config(
                        desktop::copilot::CopilotConfigOverrides {
                            memory_dir: memory_dir.clone(),
                            ..Default::default()
                        },
                    )?;
                    desktop::copilot::run_copilot_fleet_status(
                        &cfg,
                        memory_dir.as_deref(),
                        json_out,
                    )
                    .await?;
                }
                CopilotFleetSubcommand::Sync => {
                    let cfg = desktop::copilot::build_copilot_config(
                        desktop::copilot::CopilotConfigOverrides {
                            memory_dir: memory_dir.clone(),
                            ..Default::default()
                        },
                    )?;
                    desktop::copilot::run_copilot_fleet_sync(&cfg, memory_dir.as_deref(), json_out)
                        .await?;
                }
                CopilotFleetSubcommand::Init {
                    role,
                    hub_url,
                    host_alias,
                    token_file,
                    bind,
                    port,
                    no_require_tailscale,
                    dry_run,
                    force,
                } => {
                    desktop::copilot::run_copilot_fleet_init(
                        &desktop::copilot::CopilotFleetInitOptions {
                            role: role.map(Into::into),
                            hub_url,
                            host_alias,
                            token_file,
                            bind,
                            port,
                            no_require_tailscale,
                            dry_run,
                            force,
                            memory_dir,
                        },
                        json_out,
                    )?;
                }
            },
        },
        Command::Dictate {
            action,
            status,
            dry_run,
            duration_secs,
            method,
            no_restore_clipboard,
            trailing_space,
            models_dir,
            memory_dir,
            history_path,
        } => {
            let cfg =
                desktop::copilot::build_copilot_config(desktop::copilot::CopilotConfigOverrides {
                    memory_dir,
                    ..desktop::copilot::CopilotConfigOverrides::default()
                })?;
            match action {
                Some(DictateSubcommand::History {
                    limit,
                    search,
                    full,
                }) => {
                    desktop::copilot::run_dictate_history(
                        &cfg,
                        history_path.as_deref(),
                        usize::from(limit),
                        search.as_deref(),
                        full,
                        json_out,
                    )?;
                }
                Some(DictateSubcommand::Copy { id, stdout }) => {
                    desktop::copilot::run_dictate_copy(
                        &cfg,
                        history_path.as_deref(),
                        id,
                        stdout,
                        json_out,
                    )?;
                }
                Some(DictateSubcommand::Clear) => {
                    desktop::copilot::run_dictate_clear(&cfg, history_path.as_deref(), json_out)
                        .await?;
                }
                None => {
                    desktop::copilot::run_dictate(
                        &cfg,
                        status,
                        dry_run,
                        duration_secs,
                        method.map(Into::into),
                        no_restore_clipboard,
                        trailing_space.then_some(true),
                        models_dir.as_deref(),
                        history_path.as_deref(),
                        json_out,
                    )
                    .await?;
                }
            }
        }
    }

    Ok(())
}

#[derive(Debug, serde::Serialize)]
struct BenchRow {
    op: &'static str,
    iterations: usize,
    min_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    max_ms: f64,
    mean_ms: f64,
    note: String,
}

fn summarize_samples(op: &'static str, mut samples: Vec<f64>, note: String) -> BenchRow {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len().max(1);
    let min_ms = samples.first().copied().unwrap_or(0.0);
    let max_ms = samples.last().copied().unwrap_or(0.0);
    let p50_ms = samples[(n - 1) / 2];
    let p95_idx = ((n as f64) * 0.95).ceil() as usize;
    let p95_ms = samples[p95_idx.saturating_sub(1).min(n - 1)];
    let mean_ms = samples.iter().sum::<f64>() / (n as f64);
    BenchRow {
        op,
        iterations: samples.len(),
        min_ms,
        p50_ms,
        p95_ms,
        max_ms,
        mean_ms,
        note,
    }
}

async fn run_bench(
    client: &DesktopClient,
    host: Option<&str>,
    iterations: usize,
    app: Option<String>,
    json_out: bool,
) -> Result<()> {
    use std::time::Instant;

    let mut rows = Vec::new();

    // 1. status (RPC transport floor)
    let mut s_status = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t = Instant::now();
        let _ = client.call(host, RpcMethod::Status).await?;
        s_status.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    rows.push(summarize_samples("status", s_status, "RPC floor".into()));

    // 2. list_windows
    let mut s_win = Vec::with_capacity(iterations);
    let mut last_win_count = 0usize;
    for _ in 0..iterations {
        let t = Instant::now();
        if let RpcResult::Windows { windows, .. } = client
            .call(
                host,
                RpcMethod::ListWindows(ListWindowsParams {
                    app: app.clone(),
                    include_displays: true,
                }),
            )
            .await?
        {
            last_win_count = windows.len();
        }
        s_win.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    rows.push(summarize_samples(
        "list_windows",
        s_win,
        format!("{last_win_count} windows"),
    ));

    // 3. snapshot (AX tree)
    let mut s_snap = Vec::with_capacity(iterations);
    let mut last_nodes = 0usize;
    for _ in 0..iterations {
        let t = Instant::now();
        if let RpcResult::Snapshot(snap) = client
            .call(
                host,
                RpcMethod::Snapshot(SnapshotParams {
                    app: app.clone(),
                    focus_mode: FocusMode::Background,
                    ..SnapshotParams::default()
                }),
            )
            .await?
        {
            last_nodes = snap.emitted_nodes;
        }
        s_snap.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    rows.push(summarize_samples(
        "snapshot",
        s_snap,
        format!("{last_nodes} nodes"),
    ));

    // 4. screenshot (warm / stream + ring buffer)
    // Prime warm SCStream once, then measure warm display screenshots.
    let first_shot = client
        .call(
            host,
            RpcMethod::Screenshot(ScreenshotParams {
                target: ScreenshotTarget::Display { index: None },
                annotate: false,
                format: ImageFormat::Jpeg,
                if_changed_since: None,
                focus_mode: FocusMode::Background,
                max_width: None,
            }),
        )
        .await?;
    let mut last_hash = String::new();
    let mut last_dims = String::new();
    if let RpcResult::Screenshot(s) = first_shot {
        last_hash = s.hash;
        last_dims = format!("{}x{}", s.width, s.height);
    }

    // Wait briefly so warm SCStream delivers a live frame, then benchmark rapid display captures.
    tokio::time::sleep(std::time::Duration::from_millis(140)).await;
    let mut s_shot = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t = Instant::now();
        let _ = client
            .call(
                host,
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    annotate: false,
                    format: ImageFormat::Jpeg,
                    if_changed_since: None,
                    focus_mode: FocusMode::Background,
                    max_width: None,
                }),
            )
            .await?;
        s_shot.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    rows.push(summarize_samples(
        "screenshot (warm)",
        s_shot,
        last_dims.clone(),
    ));

    // 5. screenshot (unchanged poll via if_changed_since)
    let mut s_unchanged = Vec::with_capacity(iterations);
    let mut unchanged_hits = 0usize;
    for _ in 0..iterations {
        let t = Instant::now();
        if let RpcResult::Screenshot(s) = client
            .call(
                host,
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    annotate: false,
                    format: ImageFormat::Jpeg,
                    if_changed_since: Some(last_hash.clone()),
                    focus_mode: FocusMode::Background,
                    max_width: None,
                }),
            )
            .await?
        {
            if s.unchanged {
                unchanged_hits += 1;
            }
            last_hash = s.hash;
        }
        s_unchanged.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    rows.push(summarize_samples(
        "screenshot (poll)",
        s_unchanged,
        format!("{unchanged_hits}/{iterations} unchanged"),
    ));

    // 6. screenshot (annotated SoM)
    let ann_iters = iterations.min(5);
    let mut s_ann = Vec::with_capacity(ann_iters);
    for _ in 0..ann_iters {
        let t = Instant::now();
        let _ = client
            .call(
                host,
                RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    annotate: true,
                    format: ImageFormat::Jpeg,
                    if_changed_since: None,
                    focus_mode: FocusMode::Background,
                    max_width: None,
                }),
            )
            .await?;
        s_ann.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    rows.push(summarize_samples(
        "screenshot (SoM)",
        s_ann,
        format!("{last_dims} annotated"),
    ));

    if json_out {
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        println!(
            "agent-desktop benchmark (host={}, iterations={})\n",
            host.unwrap_or("local"),
            iterations
        );
        println!(
            "{:<20} {:>8} {:>8} {:>8} {:>8}  Notes",
            "Operation", "min ms", "p50 ms", "p95 ms", "max ms"
        );
        println!("{}", "-".repeat(72));
        for r in &rows {
            println!(
                "{:<20} {:>8.1} {:>8.1} {:>8.1} {:>8.1}  {}",
                r.op, r.min_ms, r.p50_ms, r.p95_ms, r.max_ms, r.note
            );
        }
    }
    Ok(())
}

fn init_fleet(fleet_path: &std::path::Path, port: u16, force: bool) -> Result<()> {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = fleet_path
        .parent()
        .context("fleet.toml path has no parent directory")?;
    std::fs::create_dir_all(dir)?;
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));

    let token_path = dir.join("token");
    if !token_path.exists() || force {
        let bytes: [u8; 32] = rand::rng().random();
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        std::fs::write(&token_path, format!("{hex}\n"))?;
        std::fs::set_permissions(&token_path, std::fs::Permissions::from_mode(0o600))?;
        println!("Generated 0600 bearer token at {}", token_path.display());
    } else {
        println!("Keeping existing bearer token at {}", token_path.display());
    }

    if !fleet_path.exists() || force {
        let body = format!(
            "# agent-desktop Tailscale fleet config (private, 0600 — never commit to public repos)\n\
             [listen]\n\
             bind = \"tailscale\"\n\
             port = {port}\n\
             token_file = \"{}\"\n\
             require_tailscale = true\n\
             \n\
             # Add peer machines below (copy the same 0600 token file to each peer):\n\
             # [hosts.pro]\n\
             # addr = \"100.x.y.z:{port}\"\n\
             # token_file = \"{}\"\n",
            token_path.display(),
            token_path.display()
        );
        std::fs::write(fleet_path, body)?;
        std::fs::set_permissions(fleet_path, std::fs::Permissions::from_mode(0o600))?;
        println!("Wrote 0600 fleet config to {}", fleet_path.display());
    } else {
        println!(
            "Keeping existing fleet config at {} (use --force to overwrite)",
            fleet_path.display()
        );
    }

    println!("\nNext steps:");
    println!("  1. Restart desktopd so it binds its Tailscale IP:");
    #[cfg(target_os = "macos")]
    println!("     launchctl kickstart -k \"gui/$(id -u)/com.syz.agent-desktop\"");
    #[cfg(target_os = "linux")]
    println!("     systemctl --user restart desktopd   # or desktopd-xvfb");
    println!(
        "  2. Copy {} (0600) to your peer machines and add [hosts.<name>] entries.",
        token_path.display()
    );
    println!("  3. Run `desktop hosts` to verify connectivity.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_wait_and_release_cli_subcommands() {
        let cli = Cli::try_parse_from([
            "desktop",
            "--host",
            "pro",
            "wait",
            "exists",
            "Save",
            "--role",
            "button",
            "--app",
            "Notes",
            "--timeout-ms",
            "2500",
        ])
        .unwrap();
        assert_eq!(cli.host.as_deref(), Some("pro"));
        match cli.command {
            Command::Wait {
                timeout_ms,
                after,
                condition,
            } => {
                assert_eq!(timeout_ms, 2500);
                assert_eq!(PostAction::from(after), PostAction::None);
                assert_eq!(
                    WaitCondition::from(condition),
                    WaitCondition::Exists {
                        query: "Save".into(),
                        role: Some("button".into()),
                        app: Some("Notes".into()),
                    }
                );
            }
            other => panic!("expected Wait, got {other:?}"),
        }

        // --timeout-ms and --after work before or after the wait subcommand.
        let cli_gone = Cli::try_parse_from([
            "desktop",
            "wait",
            "--timeout-ms",
            "1200",
            "--after",
            "annotated",
            "gone",
            "--ref",
            "@e3",
        ])
        .unwrap();
        match cli_gone.command {
            Command::Wait {
                timeout_ms,
                after,
                condition,
            } => {
                assert_eq!(timeout_ms, 1200);
                assert_eq!(PostAction::from(after), PostAction::Annotated);
                assert_eq!(
                    WaitCondition::from(condition),
                    WaitCondition::Gone {
                        ref_id: Some("@e3".into()),
                        query: None,
                        app: None,
                    }
                );
            }
            other => panic!("expected Wait, got {other:?}"),
        }

        // `desktop wait gone` without --ref or --query must fail parsing, and --ref conflicts
        // with --query / --app so ignored flags are never accepted silently.
        assert!(Cli::try_parse_from(["desktop", "wait", "gone"]).is_err());
        assert!(
            Cli::try_parse_from(["desktop", "wait", "gone", "--ref", "@e3", "--query", "Save"])
                .is_err()
        );
        assert!(
            Cli::try_parse_from(["desktop", "wait", "gone", "--ref", "@e3", "--app", "Notes"])
                .is_err()
        );

        // `visual-change` region (including negative multi-monitor coordinates) + display parses cleanly.
        let cli_vis = Cli::try_parse_from([
            "desktop",
            "wait",
            "visual-change",
            "--region",
            "-500,-20,300,200",
            "--display",
            "1",
        ])
        .unwrap();
        match cli_vis.command {
            Command::Wait { condition, .. } => {
                assert_eq!(
                    WaitCondition::from(condition),
                    WaitCondition::VisualChange {
                        target: ScreenshotTarget::Region {
                            x: -500.0,
                            y: -20.0,
                            width: 300.0,
                            height: 200.0,
                            display: Some(1),
                        }
                    }
                );
            }
            other => panic!("expected Wait, got {other:?}"),
        }

        // Conflicting visual-change target flags are rejected.
        assert!(
            Cli::try_parse_from([
                "desktop",
                "wait",
                "visual-change",
                "--window",
                "101",
                "--app",
                "Notes"
            ])
            .is_err()
        );

        // `release` and `session-end` alias parse with global --session.
        let cli_rel =
            Cli::try_parse_from(["desktop", "--host", "air", "release", "--session", "sid-42"])
                .unwrap();
        assert_eq!(cli_rel.host.as_deref(), Some("air"));
        assert_eq!(cli_rel.session.as_deref(), Some("sid-42"));
        assert!(matches!(cli_rel.command, Command::Release));

        let cli_alias = Cli::try_parse_from(["desktop", "session-end"]).unwrap();
        assert!(cli_alias.session.is_none());
        assert!(matches!(cli_alias.command, Command::Release));

        let cli_resume =
            Cli::try_parse_from(["desktop", "--host", "air", "resume", "--session", "sid-99"])
                .unwrap();
        assert_eq!(cli_resume.host.as_deref(), Some("air"));
        assert_eq!(cli_resume.session.as_deref(), Some("sid-99"));
        assert!(matches!(cli_resume.command, Command::Resume));

        let cli_resume_default = Cli::try_parse_from(["desktop", "resume"]).unwrap();
        assert!(cli_resume_default.session.is_none());
        assert!(matches!(cli_resume_default.command, Command::Resume));
    }

    #[test]
    fn parses_stream_cli_subcommand_and_targets() {
        let cli = Cli::try_parse_from([
            "desktop",
            "--host",
            "pro",
            "stream",
            "--target",
            "app:Notes",
            "--fps",
            "8",
            "--format",
            "png",
            "--out-dir",
            "/tmp/frames",
            "--metadata-only",
            "--min-delta",
            "12",
            "--max-events",
            "5",
        ])
        .unwrap();
        assert_eq!(cli.host.as_deref(), Some("pro"));
        match cli.command {
            Command::Stream {
                target,
                fps,
                format,
                min_delta,
                out_dir,
                metadata_only,
                max_events,
                ..
            } => {
                assert_eq!(
                    target,
                    Some(ScreenshotTarget::App {
                        app: "Notes".into()
                    })
                );
                assert_eq!(fps, 8);
                assert!(matches!(format, CliImageFormat::Png));
                assert_eq!(min_delta, 12);
                assert_eq!(out_dir, Some(PathBuf::from("/tmp/frames")));
                assert!(metadata_only);
                assert_eq!(max_events, Some(5));
            }
            other => panic!("expected Stream, got {other:?}"),
        }

        assert_eq!(
            parse_stream_target("display").unwrap(),
            ScreenshotTarget::Display { index: None }
        );
        assert_eq!(
            parse_stream_target("display:1").unwrap(),
            ScreenshotTarget::Display { index: Some(1) }
        );
        assert_eq!(
            parse_stream_target("window:101").unwrap(),
            ScreenshotTarget::Window { window_id: 101 }
        );
        assert_eq!(
            parse_stream_target("window:w202").unwrap(),
            ScreenshotTarget::Window { window_id: 202 }
        );
        assert_eq!(
            parse_stream_target("region:10,20,300,200").unwrap(),
            ScreenshotTarget::Region {
                x: 10.0,
                y: 20.0,
                width: 300.0,
                height: 200.0,
                display: None,
            }
        );

        // Out-of-range FPS and conflicting targets are rejected at parse time.
        assert!(Cli::try_parse_from(["desktop", "stream", "--fps", "0"]).is_err());
        assert!(Cli::try_parse_from(["desktop", "stream", "--fps", "11"]).is_err());
        assert!(
            Cli::try_parse_from(["desktop", "stream", "--target", "display", "--app", "Notes"])
                .is_err()
        );
    }

    #[test]
    fn parses_act_dry_run_cli_flag() {
        let parsed = Cli::try_parse_from([
            "desktop",
            "act",
            "--dry-run",
            r#"[{"op":"click","ref":"@e3","confirm":true}]"#,
        ])
        .unwrap();
        match parsed.command {
            Command::Act {
                steps_json,
                dry_run,
                release_after,
                ..
            } => {
                assert!(dry_run);
                assert!(!release_after);
                let steps: Vec<ActionStep> = serde_json::from_str(&steps_json).unwrap();
                assert_eq!(steps.len(), 1);
                assert!(steps[0].confirm());
            }
            other => panic!("expected Act, got {other:?}"),
        }
    }

    #[test]
    fn parses_snapshot_bounds_and_include_bounds_alias() {
        let default_snap = Cli::try_parse_from(["desktop", "snapshot"]).unwrap();
        assert!(matches!(
            default_snap.command,
            Command::Snapshot { bounds: false, .. }
        ));

        let with_bounds = Cli::try_parse_from(["desktop", "snapshot", "--bounds"]).unwrap();
        assert!(matches!(
            with_bounds.command,
            Command::Snapshot { bounds: true, .. }
        ));

        let with_alias = Cli::try_parse_from(["desktop", "snapshot", "--include-bounds"]).unwrap();
        assert!(matches!(
            with_alias.command,
            Command::Snapshot { bounds: true, .. }
        ));
    }

    #[test]
    fn parses_copilot_cli_subcommands() {
        let ask = Cli::try_parse_from([
            "desktop",
            "copilot",
            "ask",
            "Summarize open PRs",
            "--host",
            "pro",
            "--model",
            "gemini-4-neon",
            "--effort",
            "high",
            "--agy-bin",
            "/opt/homebrew/bin/agy",
            "--cwd",
            "/tmp/workspace",
            "--unsafe-skip-permissions",
            "--timeout-ms",
            "45000",
            "--no-visual",
            "--json",
        ])
        .unwrap();
        assert_eq!(ask.host.as_deref(), Some("pro"));
        assert!(ask.json);
        match ask.command {
            Command::Copilot {
                action:
                    CopilotSubcommand::Ask {
                        prompt,
                        model,
                        effort,
                        agy_bin,
                        cwd,
                        sandbox_mode,
                        unsafe_skip_permissions,
                        timeout_ms,
                        no_visual,
                    },
                ..
            } => {
                assert_eq!(prompt, "Summarize open PRs");
                assert_eq!(model.as_deref(), Some("gemini-4-neon"));
                assert_eq!(effort.map(LlmEffort::from), Some(LlmEffort::High));
                assert_eq!(agy_bin, Some(PathBuf::from("/opt/homebrew/bin/agy")));
                assert_eq!(cwd, Some(PathBuf::from("/tmp/workspace")));
                assert!(sandbox_mode.is_none());
                assert!(unsafe_skip_permissions);
                assert_eq!(timeout_ms, Some(45_000));
                assert!(no_visual);
            }
            other => panic!("expected Copilot Ask, got {other:?}"),
        }

        let hud = Cli::try_parse_from([
            "desktop",
            "copilot",
            "hud",
            "--host",
            "air",
            "--hotkey",
            "option+space",
            "--model",
            "gemini-4-carbon",
            "--effort",
            "medium",
            "--agy-bin",
            "/usr/local/bin/agy",
            "--cwd",
            "/tmp/hud-cwd",
        ])
        .unwrap();
        assert_eq!(hud.host.as_deref(), Some("air"));
        match hud.command {
            Command::Copilot {
                action:
                    CopilotSubcommand::Hud {
                        hotkey,
                        model,
                        effort,
                        agy_bin,
                        cwd,
                        sandbox_mode,
                        unsafe_skip_permissions,
                    },
                ..
            } => {
                assert_eq!(hotkey.as_deref(), Some("option+space"));
                assert_eq!(model.as_deref(), Some("gemini-4-carbon"));
                assert_eq!(effort.map(LlmEffort::from), Some(LlmEffort::Medium));
                assert_eq!(agy_bin, Some(PathBuf::from("/usr/local/bin/agy")));
                assert_eq!(cwd, Some(PathBuf::from("/tmp/hud-cwd")));
                assert!(sandbox_mode.is_none());
                assert!(!unsafe_skip_permissions);
            }
            other => panic!("expected Copilot Hud, got {other:?}"),
        }

        let hud_review =
            Cli::try_parse_from(["desktop", "copilot", "hud", "--sandbox-mode", "review"]).unwrap();
        assert!(matches!(
            hud_review.command,
            Command::Copilot {
                action: CopilotSubcommand::Hud {
                    sandbox_mode: Some(CliSandboxMode::Review),
                    unsafe_skip_permissions: false,
                    ..
                },
                ..
            }
        ));

        let ask_bypass = Cli::try_parse_from([
            "desktop",
            "copilot",
            "ask",
            "--sandbox-mode",
            "bypass",
            "hi",
        ])
        .unwrap();
        assert!(matches!(
            ask_bypass.command,
            Command::Copilot {
                action: CopilotSubcommand::Ask {
                    sandbox_mode: Some(CliSandboxMode::Bypass),
                    ..
                },
                ..
            }
        ));

        let start = Cli::try_parse_from(["desktop", "copilot", "start", "--json"]).unwrap();
        assert!(start.json);
        assert!(matches!(
            start.command,
            Command::Copilot {
                action: CopilotSubcommand::Start,
                ..
            }
        ));

        let stop = Cli::try_parse_from(["desktop", "copilot", "stop"]).unwrap();
        assert!(!stop.json);
        assert!(matches!(
            stop.command,
            Command::Copilot {
                action: CopilotSubcommand::Stop,
                ..
            }
        ));

        let restart = Cli::try_parse_from(["desktop", "copilot", "restart", "--json"]).unwrap();
        assert!(restart.json);
        assert!(matches!(
            restart.command,
            Command::Copilot {
                action: CopilotSubcommand::Restart,
                ..
            }
        ));

        let state = Cli::try_parse_from(["desktop", "copilot", "state", "--json"]).unwrap();
        assert!(state.json);
        assert!(matches!(
            state.command,
            Command::Copilot {
                action: CopilotSubcommand::State,
                ..
            }
        ));

        let reset = Cli::try_parse_from(["desktop", "copilot", "reset"]).unwrap();
        assert!(matches!(
            reset.command,
            Command::Copilot {
                action: CopilotSubcommand::Reset,
                ..
            }
        ));

        let reload = Cli::try_parse_from(["desktop", "copilot", "reload"]).unwrap();
        assert!(matches!(
            reload.command,
            Command::Copilot {
                action: CopilotSubcommand::Reload { restart: false },
                ..
            }
        ));

        let reload_restart =
            Cli::try_parse_from(["desktop", "copilot", "reload", "--restart", "--json"]).unwrap();
        assert!(reload_restart.json);
        assert!(matches!(
            reload_restart.command,
            Command::Copilot {
                action: CopilotSubcommand::Reload { restart: true },
                ..
            }
        ));

        let notify = Cli::try_parse_from([
            "desktop",
            "copilot",
            "notify",
            "--title",
            "Build finished",
            "--body",
            "All checks passed",
            "--subtitle",
            "agent-desktop",
            "--sound",
            "--json",
        ])
        .unwrap();
        assert!(notify.json);
        assert!(matches!(
            notify.command,
            Command::Copilot {
                action: CopilotSubcommand::Notify {
                    ref title,
                    ref body,
                    subtitle: Some(ref subtitle),
                    sound: true,
                    toast: false,
                    no_badge: false,
                },
                ..
            } if title == "Build finished"
                && body == "All checks passed"
                && subtitle == "agent-desktop"
        ));

        let notify_minimal = Cli::try_parse_from([
            "desktop",
            "copilot",
            "notify",
            "--title",
            "Ping",
            "--body",
            "Ready for review",
        ])
        .unwrap();
        assert!(matches!(
            notify_minimal.command,
            Command::Copilot {
                action: CopilotSubcommand::Notify {
                    ref title,
                    ref body,
                    subtitle: None,
                    sound: false,
                    toast: false,
                    no_badge: false,
                },
                ..
            } if title == "Ping" && body == "Ready for review"
        ));

        // Missing required --title or --body must fail parsing.
        assert!(Cli::try_parse_from(["desktop", "copilot", "notify", "--title", "Only"]).is_err());
        assert!(Cli::try_parse_from(["desktop", "copilot", "notify", "--body", "Only"]).is_err());

        let mem_show = Cli::try_parse_from(["desktop", "copilot", "memory", "show"]).unwrap();
        assert!(matches!(
            mem_show.command,
            Command::Copilot {
                action: CopilotSubcommand::Memory {
                    action: CopilotMemorySubcommand::Show
                },
                ..
            }
        ));

        let mem_rule = Cli::try_parse_from([
            "desktop",
            "copilot",
            "memory",
            "add-rule",
            "Prefer Guide Mode over clicking in browsers",
        ])
        .unwrap();
        assert!(matches!(
            mem_rule.command,
            Command::Copilot {
                action: CopilotSubcommand::Memory {
                    action: CopilotMemorySubcommand::AddRule { ref rule }
                },
                ..
            } if rule == "Prefer Guide Mode over clicking in browsers"
        ));

        let mem_playbooks =
            Cli::try_parse_from(["desktop", "copilot", "memory", "playbooks"]).unwrap();
        assert!(matches!(
            mem_playbooks.command,
            Command::Copilot {
                action: CopilotSubcommand::Memory {
                    action: CopilotMemorySubcommand::Playbooks
                },
                ..
            }
        ));

        let mem_search = Cli::try_parse_from([
            "desktop",
            "copilot",
            "memory",
            "search",
            "overlay clamp",
            "--app",
            "Notes",
            "--host",
            "pro",
            "--limit",
            "3",
        ])
        .unwrap();
        assert_eq!(mem_search.host.as_deref(), Some("pro"));
        assert!(matches!(
            mem_search.command,
            Command::Copilot {
                action: CopilotSubcommand::Memory {
                    action: CopilotMemorySubcommand::Search {
                        ref query,
                        app: Some(ref app),
                        limit: 3,
                    }
                },
                ..
            } if query == "overlay clamp" && app == "Notes"
        ));

        // Omitting --host on memory search keeps host None (search across all hosts).
        let mem_search_all =
            Cli::try_parse_from(["desktop", "copilot", "memory", "search", "ci"]).unwrap();
        assert_eq!(mem_search_all.host, None);

        let mem_events = Cli::try_parse_from([
            "desktop",
            "copilot",
            "memory",
            "events",
            "--kind",
            "t3_thread_status",
            "--thread-id",
            "t3-123",
            "--limit",
            "15",
        ])
        .unwrap();
        assert!(matches!(
            mem_events.command,
            Command::Copilot {
                action: CopilotSubcommand::Memory {
                    action: CopilotMemorySubcommand::Events {
                        kind: Some(ref kind),
                        thread_id: Some(ref thread_id),
                        limit: 15,
                    }
                },
                ..
            } if kind == "t3_thread_status" && thread_id == "t3-123"
        ));

        let mem_recent_default =
            Cli::try_parse_from(["desktop", "copilot", "memory", "recent"]).unwrap();
        assert!(matches!(
            mem_recent_default.command,
            Command::Copilot {
                action: CopilotSubcommand::Memory {
                    action: CopilotMemorySubcommand::Recent {
                        since_id: None,
                        limit: 20,
                    }
                },
                ..
            }
        ));

        let mem_recent_custom = Cli::try_parse_from([
            "desktop",
            "copilot",
            "memory",
            "recent",
            "--since-id",
            "42",
            "--limit",
            "50",
            "--json",
        ])
        .unwrap();
        assert!(mem_recent_custom.json);
        assert!(matches!(
            mem_recent_custom.command,
            Command::Copilot {
                action: CopilotSubcommand::Memory {
                    action: CopilotMemorySubcommand::Recent {
                        since_id: Some(42),
                        limit: 50,
                    }
                },
                ..
            }
        ));

        // Negative --since-id parses so runtime validation can emit an actionable error.
        let mem_recent_neg =
            Cli::try_parse_from(["desktop", "copilot", "memory", "recent", "--since-id", "-1"])
                .unwrap();
        assert!(matches!(
            mem_recent_neg.command,
            Command::Copilot {
                action: CopilotSubcommand::Memory {
                    action: CopilotMemorySubcommand::Recent {
                        since_id: Some(-1),
                        limit: 20,
                    }
                },
                ..
            }
        ));
    }

    #[test]
    fn parses_screenshot_max_width_cli_flag() {
        let omitted = Cli::try_parse_from(["desktop", "screenshot"]).unwrap();
        assert!(matches!(
            omitted.command,
            Command::Screenshot {
                max_width: None,
                ..
            }
        ));

        for valid in [0u32, 64, 1280, 8192] {
            let parsed =
                Cli::try_parse_from(["desktop", "screenshot", "--max-width", &valid.to_string()])
                    .unwrap_or_else(|e| panic!("expected --max-width {valid} to parse: {e}"));
            assert!(matches!(
                parsed.command,
                Command::Screenshot {
                    max_width: Some(w),
                    ..
                } if w == valid
            ));
        }

        for invalid in ["1", "63", "8193", "abc", "-1"] {
            assert!(
                Cli::try_parse_from(["desktop", "screenshot", "--max-width", invalid]).is_err(),
                "--max-width {invalid} should be rejected"
            );
        }
    }

    #[test]
    fn parses_copilot_voice_subcommands() {
        let setup = Cli::try_parse_from([
            "desktop",
            "copilot",
            "voice",
            "setup",
            "--skip-model-download",
            "--json",
        ])
        .unwrap();
        assert!(setup.json);
        assert!(matches!(
            setup.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Setup {
                        skip_model_download: true,
                        check_only: false,
                        force: false,
                        stt_only: false,
                        tts_only: false,
                        models_dir: None,
                    }
                },
                ..
            }
        ));

        let check_only_setup = Cli::try_parse_from([
            "desktop",
            "copilot",
            "voice",
            "setup",
            "--check-only",
            "--tts-only",
        ])
        .unwrap();
        assert!(matches!(
            check_only_setup.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Setup {
                        skip_model_download: false,
                        check_only: true,
                        force: false,
                        stt_only: false,
                        tts_only: true,
                        models_dir: None,
                    }
                },
                ..
            }
        ));

        let force_setup = Cli::try_parse_from([
            "desktop",
            "copilot",
            "voice",
            "setup",
            "--force",
            "--tts-only",
        ])
        .unwrap();
        assert!(matches!(
            force_setup.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Setup {
                        skip_model_download: false,
                        check_only: false,
                        force: true,
                        stt_only: false,
                        tts_only: true,
                        models_dir: None,
                    }
                },
                ..
            }
        ));

        for invalid_force_args in [
            [
                "desktop",
                "copilot",
                "voice",
                "setup",
                "--check-only",
                "--force",
            ],
            [
                "desktop",
                "copilot",
                "voice",
                "setup",
                "--skip-model-download",
                "--force",
            ],
            [
                "desktop",
                "copilot",
                "voice",
                "setup",
                "--stt-only",
                "--force",
            ],
        ] {
            assert!(
                Cli::try_parse_from(invalid_force_args).is_err(),
                "{invalid_force_args:?} must conflict"
            );
        }

        let stt_setup = Cli::try_parse_from([
            "desktop",
            "copilot",
            "voice",
            "setup",
            "--stt-only",
            "--models-dir",
            "/tmp/stt-models",
        ])
        .unwrap();
        assert!(matches!(
            stt_setup.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Setup {
                        skip_model_download: false,
                        check_only: false,
                        force: false,
                        stt_only: true,
                        tts_only: false,
                        models_dir: Some(_),
                    }
                },
                ..
            }
        ));

        let test_cmd = Cli::try_parse_from([
            "desktop",
            "copilot",
            "voice",
            "test",
            "--tts-text",
            "Task 53 finished. 任务53已完成。",
            "--steps",
            "10",
            "--no-audio",
            "--out-wav",
            "/tmp/sample.wav",
        ])
        .unwrap();
        assert!(matches!(
            test_cmd.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Test {
                        tts_text: Some(ref tts_text),
                        wav: None,
                        mic: false,
                        duration_secs: None,
                        models_dir: None,
                        steps: Some(10),
                        no_normalize_digits: false,
                        no_audio: true,
                        out_wav: Some(_),
                    }
                },
                ..
            } if tts_text == "Task 53 finished. 任务53已完成。"
        ));

        let wav_test = Cli::try_parse_from([
            "desktop",
            "copilot",
            "voice",
            "test",
            "--wav",
            "/tmp/clip.wav",
            "--models-dir",
            "/tmp/models",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            wav_test.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Test {
                        tts_text: None,
                        wav: Some(_),
                        mic: false,
                        models_dir: Some(_),
                        ..
                    }
                },
                ..
            }
        ));

        let mic_test = Cli::try_parse_from([
            "desktop",
            "copilot",
            "voice",
            "test",
            "--mic",
            "--duration",
            "7",
        ])
        .unwrap();
        assert!(matches!(
            mic_test.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Test {
                        tts_text: None,
                        wav: None,
                        mic: true,
                        duration_secs: Some(7),
                        ..
                    }
                },
                ..
            }
        ));

        let status = Cli::try_parse_from(["desktop", "copilot", "voice", "status"]).unwrap();
        assert!(matches!(
            status.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Status
                },
                ..
            }
        ));

        let stop = Cli::try_parse_from(["desktop", "copilot", "voice", "stop"]).unwrap();
        assert!(matches!(
            stop.command,
            Command::Copilot {
                action: CopilotSubcommand::Voice {
                    action: CopilotVoiceSubcommand::Stop
                },
                ..
            }
        ));

        let dictate_status = Cli::try_parse_from(["desktop", "dictate", "--status"]).unwrap();
        assert!(matches!(
            dictate_status.command,
            Command::Dictate {
                status: true,
                dry_run: false,
                ..
            }
        ));

        let dictate_once = Cli::try_parse_from([
            "desktop",
            "dictate",
            "--dry-run",
            "--duration",
            "8",
            "--method",
            "type",
            "--trailing-space",
        ])
        .unwrap();
        assert!(matches!(
            dictate_once.command,
            Command::Dictate {
                action: None,
                status: false,
                dry_run: true,
                duration_secs: Some(8),
                method: Some(CliDictationMethod::Type),
                trailing_space: true,
                ..
            }
        ));

        let dictate_history = Cli::try_parse_from([
            "desktop", "dictate", "history", "--limit", "15", "--search", "notes", "--full",
        ])
        .unwrap();
        assert!(matches!(
            dictate_history.command,
            Command::Dictate {
                action: Some(DictateSubcommand::History {
                    limit: 15,
                    search: Some(ref q),
                    full: true,
                }),
                ..
            } if q == "notes"
        ));

        let dictate_copy_last = Cli::try_parse_from(["desktop", "dictate", "copy"]).unwrap();
        assert!(matches!(
            dictate_copy_last.command,
            Command::Dictate {
                action: Some(DictateSubcommand::Copy {
                    id: None,
                    stdout: false,
                }),
                ..
            }
        ));

        let dictate_copy_id =
            Cli::try_parse_from(["desktop", "dictate", "copy", "42", "--stdout"]).unwrap();
        assert!(matches!(
            dictate_copy_id.command,
            Command::Dictate {
                action: Some(DictateSubcommand::Copy {
                    id: Some(42),
                    stdout: true,
                }),
                ..
            }
        ));

        let dictate_clear = Cli::try_parse_from(["desktop", "dictate", "clear"]).unwrap();
        assert!(matches!(
            dictate_clear.command,
            Command::Dictate {
                action: Some(DictateSubcommand::Clear),
                ..
            }
        ));

        assert!(
            Cli::try_parse_from(["desktop", "dictate", "history", "--history-path", "   "])
                .is_err(),
            "whitespace-only --history-path must be rejected at CLI parse boundary"
        );

        // Pillar 1 wait subcommands (including JSON array `any-of`) and `--after diff` parse without panicking.
        let wait_any = Cli::try_parse_from([
            "desktop",
            "wait",
            "--after",
            "diff",
            "any-of",
            r#"[{"kind":"settled","quiet_ms":200},{"kind":"title_changed","app":"Notes"}]"#,
        ])
        .unwrap();
        match wait_any.command {
            Command::Wait {
                after, condition, ..
            } => {
                assert_eq!(PostAction::from(after), PostAction::Diff);
                let cond = WaitCondition::from(condition);
                assert!(matches!(
                    cond,
                    WaitCondition::AnyOf { ref conditions } if conditions.len() == 2
                ));
            }
            other => panic!("expected Wait, got {other:?}"),
        }

        // Pillar 4 browser fast lane policy CLI flags parse cleanly and reject conflicting --enable/--disable.
        let browser_enable = Cli::try_parse_from([
            "desktop",
            "policy",
            "browser",
            "--enable",
            "--deny-origin",
            "https://*.bank.example",
            "--allow-origin",
            "http://localhost:*",
            "--redact-secrets",
            "true",
        ])
        .unwrap();
        match browser_enable.command {
            Command::Policy {
                action:
                    Some(PolicyAction::Browser {
                        enable,
                        disable,
                        redact_secrets,
                        allow_origins,
                        deny_origins,
                    }),
            } => {
                assert!(enable);
                assert!(!disable);
                assert_eq!(redact_secrets, Some(true));
                assert_eq!(allow_origins, vec!["http://localhost:*"]);
                assert_eq!(deny_origins, vec!["https://*.bank.example"]);
            }
            other => panic!("expected Policy::Browser, got {other:?}"),
        }
        assert!(
            Cli::try_parse_from(["desktop", "policy", "browser", "--enable", "--disable"]).is_err()
        );
    }

    #[test]
    fn default_log_filter_enables_info_for_copilot_hud_and_respects_rust_log_override() {
        let hud_cli = Cli::try_parse_from(["desktop", "copilot", "hud"]).unwrap();
        assert_eq!(
            default_log_filter_for_command(&hud_cli.command),
            DEFAULT_COPILOT_HUD_LOG_FILTER
        );
        let default_hud = build_env_filter(None, &hud_cli.command);
        assert_eq!(
            default_hud.to_string(),
            EnvFilter::new(DEFAULT_COPILOT_HUD_LOG_FILTER).to_string()
        );

        let override_hud = build_env_filter(Some("debug"), &hud_cli.command);
        assert_eq!(override_hud.to_string(), "debug");

        let status_cli = Cli::try_parse_from(["desktop", "status"]).unwrap();
        assert_eq!(
            default_log_filter_for_command(&status_cli.command),
            DEFAULT_CLI_LOG_FILTER
        );
        let default_status = build_env_filter(None, &status_cli.command);
        assert_eq!(default_status.to_string(), DEFAULT_CLI_LOG_FILTER);
    }

    fn sample_lease(
        owner: &str,
        session_id: &str,
        output_name: Option<&str>,
        display_index: Option<u32>,
    ) -> desktop_proto::LeaseInfo {
        let now = chrono::Utc::now();
        desktop_proto::LeaseInfo {
            session_id: session_id.into(),
            owner: owner.into(),
            acquired_at: now,
            expires_at: now + chrono::Duration::minutes(10),
            apps: None,
            output_name: output_name.map(str::to_string),
            display_index,
        }
    }

    fn sample_host_status(
        active_lease: Option<desktop_proto::LeaseInfo>,
        isolated_sessions: Vec<desktop_proto::LeaseInfo>,
    ) -> HostStatus {
        HostStatus {
            host: "demo-linux".into(),
            os: "linux".into(),
            version: "0.1.0".into(),
            screen_state: desktop_proto::ScreenState::Unlocked,
            permissions: desktop_proto::PermissionsStatus {
                accessibility: true,
                screen_recording: true,
            },
            policy_mode: PolicyMode::Open,
            active_lease,
            displays: 2,
            isolated_sessions,
        }
    }

    #[test]
    fn format_status_omits_isolated_section_when_empty() {
        let empty = sample_host_status(None, vec![]);
        assert_eq!(
            format_status(&empty),
            concat!(
                "host: demo-linux (linux) · desktopd 0.1.0\n",
                "screen: Unlocked · displays: 2\n",
                "permissions: accessibility=true, screen_recording=true\n",
                "policy: Open\n",
                "active lease: none",
            )
        );

        let with_primary = sample_host_status(
            Some(sample_lease("alice", "sess-primary", None, None)),
            vec![],
        );
        assert_eq!(
            format_status(&with_primary),
            concat!(
                "host: demo-linux (linux) · desktopd 0.1.0\n",
                "screen: Unlocked · displays: 2\n",
                "permissions: accessibility=true, screen_recording=true\n",
                "policy: Open\n",
                "active lease: alice (sess-primary)",
            )
        );
    }

    #[test]
    fn format_status_lists_active_isolated_sessions() {
        let status = sample_host_status(
            None,
            vec![
                sample_lease("worker-1", "sess-iso-1", Some("AD-11111111"), Some(1)),
                sample_lease("worker-2", "sess-iso-2", Some("AD-22222222"), None),
                sample_lease("worker-3", "sess-iso-3", None, None),
            ],
        );
        assert_eq!(
            format_status(&status),
            concat!(
                "host: demo-linux (linux) · desktopd 0.1.0\n",
                "screen: Unlocked · displays: 2\n",
                "permissions: accessibility=true, screen_recording=true\n",
                "policy: Open\n",
                "active lease: none\n",
                "isolated sessions: 3\n",
                "  - worker-1 (sess-iso-1) · output=AD-11111111 (d1)\n",
                "  - worker-2 (sess-iso-2) · output=AD-22222222\n",
                "  - worker-3 (sess-iso-3)",
            )
        );
    }

    #[test]
    fn format_hosts_appends_isolated_count_only_when_non_empty() {
        assert_eq!(format_hosts(&[]), "");

        let hosts = vec![
            HostEntryStatus {
                alias: "local".into(),
                addr: "unix:///tmp/desktopd.sock".into(),
                reachable: true,
                latency_ms: 4,
                status: Some(sample_host_status(None, vec![])),
                error: None,
            },
            HostEntryStatus {
                alias: "linux-iso".into(),
                addr: "https://100.64.0.12:7777".into(),
                reachable: true,
                latency_ms: 8,
                status: Some(sample_host_status(
                    None,
                    vec![sample_lease(
                        "worker-1",
                        "sess-iso-1",
                        Some("AD-11111111"),
                        Some(1),
                    )],
                )),
                error: None,
            },
            HostEntryStatus {
                alias: "linux-box".into(),
                addr: "https://100.64.0.10:7777".into(),
                reachable: true,
                latency_ms: 12,
                status: Some(sample_host_status(
                    Some(sample_lease("alice", "sess-primary", None, None)),
                    vec![
                        sample_lease("worker-1", "sess-iso-1", Some("AD-11111111"), Some(1)),
                        sample_lease("worker-2", "sess-iso-2", Some("AD-22222222"), None),
                    ],
                )),
                error: None,
            },
            HostEntryStatus {
                alias: "peer-off".into(),
                addr: "https://100.64.0.11:7777".into(),
                reachable: false,
                latency_ms: 500,
                status: None,
                error: Some("connection refused".into()),
            },
        ];

        assert_eq!(
            format_hosts(&hosts),
            concat!(
                "local      ONLINE  (  4 ms)  demo-linux              Unlocked       ax=true sc=true  lease=none\n",
                "linux-iso  ONLINE  (  8 ms)  demo-linux              Unlocked       ax=true sc=true  lease=none  isolated=1\n",
                "linux-box  ONLINE  ( 12 ms)  demo-linux              Unlocked       ax=true sc=true  lease=alice  isolated=2\n",
                "peer-off   OFFLINE (500 ms)  https://100.64.0.11:7777  (connection refused)",
            )
        );
    }

    #[test]
    fn global_session_flag_parses_before_and_after_subcommands_and_rejects_blank() {
        use clap::CommandFactory as _;

        let cmd = Cli::command();
        cmd.clone().debug_assert();
        let session_arg = cmd
            .get_arguments()
            .find(|a| a.get_id() == "session")
            .expect("global --session argument should be registered on Cli");
        assert!(session_arg.is_global_set());
        assert_eq!(
            session_arg.get_env(),
            Some(std::ffi::OsStr::new("DESKTOP_SESSION_ID"))
        );

        let before_cases: &[&[&str]] = &[
            &["desktop", "--session", "sid-iso-1", "windows"],
            &["desktop", "--session", "sid-iso-1", "snapshot"],
            &["desktop", "--session", "sid-iso-1", "find", "Save"],
            &["desktop", "--session", "sid-iso-1", "screenshot"],
            &["desktop", "--session", "sid-iso-1", "stream"],
            &["desktop", "--session", "sid-iso-1", "act", "[]"],
            &["desktop", "--session", "sid-iso-1", "read-text"],
            &[
                "desktop",
                "--session",
                "sid-iso-1",
                "menu",
                "Notes",
                "File",
                "New",
            ],
            &[
                "desktop",
                "--session",
                "sid-iso-1",
                "wait",
                "exists",
                "Save",
            ],
            &["desktop", "--session", "sid-iso-1", "overlay", "--clear"],
            &["desktop", "--session", "sid-iso-1", "release"],
            &["desktop", "--session", "sid-iso-1", "session-end"],
            &["desktop", "--session", "sid-iso-1", "resume"],
        ];
        for argv in before_cases {
            let cli = Cli::try_parse_from(*argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert_eq!(
                cli.session.as_deref(),
                Some("sid-iso-1"),
                "pre-subcommand --session failed for {argv:?}"
            );
        }

        let after_cases: &[&[&str]] = &[
            &["desktop", "windows", "--session", "sid-iso-2"],
            &["desktop", "snapshot", "--session", "sid-iso-2"],
            &["desktop", "find", "Save", "--session", "sid-iso-2"],
            &["desktop", "screenshot", "--session", "sid-iso-2"],
            &["desktop", "stream", "--fps", "4", "--session", "sid-iso-2"],
            &["desktop", "act", "[]", "--session", "sid-iso-2"],
            &["desktop", "read-text", "--session", "sid-iso-2"],
            &[
                "desktop",
                "menu",
                "Notes",
                "File",
                "New",
                "--session",
                "sid-iso-2",
            ],
            &[
                "desktop",
                "wait",
                "exists",
                "Save",
                "--session",
                "sid-iso-2",
            ],
            &["desktop", "overlay", "--clear", "--session", "sid-iso-2"],
            &["desktop", "release", "--session", "sid-iso-2"],
            &["desktop", "session-end", "--session", "sid-iso-2"],
            &["desktop", "resume", "--session", "sid-iso-2"],
        ];
        for argv in after_cases {
            let cli = Cli::try_parse_from(*argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert_eq!(
                cli.session.as_deref(),
                Some("sid-iso-2"),
                "post-subcommand --session failed for {argv:?}"
            );
        }

        // Surrounding whitespace is trimmed cleanly.
        let trimmed =
            Cli::try_parse_from(["desktop", "windows", "--session", "  sid-trimmed  "]).unwrap();
        assert_eq!(trimmed.session.as_deref(), Some("sid-trimmed"));

        // Blank or whitespace-only --session is rejected with `--session cannot be empty`.
        for invalid in [
            ["desktop", "--session", "", "windows"].as_slice(),
            ["desktop", "--session", "   ", "stream"].as_slice(),
            ["desktop", "windows", "--session", ""].as_slice(),
            ["desktop", "release", "--session", "  "].as_slice(),
            ["desktop", "resume", "--session", ""].as_slice(),
        ] {
            let err = Cli::try_parse_from(invalid)
                .expect_err(&format!("expected blank --session to fail for {invalid:?}"));
            assert!(
                err.to_string().contains("--session cannot be empty"),
                "unexpected error for {invalid:?}: {err}"
            );
        }
    }

    #[tokio::test]
    async fn apply_explicit_session_validates_and_propagates_session_id_over_uds() {
        use std::sync::Mutex;
        use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
        use tokio::net::UnixListener;

        let dir = tempfile::TempDir::new().unwrap();
        let sock_path = dir.path().join("desktopd.sock");
        let fleet_path = dir.path().join("fleet.toml");

        // Direct validation check on `apply_explicit_session`.
        let validation_client =
            DesktopClient::new_with_fleet(sock_path.clone(), fleet_path.clone(), "cli-test");
        assert!(
            !apply_explicit_session(&validation_client, Some("local"), None)
                .await
                .unwrap()
        );
        for blank in ["", "   ", "\t\n"] {
            let err = apply_explicit_session(&validation_client, Some("local"), Some(blank))
                .await
                .expect_err("blank session must fail");
            assert!(
                err.to_string().contains("--session cannot be empty"),
                "unexpected error for {blank:?}: {err}"
            );
        }

        // Mock UDS daemon recording `(session_id, method_name)` for each incoming RpcRequest.
        type RecordedRpc = (Option<String>, &'static str);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let recorded: Arc<Mutex<Vec<RecordedRpc>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded_srv = Arc::clone(&recorded);
        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let recorded_conn = Arc::clone(&recorded_srv);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    let mut line = String::new();
                    loop {
                        line.clear();
                        let Ok(n) = reader.read_line(&mut line).await else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        let req: desktop_proto::RpcRequest =
                            serde_json::from_str(line.trim()).unwrap();
                        let kind = match &req.method {
                            RpcMethod::Status => "status",
                            RpcMethod::ListWindows(_) => "windows",
                            RpcMethod::Stream(_) => "stream",
                            RpcMethod::SessionEnd => "session_end",
                            RpcMethod::Resume => "resume",
                            _ => "other",
                        };
                        recorded_conn
                            .lock()
                            .unwrap()
                            .push((req.session_id.clone(), kind));

                        let is_stream = matches!(req.method, RpcMethod::Stream(_));
                        let result = match req.method {
                            RpcMethod::Status => RpcResult::Status(sample_host_status(
                                Some(sample_lease("alice", "primary-lease-1", None, None)),
                                vec![],
                            )),
                            RpcMethod::ListWindows(_) => RpcResult::Windows {
                                displays: vec![],
                                windows: vec![],
                            },
                            RpcMethod::Stream(params) => RpcResult::StreamStarted {
                                subscriber_id: 1,
                                target: params.target,
                                max_fps: params.max_fps,
                                format: params.format,
                                metadata_only: params.metadata_only,
                            },
                            RpcMethod::SessionEnd => RpcResult::Released {
                                message: "released".into(),
                            },
                            RpcMethod::Resume => RpcResult::Resumed {
                                was_paused: false,
                                message: "resumed".into(),
                            },
                            other => panic!("unexpected mock RPC method: {other:?}"),
                        };
                        let resp = desktop_proto::RpcResponse::ok(req.id, result);
                        let mut encoded = serde_json::to_string(&resp).unwrap();
                        encoded.push('\n');
                        if write_half.write_all(encoded.as_bytes()).await.is_err() {
                            break;
                        }
                        if is_stream {
                            let ev = StreamEvent::Heartbeat {
                                timestamp: chrono::Utc::now(),
                                active_subscribers: 1,
                                frames_emitted: 0,
                            };
                            let mut ev_line = serde_json::to_string(&ev).unwrap();
                            ev_line.push('\n');
                            let _ = write_half.write_all(ev_line.as_bytes()).await;
                            break;
                        }
                    }
                });
            }
        });

        // 1. Explicit `--session` propagates to RPC (`windows`), `stream`, and `release` without
        //    overwriting with primary-lease `Status` lookup.
        let client_iso = Arc::new(DesktopClient::new_with_fleet(
            sock_path.clone(),
            fleet_path.clone(),
            "cli-test",
        ));
        let has_explicit =
            apply_explicit_session(&client_iso, Some("local"), Some("  iso-sess-1  "))
                .await
                .unwrap();
        assert!(has_explicit);

        run_cli_command(
            &client_iso,
            true,
            Command::Windows { app: None },
            Some("local"),
            None,
            has_explicit,
        )
        .await
        .unwrap();

        run_cli_command(
            &client_iso,
            true,
            Command::Stream {
                target: None,
                display: None,
                window: None,
                app: None,
                fps: DEFAULT_STREAM_FPS,
                format: CliImageFormat::Jpeg,
                min_delta: DEFAULT_STREAM_MIN_DELTA,
                out_dir: None,
                metadata_only: true,
                no_events: false,
                heartbeat_ms: None,
                max_events: Some(1),
            },
            Some("local"),
            None,
            has_explicit,
        )
        .await
        .unwrap();

        run_cli_command(
            &client_iso,
            true,
            Command::Release,
            Some("local"),
            None,
            has_explicit,
        )
        .await
        .unwrap();

        // 2. Omitted `--session` on `release` keeps backward-compatible primary-lease lookup.
        let client_rel_default = Arc::new(DesktopClient::new_with_fleet(
            sock_path.clone(),
            fleet_path.clone(),
            "cli-test",
        ));
        let has_explicit = apply_explicit_session(&client_rel_default, Some("local"), None)
            .await
            .unwrap();
        assert!(!has_explicit);
        run_cli_command(
            &client_rel_default,
            true,
            Command::Release,
            Some("local"),
            None,
            has_explicit,
        )
        .await
        .unwrap();

        // 3. Explicit `--session` on `resume` skips `Status` lookup; omitted `--session` looks up primary lease.
        let client_res_iso = Arc::new(DesktopClient::new_with_fleet(
            sock_path.clone(),
            fleet_path.clone(),
            "cli-test",
        ));
        let has_explicit =
            apply_explicit_session(&client_res_iso, Some("local"), Some("iso-sess-2"))
                .await
                .unwrap();
        run_cli_command(
            &client_res_iso,
            true,
            Command::Resume,
            Some("local"),
            None,
            has_explicit,
        )
        .await
        .unwrap();

        let client_res_default = Arc::new(DesktopClient::new_with_fleet(
            sock_path.clone(),
            fleet_path.clone(),
            "cli-test",
        ));
        let has_explicit = apply_explicit_session(&client_res_default, Some("local"), None)
            .await
            .unwrap();
        run_cli_command(
            &client_res_default,
            true,
            Command::Resume,
            Some("local"),
            None,
            has_explicit,
        )
        .await
        .unwrap();

        server.abort();

        let calls = recorded.lock().unwrap().clone();
        assert_eq!(
            calls,
            vec![
                (Some("iso-sess-1".into()), "windows"),
                (Some("iso-sess-1".into()), "stream"),
                (Some("iso-sess-1".into()), "session_end"),
                (None, "status"),
                (Some("primary-lease-1".into()), "session_end"),
                (Some("iso-sess-2".into()), "resume"),
                (None, "status"),
                (Some("primary-lease-1".into()), "resume"),
            ]
        );
    }
}
