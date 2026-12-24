# agent-desktop

[![CI](https://github.com/syz51/agent-desktop/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/syz51/agent-desktop/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Fast, owner-first Rust computer-use daemon, CLI, and MCP server for controlling macOS and
Linux desktops locally, headlessly (`Xvfb`), and across a private Tailscale fleet.

- **Accessibility-first, vision-ready**: inspects native UI trees (`AXUIElement` on macOS,
  AT-SPI2 on Linux) with compact `@eN` element refs, a scaled `WalkBudget` visit ceiling
  (`max_nodes * 5`, up to `5,000` visits) for dense Chrome/Electron trees, `find`-first MCP
  guidance, native `open_url` (`http://`/`https://` validated across macOS & Linux with
  policy/scope enforcement), and in-memory Set-of-Marks screenshots sized cleanly before
  annotation (`1280` px / Q74 default JPEG, `fit_screenshot` default PNG, optional
  `max_width` / `--max-width`: `0` = native full resolution, `64..=8192` = explicit cap).
- **Live change-gated streaming**: `desktop stream` (local UDS NDJSON and authenticated
  Tailscale HTTP `POST /v1/stream`) fans out live screen frames and UI events (`window_changed`,
  `lease_changed`, `stopped_by_user`) with per-subscriber FPS caps (`1..=10`), 8×8 luma
  visual-delta gating, lazy encoding, and `SCStream` push on macOS.
- **Live Guide Mode overlays**: `overlay` MCP tool and `desktop overlay` CLI draw transparent,
  click-through macOS vector annotations (`box`, `circle`, `arrow`, `pointer`, `callout`)
  targeting `@eN` refs, rects, or points with strict schema validation (`deny_unknown_fields`),
  15 s default TTL (`sticky: true` opt-in), optional dismiss buttons, and `SCContentFilter`
  self-exclusion from screenshots and live display streams.
- **Background-capable**: `focus_mode = "auto" | "background" | "foreground"` uses
  `SCContentFilter(desktopIndependentWindow:)` and semantic actions without stealing focus
  when supported, and 100% isolated headless `Xvfb` sessions on Linux servers.
- **Owner-first interactive safety**: runs unrestricted (`PolicyMode::Open`) by default with
  zero modal nagging, while enabling human-priority physical mouse/keyboard yield-pause by
  default (`yield_on_mouse_move = true`, `mouse_deadband_px = 16.0` in `policy.toml`, macOS
  `Paused (you have control) · Resume | Stop` pill + `resume` MCP/CLI), non-mutating
  `act --dry-run` live on-screen previews, non-blocking per-step `confirm: true` target
  highlights (`Allow | Cancel | Stop` pill), physical double-`Esc` / `Stop` kill-switch,
  JSONL audit trail, and opt-in `deny_apps`, `confirm_apps`, and `redact_passwords` in
  `policy.toml`.
- **Private Tailscale fleet**: routes CLI, MCP, and `/v1/stream` calls seamlessly across your
  own Macs and Linux hosts (`desktop --host <alias> ...`) over `100.64.0.0/10` with
  constant-time 256-bit bearer auth, Tailscale WhoIs verification, and automatic lease release
  on disconnect.
- **Tier 2 Always-On OS Collaborator (`desktop copilot`)**: layered cleanly above `desktopd`
  on top of the official unmodified `agy` CLI over JSON-RPC 2.0 ACP (`agy acp --stdio`) with
  zero idle token burn (0-token background pre-warm on macOS HUD launch/reset + bounded
  remote HTTP MCP readiness settle so Turn 1 never races remote MCP servers like `t3-code`,
  parked between turns), true in-band `session/cancel`
  preserving warm PID & KV cache, hot `Hydrogen` / `Helium` / `Neon` and effort switching
  without process restart, automatic `GEMINI.md` / `AGENTS.md` / skills / MCP (`desktop`,
  `t3-code`, `board`, `gemini-notebook`) inheritance, `AGENT_BOARD_HOOKS=off`, optional
  `CopilotConfig::extra_add_dirs` workspace expansion, expanded Turn 1 MCP cheat-sheet +
  keyboard/AX slide-navigation rule, structured `session/request_permission` allowlist +
  interactive macOS HUD Allow/Deny approval bar, lean 4-tier memory (`profile.md`, lazy
  `playbooks/*.md`, `desk_state.json` with `recent_files`/`last_thread_id` working context,
  spilled `t3_project_list` -> `known_t3_projects` parsing, and auto-pruned `active_threads`
  excluding missing-status read results and `thread:subagent:*` with `10m` terminal TTL /
  max `8` cap, plus on-demand SQLite FTS5 `history.db` queried via
  `memory recent|search|events` with passive WAL checkpointing), zero-token background
  `ThreadWatcher` (terminal/attention-only event filtering with silent
  `preparing->running` / `starting->running` state updates + opt-in
  `DESKTOP_COPILOT_NOTIFY_ON_COMPLETE=1` native banners alongside `desktop copilot notify`),
  and a frosted-glass draggable macOS Menu-Bar (`◈`) + `Option+Space` Spotlight HUD with
  live 1 Hz elapsed turn timer + step counter.

Architecture and protocol design live in [`docs/DESIGN.md`](docs/DESIGN.md).

## Architecture

| Crate / Binary | Role |
|---|---|
| `desktopd` (`crates/desktop-daemon`) | Persistent per-machine daemon (`0600` local UDS RPC + NDJSON push streams, optional Tailscale HTTP `/v1/rpc`, `/v1/screenshot`, `/v1/stream`) |
| `desktop` (`crates/desktop`) | Thin CLI + 14-tool stdio MCP server (`desktop mcp` via `rmcp`) + `desktop stream` NDJSON client + `desktop copilot` CLI & macOS HUD coordinator |
| `desktop-proto` (`crates/desktop-proto`) | Wire types, stream/overlay/dry-run schemas, validation, coordinate mapping, macOS/X11 key tables, fleet config |
| `desktop-core` (`crates/desktop-core`) | Session leases, opt-in policy engine, `StreamHub`, `YieldPause`, `EscKillSwitch`, batch action + `dry_run`/confirm runner, tree search, Set-of-Marks annotator, audit log |
| `desktop-copilot` (`crates/desktop-copilot`) | Pure-Rust (`#![forbid(unsafe_code)]`) Tier 2 Always-On OS Collaborator: warm official `agy acp --stdio` JSON-RPC 2.0 session (`AgyStreamSession`, in-band `session/cancel`, hot model/effort switching, scoped `session/request_permission` allowlist + interactive approval hook, `AGENT_BOARD_HOOKS=off`, real token/cache & phase telemetry), 4-tier memory (`profile.md`, lazy playbooks, `desk_state.json`, SQLite FTS5 `history.db` with passive WAL checkpointing), local `t3`/`board` runner, zero-token `ThreadWatcher` |
| `desktop-macos` (`crates/desktop-macos`) | Native macOS backend (`AXUIElement`, `ScreenCaptureKit` warm `SCStream` + overlay self-exclusion, `CGEvent`, `IOKit`, `AppKit` Stop/Pause/Confirm pill, Guide Mode overlays, and frosted-glass draggable Menu-Bar `◈` + `Option+Space` Copilot HUD with live elapsed timer/step counter & inline Allow/Deny bar) |
| `desktop-linux` (`crates/desktop-linux`) | Pure-Rust (`#![forbid(unsafe_code)]`) Linux backend (`x11rb` X11/RandR/XTest, authenticated `Xvfb`, AT-SPI2 via `zbus`, Wayland portal/`grim`) |

## Install

### Homebrew (macOS and Linux)

```sh
brew tap syz51/tap
brew trust --formula syz51/tap/agent-desktop
brew install syz51/tap/agent-desktop
```

> Omit `brew trust` on older Homebrew versions that do not provide it. On macOS, if you want
> persistent TCC permissions across upgrades, use the signed app bundle flow in Quick Start below.

### Prebuilt Release Archives

Tagged [releases](https://github.com/syz51/agent-desktop/releases) ship `desktop` and
`desktopd` archives for macOS (Apple silicon and Intel) and Linux (`x86_64` and `aarch64`)
with a `SHA256SUMS` file and GitHub build provenance attestations:

```sh
shasum -a 256 --check --ignore-missing SHA256SUMS
gh release verify-asset v<version> agent-desktop-<version>-<target>.tar.gz --repo syz51/agent-desktop
gh attestation verify agent-desktop-<version>-<target>.tar.gz --repo syz51/agent-desktop   # optional
tar -xzf agent-desktop-<version>-<target>.tar.gz
```

## Quick Start

### macOS (from source, with stable TCC signing)

```sh
# 1. Create a persistent local self-signed Code Signing cert (once per Mac)
./packaging/macos/setup-signing.sh

# 2. Build, sign, install /Applications/AgentDesktop.app, and start the LaunchAgent
./packaging/macos/build-app.sh

#    Optional: also install & start the macOS Copilot HUD LaunchAgent
#    (~/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist, Option+Space / Menu Bar ◈)
./packaging/macos/build-app.sh --copilot

# 3. Register Accessibility & Screen Recording permissions if prompted, then verify
desktop grant
desktop doctor
```

### Linux / Headless Server

```sh
# Interactive X11 / Wayland desktop (installs ~/.local/bin/{desktop,desktopd} + desktopd.service)
./packaging/linux/install-linux.sh

# Or 24/7 headless Linux server/VPS with private authenticated Xvfb display (requires `xvfb`)
./packaging/linux/install-linux.sh --xvfb

# Verify daemon health and detected session capabilities
desktop doctor
```

### Tailscale Fleet

```sh
# Initialize a 0600 bearer token and starter ~/.config/agent-desktop/fleet.toml
desktop fleet init

# Copy ~/.config/agent-desktop/token (0600) to peer machines, add [hosts.<alias>] entries,
# restart desktopd, then inspect reachability and latency across your fleet:
desktop hosts
desktop --host <alias> windows
```

### Live Streaming, Guide Overlays & Interactive Safety (macOS)

```sh
# Capture a screenshot with default 1280px/Q74 JPEG sizing, explicit --max-width, or full native (--max-width 0)
desktop screenshot --window 108 --annotate --out /tmp/annotated.jpg
desktop screenshot --display 0 --format png --max-width 0 --out /tmp/native.png

# Stream change-gated frames and UI events as NDJSON (or save frames with --out-dir)
desktop stream --target display --fps 4 --metadata-only --max-events 10

# Render a click-through Guide Mode callout (15s default TTL, --sticky opt-in, auto-excluded from screenshots & streams)
desktop overlay --ref @e3 --style callout --label "Click Save" --color blue --ttl-ms 8000 --dismissible
desktop overlay --clear

# Open an http(s) URL natively or preview a multi-step action batch without mutating desktop state
desktop act '[{"op":"open_url","url":"https://example.com"}]'
desktop act --dry-run '[{"op":"click","ref":"@e3"},{"op":"set_text","ref":"@e2","text":"hello","confirm":true}]'

# Resume a control session soft-paused by physical mouse/keyboard movement
desktop resume
```

### Tier 2 Always-On Copilot (`desktop copilot`)

Runs strictly on demand (**0 idle LLM tokens**) via a warm persistent official `agy` CLI
JSON-RPC 2.0 ACP session (`AGENT_BOARD_HOOKS=off BOARD_AGENT=antigravity:copilot-<host> agy acp --stdio --add-dir <memory_dir>`, with ambient session env vars scrubbed and optional `extra_add_dirs` from `copilot.toml`),
automatically inheriting your `GEMINI.md`, repo `AGENTS.md`, skills, and configured MCP
servers (`desktop`, `t3-code`, `board`, `gemini-notebook`). On macOS HUD startup and after
**Reset**, completes a 0-token background `prewarm` (`initialize` → `session/new` →
`session/set_config_option`), and on cold spawns waits only the remaining portion of a
bounded `2.5 s` HTTP MCP readiness settle window when `~/.gemini/config/mcp_config.json`
enables remote HTTP MCP servers (0 ms delay once pre-warmed or when no HTTP MCP is enabled).
Configures `model`, `thought_level`,
and `mode = "auto"` over `session/set_config_option` so hot switching between `Hydrogen`
(`gemini-4-hydrogen`), `Helium` (`gemini-helium`), and `Neon` (`gemini-4-neon`) and true
in-band cancellation (`session/cancel`) keep the warm process and server-side KV cache alive
without restarting `agy acp`. Enforces a scoped `session/request_permission` allowlist
(trusted MCP servers, read-only inspection tools, and writes inside `memory_dir`) while routing
other tool requests to an inline **Allow / Deny** approval bar in the macOS HUD (and safely
denying headless unless `--unsafe-skip-permissions` is explicitly passed). Turn 1 injects an
expanded inline MCP cheat-sheet (`board`, `t3-code`, `desktop`), keyboard/AX slide-navigation
guidance, and zero-vision focused-window metadata, maintains lean 4-tier memory under
`~/.config/agent-desktop/copilot/` (`profile.md`, lazy `playbooks/*.md`, `desk_state.json`
with `recent_files`/`last_thread_id` cross-session working context, spilled `t3_project_list`
parsing into `known_t3_projects`, and auto-pruned `active_threads` excluding missing-status
entries and `thread:subagent:*` with `10m` terminal TTL / max `8`, plus on-demand SQLite FTS5
`history.db` persisting completed/cancelled/failed turns with passive WAL checkpointing), and
runs a zero-token background `ThreadWatcher` that parks at 0% idle CPU when no tracked T3
threads are active, silently updates `desk_state.json` on non-terminal transitions
(`preparing -> running`, `starting -> running`), records `history.db::events` only on
terminal/attention transitions, and supports opt-in native completion banners via
`DESKTOP_COPILOT_NOTIFY_ON_COMPLETE=1`. On macOS, `desktop copilot hud` presents a
frosted-glass draggable Spotlight HUD with a live spinner, 1 Hz elapsed turn timer + step
counter (`Working · 12s · step 4`), inline permission approval strip, ordered tool/step
trace, streaming replies, real context/cached token counts, hot model switcher, **Pin**,
**Copy**, and **Reset**.

To let Copilot query all T3 Code projects, `"No project"` threads, and linked peer Macs
natively over MCP, register the sanctioned T3 Code MCP endpoint once:

```sh
agy mcp add t3-code "$(t3 mcp url)"
```

```sh
# Run one turn through official `agy` (optional: --model, --effort low|medium|high, --no-visual, --cwd, --timeout-ms)
desktop copilot ask "Check git status and summarize any modified crates"
desktop copilot ask --model gemini-4-neon --effort high "Review the latest diff for edge cases"

# Launch the native macOS frosted-glass Menu-Bar (◈) + Option+Space Spotlight HUD
desktop copilot hud
desktop copilot hud --model gemini-4-hydrogen --hotkey cmd+shift+space

# Manage the installed macOS Copilot HUD LaunchAgent (com.syz.agent-desktop-copilot; supports --json)
desktop copilot start
desktop copilot stop
desktop copilot restart

# Inspect DeskState (model, resolved binaries, tracked threads, recent actions), clear transient pointers, or reload/restart a running HUD
desktop copilot state
desktop copilot reset
desktop copilot reload            # soft-reload running HUD session (recycles agy acp, MCPs, copilot.toml & profile.md; defers if mid-turn)
desktop copilot reload --restart  # cleanly restart the running Copilot HUD process (Quit still exits 0 and stays stopped)

# Send a subtle native OS notification banner without opening or interrupting the HUD
# (set DESKTOP_COPILOT_NOTIFY_ON_COMPLETE=1 to also notify on ThreadWatcher terminal/attention transitions)
desktop copilot notify --title "Build finished" --body "All workspace checks passed" --sound

# Inspect, update, or query 4-tier memory (SQLite FTS5 history is queried only on demand)
desktop copilot memory show
desktop copilot memory add-rule "Prefer Guide Mode overlays over clicking in browsers"
desktop copilot memory playbooks
desktop copilot memory recent --limit 20
desktop copilot memory recent --since-id 42 --json
desktop copilot memory search "overlay" --app Xcode --limit 5
desktop copilot memory events --kind t3_thread_status --limit 20

# Local bilingual (EN/ZH) voice I/O: SenseVoice INT8 + Silero VAD STT & OmniVoice 4-bit MLX TTS
desktop copilot voice setup                 # provisions persistent tts-venv + OmniVoice TTS & SenseVoice/Silero STT models
desktop copilot voice setup --check-only    # read-only check of tts-venv, voice refs, and STT models without modifying disk
desktop copilot voice setup --force --tts-only  # force rebuild persistent tts-venv and re-verify OmniVoice worker
desktop copilot voice setup --stt-only      # download & verify only SenseVoice INT8 + Silero VAD ONNX models
desktop copilot voice status
desktop copilot voice test --tts-text "Task 53 passed in v0.4.2. 第53个任务已完成。"
desktop copilot voice test --wav /path/to/sample.wav
desktop copilot voice test --mic --duration 5
desktop copilot voice stop
```

**Local STT voice input (`~/.local/share/agent-desktop/models/`):** `./packaging/macos/build-app.sh --copilot`
compiles `desktop` with `--features local-stt` and adds `NSMicrophoneUsageDescription` to the signed
`/Applications/AgentDesktop.app` bundle. **Double-tap `Option` (`⌥⌥`)** from any app (even with the
HUD hidden, without stealing focus) or click the **Mic** pill in the HUD bar: a quick double-tap
(`< 350 ms` on the second press) toggles hands-free listening until a natural pause or a single clean
tap of `⌥` (early-send immediately without waiting for VAD silence), while tapping and holding the
second `Option` (`>= 350 ms`) acts as push-to-talk (configurable via
`[stt]` in `~/.config/agent-desktop/copilot.toml`). The microphone opens
strictly while recording (`0%` idle CPU), SenseVoice + Silero VAD models load lazily on first use and
unload after 10 min idle, and starting the mic pauses and silences active TTS playback without
discarding an in-flight Copilot turn's upcoming reply (deferred replies resume automatically once
dictation/capture finishes, while auto-submitting a new prompt triggers full barge-in) alongside
lock-free `TtsEchoGuard` gating.

**Local TTS & private voice cloning (`~/.local/share/agent-desktop/tts-venv`, `~/.config/agent-desktop/voice/`):**
Run `desktop copilot voice setup` once to provision the persistent `~/.local/share/agent-desktop/tts-venv`
environment (`mlx-audio` + `soundfile`) for fast, offline-safe wake-from-idle (falling back cleanly to
ephemeral `uv run` if not provisioned yet; inspect readiness anytime with `desktop copilot voice status`).
Toggle spoken replies anytime from the **Speak / Mute** pill in the Copilot HUD bar (persisted under `[tts]` in
`~/.config/agent-desktop/copilot.toml`, alongside `steps = 8`, `normalize_digits = true`, and
`idle_unload_secs = 600`). Pressing `Esc`, clicking `Stop`, muting, or submitting a new prompt
triggers instant `< 20 ms` barge-in, and `TtsEchoGuard` gates local STT mic capture while audio
plays. For Auto Dual-Ref voice cloning, store private ~3 s `ref-en.wav` + `ref-zh.wav` clips and
a `0600` `voice-refs.json` manifest (`{"en":{"file":"ref-en.wav","text":"..."},"zh":{"file":"ref-zh.wav","text":"..."}}`)
in `~/.config/agent-desktop/voice/` (never commit private audio clips or local paths to git);
when absent, OmniVoice falls back cleanly to Voice Design (`instruct`).

To auto-start the macOS Copilot HUD at login as an Aqua LaunchAgent (logs in
`~/.local/state/agent-desktop/copilot.{out,err}.log`, local `0600` control socket at
`~/.local/state/agent-desktop/copilot-hud.sock`), pass `--copilot` to
`./packaging/macos/build-app.sh --copilot`, then start, stop, or restart it anytime with
`desktop copilot start`, `desktop copilot stop`, or `desktop copilot restart`. From the menu bar,
**Reset Session (Reload MCPs & Memory)** recycles `agy acp` and reloads MCP servers,
`copilot.toml`, and `profile.md` without quitting the HUD, **Restart Copilot HUD** cleanly drains
and respawns the signed `.app` bundle (preserving TCC grants), and **Quit** exits cleanly (`0`)
so `launchd` keeps the HUD stopped.

## Legal, Compliance & Privacy

- **Non-affiliation & trademarks:** `agent-desktop` is an independent open-source project and
  is not affiliated with, endorsed by, or sponsored by Google LLC. `Google`, `Gemini`, and
  `Google Antigravity` are trademarks of Google LLC.
- **Bring-your-own official `agy` CLI & Terms:** `desktop copilot` invokes your locally
  installed, unmodified official `agy` CLI using your own account or API credentials. You are
  responsible for complying with the
  [Google Antigravity Additional Terms of Service](https://antigravity.google/terms/), the
  Google Terms of Service, and the Generative AI Prohibited Use Policy (including any opt-in
  sandbox flags such as `--unsafe-skip-permissions`, which is disabled by default).
- **Screen-capture telemetry & privacy:** Desktop screenshots, Accessibility trees, and window
  titles may contain sensitive personal or confidential information. If you use a personal
  Google Account with Antigravity, review and disable telemetry in your Antigravity settings
  before sending sensitive screen content through `desktop copilot`.
- **Human supervision:** Computer-use automation can take irreversible actions. Do not run
  unattended automation for high-risk domains such as financial transactions, legal filings,
  healthcare/clinical decisions, or monitoring/surveillance of third parties without explicit
  human oversight.

## Development

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
shellcheck packaging/macos/*.sh packaging/linux/*.sh
```

## Contributing

Issues and pull requests are welcome; [`CONTRIBUTING.md`](CONTRIBUTING.md) explains how.
Report vulnerabilities privately, as [`SECURITY.md`](SECURITY.md) describes.

## License

[MIT](LICENSE)
