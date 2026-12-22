# agent-desktop

[![CI](https://github.com/syz51/agent-desktop/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/syz51/agent-desktop/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Fast, owner-first Rust computer-use daemon, CLI, and MCP server for controlling macOS and
Linux desktops locally, headlessly (`Xvfb`), and across a private Tailscale fleet.

- **Accessibility-first, vision-ready**: inspects native UI trees (`AXUIElement` on macOS,
  AT-SPI2 on Linux) with compact `@eN` element refs, plus in-memory Set-of-Marks screenshots
  when visual grounding is needed.
- **Live change-gated streaming**: `desktop stream` (local UDS NDJSON and authenticated
  Tailscale HTTP `POST /v1/stream`) fans out live screen frames and UI events (`window_changed`,
  `lease_changed`, `stopped_by_user`) with per-subscriber FPS caps (`1..=10`), 8×8 luma
  visual-delta gating, lazy encoding, and `SCStream` push on macOS.
- **Live Guide Mode overlays**: `overlay` MCP tool and `desktop overlay` CLI draw transparent,
  click-through macOS vector annotations (`box`, `circle`, `arrow`, `pointer`, `callout`)
  targeting `@eN` refs, rects, or points with TTL expiry, optional dismiss buttons, and
  `SCContentFilter` self-exclusion from screenshots and live display streams.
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
- **Tier 2 Always-On OS Collaborator & Router (`desktop copilot`)**: layered cleanly above
  `desktopd` with zero idle token burn, a **4-rung execution ladder** (Rung 1 CLI/board →
  Rung 2 background AX → Rung 3 Guide Mode overlays & `dry_run_act` previews → Rung 4 async
  T3 coding threads), a bounded `<= 2` frame sliding visual window with a KV-cache-stable
  static prefix, lean 4-tier memory (`profile.md`, lazy `playbooks/*.md`, `desk_state.json`,
  on-demand SQLite FTS5 `history.db`), a zero-token background `ThreadWatcher`, and a native
  macOS Menu-Bar (`◈`) + `Option+Space` floating HUD.

Architecture and protocol design live in [`docs/DESIGN.md`](docs/DESIGN.md).

## Architecture

| Crate / Binary | Role |
|---|---|
| `desktopd` (`crates/desktop-daemon`) | Persistent per-machine daemon (`0600` local UDS RPC + NDJSON push streams, optional Tailscale HTTP `/v1/rpc`, `/v1/screenshot`, `/v1/stream`) |
| `desktop` (`crates/desktop`) | Thin CLI + 14-tool stdio MCP server (`desktop mcp` via `rmcp`) + `desktop stream` NDJSON client + `desktop copilot` CLI & macOS HUD coordinator |
| `desktop-proto` (`crates/desktop-proto`) | Wire types, stream/overlay/dry-run schemas, validation, coordinate mapping, macOS/X11 key tables, fleet config |
| `desktop-core` (`crates/desktop-core`) | Session leases, opt-in policy engine, `StreamHub`, `YieldPause`, `EscKillSwitch`, batch action + `dry_run`/confirm runner, tree search, Set-of-Marks annotator, audit log |
| `desktop-copilot` (`crates/desktop-copilot`) | Pure-Rust (`#![forbid(unsafe_code)]`) Tier 2 Always-On OS Collaborator: 4-rung router (`AgyRunBackend` / Gemini 4 Neon via `agy-run`), `CopilotEngine`, sliding `<= 2` frame visual window + KV-cache `PromptBuilder`, 4-tier memory (`profile.md`, lazy playbooks, `desk_state.json`, SQLite FTS5 `history.db`), zero-token `ThreadWatcher` |
| `desktop-macos` (`crates/desktop-macos`) | Native macOS backend (`AXUIElement`, `ScreenCaptureKit` warm `SCStream` + overlay self-exclusion, `CGEvent`, `IOKit`, `AppKit` Stop/Pause/Confirm pill, Guide Mode overlays, and Menu-Bar `◈` + `Option+Space` Copilot HUD) |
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
# Stream change-gated frames and UI events as NDJSON (or save frames with --out-dir)
desktop stream --target display --fps 4 --metadata-only --max-events 10

# Render a click-through Guide Mode callout (auto-excluded from screenshots & streams)
desktop overlay --ref @e3 --style callout --label "Click Save" --color blue --ttl-ms 8000 --dismissible
desktop overlay --clear

# Preview a multi-step action batch on screen without mutating desktop state
desktop act --dry-run '[{"op":"click","ref":"@e3"},{"op":"set_text","ref":"@e2","text":"hello","confirm":true}]'

# Resume a control session soft-paused by physical mouse/keyboard movement
desktop resume
```

### Tier 2 Always-On Copilot & Router (`desktop copilot`)

Runs strictly on demand (**0 idle LLM tokens**) through `~/.local/bin/agy-run` (Gemini 4 Neon)
using the 4-rung execution ladder (**Rung 1** CLI/`board` → **Rung 2** background AX → **Rung 3**
Guide Mode overlays & `dry_run_act` previews → **Rung 4** async T3 threads), a sliding `<= 2`
frame visual working window with a KV-cache-stable static prefix, lean 4-tier memory under
`~/.config/agent-desktop/copilot/` (`profile.md`, lazy `playbooks/*.md`, `desk_state.json`, and
on-demand SQLite FTS5 `history.db`), and a zero-token background `ThreadWatcher` that parks at
0% idle CPU when no tracked T3 threads are active.

```sh
# Run one bounded turn (optional: --effort low|medium|high, --no-visual, --max-steps N, --allow-destructive)
desktop copilot ask "Check git status and summarize any modified crates"

# Launch the native macOS Menu-Bar (◈) + Option+Space floating HUD (override via --hotkey)
desktop copilot hud
desktop copilot hud --hotkey cmd+shift+space

# Inspect DeskState (tracked threads, recent actions, pointers) or reset ephemeral visual context
desktop copilot state
desktop copilot reset

# Inspect, update, or search 4-tier memory (SQLite FTS5 history is queried only on demand)
desktop copilot memory show
desktop copilot memory add-rule "Prefer Guide Mode overlays over clicking in browsers"
desktop copilot memory playbooks
desktop copilot memory search "overlay" --app Xcode --limit 5
```

To auto-start the macOS Copilot HUD at login as an Aqua LaunchAgent (logs in
`~/.local/state/agent-desktop/copilot.{out,err}.log`), pass `--copilot` to
`./packaging/macos/build-app.sh --copilot`.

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
