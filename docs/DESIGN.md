# `agent-desktop` — Rust Computer-Use System Design

> [!NOTE]
> Repo: **`agent-desktop`**, daemon: **`desktopd`**, client/MCP/Copilot binary: **`desktop`**, crates: `desktop-proto`, `desktop-core`, `desktop-macos`, `desktop-linux`, `desktop-daemon`, `desktop-copilot`, `desktop`. Designed to completely replace legacy pixel-only desktop MCP servers across macOS and Linux machines for maximum speed, low token usage, background operation, full owner control, and an always-on Tier 2 OS Collaborator & Router.

---

## 1. Goals & Why Replace Legacy Pixel-Only Desktop MCPs

Legacy single-process pixel-click MCP servers proved local macOS clicking works, but have structural bottlenecks that hold back fast multi-machine agent workflows:

| Bottleneck today | Root cause | Target in the Rust system |
| --- | --- | --- |
| **Slow actions (~100–500 ms each)** | Spawns a fresh Swift `helper` process per call (twice per click: `scene` + `click`), cold-inits `SCShareableContent`, writes JPEG to disk, reads back in Bun | Persistent per-machine daemon over Unix domain socket; in-process AX/CG/SCKit, zero disk I/O for frames (**<15 ms** input, **<50–90 ms** capture/snapshot) |
| **High token cost & fragile clicking** | Pixel-only: every turn sends a 1568 px JPEG (~1,000–1,600 vision tokens) and asks the model to guess `(x, y)` | **Hybrid Accessibility-tree-first + Vision fallback**: compact semantic `@eN` refs (~300–800 text tokens), exact targeting, optional Set-of-Marks annotated screenshots (`annotate: true`), window-scoped & region-cropped capture |
| **Chatty 1-action-per-LLM-turn loops** | No batching or event waits; filling a form + submitting + checking result takes 4–6 LLM turns | **Atomic batched `act` pipelines** (`focus -> set_text -> key -> wait_until -> snapshot`) executed inside the daemon in **1 LLM turn** |
| **Slow long text entry (~2 s for 3k chars)** | 16 UTF-16 char `CGEvent` chunks with 10 ms sleeps | Fastest tiered entry: `AXSetValue` (<5 ms) → save/restore clipboard paste (~150 ms settle for async Chromium/Electron paste reads, arbitrarily large text) → raw `CGEvent` for tiny ASCII or opt-in typing |
| **Disruptive cursor hijacking** | Always moves the physical cursor via `CGEvent` | Semantic `AXPress` / `AXSetValue` executes without moving the pointer (and often without raising the window) when supported |
| **Single local Mac only** | Stdio-only Bun process per session, macOS-only, PID lockfile | Fleet-aware: local UDS + **Tailscale-only peer RPC** (`host: "mac-a" | "mac-b" | "linux-box"`), plus `PlatformBackend` for Linux (Wayland/X11/headless) |
| **Unwanted built-in app blocks** | Hardcoded `SENSITIVE_APPS` / `DIALOG_APPS` refusals and modal dialogs get in the owner's way | **Owner-responsible default (`open`)**: no hardcoded app blocks or forced dialogs; optional opt-in rules in `policy.toml` + instant physical Esc/Stop override |
| **Fragile PID lock & orphan cleanup** | `session.json` PID file + `ps` polling | Connection-bound lease in daemon: UDS/HTTP disconnect immediately frees the lease & hides the indicator |

### Scope Boundary
- Keep `preview_*` / Playwright / `headless-browser` when pure web DOM automation is faster, and `device_*` / `agent-device` for iOS/Android simulators.
- This tool owns **all OS desktop use cases**: native macOS/Linux apps, cross-app workflows, system UI/dialogs, terminals/editors when desired, Electron/legacy/custom-canvas GUIs, and unattended remote/headless desktops across your machines.

---

## 2. System Architecture

### 2.1 Topology: One Daemon per Machine, Thin Client Anywhere

```mermaid
flowchart LR
    subgraph Agents["Agent Hosts (T3 Code / Antigravity / CLI / Claude Code - untested)"]
        A1["Gemini 4 Neon / Codex / Claude (untested)"]
        MCP["MCP client (thin stdio, ~4 MB RSS)"]
        CLI["CLI (scripts & humans)"]
        A1 <--> MCP
    end

    subgraph LocalHost["Local Machine (e.g. MacBook Pro)"]
        UDS["Unix Socket (0600)"]
        D1["Daemon (.app LaunchAgent)"]
        MAC1["macos backend (AX + SCKit + CGEvent + NSPanel)"]
        MCP --> UDS
        CLI --> UDS
        UDS --> D1
        D1 --> MAC1
    end

    subgraph PeerMac["Peer Mac over Tailscale (e.g. MacBook Air)"]
        TS1["Tailscale IP (WhoIs + Bearer Token)"]
        D2["Daemon (.app LaunchAgent)"]
        MAC2["macos backend (display wake + local overlay)"]
        MCP -.->|"host='air' (¥0/GB)"| TS1
        CLI -.->|"--host air"| TS1
        TS1 --> D2
        D2 --> MAC2
    end

    subgraph PeerLinux["Linux / Headless VPS over Tailscale"]
        TS2["Tailscale IP"]
        D3["Daemon (systemd --user)"]
        LIN["linux backend (AT-SPI + PipeWire/XShm + libei/XTest)"]
        MCP -.->|"host='linux-box'"| TS2
        CLI -.->|"--host linux-box"| TS2
        TS2 --> D3
        D3 --> LIN
    end
```

> [!NOTE]
> **Claude / Claude Code (untested, as-is):** Listed only as standard stdio MCP examples. The maintainer does not use Claude, does not intend to test anything using Claude, and users can take any Claude references as they see fit.

### 2.2 Workspace & Crate Boundaries

Following your existing Rust workspace conventions (Edition 2024, resolver 3, crate-local deps, `#![forbid(unsafe_code)]` everywhere except platform FFI crates):

```text
agent-desktop/
├── Cargo.toml                  # workspace manifest (edition = "2024", resolver = "3")
├── crates/
│   ├── desktop-proto/          # Wire types, RPC/stream/overlay/dry-run schemas, validation,
│   │                           #   coordinate mapping, key tables, fleet config (#![forbid(unsafe_code)])
│   ├── desktop-core/           # Session lease, opt-in policy engine, StreamHub, YieldPause,
│   │                           #   EscKillSwitch, batch + dry_run/confirm runner, wait engine,
│   │                           #   Set-of-Marks annotator, audit log, Clock & PlatformBackend traits
│   │                           #   (#![forbid(unsafe_code)], 100% unit-testable with MockBackend)
│   ├── desktop-macos/          # macOS backend: objc2 (SCKit warm SCStream + overlay exclusion,
│   │                           #   CGEvent, AXUIElement, AppKit, IOKit), main-thread NSApplication
│   │                           #   loop, Stop/Pause/Confirm NSPanel, Guide Mode overlays, native
│   │                           #   Menu-Bar (◈) + Option+Space Copilot HUD (`hud.rs`), display wake
│   ├── desktop-linux/          # Pure-Rust Linux backend (#![forbid(unsafe_code)]): x11rb
│   │                           #   (X11/RandR/XTest), authenticated Xvfb, AT-SPI2 via zbus, Wayland
│   ├── desktop-daemon/         # `desktopd` daemon: 0600 UDS (RPC + NDJSON push streams) + optional
│   │                           #   Tailscale HTTP (`/v1/rpc`, `/v1/screenshot`, `/v1/stream`),
│   │                           #   peer UID / Tailscale WhoIs + constant-time bearer auth, lifecycle
│   ├── desktop-copilot/        # Tier 2 Always-On OS Collaborator (#![forbid(unsafe_code)]):
│   │                           #   warm official `agy acp --stdio` JSON-RPC 2.0 session
│   │                           #   (`AgyStreamSession`: hot model/effort switch, in-band
│   │                           #   `session/cancel`, scoped `session/request_permission` +
│   │                           #   interactive HUD approval, `AGENT_BOARD_HOOKS=off`, real
│   │                           #   token/cache telemetry), lean 4-tier memory (`profile.md`,
│   │                           #   lazy playbooks, `desk_state.json`, SQLite FTS5 `history.db`
│   │                           #   with passive WAL checkpointing), local `t3`/`board` runner,
│   │                           #   zero-token `ThreadWatcher`
│   └── desktop/                # Unified client binary: `desktop mcp` (14-tool rmcp stdio), CLI
│                               #   (`stream`, `overlay`, `act --dry-run`, `resume`, `doctor`, ...),
│                               #   and `desktop copilot` (`ask`, `hud`, `start`, `stop`, `restart`,
│                               #   `state`, `reset`, `reload`, `notify`, `memory`)
├── packaging/
│   ├── macos/                  # setup-signing.sh, build-app.sh [--copilot], Info.plist.tmpl,
│   │                           #   desktopd + optional Copilot HUD LaunchAgent plists
│   └── linux/                  # install-linux.sh, systemd --user service, headless Xvfb wrapper
└── docs/
    └── DESIGN.md
```

---

## 3. Core Interaction Model: Hybrid UI-Tree + Vision + Batches

### 3.1 The Fast Perception Ladder

Agents choose the cheapest perception level that answers their question:

1. **`list_windows` (<10 ms, ~100 tokens)** — Displays + visible windows (`window_id`, app name, bundle ID, title, bounds, focused, minimized, occluded). Zero pixel capture.
2. **`snapshot` (30–80 ms, ~300–800 text tokens)** — Structured Accessibility tree of the focused window (or a specified `window_id` / `app`), pruned to interactive + informative nodes (splicing decorative/same-title wrappers and redundant child text leaves, omitting per-element bounds and implied/noisy actions by default; pass `include_bounds: true` when geometry is needed) with short refs `@e1..@eN`:
   ```text
   snapshot_id: s42 · app: Notes (com.apple.Notes) · window: w108 "Project Ideas" [100,80 900x700]
   @e1 toolbar
    @e2 button "New Note"
    @e3 textfield "Search"
   @e4 list "Notes List"
    @e5 row "Architecture Notes" selected actions=[press]
   @e7 textarea "Note Body" focused value="Drafting..."
   ```
   - **Live handle binding**: Each `@eN` holds a live backend handle (`AXUIElement` / AT-SPI object) + attribute fingerprint + bounding rect. If layout shifted slightly, the daemon resolves the live coordinates or reports a stale-ref error instead of misclicking.
   - **Hard traversal budgets (`WalkBudget`):** Default max depth `12`, max emitted nodes `250`, visit ceiling `max(512, max_nodes * 5)` capped at `5,000` visits (allowing deep Chromium/Electron AX trees to surface interactive controls without cutting off early), hard wall-clock budget `150 ms`, per-element AX timeout `500 ms`. Returns `truncated: true` + `subtree_ref` hints so the agent can drill down (`snapshot(root_ref: "@e4")`) without stalling on huge DOMs.
   - **Auto-enabling Electron/Chromium AX & `find`-first guidance:** On macOS, automatically sets `AXManualAccessibility = true` on Chromium/Electron apps so browsers, VS Code, T3 Code, Slack, and Discord expose rich AX trees immediately. MCP tool instructions guide agents to prefer `find(query)` before large `snapshot` dumps on dense web/Electron apps.
3. **`screenshot` (40–90 ms, multimodal image)** — For visual inspection, layout/CSS checks, charts, canvas/custom-drawn apps, or sparse AX trees:
   - **Scope**: `window` (default when `window_id` or `app` is given — sharper, smaller), `display`, or `region: {x, y, w, h}` crop at native 1:1 Retina resolution.
   - **Adaptive sizing & `max_width`:** Default JPEG captures cap output width to **`1280` px** at **quality `74`** (`DEFAULT_JPEG_MAX_WIDTH = 1280`, `DEFAULT_JPEG_QUALITY = 74`), resizing **before** Set-of-Marks annotation so `@eN` boxes align sharply at final pixel coordinates. Default PNG captures preserve the existing `fit_screenshot` cap (`1568` px long edge / `1.15` MP) so 5K/6K displays stay bounded. Pass optional `max_width` (`desktop screenshot --max-width <N>` or MCP `max_width`) to override sizing for either format: omit for defaults, `0` for uncapped full native resolution, or `64..=8192` to cap width preserving aspect ratio (never upscales).
   - **In-memory encoding**: Hardware-accelerated ImageIO JPEG/WebP (PNG opt-in for pixel-exact diffs) — zero temp-file round-trip.
   - **Set-of-Marks (`annotate: true`)**: Draws crisp numbered `@eN` overlays directly on the frame buffer synchronized with the exact `snapshot_id`, letting vision models combine pixels with exact `@eN` targeting.
   - **Unchanged short-circuit (`if_changed_since: "s41"`)**: Fast perceptual/frame hash; returns `{unchanged: true}` with zero image tokens when nothing moved.
4. **`read_text` / `find`** — Direct AX text/selection/clipboard reads and server-side AX search (`find(query: "Export", role: "button")`) without dumping whole trees into model context.

### 3.2 Atomic Action Batching (`act`) & Fastest Execution Tiers

```mermaid
sequenceDiagram
    participant LLM as Agent (Gemini 4 Neon / Claude, untested)
    participant MCP as MCP Client
    participant D as Daemon (target machine)
    participant OS as macOS / Linux Backend

    LLM->>MCP: act(steps=[focus @e3, set_text "hello", key Return, wait gone @e9], after="snapshot")
    MCP->>D: RPC ActBatch (UDS or Tailscale)
    loop Each step (in-memory AtomicBool Stop check before every step)
        D->>D: Check lease + opt-in policy + not stopped
        D->>OS: Execute fastest tier (AX semantic -> clipboard paste -> CGEvent/libei)
        OS-->>D: Step result (fail-fast on error or Stop)
    end
    D->>OS: Capture post-batch snapshot (or diff/screenshot)
    D-->>MCP: {completed: 4/4, duration_ms: 118, snapshot: s43}
    MCP-->>LLM: Single compact tool result
```

> [!NOTE]
> **Claude (untested, as-is):** Shown only as an example MCP client. The maintainer does not use Claude, does not intend to test anything using Claude, and users can take it as they see fit.

**Fastest tiered execution inside `act`:**

| Step `op` | Target | Fastest execution strategy |
| --- | --- | --- |
| `click` | `ref` (`@e12`), `query` (+ optional `role`/`app`/`window_id`/`timeout_ms`), **or** `{x, y}` | Default for plain left click on `ref` / resolved `query`: **`AXPress`** (<5 ms, no cursor warp, works unfocused on native apps) — under `mode: "auto"`, delegates `AXPress` to a single direct clickable child when targeting a labeled wrapper (`group`/`generic`/`row`/`cell`/`listitem`/`panel`), skips no-op semantic `AXPress` on `text`/`heading` leaves, and falls back to physical pointer click at live element center if unsupported or `mode: "pointer"` / right-click / modifiers / multi-click. |
| `hover` / `mouse_move` | `ref`, `query`, or `{x, y}` | Moves pointer directly to live element center or pixel point. |
| `drag` | `from`, `to` (`ref`, `query`, or `{x, y, display?}`) | Smooth interpolated drag with mid-step `AtomicBool` Stop check. Display-scoped raw `{display, x, y}` coordinates (across `click`/`hover`/`drag`/`scroll`) map via cached display screenshot when present or directly via live display geometry (`display.bounds`) without requiring a prior screenshot. |
| `scroll` | `ref`, `query`, or `{x, y}`, `direction`, `amount` | Line or pixel-smooth scrolling. |
| `set_text` | `ref` or `query` (optional; defaults to focused), `text`, `replace`, `submit` | **1. `AXSetValue`** (<5 ms, instant, unfocused-capable) when supported and replacing/empty.<br>**2. Tiny ASCII (`<= 16` chars)**: raw `CGEvent` keystrokes (~10 ms, zero clipboard touch).<br>**3. Longer / multiline / Unicode text**: **save `NSPasteboard` → write UTF-8 → `Cmd/Ctrl+V` → restore pasteboard** (~150 ms settle for async Chromium/Electron reads, arbitrarily large text!).<br>Explicit `method: "type"` override available for apps that intercept paste. |
| `key` | `combo`, `repeat` | Portable combos (`mod+c` maps to `cmd+c` on macOS, `ctrl+c` on Linux; explicit `cmd`/`ctrl` also supported). |
| `open_app` / `focus_window` | `app` or `window_id` | Launches/activates app or raises specific window. |
| `move_window` | `window_id`, `display?`, `x?`, `y?`, `width?`, `height?` | Moves/resizes a window directly onto a target display (preserving relative placement and clamping oversized windows cleanly, or placing at display-local/global `(x, y)` and optional `(width, height)`) via native `AXPosition`/`AXSize` on macOS (background-capable, no localized Window menu hunting or cross-corner drags) and X11 `configure_window` on Linux. |
| `open_url` | `url` (`http://` or `https://`) | Validates scheme/syntax (strictly `http://`/`https://`), enforces opt-in policy/app scope (resolving the default URL handler via `NSWorkspace` on macOS) and `focus_mode` background guards, and opens the URL natively via `/usr/bin/open` (`-g` when background, `-u <url>`) on macOS or `xdg-open` on Linux without shell invocation. |
| `menu` | `app`, `path: ["File", "Export", "PDF..."]` | Direct AX menu-bar traversal + `AXPress` (~10 ms, no cascading menu animation). |
| `wait` | `until`: `exists` / `gone` / `focused_app` / `window_title_contains` / `title_changed` / `settled` / `visual_change` / `any_of`, `timeout_ms` | Event-driven via `AXObserver` / AT-SPI / structural fingerprint settle (`quiet_ms`) / fast 50 ms frame-diff poll (max 15 s). |
| `sleep` | `ms` (max 5000 ms) | Abortable settle delay. |

### 3.3 Background / Non-Disruptive Execution (`focus_mode`)

Every `snapshot`, `screenshot`, and `act` call supports `focus_mode`:

- **`"background"` (zero-disruption):** Never focuses the target app, never raises its window, and never warps the physical mouse cursor.
  - **Observe:** Uses `AXUIElement` traversal + `SCContentFilter(desktopIndependentWindow:)` — captures and inspects occluded/unfocused windows natively on the current Space (fails cleanly if minimized or on another inactive Space).
  - **Act:** Executes via semantic `AXPress` / `AXSetValue` / `AXConfirm` / `AXShowMenu` / AX menu-bar actions (and optional `CGEvent::post_to_pid` for simple native key events). If a step genuinely requires foreground HID input (e.g., custom canvas click, drag, or Electron view that ignores background events), returns a structured `requires_focus` error instead of interrupting your active window.
- **`"auto"` (default):** Always tries zero-focus background execution first (AX + `desktopIndependentWindow` capture); falls back to brief focus-and-restore (save frontmost app + cursor position → execute HID input → restore) only for steps that require real foreground events.
- **`"foreground"`:** Explicitly activates/raises the target window and uses standard HID events when desired.
- **Linux headless bonus:** On Linux headless sessions (`Xvfb` / headless Wayland), every window runs in its own isolated virtual display, so 100% of apps (including Chrome/Electron/canvas) run in the background with zero interference.

### 3.4 Live Change-Gated Screen & UI-Event Streaming (`StreamHub` + `desktop stream` + `/v1/stream`)

For continuous visual monitoring and low-latency co-pilot clients without polling loops:

- **Shared `StreamHub` fan-out (`desktop-core`):** Deduplicates capture feeds per target (`display`, `window`, `app`, `region`) and passes a non-blocking, conflating `LiveFrameSink` to the backend so slow subscribers never stall capture callbacks.
- **macOS push fast path (`WarmCaptureStream` / `SCStream`):** Pushes native `32BGRA` `WarmFrame`s wrapped in a lazy `MacPushedFrame` (`OnceLock`-cached JPEG/PNG ImageIO encoding). Dropped, unchanged, and `metadata_only` frames pay **zero** image-encoding cost. Linux and macOS `region` targets transparently fall back to a shared polled feed.
- **Change-gating & trailing-frame coalescing:** Each subscriber configures `max_fps` (`1..=10`, default `4`), `min_delta` (`0..=255` 8×8 luma delta, default `6`), `format` (`jpeg` | `png`), `metadata_only`, `include_events` (default `true`), and `heartbeat_ms` (default `5000 ms`, `0` disables). Intermediate burst frames are coalesced so the settled visual state is always delivered once the FPS window opens.
- **NDJSON wire events (`StreamEvent`):** Emits `frame` (with `seq`, `width`, `height`, `display_bounds`, `hash`, `visual_delta`, `bytes_len`, optional `data_base64`), `window_changed`, `lease_changed`, `stopped_by_user`, `heartbeat`, and `error`.
- **Transports & CLI:** Served over local `0600` UDS (`RpcMethod::Stream` switching the connection into NDJSON push mode) and authenticated Tailscale HTTP `POST /v1/stream` (with an idle keepalive probe that detects remote TCP disconnects even when `heartbeat_ms = 0`). The `desktop stream` CLI supports `--target` / `--display` / `--window` / `--app`, `--fps`, `--format`, `--min-delta`, `--metadata-only`, `--out-dir` (writes `frame-000001.jpg`/`.png` while printing metadata NDJSON to stdout), `--no-events`, `--heartbeat-ms`, and `--max-events`.
- **Policy & teardown:** Enforces `PolicyMode::Confirm`, `confirm_apps`, and `screen_locked` at subscribe time; dropping the last subscriber immediately tears down the underlying `SCStream` or polled feed.

### 3.5 Live Guide Mode Click-Through Overlays & Self-Exclusion (`overlay`)

To guide a human visually on screen without stealing focus, intercepting clicks, or polluting screenshots/streams:

- **Native macOS vector overlays (`desktop-macos/src/overlay.rs`):** Full-display transparent, non-activating, click-through `NSPanel` windows (`NSStatusWindowLevel`) across all displays render `box`, `circle`, `arrow`, `pointer`, and `callout` annotations (up to 32 active items) targeting live `@eN` refs, screen rects, or points, with named/hex colors, strict deserialization (`#[serde(deny_unknown_fields)]` rejecting unknown fields such as `w`/`h` instead of `width`/`height`), a **15 s default auto-expiry TTL** (`ttl_ms` `1..=300_000`, opt-in `sticky: true` for persistent overlays until explicitly cleared/dismissed), and optional `dismissible: true` close buttons hosted in tiny non-activating corner panels so the rest of the screen stays 100% click-through. User-dismissed overlay IDs are drained by `DesktopEngine` so later RPCs do not resurrect them.
- **`SCContentFilter` self-exclusion:** Every daemon-owned window ID (the Stop/Pause/Confirm pill plus all Guide Mode drawing and dismiss-button panels) is published via `daemon_owned_window_ids()` and excluded through `SCContentFilter(display:excludingWindows:)` across both one-shot `screenshot` captures and active live `SCStream` display streams (automatically invalidating the shareable-content cache and rebuilding active display stream filters when overlays change).
- **Non-clobbering prefix isolation:** `act(..., dry_run: true)` renders numbered `dry-run-*` preview overlays (default 5 s TTL) and per-step `confirm: true` renders `confirm-step*` target highlights managed by an RAII guard, leaving user-created Guide Mode overlays untouched.

---

## 4. MCP & CLI Surface (14 Lean Tools)

Every tool accepts an optional `host` parameter (default `"local"`).

1. **`list_hosts`** — Local + configured Tailscale peers: reachability, OS, display/lock state (`unlocked` | `display_asleep` | `screen_locked`), TCC/permission health, active lease holder.
2. **`session_start`** (or alias `request_access`) — `(host?, reason?, apps?, wait_for_lease_ms?, isolated_output?, output_name?)` — Acquires the single-writer control lease on `host` (instant in default `open` mode; auto-wakes a sleeping unlocked display if needed; shows optional non-blocking Stop indicator). `apps` is optional (omit = all apps allowed). On Linux/Hyprland, setting `isolated_output: true` (or passing `output_name`) allocates a dedicated per-session headless virtual output (`hyprctl output create headless <name>`, auto-cleaned on `session_end`, disconnect, timeout, stop, or daemon drop) so concurrent workers can run isolated GUI/browser automation without lease, focus, or window collisions.
3. **`session_end`** (or alias `release`) — `(host?)` — Releases the lease, drops display-wake assertion, hides Stop indicator.
4. **`resume`** — `(host?)` — Resumes a yield-paused control session after the user finishes using the mouse/keyboard without re-acquiring the lease.
5. **`list_windows`** — `(host?, app?, include_displays?)` — Fast window & display inventory.
6. **`snapshot`** — `(host?, app?, window_id?, root_ref?, max_depth?, max_nodes?, focus_mode?, include_bounds?)` — Compact pruned AX tree with `@eN` refs (element bounds omitted by default; pass `include_bounds: true` when needed).
7. **`find`** — `(host?, query, role?, app?, window_id?, limit?)` — Fast server-side AX search returning matching `@eN` refs (direct unlabeled interactive children inherit immediate labeled wrapper ancestors such as `group`/`generic`/`row`/`cell`).
8. **`screenshot`** — `(host?, target: {display | window_id | app | region}, annotate?, format?, if_changed_since?, focus_mode?, max_width?)` — Fast in-memory capture (`1280` px / Q74 default JPEG, `fit_screenshot` default PNG, `max_width: 0` native or `64..=8192`) with optional `@eN` Set-of-Marks overlay (drawn after resize) & unchanged short-circuit.
9. **`act`** — `(host?, steps[], after?: "none" | "snapshot" | "diff" | "screenshot" | "annotated", expect_snapshot?, focus_mode?, release_after?, dry_run?)` — Atomic 1–25 step action batch with inline `{query, role?}` target auto-resolution (waiting up to `timeout_ms` for elements to appear), optional post-action perception (`diff` returns only added/changed/removed nodes vs the prior snapshot), early lease release, non-mutating `dry_run` numbered live on-screen previews (default 5 s TTL), and per-step `confirm: true` non-blocking target highlight + confirmation pill.
10. **`read_text`** — `(host?, ref? | window_id?, mode?: "value" | "selection" | "clipboard")` — Direct text/clipboard read.
11. **`menu`** — `(host?, app, path[])` — Direct native menu-bar invocation.
12. **`wait`** — `(host?, condition, timeout_ms?, after?: "none" | "snapshot" | "diff" | "screenshot" | "annotated")` — Event-driven wait (`exists`, `gone`, `focused_app`, `window_title_contains`, `title_changed`, `settled`, `visual_change`, `any_of`) with optional post-wait observation in the same RPC.
13. **`status`** — `(host?)` — Permissions, screen lock/display state, active lease, and daemon version.
14. **`overlay`** — `(host?, items[], clear?)` — Live click-through Guide Mode screen annotations (`box`, `circle`, `arrow`, `pointer`, `callout`) targeting `@eN` refs, rects, or points, with strict schema validation (`deny_unknown_fields`), 15 s default TTL (`sticky: true` opt-in), optional dismiss button, and ScreenCaptureKit self-exclusion.

*(Note: When an agent calls `snapshot`, `screenshot`, or `act` without calling `session_start` first in default `open` mode, the daemon can **auto-acquire** an implicit session lease bound to the MCP connection — saving yet another LLM round-trip! Explicit `session_start`/`session_end` remain available for scoped control or clean early handoff. Live change-gated streaming intentionally lives on the CLI/transport layer — `desktop stream`, UDS `RpcMethod::Stream`, and HTTP `POST /v1/stream` — rather than as a 15th request/response MCP tool, because it is a continuous push NDJSON stream.)*

---

## 5. Control, Safety & Audit Model (Owner-First, Non-Blocking)

Per your preference, **the tool trusts the owner and never blocks you with hardcoded app refusals or forced approval popups**:

- **Default policy (`mode = "open"`):** Every app is controllable immediately with zero modal dialogs. No hardcoded `SENSITIVE_APPS` or `DIALOG_APPS` blocks, and no automatic window hiding in screenshots.
- **Opt-in guardrails (`~/.config/agent-desktop/policy.toml`):** If you ever want restrictions on a specific machine, you can optionally configure:
  - `mode = "open" | "confirm"` (default `"open"`)
  - `deny_apps = []` (optional user-chosen blocklist)
  - `confirm_apps = []` (optional user-chosen list of apps whose steps highlight their target on screen and prompt via the non-blocking confirmation pill on macOS, or `confirm_dialog` on Linux/headless)
  - `redact_passwords = false` (optional `AXSecureTextField` masking; default `false` or `true` — your choice, easily toggled)
  - `overlay = true` (show subtle floating status + `Double-Esc or Stop` pill with clickable Stop button while an agent is actively driving the screen; set `false` for headless/quiet runners)
  - `yield_on_mouse_move = true` (soft-pause active HID control without tearing down the lease when physical mouse displacement exceeds `mouse_deadband_px` or physical clicks/non-Esc keys occur; flips the macOS pill to `Paused (you have control) · Resume | Stop`)
  - `mouse_deadband_px = 16.0` (Euclidean cursor displacement threshold in display points/px before physical mouse motion triggers yield-pause)
- **Live `dry_run` preview & non-blocking risky-step confirmation pill:** Calling `act(..., dry_run: true)` (or `desktop act --dry-run`) resolves every `@eN` ref and coordinate without mutating desktop state, rendering numbered Guide Mode preview overlays (`1`, `2`, `3`, ..., default 5 s TTL, excluded from screenshots) and returning resolved bounds/points. Setting `confirm: true` on any `ActionStep` (or targeting an app in opt-in `confirm_apps`) highlights the exact target on screen (`confirm-step*` overlay) and switches the macOS non-activating floating `NSPanel` into `Allow | Cancel | Stop` confirmation mode without stealing app focus (temporarily suppressing yield-pause while prompting so the user can move the cursor to click `Allow`/`Cancel` while keeping `Double-Esc` active); clicking `Cancel` aborts with `policy_denied`, while pressing `Double-Esc` or clicking `Stop` aborts with `stopped_by_user` and clears the highlight overlay via an RAII guard on every exit path.
- **Opt-in Chromium CDP browser fast lane (`[browser]` in `policy.toml`):** Disabled by default (`enabled = false`). When opted in by the owner, `BrowserFastLaneBackend` (`crates/desktop-core/src/browser/`, `#![forbid(unsafe_code)]`) transparently accelerates supported Chromium browsers (Helium, Chrome, Brave, Arc, Chromium, Edge, Vivaldi) via loopback `DevToolsActivePort` (Chromium M144+ `chrome://inspect/#remote-debugging`) or explicit loopback endpoints, emitting non-colliding `@bN` refs while enforcing loopback-only transport, a least-privilege CDP command allowlist (no cookies/storage/arbitrary JS eval), active-tab & origin isolation (`allow_origins` / `deny_origins` / built-in internal-scheme denylist with pre-action re-verification), default-on secret/password redaction (`redact_secrets = true`), single-flight connection discipline, and transparent fallback to OS AX. See [docs/BROWSER_FAST_LANE.md](BROWSER_FAST_LANE.md) for the full architecture and security model.
- **Human-priority physical yield-pause + Double-Esc / Stop kill-switch:** While a control lease is active and `yield_on_mouse_move = true`, physical mouse movement past `mouse_deadband_px`, physical left/right mouse clicks, or physical non-Esc key presses (all ignoring synthetic agent events stamped with `SYNTHETIC_MARK = 0x4453_4B54`) immediately soft-pause the active `act` batch with `paused_by_user` (`paused_early: true`, `paused_step`) while preserving the lease and flipping the macOS pill to `Paused (you have control) · Resume | Stop` until resumed via the pill's `Resume` button, `resume` MCP tool, or `desktop resume`. Pressing physical `Esc` twice within 450 ms (whether running or paused) or clicking `Stop` (or running `desktop stop`) remains an instant hard abort that latches `stop_flag`, releases the lease, records a short stop cooldown to block racing auto-reacquires, emits `stopped_by_user` on active live streams, and returns `stopped_by_user`.
- **Connection-bound single-writer lease:** Only one agent drives a machine at a time (optional `wait_for_lease_ms` queue). If an agent crashes or disconnects, the daemon detects socket EOF and immediately frees the lease.
- **Clean audit log:** `~/.local/state/agent-desktop/events.jsonl` logs session start/end, caller host/agent, step counts, and stops (never logging typed text or clipboard contents).

---

## 6. Unattended, Clamshell & Locked Mac Behavior (Air + Pro Scenario)

> [!IMPORTANT]
> **Direct answer to "working on Pro while Air is locked and plugged in":**
> Because of how macOS WindowServer works, **a truly locked Mac (`loginwindow` active) cannot have its user desktop apps captured or driven** — macOS hides user windows behind the secure login screen, blocks `AXUIElement` on background user apps, and only lets ScreenCaptureKit see the lock screen.
> **However, a plugged-in Mac with its display off / dimmed / lid closed CAN run desktop agents 24/7** if configured cleanly.

### Exact macOS State Matrix

| Air State | ScreenCaptureKit | `CGEvent` Input | `AXUIElement` | Works for agents? |
| --- | --- | --- | --- | --- |
| **Unlocked, screen on** | Full | Full | Full | **Yes (native)** |
| **Unlocked, display asleep (timeout)** | Fails while asleep | Drops while asleep | Throttled | **Yes — daemon auto-wakes display** via `IOPMAssertionDeclareUserActivity` + holds `PreventUserIdleDisplaySleep` during lease |
| **Unlocked, lid closed (clamshell) + NO external/virtual display** | Fails (`-3815`, no framebuffer) | Fails / coordinate drift | Throttled | **No** (WindowServer tears down display) |
| **Unlocked, lid closed (clamshell) + Virtual Display or $5 dummy plug** | **Full** | **Full** | **Full** | **Yes — 100% reliable, physical panel off** |
| **Screen locked (`loginwindow` active)** | Lock screen only | Lock screen only | Blocked for user apps | **No** (macOS OS boundary) |

### Two Clean Ways to Make Your Pro → Air Workflow Work 24/7

1. **Setup A — Native Air Desktop (Recommended for your always-online Air runner):**
   - Keep the Air's session **unlocked** (disable *"Require password after screen saver begins or display is turned off"* on Air; keep FileVault enabled for reboot/theft protection, or use a dedicated macOS runner user).
   - Keep a **virtual display** active on the Air (via BetterDisplay virtual screen, a `CGVirtualDisplay` helper, or a tiny $5 USB-C/HDMI dummy plug) so the WindowServer framebuffer stays alive even with the lid closed or physical screen brightness at `0%`.
   - **Built into `<prefix>-macos`:** When a remote call arrives from Pro while Air's display has timed out, the daemon checks `CGSessionCopyCurrentDictionary`:
     - If **display asleep (unlocked)**: automatically fires `IOPMAssertionDeclareUserActivity` to wake the framebuffer and holds a `PreventUserIdleDisplaySleep` assertion for the duration of the active lease, then releases it when idle.
     - If **screen locked (`CGSSessionScreenIsLocked == true`)**: fails fast with structured error `screen_locked` (instead of hanging or blindly clicking the lock screen).
2. **Setup B — Host Air Locked + Headless macOS/Linux VM on Air:**
   - If you require the host Mac session to stay locked for physical security (e.g. in a shared space), run a lightweight headless guest VM on Apple Silicon (`Virtualization.framework` via `tart run --no-graphics`, or a Linux headless compositor on a VPS/VM).
   - Inside the guest VM, the desktop stays unlocked on its own virtual display and runs `<bin>d` over Tailscale, completely unaffected when the host Air is locked.

---

## 7. macOS Backend & Local Self-Signed TCC Stability (`desktop-macos`)

### 7.1 Threading & Crate Stack
- **Main thread (`NSApplication.run()`):** `ActivationPolicy::Accessory` (`LSUIElement = 1`), multi-mode floating `NSPanel` pill (`Double-Esc or Stop`, `Paused (you have control) · Resume | Stop`, and non-blocking `Allow | Cancel | Stop` step confirmation), full-display click-through Guide Mode overlay panels + tiny dismiss-button panels, global physical mouse/keyboard/Double-Esc `NSEvent` monitors (ignoring synthetic events tagged with `SYNTHETIC_MARK`), and optional `NSAlert` dialog. Receives UI commands from Tokio via `dispatch2::DispatchQueue::main()`.
- **Tokio runtime threads:** UDS + Tailscale HTTP server (`/v1/rpc`, `/v1/screenshot`, `/v1/stream`), lease/policy/batch/stream engine, warm `ScreenCaptureKit` `SCStream` capture & live fan-out (`objc2-screen-capture-kit`, excluding daemon-owned windows via `SCContentFilter`), blocking worker pool for `AXUIElement` + `CGEvent` (`objc2-core-graphics`) + `IOKit` power assertions.
- **No `osascript`, no subprocess spawning, no Swift compilation at runtime.**

### 7.2 Persistent TCC Without an Apple Developer Account

Raw ad-hoc signing (`codesign -s "-"`) changes the binary's `cdhash` on every `cargo build`, which causes macOS `tccd` to silently break Screen Recording and Accessibility grants after every rebuild.

**Clean local solution (`packaging/macos/setup-signing.sh` + `build-app.sh`):**
1. **One-time per Mac (`setup-signing.sh`):** Generates a local RSA/EC **Code Signing** certificate (e.g. `CN=AgentDesktop Local Signer`, extended key usage `codeSigning`), imports it into your login Keychain, and marks it trusted for Code Signing (`security add-trusted-cert` — one macOS Keychain password prompt, once ever).
2. **Every build (`build-app.sh`):**
   - Copies the release binary into `/Applications/<AppName>.app/Contents/MacOS/<bin>d` with a fixed `Info.plist` (`CFBundleIdentifier`, `LSUIElement = true`, `NSScreenCaptureUsageDescription`).
   - Signs the inner binary and outer `.app` bundle with that fixed local certificate and an explicit designated requirement pinned to the certificate's SHA-1/subject + bundle ID (`-r="designated => identifier \"...\" and certificate leaf = H\"<cert-sha1>\""`).
   - Installs/reloads `~/Library/LaunchAgents/<bundle-id>.plist` in `gui/$(id -u)`.
3. **Result:** You toggle Screen Recording + Accessibility ON **once** per Mac in System Settings; every subsequent `cargo build` + redeploy preserves both grants automatically.

---

## 8. Linux & Headless Backend (`<prefix>-linux`)

Behind the same `PlatformBackend` trait:

| Target | Screen Capture | Input Injection | UI Tree | App / Window Info |
| --- | --- | --- | --- | --- |
| **Headless Linux VPS / Container** | Managed `Xvfb` or headless Wayland (`cage` / `mutter --headless`) | `x11rb` (`XTest`) or `reis` (`libei`) | `atspi` (session D-Bus) | `_NET_WM_PID` / AT-SPI + `/proc/<pid>/exe` |
| **Interactive Wayland** (GNOME/KDE/COSMIC) | `ashpd` (`ScreenCast` portal) → PipeWire | `ashpd` (`RemoteDesktop` `ConnectToEIS`) → `reis` (`libei`) | `atspi` (D-Bus AT-SPI2) | Portal / AT-SPI app ID |
| **Interactive X11** | `x11rb` (`MIT-SHM`) | `x11rb` (`XTest`) | `atspi` | `_NET_WM_PID` + `WM_CLASS` |

- **Per-session dynamic Hyprland headless outputs:** On Linux/Hyprland, sessions started with `session_start(isolated_output: true, output_name?)` dynamically create an isolated virtual monitor (`hyprctl output create headless <name>`, default `AD-<short>`) tracked in `HyprlandOutputRegistry`. Within an isolated session, `displays`, `list_windows`, `grim` screenshots (`-o <name>`), `snapshot`/`find` (with per-output `LinuxRefStore` LRU slots so concurrent workers never evict or cross-resolve `@eN` refs), `open_app`/`open_url`/`open_file` (launched silently onto `[workspace <ws_id> silent]`), and `focus_window`/`move_window` stay scoped strictly to that session's output while physical seat HID fallbacks serialize safely behind `seat_lock` without blocking concurrent AT-SPI2 calls. Outputs are automatically removed (`hyprctl output remove <name>`) on `session_end`, client disconnect, lease timeout (`reap_expired_lease`), `stop`, daemon shutdown, or RAII drop.

---

## 9. Multi-Machine Fleet Transport (Tailscale)

- **Local (`host: "local"` or omitted):** Unix domain socket (`0600`), verified via `LOCAL_PEERCRED` / `SO_PEERCRED` (same UID). Zero network stack overhead.
- **Remote (`host: "mac-a" | "mac-b" | "linux-box"`):**
  - Private `~/.config/agent-desktop/fleet.toml` maps aliases to Tailscale hostnames/IPs (never committed to public repos).
  - Daemon binds **strictly** to the Tailscale interface IP (`100.x.y.z:<port>`), never `0.0.0.0`.
  - **Dual auth:** (1) Tailscale WireGuard IP + `tailscale whois` check confirming the peer belongs to your tailnet, plus (2) 256-bit bearer token stored `0600` (never committed to dotfiles).
  - **Binary frame transfer & live streaming:** Screenshots transfer as raw JPEG/PNG bytes over `POST /v1/screenshot` rather than double-base64 JSON, and `POST /v1/stream` serves change-gated NDJSON screen/UI-event streams with idle disconnect detection over the same Tailscale + bearer auth layer (alongside `/v1/rpc`, `/v1/health`, and `/v1/disconnect`).
  - **Fast offline detection:** `list_hosts` uses a 500 ms connect timeout so a sleeping Mac reports `status: "offline"` cleanly.

---

## 10. Tier 2 Always-On OS Collaborator (`desktop-copilot`)

Layered cleanly above `desktopd` without coupling LLM or memory logic into the daemon, Tier 2 turns `desktop` into a fast, zero-idle-token OS collaborator (`crates/desktop-copilot` + `crates/desktop-macos/src/hud.rs` + `crates/desktop/src/copilot.rs`) powered directly by the user's installed official `agy` CLI over JSON-RPC 2.0 ACP (`agy acp --stdio`).

### 10.1 Crate Boundaries & Isolation

- **`desktop-copilot` (`#![forbid(unsafe_code)]`):** Owns the pure-Rust collaborator domain types (`types.rs`), warm persistent `AgyStreamSession` (`agy_session.rs`) over `agy acp --stdio`, 4-tier persistent memory (`memory.rs`), local `t3`/`board` runner & process-group termination (`t3_runner.rs`), and zero-token background `ThreadWatcher` (`watcher.rs`). Decoupled from `desktopd` transport via the mockable `DesktopTransport` trait and uses the injectable `Clock` trait for deterministic testing.
- **`desktop-macos/src/hud.rs`:** Self-contained frosted-glass draggable AppKit Menu-Bar item (`◈`), globally swallowed hotkey interception (default `Option+Space` / `⌥Space` via active `CGEventTap` preserving `SYNTHETIC_MARK` pass-through, with Carbon `RegisterEventHotKey` and `NSEvent` fallbacks), and Spotlight/Raycast-style floating `NSPanel` HUD bridged over `std::sync::mpsc` + thread-safe `HudHandle` (`push_live_update` for live spinner, ordered step trace, streaming reply deltas, real context/cached tokens, live 1 Hz elapsed turn timer + step counter via `set_turn_step_count`, inline Allow / Deny approval bar via `show_permission_prompt` / `clear_permission_prompt`, model switcher chip, **Pin**, **Copy**, **Reset Session (Reload MCPs & Memory)**, **Restart Copilot HUD**, and **Quit**). Publishes its `CGWindowID` into `daemon_owned_window_ids()` for in-process `desktop-macos` ScreenCaptureKit self-exclusion and invokes `set_hud_window_id_hook` so standalone `desktop copilot hud` processes register/clear their window ID with local `desktopd` via `RpcMethod::SetExcludedWindows`. Remains strictly independent of `desktop-copilot`.
- **`desktop/src/copilot.rs`:** Implements `DesktopTransport` for `DesktopClient`, CLI subcommands (`desktop copilot ask|hud|start|stop|restart|state|reset|reload|notify|memory`), and the macOS HUD + Tokio coordinator hosting a warm persistent `Arc<AgyStreamSession>` alongside a dedicated out-of-band control client (so `Stop` and overlay clear never block behind an in-flight RPC) and a local `0600` Unix control socket (`~/.local/state/agent-desktop/copilot-hud.sock`, overridable via `DESKTOP_COPILOT_CONTROL_SOCK`). Runs a best-effort 0-token background `session.prewarm(...)` at HUD startup and after soft reload/reset (cancelled and awaited cleanly on `Quit`/`RestartHud`), reloads optional `copilot.toml` settings and `profile.md`/MCPs on soft reload while preserving `DeskState.active_threads`, defers IPC `reload`/`restart` requests arriving mid-turn until the active turn finishes, coordinates hard self-restart (`KeepAlive.SuccessfulExit = false` non-zero exit `75` under launchd so explicit `Quit` still exits `0` and stays stopped, falling back to in-place `exec` outside launchd), bridges ACP `session/request_permission` to `HudHandle::show_permission_prompt`, forwards live `ToolStart` step counts to the HUD elapsed timer, preserves live token usage across hot ACP model switches, and runs passive WAL checkpointing on reset/shutdown.

### 10.2 Warm Official `agy acp --stdio` Session & Interactive Permissions

Instead of an external model-proxy loop or restarting subprocesses on every turn, `AgyStreamSession` drives the official unmodified `agy` CLI directly over bidirectional JSON-RPC 2.0 ACP (`agy acp --stdio`):

- **ACP handshake, sandbox modes & isolated `settings.json` (ToS & sandbox compliant):** By default (`sandbox_mode = "auto"`, `isolated_gemini_dir = true`), `AgyStreamSession` materializes an isolated lean `--gemini-dir` (`~/.local/state/agent-desktop/agy-copilot-gemini/` for standard layouts, creating a real `0700` `antigravity-cli/` directory with selective symlinks for auth/state entries EXCEPT `settings.json`, writing an isolated `0600` `antigravity-cli/settings.json` carrying Copilot's validated host-local `sandbox_allow` `permissions.allow` rules while preserving user `deny`/`ask` rules, omitting global developer `GEMINI.md`/skills/`hooks.json`, and filtering `mcp_config.json` to `allowed_mcp_servers`, defaulting to Layer-3-agnostic `["desktop", "board"]` (automatically retaining legacy `"t3-code"` only when not explicitly overridden and `board host` is unavailable) with `copilot` MCP injected via ACP `session/new`; gracefully omitted when `~/.gemini` auth state is absent, and opt-out via `copilot.local.toml`) and launches:
  ```text
  AGENT_BOARD_HOOKS=off BOARD_AGENT=antigravity:copilot-<host> agy acp --stdio --add-dir <memory_dir> --gemini-dir <isolated_gemini_dir>
  ```
  (never passing `--agent`, keeping Antigravity billing strictly at 1x) with default `cwd` scoped to `memory_dir` (rather than `$HOME`, so macOS Seatbelt does not mount all of `$HOME` read-write), and performs the standard ACP lifecycle: `initialize` → `session/new` → `session/set_config_option` (`model`, `thought_level`, and `mode`: `"auto"` for `sandbox_mode = "auto"`, `"default"` for `sandbox_mode = "review"`, or omitted when `sandbox_mode = "bypass"` passes `--dangerously-skip-permissions` and displays a `⚠ Bypass` warning badge in the HUD footer & menu bar; legacy `unsafe_skip_permissions = true` remains a backward-compatible alias). Setting `AGENT_BOARD_HOOKS=off` suppresses board-session hooks from injecting unrelated board state into ephemeral Copilot turns, while scrubbing ambient runtime session variables (`T3CODE_THREAD_ID`, `CLAUDE_CODE_SESSION_ID`, `OPENCODE_SESSION_ID`, `ANTIGRAVITY_CONVERSATION_ID`) and injecting a stable per-host `BOARD_AGENT` (`antigravity:copilot-<host>`) ensures the inherited `board` MCP server and shell `board` CLI share one registered board identity without hijacking a parent session. `--add-dir <memory_dir>` scopes sandboxed writes to Copilot's own memory directory, and optional `CopilotConfig::extra_add_dirs` (configured in `copilot.local.toml`, up to `16` entries; deduplicated against `memory_dir` with missing paths skipped) extends sandboxed read/write scope to user-chosen workspace directories.
- **Structured `session/request_permission` allowlist, permission-gated `copilot.allowlist`, & `copilot.fleet_status`:** Incoming server-to-client `session/request_permission` requests are checked by a pure, unit-tested allowlist (`is_auto_allowed_permission`): trusted MCP servers (`desktop`, `copilot`, `t3-code`, `board`, `gemini-notebook`), read-only inspection tools (`read_file`, `find_by_name`, `grep_search`, `list_dir`, `view_file_outline`, plus `list_resources`/`read_resource` on trusted MCP servers), and file edits strictly inside canonicalized `memory_dir` are auto-allowed — **except** blocking `schedule` timers (always denied) and mutating `copilot` MCP `allowlist` calls (`action = "add" | "remove"`, which always prompt via the HUD Allow/Deny approval bar; only `action = "list"` is auto-allowed). When the user approves an `allowlist` mutation in the HUD, `copilot` MCP validates the rule (`command(...)`, `read_file(...)`, `write_file(...)`, `read_url(...)`, or `extra_add_dirs` `dir` — refusing wildcards, shell metacharacters, and dangerous roots), persists it atomically to `0600` `copilot.local.toml`, refreshes Copilot's isolated `antigravity-cli/settings.json`, and queues a deferred soft reload via `HudControlAction::Reload`. `copilot` MCP also exposes read-only `fleet_status` (running outside `agy`'s terminal sandbox) returning Fleet Hub health, `hub_seq`, outbox depth, peer presence, `sandbox_mode`, and best-effort Tailscale IP-to-hostname peer resolution (including macOS `Tailscale.app` CLI fallback), while Layer-3-agnostic interactive cockpit host tools (`host_projects_list`, `host_sessions_list`, `host_session_read`, `host_session_launch`, `host_session_send`) run natively in-process on `board` MCP outside `agy`'s Seatbelt terminal sandbox. All other requests (such as arbitrary `run_command` or writes outside `memory_dir`) route to the configured `PermissionPromptHandler` — in the macOS HUD, rendering an inline **Allow / Deny** approval strip (`HudHandle::show_permission_prompt`) and returning `PermissionDecision::Cancel` (while clearing the strip) if the turn is stopped mid-prompt; in headless CLI mode, safely denying by default unless `sandbox_mode = "bypass"` / `--unsafe-skip-permissions` is explicitly passed.
- **Lean isolated setup & allowlisted MCP inheritance:** With `isolated_gemini_dir = true` (default; opt out via `copilot.local.toml`), `agy acp` skips global `~/.gemini/config/GEMINI.md`, global coding skills, and unrelated MCP servers to cut Turn-1 cold input tokens (~33% reduction) while retaining allowlisted servers from `~/.gemini/config/mcp_config.json` (`allowed_mcp_servers = ["desktop", "board"]`, automatically retaining legacy `"t3-code"` when `board host` is unavailable and `allowed_mcp_servers` is not explicitly overridden; refreshed cleanly on reload/reset). Connect T3 Code's sanctioned MCP server once:
  ```sh
  agy mcp add t3-code "$(t3 mcp url)"
  ```
  so Copilot can query all T3 projects, `"No project"` threads, and linked peer Macs natively over MCP without scraping UI windows. Turn 1 prepends a concise `[copilot-session]` preamble (standing `profile.md` with fleet-shared host-agnostic guidance, matched lazy playbooks, `DeskState` working context / known T3 projects / tracked threads, grounded runtime/fleet identity, an expanded inline MCP cheat-sheet for `board`/`t3-code`/`desktop`, a keyboard/AX slide-navigation rule preferring `key` or background `@eN` over pointer coordinates, and `desktop copilot memory recent` / Guide-Mode guidance); every turn prepends a 1-line sanitized `[desktop-context]` header (`host`, focused `app`, focused `window`) with zero vision tokens unless the agent chooses to inspect further.
- **Hot model & effort switching + real telemetry:** Defaults to `gemini-4-hydrogen` (`Hydrogen (Fast)`); `--model` accepts `gemini-4-hydrogen`, `gemini-helium`, `gemini-4-carbon`, or `gemini-4-neon`, and the macOS HUD switcher cycles live through `Hydrogen` (`gemini-4-hydrogen`), `Helium` (`gemini-helium`), and `Neon` (`gemini-4-neon`). Switching models or reasoning effort (`thought_level`) calls `session/set_config_option` in-place on the warm ACP session — preserving the child PID, conversation history, KV cache, and live context/cached token counts without restarting `agy acp` (falling back to a clean respawn only if the RPC fails or the child exited). Streams `session/update` notifications (`tool_call`, `tool_call_update`, `agent_message_chunk`, `usage_update`) into `StreamTurnEvent`s reporting real `context_tokens`, cumulative `cache_read_tokens`, `spawn_ms`/`ttft_ms`/`total_ms` phase telemetry, and live step counts (`Working · 12s · step 4`).

### 10.3 Zero-Idle-Token Hold, True In-Band Cancel & Deterministic Lifecycle

- **Zero-token pre-warm, bounded HTTP MCP settle & zero idle burn:** `AgyStreamSession::new` spawns no child process. Callers can either spawn lazily on Turn 1 or invoke `AgyStreamSession::prewarm` in the background (as the macOS HUD does on launch, after `Reset`, and proactively after idle/context auto-reset) to run the 0-token ACP handshake (`initialize` → `session/new` → `session/set_config_option`) without sending `session/prompt` or touching `DeskState`/`history.db`. When the effective `mcp_config.json` (the filtered isolated config when `isolated_gemini_dir = true`, else `~/.gemini/config/mcp_config.json`) contains enabled remote HTTP MCP servers (such as `t3-code`), Turn 1 waits only the remaining portion of `http_mcp_settle_ms` (default `2500 ms`, cancel-checked every `25 ms`) since `session/new` completed — **0 ms delay** once pre-warmed past the window or when no HTTP MCP servers are enabled, and reliable Turn 1 tool availability on cold spawns. Between turns the warm `agy acp` process parks blocked on `stdin` (**0 tokens, 0% CPU**) so follow-up turns reuse server-side KV cache immediately.
- **True in-band cancellation (`session/cancel`):** Tripping `stop` (via HUD `Stop`, interrupting with a new prompt, or `Ctrl-C`) sends a JSON-RPC `session/cancel` notification in-band and waits up to a short grace window (`3 s`) for `stopReason: "cancelled"` — preserving the warm `agy acp` PID and server-side KV cache for the next turn (falling back to process-group termination only on timeout or I/O failure).
- **Adaptive automatic resets & proactive background recycle:** Idle auto-reset (`idle_reset_secs = 1800`, 30 min for small contexts; accelerated to `idle_reset_secs / 3 = 600` s once live `context_tokens >= auto_reset_context_tokens / 2`) resets warm sessions with turn context (leaving 0-turn pre-warmed sessions untouched so they never churn at 0 tokens), and resets automatically when live `context_tokens >= auto_reset_context_tokens` (`64_000`), on explicit HUD **Reset** (`session.reset()`), or on `Drop` / future abort (RAII `ActiveWarmGuard`). The macOS HUD coordinator proactively calls `recycle_and_prewarm_if_needed` in the background after context-exceeded turns and on periodic idle checks so the replacement 0-token session is already warm before the user's next prompt.

### 10.4 Lean 4-Tier Memory (`~/.config/agent-desktop/copilot/`)

Constructing `MemoryStore` performs zero disk I/O and read-only lookups never create stray files; writes use atomic `0600` temp-file renames (override root via `--memory-dir` or `DESKTOP_COPILOT_DIR`):

1. **`profile.md`** — Concise standing user preferences & operating rules (warns past `4 KiB`, appends atomically with deduplication and unified diff output). Synced across Fleet Copilot spokes, so host-specific pointers should be host-labeled or left to `[fleet_meta]` and `known_t3_projects_by_host` (`desktop copilot fleet init` prints a non-blocking hint when enrolling a spoke whose `profile.md` contains `## Key Pointers` or `projectId`/`SSH alias` entries).
2. **Lazy `playbooks/<slug>.md`** — Loaded strictly on demand when the focused bundle ID, focused app name, front-matter `triggers:`, or prompt keywords match. **0 bytes loaded** when unmatched; combined payload capped at `8 KiB`.
3. **`desk_state.json`** — Atomic JSON snapshot holding:
   - `active_threads` — tracked T3 threads auto-registered only when tool outputs carry a live status (read/search results omitting status no longer pollute `active_threads`), strictly excluding ephemeral `thread:subagent:*` IDs, and auto-pruning terminal threads after `10m` while capping the list at `8` entries (preferring active non-terminal threads, newest first).
   - `known_t3_projects` — cached `project_name -> project_id` map (up to `32` entries) populated from `t3_project_list` outputs including spilled `steps/*/output.txt` files.
   - Cross-session working context: `recent_files` (up to `5` user working files, automatically excluding MCP `.json` schemas, offloaded `steps/*/output.txt` files, and Copilot DB/state internals) and `last_thread_id` (most recent non-subagent T3 thread pointer).
   - Rolling last-`10` `recent_actions` (persisting completed, `[cancelled]`, and `[failed]` turns alike), `preferred_model`, and transient pointers (`last_host`, `last_window`, `last_pr`, `last_file`).
4. **Optional SQLite FTS5 `history.db`** — WAL-mode `0600` episodic archive of compact task summaries + turn-scoped extracted pointers (`thread_id`, `pr_url`, `board_id`) across completed, cancelled, and failed turns (indexed via FTS5 + `bm25` ranking) plus a structured `events` table persisting background terminal/attention events (such as `ThreadWatcher` T3 thread completions/failures) so they stay internal to Copilot's state without disrupting the HUD chat transcript. Queried **strictly on demand** via `desktop copilot memory recent [--since-id <N>] [--limit <N>]` (compact 1-line-per-episode human output + full `--json`), `desktop copilot memory search`, and `desktop copilot memory events`, never dumped into `MemoryBundle`; runs passive SQLite WAL checkpointing (`MemoryStore::checkpoint_wal`) on reset and shutdown.

### 10.5 Zero-Token Background `ThreadWatcher` & Subtle Notifications

- **Zero LLM tokens & zero idle CPU:** `ThreadWatcher` polls actively pollable threads recorded in `desk_state.json` through the generic `ThreadRunner` trait (`BoardHostThreadRunner` backed by `board host read [--device <alias>] --json` across any Layer-3 cockpit, with automatic local `LocalT3Runner` fallback when `board host` is unavailable) — default every `5 s` while actively running, or reduced `30 s` cadence while transiently `waiting`. Fleet Hub spokes (`poll_remote_hosts = false`) keep owner-scoped polling for local threads only, while standalone HUD instances (`poll_remote_hosts = true`) can also poll named remote hosts via `board host --device <alias>` (deferring cleanly on backoff if `board host` is not yet installed). When no tracked threads are pollable, the Tokio task parks on a `WatcherNotifier` (`tokio::sync::Notify`) with zero timers and zero polling until notified of a tracked thread update.
- **Transient `waiting` vs. terminal/needs-input filtering & silent intermediate updates:** Non-terminal status transitions (such as `preparing -> running`, `starting -> running`, `running -> waiting`, and `waiting -> running`) silently update `desk_state.json` without emitting `WatcherEvent`, consuming `wake_prompt`, or writing `history.db::events` rows. Transient `waiting` threads (e.g. waiting on background `cargo test`, Playwright, or PR checks) continue polling at `waiting_poll_interval` (`30 s`) until they reach a terminal state, explicit user-input state, or age out past `waiting_stale_ttl` (`24 h`, preserving `updated_at` across unchanged polls/reads). Only terminal (`done`, `completed`, `complete`, `finished`, `idle`, `failed`, `error`, `errored`, `cancelled`, `canceled`, `interrupted`, `stopped`) or explicit user-input (`blocked`, `needs_input`, `waiting_for_user`, `awaiting_approval`, `permission_required`, `attention`) transitions persist a structured `BackgroundEventRecord` into `history.db`'s `events` table, consume `wake_prompt`, and emit `WatcherEvent`. The macOS HUD coordinator quietly refreshes only the tracked-thread count badge in the HUD footer/menu without injecting events into or interrupting the user's chat transcript. Optional Guide Mode callout overlays remain opt-in via `WatcherConfig::show_guide_callout`.
- **Permanent-error eviction & transient exponential backoff:** Deterministic permanent `show_thread` errors (such as `"is no longer available"`, `"thread_not_found"`, `"Thread ids belong to one environment"`, or local-only host mismatches) immediately mark the thread `unreachable` in `desk_state.json` (terminal for auto-pruning) and stop polling without emitting fake completion notifications. Transient errors apply per-thread exponential backoff capped at `max_error_backoff` (`300 s`) and mark the thread `unreachable` after `max_consecutive_errors` (`8`) consecutive failures.
- **Subtle native OS notifications (opt-in):** `desktop copilot notify --title <T> --body <B> [--subtitle <S>] [--sound]` delivers a sanitized native OS notification banner (with bounded timeout and concurrency) without opening or stealing focus from the HUD. Setting `DESKTOP_COPILOT_NOTIFY_ON_COMPLETE=1` opts in to quiet native OS notifications when `ThreadWatcher` observes a terminal/needs-input thread transition (disabled by default).

### 10.6 Local Bilingual TTS Talk-Back (OmniVoice 4-bit MLX + Auto Dual-Ref)

Layered cleanly inside `desktop-copilot::tts` (`#![forbid(unsafe_code)]`, leaving `desktop-proto`, `desktop-core`, `desktopd`, and Linux CI completely free of MLX or audio dependencies), Copilot HUD supports 100% local bilingual (English + Chinese code-switching) spoken talk-back powered by **OmniVoice (`mlx-community/OmniVoice-bf16`) with in-memory 4-bit MLX backbone quantization**:

- **Managed MLX sidecar worker, persistent `tts-venv` & zero idle RAM:** Uses `0 MB` when muted; when `tts.enabled = true`, pre-warms in the background at HUD launch, `Speak` toggle, and soft reload (showing `"Loading…"` in the HUD pill and surfacing startup/synthesis errors via a non-blocking toast, with cancellable startup on mute/unload/shutdown). `desktop copilot voice setup` provisions a persistent Python virtual environment (`~/.local/share/agent-desktop/tts-venv`, overridable via host-local `tts.venv_dir`) using `uv venv --no-project --python 3.12` and `uv pip install mlx-audio soundfile` (skipping reinstall when imports already succeed, rebuilding cleanly on `--force`, and supporting non-mutating `--check-only`). When the persistent venv is ready on disk, the worker launches directly via `<venv_python> -u <worker_script>` for zero `uv` startup overhead and offline-safe wake-from-idle; when absent, it falls back cleanly to `uv run --python 3.12 --with mlx-audio --with soundfile python -u <worker_script>`. Speaks line-oriented stdio JSON (isolating fd 1 for JSON frames while redirecting MLX/Python stdout noise to `stderr`), quantizes `model.backbone` `nn.Linear` layers to 4-bit (`group_size=64, bits=4`) while keeping `embed_tokens`, `norm`, `audio_embeddings`, `audio_heads`, and `audio_tokenizer` in full precision, and shuts down automatically after `tts.idle_unload_secs` (default `600 s`, matching `AgyStreamSession`) and on HUD exit/restart so idle RSS returns to `0 MB`.
- **Separate spoken track vs display track (`DualTrackDemuxer`) & speak-first pre-tool acknowledgements:** When `tts.enabled = true` and `tts.spoken_mode = "summary"` (default), `AgyStreamSession` appends `voice=on` to the per-turn `[desktop-context]` header (zero KV-cache churn and zero overhead when muted) so the model emits a concise 1–2 sentence `<spoken>...</spoken>` talk-back lead followed by the full Markdown display reply. When `tts.ack_mode` allows LLM pre-tool acks (`"auto"` or `"llm_only"`), the Turn 1 preamble also guides the model to optionally emit a very short pre-tool `<spoken>...</spoken>` before slow tools (and at most one brief milestone on long multi-step chains). `DualTrackDemuxer` routes `<spoken>` content directly to `StreamTurnEvent::SpokenDelta` / `SpokenDone`, classifies pre-tool spoken-only segments at `on_tool_boundary()` as transient `StreamTurnEvent::SpokenAck` updates (keeping them out of `display_reply`, Copy, and `history.db` unless no post-tool reply arrives), emits `StreamTurnEvent::SpokenSupersede` when post-tool output begins, and applies a bounded fallback (`tts.max_fallback_chars = 220` + bullet/table/code cutoff with `"More details on screen."` / `"详细内容请看屏幕。"`) if the model omits `<spoken>`. `TtsController` separates `ClauseKind::Ephemeral { ack_epoch, enqueued_at }` from `ClauseKind::Final` so internal superseding, staleness TTL (`ack_max_age_ms`), cold-worker skipping, and progress cooldown (`progress_cooldown_secs`) drop stale acks without touching `Final` speech or user barge-in `generation`. When a slow tool runs past `ack_fallback_delay_ms` with no pre-tool LLM speech (and STT is idle + worker is warm), the HUD speaks a deterministic language-matched tool-status fallback cue (and a priority spoken cue on `Waiting for approval:` prompts), rendering the transient ack above `ActivityLines` until reply text or turn completion clears it; pressing `StartVoiceInput` (`⌥⌥`) also pre-warms an idle-unloaded TTS worker while the user speaks. Setting `tts.spoken_mode = "verbatim"` restores legacy full sanitized read-aloud.
- **Clause-level streaming, sanitizer & digit normalization:** Feeds `StreamTurnEvent::SpokenDelta` into `TtsTurnStream` / `ClauseSplitter`, flushing clauses on natural punctuation (`。`, `！`, `？`, `.`, `!`, `?`, `；`, `;`, `，`, `,`, `\n`, coalescing fragments `< 12` chars) so clause 1 plays while Gemini generates clause 2. Before synthesis, strips Markdown syntax, fenced code blocks, raw URLs, file paths, commit SHAs, thread/board IDs, UUIDs, AX refs, CLI flags, and env vars (keeping full rich Markdown in the HUD card), and optionally normalizes numbers, versions (`v0.4.2`), percentages, and units into language-appropriate words (`53` → `五十三` in CJK clauses, `fifty three` in pure-English clauses) so 8-step diffusion never slurs digits.
- **Auto Dual-Ref voice cloning + Voice Design fallback:** Pre-computes and caches `ref_tokens` once at worker load from optional private reference clips in `~/.config/agent-desktop/voice/` (`0600` `voice-refs.json` + ~3 s `ref-en.wav` & `ref-zh.wav`; never committed to git). Clauses containing any CJK ideograph route to `ref-zh`, while pure-English clauses route to `ref-en`, leaving OmniVoice `language` unset (`"None"`) so code-switched ZH+EN clauses render naturally. When private clips are not configured on a host, falls back cleanly to OmniVoice Voice Design (`instruct = "female, young adult, clear, warm, natural"` + `language = "zh"|"en"`).
- **Speak / Mute toggle, non-muting Stop Speaking controls & STT echo guard:** The macOS HUD bar exposes a context-aware **Speak / Loading… / ■ Stop / Muted** pill (`TtsStatus::synthesizing` keeps it active across inter-clause MLX synthesis gaps without flickering). While TTS is actively playing or synthesizing, left-clicking `"■ Stop"`, pressing first local `Esc` inside the HUD (keeping the HUD open to read; second `Esc` dismisses), pressing `Cmd+.`, pressing global `Esc`, clicking Menu Bar **"Stop Speaking"**, or running `desktop copilot voice stop` (over `copilot-hud.sock` via `HudControlAction::StopSpeaking`) triggers instant barge-in (`< 20 ms`, typically `< 1 ms` CoreAudio ring flush + generation fence + pending clause clear) **without** muting `[tts].enabled` or breaking `AgyStreamSession`. Option-clicking `"■ Stop"`, clicking the idle pill, or toggling Menu Bar **"Speak Replies (Local TTS)"** persists `[tts].enabled` atomically to `~/.config/agent-desktop/copilot.toml`. `TtsEchoGuard` exposes a lock-free atomic `is_speaking()` flag and `tokio::sync::watch::Receiver<bool>` strictly for live speaker audio so local STT microphone capture automatically pauses/gates while TTS plays.
- **Configuration (`~/.config/agent-desktop/copilot.toml`):**
  ```toml
  [tts]
  enabled = false                  # toggled by HUD Speak / Mute button
  spoken_mode = "summary"          # "summary" (dual-track <spoken>) | "verbatim" (full read-aloud)
  max_fallback_chars = 220         # fallback cap + brief cue when model omits <spoken>
  ack_mode = "auto"                # "auto" | "llm_only" | "fallback_only" | "off"
  ack_fallback_delay_ms = 1800     # delayed tool-status fallback timer (0 disables; 200..=15000)
  ack_max_age_ms = 2500            # stale ephemeral ack drop threshold (200..=30000)
  progress_cooldown_secs = 8       # minimum cooldown between mid-chain progress acks (0..=120)
  model = "mlx-community/OmniVoice-bf16"
  steps = 8                        # 1..=32 (8 = ~0.8-1.0s TTFA on M3; up to 12 for higher quality)
  normalize_digits = true          # expand digits/versions/percentages for EN & ZH
  idle_unload_secs = 600           # unload MLX worker after 10 min idle (0 MB idle RSS)
  # venv_dir = "~/.local/share/agent-desktop/tts-venv"  # optional host-local persistent TTS venv
  voice_dir = "~/.config/agent-desktop/voice"
  voice_design_instruct = "female, young adult, clear, warm, natural"
  ```

### 10.7 Local Bilingual Voice Input (SenseVoice INT8 + Silero VAD)

Layered cleanly inside `desktop-copilot::stt` (`#![forbid(unsafe_code)]`, with ONNX runtime bindings gated behind the opt-in `local-stt` Cargo feature so `desktop-proto`, `desktop-core`, `desktopd`, and Linux CI stay lean), Copilot HUD supports 100% local, zero-cloud bilingual (English + Chinese code-switching) voice input powered by **SenseVoice INT8 (`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`) + Silero VAD**:

- **Zero-idle CPU & memory lifecycle:** The macOS CoreAudio microphone stream (`cpal`) opens strictly while recording and closes immediately before decoding starts (`0%` idle CPU, macOS drops the orange microphone indicator immediately on stop). SenseVoice + Silero VAD ONNX models (~570 MB RSS) load lazily on first voice activation (buffering live mic PCM while warming so early speech is never lost) and unload automatically after `stt.idle_unload_secs` (default `600 s`) and on HUD exit/restart.
- **Zero-loss onset pre-roll, pause-tolerant endpointing & manual-stop flush (`VoicePipeline` / `SttController`):** Keeps a rolling 400 ms (`6,400` samples @ 16 kHz) onset pre-roll ring buffer prepended when Silero VAD triggers (`threshold = 0.30`, `min_silence = 0.75 s`, `min_speech = 0.20 s`, `max_speech = 15.0 s`) so soft initial consonants are never clipped and brief mid-sentence breaths stay within one segment. In hands-free toggle mode (`auto_stop_on_pause`), `SttController` waits an additional `pause_grace_ms` continuation window (default `350 ms`, cancelled automatically if speech resumes or continues past `max_speech_ms`) before auto-finalizing, joining multi-segment continuations cleanly. On manual stop or push-to-talk release, appends 600 ms of trailing silence, flushes Silero VAD, and decodes any buffered short push-to-talk audio immediately without waiting for the pause grace window.
- **Global background hotkey, prominent on-screen speaking indicator & TTS echo guard:** Works globally in the background via **double-tap `Option` (`⌥⌥`, `double_option` / `double_alt`)** (configurable under `[stt].hotkey`, also accepting standard modifier+key chords) even when the HUD is hidden or unfocused, without stealing keyboard/mouse focus or causing foreground `NSBeep`s (with strict interruption guards—including explicit chording interruption from the swallowed `Option+Space` `CGEventTap` / Carbon hotkey callback—so `Option+key` and `Option+Space` chords never trigger `⌥⌥`, and showing `◈🎙` in the macOS menu bar while listening). Default `mode = "hybrid"` supports both quick double-tap (`< 350 ms` on 2nd press → hands-free toggle until pause or a single clean tap of `⌥` / the configured bare modifier to early-send immediately without waiting for VAD silence timeout) and tap-then-hold (`>= 350 ms` → push-to-talk releasing immediately to transcribe), alongside explicit `"toggle"` and `"push_to_talk"` modes. While voice capture is active and the main HUD is hidden, a non-activating top-center floating **Voice Pill** (`HudVoicePanel`, excluded from ScreenCaptureKit via `hud_voice_pill_window_id()`) appears with a glowing crimson/blue ring, RMS-reactive beacon halo, 5-bar animated waveform, and `"Listening"` / `"Speaking"` / `"Transcribing…"` status (click to stop & send, Option-click or `Esc` to cancel); when the main HUD is visible, the HUD itself lights up with a crimson/blue glowing border and header wash, a high-contrast solid-crimson **Mic** pill with a 3-bar perceptual RMS meter (`● ▁▃▁` … `● ▇█▇`), and a live composer listening prompt. Option-click / `Esc` cancels capture cleanly, and mic start pauses TTS playback and silences currently playing/queued audio without invalidating an in-flight Copilot turn's upcoming `<spoken>` reply (deferred replies automatically play once STT/dictation returns to `Idle`, while `AutoSubmit` of a replacement prompt triggers full TTS barge-in) alongside lock-free `TtsEchoGuard::is_speaking()` echo gating inside the capture callback. When `stt.auto_submit = true` (default), transcribed speech dispatches directly into the warm `AgyStreamSession`; when `false`, it populates the HUD composer and focuses the HUD for review. When `stt.filter_filler_utterances = true` (default), standalone Chinese/English hesitation-only utterances (e.g. `"呃。"`, `"嗯."`, `"um..."`) are ignored before LLM dispatch (updating the idle HUD status non-intrusively without interrupting active turns), while genuine short confirmations (`"好"`, `"对"`, `"谢谢"`, `"yes"`, `"ok"`, `"stop"`) always pass through.
- **Packaging & permissions:** `packaging/macos/Info.plist.tmpl` includes `NSMicrophoneUsageDescription`, and `./packaging/macos/build-app.sh --copilot` builds `desktop` with `--features local-stt` and signs `/Applications/AgentDesktop.app` so macOS Microphone TCC grants persist across rebuilds.
- **Standalone system-wide dictation (`[dictation]` + `⌃⌃` + `desktop dictate`):** Shares the same zero-idle-RAM local SenseVoice + Silero VAD `SttController` and `TtsEchoGuard` while remaining completely decoupled from the Copilot HUD conversation flow (`AgyStreamSession`, `DeskState`, `history.db`, and HUD composer are untouched). Triggered globally via **double-tap `Control` (`⌃⌃`, `double_control`)** — non-conflicting with `Option+Space` and `Double-Option` (and also supporting custom `KeyCombo` triggers swallowed via `CGEventTap` with conflict validation) — or from the Menu Bar **"Dictate (`⌃⌃`)"** item. Hands-free dictation never auto-stops on VAD silence/pause timeouts (`auto_stop_on_pause = false`): it accumulates across pauses until explicitly stopped via a single `Control` tap, clicking the floating pill / menu bar item, or cancelled cleanly via `Esc` (while holding the second `Control` press `>= 350 ms` in `hybrid` mode still acts as push-to-talk). Displays the non-activating top-center floating pill in a distinct **emerald/teal** theme (`"Dictating"` / `"Dictating…"` / `"Transcribing…"` and `◈✎` in the menu bar, shown even when the Copilot HUD is open without glowing the HUD), and delivers recognized text via `desktop_macos::insert_dictated_text_at_cursor` (default: clipboard save/restore + synthetic `Cmd+V` with `180 ms` settle, or opt-in `insert_method = "type"`). Before pasting or typing, inspects the focused macOS target (`AXFocusedUIElement`): if a clearly non-editable target is focused (e.g. Finder desktop, button, list, or read-only web page body), skips synthetic `Cmd+V`/keystrokes, keeps the text on the clipboard without restoring the previous clipboard, and shows a brief non-activating recovery toast (`"Dictation copied (no input focused)"`). Every non-dry-run dictation is persisted with timestamp, text, target app/window, and delivery status (`inserted` / `kept_on_clipboard` / `failed`) to a bounded `0600` JSONL log (`~/.local/state/agent-desktop/dictation-history.jsonl`, default 200 entries / 30 days) accessible via the Menu Bar **"Recent Dictations"** submenu (1-click copy / Copy Last Dictation / Clear History) and CLI (`desktop dictate [--status] [--dry-run] [--duration <N>] [--method paste|type]`, `desktop dictate history [--limit N] [--search Q] [--full]`, `desktop dictate copy [ID] [--stdout]`, `desktop dictate clear`).
- **Configuration (`~/.config/agent-desktop/copilot.toml`):**
  ```toml
  [stt]
  enabled = true
  hotkey = "double_option"         # double-tap Option/Alt (⌥⌥), key combo, or "" / "none" to disable
  mode = "hybrid"                  # "hybrid" (<350ms tap / >=350ms hold) | "toggle" | "push_to_talk"
  auto_submit = true               # true = dispatch straight to Copilot; false = populate composer
  filter_filler_utterances = true  # ignore standalone hesitation fillers ("呃。", "um...") before LLM dispatch
  models_dir = "~/.local/share/agent-desktop/models"  # ~ expands to $HOME; or DESKTOP_COPILOT_MODELS_DIR env
  threads = 4                      # ONNX Runtime CPU threads (1..=16)
  idle_unload_secs = 600           # unload ONNX models after 10 min idle (0 MB idle RSS)
  vad_threshold_percent = 30       # 0.30 Silero VAD onset threshold
  min_silence_ms = 750             # 0.75s VAD silence before closing a speech segment
  pause_grace_ms = 350             # 0.35s continuation grace in hands-free toggle mode (0 = immediate)
  min_speech_ms = 200
  max_speech_ms = 15000
  preroll_ms = 400

  [dictation]
  enabled = true                   # standalone system-wide dictation (0 MB idle; shares local STT)
  hotkey = "double_control"        # double-tap Control (⌃⌃), key combo, or "" / "none" to disable
  mode = "hybrid"                  # "hybrid" (<350ms tap / >=350ms hold) | "toggle" | "push_to_talk"
  insert_method = "paste"          # "paste" (clipboard save/restore + Cmd+V) | "type" (CGEvent Unicode)
  restore_clipboard = true         # restore previous plain-text clipboard after paste settles
  paste_settle_ms = 180            # ms to wait after Cmd+V before restoring clipboard (50..=1500)
  trailing_space = false           # append a trailing space after each non-empty insertion
  history_max_entries = 200        # bounded dictation-history.jsonl cap (0..=5000; 0 disables)
  history_retention_days = 30      # age-based retention window in days (0..=3650; 0 disables)
  ```

### 10.8 Quick-Start Commands & Optional macOS LaunchAgent

```sh
# Single turn via official `agy` (optional: --model, --effort low|medium|high, --no-visual, --cwd, --timeout-ms)
desktop copilot ask "Check open PR checks and summarize any failures"

# Frosted-glass draggable macOS Menu-Bar (◈) + Global Hotkey (Option+Space, override via --hotkey) HUD
desktop copilot hud
desktop copilot hud --model gemini-4-hydrogen --hotkey cmd+shift+space

# Inspect persistent DeskState (model, resolved agy/t3/board paths, tracked threads) or clear transient pointers
# (Menu Bar "Reset Session (Reload MCPs & Memory)" or `desktop copilot reload` recycles `agy acp`, MCPs, `copilot.toml` & `profile.md`)
desktop copilot state
desktop copilot reset
desktop copilot reload            # soft-reload running HUD session (defers if mid-turn)
desktop copilot reload --restart  # clean hard self-restart of running HUD (or Menu Bar "Restart Copilot HUD")

# Send a subtle native OS notification banner without opening or interrupting the HUD
desktop copilot notify --title "Build finished" --body "All workspace checks passed" --sound

# Manage 4-tier memory (profile.md, lazy playbooks, on-demand SQLite FTS5 episodic search & recent log)
desktop copilot memory show
desktop copilot memory add-rule "Prefer Guide Mode overlays over clicking inside browsers"
desktop copilot memory playbooks
desktop copilot memory recent --limit 20
desktop copilot memory recent --since-id 42 --json
desktop copilot memory search "overlay clamp" --app Xcode --limit 5
desktop copilot memory events --kind t3_thread_status --limit 20

# Provision, verify, test, or silence local voice runtimes (OmniVoice TTS + SenseVoice STT)
desktop copilot voice setup
desktop copilot voice setup --stt-only
desktop copilot voice status
desktop copilot voice test --tts-text "Task 53 passed in v0.4.2. 第53个任务已完成。"
desktop copilot voice test --wav /path/to/sample.wav
desktop copilot voice test --mic --duration 5
desktop copilot voice stop

# Optional: install & bootstrap ~/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist
# (LimitLoadToSessionType=Aqua, KeepAlive.SuccessfulExit=false, logs in ~/.local/state/agent-desktop/copilot.{out,err}.log)
./packaging/macos/build-app.sh --copilot

# Manage the installed macOS Copilot HUD LaunchAgent cleanly via launchctl (supports --json)
desktop copilot start
desktop copilot stop
desktop copilot restart

# Fleet-wide Copilot Hub & Spoke commands (Tailscale HTTP + NDJSON sync)
desktop copilot hub --bind tailscale --port 9488 --token-file ~/.config/agent-desktop/hub-token
desktop copilot fleet init --role spoke --hub-url http://<hub-tailscale-ip>:9488 --host-alias mac-a --token-file ~/.config/agent-desktop/hub-token
desktop copilot fleet status [--json]
desktop copilot fleet sync [--json]
```

### 10.9 Fleet-Wide Copilot Hub & Offline-First Spoke Sync (`desktop-copilot::hub`)

To make `desktop-copilot` operate as one unified collaborator across a multi-machine fleet (`mac-a`, `mac-b`, headless Linux servers) with **0 ms network wait on interactive HUD turns**:

- **Layered split configuration & onboarding (`desktop copilot fleet init`):** Loads `copilot.toml` (legacy fallback) → `copilot.shared.toml` (synced portable preferences) → `copilot.local.toml` (host-local overrides, always wins; HUD `[tts].enabled` toggles persist strictly here so muting one machine never mutes another). `desktop copilot fleet init` safely splits an existing legacy `copilot.toml` into `copilot.shared.toml` + `copilot.local.toml` (preserving `copilot.toml.bak`, supporting `--dry-run`, and validating the merged result before writing).
- **Always-on Tailscale Hub (`desktop copilot hub` + `packaging/linux/`):** Pure-Rust Axum HTTP + NDJSON push server (`hub.db` SQLite WAL, `0600`) reusing `desktop-core::tailscale` (`detect_tailscale_ipv4` + `TailscaleWhoisCache`) and constant-time SHA-256 bearer token auth over `/v1/copilot/{health,snapshot,delta,docs,push,notify,stream}`. Keeps Tier 1 `desktopd` completely decoupled from Copilot/LLM state. Linux systemd unit templates, an online SQLite WAL backup script + timer (`backup-copilot-hub.sh`, `agent-desktop-copilot-hub-backup.{service,timer}`), and an installer (`install-copilot-hub.sh --user|--system`) live in `packaging/linux/`.
- **Explicit `target_host` routing on `copilot` MCP `reminder` and `notify`:** Both `reminder(action: "add", target_host?)` and `notify(..., target_host?)` accept `"active"` (follow-me to the most recently active unlocked spoke) or an explicit host alias validated at every boundary (`validate_target_host`). Spoke `notify` routes remote or `"active"` alerts via `POST /v1/copilot/notify` (delivering live over `/v1/copilot/stream` or durably queuing in `hub_pending_deliveries` until the host reconnects/unlocks, with clean local fallback if Hub is unreachable for `"active"`).
- **Versioned document sync with deterministic merge:** Syncs `profile.md`, `playbooks/<slug>.md`, and `copilot.shared.toml` via optimistic CAS (`expected_rev`) against a real local mirror under `~/.config/agent-desktop/copilot/` so `agy acp --add-dir` and offline boots work with zero latency. Concurrent `profile.md` `## Standing Rules` bullet additions merge cleanly via case-insensitive union; divergent prose or playbook conflicts fall back to LWW while preserving a `.conflict-<host>-<ts>.md` copy and alerting the HUD.
- **Hub-canonical runtime state + local FTS5 replica + outbox:**
  - `episodes` and `events` carry global `uid`, normalized `origin_host` (never bare `"local"`), and monotonic `hub_seq`; local `history.db` serves FTS5 `history_search` in < 5 ms even offline, flushing unsynced rows asynchronously via outbox.
  - `reminders` run under a **single-owner Hub scheduler** (`target_host = "active"` default routes over outbound NDJSON stream to the most recently active unlocked spoke, queuing in `hub_pending_deliveries` when all spokes are locked/asleep; spoke-local reminder scheduling is disabled to prevent double-firing).
  - `active_threads` carry `environment_id` + canonical `host`, with **owner-scoped `ThreadWatcher`** polling only threads owned by the local machine, and `known_t3_projects_by_host` scoping T3 project IDs per host.
- **Warm cross-host continuity (`[fleet-delta]` + Turn 1 Fleet Handoff):** Fresh Turn 1 preambles include a compact cross-host Fleet Handoff block; already-warm `AgyStreamSession`s track `last_synced_hub_seq` and prepend a bounded `[fleet-delta]` header (capped at 5 episodes / 1,200 chars) only when another host advanced `hub_seq`, preserving server-side KV cache across machine switches.

---

## 11. Performance Budget

| Operation | Current `desktop.js` + `helper.swift` | Target Rust Daemon (Local UDS) | Target Rust Daemon (Tailscale LAN) |
| --- | --- | --- | --- |
| `list_windows` | N/A | **< 10 ms** | **< 20 ms** |
| `snapshot` (AX tree, 250 nodes) | N/A | **30–80 ms** | **45–100 ms** |
| `screenshot` (window WebP/JPEG) | ~250–500 ms (full display + disk) | **40–80 ms** | **70–130 ms** |
| Single `click` | ~100–180 ms (2 process spawns) | **< 15 ms** | **< 30 ms** |
| `set_text` (3,000 chars) | ~2,000 ms (chunked CGEvent) | **< 5 ms** (AX) / **~150 ms** (paste) | **< 175 ms** |
| 5-step form fill + submit + verify | 5 LLM turns + ~2.5 s tool time | **1 LLM turn** + ~120 ms tool time | **1 LLM turn** + ~180 ms |

---

## 12. All-Phase Roadmap & Verification

- **Phase 1 — Core + macOS Local (`proto`, `core`, `macos`, `daemon`, `cli+mcp`, packaging)**
  - Workspace scaffold, `PlatformBackend` trait, full `core` unit tests (injectable `Clock`, lease, batching, opt-in policy, AX pruning).
  - `macos` backend: `AXUIElement` snapshot/`find`/`menu`/`AXPress`/`AXSetValue`, Electron `AXManualAccessibility`, warm `ScreenCaptureKit` + ImageIO + `annotate: true` SoM, tiered `set_text` (AX → clipboard save/restore → `CGEvent`), `IOKit` display wake/keep-awake + lock detection, native `NSPanel` Stop overlay.
  - `setup-signing.sh` + `build-app.sh` + LaunchAgent + live integration check script + drop-in MCP config replacement for Gemini/Antigravity & Claude Code *(untested / as-is: the maintainer does not use Claude, does not intend to test anything using Claude, and users can take it as they see fit)*.
- **Phase 2 — Multi-Machine Fleet (Tailscale RPC)**
  - Tailscale-bound HTTP/2 listener, Tailscale WhoIs + bearer token auth, `~/.config/<bin>/hosts.toml`, `list_hosts`, binary screenshot transfer, Pro ↔ Air end-to-end verification.
- **Phase 3 — Linux & Headless Backend (`linux`)**
  - X11 (`x11rb` + `MIT-SHM` + `XTest`) + `atspi` + managed headless `Xvfb` session (for 24/7 VPS/container GUI), plus Wayland (`ashpd` + PipeWire + `reis` `libei`).
- **Phase 4 — Warm Streaming, Live Guide Overlays & Interactive Safety (Tier 1 macOS — Shipped)**
  - Persistent `SCStream` warm frame ring + shared `StreamHub` change-gated NDJSON push streaming over local UDS and Tailscale HTTP `POST /v1/stream` + `desktop stream` CLI.
  - Native macOS Guide Mode click-through vector overlays (`overlay` MCP/CLI) with TTL expiry, optional dismiss buttons, and `SCContentFilter` self-exclusion across screenshots and active live display streams.
  - Human-priority physical mouse/keyboard yield-pause (`yield_on_mouse_move`, `mouse_deadband_px`) with `Paused (you have control) · Resume | Stop` pill and `resume` MCP/CLI.
  - Non-mutating `act(..., dry_run: true)` / `desktop act --dry-run` numbered live on-screen previews and per-step `confirm: true` non-blocking target highlight + `Allow | Cancel | Stop` pill.
- **Tier 2 (Shipped, v0.4.2 → v0.4.10) — Always-On OS Collaborator (`desktop-copilot`, `desktop-macos/src/hud.rs`, `desktop copilot`)**
  - Pure-Rust `desktop-copilot` crate (`#![forbid(unsafe_code)]`) driving the official unmodified `agy` CLI over JSON-RPC 2.0 ACP (`agy acp --stdio` via `AgyStreamSession`) with `initialize` → `session/new` → `session/set_config_option`, default isolated lean `--gemini-dir` (`isolated_gemini_dir = true`, `allowed_mcp_servers = ["desktop", "board"]` with automatic legacy `"t3-code"` fallback when `board host` is unavailable, auth symlinks only, no `--agent`), zero-token background `prewarm` + proactive background recycle on idle/context reset + bounded remote HTTP MCP readiness settle (`http_mcp_settle_ms = 2500`, 0 ms overhead once pre-warmed or when effective `mcp_config.json` has no HTTP MCP), true in-band `session/cancel` preserving warm PID & KV cache, hot `Hydrogen` / `Helium` / `Neon` and effort switching without process restart, `AGENT_BOARD_HOOKS=off`, `CopilotConfig::extra_add_dirs` workspace directory expansion, structured `session/request_permission` allowlist + interactive macOS HUD Allow/Deny approval bar, expanded Turn 1 MCP cheat-sheet & keyboard/AX slide-navigation guidance, real `context_tokens` / `cache_read_tokens` and `spawn_ms`/`ttft_ms`/`total_ms` telemetry, adaptive zero-idle-token auto-reset (`idle_reset_secs = 1800` / `600` for heavy contexts, `auto_reset_context_tokens = 64_000`), lean 4-tier memory (`profile.md`, lazy `playbooks/*.md`, `desk_state.json` with `recent_files`/`last_thread_id` working context, spilled `t3_project_list` -> `known_t3_projects` parsing, and auto-pruned `active_threads` excluding `thread:subagent:*` & missing-status entries, plus on-demand SQLite FTS5 `history.db` with `desktop copilot memory recent|search|events` and passive WAL checkpointing), and zero-token/zero-idle-CPU `ThreadWatcher` with terminal/attention-only event filtering and opt-in `DESKTOP_COPILOT_NOTIFY_ON_COMPLETE=1` notifications.
  - Frosted-glass draggable macOS Menu-Bar (`◈`) + `Option+Space` Spotlight HUD (`desktop copilot hud`) with live spinner, live 1 Hz elapsed turn timer + step counter (`Working · 12s · step 4`), inline Allow/Deny permission prompt strip, ordered step trace, streaming reply deltas, Pin/Copy/Reset, `desktop copilot {ask,hud,start,stop,restart,state,reset,reload,notify,memory}` CLI, and opt-in macOS LaunchAgent packaging (`./packaging/macos/build-app.sh --copilot`).
  - Core & desktop refinements (v0.4.6 → v0.4.10): native `open_url` action (`http://`/`https://` validated, macOS + Linux + policy/scope/focus-mode enforcement), strict `overlay` deserialization (`deny_unknown_fields`) + 15 s default TTL (`sticky: true` opt-in), Chrome/Electron AX `WalkBudget` ceiling fix (`max_nodes * 5`, up to `5,000` visits), `find`-first MCP guidance, and `ScreenshotParams::max_width` (`1280` px / Q74 default JPEG sizing before SoM annotation, `fit_screenshot` default PNG cap, `0` = native full resolution, `64..=8192` explicit cap, exposed via MCP and `desktop screenshot --max-width`).

---

## 13. Repo & Binary Naming Candidates

Matching your `agent-board` (`board` / `board-proto` / `board-server`) convention:

| Repo Name | CLI / Daemon | Crates | Vibe / Notes |
| --- | --- | --- | --- |
| **`agent-desktop`** *(Recommended)* | `desktop` / `desktopd` | `desktop-proto`, `desktop-core`, `desktop-macos`, `desktop-linux`, `desktop-daemon`, `desktop` | Exact symmetry with `agent-board` (`board`); matches the existing `desktop` MCP server name cleanly. |
| **`agent-pilot`** | `pilot` / `pilotd` | `pilot-proto`, `pilot-core`, `pilot-macos`, `pilot-linux`, `pilot-daemon`, `pilot` | Short, memorable, conveys driving whole machines (not just one screen). |
| **`agent-cue`** | `cue` / `cued` | `cue-proto`, `cue-core`, `cue-macos`, `cue-linux`, `cue-daemon`, `cue` | Stands for *Computer Use Engine*; ultra-short 3-letter CLI. |
| **`agent-screen`** | `ascreen` / `ascreend` | `screen-proto`, ... | Clear, though `screen` collides with GNU `screen`. |
| **`agent-computer`** | `acomp` / `acompd` | `computer-proto`, ... | Literal, slightly clunky CLI abbreviation. |
