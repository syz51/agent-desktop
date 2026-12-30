# Working in agent-desktop

- Read `docs/DESIGN.md` before changing architecture or RPC behavior. `crates/desktop-proto`
  is the wire contract shared by `desktopd`, `desktop` CLI/MCP, and remote Tailscale peers:
  keep changes backward compatible within `/v1` and update its tests together.
- This repository is public. Never commit real Tailscale IPs, public IPs, machine hostnames,
  bearer tokens, private file paths, or screenshots of personal windows; examples and tests
  use placeholders.
- Crate boundaries:
  - `desktop-proto`: wire types, validation, coordinate mapping, key tables, fleet config
    (`#![forbid(unsafe_code)]`).
  - `desktop-core`: session lease, opt-in policy engine, batch action runner, AX tree search,
    shared Set-of-Marks RGBA annotator, JSONL audit log, injectable `Clock`, `PlatformBackend`
    trait (`#![forbid(unsafe_code)]`).
  - `desktop-macos`: native macOS backend (`AXUIElement`, `ScreenCaptureKit`, `CGEvent`,
    `IOKit`, `AppKit`, plus standalone Menu-Bar `◈` / Option+Space Copilot HUD & voice pill in
    `hud.rs`/`hud_markdown.rs` — strictly independent of `desktop-copilot`). The only crate
    permitted to use `unsafe`, with `#![deny(unsafe_op_in_unsafe_fn)]` and `// SAFETY:`
    comments on every unsafe block.
  - `desktop-linux`: pure-Rust Linux backend (`x11rb` X11/RandR/XTest, authenticated `Xvfb`,
    AT-SPI2 over `zbus`, Wayland portal/tools) (`#![forbid(unsafe_code)]`).
  - `desktop-daemon`: `desktopd` daemon (0600 UDS + optional Tailscale HTTP RPC). Stays
    decoupled from Copilot, LLM sessions, and memory state.
  - `desktop-copilot`: pure-Rust Tier-2 always-on OS collaborator (`#![forbid(unsafe_code)]`),
    layered above `desktopd` via the mockable `DesktopTransport` trait and injectable `Clock`.
  - `desktop`: thin CLI, 14-tool stdio MCP server (`desktop mcp` via `rmcp`), `desktop copilot`
    CLI/HUD coordinator (`copilot.rs`), and `copilot` MCP server (`copilot_mcp.rs`); forwards
    the opt-in `local-stt` feature to `desktop-copilot`.
- Add a crate's dependencies in its own `Cargo.toml`; only shared dependencies belong in the
  workspace manifest.
- Validate inputs at the RPC/CLI boundary; pass typed values inward. Errors returned to
  agents should say what to do next (`RpcError::with_next`).
- Time comes from the injectable `Clock` trait so lease expiry and staleness are testable.
- Checks before every commit:
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace`
  - `shellcheck packaging/macos/*.sh packaging/linux/*.sh`
  - `uv run --no-project python -B -m unittest scripts/test_check_public_hygiene.py`
  - `uv run --no-project python -B scripts/check_public_hygiene.py`
- Add tests with every behavior change.

## `desktop-copilot` Architecture, Boundaries & Checks

Read `docs/DESIGN.md` (§10) before changing Copilot session, memory, voice, or Hub behavior.

- Modules (`crates/desktop-copilot/src/`, `#![forbid(unsafe_code)]`):
  - `agy_session.rs`: warm persistent official `agy acp --stdio` JSON-RPC 2.0 session
    (`AgyStreamSession`) with isolated `--gemini-dir`, allowlisted MCP inheritance,
    `AGENT_BOARD_HOOKS=off`, `BOARD_AGENT=antigravity:copilot-<host>`, hot model/effort
    switching, in-band `session/cancel`, scoped `session/request_permission` allowlist, and
    token/cache telemetry.
  - `memory.rs`, `dictation_history.rs`, `reminders.rs`: 4-tier memory (`profile.md`, lazy
    `playbooks/*.md`, atomic `desk_state.json`, on-demand SQLite FTS5 `history.db` with
    passive WAL checkpointing), bounded dictation history, and reminder scheduling.
  - `thread_runner.rs`, `t3_runner.rs`, `watcher.rs`, `notify.rs`: Layer-3-agnostic
    `board host` runner (`BoardHostThreadRunner`, with `LocalT3Runner` fallback), zero-token
    background `ThreadWatcher`, and native OS notifications.
  - `hub/`: optional Tailscale Copilot Hub (`desktop copilot hub`) and offline-first spoke
    sync (layered `copilot.shared.toml` + host-local `copilot.local.toml`, doc CAS, FTS5
    replica + outbox, single-owner reminder scheduler).
  - `tts/` & `stt/`: local bilingual talk-back (OmniVoice 4-bit MLX sidecar worker,
    `DualTrackDemuxer`, `TtsEchoGuard`) and opt-in local speech-to-text (`local-stt` feature:
    SenseVoice INT8 + Silero VAD; kept opt-in so Linux CI and default builds avoid ONNX
    binary downloads).
- Boundaries:
  - Keep `desktop-copilot` decoupled from `desktop-daemon` (`desktopd`) and `desktop-macos`;
    only `crates/desktop/src/copilot.rs` (and `copilot_mcp.rs`) wires `desktop-copilot`,
    `DesktopClient`, and `desktop-macos/src/hud.rs` together.
  - Keep all Copilot logic offline-testable through `DesktopTransport`, `ThreadRunner`, and
    `Clock` (under the `testing` feature).
  - Never commit private voice clips/manifests (`~/.config/agent-desktop/voice/`), host-local
    `copilot.local.toml` state, real Tailscale IPs, or personal usernames; test fixtures use
    the synthetic `100.64.0.0/24` subnet and generic placeholder users (`alice`, `demo`, `dev`).
- Targeted verification commands for Copilot changes:
  - `cargo test -p desktop-copilot`
  - `cargo test -p desktop --test copilot_e2e`
  - `cargo test -p desktop --lib copilot`
  - `cargo clippy -p desktop-copilot -p desktop --all-targets -- -D warnings`
  - `cargo check -p desktop --features local-stt` (macOS / hosts with local STT enabled)
  - `shellcheck packaging/linux/install-copilot-hub.sh packaging/linux/backup-copilot-hub.sh packaging/macos/build-app.sh`

## Public-Repository Hygiene

- `scripts/check_public_hygiene.py` enforces Tier-1 generic structural checks only (Tailscale
  `*.tail*.ts.net` hostnames, RFC 6598 CGNAT IPs outside `100.64.0.0/24`, absolute `/Users/`
  or `/home/` paths outside generic placeholder users, PEM private keys, and secret token
  prefixes) and runs in SHA-pinned PR CI (`fmt` job). Keep it free of personal domains,
  hostnames, usernames, or private repo names; host-local private deny-patterns stay off
  public Git in `~/.local/state/agents/public-hygiene-deny.json`.

## Merging

- `main` takes changes only through a PR whose `fmt` and `linux` checks pass on a
  branch that is up to date with `main`, with every review thread resolved. Keep that rule.
- When a PR is ready, run `gh pr merge <N> --merge --auto`; GitHub merges it once the checks
  pass. When it is behind `main`, run `gh pr update-branch <N>` too.
- Merge `main` locally only when `gh pr update-branch` reports a conflict; resolve it, run
  the checks above, and push.
