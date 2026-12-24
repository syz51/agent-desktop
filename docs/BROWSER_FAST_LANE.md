# Chromium CDP Fast Lane — Architecture & Security Model

> [!NOTE]
> Design specification and prototype architecture for Pillar 4 (`agent-desktop-122`): an opt-in, pure-Rust (`#![forbid(unsafe_code)]`) Chromium DevTools Protocol (CDP) fast lane inside `desktop-core` (`BrowserFastLaneBackend`) with transparent fallback to the OS Accessibility backend (`desktop-macos` / `desktop-linux`).

---

## 1. Motivation & Profiling Evidence

Profiling real `agent-desktop` workloads (`events.jsonl` across 99 timed `act` batches totaling `125.56 s` of daemon execution time) showed that **72.6% (`91.14 s`) of all `desktop.act` daemon time was spent driving a Chromium browser (`Helium`) through macOS `AXUIElement`**:

- **Slow, truncated AX IPC walks (`150–250 ms`):** Walking deep React/SPA DOM trees over macOS `AXUIElement` IPC hits traversal deadlines and requires repeated `find` / `snapshot` passes.
- **Opaque custom web widgets:** Custom React dropdowns, ARIA comboboxes, and unlabeled SVG icon buttons inside `<div>` wrappers often ignore or misroute OS-level `AXPress`.
- **Rich web editors (CodeMirror, Monaco, ProseMirror, Lexical):** Do not support `AXSetValue`, forcing clipboard save/paste + `150 ms` async paste-settle delays or slow key-by-key typing.
- **Background disruption:** Pointer clicks or focus-borrowing over HID events interrupt the user when targeting an unfocused browser window, whereas CDP `Input.dispatchMouseEvent` and `Input.insertText` operate directly on the target tab without moving the cursor or raising the window.

At the same time, keeping all browser automation inside `desktop`'s unified `PlatformBackend` contract preserves one consistent tool surface (`snapshot`, `find`, `act`, `read_text`, `wait`, `screenshot(annotate: true)`, `overlay`) with **zero `/v1` wire breaking changes**.

---

## 2. Evaluated Alternatives

| Dimension | Option A: Native Chromium CDP (`DevToolsActivePort` / Loopback WS) — **Chosen** | Option B: Custom WebExtension + Native Messaging — *Rejected* |
| --- | --- | --- |
| **Supported browsers** | Works across **Helium**, **Google Chrome**, **Brave**, **Arc**, **Chromium**, **Microsoft Edge**, and **Vivaldi** with zero extension packaging | Requires installing, signing, or sideloading an unpacked extension per browser + per-browser Native Messaging JSON manifests |
| **Daily logged-in browser UX** | Chromium M144+ `chrome://inspect/#remote-debugging` enables local loopback WebSocket debugging on the default profile with a native one-time user consent dialog (no browser restart or CLI flags required); also supports explicit `--remote-debugging-port` custom profiles | Chrome/Brave warn on unpacked developer-mode extensions; Store publication requires review for broad host permissions |
| **Trusted input fidelity** | Native Blink `Input.dispatchMouseEvent`, `Input.insertText`, `Input.dispatchKeyEvent`, and `Accessibility.getFullAXTree` deliver `isTrusted: true` events and full ARIA trees without touching the physical cursor or OS clipboard | Content scripts cannot synthesize `isTrusted: true` input events; using `chrome.debugger` re-introduces CDP plus an intrusive yellow infobar banner on every tab |
| **Security & isolation** | Must be explicitly fenced inside `desktopd` (opt-in policy, loopback-only, command allowlist, origin isolation, secret redaction) — straightforward to enforce and audit in one `#![forbid(unsafe_code)]` Rust module | Origin permissions live in `manifest.json`, but `chrome.debugger` grants equivalent tab-wide privileges while adding extension attack surface |
| **Fallback to OS AX** | Seamless per-call fallback whenever disabled, disconnected, browser chrome (omnibox/tabs/native dialog) is targeted, or a tab's origin is denied | Same, plus an additional failure mode when extension service workers suspend |

**Decision:** Implement **Option A** as a `#![forbid(unsafe_code)]` decorator (`BrowserFastLaneBackend`) in `crates/desktop-core/src/browser/` wrapping any `Arc<dyn PlatformBackend>`.

---

## 3. Architecture & Crate Boundaries

```text
DesktopEngine (lease, policy, kill-switch, audit, batching, Set-of-Marks)
       │
       ▼
BrowserFastLaneBackend (desktop-core::browser, #![forbid(unsafe_code)])
  ├── Opt-in check (`policy.browser.enabled`), browser registry, origin & tab isolation
  ├── Single-flight persistent loopback RFC 6455 CDP client (`ws.rs`, `cdp.rs`)
  ├── Reuses `SnapshotWalkBuilder` + `SnapshotRefLru` emitting `@b1..@bN` refs
  └── Transparent fallback for every ineligible/chrome/denied/failed call
       │
       ▼
Inner PlatformBackend (`MacOsBackend` / `LinuxBackend` / `MockBackend`, `@e1..@eN`)
```

### Key Design Properties

1. **Zero-collision `@bN` refs:** CDP snapshots allocate `@b1..@bN` refs (`snapshot_id: b1, b2, ...`) in `BrowserFastLaneBackend`'s own `SnapshotRefLru`, while OS AX snapshots continue allocating `@e1..@eN` (`s1, s2, ...`). Inspecting a browser and a native app concurrently never collides, and `BrowserFastLaneBackend` routes ref calls (`resolve_ref`, `click_ref`, `scroll_ref`, `set_text`, `read_text`, `alias_snapshot_refs`) in O(1).
2. **Shared pruning, diffing, and Set-of-Marks:** CDP `Accessibility.getFullAXTree` nodes feed into `desktop-core`'s existing `SnapshotWalkBuilder` (round-robin BFS, decorative wrapper flattening, redundant text pruning, interactive-first budgeting, `PostAction::Diff` ref aliasing) and `annotate.rs` renders `@bN` badges directly onto `ScreenCaptureKit` / X11 screenshots using global screen coordinates mapped from the OS window bounds + browser chrome inset.
3. **Zero new runtime dependencies:** Loopback `ws://` transport uses a minimal, `#![forbid(unsafe_code)]` RFC 6455 client over `std::net::TcpStream` (`crates/desktop-core/src/browser/ws.rs`) with explicit read/write timeouts, matching `PlatformBackend`'s synchronous execution model inside `spawn_blocking` without Tokio re-entrancy hazards.
4. **Live config reload:** `PolicyStore` shares one `(mtime, byte_len)`-cached store between `DesktopEngine` and `BrowserFastLaneBackend`. Toggling `[browser].enabled` or updating `deny_origins` / `allow_origins` in `~/.config/agent-desktop/policy.toml` (or via `PolicySet`) takes effect immediately without restarting `desktopd`, and disabling immediately closes cached CDP connections.

---

## 4. Explicit Security Model

Attaching to a logged-in browser via CDP expands the trust boundary compared to OS Accessibility (raw CDP exposes cookies, storage, network bodies, internal `chrome://` pages, and arbitrary JavaScript evaluation). `BrowserFastLaneBackend` enforces **six defense-in-depth invariants**:

### 4.1 Opt-In Policy (`enabled = false` by default)

- `[browser]` in `~/.config/agent-desktop/policy.toml` defaults to `enabled = false`.
- When disabled, `desktopd` never reads `DevToolsActivePort`, never opens a loopback socket, and never triggers Chromium M144+'s `"Allow remote debugging?"` dialog.
- Global `policy.deny_apps` and `policy.confirm_apps` continue to be enforced by `DesktopEngine` before any CDP call runs.

### 4.2 Loopback-Only Transport Validation

- Every discovered (`DevToolsActivePort`) or configured (`[browser.endpoints]`) endpoint is validated before connecting and at `policy.toml` load time:
  - Allowed hosts strictly: `127.0.0.1`, `[::1]`, or `localhost` (no LAN/Tailscale/public IPs, no embedded `user:pass@`, no whitespace/control characters).
  - `DevToolsActivePort` must contain a valid port (`1..=65535`) on line 1 and a WebSocket path starting with `/devtools/browser/` without `..`, `?`, `#`, or control bytes on line 2.
  - HTTP discovery endpoints (`http://127.0.0.1:<port>`) fetch only `GET /json/version` over loopback and re-validate the returned `webSocketDebuggerUrl` against the same loopback rule.

### 4.3 Least-Privilege CDP Command Allowlist

`desktopd` **never** exposes arbitrary CDP passthrough or caller-supplied JavaScript evaluation. Only the minimal commands required for `PlatformBackend` semantics are permitted:

- **Allowed:** `Target.getTargets`, `Target.attachToTarget`, `Target.detachFromTarget`, `Accessibility.getFullAXTree`, `DOM.focus`, `DOM.scrollIntoViewIfNeeded`, `DOM.getContentQuads`, `DOM.resolveNode`, `Input.dispatchMouseEvent`, `Input.insertText`, `Input.dispatchKeyEvent`, and fixed, non-interpolated, parameter-bound `Runtime.callFunctionOn` / `Runtime.evaluate` helpers strictly for viewport geometry, select-all prior to replace, and redacted text reads.
- **Forbidden (never called or exposed):** `Network.getCookies`, `Network.getAllCookies`, `Storage.*`, `Fetch.*`, `Debugger.*`, `Browser.getHistograms`, arbitrary `Runtime.evaluate` of caller code, and `Page.navigate` to non-`http(s)` schemes.

### 4.4 Tab & Origin Isolation

1. **Built-in hard-denied schemes (never attachable via CDP):**
   - `chrome://`, `chrome-untrusted://`, `devtools://`, `chrome-extension://`, `edge://`, `brave://`, `arc://`, `helium://`, `vivaldi://`, `about:`, `view-source:`, `javascript:`, `data:`, `blob:`.
   - `file://` is denied by default unless `allow_file_origins = true` is explicitly set in `[browser]`.
2. **User-configurable origin rules (`allow_origins`, `deny_origins`):**
   - `deny_origins` always wins over `allow_origins` (e.g. `["https://*.bank.example", "https://mail.example.com", "https://vault.example.com"]`).
   - When `allow_origins` is non-empty, only matching `http://` / `https://` origins may attach via CDP; all other origins transparently fall back to OS AX.
   - Wildcard syntax is strictly validated: exact origin (`https://app.example.com`, optional `:port`) or leading subdomain wildcard (`https://*.example.com`, matching subdomains only, never bare suffix hijacking like `evil-example.com`).
3. **Active-tab / window isolation:**
   - CDP attaches strictly to the single `type == "page"` target whose title matches the requested/focused OS browser window (after stripping the trailing ` - <Browser Name>` window suffix).
   - `desktopd` never switches browser tabs, never inspects background tabs from unrelated windows, and falls back to OS AX when tab matching is ambiguous (e.g. two tabs with identical titles in different windows) or when browser chrome (omnibox, tab bar, native menu/dialog) is targeted.
4. **Pre-action origin re-verification:**
   - Because a tab can navigate from an allowed origin to a denied origin (e.g. SSO / password manager / banking checkout) *after* a `@bN` snapshot was captured, every `@bN` mutation and `read_text` re-verifies the target's live URL against origin policy before executing. If the tab navigated to a denied origin, the action aborts with `ErrorCode::PolicyDenied`.

### 4.5 Default-On Secret & Password Redaction (`redact_secrets = true`)

- Unlike OS AX (where macOS `AXSecureTextField` already masks values at the OS level), CDP can read DOM/AX node values. Therefore `browser.redact_secrets` defaults to **`true`** (redaction is active whenever `policy.redact_passwords || policy.browser.redact_secrets`).
- Redacted fields have their `value` replaced with `"••••••••"` in `snapshot`, `find`, and `read_text` whenever any of the following holds:
  - AX role is `textfield:secure` or AX property `isPassword` / `inputType == "password"` is set.
  - HTML `<input type="password">` or `autocomplete` includes secret tokens (`current-password`, `new-password`, `one-time-code`, `cc-number`, `cc-csc`, `cc-exp`, `cc-exp-month`, `cc-exp-year`).
  - Element carries `data-sensitive` or `data-secret` (unless explicitly `"false"`).
- Audit logs (`events.jsonl`) never log typed text, element values, URLs with query strings/fragments, or cookies.

### 4.6 Single-Flight Connection & Anti-Popup Discipline

- `BrowserFastLaneBackend` maintains **one** persistent browser-level WebSocket per endpoint behind a per-endpoint mutex with tiered failure backoff: `5 s` after transient transport or `/json/version` discovery failures, and `300 s` (5 minutes) after Chromium M144+ rejects (`403` / non-`101`) or times out (`15 s` handshake window) a WebSocket consent handshake.
- If Chromium M144+ is displaying its `"Allow remote debugging?"` consent dialog or the user dismissed it, `desktopd` will not spawn parallel reconnect storms or stack duplicate prompts — subsequent calls during backoff fall back cleanly to OS AX.
- Every CDP call checks the shared `stop_flag` (`Double-Esc` / `Stop` kill-switch) before dispatching input.

---

## 5. Transparent Fallback Matrix

| Condition | Behavior |
| --- | --- |
| `policy.browser.enabled == false` (default) | Direct OS AX backend (0 ms CDP overhead, no file reads or sockets) |
| Target app is not a configured Chromium browser | Direct OS AX backend |
| No `DevToolsActivePort` and no `[browser.endpoints]` override | Transparent fallback to OS AX |
| Browser window title cannot be uniquely matched to an open page target | Transparent fallback to OS AX |
| Active tab URL is an internal scheme (`chrome://`, etc.) or denied by `deny_origins` / `allow_origins` | Transparent fallback to OS AX on `snapshot`/`find`; `PolicyDenied` if an existing `@bN` ref's tab navigated to a denied origin |
| `snapshot(root_ref: "@eN")` (OS AX ref, e.g. browser toolbar/omnibox) | Direct OS AX backend |
| `click_ref("@eN")` / `set_text(Some("@eN"))` / `read_text(Some("@eN"))` | Direct OS AX backend |
| CDP connection drops or `/json/version` discovery fails during `snapshot` / `find` | Closes broken socket, starts `5 s` backoff, transparently falls back to OS AX |
| Chromium M144+ `"Allow remote debugging?"` handshake rejected or times out (`15 s`) | Starts `300 s` (5-minute) anti-popup backoff and transparently falls back to OS AX |
| `@bN` element detached or tab closed before `click_ref` / `set_text` | Returns `ErrorCode::StaleRef` with actionable `next` hint |

---

## 6. Supported Browsers & Owner Setup

### Built-In Browser Registry

| Browser | macOS Bundle IDs | Default `DevToolsActivePort` Path |
| --- | --- | --- |
| **Helium** | `net.imput.helium` | `~/Library/Application Support/net.imput.helium/DevToolsActivePort` (Linux: `~/.config/net.imput.helium/DevToolsActivePort`, `~/.config/helium/DevToolsActivePort`) |
| **Google Chrome** | `com.google.Chrome`, `com.google.Chrome.beta`, `com.google.Chrome.canary` | `~/Library/Application Support/Google/Chrome/DevToolsActivePort` (Linux: `~/.config/google-chrome/DevToolsActivePort`) |
| **Brave Browser** | `com.brave.Browser`, `com.brave.Browser.beta`, `com.brave.Browser.nightly` | `~/Library/Application Support/BraveSoftware/Brave-Browser/DevToolsActivePort` (Linux: `~/.config/BraveSoftware/Brave-Browser/DevToolsActivePort`) |
| **Arc** | `company.thebrowser.Browser` | `~/Library/Application Support/Arc/User Data/DevToolsActivePort` |
| **Chromium** | `org.chromium.Chromium` | `~/Library/Application Support/Chromium/DevToolsActivePort` (Linux: `~/.config/chromium/DevToolsActivePort`) |
| **Microsoft Edge** | `com.microsoft.edgemac` | `~/Library/Application Support/Microsoft Edge/DevToolsActivePort` (Linux: `~/.config/microsoft-edge/DevToolsActivePort`) |
| **Vivaldi** | `com.vivaldi.Vivaldi` | `~/Library/Application Support/Vivaldi/DevToolsActivePort` (Linux: `~/.config/vivaldi/DevToolsActivePort`) |

### Enabling on Your Machine (Opt-In)

1. In Helium / Chrome (Chromium M144+), open `chrome://inspect/#remote-debugging` and toggle **Enable remote debugging** (or launch a separate debug profile with `--remote-debugging-port=9222 --user-data-dir=...`).
2. Opt in inside `~/.config/agent-desktop/policy.toml` (or run `desktop policy browser --enable`):

```toml
mode = "open"

[browser]
enabled = true
redact_secrets = true
allow_file_origins = false
# Optional: restrict to specific browsers (omit/empty = all built-in supported Chromium browsers)
browsers = ["Helium", "Google Chrome", "Brave Browser", "Arc"]
# Optional: never attach CDP on sensitive domains (always falls back to OS AX)
deny_origins = [
  "https://*.bank.example",
  "https://vault.example.com",
]
# Optional: restrict CDP strictly to approved origins (empty = all non-denied http/https)
# allow_origins = ["https://github.com", "http://localhost:*"]
# Optional: explicit loopback endpoint override for a custom --remote-debugging-port profile
# [browser.endpoints]
# "Helium" = "http://127.0.0.1:9222"
```

3. On the first CDP snapshot/find against the browser, click **Allow** once on Chromium's native `"Allow remote debugging?"` prompt. All subsequent `snapshot`, `find`, `act`, `read_text`, and `screenshot(annotate: true)` calls on eligible tabs automatically use the CDP fast lane (`@bN` refs) with zero cursor movement and transparent OS AX fallback everywhere else.
