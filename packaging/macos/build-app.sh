#!/usr/bin/env bash
set -euo pipefail

# Builds release binaries (`desktopd` + `desktop`), packages /Applications/AgentDesktop.app,
# signs it with the persistent local Code Signing certificate (so macOS TCC grants persist),
# installs `~/.local/bin/desktop`, and loads the gui LaunchAgent.
#
# Usage:
#   ./packaging/macos/build-app.sh             # build, sign, install desktopd + desktop CLI/MCP
#   ./packaging/macos/build-app.sh --copilot   # also install & start the Copilot HUD LaunchAgent

xml_escape() {
    local s="$1"
    s="${s//&/&amp;}"
    s="${s//</&lt;}"
    s="${s//>/&gt;}"
    printf '%s' "$s"
}

sed_escape_repl() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//&/\\&}"
    s="${s//|/\\|}"
    printf '%s' "$s"
}

run_with_timeout() {
    local max_polls="$1"
    local poll_interval="$2"
    shift 2

    "$@" &
    local cmd_pid=$!
    local polls=0
    while kill -0 "$cmd_pid" 2>/dev/null; do
        if [[ "$polls" -ge "$max_polls" ]]; then
            if ! kill -TERM "$cmd_pid" 2>/dev/null; then
                break
            fi
            sleep "$poll_interval"
            kill -KILL "$cmd_pid" 2>/dev/null || true
            wait "$cmd_pid" 2>/dev/null || true
            return 124
        fi
        sleep "$poll_interval"
        polls=$((polls + 1))
    done
    wait "$cmd_pid"
}

# Parse top-level `state` and `pid` fields from `launchctl print gui/<uid>/<label>` output,
# matching the single-tab block structure used in `crates/desktop/src/copilot.rs` so nested
# blocks (such as `environment = { ... }`) cannot spoof top-level running state.
launch_agent_print_is_running() {
    awk '
        BEGIN { in_service = 0; in_nested = 0; done = 0; state = ""; pid = "" }
        done { next }
        { sub(/\r$/, "") }
        !in_service {
            if ($0 !~ /^\t/ && $0 ~ / = \{$/) { in_service = 1 }
            next
        }
        $0 == "}" && !in_nested { done = 1; next }
        $0 ~ /^\t[^\t]/ {
            if (in_nested) {
                if ($0 == "\t}") { in_nested = 0 }
                next
            }
            if ($0 ~ / = \{$/) {
                in_nested = 1
                next
            }
            if (state == "" && $0 ~ /^\tstate = /) {
                state = substr($0, 10)
                gsub(/^[ \t]+|[ \t]+$/, "", state)
            } else if (pid == "" && $0 ~ /^\tpid = /) {
                val = substr($0, 8)
                gsub(/^[ \t]+|[ \t]+$/, "", val)
                if (val ~ /^[0-9]+$/) {
                    pid = val
                }
            }
        }
        END {
            if (tolower(state) == "running" || (state == "" && pid != "")) {
                exit 0
            }
            exit 1
        }
    '
}

launch_agent_is_running() {
    local service="$1"
    local print_out=""
    if ! print_out="$(launchctl print "$service" 2>/dev/null)"; then
        return 1
    fi
    launch_agent_print_is_running <<< "$print_out"
}

wait_for_launch_agent_running() {
    local service="$1"
    local max_polls="$2"
    local poll_interval="$3"
    local poll=0
    while true; do
        if launch_agent_is_running "$service"; then
            return 0
        fi
        if [[ "$poll" -ge "$max_polls" ]]; then
            return 1
        fi
        sleep "$poll_interval"
        poll=$((poll + 1))
    done
}

reload_launch_agent() {
    local uid_num="$1"
    local label="$2"
    local plist="$3"
    local domain="gui/$uid_num"
    local service="$domain/$label"
    local poll_interval="${AGENT_DESKTOP_LAUNCHCTL_POLL_INTERVAL:-0.1}"
    local bootout_wait_polls="${AGENT_DESKTOP_BOOTOUT_WAIT_POLLS:-100}"
    local start_wait_polls="${AGENT_DESKTOP_START_WAIT_POLLS:-30}"
    local cmd_timeout_polls="${AGENT_DESKTOP_LAUNCHCTL_TIMEOUT_POLLS:-100}"

    # 1. If the LaunchAgent is already loaded, boot it out and wait for it to unload
    #    before bootstrapping the updated plist/binary (launchd exit timeout is 5s).
    if launchctl print "$service" >/dev/null 2>&1; then
        local bootout_rc=0
        run_with_timeout "$cmd_timeout_polls" "$poll_interval" \
            launchctl bootout "$service" >/dev/null 2>&1 || bootout_rc=$?
        if [[ "$bootout_rc" -eq 124 ]]; then
            echo "WARNING: 'launchctl bootout $service' timed out; checking unload status..." >&2
        fi
        local poll=0
        while launchctl print "$service" >/dev/null 2>&1; do
            if [[ "$poll" -ge "$bootout_wait_polls" ]]; then
                echo "ERROR: LaunchAgent $service is still loaded after 'launchctl bootout'." >&2
                return 1
            fi
            sleep "$poll_interval"
            poll=$((poll + 1))
        done
    fi

    # 2. Bootstrap the updated plist (both plists set RunAtLoad=true so launchd starts
    #    the newly installed binary immediately). Retry briefly on transient post-bootout
    #    teardown races unless the service is already loaded.
    local bootstrap_ok=0
    local attempt=0
    local bootstrap_err=""
    local bootstrap_rc=0
    while [[ "$attempt" -lt 3 ]]; do
        bootstrap_rc=0
        bootstrap_err="$(run_with_timeout "$cmd_timeout_polls" "$poll_interval" \
            launchctl bootstrap "$domain" "$plist" 2>&1)" || bootstrap_rc=$?
        if [[ "$bootstrap_rc" -eq 0 ]]; then
            bootstrap_ok=1
            break
        fi
        if launchctl print "$service" >/dev/null 2>&1; then
            bootstrap_ok=1
            break
        fi
        if [[ "$bootstrap_rc" -eq 124 && -z "$bootstrap_err" ]]; then
            bootstrap_err="timed out"
        fi
        attempt=$((attempt + 1))
        if [[ "$attempt" -lt 3 ]]; then
            sleep "$poll_interval"
        fi
    done
    if [[ "$bootstrap_ok" -ne 1 ]]; then
        echo "ERROR: 'launchctl bootstrap $domain $plist' failed (exit $bootstrap_rc): ${bootstrap_err:-unknown error}" >&2
        return 1
    fi

    # 3. Wait for RunAtLoad to reach `state = running`. Avoid calling `launchctl kickstart -k`
    #    immediately after bootstrap: RunAtLoad already launches the fresh binary, and
    #    `kickstart -k` can hang indefinitely on macOS Aqua LaunchAgents while the newly
    #    bootstrapped process is already running cleanly.
    if wait_for_launch_agent_running "$service" "$start_wait_polls" "$poll_interval"; then
        return 0
    fi

    # 4. Fallback only if the service is loaded but did not auto-start: run a bounded
    #    non-destructive `launchctl kickstart` (without `-k`) and verify running state.
    local ks_rc=0
    local ks_err=""
    ks_err="$(run_with_timeout "$cmd_timeout_polls" "$poll_interval" \
        launchctl kickstart "$service" 2>&1)" || ks_rc=$?
    if [[ "$ks_rc" -eq 124 ]]; then
        if launch_agent_is_running "$service"; then
            echo "WARNING: 'launchctl kickstart $service' timed out, but the LaunchAgent is running." >&2
            return 0
        fi
        echo "ERROR: 'launchctl kickstart $service' timed out and the LaunchAgent is not running." >&2
        return 1
    fi
    if [[ "$ks_rc" -ne 0 ]]; then
        if launch_agent_is_running "$service"; then
            return 0
        fi
        echo "ERROR: 'launchctl kickstart $service' failed (exit $ks_rc): ${ks_err:-unknown error}" >&2
        return 1
    fi

    if wait_for_launch_agent_running "$service" "$start_wait_polls" "$poll_interval"; then
        return 0
    fi

    echo "ERROR: LaunchAgent $service did not reach running state after bootstrap/kickstart." >&2
    return 1
}

sign_app_bundle() {
    local stage_app="$1"
    local cert_sha1="$2"
    local bundle_id="$3"
    local req="$4"

    # Sign helper executables inside-out before the bundle's CFBundleExecutable
    # (desktopd) and the bundle itself: signing CFBundleExecutable inspects
    # subcomponents in Contents/MacOS/, which fails on Intel macOS (x86_64)
    # where ld does not ad-hoc sign Mach-O binaries.
    codesign --force --sign "$cert_sha1" --identifier "$bundle_id" --requirements "=$req" "$stage_app/Contents/MacOS/desktop"
    codesign --force --sign "$cert_sha1" --identifier "$bundle_id" --requirements "=$req" "$stage_app/Contents/MacOS/desktopd"
    codesign --force --sign "$cert_sha1" --requirements "=$req" "$stage_app"
    codesign --verify --deep --strict --verbose=2 "$stage_app"
}

STAGE_DIR=""
cleanup_stage_dir() {
    if [[ -n "${STAGE_DIR:-}" ]]; then
        rm -rf "$STAGE_DIR"
    fi
}

main() {
    local INSTALL_COPILOT=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --copilot)
                INSTALL_COPILOT=1
                shift
                ;;
            -h|--help)
                echo "Usage: $0 [--copilot]"
                echo "  --copilot  Also install and bootstrap the macOS Copilot HUD LaunchAgent."
                exit 0
                ;;
            *)
                echo "ERROR: Unknown argument: $1" >&2
                echo "Usage: $0 [--copilot]" >&2
                exit 1
                ;;
        esac
    done

    local REPO_ROOT
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    local APP_BUNDLE="${AGENT_DESKTOP_APP:-/Applications/AgentDesktop.app}"
    local BUNDLE_ID="${AGENT_DESKTOP_BUNDLE_ID:-com.syz.agent-desktop}"
    local COPILOT_LABEL="${AGENT_DESKTOP_COPILOT_LABEL:-$BUNDLE_ID-copilot}"
    local CERT_NAME="${AGENT_DESKTOP_CERT_NAME:-AgentDesktop Local Signer}"
    local KEYCHAIN="${AGENT_DESKTOP_KEYCHAIN:-$HOME/Library/Keychains/login.keychain-db}"
    local BIN_DIR="${AGENT_DESKTOP_BIN_DIR:-$HOME/.local/bin}"
    local LAUNCH_AGENT_DIR="$HOME/Library/LaunchAgents"
    local PLIST_PATH="$LAUNCH_AGENT_DIR/$BUNDLE_ID.plist"
    local COPILOT_PLIST_PATH="$LAUNCH_AGENT_DIR/$COPILOT_LABEL.plist"

    if ! grep -Fq "\"$CERT_NAME\"" < <(security find-identity -v -p codesigning "$KEYCHAIN" 2>/dev/null); then
        echo "ERROR: Local signing certificate '$CERT_NAME' not found." >&2
        echo "Run ./packaging/macos/setup-signing.sh once first so TCC permissions survive rebuilds." >&2
        exit 1
    fi

    local CERT_SHA1
    CERT_SHA1="$(
        security find-identity -v -p codesigning "$KEYCHAIN" \
            | grep -F "\"$CERT_NAME\"" \
            | head -n 1 \
            | awk '{print $2}'
    )"

    echo "Building release workspace..."
    cargo build --manifest-path "$REPO_ROOT/Cargo.toml" --release -p desktop-daemon --bin desktopd
    if [[ "$INSTALL_COPILOT" -eq 1 ]]; then
        echo "Building Copilot CLI/HUD with local SenseVoice + Silero VAD STT support..."
        cargo build --manifest-path "$REPO_ROOT/Cargo.toml" --release -p desktop --bin desktop --features local-stt
    else
        cargo build --manifest-path "$REPO_ROOT/Cargo.toml" --release -p desktop --bin desktop
    fi

    STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/AgentDesktop.XXXXXX")"
    trap cleanup_stage_dir EXIT
    local STAGE_APP="$STAGE_DIR/AgentDesktop.app"

    mkdir -p "$STAGE_APP/Contents/MacOS"
    cp "$REPO_ROOT/target/release/desktopd" "$STAGE_APP/Contents/MacOS/desktopd"
    chmod 755 "$STAGE_APP/Contents/MacOS/desktopd"
    cp "$REPO_ROOT/target/release/desktop" "$STAGE_APP/Contents/MacOS/desktop"
    chmod 755 "$STAGE_APP/Contents/MacOS/desktop"

    sed "s|__BUNDLE_ID__|$BUNDLE_ID|g" "$REPO_ROOT/packaging/macos/Info.plist.tmpl" \
        > "$STAGE_APP/Contents/Info.plist"

    # Pin the designated requirement to our bundle ID + local certificate leaf hash so tccd
    # recognizes every future rebuild as the exact same app identity.
    local REQ="designated => identifier \"$BUNDLE_ID\" and certificate leaf = H\"$CERT_SHA1\""

    echo "Signing $STAGE_APP with '$CERT_NAME' ($CERT_SHA1)..."
    sign_app_bundle "$STAGE_APP" "$CERT_SHA1" "$BUNDLE_ID" "$REQ"

    echo "Installing $APP_BUNDLE..."
    rm -rf "$APP_BUNDLE"
    cp -R "$STAGE_APP" "$APP_BUNDLE"

    mkdir -p "$BIN_DIR"
    # Atomic write + rename to a new inode so Apple Silicon macOS never hits a stale
    # vnode code-signature cache (`SIGKILL` / "killed") when replacing a previously run binary.
    local TMP_BIN="$BIN_DIR/desktop.tmp.$$"
    cp "$REPO_ROOT/target/release/desktop" "$TMP_BIN"
    chmod 755 "$TMP_BIN"
    codesign --force --sign "$CERT_SHA1" --identifier "$BUNDLE_ID" --requirements "=$REQ" "$TMP_BIN"
    codesign --verify --strict "$TMP_BIN"
    mv -f "$TMP_BIN" "$BIN_DIR/desktop"
    echo "Installed CLI/MCP binary to $BIN_DIR/desktop"

    mkdir -p "$LAUNCH_AGENT_DIR" "$HOME/.local/state/agent-desktop"
    sed \
        -e "s|__BUNDLE_ID__|$BUNDLE_ID|g" \
        -e "s|__APP_BIN__|$APP_BUNDLE/Contents/MacOS/desktopd|g" \
        -e "s|__LOG_DIR__|$HOME/.local/state/agent-desktop|g" \
        "$REPO_ROOT/packaging/macos/com.syz.agent-desktop.plist.tmpl" \
        > "$PLIST_PATH"

    local UID_NUM
    UID_NUM="$(id -u)"
    reload_launch_agent "$UID_NUM" "$BUNDLE_ID" "$PLIST_PATH"

    echo "AgentDesktop.app installed and desktopd LaunchAgent started."

    if [[ "$INSTALL_COPILOT" -eq 1 ]]; then
        local COPILOT_PATH="$HOME/.local/bin:$HOME/.bun/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        if [[ "$BIN_DIR" != "$HOME/.local/bin" ]]; then
            COPILOT_PATH="$BIN_DIR:$COPILOT_PATH"
        fi
        local ESC_COPILOT_LABEL ESC_DESKTOP_BIN ESC_LOG_DIR ESC_COPILOT_PATH
        ESC_COPILOT_LABEL="$(sed_escape_repl "$(xml_escape "$COPILOT_LABEL")")"
        ESC_DESKTOP_BIN="$(sed_escape_repl "$(xml_escape "$APP_BUNDLE/Contents/MacOS/desktop")")"
        ESC_LOG_DIR="$(sed_escape_repl "$(xml_escape "$HOME/.local/state/agent-desktop")")"
        ESC_COPILOT_PATH="$(sed_escape_repl "$(xml_escape "$COPILOT_PATH")")"
        local TMP_COPILOT_PLIST
        TMP_COPILOT_PLIST="$(mktemp "$LAUNCH_AGENT_DIR/$COPILOT_LABEL.plist.XXXXXX")"
        if ! sed \
            -e "s|__COPILOT_LABEL__|$ESC_COPILOT_LABEL|g" \
            -e "s|__DESKTOP_BIN__|$ESC_DESKTOP_BIN|g" \
            -e "s|__LOG_DIR__|$ESC_LOG_DIR|g" \
            -e "s|__PATH__|$ESC_COPILOT_PATH|g" \
            "$REPO_ROOT/packaging/macos/com.syz.agent-desktop-copilot.plist.tmpl" \
            > "$TMP_COPILOT_PLIST"; then
            rm -f "$TMP_COPILOT_PLIST"
            exit 1
        fi
        chmod 644 "$TMP_COPILOT_PLIST"
        mv -f "$TMP_COPILOT_PLIST" "$COPILOT_PLIST_PATH"
        local TTS_VENV_READY=0
        if grep -Eq '"venv_ready"[[:space:]]*:[[:space:]]*true' \
            < <(PATH="$COPILOT_PATH" "$BIN_DIR/desktop" copilot voice setup --tts-only --check-only --json 2>/dev/null); then
            TTS_VENV_READY=1
        fi
        if [[ "$TTS_VENV_READY" -eq 0 ]]; then
            if PATH="$COPILOT_PATH" command -v uv >/dev/null 2>&1; then
                echo "Provisioning persistent OmniVoice TTS venv via '$BIN_DIR/desktop copilot voice setup --tts-only'..."
                if ! PATH="$COPILOT_PATH" "$BIN_DIR/desktop" copilot voice setup --tts-only; then
                    echo "WARNING: Failed provisioning persistent TTS venv (continuing; worker will use uv fallback)." >&2
                fi
            else
                echo "NOTE: 'uv' not found on PATH; skipping persistent TTS venv setup (run '$BIN_DIR/desktop copilot voice setup --tts-only' later)." >&2
            fi
        fi
        reload_launch_agent "$UID_NUM" "$COPILOT_LABEL" "$COPILOT_PLIST_PATH"
        echo "Copilot HUD LaunchAgent installed and started ($COPILOT_PLIST_PATH)."
        echo "Press Option+Space (⌥Space) or click ◈ in the Menu Bar to toggle the Copilot HUD; double-tap Option (⌥⌥) for Copilot voice; double-tap Control (⌃⌃) for standalone system-wide dictation."
    fi

    echo "Run '$BIN_DIR/desktop doctor' to verify TCC permissions and daemon status."
}

if [[ "${BASH_SOURCE[0]:-}" == "$0" ]]; then
    main "$@"
fi
