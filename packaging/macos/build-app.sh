#!/usr/bin/env bash
set -euo pipefail

# Builds release binaries (`desktopd` + `desktop`), packages /Applications/AgentDesktop.app,
# signs it with the persistent local Code Signing certificate (so macOS TCC grants persist),
# installs `~/.local/bin/desktop`, and loads the gui LaunchAgent.
#
# Usage:
#   ./packaging/macos/build-app.sh             # build, sign, install desktopd + desktop CLI/MCP
#   ./packaging/macos/build-app.sh --copilot   # also install & start the Copilot HUD LaunchAgent

INSTALL_COPILOT=0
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

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
APP_BUNDLE="${AGENT_DESKTOP_APP:-/Applications/AgentDesktop.app}"
BUNDLE_ID="${AGENT_DESKTOP_BUNDLE_ID:-com.syz.agent-desktop}"
COPILOT_LABEL="${AGENT_DESKTOP_COPILOT_LABEL:-$BUNDLE_ID-copilot}"
CERT_NAME="${AGENT_DESKTOP_CERT_NAME:-AgentDesktop Local Signer}"
KEYCHAIN="${AGENT_DESKTOP_KEYCHAIN:-$HOME/Library/Keychains/login.keychain-db}"
BIN_DIR="${AGENT_DESKTOP_BIN_DIR:-$HOME/.local/bin}"
LAUNCH_AGENT_DIR="$HOME/Library/LaunchAgents"
PLIST_PATH="$LAUNCH_AGENT_DIR/$BUNDLE_ID.plist"
COPILOT_PLIST_PATH="$LAUNCH_AGENT_DIR/$COPILOT_LABEL.plist"

if ! grep -Fq "\"$CERT_NAME\"" < <(security find-identity -v -p codesigning "$KEYCHAIN" 2>/dev/null); then
    echo "ERROR: Local signing certificate '$CERT_NAME' not found." >&2
    echo "Run ./packaging/macos/setup-signing.sh once first so TCC permissions survive rebuilds." >&2
    exit 1
fi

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

STAGE_APP="$(mktemp -d "${TMPDIR:-/tmp}/AgentDesktop.XXXXXX")/AgentDesktop.app"
trap 'rm -rf "$(dirname "$STAGE_APP")"' EXIT

mkdir -p "$STAGE_APP/Contents/MacOS"
cp "$REPO_ROOT/target/release/desktopd" "$STAGE_APP/Contents/MacOS/desktopd"
chmod 755 "$STAGE_APP/Contents/MacOS/desktopd"
cp "$REPO_ROOT/target/release/desktop" "$STAGE_APP/Contents/MacOS/desktop"
chmod 755 "$STAGE_APP/Contents/MacOS/desktop"

sed "s|__BUNDLE_ID__|$BUNDLE_ID|g" "$REPO_ROOT/packaging/macos/Info.plist.tmpl" \
    > "$STAGE_APP/Contents/Info.plist"

# Pin the designated requirement to our bundle ID + local certificate leaf hash so tccd
# recognizes every future rebuild as the exact same app identity.
REQ="designated => identifier \"$BUNDLE_ID\" and certificate leaf = H\"$CERT_SHA1\""

echo "Signing $STAGE_APP with '$CERT_NAME' ($CERT_SHA1)..."
codesign --force --sign "$CERT_SHA1" --identifier "$BUNDLE_ID" --requirements "=$REQ" "$STAGE_APP/Contents/MacOS/desktopd"
codesign --force --sign "$CERT_SHA1" --identifier "$BUNDLE_ID" --requirements "=$REQ" "$STAGE_APP/Contents/MacOS/desktop"
codesign --force --sign "$CERT_SHA1" --requirements "=$REQ" "$STAGE_APP"
codesign --verify --deep --strict --verbose=2 "$STAGE_APP"

echo "Installing $APP_BUNDLE..."
rm -rf "$APP_BUNDLE"
cp -R "$STAGE_APP" "$APP_BUNDLE"

mkdir -p "$BIN_DIR"
# Atomic write + rename to a new inode so Apple Silicon macOS never hits a stale
# vnode code-signature cache (`SIGKILL` / "killed") when replacing a previously run binary.
TMP_BIN="$BIN_DIR/desktop.tmp.$$"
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

reload_launch_agent() {
    local uid_num="$1"
    local label="$2"
    local plist="$3"
    if launchctl print "gui/$uid_num/$label" >/dev/null 2>&1; then
        launchctl bootout "gui/$uid_num/$label" 2>/dev/null || true
        for _ in $(seq 1 30); do
            launchctl print "gui/$uid_num/$label" >/dev/null 2>&1 || break
            sleep 0.1
        done
    fi
    launchctl bootstrap "gui/$uid_num" "$plist"
    launchctl kickstart -k "gui/$uid_num/$label"
}

UID_NUM="$(id -u)"
reload_launch_agent "$UID_NUM" "$BUNDLE_ID" "$PLIST_PATH"

echo "AgentDesktop.app installed and desktopd LaunchAgent started."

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

if [[ "$INSTALL_COPILOT" -eq 1 ]]; then
    COPILOT_PATH="$HOME/.local/bin:$HOME/.bun/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    if [[ "$BIN_DIR" != "$HOME/.local/bin" ]]; then
        COPILOT_PATH="$BIN_DIR:$COPILOT_PATH"
    fi
    ESC_COPILOT_LABEL="$(sed_escape_repl "$(xml_escape "$COPILOT_LABEL")")"
    ESC_DESKTOP_BIN="$(sed_escape_repl "$(xml_escape "$APP_BUNDLE/Contents/MacOS/desktop")")"
    ESC_LOG_DIR="$(sed_escape_repl "$(xml_escape "$HOME/.local/state/agent-desktop")")"
    ESC_COPILOT_PATH="$(sed_escape_repl "$(xml_escape "$COPILOT_PATH")")"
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
    TTS_VENV_READY=0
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
