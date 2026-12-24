#!/usr/bin/env bash
set -euo pipefail

# Build/install agent-desktop Fleet Copilot Hub on Linux with systemd unit +
# periodic online SQLite WAL backup timer.
#
# Usage:
#   ./packaging/linux/install-copilot-hub.sh [OPTIONS]
#
# Options:
#   --user                Install user systemd unit (default: ~/.config/systemd/user)
#   --system              Install system systemd unit (/etc/systemd/system, /usr/local/bin)
#   --skip-build          Reuse existing `desktop` binary instead of running cargo build
#   --bind <tailscale|IP> Hub bind address (default: tailscale)
#   --port <PORT>         Hub TCP port (default: 9488)
#   --token-file <PATH>   Path to 0600 bearer token file (auto-generated if missing)
#   --host-alias <ALIAS>  Optional canonical alias for this Hub host (default: hub)
#   --no-timer            Skip installing/enabling the periodic SQLite backup timer
#   -h, --help            Show this help message

SCOPE="user"
SKIP_BUILD="0"
BIND_ADDR="tailscale"
HUB_PORT="9488"
TOKEN_FILE=""
HOST_ALIAS="hub"
INSTALL_TIMER="1"

usage() {
  cat <<'EOF'
Usage: install-copilot-hub.sh [OPTIONS]

Options:
  --user                  Install systemd --user units and ~/.local/bin/desktop (default)
  --system                Install system systemd units and /usr/local/bin/desktop
  --skip-build            Use existing desktop binary without invoking cargo
  --bind <tailscale|IP>   Bind address for `desktop copilot hub` (default: tailscale)
  --port <PORT>           TCP port for `desktop copilot hub` (default: 9488)
  --token-file <PATH>     0600 bearer token file (auto-generated if missing)
  --host-alias <ALIAS>    Canonical fleet host alias for Hub (default: hub)
  --no-timer              Do not install/enable the periodic SQLite backup timer
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user)
      SCOPE="user"
      shift
      ;;
    --system)
      SCOPE="system"
      shift
      ;;
    --skip-build)
      SKIP_BUILD="1"
      shift
      ;;
    --bind)
      [[ $# -ge 2 ]] || { echo "error: --bind requires a value" >&2; exit 2; }
      BIND_ADDR="$2"
      shift 2
      ;;
    --port)
      [[ $# -ge 2 ]] || { echo "error: --port requires a value" >&2; exit 2; }
      HUB_PORT="$2"
      shift 2
      ;;
    --token-file)
      [[ $# -ge 2 ]] || { echo "error: --token-file requires a value" >&2; exit 2; }
      TOKEN_FILE="$2"
      shift 2
      ;;
    --host-alias)
      [[ $# -ge 2 ]] || { echo "error: --host-alias requires a value" >&2; exit 2; }
      HOST_ALIAS="$2"
      shift 2
      ;;
    --no-timer)
      INSTALL_TIMER="0"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "${HUB_PORT}" =~ ^[1-9][0-9]*$ ]] || (( HUB_PORT > 65535 )); then
  echo "error: --port must be within 1..=65535 (got '${HUB_PORT}')" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "${SCOPE}" == "system" ]]; then
  BIN_DIR="/usr/local/bin"
  SYSTEMD_DIR="/etc/systemd/system"
  SERVICE_USER="${SUDO_USER:-$(id -un)}"
  USER_HOME="$(getent passwd "${SERVICE_USER}" 2>/dev/null | cut -d: -f6 || true)"
  if [[ -z "${USER_HOME}" ]]; then
    USER_HOME="${HOME}"
  fi
  CONFIG_DIR="${USER_HOME}/.config/agent-desktop"
else
  BIN_DIR="${HOME}/.local/bin"
  SYSTEMD_DIR="${HOME}/.config/systemd/user"
  SERVICE_USER="$(id -un)"
  USER_HOME="${HOME}"
  CONFIG_DIR="${HOME}/.config/agent-desktop"
fi

if [[ -z "${TOKEN_FILE}" ]]; then
  TOKEN_FILE="${CONFIG_DIR}/hub-token"
fi

install_atomic() {
  local src="$1"
  local dst="$2"
  local mode="$3"
  local tmp="${dst}.new.$$"
  cp "${src}" "${tmp}"
  chmod "${mode}" "${tmp}"
  mv -f "${tmp}" "${dst}"
}

generate_token_hex() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 32
  else
    od -An -tx1 -N32 /dev/urandom | tr -d ' \n'
    printf '\n'
  fi
}

mkdir -p "${BIN_DIR}"

if [[ "${SKIP_BUILD}" == "0" ]]; then
  echo "Building release 'desktop' binary..."
  cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release --bin desktop
  SRC_DESKTOP="${REPO_ROOT}/target/release/desktop"
else
  if [[ -x "${REPO_ROOT}/target/release/desktop" ]]; then
    SRC_DESKTOP="${REPO_ROOT}/target/release/desktop"
  elif [[ -x "${BIN_DIR}/desktop" ]]; then
    SRC_DESKTOP="${BIN_DIR}/desktop"
  elif command -v desktop >/dev/null 2>&1; then
    SRC_DESKTOP="$(command -v desktop)"
  else
    echo "error: --skip-build specified but no 'desktop' binary found" >&2
    exit 1
  fi
fi

if [[ "${SRC_DESKTOP}" != "${BIN_DIR}/desktop" ]]; then
  install_atomic "${SRC_DESKTOP}" "${BIN_DIR}/desktop" 0755
fi
install_atomic "${REPO_ROOT}/packaging/linux/backup-copilot-hub.sh" "${BIN_DIR}/backup-copilot-hub.sh" 0755
echo "Installed ${BIN_DIR}/desktop and ${BIN_DIR}/backup-copilot-hub.sh"

umask 077
CONFIG_PARENT="$(dirname "${CONFIG_DIR}")"
CONFIG_PARENT_EXISTED="0"
if [[ -d "${CONFIG_PARENT}" ]]; then
  CONFIG_PARENT_EXISTED="1"
fi
mkdir -p "${CONFIG_DIR}"
chmod 0700 "${CONFIG_DIR}"

TOKEN_DIR="$(dirname "${TOKEN_FILE}")"
TOKEN_DIR_EXISTED="0"
if [[ -d "${TOKEN_DIR}" ]]; then
  TOKEN_DIR_EXISTED="1"
else
  mkdir -p "${TOKEN_DIR}"
fi
if [[ "${TOKEN_DIR}" == "${CONFIG_DIR}" || "${TOKEN_DIR_EXISTED}" == "0" ]]; then
  chmod 0700 "${TOKEN_DIR}"
fi

if [[ ! -f "${TOKEN_FILE}" ]]; then
  TMP_TOKEN="${TOKEN_FILE}.new.$$"
  generate_token_hex > "${TMP_TOKEN}"
  chmod 0600 "${TMP_TOKEN}"
  mv -f "${TMP_TOKEN}" "${TOKEN_FILE}"
  echo "Generated 0600 bearer token at ${TOKEN_FILE}"
else
  chmod 0600 "${TOKEN_FILE}"
  echo "Using existing bearer token at ${TOKEN_FILE}"
fi

LOCAL_CONFIG="${CONFIG_DIR}/copilot.local.toml"
if [[ ! -f "${LOCAL_CONFIG}" ]] || ! grep -Eq '^[[:space:]]*\[hub\][[:space:]]*$' "${LOCAL_CONFIG}"; then
  HOME="${USER_HOME}" "${BIN_DIR}/desktop" copilot fleet init \
    --role hub \
    --host-alias "${HOST_ALIAS}" \
    --bind "${BIND_ADDR}" \
    --port "${HUB_PORT}" \
    --token-file "${TOKEN_FILE}"
  echo "Initialized Hub config in ${LOCAL_CONFIG}"
else
  echo "Existing [hub] section detected in ${LOCAL_CONFIG}; preserving existing config."
fi

if [[ "${SCOPE}" == "system" ]] && [[ "$(id -u)" -eq 0 ]] && [[ "${SERVICE_USER}" != "root" ]]; then
  SERVICE_GROUP="$(id -gn "${SERVICE_USER}")"
  if [[ "${CONFIG_PARENT_EXISTED}" == "0" ]]; then
    chown "${SERVICE_USER}:${SERVICE_GROUP}" "${CONFIG_PARENT}"
  fi
  chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${CONFIG_DIR}"
  if [[ "${TOKEN_DIR_EXISTED}" == "0" ]]; then
    chown "${SERVICE_USER}:${SERVICE_GROUP}" "${TOKEN_DIR}"
  fi
  chown "${SERVICE_USER}:${SERVICE_GROUP}" "${TOKEN_FILE}"
fi

render_system_service() {
  local dst="$1"
  local tmp="${dst}.new.$$"
  cat > "${tmp}" <<EOF
[Unit]
Description=agent-desktop Fleet Copilot Hub (Tailscale HTTP + NDJSON sync)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
ExecStart=${BIN_DIR}/desktop copilot hub
Restart=on-failure
RestartSec=3
Environment=RUST_LOG=info
EnvironmentFile=-${CONFIG_DIR}/copilot-hub.env

[Install]
WantedBy=multi-user.target
EOF
  chmod 0644 "${tmp}"
  mv -f "${tmp}" "${dst}"
}

render_system_backup_service() {
  local dst="$1"
  local tmp="${dst}.new.$$"
  cat > "${tmp}" <<EOF
[Unit]
Description=agent-desktop Fleet Copilot Hub online SQLite WAL backup
After=agent-desktop-copilot-hub.service

[Service]
Type=oneshot
User=${SERVICE_USER}
ExecStart=${BIN_DIR}/backup-copilot-hub.sh
EnvironmentFile=-${CONFIG_DIR}/copilot-hub.env
EOF
  chmod 0644 "${tmp}"
  mv -f "${tmp}" "${dst}"
}

if command -v systemctl >/dev/null 2>&1; then
  mkdir -p "${SYSTEMD_DIR}"
  if [[ "${SCOPE}" == "system" ]]; then
    render_system_service "${SYSTEMD_DIR}/agent-desktop-copilot-hub.service"
    if [[ "${INSTALL_TIMER}" == "1" ]]; then
      render_system_backup_service "${SYSTEMD_DIR}/agent-desktop-copilot-hub-backup.service"
      install_atomic \
        "${REPO_ROOT}/packaging/linux/agent-desktop-copilot-hub-backup.timer" \
        "${SYSTEMD_DIR}/agent-desktop-copilot-hub-backup.timer" \
        0644
    fi
    if systemctl daemon-reload >/dev/null 2>&1; then
      systemctl enable --now agent-desktop-copilot-hub.service
      echo "Enabled and started system service agent-desktop-copilot-hub.service"
      if [[ "${INSTALL_TIMER}" == "1" ]]; then
        systemctl enable --now agent-desktop-copilot-hub-backup.timer
        echo "Enabled and started agent-desktop-copilot-hub-backup.timer"
      fi
    else
      echo "Installed system units to ${SYSTEMD_DIR} (systemctl daemon-reload unavailable right now)."
    fi
  else
    install_atomic \
      "${REPO_ROOT}/packaging/linux/agent-desktop-copilot-hub.service" \
      "${SYSTEMD_DIR}/agent-desktop-copilot-hub.service" \
      0644
    if [[ "${INSTALL_TIMER}" == "1" ]]; then
      install_atomic \
        "${REPO_ROOT}/packaging/linux/agent-desktop-copilot-hub-backup.service" \
        "${SYSTEMD_DIR}/agent-desktop-copilot-hub-backup.service" \
        0644
      install_atomic \
        "${REPO_ROOT}/packaging/linux/agent-desktop-copilot-hub-backup.timer" \
        "${SYSTEMD_DIR}/agent-desktop-copilot-hub-backup.timer" \
        0644
    fi
    if systemctl --user daemon-reload >/dev/null 2>&1; then
      systemctl --user enable --now agent-desktop-copilot-hub.service
      echo "Enabled and started user service agent-desktop-copilot-hub.service"
      if [[ "${INSTALL_TIMER}" == "1" ]]; then
        systemctl --user enable --now agent-desktop-copilot-hub-backup.timer
        echo "Enabled and started user timer agent-desktop-copilot-hub-backup.timer"
      fi
    else
      echo "Installed user units to ${SYSTEMD_DIR} (no active systemd --user bus right now)."
    fi
  fi
else
  echo "systemctl not found; skipped systemd unit installation."
fi

cat <<EOF

Next steps to enroll a spoke machine (e.g. mac-a or mac-b):
  1. Copy the bearer token from ${TOKEN_FILE} to the spoke with 0600 permissions:
       chmod 0600 ~/.config/agent-desktop/hub-token
  2. Initialize the spoke config (splits any legacy copilot.toml safely):
       desktop copilot fleet init \\
         --role spoke \\
         --hub-url "http://<hub-tailscale-ip>:${HUB_PORT}" \\
         --host-alias "<host-alias>" \\
         --token-file "~/.config/agent-desktop/hub-token"
  3. Verify connectivity and run an initial sync:
       desktop copilot fleet status
       desktop copilot fleet sync
EOF
