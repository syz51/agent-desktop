#!/usr/bin/env bash
set -euo pipefail

# Safe online SQLite WAL backup for agent-desktop Fleet Copilot Hub (`hub.db`).
# Uses SQLite's online `.backup` API (never raw `cp`) into a 0600 temp file,
# moves it atomically into place, and prunes backups older than KEEP_COUNT.
#
# Environment variables (overridable via CLI flags):
#   HUB_DB      Source hub.db path (default: ~/.config/agent-desktop/copilot/hub.db)
#   BACKUP_DIR  Backup directory   (default: ~/.local/state/agent-desktop/backups)
#   KEEP_COUNT  Snapshots to keep  (default: 14)
#   COMPRESS    Set to 1 to gzip   (default: 0)

HUB_DB="${HUB_DB:-${HOME}/.config/agent-desktop/copilot/hub.db}"
BACKUP_DIR="${BACKUP_DIR:-${HOME}/.local/state/agent-desktop/backups}"
KEEP_COUNT="${KEEP_COUNT:-14}"
COMPRESS="${COMPRESS:-0}"

usage() {
  cat <<'EOF'
Usage: backup-copilot-hub.sh [OPTIONS]

Options:
  --db <PATH>          Path to live hub.db (default: $HUB_DB)
  --backup-dir <DIR>   Destination directory (default: $BACKUP_DIR)
  --keep <N>           Number of newest backups to retain (default: 14)
  --compress           Compress backup with gzip (.db.gz)
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --db)
      [[ $# -ge 2 ]] || { echo "error: --db requires a value" >&2; exit 2; }
      HUB_DB="$2"
      shift 2
      ;;
    --backup-dir)
      [[ $# -ge 2 ]] || { echo "error: --backup-dir requires a value" >&2; exit 2; }
      BACKUP_DIR="$2"
      shift 2
      ;;
    --keep)
      [[ $# -ge 2 ]] || { echo "error: --keep requires a value" >&2; exit 2; }
      KEEP_COUNT="$2"
      shift 2
      ;;
    --compress)
      COMPRESS="1"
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

if ! [[ "${KEEP_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: KEEP_COUNT must be a positive integer (got '${KEEP_COUNT}')" >&2
  exit 2
fi

if ! command -v sqlite3 >/dev/null 2>&1; then
  echo "error: sqlite3 is required for safe online WAL backups" >&2
  exit 1
fi

if [[ ! -f "${HUB_DB}" ]]; then
  echo "error: Hub SQLite database not found at '${HUB_DB}'" >&2
  exit 1
fi

if [[ "${COMPRESS}" == "1" ]] && ! command -v gzip >/dev/null 2>&1; then
  echo "error: --compress requested but gzip is not installed" >&2
  exit 1
fi

umask 077
mkdir -p "${BACKUP_DIR}"
chmod 0700 "${BACKUP_DIR}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TMP_BACKUP="${BACKUP_DIR}/.hub-${STAMP}.tmp.$$.db"
TMP_GZ="${TMP_BACKUP}.gz"

case "${TMP_BACKUP}" in
  *"'"*)
    echo "error: BACKUP_DIR path must not contain single quotes: '${BACKUP_DIR}'" >&2
    exit 2
    ;;
esac

cleanup() {
  rm -f "${TMP_BACKUP}" "${TMP_GZ}"
}
trap cleanup EXIT

# Use SQLite online backup API with a 5s busy timeout (WAL-safe, never raw cp; `-cmd` works on all SQLite 3 versions).
sqlite3 -bail -cmd ".timeout 5000" "${HUB_DB}" ".backup '${TMP_BACKUP}'"
chmod 0600 "${TMP_BACKUP}"

if [[ "${COMPRESS}" == "1" ]]; then
  gzip -c "${TMP_BACKUP}" > "${TMP_GZ}"
  chmod 0600 "${TMP_GZ}"
  FINAL_PATH="${BACKUP_DIR}/hub-${STAMP}.db.gz"
  mv -f "${TMP_GZ}" "${FINAL_PATH}"
  rm -f "${TMP_BACKUP}"
else
  FINAL_PATH="${BACKUP_DIR}/hub-${STAMP}.db"
  mv -f "${TMP_BACKUP}" "${FINAL_PATH}"
fi

# Prune oldest backups beyond KEEP_COUNT (lexicographical UTC timestamp order).
shopt -s nullglob
BACKUPS=("${BACKUP_DIR}"/hub-*.db "${BACKUP_DIR}"/hub-*.db.gz)
shopt -u nullglob

if (( ${#BACKUPS[@]} > KEEP_COUNT )); then
  SORTED_BACKUPS=()
  while IFS= read -r line; do
    SORTED_BACKUPS+=("${line}")
  done < <(printf '%s\n' "${BACKUPS[@]}" | LC_ALL=C sort)
  REMOVE_COUNT=$(( ${#SORTED_BACKUPS[@]} - KEEP_COUNT ))
  for (( i = 0; i < REMOVE_COUNT; i++ )); do
    rm -f "${SORTED_BACKUPS[i]}"
  done
fi

echo "Backed up ${HUB_DB} -> ${FINAL_PATH} (retaining up to ${KEEP_COUNT})"
