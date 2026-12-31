#!/usr/bin/env bash
# install-service.sh - run the MCP server as an on-demand service of this user.
#
# systemd holds the port, so nothing runs until a client connects. The server
# starts for the first request and ends again once it has been idle for a while.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="stylometric-mcp"
BUILT="${CARGO_TARGET_DIR:-${SCRIPT_DIR}/target}/release/${NAME}"
BIN="${HOME:?}/.local/bin/${NAME}"
UNITS="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
STORE="${STYLOMETRIC_MCP_STORE_DIR:-${XDG_DATA_HOME:-${HOME}/.local/share}/${NAME}/fingerprint_store}"
PORT="${STYLO_MCP_PORT:-8791}"
CONFIG="${STYLO_MCP_CONFIG:-}"
IDLE=1800
ACTION=install

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Install or update the server as a service of the current user (Linux, systemd).
Run ./install-update.sh first; this script copies the executable it built.
A request that is running during an update is ended.

Options:
  -c, --config PATH       LLM settings file, read at every start (default:
                          config.llm.json with its private file here, then in the
                          parent folder, then the settings built into the binary)
  -p, --port N            port on 127.0.0.1 (default: ${PORT})
      --idle SECONDS      end the server after this time without work
                          (default: ${IDLE}, which is 30 minutes)
      --store DIR         folder for stored fingerprints
                          (default: ${STORE})
      --status            show whether the service is installed and running
      --uninstall         remove the service and the copied executable;
                          stored fingerprints and settings are kept
  -h, --help              show this help
EOF
}

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    -c|--config|-p|--port|--idle|--store)
      [ "$#" -ge 2 ] || die "$1 requires a value"
      case "$1" in
        -c|--config) CONFIG="$2" ;;
        -p|--port) PORT="$2" ;;
        --idle) IDLE="$2" ;;
        --store) STORE="$2" ;;
      esac
      shift ;;
    --status) ACTION=status ;;
    --uninstall) ACTION=uninstall ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown argument: $1" ;;
  esac
  shift
done

command -v systemctl >/dev/null 2>&1 || die "systemd is required"
systemctl --user show-environment >/dev/null 2>&1 || die "the systemd manager of this user is not running"

if [ "${ACTION}" = status ]; then
  # Asking systemd, not the server, so that the question does not start it.
  systemctl --user --no-pager status "${NAME}.socket" "${NAME}.service" || true
  exit 0
fi

if [ "${ACTION}" = uninstall ]; then
  systemctl --user disable --now "${NAME}.socket" 2>/dev/null || true
  systemctl --user stop "${NAME}.service" 2>/dev/null || true
  rm -f "${UNITS:?}/${NAME:?}.socket" "${UNITS:?}/${NAME:?}.service" "${BIN:?}"
  systemctl --user daemon-reload
  printf 'Removed. Stored fingerprints, if any, are still in %s\n' "${STORE}"
  exit 0
fi

[[ "${PORT}" =~ ^[0-9]+$ ]] || die "invalid port: ${PORT}"
[[ "${IDLE}" =~ ^[1-9][0-9]*$ ]] || die "invalid number of seconds: ${IDLE}"
command -v curl >/dev/null 2>&1 || die "curl not found in PATH"
[ -x "${BUILT}" ] || die "executable missing; run ./install-update.sh first"

if [ -n "${CONFIG}" ]; then
  [ -f "${CONFIG}" ] || [ -f "${CONFIG%.json}.private.json" ] || die "config not found: ${CONFIG}"
  CONFIG="$(cd "$(dirname "${CONFIG}")" && pwd)/$(basename "${CONFIG}")"
else
  # As in run-server.sh: a folder counts once its settings were filled in.
  for dir in "${SCRIPT_DIR}" "$(dirname "${SCRIPT_DIR}")"; do
    if [ -f "${dir}/config.llm.private.json" ] || { [ -f "${dir}/config.llm.json" ] && ! grep -q 'YOUR_[A-Z]*_HERE' "${dir}/config.llm.json"; }; then
      CONFIG="${dir}/config.llm.json"
      break
    fi
  done
fi

# Quote one word for a unit file, where \, ", % and $ have a meaning.
word() {
  local text="${1//\\/\\\\}"
  text="${text//\"/\\\"}"
  text="${text//%/%%}"
  printf '"%s"' "${text//\$/\$\$}"
}
# Environment= does not expand $.
variable() { local text; text="$(word "$1")"; printf '%s' "${text//\$\$/\$}"; }

COMMAND="$(word "${BIN}") http --idle-exit ${IDLE}"
[ -z "${CONFIG}" ] || COMMAND+=" --config $(word "${CONFIG}")"

systemctl --user stop "${NAME}.socket" "${NAME}.service" 2>/dev/null || true
mkdir -p "${UNITS}" "${STORE}" "$(dirname "${BIN}")"
# A new file under the old name: another process may still run the old one.
install -m 755 "${BUILT}" "${BIN}.new"
mv -f "${BIN}.new" "${BIN}"

cat >"${UNITS}/${NAME}.socket" <<EOF
# Written by MCP-Rust/install-service.sh
[Unit]
Description=Port of the stylometric MCP server

[Socket]
ListenStream=127.0.0.1:${PORT}

[Install]
WantedBy=sockets.target
EOF

cat >"${UNITS}/${NAME}.service" <<EOF
# Written by MCP-Rust/install-service.sh
[Unit]
Description=Stylometric MCP server (started by its socket, ends when idle)
Requires=${NAME}.socket
After=${NAME}.socket

[Service]
ExecStart=${COMMAND}
Environment=$(variable "PATH=${HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin")
Environment=$(variable "STYLOMETRIC_MCP_STORE_DIR=${STORE}")
NoNewPrivileges=yes
EOF

systemctl --user daemon-reload
systemctl --user enable --now "${NAME}.socket" || die "port ${PORT} could not be opened; is another server using it?"

URL="http://127.0.0.1:${PORT}/mcp"
REPLY="$(curl -sS -m 20 -H 'Content-Type: application/json' --data-binary '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' "${URL}")" \
  || die "no answer; see: journalctl _SYSTEMD_USER_UNIT=${NAME}.service"
[[ "${REPLY}" == *"${NAME}"* ]] || die "unexpected answer from ${URL}"

cat <<EOF
Installed: ${URL}
Settings:  ${CONFIG:-built into the executable}
Store:     ${STORE}
The server starts for a request and ends after ${IDLE} idle seconds.

Connect a client, for example Claude Code:
  claude mcp add --scope user --transport http stylometric ${URL}
EOF
if [[ "${REPLY}" == *"SETUP NEEDED"* ]]; then
  printf '\nThe LLM settings still have to be filled in; clients are told what to do.\n'
fi
if [ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)" != yes ]; then
  printf '\nThe port is open while you are logged in. To keep it open always: loginctl enable-linger\n'
fi
