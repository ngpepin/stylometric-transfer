#!/usr/bin/env bash
# install-update.sh - build and verify the executable; never launch a server.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

TARGET_DIR="${CARGO_TARGET_DIR:-target}"
BIN="${TARGET_DIR}/release/stylometric-mcp"
STAMP="${TARGET_DIR}/.build-stamp"
FORCE=0
QUIET=0
STATIC=0

usage() {
cat <<EOF
Usage: $(basename "$0") [options]
Build or update the Rust MCP executable without starting a server.
 -f, --force force recompilation of stylometric-mcp (retain dependency cache)
 -q, --quiet only print warnings and errors
 --static link the C library in, so the executable runs on its own (Linux, glibc)
 --offline force offline Cargo build
 --online allow network access
 --check check build prerequisites without building
 -h, --help show this help
Use ./run-server.sh to launch and health-check the server.
EOF
}

log() { [ "${QUIET}" = 1 ] || printf '%s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

CARGO_MODE="auto"
CHECK_ONLY=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    -f|--force) FORCE=1 ;;
       -q|--quiet) QUIET=1 ;;
    --static) STATIC=1 ;;
    --offline) CARGO_MODE="offline" ;;
    --online) CARGO_MODE="online" ;;
    --check|--dry-run) CHECK_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
       *) usage >&2; die "unknown argument: $1" ;;
 esac
 shift
done

if [[ "${CHECK_ONLY}" == 1 ]]; then
  missing=()
  for component in cargo rustc sha256sum; do
    command -v "$component" >/dev/null 2>&1 || missing+=("$component")
  done
  if (( ${#missing[@]} > 0 )); then
    printf 'host_compatibility_uncertain: missing prerequisites: %s\n' "${missing[*]}"
    exit 3
  fi
  if ! cargo metadata --offline --locked --format-version 1 >/dev/null 2>&1; then
    printf '%s\n' 'host_compatibility_uncertain: offline dependency resolution unavailable'
    exit 3
  fi
  printf '%s\n' 'host_compatibility_uncertain: prerequisites found; compiler and native compatibility require a build'
  exit 3
fi
export CARGO_TARGET_DIR="${TARGET_DIR}"
command -v cargo >/dev/null 2>&1 || die "cargo not found in PATH"
compute_source_hash() {
  {
    printf 'schema=1\n'
    if [ "${STATIC}" = 1 ]; then printf 'static\n'; fi
    cat Cargo.toml build.rs
    if [ -f Cargo.lock ]; then cat Cargo.lock; fi
    for f in src/*.rs; do printf '== %s\n' "${f}"; cat "${f}"; done
    for f in resources/*; do printf '== %s\n' "${f}"; cat "${f}"; done
  } | sha256sum | cut -d' ' -f1
}

# --- 1. build when needed ----------------------------------------------------
build() {
  if [ "${STATIC}" = 0 ]; then
    cargo build --release --locked "$@"
    return
  fi
  # An explicit --target keeps the static flag away from procedural macros, which
  # cannot be linked that way.
  local host
  host="$(rustc -vV | sed -n 's/^host: //p')"
  # A file made to be copied elsewhere should not name the builder's home folder.
  RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+crt-static --remap-path-prefix=${HOME}=/build" \
    cargo build --release --locked --target "${host}" "$@" || return 1
  mkdir -p "$(dirname "${BIN}")"
  install -m 755 "${TARGET_DIR}/${host}/release/stylometric-mcp" "${BIN}"
}

HASH="$(compute_source_hash)"
REASON=""
if [ "${FORCE}" = 1 ]; then
  REASON="forced"
  log "Removing cached release artifacts for stylometric-mcp..."
  rm -f -- "${STAMP}"
  cargo clean --release --offline -p stylometric-mcp || die "failed to clean package artifacts"
elif [ ! -x "${BIN}" ]; then
  REASON="binary missing"
elif [ ! -f "${STAMP}" ]; then
  REASON="no build stamp"
elif [ "$(cat "${STAMP}" 2>/dev/null || true)" != "${HASH}" ]; then
  REASON="sources changed"
fi

if [ -n "${REASON}" ]; then
  log "Building (${REASON})..."
  BUILD_OK=0
  case "${CARGO_MODE}" in
    offline) build --offline && BUILD_OK=1 ;;
    online)  build && BUILD_OK=1 ;;
    auto)
      if build --offline; then
        BUILD_OK=1
      else
        log "Offline build failed; retrying with network access..."
        build && BUILD_OK=1
      fi
      ;;
  esac
  [ "${BUILD_OK}" = 1 ] || die "cargo build failed"
  [ -x "${BIN}" ] || die "build succeeded but ${BIN} is missing"
  mkdir -p "$(dirname "${STAMP}")"
  printf '%s' "${HASH}" > "${STAMP}"
else
  log "Binary up to date (no rebuild needed)."
fi

# --- 2. verify the binary itself --------------------------------------------
log "Binary: $(ls -l "${BIN}" | awk '{print $5}') bytes"
VERSION="$("${BIN}" --version)" || die "${BIN} --version failed"
[[ "${VERSION}" == stylometric-mcp\ * ]] || die "unexpected version output: ${VERSION}"
log "Version: ${VERSION}"

log "Build verified. No server started. Use ./run-server.sh to run it."
