#!/usr/bin/env bash
set -euo pipefail
SOURCE=${BASH_SOURCE[0]}
while [[ -L "$SOURCE" ]]; do
    DIR=$(cd -P -- "$(dirname -- "$SOURCE")" && pwd)
    SOURCE=$(readlink -- "$SOURCE")
    [[ "$SOURCE" = /* ]] || SOURCE="$DIR/$SOURCE"
done
ROOT=$(cd -P -- "$(dirname -- "$SOURCE")" && pwd)
case "${1:-}" in
    -h|--help)
        printf '%s\n' 'Usage: stylometric-transfer.sh [MCP command and arguments]' 'Launches the built Rust MCP server. With no arguments, starts stdio mode.' 'Build instructions: MCP-Rust/README.md.'
        exit 0 ;;
esac
cd "$ROOT/MCP-Rust"
BIN="${CARGO_TARGET_DIR:-target}/release/stylometric-mcp"
if [[ ! -x "$BIN" ]]; then
    printf '%s\n' 'Rust MCP executable not found. Build with cargo build --release first.' >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then set -- serve; fi
exec "$BIN" "$@"
