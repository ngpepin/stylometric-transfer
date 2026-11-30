#!/usr/bin/env bash
# Licensed under the PolyForm Noncommercial License 1.0.0.
# Copyright (c) 2026 Nicolas Pepin (npepin@umiquity.com).
# See LICENSE.md for full license text and terms.
set -euo pipefail
SOURCE_PATH="${BASH_SOURCE[0]}"
while [ -h "$SOURCE_PATH" ]; do
  BASE_DIR="$(cd "$(dirname "$SOURCE_PATH")" && pwd)"
  TARGET="$(readlink "$SOURCE_PATH")"
  if [[ "$TARGET" == /* ]]; then
    SOURCE_PATH="$TARGET"
  else
    SOURCE_PATH="$BASE_DIR/$TARGET"
  fi
done
SCRIPT_DIR="$(cd "$(dirname "$SOURCE_PATH")" && pwd)"
exec python3 "${SCRIPT_DIR}/fingerprint_mcp_client.py" apply "$@"