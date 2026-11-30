#!/usr/bin/env bash
# Full v2.1 regression runner for Python and Rust.
# Offline by default; live LLM workflows require explicit opt-in.
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
CARGO=${CARGO:-cargo}
CONFIG_PATH=${LLM_SMOKE_CONFIG:-$ROOT_DIR/config.llm.json}
RUN_PYTHON=1
RUN_RUST=1
RUN_LLM=0
CARGO_FLAGS=(--offline)
usage() {
cat <<'HELP'
Usage: tests/run_v2_1_X_regression.sh [OPTIONS]
 --python-only Run only Python tests and checks.
 --rust-only Run only Rust tests and checks.
 --llm-tests Also run live LLM workflows (may incur cost).
 -c, --config PATH LLM config for live tests only.
 --online Allow Cargo to fetch missing dependencies.
 -h, --help Show this help.
Environment: PYTHON, CARGO, LLM_SMOKE_CONFIG.
Default: both implementations, no live LLM calls, offline Cargo.
HELP
}
while (($#)); do
case "$1" in
--python-only) RUN_RUST=0; shift ;;
--rust-only) RUN_PYTHON=0; shift ;;
--llm-tests) RUN_LLM=1; shift ;;
--online) CARGO_FLAGS=(); shift ;;
-c|--config) [[ $# -ge 2 && -n ${2:-} ]] || { echo 'Missing config path' >&2; exit 2; }; CONFIG_PATH=$2; shift 2 ;;
-h|--help) usage; exit 0 ;;
*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
esac
done
if (( ! RUN_PYTHON && ! RUN_RUST )); then echo 'Choose at most one implementation-only option.' >&2; exit 2; fi
if (( RUN_LLM )); then
[[ -f "$CONFIG_PATH" ]] || { echo 'Live LLM configuration not found.' >&2; exit 2; }
CONFIG_PATH=$(cd "$(dirname "$CONFIG_PATH")" && printf '%s/%s' "$PWD" "$(basename "$CONFIG_PATH")")
fi
cd "$ROOT_DIR"
PASSED=()
FAILED=()
run_stage() {
local label=$1
shift
printf '\n=== %s ===\n' "$label"
if "$@"; then
PASSED+=("$label")
else
local rc=$?
FAILED+=("$label (exit $rc)")
fi
}
printf 'Stylometric-transfer v2.1 regression suite\nRepository: %s\n' "$ROOT_DIR"
if (( RUN_PYTHON )); then
run_stage 'Python regression discovery' "$PYTHON" -m unittest discover -s tests -p 'test_*_regression.py' -v
run_stage 'Python source compilation' "$PYTHON" -m py_compile fingerprint_style.py apply_fingerprint.py fingerprint_api.py fingerprint_api_harness.py show_fingerprint.py common.py utils.py scripts/fingerprint_mcp_client.py
fi
if (( RUN_RUST )); then
MANIFEST="$ROOT_DIR/MCP-Rust/Cargo.toml"
run_stage 'Rust formatting' "$CARGO" fmt --manifest-path "$MANIFEST" -- --check
run_stage 'Rust regression tests' "$CARGO" test --manifest-path "$MANIFEST" "${CARGO_FLAGS[@]}" --all-targets
run_stage 'Rust warning-free compilation' env RUSTFLAGS="${RUSTFLAGS:-} -Dwarnings" "$CARGO" check --manifest-path "$MANIFEST" "${CARGO_FLAGS[@]}" --all-targets
run_stage 'Rust release build' "$CARGO" build --manifest-path "$MANIFEST" "${CARGO_FLAGS[@]}" --release
fi
if (( RUN_LLM )); then
if (( RUN_PYTHON )); then
run_stage 'Python live pipeline smoke tests' env LLM_SMOKE_CONFIG="$CONFIG_PATH" bash "$ROOT_DIR/tests/run_smoke.sh" --llm-tests --config "$CONFIG_PATH"
fi
if (( RUN_RUST )); then
run_stage 'Rust live fingerprint and rewrite' env LLM_SMOKE_CONFIG="$CONFIG_PATH" "$CARGO" test --manifest-path "$MANIFEST" "${CARGO_FLAGS[@]}" live_llm_workflow -- --ignored --nocapture
fi
else
printf '\nLive LLM tests: NOT RUN (use --llm-tests to enable).\n'
fi
printf '\n=== Regression summary ===\n'
for label in "${PASSED[@]}"; do printf 'PASS %s\n' "$label"; done
for label in "${FAILED[@]}"; do printf 'FAIL %s\n' "$label"; done
printf '\nStages passed: %s; stages failed: %s\n' "${#PASSED[@]}" "${#FAILED[@]}"
if ((${#FAILED[@]})); then exit 1; fi
