#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"

BENCH="${BENCH:-$SCRIPT_DIR/af3_inference.py}"
OUT_DIR="${OUT_DIR:-/opt/results}"
af3_validate_run
PDL_OFF_FLAGS="$(af3_flags off)"
PDL_ON_FLAGS="$(af3_flags on)"
# Preserve the legacy result names consumed by compare_results.py.
af3_require_new "$OUT_DIR/cudagraph_on_dlp_off_2048_token.json" \
                "$OUT_DIR/cudagraph_on_dlp_on_2048_token.json"
mkdir -p "$OUT_DIR"

run_arm() {
  local arm="$1" flags="$2"
  printf 'CUDA graphs ON / PDL %s; XLA_FLAGS=%s\n' "$arm" "$flags"
  XLA_FLAGS="$flags" "$PYTHON" "$BENCH" \
    --input-json-path "$INPUT_JSON" --model-dir "$MODEL_DIR" \
    --warm-runs "$WARM_RUNS" \
    --output-json "$OUT_DIR/cudagraph_on_dlp_${arm}_2048_token.json"
}
run_arm off "$PDL_OFF_FLAGS"
run_arm on "$PDL_ON_FLAGS"
printf 'Benchmark results: %s\n' "$OUT_DIR"
