#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"

BENCH="${BENCH:-$SCRIPT_DIR/af3_inference_xprof.py}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR}"
PROFILE_RUNS="${PROFILE_RUNS:-1}"
af3_validate_run
af3_positive_integer PROFILE_RUNS "$PROFILE_RUNS"
PDL_OFF_FLAGS="$(af3_flags off)"
PDL_ON_FLAGS="$(af3_flags on)"
for arm in off on; do
  af3_require_new "$OUT_DIR/profiles/trace_cg_on_pdl_${arm}" \
                  "$OUT_DIR/results/prof_cg_on_pdl_${arm}.json"
done
mkdir -p "$OUT_DIR/profiles" "$OUT_DIR/results"

run_arm() {
  local arm="$1" flags="$2"
  XLA_FLAGS="$flags" "$PYTHON" "$BENCH" \
    --input-json-path "$INPUT_JSON" --model-dir "$MODEL_DIR" \
    --warm-runs "$WARM_RUNS" --profile-runs "$PROFILE_RUNS" \
    --profile-dir "$OUT_DIR/profiles/trace_cg_on_pdl_${arm}" \
    --output-json "$OUT_DIR/results/prof_cg_on_pdl_${arm}.json"
}
run_arm off "$PDL_OFF_FLAGS"
run_arm on "$PDL_ON_FLAGS"
printf 'XProf traces: %s/profiles\n' "$OUT_DIR"
