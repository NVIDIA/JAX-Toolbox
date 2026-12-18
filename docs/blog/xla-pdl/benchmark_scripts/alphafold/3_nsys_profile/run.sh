#!/usr/bin/env bash
# Nsys profiles for AlphaFold 3 (2048 tokens): CUDA graphs ON, PDL off vs on.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"

BENCH="${BENCH:-$SCRIPT_DIR/af3_inference.py}"
NSYS="${NSYS:-nsys}"
OUT_DIR="${OUT_DIR:-$AF3_DIR/outputs/nsys}"
af3_validate_run
command -v "$NSYS" >/dev/null || af3_die "Nsight Systems executable not found: $NSYS"
CG_ON_PDL_OFF="$(af3_flags off)"
CG_ON_PDL_ON="$(af3_flags on)"
for arm in off on; do
  af3_require_new "$OUT_DIR/af3_cg_on_pdl_${arm}.nsys-rep" \
                  "$OUT_DIR/af3_cg_on_pdl_${arm}.sqlite" \
                  "$OUT_DIR/af3_cg_on_pdl_${arm}.json"
done
mkdir -p "$OUT_DIR"

run_nsys () {
  local tag="$1"; shift
  local flags="$1"; shift

  echo "=========== nsys [$tag]  XLA_FLAGS=($flags) ==========="
  XLA_FLAGS="$flags" \
  "$NSYS" profile \
    --trace=cuda,nvtx \
    --cuda-graph-trace=node \
    --sample=none \
    --cpuctxsw=none \
    --output="$OUT_DIR/af3_${tag}" \
    "$PYTHON" "$BENCH" --input-json-path "$INPUT_JSON" \
    --model-dir "$MODEL_DIR" \
    --warm-runs "$WARM_RUNS" \
    --output-json "$OUT_DIR/af3_${tag}.json"
}

run_nsys "cg_on_pdl_off" "$CG_ON_PDL_OFF"
run_nsys "cg_on_pdl_on"  "$CG_ON_PDL_ON"

# return stats
echo
echo "Reports:"
ls -l "$OUT_DIR/af3_cg_on_pdl_off.nsys-rep" "$OUT_DIR/af3_cg_on_pdl_on.nsys-rep"
echo
echo "Extract confirmation (only after the .nsys-rep files exist):"
echo "  nsys stats --report cuda_gpu_kern_sum $OUT_DIR/af3_cg_on_pdl_on.nsys-rep"
echo "  nsys stats --report cuda_api_sum      $OUT_DIR/af3_cg_on_pdl_on.nsys-rep | grep -i -E 'launch|cuLaunchKernelEx'"
