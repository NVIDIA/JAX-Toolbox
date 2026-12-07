#!/usr/bin/env bash
# Nsys profiles for TimesFM 2.5 (Flax): CUDA graphs ON, PDL off vs on.
# Traces the whole run (no NVTX capture-range, which previously produced
# "No reports were generated" when the range name didn't fire).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="${BENCH:-${SCRIPT_DIR}/../bench_timesfm.py}"   # adjust if bench lives elsewhere
PYTHON="${PYTHON:-python3}"

OUT_DIR="${OUT_DIR:-./timesfm_nsys}"
mkdir -p "$OUT_DIR"

export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export JAX_COMPILATION_CACHE_DIR=""

# ---- workload shape ----
# IMPORTANT: horizon must be > 128 to exercise the autoregressive loop where
# PDL/CUDA-graphs help. 512 gives 3 AR steps (matches the reported 1.58x run).
BATCH_SIZE="${BATCH_SIZE:-1}"
CONTEXT_LEN="${CONTEXT_LEN:-512}"
HORIZON_LEN="${HORIZON_LEN:-512}"
ITERS="${ITERS:-20}"
WARMUP="${WARMUP:-2}"
LEVEL="${LEVEL:-core}"
DTYPE="${DTYPE:-float32}"
RANDOM_WEIGHTS="${RANDOM_WEIGHTS:-1}"

# ---- flag arms (both PDL flags toggled together; command buffers stay ON) ----
CB_ON=""
PDL_OFF="--xla_gpu_enable_pdl=false --xla_gpu_enable_pdl_launch=false"
PDL_ON="--xla_gpu_enable_pdl=true  --xla_gpu_enable_pdl_launch=true"

run_nsys () {
  local tag="$1"; shift
  local flags="$1"; shift
  local full_flags; full_flags="$(echo "$CB_ON $flags" | xargs)"

  echo "=========== nsys [$tag]  XLA_FLAGS=($full_flags) ==========="
  XLA_FLAGS="$full_flags" \
  nsys profile \
    --trace=cuda,nvtx \
    --cuda-graph-trace=node \
    --sample=none \
    --cpuctxsw=none \
    --force-overwrite=true \
    --output="$OUT_DIR/timesfm_${tag}" \
    "$PYTHON" "$BENCH" \
      --batch-size "$BATCH_SIZE" \
      --context-len "$CONTEXT_LEN" \
      --horizon-len "$HORIZON_LEN" \
      --iters "$ITERS" \
      --warmup "$WARMUP" \
      --level "$LEVEL" \
      --dtype "$DTYPE" \
      --label "$tag" \
      --output-json "$OUT_DIR/timesfm_${tag}.json" \
      $( [ "$RANDOM_WEIGHTS" = "1" ] && echo "--random-weights" )
}

run_nsys "cg_on_pdl_off" "$PDL_OFF"
run_nsys "cg_on_pdl_on"  "$PDL_ON"

echo
echo "Reports:"
ls -la "$OUT_DIR"/*.nsys-rep 2>/dev/null || echo "  (none — see troubleshooting below)"
echo
echo "Extract confirmation (only after the .nsys-rep files exist):"
echo "  nsys stats --report cuda_gpu_kern_sum $OUT_DIR/timesfm_cg_on_pdl_on.nsys-rep"
echo "  nsys stats --report cuda_api_sum      $OUT_DIR/timesfm_cg_on_pdl_on.nsys-rep | grep -i -E 'launch|cuLaunchKernelEx'"

