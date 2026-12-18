#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# A/B (or full 2x2) runner for the TimesFM 2.5 Flax latency benchmark.
#
# XLA reads XLA_FLAGS exactly once at backend init, so each arm MUST be a
# separate process. That is the whole reason this script exists.
#
# Usage:
#   cd /scratch/benchmark/timesfm
#   RANDOM_WEIGHTS=1 BATCH_SIZE=1 CONTEXT_LEN=512 HORIZON_LEN=128 ITERS=20 bash run_ab.sh
#
#   # full 2x2 attribution (command buffers x PDL) -- recommended
#   MODE=matrix RANDOM_WEIGHTS=1 HORIZON_LEN=512 ITERS=30 bash run_ab.sh
#
#   # sweep to find where the gain peaks (launch-bound at small batch)
#   for B in 1 8 32; do BATCH_SIZE=$B OUTDIR=results/b$B bash run_ab.sh; done
#
# NOTE on defaults in current XLA: BOTH xla_gpu_enable_pdl and
# xla_gpu_enable_pdl_launch default to TRUE, and command buffers default ON
# (FUSION, CUBLAS, CUBLASLT, CUDNN, CUSTOM_CALL, CONDITIONAL,
# DYNAMIC_SLICE_FUSION). So the "ON" arm is essentially the stock default and
# the "OFF" arm is the one doing the work. Both PDL flags must be cleared in
# the OFF arm -- clearing only xla_gpu_enable_pdl leaves PDL launch
# instructions in place and contaminates the comparison.
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
BENCH="${SCRIPT_DIR}/bench_timesfm.py"
COMPARE="${SCRIPT_DIR}/compare_timesfm.py"

# ------------------------------ configuration ------------------------------
# All values are quoted so they stay strings on the way out; the Python layer
# does the int coercion. (A pydantic/absl layer that wants a str will not see a
# bare number here.)
MODE="${MODE:-ab}"                       # ab | matrix
BATCH_SIZE="${BATCH_SIZE:-1}"
CONTEXT_LEN="${CONTEXT_LEN:-512}"
HORIZON_LEN="${HORIZON_LEN:-128}"
ITERS="${ITERS:-20}"
WARMUP="${WARMUP:-2}"
LEVEL="${LEVEL:-core}"                   # core | e2e
DTYPE="${DTYPE:-float32}"                # float32 native; bfloat16 experimental
RANDOM_WEIGHTS="${RANDOM_WEIGHTS:-1}"    # default 1: no checkpoint/network needed
MODEL_ID="${MODEL_ID:-google/timesfm-2.5-200m-flax}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
OUTDIR="${OUTDIR:-${SCRIPT_DIR}/results}"
GPU="${GPU:-0}"
XLA_FLAGS_EXTRA="${XLA_FLAGS_EXTRA:-}"   # e.g. "--xla_dump_to=/tmp/dump"

# Hard-set the device rather than inheriting a possibly-stale shell value.
# TimesFM-200M fits easily on one H100; a single device gives the cleanest
# CUDA-graph/PDL signal with zero collective noise. Do not shard.
export CUDA_VISIBLE_DEVICES="${GPU}"

# Ensure the two arms cannot share compiled artifacts.
export JAX_COMPILATION_CACHE_DIR=""

mkdir -p "${OUTDIR}"

# ------------------------------ flag arms ----------------------------------
CB_OFF="--xla_gpu_enable_command_buffer="
CB_ON=""                                  # command buffers are default-on
PDL_OFF="--xla_gpu_enable_pdl=false --xla_gpu_enable_pdl_launch=false"
PDL_ON="--xla_gpu_enable_pdl=true --xla_gpu_enable_pdl_launch=true"

run_arm () {
  local name="$1" flags="$2"
  local json="${OUTDIR}/${name}.json"
  local full_flags
  full_flags="$(echo "${flags} ${XLA_FLAGS_EXTRA}" | xargs || true)"

  echo ""
  echo "############################################################"
  echo "# ARM: ${name}"
  echo "# XLA_FLAGS: ${full_flags:-<defaults>}"
  echo "############################################################"

  XLA_FLAGS="${full_flags}" "${PYTHON}" "${BENCH}" \
    --batch-size "${BATCH_SIZE}" \
    --context-len "${CONTEXT_LEN}" \
    --horizon-len "${HORIZON_LEN}" \
    --iters "${ITERS}" \
    --warmup "${WARMUP}" \
    --level "${LEVEL}" \
    --dtype "${DTYPE}" \
    --label "${name}" \
    --output-json "${json}" \
    $( [ "${RANDOM_WEIGHTS}" = "1" ] && echo "--random-weights" ) \
    $( [ -n "${CHECKPOINT_PATH}" ] && echo "--checkpoint-path ${CHECKPOINT_PATH}" ) \
    $( [ "${RANDOM_WEIGHTS}" != "1" ] && [ -z "${CHECKPOINT_PATH}" ] && echo "--model-id ${MODEL_ID}" )

  local rc=$?
  if [ "${rc}" -ne 0 ]; then
    echo "[run_ab] ARM '${name}' FAILED (exit ${rc})." >&2
    return "${rc}"
  fi
  RESULT_FILES+=("${json}")
}

RESULT_FILES=()

if [ "${MODE}" = "matrix" ]; then
  # Full 2x2: attributes the delta to command buffers vs PDL independently.
  run_arm "cg_off_pdl_off" "${CB_OFF} ${PDL_OFF}" || exit $?
  run_arm "cg_off_pdl_on"  "${CB_OFF} ${PDL_ON}"  || exit $?
  run_arm "cg_on_pdl_off"  "${CB_ON}  ${PDL_OFF}" || exit $?
  run_arm "cg_on_pdl_on"   "${CB_ON}  ${PDL_ON}"  || exit $?
else
  # Simple A/B: everything off vs everything on.
  run_arm "off" "${CB_OFF} ${PDL_OFF}" || exit $?
  run_arm "on"  "${CB_ON}  ${PDL_ON}"  || exit $?
fi

echo ""
"${PYTHON}" "${COMPARE}" "${RESULT_FILES[@]}"

cat <<'EOF'

---------------------------------------------------------------------------
Verifying the flags actually took effect
---------------------------------------------------------------------------
1) HLO dump (cheapest check):
     XLA_FLAGS_EXTRA="--xla_dump_to=/tmp/dump_on" MODE=ab bash run_ab.sh
     grep -ril "command_buffer\|CommandBuffer" /tmp/dump_on | head
   The ON arm should match; the OFF arm's dump should not.

2) Nsight Systems (authoritative):
     nsys profile -o on  --trace=cuda python3 bench_timesfm.py --random-weights --iters 20
   ON  -> cuGraphLaunch dominates.
   OFF -> a long tail of individual cuLaunchKernel calls.

3) Reduce variance before trusting a few-percent delta:
     sudo nvidia-smi -lgc <max_graphics_clock>
     sudo nvidia-smi -pm 1
   Re-run each arm 2-3x; if run-to-run spread exceeds the OFF->ON delta, the
   result is not yet meaningful.

Where to look for the biggest win: small batch and horizon > 128. At
HORIZON_LEN=128 the model does prefill only (num_ar_steps = (H-1)//128 = 0);
the launch-bound autoregressive loop that CUDA graphs collapse best only
appears from HORIZON_LEN=256 upward. Suggested sweep:
     batch_size  in {1, 8, 32}
     context_len in {512, 2048}
     horizon_len in {128, 256, 512}
---------------------------------------------------------------------------
EOF
