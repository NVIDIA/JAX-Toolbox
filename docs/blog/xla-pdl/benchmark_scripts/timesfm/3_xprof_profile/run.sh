#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# A/B (or full 2x2, or PROFILE) runner for the TimesFM 2.5 Flax latency benchmark.
#
# PROFILE mode captures JAX/XLA traces of the two CUDA-graph-ON arms
# (cg_on_pdl_off, cg_on_pdl_on) -- the pair needed for the PDL blog.
#
# Usage:
#   MODE=matrix RANDOM_WEIGHTS=1 HORIZON_LEN=512 ITERS=30 bash run_ab.sh
#   MODE=profile RANDOM_WEIGHTS=1 HORIZON_LEN=512 bash run_ab.sh     # <-- traces
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
BENCH="${SCRIPT_DIR}/bench_timesfm.py"
COMPARE="${SCRIPT_DIR}/compare_timesfm.py"

# ------------------------------ configuration ------------------------------
MODE="${MODE:-ab}"                       # ab | matrix | profile
BATCH_SIZE="${BATCH_SIZE:-1}"
CONTEXT_LEN="${CONTEXT_LEN:-512}"
HORIZON_LEN="${HORIZON_LEN:-128}"
ITERS="${ITERS:-20}"
WARMUP="${WARMUP:-2}"
LEVEL="${LEVEL:-core}"                    # core | e2e
DTYPE="${DTYPE:-float32}"
RANDOM_WEIGHTS="${RANDOM_WEIGHTS:-1}"
MODEL_ID="${MODEL_ID:-google/timesfm-2.5-200m-flax}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
OUTDIR="${OUTDIR:-${SCRIPT_DIR}/results}"
GPU="${GPU:-0}"
XLA_FLAGS_EXTRA="${XLA_FLAGS_EXTRA:-}"

# profiling knobs
PROFILE_RUNS="${PROFILE_RUNS:-5}"         # iterations captured inside each trace

export CUDA_VISIBLE_DEVICES="${GPU}"
export JAX_COMPILATION_CACHE_DIR=""

mkdir -p "${OUTDIR}"

# ------------------------------ flag arms ----------------------------------
CB_OFF="--xla_gpu_enable_command_buffer="
CB_ON=""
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

# PROFILE variant: same as run_arm but adds --profile-dir (trace) and
# writes to a separate json so it never pollutes the reported latency numbers.
run_arm_profile () {
  local name="$1" flags="$2"
  local trace_dir="${OUTDIR}/trace_${name}"
  local json="${OUTDIR}/prof_${name}.json"
  local full_flags
  full_flags="$(echo "${flags} ${XLA_FLAGS_EXTRA}" | xargs || true)"
  mkdir -p "${trace_dir}"

  echo ""
  echo "############################################################"
  echo "# PROFILE ARM: ${name}"
  echo "# XLA_FLAGS: ${full_flags:-<defaults>}"
  echo "# trace  -> ${trace_dir}"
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
    --profile-dir "${trace_dir}" \
    --profile-runs "${PROFILE_RUNS}" \
    $( [ "${RANDOM_WEIGHTS}" = "1" ] && echo "--random-weights" ) \
    $( [ -n "${CHECKPOINT_PATH}" ] && echo "--checkpoint-path ${CHECKPOINT_PATH}" ) \
    $( [ "${RANDOM_WEIGHTS}" != "1" ] && [ -z "${CHECKPOINT_PATH}" ] && echo "--model-id ${MODEL_ID}" )

  local rc=$?
  if [ "${rc}" -ne 0 ]; then
    echo "[run_ab] PROFILE ARM '${name}' FAILED (exit ${rc})." >&2
    return "${rc}"
  fi
}

RESULT_FILES=()

if [ "${MODE}" = "profile" ]; then
  # Only the CUDA-graph-ON pair, with tracing -> the PDL-blog comparison.
  run_arm_profile "cg_on_pdl_off" "${CB_ON}  ${PDL_OFF}" || exit $?
  run_arm_profile "cg_on_pdl_on"  "${CB_ON}  ${PDL_ON}"  || exit $?
  echo ""
  echo "=========== DONE (profile) ==========="
  echo "Traces: ${OUTDIR}/trace_cg_on_pdl_off/ and ${OUTDIR}/trace_cg_on_pdl_on/"
  echo "View:   tensorboard --logdir ${OUTDIR} --port 6006   (Profile -> Trace Viewer)"
  exit 0
elif [ "${MODE}" = "matrix" ]; then
  run_arm "cg_off_pdl_off" "${CB_OFF} ${PDL_OFF}" || exit $?
  run_arm "cg_off_pdl_on"  "${CB_OFF} ${PDL_ON}"  || exit $?
  run_arm "cg_on_pdl_off"  "${CB_ON}  ${PDL_OFF}" || exit $?
  run_arm "cg_on_pdl_on"   "${CB_ON}  ${PDL_ON}"  || exit $?
else
  run_arm "off" "${CB_OFF} ${PDL_OFF}" || exit $?
  run_arm "on"  "${CB_ON}  ${PDL_ON}"  || exit $?
fi

echo ""
"${PYTHON}" "${COMPARE}" "${RESULT_FILES[@]}"

