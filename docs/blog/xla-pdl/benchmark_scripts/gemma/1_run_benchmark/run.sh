#!/usr/bin/env bash
# This script can be executed within ghcr.io/nvidia/jax:maxtext
set -euo pipefail

TP=1; FSDP=1
export CUDA_VISIBLE_DEVICES=0 

OUT_DIR="${OUT_DIR:-./gemma4_ab_results}"
mkdir -p "$OUT_DIR"

# ---------- model / recipe settings ----------
BASE_CONFIG="${BASE_CONFIG:-/opt/maxtext/src/maxtext/configs/base.yml}"
MODEL_NAME="${MODEL_NAME:-gemma4-31b}"
TOKENIZER_PATH="${TOKENIZER_PATH:-/opt/maxtext/src/maxtext/assets/tokenizers/tokenizer_gemma4.model}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
PREFILL_LEN="${PREFILL_LEN:-1024}"
TARGET_LEN="${TARGET_LEN:-2048}"
ITERS="${ITERS:-20}"
RUN_NAME="${RUN_NAME:-gemma4_ab}"
WEIGHT_DTYPE="${WEIGHT_DTYPE:-bfloat16}"
ATTENTION="${ATTENTION:-dot_product}"

# Random (untrained) weights => no checkpoint needed.
RANDOM_WEIGHTS="${RANDOM_WEIGHTS:-0}"
CKPT="${CKPT:-}"

# ---------- checkpoint guard (skipped when RANDOM_WEIGHTS=1) ----------
if [ "$RANDOM_WEIGHTS" != "1" ]; then
  if [ -z "$CKPT" ] || [ "${CKPT#gs://your-bucket/}" != "$CKPT" ]; then
    echo "ERROR: CKPT not set to a real checkpoint (and RANDOM_WEIGHTS!=1)." >&2
    echo "  Either: RANDOM_WEIGHTS=1  (no checkpoint, random weights)" >&2
    echo "  Or set: CKPT=/scratch/checkpoints/gemma4-31b/param-only  (local Orbax dir)" >&2
    exit 1
  fi


# ---------- XLA flag sets ----------
CUDA_OFF_PDL_OFF="--xla_gpu_enable_command_buffer= --xla_gpu_enable_pdl=false"
CUDA_ON_PDL_OFF="--xla_gpu_enable_pdl=false"
CUDA_OFF_PDL_ON="--xla_gpu_enable_command_buffer= --xla_gpu_enable_pdl=true"
CUDA_ON_PDL_ON="--xla_gpu_enable_pdl=true"

export JAX_COMPILATION_CACHE_DIR=""   # don't share compiled artifacts across runs

# ----------  force prefill_lengths to be parsed as a STRING ----------
# MaxText coerces bare "1024" to int; pydantic then wants a string. Duplicating
# the value ("1024,1024") keeps it a string AND every .split(",") element is a valid int.
PREFILL_LENGTHS_STR="${PREFILL_LEN},${PREFILL_LEN}"

# --------- checkpoint arg only when NOT random ----------
# For random weights we OMIT load_parameters_path entirely: base.yml's default is
# already an empty string, so pydantic keeps it as a valid str (not None).
build_ckpt_arg () {
  if [ "$RANDOM_WEIGHTS" = "1" ]; then
    echo ""                               # omit -> use base default ("")
  else
    echo "load_parameters_path=${CKPT}"
  fi
}

run_maxtext () {
  local cuda_tag="$1"; shift
  local pdl_tag="$1"; shift
  local flags="$1"; shift
  local ckpt_arg; ckpt_arg="$(build_ckpt_arg)"
  echo "=========== [$cuda_tag-$pdl_tag] MaxText inference_microbenchmark ($flags) ==========="
  XLA_FLAGS="$flags" python -m maxtext.inference.inference_microbenchmark \
    "$BASE_CONFIG" \
    hardware=gpu \
    model_name="$MODEL_NAME" \
    tokenizer_path="$TOKENIZER_PATH" \
    ${ckpt_arg:+$ckpt_arg} \
    weight_dtype="$WEIGHT_DTYPE" \
    per_device_batch_size="$PER_DEVICE_BS" \
    max_prefill_predict_length="$PREFILL_LEN" \
    max_target_length="$TARGET_LEN" \
    ici_tensor_parallelism="$TP" \
    ici_fsdp_parallelism="$FSDP" \
    scan_layers=false \
    attention="$ATTENTION" \
    inference_microbenchmark_stages=generate \
    inference_microbenchmark_prefill_lengths="$PREFILL_LENGTHS_STR" \
    inference_microbenchmark_loop_iters="$ITERS" \
    inference_microbenchmark_log_file_path="$OUT_DIR/${cuda_tag}_${pdl_tag}.json" \
    run_name="${RUN_NAME}_${cuda_tag}_${pdl_tag}" 
}
  run_maxtext "off" "off" "$CUDA_OFF_PDL_OFF"
  run_maxtext "on" "on" "$CUDA_ON_PDL_ON"
  run_maxtext "off" "on" "$CUDA_OFF_PDL_ON"
  run_maxtext "on" "off" "$CUDA_ON_PDL_OFF"  

echo "=========== COMPARISON ==========="
python compare_results.py  --dir "$OUT_DIR"