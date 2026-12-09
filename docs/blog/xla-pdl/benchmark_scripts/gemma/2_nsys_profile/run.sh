#!/usr/bin/env bash
set -euo pipefail

TP=1; FSDP=1
export CUDA_VISIBLE_DEVICES=0
export JAX_COMPILATION_CACHE_DIR=""

OUT_DIR="${OUT_DIR:-./gemma4_nsys}"
mkdir -p "$OUT_DIR"

BASE_CONFIG="${BASE_CONFIG:-/opt/maxtext/src/maxtext/configs/base.yml}"
MODEL_NAME="${MODEL_NAME:-gemma4-31b}"
TOKENIZER_PATH="${TOKENIZER_PATH:-/opt/maxtext/src/maxtext/assets/tokenizers/tokenizer_gemma4.model}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
PREFILL_LEN="${PREFILL_LEN:-1024}"
TARGET_LEN="${TARGET_LEN:-2048}"
ITERS="${ITERS:-20}"
WEIGHT_DTYPE="${WEIGHT_DTYPE:-bfloat16}"
ATTENTION="${ATTENTION:-dot_product}"
PREFILL_LENGTHS_STR="${PREFILL_LEN},${PREFILL_LEN}"

run_nsys () {
  local tag="$1"; shift
  local flags="$1"; shift

  echo "=========== nsys [$tag]  XLA_FLAGS=($flags) ==========="
  XLA_FLAGS="$flags" \
  nsys profile \
    --trace=cuda,nvtx \
    --cuda-graph-trace=node \
    --sample=none \
    --cpuctxsw=none \
    --force-overwrite=true \
    --output="$OUT_DIR/gemma4_${tag}" \
    python -m maxtext.inference.inference_microbenchmark \
      "$BASE_CONFIG" \
      hardware=gpu \
      model_name="$MODEL_NAME" \
      tokenizer_path="$TOKENIZER_PATH" \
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
      run_name="gemma4_nsys_${tag}"
}

run_nsys "cg_on_pdl_off" "--xla_gpu_enable_pdl=false --xla_gpu_enable_pdl_launch=false"
run_nsys "cg_on_pdl_on"  "--xla_gpu_enable_pdl=true  --xla_gpu_enable_pdl_launch=true"

echo
echo "Reports:"
ls -la "$OUT_DIR"/*.nsys-rep

