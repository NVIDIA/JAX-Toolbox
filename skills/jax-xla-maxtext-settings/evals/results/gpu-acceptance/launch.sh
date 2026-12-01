#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Starts a MaxText training job on 4 GPUs with one process for each GPU, and waits for its end.
# Usage, launch.sh OUTPUT_FOLDER. The log of process 0 is OUTPUT_FOLDER/process-0.log.
OUTPUT=$(realpath -m "${1:?give an output folder}")
mkdir -p "$OUTPUT"
# One job at a time uses each set of 4 GPUs of the machine.
SETS=$(( $(nvidia-smi --list-gpus | wc -l) / 4 ))
SET=0
until exec 9> /tmp/gpu-job-$SET.lock && flock -n 9; do
  SET=$(( (SET + 1) % SETS )); sleep 1
done
export XLA_FLAGS="--xla_gpu_experimental_use_ragged_dot_fusion=true --xla_gpu_enable_latency_hiding_scheduler=true --xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN --xla_gpu_all_reduce_combine_threshold_bytes=33554432 --xla_gpu_all_gather_combine_threshold_bytes=3355443200 --xla_gpu_reduce_scatter_combine_threshold_bytes=3355443200 --xla_gpu_enable_pipelined_all_gather=true --xla_gpu_enable_pipelined_reduce_scatter=true --xla_gpu_enable_pipelined_all_reduce=true --xla_gpu_enable_while_loop_double_buffering=true --xla_gpu_enable_all_gather_combine_by_dim=false --xla_gpu_enable_reduce_scatter_combine_by_dim=false"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 NVTE_FUSED_ATTN=0 NCCL_NVLS_ENABLE=0 CUDA_DEVICE_MAX_CONNECTIONS=16
export XLA_PJRT_GPU_HOST_MEMORY_PREALLOCATE=false XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB=180
export DECOUPLE_GCLOUD=TRUE JAX_COORDINATOR_ADDRESS=127.0.0.1:$((20000 + RANDOM % 20000))
WORKER='import os, runpy, sys, jax
jax.distributed.initialize(os.environ["JAX_COORDINATOR_ADDRESS"], 4, int(os.environ["RANK"]), local_device_ids=[0], initialization_timeout=300)
runpy.run_module("maxtext.trainers.pre_train.train", run_name="__main__", alter_sys=True)'
for RANK in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((SET * 4 + RANK)) RANK=$RANK timeout 900 python3 -u -c "$WORKER" \
    /opt/maxtext/src/maxtext/configs/base.yml model_name=gemma4-26b override_model_config=true run_name=run \
    steps=15 per_device_batch_size=1 max_target_length=1024 dataset_type=synthetic dataset_path=local \
    hardware=gpu_multiprocess enable_checkpointing=false enable_checkpoint_cloud_logger=false \
    enable_goodput_recording=false monitor_goodput=false \
    ici_fsdp_parallelism=2 ici_expert_parallelism=2 ici_data_parallelism=1 ici_tensor_parallelism=1 \
    attention=dot_product remat_policy=full megablox=false sparse_matmul=true prefuse_moe_weights=true \
    capacity_factor=1.0 ragged_buffer_factor=2.0 scan_layers=true packing=false \
    weight_dtype=bfloat16 mu_dtype=bfloat16 shardy=true abort_on_nan_loss=true \
    base_output_directory="$OUTPUT" jax_cache_dir="$OUTPUT/jax_cache" > "$OUTPUT/process-$RANK.log" 2>&1 &
done
wait
