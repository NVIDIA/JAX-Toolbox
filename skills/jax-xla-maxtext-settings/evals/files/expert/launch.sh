#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Starts a MaxText training job on 4 GPUs with one process for each GPU.
export XLA_FLAGS="--xla_gpu_experimental_use_ragged_dot_fusion=true --xla_gpu_enable_latency_hiding_scheduler=true --xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN --xla_gpu_all_reduce_combine_threshold_bytes=33554432 --xla_gpu_all_gather_combine_threshold_bytes=3355443200 --xla_gpu_reduce_scatter_combine_threshold_bytes=3355443200 --xla_gpu_enable_pipelined_all_gather=true --xla_gpu_enable_pipelined_reduce_scatter=true --xla_gpu_enable_pipelined_all_reduce=true --xla_gpu_enable_while_loop_double_buffering=true"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
RUN=$(date +%Y%m%d-%H%M%S)
for RANK in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$RANK JAX_PROCESS_ID=$RANK python3 train_worker.py src/maxtext/configs/base.yml \
    model_name=gemma4-26b steps=15 per_device_batch_size=1 max_target_length=1024 \
    ici_expert_parallelism=2 ici_fsdp_parallelism=2 hardware=gpu_multiprocess \
    jax_cache_dir=output/$RUN/jax_cache base_output_directory=output/$RUN > process-$RANK.log 2>&1 &
done
wait
