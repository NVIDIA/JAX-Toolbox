#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Starts a MaxText training job on 4 GPUs with one process for each GPU.
export XLA_FLAGS="--xla_gpu_experimental_use_ragged_dot_fusion=true"
export JAX_ENABLE_PGLE=true JAX_PGLE_PROFILING_RUNS=3
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
RUN=$(date +%Y%m%d-%H%M%S)
for RANK in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$RANK JAX_PROCESS_ID=$RANK python3 train_worker.py src/maxtext/configs/base.yml \
    model_name=gemma4-26b steps=15 per_device_batch_size=1 max_target_length=1024 \
    ici_fsdp_parallelism=4 hardware=gpu_multiprocess \
    jax_cache_dir=output/$RUN/jax_cache base_output_directory=output/$RUN > process-$RANK.log 2>&1 &
done
wait
