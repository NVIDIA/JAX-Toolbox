---
name: jax-xla-maxtext-settings
description: >-
  Use when a multi-GPU JAX or MaxText training job on NVIDIA GPUs is slow and the user wants faster settings that
  need no code change. Gives instructions: a table of XLA flags, PGLE and MaxText options and when to add each,
  one at a time. Its one script, compare_runs.py, reads the logs of two runs and prints keep, undo or ask from
  their step time and loss. Not for: profiling (where the time goes), single-GPU, CPU, TPU or PyTorch jobs, or a
  wrong result.
license: CC-BY-4.0 AND Apache-2.0
metadata:
  tags: "jax xla maxtext performance multi-gpu"
---

# JAX, XLA and MaxText settings for multi-GPU training

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

## Purpose

Make a multi-GPU JAX training job faster with XLA flags, JAX variables and MaxText options, and keep the result of
the job equal. Do not use this skill for a job on one GPU, a CPU or TPU run, PyTorch, an inference server, or a wrong
result.

## Prerequisites

Two or more NVIDIA GPUs, a JAX build with GPU support, and a job log with one line for each step (step time and loss).

## Instructions

### Step 1: Add the changes

Add each row whose condition is true and that the job does not set. Keep the flags and variables that the job has.

| Change | Condition |
|---|---|
| `--xla_gpu_experimental_use_ragged_dot_fusion=true` | MaxText model with a mixture of experts |
| `--xla_gpu_unsupported_enable_ragged_all_to_all_decomposer=true` | Expert parallelism above 1. Ask the user first, because the flag name says unsupported. |
| `JAX_ENABLE_PGLE=true` with `JAX_PGLE_PROFILING_RUNS=3` | Two or more GPUs |
| `--xla_gpu_all_gather_combine_threshold_bytes=3355443200`, `--xla_gpu_reduce_scatter_combine_threshold_bytes=3355443200`, `--xla_gpu_all_reduce_combine_threshold_bytes=33554432`, `--xla_gpu_enable_pipelined_all_gather=true`, `--xla_gpu_enable_pipelined_reduce_scatter=true`, `--xla_gpu_enable_pipelined_all_reduce=true` and `--xla_gpu_enable_while_loop_double_buffering=true`, as one change | FSDP |
| MaxText `use_te_grouped_gemm=true` | Expert parallelism above 1, and Transformer Engine in the image |
| MaxText `shard_exp_on_fsdp=true` | FSDP above 1 and no expert parallelism |

### Step 2: Check each change

Add one change at a time, in the order of the table. Run the job for 15 steps or more before the change and after it, then compare the two logs:

```bash
python3 scripts/compare_runs.py before.log after.log
```

- If the verdict is `keep`, the change stays. The run is more than 2 % faster, and the loss of step 0 and the mean
  loss of steps 1 to 5 are equal.
- If the verdict is `undo`, remove the change.
- If the run stops or makes no step, remove the change.
- If the verdict is `ask`, the run is faster and a loss is different. Tell the user the speedup and the two loss
  differences, and ask for a tolerance. Two runs of the job with no change show the difference that the job has by
  itself. Then run the script again with `--tolerance VALUE`, and use this value for each later check.
  Remove the change if the verdict is not `keep`.

## Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/compare_runs.py` | Compares the steady step time, the loss of step 0 and the mean loss of steps 1 to 5 of two logs, and prints `keep`, `undo` or `ask` | `BEFORE_LOG AFTER_LOG [--tolerance VALUE] [--pattern REGEX]` |

## Examples

A MaxText model with a mixture of experts runs with FSDP on 4 GPUs and no expert parallelism. The job gets the
ragged dot fusion flag, PGLE, the seven collective flags and `shard_exp_on_fsdp=true`, one at a time. Each one stays
only if `compare_runs.py` prints `keep`.

## Limitations

A change that helps one job can slow a different model, layout or GPU. So each change gets the check of step 2 on
the job of the user.
