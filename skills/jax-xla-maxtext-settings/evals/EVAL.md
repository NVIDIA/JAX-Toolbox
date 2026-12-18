# Evaluation of jax-xla-maxtext-settings

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

## Cases

`evals.json` has 12 cases that need no GPU, so the CI can run them.

| Case | What it checks |
|---|---|
| `fsdp-layout` | The changes for a job with FSDP and no expert parallelism |
| `expert-layout` | The changes for a job with expert parallelism |
| `job-with-settings` | Only the changes that the start script does not have |
| `decomposer-declined` | No decomposer flag after a no of the user |
| `small-gain` | No change stays for a run that is less than 2 % faster |
| `change-order` | The order of the changes for a job with FSDP |
| `order-with-experts` | The order of the changes for a job with expert parallelism |
| `collective-flag-values` | The values of the collective flags, as one change of 7 flags |
| `data-parallel-layout` | No collective flags for a job with no FSDP |
| `run-length` | The steps of a run, and the first step of the step time |
| `negative-other-framework` | No use of the skill for a PyTorch question |
| `negative-wrong-result` | No use of the skill for a wrong result |

The start scripts in `files` are the inputs of the layout cases. The log pair holds the step time and the loss
of two runs on 4 x NVIDIA GB300.

## GPU task, not in `evals.json`

The task in [gpu-acceptance](results/gpu-acceptance/README.md) lets an agent make a real MaxText job faster on 4 GPUs.
It needs GPUs, so it runs outside the CI. Its results are in [gpu-acceptance/RESULTS.md](results/gpu-acceptance/RESULTS.md).
