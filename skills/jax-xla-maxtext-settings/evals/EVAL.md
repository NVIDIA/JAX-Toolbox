# Evaluation of jax-xla-maxtext-settings

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

## Cases

`evals.json` has 4 cases that need no GPU, so the CI can run them.

| Case | What it checks |
|---|---|
| `fsdp-layout` | The changes for a job with FSDP and no expert parallelism |
| `expert-layout` | The changes for a job with expert parallelism |
| `negative-other-framework` | No use of the skill for a PyTorch question |
| `negative-wrong-result` | No use of the skill for a wrong result |

The two start scripts in `files` are the inputs of the layout cases.

## GPU task, not in `evals.json`

The task in [gpu-acceptance](results/gpu-acceptance/README.md) lets an agent make a real MaxText job faster on 4 GPUs.
It needs GPUs, so it runs outside the CI. Its results are in [gpu-acceptance/RESULTS.md](results/gpu-acceptance/RESULTS.md).
