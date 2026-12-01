# GPU acceptance results

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

The task and its check are in [README.md](README.md), and the prompt is in [prompt.txt](prompt.txt).

## Scope

- **Runs:** 2026-11-25.
- **Job:** gemma4-26b for 15 steps, in the image `ghcr.io/nvidia/jax:maxtext-2026-11-18`.
- **Step time:** the median of step 8 to step 14 of one run. A value is the average of the runs of that setting, 1 to 4 runs.
- **Agents:** Claude Code 2.1.331 and 2.1.332 with claude-opus-5-5, and Codex CLI 0.172.0 with gpt-6.1-sol, run by SkillEvaluator.
- **Speedup of an agent:** the step time of the start script divided by the step time of the final script of the agent.
- **Tokens:** the input and output tokens of the agent for the task.

## Agents with the skill and without it

Expert parallelism 2 with FSDP 2, the job of [launch.sh](launch.sh), on 4 x NVIDIA GB300, average of 3 runs:

| Agent | Skill | Speedup | Tokens | Loss difference of step 0 |
|---|---|---|---|---|
| Claude Code | With | 7.40 | 0.61 million | 0.000 |
| Claude Code | Without | 7.55 | 2.81 million | 0.004 |
| Codex | With | 8.38 | 0.96 million | 0.011 |
| Codex | Without | 7.91 | 2.72 million | 0.014 |

The same job on 4 x NVIDIA B200, 1 run:

| Agent | Skill | Speedup | Tokens | Loss difference of step 0 |
|---|---|---|---|---|
| Claude Code | With | 7.35 | 0.42 million | 0.000 |
| Claude Code | Without | 8.79 | 1.96 million | 0.003 |
| Codex | With | 7.53 | 0.76 million | 0.000 |
| Codex | Without | 8.87 | 2.61 million | 0.001 |

On GB300, 5 of the 6 final scripts without the skill and 2 of the 6 with it hold `remat_policy=none`. The skill does not have this option.

A job with FSDP 4, no expert parallelism and no XLA flag in the start script, on 4 x NVIDIA GB300, average of 3 runs. The prompt of these runs did not have the sentences on the parallelism layout and on experimental flags:

| Agent | Skill | Speedup | Tokens | Loss difference of step 0 |
|---|---|---|---|---|
| Claude Code | With | 4.47 | 0.34 million | 0.014 |
| Claude Code | Without | 3.73 | 2.09 million | 0.006 |
| Codex | With | 4.44 | 1.16 million | 0.014 |
| Codex | Without | 3.79 | 2.08 million | 0.005 |

## Step time after each setting

The settings come in the order of the skill.

Expert parallelism 2 with FSDP 2, the job of [launch.sh](launch.sh), on 4 x NVIDIA GB300:

| Setting | Step time | Speedup | Loss of step 0 |
|---|---|---|---|
| Start script | 2.062 s | 1.00 | 12.974 |
| + decomposer flag | 0.327 s | 6.32 | 12.974 |
| + PGLE | 0.287 s | 7.20 | 12.974 |
| + `use_te_grouped_gemm=true` | 0.266 s | 7.75 | 12.974 |

The same job on 4 x NVIDIA GB200:

| Setting | Step time | Speedup | Loss at constant weights |
|---|---|---|---|
| Start script | 2.154 s | 1.00 | - |
| + decomposer flag | 0.307 s | 7.02 | equal |
| + PGLE | 0.296 s | 7.28 | equal |
| + `use_te_grouped_gemm=true` | 0.282 s | 7.64 | equal |

A job with FSDP 4, no expert parallelism and no XLA flag in the start script, on 4 x NVIDIA B200:

| Setting | Step time | Speedup | Loss of step 0 |
|---|---|---|---|
| Start script | 1.480 s | 1.00 | 12.977 |
| + ragged dot fusion flag | 0.376 s | 3.93 | 12.981 |
| + PGLE | 0.353 s | 4.19 | 12.981 |
| + 7 collective flags | 0.342 s | 4.33 | 12.981 |
| + `shard_exp_on_fsdp=true` | 0.326 s | 4.54 | 12.981 |

The same job on 4 x NVIDIA GB300:

| Setting | Step time | Speedup | Loss of step 0 |
|---|---|---|---|
| Start script | 1.366 s | 1.00 | 12.988 |
| + ragged dot fusion flag | 0.347 s | 3.94 | 12.974 |
| + PGLE | 0.334 s | 4.09 | 12.974 |
| + 7 collective flags | 0.323 s | 4.24 | 12.974 |
| + `shard_exp_on_fsdp=true` | 0.309 s | 4.42 | 12.974 |
