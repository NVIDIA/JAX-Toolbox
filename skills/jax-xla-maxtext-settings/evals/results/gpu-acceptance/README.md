# GPU acceptance task

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

An agent makes a real MaxText training job faster on 4 GPUs, one time with the skill and one time without it.
The task needs GPUs, so it runs outside the CI. Results: [RESULTS.md](RESULTS.md).

## What you need

- **Hardware:** one machine with 4 NVIDIA GPUs for each run. A machine with 8 GPUs runs two jobs at the same time.
- **Image:** `ghcr.io/nvidia/jax:maxtext-2026-11-18`.
- **Agents:** the agent programs to compare, each with a model endpoint.
- **Time:** about 30 minutes for one agent and arm.

## Task

- **Job:** [launch.sh](launch.sh) trains gemma4-26b with expert parallelism 2 and FSDP 2 on 4 GPUs for 15 steps.
- **Prompt:** [prompt.txt](prompt.txt), given as it is. The work folder of the agent holds the job as `input/tune-job/launch.sh`.
- **Arms:** with the skill in the skill folder of the agent, without its `evals` folder, and with no skill.
  The prompt, the image and the hardware are equal in the two arms.

## Check

Run the start script and the final script of the agent one time each, then compare the two logs:

```bash
bash launch.sh before && bash output/launch.sh after
python3 scripts/compare_runs.py before/process-0.log after/process-0.log --tolerance 0.05
```

A run passes if `speedup` is above 2 and the verdict is `keep`. The skill asks the user for a loss tolerance.
This task has no user, so the prompt gives the tolerance 0.05, and the check uses the same value.
The step time of a log is the median of step 8 to the last step.
