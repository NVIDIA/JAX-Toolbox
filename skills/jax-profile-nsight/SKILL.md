---
name: jax-profile-nsight
description: Profile and diagnose JAX programs on NVIDIA GPUs with Nsight Systems (nsys) and Nsight Compute (ncu). Use when a JAX/XLA workload is slow or underuses the GPU (slow training or inference steps, GPU idle gaps, host-device transfers or synchronization, recompilation, small or expensive kernels, NCCL collective waits or exposed communication), when asking which kernel, backend or source line an operation maps to (for example which attention or GEMM implementation a compiled program uses), or when analyzing existing evidence such as an .nsys-rep, Nsight SQLite or CSV export, ncu report, optimized XLA HLO dump, or JAX timing or compile log; load it before opening such files, since its triage helper reads them all in one call. Produces a concise, readable report.md that explains each problem, its fix and how to validate it, with evidence tables and documentation links, plus a structured findings.json, without modifying the workload. Not for CPU-only code or other frameworks such as PyTorch.
license: Apache-2.0 AND CC-BY-4.0
compatibility: Python 3.10+. New captures need an NVIDIA GPU with the Nsight Systems and Nsight Compute CLIs; analysis of retained evidence needs only Python.
metadata:
  author: "NVIDIA"
  version: "1.2.10"
  tags: "jax, xla, gpu, profiling, nsight-systems, nsight-compute, performance"
---

# Profile JAX with Nsight

Find what limits a JAX program on NVIDIA GPUs, back it with measured numbers and explain each problem and its fix in a short report. Usually: triage, at most one more analysis, write and check the report in one command, reply.

## Rules

- **Leave the workload and every supplied file unchanged.** Describe changes in the report. For offline analysis, run, profile or install nothing.
- **Write only in one output directory** (`OUTPUT`).
- **Start with `triage`.** It prints every input; do not open them one by one first.
- **Take every number from the evidence or a command you ran**, with units and scope: process, device, window, completed steps. Helper output is measurement: cite it, do not recompute it. Never invent values; label expected gains as hypotheses.
- **Run the helpers as shown; do not read their source.** Open a reference only for a question this file does not answer, and read only the matching section.
- **Stop when the question is answered.** Write at most one derived-number script (rerun it only to fix it); further questions go to Not established.

## 1. Triage the evidence

```sh
SKILL=/absolute/path/to/jax-profile-nsight
PROFILE="$SKILL"/scripts/profile.py
OUTPUT=/absolute/path/to/new-output-directory
python3 -B "$PROFILE" triage INPUT_FILES_OR_DIRECTORIES --output "$OUTPUT"
```

`triage` records the inputs' checksums and prints each one: small files with line numbers, Python with static performance hints, logs and tables with totals, Nsight CSV exports and optimized HLO analyzed, a SQL backup restored as a database in `OUTPUT`, a native summary joined with its HLO source index. Then, only if needed:

| Evidence | Next step |
|---|---|
| Nsight SQLite export or restored backup; a CSV trace that needs a window, device or step count | `analyze` with the selectors you know (below) |
| `.nsys-rep` and no `nsys` | The export command goes in the report's Next steps |
| Numbers no helper printed | One script that prints them, written and run in a single command (below) |
| A runnable program, a GPU and permission to run | An unprofiled baseline, then a capture ([operations](references/operations.md#capture-a-representative-gpu-window)) |
| Nothing usable | A `blocked` report whose Next steps give the exact capture plan |

```sh
python3 -B "$PROFILE" analyze EXPORT.sqlite --output "$OUTPUT"/timeline.json \
  --summary-output "$OUTPUT"/activity-summary.json \
  --pid PID --device DEVICE --start-ns START_NS --end-ns END_NS --steps COUNT
cat > "$OUTPUT"/derive.py <<'PY' && python3 -B "$OUTPUT"/derive.py
# compute and print the derived numbers
PY
```

## 2. Interpret

- Busy time is the union of GPU activity, not summed durations; normalize by completed steps. Idle time at the window's edges is capture framing, not a gap between steps.
- GPU idle time is not CPU time. A kernel that starts long after its launch returned, on a busy GPU, was queued, not starved by the host.
- Another process's activity shows coexistence, not interference.
- Kernel names show what ran, not why; confirm a backend with the optimized HLO. The `_LL` suffix of older NCCL kernels does not prove the protocol. NCCL kernel time includes waiting for the slowest peer.
- A timer without warm-up and `jax.block_until_ready` measures compilation or dispatch. Autotuning kernels (`RedzoneAllocator`) mean the window includes compilation.
- Profiled durations are not speedups; a gain needs a matched, unprofiled run that does the same work (same data and global batch) with the same outputs.

| Pattern in the evidence | Likely cause | Fix | Docs |
|---|---|---|---|
| Timer includes the first call or never blocks | Compilation and asynchronous dispatch | Warm up; `jax.block_until_ready` before stopping the timer | [async dispatch](https://docs.jax.dev/en/latest/201/jit.html#jax-201-async-dispatch) |
| New compilation per input shape | Recompilation (shapes, static arguments) | Pad or bucket to a few shapes; persistent cache | [`jit`](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html), [cache](https://docs.jax.dev/en/latest/501/compilation-cache.html) |
| GPU idle while the host reads a value every step | Host sync: `float(x)`, `item()`, NumPy conversion, printing, a host callback | Keep values on the device; read every N steps or a step late | [async dispatch](https://docs.jax.dev/en/latest/201/jit.html#jax-201-async-dispatch), [transfer guard](https://docs.jax.dev/en/latest/501/transfer-guard.html) |
| A tiny device-to-host copy and a sync per loop iteration inside one call | `while_loop` with a data-dependent condition: XLA reads the predicate on the host | `fori_loop` with static bounds or `scan`; check the condition every N iterations | [`fori_loop`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.fori_loop.html) |
| GPU idle at step start while the host loads data; copies inside the step | Input pipeline not overlapped | Background loading; prefetch with `jax.device_put` | [`device_put`](https://docs.jax.dev/en/latest/_autosummary/jax.device_put.html) |
| Many short kernels separated by gaps | Dispatch overhead | One `jit` over the step; `scan` instead of Python loops | [`scan`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html) |
| Few blocks per kernel for the GPU's SMs | Too little parallel work | Larger batches or fused work; check Nsight Compute launch statistics | [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) |
| GEMMs with `sgemm`, `dgemm` or SIMT names; f32/f64 operands | Matmuls off Tensor Cores, or x64 | bf16 or `tensorfloat32` precision where accuracy allows; x64 off | [precision](https://docs.jax.dev/en/latest/_autosummary/jax.default_matmul_precision.html) |
| High memory throughput, low compute in one fusion | Memory-bound kernel | Fuse the producer or conversion; move fewer bytes | [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) |
| Collectives with no compute beside them; uneven waits across ranks | Exposed communication; a straggler | Overlap or shrink collectives; rebalance work; `nvidia-smi topo -m` | [GPU tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html), [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) |
| Unexpected all-gathers; per-device shape equals the global shape | Sharding mismatch | Shard inputs; `with_sharding_constraint`; `shard_map` for custom kernels | [sharding](https://docs.jax.dev/en/latest/sharded-computation.html) |
| NaN checks, disabled jit, `CUDA_LAUNCH_BLOCKING=1` | Debug settings left on | Remove them outside debugging | [debug flags](https://docs.jax.dev/en/latest/debugging/flags.html) |
| Out-of-memory, rematerialization, memory-limited batch | Memory capacity | Donate buffers; rematerialize activations; shard state | [GPU memory](https://docs.jax.dev/en/latest/201/gpu-memory.html) |
| No profiler, or `ERR_NVGPUCTRPERM` | Collection is blocked | A `blocked` report: who enables access, which capture, which metric decides | [counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM) |

If no row fits, read only the matching section of the [diagnosis playbook](references/diagnosis.md).

## 3. Write and check report.md, then reply

Write and check the report in one command. About 600 words: headline numbers in the answer; every number once in the Measurements table, one value per row; findings quote the number with its ID, such as "2.1 ms idle per step (M1)"; at most three findings, each changing what the developer should do (speculation goes to Not established); code only where it makes a fix unambiguous, with the workload's real names and file:line; documentation links copied exactly from this skill where it has one.

````sh
cat > "$OUTPUT"/report.md <<'REPORT'
# <Workload>: <one-line answer>

**Status:** complete

<The answer in two to four plain sentences: what limits the program and by how much, the first change and its expected effect as a hypothesis.>

## Findings

### F1. <The problem, in a few words>

**Priority:** high · **Confidence:** medium

**Problem.** <What happens and why it costs time, with the key numbers and their IDs; alternatives that remain open.>

**Fix.** <The specific change.>

**Validation.** <The experiment that tests this cause; its metric with a threshold that the projected effect passes and run-to-run noise does not; a correctness check.>

**Docs:** [<official page>](https://...)

## Measurements

| ID | Measurement | Value | Scope | Source |
|---|---|---|---|---|
| M1 | <what> | <number and unit> | <process, device, window, steps> | <file and field, or command> |

## Setup

| Item | Value |
|---|---|
| Evidence | <files, window, completed steps> |
| Scope | <process, device> |

## Not established

- <What the evidence cannot show, and the measurement that would.>
REPORT
python3 -B "$PROFILE" check-report "$OUTPUT"/report.md --emit > "$OUTPUT"/findings.json
````

Status is `complete` when the question is answered, `inconclusive` when the evidence cannot decide, `blocked` without usable evidence; a blocked report adds `## Next steps` with the capture plan as plain commands that work without this skill, over a warmed window, for example `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi -o NAME COMMAND`. `cudaProfilerApi` records only if the program calls `cudaProfilerStart()` after warm-up; otherwise use `--delay` and `--duration`, or an existing NVTX range: `--capture-range=nvtx --nvtx-capture=RANGE --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0`.

`check-report --emit` prints findings.json, built from the report, for the redirect (never write it yourself), and its result on stderr: errors, the file it wrote and whether the triaged inputs are unchanged. Fix only the errors it reports and rerun it. Once it reports none, the report is final: reply at once, without reopening files or counting words. Open [reporting](references/reporting.md) only if an error message is unclear.

Reply in at most about 150 words: the answer with its key numbers, each finding's fix and validation (for a blocked report, the capture plan), and the paths of report.md and findings.json.

## Helpers

`scripts/profile.py` also offers `hlo-inventory` (backends, fusions and collectives in optimized HLO), `correlate`, `source` and `index` (kernels to HLO instructions and Python source; [operations](references/operations.md#query-retained-source-correspondence)), and `systems` and `compute` (live captures). `scripts/nsight.py` checks tools (`doctor`) and exports reports (`export-systems`); `scripts/workspace_guard.py` snapshots workload files around a live run.
