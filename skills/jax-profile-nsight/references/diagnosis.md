# Diagnosis playbook

Match the observed symptoms to an entry, confirm the cause with the listed evidence, then propose the fix and its validation. One symptom can have several causes: confirm before you propose. Cite the listed documentation in the report when it supports the finding. For the rules behind reading a Systems timeline (activity unions, scope, normalization and profiler effects), see [interpretation](interpretation.md).

## Quick triage

| Symptom in the evidence | Check first |
|---|---|
| Benchmark disagrees with GPU busy time, or the first step is very slow | [Measure correctly](#measure-correctly), [recompilation](#recompilation-and-tracing) |
| Repeated long host ranges with the GPU idle; slow steps whenever shapes change; autotuning kernels in the window | [Recompilation](#recompilation-and-tracing) |
| Small device-to-host copy, then a stream or device synchronize, every step | [Host synchronization](#host-synchronization-in-the-step) |
| Many tiny device-to-host copies and synchronizations inside one jitted call | [While loops](#data-dependent-while-loops) |
| GPU idle at the start of each step; large host-to-device copies inside each step | [Input pipeline and transfers](#input-pipeline-and-host-device-transfers) |
| Many short kernels separated by gaps; busy launch thread | [Dispatch overhead](#dispatch-overhead) |
| Kernels run back to back but each uses few thread blocks | [Low parallelism](#low-gpu-parallelism) |
| A few GEMM, convolution or attention kernels dominate | [Compute kernels](#expensive-compute-kernels), [precision and shapes](#precision-data-types-and-shapes) |
| `sgemm`, `dgemm` or SIMT GEMM kernels, float64 values, odd matrix dimensions | [Precision and shapes](#precision-data-types-and-shapes) |
| Elementwise or reduction kernels dominate; high DRAM throughput | [Memory-bound kernels](#memory-bound-kernels) |
| Scatter, gather or sort kernels dominate | [Scatter, gather and sort](#scatter-gather-and-sort) |
| Out-of-memory errors, rematerialization or allocator stalls | [Memory capacity](#memory-capacity) |
| The device stays busy while the selected process is idle; other processes on the GPU | [Shared GPUs](#shared-gpus) |
| Long NCCL kernels, high exposed communication, or ranks finishing steps at different times | [Collectives](#multi-gpu-collectives) |
| All-gathers where none are expected; per-device shapes equal to global shapes | [Sharding](#sharding-and-replication) |
| Some steps much slower than the rest, at a regular interval | [Periodic slow steps](#periodic-slow-steps) |
| Slower after a container, driver or library change; debug settings in the environment | [Settings and environment](#debug-settings-and-environment-changes) |
| Unexpected kernel names, a fallback implementation or an opaque custom call | [Backends and custom calls](#backends-and-custom-calls) |
| Missing kernels or annotations, hangs or very slow runs under a profiler | [Profiler effects](#profiler-effects-and-constraints) |

## Measure correctly

JAX dispatches work asynchronously. A Python timer that does not wait for results measures dispatch, not execution. The first call of a jitted function also traces and compiles it.

- **Confirm:** look for timers without `jax.block_until_ready`, timed regions that include the first call, or a Nsight timeline where GPU work continues after the timer stopped.
- **Propose:** warm up first, then wait for the final result before stopping the timer. For latency, also wait after each call. For throughput, wait only at the window boundaries so normal overlap is preserved.
- **Validate:** repeated runs agree, and the per-step wall time is consistent with the per-step span of GPU activity (busy time plus gaps) in a warmed capture.
- **Docs:** [JAX asynchronous dispatch](https://docs.jax.dev/en/latest/201/jit.html#jax-201-async-dispatch), [JAX benchmarking and profiling](https://docs.jax.dev/en/latest/201/profiling.html), [`jax.block_until_ready`](https://docs.jax.dev/en/latest/_autosummary/jax.block_until_ready.html).

```python
state = train_step(state, batch)          # first call traces and compiles
jax.block_until_ready(state)
start = time.perf_counter()
for _ in range(n_steps):
    state = train_step(state, batch)
jax.block_until_ready(state)              # wait for all queued work
step_ms = (time.perf_counter() - start) / n_steps * 1e3
```

Start-up, compilation, steady-state latency and throughput are different questions. State which one the report answers, and never compare profiled run times as speedups.

## Recompilation and tracing

A jitted function retraces and recompiles for every new combination of input shapes, dtypes, static arguments or shardings. Variable sequence lengths, a changing final batch and Python values passed as static arguments are common causes.

- **Signs:** long host ranges with the GPU idle on some steps; step-time spikes that line up with new shapes; many distinct XLA module launches. Autotuning kernels such as `RedzoneAllocatorKernelImpl` and `xla_fp_comparison` in a capture mean the window includes compilation.
- **Confirm:** a short run with `JAX_LOG_COMPILES=1` (or `jax.config.update("jax_log_compiles", True)`); `jax_explain_cache_misses` reports why the cache missed. Count compilations after warm-up.
- **Propose:** make shapes static. Pad to a few bucket lengths with a mask that excludes padding from the loss, drop or pad the last partial batch, and keep static arguments hashable and stable. A persistent compilation cache reduces start-up compile time across runs; it does not fix churn within a run.
- **Validate:** zero compilations after warm-up, lower median and tail step time, and an equivalent masked loss.
- **Docs:** [JAX just-in-time compilation](https://docs.jax.dev/en/latest/201/jit.html), [JAX configuration options](https://docs.jax.dev/en/latest/config_options.html), [persistent compilation cache](https://docs.jax.dev/en/latest/501/compilation-cache.html).

```python
BUCKETS = (128, 256, 512, 1024)

def pad_to_bucket(tokens, mask):
    length = tokens.shape[1]
    target = next(b for b in BUCKETS if b >= length)
    widths = ((0, 0), (0, target - length))
    return np.pad(tokens, widths), np.pad(mask, widths)   # mask is 0 on padding
```

## Host synchronization in the step

Reading a device value on the host blocks until the step finishes. That serializes host work, such as data loading, logging and the next dispatch, with GPU work.

- **Signs:** each step ends with a small device-to-host copy and a long stream or context synchronize call on the main thread, followed by a GPU idle gap until the next step's kernels.
- **Confirm:** find the source line. `float(x)`, `x.item()`, `np.asarray(x)`, `print(x)`, `jax.device_get(x)` and Python control flow on device values all synchronize. Inside compiled code, `jax.debug.print`, `jax.pure_callback` and `io_callback` make a device-host round trip on every call. `jax.transfer_guard_device_to_host("disallow")` in a short diagnostic run reports implicit transfers.
- **Propose:** keep metrics on the device and fetch them every N steps, or fetch the previous step's value after dispatching the next one. Prefetch input so host work overlaps GPU work.
- **Validate:** smaller or no per-step GPU idle gap in a new capture, higher unprofiled steps per second and identical values at the logged steps.
- **Docs:** [JAX asynchronous dispatch](https://docs.jax.dev/en/latest/201/jit.html#jax-201-async-dispatch), [transfer guard](https://docs.jax.dev/en/latest/501/transfer-guard.html), [external callbacks](https://docs.jax.dev/en/latest/external-callbacks.html).

```python
for step, batch in enumerate(loader):
    state, loss = train_step(state, batch)
    if step % log_every == 0:
        print(step, float(loss))          # one synchronization per log_every steps
```

## Data-dependent while loops

XLA runs a `while` loop whose trip count it cannot infer by evaluating the condition on the GPU, copying the one-byte predicate to the host and waiting for it before it launches the next iteration. With a known trip count it skips that round trip. This holds in the XLA of NGC JAX 26.11 (`WhileThunk`), where while loops are not in the default command-buffer set.

- **Signs:** inside one jitted call, one tiny device-to-host copy and one stream synchronization per iteration, with short GPU gaps between iterations.
- **Confirm:** count the copies of a few bytes per call against the loop's iterations, and find the `lax.while_loop` (or a `fori_loop` with traced bounds) in the source.
- **Propose:** `lax.fori_loop` with static Python bounds or `lax.scan` when the iteration count is known; otherwise run a fixed block of iterations per check, testing the condition every N iterations, or keep the convergence loop on the host with larger jitted chunks.
- **Validate:** no per-iteration device-to-host copies in a new capture, lower unprofiled time per call and the same results.
- **Docs:** [`jax.lax.while_loop`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html), [`jax.lax.fori_loop`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.fori_loop.html), [`jax.lax.scan`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html).

## Input pipeline and host-device transfers

- **Signs:** the GPU idles at the start of each step while the host thread reads, decodes or augments data; host-to-device copies on the critical path of every step; pageable-memory copies that serialize with compute.
- **Confirm:** copy direction, bytes and timing in the activity summary, and whether compute waits for them; the host thread's activity during the gap (file reads, decoding, Python). Record copy sizes and timing; do not assume a bandwidth problem from the copy count.
- **Propose:** load and preprocess in background workers, keep one or two batches in flight on the device with `jax.device_put` while the current step runs, shard input directly to the devices that consume it, and keep parameters and optimizer state on the device. Use `donate_argnums` so updated state can reuse input buffers.
- **Validate:** no idle gap before the step's first kernel in a new capture, the copy no longer precedes the dependent kernels, and lower unprofiled step time with the same batches.
- **Docs:** [`jax.device_put`](https://docs.jax.dev/en/latest/_autosummary/jax.device_put.html), [transfer guard](https://docs.jax.dev/en/latest/501/transfer-guard.html), [`jax.jit` (`donate_argnums`)](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html).

## Dispatch overhead

Every jitted call and every operation run outside `jit` costs host time. Many tiny calls can leave the GPU waiting for launches.

- **Signs:** many short kernels with gaps between them, while the launch thread is continuously busy in Python or launch APIs.
- **Confirm:** GPU gaps coincide with launch-thread activity, and kernels start shortly after their launch call returns. A kernel starting long after its launch call returned is queued behind earlier work, which points away from host starvation. A kernel starting before its launch call returns shows overlap with the call; it is evidence neither for nor against starvation.
- **Propose:** put the whole step under one `jax.jit`; move Python loops over steps or layers into `jax.lax.scan` or `jax.lax.fori_loop`; batch independent calls with `jax.vmap`.
- **Validate:** fewer launches and smaller gaps per step in a new capture, and lower unprofiled step time.
- **Docs:** [JAX just-in-time compilation](https://docs.jax.dev/en/latest/201/jit.html), [`jax.lax.scan`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html).

## Low GPU parallelism

- **Signs:** back-to-back kernels with few thread blocks relative to the GPU's multiprocessor count, and low compute and memory throughput in Nsight Compute.
- **Confirm:** compare the grid size with the SM count, and check that launches are already queued, which rules out host starvation.
- **Propose:** process more independent work per launch: a larger batch when convergence allows it, `jax.vmap` over items, or fusing small sequential steps. Report latency and memory trade-offs.
- **Validate:** items per second at equal correctness, and per-item latency if that is the goal.
- **Docs:** [CUDA best practices: occupancy and execution configuration](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), [Nsight Compute triage](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html).

## Expensive compute kernels

- **Signs:** a few GEMM, convolution or attention kernels hold most of the GPU busy time.
- **Confirm:** operand dtypes and matmul precision, the implementation actually used (kernel names and the optimized HLO), and Nsight Compute tensor-pipe and memory throughput for one representative launch.
- **Propose:** lower-precision inputs (bf16, or TF32 through the matmul precision setting) when the accuracy budget allows; a fused attention implementation such as `jax.nn.dot_product_attention(..., implementation="cudnn")` where supported; removing redundant work found in the HLO. A precision change needs an accuracy check.
- **Validate:** step time plus an output or accuracy comparison against the original precision.
- **Docs:** [`jax.default_matmul_precision`](https://docs.jax.dev/en/latest/_autosummary/jax.default_matmul_precision.html), [`jax.nn.dot_product_attention`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.dot_product_attention.html), [JAX GPU performance tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html).

## Precision, data types and shapes

- **Signs:** GEMM kernels named `sgemm`, `dgemm` or `simt`, which do not use Tensor Cores; float32 or float64 operands in the optimized HLO; matrix dimensions that are not multiples of 8 (for example a vocabulary of 50,257).
- **Confirm:** operand dtypes in the HLO or code, `jax_enable_x64` or `JAX_ENABLE_X64` in the settings, the matmul precision setting, and the GEMM shapes. x64 mode doubles bytes, and float64 math is far slower than float32 on GPUs without full-rate FP64.
- **Propose:** bf16 inputs with float32 accumulation, or `jax.default_matmul_precision("tensorfloat32")` for float32 models, where the accuracy budget allows; keep x64 off unless results need it; pad large GEMM dimensions to multiples of 8 (64 on A100, per NVIDIA's guide), with the padding masked out.
- **Validate:** Tensor Core GEMM kernels in a new capture, lower GEMM time and step time, and outputs or loss within a stated tolerance of the original precision.
- **Docs:** [`jax.default_matmul_precision`](https://docs.jax.dev/en/latest/_autosummary/jax.default_matmul_precision.html), [64-bit precision](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html#double-64bit-precision), [NVIDIA matrix multiplication performance guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html).

## Memory-bound kernels

- **Signs:** elementwise, normalization or reduction kernels dominate, and Nsight Compute shows DRAM throughput near peak with low SM throughput.
- **Confirm:** bytes moved per call from DRAM read and write counters, compared with the bytes the operation fundamentally needs. Near-peak bandwidth means the kernel is already efficient for the bytes it moves, so occupancy or math tuning will not help.
- **Propose:** move fewer bytes. Avoid materializing wide intermediates, for example an f32 output that is immediately converted to bf16; keep producer and consumer in one fusion; use narrower storage dtypes where accuracy allows.
- **Validate:** lower DRAM bytes and duration for the kernel, then lower unprofiled step time and equivalent outputs.
- **Docs:** [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), [Nsight Compute triage](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html), [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html).

## Scatter, gather and sort

- **Signs:** scatter, gather or sort kernels hold a large share of GPU time, often from embedding gradients, `.at[].add`, top-k or segment operations.
- **Confirm:** the HLO instruction behind the kernel and its index count and duplication. Scatter-add with repeated indices serializes on atomic updates.
- **Propose:** declare what is known about the indices (`indices_are_sorted=True`, `unique_indices=True` on `.at[]` updates when true), sort indices once and reuse them, or use a one-hot matmul for small tables.
- **Validate:** lower kernel time per step and identical results.
- **Docs:** [`jax.numpy.ndarray.at`](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html).

## Memory capacity

- **Signs:** out-of-memory errors, compiler rematerialization or a batch size limited by memory.
- **Confirm:** JAX preallocates a large fraction of GPU memory by default, so `nvidia-smi` usage is not live-tensor usage. Inspect live-buffer evidence instead.
- **Propose:** donate buffers that are updated in place, use `jax.checkpoint` to trade recomputation for memory, or shard state across devices. Change allocator settings such as `XLA_PYTHON_CLIENT_PREALLOCATE` or `XLA_CLIENT_MEM_FRACTION` only to diagnose, because they can increase fragmentation.
- **Validate:** peak memory and step time at the target batch size.
- **Docs:** [JAX GPU memory allocation](https://docs.jax.dev/en/latest/201/gpu-memory.html), [gradient checkpointing](https://docs.jax.dev/en/latest/301/remat.html).

## Shared GPUs

Other processes can share the GPU through time-slicing, MPS or MIG. A capture that shows their kernels proves coexistence, not interference.

- **Signs:** whole-device activity is higher than the selected process's activity, or other processes' kernels overlap the selected window.
- **Confirm:** compare the per-process activity unions in the activity summary (`devices[].processes`), list the GPU's processes and compute mode with `nvidia-smi`, and check whether MPS or MIG is configured. Do not add process unions together; they can overlap.
- **Propose:** a matched, unprofiled A/B run with the GPU shared and with it exclusive, changing nothing else. If sharing is required, consider MIG partitions or MPS limits for isolation.
- **Validate:** median completed-step time of the two arms, with identical outputs; treat a difference within run-to-run spread as no effect.
- **Docs:** [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html), [CUDA Multi-Process Service](https://docs.nvidia.com/deploy/mps/index.html), [Multi-Instance GPU](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/index.html).

## Multi-GPU collectives

A long NCCL kernel often includes time spent waiting for a slower peer. It does not by itself show a slow interconnect.

- **Signs:** high `exposed_communication_ns` in the activity summary (communication-kernel time with no other kernel running); NCCL kernels that are long on some ranks and short on others; ranks finishing steps at different times. In synchronous data parallelism, the rank with the most exposed communication bounds the step.
- **Confirm:** capture each rank over the same steps, with per-rank output paths. A rank with much less NCCL time and much more compute than its peers is a straggler that the others wait for. On a single host the ranks share a clock, but across hosts check clock alignment. Compare when each rank enters the collective and how long its preceding compute runs. Late arrival plus longer compute on one rank means imbalance or a slow device. Check input sizes per rank, clocks and throttling before blaming links. A protocol suffix such as `LL` or `LL128` in a kernel name does not prove which algorithm was chosen or why. A short separate run with `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=ENV,TUNING` records what NCCL selected. Check the topology with `nvidia-smi topo -m`, and measure link bandwidth with nccl-tests or an all-gather micro-benchmark. [Kernel names](kernel-names.md#reading-nccl-kernels) covers reading NCCL kernels.
- **Propose:** for a straggler, check or replace the slow device; for imbalance, balance work per rank (for example by token count rather than sample count). For exposed FSDP collectives, reduce collectives per update (less gradient accumulation, or larger microbatches with a fitting remat policy), let XLA overlap them (asynchronous collectives, latency-hiding scheduler, collective combining), or shard less across the slowest link. Collective flags vary by version, so check the installed release before recommending one.
- **Validate:** exposed communication per step in a new capture, spread of per-rank compute time before the collective, step time and unchanged convergence.
- **Docs:** [NCCL environment variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html), [nccl-tests](https://github.com/NVIDIA/nccl-tests), [JAX multi-process](https://docs.jax.dev/en/latest/501/multiprocess.html), [JAX-Toolbox GPU performance flags](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), [XLA flags guidance](https://openxla.org/xla/flags_guidance).

## Sharding and replication

- **Signs:** all-gathers or all-to-alls before operations that should be local; per-device shapes in the optimized HLO equal to the global shape; every device processing the whole batch; SPMD partitioner warnings about full rematerialization.
- **Confirm:** the sharding of inputs and outputs (`x.sharding`, `jax.debug.visualize_array_sharding`), collective counts and result shapes in `hlo-inventory`, and the per-device operand shapes of the hot operation.
- **Propose:** place inputs with `jax.device_put` and a `NamedSharding` that matches the mesh, constrain intermediates with `jax.lax.with_sharding_constraint`, keep `in_shardings` and `out_shardings` consistent across steps, and wrap custom kernels that cannot be partitioned in `shard_map`.
- **Validate:** fewer collectives and per-device shapes divided by the mesh in the new HLO, lower step time and unchanged loss.
- **Docs:** [sharded computation](https://docs.jax.dev/en/latest/sharded-computation.html), [`with_sharding_constraint`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.with_sharding_constraint.html), [`shard_map`](https://docs.jax.dev/en/latest/201/shard-map.html).

## Periodic slow steps

- **Signs:** most steps are fast, but every Nth step is much slower: checkpoint saves, evaluation, metric logging, garbage collection or data-shard boundaries.
- **Confirm:** the per-step time distribution (median and slowest steps, and their spacing) and what the host does in the slow steps: device-to-host copies of the whole state, file writes, a different jitted function.
- **Propose:** asynchronous checkpointing, evaluation on a separate schedule or device, logging every N steps, and reporting median and tail step time separately.
- **Validate:** the tail step time drops while the median is unchanged.
- **Docs:** [Orbax asynchronous checkpointing](https://orbax.readthedocs.io/en/latest/guides/checkpoint/async_checkpointing.html).

## Debug settings and environment changes

- **Signs:** NaN or Inf checking (`jax_debug_nans`, `jax_debug_infs`), disabled jit, `CUDA_LAUNCH_BLOCKING=1` or `XLA_PYTHON_CLIENT_ALLOCATOR=platform` in the run's settings; a slowdown after a container, driver or library change with the same code.
- **Confirm:** the settings that reached the process, not the submitting shell. For a regression, compare `jax.print_environment_info()`, `XLA_FLAGS`, NCCL variables, library versions, GPU clocks and power limits (`nvidia-smi -q -d CLOCK,PERFORMANCE,POWER`) between the two environments, then capture both over the same warmed steps and compare kernel time by family: a new kernel family, a slower family or new idle time points to the cause.
- **Propose:** remove debug settings outside debugging; for a regression, change one difference at a time, starting with the one the capture comparison points to.
- **Validate:** step time returns to the reference within run-to-run spread, with the same outputs.
- **Docs:** [JAX debugging flags](https://docs.jax.dev/en/latest/debugging/flags.html), [`jax.print_environment_info`](https://docs.jax.dev/en/latest/_autosummary/jax.print_environment_info.html), [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-launch-blocking), [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

## Backends and custom calls

Prove which implementation runs a hot operation before proposing to change it. Use at least two independent sources:

1. **Kernel names** in the capture, for example cuDNN `sdpa` flash kernels, Triton attention kernels or `nvjet` cuBLAS GEMMs ([kernel names](kernel-names.md)).
2. **The compiled program.** Dump the optimized HLO as text ([operations](operations.md#inventory-backends-in-optimized-hlo)) and list its custom calls with `profile.py hlo-inventory`. For example, `te_fused_attn_forward_ffi` is Transformer Engine fused attention, `__cudnn$fmha*` is cuDNN attention called from JAX, `__gpu$xla.gpu.triton` is a Pallas or Triton kernel, and `__cublas$gemm` or `__cublas$lt$matmul` is cuBLAS. Presence in the HLO shows what was compiled, not what ran or what it cost.
3. **Library diagnostics** from one short, separate run: cuDNN API logging with `CUDNN_LOGLEVEL_DBG=3 CUDNN_LOGDEST_DBG=stderr` (level 3 logs every call, level 2 only warnings and errors; [cuDNN API logging](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/troubleshooting.html#error-reporting-and-api-logging)), and Transformer Engine's warnings when fused attention is requested but unavailable.
4. **The setting reached the process.** When an environment variable selects the path (for example Transformer Engine's `NVTE_FUSED_ATTN`), show its value from inside the job's own step or environment dump, not from the submitting shell, and search the run's log for fallback warnings. Libraries can also read settings before a later change takes effect.

If the hot operation runs on an unintended backend, name the switch and how to re-verify it. For example, in MaxText both `attention=flash` and the default `attention=autoselected` compile GPU training to Pallas Triton kernels. `attention=cudnn_flash_te` ([MaxText on GPU](https://maxtext.readthedocs.io/en/latest/run_maxtext/run_maxtext_single_host_gpu.html)) should show Transformer Engine fused-attention custom calls and cuDNN `sdpa` kernels, and `attention=cudnn_flash_jax` shows `__cudnn$fmha*` custom calls instead, both with an unchanged loss.

- **Opaque custom calls (Pallas, Triton, FFI):** check operand and result shapes, sharding and surrounding all-gathers in the optimized HLO. Unexpected replication, such as each device processing the whole batch, is a hypothesis to test with a partitioning rule or `shard_map`, not a conclusion from shapes alone.
- **Select modules by identity:** associate the HLO module with the captured process and executable through source correspondence rather than picking the largest dump.
- **Docs:** [XLA HLO dumps](https://openxla.org/xla/hlo_dumps), [`custom_partitioning`](https://docs.jax.dev/en/latest/jax.experimental.custom_partitioning.html), [`shard_map`](https://docs.jax.dev/en/latest/201/shard-map.html).

## Profiler effects and constraints

- **CUDA graphs:** XLA launches many kernels through CUDA graphs. Capture with `--cuda-graph-trace=node` (the default of `profile.py systems`) to see individual kernels. Disabling graphs with `XLA_FLAGS=--xla_gpu_enable_command_buffer=` gives complete annotations but changes performance; keep such runs diagnostic.
- **Nsight Compute replay:** it serializes and replays the selected kernels, often with cache flushing and locked clocks. Durations differ from Nsight Systems, and kernels that need concurrently running peers, such as NCCL collectives, can stall. Profile one independent kernel with a small section set, and take time shares from Systems. Missing counter permission (`ERR_NVGPUCTRPERM`) needs an administrator; report it rather than changing driver settings.
- **AutoPGLE:** its profiling pass cannot run under Nsight Systems. Collect Nsight after the optimized executable is cached.
- **Deep Python stacks:** `jax.config.update("jax_traceback_in_locations_limit", -1)` keeps full source stacks in XLA annotations.
- **nsys-jax:** where it is installed (JAX-Toolbox containers), `nsys-jax [nsys options] -- python program.py` adds JAX/XLA metadata and multi-rank merging. It is optional and also archives source files.
- **Docs:** [Nsight Systems CLI options](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cli-profile-command-switch-options), [Nsight Compute replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay), [counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM), [JAX GPU performance tips (AutoPGLE)](https://docs.jax.dev/en/latest/gpu_performance_tips.html), [JAX-Toolbox profiling guide](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/profiling.md), [nsys-jax](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/nsys-jax.md).
