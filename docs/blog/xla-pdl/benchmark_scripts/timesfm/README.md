# TimesFM 2.5: benchmark and profiles

Use the TimesFM 2.5 Flax backend in your compatible JAX GPU container. The
study used the pure compiled decode core with batch 1, context 512, horizon
512, random weights, and float32. Horizon 512 exercises three autoregressive
decode steps after prefill; horizon 128 does not exercise that loop.

## Setup

If TimesFM is not already installed, the source-install workflow used for
these experiments was:

```bash
git clone https://github.com/google-research/timesfm.git /workspace/timesfm-source
python3 -m pip install -e /workspace/timesfm-source --no-deps
```

Use the study's compatible source revision and record it with your results;
do not change revisions between arms. `--no-deps` assumes the required Flax
dependencies are already installed in the container. This guide does not
supply a historical commit or container digest.

Verify the backend before benchmarking:

```bash
python3 -c 'import timesfm, jax; assert hasattr(timesfm, "TimesFM_2p5_200M_flax"); print(jax.devices())'
```

Run the following steps from this `timesfm/` directory.

## Before running

The benchmark and XProf launchers still reference `bench_timesfm.py`, but the
included driver is named `timesfm_inference.py`. Their comparison references
also still use `compare_timesfm.py`, whereas the comparator is
`1_run_benchmark/compare_results.py`.

Those internal path references must be repaired before the step 1 and step 3
commands below can run. The Nsight launcher accepts a `BENCH` override; step 2
uses it to select the included driver without editing the launcher.

The original command names `run_ab.sh` and `compare_timesfm.py` correspond to
`run.sh` and `compare_results.py` here. The argument values below preserve the
study's matrix command.

## 1. Run the benchmark and compare results

After correcting the launcher's internal filenames:

```bash
(
  set -e
  cd 1_run_benchmark
  MODE=matrix RANDOM_WEIGHTS=1 HORIZON_LEN=512 ITERS=30 bash run.sh
  python3 compare_results.py \
    results/cg_off_pdl_off.json results/cg_off_pdl_on.json \
    results/cg_on_pdl_off.json results/cg_on_pdl_on.json
)
```

This records all four CUDA-graph × PDL combinations, with 30 measured
iterations per arm. The default batch is 1, context is 512, and two warmup
calls are discarded in addition to the initial compilation/validation call.

The output files are saved in `1_run_benchmark/results/`. Use a new
`OUTDIR` for additional experiments; for example, add
`OUTDIR=../outputs/benchmark/run2` to the launch command and pass the resulting
file paths to the comparator.

The four-file comparison uses its **first file** as the baseline, so it
reports the combined effects relative to graphs OFF / PDL OFF. To isolate
**PDL's marginal effect with graphs ON**, run a second comparison:

```bash
python3 1_run_benchmark/compare_results.py \
  1_run_benchmark/results/cg_on_pdl_off.json \
  1_run_benchmark/results/cg_on_pdl_on.json
```

The comparator prints to the terminal. To retain the marginal report, append
`> 1_run_benchmark/results/pdl_marginal.txt` to this command.

Do not omit `MODE=matrix`: the current default `MODE=ab` compares both
optimizations OFF with both ON. Do not omit `HORIZON_LEN=512`: the benchmark
launcher's current default is 128, which changes the workload.

## 2. Capture Nsight Systems profiles

The following command overrides the stale default driver path and matches
the benchmark's shape and iteration count:

```bash
(
  set -e
  cd 2_nsys_profile
  BENCH="$PWD/timesfm_inference.py" RANDOM_WEIGHTS=1 \
    BATCH_SIZE=1 CONTEXT_LEN=512 HORIZON_LEN=512 ITERS=30 \
    OUT_DIR=../outputs/nsys/run1 bash run.sh
)
```

Reports are saved as:

- `outputs/nsys/run1/timesfm_cg_on_pdl_off.nsys-rep`
- `outputs/nsys/run1/timesfm_cg_on_pdl_on.nsys-rep`

Use a new output directory because the current launcher allows overwrite.
The adjacent JSON files contain **profiled timings**, even though this
driver does not mark Nsight capture in its JSON. Do not pass them to the
latency comparator.

Open the reports in a compatible Nsight Systems GUI. For kernel summaries:

```bash
nsys stats --report cuda_gpu_kern_sum \
  outputs/nsys/run1/timesfm_cg_on_pdl_off.nsys-rep
nsys stats --report cuda_gpu_kern_sum \
  outputs/nsys/run1/timesfm_cg_on_pdl_on.nsys-rep
```

## 3. Capture XProf profiles

After correcting the XProf launcher's driver path:

```bash
(
  set -e
  cd 3_xprof_profile
  MODE=profile RANDOM_WEIGHTS=1 BATCH_SIZE=1 CONTEXT_LEN=512 \
    HORIZON_LEN=512 ITERS=30 PROFILE_RUNS=5 \
    OUTDIR=../outputs/xprof/run1 bash run.sh
)
```

`MODE=profile` is essential: the current launcher's default does not enable
tracing. In this mode, `PROFILE_RUNS=5` selects the captured iterations;
`ITERS=30` is not the number of traced iterations.

Traces are saved under:

- `outputs/xprof/run1/trace_cg_on_pdl_off/`
- `outputs/xprof/run1/trace_cg_on_pdl_on/`

With a compatible TensorBoard/XProf installation:

```bash
tensorboard --logdir outputs/xprof/run1 --port 6006
```

Select a complete `forecast_step` after warmup. The `prof_*.json` files are
diagnostic outputs, not unprofiled benchmark results.

## Comparing the results

The driver synchronizes each measured call with `jax.block_until_ready`
and saves individual `samples_ms`. The default `LEVEL=core` excludes the
public wrapper's host-side preprocessing and output conversion.

The current comparator warns about shape differences but does not reject
them or automatically exclude every profiled result. Confirm identical
settings and execution paths before comparing; repeat independent runs when
estimating a small effect.
