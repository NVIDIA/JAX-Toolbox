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
  python3 compare_results.py --dirs results
)
```

This records all four CUDA-graph × PDL combinations, with 30 measured
iterations per arm. The default batch is 1, context is 512, and two warmup
calls are discarded in addition to the initial compilation/validation call.

The output files are saved in `1_run_benchmark/results/`. Use a new
`OUTDIR` for additional experiments; for example, add
`OUTDIR=../outputs/benchmark/run2` to the launch command and pass that directory
to the comparator with `--dirs`.

The comparator is identical to the Gemma and AlphaFold entry points and uses
the [shared implementation](../comparison.py). The default report isolates
**PDL's marginal effect with graphs ON**, even when a directory contains all
four arms. Add `--matrix` to append the full four-arm comparison:

```bash
python3 1_run_benchmark/compare_results.py --dirs 1_run_benchmark/results --matrix
```

For multiple independent runs, pass their directories together. `--output`
saves the report in addition to printing it, creates parent directories, and
refuses to overwrite an existing report:

```bash
python3 1_run_benchmark/compare_results.py --dirs \
  outputs/benchmark/run1 outputs/benchmark/run2 outputs/benchmark/run3 \
  --output outputs/benchmark/pdl_comparison.txt
```

This example assumes all three runs were saved under `outputs/benchmark/`
using `OUTDIR`. Each run receives equal weight; iterations are not pooled.
`run std` measures variation between independent run means (`n/a` for one run).
Use `--show-runs` for source files and separate within-run sample diagnostics.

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

The shared comparator rejects mismatches in recorded shape, dtype, execution
level, device, and software metadata, as well as missing/duplicate arms and
identifiable profiled results. Settings absent from the JSON and unmarked
profiled JSON moved away from its capture still need manual verification.
Repeat independent runs when estimating a small effect; see the
[common comparison instructions](../README.md#compare-results--the-same-interface-for-every-model).
