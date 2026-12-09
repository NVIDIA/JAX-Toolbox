# Gemma 4: benchmark and profiles

Use a compatible `ghcr.io/nvidia/jax:maxtext` container on the GPU node.
The current scripts use Gemma 4 31B with TP=1, FSDP=1, GPU 0, batch setting 1,
prefill length 1024, target length 2048, and 20 measured decode iterations.
TP and GPU selection are currently hard-coded in the launchers.

Run the command blocks below from this `gemma/` directory. The subshells keep
your working directory unchanged.

## Before running

The current [benchmark launcher](1_run_benchmark/run.sh) is missing the closing
`fi` for its outer checkpoint guard and fails `bash -n`. Repair that before
using step 1. The [XProf launcher](3_xprof_profiles/run.sh) is currently a copy
of the Nsight launcher; step 3 cannot capture XProf until it is corrected.
These are pending code fixes, not changes made by this documentation update.

Use `RANDOM_WEIGHTS=1` for the synthetic-weight benchmark. Random weights do
not produce meaningful predictions. To use a real checkpoint in step 1, set
`RANDOM_WEIGHTS=0 CKPT=/path/to/checkpoint`. The current Nsight launcher does
not forward that checkpoint setting, so it must be updated before profiling a
real-weight benchmark.

## 1. Run the benchmark and compare results

After repairing the checkpoint guard:

```bash
(
  set -e
  cd 1_run_benchmark
  BASE_CONFIG=/opt/maxtext/src/maxtext/configs/base.yml \
    MODEL_NAME=gemma4-31b \
    TOKENIZER_PATH=/opt/maxtext/src/maxtext/assets/tokenizers/tokenizer_gemma4.model \
    PER_DEVICE_BS=1 PREFILL_LEN="1024" TARGET_LEN="2048" \
    ITERS=20 RANDOM_WEIGHTS=1 \
    OUT_DIR=../outputs/benchmark/run1 bash run.sh
  python3 compare_results.py --dirs ../outputs/benchmark/run1
)
```

The launcher creates the output directory and runs the full CUDA-graph × PDL
matrix. Each run produces:

| File | CUDA graphs | PDL |
|---|---|---|
| `off_off.json` | OFF | OFF |
| `off_on.json` | OFF | ON |
| `on_off.json` | ON | OFF |
| `on_on.json` | ON | ON |

Repeat with new directories such as `run2` and `run3`, then aggregate them:

```bash
python3 1_run_benchmark/compare_results.py --dirs \
  outputs/benchmark/run1 outputs/benchmark/run2 outputs/benchmark/run3 \
  --output outputs/benchmark/pdl_comparison.txt
```

The comparator is identical to the TimesFM and AlphaFold entry points and
uses the [shared implementation](../comparison.py). It prints to the terminal;
`--output` additionally saves the same report, creates parent directories,
and refuses to overwrite an existing report.

The headline is always **PDL's marginal effect with CUDA graphs ON**:
`100 × (mean_on_off - mean_on_on) / mean_on_off`. Only `on_off.json` and
`on_on.json` are required by default. To append the full four-arm table
(secondary, with both optimizations OFF as baseline):

```bash
python3 1_run_benchmark/compare_results.py --dirs outputs/benchmark/run1 --matrix
```

MaxText's `autoregressive.step_in_ms` is a synchronized-loop average. It is
not a set of individually synchronized request latencies. The comparator
weights independent process averages equally and reports their sample standard
deviation as `run std`; one run gives `n/a`, not an invented noise estimate.
Use `--show-runs` to include source-file diagnostics in a multi-run report.

## 2. Capture Nsight Systems profiles

For the synthetic-weight configuration, keeping the same model shape:

```bash
(
  set -e
  cd 2_nsys_profile
  BASE_CONFIG=/opt/maxtext/src/maxtext/configs/base.yml \
    MODEL_NAME=gemma4-31b \
    TOKENIZER_PATH=/opt/maxtext/src/maxtext/assets/tokenizers/tokenizer_gemma4.model \
    PER_DEVICE_BS=1 PREFILL_LEN="1024" TARGET_LEN="2048" \
    ITERS=20 RANDOM_WEIGHTS=1 \
    OUT_DIR=../outputs/nsys/run1 bash run.sh
)
```

Both arms keep CUDA graphs ON. The reports are saved as:

- `outputs/nsys/run1/gemma4_cg_on_pdl_off.nsys-rep`
- `outputs/nsys/run1/gemma4_cg_on_pdl_on.nsys-rep`

Use a new output directory: the current Nsight launcher enables forced
overwrite. It captures the whole process, so select steady decode iterations
after initialization, compilation, and warmup.

Open the reports in a compatible Nsight Systems GUI, or print kernel statistics
on the capture node:

```bash
nsys stats --report cuda_gpu_kern_sum \
  outputs/nsys/run1/gemma4_cg_on_pdl_off.nsys-rep
nsys stats --report cuda_gpu_kern_sum \
  outputs/nsys/run1/gemma4_cg_on_pdl_on.nsys-rep
```

Kernel-summary tables alone do not quantify dependent-kernel overlap; inspect
matching timeline intervals for that comparison.

## 3. Capture XProf profiles — pending launcher correction

The folder is [3_xprof_profiles](3_xprof_profiles/run.sh), with a plural
`profiles`. Its current script invokes `nsys profile` and writes
`.nsys-rep` files; running it does **not** collect XProf data.

The planned correction is to invoke MaxText's native `profiler=xplane` path
and save each arm to a separate trace directory. Until then, there is no
working XProf launcher in this folder to document as a reproduction command.

## Comparing the results

Use unprofiled JSON files for latency, and profiles for scheduling evidence.
The shared comparator rejects missing/duplicate arms and mismatches in
recorded metadata, including MaxText's global batch and model/cache sizes.
Native MaxText JSON does not record every shape, TP, hardware, or software
setting: verify those manually. Identifiable profiled results are rejected,
but unmarked JSON moved away from its capture may not be detectable. See the
[common comparison instructions](../README.md#compare-results--the-same-interface-for-every-model).
