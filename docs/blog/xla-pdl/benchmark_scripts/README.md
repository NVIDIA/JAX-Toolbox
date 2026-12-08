# PDL benchmarks and result analysis

Run the experiments on a GPU node inside the appropriate model container.
Start from `docs/blog/xla-pdl/benchmark_scripts` in your JAX Toolbox checkout.

| Model | Instructions | Benchmark step |
|---|---|---|
| Gemma 4 / MaxText | [Gemma README](gemma/README.md) | `gemma/1_run_benchmark` |
| TimesFM 2.5 / Flax | [TimesFM README](timesfm/README.md) | `timesfm/1_run_benchmark` |
| AlphaFold 3 | [AlphaFold README](alphafold/README.md) | `alphafold/2_run_benchmark` |

## Compare results — the same interface for every model

Each benchmark-step directory has an **identical** `compare_results.py` entry
point, backed by [comparison.py](comparison.py). Keep the `benchmark_scripts`
directory structure intact; no JAX installation or GPU is needed to analyze
saved results (Python 3.10+ and its standard library are sufficient).

From any model's benchmark-step directory:

```bash
# One run, containing the CUDA-graphs-ON PDL-off/on JSON pair.
python3 compare_results.py --dirs /path/to/run1

# Multiple independent runs; save the report as well as printing it.
python3 compare_results.py --dirs /path/to/run1 /path/to/run2 /path/to/run3 \
  --output /path/to/reports/pdl_comparison.txt

# Optional: add full four-arm attribution, still showing marginal PDL first.
python3 compare_results.py --dirs /path/to/run1 --matrix
```

Each directory represents **one independent run**, not one arm. The comparator
looks directly in that directory (not recursively), recognizes the model's
existing filenames and JSON schema, and normalizes latency to milliseconds.
There is no need to rename results. `--matrix` requires all four arms in every
run; otherwise only the graphs-ON pair is required and compared.

All entry points also accept `--show-runs` for source files and within-run
diagnostics. `--output` creates parent directories and refuses to overwrite an
existing report. For compatibility, `--dir`, `--glob "run*"`, and explicit
JSON-file arguments work for every model, but **file order no longer chooses
the baseline**: the headline is always graphs ON, PDL OFF versus ON.

Independent runs receive equal weight. The reported `run std` is the sample
standard deviation of **run means**, not of pooled iterations; it is `n/a` for
a single run. Per-iteration diagnostics, when recorded, remain separate.
The comparator rejects missing/duplicate arms, conflicting recorded metadata,
and identifiable profiled results. It cannot verify settings absent from the
JSON or reliably detect profiled files moved away from their reports and
saved without a profiling marker. Always use unprofiled results.

## Gemma


```bash
(
  set -e
  cd gemma/1_run_benchmark
  BASE_CONFIG=/opt/maxtext/src/maxtext/configs/base.yml \
    MODEL_NAME=gemma4-31b \
    TOKENIZER_PATH=/opt/maxtext/src/maxtext/assets/tokenizers/tokenizer_gemma4.model \
    PER_DEVICE_BS=1 PREFILL_LEN="1024" TARGET_LEN="2048" \
    ITERS=20 RANDOM_WEIGHTS=1 \
    OUT_DIR=../outputs/benchmark/run1 bash run.sh
  python3 compare_results.py --dirs ../outputs/benchmark/run1
)
```

For multiple independent runs, pass their directories together:

```bash
python3 gemma/1_run_benchmark/compare_results.py --dirs \
  gemma/outputs/benchmark/run1 gemma/outputs/benchmark/run2 gemma/outputs/benchmark/run3
```

## TimesFM

Use the study's four-arm matrix, random weights, horizon 512, and 30 measured
iterations. The original `run_ab.sh` and `compare_timesfm.py` are named
`run.sh` and `compare_results.py` in this directory. After fixing the
launcher's internal filename references:

```bash
(
  set -e
  cd timesfm/1_run_benchmark
  MODE=matrix RANDOM_WEIGHTS=1 HORIZON_LEN=512 ITERS=30 bash run.sh
  python3 compare_results.py --dirs results
)
```

This reports **PDL's marginal effect with CUDA graphs ON**. To also show the
full four-arm comparison:

```bash
python3 timesfm/1_run_benchmark/compare_results.py \
  --dirs timesfm/1_run_benchmark/results --matrix
```

## AlphaFold

First prepare the inputs as described in the [AlphaFold README](alphafold/README.md).
The benchmark creates `/opt/results` by default; set `OUT_DIR` for a different
location. Existing result files are not overwritten:

```bash
(
  set -e
  cd alphafold/2_run_benchmark
  CUDA_VISIBLE_DEVICES=0 bash run.sh
  python3 compare_results.py --dirs /opt/results
)
```

## Profiles and interpretation

The model READMEs contain the separate Nsight and XProf capture commands,
output locations, and viewing instructions. Do not use profiled-run latency
as the benchmark result.

Report marginal PDL latency reduction as
`100 × (T_cg_on_pdl_off - T_cg_on_pdl_on) / T_cg_on_pdl_off`.
The optional `--matrix` table uses both optimizations OFF as its baseline;
those percentages are not PDL's marginal contribution. Check matching shapes,
precision, weights, and device configuration before comparing results.
