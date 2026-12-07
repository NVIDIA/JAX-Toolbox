# PDL benchmarks and result analysis

Run the experiments on a GPU node inside the appropriate model container.
Start from `docs/blog/xla-pdl/benchmark_scripts` in your JAX Toolbox checkout.

| Model | Instructions | Benchmark step |
|---|---|---|
| Gemma 4 / MaxText | [Gemma README](gemma/README.md) | `gemma/1_run_benchmark` |
| TimesFM 2.5 / Flax | [TimesFM README](timesfm/README.md) | `timesfm/1_run_benchmark` |
| AlphaFold 3 | [AlphaFold README](alphafold/README.md) | `alphafold/2_run_benchmark` |

## Gemma


```bash
(
  set -e
  cd gemma/1_run_benchmark
  BASE_CON FIG=/opt/maxtext/src/maxtext/configs/base.yml \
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
  python3 compare_results.py \
    results/cg_off_pdl_off.json results/cg_off_pdl_on.json \
    results/cg_on_pdl_off.json results/cg_on_pdl_on.json
)
```

For **PDL's marginal effect with CUDA graphs ON**, compare only these two files:

```bash
python3 timesfm/1_run_benchmark/compare_results.py \
  timesfm/1_run_benchmark/results/cg_on_pdl_off.json \
  timesfm/1_run_benchmark/results/cg_on_pdl_on.json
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
  python3 compare_results.py --dir /opt/results
)
```

## Profiles and interpretation

The model READMEs contain the separate Nsight and XProf capture commands,
output locations, and viewing instructions. Do not use profiled-run latency
as the benchmark result.

Report marginal PDL latency reduction as
`100 × (T_cg_on_pdl_off - T_cg_on_pdl_on) / T_cg_on_pdl_off`.
Full-matrix tables can use both optimizations OFF as their baseline; those
percentages are not PDL's marginal contribution. Check matching shapes,
precision, weights, and device configuration before comparing results.
