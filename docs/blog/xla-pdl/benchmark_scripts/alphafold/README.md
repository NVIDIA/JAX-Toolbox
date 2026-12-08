# AlphaFold 3: benchmark and profiles

Use a compatible `ghcr.io/nvidia/jax:alphafold` container with one visible GPU.
The study uses a synthetic 2048-token input, prepared model parameters, and
15 measured compile-free inference iterations. Random parameters are for
workload measurements, not meaningful structure predictions.

Run the following examples from this `alphafold/` directory. The launchers
resolve their helper paths relative to themselves, so they can also be
invoked by an absolute path from another working directory.

## Before running

Keep the full JAX Toolbox checkout accessible inside the container. The
relative helper/inference symlinks point to
`.github/container/alphafold_files/` in that checkout; mounting only this
subdirectory will not include their targets. JAX, AlphaFold, and Nsight
Systems must be installed in the container for their respective steps.

All steps share [common.sh](common.sh) for paths and validation. Optional
environment overrides are `PYTHON`, `INPUT_DIR`, `INPUT_JSON`, `MODEL_DIR`,
`GPU`, and `WARM_RUNS`. Defaults remain the 2048-token input, one GPU, and
15 measured iterations. Set shared overrides with `export` before following
multiple steps so the benchmark and profiles use the same inputs/parameters.

Both PDL switches are set explicitly per child process, while other inherited
`XLA_FLAGS` and `XLA_FLAGS_EXTRA` are preserved. The latency-hiding scheduler
is enabled in both arms, matching the original experiment. An empty
`--xla_gpu_enable_command_buffer=` override is rejected because graphs must
remain enabled for this comparison.

## 1. Prepare the input files

```bash
(
  set -e
  cd 1_generate_files
  bash prepare_input_files.sh
)
```

This builds AF3 chemical-component data, generates random model parameters,
and writes synthetic sequence JSON files. It does not generate Python scripts.

The subsequent launchers expect:

- Input: `/opt/alphafold_input_data/input_sequences/bench_L02048.json`
- Parameters: `/opt/alphafold/model`

Preparation refuses a nonempty model directory so it cannot replace existing
weights. Existing sequence files are preserved; only missing lengths are
generated. If the correct inputs and parameters are already prepared, skip
this step. To prepare a separate parameter directory, for example, first set
`export MODEL_DIR=/workspace/af3_random_parameters_run1` to a new location.

## 2. Run the benchmark and compare results

```bash
(
  set -e
  cd 2_run_benchmark
  CUDA_VISIBLE_DEVICES=0 bash run.sh
  python3 compare_results.py --dirs /opt/results
)
```

CUDA graphs remain ON in both arms. The current launcher writes:

- `/opt/results/cudagraph_on_dlp_off_2048_token.json`
- `/opt/results/cudagraph_on_dlp_on_2048_token.json`

The `dlp` spelling is retained in these filenames for compatibility; it
means PDL. The comparator recognizes it.

`--warm-runs 15` means **15 measured iterations**, after a separate discarded
initial execution. It does not mean 15 discarded warmups. Compilation,
featurization, and host-side structure extraction are outside the reported
inference timer; each measured inference waits for GPU completion.

The comparator is identical to the Gemma and TimesFM entry points and uses
the [shared implementation](../comparison.py). It prints the graphs-ON
PDL-off/on comparison to the terminal. Add
`--output /opt/results/pdl_comparison.txt` to also save the report; parent
directories are created and existing reports are protected.
Set `OUT_DIR` to change the output directory; the launcher creates it and
refuses to overwrite either arm's existing result file. For example:

```bash
OUT_DIR=outputs/benchmark/run2 bash 2_run_benchmark/run.sh
python3 2_run_benchmark/compare_results.py --dirs outputs/benchmark/run2
```

For multiple independent runs, use the same `--dirs` option:

```bash
python3 2_run_benchmark/compare_results.py --dirs \
  outputs/benchmark/run1 outputs/benchmark/run2 outputs/benchmark/run3 \
  --output outputs/benchmark/pdl_comparison.txt
```

This example assumes those three directories were created using `OUT_DIR`.
Each run's recorded mean is converted from seconds to milliseconds and
weighted equally. `run std` is the sample standard deviation of independent
run means (`n/a` for one run), not the within-run iteration standard deviation.
Use `--show-runs` to include source files and within-run sample diagnostics.
`--matrix` additionally supports a full four-arm comparison if you have all
four result files; this AlphaFold launcher produces only the graphs-ON pair.

The legacy `2048_token` filenames are retained for this preset. If you use
`INPUT_JSON` to supply a different token count, inspect `tokens_used` in the
JSON rather than inferring the shape from the filename.

## 3. Capture Nsight Systems profiles

```bash
(
  set -e
  cd 3_nsys_profile
  GPU=0 OUT_DIR=../outputs/nsys/run1 bash run.sh
)
```

Reports are saved as:

- `outputs/nsys/run1/af3_cg_on_pdl_off.nsys-rep`
- `outputs/nsys/run1/af3_cg_on_pdl_on.nsys-rep`

The script creates `OUT_DIR` automatically. If it is unset, the default is
`alphafold/outputs/nsys`, independent of the current working directory.
Existing report/result files are protected; forced overwrite is disabled.

The script captures the whole process, including initialization and 15
measured iterations; AF3 captures can be large. The adjacent JSON files contain
profiled timings and must not be used as the benchmark result, even though
the native driver does not mark Nsight capture in its JSON.

Open the reports in a compatible Nsight Systems GUI, or print kernel summaries
on the capture node:

```bash
nsys stats --report cuda_gpu_kern_sum \
  outputs/nsys/run1/af3_cg_on_pdl_off.nsys-rep
nsys stats --report cuda_gpu_kern_sum \
  outputs/nsys/run1/af3_cg_on_pdl_on.nsys-rep
```

## 4. Capture XProf profiles

With the expected input and parameter directories prepared:

```bash
(
  set -e
  cd 4_xprof_profile
  CUDA_VISIBLE_DEVICES=0 bash run.sh
)
```

The driver captures one measured `warm_step` per arm, after the initial
discarded execution. Traces are written to:

- `4_xprof_profile/profiles/trace_cg_on_pdl_off/`
- `4_xprof_profile/profiles/trace_cg_on_pdl_on/`

The profiling summaries are in `4_xprof_profile/results/prof_*.json`.
These timings include profiling overhead. Existing traces/results are
protected. Set `OUT_DIR` to a new base directory for another capture; its
`profiles/` and `results/` subdirectories are created automatically.
`PROFILE_RUNS` overrides the default of one captured iteration per arm.

With a compatible TensorBoard/XProf installation:

```bash
tensorboard --logdir 4_xprof_profile/profiles --port 6006
```

Select the complete `warm_step` and compare corresponding GPU intervals.

## Comparing the results

Use the unprofiled step 2 JSON files for latency. The comparator's baseline
is CUDA graphs ON / PDL OFF; positive reduction means PDL ON is faster.
It rejects missing/duplicate arms and mismatches in recorded token count,
recycles, diffusion samples, attention implementation, and other supported
metadata. Verify hardware, software, and settings absent from the JSON
manually. Identifiable profiled results are rejected, but unmarked JSON moved
away from its capture may not be detectable. See the
[common comparison instructions](../README.md#compare-results--the-same-interface-for-every-model).

Actual GPU inference and profile capture still need validation in the target
AlphaFold container.
