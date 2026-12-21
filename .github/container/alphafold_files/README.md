## AlphaFold 3 input materials:

- `generate_af_parameters.py`: Generate AF's model synthetic parameters. This file will create a `random_weights.bin.zst` file. You can run it as:
```bash
python generate_af_parameters.py --repo /opt/alphafold --out-model-dir /opt/alphafold/model
```

- `generate_inputs.py`: This file generate fake amminoacidic sequences that can be used as input for AF. You run it as:
```bash
python generate_inputs.py --out-dir /opt/alphafold_input_data/inputs_sequences --lengths 512 1024 2048 3072 4096 5120
```

- `af3_inference_benchmark.py`: This is the benchmark code, for measuring GPU seconds, compilation time, execution time. You can run it as:
```bash
python af3_inference_benchmark.py --input-json-path /opt/alphafold_input_data/input_sequences/bench_L02048.json --model-dir /opt/alphafold/model --output-json output.json
```
This will run the Evoformer model on a 2048 tokens input sequence.

## PGLE and diagnostic profiling

Both features are opt-in. With no additional flags (or with `--no-pgle
--no-profile`), the benchmark retains one untimed warmup followed by
`--warm-runs` measured executions (three by default). Despite its historical
name, `--warm-runs` counts the KPI executions, not the initial warmup.

- `--pgle` uses manual PGLE because the benchmark executes an explicitly
  lowered/compiled model, which auto-PGLE cannot recompile. A collection worker
  warms up, then profiles **three** executions. A fresh benchmark worker compiles
  with the resulting instruction profile, warms up, and measures only clean
  executions. The latency-hiding scheduler is enabled in both PGLE phases;
  command buffers are disabled only during PGLE collection. Other caller flags
  are retained. XLA must confirm use of the profile before successful KPI output
  is published; missing profiles or consumption evidence fail the requested run.
- `--profile` adds **one** diagnostic xplane execution after successful KPI
  publication. A separate worker first warms up the executable, then captures
  that execution. Its entire lifetime is bounded to 300 seconds, including
  initialization/compilation, so profiling cannot consume the full recipe budget.
  Timeout, trace or execution failures warn without invalidating completed KPIs.
  Diagnostic stdout/stderr goes to its own log, not the KPI metrics stream.
- `--profile-dir DIR` selects the artifact root; by default it is
  `<output-json stem>.profiles` beside the result. PGLE profiles and diagnostic
  captures use separate fresh subdirectories, preventing stale trace reuse.

The three PGLE executions and one diagnostic execution are fixed constants, not
additional command-line controls. A full AlphaFold execution already includes
the configured recycles and diffusion work. `--no-profile` suppresses only the
additional diagnostic trace, not the collection required by `--pgle`.

For example, append `--pgle --profile` to the benchmark command above. Existing
latency/estimated-TFLOPS metrics still come exclusively from the clean KPI loop.
The result also records requested/applied PGLE, fixed collection count, KPI count,
effective XLA flags, phase/compilation overhead, and profiling status/artifacts.
`jax_compilation_time_s` remains the KPI worker's lowering plus compilation time;
PGLE collection compilation and total compilation are reported separately.
The total covers the required collection and KPI phases, not the optional
diagnostic worker. `JAX_ENABLE_PGLE=false` in those workers prevents automatic
collection from interfering with this explicitly controlled manual-PGLE path;
the CLI/JSON `pgle` state and XLA profile flags describe the optimization used.
An xplane file's presence is not proof of GPU trace quality: inspect real GPU
artifacts before accepting performance evidence. Generated synthetic parameters
qualify benchmarking mechanics, not biological accuracy.

Orchestrators can finish/validate the benchmark first, write their completion
marker, then invoke the same command with `--profile-only`. Keep its model/input,
PGLE and model-configuration options identical. This reads the existing result,
reuses its PGLE profile when applicable, captures only a diagnostic, and never
prints another KPI summary. No GPU memory remains allocated by the parent between
workers. Python launcher prefixes are preserved, allowing effective-configuration
wrappers to observe the actual benchmark worker. `_AF3_BENCHMARK_PHASE` and
`_AF3_PROFILE_DIR` are internal worker variables, not user controls.

CPU contract tests (requires `pytest` and `numpy`; no JAX/AlphaFold installation):

```bash
python -m pytest .github/container/alphafold_files/tests/test_af3_inference_benchmark.py -q
```

These exercise the real CLI and subprocess sequence with runtime stand-ins.
GPU qualification must separately verify actual PGLE consumption, trace contents,
numerical results, and matched latency/total-runtime comparisons on a pinned stack.
