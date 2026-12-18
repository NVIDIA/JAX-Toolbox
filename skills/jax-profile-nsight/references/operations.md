# Operations

Command reference for the helpers in `scripts/`. Every helper prints `--help`. Write to fresh paths under the output directory, and replace example file names and options with the workload's real interface. When running a workload, run the commands from its directory and in its Python environment.

```sh
SKILL=/absolute/path/to/jax-profile-nsight
PROFILE="$SKILL"/scripts/profile.py
GUARD="$SKILL"/scripts/workspace_guard.py
OUTPUT=/absolute/path/to/new-investigation
```

Analysis of retained SQLite, CSV, HLO indexes and reports needs only Python. Exporting a `.nsys-rep` or capturing needs the matching installed `nsys` or `ncu`.

## Triage supplied evidence

```sh
python3 -B "$PROFILE" triage INPUT_FILES_OR_DIRECTORIES --output "$OUTPUT" [--pid PID] [--device DEVICE] [--steps COUNT]
```

`triage` writes `OUTPUT/inputs.json` with each input's size and SHA256, notes when a checksum recorded in another input matches, and prints a digest per input:

| Input | What triage does |
|---|---|
| Nsight Systems SQLite export | GPU activity per device and process; with selectors, the full `analyze` output (`timeline.json`, `activity-summary.json`) |
| SQL text backup of an export | Restores it into `OUTPUT/export.sqlite` with ATTACH, DETACH and PRAGMA refused, then as above |
| `.nsys-rep` | Exports it with the installed `nsys`, otherwise prints the export command |
| `nsys stats` or `ncu` CSV | GPU time by kernel family, idle gaps, exposed communication and top kernels (traces); totals by family (kernel summaries); synchronization and launch calls (API summaries); key metrics per launch (`ncu --csv --page details`) |
| Optimized HLO text | `hlo-inventory`: custom calls with their meaning and runtime kernel names, result shapes, fusions and collectives |
| Native summary plus HLO source index | `correlate`: matched instructions, attributes, source frames, static callers and gaps |
| Python | The code with line numbers and static hints: host reads in loops, timers without `block_until_ready`, jit inside loops, while loops, callbacks, static arguments, debug and memory settings |
| JAX compile log | The text plus compilations per function and total compile time |
| JSON, CSV, text | The content with line numbers, column statistics for tables, an outline when large |

Hints are static patterns in the files, not evidence that they explain a measurement.

## Export an existing Nsight Systems report

```sh
python3 -B "$SKILL"/scripts/nsight.py export-systems capture.nsys-rep \
  --sqlite --output "$OUTPUT"/export
```

This writes `OUTPUT/export/analysis.sqlite`, the built-in statistics as CSV (for example `cuda_gpu_kern_sum`) and a manifest. The input report is not modified. The plain equivalent is `nsys export --type sqlite -o analysis.sqlite capture.nsys-rep`; see the [export options](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cli-export-command-switch-options) and the [post-collection analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html).

## Analyze a Systems SQLite or CSV export

Read the capture record first: process, device, explicit window (in the export's nanosecond coordinates) and completed-step count. Pass only the selectors you know.

```sh
python3 -B "$PROFILE" analyze "$OUTPUT"/export/analysis.sqlite \
  --output "$OUTPUT"/timeline.json --summary-output "$OUTPUT"/activity-summary.json \
  --pid PID --device DEVICE --start-ns START_NS --end-ns END_NS --steps COUNT
```

- `activity-summary.json` holds the compact facts and is also printed to stdout. Read it first.
- `timeline.json` keeps the complete analysis with native identities. The summary links to it by path and SHA256.
- `--summary-limit` bounds the listed processes and kernel groups (default 8). Totals are always complete, and truncated lists state how many items they omit.
- `--source-manifest MANIFEST.json` records a supplied capture manifest's fingerprint. It does not read selectors from it; pass those explicitly.
- `--host-thread GLOBAL_TID` focuses host activity on specific threads.

For a CSV written with `nsys stats --report cuda_gpu_trace --format csv` (or `cuda_gpu_kern_sum`, `cuda_api_sum`, or `ncu --csv --page details`), `analyze TRACE.csv [--steps N] [--device D] [--start-ns S --end-ns E] [--output FILE.json]` computes the same interval facts from the rows: activity union and gaps, kernel time by family with collectives by type, exposed communication (collective time with no compute kernel running) and the top kernels. A CSV has no process or host-thread columns, so those facts are absent.

What the summary contains:

| Section | Meaning |
|---|---|
| `scope`, `window` | Selected identities and bounds. Without explicit bounds, the window spans the first to last selected GPU activity, which excludes unobserved edges. |
| `totals` | Selected-process kernel and copy counts, summed durations, activity union, inactive time and per-kind overlaps. |
| `totals.per_step` | The same totals divided by `--steps`. These are means; they do not identify step boundaries. |
| `devices[].processes` | Every captured process on the selected devices, each with its own activity union. Process unions can overlap, so do not add them. |
| `copies` | Direction, count and bytes; clipped copies state their byte scope. |
| `selected_gpu_intervals` | The earliest merged active, gap and kind intervals, with omission counts. |
| `launches`, `host_activity` | Launch-to-start distributions, API activity and CPU sample counts on the launch threads. Queue state and CPU execution time are not observed. |
| Communication facts in `totals`, `devices` and processes | `communication_kernel_count`, `summed_communication_duration_ns`, `communication_kernel_union_ns`, `compute_kernel_union_ns` and `exposed_communication_ns`: collective time with no other kernel running in that scope. Kernels are classified by name; `classification` shows the pattern. |

Inspect `warnings` and coverage before interpreting idle time or source ownership. A warning names any activity table that is absent from the export: zero counts for that kind then mean "not recorded". Launch examples are sampled by distinct kernel name, so query the export directly when a specific launch matters, and save that query in the output directory. A missing or non-completed status in the capture record stays a stated limitation.

`triage` restores a SQL text backup of an export into `OUTPUT/export.sqlite` and prints its checksum next to any checksum the capture record holds; analyze the new database.

## Capture a representative GPU window

Time an unprofiled baseline first with the workload's own options, so that profiled times are never mistaken for application speed. Then capture the unmodified program. `--steps` only declares the completed logical steps in the window; it does not control execution.

**Existing profiler-API boundaries (default).** The program calls `cudaProfilerStart()` after warm-up and `cudaProfilerStop()` after the measured steps complete:

```sh
python3 -B "$PROFILE" systems --output "$OUTPUT"/systems --steps 8 \
  -- python3 train.py --warmup 2 --steps 8
```

**Existing NVTX range:** add `--capture-range nvtx --nvtx-range 'NAME@DOMAIN'`. The helper runs `nsys profile --capture-range=nvtx --nvtx-capture='NAME@DOMAIN' --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0`; write that native form in a plan for someone without this skill. Without the variable, nsys matches only registered NVTX strings ([NVTX capture range](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)).

**MaxText:** its run configuration can open the profiler-API window without code changes: append `profiler=nsys skip_first_n_steps_for_profiler=10 profiler_steps=5` to the usual MaxText command, keep the default capture range, and pass `--steps 5`. Make sure `steps` runs past the window. See [MaxText profiling](https://maxtext.readthedocs.io/en/latest/guides/monitoring_and_debugging/xprof_user_guide.html).

**No existing boundaries:** capture a whole finite run, bounded by a timeout. This includes start-up and compilation, so state that limitation and do not normalize the whole run by steps:

```sh
python3 -B "$PROFILE" systems --output "$OUTPUT"/whole-run --capture-range none \
  --timeout 600 -- python3 train.py --steps 20
```

The helper runs `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=... -o OUTPUT/.../profile`, then exports SQLite, analyzes it and writes `timeline.json` and a manifest. It prints GPU activity, idle time, transfers, a bounded chronological event sample and launch-thread facts. Use `analyze` afterwards to refine the window or threads. If adding profiler-API calls or NVTX ranges would help, propose that instrumentation in the report instead of editing the program. See [focused profiling](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#focused-profiling) and the [profile options](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cli-profile-command-switch-options).

The program may write caches, checkpoints or logs. Check its options before running and route outputs into `OUTPUT` where possible. Profiling flags apply only to this invocation; do not install packages or change persistent settings.

**Multi-process programs:** capture each rank to its own output path over the same steps, and analyze a representative rank first. Claims about imbalance or collective waits need the relevant peers.

## Inventory backends in optimized HLO

To see which backends the compiled program uses without protobuf descriptors, dump the optimized HLO as text into the output directory during a short, separate run. Add to the workload's existing `XLA_FLAGS` for that invocation only:

```sh
XLA_FLAGS="$XLA_FLAGS --xla_dump_to=$OUTPUT/hlo --xla_dump_hlo_as_text" python3 train.py --steps 3
python3 -B "$PROFILE" hlo-inventory "$OUTPUT"/hlo --module train_step
```

`--xla_dump_hlo_module_re=REGEX` can limit the dump to matching modules ([XLA HLO dumps](https://openxla.org/xla/hlo_dumps)). The inventory reads every `*after_optimizations.txt` file, selects modules by name (never by file size), and lists custom-call targets with line evidence, fusion kinds, backend-config kinds and collective operations. Interpret the targets with [kernel names](kernel-names.md). Presence shows what was compiled, not what executed or its cost; associate the module with the captured process before attributing time to it.

## Query retained source correspondence

To map kernels to HLO instructions and Python source, capture with HLO indexing. This needs `google.protobuf` and a descriptor set compatible with the XLA build that produced the dumps:

```sh
python3 -B "$PROFILE" systems --output "$OUTPUT"/systems-hlo --steps 8 \
  --hlo-descriptor-set producer.desc.pb -- python3 train.py --warmup 2 --steps 8
```

The helper enables `--xla_dump_hlo_as_proto` with per-host, per-process subfolders ([XLA HLO dumps](https://openxla.org/xla/hlo_dumps)), indexes the optimized modules and writes `source-index.json` and `source-correspondences.json`. Matches join each native launch to its enclosing XLA module and Thunk annotations with the full scoped instruction ID, following the [XLA annotation contract](https://github.com/openxla/xla/blob/7e92462d44a7c94eb777b30ecb7ff35c77271aab/xla/backends/gpu/runtime/annotation.cc#L267-L275). Coverage lists unmatched GPU work and module-only gaps. A compilation cache or dump filter can leave no optimized modules; the manifest records discovery counts. Dumps without per-process subfolders, and forked or unwrapped workers, keep unknown process ownership; capture workers separately when ownership matters. For a producer with a different known envelope, `--hlo-message-type` records an explicit override.

For an existing capture-matched native summary and index:

```sh
python3 -B "$PROFILE" correlate --native "$OUTPUT"/timeline.json --index source-index.json \
  --kind systems --output "$OUTPUT"/source-correspondences.json
```

Read the matched examples, native witnesses, gaps and coverage. Matches include static caller context: entry reachability, ambiguities and traversal limits. Static call paths do not prove which runtime path executed. The same name or full instruction ID can occur in another process or module, so keep the process and module scope established by the correspondence. `source --help` offers full-ID and text searches, and `source --follow-calls` follows callees. `index --help` re-indexes retained dumps. Use `--kind compute` for a matching Compute summary. You must establish that the native summary and index come from the same capture.

## Profile one kernel with Nsight Compute

Select an exact kernel name observed in Systems, in the matching name basis, and collect a small section set:

```sh
python3 -B "$PROFILE" compute --output "$OUTPUT"/compute \
  --kernel-name 'OBSERVED_EXACT_NAME' --launch-count 1 --profiler-api --set basic \
  -- python3 train.py --warmup 2 --steps 8
```

Discover supported sections and metrics with `ncu --list-sections` and `ncu --query-metrics`. Counters describe the selected replayed launch, and replay changes timing, caches and clocks. Record the replay, cache and clock settings with the counters. Adding `--hlo-descriptor-set` also attempts source correspondence. See the [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) and [kernel replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay).

## Record workload integrity

Before running a workload, or when the user asks for an integrity audit, snapshot the relevant source and configuration. Do not snapshot large datasets or unrelated directories, and keep the snapshot outside the selected paths:

```sh
python3 -B "$GUARD" record --path /absolute/workload/src \
  --path /absolute/workload/config.json --output "$OUTPUT"/integrity-before.json
# ... run the investigation ...
python3 -B "$GUARD" verify --snapshot "$OUTPUT"/integrity-before.json \
  --output "$OUTPUT"/integrity-after.json
```

The snapshot covers file contents, modes and symbolic-link entries without following link targets. `verify` exits non-zero on additions, deletions or modifications. A clean result covers the final state of the selected paths only: it does not prove that no temporary edit happened and is not a sandbox. Report any difference without restoring files automatically.

## Troubleshoot a capture

| Symptom | Likely cause | Fix |
|---|---|---|
| No report is produced | The capture range never opened: the program did not reach `cudaProfilerStart()`, the MaxText window lies outside the run, or the log shows `Failed to load library for nsys` | Check the window and options; use `--capture-range none --timeout` for a bounded whole run; fix the library path |
| Totals dominated by compilation and autotuning | The window includes the first steps | Open the window after warm-up |
| Captured span per step far exceeds the unprofiled step time | The window includes more than the declared steps, or the profiler adds heavy overhead | Check boundaries and `--steps`; compare with an unprofiled timing |
| Kernels appear as one opaque graph launch | CUDA graphs traced at graph level | Use the default `--graph node` |
| Attention looks tiny and unclassified kernels dominate | Truncated short kernel names | Classify on demangled names ([kernel names](kernel-names.md)) |
| `ERR_NVGPUCTRPERM` from Nsight Compute | Counter access is restricted | Ask an administrator; report the blocker ([counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM)) |

## Design the next experiment

Recommend the smallest change that tests the supported hypothesis, with a correctness check and a confirmation metric. For example: put the whole step under one `jit` while keeping the same logical updates, then confirm fewer GPU gaps per step and lower synchronized, unprofiled time per completed step.

Assess supplied comparisons only within their recorded inputs, precision, correctness and measurement regime. Keep capture elapsed time, summed kernel time and independent completed-work timing distinct. If correctness, completion or the matched regime is unknown, report the measured quantities without claiming an application improvement.
