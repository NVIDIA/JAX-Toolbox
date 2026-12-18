# Interpreting GPU evidence

Use the facts returned by the helpers to answer the user's question. Collect more evidence only to resolve a specific open alternative. The experiments below are proposals for the report; leave them unapplied.

## Before explaining an observation

| Observation | Establish first | Experiment and confirmation |
|---|---|---|
| Repeated GPU gaps | All relevant engines and streams, completed work, correlated launch-thread activity and dependencies | Test a larger dispatch region; confirm fewer exposed gaps and lower completed-step time |
| Selected-process gaps while the device stays busy | Other processes' kernels and transfers, waits and dependencies in the same window | Control the competing work or transfer schedule, one factor at a time; confirm lower completed-step time with valid outputs |
| Continuous small kernels | Grid size and waves for this GPU, ready work, the launch's scheduler and resource evidence | Test useful batching or partitioning; confirm lower application time with the same work |
| Expensive arithmetic kernel | Instructions and backend actually used, operand and accumulation precision, layout, exposed contribution | Test equivalent reduced work or an eligible backend; confirm valid outputs and application benefit |
| High memory throughput | Active memory level, actual traffic, reuse and useful bytes | Reduce demonstrated excess traffic; confirm lower traffic and elapsed time |
| Low compute and memory throughput | Dependency latency, grid underfill, residency and issue eligibility | Choose the missing discriminator before tuning; judge duration, not occupancy alone |
| Long copy or collective | Direction and bytes, dependencies, required layout, overlap, peer arrival | Reduce exposed movement or waiting; confirm correct placement or sharding and application improvement |

## Time accounting

- `timeline.json` separates GPU activity unions from summed kernel durations. Nested or overlapping events cannot be added into a wall-time breakdown.
- Normalize counts, durations and busy time by completed logical work before comparing windows. Fewer captured steps do not mean faster steps.
- `totals.per_step` gives means over the declared steps. Individual step attribution needs recorded step boundaries; dividing a window into equal slices does not create them.
- Clip each event to the selected window before computing its union; a clipped union cannot exceed the window.
- Selected-process inactivity and all-process device inactivity answer different questions. Keep both when other processes are recorded.
- Keep four quantities distinct: capture elapsed time, GPU busy union, summed kernel duration and the independent unprofiled benchmark.

## Host activity and launches

- Kernel counts are not host dispatch counts. Short kernels alone do not show dispatch starvation; use GPU idle intervals together with correlated host activity.
- Subtracting GPU busy time from a window does not measure CPU dispatch overhead.
- A kernel starting after its launch call returned fits several queue states. The analyzer records prior GPU activity and launch-to-start distributions; queue state itself is not observed.
- OS waits and API intervals can include blocked time. CPU sample counts do not measure Python time. An unattributed host interval stays unattributed.
- Summed kernel time ranks recorded cost; dependency evidence decides which cost delays completion.

## Hardware counters

Nsight Compute metrics describe the selected launch, GPU and replay context. Inspect the contributing pipelines and memory levels: a top-level utilization figure does not establish Tensor Core use, DRAM saturation or a cause. Logical bytes divided by time is effective bandwidth, not measured DRAM traffic. Preserve precision and numerical semantics when proposing changes. Discover supported sections and metrics with `ncu --list-sections` and `ncu --query-metrics`. See the [Nsight Compute triage guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html).

## Source correspondence

`source-correspondences.json` keeps native row witnesses, process, module and instruction identities, source metadata, coverage and qualified match status. Under the supported [XLA annotation contract](https://github.com/openxla/xla/blob/7e92462d44a7c94eb777b30ecb7ff35c77271aab/xla/backends/gpu/runtime/annotation.cc#L267-L275), module annotations carry the module unique ID as `program_id`, and [Thunk annotations](https://github.com/openxla/xla/blob/7e92462d44a7c94eb777b30ecb7ff35c77271aab/xla/backends/gpu/runtime/annotation.cc#L540-L566) carry the full instruction unique ID. The helper matches these identities within process and module scope, established dump ownership and the launch's enclosing same-thread ranges. Equal numbers outside this chain add no evidence. Capture binding, the reference contract, the producer build and the executable binary are separate facts; report the ones not established.

CUDA graph replay can omit instruction ranges. Module-only context, ambiguous nesting or processes and incomplete exports stay unresolved; capture again only when closing the gap changes the action. A fusion can contain several operations: the index keeps the graph and attributes but does not split measured time between operations. Source stacks describe where an operation was traced, not proof that a measured iteration executed that frame.

## Supplied comparisons

Improvement needs complete-output checks and repeated, unprofiled measurements of completed work against a correct reference. Keep original faults visible. Preserve the requested inputs, counts, precision, state updates and overlap. Keep changes in grouping, warm-up, runners or compiler choices as separate regimes, and label primary pairs and exploratory samples. Small samples support limited claims, and a coefficient of variation is not a confidence interval. Collect more samples only when they could change the decision.
