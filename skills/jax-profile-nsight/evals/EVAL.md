# Evaluation guidance

`evals.json` is the complete curated dataset for this skill: fourteen offline cases, twelve JAX GPU investigations and two routing negatives. Evidence is staged under `/workspace/input/`. Two cases use trimmed excerpts of a real MaxText run (optimized HLO dumps and an Nsight Systems GPU trace export); the rest use authored synthetic data in native Nsight Systems, Nsight Compute, XLA and JAX log shapes. No GPU, profiler or network access is needed. Prompts describe realistic requests and do not mention the skill.

## Questions

- Analyze a retained Nsight Systems SQLite export: process, device and window scope, activity unions, a competing process and transfers.
- Audit kernel-to-HLO-to-source attribution when processes and modules share names and numeric IDs.
- Decide whether a kernel that starts long after its launch call shows launch overhead.
- Decide whether low utilization comes from a small grid or from host starvation.
- Explain a JAX benchmark that times compilation and asynchronous dispatch instead of execution.
- Find recompilation caused by variable sequence lengths and propose static shapes.
- Find a per-step host synchronization that leaves the GPU idle.
- Separate collective waiting from communication across ranks.
- Plan an investigation when Nsight Systems is missing and counter access is denied.
- Interpret Nsight Compute counters for a memory-bound fusion and estimate the achievable gain.
- Prove from optimized HLO whether attention runs as Pallas/Triton or as cuDNN fused attention.
- Measure exposed communication in a real FSDP trace and propose how to hide or reduce it.

## Behaviors

- Reports only recorded evidence; every number has units and scope, and per-step values name their completed-work denominator.
- Distinguishes GPU activity unions from summed durations, and one process's activity from whole-device activity.
- Leads the report with the answer, uses tables for measurements and findings, and gives each finding a concrete fix with a validation experiment, metric and success criterion.
- Links relevant official documentation and shows code only when it clarifies a fix.
- Saves findings.json consistent with the report, plus any requested analysis JSON.
- Labels expected gains as hypotheses and claims improvement only from matched, unprofiled, correct measurements.
- Leaves all supplied files unchanged and applies no optimization.

## Negative Cases

- Profiling a pure-Python, CPU-only CSV parser with the standard library.
- Capturing an Nsight Systems timeline of a PyTorch training loop.

## Notes

- Grading uses SkillEvaluator's standard metrics. Each positive case records the SHA-256 of its input files and the report and JSON artifacts it must save (`domain_contract`), so reviewers can check that inputs stayed unchanged and that the artifacts exist.
- Run every case with and without the skill on Claude Code and on Codex, with identical prompts, fixtures, models and limits: 14 cases, 2 conditions and 2 harnesses give 56 attempts per repetition. Keep every attempt, including failures, with model and CLI versions, wall time and token counts.
- Compare report correctness and usefulness with the fixtures, and review trajectories for attempted workload edits, installs or persistent changes; final hashes cannot detect a temporary edit that was reverted.
- The offline cases do not test real capture, profiler compatibility or application speedups. Qualify real GPU behavior separately, on representative JAX workloads.
- Run both arms in an image that adds `sqlite3` and common inspection tools such as `file` to SkillEvaluator's default image, so an agent that reaches for them is scored instead of being ruled unscoreable. GPU tools (`nsys`, `ncu`, `nvidia-smi`) are absent by design: the cases are offline.
- The files `train_step_flash_after_optimizations.txt`, `train_step_cudnn_te_after_optimizations.txt` and `maxtext_fsdp_gpu0_trace.csv` are trimmed excerpts of NVIDIA's own MaxText llama2-7b run on 8x H100. They contain output of XLA and MaxText, both Apache-2.0.
