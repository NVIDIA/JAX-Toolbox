# Reporting

report.md is the only file you write by hand. `profile.py check-report` reads it and builds findings.json from it, so the two always agree: with `--emit` it prints findings.json for a shell redirect (`> "$OUTPUT"/findings.json`) and its result on stderr; without it, it writes findings.json beside the report. The report shape is in SKILL.md; this page lists what the checker reads and the rules behind a useful report.

## What check-report reads

| Report part | Required | In findings.json |
|---|---|---|
| `# <workload>: <answer>` title | Yes | `title` |
| `**Status:** complete`, `inconclusive` or `blocked` | Yes | `status` |
| Text between the status line and the first `##` heading | Yes | `summary` |
| `## Findings` with one `### F1. <title>` subsection per finding, holding `**Priority:**`, `**Confidence:**`, `**Problem.**`, `**Fix.**` and `**Validation.**` parts (labels with a colon or a period both work) | Unless blocked | `findings`: `title`, `priority`, `confidence`, `problem`, `fix` (code blocks kept), `validation`, `evidence` (the measurement IDs the subsection cites) and `documentation` (its https links, Markdown or bare) |
| `## Measurements` table with ID, Measurement, Value, Scope and Source columns (a Unit column is optional) | Unless blocked | `measurements`, with the value text plus a parsed number and unit when the value is one number; a leading "about" or "~" and a trailing note in parentheses are allowed |
| `## Setup` table with Item and Value columns | Recommended | `setup` |
| `## Not established` bullets | When the status is not complete | `limitations` |
| `## Next steps` bullets or paragraphs | When blocked | `next_steps` |

IDs are `M1`, `M2`, ... and `F1`, `F2`, ... Priority and confidence are `high`, `medium` or `low`. External links must use https, and local links must point to existing files. A findings table with ID, Priority, Confidence, Finding, Fix and Validation columns is also accepted. The checker prints JSON with `valid`, `errors`, `written` (the file findings.json went to), `counts` and, when the output directory holds `inputs.json` from `triage`, `inputs` with `unchanged` true or false. When the check passes and findings.json is written, `next` says that the report and findings.json are final: reply then, without reopening or rechecking them. It exits 1 without writing findings.json when there is an error. It has no style warnings, and it does not judge whether the diagnosis is right.

## Rules for a useful report

- **Answer first.** The opening sentences give the main limit, its measured size, the first change and the expected effect, labeled as a hypothesis.
- **Explain, then prescribe.** Each Problem paragraph says what happens and why it costs time; each Fix names the exact change; each Validation names the experiment that tests the cause, its metric with an expected value or threshold, and a correctness check (outputs or loss within a stated tolerance). Confirm any gain in a matched, unprofiled run.
- **State each number once in the table, and quote it where it matters.** The Measurements table holds every number, one value per row, at the precision the evidence supports. Findings quote the key numbers with their IDs, "2.1 ms idle per step (M1)", rather than bare IDs. List only measurements that the report uses.
- **Scope every measurement**: process, device, window and completed-step denominator.
- **Separate observation from explanation.** Use "measured" only for values from the evidence; use "likely" or "would confirm" for hypotheses, and keep open alternatives visible.
- **Link official documentation** relevant to each fix: JAX, OpenXLA, CUDA, Nsight or NCCL pages. Do not invent URLs.
- **Add a finding only when it changes what the developer should do.** At most three; mention minor observations in Not established.
- **Write for the developer.** Plain sentences, no internal shorthand; code only when it makes a fix unambiguous: a few lines with the workload's real names and file:line.

For a **blocked** report, keep the title, status, answer, Setup and Not established, and add `## Next steps` with the exact capture plan: plain `nsys` or `ncu` commands that work without this skill, a warmed window, the step count and the metric that will decide the question. For an **inconclusive** report, name the measurement that would decide between the remaining explanations.
