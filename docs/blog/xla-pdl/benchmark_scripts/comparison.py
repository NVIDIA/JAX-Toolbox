"""Shared, standard-library-only comparison of native PDL benchmark JSON files.

Each directory is one independent run, with at most one result per flag arm.
The model-local compare_results.py files are identical entry points into this
module. Latencies are normalized to milliseconds, never pooled across runs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import sys


ARMS = ((False, False), (False, True), (True, False), (True, True))
PDL_PAIR = ARMS[2:]
MODEL_NAMES = {
    "alphafold": "AlphaFold 3 inference",
    "gemma": "Gemma / MaxText decode step",
    "timesfm": "TimesFM forecast step",
}
COMMON_METADATA = (
    "device_kind",
    "platform",
    "device_platform",
    "jax_version",
    "jaxlib_version",
    "gpu_count",
    "device_count",
    "random_weights",
)
MODEL_METADATA = {
    "alphafold": (
        "tokens_used",
        "num_recycles",
        "num_diffusion_samples",
        "flash_attention_implementation",
        "seed_used_for_benchmark",
    ),
    "gemma": (
        "autoregressive.global_batch_size",
        "sizes.model_size_in_gb",
        "sizes.cache_size_in_gb",
        "sizes.model_params_in_billions",
        "model_name",
        "per_device_batch_size",
        "max_prefill_predict_length",
        "max_target_length",
        "ici_tensor_parallelism",
        "ici_fsdp_parallelism",
        "weight_dtype",
        "attention",
        "scan_layers",
    ),
    "timesfm": (
        "batch_size",
        "context_len",
        "horizon_len",
        "num_ar_steps",
        "dtype",
        "level",
        "aot_compiled",
        "timesfm_version",
    ),
}


@dataclass
class Result:
    path: Path
    model: str
    mean_ms: float
    std_ms: float | None
    samples_ms: list[float]
    data: dict


def nested(data: dict, key: str):
    value = data
    for part in key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def number(value, field: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{field} must be a finite number") from None
    if not math.isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        raise ValueError(
            f"{field} must be finite and {'nonnegative' if allow_zero else 'positive'}"
        )
    return result


def classify(name: str) -> tuple[bool, bool] | None:
    """Recognize all three launchers' filenames/labels, including AF3's dlp typo."""
    name = Path(name).stem.lower()
    short = re.fullmatch(r"(off|on)_(off|on)", name)
    if short:
        return tuple(value == "on" for value in short.groups())
    cg = re.search(r"(?:^|_)(?:cg|cudagraph)_(on|off)(?:_|$)", name)
    pdl = re.search(r"(?:^|_)(?:pdl|dlp)_(on|off)(?:_|$)", name)
    if cg and pdl:
        return cg[1] == "on", pdl[1] == "on"
    return None


def label(arm: tuple[bool, bool]) -> str:
    cg, pdl = ("ON" if enabled else "OFF" for enabled in arm)
    return f"cudagraph {cg} / pdl {pdl}"


def check_unprofiled(path: Path, data: dict) -> None:
    profile_path = any(
        part.lower() in {"profile", "profiles", "nsys", "xprof"}
        or part.lower().startswith(("prof_", "profile_", "trace_", "nsys_", "xprof_"))
        for part in path.resolve().parts
    )
    adjacent_report = any(
        path.with_suffix(suffix).exists() for suffix in (".nsys-rep", ".sqlite")
    )
    if (
        data.get("profiled")
        or data.get("profile_dir")
        or profile_path
        or adjacent_report
    ):
        raise ValueError(
            f"{path}: appears to be profiled data; use unprofiled benchmark JSON files"
        )


def check_flags(path: Path, data: dict, arm: tuple[bool, bool]) -> None:
    """Check explicit flag values only; do not assume version-dependent defaults."""
    raw_flags = data.get("xla_flags") or ""
    if not isinstance(raw_flags, str):
        raise ValueError(f"{path}: xla_flags must be a string")
    tokens = shlex.split(raw_flags)
    flags = {}
    for index, token in enumerate(tokens):
        if "=" in token:
            key, value = token.split("=", 1)
            flags[key] = value
        elif (
            token.startswith("--")
            and index + 1 < len(tokens)
            and not tokens[index + 1].startswith("--")
        ):
            flags[token] = tokens[index + 1]
    master = flags.get("--xla_gpu_enable_pdl")
    if master is not None and master.lower() in {"true", "false", "1", "0"}:
        if (master.lower() in {"true", "1"}) != arm[1]:
            raise ValueError(f"{path}: PDL filename/label contradicts xla_flags")
    launch = flags.get("--xla_gpu_enable_pdl_launch", "").lower()
    if arm[1] and launch in {"false", "0"}:
        raise ValueError(
            f"{path}: PDL ON arm explicitly disables PDL launch instructions"
        )
    command_buffer = flags.get("--xla_gpu_enable_command_buffer")
    if command_buffer is not None and bool(command_buffer) != arm[0]:
        raise ValueError(f"{path}: CUDA-graph filename/label contradicts xla_flags")


def load_result(path: Path, data: dict, arm: tuple[bool, bool]) -> Result:
    check_unprofiled(path, data)
    check_flags(path, data, arm)
    # Native means remain authoritative; samples are diagnostics, not a way to
    # reweight independent runs or to invent per-request timings for MaxText.
    if "warm_execute_mean_s" in data or "compile_free_inference_time_s" in data:
        model, scale = "alphafold", 1000.0
        field = (
            "warm_execute_mean_s"
            if "warm_execute_mean_s" in data
            else "compile_free_inference_time_s"
        )
        std, samples = (
            data.get("warm_execute_std_s"),
            data.get("warm_execute_times_s", []),
        )
    elif (
        nested(data, "autoregressive.step_in_ms") is not None
        or "decode_step_mean_ms" in data
    ):
        model, scale = "gemma", 1.0
        field = (
            "autoregressive.step_in_ms"
            if nested(data, "autoregressive.step_in_ms") is not None
            else "decode_step_mean_ms"
        )
        std, samples = None, []
    elif "mean_ms" in data:
        model, scale = "timesfm", 1.0
        field = "mean_ms"
        std, samples = data.get("std_ms"), data.get("samples_ms", [])
    else:
        raise ValueError(
            f"{path}: unsupported result schema (no recognized model latency field)"
        )
    if not isinstance(samples, list):
        raise ValueError(f"{path}: per-iteration samples must be a list")
    try:
        mean = number(nested(data, field), field) * scale
        std_ms = (
            number(std, "within-run std", allow_zero=True) * scale
            if std is not None
            else None
        )
        samples_ms = [number(value, "sample") * scale for value in samples]
        if not all(math.isfinite(value) for value in [mean, *samples_ms]) or (
            std_ms is not None and not math.isfinite(std_ms)
        ):
            raise ValueError("latency overflows after conversion to milliseconds")
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return Result(path, model, mean, std_ms, samples_ms, data)


def read_run(paths: list[Path], required: tuple, *, explicit: bool) -> dict:
    results = {}
    for path in paths:
        # Unrelated JSON files in a directory (e.g. configuration manifests)
        # are not inputs. Explicit files may instead carry a recognized label.
        arm = classify(path.name)
        if arm is None and not explicit:
            continue
        if arm is not None and arm not in required:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}: cannot read result JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{path}: result JSON must be an object")
        data_arm = classify(str(data.get("label", "")))
        if arm is not None and data_arm is not None and data_arm != arm:
            raise ValueError(f"{path}: filename and label identify different arms")
        arm = arm if arm is not None else data_arm
        if arm is None:
            raise ValueError(
                f"{path}: cannot identify CUDA-graph/PDL arm from filename or label"
            )
        if arm not in required:
            continue
        if arm in results:
            raise ValueError(
                f"Duplicate {label(arm)} results: {results[arm].path} and {path}; use one run per directory"
            )
        results[arm] = load_result(path, data, arm)
    missing = [label(arm) for arm in required if arm not in results]
    if missing:
        raise ValueError(
            "Missing required arm(s): "
            + ", ".join(missing)
            + ". Use a complete graphs-ON PDL pair (or all four arms for --matrix)."
        )
    return results


def validate_runs(runs: list[tuple[str, dict]]) -> tuple[str, list[str]]:
    results = [result for _, run in runs for result in run.values()]
    if len({result.path.resolve() for result in results}) != len(results):
        raise ValueError(
            "Duplicate result file across arms or runs (including symlink aliases)"
        )
    models = {result.model for result in results}
    if len(models) != 1:
        raise ValueError("Cannot compare different model schemas in one report")
    model = results[0].model
    metadata = []
    for key in (*COMMON_METADATA, *MODEL_METADATA[model]):
        values = [nested(result.data, key) for result in results]
        if all(value is None for value in values):
            continue
        for result, value in zip(results[1:], values[1:]):
            if value != values[0]:
                raise ValueError(
                    f"Metadata mismatch for {key}: {results[0].path} has {values[0]!r}, {result.path} has {value!r}. Compare matching experiments."
                )
        metadata.append(f"  {key}: {values[0]}")
    return model, metadata


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def distribution(result: Result) -> str:
    """Keep within-run sample statistics separate from across-run variability."""
    if result.samples_ms:
        samples = sorted(result.samples_ms)
        # Linear interpolation matches the TimesFM driver.
        position = 0.9 * (len(samples) - 1)
        low = int(position)
        p90 = samples[low] + (
            samples[min(low + 1, len(samples) - 1)] - samples[low]
        ) * (position - low)
        return (
            f"samples={len(samples)}, within-run std={fmt(result.std_ms)} ms, "
            f"p50={statistics.median(samples):.4f} ms, p90={p90:.4f} ms, "
            f"min/max={samples[0]:.4f}/{samples[-1]:.4f} ms"
        )
    return f"within-run std={fmt(result.std_ms)} ms; no per-iteration samples available"


def render(
    runs: list[tuple[str, dict]],
    model: str,
    metadata: list[str],
    *,
    matrix: bool,
    show_runs: bool,
) -> str:
    lines = [
        f"{MODEL_NAMES[model]}: PDL marginal effect with CUDA graphs ON",
        "Baseline = cudagraph ON / pdl OFF; positive reduction means PDL ON is faster.",
        f"Independent run pairs: {len(runs)}. Each run's native mean receives equal weight.",
        "",
    ]
    required = ARMS if matrix else PDL_PAIR
    values = {arm: [run[arm].mean_ms for _, run in runs] for arm in required}
    means = {arm: statistics.fmean(latencies) for arm, latencies in values.items()}

    def table(arms, baseline):
        lines.append(
            f"{'config':<28} {'mean (ms)':>12} {'run std (ms)':>13} {'saved (ms)':>12} {'reduction':>11} {'speedup':>9}"
        )
        base = means[baseline]
        for arm in arms:
            mean = means[arm]
            std = statistics.stdev(values[arm]) if len(runs) > 1 else None
            lines.append(
                f"{label(arm):<28} {mean:>12.4f} {fmt(std):>13} {base - mean:>+12.4f} {(base - mean) / base * 100:>+10.2f}% {base / mean:>8.3f}x"
            )

    table(PDL_PAIR, PDL_PAIR[0])
    off, on = (means[arm] for arm in PDL_PAIR)
    lines += [
        f"PDL marginal gain with CUDA graphs ON: {off - on:+.4f} ms ({100 * (off - on) / off:+.2f}%, {off / on:.3f}x)",
        "",
        "Per-run pairs (ms; these are process means, not individual samples):",
    ]
    for name, run in runs:
        off, on = (run[arm].mean_ms for arm in PDL_PAIR)
        lines.append(
            f"  {name}: {off:.4f} -> {on:.4f} ms; saved {off - on:+.4f} ms ({100 * (off - on) / off:+.2f}%)"
        )
    if matrix:
        lines += [
            "",
            "Secondary: full CUDA-graph x PDL matrix (baseline = both OFF).",
            "These reductions include CUDA-graph effects; they are NOT PDL's marginal gain.",
        ]
        table(ARMS, ARMS[0])
    lines += [
        "",
        "run std = sample standard deviation of independent run means; n/a for one run.",
        "Aggregate reduction uses the ratio of mean latencies, not the mean of per-run percentages.",
        "No samples are pooled; a positive delta alone is not evidence of statistical significance.",
    ]
    if model == "gemma":
        lines.append(
            "MaxText reports a synchronized-loop average, not individually synchronized request latencies."
        )
    if model == "timesfm" and runs[0][1][PDL_PAIR[0]].data.get("num_ar_steps") == 0:
        lines.append(
            "NOTE: num_ar_steps=0 (prefill only); horizon >128 is needed to exercise the AR loop."
        )
    lines += [
        "",
        "Available matching metadata:",
        *(metadata or ["  No consistency metadata recorded."]),
        "Only recorded metadata can be checked. Verify unrecorded hardware, software, shapes, weights,",
        "TP and common XLA/autotuning settings manually. Unmarked/relocated profiled JSON may be undetectable.",
    ]
    if show_runs or len(runs) == 1:
        lines += [
            "",
            "Source files and within-run diagnostics (not across-run uncertainty):",
        ]
        for name, run in runs:
            for arm in required:
                result = run[arm]
                lines += [
                    f"  {name}, {label(arm)}: {result.path}",
                    f"    {distribution(result)}",
                ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare PDL OFF/ON with CUDA graphs ON for Gemma, TimesFM or AlphaFold; auto-detect native JSON schemas."
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Compatibility form: explicit JSON files for ONE run; order does not set the baseline.",
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--dirs",
        "--dir",
        nargs="+",
        type=Path,
        help="One or more run directories (non-recursive); --dir is a compatibility alias.",
    )
    inputs.add_argument(
        "--glob", help="Quoted glob matching run directories (compatibility option)."
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Also show all four arms versus both OFF; requires a full matrix in every directory.",
    )
    parser.add_argument(
        "--show-runs",
        action="store_true",
        help="Show each source file and its within-run diagnostics (automatic for one run).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Also save the plain-text report; create parents, refuse to overwrite an existing file.",
    )
    args = parser.parse_args(argv)
    if (
        bool(args.files) + bool(args.dirs is not None) + bool(args.glob is not None)
        != 1
    ):
        parser.error(
            "Choose exactly one input form: --dirs DIR [DIR ...], --glob PATTERN, or JSON files"
        )
    try:
        required = ARMS if args.matrix else PDL_PAIR
        if args.files:
            if len({path.resolve() for path in args.files}) != len(args.files):
                raise ValueError("Duplicate input file")
            runs = [("explicit files", read_run(args.files, required, explicit=True))]
        else:
            directories = (
                args.dirs
                if args.dirs is not None
                else [Path(path) for path in sorted(glob.glob(args.glob))]
            )
            if not directories:
                raise ValueError("No run directories matched")
            if len({path.resolve() for path in directories}) != len(directories):
                raise ValueError(
                    "Duplicate run directory (would count the same experiment twice)"
                )
            runs = []
            for directory in directories:
                if not directory.is_dir():
                    raise ValueError(f"Not a run directory: {directory}")
                try:
                    runs.append(
                        (
                            str(directory),
                            read_run(
                                sorted(directory.glob("*.json")),
                                required,
                                explicit=False,
                            ),
                        )
                    )
                except ValueError as exc:
                    raise ValueError(f"{directory}: {exc}") from exc
        model, metadata = validate_runs(runs)
        report = render(
            runs, model, metadata, matrix=args.matrix, show_runs=args.show_runs
        )
        if args.output:
            if args.output.suffix.lower() == ".json":
                raise ValueError(
                    "--output is a plain-text report; use a .txt or .md filename, not .json"
                )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(report)
        print(report, end="")
        return 0
    except (OSError, ValueError) as exc:
        print(f"[compare] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
