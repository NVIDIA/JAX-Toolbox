#!/usr/bin/env python3
"""
Aggregate Gemma4 MaxText CUDA-graph x PDL results across multiple runs/folders.

Each run directory should contain:

  off_off.json   # cudagraph OFF / pdl OFF
  off_on.json    # cudagraph OFF / pdl ON
  on_off.json    # cudagraph ON  / pdl OFF
  on_on.json     # cudagraph ON  / pdl ON

Usage:

  python3 compare_gemma4_multi.py --dirs run1 run2 run3 run4 run5

or with a glob:

  python3 compare_gemma4_multi.py --glob "results/run_*"

The script reports mean ± sample std across runs.
% change and speedup are computed from the averaged latencies.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from pathlib import Path


CONFIGS = [
    ("off_off", "cudagraph OFF / pdl OFF"),
    ("off_on",  "cudagraph OFF / pdl ON "),
    ("on_off",  "cudagraph ON  / pdl OFF"),
    ("on_on",   "cudagraph ON  / pdl ON "),
]


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def extract_ms(d: dict) -> float:
    """
    Extract MaxText inference_microbenchmark AR-step latency.

    Expected schema:
      {
        "autoregressive": {
          "step_in_ms": ...
        }
      }

    Falls back to standalone benchmark field if present.
    """
    ar = d.get("autoregressive", {})
    if isinstance(ar, dict) and ar.get("step_in_ms") is not None:
        return float(ar["step_in_ms"])

    if d.get("decode_step_mean_ms") is not None:
        return float(d["decode_step_mean_ms"])

    raise KeyError(
        "Could not find latency field. Expected "
        "['autoregressive']['step_in_ms'] or ['decode_step_mean_ms']."
    )


def read_run_dir(run_dir: Path) -> dict[str, float]:
    """
    Return:
      {
        "off_off": latency_ms,
        "off_on": latency_ms,
        "on_off": latency_ms,
        "on_on": latency_ms,
      }
    """
    out = {}
    for key, _label in CONFIGS:
        path = run_dir / f"{key}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        out[key] = extract_ms(load_json(path))
    return out


def mean(vals: list[float]) -> float:
    return statistics.fmean(vals)


def sample_std(vals: list[float]) -> float:
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dirs", nargs="+", help="Run directories to aggregate.")
    g.add_argument("--glob", help="Glob pattern matching run directories.")
    ap.add_argument(
        "--show-runs",
        action="store_true",
        help="Print per-run latency values before aggregate table.",
    )
    args = ap.parse_args()

    if args.glob:
        run_dirs = sorted(Path(p) for p in glob.glob(args.glob))
    else:
        run_dirs = [Path(p) for p in args.dirs]

    run_dirs = [p for p in run_dirs if p.is_dir()]
    if not run_dirs:
        raise SystemExit("No valid run directories found.")

    runs: list[dict[str, float]] = []
    for d in run_dirs:
        runs.append(read_run_dir(d))

    if args.show_runs:
        print("Per-run latencies (ms)")
        print("=" * 80)
        print(f"{'run':<32}{'off_off':>12}{'off_on':>12}{'on_off':>12}{'on_on':>12}")
        print("-" * 80)
        for d, r in zip(run_dirs, runs):
            print(
                f"{str(d):<32}"
                f"{r['off_off']:>12.4f}"
                f"{r['off_on']:>12.4f}"
                f"{r['on_off']:>12.4f}"
                f"{r['on_on']:>12.4f}"
            )
        print()

    # Aggregate per config.
    vals_by_config: dict[str, list[float]] = {
        key: [r[key] for r in runs] for key, _label in CONFIGS
    }

    agg = {}
    for key, _label in CONFIGS:
        vals = vals_by_config[key]
        agg[key] = {
            "mean_ms": mean(vals),
            "std_ms": sample_std(vals),
            "min_ms": min(vals),
            "max_ms": max(vals),
            "n": len(vals),
        }

    base = agg["off_off"]["mean_ms"]

    print("Gemma4 (MaxText) AR-step latency across CUDA-graph x PDL")
    print(f"Aggregated over {len(runs)} independent run(s)")
    print("(baseline = cudagraph OFF / pdl OFF)")
    print("=" * 94)
    print(
        f"{'config':<28}"
        f"{'mean (ms)':>12}"
        f"{'std (ms)':>11}"
        f"{'min':>10}"
        f"{'max':>10}"
        f"{'Δ vs base':>13}"
        f"{'% change':>11}"
        f"{'speedup':>10}"
    )
    print("-" * 94)

    best_key = None
    best_mean = float("inf")

    for key, label in CONFIGS:
        m = agg[key]["mean_ms"]
        s = agg[key]["std_ms"]
        mn = agg[key]["min_ms"]
        mx = agg[key]["max_ms"]

        delta = base - m
        pct = delta / base * 100 if base else float("nan")
        speedup = base / m if m else float("nan")

        if m < best_mean:
            best_key = key
            best_mean = m

        baseline_tag = "  (baseline)" if key == "off_off" else ""

        print(
            f"{label:<28}"
            f"{m:>12.4f}"
            f"{s:>11.4f}"
            f"{mn:>10.4f}"
            f"{mx:>10.4f}"
            f"{delta:>+12.4f}"
            f"{pct:>+10.2f}%"
            f"{speedup:>9.3f}x"
            f"{baseline_tag}"
        )

    print("-" * 94)

    assert best_key is not None
    best_label = dict(CONFIGS)[best_key]
    best_speedup = base / best_mean
    best_pct = (base - best_mean) / base * 100

    print(
        f"BEST: {best_label} -> {best_mean:.4f} ms "
        f"({best_speedup:.3f}x vs baseline, {best_pct:+.2f}%)"
    )

    # Individual effects from aggregate means.
    print()
    print("Individual flag effects from aggregate means:")

    def effect(src: str, dst: str, name: str) -> None:
        a = agg[src]["mean_ms"]
        b = agg[dst]["mean_ms"]
        pct = (a - b) / a * 100 if a else float("nan")
        spd = a / b if b else float("nan")
        print(f"  {name:<24}: {a:.4f} -> {b:.4f} ms ({pct:+.2f}%, {spd:.3f}x)")

    effect("off_off", "on_off", "CUDA graph alone")
    effect("off_off", "off_on", "PDL alone")

    best_single = min(agg["on_off"]["mean_ms"], agg["off_on"]["mean_ms"])
    both = agg["on_on"]["mean_ms"]
    extra_pct = (best_single - both) / best_single * 100 if best_single else float("nan")
    print(
        f"  {'both vs best single':<24}: {best_single:.4f} -> {both:.4f} ms "
        f"({extra_pct:+.2f}%)  [positive = extra gain from combining]"
    )


if __name__ == "__main__":
    main()

