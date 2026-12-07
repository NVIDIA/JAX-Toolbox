"""
Compare AlphaFold 3 benchmark summary JSONs for the PDL marginal effect.

Expected files, for example:

  /opt/results/
    cudagraph_on_dlp_off_2048_token.json
    cudagraph_on_dlp_on_2048_token.json

Usage:

  python3 compare_results.py --dir /opt/results

or explicitly:

  python3 compare_results.py \
    /opt/results/cudagraph_on_dlp_off_2048_token.json \
    /opt/results/cudagraph_on_dlp_on_2048_token.json

The baseline is:
  cudagraph ON / pdl OFF

The compared arm is:
  cudagraph ON / pdl ON

All deltas are positive when PDL ON is faster.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from pathlib import Path


def load(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def latency_s(d: dict) -> float:
    """AF3 benchmark latency in seconds."""
    if "warm_execute_mean_s" in d:
        return float(d["warm_execute_mean_s"])
    if "compile_free_inference_time_s" in d:
        return float(d["compile_free_inference_time_s"])
    raise KeyError("Could not find warm_execute_mean_s / compile_free_inference_time_s")


def std_s(d: dict) -> float:
    """AF3 benchmark std in seconds."""
    return float(d.get("warm_execute_std_s", 0.0) or 0.0)


def classify(path: str | Path) -> tuple[bool, bool]:
    """
    Classify filename into (cudagraph_on, pdl_on).

    Accepts both 'dlp' and 'pdl' spellings.
    Example:
      cudagraph_on_dlp_off_2048_token.json -> (True, False)
      cudagraph_on_dlp_on_2048_token.json  -> (True, True)
    """
    name = os.path.basename(str(path)).lower()

    if "cudagraph_on" in name:
        cg_on = True
    elif "cudagraph_off" in name:
        cg_on = False
    else:
        raise ValueError(f"Cannot classify cudagraph state from {path}")

    if "dlp_on" in name or "pdl_on" in name:
        pdl_on = True
    elif "dlp_off" in name or "pdl_off" in name:
        pdl_on = False
    else:
        raise ValueError(f"Cannot classify pdl/dlp state from {path}")

    return cg_on, pdl_on


def resolve_inputs(args) -> dict[tuple[bool, bool], Path]:
    """
    Return dict:
      (cudagraph_on, pdl_on) -> path
    """
    if args.dir:
        files = sorted(glob.glob(os.path.join(args.dir, "*.json")))
    else:
        files = args.files

    if not files:
        raise SystemExit("No JSON files provided/found.")

    out: dict[tuple[bool, bool], Path] = {}
    for f in files:
        try:
            key = classify(f)
        except ValueError:
            continue
        out[key] = Path(f)

    return out


def print_single_pair(off_path: Path, on_path: Path) -> None:
    off = load(off_path)
    on = load(on_path)

    off_mean = latency_s(off)
    on_mean = latency_s(on)
    off_std = std_s(off)
    on_std = std_s(on)

    delta_ms = (off_mean - on_mean) * 1e3
    pct = (off_mean - on_mean) / off_mean * 100 if off_mean else float("nan")
    speedup = off_mean / on_mean if on_mean else float("nan")

    print("AlphaFold 3 latency: PDL marginal effect with CUDA graphs ON")
    print("(baseline = cudagraph ON / pdl OFF)")
    print("=" * 82)
    print(f"{'config':<30}{'mean (ms)':>14}{'std (ms)':>12}{'Δ vs base':>14}{'% change':>12}{'speedup':>10}")
    print("-" * 82)
    print(
        f"{'cudagraph ON / pdl OFF':<30}"
        f"{off_mean * 1e3:>14.3f}"
        f"{off_std * 1e3:>12.3f}"
        f"{0.0:>+13.3f}"
        f"{0.0:>+11.2f}%"
        f"{1.0:>9.3f}x  (baseline)"
    )
    print(
        f"{'cudagraph ON / pdl ON':<30}"
        f"{on_mean * 1e3:>14.3f}"
        f"{on_std * 1e3:>12.3f}"
        f"{delta_ms:>+13.3f}"
        f"{pct:>+11.2f}%"
        f"{speedup:>9.3f}x"
    )
    print("-" * 82)
    print(
        f"PDL marginal gain with CUDA graphs ON: "
        f"{delta_ms:+.3f} ms ({pct:+.2f}%, {speedup:.3f}x)"
    )

    print()
    print("Run metadata / sanity checks")
    print("-" * 82)
    print(f"off file:               {off_path}")
    print(f"on  file:               {on_path}")
    print(f"tokens_used:            {off.get('tokens_used')} / {on.get('tokens_used')}")
    print(f"warm_runs:              {off.get('warm_runs')} / {on.get('warm_runs')}")
    print(f"num_recycles:           {off.get('num_recycles')} / {on.get('num_recycles')}")
    print(f"num_diffusion_samples:  {off.get('num_diffusion_samples')} / {on.get('num_diffusion_samples')}")
    print(f"flash attention:        {off.get('flash_attention_implementation')} / {on.get('flash_attention_implementation')}")
    print(f"compile time (s):       {off.get('jax_compilation_time_s'):.3f} / {on.get('jax_compilation_time_s'):.3f}")

    off_tflops = off.get("xla_estimated_tflops_per_s")
    on_tflops = on.get("xla_estimated_tflops_per_s")
    print(f"est TFLOP/s:            {off_tflops} / {on_tflops}")

    # Optional: print per-run samples if present.
    if "warm_execute_times_s" in off and "warm_execute_times_s" in on:
        off_samples_ms = [x * 1e3 for x in off["warm_execute_times_s"]]
        on_samples_ms = [x * 1e3 for x in on["warm_execute_times_s"]]
        print()
        print("Per-iteration samples")
        print("-" * 82)
        print(
            f"off samples: mean={statistics.fmean(off_samples_ms):.3f} ms, "
            f"min={min(off_samples_ms):.3f}, max={max(off_samples_ms):.3f}, "
            f"n={len(off_samples_ms)}"
        )
        print(
            f"on  samples: mean={statistics.fmean(on_samples_ms):.3f} ms, "
            f"min={min(on_samples_ms):.3f}, max={max(on_samples_ms):.3f}, "
            f"n={len(on_samples_ms)}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="JSON files to compare.")
    ap.add_argument("--dir", help="Directory containing AlphaFold JSON files.")
    args = ap.parse_args()

    table = resolve_inputs(args)

    baseline_key = (True, False)  # cudagraph ON, pdl OFF
    pdl_on_key = (True, True)     # cudagraph ON, pdl ON

    if baseline_key not in table:
        raise SystemExit(
            "Missing baseline file: cudagraph ON / pdl OFF "
            "(expected filename containing cudagraph_on and dlp_off/pdl_off)."
        )
    if pdl_on_key not in table:
        raise SystemExit(
            "Missing comparison file: cudagraph ON / pdl ON "
            "(expected filename containing cudagraph_on and dlp_on/pdl_on)."
        )

    print_single_pair(table[baseline_key], table[pdl_on_key])


if __name__ == "__main__":
    main()

