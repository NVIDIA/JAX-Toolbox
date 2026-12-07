#!/usr/bin/env python3
"""Compare TimesFM benchmark JSON results.

Reads two or more summaries written by bench_timesfm.py --output-json and
prints a latency table. The FIRST file is the baseline (conventionally the
"OFF" arm), so deltas read as "what turning the flags on bought us".

Usage:
    python3 compare_timesfm.py results/off.json results/on.json
    python3 compare_timesfm.py results/cg_off_pdl_off.json results/cg_off_pdl_on.json \
                               results/cg_on_pdl_off.json results/cg_on_pdl_on.json
"""

from __future__ import annotations

import argparse
import json
import sys


def load(path: str) -> dict:
  try:
    with open(path) as fh:
      return json.load(fh)
  except FileNotFoundError:
    print(f"[compare] FATAL: missing result file '{path}'. Did that arm fail?",
          file=sys.stderr)
    raise SystemExit(2)
  except json.JSONDecodeError as exc:
    print(f"[compare] FATAL: '{path}' is not valid JSON ({exc}). "
          "The arm probably crashed mid-write.", file=sys.stderr)
    raise SystemExit(2)


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("results", nargs="+", help="JSON files; first is the baseline.")
  args = ap.parse_args()

  runs = [load(p) for p in args.results]
  names = [r.get("label") or p for r, p in zip(runs, args.results)]

  # ---- consistency guard: an A/B across different shapes is meaningless ----
  keys = ("batch_size", "context_len", "horizon_len", "dtype", "level", "iters")
  base_sig = {k: runs[0].get(k) for k in keys}
  for name, r in zip(names[1:], runs[1:]):
    diff = {k: (base_sig[k], r.get(k)) for k in keys if r.get(k) != base_sig[k]}
    if diff:
      print(f"[compare] WARNING: '{name}' differs from baseline in {diff}. "
            "Latency numbers are NOT comparable.", file=sys.stderr)

  r0 = runs[0]
  print()
  print("=" * 96)
  print("TimesFM 2.5 (Flax) forecast-step latency -- CUDA graphs / PDL A/B")
  print("=" * 96)
  print(f"  shape        : batch={r0.get('batch_size')} context={r0.get('context_len')} "
        f"horizon={r0.get('horizon_len')} (AR steps={r0.get('num_ar_steps')})")
  print(f"  dtype/level  : {r0.get('dtype')} / {r0.get('level')}"
        f"{'  [AOT]' if r0.get('aot_compiled') else ''}")
  print(f"  iters        : {r0.get('iters')}  (warmup {r0.get('warmup')}, discarded)")
  print(f"  device       : {r0.get('device_kind')} ({r0.get('platform')})")
  print(f"  jax/timesfm  : {r0.get('jax_version')} / {r0.get('timesfm_version')}")
  if r0.get("num_ar_steps") == 0:
    print("  NOTE         : 0 autoregressive steps -- prefill only. Raise horizon "
          "above 128 to\n                 exercise the launch-bound AR loop.")
  print("-" * 96)

  header = (f"{'arm':<18}{'mean ms':>10}{'std':>8}{'p50':>9}{'p90':>9}"
            f"{'d ms':>9}{'% red':>8}{'speedup':>9}{'fcst/s':>10}")
  print(header)
  print("-" * 96)

  base = r0.get("mean_ms")
  for name, r in zip(names, runs):
    mean = r.get("mean_ms")
    if mean is None:
      print(f"{name:<18}{'n/a':>10}")
      continue
    if r is r0:
      d_str, pct_str, sp_str = "--", "--", "--"
    else:
      delta = base - mean
      d_str = f"{delta:+.3f}"
      pct_str = f"{100.0 * delta / base:+.2f}" if base else "n/a"
      sp_str = f"{base / mean:.4f}x" if mean else "n/a"
    print(f"{name:<18}{mean:>10.3f}{r.get('std_ms', 0.0):>8.3f}"
          f"{r.get('p50_ms', float('nan')):>9.3f}{r.get('p90_ms', float('nan')):>9.3f}"
          f"{d_str:>9}{pct_str:>8}{sp_str:>9}"
          f"{r.get('throughput_forecasts_per_s') or float('nan'):>10.1f}")

  print("-" * 96)
  for name, r in zip(names, runs):
    print(f"  {name:<16} compile {r.get('compile_s', float('nan')):>7.2f}s   "
          f"XLA_FLAGS: {r.get('xla_flags') or '<defaults>'}")
  print("-" * 96)

  # ---- is the delta even distinguishable from noise? ----
  if len(runs) >= 2 and base:
    for name, r in zip(names[1:], runs[1:]):
      mean, std = r.get("mean_ms"), r.get("std_ms", 0.0)
      if mean is None:
        continue
      delta = abs(base - mean)
      noise = max(r0.get("std_ms", 0.0), std)
      if delta < noise:
        print(f"  [!] '{name}': |delta|={delta:.3f} ms is smaller than the run "
              f"std ({noise:.3f} ms).\n"
              f"      Not distinguishable from noise. Pin GPU clocks "
              f"(nvidia-smi -lgc <max>), raise --iters,\n"
              f"      and repeat the arms before drawing a conclusion.")
  print("=" * 96)
  print()
  return 0


if __name__ == "__main__":
  sys.exit(main())
