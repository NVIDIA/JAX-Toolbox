#!/usr/bin/env python3
"""GPU-free stand-ins used ONLY by test_launchers.py."""
import json
import os
from pathlib import Path
import subprocess
import sys

args = sys.argv[1:]
kind = "nsys" if args[0] == "profile" else "parameters" if "--input-parameters-file" in args else "inference"
with open(os.environ["AF3_TEST_LOG"], "a") as handle:
    handle.write(json.dumps({"kind": kind, "args": args,
                            "flags": os.environ.get("XLA_FLAGS", ""),
                            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
if os.environ.get("AF3_TEST_FAIL") == kind:
    sys.exit(17)

if kind == "nsys":
    output = next(x.split("=", 1)[1] for x in args if x.startswith("--output="))
    start = next(i for i in range(1, len(args)) if not args[i].startswith("--"))
    subprocess.run(args[start:], check=True)
    Path(output + ".nsys-rep").write_text("Mock report; not a real profile\n")
elif kind == "parameters":
    output = Path(args[args.index("--out-model-dir") + 1])
    output.mkdir(parents=True, exist_ok=True)
    (output / "random_weights.bin.zst").write_text("Mock parameters; not real weights\n")
else:
    output = Path(args[args.index("--output-json") + 1])
    output.parent.mkdir(parents=True, exist_ok=True)
    mean = 1.0 if "--xla_gpu_enable_pdl=false" in os.environ["XLA_FLAGS"] else 0.9
    output.write_text(json.dumps({"warm_execute_mean_s": mean, "warm_execute_std_s": 0,
                                  "warm_execute_times_s": [mean, mean],
                                  "jax_compilation_time_s": 0, "tokens_used": 2048,
                                  "warm_runs": int(args[args.index("--warm-runs") + 1])}))
    if "--profile-dir" in args:
        trace = Path(args[args.index("--profile-dir") + 1])
        trace.mkdir(parents=True, exist_ok=True)
        (trace / "mock.xplane.pb").write_text("Mock trace; not a real profile\n")
