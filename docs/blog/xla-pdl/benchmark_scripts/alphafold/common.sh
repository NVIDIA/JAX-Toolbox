#!/usr/bin/env bash
# Shared paths, validation, and flag handling for the numbered AF3 steps.
# Source this file; model execution stays in the individual step launchers.

AF3_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
INPUT_DIR="${INPUT_DIR:-/opt/alphafold_input_data/input_sequences}"
INPUT_JSON="${INPUT_JSON:-$INPUT_DIR/bench_L02048.json}"
MODEL_DIR="${MODEL_DIR:-/opt/alphafold/model}"
WARM_RUNS="${WARM_RUNS:-15}"

af3_die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

af3_require_file() {
  [[ -f "$1" ]] || af3_die "Missing file: $1. Keep the full JAX-Toolbox checkout available so its relative symlinks resolve."
}

af3_require_new() {
  local path
  for path in "$@"; do
    [[ ! -e "$path" && ! -L "$path" ]] || af3_die "Refusing to overwrite $path; choose a new output directory."
  done
}

af3_positive_integer() {
  [[ "$2" =~ ^[1-9][0-9]*$ ]] || af3_die "$1 must be a positive integer (got '$2')."
}

af3_validate_run() {
  command -v "$PYTHON" >/dev/null || af3_die "Python interpreter not found: $PYTHON"
  af3_require_file "$BENCH"
  af3_require_file "$INPUT_JSON"
  [[ -d "$MODEL_DIR" ]] || af3_die "Model directory not found: $MODEL_DIR. Run input preparation first."
  af3_positive_integer WARM_RUNS "$WARM_RUNS"
  export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
  [[ "$CUDA_VISIBLE_DEVICES" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]] || af3_die "AF3 expects one visible GPU."
}

af3_flags() {
  # Use Python's standard library only, before importing JAX. Preserve common
  # settings, replace PDL/LHS overrides, and reject disabled command buffers.
  "$PYTHON" - "$1" <<'PY'
import json
import os
import shlex
import sys

state = sys.argv[1]
if state not in ("off", "on"):
    raise SystemExit("PDL arm must be off or on")
try:
    tokens = shlex.split(os.environ.get("XLA_FLAGS", ""))
    tokens += shlex.split(os.environ.get("XLA_FLAGS_EXTRA", ""))
    flags = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            raise ValueError(f"Unexpected XLA flag token: {token!r}")
        if "=" not in token and i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            i += 1
            token += "=" + tokens[i]
        key, _, value = token.partition("=")
        if key == "--xla_gpu_enable_command_buffer" and not value:
            raise ValueError("CUDA graphs must remain ON; remove the empty command-buffer override")
        if key not in {"--xla_gpu_enable_pdl", "--xla_gpu_enable_pdl_launch", "--xla_gpu_enable_latency_hiding_scheduler"}:
            flags.append(token)
        i += 1
    enabled = "true" if state == "on" else "false"
    flags += ["--xla_gpu_enable_latency_hiding_scheduler=true",
              f"--xla_gpu_enable_pdl={enabled}", f"--xla_gpu_enable_pdl_launch={enabled}"]
    encoded = []
    for token in flags:
        key, equals, value = token.partition("=")
        if "\n" in value or "\r" in value:
            raise ValueError("Newlines are not supported in XLA flag values")
        # XLA accepts quoted VALUES, not shell quotes around a whole flag.
        if equals and any(c.isspace() or c in "\"'\\" for c in value):
            token = key + "=" + json.dumps(value, ensure_ascii=False)
        encoded.append(token)
    print(" ".join(encoded))
except ValueError as exc:
    raise SystemExit(f"Invalid XLA_FLAGS: {exc}")
PY
}
