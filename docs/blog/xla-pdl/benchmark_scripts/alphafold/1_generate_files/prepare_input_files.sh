#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"

GENERATE_PARAMETERS="${GENERATE_PARAMETERS:-$SCRIPT_DIR/generate_af_parameters.py}"
GENERATE_INPUTS="${GENERATE_INPUTS:-$SCRIPT_DIR/generate_inputs.py}"
PARAMETER_SCHEMA="${PARAMETER_SCHEMA:-$SCRIPT_DIR/model_parameters.md}"
command -v "$PYTHON" >/dev/null || af3_die "Python interpreter not found: $PYTHON"
af3_require_file "$GENERATE_PARAMETERS"
af3_require_file "$GENERATE_INPUTS"
af3_require_file "$PARAMETER_SCHEMA"

# Never overwrite existing model weights, including real AF3 parameters.
if [[ -e "$MODEL_DIR" || -L "$MODEL_DIR" ]]; then
  [[ -d "$MODEL_DIR" && -z "$(ls -A -- "$MODEL_DIR")" ]] || \
    af3_die "MODEL_DIR is not an empty directory: $MODEL_DIR. Skip preparation if already ready, or choose a new MODEL_DIR."
fi

# Preserve sequence files already shipped in the container or supplied by the user.
missing_lengths=()
for length in 512 1024 2048 3072 4096 5120; do
  printf -v input_path '%s/bench_L%05d.json' "$INPUT_DIR" "$length"
  if [[ -f "$input_path" ]]; then
    printf 'Keeping existing input: %s\n' "$input_path"
  else
    af3_require_new "$input_path"
    missing_lengths+=("$length")
  fi
done

"$PYTHON" -c 'from alphafold3.build_data import build_data; build_data()'
"$PYTHON" "$GENERATE_PARAMETERS" \
  --input-parameters-file "$PARAMETER_SCHEMA" --out-model-dir "$MODEL_DIR"
if (( ${#missing_lengths[@]} )); then
  "$PYTHON" "$GENERATE_INPUTS" --out-dir "$INPUT_DIR" --lengths "${missing_lengths[@]}"
fi
printf 'Prepared model directory: %s\nInput directory: %s\n' "$MODEL_DIR" "$INPUT_DIR"
