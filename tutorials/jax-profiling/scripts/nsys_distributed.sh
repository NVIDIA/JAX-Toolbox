#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Capture ONE rank of a distributed run, with CUDA + NCCL tracing.
#
# Launch it under your distributed launcher so every rank runs it; each writes
# its own rank_<n>.nsys-rep, which you then line up in the Nsight Systems GUI to
# compare when each rank ENTERS the collective (the last to enter is the suspect).
#
# Usage (rank is read from the launcher's env var):
#   torchrun --nproc_per_node=8 scripts/nsys_distributed.sh train.py -- <train args>
#   srun scripts/nsys_distributed.sh train.py
#   RANK=0 scripts/nsys_distributed.sh train.py        # single rank, manual
#
# Set NSYS_CAPTURE_RANGE=cudaProfilerApi when the target calls
# cudaProfilerStart()/cudaProfilerStop() around the region of interest.
set -euo pipefail

TARGET="${1:-train.py}"                       # your distributed training script
OUTDIR="${2:-profile_artifacts}"             # where the per-rank reports go
shift $(( $# >= 2 ? 2 : $# )) || true         # remaining args are forwarded to the target

# Pick up the rank from whichever launcher is in use.
RANK="${RANK:-${JAX_PROCESS_INDEX:-${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-0}}}}"

NSYS_RANGE_ARGS=()
if [[ "${NSYS_CAPTURE_RANGE:-}" == "cudaProfilerApi" ]]; then
    NSYS_RANGE_ARGS+=(--capture-range=cudaProfilerApi --capture-range-end=stop)
fi

mkdir -p -- "$OUTDIR"
nsys profile --force-overwrite true -o "${OUTDIR}/rank_${RANK}" \
    --trace=cuda,nvtx,nccl \
    --cuda-graph-trace=node \
    "${NSYS_RANGE_ARGS[@]}" \
    python "${TARGET}" "$@"

echo "Rank ${RANK} report: ${OUTDIR}/rank_${RANK}.nsys-rep"
