#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gpus="${1:-4}"
case "$gpus" in 2|4|8) ;; *) echo 'Expected 2, 4, or 8 CUDA GPUs' >&2; exit 2 ;; esac
if (( $# > 0 )); then shift; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi topo -m || true
timeout --signal=TERM --kill-after=20s 6000s python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$gpus" benchmark.py "$@"
