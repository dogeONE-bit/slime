#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
timeout --signal=TERM --kill-after=15s 1350s python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 verify.py "$@"
