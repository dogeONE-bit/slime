#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c --quiet SHA256SUMS
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$PWD:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
export SLIME_BUNDLE="$PWD"
python - <<'PY'
import torch
if not (torch.cuda.device_count() >= 2 and torch.distributed.is_nccl_available()):
    raise SystemExit("Two CUDA devices and NCCL are required")
PY
worker=(python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2)
case "${1:-}" in
  test)
    python -m pytest -q -rs tests/test_ppo_logprob_entropy_gpu.py -k sparse
    ;;
  suite)
    python -m pytest -q -rs tests/test_ppo_logprob_entropy_gpu.py
    ;;
  controls)
    CUBLAS_WORKSPACE_CONFIG=:4096:8 "${worker[@]}" diag.py --modes default,default_det,math,math_det
    ;;
  diag)
    CUBLAS_WORKSPACE_CONFIG=:4096:8 "${worker[@]}" diag.py --modes default,math_det
    ;;
  stable)
    CUBLAS_WORKSPACE_CONFIG=:4096:8 "${worker[@]}" stable.py \
      --blocks 8 --min-blocks 6 --steps 3 --warmup 2 --seconds 1000
    ;;
  replay)
    "${worker[@]}" supportcheck/check.py --blocks 10 --steps 3 --examples 8 --new-tokens 128 \
      --weights "${WEIGHTS:-weights}" --models Qwen2.5-0.5B-Instruct,Qwen3-0.6B
    ;;
  *)
    echo "Usage: bash run.sh {test|suite|diag|controls|stable|replay}" >&2
    exit 2
    ;;
esac
