#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BASE_MODEL="${TOOLFORGE_BASE_MODEL:-Qwen/Qwen3-4B}"
TEACHER_MODEL="${TOOLFORGE_TEACHER_MODEL:-Qwen/Qwen3.5-9B}"
FALLBACK_MODEL="${TOOLFORGE_FALLBACK_MODEL:-Qwen/Qwen3.5-27B}"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU_ID=$(python -m toolforge.utils.gpu_guard --min-free-mb 50000)
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
fi
echo "[run_rft_sft] Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

if [ ! -f data/rft_trajectories.jsonl ]; then
  python -m toolforge.sft.collect_rft \
    --dataset data/train.jsonl \
    --out data/rft_trajectories.jsonl \
    --teacher "$TEACHER_MODEL" \
    --fallback "$FALLBACK_MODEL" \
    --samples-per-prompt 4 \
    --max-turns 10 \
    --target-total 650
fi

python -m toolforge.sft.train_sft \
  --base-model "$BASE_MODEL" \
  --trajectories data/rft_trajectories.jsonl \
  --out checkpoints/qwen3_4b_rft_sft \
  --epochs 2
