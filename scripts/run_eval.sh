#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <model_path> <run_name> [skip_bfcl=0]" >&2
  exit 1
fi

MODEL_PATH="$1"
RUN_NAME="$2"
SKIP_BFCL="${3:-0}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU_ID=$(python -m toolforge.utils.gpu_guard --min-free-mb 50000)
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
fi
echo "[run_eval] Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} for ${RUN_NAME} (${MODEL_PATH})"

OUT_DIR="results/${RUN_NAME}"
mkdir -p "${OUT_DIR}"

python -m toolforge.eval.sandbox_eval \
  --model "${MODEL_PATH}" \
  --dataset "data/test_id.jsonl" \
  --max-turns 10 \
  --out "${OUT_DIR}/sandbox_test_id.json"

python -m toolforge.eval.sandbox_eval \
  --model "${MODEL_PATH}" \
  --dataset "data/test_ood.jsonl" \
  --max-turns 10 \
  --out "${OUT_DIR}/sandbox_test_ood.json"

if [ "${SKIP_BFCL}" != "1" ]; then
  python -m toolforge.eval.bfcl_eval_runner \
    --model "${MODEL_PATH}" \
    --out "${OUT_DIR}/bfcl_metrics.json"
fi
