#!/usr/bin/env bash
# Evaluate any local HF checkpoint on real Spider 1.0 Dev using 1 single GPU + vLLM.
# Usage:
#   ./scripts/run_spider_eval_vllm.sh <run_name> <model_path> [limit=0] [port=18123]
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: $0 <run_name> <model_path> [limit=0] [port=18123]"
  exit 1
fi

RUN_NAME="$1"
MODEL_PATH="$2"
LIMIT="${3:-0}"
PORT="${4:-18123}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$("$PYTHON_BIN" -m toolforge.utils.gpu_guard --min-free-mb 35000)"
fi
echo "[run_spider_eval_vllm] GPU=${CUDA_VISIBLE_DEVICES} run=${RUN_NAME} model=${MODEL_PATH} limit=${LIMIT} port=${PORT}"

mkdir -p logs results/spider_eval
VLLM_LOG="logs/vllm_${RUN_NAME}.log"

"$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --gpu-memory-utilization 0.45 \
  --max-model-len 8192 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

cleanup() {
  if kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[run_spider_eval_vllm] Waiting for vLLM (pid=${VLLM_PID}) on port ${PORT}..."
_ready=0
for _ in $(seq 1 180); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[run_spider_eval_vllm] vLLM exited unexpectedly! Last 30 lines of ${VLLM_LOG}:"
    tail -n 30 "$VLLM_LOG" || true
    exit 1
  fi
  if "$PYTHON_BIN" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/v1/models', timeout=2)" >/dev/null 2>&1; then
    echo "[run_spider_eval_vllm] vLLM is ready."
    _ready=1
    break
  fi
  sleep 2
done

if [ "$_ready" -ne 1 ]; then
  echo "[run_spider_eval_vllm] Timed out waiting for vLLM."
  tail -n 30 "$VLLM_LOG" || true
  exit 1
fi

PYTHONPATH=. "$PYTHON_BIN" scripts/eval_spider_bird.py \
  --run-name "$RUN_NAME" \
  --questions data/spider/dev.json \
  --db-root data/spider/database \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --api-key "vllm" \
  --model "$MODEL_PATH" \
  --disable-thinking \
  --workers 16 \
  --max-turns 8 \
  --limit "$LIMIT"
