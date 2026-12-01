#!/usr/bin/env bash
# Local OpenAI-compatible Qwen2.5-72B-Instruct judge for paper evaluation.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/environment/lib.sh"
finr1_load_paths

MODEL_PATH="${MODEL_PATH:-${FINR1_JUDGE_WEIGHTS}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen2.5-72B-Instruct}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8802}"
TP_SIZE="${TP_SIZE:-4}"
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
DTYPE="${DTYPE:-bfloat16}"
VLLM_BIN="${VLLM_BIN:-vllm}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

finr1_require_dir "FINR1_JUDGE_WEIGHTS" "${MODEL_PATH}"
if ! command -v "${VLLM_BIN}" >/dev/null 2>&1; then
  echo "vLLM binary not found: ${VLLM_BIN}" >&2
  exit 2
fi

echo "Starting local judge:"
echo "  model: ${MODEL_PATH}"
echo "  served-model-name: ${SERVED_MODEL_NAME}"
echo "  endpoint: http://127.0.0.1:${PORT}/v1"
echo "  Keep FINR1_JUDGE_MAX_TOKENS (default 512) below max_model_len (${MAX_MODEL_LEN})."

exec "${VLLM_BIN}" serve "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --pipeline-parallel-size "${PIPELINE_PARALLEL_SIZE}" \
  --dtype "${DTYPE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --trust-remote-code
