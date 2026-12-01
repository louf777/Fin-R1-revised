#!/usr/bin/env bash
# OpenAI-compatible server for the model under test.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/environment/lib.sh"
finr1_load_paths

MODEL_PATH="${MODEL_PATH:-${FINR1_SERVE_MODEL:-${FINR1_GRPO_MODEL:-${FINR1_SFT_OUTPUT:-}}}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-fin-r1-7b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8801}"
DTYPE="${DTYPE:-bfloat16}"
TP_SIZE="${TP_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
VLLM_BIN="${VLLM_BIN:-vllm}"

if [[ -z "${MODEL_PATH}" || ! -d "${MODEL_PATH}" ]]; then
  echo "Set MODEL_PATH or FINR1_GRPO_MODEL to a Hugging Face checkpoint directory." >&2
  exit 2
fi
if ! command -v "${VLLM_BIN}" >/dev/null 2>&1; then
  echo "vLLM binary not found: ${VLLM_BIN}" >&2
  exit 2
fi

echo "Serving ${MODEL_PATH} as ${SERVED_MODEL_NAME} on port ${PORT}"
exec "${VLLM_BIN}" serve "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --dtype "${DTYPE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --trust-remote-code
