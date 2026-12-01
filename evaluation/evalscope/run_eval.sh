#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${FINR1_ENV_FILE:-${SCRIPT_DIR}/eval.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

VENV_DIR="${FINR1_VENV_DIR:-${SCRIPT_DIR}/.venv}"
PYTHON_BIN="${FINR1_PYTHON:-${VENV_DIR}/bin/python}"
DATA_DIR="${FINR1_DATA_DIR:-${REPO_ROOT}/data/eval}"
MODEL_ID="${FINR1_MODEL:-fin-r1-7b}"
MODEL_API_URL="${FINR1_API_URL:-http://127.0.0.1:8801/v1}"
MODEL_API_KEY="${FINR1_API_KEY:-EMPTY}"
JUDGE_MODEL="${FINR1_JUDGE_MODEL:-Qwen2.5-72B-Instruct}"
JUDGE_REPEATS="${FINR1_JUDGE_REPEATS:-3}"
JUDGE_AGGREGATION="${FINR1_JUDGE_AGGREGATION:-majority_vote}"
EVAL_BATCH_SIZE="${FINR1_EVAL_BATCH_SIZE:-16}"
JUDGE_MAX_TOKENS="${FINR1_JUDGE_MAX_TOKENS:-512}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
OUTPUT_DIR="${FINR1_OUTPUT_DIR:-${SCRIPT_DIR}/outputs/finr1_paper_eval_${RUN_ID}}"
FINR1_JUDGE_API_URL="${FINR1_JUDGE_API_URL:-http://127.0.0.1:8802/v1}"
FINR1_JUDGE_API_KEY="${FINR1_JUDGE_API_KEY:-EMPTY}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python not found at ${PYTHON_BIN}. Run: bash ${SCRIPT_DIR}/install.sh" >&2
  exit 1
fi
if [[ ! -d "${DATA_DIR}" ]]; then
  echo "ERROR: data directory not found: ${DATA_DIR}" >&2
  exit 1
fi

ARGS=(
  --data-dir "${DATA_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --model "${MODEL_ID}"
  --api-url "${MODEL_API_URL}"
  --api-key "${MODEL_API_KEY}"
  --judge-model "${JUDGE_MODEL}"
  --judge-api-url "${FINR1_JUDGE_API_URL}"
  --judge-repeats "${JUDGE_REPEATS}"
  --judge-aggregation "${JUDGE_AGGREGATION}"
  --eval-batch-size "${EVAL_BATCH_SIZE}"
  --judge-max-tokens "${JUDGE_MAX_TOKENS}"
)
if [[ -n "${FINR1_JUDGE_API_KEY}" ]]; then
  ARGS+=(--judge-api-key "${FINR1_JUDGE_API_KEY}")
fi
if [[ -n "${FINR1_LIMIT:-}" ]]; then
  ARGS+=(--limit "${FINR1_LIMIT}")
fi
if [[ -n "${FINR1_JUDGE_MIN_VALID_JUDGES:-}" ]]; then
  ARGS+=(--judge-min-valid-judges "${FINR1_JUDGE_MIN_VALID_JUDGES}")
fi
if [[ "${FINR1_JUDGE_DISABLE_THINKING:-0}" == "1" ]]; then
  ARGS+=(--judge-disable-thinking)
fi
if [[ "${FINR1_JUDGE_JSON_MODE:-0}" == "1" ]]; then
  ARGS+=(--judge-json-mode)
fi

echo "Starting Fin-R1 paper evaluation"
echo "  model: ${MODEL_ID} @ ${MODEL_API_URL}"
echo "  judge: ${JUDGE_MODEL} @ ${FINR1_JUDGE_API_URL}"
echo "  judge max_tokens: ${JUDGE_MAX_TOKENS}"
echo "  data: ${DATA_DIR}"
echo "  output: ${OUTPUT_DIR}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run_eval.py" "${ARGS[@]}"
