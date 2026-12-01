#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${FINR1_VENV_DIR:-${SCRIPT_DIR}/.venv}"
PYTHON_BIN="${FINR1_PYTHON:-${VENV_DIR}/bin/python}"
DATA_DIR="${FINR1_DATA_DIR:-${REPO_ROOT}/data/eval}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
OUTPUT_DIR="${FINR1_SMOKE_OUTPUT_DIR:-${SCRIPT_DIR}/outputs/smoke_test_${RUN_ID}}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python not found at ${PYTHON_BIN}. Run: bash ${SCRIPT_DIR}/install.sh" >&2
  exit 1
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/smoke_test.py" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}"
