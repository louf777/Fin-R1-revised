#!/usr/bin/env bash
# Create the evaluation virtualenv, install EvalScope, and overlay the Fin-R1 adapter.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/environment/lib.sh"
finr1_load_paths

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${FINR1_VENV_DIR:-${SCRIPT_DIR}/.venv}"
SRC="${EVALSCOPE_SRC:-${FINR1_THIRD_PARTY}/evalscope}"

"${PYTHON_BIN}" -c 'import sys; assert (3, 10) <= sys.version_info < (3, 13), "Python 3.10-3.12 is required"'

if [[ ! -f "${SRC}/pyproject.toml" ]]; then
  finr1_clone_or_update "${EVALSCOPE_GIT_URL}" "${SRC}" "${EVALSCOPE_GIT_REF}"
fi
if [[ ! -f "${SRC}/pyproject.toml" ]]; then
  echo "EvalScope checkout incomplete: ${SRC}" >&2
  exit 1
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
# Non-editable install so the adapter overlay lands in site-packages.
"${VENV_DIR}/bin/python" -m pip install "${SRC}"
"${VENV_DIR}/bin/python" "${REPO_ROOT}/environment/overlay_evalscope_adapter.py"

"${VENV_DIR}/bin/python" - <<'PY'
import evalscope.benchmarks  # noqa: F401
from evalscope.api.registry import BENCHMARK_REGISTRY

metadata = BENCHMARK_REGISTRY.get("finr1_paper_eval")
if metadata is None:
    raise SystemExit("finr1_paper_eval is not registered")
if metadata.evaluation_version != "v1.4":
    raise SystemExit(f"Expected finr1_paper_eval v1.4, loaded {metadata.evaluation_version}")
print(f"EvalScope installation passed: finr1_paper_eval {metadata.evaluation_version}")
PY

echo "Installation complete: ${VENV_DIR}"
echo "Next: bash ${SCRIPT_DIR}/smoke_test.sh"
