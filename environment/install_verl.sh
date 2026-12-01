#!/usr/bin/env bash
# Clone verl into third_party/ and create a dedicated virtualenv for GRPO.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib.sh"
finr1_load_paths

DEST="${VERL_ROOT:-${FINR1_THIRD_PARTY}/verl}"
VENV_DIR="${DEST}/.venv"
BOOTSTRAP_PYTHON="${PYTHON_BIN:-python3}"

if [[ ! -d "${DEST}/verl" ]]; then
  finr1_clone_or_update "${VERL_GIT_URL}" "${DEST}" "${VERL_GIT_REF}"
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  "${BOOTSTRAP_PYTHON}" -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install -U pip setuptools wheel
# Follow upstream README for CUDA-specific extras when the default install is insufficient.
if [[ -f "${DEST}/requirements.txt" ]]; then
  "${VENV_DIR}/bin/python" -m pip install -r "${DEST}/requirements.txt" || true
fi
"${VENV_DIR}/bin/python" -m pip install -e "${DEST}"
"${VENV_DIR}/bin/python" -m pip install -r "${FINR1_REPO}/training/verl/requirements.txt"

echo "verl source: ${DEST}"
echo "python: ${VENV_DIR}/bin/python"
"${VENV_DIR}/bin/python" - <<'PY'
import importlib
for name in ("verl", "torch"):
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "?"))
try:
    import vllm
    print("vllm", vllm.__version__)
except Exception as exc:  # noqa: BLE001
    print("vllm not importable yet:", type(exc).__name__, exc)
    print("Install a CUDA-matched vLLM into this venv before GRPO rollout.")
PY
echo "Add to paths.env:"
echo "  VERL_ROOT=${DEST}"
echo "  PYTHON_BIN=${VENV_DIR}/bin/python"
