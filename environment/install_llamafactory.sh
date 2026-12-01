#!/usr/bin/env bash
# Clone LLaMA-Factory into third_party/ and install it for SFT.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib.sh"
finr1_load_paths

PYTHON_BIN="${PYTHON_BIN:-python3}"
DEST="${LLAMAFACTORY_SRC:-${FINR1_THIRD_PARTY}/LLaMA-Factory}"

if [[ ! -d "${DEST}/src/llamafactory" ]]; then
  finr1_clone_or_update "${LLAMAFACTORY_GIT_URL}" "${DEST}" "${LLAMAFACTORY_GIT_REF}"
fi

"${PYTHON_BIN}" -m pip install -U pip setuptools wheel
"${PYTHON_BIN}" -m pip install -e "${DEST}[torch,deepspeed,metrics,swanlab]"

echo "LlamaFactory installed from ${DEST}"
"${PYTHON_BIN}" - <<'PY'
import llamafactory
print("llamafactory", llamafactory.__version__)
PY
echo "Add to paths.env if needed:"
echo "  LLAMAFACTORY_SRC=${DEST}"
