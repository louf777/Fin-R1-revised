#!/usr/bin/env bash
# Smoke-test Fin-R1 SFT: registry, decontamination audit, then max_steps=2.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/environment/lib.sh"
finr1_load_paths

SMOKE_CONFIG="${SCRIPT_DIR}/configs/qwen25_7b_full_sft_smoke.yaml"
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,1,2}"
IFS=',' read -r -a _gpus <<< "${GPU_IDS}"
NPROC="${#_gpus[@]}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export TOKENIZERS_PARALLELISM=false
unset PYTORCH_CUDA_ALLOC_CONF || true

SFT_DIR="${FINR1_SFT_DATA_DIR}"
MODEL_PATH="${FINR1_BASE_MODEL}"
DEEPSPEED_CONFIG="${SCRIPT_DIR}/ds_z3_config.json"
REGISTRY="${REPO_ROOT}/data/sft/dataset_info.json"
SMOKE_OUT="${FINR1_OUTPUT_ROOT}/sft/smoke_qwen25_7b"

finr1_require_dir "FINR1_SFT_DATA_DIR" "${SFT_DIR}"
finr1_require_dir "FINR1_BASE_MODEL" "${MODEL_PATH}"

echo "[1/3] Validate dataset registry in ${SFT_DIR}"
python3 - "${SFT_DIR}" "${REGISTRY}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
info_path = root / "dataset_info.json"
info = json.loads(info_path.read_text(encoding="utf-8"))
if info != expected:
    raise SystemExit(
        f"{info_path} differs from the repository registry.\n"
        f"Run: cp data/sft/dataset_info.json {root}/dataset_info.json"
    )
assert len(info) == 9, info
expected_files = {
    "finance_instruct_sft": "Finance_instruct_SFT_train.json",
    "ant_finance_sft": "Ant_Finance_SFT_train.json",
    "tfns_sft": "TFNS_SFT_train.json",
}
for key, filename in expected_files.items():
    assert info[key]["file_name"] == filename, (key, info[key]["file_name"])
total = 0
for name, meta in sorted(info.items()):
    path = root / meta["file_name"]
    assert path.is_file(), path
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list) and data, name
    assert all(k in data[0] for k in ("instruction", "input", "output")), name
    assert "<think>" in data[0]["output"] and "<answer>" in data[0]["output"], name
    total += len(data)
    print(f"  OK {name:28s} -> {meta['file_name']} ({len(data)})")
print(f"  TOTAL samples: {total}")
PY

echo "[2/3] Audit train/eval overlap"
python3 "${REPO_ROOT}/data/scripts/audit_train_eval_overlap.py" --sft-dir "${SFT_DIR}"

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "llamafactory-cli is not on PATH. Run: bash environment/install_llamafactory.sh" >&2
  exit 1
fi

mkdir -p "${SMOKE_OUT}"
echo "[3/3] Short SFT train on ${NPROC} GPUs (DeepSpeed ZeRO-3, max_steps=2)"
FORCE_TORCHRUN=1 NNODES=1 NPROC_PER_NODE="${NPROC}" \
  llamafactory-cli train "${SMOKE_CONFIG}" \
  model_name_or_path="${MODEL_PATH}" \
  dataset_dir="${SFT_DIR}" \
  deepspeed="${DEEPSPEED_CONFIG}" \
  output_dir="${SMOKE_OUT}"

echo "SFT smoke passed."
