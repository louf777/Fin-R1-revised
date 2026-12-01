#!/usr/bin/env bash
# Full-parameter SFT for Fin-R1 on Qwen2.5-7B-Instruct.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/environment/lib.sh"
finr1_load_paths

SEED="${SEED:-46}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
MODEL_PATH="${FINR1_BASE_MODEL}"
DATASET_DIR="${FINR1_SFT_DATA_DIR}"
OUTPUT_DIR="${FINR1_SFT_OUTPUT:-${FINR1_OUTPUT_ROOT}/sft/qwen25_7b_full_sft_seed${SEED}}"
TRAIN_CONFIG="${TRAIN_CONFIG:-${SCRIPT_DIR}/configs/qwen25_7b_full_sft.yaml}"
DEEPSPEED_CONFIG="${SCRIPT_DIR}/ds_z3_config.json"
DATASETS="finqa_sft,convfinqa_sft,ant_finance_sft,fincorpus_sft,finpostgrad_sft,financeiq_sft,finance_instruct_sft,quant_trading_instruct_sft,tfns_sft"
USE_SWANLAB="${USE_SWANLAB:-false}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-}"

finr1_require_dir "FINR1_BASE_MODEL" "${MODEL_PATH}"
finr1_require_dir "FINR1_SFT_DATA_DIR" "${DATASET_DIR}"
finr1_require_file "dataset_info.json" "${DATASET_DIR}/dataset_info.json"

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "llamafactory-cli is not on PATH. Run: bash environment/install_llamafactory.sh" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
echo "SFT seed=${SEED} gpus=${GPU_IDS}"
echo "  model:  ${MODEL_PATH}"
echo "  data:   ${DATASET_DIR}"
echo "  output: ${OUTPUT_DIR}"

FORCE_TORCHRUN=1 llamafactory-cli train "${TRAIN_CONFIG}" \
  model_name_or_path="${MODEL_PATH}" \
  dataset_dir="${DATASET_DIR}" \
  dataset="${DATASETS}" \
  deepspeed="${DEEPSPEED_CONFIG}" \
  output_dir="${OUTPUT_DIR}" \
  seed="${SEED}" \
  data_seed="${SEED}" \
  use_swanlab="${USE_SWANLAB}" \
  swanlab_run_name="qwen25-7b-full-sft-seed${SEED}" \
  swanlab_logdir="${OUTPUT_DIR}"
