#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CONFIG_FILE=${1:-"${SCRIPT_DIR}/grpo_config.env"}
RUN_MODE=${2:-run}

if [[ "${RUN_MODE}" != "run" && "${RUN_MODE}" != "--check" ]]; then
  echo "Usage: bash run_grpo_from_config.sh [config.env] [--check]" >&2
  exit 2
fi

# 相对文件名优先按当前目录解析；若不存在，再按脚本所在目录解析。
if [[ ! -r "${CONFIG_FILE}" && -r "${SCRIPT_DIR}/${CONFIG_FILE}" ]]; then
  CONFIG_FILE="${SCRIPT_DIR}/${CONFIG_FILE}"
fi

if [[ ! -r "${CONFIG_FILE}" ]]; then
  echo "Configuration file not found: ${CONFIG_FILE}" >&2
  exit 2
fi

REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/environment/lib.sh"
finr1_load_paths
export FINR1_REPO
if [[ -z "${VERL_ROOT:-}" ]]; then
  if [[ -d "${FINR1_THIRD_PARTY}/verl/verl" ]]; then
    VERL_ROOT="${FINR1_THIRD_PARTY}/verl"
  fi
fi
export VERL_ROOT="${VERL_ROOT:-}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -n "${VERL_ROOT}" && -x "${VERL_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${VERL_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi
export PYTHON_BIN
if [[ -z "${VERL_ROOT}" ]]; then
  echo "VERL_ROOT is unset. Run: bash environment/install_verl.sh" >&2
  exit 2
fi

# shellcheck disable=SC1090
source "${CONFIG_FILE}"

required=(
  VERL_ROOT PYTHON_BIN MODEL_PATH TRAIN_FILE VAL_FILE REWARD_FUNCTION_PATH
  REWARD_FUNCTION_NAME OUTPUT_DIR CHECKPOINT_DIR ROLLOUT_DATA_DIR
  VALIDATION_DATA_DIR QWEN_JUDGE_CACHE PROJECT_NAME EXPERIMENT_NAME
  TRAINER_LOGGER RESUME_MODE CUDA_VISIBLE_DEVICES N_GPUS_PER_NODE N_NODES
  TOKENIZERS_PARALLELISM PROMPT_KEY REWARD_FN_KEY TRAIN_BATCH_SIZE VAL_BATCH_SIZE
  MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH FILTER_OVERLONG_PROMPTS
  FILTER_OVERLONG_PROMPTS_WORKERS TRUNCATION DATA_SHUFFLE DATA_SEED
  VALIDATION_SHUFFLE ADV_ESTIMATOR NORM_ADV_BY_STD_IN_GRPO USE_KL_IN_REWARD
  TRUST_REMOTE_CODE USE_REMOVE_PADDING ENABLE_GRADIENT_CHECKPOINTING ACTOR_LR
  LR_WARMUP_STEPS_RATIO WEIGHT_DECAY ACTOR_GRAD_CLIP PPO_MINI_BATCH_SIZE PPO_EPOCHS
  ACTOR_SHUFFLE USE_DYNAMIC_BSZ PPO_MAX_TOKEN_LEN_PER_GPU CLIP_RATIO
  LOSS_AGG_MODE USE_KL_LOSS KL_LOSS_COEF KL_LOSS_TYPE ENTROPY_COEFF
  ACTOR_PARAM_OFFLOAD ACTOR_OPTIMIZER_OFFLOAD ROLLOUT_NAME ROLLOUT_MODE
  ROLLOUT_N ROLLOUT_TEMPERATURE ROLLOUT_TOP_P ROLLOUT_TOP_K
  ROLLOUT_FULL_DETERMINISM ROLLOUT_TP
  ROLLOUT_GPU_MEMORY_UTILIZATION ROLLOUT_MAX_MODEL_LEN
  ROLLOUT_MAX_NUM_BATCHED_TOKENS ROLLOUT_MAX_NUM_SEQS ENABLE_CHUNKED_PREFILL
  ENABLE_PREFIX_CACHING ROLLOUT_LOG_PROB_USE_DYNAMIC_BSZ
  ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU REF_LOG_PROB_USE_DYNAMIC_BSZ
  REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU REF_PARAM_OFFLOAD VAL_TEMPERATURE VAL_TOP_P
  VAL_N VAL_DO_SAMPLE QWEN_API_BASE QWEN_JUDGE_MODEL
  QWEN_JUDGE_MAX_CONCURRENCY QWEN_JUDGE_TIMEOUT QWEN_JUDGE_MAX_RETRIES
  QWEN_JUDGE_MAX_TOKENS REWARD_NUM_WORKERS REWARD_MODEL_ENABLE
  REWARD_MANAGER_SOURCE REWARD_MANAGER_NAME BALANCE_BATCH TOTAL_EPOCHS VAL_BEFORE_TRAIN
  TEST_FREQ SAVE_FREQ LOG_VAL_GENERATIONS MAX_ACTOR_CKPT_TO_KEEP
)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "Missing required setting in ${CONFIG_FILE}: ${name}" >&2
    exit 2
  fi
done

# 在启动 Ray/vLLM 前检查最容易导致中途失败或悄然改变实验含义的参数关系。
is_positive_int() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

integer_settings=(
  TRAIN_BATCH_SIZE VAL_BATCH_SIZE MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH
  PPO_MINI_BATCH_SIZE PPO_EPOCHS ROLLOUT_N ROLLOUT_TP
  ROLLOUT_MAX_MODEL_LEN ROLLOUT_MAX_NUM_BATCHED_TOKENS
  ROLLOUT_MAX_NUM_SEQS N_GPUS_PER_NODE N_NODES TOTAL_EPOCHS
)
for name in "${integer_settings[@]}"; do
  if ! is_positive_int "${!name}"; then
    echo "${name} must be a positive integer, got: ${!name}" >&2
    exit 2
  fi
done

if [[ ! "${DATA_SEED}" =~ ^[0-9]+$ ]]; then
  echo "DATA_SEED must be a non-negative integer, got: ${DATA_SEED}" >&2
  exit 2
fi

if [[ "${ADV_ESTIMATOR}" == "grpo" && "${ROLLOUT_N}" -lt 2 ]]; then
  echo "GRPO requires ROLLOUT_N >= 2, got: ${ROLLOUT_N}" >&2
  exit 2
fi

max_sequence_length=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
if (( max_sequence_length > ROLLOUT_MAX_MODEL_LEN )); then
  echo "MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH (${max_sequence_length}) exceeds ROLLOUT_MAX_MODEL_LEN (${ROLLOUT_MAX_MODEL_LEN})" >&2
  exit 2
fi

for name in PPO_MAX_TOKEN_LEN_PER_GPU ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU; do
  if ! is_positive_int "${!name}" || (( ${!name} < max_sequence_length )); then
    echo "${name} must be an integer >= ${max_sequence_length}, got: ${!name}" >&2
    exit 2
  fi
done

if ! is_positive_int "${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" || (( ROLLOUT_MAX_NUM_BATCHED_TOKENS < ROLLOUT_MAX_MODEL_LEN )); then
  echo "ROLLOUT_MAX_NUM_BATCHED_TOKENS must be >= ROLLOUT_MAX_MODEL_LEN" >&2
  exit 2
fi

trajectories_per_step=$((TRAIN_BATCH_SIZE * ROLLOUT_N))
if (( trajectories_per_step % PPO_MINI_BATCH_SIZE != 0 )); then
  echo "TRAIN_BATCH_SIZE * ROLLOUT_N (${trajectories_per_step}) must be divisible by PPO_MINI_BATCH_SIZE (${PPO_MINI_BATCH_SIZE})" >&2
  exit 2
fi

total_gpus=$((N_GPUS_PER_NODE * N_NODES))
if (( total_gpus % ROLLOUT_TP != 0 )); then
  echo "Total GPUs (${total_gpus}) must be divisible by ROLLOUT_TP (${ROLLOUT_TP})" >&2
  exit 2
fi

IFS=',' read -r -a visible_gpus <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#visible_gpus[@]} != N_GPUS_PER_NODE )); then
  echo "CUDA_VISIBLE_DEVICES exposes ${#visible_gpus[@]} GPUs, but N_GPUS_PER_NODE=${N_GPUS_PER_NODE}" >&2
  exit 2
fi

for path in "${VERL_ROOT}" "${MODEL_PATH}" "${TRAIN_FILE}" "${VAL_FILE}" "${REWARD_FUNCTION_PATH}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Required path does not exist: ${path}" >&2
    exit 2
  fi
done

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Configured Python is not executable: ${PYTHON_BIN}" >&2
  exit 2
fi

# Paper-aligned Qwen2.5-Max judge requires a DashScope API key.
if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
  if [[ -n "${DASHSCOPE_API_KEY_FILE:-}" && -r "${DASHSCOPE_API_KEY_FILE}" ]]; then
    IFS= read -r DASHSCOPE_API_KEY < "${DASHSCOPE_API_KEY_FILE}"
  elif [[ -n "${JUDGE_API_KEY:-}" ]]; then
    DASHSCOPE_API_KEY="${JUDGE_API_KEY}"
  elif [[ -n "${JUDGE_API_KEY_FILE:-}" && -r "${JUDGE_API_KEY_FILE}" ]]; then
    IFS= read -r DASHSCOPE_API_KEY < "${JUDGE_API_KEY_FILE}"
  fi
fi
if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
  echo "Set DASHSCOPE_API_KEY (or DASHSCOPE_API_KEY_FILE) for Qwen2.5-Max judge" >&2
  exit 2
fi
JUDGE_API_KEY="${JUDGE_API_KEY:-$DASHSCOPE_API_KEY}"

# 仅在 logger 中启用 SwanLab 时检查依赖和登录信息。API Key 只通过环境变量
# 传递，不写入 Hydra 命令行，避免出现在进程列表和 resolved config 中。
swanlab_enabled=false
if [[ "${TRAINER_LOGGER}" == *swanlab* ]]; then
  swanlab_enabled=true

  case "${SWANLAB_MODE:-online}" in
    online|cloud|offline|local|disabled) ;;
    *)
      echo "Invalid SWANLAB_MODE: ${SWANLAB_MODE}. Use online, offline, local, cloud, or disabled." >&2
      exit 2
      ;;
  esac

  if [[ "${SWANLAB_MODE:-online}" == "online" || "${SWANLAB_MODE:-online}" == "cloud" ]]; then
    if [[ -z "${SWANLAB_API_KEY:-}" ]]; then
      if [[ -z "${SWANLAB_API_KEY_FILE:-}" || ! -r "${SWANLAB_API_KEY_FILE}" ]]; then
        echo "SwanLab online mode requires SWANLAB_API_KEY or a readable SWANLAB_API_KEY_FILE" >&2
        exit 2
      fi
      IFS= read -r SWANLAB_API_KEY < "${SWANLAB_API_KEY_FILE}"
    fi
    if [[ -z "${SWANLAB_API_KEY}" ]]; then
      echo "SwanLab API key is empty" >&2
      exit 2
    fi
  fi

  if ! "${PYTHON_BIN}" -c 'import swanlab' >/dev/null 2>&1; then
    echo "SwanLab logger is enabled but the package is missing." >&2
    echo "Install it with: cd ${VERL_ROOT} && uv pip install swanlab" >&2
    exit 2
  fi
fi

export PYTHON_BIN MODEL_PATH TRAIN_FILE VAL_FILE OUTPUT_DIR PROJECT_NAME EXPERIMENT_NAME
export CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM
export JUDGE_API_KEY DASHSCOPE_API_KEY QWEN_API_BASE QWEN_JUDGE_MODEL
export QWEN_JUDGE_MAX_CONCURRENCY QWEN_JUDGE_TIMEOUT QWEN_JUDGE_MAX_RETRIES
export QWEN_JUDGE_MAX_TOKENS QWEN_JUDGE_JSON_MODE QWEN_JUDGE_DISABLE_THINKING
export QWEN_JUDGE_CACHE

if [[ "${swanlab_enabled}" == true ]]; then
  export SWANLAB_MODE
  export SWANLAB_API_KEY
  export SWANLAB_WORKSPACE
  export SWANLAB_PROJ_NAME
  export SWANLAB_EXP_NAME
  export SWANLAB_DESCRIPTION
  export SWANLAB_TAGS
  export SWANLAB_LOG_DIR
  export SWANLAB_RUN_ID
  export SWANLAB_RESUME
  export SWANLAB_API_HOST
  export SWANLAB_WEB_HOST
fi

timestamp=$(date +%Y%m%d_%H%M%S)
log_file="${OUTPUT_DIR}/training_${timestamp}.log"

overrides=(
  "algorithm.adv_estimator=${ADV_ESTIMATOR}"
  "algorithm.norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD_IN_GRPO}"
  "algorithm.use_kl_in_reward=${USE_KL_IN_REWARD}"
  "data.prompt_key=${PROMPT_KEY}"
  "data.reward_fn_key=${REWARD_FN_KEY}"
  "data.train_batch_size=${TRAIN_BATCH_SIZE}"
  "data.val_batch_size=${VAL_BATCH_SIZE}"
  "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
  "data.max_response_length=${MAX_RESPONSE_LENGTH}"
  "data.filter_overlong_prompts=${FILTER_OVERLONG_PROMPTS}"
  "data.filter_overlong_prompts_workers=${FILTER_OVERLONG_PROMPTS_WORKERS}"
  "data.truncation=${TRUNCATION}"
  "data.shuffle=${DATA_SHUFFLE}"
  "data.seed=${DATA_SEED}"
  "data.validation_shuffle=${VALIDATION_SHUFFLE}"
  "actor_rollout_ref.model.path=${MODEL_PATH}"
  "actor_rollout_ref.model.trust_remote_code=${TRUST_REMOTE_CODE}"
  "actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING}"
  "actor_rollout_ref.model.enable_gradient_checkpointing=${ENABLE_GRADIENT_CHECKPOINTING}"
  "actor_rollout_ref.actor.optim.lr=${ACTOR_LR}"
  "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=${LR_WARMUP_STEPS_RATIO}"
  "actor_rollout_ref.actor.optim.weight_decay=${WEIGHT_DECAY}"
  "actor_rollout_ref.actor.grad_clip=${ACTOR_GRAD_CLIP}"
  "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
  "actor_rollout_ref.actor.ppo_epochs=${PPO_EPOCHS}"
  "actor_rollout_ref.actor.shuffle=${ACTOR_SHUFFLE}"
  "actor_rollout_ref.actor.data_loader_seed=${DATA_SEED}"
  "actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ}"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}"
  "actor_rollout_ref.actor.clip_ratio=${CLIP_RATIO}"
  "actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE}"
  "actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS}"
  "actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF}"
  "actor_rollout_ref.actor.kl_loss_type=${KL_LOSS_TYPE}"
  "actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF}"
  "actor_rollout_ref.actor.fsdp_config.param_offload=${ACTOR_PARAM_OFFLOAD}"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD}"
  "actor_rollout_ref.rollout.name=${ROLLOUT_NAME}"
  "actor_rollout_ref.rollout.mode=${ROLLOUT_MODE}"
  "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}"
  "actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE}"
  "actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P}"
  "actor_rollout_ref.rollout.top_k=${ROLLOUT_TOP_K}"
  "actor_rollout_ref.rollout.seed=${DATA_SEED}"
  "actor_rollout_ref.rollout.full_determinism=${ROLLOUT_FULL_DETERMINISM}"
  "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}"
  "actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN}"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS}"
  "actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS}"
  "actor_rollout_ref.rollout.enable_chunked_prefill=${ENABLE_CHUNKED_PREFILL}"
  "actor_rollout_ref.rollout.enable_prefix_caching=${ENABLE_PREFIX_CACHING}"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${ROLLOUT_LOG_PROB_USE_DYNAMIC_BSZ}"
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU}"
  "actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMPERATURE}"
  "actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_TOP_P}"
  "actor_rollout_ref.rollout.val_kwargs.n=${VAL_N}"
  "actor_rollout_ref.rollout.val_kwargs.do_sample=${VAL_DO_SAMPLE}"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${REF_LOG_PROB_USE_DYNAMIC_BSZ}"
  "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU}"
  "actor_rollout_ref.ref.fsdp_config.param_offload=${REF_PARAM_OFFLOAD}"
  "reward.custom_reward_function.path=${REWARD_FUNCTION_PATH}"
  "reward.custom_reward_function.name=${REWARD_FUNCTION_NAME}"
  "reward.reward_manager.source=${REWARD_MANAGER_SOURCE}"
  "reward.reward_manager.name=${REWARD_MANAGER_NAME}"
  "reward.num_workers=${REWARD_NUM_WORKERS}"
  "reward.reward_model.enable=${REWARD_MODEL_ENABLE}"
  "trainer.balance_batch=${BALANCE_BATCH}"
  "trainer.n_gpus_per_node=${N_GPUS_PER_NODE}"
  "trainer.nnodes=${N_NODES}"
  "trainer.default_local_dir=${CHECKPOINT_DIR}"
  "trainer.rollout_data_dir=${ROLLOUT_DATA_DIR}"
  "trainer.validation_data_dir=${VALIDATION_DATA_DIR}"
  "trainer.total_epochs=${TOTAL_EPOCHS}"
  "trainer.val_before_train=${VAL_BEFORE_TRAIN}"
  "trainer.test_freq=${TEST_FREQ}"
  "trainer.save_freq=${SAVE_FREQ}"
  "trainer.log_val_generations=${LOG_VAL_GENERATIONS}"
  "trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP}"
  "trainer.resume_mode=${RESUME_MODE}"
  "trainer.logger=${TRAINER_LOGGER}"
)

if [[ -n "${TOTAL_TRAINING_STEPS:-}" ]]; then
  overrides+=("trainer.total_training_steps=${TOTAL_TRAINING_STEPS}")
fi

echo "Config: ${CONFIG_FILE}"
echo "Experiment: ${PROJECT_NAME}/${EXPERIMENT_NAME}"
echo "Output: ${OUTPUT_DIR}"
echo "Log: ${log_file}"
echo "Per step: ${TRAIN_BATCH_SIZE} prompts x ${ROLLOUT_N} samples = ${trajectories_per_step} trajectories"
if [[ "${swanlab_enabled}" == true ]]; then
  echo "SwanLab: mode=${SWANLAB_MODE}, workspace=${SWANLAB_WORKSPACE:-<default>}, project=${SWANLAB_PROJ_NAME}, experiment=${SWANLAB_EXP_NAME}"
fi

if [[ "${RUN_MODE}" == "--check" ]]; then
  echo "Configuration check passed; no Ray worker or training process was started."
  exit 0
fi

mkdir -p "${OUTPUT_DIR}"
if [[ "${swanlab_enabled}" == true ]]; then
  mkdir -p "${SWANLAB_LOG_DIR}"
fi

cd "${VERL_ROOT}"
set +e
HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1 \
  bash "${SCRIPT_DIR}/run_grpo_4xa800.sh" "${overrides[@]}" \
  2>&1 | tee -a "${log_file}"
status=${PIPESTATUS[0]}
set -e
exit "${status}"
