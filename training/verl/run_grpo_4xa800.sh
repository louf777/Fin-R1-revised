#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
# 维护中的 4×A800 配方是 grpo_config_full.env（batch 16、group 8、response 4096）。
# 本脚本是另一条直接 Hydra 入口，train_batch_size=64，不要和正式配置混用。
PYTHON_BIN=${PYTHON_BIN:-python3}

: "${MODEL_PATH:?Set MODEL_PATH to the merged Hugging Face SFT checkpoint}"
: "${DASHSCOPE_API_KEY:?Set DASHSCOPE_API_KEY for paper-aligned Qwen2.5-Max judge}"
export DASHSCOPE_API_KEY
export JUDGE_API_KEY="${JUDGE_API_KEY:-$DASHSCOPE_API_KEY}"

TRAIN_FILE=${TRAIN_FILE:-"${REPO_ROOT}/data/grpo/train.parquet"}
VAL_FILE=${VAL_FILE:-"${REPO_ROOT}/data/grpo/val.parquet"}
OUTPUT_DIR=${OUTPUT_DIR:-"${FINR1_GRPO_OUTPUT:-${FINR1_OUTPUT_ROOT:-${REPO_ROOT}/outputs}/grpo/finr1_grpo_4xa800}"}
PROJECT_NAME=${PROJECT_NAME:-finr1_grpo}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen25_7b_finqa_convfinqa_4xa800}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-true}
export QWEN_JUDGE_MODEL=${QWEN_JUDGE_MODEL:-qwen-max}
export QWEN_API_BASE=${QWEN_API_BASE:-https://dashscope.aliyuncs.com/compatible-mode/v1}
export QWEN_JUDGE_CACHE=${QWEN_JUDGE_CACHE:-"${OUTPUT_DIR}/qwen_max_judge_cache.sqlite3"}
export QWEN_JUDGE_JSON_MODE=${QWEN_JUDGE_JSON_MODE:-1}
export QWEN_JUDGE_DISABLE_THINKING=${QWEN_JUDGE_DISABLE_THINKING:-1}
export QWEN_JUDGE_MAX_CONCURRENCY=${QWEN_JUDGE_MAX_CONCURRENCY:-8}
export QWEN_JUDGE_TIMEOUT=${QWEN_JUDGE_TIMEOUT:-60}
export QWEN_JUDGE_MAX_RETRIES=${QWEN_JUDGE_MAX_RETRIES:-5}

mkdir -p "${OUTPUT_DIR}/rollouts" "${OUTPUT_DIR}/validation"

"${PYTHON_BIN}" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=True \
  algorithm.use_kl_in_reward=False \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.prompt_key=prompt \
  data.reward_fn_key=data_source \
  data.train_batch_size=64 \
  data.val_batch_size=128 \
  data.max_prompt_length=4096 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=True \
  data.filter_overlong_prompts_workers=8 \
  data.truncation=error \
  data.shuffle=True \
  data.seed=42 \
  data.validation_shuffle=False \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.03 \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.shuffle=False \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.temperature=0.6 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
  actor_rollout_ref.rollout.max_model_len=8192 \
  actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  actor_rollout_ref.rollout.max_num_seqs=128 \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.enable_prefix_caching=True \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0 \
  actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  reward.custom_reward_function.path="${SCRIPT_DIR}/rewards/finr1_qwen_max_reward.py" \
  reward.custom_reward_function.name=compute_score \
  reward.reward_manager.source=register \
  reward.reward_manager.name=naive \
  reward.num_workers=4 \
  reward.reward_model.enable=False \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.total_epochs=1 \
  trainer.val_before_train=True \
  trainer.test_freq=20 \
  trainer.save_freq=10 \
  trainer.default_local_dir="${OUTPUT_DIR}/checkpoints" \
  trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" \
  trainer.validation_data_dir="${OUTPUT_DIR}/validation" \
  trainer.log_val_generations=20 \
  trainer.max_actor_ckpt_to_keep=4 \
  trainer.resume_mode=auto \
  trainer.logger='["console","wandb"]' \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  "$@"
