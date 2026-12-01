# training/verl/

在 SFT checkpoint 上继续 GRPO。先执行 `bash environment/install_verl.sh`，并在 `paths.env` 设置 `VERL_ROOT`、`PYTHON_BIN`、`FINR1_GRPO_MODEL`。

## 文件

| 文件 | 作用 |
| --- | --- |
| `grpo_config.env` | Pilot：较短步数、较小 group |
| `grpo_config_full.env` | 正式训练（继承 Pilot 后覆盖关键项） |
| `run_grpo_from_config.sh` | 读配置并启动；支持 `--check` |
| `rewards/finr1_qwen_max_reward.py` | 默认奖励：`R_format + R_accuracy`（`qwen-max`） |
| `rewards/finr1_qwen72b_local_reward.py` | 可选：本地 72B 作准确率奖励 |
| `check_token_lengths.py` | 检查 prompt 是否超过上限 |
| `smoke_test_judge.py` | 可选：打一次真实奖励分 |

数据使用仓库内 `data/grpo/{train,val}.parquet`。

## 奖励

默认 `finr1_qwen_max_reward.py`：

1. **格式**：输出须恰好一对非空 `<think>...</think><answer>...</answer>`。  
2. **准确率**：取出 `<answer>`，调用 DashScope `qwen-max` 按数值等价规则判 0/1。  

需要 `DASHSCOPE_API_KEY`。若改用本地 72B，先起 `inference/vllm/serve_judge.sh`，再把配置里的 `REWARD_FUNCTION_PATH` 改成 `finr1_qwen72b_local_reward.py`。

## 命令

```bash
cd training/verl
export DASHSCOPE_API_KEY=your_key

python3 check_token_lengths.py \
  --model "$FINR1_GRPO_MODEL" \
  --data ../../data/grpo/train.parquet \
  --max-prompt-length 4096

bash run_grpo_from_config.sh grpo_config.env --check
bash run_grpo_from_config.sh grpo_config_full.env
```

换种子与 GPU：

```bash
DATA_SEED=44 CUDA_VISIBLE_DEVICES=4,5,6,7 \
  bash run_grpo_from_config.sh grpo_config_full.env
```

产物在 `FINR1_GRPO_OUTPUT_FULL`：`checkpoints/`、`rollouts/`、`validation/`、judge 缓存 sqlite。

## 配置要点

| 项 | Pilot (`grpo_config.env`) | 正式 (`grpo_config_full.env`) |
| --- | --- | --- |
| `ROLLOUT_N` | 4 | 8 |
| 回答长度 | 2048 | 4096 |
| 训练长度 | `TOTAL_TRAINING_STEPS=20` | 1 epoch |
| 学习率 | 1e-6 | 1e-6 |
| KL | `low_var_kl`，coef 0.001 | 同左 |

请用 `run_grpo_from_config.sh` 启动正式实验。单独跑 `run_grpo_4xa800.sh` 会使用另一套默认 Hydra 参数。
