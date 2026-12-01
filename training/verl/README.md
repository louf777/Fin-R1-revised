# GRPO（verl）

在 SFT checkpoint 上继续做 GRPO。框架版本 **verl 0.10.0.dev**，rollout 使用 **vLLM 0.24.0**。本目录只放 Fin-R1 的配置、奖励和启动脚本。

这是 FinQA + ConvFinQA 的方法对齐变体，不是论文 RL 数据的全量复现。

## 与论文一致的部分

- 策略从 SFT checkpoint 初始化，KL 参考模型也从同一 checkpoint 初始化。
- RL 样本只有题目和标准答案，不把思维链暴露给策略。
- 系统提示要求 `<think>...</think><answer>...</answer>`。
- `R = R_format + R_accuracy`，两项都是 0/1。
- 准确率 judge 是 Qwen2.5-Max。DashScope 上的模型 id 是 `qwen-max`。
- `LOSS_AGG_MODE=seq-mean-token-mean`，对应论文先按回答长度归一化、再对组内回答取平均。

格式不满足、思维或答案为空、标签不成对，格式奖励为 0。准确率奖励取出 `<answer>` 中的内容，请 `qwen-max` 按数值等价和四舍五入规则打 0 或 1。JSON 模式只改变传输格式，不改变评分规则。

本地 72B 奖励在 `rewards/finr1_qwen72b_local_reward.py`。它不是论文默认，只有在明确改写实验说明时才替换 `REWARD_FUNCTION_PATH`。

## 文件

| 文件 | 作用 |
| --- | --- |
| `grpo_config.env` | Pilot：4 卡，group size 4，最多 20 step，回答长度 2048 |
| `grpo_config_full.env` | 正式：继承 Pilot，group size 8，1 epoch，回答长度 4096，每 25 step 验证并保存 |
| `run_grpo_from_config.sh` | 读取配置。检查通过后调用 `run_grpo_4xa800.sh`，并把本文件的参数追加到命令末尾，因此这里的 batch、日志和奖励路径会覆盖脚本里的默认值 |
| `run_grpo_4xa800.sh` | Hydra 启动器。单独运行时是 batch 64、wandb 日志。正式实验请走 `run_grpo_from_config.sh` |
| `rewards/finr1_qwen_max_reward.py` | 论文默认奖励，入口函数 `compute_score` |
| `check_token_lengths.py` | 检查 prompt 是否超过 4096 |
| `smoke_test_judge.py` | 打一次真实的格式分 + `qwen-max` 准确分 |

论文没有给出 GRPO 学习率、组大小、KL 系数和采样温度。正式配置里的工程选择是：学习率 `1e-6`，KL 系数 `0.001`，`low_var_kl`，clip 0.2，rollout 温度 0.6、top-p 0.95，验证用贪心解码。

## 命令

```bash
cd training/verl
export DASHSCOPE_API_KEY=your_dashscope_key
export FINR1_GRPO_MODEL=/path/to/sft_checkpoint

python3 check_token_lengths.py \
  --model "$FINR1_GRPO_MODEL" \
  --data ../../data/grpo/train.parquet \
  --max-prompt-length 4096

bash run_grpo_from_config.sh grpo_config.env --check
python3 smoke_test_judge.py
bash run_grpo_from_config.sh grpo_config_full.env
```

`--check` 只检查配置关系，不启动 Ray。`DATA_SEED` 默认 43。换种子时同时换 `FINR1_GRPO_OUTPUT_FULL`，避免续到上一个 checkpoint。

产物在输出目录：`checkpoints/`、`rollouts/`、`validation/`、`qwen_max_judge_cache.sqlite3`。
