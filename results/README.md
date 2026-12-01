# 结果

这里记录论文发表的数字，以及本仓库已经完成的检查。完整 SFT → GRPO → 五集评测的新分数还没有产生。

## 论文 Table 1

百分制准确率。Fin-R1 平均 75.2，在表中排第二，FinQA 和 ConvFinQA 为表内最高。

| 模型 | 参数量 | FinQA | ConvFinQA | Ant-Finance | TFNS | Finance-Instruct-500k | 平均 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-R1 | 671B | 71.0 | 82.0 | 90.0 | 78.0 | 70.0 | 78.2 |
| Qwen2.5-32B-Instruct | 32B | 72.0 | 78.0 | 84.0 | 77.0 | 58.0 | 73.8 |
| DeepSeek-R1-Distill-Qwen-32B | 32B | 70.0 | 72.0 | 87.0 | 79.0 | 54.0 | 72.4 |
| Qwen2.5-14B-Instruct | 14B | 68.0 | 77.0 | 84.0 | 72.0 | 56.0 | 71.4 |
| DeepSeek-R1-Distill-Llama-70B | 70B | 68.0 | 74.0 | 84.0 | 62.0 | 56.0 | 69.2 |
| DeepSeek-R1-Distill-Qwen-14B | 14B | 62.0 | 73.0 | 82.0 | 65.0 | 49.0 | 66.2 |
| Qwen2.5-7B-Instruct | 7B | 60.0 | 66.0 | 85.0 | 68.0 | 49.0 | 65.6 |
| DeepSeek-R1-Distill-Qwen-7B | 7B | 55.0 | 62.0 | 71.0 | 60.0 | 42.0 | 58.0 |
| Fin-R1 | 7B | 76.0 | 85.0 | 81.0 | 71.0 | 62.9 | 75.2 |

## 论文 Table 2

| 模型 | FinQA | ConvFinQA | Ant-Finance | TFNS | Finance-Instruct-500k | 平均 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 60.0 | 66.0 | 85.0 | 68.0 | 49.0 | 65.6 |
| Fin-R1-Zero（只做 GRPO） | 62.1 | 76.3 | 72.2 | 70.9 | 57.6 | 67.8 |
| Fin-R1-SFT | 73.0 | 81.0 | 76.0 | 68.0 | 61.4 | 71.9 |
| Fin-R1 | 76.0 | 85.0 | 81.0 | 71.0 | 62.9 | 75.2 |

## 本仓库产物对应哪一列

| 要填的论文列 | 本仓库里看哪里 |
| --- | --- |
| Fin-R1-SFT | SFT checkpoint 起在 8801 端口后的五子集报告 |
| Fin-R1 | GRPO 正式 checkpoint 的五子集报告 |
| Fin-R1-Zero | 本仓库没有“跳过 SFT、直接 GRPO”的配置 |
| 每个子集分数 | `reports` 中该子集的 accuracy |
| 平均分 | 报告里的 `OVERALL`，五个子集非加权平均 |

样本 id 与论文未公开的测试名单不一定相同。GRPO 只用了两个数据集。因此即使 `Num=1000`，也应写成“协议对齐评测”，而不是“复现了 Table 1 的 75.2”。

## 2026-12-01 已通过的检查

这些检查验证流程可以跑通，不产生论文分数。

| 检查 | 结果 |
| --- | --- |
| 训练 / 评测重叠审计 | 通过，Finance / Ant / TFNS / FinQA / RL 重叠为 0 |
| SFT 冒烟，ZeRO-3，3 GPU，`max_steps=2` | 通过 |
| 评测离线冒烟 | 通过 |
| GRPO 格式奖励 | 通过 |
| `run_grpo_from_config.sh grpo_config.env --check` | 通过 |
| GRPO token 长度 | 通过，`over_limit=0`，train parquet 最长 3660，上限 4096 |
| 真实评测 `limit=1`，7B 在 8801，72B judge 在 8802 | 通过。当时被测模型是基座 Qwen2.5-7B-Instruct，不是 Fin-R1 |

那次在线冒烟在把 judge `max_tokens` 从 8192 改成 512 之后才成功。正式评测沿用 512。
