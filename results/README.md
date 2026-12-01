# 结果

这里记录论文发表的数字、本仓库冒烟检查，以及评测报告字段说明。完整 SFT → GRPO → 五集评测的新分数需要你本地跑完后再填。

## 论文 Table 1

百分制准确率。Fin-R1 平均 75.2。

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
| 每个子集分数 | `reports/<model>/finr1_paper_eval.json` 中该子集 accuracy |
| 平均分 | 报告里的 `OVERALL`，五个子集非加权平均 |

字段示意见 [`examples/finr1_paper_eval.schema.example.json`](examples/finr1_paper_eval.schema.example.json)。真实运行还会写出 `reviews/`、`predictions/`、`configs/`。

## 报告使用规则

1. 每个子集必须 `Num=1000`，否则分数不可与论文表对比。  
2. EvalScope 可能输出 `[0,1]` 区间；论文表是百分制，需要 ×100。  
3. 离线 `smoke_test.sh` 的 MockLLM 分数不是模型准确率。  
4. GRPO 仅 FinQA+ConvFinQA，样本 ID 也可能与论文未公开名单不同；报告时写“协议对齐评测”。

## 已通过的流水线检查

| 检查 | 结果 |
| --- | --- |
| 训练 / 评测重叠审计 | 通过 |
| SFT 冒烟（ZeRO-3，`max_steps=2`） | 通过（实验室联调） |
| 评测离线冒烟 | 通过 |
| GRPO 格式奖励 / `--check` / token 长度 | 通过 |
| 真实评测 `limit=1`（基座 7B + 本地 72B judge） | 通过；当时不是 Fin-R1 训练产物 |

正式复现分数需用去污染数据重新完整跑完 SFT → GRPO → 五集评测后再写入本目录。
