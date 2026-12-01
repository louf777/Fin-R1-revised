# 修订范围说明

## 目录组成

- `training/llamafactory/`：SFT 冷启动配置与启动脚本（框架本身另行安装）
- `training/verl/`：GRPO（FinQA + ConvFinQA 方法对齐变体）
- `evaluation/evalscope/`：五数据集评测适配器
- `data/scripts/`：去污染与重叠审计

## SFT 与论文对齐结论（摘要）

- `FINR1_SFT_DATA_DIR` 下 9 个数据集已注册（路径写在本地 `environment/paths.env`）。
- **正式训练文件（去污染）**：`Finance_instruct_SFT_train.json` / `Ant_Finance_SFT_train.json` / `TFNS_SFT_train.json`（合计 **56,914**；仍缺 FinCUGE ≈2k，相对论文 60,091）。详见 `notes/DATA_DECONTAMINATION.md`。
- 冒烟：`training/llamafactory/smoke_sft.sh`（registry + overlap audit + `max_steps=2`）。
- 方法可对齐：基座 Qwen2.5-7B-Instruct、全参 SFT、CE on response、`<think>/<answer>`；超参主文未披露。

## GRPO accuracy judge（论文 §4.2）

- 论文：Qwen2.5-Max
- 当前默认：DashScope `qwen-max`（`training/verl/rewards/finr1_qwen_max_reward.py`）
- `R = R_format + R_accuracy`
- 数据范围：仅 FinQA + ConvFinQA 官方 train 衍生 parquet，须报告为双数据集变体

## 评测侧

- 五子集各 1000 条，SHA 与 `manifest.json` 一致。
- 评测 judge 默认本地 **Qwen2.5-72B-Instruct**（与论文评测/过滤角色一致，**不同于** GRPO 的 Max）。
- **`FINR1_JUDGE_MAX_TOKENS` 默认 512**（勿等于 vLLM `max_model_len`）。
- 离线冒烟：`bash evaluation/evalscope/smoke_test.sh`。

## 备选

- `training/verl/rewards/finr1_qwen72b_local_reward.py` + `inference/vllm/serve_judge.sh`：本地 72B 作 GRPO accuracy，**非**论文默认
