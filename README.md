# Fin-R1 Reproduction

论文 *Fin-R1: A Large Language Model for Financial Reasoning through Reinforcement Learning* 的**方法对齐**复现仓库。相关代码发布：[SUFE-AIFLM-Lab/Fin-R1](https://github.com/SUFE-AIFLM-Lab/Fin-R1)。

这不是论文 checkpoint 的比特级重跑。对齐边界见 [docs/SCOPE.md](docs/SCOPE.md)。

## 流水线

```text
Qwen2.5-7B-Instruct
        │
        ▼
SFT（LlamaFactory，9 个去污染数据集，56,914 条）
        │
        ▼
GRPO（verl，仅 FinQA + ConvFinQA；R_format + DashScope qwen-max）
        │
        ▼
五数据集评测（EvalScope finr1_paper_eval v1.4，各 1000）
        开放题 judge：本地 Qwen2.5-72B-Instruct
```

论文 Table 1 中 Fin-R1 平均分为 **75.2**。那是论文报告值，不是本仓库已经跑完的端到端分数。结果对应关系见 [results/README.md](results/README.md)。

| 项目 | 论文 | 本仓库 |
| --- | --- | --- |
| SFT 数据 | Fin-R1-Data 60,091，含 FinCUGE | 去污染后 56,914，缺 FinCUGE，无蒸馏链路 |
| GRPO 数据 | 论文 RL 集 | 仅 FinQA + ConvFinQA |
| GRPO 准确率 judge | Qwen2.5-Max | DashScope `qwen-max` |
| 评测 judge | Qwen2.5-72B-Instruct | 本地同一模型 |
| Finance-Instruct 划分 | 分层 10% | 固定 seed-42 SHA holdout |
| GRPO 超参 | 主文未披露 | `training/verl/` 中的工程选择 |

Judge 角色不要互换：GRPO 用 `qwen-max`，评测用本地 72B。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `models/` | 下载与校验脚本（权重不进 Git） |
| `data/` | 评测 jsonl、GRPO parquet、SFT 注册表、预处理脚本 |
| `training/llamafactory/` | SFT 配置与启动脚本 |
| `training/verl/` | GRPO 配置、奖励函数、启动脚本 |
| `inference/vllm/` | 被测模型与 72B judge 的 vLLM 启动脚本 |
| `evaluation/evalscope/` | 论文评测适配器、Prompt、运行脚本 |
| `environment/` | 依赖说明、安装脚本、Dockerfile |
| `results/` | 论文表与冒烟检查对应说明 |
| `docs/` | 对齐边界、去污染、可选本机备注 |
| `external/` | 权重 / 原始 SFT JSON 的本地占位（忽略提交） |
| `outputs/` | 训练与评测输出（忽略提交） |
| `third_party/` | 克隆的 LlamaFactory / verl / EvalScope（忽略提交） |

克隆体积约 **40 MB**，主要是评测 jsonl 和 GRPO parquet。

## 快速开始

```bash
git clone https://github.com/louf777/Fin-R1-revised.git
cd Fin-R1-revised

cp environment/paths.env.example environment/paths.env
# 编辑其中的绝对路径

bash environment/install_llamafactory.sh
bash environment/install_verl.sh
bash evaluation/evalscope/install.sh

bash models/download_models.sh
cp data/sft/dataset_info.json "$FINR1_SFT_DATA_DIR"/dataset_info.json
python3 data/scripts/audit_train_eval_overlap.py
```

密钥只放环境变量：

```bash
export DASHSCOPE_API_KEY=your_dashscope_key
export FINR1_API_KEY=EMPTY
export FINR1_JUDGE_API_KEY=EMPTY
```

### 复现命令

任一步冒烟失败就停止。

```bash
python3 data/scripts/audit_train_eval_overlap.py

CUDA_VISIBLE_DEVICES=0,1,2 bash training/llamafactory/smoke_sft.sh
SEED=46 GPU_IDS=0,1,2,3,4,5,6,7 bash training/llamafactory/train.sh

cd training/verl
export FINR1_GRPO_MODEL=/path/to/sft_checkpoint
bash run_grpo_from_config.sh grpo_config.env --check
python3 smoke_test_judge.py
bash run_grpo_from_config.sh grpo_config_full.env

MODEL_PATH=/path/to/final_checkpoint bash inference/vllm/serve_model.sh
CUDA_VISIBLE_DEVICES=1,2,3,4 TP_SIZE=4 bash inference/vllm/serve_judge.sh

cd evaluation/evalscope
cp eval.env.example eval.env
bash smoke_test.sh
FINR1_LIMIT=2 bash run_eval.sh
bash run_eval.sh
```

正式对比要求每个子集 `Num=1000`。`FINR1_JUDGE_MAX_TOKENS` 保持 512。

上传前自检：

```bash
bash scripts/check_repo.sh
```

## 环境

详见 [environment/README.md](environment/README.md)。已核对：LlamaFactory 0.9.6.dev0、verl 0.10.0.dev、vLLM 0.24.0、EvalScope 适配器 v1.4。

## 许可与引用

Apache-2.0。见 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[CITATION.cff](CITATION.cff)。贡献说明见 [CONTRIBUTING.md](CONTRIBUTING.md)。
