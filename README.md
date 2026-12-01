# Fin-R1-revised

金融推理模型训练与评测流水线：SFT → GRPO → vLLM 部署 → EvalScope 评测。

## 目录结构

```text
README.md
models/                 # 模型说明、下载与校验
data/                   # 评测数据、GRPO 数据、SFT 注册表与预处理
training/
  llamafactory/         # SFT 配置与启动脚本
  verl/                 # GRPO 配置、Reward、启动脚本
inference/
  vllm/                 # 模型与 judge 的 vLLM 部署脚本
evaluation/
  evalscope/            # 评测配置、Prompt、Benchmark、结果入口
environment/            # 依赖、安装脚本、Dockerfile、路径模板
LICENSE
CITATION.cff
```

权重与原始 SFT JSON 不进入 Git，放在你本机的外部目录中，通过 `environment/paths.env` 配置。

## 0. 准备环境

```bash
git clone https://github.com/louf777/Fin-R1-revised.git
cd Fin-R1-revised

cp environment/paths.env.example environment/paths.env
# 按下面说明编辑 paths.env 中的绝对路径

python3 -m pip install -r environment/requirements-data.txt
bash environment/install_llamafactory.sh
bash environment/install_verl.sh
bash evaluation/evalscope/install.sh
```

软件版本与硬件建议见 [environment/README.md](environment/README.md)。

### 配置 `environment/paths.env`

复制模板后，至少填写：

| 变量 | 含义 |
| --- | --- |
| `FINR1_BASE_MODEL` | Qwen2.5-7B-Instruct 权重目录 |
| `FINR1_JUDGE_WEIGHTS` | Qwen2.5-72B-Instruct 权重目录（评测 judge） |
| `FINR1_SFT_DATA_DIR` | 含 9 个 SFT JSON + `dataset_info.json` 的目录 |
| `FINR1_SFT_OUTPUT` | SFT 输出目录 |
| `FINR1_GRPO_MODEL` | GRPO 起始 checkpoint（通常等于 SFT 输出） |
| `FINR1_GRPO_OUTPUT` / `FINR1_GRPO_OUTPUT_FULL` | GRPO 输出目录 |

若不创建 `paths.env`，脚本会默认使用仓库下的 `external/` 与 `outputs/`。请先把权重和数据放到对应位置，或显式写绝对路径。

密钥只放环境变量，不要写入仓库文件：

```bash
export DASHSCOPE_API_KEY=your_key          # GRPO 准确率奖励（DashScope qwen-max）
export FINR1_API_KEY=EMPTY                 # 本地 vLLM 可填 EMPTY
export FINR1_JUDGE_API_KEY=EMPTY
```

## 1. 数据与模型

### 1.1 下载模型

```bash
bash models/download_models.sh
bash models/checksum_identity.sh "$FINR1_BASE_MODEL"
bash models/checksum_identity.sh "$FINR1_JUDGE_WEIGHTS"
```

说明见 [models/README.md](models/README.md)。

### 1.2 准备 SFT 数据

1. 将 9 个 SFT JSON 放到 `FINR1_SFT_DATA_DIR`。  
2. 复制注册表：

```bash
cp data/sft/dataset_info.json "$FINR1_SFT_DATA_DIR"/dataset_info.json
```

3. 若需要从原始文件生成去污染训练切分：

```bash
python3 data/scripts/build_decontaminated_sft.py
python3 data/scripts/audit_train_eval_overlap.py
```

评测集与 GRPO parquet 已在 `data/eval/`、`data/grpo/`。细节见 [data/README.md](data/README.md)。

## 2. SFT（LlamaFactory）

```bash
# 可选：短跑确认环境（2 step）
CUDA_VISIBLE_DEVICES=0,1,2 bash training/llamafactory/smoke_sft.sh

# 正式训练
SEED=46 GPU_IDS=0,1,2,3,4,5,6,7 bash training/llamafactory/train.sh
```

训练结束后，把完整 Hugging Face checkpoint 路径写入 `paths.env` 的 `FINR1_GRPO_MODEL`（需含 `config.json` 与完整权重，不能是仅 LoRA 目录）。

配置与超参见 [training/llamafactory/README.md](training/llamafactory/README.md)。

## 3. GRPO（verl）

```bash
cd training/verl
export DASHSCOPE_API_KEY=your_key

# 配置检查（不启动训练）
bash run_grpo_from_config.sh grpo_config.env --check

# 正式训练（推荐）
bash run_grpo_from_config.sh grpo_config_full.env
```

- 默认奖励：`rewards/finr1_qwen_max_reward.py`（格式分 + DashScope `qwen-max` 准确分）  
- Pilot 配置：`grpo_config.env`；正式配置：`grpo_config_full.env`  
- 换种子：`DATA_SEED=44 bash run_grpo_from_config.sh grpo_config_full.env`

说明见 [training/verl/README.md](training/verl/README.md)。

## 4. vLLM 部署（推理服务）

评测通过 OpenAI 兼容接口访问模型，需先起两个服务。

```bash
# 被测模型（把路径换成 SFT 或 GRPO 最终权重）
MODEL_PATH=/path/to/final_checkpoint \
  CUDA_VISIBLE_DEVICES=0 \
  bash inference/vllm/serve_model.sh
# 默认端口 8801，served-model-name=fin-r1-7b

# 评测 judge
CUDA_VISIBLE_DEVICES=1,2,3,4 TP_SIZE=4 \
  bash inference/vllm/serve_judge.sh
# 默认端口 8802，served-model-name=Qwen2.5-72B-Instruct
```

推理参数与注意点见 [inference/vllm/README.md](inference/vllm/README.md)。  
评测侧 `FINR1_JUDGE_MAX_TOKENS` 默认 **512**，必须小于 judge 的 `max_model_len`（常见 8192）。

## 5. 评测（EvalScope）

```bash
cd evaluation/evalscope
cp eval.env.example eval.env
# 确认 FINR1_API_URL / FINR1_JUDGE_API_URL 与上面的端口一致

# 可选：离线冒烟（不访问模型，只验证数据与适配器）
bash smoke_test.sh

# 小流量连通性检查
FINR1_LIMIT=2 bash run_eval.sh

# 全量 5×1000
bash run_eval.sh
```

输出目录默认：`evaluation/evalscope/outputs/finr1_paper_eval_<UTC>/`  
其中 `reports/` 为汇总，`reviews/` 为逐题结果，`predictions/` 为模型输出。  
正式结果要求每个子集 `Num=1000`。

Prompt、打分规则与配置见 [evaluation/evalscope/README.md](evaluation/evalscope/README.md)。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)、[NOTICE](NOTICE)。引用信息见 [CITATION.cff](CITATION.cff)。
