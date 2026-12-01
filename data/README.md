# data/

| 路径 | 内容 |
| --- | --- |
| `sft/dataset_info.json` | LlamaFactory 数据集注册表 |
| `eval/` | 五套评测 jsonl + `manifest.json` |
| `grpo/` | GRPO 用 parquet、quarantine、校验和 |
| `scripts/` | 去污染、重叠审计、数据重建脚本 |

## SFT 数据（外部目录）

1. 准备目录，并在 `environment/paths.env` 设置 `FINR1_SFT_DATA_DIR`。  
2. 放入下列文件（Alpaca 字段：`instruction` / `input` / `output`，`output` 含 `<think>` 与 `<answer>`）：

| 注册名 | 训练文件 |
| --- | --- |
| `finqa_sft` | `FinQA_SFT.json` |
| `convfinqa_sft` | `Convfinqa_SFT.json` |
| `ant_finance_sft` | `Ant_Finance_SFT_train.json` |
| `fincorpus_sft` | `FinCorpus_SFT.json` |
| `finpostgrad_sft` | `FinPostgrad_SFT.json` |
| `financeiq_sft` | `FinanceIQ_SFT.json` |
| `finance_instruct_sft` | `Finance_instruct_SFT_train.json` |
| `quant_trading_instruct_sft` | `Quant_Trading_Instruct_SFT.json` |
| `tfns_sft` | `TFNS_SFT_train.json` |

3. 安装注册表并审计：

```bash
cp data/sft/dataset_info.json "$FINR1_SFT_DATA_DIR"/dataset_info.json
python3 -m pip install -r environment/requirements-data.txt
python3 data/scripts/build_decontaminated_sft.py   # 若尚无 *_train.json
python3 data/scripts/audit_train_eval_overlap.py
```

`build_decontaminated_sft.py` 会从原始 `Finance_instruct_SFT.json` / `Ant_Finance_SFT.json` / `TFNS_SFT.json` 生成训练用 `*_train.json`，并写出 `decontamination_report.json`。原始文件保留，供评测 holdout 使用，不要再注册进训练。

## 评测数据（仓库内）

`data/eval/` 已包含五套各 1000 条样本与 `manifest.json`（固定 seed=42 与 SHA-256）。

| 子集 | 文件 | 打分方式 |
| --- | --- | --- |
| `finqa` | `finqa_test.jsonl` | LLM judge |
| `convfinqa` | `convfinqa_test.jsonl` | LLM judge |
| `ant_finance` | `ant_finance_test.jsonl` | 确定性标签 |
| `tfns` | `tfns_test.jsonl` | 确定性标签 |
| `finance_instruct_500k` | `finance_instruct_500k_test.jsonl` | LLM judge |

对比实验过程中不要重新生成这些文件。确需重建时：

```bash
python3 data/scripts/prepare_eval_data.py \
  --data-root /path/to/raw_sources \
  --finance-instruct-path /path/to/Finance_instruct_SFT.json \
  --output-dir data/eval
```

## GRPO 数据（仓库内）

verl 直接读取：

- `data/grpo/train.parquet`
- `data/grpo/val.parquet`

```bash
(cd data/grpo && sha256sum -c SHA256SUMS.txt)
```

从原始 RL JSON 重建（可选）：

```bash
# FINR1_RAW_DATA_ROOT 下需有 data-fin-r1-7b/RL_data 与 data-source/FinQA、ConvFinQA
python3 data/scripts/prepare_grpo_data.py --workspace "$FINR1_RAW_DATA_ROOT"
```
