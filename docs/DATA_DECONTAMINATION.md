# Fin-R1 训练/评测去污染修改说明

日期：2026-12-01  
范围：`JASA-Reproduction` + `FINR1_SFT_DATA_DIR`（本机路径写在 gitignored 的 `environment/paths.env`）

## 1. 问题与论文逻辑

论文 §5.1：

- Finance-Instruct-500k：在全量上做 **custom 10% test subset**，再评测；
- 其余四集：随机抽至多 1000 条测试。

本地原先把完整 `Finance_instruct_SFT.json` / `Ant_Finance_SFT.json` 直接用于 SFT，同时评测集又从同源材料抽样，导致：

| 评测集 | 污染情况 |
|--------|----------|
| Finance-Instruct | 评测 1000 条全部落在 SFT 文件内（精确 prompt 泄漏） |
| Ant-Finance | ~560/1000 题干与 SFT 重合（同源公开标注） |
| TFNS | 1 条推文精确重合 |

**处理原则（与论文一致）：评测子集保持不变；从训练数据中剔除评测 holdout / 重叠样本。**

## 2. 具体修改

### 2.1 新增脚本

- `data/scripts/build_decontaminated_sft.py`  
  - Finance-Instruct：按与 `prepare_data.finance_instruct_rows` 相同的 seed=42 SHA holdout，剔除 **整个 10% holdout 的 prompt 组**（含同 prompt 副本，不只 1000 条 representative）。  
  - Ant-Finance：按归一化题干，剔除与 `ant_finance_test.jsonl` 重叠的 SFT 行。  
  - TFNS：剔除与 `tfns_test.jsonl` 精确重合的 1 条。  
  - 写出：  
    - `Finance_instruct_SFT_train.json`（10206）  
    - `Ant_Finance_SFT_train.json`（960）  
    - `TFNS_SFT_train.json`（2450）  
    - `decontamination_report.json`
- `data/scripts/audit_train_eval_overlap.py`：对注册的训练文件与五套评测 / RL parquet 做重叠审计，失败即非 0 退出。

### 2.2 注册表

`FINR1_SFT_DATA_DIR/dataset_info.json`（及仓库内 `data/sft/dataset_info.json`）改为：

- `finance_instruct_sft` → `Finance_instruct_SFT_train.json`
- `ant_finance_sft` → `Ant_Finance_SFT_train.json`
- `tfns_sft` → `TFNS_SFT_train.json`

原始 `*_SFT.json` **保留不动**，继续作为评测 holdout 的源文件。

### 2.3 评测准备代码

`data/scripts/prepare_eval_data.py` 的 `paper_disclosure_gap` 注明：训练必须使用上述 `*_train.json`。

评测 jsonl **未改**（五集各 1000，`manifest.json` SHA 不变），保证与既有评测协议可对比。

### 2.4 SFT 冒烟

`training/llamafactory/smoke_sft.sh` 增加：校验 train 文件名 + 运行 overlap audit，再做 2-step GPU 训练。

## 3. 去污染后规模

| 数据集 | 原 SFT | 训练用 | 剔除 |
|--------|--------|--------|------|
| Finance-Instruct | 11300 | 10206 | 1094（1037 holdout prompts + 同 prompt 副本） |
| Ant-Finance | 1548 | 960 | 588 |
| TFNS | 2451 | 2450 | 1 |
| 全部 9 集合计 | 58091 | **56914** | 1177 |

## 4. 与论文仍存在的已知差距（非本修补范围）

1. Finance-Instruct 源是本地 11300 条 SFT 文件，不是完整 500k；holdout 为 SHA 排序而非论文 “stratified sampling”。  
2. 仍缺 FinCUGE，总量约 57k vs 论文 60,091。  
3. Ant / ConvFinQA 使用公开 labeled / `dev_turn` 替代不可得的私有测试标注。  
4. GRPO 本地变体仅 FinQA+ConvFinQA；超参主文未披露。  
5. 无 DeepSeek-R1 蒸馏复现链路。

## 5. 复现检查清单（代码侧）

已核对：

- [x] SFT 注册指向去污染 train 文件  
- [x] `audit_train_eval_overlap.py`：Finance/Ant/TFNS/FinQA/RL 重叠为 0  
- [x] 评测仍从原始 `Finance_instruct_SFT.json` 构造 holdout（train 不含该 holdout）  
- [x] GRPO accuracy 默认 `qwen-max`；评测 judge 默认本地 72B  
- [x] SFT / eval smoke 脚本已迁到本仓库的 `training/` 与 `evaluation/`

建议每次改数据后执行：

```bash
python3 data/scripts/build_decontaminated_sft.py
python3 data/scripts/audit_train_eval_overlap.py
bash training/llamafactory/smoke_sft.sh          # CUDA_VISIBLE_DEVICES=0,1,2
bash evaluation/evalscope/smoke_test.sh
cd training/verl
python3 - <<'PY'
from rewards.finr1_qwen_max_reward import _format_parts
assert _format_parts('<think>a</think><answer>1</answer>')[0] == 1.0
print('format ok')
PY
export DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-your_key}"
bash run_grpo_from_config.sh grpo_config.env --check
```

## 6. 不要做的事

- 不要用原始 `Finance_instruct_SFT.json` / `Ant_Finance_SFT.json` / `TFNS_SFT.json` 再注册进正式训练。  
- 不要在模型对比中途重新 `prepare_data.py` 改评测样本（`manifest.json` 需固定）。  
- 不要把去污染后的分数表述为“与论文比特级一致复现”。

## 7. 本次联调发现并已修复的复现错误

1. **Finance-Instruct 同 prompt 副本泄漏**：仅剔除 holdout representative index 不够；必须按 holdout `prompt_sha256` 剔除整组。  
2. **`check_token_lengths.py`**：新版 transformers 返回 `BatchEncoding`，`len(encoding)==2` 会误报；已改为读 `input_ids`（修复后 train parquet max=3660 < 4096）。  
3. **`grpo_config*.env` source 清空密钥**：`DASHSCOPE_API_KEY=` 会覆盖预导出环境变量；已改为 `"${DASHSCOPE_API_KEY:-}"`。  
4. **评测 judge `max_tokens=8192`**：与 vLLM `max_model_len=8192` 冲突导致输入预算为 0、全部 LLM judge 失败；默认改为 **512**（`eval.env` / `run_eval.py`）。

## 8. 联调测试结果（GPU 0/1/2，2026-12-01）

| 测试 | 结果 |
|------|------|
| `audit_train_eval_overlap.py` | PASS（Finance/Ant/TFNS/FinQA/RL 重叠 0） |
| `LlamaFactory/smoke_sft.sh`（ZeRO-3, 3 GPU, max_steps=2） | PASS |
| `finr1_evalscope/smoke_test.sh`（mock） | PASS |
| GRPO format reward 单测 | PASS |
| `run_grpo_from_config.sh grpo_config.env --check` | PASS |
| `check_token_lengths.py` | PASS（over_limit=0） |
| 真实评测 limit=1：7B@8801 + 72B judge@8802 | PASS（五子集 Num=5；修 max_tokens 后） |

说明：真实评测用的是基座 Qwen2.5-7B-Instruct 冒烟，不是完整 Fin-R1 训练产物；正式复现分数需用去污染后数据重新完整 SFT→GRPO 再评。
