# Data

Evaluation sets and GRPO training files ship in this repository. Raw SFT JSON stays outside git.

## Layout

| Path | Role |
| --- | --- |
| `sft/dataset_info.json` | LlamaFactory registry. Training must use the three `*_train.json` files |
| `eval/` | Five subsets × 1000 rows + `manifest.json` |
| `grpo/` | FinQA + ConvFinQA verl parquet（训练用）、quarantine、audit 与 SHA-256 |
| `scripts/` | Decontamination, overlap audit, eval/GRPO rebuild helpers |

## SFT (external)

Set `FINR1_SFT_DATA_DIR` in `environment/paths.env`. Default fallback: `external/data/SFT_data`.

Copy the registry, then audit:

```bash
cp data/sft/dataset_info.json "$FINR1_SFT_DATA_DIR"/dataset_info.json
python3 data/scripts/build_decontaminated_sft.py   # if train splits are missing
python3 data/scripts/audit_train_eval_overlap.py
```

| Registry name | Training file | Notes |
| --- | --- | --- |
| `finqa_sft` | `FinQA_SFT.json` | kept |
| `convfinqa_sft` | `Convfinqa_SFT.json` | kept |
| `ant_finance_sft` | `Ant_Finance_SFT_train.json` | eval question overlap removed |
| `fincorpus_sft` | `FinCorpus_SFT.json` | kept |
| `finpostgrad_sft` | `FinPostgrad_SFT.json` | kept |
| `financeiq_sft` | `FinanceIQ_SFT.json` | kept |
| `finance_instruct_sft` | `Finance_instruct_SFT_train.json` | full 10% holdout prompt groups removed |
| `quant_trading_instruct_sft` | `Quant_Trading_Instruct_SFT.json` | kept |
| `tfns_sft` | `TFNS_SFT_train.json` | one colliding tweet removed |

After decontamination: **56,914** rows (from 58,091, drop 1,177). Keep original `*_SFT.json` for eval holdout construction; do not register them for training. Details: [docs/DATA_DECONTAMINATION.md](../docs/DATA_DECONTAMINATION.md).

## Evaluation (in repo)

`manifest.json` fixes seed 42 and per-file SHA-256 for protocol `finr1_paper_eval` v1.4.

| Subset | File | Split | Scoring |
| --- | --- | --- | --- |
| `finqa` | `finqa_test.jsonl` | official test → 1000 | 72B answer equivalence |
| `convfinqa` | `convfinqa_test.jsonl` | `dev_turn` → 1000 | 72B answer equivalence |
| `ant_finance` | `ant_finance_test.jsonl` | public labeled → 1000 | deterministic labels |
| `tfns` | `tfns_test.jsonl` | `valid` → 1000 | deterministic labels |
| `finance_instruct_500k` | `finance_instruct_500k_test.jsonl` | 1000 from 10% holdout | 72B answer equivalence |

Do not regenerate these files mid-comparison.

## GRPO (in repo)

`data/grpo/train.parquet` and `val.parquet` are the files verl reads. Human-readable JSONL dumps are intentionally not shipped; rebuild them with `prepare_grpo_data.py` if you need inspection copies.

```bash
python3 -m pip install -r environment/requirements-data.txt
(cd data/grpo && sha256sum -c SHA256SUMS.txt)
```

Rebuilding requires `FINR1_RAW_DATA_ROOT` with:

- `data-fin-r1-7b/RL_data/FinQA_RL.json`
- `data-fin-r1-7b/RL_data/Convfinqa_RL.json`
- `data-source/FinQA/dataset`
- `data-source/ConvFinQA/data`

Prefer the audited parquet already in the repository unless you intentionally refresh the protocol.
