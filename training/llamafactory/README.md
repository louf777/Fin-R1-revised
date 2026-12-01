# training/llamafactory/

全参 SFT。需先安装 LlamaFactory（`bash environment/install_llamafactory.sh`）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `configs/qwen25_7b_full_sft.yaml` | 正式训练超参模板（启动脚本会覆盖路径与种子） |
| `configs/qwen25_7b_full_sft_smoke.yaml` | 短跑配置（`max_steps=2`） |
| `ds_z3_config.json` | DeepSpeed ZeRO-3 |
| `train.sh` | 正式启动 |
| `smoke_sft.sh` | 注册表检查 + 重叠审计 + 2-step 训练 |

## 运行前

1. `environment/paths.env` 中配置 `FINR1_BASE_MODEL`、`FINR1_SFT_DATA_DIR`、`FINR1_SFT_OUTPUT`。  
2. `FINR1_SFT_DATA_DIR` 已放入去污染训练文件，并复制了 `data/sft/dataset_info.json`。  
3. `llamafactory-cli` 在 PATH 中。

## 命令

```bash
# 短跑（可选）
CUDA_VISIBLE_DEVICES=0,1,2 bash training/llamafactory/smoke_sft.sh

# 正式训练
SEED=46 GPU_IDS=0,1,2,3,4,5,6,7 bash training/llamafactory/train.sh
```

常用覆盖：

```bash
SEED=44 \
GPU_IDS=0,1,2,3 \
FINR1_SFT_OUTPUT=/absolute/path/to/outputs/sft/seed44 \
bash training/llamafactory/train.sh
```

可选 SwanLab：`USE_SWANLAB=true` 且导出 `SWANLAB_API_KEY`。

## 超参摘要

| 项 | 值 |
| --- | --- |
| 方法 | full SFT，`template: qwen`，只训回答 token |
| `cutoff_len` | 15000 |
| 学习率 | 5e-6，cosine，warmup 0.03，2 epoch |
| batch | 每卡 1，梯度累积 8 |
| 精度 | bf16 + ZeRO-3；yaml 请求 FlashAttention 2 |

若 FlashAttention 安装失败，把 yaml 中 `flash_attn: fa2` 改为 `disabled` 后再训。
