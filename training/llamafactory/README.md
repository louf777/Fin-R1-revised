# SFT（LlamaFactory）

全参微调 Qwen2.5-7B-Instruct。框架版本 **0.9.6.dev0**，不随本仓库分发。安装见 [environment/README.md](../../environment/README.md)。

## 文件

| 文件 | 作用 |
| --- | --- |
| `configs/qwen25_7b_full_sft.yaml` | 正式超参。`train.sh` 会覆盖模型路径、数据目录、DeepSpeed 配置、输出目录和种子 |
| `configs/qwen25_7b_full_sft_smoke.yaml` | `max_steps=2`，`cutoff_len=2048`，输出到 `/tmp/finr1_sft_smoke_qwen25_7b` |
| `ds_z3_config.json` | DeepSpeed ZeRO-3 |
| `train.sh` | 正式启动 |
| `smoke_sft.sh` | 注册表检查、重叠审计、2 step 训练 |

## 正式超参

这些值来自 `qwen25_7b_full_sft.yaml`，论文主文没有披露对应超参。

| 项 | 值 |
| --- | --- |
| 基座 | Qwen2.5-7B-Instruct |
| 方法 | `finetuning_type: full`，`stage: sft`，`template: qwen` |
| 损失 | 只在回答 token 上计算（`train_on_prompt: false`） |
| 长度 | `cutoff_len: 15000`，不 packing |
| 优化 | AdamW fused，学习率 `5e-6`，cosine，warmup 0.03，权重衰减 0.1，2 epoch |
| batch | 每卡 1，梯度累积 8 |
| 精度 | bf16，gradient checkpointing，FlashAttention 2 |
| 并行 | DeepSpeed ZeRO-3 |
| 种子 | 由 `SEED` 决定，默认 46 |

数据集列表与 `data/sft/dataset_info.json` 一致，共 9 个。其中 Finance-Instruct、Ant-Finance、TFNS 必须指向 `*_train.json`。

## 命令

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash training/llamafactory/smoke_sft.sh
SEED=46 GPU_IDS=0,1,2,3,4,5,6,7 bash training/llamafactory/train.sh
SEED=44 GPU_IDS=4,5,6,7 FINR1_SFT_OUTPUT="$FINR1_OUTPUT_ROOT/sft/qwen25_7b_full_sft_seed44" \
  bash training/llamafactory/train.sh
```

SwanLab 默认关闭。需要云端记录时设置 `USE_SWANLAB=true` 和 `SWANLAB_API_KEY`。

yaml 请求 `flash_attn: fa2`。若当前 torch 没有匹配的 FlashAttention 2，先安装对应 wheel，或把该项改为 `disabled`。精度和数据配方不变。
