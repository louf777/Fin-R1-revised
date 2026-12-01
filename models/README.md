# models/

本目录不存放权重文件。权重下载到 `environment/paths.env` 中配置的目录。

## 需要的模型

| 用途 | 模型 | 建议本地目录变量 | 下载 |
| --- | --- | --- | --- |
| SFT / GRPO 基座 | Qwen2.5-7B-Instruct | `FINR1_BASE_MODEL` | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) / [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct) |
| 评测 judge | Qwen2.5-72B-Instruct | `FINR1_JUDGE_WEIGHTS` | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct) / [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen2.5-72B-Instruct) |
| GRPO 准确率奖励 | DashScope `qwen-max` | 无需本地下载 | 设置 `DASHSCOPE_API_KEY` |

许可证均为 Apache-2.0（以模型卡为准）。

## 下载

```bash
# 先配置 paths.env 中的 FINR1_BASE_MODEL / FINR1_JUDGE_WEIGHTS
bash models/download_models.sh
```

未配置时，默认下载到仓库下：

- `external/models/Qwen2.5-7B-Instruct`
- `external/models/Qwen2.5-72B-Instruct`

## 校验

配置与权重索引的 SHA-256（用于确认下载的是同一布局，不逐分片校验）：

| 文件 | Qwen2.5-7B-Instruct | Qwen2.5-72B-Instruct |
| --- | --- | --- |
| `config.json` | `7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c` | `14ca217334fe0fd10148413592d68c99eeb33431ed89c1afa130fee560be2a29` |
| `generation_config.json` | `3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f` | `ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9` |
| `model.safetensors.index.json` | `624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028` | `6c1d85cad4513d35273d05a4c7206c04b4c8aea0ebd35ef2b26cb88ec56dfe66` |
| `tokenizer_config.json` | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` | 同左 |

```bash
bash models/checksum_identity.sh "$FINR1_BASE_MODEL"
bash models/checksum_identity.sh "$FINR1_JUDGE_WEIGHTS"

# 可选：校验全部 safetensors 分片
bash models/checksum_shards.sh "$FINR1_BASE_MODEL"
```

7B：4 个分片，约 15.2 GB。72B：37 个分片，约 145.4 GB。

## 训练产物

SFT / GRPO 输出目录由 `FINR1_SFT_OUTPUT`、`FINR1_GRPO_OUTPUT` 指定，默认在 `outputs/` 下。  
给 GRPO 或 vLLM 的路径必须是完整权重目录。
