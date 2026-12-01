# Models

Weights are not stored in git. Download them into the paths set in `environment/paths.env`.

## Public checkpoints

| Role | Model | Params | Default local path | Download |
| --- | --- | --- | --- | --- |
| SFT / GRPO base | Qwen2.5-7B-Instruct | 7.61B | `external/models/Qwen2.5-7B-Instruct` | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) / [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct) |
| Eval / filtering judge | Qwen2.5-72B-Instruct | 72B | `external/models/Qwen2.5-72B-Instruct` | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct) / [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen2.5-72B-Instruct) |
| GRPO accuracy judge | Qwen2.5-Max | API | DashScope id `qwen-max` | No local weights; set `DASHSCOPE_API_KEY` |

Both Qwen2.5 weight releases are Apache-2.0. Cards report `torch_dtype: bfloat16`.

```bash
bash models/download_models.sh
bash models/checksum_identity.sh "$FINR1_BASE_MODEL"
bash models/checksum_identity.sh "$FINR1_JUDGE_WEIGHTS"
```

## Identity checksums

These SHA-256 digests cover config and weight-index files from the laboratory copy. They identify the checkpoint layout; they do not hash every shard. 7B: 4 shards, 15,231,271,888 bytes. 72B: 37 shards, 145,412,519,312 bytes.

| File | Qwen2.5-7B-Instruct | Qwen2.5-72B-Instruct |
| --- | --- | --- |
| `config.json` | `7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c` | `14ca217334fe0fd10148413592d68c99eeb33431ed89c1afa130fee560be2a29` |
| `generation_config.json` | `3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f` | `ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9` |
| `model.safetensors.index.json` | `624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028` | `6c1d85cad4513d35273d05a4c7206c04b4c8aea0ebd35ef2b26cb88ec56dfe66` |
| `tokenizer_config.json` | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` | same as 7B |

Full shard hashing:

```bash
bash models/checksum_shards.sh /path/to/model
```

## Training outputs

Write SFT and GRPO checkpoints under `FINR1_SFT_OUTPUT` / `FINR1_GRPO_OUTPUT` (default `outputs/`). GRPO must read a directory with full weights and `config.json`, not a LoRA-only adapter folder.
