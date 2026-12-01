# inference/vllm/

用 vLLM 提供 OpenAI 兼容 Chat Completions，供评测与（可选）本地奖励调用。

## 服务

| 脚本 | 默认端口 | 默认 served-model-name | 作用 |
| --- | --- | --- | --- |
| `serve_model.sh` | 8801 | `fin-r1-7b` | 被测模型 |
| `serve_judge.sh` | 8802 | `Qwen2.5-72B-Instruct` | 评测 judge |

## 启动被测模型

```bash
# 在 paths.env 中也可设置 FINR1_GRPO_MODEL / FINR1_SERVE_MODEL
MODEL_PATH=/absolute/path/to/checkpoint \
  CUDA_VISIBLE_DEVICES=0 \
  bash inference/vllm/serve_model.sh
```

常用环境变量：`PORT`、`TP_SIZE`、`MAX_MODEL_LEN`、`GPU_MEMORY_UTILIZATION`、`SERVED_MODEL_NAME`、`VLLM_BIN`。

## 启动 judge

```bash
# 默认读取 FINR1_JUDGE_WEIGHTS
CUDA_VISIBLE_DEVICES=1,2,3,4 TP_SIZE=4 \
  bash inference/vllm/serve_judge.sh
```

显存不足时减小 `TP_SIZE` 并调整 `CUDA_VISIBLE_DEVICES`。

## 与评测的衔接

1. `evaluation/evalscope/eval.env` 中：  
   - `FINR1_API_URL=http://127.0.0.1:8801/v1`  
   - `FINR1_JUDGE_API_URL=http://127.0.0.1:8802/v1`  
   - `FINR1_MODEL` / `FINR1_JUDGE_MODEL` 必须与 `--served-model-name` 一致  
2. 被测模型生成参数在 `evaluation/evalscope/run_eval.py`：温度 0.6，`max_tokens=4096`，seed 42。  
3. Judge 请求 `FINR1_JUDGE_MAX_TOKENS=512`，须明显小于服务端 `max_model_len`。

`judge.env.example` 提供了端点变量别名，可按需 `source`。
