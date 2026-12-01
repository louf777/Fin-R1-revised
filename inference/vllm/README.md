# 推理（vLLM）

评测不在训练进程里做，而是打 OpenAI 兼容接口。实验室 GRPO 环境中的 vLLM 版本是 **0.24.0**（torch 2.11.0+cu130）。

| 服务 | 脚本 | 默认端口 | 默认模型名 |
| --- | --- | --- | --- |
| 被测 Fin-R1 | `serve_model.sh` | 8801 | `fin-r1-7b` |
| 评测 judge | `serve_judge.sh` | 8802 | `Qwen2.5-72B-Instruct` |

```bash
MODEL_PATH=/path/to/checkpoint CUDA_VISIBLE_DEVICES=0 \
  bash inference/vllm/serve_model.sh

CUDA_VISIBLE_DEVICES=1,2,3,4 TP_SIZE=4 \
  bash inference/vllm/serve_judge.sh
```

被测模型的生成参数不在 vLLM 启动脚本里，而在评测配置中：温度 0.6、`max_tokens=4096`、seed 42。见 `evaluation/evalscope/run_eval.py`。

Judge 服务的 `max_model_len` 默认 8192。评测请求的 `FINR1_JUDGE_MAX_TOKENS` 必须明显更小，默认 512。两者相等时，输入预算变成 0，开放题会全部失败。

`judge.env.example` 是评测和可选本地奖励共用的端点变量。GRPO 的论文默认奖励不读这个文件，它走 DashScope `qwen-max`。
