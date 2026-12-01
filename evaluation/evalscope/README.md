# evaluation/evalscope/

五数据集评测。先安装：

```bash
bash evaluation/evalscope/install.sh
```

会创建 `.venv`、安装 EvalScope，并写入本仓库的 `finr1_paper_eval` 适配器。

## 文件

| 文件 | 作用 |
| --- | --- |
| `adapter/finr1_paper_eval/` | Benchmark、答案抽取、Prompt、打分逻辑 |
| `run_eval.py` / `run_eval.sh` | 正式评测入口 |
| `eval.env.example` | 服务地址与协议参数模板 |
| `smoke_test.sh` | 离线检查数据 SHA 与适配器（不访问模型） |

数据目录默认：`data/eval/`。

## 配置

```bash
cd evaluation/evalscope
cp eval.env.example eval.env
```

至少确认：

```bash
FINR1_MODEL=fin-r1-7b
FINR1_API_URL=http://127.0.0.1:8801/v1
FINR1_API_KEY=EMPTY

FINR1_JUDGE_MODEL=Qwen2.5-72B-Instruct
FINR1_JUDGE_API_URL=http://127.0.0.1:8802/v1
FINR1_JUDGE_API_KEY=EMPTY

FINR1_JUDGE_REPEATS=3
FINR1_JUDGE_AGGREGATION=majority_vote
FINR1_JUDGE_MAX_TOKENS=512
```

先启动 [inference/vllm](../../inference/vllm/README.md) 中的两个服务。

## 运行

```bash
# 可选离线冒烟
bash smoke_test.sh

# 小流量
FINR1_LIMIT=2 bash run_eval.sh

# 全量
bash run_eval.sh
```

输出：`outputs/finr1_paper_eval_<UTC>/`

- `reports/`：准确率汇总  
- `reviews/`：逐题评分  
- `predictions/`：模型原始输出  

每个子集正式结果应满足 `Num=1000`。

## Prompt 与指标

- 被测模型系统提示要求 `<think>...</think><answer>...</answer>`。  
- 答案抽取：最后一个 `<answer>`；优先其中最后一个完整 `\boxed{...}`。  
- FinQA / ConvFinQA / Finance-Instruct：LLM 答案等价判断（温度 0，默认 3 次多数票）。  
- Ant-Finance / TFNS：确定性标签匹配，不调用 LLM judge。  
- 主指标：accuracy；`OVERALL` 为五子集非加权平均。
