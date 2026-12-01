# 评测（EvalScope）

五数据集协议的适配器版本是 **finr1_paper_eval v1.4**。EvalScope 本体使用实验室快照 `0.0.0.dev`（Python 3.10–3.12）。`install.sh` 会把它装进 `.venv`，再把本目录的 adapter 覆盖进安装位置。

## 文件

| 文件 | 作用 |
| --- | --- |
| `adapter/finr1_paper_eval/finr1_paper_eval_adapter.py` | 数据读取、答案抽取、确定性打分、judge Prompt |
| `run_eval.py` | 调用 `evalscope.run_task` |
| `run_eval.sh` | 读取 `eval.env` 并启动正式评测 |
| `smoke_test.py` | 离线检查 SHA-256、标签路由和报告生成 |
| `eval.env.example` | 端点和协议参数 |

数据在 `data/eval/`。不要在对比过程中重新生成。

## Prompt 和指标

被测模型的系统提示要求先写推理、再给答案：

```text
<think>
...
</think>
<answer>
...
</answer>
```

答案抽取取最后一个 `<answer>` 块；块内若有 `\boxed{...}`，取最后一个完整盒子，括号可以嵌套。

开放题（FinQA、ConvFinQA、Finance-Instruct）把标准答案和模型答案填进适配器里的 `ANSWER_JUDGE_PROMPT`。规则与 GRPO 奖励一致：数值写法不同但值相同则算对，四舍五入后一致也算对。Judge 温度 0。默认每题 3 次，`majority_vote`。

Ant-Finance 的合法标签是 `A`–`J`、`是`、`否`。TFNS 的合法标签是 `0`、`1`、`2`（`BEARISH` / `BULLISH` / `NEUTRAL` 会映射过去）。这两类不调用 LLM judge。

主指标是 accuracy，报告时乘以 100 与论文的百分制对齐。`OVERALL` 是五个子集的非加权平均。

## 命令

```bash
bash evaluation/evalscope/install.sh
bash evaluation/evalscope/smoke_test.sh
cd evaluation/evalscope
cp eval.env.example eval.env
FINR1_LIMIT=2 bash run_eval.sh
bash run_eval.sh
```

看 `reports/` 里每个子集的 `Num`。正式对比要求 `Num=1000`。无效 judge 回复会被丢掉，`Num` 会变小，这时分数不能写入论文表。
