# environment/

## 硬件建议

| 阶段 | 建议 |
| --- | --- |
| SFT | 多卡全参；短跑可用 3 卡 ZeRO-3 |
| GRPO 正式 | 4×80GB 级 GPU（`grpo_config_full.env` 按此设置） |
| 评测 | 1 卡起被测 7B；多卡起 72B judge（默认 TP=4） |
| 离线评测冒烟 | 不需要 GPU |

## 依赖与安装

框架分环境安装，避免 torch 版本互相覆盖。

```bash
cp environment/paths.env.example environment/paths.env
# 编辑绝对路径

python3 -m pip install -r environment/requirements-data.txt
bash environment/install_llamafactory.sh   # → third_party/LLaMA-Factory
bash environment/install_verl.sh           # → third_party/verl + .venv
bash evaluation/evalscope/install.sh       # → evaluation/evalscope/.venv
```

| 组件 | 已验证版本 |
| --- | --- |
| LlamaFactory | 0.9.6.dev0 |
| verl | 0.10.0.dev |
| vLLM（GRPO 环境） | 0.24.0 |
| EvalScope + 适配器 | 0.0.0.dev / `finr1_paper_eval` v1.4 |
| 数据脚本 | pandas / pyarrow（见 `requirements-data.txt`） |

上游仓库与 clone 分支见 `versions.env`。安装后若路径不是默认 `third_party/`，在 `paths.env` 中设置 `LLAMAFACTORY_SRC`、`VERL_ROOT`、`PYTHON_BIN`、`EVALSCOPE_SRC`。

## 路径约定

- 模板：`paths.env.example`  
- 本机文件：`paths.env`（gitignore）  
- 未配置时，脚本默认使用仓库下 `external/`（权重与原始数据）和 `outputs/`（训练产物）

## Docker

`Dockerfile` 仅构建评测客户端。构建前将 EvalScope 源码放到 `third_party/evalscope`：

```bash
docker build -f environment/Dockerfile -t finr1-eval .
```

训练与 vLLM 仍在宿主机 CUDA 环境运行。
