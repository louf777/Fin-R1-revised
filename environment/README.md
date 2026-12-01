# Environment

Install the three frameworks into separate environments. Their torch stacks may differ.

## Hardware

| Stage | Recommendation |
| --- | --- |
| SFT | Multi-GPU full finetune; smoke test works on 3 GPUs with ZeRO-3 |
| Full GRPO | 4×A800 80GB (`grpo_config_full.env`) |
| Evaluation | One GPU for the 7B server; multiple GPUs for the 72B judge (default TP=4) |
| Offline eval smoke | CPU only |

## Validated versions

| Component | Version | Notes |
| --- | --- | --- |
| LlamaFactory | 0.9.6.dev0 | `environment/install_llamafactory.sh` |
| torch (SFT lab stack) | 2.13.0+cu130 | FlashAttention 2 may need a matching wheel |
| transformers / DeepSpeed / accelerate / peft | 5.8.0 / 0.18.4 / 1.11.0 / 0.18.1 | observed with the SFT CLI |
| verl | 0.10.0.dev | `environment/install_verl.sh` |
| vLLM (GRPO env) | 0.24.0 | torch 2.11.0+cu130 in the lab GRPO env |
| EvalScope | 0.0.0.dev + adapter v1.4 | Python 3.10–3.12 |
| pandas / pyarrow | 2.3.3 / 25.0.1 | overlap audit |

Upstream repositories:

- https://github.com/hiyouga/LLaMA-Factory
- https://github.com/volcengine/verl
- https://github.com/modelscope/evalscope

Pins and clone refs live in `environment/versions.env`. Installers clone into `third_party/` when a local source is not already set.

## Install

```bash
cp environment/paths.env.example environment/paths.env
# edit absolute paths

python3 -m pip install -r environment/requirements-data.txt
bash environment/install_llamafactory.sh
bash environment/install_verl.sh
bash evaluation/evalscope/install.sh
# or: make install-sft install-verl install-eval
```

`environment/paths.env` is gitignored. Without it, scripts default to `./external` and `./outputs` under the repo.

## Docker

`environment/Dockerfile` builds the evaluation client only. Place an EvalScope checkout at `third_party/evalscope`, then:

```bash
docker build -f environment/Dockerfile -t finr1-eval .
```

Training and vLLM stay on the host CUDA stack.
