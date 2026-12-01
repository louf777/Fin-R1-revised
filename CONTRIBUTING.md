# Contributing

## Before opening a PR

1. Run the offline repository check:

```bash
bash scripts/check_repo.sh
```

2. Do not commit:
   - model weights
   - `environment/paths.env`
   - API keys
   - `third_party/` checkouts
   - training or evaluation `outputs/`

3. Keep absolute lab paths out of scripts and public docs. Put machine-specific paths only in the gitignored `environment/paths.env`.

4. If you change evaluation samples, update `data/eval/manifest.json` and explain why historical scores are no longer comparable.

5. If you change GRPO parquet files, refresh `data/grpo/SHA256SUMS.txt`.

## Coding notes

- SFT launchers live in `training/llamafactory/`.
- GRPO reward and configs live in `training/verl/`.
- The paper evaluation adapter is `evaluation/evalscope/adapter/finr1_paper_eval/`.
- Framework sources are cloned by `environment/install_*.sh` into `third_party/`.
