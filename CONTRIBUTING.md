# Contributing

```bash
make check
```

不要提交：

- 模型权重与 `external/` 数据  
- `environment/paths.env`、API 密钥  
- `third_party/`、`.venv/`、`outputs/`  

机器相关路径只写在本地 `paths.env`。改动评测样本时同步更新 `data/eval/manifest.json`；改动 GRPO parquet 时更新 `data/grpo/SHA256SUMS.txt`。
