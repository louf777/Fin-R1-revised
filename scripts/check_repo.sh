#!/usr/bin/env bash
# Pre-upload sanity checks for the public repository.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

fail=0

echo "[1] Forbidden lab absolute paths in tracked text files"
hits="$(rg -n '/mdr5/|/ky200t/' \
  --glob '!**/.git/**' \
  --glob '!data/eval/**' \
  --glob '!data/grpo/**' \
  --glob '!docs/LAB_SETUP.md' \
  --glob '!environment/paths.env' \
  --glob '!scripts/check_repo.sh' \
  --glob '!*.jsonl' \
  --glob '!*.parquet' \
  . || true)"
if [[ -n "${hits}" ]]; then
  printf '%s\n' "${hits}"
  echo "FAIL: lab paths still present" >&2
  fail=1
else
  echo "OK"
fi

echo "[2] Hard-coded secret values"
hits="$(rg -n \
  -e 'sk-[A-Za-z0-9]{20,}' \
  -e 'DASHSCOPE_API_KEY=[A-Za-z0-9]{16,}' \
  -e 'BEGIN (RSA |OPENSSH )?PRIVATE KEY' \
  --glob '!**/.git/**' \
  --glob '!data/**' \
  --glob '!scripts/check_repo.sh' \
  . || true)"
if [[ -n "${hits}" ]]; then
  printf '%s\n' "${hits}"
  echo "FAIL: possible secrets" >&2
  fail=1
else
  echo "OK"
fi

echo "[3] Eval subset SHA-256"
python3 - <<'PY'
import hashlib, json
from pathlib import Path
root = Path("data/eval")
manifest = json.loads((root / "manifest.json").read_text())
for name, meta in manifest["subsets"].items():
    digest = hashlib.sha256((root / meta["file"]).read_bytes()).hexdigest()
    assert digest == meta["sha256"], (name, digest)
    print(" ", name, "OK")
PY

echo "[4] GRPO SHA256SUMS"
(cd data/grpo && sha256sum -c SHA256SUMS.txt)

echo "[5] Shell / Python syntax"
find . -name '*.sh' -not -path './.git/*' -not -path './third_party/*' -print0 | xargs -0 -n1 bash -n
python3 -m py_compile data/scripts/*.py training/verl/rewards/*.py evaluation/evalscope/*.py environment/overlay_evalscope_adapter.py

echo "[6] Format reward unit check"
python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("training/verl").resolve()))
from rewards.finr1_qwen_max_reward import _format_parts
assert _format_parts("<think>a</think><answer>1</answer>")[0] == 1.0
print(" format reward OK")
PY

echo "[7] paths.env is ignored"
if git check-ignore -q environment/paths.env; then
  echo "OK"
else
  echo "FAIL: environment/paths.env must be gitignored" >&2
  fail=1
fi

if (( fail )); then
  echo "check_repo FAILED" >&2
  exit 1
fi
echo "check_repo PASSED"
