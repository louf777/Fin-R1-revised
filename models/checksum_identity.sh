#!/usr/bin/env bash
# Check config and weight-index hashes. These identify the checkpoint layout.
# They do not hash every safetensors shard. Use checksum_shards.sh for that.
set -euo pipefail

DIR="${1:-}"
if [[ -z "${DIR}" || ! -d "${DIR}" ]]; then
  echo "Usage: bash models/checksum_identity.sh /path/to/model" >&2
  exit 2
fi

python3 - "${DIR}" <<'PY'
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = {
    "Qwen2.5-7B-Instruct": {
        "config.json": "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
        "generation_config.json": "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
        "model.safetensors.index.json": "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    },
    "Qwen2.5-72B-Instruct": {
        "config.json": "14ca217334fe0fd10148413592d68c99eeb33431ed89c1afa130fee560be2a29",
        "generation_config.json": "ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9",
        "model.safetensors.index.json": "6c1d85cad4513d35273d05a4c7206c04b4c8aea0ebd35ef2b26cb88ec56dfe66",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    },
}

def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(path.read_bytes())
    return hasher.hexdigest()

name = root.name
table = expected.get(name)
if table is None:
    print(f"No stored identity table for directory name {name}. Computed hashes:")
    for rel in ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer_config.json"):
        path = root / rel
        if path.is_file():
            print(f"  {rel} {digest(path)}")
    raise SystemExit(1)

failed = False
for rel, want in table.items():
    path = root / rel
    if not path.is_file():
        print(f"MISSING {rel}")
        failed = True
        continue
    got = digest(path)
    status = "OK" if got == want else "MISMATCH"
    print(f"{status} {rel} {got}")
    failed = failed or got != want
shards = sorted(root.glob("*.safetensors"))
nbytes = sum(path.stat().st_size for path in shards)
print(f"shards={len(shards)} bytes={nbytes}")
raise SystemExit(1 if failed else 0)
PY
