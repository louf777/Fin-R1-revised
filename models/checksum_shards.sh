#!/usr/bin/env bash
# Hash every *.safetensors shard. The 72B checkpoint is about 145 GB.
set -euo pipefail

DIR="${1:-}"
if [[ -z "${DIR}" || ! -d "${DIR}" ]]; then
  echo "Usage: bash models/checksum_shards.sh /path/to/model" >&2
  exit 2
fi
cd "${DIR}"
sha256sum -- *.safetensors | tee "$(basename "${DIR}").shards.sha256"
