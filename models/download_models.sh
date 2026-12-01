#!/usr/bin/env bash
# Download the two public checkpoints this reproduction consumes.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/environment/lib.sh"
finr1_load_paths

BASE_DIR="${FINR1_BASE_MODEL}"
JUDGE_DIR="${FINR1_JUDGE_WEIGHTS}"

download_one() {
  local repo="$1"
  local dest="$2"
  mkdir -p "${dest}"
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${repo}" --local-dir "${dest}"
  elif command -v modelscope >/dev/null 2>&1; then
    modelscope download --model "${repo}" --local_dir "${dest}"
  else
    echo "Install huggingface-cli or modelscope, then download ${repo} into ${dest}" >&2
    return 1
  fi
}

download_one "Qwen/Qwen2.5-7B-Instruct" "${BASE_DIR}"
download_one "Qwen/Qwen2.5-72B-Instruct" "${JUDGE_DIR}"
echo "Verify identity files with:"
echo "  bash models/checksum_identity.sh ${BASE_DIR}"
echo "  bash models/checksum_identity.sh ${JUDGE_DIR}"
