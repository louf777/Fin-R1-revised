#!/usr/bin/env bash
# Shared helpers for Fin-R1 reproduction scripts.
# shellcheck shell=bash

finr1_repo_root() {
  local here
  here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
  printf '%s\n' "${FINR1_REPO:-${here}}"
}

finr1_load_paths() {
  local root
  root="$(finr1_repo_root)"
  export FINR1_REPO="${root}"
  if [[ -f "${root}/environment/paths.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${root}/environment/paths.env"
    set +a
  fi
  if [[ -f "${root}/environment/versions.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${root}/environment/versions.env"
    set +a
  fi

  # Portable defaults under the repository when paths.env is incomplete.
  export FINR1_EXTERNAL_ROOT="${FINR1_EXTERNAL_ROOT:-${root}/external}"
  export FINR1_OUTPUT_ROOT="${FINR1_OUTPUT_ROOT:-${root}/outputs}"
  export FINR1_BASE_MODEL="${FINR1_BASE_MODEL:-${FINR1_EXTERNAL_ROOT}/models/Qwen2.5-7B-Instruct}"
  export FINR1_JUDGE_WEIGHTS="${FINR1_JUDGE_WEIGHTS:-${FINR1_EXTERNAL_ROOT}/models/Qwen2.5-72B-Instruct}"
  export FINR1_SFT_DATA_DIR="${FINR1_SFT_DATA_DIR:-${FINR1_EXTERNAL_ROOT}/data/SFT_data}"
  export FINR1_RAW_DATA_ROOT="${FINR1_RAW_DATA_ROOT:-${FINR1_EXTERNAL_ROOT}/data}"
  export FINR1_SFT_OUTPUT="${FINR1_SFT_OUTPUT:-${FINR1_OUTPUT_ROOT}/sft/qwen25_7b_full_sft}"
  export FINR1_GRPO_OUTPUT="${FINR1_GRPO_OUTPUT:-${FINR1_OUTPUT_ROOT}/grpo/finr1_grpo}"
  export FINR1_GRPO_OUTPUT_FULL="${FINR1_GRPO_OUTPUT_FULL:-${FINR1_OUTPUT_ROOT}/grpo/finr1_grpo_full}"
  export FINR1_THIRD_PARTY="${FINR1_THIRD_PARTY:-${root}/third_party}"
}

finr1_require_dir() {
  local name="$1"
  local path="$2"
  if [[ -z "${path}" || ! -d "${path}" ]]; then
    echo "Missing required directory ${name}: ${path:-<empty>}" >&2
    echo "Copy environment/paths.env.example to environment/paths.env and edit it." >&2
    return 1
  fi
}

finr1_require_file() {
  local name="$1"
  local path="$2"
  if [[ -z "${path}" || ! -f "${path}" ]]; then
    echo "Missing required file ${name}: ${path:-<empty>}" >&2
    return 1
  fi
}

finr1_clone_or_update() {
  local url="$1"
  local dest="$2"
  local ref="${3:-}"
  mkdir -p "$(dirname -- "${dest}")"
  if [[ -d "${dest}/.git" ]]; then
    git -C "${dest}" fetch --tags --quiet
  else
    git clone --depth 1 "${url}" "${dest}"
  fi
  if [[ -n "${ref}" ]]; then
    if git -C "${dest}" rev-parse --verify "${ref}" >/dev/null 2>&1; then
      git -C "${dest}" checkout --quiet "${ref}"
    elif git -C "${dest}" rev-parse --verify "origin/${ref}" >/dev/null 2>&1; then
      git -C "${dest}" checkout --quiet "origin/${ref}"
    else
      echo "Warning: ref ${ref} not found in ${dest}; using current HEAD." >&2
      echo "Recorded tested version may differ. See environment/versions.env." >&2
    fi
  fi
}
