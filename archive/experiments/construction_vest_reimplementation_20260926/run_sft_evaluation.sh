#!/usr/bin/env bash
# Profile and evaluate a trained VEST SFT adapter. Run this inside tmux.
set -euo pipefail
VEST_CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VEST_PROJECT_DIR="$(dirname -- "$VEST_CODE_DIR")"
VEST_PYTHON="${VEST_PROJECT_DIR}/.venv/bin/python"
VEST_ADAPTER="${1:?Pass the trained VEST SFT adapter path}"
VEST_EVAL_ROOT="${2:?Pass a NEW absolute evaluation root directory}"
VEST_GPU="${3:?Pass one GPU index}"
if [[ -e "$VEST_EVAL_ROOT" && -e "$VEST_EVAL_ROOT/profile/IDENTITY.json" ]]; then
  echo 'Profile already initialized; use the explicit resume commands in README.' >&2
  exit 2
fi
mkdir -p "$VEST_EVAL_ROOT"
export CUDA_VISIBLE_DEVICES="$VEST_GPU"
export PYTHONHASHSEED=20260917
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec >> "$VEST_EVAL_ROOT/console.log" 2>&1
"$VEST_PYTHON" -u "$VEST_CODE_DIR/evaluate_sft.py" profile \
  --adapter "$VEST_ADAPTER" --output "$VEST_EVAL_ROOT/profile"
"$VEST_PYTHON" -u "$VEST_CODE_DIR/evaluate_sft.py" full \
  --adapter "$VEST_ADAPTER" --output "$VEST_EVAL_ROOT/full" \
  --profile "$VEST_EVAL_ROOT/profile/PROFILE.json"
"$VEST_PYTHON" -u "$VEST_CODE_DIR/check_pre_grpo.py" \
  --adapter "$VEST_ADAPTER" --eval-dir "$VEST_EVAL_ROOT/full"
