#!/usr/bin/env bash
set -euo pipefail

# Run from the fixed project root so every recorded path is reproducible.
PROJECT_ROOT=/mnt/nvme0ssd/vlm_con_2
EXPERIMENT_ROOT="$PROJECT_ROOT/construction_situation_focus_20260921"
AUDIT_REPORT="$PROJECT_ROOT/reports/v6_focus_token_audit.json"
PROFILE_OUTPUT="$PROJECT_ROOT/runs/profile_focus_v6_sft_full_20260921"
TRAIN_OUTPUT="$PROJECT_ROOT/runs/sft_focus_v6_full_20260921"
CONFIG="$EXPERIMENT_ROOT/experiment_focus_v6_sft.json"

cd "$PROJECT_ROOT"
echo "$(date -Is) waiting_for_full_token_audit"
while pgrep -f '[a]udit_tokens.py --config construction_situation_focus_20260921/experiment_focus_v6_sft.json' >/dev/null; do
  sleep 30
done

# A failed audit leaves no atomic report, so the profile cannot start accidentally.
test -f "$AUDIT_REPORT"
.venv/bin/python -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["success"] and p["count"] == 14823' "$AUDIT_REPORT"
echo "$(date -Is) full_token_audit_verified"

# Fresh outputs prevent accidental mixing with any earlier pilot or failed run.
test ! -e "$PROFILE_OUTPUT"
test ! -e "$TRAIN_OUTPUT"

echo "$(date -Is) real_gpu_profile_start"
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=20260917 \
  .venv/bin/python "$EXPERIMENT_ROOT/sft_focus/train.py" \
  --config "$CONFIG" \
  --mode profile \
  --output "$PROFILE_OUTPUT" \
  --max-steps 4 2>&1 | tee "$EXPERIMENT_ROOT/profile_full.log"

# The trainer itself also verifies that this exact report matches code, model, data and config.
.venv/bin/python -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["success"] and p["reached_training_horizon"] and not p["fixture_only"]' "$PROFILE_OUTPUT/profile_report.json"
echo "$(date -Is) real_gpu_profile_verified"

echo "$(date -Is) full_sft_start"
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=20260917 \
  .venv/bin/python "$EXPERIMENT_ROOT/sft_focus/train.py" \
  --config "$CONFIG" \
  --mode train \
  --output "$TRAIN_OUTPUT" \
  --profile-report "$PROFILE_OUTPUT/profile_report.json" 2>&1 | tee "$EXPERIMENT_ROOT/train_full.log"
echo "$(date -Is) full_sft_complete"
