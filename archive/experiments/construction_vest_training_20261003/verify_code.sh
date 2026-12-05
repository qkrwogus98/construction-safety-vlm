#!/usr/bin/env bash
# Bounded code verification only; no API judge or full study training.
set -euo pipefail
VEST_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TASK_PY=/mnt/nvme0ssd/vlm_con_2/.venv/bin/python
VEST_CHECK_ROOT=${1:?Provide a fresh verification directory}
VEST_CHECK_GPU=${2:-0}
mkdir -p "$VEST_CHECK_ROOT"
export CUDA_VISIBLE_DEVICES="$VEST_CHECK_GPU"
export PYTHONHASHSEED=20260917
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$TASK_PY" -m unittest discover -s "$VEST_ROOT/tests" -p 'test_*.py' -v > "$VEST_CHECK_ROOT/cpu_tests.log" 2>&1
"$TASK_PY" -u "$VEST_ROOT/train.py" preflight --config "$VEST_ROOT/configs/sft_source_short.example.json" --output "$VEST_CHECK_ROOT/preflight_sft"
"$TASK_PY" -u "$VEST_ROOT/train.py" preflight --config "$VEST_ROOT/configs/grpo_vest.example.json" --output "$VEST_CHECK_ROOT/preflight_grpo"
"$TASK_PY" -u "$VEST_ROOT/train.py" profile --config "$VEST_ROOT/configs/sft_source_short.example.json" --output "$VEST_CHECK_ROOT/sft_profile64" --smoke-token-cap 64 --allow-shared-gpu
"$TASK_PY" -u "$VEST_ROOT/train.py" verify-resume --config "$VEST_ROOT/configs/sft_source_short.example.json" --output "$VEST_CHECK_ROOT/sft_resume64" --smoke-token-cap 64 --allow-shared-gpu
"$TASK_PY" -u "$VEST_ROOT/train.py" profile --config "$VEST_ROOT/configs/grpo_vest.example.json" --output "$VEST_CHECK_ROOT/grpo_profile64" --profile-initial-adapter "$VEST_CHECK_ROOT/sft_profile64/checkpoint-2" --smoke-token-cap 64 --allow-shared-gpu
"$TASK_PY" -u "$VEST_ROOT/train.py" verify-resume --config "$VEST_ROOT/configs/grpo_vest.example.json" --output "$VEST_CHECK_ROOT/grpo_resume64" --profile-initial-adapter "$VEST_CHECK_ROOT/sft_profile64/checkpoint-2" --smoke-token-cap 64 --allow-shared-gpu
"$TASK_PY" -c 'from pathlib import Path; import json,sys; p=Path(sys.argv[1]); files=[p/"sft_profile64/PROFILE.json",p/"sft_resume64/RESUME_VERIFICATION.json",p/"grpo_profile64/PROFILE.json",p/"grpo_resume64/RESUME_VERIFICATION.json"]; values={str(f.relative_to(p)):json.loads(f.read_text()) for f in files}; (p/"CODE_VERIFICATION.json").write_text(json.dumps({"status":"passed","scope":"64-token bounded GPU code tests; not full profiles or model performance","api_calls":0,"full_training_started":False,"results":values},indent=2)+"\n")' "$VEST_CHECK_ROOT"
