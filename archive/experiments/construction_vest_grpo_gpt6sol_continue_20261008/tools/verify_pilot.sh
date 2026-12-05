#!/usr/bin/env bash
# Measure exact pilot settings without paid API calls or production updates.
set -euo pipefail
VEST_PILOT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
VEST_PYTHON=/mnt/nvme0ssd/vlm_con_2/.venv/bin/python
export CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=20260917 CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
cd "$VEST_PILOT_ROOT"
trap '"$VEST_PYTHON" -c "from pathlib import Path; import json; Path(\"verification/FAILED.json\").write_text(json.dumps({\"status\":\"failed\",\"phase\":\"resource_verification\"}))"' ERR
date -Is
"$VEST_PYTHON" -B -m unittest discover -s tests -p 'test_*.py' > logs/CPU_TESTS.log 2>&1
"$VEST_PYTHON" -B -m unittest discover -s preparation/tests -p 'test_*.py' > logs/PREPARATION_TESTS.log 2>&1
"$VEST_PYTHON" -B -u train.py preflight --config configs/pilot50.json --output verification/preflight
"$VEST_PYTHON" -B -u train.py profile --config configs/pilot50.json --output verification/profile2
"$VEST_PYTHON" -B -u train.py verify-resume --config configs/pilot50.json --output verification/resume
"$VEST_PYTHON" -B -u tools/finish_verification.py --resources-only
date -Is
