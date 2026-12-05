#!/usr/bin/env bash
# Probe adapters are discarded; the approved pilot always starts from original VEST SFT.
set -euo pipefail
VEST_PILOT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
VEST_PYTHON=/mnt/nvme0ssd/vlm_con_2/.venv/bin/python
VEST_VERIFY="$VEST_PILOT_ROOT/verification"
export CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=20260917 CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
trap '"$VEST_PYTHON" -c "import json,pathlib; pathlib.Path(\"$VEST_VERIFY/FAILED.json\").write_text(json.dumps({\"status\":\"failed\"}))"' ERR
cd "$VEST_PILOT_ROOT"
"$VEST_PYTHON" -B -m unittest discover -s tests -p 'test_*.py' > logs/CPU_TESTS.log 2>&1
"$VEST_PYTHON" -B -u train.py preflight --config configs/pilot50.json --output "$VEST_VERIFY/preflight"
"$VEST_PYTHON" -B -u train.py profile --config configs/pilot50.json --output "$VEST_VERIFY/profile2"
"$VEST_PYTHON" -B -u train.py profile --config configs/batch4_resource.json --output "$VEST_VERIFY/profile4"
"$VEST_PYTHON" -B -u train.py verify-resume --config configs/pilot50.json --output "$VEST_VERIFY/resume"
"$VEST_PYTHON" -B -u tools/revalidate_judge_cache.py --config configs/pilot50.json --resource-profile "$VEST_VERIFY/profile2/PROFILE.json" --source /mnt/nvme0ssd/vlm_con_2/construction_vest_grpo_paper_20261006/verification/judge_full --output "$VEST_VERIFY/judge"
"$VEST_PYTHON" -B -u tools/finish_verification.py
