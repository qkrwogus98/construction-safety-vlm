#!/usr/bin/env bash
# Run bounded verification only. This script never invokes the study train mode.
set -euo pipefail
VEST_CODE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
VEST_PROJECT_DIR=$(dirname -- "$VEST_CODE_DIR")
VEST_PYTHON="$VEST_PROJECT_DIR/.venv/bin/python"
mkdir -p "$VEST_CODE_DIR/logs"
"$VEST_PYTHON" -u "$VEST_CODE_DIR/tools/manage.py" preflight --gpu 1
"$VEST_PYTHON" -u "$VEST_CODE_DIR/tools/manage.py" profile --gpu 1
"$VEST_PYTHON" -u "$VEST_CODE_DIR/tools/manage.py" verify-resume --gpu 1
