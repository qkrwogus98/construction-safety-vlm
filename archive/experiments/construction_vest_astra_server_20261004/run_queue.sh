#!/bin/bash
# The server owns the job and reads images locally; the SSH client may disconnect.
set -eu
VEST_GEN_DIR=/mnt/nvme0ssd/vlm_con_2/construction_vest_astra_server_20261004
cd /mnt/nvme0ssd/vlm_con_2
if [ -f "$VEST_GEN_DIR/STOP" ]; then
  echo 'STOP exists. Remove it only when intentionally resuming this queue.'
  exit 2
fi
exec .venv/bin/python -u "$VEST_GEN_DIR/generate_train.py" --batch-size 4 --workers 2
