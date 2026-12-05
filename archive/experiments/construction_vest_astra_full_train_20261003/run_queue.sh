#!/bin/bash
# Run the frozen train-only queue with the existing local ChatGPT login.
set -eu
VEST_GEN_DIR=/Users/henry98/Downloads/papers/experiments/construction_vest_astra_full_train_20261003
cd /Users/henry98/Downloads/papers
export PATH="/Users/henry98/.nvm/versions/node/v20.19.4/bin:$PATH"
if [ -f "$VEST_GEN_DIR/STOP" ]; then
  echo 'STOP exists. Remove it only when intentionally resuming this queue.'
  exit 2
fi
exec /usr/bin/caffeinate -i /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -u "$VEST_GEN_DIR/generate_train.py" --batch-size 4 --workers 2
