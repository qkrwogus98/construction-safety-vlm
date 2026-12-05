"""Send a graceful stop to a verified trainer process; never kill unrelated GPU jobs."""
import argparse
import json
import os
from pathlib import Path
import signal
from datetime import datetime, timezone


def main():
    """Verify Linux process arguments before requesting a checkpoint-boundary stop."""
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    state = json.loads((output/'trainer_process.json').read_text())
    pid = state['pid']
    cmd = (Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\0')
    if (str(output) not in cmd or not any(x.endswith('/train.py') for x in cmd)
            or '--output' not in cmd):
        raise ValueError('PID was reused or this is not the requested trainer')
    os.kill(pid, signal.SIGTERM)
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event='graceful_stop_requested',
                         pid=pid, output=str(output), message='Wait for checkpoint_saved and process exit.')))


if __name__ == '__main__':
    main()
