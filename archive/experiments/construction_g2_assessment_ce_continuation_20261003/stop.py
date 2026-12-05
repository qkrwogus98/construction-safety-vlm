"""Request a cooperative stop without sending a signal or killing a PID."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def main():
    """Write an atomic request; the trainer saves after the current safe boundary."""
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not (args.output/'run_control.json').exists():
        parser.error('Not a started Assessment CE/G2 run output')
    temporary = args.output/'STOP_REQUEST.json.tmp'
    temporary.write_text(json.dumps({'requested_at':datetime.now(timezone.utc).isoformat(),
                                    'method':'cooperative_file_no_signal'})+'\n')
    temporary.replace(args.output/'STOP_REQUEST.json')
    print('Stop requested. Wait for grpo_run_stopped and saved checkpoint; no PID was killed.')

if __name__ == '__main__':
    main()
