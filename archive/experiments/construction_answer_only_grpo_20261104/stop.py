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
        parser.error('Not a started answer-only GRPO run output')
    temporary = args.output/'STOP_REQUEST.json.tmp'
    temporary.write_text(json.dumps({'requested_at':datetime.now(timezone.utc).isoformat(),
                                    'method':'cooperative_file_no_signal'})+'\n')
    temporary.replace(args.output/'STOP_REQUEST.json')
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event='stop_requested',
                          output=str(args.output.resolve()), method='cooperative_file_no_signal')), flush=True)

if __name__ == '__main__':
    main()
