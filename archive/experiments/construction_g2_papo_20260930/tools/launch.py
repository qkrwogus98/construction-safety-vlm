"""Launch exactly one requested PAPO action; never queue or stop other GPU jobs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stop_control import has_stop_request, write_stop_request


def main() -> None:
    """Persist the command and timestamp before one explicit preflight/profile/train run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'profile', 'train'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', default='0', help='One physical GPU index or GPU UUID')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--allow-optimizer-updates', action='store_true')
    parser.add_argument('--allow-shared-gpu', action='store_true')
    parser.add_argument('--stop-after-step', type=int)
    args = parser.parse_args()
    if args.mode != 'preflight' and not args.allow_optimizer_updates:
        parser.error('Profile/train requires explicit --allow-optimizer-updates')
    if not args.gpu or ',' in args.gpu:
        parser.error('--gpu must identify exactly one physical GPU')
    if args.mode == 'preflight' and args.resume:
        parser.error('Preflight writes a new report; it does not resume training')
    config = json.loads(args.config.read_text())
    command = [sys.executable, '-u', str(ROOT / 'train.py'), '--mode', args.mode,
               '--config', str(args.config.resolve()), '--output', str(args.output.resolve())]
    for name in ('resume', 'allow_optimizer_updates', 'allow_shared_gpu'):
        if getattr(args, name):
            command.append('--' + name.replace('_', '-'))
    if args.stop_after_step is not None:
        command.extend(['--stop-after-step', str(args.stop_after_step)])
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=args.gpu, PYTHONHASHSEED=str(config['seed']))
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    log_path = logs / f'{args.output.name}.{args.mode}.{timestamp}.log'
    event = dict(time=timestamp, event='explicit_launch', mode=args.mode, command=command,
                 output=str(args.output.resolve()), gpu=args.gpu, log=str(log_path))
    print(json.dumps(event), flush=True)
    with log_path.open('x') as stream:
        stream.write(json.dumps(event) + '\n')
        stream.flush()
        child = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        stop_pending = False

        def request_stop(_signum, _frame):
            """Defer stop until the trainer owns its output; never signal or kill a PID."""
            nonlocal stop_pending
            stop_pending = True

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        while child.poll() is None:
            if (stop_pending and (args.output / 'run_control.json').is_file()
                    and not has_stop_request(args.output)):
                write_stop_request(args.output, dict(requested_at=datetime.now(timezone.utc).isoformat(),
                    method='launcher_cooperative_file_no_signal'))
                # Keep the request latched. Resume startup may archive a stop
                # file as stale; recreate it on the next poll until child exit.
                print('Cooperative stop requested; waiting for a complete checkpoint.', flush=True)
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event='launcher_finished',
                          exit_code=child.returncode, log=str(log_path))), flush=True)
    raise SystemExit(child.returncode)


if __name__ == '__main__':
    main()
