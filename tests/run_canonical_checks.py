"""Run canonical CPU contracts with timestamped output and no outbound sockets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
import time
import unittest
from unittest.mock import patch


def log(event, **fields):
    """Emit machine-readable progress independently of unittest's stderr output."""
    print(json.dumps({'time': datetime.now(timezone.utc).isoformat(),
                      'event': event, **fields}), flush=True)


def main():
    """Discover canonical tests, block network connects, and report their real scope."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    repo = Path(__file__).resolve().parents[1]
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / 'src'))
    attempts = []

    def reject_connection(*args, **kwargs):
        """Turn an accidental external connection into a visible test failure."""
        attempts.append('outbound_socket_attempt')
        raise AssertionError('Network access is forbidden during canonical CPU verification')

    log('canonical_cpu_tests_started', scope='archived contracts against canonical code plus parity cases')
    with patch.object(socket.socket, 'connect', reject_connection), \
         patch.object(socket, 'create_connection', reject_connection):
        suite = unittest.defaultTestLoader.discover(str(repo / 'tests'), pattern='test_*.py')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {
        'time_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Canonical package behavior and independent archived-helper parity. Tiny CPU policies/injected rollouts; no real model, API, GPU profile or resume validation.',
        'tests_run': result.testsRun,
        'failures': len(result.failures), 'errors': len(result.errors),
        'skipped': len(result.skipped),
        'skipped_details': [{'test': str(test), 'reason': reason} for test, reason in result.skipped],
        'network_attempts': len(attempts),
        'success': result.wasSuccessful() and not attempts,
        'elapsed_seconds': round(time.monotonic() - started, 6),
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    log('canonical_cpu_tests_complete', **report)
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
