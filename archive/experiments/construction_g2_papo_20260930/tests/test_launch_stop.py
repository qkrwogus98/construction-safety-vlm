"""Regression coverage of cooperative stop during a trainer resume race."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('papo_launch_stop_test', ROOT / 'tools/launch.py')
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class LauncherStopTests(unittest.TestCase):
    """No real child, GPU allocation, or operating-system signal is used here."""

    def run_stop_race(self, stale_control):
        """Simulate old resume metadata swallowing the first cooperative stop file."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'output'
            output.mkdir()
            control = output / 'run_control.json'
            pending = output / 'stop_requests' / 'pending'
            if stale_control:
                control.write_text('{}')
            config = root / 'config.json'
            config.write_text(json.dumps({'seed': 17}))
            handlers = {}
            outer = self

            class Child:
                """Model a resumed trainer that can archive startup stop files."""

                def __init__(self):
                    """Track loop order and complete only after the lasting stop request."""
                    self.returncode = None
                    self.polls = 0
                    self.waits = 0

                def poll(self):
                    """Deliver a captured signal after launcher handlers are installed."""
                    self.polls += 1
                    if self.polls == 1:
                        handlers[signal.SIGTERM](signal.SIGTERM, None)
                    return self.returncode

                def wait(self, timeout):
                    """Swallow the initial request or finish startup, then require retry."""
                    self.waits += 1
                    if self.waits == 1:
                        if stale_control:
                            requests = list(pending.glob('*.json'))
                            outer.assertEqual(len(requests), 1)
                            requests[0].rename(output / 'archived-stale-stop.json')
                        else:
                            outer.assertFalse(launcher.has_stop_request(output))
                            control.write_text('{}')
                        raise subprocess.TimeoutExpired('fake-trainer', timeout)
                    requests = list(pending.glob('*.json'))
                    outer.assertEqual(len(requests), 1, 'A deferred or archived stop must be retried')
                    outer.assertEqual(json.loads(requests[0].read_text())['method'],
                                      'launcher_cooperative_file_no_signal')
                    self.returncode = 0
                    return 0

            child = Child()
            arguments = ['launch.py', 'profile', '--config', str(config), '--output', str(output),
                         '--resume', '--allow-optimizer-updates']
            with mock.patch.object(launcher, 'ROOT', root), \
                    mock.patch.object(sys, 'argv', arguments), \
                    mock.patch.object(launcher.signal, 'signal',
                                      side_effect=lambda signum, handler: handlers.setdefault(signum, handler)), \
                    mock.patch.object(launcher.subprocess, 'Popen', return_value=child) as popen, \
                    mock.patch.object(sys, 'stdout', io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    launcher.main()
            self.assertEqual(result.exception.code, 0)
            self.assertEqual(child.waits, 2)
            self.assertEqual(popen.call_count, 1)
            self.assertTrue(launcher.has_stop_request(output))

    def test_stop_is_rewritten_if_resume_archives_first_request(self):
        """A stop received before resume initialization remains latched until child exit."""
        self.run_stop_race(stale_control=True)

    def test_stop_is_deferred_until_child_creates_control_metadata(self):
        """Stopping during fresh startup cannot be silently forgotten before ownership."""
        self.run_stop_race(stale_control=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
