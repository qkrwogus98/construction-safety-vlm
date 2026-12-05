"""Preserve fresh direct-CLI stop requests during concurrent resume initialization."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stop_control import (acknowledge_stop_requests, has_stop_request,
                          snapshot_stop_requests, write_stop_request)
from recovery import archive_superseded


class ResumeStopTests(unittest.TestCase):
    """Exercise actual file handoff and the CLI without any model or GPU."""

    def setUp(self):
        """Model a stopped run whose old control metadata survives into resume."""
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name)
        (self.output / 'run_control.json').write_text('{}\n')

    def tearDown(self):
        """Remove only the disposable test output."""
        self.temporary.cleanup()

    def cli_stop(self):
        """Run the documented direct stop command in a separate Python process."""
        return subprocess.run([sys.executable, str(ROOT / 'stop.py'), str(self.output)],
                              text=True, capture_output=True, check=True)

    def test_direct_stop_during_resume_is_not_archived_as_old(self):
        """A fresh request after the startup snapshot must still stop resumed training."""
        old_id = write_stop_request(self.output, {'reason': 'previous_attempt'})
        snapshot = snapshot_stop_requests(self.output)
        self.cli_stop()
        pending_before = snapshot_stop_requests(self.output)['pending']
        self.assertEqual(len(pending_before), 2)
        acknowledged = acknowledge_stop_requests(self.output, snapshot)
        self.assertEqual(acknowledged, [old_id + '.json'])
        self.assertTrue(has_stop_request(self.output))
        pending_after = snapshot_stop_requests(self.output)['pending']
        self.assertEqual(len(pending_after), 1)
        self.assertNotEqual(pending_after[0], old_id + '.json')

    def test_direct_stop_survives_when_startup_had_no_request(self):
        """Old run_control alone must not cause a newly submitted stop to disappear."""
        snapshot = snapshot_stop_requests(self.output)
        self.cli_stop()
        self.assertEqual(acknowledge_stop_requests(self.output, snapshot), [])
        self.assertTrue(has_stop_request(self.output))

    def test_prior_requests_are_acknowledged_without_blocking_resume(self):
        """A normal resume consumes prior requests and preserves their audit history."""
        request_id = write_stop_request(self.output)
        snapshot = snapshot_stop_requests(self.output)
        acknowledge_stop_requests(self.output, snapshot)
        self.assertFalse(has_stop_request(self.output))
        record = json.loads((self.output / 'stop_requests' / 'acknowledged'
                             / f'{request_id}.json').read_text())
        self.assertEqual(record['request_id'], request_id)

    def test_concurrent_cli_requests_cannot_overwrite_each_other(self):
        """Concurrent submissions and acknowledgment cannot erase any fresh request."""
        write_stop_request(self.output, {'reason': 'old'})
        snapshot = snapshot_stop_requests(self.output)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(self.cli_stop) for _ in range(3)]
            futures.append(pool.submit(acknowledge_stop_requests, self.output, snapshot))
            for future in futures:
                future.result()
        pending = snapshot_stop_requests(self.output)['pending']
        self.assertEqual(len(pending), 3)
        self.assertEqual(len(set(pending)), 3)
        self.assertTrue(has_stop_request(self.output))

    def test_changed_legacy_request_is_preserved(self):
        """A replaced fixed-name legacy request is not mistaken for the earlier bytes."""
        legacy = self.output / 'STOP_REQUEST.json'
        legacy.write_text('{"reason":"old"}')
        snapshot = snapshot_stop_requests(self.output)
        legacy.write_text('{"reason":"new"}')
        self.assertEqual(acknowledge_stop_requests(self.output, snapshot), [])
        self.assertTrue(has_stop_request(self.output))

    def test_unchanged_legacy_request_is_acknowledged(self):
        """Runs stopped by the previous CLI can still be resumed safely."""
        (self.output / 'STOP_REQUEST.json').write_text('{"reason":"old"}')
        snapshot = snapshot_stop_requests(self.output)
        self.assertEqual(len(acknowledge_stop_requests(self.output, snapshot)), 1)
        self.assertFalse(has_stop_request(self.output))

    def test_unstarted_output_is_rejected(self):
        """Do not create a stop request in an arbitrary directory lacking a run marker."""
        (self.output / 'run_control.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Not a started'):
            write_stop_request(self.output)
        self.assertFalse(has_stop_request(self.output))

    def test_stop_cli_remains_available_while_resume_archives_prior_attempt(self):
        """Archiving prior metadata cannot temporarily remove the CLI's run marker."""
        snapshot = snapshot_stop_requests(self.output)
        archive = archive_superseded(self.output, 0)
        self.assertTrue((self.output / 'run_control.json').is_file())
        self.assertTrue((archive / 'run_control.json').is_file())
        audit = json.loads((archive / 'RESUME.json').read_text())
        self.assertIn('run_control.json', audit['copied'])
        self.assertNotIn('run_control.json', audit['moved'])
        self.cli_stop()
        self.assertEqual(acknowledge_stop_requests(self.output, snapshot), [])
        self.assertTrue(has_stop_request(self.output))


if __name__ == '__main__':
    unittest.main(verbosity=2)
