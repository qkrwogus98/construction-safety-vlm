"""Prevent Luna evidence or a resource-only probe from authorizing Sol training."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('sol_launch_gate', ROOT / 'tools/finish_verification.py')
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class SolLaunchGateTests(unittest.TestCase):
    """Exercise fresh-evidence requirements without GPU work or API requests."""

    def setUp(self):
        """Create isolated measured-evidence fixtures for one configuration identity."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(gate, 'ROOT', self.root)
        self.patch.start()
        self.write('profile2/PROFILE.json', {'status': 'complete', 'identity_key': 'sol-run',
                   'full_settings': True, 'sampled_tokens_repeat_exact': True,
                   'mean_seconds_per_update': 10.0, 'peak_reserved_gib': 19.0})
        self.write('resume/RESUME_VERIFICATION.json', {'status': 'passed',
                   'identity_key': 'sol-run', 'full_settings': True})

    def tearDown(self):
        """Release patched paths and remove test-only fixtures."""
        self.patch.stop()
        self.tmp.cleanup()

    def write(self, name, value):
        """Save a test fixture under the temporary verification directory."""
        path = self.root / 'verification' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def judge(self, model='gpt-6-sol', identity='sol-run'):
        """Represent a completed independent live-judge audit with explicit identity."""
        return {'status': 'complete', 'identity_key': identity, 'rubric_status': 'passed',
                'live_api_measured': True, 'model_requested': model, 'model_returned': model,
                'unique_cached_requests': 36}

    def test_resource_probe_does_not_publish_training_ready(self):
        """Resource success alone cannot claim a live Sol judge was validated."""
        gate.finish(resources_only=True)
        self.assertTrue((self.root / 'verification/RESOURCE_READY.json').exists())
        self.assertFalse((self.root / 'verification/READY.json').exists())

    def test_reject_luna_and_wrong_identity(self):
        """Historical Luna scores and unrelated Sol scores must both fail closed."""
        for report in [self.judge(model='gpt-5.6-luna'), self.judge(identity='other-run')]:
            self.write('judge/JUDGE_PROFILE.json', report)
            with self.assertRaises(ValueError):
                gate.finish()
            self.assertFalse((self.root / 'verification/READY.json').exists())

    def test_fresh_sol_evidence_publishes_hash_pinned_readiness(self):
        """Only the matching live Sol rubric report permits the final launch gate."""
        self.write('judge/JUDGE_PROFILE.json', self.judge())
        gate.finish()
        result = json.loads((self.root / 'verification/READY.json').read_text())
        self.assertTrue(result['live_judge_validated'])
        self.assertEqual(result['model_returned'], 'gpt-6-sol')
        self.assertEqual(len(result['gates_sha256']), 3)


if __name__ == '__main__':
    unittest.main()
