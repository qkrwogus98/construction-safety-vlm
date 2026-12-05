"""Protect peer admission and queue completion without requiring a CUDA device."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import shared_gpu


class SharedLauncherTests(unittest.TestCase):
    def test_only_the_named_peer_is_allowed(self):
        """An unrelated or third process must not be silently admitted."""
        state = dict(compute_pids=[123], used_mib=18400, total_mib=97887)
        shared_gpu.validate_admission(state, 123, 39)
        with self.assertRaises(ValueError):
            shared_gpu.validate_admission(dict(state, compute_pids=[123, 999]), 123, 39)
        with self.assertRaises(ValueError):
            shared_gpu.validate_admission(state, None, 39)
        with self.assertRaises(ValueError):
            shared_gpu.validate_admission(dict(state, used_mib=80000), 123, 39)

    def test_queue_releases_only_after_complete_training_and_evaluation(self):
        """A partial report cannot cause the original queue to skip G1 or start G2."""
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            self.assertFalse(shared_gpu.completed_report(output))
            report = dict(success=True, mode='train', arm='raw_sum', step=6588, horizon=6588,
                          completed_validation_steps=[0, 1000, 2000, 3000, 4000, 5000, 6000, 6588])
            (output/'REPORT.json').write_text(json.dumps(report))
            self.assertTrue(shared_gpu.completed_report(output))
            (output/'REPORT.json').write_text(json.dumps(dict(report, completed_validation_steps=[0])))
            self.assertFalse(shared_gpu.completed_report(output))

    def test_join_is_wait_only_and_never_launches_a_duplicate(self):
        """The original queue consumes the successful shared receipt without creating a trainer."""
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp)/'g1_train.json'
            receipt.write_text(json.dumps(dict(status='completed', child_pid=123)))
            with patch.object(shared_gpu, 'RECEIPT', receipt), \
                 patch.object(shared_gpu, 'completed_report', return_value=True), \
                 patch.object(shared_gpu, 'gpu_state', return_value=dict(compute_pids=[])), \
                 patch.object(shared_gpu.subprocess, 'Popen') as popen, patch.object(shared_gpu, 'log'):
                shared_gpu.join_external()
                popen.assert_not_called()
