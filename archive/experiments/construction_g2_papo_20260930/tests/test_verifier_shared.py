"""Require explicit opt-in to propagate shared GPU mode to disposable profiles."""
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('papo_verifier_shared_test', ROOT/'tools/verify_resume.py')
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


class SharedVerifierTests(unittest.TestCase):
    """Check command propagation without spawning a process or allocating CUDA."""

    def test_completion_log_accepts_result_timestamp(self):
        """A certificate's timestamp cannot crash the final successful log event."""
        with mock.patch('sys.stdout', new_callable=io.StringIO) as stream:
            verifier.log('exact_resume_verification_complete', time='certificate-time', success=True)
        result = json.loads(stream.getvalue())
        self.assertEqual(result['event'], 'exact_resume_verification_complete')
        self.assertTrue(result['success'])
        self.assertNotEqual(result['time'], 'certificate-time')

    def test_default_refuses_implicit_sharing(self):
        """The default stage must keep the trainer's occupied-GPU rejection."""
        with mock.patch.object(verifier.subprocess, 'Popen') as launch:
            launch.return_value.poll.return_value = 0
            launch.return_value.returncode = 0
            verifier.run_stage(Path('/config'), Path('/output'), '0')
        self.assertNotIn('--allow-shared-gpu', launch.call_args.args[0])

    def test_explicit_sharing_reaches_resumed_stage(self):
        """A resumed stage may share only when the caller explicitly opts in."""
        with mock.patch.object(verifier.subprocess, 'Popen') as launch:
            launch.return_value.poll.return_value = 0
            launch.return_value.returncode = 0
            verifier.run_stage(Path('/config'), Path('/output'), '0', resume=True, allow_shared_gpu=True)
        self.assertIn('--allow-shared-gpu', launch.call_args.args[0])
        self.assertIn('--resume', launch.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
