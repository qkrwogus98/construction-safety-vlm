"""CPU-only checks for the full-epoch scope, private-key transport and launch gates."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('vest_fulltrain_launcher', ROOT / 'tools/launch_fulltrain.py')
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class FulltrainLauncherTests(unittest.TestCase):
    """Exercise launch policy without GPU allocation, subprocess work, or paid APIs."""

    def setUp(self):
        """Create isolated local fixtures and an explicit full-epoch config."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(launcher, 'ROOT', self.root)
        self.patch.start()
        adapter = '/runs/vest_sft_fulltrain_1epoch_20261005/final_adapter'
        self.config = {'stage': 'grpo', 'prompts_per_step': 2, 'epochs': 1, 'max_steps': None,
            'num_generations': 4, 'iou_reward_enabled': False, 'validation_scope': 'full',
            'validation_expected_samples': 1647, 'evaluate_at_start': True, 'evaluate_at_end': True,
            'original_paper_reproduction': False, 'adaptation_acknowledged': True,
            'expected_counts': {'train': 13176, 'validation': 1647, 'test': 1647},
            'initial_adapter_path': adapter, 'reference_adapter_path': adapter,
            'max_new_tokens': 1024, 'coordinate_contract': 'normalized_1000_xyxy',
            'seed': 20260917, 'output_dir': str(self.root / 'run'),
            'judge_config': str(self.root / 'judge_config.json')}
        self.judge = {'model': 'gpt-6-sol', 'api_key_env': 'OPENAI_API_KEY', 'transport_retries': 0}
        self.write('configs/grpo_vest_fulltrain.json', self.config)
        self.write('judge_config.json', self.judge)

    def tearDown(self):
        """Remove temporary artifacts and restore the real experiment path."""
        self.patch.stop()
        self.tmp.cleanup()

    def write(self, name, value):
        """Persist a JSON fixture without introducing any credential file."""
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def resources(self):
        """Construct a matching resource marker with immutable report hashes."""
        values = {'profile2/PROFILE.json': {'status': 'complete', 'identity_key': 'full-epoch',
                  'full_settings': True, 'sampled_tokens_repeat_exact': True},
                  'resume/RESUME_VERIFICATION.json': {'status': 'passed', 'identity_key': 'full-epoch', 'full_settings': True}}
        for name, value in values.items():
            self.write('verification/' + name, value)
        ready = {'status': 'passed', 'identity_key': 'full-epoch',
                 'gates_sha256': {name: launcher.file_sha256(self.root / 'verification' / name) for name in values}}
        self.write('verification/RESOURCE_READY.json', ready)
        return ready

    def test_exact_full_epoch_and_reject_pilots(self):
        """6588 updates consume all 13176 images; neither 50 nor 800 is accepted."""
        self.assertEqual(launcher.validate_contract(self.config, self.judge), 6588)
        for changes in ({'max_steps': 50}, {'max_steps': 800}, {'epochs': 2},
                        {'prompts_per_step': 4}, {'run_purpose': 'coordinate_signal_pilot'},
                        {'task': 'bbox_choice_grpo'}, {'iou_reward_enabled': True}):
            with self.assertRaises(ValueError):
                launcher.validate_contract({**self.config, **changes}, self.judge)
        with self.assertRaises(ValueError):
            launcher.validate_contract(self.config, {**self.judge, 'model': 'gpt-5.6-luna'})

    def test_gpu_zero_environment_and_secret_free_argv(self):
        """Keys stay in an independent child env, while all required gates remain argv."""
        secret = 'test-only-private-key-not-a-real-credential'
        parent = {'OPENAI_API_KEY': secret, 'CUDA_VISIBLE_DEVICES': '1'}
        env = launcher.child_environment(self.config, parent)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
        self.assertEqual(parent['CUDA_VISIBLE_DEVICES'], '1')
        self.assertEqual(env['OPENAI_API_KEY'], secret)
        judge, gate, train = launcher.commands(self.root / 'configs/grpo_vest_fulltrain.json', self.config, resume=True)
        for command in (judge, gate, train):
            self.assertNotIn(secret, ' '.join(command))
            self.assertNotIn('OPENAI_API_KEY', ' '.join(command))
        for argument in ('--profile', '--resume-verification', '--judge-profile', '--accept-adaptation', '--live-judge', '--resume'):
            self.assertIn(argument, train)
        self.assertIn('--rubric', judge)
        self.assertNotIn('--smoke-token-cap', train)

    def test_resource_hash_tampering_is_rejected(self):
        """A stale readiness marker cannot authorize changed or different evidence."""
        self.resources()
        self.assertEqual(launcher.wait_for_resources(1)['identity_key'], 'full-epoch')
        self.write('verification/resume/RESUME_VERIFICATION.json', {'status': 'passed', 'identity_key': 'other'})
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            launcher.wait_for_resources(1)

    def test_resource_wait_is_bounded_and_stops_on_failure(self):
        """Missing readiness has a deadline, and verification failure never launches training."""
        with mock.patch.object(launcher.time, 'monotonic', side_effect=[0.0, 2.0]):
            with self.assertRaises(TimeoutError):
                launcher.wait_for_resources(1)
        self.write('verification/FAILED.json', {'status': 'failed'})
        with self.assertRaises(RuntimeError):
            launcher.wait_for_resources(1)

    def test_mismatched_judge_evidence_is_rejected(self):
        """A complete but unrelated or historical judge report is not reusable."""
        report = {'status': 'complete', 'identity_key': 'full-epoch', 'live_api_measured': True,
                  'rubric_status': 'passed', 'model_requested': 'gpt-6-sol', 'model_returned': 'gpt-6-sol'}
        self.write('verification/judge/JUDGE_PROFILE.json', report)
        launcher.validate_judge_profile('full-epoch')
        for change in ({'identity_key': 'pilot50'}, {'rubric_status': 'failed'}, {'model_returned': 'gpt-5.6-luna'}):
            self.write('verification/judge/JUDGE_PROFILE.json', {**report, **change})
            with self.assertRaises(ValueError):
                launcher.validate_judge_profile('full-epoch')

    def test_completed_run_is_idempotent_and_incomplete_needs_resume(self):
        """A finished epoch exits before key entry or new paid benchmark requests."""
        self.write('run/IDENTITY.json', {'config': self.config})
        self.write('run/STATUS.json', {'status': 'interrupted', 'step': 200})
        with self.assertRaisesRegex(ValueError, '--resume'):
            launcher.existing_run(self.config, resume=False)
        self.assertFalse(launcher.existing_run(self.config, resume=True))
        self.write('run/STATUS.json', {'status': 'complete', 'step': 6588})
        (self.root / 'run/final_adapter').mkdir()
        with mock.patch.object(launcher.getpass, 'getpass') as get_key:
            launcher.launch()
            get_key.assert_not_called()

    def test_private_key_does_not_enter_logs_or_gate_environment(self):
        """The private key reaches only paid children, not arguments or persisted JSON."""
        secret = 'test-only-secret-never-persist-this'
        ready = self.resources()
        calls = []
        def fake_child(command, env, name):
            """Record only test-visible child inputs and synthesize the final training status."""
            calls.append((list(command), dict(env), name))
            if 'train.py' in ' '.join(command):
                self.write('run/STATUS.json', {'status': 'complete', 'step': 6588})
        with mock.patch.object(launcher.os, 'environ', {}), mock.patch.object(launcher.sys.stdin, 'isatty', return_value=True), \
             mock.patch.object(launcher.getpass, 'getpass', return_value=secret), \
             mock.patch.object(launcher, 'run_logged', side_effect=fake_child), \
             mock.patch.object(launcher, 'validate_judge_profile', return_value={}):
            launcher.launch()
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][1]['OPENAI_API_KEY'], secret)
        self.assertNotIn('OPENAI_API_KEY', calls[1][1])
        self.assertEqual(calls[2][1]['OPENAI_API_KEY'], secret)
        self.assertTrue(all(secret not in ' '.join(command) for command, _, _ in calls))
        for path in self.root.rglob('*'):
            if path.is_file():
                self.assertNotIn(secret, path.read_text())
        self.assertEqual(json.loads((self.root / 'LAUNCH_STATUS.json').read_text())['completed_step'], 6588)


if __name__ == '__main__':
    unittest.main(verbosity=2)
