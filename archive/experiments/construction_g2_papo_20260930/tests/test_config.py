"""Protect matched experimental schedules and fail-closed launch certificates."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from epoch_plan import EpochBatches, full_validation_schedule
from train import canonical_hash, require_available_gpu, validate_config, validate_training_certificates


def load_config(name='papo_3epoch_1024'):
    """Read the published configuration afresh for each independent test."""
    return json.loads((ROOT / 'configs' / f'{name}.json').read_text())


class ConfigurationTests(unittest.TestCase):
    def test_matched_baseline_and_papo_differ_only_in_enabled_and_certificate_paths(self):
        """A PAPO comparison keeps data, model, optimization, decoding and evaluation equal."""
        configs = [load_config(name) for name in ('papo_3epoch_1024', 'g2_matched_3epoch_1024')]
        self.assertEqual([cfg['papo']['enabled'] for cfg in configs], [True, False])
        for cfg in configs:
            validate_config(cfg, 'train')
            cfg['papo'].pop('enabled')
            cfg.pop('profile_report')
            cfg.pop('process_resume_report')
        self.assertEqual(*configs)

    def test_complete_three_epoch_schedule_without_initial_validation(self):
        """Cover every training row three times and evaluate all intervals and epoch ends."""
        cfg = load_config()
        self.assertEqual(cfg['train_steps'] * cfg['prompts_per_step'], 3 * 13176)
        self.assertEqual(cfg['max_new_tokens'], 1024)
        self.assertEqual(full_validation_schedule(cfg['train_steps'], cfg['eval_steps'],
                         6588, cfg['evaluate_at_start']),
                         [2000, 4000, 6000, 6588, 8000, 10000, 12000, 13176, 14000, 16000, 18000, 19764])

    def test_epoch_boundary_resume_reconstructs_identical_new_order(self):
        """An epoch boundary neither repeats the prior batch nor uses an unstored RNG."""
        rows = [dict(id=f'row{i}') for i in range(12)]
        continuous, resumed = EpochBatches(rows, 8, 2), EpochBatches(rows, 8, 2)
        continuous.batch(5)
        self.assertEqual(continuous.batch(6), resumed.batch(6))
        self.assertNotEqual(continuous.batch(0)[3], continuous.batch(6)[3])

    def test_invalid_or_unmatched_config_is_rejected(self):
        """Reject legacy CE switches, false epoch claims, missing certification and NaNs."""
        for change in ({'assessment_ce_alpha': 0.0}, {'ce_reduction': 'none'},
                       {'epochs': 2}, {'train_steps': 19763}, {'num_generations': True},
                       {'cuda_memory_fraction': 1.1}, {'beta': float('nan')},
                       {'process_resume_report': None}, {'evaluate_at_start': None},
                       {'arm': 'raw_sum'}, {'advantage_batch_normalization': False}, {'papo': None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_config(load_config() | change, 'train')

    def test_launcher_requires_explicit_optimizer_permission(self):
        """A profile/train command without the opt-in exits before accessing any GPU."""
        result = subprocess.run([sys.executable, str(ROOT / 'tools/launch.py'), 'train',
            '--config', str(ROOT / 'configs/papo_3epoch_1024.json'), '--output', '/tmp/not-a-papo-run'],
            text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--allow-optimizer-updates', result.stderr)


class GPUAvailabilityTests(unittest.TestCase):
    def test_occupied_gpu_rejected_and_other_gpu_ignored(self):
        """Never silently share a GPU merely because its remaining memory appears sufficient."""
        gpu = 'GPU-target'
        responses = [subprocess.CompletedProcess([], 0, gpu + '\n'),
                     subprocess.CompletedProcess([], 0, f'{gpu}, 555555, 24000\nGPU-other, 444444, 32000\n')]
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}), patch('train.subprocess.run', side_effect=responses):
            with self.assertRaises(RuntimeError):
                require_available_gpu()
        responses[1] = subprocess.CompletedProcess([], 0, 'GPU-other, 444444, 32000\n')
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}), patch('train.subprocess.run', side_effect=responses):
            self.assertEqual(require_available_gpu()['existing_processes'], [])


class CertificateTests(unittest.TestCase):
    def test_certificates_require_exact_identity_and_all_checks(self):
        """Failed or unrelated resume tests cannot authorize a full experiment."""
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cfg = load_config() | dict(profile_report=str(base / 'profile.json'),
                                       process_resume_report=str(base / 'resume.json'))
            identity = dict(code='unit-fixture', gpu='test-fixture')
            profile = dict(success=True, identity=identity, reached_horizon=True,
                arm='separate_norm', mode='profile', profile_validation=dict(complete=True))
            certificate = dict(success=True, identity_sha256=canonical_hash(identity), checks={key: True
                for key in ('adapter_exact', 'optimizer_exact', 'rng_exact', 'step_records_exact', 'validation_answers_exact')})
            (base / 'profile.json').write_text(json.dumps(profile))
            with self.assertRaises(ValueError):
                validate_training_certificates(cfg, identity)
            (base / 'resume.json').write_text(json.dumps(certificate))
            validate_training_certificates(cfg, identity)
            for invalid in (certificate | dict(identity_sha256='changed'), certificate | dict(success=False),
                            certificate | dict(checks=certificate['checks'] | dict(rng_exact=False))):
                (base / 'resume.json').write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    validate_training_certificates(cfg, identity)


if __name__ == '__main__':
    unittest.main()
