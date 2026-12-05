"""Regression cases for scientific normalization and crash/restart boundaries."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import types
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import COMPONENTS, batch_advantages, group_advantages, sample_std
from optimized_runtime import trim_completion
from recovery import archive_superseded, digest, recover_latest, save_checkpoint


class OptimizedTests(unittest.TestCase):
    def test_batch_whitening_uses_both_groups_not_separate_images(self):
        """A constant group must not acquire a fabricated advantage from another group."""
        weights = dict.fromkeys(COMPONENTS, 1.)
        groups = [[dict.fromkeys(COMPONENTS, x) for x in [0., .2, .5, 1.]],
                  [dict.fromkeys(COMPONENTS, 1.) for _ in range(4)]]
        result, _, audit = batch_advantages(groups, 'separate_norm', weights)
        self.assertLess(abs(sum(sum(g) for g in result)), 1e-12)
        self.assertLess(abs(sample_std(sum(result, [])) - 1), 1e-4)
        self.assertTrue(all(abs(x) < 1e-12 for x in result[1]))
        self.assertEqual(audit['responses'], 8)
        self.assertNotAlmostEqual(sample_std(result[0]), 1, places=2)

    def test_raw_sum_unchanged_and_all_constant_exact_zero(self):
        """G1 receives no extra whitening; a fully constant batch has exactly zero credit."""
        weights = dict.fromkeys(COMPONENTS, 1.)
        groups = [[dict.fromkeys(COMPONENTS, x) for x in [0., .2, .5, 1.]]] * 2
        values, _, audit = batch_advantages(groups, 'raw_sum', weights)
        self.assertEqual(values[0], group_advantages(groups[0], 'raw_sum', weights)[0])
        self.assertFalse(audit['applied'])
        constant = [[dict.fromkeys(COMPONENTS, 1.)] * 4] * 2
        self.assertEqual(batch_advantages(constant, 'separate_norm', weights)[0], [[0.] * 4] * 2)

    def test_first_eos_is_kept_padding_after_it_is_excluded(self):
        """Test distinct EOS/PAD, shared EOS/PAD, multiple EOS IDs, and budget truncation."""
        self.assertEqual(trim_completion([3, 4, 2, 0, 0], [2, 9]), ([3, 4, 2], True))
        self.assertEqual(trim_completion([3, 2, 2, 2], 2), ([3, 2], True))
        self.assertEqual(trim_completion([3, 9, 0], [2, 9]), ([3, 9], True))
        self.assertEqual(trim_completion([3, 4], 2), ([3, 4], False))

    def test_recovery_after_checkpoint_published_before_latest(self):
        """Reproduce an orphan completed checkpoint, stale LATEST, and stale future logs."""
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for step in [0, 2]:
                folder = output / f'checkpoint-{step}'
                folder.mkdir()
                for name in ['adapter_config.json', 'adapter_model.safetensors', 'state.pt']:
                    (folder / name).write_text(f'{step}')
                (folder / 'COMPLETE.json').write_text(json.dumps(dict(step=step, identity='run',
                       files={p.name: digest(p) for p in folder.iterdir()})))
            (output / 'LATEST.json').write_text('{"step": 0, "checkpoint": "checkpoint-0"}')
            (output / '.checkpoint-3-incomplete').mkdir()
            path, step = recover_latest(output, 'run')
            self.assertEqual(step, 2)
            self.assertEqual(json.loads((output/'LATEST.json').read_text())['step'], 2)
            # The original bug returned early here and left LATEST pointing to step zero.
            (output/'LATEST.json').write_text('{"step": 0, "checkpoint": "checkpoint-0"}')
            with patch.dict(sys.modules, {'torch': types.SimpleNamespace()}):
                save_checkpoint(output, None, None, 2, 'run', None)
            self.assertEqual(json.loads((output/'LATEST.json').read_text())['step'], 2)
            for step_ in [2, 3]:
                (output/'validation'/f'step-{step_:06d}').mkdir(parents=True)
                (output/'steps').mkdir(exist_ok=True)
                (output/'steps'/f'step-{step_:06d}.json').write_text('{}')
            archive = archive_superseded(output, 2)
            self.assertTrue((output/'validation'/'step-000002').exists())
            self.assertFalse((output/'validation'/'step-000003').exists())
            self.assertTrue((archive/'steps'/'step-000003.json').exists())
            (path/'state.pt').write_text('corrupt')
            with self.assertRaises(ValueError):
                recover_latest(output, 'run')
