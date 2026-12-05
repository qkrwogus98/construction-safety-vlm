"""Behavioral regressions for adaptive priority, calibration, and persisted state."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptive import AccuracyController
from optimized_runtime import adaptive_weights
from core import COMPONENTS, batch_advantages
from calibration_contract import panel
from recovery import save_checkpoint, verify_checkpoint


class AdaptiveTests(unittest.TestCase):
    def test_lower_accuracy_increases_next_weight(self):
        """Low raw accuracy must increase λ even when rewards could normalize to zero."""
        controller = AccuracyController(.9, alpha=1.)
        result = controller.update([0]*8)
        self.assertAlmostEqual(controller.target, .88)
        self.assertAlmostEqual(controller.value, 1.044)
        self.assertEqual(result['applies_to'], 'next_optimizer_step')

    def test_high_accuracy_releases_weight_and_clips(self):
        """Meeting the target reduces priority, bounded below and above."""
        controller = AccuracyController(.9, alpha=1., rate=100.)
        controller.update([1]*8)
        self.assertEqual(controller.value, 0.)
        controller.update([0]*8)
        self.assertEqual(controller.value, 5.)

    def test_empty_observations_not_zero_accuracy(self):
        """Missing observations leave both EMA and λ unchanged; actual zeros update."""
        controller = AccuracyController(.9)
        before = controller.state_dict()
        controller.update([None, None])
        self.assertEqual(before, controller.state_dict())
        controller.update([0., 0.])
        self.assertNotEqual(before, controller.state_dict())

    def test_exact_state_resume(self):
        """Split the same observation stream at a checkpoint without changing future λ."""
        continuous, split = AccuracyController(.9), AccuracyController(.9)
        observations = [[0,1,0,0], [1,1,1,1], [1,0,0,1], [1,1,0,1]]
        for values in observations:
            continuous.update(values)
        for values in observations[:2]:
            split.update(values)
        restored = AccuracyController(.9)
        restored.load_state_dict(json.loads(json.dumps(split.state_dict())))
        for values in observations[2:]:
            restored.update(values)
        self.assertEqual(continuous.state_dict(), restored.state_dict())
        with self.assertRaises(ValueError):
            AccuracyController(.91).load_state_dict(split.state_dict())

    def test_invalid_values_rejected(self):
        """Do not let NaN or non-probability accuracy corrupt saved controller state."""
        controller = AccuracyController(.9)
        for values in ([float('nan')], [-1], [2]):
            with self.assertRaises(ValueError):
                controller.update(values)
        with self.assertRaises(ValueError):
            AccuracyController(.9, alpha=0)

    def test_lambda_one_is_exact_g2(self):
        """Compare against the actual frozen G2 core, including final batch normalization."""
        path = ROOT.parent/'construction_situation_iou_grpo_optimized_20260923'/'core.py'
        spec = importlib.util.spec_from_file_location('parent_g2_core', path)
        parent = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parent)
        weights = dict.fromkeys(COMPONENTS, 1.)
        group = [dict(zip(COMPONENTS, x)) for x in
                 [(0,1,.9,.9), (1,1,.2,.4), (1,0,.8,.1), (0,1,.3,.8)]]
        groups = [group, list(reversed(group))]
        effective = adaptive_weights(weights, AccuracyController(.9))
        self.assertEqual(batch_advantages(groups, 'separate_norm', effective),
                         parent.batch_advantages(groups, 'separate_norm', weights))
        controller = AccuracyController(.9)
        controller.value = 2.
        self.assertEqual(adaptive_weights(weights, controller)['assessment'], 2.)
        self.assertEqual(weights, dict.fromkeys(COMPONENTS, 1.))
        self.assertNotEqual(batch_advantages(groups, 'separate_norm', adaptive_weights(weights, controller))[0],
                            parent.batch_advantages(groups, 'separate_norm', weights)[0])

    def test_zero_variance_no_invented_signal(self):
        """Increasing λ cannot create credit from four equally wrong responses."""
        group = [dict(assessment=0., structure=1., object_iou=.5, situation_iou=.5)]*4
        weights = dict.fromkeys(COMPONENTS, 1.)
        weights['assessment'] = 5.
        values, audits, _ = batch_advantages([group]*2, 'separate_norm', weights)
        self.assertEqual(values, [[0.]*4]*2)
        self.assertEqual(audits[0]['component_std']['assessment'], 0.)

    def test_calibration_uses_train_ids_and_stable_order(self):
        """Selection is order-independent and fails on train/evaluation ID leakage."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(id=f't{i}') for i in range(300)]
            for split, data in [('train', rows), ('validation', [dict(id='v')]), ('test', [dict(id='test')])]:
                (root/f'{split}.jsonl').write_text('\n'.join(json.dumps(x) for x in data))
            config = dict(dataset_dir=str(root), seed=20260917)
            first = panel(config)
            (root/'train.jsonl').write_text('\n'.join(json.dumps(x) for x in reversed(rows)))
            self.assertEqual(first, panel(config))
            self.assertEqual(len(first), 200)
            (root/'validation.jsonl').write_text(json.dumps(rows[0]))
            with self.assertRaises(ValueError):
                panel(config)

    def test_checkpoint_captures_controller_with_optimizer(self):
        """Exercise the real checkpoint writer with a portable serializer replacing torch."""
        def save_json(value, path):
            """Expose the object passed to torch.save for a dependency-free regression."""
            Path(path).write_text(json.dumps(value))
        class Model:
            def save_pretrained(self, path, safe_serialization):
                """Create fake adapter files satisfying the real checkpoint checksum contract."""
                for name in ('adapter_config.json', 'adapter_model.safetensors'):
                    (path/name).write_text('fixture')
        controller = AccuracyController(.9)
        controller.update([0,1])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'torch': types.SimpleNamespace(save=save_json)}):
            optimizer = types.SimpleNamespace(state_dict=lambda: {'step': 1})
            target = save_checkpoint(Path(tmp), Model(), optimizer, 1, 'fixture', lambda: {'seed': 1},
                                     adaptive_state=controller.state_dict())
            state = json.loads((target/'state.pt').read_text())
            self.assertEqual(state['adaptive_state'], controller.state_dict())
            self.assertEqual(verify_checkpoint(target, 'fixture'), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
