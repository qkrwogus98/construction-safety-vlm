"""Check scientific reward semantics independently of model execution."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conditional_rewards import optimization_rewards, conditional_batch_advantages, signal_summary
from core import COMPONENTS, batch_advantages, normalize
from train import validate_config


def rewards(accuracy):
    """Make a fixture where wrong judgments can have better raw boxes."""
    return [dict(assessment=a, structure=1., object_iou=o, situation_iou=s)
            for a, o, s in zip(accuracy, [.60, .65, .95, .90], [.70, .80, .99, .95])]


class ConditionalTests(unittest.TestCase):
    """Protect gating position, evaluation compatibility, and fixed G2 settings."""

    def test_raw_inputs_and_format_are_preserved(self):
        """Wrong assessment must gate two IoUs without mutating logged/evaluated scores."""
        raw = rewards([1., 1., 0., 0.])
        raw[2]['structure'] = 0.
        before = copy.deepcopy(raw)
        shaped = optimization_rewards(raw)
        self.assertEqual(raw, before)
        self.assertEqual(shaped[0], raw[0])
        self.assertEqual(shaped[2], dict(assessment=0., structure=0., object_iou=0., situation_iou=0.))
        self.assertEqual(shaped[3]['structure'], 1.)

    def test_condition_before_normalization_matches_independent_formula(self):
        """Compute the intended raw-gated equation and reject post-normalization gating."""
        groups = [rewards([1., 1., 0., 0.]), rewards([1., 0., 1., 0.])]
        weights = dict.fromkeys(COMPONENTS, 1.)
        got, _, _, shaped = conditional_batch_advantages(groups, weights)
        manual = []
        for group in groups:
            vectors = [normalize([r[k] * (r['assessment'] if k.endswith('iou') else 1.)
                                  for r in group])[0] for k in COMPONENTS]
            manual.extend(map(sum, zip(*vectors)))
        self.assertEqual(sum(got, []), normalize(manual)[0])
        self.assertTrue(all(v < 0 for g, scores in zip(groups, got)
                            for r, v in zip(g, scores) if not r['assessment']))

    def test_all_correct_exactly_matches_g2(self):
        """When both images are correct, every final advantage must match G2 exactly."""
        groups = [rewards([1.] * 4)] * 2
        weights = dict.fromkeys(COMPONENTS, 1.)
        self.assertEqual(conditional_batch_advantages(groups, weights)[0],
                         batch_advantages(groups, 'separate_norm', weights)[0])

    def test_all_wrong_removes_location_but_not_format_signal(self):
        """An all-wrong batch is zero only when its remaining format reward is constant."""
        group = rewards([0.] * 4)
        weights = dict.fromkeys(COMPONENTS, 1.)
        self.assertEqual(conditional_batch_advantages([group] * 2, weights)[0], [[0.] * 4] * 2)
        group[0]['structure'] = 0.
        result = conditional_batch_advantages([group] * 2, weights)[0]
        self.assertLess(result[0][0], 0.)
        self.assertGreater(result[0][1], 0.)

    def test_zero_group_stays_zero_next_to_mixed_group(self):
        """Unfiltered G2 batch centering must not revive a constant all-wrong group."""
        groups = [rewards([0.] * 4), rewards([1., 0., 1., 0.])]
        scores, _, _, _ = conditional_batch_advantages(groups, dict.fromkeys(COMPONENTS, 1.))
        self.assertTrue(all(abs(v) < 1e-12 for v in scores[0]))

    def test_invalid_gate_and_scores_rejected(self):
        """Malformed correctness values or nonfinite IoUs must fail before learning."""
        for key, value in [('assessment', .5), ('object_iou', float('nan')), ('situation_iou', -1.)]:
            group = rewards([1.] * 4)
            group[0][key] = value
            with self.assertRaises(ValueError):
                optimization_rewards(group)

    def test_raw_class_metrics_include_all_candidates(self):
        """Class logs use raw correctness and never silently drop zero-signal responses."""
        raw = [rewards([1., 1., 0., 0.]), rewards([0.] * 4)]
        scores, _, _, shaped = conditional_batch_advantages(raw, dict.fromkeys(COMPONENTS, 1.))
        groups = [dict(row=dict(assessment=label), rewards=g, optimization_rewards=s)
                  for label, g, s in zip(['normal', 'abnormal'], raw, shaped)]
        audit = signal_summary(groups, scores)
        self.assertEqual(audit['classes']['normal']['sampled_accuracy'], .5)
        self.assertEqual(audit['classes']['abnormal']['sampled_accuracy'], 0.)
        self.assertEqual(audit['group_types'], dict(all_correct=0, mixed=1, all_wrong=1))
        self.assertGreater(audit['raw_reward_means']['object_iou'], audit['optimization_reward_means']['object_iou'])

    def test_only_authorized_config_delta_is_allowed(self):
        """B changes only the profile artifact path and the conditional reward contract."""
        config = json.loads((ROOT / 'config_b_1epoch.json').read_text())
        validate_config(config, 'train')
        for key, value in [('num_generations', 8), ('learning_rate', 2e-6), ('arm', 'raw_sum')]:
            changed = copy.deepcopy(config)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_config(changed, 'train')


if __name__ == '__main__':
    unittest.main(verbosity=2)
