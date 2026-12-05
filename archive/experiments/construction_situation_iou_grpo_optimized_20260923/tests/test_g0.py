"""Verify that G0 removes situation-IoU learning without changing G2 conditions."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import COMPONENTS, group_advantages, normalize


class G0Tests(unittest.TestCase):
    def setUp(self):
        """Load the actual runnable G0 configuration for every test."""
        self.config = json.loads((ROOT / 'config_g0_no_situation_1epoch.json').read_text())
        self.weights = self.config['reward_weights']

    def test_only_situation_weight_and_profile_path_differ(self):
        """Protect equal training budgets and all other G2 comparison settings."""
        expected = json.loads((ROOT / 'config_separate_norm_1epoch.json').read_text())
        expected['reward_weights']['situation_iou'] = 0.0
        expected['profile_report'] = self.config['profile_report']
        self.assertEqual(self.config, expected)
        self.assertEqual(self.config['arm'], 'separate_norm')
        self.assertEqual(self.config['train_steps'] * self.config['prompts_per_step'], 13176)
        self.assertEqual(self.config['num_generations'], 4)

    def test_arbitrary_situation_changes_do_not_change_g0_advantages(self):
        """Situation coordinates may vary, but their IoU must have no G0 credit."""
        rows = [dict(zip(COMPONENTS, values)) for values in
                [(1, 1, .8, .1), (0, 1, .7, .9), (1, 0, .3, .4), (0, 1, .9, .2)]]
        changed = [dict(row, situation_iou=value) for row, value in zip(rows, [1, 0, 0, 1])]
        a, audit = group_advantages(rows, 'separate_norm', self.weights)
        b, changed_audit = group_advantages(changed, 'separate_norm', self.weights)
        self.assertEqual(a, b)
        self.assertEqual(audit['raw_total_rewards'], changed_audit['raw_total_rewards'])
        expected = [0.] * 4
        for name in ('assessment', 'structure', 'object_iou'):
            normalized, _ = normalize([row[name] for row in rows])
            expected = [x+y for x, y in zip(expected, normalized)]
        self.assertEqual(a, expected)

    def test_situation_only_variance_has_no_g0_policy_reward(self):
        """Do not reward focus-IoU variation when all active rewards are constant."""
        rows = [dict(assessment=1., structure=1., object_iou=.8, situation_iou=v)
                for v in [0., .25, .75, 1.]]
        a, audit = group_advantages(rows, 'separate_norm', self.weights)
        self.assertEqual(a, [0.] * 4)
        self.assertGreater(audit['component_std']['situation_iou'], 0.)
        g2, _ = group_advantages(rows, 'separate_norm', dict(self.weights, situation_iou=1.))
        self.assertNotEqual(g2, a)


if __name__ == '__main__':
    unittest.main(verbosity=2)
