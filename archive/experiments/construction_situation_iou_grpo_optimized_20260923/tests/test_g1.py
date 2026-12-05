"""Check G1's exact sum-then-normalize rule and matched experiment settings."""
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import COMPONENTS, group_advantages


class G1Tests(unittest.TestCase):
    def setUp(self):
        """Use the production raw-sum config as the tested source of truth."""
        self.config = json.loads((ROOT / 'config_raw_sum_1epoch.json').read_text())
        self.weights = self.config['reward_weights']

    def test_matched_g0_and_g2_conditions(self):
        """Keep every data/runtime/budget setting fixed except intended reward changes."""
        for filename in ('config_g0_no_situation_1epoch.json', 'config_separate_norm_1epoch.json'):
            expected = json.loads((ROOT / filename).read_text())
            expected['arm'] = 'raw_sum'
            expected['advantage_batch_normalization'] = False
            expected['profile_report'] = self.config['profile_report']
            expected['reward_weights']['situation_iou'] = 1.0
            self.assertEqual(self.config, expected)
        self.assertEqual(self.weights, dict.fromkeys(COMPONENTS, 1.0))

    def test_hand_calculated_single_normalization(self):
        """Verify all four raw components enter the sum before sample-SD normalization."""
        rows = [dict(zip(COMPONENTS, v)) for v in
                [(1, 1, .8, .9), (0, 1, .5, .4), (1, 0, .1, .3), (0, 0, .2, .1)]]
        totals = [3.7, 1.9, 1.4, .3]
        mean = sum(totals) / 4
        sd = math.sqrt(sum((x-mean)**2 for x in totals) / 3)
        actual, audit = group_advantages(rows, 'raw_sum', self.weights)
        for result, target in zip(actual, [(x-mean)/(sd+1e-4) for x in totals]):
            self.assertAlmostEqual(result, target, places=12)
        for result, target in zip(audit['raw_total_rewards'], totals):
            self.assertAlmostEqual(result, target, places=12)
        changed = [dict(row, situation_iou=0.) for row in rows]
        without_situation, _ = group_advantages(changed, 'raw_sum', self.weights)
        self.assertNotEqual(actual, without_situation)

    def test_constant_total_cancellation_is_preserved(self):
        """G1 must produce zero signal when varying rewards cancel in the raw sum."""
        rows = [dict(zip(COMPONENTS, v)) for v in
                [(1, 1, .2, .3), (0, 1, .8, .7), (1, 1, .1, .4), (0, 1, .9, .6)]]
        actual, _ = group_advantages(rows, 'raw_sum', self.weights)
        separate, _ = group_advantages(rows, 'separate_norm', self.weights)
        self.assertEqual(actual, [0.] * 4)
        self.assertTrue(any(abs(x) > 1e-6 for x in separate))


if __name__ == '__main__':
    unittest.main(verbosity=2)
