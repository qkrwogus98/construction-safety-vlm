"""Check G2 against an independent hand formula, including zero signal and scale."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import COMPONENTS, group_advantages


class G2Tests(unittest.TestCase):
    def test_four_component_normalization_then_sum_without_final_whitening(self):
        """Aligned rewards add four signals; no hidden final normalization may erase scale."""
        values = [0., .25, .5, 1.]
        rows = [dict.fromkeys(COMPONENTS, value) for value in values]
        mean = sum(values) / 4
        std = math.sqrt(sum((x - mean)**2 for x in values) / 3)
        actual, _ = group_advantages(rows, 'separate_norm', dict.fromkeys(COMPONENTS, 1.))
        for got, x in zip(actual, values):
            self.assertAlmostEqual(got, 4 * (x-mean)/(std+1e-4), places=12)

    def test_constant_components_create_no_artificial_signal(self):
        """All-equal assessment/structure leave only the two localization signals."""
        rows = [dict(assessment=1., structure=1., object_iou=.8, situation_iou=.9) for _ in range(4)]
        actual, _ = group_advantages(rows, 'separate_norm', dict.fromkeys(COMPONENTS, 1.))
        self.assertEqual(actual, [0.] * 4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
