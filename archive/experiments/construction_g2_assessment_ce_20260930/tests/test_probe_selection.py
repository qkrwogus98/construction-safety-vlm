"""Guard against accepting a disconnected or undefined CE gradient probe."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_gpu import select_alpha


class ProbeSelectionTests(unittest.TestCase):
    def test_predeclared_gradient_bounds(self):
        """Choose the largest allowed coefficient using training gradient ratios."""
        alpha, ratios = select_alpha([dict(rl_gradient_norm=2., ce_gradient_norm=10., valid_images=2)] * 4)
        self.assertEqual(alpha, .01)
        self.assertEqual(ratios, [5.] * 4)

    def test_disconnected_and_nonfinite_gradients_rejected(self):
        """A zero or nonfinite norm cannot justify a CE coefficient."""
        for key in ('rl_gradient_norm', 'ce_gradient_norm'):
            for value in (0., -1., float('nan'), float('inf')):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    item = dict(rl_gradient_norm=1., ce_gradient_norm=1., valid_images=2)
                    item[key] = value
                    select_alpha([item])

    def test_no_data_or_no_valid_image_rejected(self):
        """Do not start a pilot after an empty or wholly unusable probe."""
        for items in ([], [dict(rl_gradient_norm=1., ce_gradient_norm=1., valid_images=0)]):
            with self.assertRaises(ValueError):
                select_alpha(items)


if __name__ == '__main__':
    unittest.main()
