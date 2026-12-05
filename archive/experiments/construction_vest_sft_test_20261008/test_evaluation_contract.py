"""CPU regressions for evaluation input isolation and stored-pixel EXIF coverage."""
import types
import unittest

from data_contract import POLICY_FIELDS, candidate_seed
from evaluate_sft import infer, profile_rows


class EvaluationContractTests(unittest.TestCase):
    """Exercise the real inference adapter without allocating GPU or loading a model."""

    def test_test_answers_boxes_and_focus_prompt_never_reach_sampling(self):
        """A source dataset's Focus prompt and GT labels must not replace the VEST input."""
        captured = {}

        def sample(row, seed, **kwargs):
            """Record the exact policy payload forwarded to the original SFT runtime."""
            captured.update(row=row, seed=seed, kwargs=kwargs)
            return [{'text':'answer', 'ids':types.SimpleNamespace(tolist=lambda:[10,2]),
                     'tokens':2, 'terminated':True}]

        row = dict(id='test-id', image='/image.jpg', image_sha256='a'*64, width=100, height=80,
                   exif_orientation=6, image_orientation_policy='stored_pixels_no_exif',
                   prompt='SOURCE FOCUS PROMPT', answer='SECRET GT', assessment='abnormal',
                   focus_bbox_normalized_1000=[0,0,1000,1000])
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda:None))
        result = infer(row, 'frozen VEST prompt', {'seed':20260917},
                       (torch, None, types.SimpleNamespace(sample=sample)))
        self.assertEqual(set(captured['row']), POLICY_FIELDS)
        self.assertEqual(captured['row']['prompt'], 'frozen VEST prompt')
        self.assertEqual(captured['row']['exif_orientation'], 6)
        self.assertEqual(captured['seed'], candidate_seed(20260917, 0, 'test-id'))
        self.assertEqual(captured['kwargs'], {'count':1, 'greedy':True})
        self.assertEqual(result['generated_ids'], [10,2])

    def test_resource_probe_includes_rotated_raster_once(self):
        """Large normal images must not hide the test split's rotated-raster contract."""
        rows = [dict(id=str(i), width=100-i, height=100, exif_orientation=1) for i in range(6)]
        rows[-1]['exif_orientation'] = 6
        chosen = profile_rows(rows)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len({r['id'] for r in chosen}), 4)
        self.assertIn(rows[-1], chosen)
        self.assertIn(rows[0], chosen)


if __name__ == '__main__':
    unittest.main()
