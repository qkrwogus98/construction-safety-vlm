"""Regression checks for candidate integrity, privacy, and deterministic splits."""

import copy
import json
import math
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from choice_data import POLICY_FIELDS, iou, make_example, make_splits, nonvisual_baselines


def sample(sample_id="sample", box=None):
    """Return a synthetic train row with private labels that must not enter prompts."""
    return {
        "id": sample_id, "image": "/synthetic/image.jpg", "image_sha256": "abc",
        "width": 1600, "height": 1200, "exif_orientation": 6,
        "image_orientation_policy": "stored_pixels_no_exif", "split": "train",
        "focus_bbox_normalized_1000": box or [100.123456, 200.123456, 500.123456, 800.123456],
        "assessment": "SECRET_ASSESSMENT", "scenario": "SECRET_SCENARIO",
        "source_situation": "SECRET_DESCRIPTION", "hazard_name_target": "SECRET_HAZARD",
    }


class ChoiceDataTests(unittest.TestCase):
    """Exercise behavior that protects both learning targets and experiment validity."""

    def test_iou_geometry_and_validation(self):
        """Verify IoU values independently and reject invalid or nonfinite boxes."""
        self.assertEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
        self.assertEqual(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        for box in ([0, 0, 0, 1], [-1, 0, 1, 2], [0, 0, math.inf, 2],
                    [0, 0, math.nan, 2], [False, 0, 1, 2], [0, 0, 1001, 2]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                iou(box, [0, 0, 10, 10])

    def test_edge_tiny_and_full_image_candidates(self):
        """Every representable edge case must have four distinct choices and one best."""
        cases = ([0, 0, 1000, 1000], [0, 0, 0.0001, 0.0001],
                 [999.9999, 999.9999, 1000, 1000], [0, 0, 0.0001, 1000],
                 [999, 0, 1000, 1000], [100, 200, 500, 800])
        for box in cases:
            for seed in range(12):
                with self.subTest(box=box, seed=seed):
                    example = make_example(sample(box=box), seed)
                    self.assertEqual(len({tuple(b) for b in example["candidates"]}), 4)
                    scores = example["ious"]
                    target = example["target_index"]
                    self.assertGreaterEqual(scores[target], 0.98)
                    self.assertEqual(sum(x == max(scores) for x in scores), 1)
                    self.assertTrue(all(score <= 0.85 for i, score in enumerate(scores) if i != target))

    def test_unrepresentable_gt_fails_explicitly(self):
        """Refuse positive-area boxes that cannot survive the documented precision."""
        with self.assertRaisesRegex(ValueError, "precision"):
            make_example(sample(box=[0, 0, 0.000001, 0.000001]), 42)

    def test_determinism_permutation_and_no_mutation(self):
        """Repeat exactly across calls and vary candidate order across sample identities."""
        row = sample()
        before = copy.deepcopy(row)
        self.assertEqual(make_example(row, 7), make_example(row, 7))
        self.assertEqual(row, before)
        positions = {make_example(sample(str(i)), 7)["target_index"] for i in range(100)}
        self.assertEqual(positions, {0, 1, 2, 3})
        self.assertNotEqual(make_example(row, 7), make_example(row, 8))

    def test_policy_has_no_private_labels_or_answer_marker(self):
        """Keep reward targets outside inputs and format every choice identically."""
        example = make_example(sample(), 42)
        policy = example["policy"]
        self.assertEqual(set(policy), set(POLICY_FIELDS) | {"prompt"})
        self.assertNotIn("SECRET_", json.dumps(policy))
        self.assertNotIn("target_index", json.dumps(policy))
        lines = [line for line in policy["prompt"].splitlines() if re.match(r"^[A-D]:", line)]
        self.assertEqual(len(lines), 4)
        for line in lines:
            self.assertRegex(line, r"^[A-D]: \[\d+\.\d{4}, \d+\.\d{4}, \d+\.\d{4}, \d+\.\d{4}\]$")
        changed = sample()
        changed.update(assessment="different", scenario="different", source_situation="different")
        self.assertEqual(make_example(changed, 42)["policy"], policy)

    def test_train_probe_split_is_disjoint_order_invariant_and_strict(self):
        """Select only training rows with no duplicate IDs, regardless of input order."""
        rows = [sample(str(i)) for i in range(150)]
        training, probes = make_splits(rows, 42)
        self.assertEqual((training, probes), make_splits(reversed(rows), 42))
        self.assertEqual((len(training), len(probes)), (100, 32))
        self.assertFalse({r["id"] for r in training} & {r["id"] for r in probes})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            make_splits(rows + [rows[0]], 42)
        with self.assertRaisesRegex(ValueError, "Not enough"):
            make_splits(rows[:100], 42)
        with self.assertRaisesRegex(ValueError, "training rows only"):
            make_example({**sample(), "split": "test"}, 42)

    def test_nonvisual_baselines_report_actual_shortcut_scores(self):
        """A controlled choice set makes area, center, and fixed-position scores known."""
        example = {
            "candidates": [[0, 0, 1000, 1000], [0, 0, 10, 10],
                           [400, 400, 600, 600], [0, 0, 100, 100]],
            "target_box": [400, 400, 600, 600], "target_index": 2,
        }
        result = nonvisual_baselines([example])
        self.assertEqual(result["largest_area"]["selection_accuracy"], 0)
        self.assertAlmostEqual(result["largest_area"]["mean_iou"], 0.04)
        self.assertEqual(result["smallest_area"]["mean_iou"], 0)
        # Full-image and target boxes have equal center distance: first-choice tie.
        self.assertEqual(result["closest_center"]["selection_accuracy"], 0)
        self.assertEqual(result["always_A"]["count"], 1)
        self.assertIsNone(nonvisual_baselines([])["always_A"]["mean_iou"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
