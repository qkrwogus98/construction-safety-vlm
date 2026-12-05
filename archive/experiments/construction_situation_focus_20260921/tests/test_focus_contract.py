"""Unit tests for focus parsing, clipping and IoU behavior."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sft_focus"))

from focus_contract import (  # noqa: E402
    add_focus_to_answer,
    add_focus_to_prompt,
    box_iou,
    normalize_situation_box,
    parse_focus_response,
)


class FocusContractTests(unittest.TestCase):
    """Exercise rules that affect supervision and reward values."""

    def test_small_boundary_overshoot_is_logged_and_clipped(self):
        """A known 2.09px source overshoot remains usable under the frozen tolerance."""
        normalized, audit = normalize_situation_box([443.77, 152.6, 1787.1, 1082.09], 1920, 1080, 5.0)
        self.assertTrue(audit["was_clipped"])
        self.assertAlmostEqual(normalized[3], 1000.0)

    def test_large_boundary_overshoot_fails(self):
        """Clipping cannot silently repair materially invalid annotations."""
        with self.assertRaises(ValueError):
            normalize_situation_box([0, 0, 100, 106], 100, 100, 5.0)

    def test_focus_round_trip_preserves_v5_answer(self):
        """The new trajectory field must not rewrite the prior response contract."""
        answer = "<grounding>\nObject: ladder; Box: [1, 2, 3, 4]\n</grounding>\n<answer>\nAssessment: Normal\nSituation: stable ladder\nRelated objects: ladder\n</answer>"
        parsed = parse_focus_response(add_focus_to_answer(answer, [10, 20, 300, 400]))
        self.assertTrue(parsed["valid"])
        self.assertEqual(parsed["remainder"], answer)

    def test_invalid_focus_geometry_is_not_rewarded(self):
        """Out-of-range boxes fail parsing instead of receiving a clipped reward."""
        text = "<focus>\nSituation Box: [-1, 0, 100, 100]\n</focus>\n<grounding>x</grounding><answer>y</answer>"
        self.assertFalse(parse_focus_response(text)["valid"])

    def test_iou_has_expected_extremes(self):
        """Identical boxes score one and disjoint boxes score zero."""
        self.assertEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(box_iou([0, 0, 10, 10], [10, 10, 20, 20]), 0.0)

    def test_prompt_insertion_is_single_and_explicit(self):
        """The output order is changed exactly once."""
        prompt = "Header\nReturn exactly one <grounding> block followed by one <answer> block:\nTail"
        result = add_focus_to_prompt(prompt)
        self.assertEqual(result.count("<focus>"), 1)
        self.assertIn("one coarse Situation Box", result)


if __name__ == "__main__":
    unittest.main()
