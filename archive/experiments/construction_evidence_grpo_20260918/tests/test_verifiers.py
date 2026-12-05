"""Unit tests for reviewability and diagnostic reward boundaries."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evidence_grpo.parsing import parse_v5_answer
from evidence_grpo.verifiers import (
    factuality_reward,
    instance_link_reward,
    situation_bbox_center_diagnostic,
)


ANSWER = """<grounding>
Object: ladder; Box: [100, 100, 200, 300]
</grounding>
<answer>
Assessment: Abnormal
Situation: ladder is placed unsafely
Related objects: ladder
</answer>"""


class VerifierTests(unittest.TestCase):
    """Verify that unavailable labels are masked and diagnostics stay separate."""

    def test_missing_reviewability_is_masked(self) -> None:
        """Blank human fields must not become negative rewards."""
        result = factuality_reward({"reviewability": "", "state_correct": ""})
        self.assertFalse(result.valid)
        self.assertIsNone(result.value)

    def test_partial_review_uses_only_filled_fields(self) -> None:
        """A partial review averages known judgments without imputing blanks."""
        result = factuality_reward({
            "reviewability": "partial",
            "target_object_correct": "true",
            "state_correct": "false",
            "relation_correct": "",
        })
        self.assertTrue(result.valid)
        self.assertEqual(result.value, 0.5)

    def test_instance_link_needs_its_own_label(self) -> None:
        """Object/state labels do not imply a correct object-to-claim link."""
        result = instance_link_reward({
            "reviewability": "clear",
            "target_object_correct": "true",
        })
        self.assertFalse(result.valid)

    def test_situation_bbox_is_always_diagnostic(self) -> None:
        """A passing spatial heuristic must never be promoted to a reward."""
        source = {
            "width": 1000,
            "height": 1000,
            "metadata": {"situation_bboxes_xyxy_px": [[0, 0, 500, 500]]},
        }
        result = situation_bbox_center_diagnostic(parse_v5_answer(ANSWER), source)
        self.assertEqual(result.role, "diagnostic")
        self.assertEqual(result.value, 1.0)


if __name__ == "__main__":
    unittest.main()
