"""Unit tests for the v5 response parser and type-set contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evidence_grpo.parsing import canonical_type_equality, parse_v5_answer


VALID = """<grounding>
Object: hazardous-material storage; Box: [100, 100, 400, 400]
Object: fire extinguisher; Box: [500, 200, 600, 500]
</grounding>
<answer>
Assessment: Normal
Situation: fire extinguisher placed outside hazmat storage
Related objects: hazardous-material storage, fire extinguisher
</answer>"""


class ParsingTests(unittest.TestCase):
    """Verify that syntactic failure stays separate from semantic scoring."""

    def test_valid_answer_parses(self) -> None:
        """The documented v5 template should produce a complete parse."""
        parsed = parse_v5_answer(VALID)
        self.assertTrue(parsed.full_structure_valid)
        self.assertEqual(parsed.assessment, "normal")
        self.assertEqual(len(parsed.objects), 2)

    def test_duplicate_related_type_fails_set_contract(self) -> None:
        """Related objects must list each canonical type exactly once."""
        parsed = parse_v5_answer(VALID.replace(
            "hazardous-material storage, fire extinguisher",
            "hazardous-material storage, fire extinguisher, fire extinguisher",
        ))
        equal, details = canonical_type_equality(parsed, lambda value: value.casefold())
        self.assertFalse(equal)
        self.assertFalse(details["related_types_unique"])

    def test_bad_box_does_not_crash(self) -> None:
        """Malformed model output becomes a failed structure reward, not an exception."""
        parsed = parse_v5_answer(VALID.replace("[100, 100, 400, 400]", "[400, 100, 100, 400]"))
        self.assertFalse(parsed.full_structure_valid)
        self.assertIn("bbox_out_of_contract", parsed.errors)


if __name__ == "__main__":
    unittest.main()
