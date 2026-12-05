"""Tests for separated masked rewards and the constrained policy objective."""

from __future__ import annotations

import unittest

from evidence_grpo.masked_stats import NormalizationResult
from evidence_grpo.training_math import combine_separated_advantages


def result(values, status="ok"):
    """Build a compact normalization fixture."""
    return NormalizationResult(tuple(values), (True,) * len(values), len(values), 0.5, 0.5, status)


class TrainingMathTests(unittest.TestCase):
    """Verify masks, component separation, and λ direction in the combined advantage."""

    def test_masked_component_does_not_dilute_other_evidence(self):
        """An unavailable factuality label contributes neither a penalty nor a divisor."""
        normalized = {
            "iou": result([-1, 1]),
            "factuality": result([0, 0], "all_invalid"),
            "assessment": result([1, -1]),
        }
        values, details = combine_separated_advantages(
            normalized,
            {"iou": 1.0, "factuality": 1.0},
            constraint_component="assessment",
            lambda_value=0.5,
        )
        self.assertEqual(values, [-0.5, 0.5])
        self.assertEqual(details["active_objective_components"], ["iou"])

    def test_larger_lambda_strengthens_accuracy_direction(self):
        """When evidence conflicts with accuracy, λ must favor the accurate completion."""
        normalized = {
            "evidence": result([1, -1]),
            "assessment": result([-1, 1]),
        }
        low, _ = combine_separated_advantages(
            normalized, {"evidence": 1.0}, constraint_component="assessment", lambda_value=0.5
        )
        high, _ = combine_separated_advantages(
            normalized, {"evidence": 1.0}, constraint_component="assessment", lambda_value=2.0
        )
        self.assertGreater(low[0], low[1])
        self.assertLess(high[0], high[1])


if __name__ == "__main__":
    unittest.main()

