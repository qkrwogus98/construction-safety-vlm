"""Unit tests for component masks, group normalization, and dual updates."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evidence_grpo.constraints import DualConstraint
from evidence_grpo.masked_stats import masked_group_normalize
from evidence_grpo.schemas import RewardResult


class MaskedStatisticsTests(unittest.TestCase):
    """Exercise edge cases that otherwise silently remove GRPO signal."""

    def test_masked_item_is_not_a_zero_observation(self) -> None:
        """Only applicable rewards determine the group mean and standard deviation."""
        results = [
            RewardResult.scored(0.0, "low"),
            RewardResult.masked("unknown"),
            RewardResult.scored(1.0, "high"),
        ]
        normalized = masked_group_normalize(results)
        self.assertEqual(normalized.valid_mask, (True, False, True))
        self.assertEqual(normalized.valid_count, 2)
        self.assertAlmostEqual(normalized.mean or -1, 0.5)
        self.assertEqual(normalized.advantages[1], 0.0)
        self.assertAlmostEqual(normalized.advantages[0], -1.0, places=6)
        self.assertAlmostEqual(normalized.advantages[2], 1.0, places=6)

    def test_zero_variance_has_no_artificial_signal(self) -> None:
        """Equal rollout rewards should yield zero advantages."""
        normalized = masked_group_normalize([
            RewardResult.scored(1.0, "same"),
            RewardResult.scored(1.0, "same"),
        ])
        self.assertEqual(normalized.status, "zero_variance")
        self.assertEqual(normalized.advantages, (0.0, 0.0))

    def test_all_invalid_batch_does_not_change_lambda(self) -> None:
        """A missing annotation cannot be interpreted as a constraint violation."""
        constraint = DualConstraint(target=0.9, learning_rate=0.2, lambda_value=0.7)
        update = constraint.update([
            RewardResult.masked("missing"),
            RewardResult.masked("unreviewable"),
        ])
        self.assertFalse(update.updated)
        self.assertEqual(update.reason, "all_invalid_skip")
        self.assertEqual(update.old_lambda, update.new_lambda)
        self.assertEqual(constraint.lambda_value, 0.7)

    def test_valid_constraint_violation_increases_lambda(self) -> None:
        """A measured mean below the lower bound should strengthen the penalty."""
        constraint = DualConstraint(target=0.9, learning_rate=0.2, lambda_value=0.7)
        update = constraint.update([
            RewardResult.scored(1.0, "correct", role="constraint"),
            RewardResult.scored(0.0, "wrong", role="constraint"),
        ])
        self.assertTrue(update.updated)
        self.assertTrue(math.isclose(update.new_lambda, 0.78))


if __name__ == "__main__":
    unittest.main()
