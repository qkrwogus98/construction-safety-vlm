"""Tests for the exact difference between the two GRPO arms."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "construction_situation_focus_20260921" / "sft_focus"))

from core import COMPONENTS, discordance_rate, group_advantages, normalize, rollout_seed  # noqa: E402


class SituationIoUCoreTests(unittest.TestCase):
    """Verify normalization, zero-variance and reproducibility rules."""

    def setUp(self):
        """Use equal weights so only normalization placement differs."""
        self.weights = {name: 1.0 for name in COMPONENTS}

    def test_constant_reward_has_no_artificial_signal(self):
        """Equal rewards must yield exact zero advantages."""
        advantages, deviation = normalize([0.5, 0.5, 0.5, 0.5])
        self.assertEqual(advantages, [0.0] * 4)
        self.assertEqual(deviation, 0.0)

    def test_raw_sum_and_separate_normalization_are_distinct(self):
        """The two arms must differ when component scales and preferences differ."""
        rewards = [
            {"assessment": 1, "structure": 1, "object_iou": 0.9, "situation_iou": 0.1},
            {"assessment": 1, "structure": 1, "object_iou": 0.8, "situation_iou": 0.8},
            {"assessment": 0, "structure": 1, "object_iou": 0.7, "situation_iou": 0.9},
            {"assessment": 0, "structure": 0, "object_iou": 0.1, "situation_iou": 0.2},
        ]
        raw, _ = group_advantages(rewards, "raw_sum", self.weights)
        separate, _ = group_advantages(rewards, "separate_norm", self.weights)
        self.assertNotEqual(raw, separate)
        self.assertAlmostEqual(sum(raw), 0.0, places=6)
        self.assertAlmostEqual(sum(separate), 0.0, places=6)

    def test_object_reward_is_not_gated_by_situation_reward(self):
        """A zero situation score must leave the object component unchanged."""
        rewards = [
            {"assessment": 1, "structure": 0, "object_iou": 0.8, "situation_iou": 0.0},
            {"assessment": 1, "structure": 0, "object_iou": 0.2, "situation_iou": 0.0},
        ]
        _, audit = group_advantages(rewards, "separate_norm", self.weights)
        self.assertGreater(audit["component_normalized"]["object_iou"][0], 0)
        self.assertEqual(audit["component_normalized"]["situation_iou"], [0.0, 0.0])

    def test_discordance_uses_only_pairs_with_both_preferences(self):
        """Ties do not create a false accuracy–situation conflict."""
        rewards = [
            {"assessment": 1, "structure": 1, "object_iou": 0.5, "situation_iou": 0.1},
            {"assessment": 0, "structure": 1, "object_iou": 0.5, "situation_iou": 0.9},
            {"assessment": 0, "structure": 1, "object_iou": 0.5, "situation_iou": 0.2},
        ]
        result = discordance_rate(rewards, "assessment", "situation_iou")
        self.assertEqual(result["comparable_pairs"], 2)
        self.assertEqual(result["discordant_pairs"], 2)

    def test_rollout_seed_is_stable_and_candidate_specific(self):
        """Both arms receive the same seed schedule without reusing a candidate seed."""
        self.assertEqual(rollout_seed(7, 3, "x", 1), rollout_seed(7, 3, "x", 1))
        self.assertNotEqual(rollout_seed(7, 3, "x", 1), rollout_seed(7, 3, "x", 2))


if __name__ == "__main__":
    unittest.main()
