"""Pure-CPU tests for frozen panel selection and group-signal summaries."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evidence_grpo.offline import COMPONENT_ROLES
from evidence_grpo.rollout_variance import (
    analyze_complete_groups,
    rollout_seed,
    select_balanced_rows,
)
from evidence_grpo.schemas import RewardResult


def stored_reward(value: float | None, valid: bool, role: str) -> dict:
    """Create one serialized reward for a synthetic rollout."""
    return RewardResult(value, valid, "fixture", role).to_dict()


def synthetic_rollout(sample_id: str, state: float, structure: float) -> dict:
    """Create a complete component dictionary without model dependencies."""
    rewards = {}
    for name, role in COMPONENT_ROLES.items():
        if name == "assessment":
            rewards[name] = stored_reward(state, True, role)
        elif name == "structure_consistency":
            rewards[name] = stored_reward(structure, True, role)
        elif name in {"factuality", "instance_link"}:
            rewards[name] = stored_reward(None, False, role)
        else:
            rewards[name] = stored_reward(1.0, True, role)
    return {"id": sample_id, "scenario": "fixture", "scores": {"rewards": rewards}}


class RolloutVarianceTests(unittest.TestCase):
    """Check deterministic membership and precise no-signal classifications."""

    def test_balanced_selection_preserves_panel_order_within_class(self) -> None:
        """A small profile must include both decisions even when the panel is class-blocked."""
        rows = [
            {"id": "n1", "assessment": "normal"},
            {"id": "n2", "assessment": "normal"},
            {"id": "a1", "assessment": "abnormal"},
            {"id": "a2", "assessment": "abnormal"},
        ]
        selected = select_balanced_rows(rows, ["n1", "n2", "a1", "a2"], 2)
        self.assertEqual([row["id"] for row in selected], ["n1", "a1"])

    def test_rollout_seed_is_stable_and_group_specific(self) -> None:
        """Resume must regenerate the same item while distinct rollouts receive distinct seeds."""
        self.assertEqual(rollout_seed(7, "x", 1), rollout_seed(7, "x", 1))
        self.assertNotEqual(rollout_seed(7, "x", 1), rollout_seed(7, "x", 2))

    def test_group_summary_separates_variance_from_all_invalid(self) -> None:
        """Assessment variation is signal while missing factuality is all-invalid."""
        group = [
            synthetic_rollout("x", 0.0, 1.0),
            synthetic_rollout("x", 1.0, 1.0),
            synthetic_rollout("x", 0.0, 1.0),
            synthetic_rollout("x", 1.0, 1.0),
        ]
        rows, analysis = analyze_complete_groups([group])
        summary = analysis["components"]
        self.assertFalse(rows[0]["any_objective_signal"])
        self.assertTrue(rows[0]["any_training_signal"])
        self.assertEqual(summary["assessment"]["status_counts"], {"ok": 1})
        self.assertEqual(summary["structure_consistency"]["status_counts"], {"zero_variance": 1})
        self.assertEqual(summary["factuality"]["status_counts"], {"all_invalid": 1})
        self.assertEqual(analysis["group_signal"]["groups_with_any_training_signal"], 1)


if __name__ == "__main__":
    unittest.main()
