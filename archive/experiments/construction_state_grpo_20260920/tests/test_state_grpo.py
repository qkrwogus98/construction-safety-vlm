"""Counterexample tests for masks, per-rollout scoring, splits, and gradients."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import ROOT
from evidence_grpo.constraints import DualConstraint
from evidence_grpo.policy_objective import grpo_loss
from evidence_grpo.schemas import RewardResult
from state_core import (StateCatalog, LABEL_FIELDS, batch_advantages, check_disjoint,
                        baseline_evaluation_summary, evaluation_summary, load_labels,
                        stable_order, state_reward)


def answer(situation, assessment="Normal"):
    """Make a valid v5 response with a replaceable state claim."""
    return ("<grounding>\nObject: cover; Box: [0, 0, 100, 100]\n</grounding>\n"
            f"<answer>\nAssessment: {assessment}\nSituation: {situation}\nRelated objects: cover\n</answer>")


def group(state):
    """Create a synthetic group where only the state component can vary."""
    return {"assessment": [RewardResult.scored(1, "test") for _ in state],
            "structure_consistency": [RewardResult.scored(1, "test") for _ in state],
            "name_iou_05": [RewardResult.scored(1, "test") for _ in state], "state": state}


class StateTests(unittest.TestCase):
    """Exercise failure cases that would otherwise silently corrupt rewards."""

    def setUp(self):
        """Use the real frozen vocabulary, without inventing actual human labels."""
        self.catalog = StateCatalog(json.loads((ROOT / "catalog.json").read_text()))
        self.row = {"id": "fixture", "scenario": "Y-02", "image_sha256": "fixture_sha"}
        self.label = {"state_reviewability": "clear", "state_value": "closed"}

    def score(self, phrase, label=None, mode="reviewed"):
        """Score a synthetic candidate using explicit image-level truth."""
        return state_reward(answer(phrase), self.row, self.label if label is None else label, self.catalog, mode)

    def test_new_rollouts_receive_different_scores(self):
        """A static old-answer correctness label must not be reused for G outputs."""
        self.assertEqual(self.score("hinged platform cover is closed").value, 1)
        self.assertEqual(self.score("hinged platform cover is open").value, 0)

    def test_mask_does_not_depend_on_candidate(self):
        """Missing annotation stays missing for both correct and wrong phrases."""
        for phrase in ("hinged platform cover is closed", "hinged platform cover is open", "nonsense"):
            result = self.score(phrase, {})
            self.assertFalse(result.valid)
            self.assertIsNone(result.value)

    def test_unreviewable_is_not_negative(self):
        """Unobservable state claims are absent from reward statistics."""
        self.assertFalse(self.score("hinged platform cover is closed", {"state_reviewability": "unreviewable"}).valid)

    def test_negation_and_contradiction_cannot_match_substring(self):
        """Guard against string-based reward hacking and off-target statements."""
        for phrase in ("hinged platform cover is not closed", "hinged platform cover is closed but is open",
                       "hinged platform cover is closed; other cover is open", "protective canopy is installed at the entrance"):
            self.assertEqual(self.score(phrase).value, 0)

    def test_omission_and_malformed_answer_are_valid_failures(self):
        """The model cannot avoid scoring by dropping the Situation field."""
        result = state_reward("invalid", self.row, self.label, self.catalog, "reviewed")
        self.assertTrue(result.valid)
        self.assertEqual(result.value, 0)

    def test_assessment_does_not_gate_state(self):
        """Incorrect binary decisions do not erase a valid state-learning signal."""
        result = state_reward(answer("hinged platform cover is closed", "Abnormal"), self.row,
                              self.label, self.catalog, "reviewed")
        self.assertEqual(result.value, 1)

    def test_source_mask_and_relabel_are_distinct_ablations(self):
        """Separate mask effect from correcting erroneous source state labels."""
        corrected = {"state_reviewability": "clear", "state_value": "open"}
        self.assertEqual(self.score("hinged platform cover is open", corrected).value, 1)
        self.assertEqual(self.score("hinged platform cover is open", corrected, "source_masked").value, 0)

    def test_masked_images_do_not_dilute_state_component(self):
        """Conditional normalization preserves contribution when an invalid image is added."""
        valid = group([RewardResult.scored(x, "fixture") for x in (0, 1, 0, 1)])
        masked = group([RewardResult.masked("fixture") for _ in range(4)])
        weights = {"structure_consistency": 0.1, "name_iou_05": 1, "state": 1}
        a, _, _ = batch_advantages([valid], weights, 0.5)
        b, _, audit = batch_advantages([valid, masked], weights, 0.5)
        self.assertEqual(b[1], [0, 0, 0, 0])
        self.assertEqual([v / 2 for v in b[0]], a[0])
        self.assertEqual(audit["state"]["valid_groups"], 1)

    def test_model_controlled_validity_rejected(self):
        """A generated parsing failure must not change image eligibility."""
        mixed = group([RewardResult.scored(1, "fixture"), RewardResult.masked("fixture")])
        with self.assertRaises(ValueError):
            batch_advantages([mixed], {"structure_consistency": 1, "name_iou_05": 1, "state": 1}, 0.5)

    def test_zero_variance_and_no_labels_produce_no_state_advantage(self):
        """Identical scores cannot manufacture policy-learning signal."""
        groups = [group([RewardResult.scored(1, "fixture")] * 4), group([RewardResult.masked("fixture")] * 4)]
        advantage, _, audit = batch_advantages(groups, {"structure_consistency": 1, "name_iou_05": 1, "state": 1}, 0.5)
        self.assertEqual(advantage, [[0] * 4, [0] * 4])
        self.assertEqual(audit["state"]["zero_variance_groups"], 1)

    def test_dual_direction_and_invalid_skip(self):
        """Measured accuracy loss increases λ; missing labels cannot change it."""
        dual = DualConstraint(.8, .1, .5, 5)
        dual.update([RewardResult.scored(0, "fixture")])
        self.assertAlmostEqual(dual.lambda_value, .58)
        dual.update([RewardResult.masked("fixture")])
        self.assertAlmostEqual(dual.lambda_value, .58)

    def test_paired_group_leakage_is_rejected(self):
        """Different IDs/bytes can still share the same paired filming group."""
        a = [{"id": "a", "image_sha256": "a", "metadata": {"raw_data_id": "site_Y-02_001"}}]
        b = [{"id": "b", "image_sha256": "b", "metadata": {"raw_data_id": "site_N-02_001"}}]
        with self.assertRaises(ValueError):
            check_disjoint(a, b)

    def test_schedule_stable_across_resume(self):
        """Epoch ordering is independent of input order and process hash seed."""
        rows = [{"id": str(i)} for i in range(20)]
        self.assertEqual(stable_order(rows, 2), stable_order(list(reversed(rows)), 2))
        self.assertNotEqual(stable_order(rows, 2, 0), stable_order(rows, 2, 1))

    def test_label_validation_rejects_pending_as_complete(self):
        """Fail closed instead of silently running an entirely masked experiment."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=LABEL_FIELDS)
                writer.writeheader()
                writer.writerow({**self.row, "attribute": "hinged_platform_cover_position", "source_state": "closed"})
            with self.assertRaises(ValueError):
                load_labels(path, [self.row], self.catalog, complete=True)

    def test_evaluation_denominators(self):
        """Unknown states are excluded; both conditional and joint rates are explicit."""
        records = [{"assessment": a, "state": reward.to_dict()} for a, reward in [
            (1, RewardResult.scored(0, "fixture")), (0, RewardResult.scored(0, "fixture")),
            (1, RewardResult.masked("fixture"))]]
        report = evaluation_summary(records)
        self.assertEqual(report["state_valid_images"], 2)
        self.assertEqual(report["correct_assessment_wrong_state_conditional_rate"], 1)
        self.assertEqual(report["correct_assessment_wrong_state_joint_rate"], .5)

    def test_sft_baseline_summary_preserves_masks_and_class_denominators(self):
        """Baseline metrics must not turn missing boxes or pending state labels into failures."""
        records = [
            {"expected_assessment": "normal", "predicted_assessment": "normal",
             "assessment": 1.0, "structure": 1.0,
             "name_iou": RewardResult.scored(0.5, "test", details={"matched": 1, "annotated_gt": 2}).to_dict()},
            {"expected_assessment": "normal", "predicted_assessment": "abnormal",
             "assessment": 0.0, "structure": 1.0,
             "name_iou": RewardResult.masked("no_boxes").to_dict()},
            {"expected_assessment": "abnormal", "predicted_assessment": None,
             "assessment": 0.0, "structure": 0.0,
             "name_iou": RewardResult.scored(1.0, "test", details={"matched": 1, "annotated_gt": 1}).to_dict()},
        ]
        report = baseline_evaluation_summary(records)
        self.assertEqual(report["assessment_correct"], 1)
        self.assertEqual(report["assessment_by_class"]["normal"]["recall"], 0.5)
        self.assertEqual(report["assessment_by_class"]["abnormal"]["recall"], 0.0)
        self.assertEqual(report["predicted_assessment_counts"]["unparseable"], 1)
        self.assertEqual(report["name_iou_05_valid_images"], 2)
        self.assertEqual(report["name_iou_05_masked_images"], 1)
        self.assertAlmostEqual(report["name_iou_05_micro_recall"], 2 / 3)
        self.assertIsNone(report["state_metric"])

    def test_real_autograd_moves_toward_higher_state_reward(self):
        """A real policy-gradient update increases probability of the correct state."""
        import torch
        logits = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
        optimizer = torch.optim.SGD([logits], lr=.1)
        old = torch.log_softmax(logits.detach(), 0)
        for action, advantage in [(0, -1.), (1, 1.)]:
            current = torch.log_softmax(logits, 0)[action:action + 1]
            loss, _ = grpo_loss(current, old[action:action + 1], old[action:action + 1], advantage, clip=.2, beta=.02)
            (loss / 2).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        optimizer.step()
        self.assertGreater(torch.softmax(logits, 0)[1].item(), .5)


if __name__ == "__main__":
    unittest.main()
