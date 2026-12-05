"""Offline reward tests cover coordinates, matching, parsing and label leakage risks."""
import itertools
from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).parent
SFT = HERE.parent / "construction_qwen3vl_sft_20260917"
if not SFT.is_dir():
    SFT = HERE.parent / "sft"
sys.path.insert(0, str(SFT))
from object_matching_v2 import ObjectOntology
from rewards import assessment, group_advantages, maximum_weight_pairs, score_response


def example():
    """Use a non-square image so a missing coordinate conversion cannot pass."""
    return dict(id="fixture", width=2000, height=1000, assessment="abnormal",
                coordinate_space="normalized_1000_xyxy", object_coordinate_space="original_pixels_xyxy",
                objects=[dict(name="worker", bbox_xyxy_px=[200, 100, 800, 900])])


def response(objects="The worker at [100, 100, 400, 900] is visible.", state="Abnormal"):
    """Build short contract-compatible answers without reasoning traces."""
    return f"<grounding>\n{objects}\n</grounding>\n<answer>\nAssessment: {state}.\nUnsafe.\n</answer>"


class RewardsTest(unittest.TestCase):
    """Compare training rewards to explicitly calculable examples."""
    def setUp(self):
        """Load the same frozen name ontology used by evaluation."""
        self.ontology = ObjectOntology.load(SFT / "object_ontology_v2.json")

    def score(self, text, row=None):
        """Evaluate one fixture with the real parser and ontology."""
        return score_response(text, row or example(), self.ontology)

    def test_normalized_coordinates(self):
        """Correct normalized boxes become exact non-square pixel boxes."""
        self.assertEqual(self.score(response())["total"], 1)

    def test_wrong_state_partial_credit(self):
        """Correct grounding alone earns exactly half, not full success."""
        self.assertEqual(self.score(response(state="Normal"))["total"], .5)

    def test_wrong_name(self):
        """Same box with an unrelated known class earns no grounding reward."""
        self.assertEqual(self.score(response("The ladder at [100, 100, 400, 900] is visible."))["grounding"], 0)

    def test_unknown_name(self):
        """Unknown strings are not silently treated as synonyms."""
        self.assertEqual(self.score(response("The xyz at [100, 100, 400, 900] is visible."))["grounding"], 0)

    def test_duplicate_predictions(self):
        """One GT never awards repeated credit for duplicated predictions."""
        result = self.score(response("The worker at [100, 100, 400, 900].\nThe worker at [100, 100, 400, 900]."))
        self.assertEqual(result["grounding"], 1)
        self.assertEqual(result["duplicates"], 1)

    def test_two_gt_one_prediction(self):
        """Recall denominator includes unmatched annotated objects."""
        row = example()
        row["objects"].append(dict(name="worker", bbox_xyxy_px=[1200, 100, 1800, 900]))
        self.assertEqual(self.score(response(), row)["grounding"], .5)

    def test_empty_gt_mask(self):
        """Absent localization target is masked, not assigned a perfect score."""
        row = example()
        row["objects"] = []
        result = self.score(response(state="Normal"), row)
        self.assertIsNone(result["grounding"])
        self.assertEqual(result["total"], 0)

    def test_invalid_coords(self):
        """Out-of-range normalized coordinates are rejected rather than clipped."""
        self.assertEqual(self.score(response("The worker at [100, 100, 1400, 900]."))["grounding"], 0)

    def test_no_assessment_in_grounding(self):
        """State claims outside answer are not used as assessment labels."""
        self.assertIsNone(assessment("<grounding>Assessment: Abnormal.</grounding>"))

    def test_conflicting_assessments(self):
        """Multiple answers do not get credit for mentioning both classes."""
        self.assertIsNone(assessment("<answer>\nAssessment: Normal.\nAssessment: Abnormal.\n</answer>"))

    def test_boxes_outside_grounding(self):
        """Coordinates in the answer block alone cannot farm grounding reward."""
        text = "<grounding>Unclear.</grounding><answer>\nAssessment: Abnormal.\nThe worker at [100, 100, 400, 900].</answer>"
        self.assertEqual(self.score(text)["grounding"], 0)

    def test_invalid_gt_fails(self):
        """Bad annotation metadata stops preparation instead of training on it."""
        row = example()
        row["objects"][0]["bbox_xyxy_px"] = [800, 100, 200, 900]
        with self.assertRaises(ValueError):
            self.score(response(), row)

    def test_non_greedy_matching(self):
        """Reassignment recovers 1.65 instead of a greedy 0.9 total."""
        self.assertEqual(maximum_weight_pairs([[.9, .8], [.85, 0]]), [(0, 1), (1, 0)])

    def test_matching_against_exhaustive(self):
        """Random small graphs agree with brute-force global optimum."""
        rng = random.Random(11)
        for n in range(1, 5):
            for _ in range(15):
                weights = [[rng.randrange(11) / 10 for _ in range(n)] for _ in range(n)]
                best = max(sum(weights[i][j] for i, j in enumerate(p)) for p in itertools.permutations(range(n)))
                got = sum(weights[i][j] for i, j in maximum_weight_pairs(weights))
                self.assertAlmostEqual(got, best)

    def test_zero_advantage(self):
        """Equal group rewards produce no artificial relative learning signal."""
        values, std = group_advantages([.5] * 4)
        self.assertEqual(values, [0] * 4)
        self.assertEqual(std, 0)

    def test_advantage_direction(self):
        """Above-mean reward has positive advantage and centered sum."""
        values, _ = group_advantages([0, .25, .5, 1])
        self.assertLess(values[0], 0)
        self.assertGreater(values[-1], 0)
        self.assertAlmostEqual(sum(values), 0)


if __name__ == "__main__":
    unittest.main()
