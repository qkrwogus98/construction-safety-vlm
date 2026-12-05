"""CPU-only checks of safety errors, geometry and per-image joint success."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "construction_situation_focus_20260921" / "sft_focus"))
sys.path.insert(0, str(ROOT))
from object_matching_v2 import ObjectOntology
from evaluation import evaluation_details, summarize_evaluation
from validation import summarize


def ontology_fixture():
    """Use the real matcher with a tiny fixed ontology and audited aliases."""
    return ObjectOntology({"concepts": {"worker": {"aliases": ["person"]}, "helmet": {"aliases": []}}})


def row_fixture(identifier="image", count=1):
    """Provide non-square pixels to catch normalized-coordinate scaling mistakes."""
    return dict(id=identifier, width=200, height=100,
                focus_bbox_normalized_1000=[0, 0, 1000, 1000],
                objects=[dict(name="worker", bbox_xyxy_px=[0, 0, 100, 50])] * count)


def answer_fixture(objects=("worker; Box: [0, 0, 500, 500]",), close=True):
    """Generate complete object lines with an optional truncated answer tail."""
    text = "<focus>Situation Box: [0, 0, 1000, 1000]</focus>\n<grounding>\n"
    text += "\n".join("Object: " + item for item in objects)
    if close:
        text += "\n</grounding>\n<answer>\nAssessment: Normal\nSituation: visible\nRelated objects: worker\n</answer>"
    return text


def record_fixture(identifier="image", gt="normal", predicted="normal", success=True,
                   objects=("worker; Box: [0, 0, 500, 500]",), count=1, close=True):
    """Merge eval-only fields into the same envelope fields used by validation."""
    details = evaluation_details(answer_fixture(objects, close), row_fixture(identifier, count), ontology_fixture(), success)
    return dict(id=identifier, gt_assessment=gt, predicted_assessment=predicted,
                rewards={"assessment": float(success), "structure": float(close),
                         "object_iou": details["object_recall_05"], "situation_iou": details["focus_iou"]},
                hit_token_budget=not close, **details)


class EvaluationTests(unittest.TestCase):
    """Protect scientific metric definitions and malformed-record rejection."""

    def test_non_square_scaling_and_alias_match(self):
        """Correct normalized boxes and canonical aliases receive full credit."""
        record = record_fixture(objects=("person; Box: [0, 0, 500, 500]",))
        self.assertEqual(record["object_matched_075"], 1)
        self.assertTrue(record["joint_object_075"])
        self.assertEqual(record["focus_iou"], 1.0)

    def test_four_judgment_and_object_outcomes(self):
        """Joint success requires both tasks for the same image, not averaged scores."""
        wrong_box = ("worker; Box: [600, 600, 1000, 1000]",)
        records = [record_fixture("both"),
                   record_fixture("judgment", objects=wrong_box),
                   record_fixture("objects", predicted="abnormal", success=False),
                   record_fixture("neither", predicted="abnormal", success=False, objects=wrong_box)]
        result = summarize_evaluation(records)
        self.assertEqual(result["assessment_accuracy"], .5)
        self.assertEqual(result["object_recall_micro_05"], .5)
        self.assertEqual(result["joint_object_05_count"], 1)
        self.assertEqual(result["joint_object_05"], .25)

    def test_fn_fp_and_parse_failure_denominators(self):
        """Parsing errors are retained and separated from explicit normal/abnormal errors."""
        records = [record_fixture("fn", "abnormal", "normal", False),
                   record_fixture("fp", "normal", "abnormal", False),
                   record_fixture("ap", "abnormal", None, False, close=False),
                   record_fixture("np", "normal", None, False, close=False),
                   record_fixture("tp", "abnormal", "abnormal", True),
                   record_fixture("tn", "normal", "normal", True)]
        result = summarize_evaluation(records)
        self.assertEqual(result["false_negative_normal_count"], 1)
        self.assertEqual(result["false_positive_abnormal_count"], 1)
        self.assertAlmostEqual(result["false_negative_normal_rate"], 1/3)
        self.assertAlmostEqual(result["false_positive_abnormal_rate"], 1/3)
        self.assertEqual(result["abnormal_parse_failure_count"], 1)
        self.assertEqual(result["normal_parse_failure_count"], 1)
        self.assertEqual(result["abnormal_not_detected_count"], 2)

    def test_one_prediction_cannot_cover_two_same_class_truths(self):
        """One-to-one matching prevents a single box from satisfying duplicate-class GTs."""
        record = record_fixture(count=2)
        self.assertEqual(record["object_matched_05"], 1)
        self.assertEqual(record["object_recall_05"], .5)
        self.assertFalse(record["object_full_05"])
        self.assertFalse(record["joint_object_05"])

    def test_duplicate_prediction_does_not_manufacture_second_match(self):
        """Identical concept-box predictions are deduplicated before matching."""
        record = record_fixture(count=2, objects=("worker; Box: [0, 0, 500, 500]", "person; Box: [0, 0, 500, 500]"))
        self.assertEqual(record["duplicate_prediction_count"], 1)
        self.assertEqual(record["deduplicated_object_count"], 1)
        self.assertEqual(record["object_matched_05"], 1)

    def test_extra_prediction_reported_but_not_penalized_in_joint(self):
        """Match the retained coverage metric while exposing extra predicted boxes."""
        record = record_fixture(objects=("worker; Box: [0, 0, 500, 500]", "helmet; Box: [600, 600, 900, 900]"))
        self.assertTrue(record["joint_object_05"])
        self.assertEqual(record["unmatched_prediction_count_05"], 1)
        self.assertEqual(summarize_evaluation([record])["unmatched_prediction_count_05"], 1)

    def test_truncated_answer_keeps_valid_geometry_but_not_joint(self):
        """A complete box before truncation retains localization without claiming a judgment."""
        record = record_fixture(predicted=None, success=False, close=False)
        self.assertFalse(record["answer_closed"])
        self.assertTrue(record["object_full_075"])
        self.assertTrue(record["region_success_075"])
        self.assertFalse(record["joint_object_05"])
        self.assertFalse(record["joint_region_05"])

    def test_partial_or_invalid_boxes_receive_no_match(self):
        """Malformed lines and out-of-bounds boxes cannot create localization success."""
        record = record_fixture(objects=("worker; Box: [0, 0, 500", "worker; Box: [-1, 0, 500, 500]"))
        self.assertEqual(record["object_matched_05"], 0)
        self.assertEqual(record["invalid_or_incomplete_object_lines"], 2)

    def test_higher_iou_threshold_is_independent(self):
        """A two-thirds overlap passes .5 and fails .75 without altering the judgment."""
        record = record_fixture(objects=("worker; Box: [0, 0, 750, 500]",))
        self.assertTrue(record["joint_object_05"])
        self.assertFalse(record["joint_object_075"])

    def test_micro_and_image_mean_use_different_denominators(self):
        """Images containing more annotated objects contribute proportionally to micro recall."""
        result = summarize_evaluation([record_fixture("one"), record_fixture("three", count=3)])
        self.assertEqual(result["evaluation_gt_object_count"], 4)
        self.assertEqual(result["object_recall_micro_05"], .5)
        self.assertAlmostEqual(result["object_recall_image_mean_05"], 2/3)

    def test_zero_class_support_has_none_rate(self):
        """Missing abnormal examples must not be reported as zero abnormal error."""
        result = summarize_evaluation([record_fixture()])
        self.assertIsNone(result["false_negative_normal_rate"])
        self.assertIsNone(result["abnormal_parse_failure_rate"])

    def test_no_gt_and_bad_gt_geometry_are_rejected(self):
        """Undefined object populations and damaged annotations fail before scoring."""
        for replacement in ({"objects": []}, {"width": 0},
                            {"objects": [{"name": "worker", "bbox_xyxy_px": [0, 0, 201, 50]}]},
                            {"focus_bbox_normalized_1000": [0, 0, float("nan"), 1000]}):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                evaluation_details(answer_fixture(), dict(row_fixture(), **replacement), ontology_fixture(), True)

    def test_unknown_gt_object_name_is_rejected(self):
        """An ontology/annotation mismatch must fail instead of reducing model recall."""
        row = row_fixture()
        row["objects"] = [{"name": "unregistered object", "bbox_xyxy_px": [0, 0, 100, 50]}]
        with self.assertRaisesRegex(ValueError, "Unknown GT object name"):
            evaluation_details(answer_fixture(), row, ontology_fixture(), True)

    def test_unknown_predicted_object_remains_an_unmatched_prediction(self):
        """A valid box with an unrecognized name gets no canonical matching credit."""
        record = record_fixture(objects=("unregistered object; Box: [0, 0, 500, 500]",))
        self.assertEqual(record["output_box_count"], 1)
        self.assertEqual(record["deduplicated_object_count"], 1)
        for suffix in ("05", "075"):
            self.assertEqual(record[f"object_matched_{suffix}"], 0)
            self.assertEqual(record[f"unmatched_prediction_count_{suffix}"], 1)
            self.assertFalse(record[f"joint_object_{suffix}"])
        self.assertEqual(summarize_evaluation([record])["assessment_accuracy"], 1.0)

    def test_validation_class_counts_use_normalized_labels_without_mutation(self):
        """Macro F1 and safety supports must agree despite harmless case/space variants."""
        records = [record_fixture("tn"), record_fixture("tp", "abnormal", "abnormal", True),
                   record_fixture("fn", "abnormal", "normal", False),
                   record_fixture("fp", "normal", "abnormal", False),
                   record_fixture("np", "normal", None, False, close=False),
                   record_fixture("ap", "abnormal", None, False, close=False)]
        varied = copy.deepcopy(records)
        for record in varied:
            record["gt_assessment"] = " " + record["gt_assessment"].title() + " "
            if record["predicted_assessment"] is not None:
                record["predicted_assessment"] = "\t" + record["predicted_assessment"].upper() + " "
        before = copy.deepcopy(varied)
        result = summarize(varied)
        self.assertEqual(result, summarize(records))
        self.assertEqual(varied, before)
        self.assertEqual(result["classes"]["normal"]["support"], result["normal_support"])
        self.assertEqual(result["classes"]["abnormal"]["support"], result["abnormal_support"])
        self.assertAlmostEqual(result["macro_f1"], .4)

    def test_success_equality_matches_actual_frozen_scorer(self):
        """Correct, wrong, truncated, and repeated labels follow the frozen reward exactly."""
        # The server stores the frozen backend under grpo; the local research
        # workspace keeps it under its original experiment directory.
        candidates = [ROOT.parent / "grpo" / "rewards.py",
                      ROOT.parent / "construction_qwen3vl_grpo_20260917" / "rewards.py"]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Frozen backend rewards.py is missing: {candidates}")
        spec = importlib.util.spec_from_file_location("frozen_rewards_for_evaluation_test", path)
        frozen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen)
        from situation_prompt_v5 import scoring_text
        normal = answer_fixture()
        candidates = [("normal", normal), ("abnormal", normal),
                      ("abnormal", normal.replace("Assessment: Normal", "Assessment: Abnormal")),
                      ("normal", normal.replace("Assessment: Normal", "Assessment: nOrMaL")),
                      ("normal", answer_fixture(close=False)),
                      ("normal", normal.replace("Assessment: Normal", "Assessment: Normal\nAssessment: Abnormal"))]
        for index, (gt, answer) in enumerate(candidates):
            with self.subTest(index=index):
                row = dict(row_fixture(str(index)), assessment=gt,
                           coordinate_space="normalized_1000_xyxy", object_coordinate_space="original_pixels_xyxy")
                reward = frozen.score_response(scoring_text(answer), row, ontology_fixture())
                predicted = frozen.assessment(answer)
                success = reward["state"] == 1
                self.assertEqual(success, predicted == gt)
                record = dict(id=str(index), gt_assessment=gt, predicted_assessment=predicted,
                              rewards={"assessment": reward["state"]},
                              **evaluation_details(answer, row, ontology_fixture(), success))
                self.assertEqual(summarize_evaluation([record])["assessment_accuracy"], reward["state"])
        with self.assertRaisesRegex(ValueError, "Assessment success disagrees"):
            summarize_evaluation([record_fixture(success=False)])

    def test_schema_counts_and_reward_mismatches_are_rejected(self):
        """Corrupt or mixed-version stored metrics must not enter aggregate results."""
        for replacement in ({"evaluation_schema": "old"}, {"gt_object_count": 0},
                            {"object_matched_05": 2}, {"object_recall_05": .5},
                            {"joint_object_05": False}, {"predicted_assessment": "abnormal"},
                            {"gt_assessment": "unknown"}, {"predicted_assessment": "uncertain"},
                            {"rewards": {"assessment": 0.0}}, {"focus_iou": float("nan")}):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                summarize_evaluation([dict(record_fixture(), **replacement)])

    def test_population_ids_and_empty_records_are_rejected(self):
        """Duplicate image records cannot inflate the evaluation population."""
        with self.assertRaises(ValueError):
            summarize_evaluation([])
        with self.assertRaises(ValueError):
            summarize_evaluation([record_fixture(), record_fixture()])

    def test_measurement_does_not_mutate_annotations_or_rewards(self):
        """The evaluation path is additive and cannot change the training targets."""
        row = row_fixture()
        before = copy.deepcopy(row)
        details = evaluation_details(answer_fixture(), row, ontology_fixture(), True)
        self.assertEqual(row, before)
        self.assertNotIn("rewards", details)


if __name__ == "__main__":
    unittest.main(verbosity=2)
