"""Failure-oriented tests for data leakage, reward separation and judge recovery."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_judge import answer, cases
from judge_protocol import CachedJudge, make_request, validate_result
from prepare_data import source_label, taxonomy_from_train, transform
from reward_rules import combine, group_advantages, rule_rewards, score_group

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "judge_config.json").read_text())
REFERENCE = {"source_situation": "no signal person during ladder truck operation",
             "hazard_name_target": "no signal person during ladder truck operation", "existence_target": "Exist"}


def sample(code):
    """Make a label-bearing source with sentinel coordinates to detect leakage."""
    decision = "abnormal" if code[0] == "N" else "normal"
    sentence = f"source condition {code}"
    return {"id": code, "scenario": code, "assessment": decision,
            "answer": f"Assessment: {decision.title()}\nSituation: {sentence}\n<focus>SECRET_GT_777</focus>",
            "image": "/path/" + code + ".jpg", "image_sha256": "abc", "width": 1920, "height": 1080,
            "image_orientation_policy": "stored_pixels_no_exif", "exif_orientation": 1,
            "objects": [{"name": "worker", "bbox_xyxy_px": [777, 1, 888, 9]}],
            "focus_bbox_normalized_1000": [777, 1, 888, 9], "metadata": {"SECRET_GT_777": True}}


class DataTests(unittest.TestCase):
    def setUp(self):
        """Build a full train-only vocabulary, as required by the converter."""
        self.rows = [sample(f"{p}-{i:02d}") for p in ("N", "Y") for i in range(1, 51)]
        self.taxonomy = taxonomy_from_train(self.rows)

    def test_all_scenarios_map_without_losing_normal_examples(self):
        """Every normal image remains a sample although final names share a category."""
        self.assertEqual(self.taxonomy["scenario_count"], 100)
        for row in self.rows:
            _, ref, _, _ = transform(row, self.taxonomy, "fixed instruction", "train")
            self.assertEqual(ref["existence_target"], "Exist" if row["scenario"][0] == "N" else "Not exist")
            self.assertEqual(ref["hazard_name_target"], f"source condition {row['scenario']}" if row["scenario"][0] == "N" else "No Hazard Detected")

    def test_label_metadata_stays_out_of_model_input_and_gt_boxes_out_of_reward(self):
        """Whitelist exports rather than strip a few known fields from a whole row."""
        row = self.rows[0]
        before = copy.deepcopy(row)
        policy, ref, draft, evaluation = transform(row, self.taxonomy, "fixed instruction", "train")
        self.assertEqual(policy["prompt"], "fixed instruction")
        self.assertFalse({"assessment", "scenario", "answer", "metadata", "objects"} & set(policy))
        for item in (policy, ref, draft):
            self.assertNotIn("777", json.dumps(item))
        self.assertIn("777", json.dumps(evaluation))
        self.assertFalse(draft["training_ready"])
        self.assertEqual(row, before)

    def test_heldout_label_cannot_silently_extend_taxonomy(self):
        """A held-out discrepancy must not rewrite the type map derived from train."""
        row = copy.deepcopy(self.rows[0])
        row["answer"] = row["answer"].replace("source condition N-01", "a newly defined condition")
        with self.assertRaises(ValueError):
            transform(row, self.taxonomy, "fixed", "test")

    def test_polarity_and_duplicate_fields_fail(self):
        """Prevent confusing the Y/N scenario convention with English yes/no labels."""
        for change in ({"assessment": "normal"}, {"answer": self.rows[0]["answer"] + "\nSituation: duplicate"}):
            row = {**self.rows[0], **change}
            with self.assertRaises(ValueError):
                source_label(row)

    def test_conflicting_train_labels_fail(self):
        """Do not pick one of several same-code reference sentences arbitrarily."""
        extra = copy.deepcopy(self.rows[0])
        extra["answer"] = extra["answer"].replace("source condition", "different condition")
        with self.assertRaises(ValueError):
            taxonomy_from_train(self.rows + [extra])


class RewardTests(unittest.TestCase):
    def test_correct_coordinates_do_not_require_correct_assessment(self):
        """No correctness gate is added to VEST's independent validity reward."""
        rules = rule_rewards(answer("wrong hazard", "Not exist"))
        r = combine(rules, {"type": 0, "existence": 0}, {"format": 1, "coordinate": 1, "semantic": 1})
        self.assertEqual(r["total"], 2)

    def test_empty_ordered_tags_earn_only_paper_format_dimension(self):
        """The stricter evaluation diagnostic must not silently become the reward."""
        r = rule_rewards("<think></think><reflect></reflect><answer></answer>")
        self.assertEqual(r["format"], 1)
        self.assertFalse(r["diagnostics"]["format_valid"])
        self.assertEqual(r["coordinate"], 0)

    def test_coordinate_failure_does_not_delete_format_signal(self):
        """Negative, reversed, nonfinite and missing boxes fail only coordinate validity."""
        for box in ("", '{"bbox_2d": [0,0,1001,50]}', '{"bbox_2d": [5,5,2,2]}',
                    '{"bbox_2d": [0,0,NaN,50]}', '{"bbox_2d": [0,0,4.5,50]}'):
            r = rule_rewards(answer("hazard", "Exist", box))
            self.assertEqual((r["format"], r["coordinate"]), (1, 0))

    def test_appendix_coordinate_variant_is_documented_not_json_repaired(self):
        """Numeric validity accepts the displayed adjacent-list variant explicitly."""
        r = rule_rewards(answer("hazard", "Exist", '{"bbox_2d": [1,2,3,4], [6,2,9,8]}'))
        self.assertEqual(r["coordinate"], 1)
        self.assertEqual(r["diagnostics"]["box_variants"], ["appendix_adjacent_lists"])

    def test_raw_sum_then_one_normalization_matches_hand_calculation(self):
        """For totals 3, 2.5, 2, 1 the mean is 2.125 and variance 0.546875."""
        totals = []
        for f, b, t, e in ((1,1,1,1), (1,1,0,1), (1,0,1,1), (1,0,0,0)):
            totals.append(combine({"format":f,"coordinate":b},{"type":t,"existence":e},
                                  {"format":1,"coordinate":1,"semantic":1})["total"])
        result = group_advantages(totals)
        self.assertEqual(totals, [3, 2.5, 2, 1])
        self.assertEqual(result["mean"], 2.125)
        self.assertAlmostEqual(result["std"], math.sqrt(0.546875))
        for raw, actual in zip(totals, result["advantages"]):
            self.assertAlmostEqual(actual, (raw - 2.125)/(math.sqrt(0.546875) + 1e-6))

    def test_zero_variance_and_invalid_judge_are_different(self):
        """Constant legitimate scores give zero advantages; null is a failure."""
        self.assertEqual(group_advantages([1,1,1,1])["advantages"], [0,0,0,0])
        with self.assertRaises(ValueError):
            combine({"format":1,"coordinate":1},{"type":None,"existence":1},
                    {"format":1,"coordinate":1,"semantic":1})

    def test_explicit_weights_required_before_api(self):
        """Unselected coefficients cannot accidentally become an all-ones experiment."""
        class NeverCall:
            def score(self, *args):
                """Fail if the test accidentally reaches an API-capable boundary."""
                raise AssertionError("Called before weight validation")
        with self.assertRaises(ValueError):
            score_group(REFERENCE, [answer("hazard","Exist")] * 4, "q", NeverCall(), {})


class JudgeTests(unittest.TestCase):
    def test_payload_excludes_image_and_gt_geometry(self):
        """Text judge receives no original image, filename or GT coordinate metadata."""
        ref = {**REFERENCE, "objects": "SECRET", "image": "SECRET", "bbox": "SECRET"}
        payload = make_request(ref, "candidate", "question", "type", CONFIG)
        self.assertNotIn("SECRET", json.dumps(payload))
        self.assertEqual(payload["input"][0]["content"][0]["type"], "input_text")

    def test_discrete_score_contract_rejects_bool_nan_null_and_confidence(self):
        """In-band failures are not valid negative rewards or extra confidence weights."""
        for score in (True, None, float("nan"), 1.1, 0.8):
            with self.assertRaises(ValueError):
                validate_result({"score":score,"reason":"reason"}, "type")
        with self.assertRaises(ValueError):
            validate_result({"score":0.5,"reason":"ambiguous"}, "existence")

    def test_resume_reuses_first_component_after_second_fails(self):
        """A partial pair is not a group reward; cached first score survives restart."""
        calls = []
        def fail_second(payload):
            """Simulate a transient failure without making any network request."""
            calls.append(payload["text"]["format"]["name"])
            if len(calls) == 2:
                raise TimeoutError("not logged")
            return {"result":{"score":1,"reason":"fixture"},"returned_model":"test-revision","usage":{}}
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG,d,live=True,transport=fail_second,runtime_version="test")
            try:
                with self.assertRaises(RuntimeError):
                    judge.score(REFERENCE,"candidate","q")
            finally:
                judge.close()
            self.assertEqual(len(list(Path(d).glob("score-*.json"))),1)
            judge = CachedJudge(CONFIG,d,live=True,transport=fail_second,runtime_version="test")
            try:
                self.assertEqual(judge.score(REFERENCE,"candidate","q"),{"type":1,"existence":1})
                self.assertEqual(judge.score(REFERENCE,"candidate","q"),{"type":1,"existence":1})
                self.assertEqual(len(calls),3)
            finally:
                judge.close()

    def test_changed_model_or_request_cannot_reuse_cached_score(self):
        """Bind reward cache to model, prompt, reference, candidate and runtime."""
        def transport(payload):
            """Return a deterministic unit-test score only."""
            return {"result":{"score":1,"reason":"fixture"},"returned_model":"r1","usage":{}}
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG,d,live=True,transport=transport,runtime_version="test")
            try:
                judge.score_one(REFERENCE,"candidate","q","type")
                judge.live = False
                with self.assertRaises(RuntimeError):
                    judge.score_one(REFERENCE,"changed","q","type")
                with self.assertRaises(RuntimeError):
                    judge.score_one({**REFERENCE,"hazard_name_target":"changed"},"candidate","q","type")
            finally:
                judge.close()
            with self.assertRaises(ValueError):
                CachedJudge({**CONFIG,"model":"changed"},d,runtime_version="test",transport=transport)

    def test_provider_revision_change_stops_scoring(self):
        """The same requested alias must not hide a returned-model change mid-run."""
        calls = []
        def transport(payload):
            """Simulate a provider model change between two score dimensions."""
            calls.append(1)
            return {"result":{"score":1,"reason":"fixture"},"returned_model":f"r{len(calls)}","usage":{}}
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG,d,live=True,transport=transport,runtime_version="test")
            try:
                with self.assertRaises(RuntimeError):
                    judge.score(REFERENCE,"candidate","q")
            finally:
                judge.close()
            self.assertEqual(len(list(Path(d).glob("score-*.json"))),1)

    def test_offline_mode_does_not_touch_transport(self):
        """Default offline behavior cannot incur a paid API request on a cache miss."""
        def never(payload):
            """Expose an accidental live call immediately."""
            raise AssertionError("unexpected network")
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG,d,live=False,transport=never,runtime_version="test")
            try:
                with self.assertRaises(RuntimeError):
                    judge.score(REFERENCE,"candidate","q")
            finally:
                judge.close()


if __name__ == "__main__":
    unittest.main()
