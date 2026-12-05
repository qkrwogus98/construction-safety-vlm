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
from judge_protocol import CachedJudge, active_components, make_request, validate_reference, validate_result
from prepare_data import source_label, taxonomy_from_train, transform
from reward_rules import combine, group_advantages, rule_rewards, score_group

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "judge_config.json").read_text())
REFERENCE = {"source_situation": "no signal person during ladder truck operation",
             "hazard_name_target": "no signal person during ladder truck operation", "existence_target": "Exist"}
NORMAL_REFERENCE = {"source_situation": "signal person present during ladder truck operation",
                    "hazard_name_target": "No Hazard Detected", "existence_target": "Not exist",
                    "assessment": "normal", "scenario": "Y-18"}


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
    def test_exact_coordinate_keys_receive_credit_in_both_placements(self):
        """Bare and paired quoted keys retain the same binary coordinate reward."""
        for key in ('bbox_2d', '"bbox_2d"', "'bbox_2d'"):
            fragment = f'Coordinates: {key}: [1,2,30,40] are visible.'
            candidates = (answer('hazard', 'Exist', fragment),
                          answer('hazard', 'Exist', '', extra=fragment))
            for candidate in candidates:
                with self.subTest(key=key, candidate=candidate):
                    self.assertEqual(rule_rewards(candidate)['coordinate'], 1)

    def test_wrong_coordinate_keys_and_unpaired_quotes_receive_no_credit(self):
        """Valid numbers under a different key cannot earn the coordinate reward."""
        keys = ('not_bbox_2d', 'invalid_bbox_2d', 'prefixbbox_2d', 'bbox_2dsuffix',
                'bbox_2d_suffix', 'prefix-bbox_2d', 'bbox_2d-suffix',
                '"not_bbox_2d"', "'invalid_bbox_2d'", '"bbox_2d_suffix"',
                "\"bbox_2d'", "'bbox_2d\"", '"bbox_2d', "'bbox_2d",
                'bbox_2d"', "bbox_2d'")
        for key in keys:
            with self.subTest(key=key):
                r = rule_rewards(answer('hazard', 'Exist', f'{{{key}: [1,2,30,40]}}'))
                self.assertEqual((r['format'], r['coordinate']), (0.5, 0))

    def test_mixed_valid_and_invalid_coordinate_claims_receive_no_credit(self):
        """One valid box cannot hide an invalid claim in any accepted list form."""
        fragments = ('{"bbox_2d": [[1,2,30,40], [30,40,1,2]]}',
                     '{"bbox_2d": [1,2,30,40], [30,40,1,2]}',
                     'bbox_2d: [1,2,30,40]; "bbox_2d": [30,40,1,2]',
                     '{"not_bbox_2d": [1,2,30,40], "bbox_2d": [30,40,1,2]}')
        for fragment in fragments:
            with self.subTest(fragment=fragment):
                r = rule_rewards(answer('hazard', 'Exist', fragment))
                self.assertEqual((r['format'], r['coordinate']), (0.5, 0))
                self.assertTrue(r['diagnostics']['box_issues'])

    def test_correct_coordinates_do_not_require_correct_assessment(self):
        """No correctness gate is added to VEST's independent validity reward."""
        rules = rule_rewards(answer("wrong hazard", "Not exist"))
        r = combine(rules, {"type": 0, "existence": 0}, {"format": 1, "coordinate": 1, "semantic": 1})
        self.assertEqual(r["total"], 1.5)

    def test_empty_ordered_tags_earn_only_paper_format_dimension(self):
        """The stricter evaluation diagnostic must not silently become the reward."""
        r = rule_rewards("<think></think><reflect></reflect><answer></answer>")
        self.assertEqual(r["format"], 0.5)
        self.assertFalse(r["diagnostics"]["format_valid"])
        self.assertEqual(r["coordinate"], 0)

    def test_coordinate_failure_does_not_delete_format_signal(self):
        """Negative, reversed, nonfinite and missing boxes fail only coordinate validity."""
        for box in ("", '{"bbox_2d": [0,0,1001,50]}', '{"bbox_2d": [5,5,2,2]}',
                    '{"bbox_2d": [0,0,NaN,50]}', '{"bbox_2d": [0,0,4.5,50]}'):
            r = rule_rewards(answer("hazard", "Exist", box))
            self.assertEqual((r["format"], r["coordinate"]), (0.5, 0))

    def test_appendix_coordinate_variant_is_documented_not_json_repaired(self):
        """Numeric validity accepts the displayed adjacent-list variant explicitly."""
        r = rule_rewards(answer("hazard", "Exist", '{"bbox_2d": [1,2,3,4], [6,2,9,8]}'))
        self.assertEqual(r["coordinate"], 1)
        self.assertEqual(r["diagnostics"]["box_variants"], ["appendix_adjacent_lists"])

    def test_raw_sum_then_one_normalization_matches_hand_calculation(self):
        """Vary tag validity: totals 2.5, 1.5, 1.5, 0 have population variance .796875."""
        totals = []
        for f, b, t, e in ((.5,1,1,1), (0,1,0,1), (.5,0,1,1), (0,0,0,0)):
            totals.append(combine({"format":f,"coordinate":b},{"type":t,"existence":e},
                                  {"format":1,"coordinate":1,"semantic":1})["total"])
        result = group_advantages(totals)
        self.assertEqual(totals, [2.5, 1.5, 1.5, 0])
        self.assertEqual(result["mean"], 1.375)
        self.assertAlmostEqual(result["std"], math.sqrt(0.796875))
        for raw, actual in zip(totals, result["advantages"]):
            self.assertAlmostEqual(actual, (raw - 1.375)/(math.sqrt(0.796875) + 1e-6))

    def test_zero_variance_and_invalid_judge_are_different(self):
        """Constant legitimate scores give zero advantages; null is a failure."""
        self.assertEqual(group_advantages([1,1,1,1])["advantages"], [0,0,0,0])
        with self.assertRaises(ValueError):
            combine({"format":.5,"coordinate":1},{"type":None,"existence":1},
                    {"format":1,"coordinate":1,"semantic":1})

    def test_explicit_weights_required_before_api(self):
        """Unselected coefficients cannot accidentally become an all-ones experiment."""
        class NeverCall:
            def score(self, *args):
                """Fail if the test accidentally reaches an API-capable boundary."""
                raise AssertionError("Called before weight validation")
        with self.assertRaises(ValueError):
            score_group(REFERENCE, [answer("hazard","Exist")] * 4, "q", NeverCall(), {})

    def test_normal_dual_denominator_remains_two(self):
        """A correct normal Existence earns .5 semantics; no existence-only rescale."""
        class NormalJudge:
            def score(self, reference, text, question):
                """Return the required deterministic normal type plus existence."""
                return {"type": 0, "existence": 1}
        result = score_group(NORMAL_REFERENCE, [answer("No Hazard Detected", "Not exist")] * 4,
                             "q", NormalJudge(), {"format": 1, "coordinate": 1, "semantic": 1})
        self.assertTrue(result["zero_variance"])
        for row in result["rewards"]:
            self.assertEqual(row["dual_semantic"], .5)
            self.assertEqual(row["total"], 2)

    def test_normal_stale_judge_cannot_bypass_paper_gate(self):
        """Reject an old fake/third-party judge that awards normal type credit."""
        class StaleJudge:
            def score(self, reference, text, question):
                """Simulate the superseded v1 normal-type behavior."""
                return {"type": 1, "existence": 1}
        with self.assertRaises(ValueError):
            score_group(NORMAL_REFERENCE, ["candidate"] * 4, "q", StaleJudge(),
                        {"format": 1, "coordinate": 1, "semantic": 1})

    def test_old_format_scale_cannot_be_silently_used(self):
        """A v1 format=1 observation must fail the new coefficient contract."""
        with self.assertRaises(ValueError):
            combine({"format": 1, "coordinate": 1}, {"type": 1, "existence": 1},
                    {"format": 1, "coordinate": 1, "semantic": 1})


class JudgeTests(unittest.TestCase):
    def test_normal_type_never_calls_transport_even_if_candidate_claims_hazard(self):
        """GT decides type eligibility; a wrong normal candidate cannot activate it."""
        calls = []
        def transport(payload):
            """Record the sole normal existence request without making network calls."""
            calls.append(payload["text"]["format"]["name"])
            return {"result": {"score": 0, "reason": "false alarm"}, "returned_model": "r1", "usage": {}}
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG, d, live=True, transport=transport, runtime_version="test")
            try:
                text = answer("missing signal person", "Exist")
                self.assertEqual(judge.score(NORMAL_REFERENCE, text, "q"), {"type": 0, "existence": 0})
                self.assertEqual(judge.score_one(NORMAL_REFERENCE, text, "q", "type"), 0)
                judge.live = False
                self.assertEqual(judge.score(NORMAL_REFERENCE, text, "q"), {"type": 0, "existence": 0})
            finally:
                judge.close()
            self.assertEqual(calls, ["vest_existence"])
            self.assertEqual(len(list(Path(d).glob("score-*.json"))), 1)
        with self.assertRaises(ValueError):
            make_request(NORMAL_REFERENCE, text, "q", "type", CONFIG)

    def test_normal_existence_failure_is_not_a_zero_observation(self):
        """A free deterministic type score does not complete a failed semantic pair."""
        def fail(payload):
            """Return an infrastructure failure at the first and only paid boundary."""
            self.assertEqual(payload["text"]["format"]["name"], "vest_existence")
            raise TimeoutError("fixture")
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG, d, live=True, transport=fail, runtime_version="test")
            try:
                with self.assertRaises(RuntimeError):
                    score_group(NORMAL_REFERENCE, [answer("No Hazard Detected", "Not exist")] * 4,
                                "q", judge, {"format": 1, "coordinate": 1, "semantic": 1})
            finally:
                judge.close()
            self.assertEqual(len(list(Path(d).glob("score-*.json"))), 0)

    def test_abnormal_type_is_independent_of_candidate_existence(self):
        """A candidate's Not exist does not remove an eligible GT-abnormal type call."""
        calls = []
        def transport(payload):
            """Give known independent scores for the fixture's contradictory fields."""
            component = payload["text"]["format"]["name"]
            calls.append(component)
            return {"result": {"score": int(component == "vest_type"), "reason": "fixture"},
                    "returned_model": "r1", "usage": {}}
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG, d, live=True, transport=transport, runtime_version="test")
            try:
                self.assertEqual(judge.score(REFERENCE, answer(REFERENCE["hazard_name_target"], "Not exist"), "q"),
                                 {"type": 1, "existence": 0})
            finally:
                judge.close()
        self.assertEqual(calls, ["vest_type", "vest_existence"])

    def test_malformed_gt_polarity_fails_before_any_request(self):
        """Canonical target labels and metadata must agree before eligibility is set."""
        for ref in ({**NORMAL_REFERENCE, "hazard_name_target": "a hazard"},
                    {**REFERENCE, "hazard_name_target": "No Hazard Detected"},
                    {**REFERENCE, "existence_target": "The hazard exists"},
                    {**NORMAL_REFERENCE, "assessment": "abnormal"},
                    {**NORMAL_REFERENCE, "scenario": "N-18"},
                    {**NORMAL_REFERENCE, "scenario": None}):
            with self.assertRaises(ValueError):
                validate_reference(ref)
        self.assertEqual(active_components(NORMAL_REFERENCE), ("existence",))
        self.assertEqual(active_components(REFERENCE), ("type", "existence"))

    def test_synthetic_suite_uses_normal_zero_and_reduced_api_packets(self):
        """The fixed 20-case suite has 7 deterministic type scores and 33 calls."""
        rows = [sample(f"{p}-{i:02d}") for p in ("N", "Y") for i in range(1, 51)]
        suite = cases(taxonomy_from_train(rows))
        normal = [row for row in suite if row["reference"]["assessment"] == "normal"]
        self.assertEqual(len(suite), 20)
        self.assertEqual(len(normal), 7)
        self.assertTrue(all(row["expected"]["type"] == 0 for row in normal))
        self.assertEqual(sum(len(active_components(row["reference"])) for row in suite), 33)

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

    def test_cache_record_tampering_and_missing_model_pin_fail_closed(self):
        """A score file's identity alone cannot certify modified result/model data."""
        def transport(payload):
            """Return a deterministic score solely for writing a unit-test cache."""
            return {"result": {"score": 1, "reason": "fixture"}, "returned_model": "r1", "usage": {}}
        for field, replacement in (("component", "existence"), ("returned_model", "r2"),
                                   ("identity_key", "changed"), ("result", {"score": 0, "reason": "changed"})):
            with tempfile.TemporaryDirectory() as d:
                judge = CachedJudge(CONFIG, d, live=True, transport=transport, runtime_version="test")
                try:
                    judge.score_one(REFERENCE, "candidate", "q", "type")
                    path = next(Path(d).glob("score-*.json"))
                    value = json.loads(path.read_text())
                    value[field] = replacement
                    path.write_text(json.dumps(value))
                    with self.assertRaises(ValueError):
                        judge.score_one(REFERENCE, "candidate", "q", "type")
                finally:
                    judge.close()
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG, d, live=True, transport=transport, runtime_version="test")
            try:
                judge.score_one(REFERENCE, "candidate", "q", "type")
            finally:
                judge.close()
            (Path(d) / "RETURNED_MODEL.json").unlink()
            with self.assertRaises(ValueError):
                CachedJudge(CONFIG, d, live=False, transport=transport, runtime_version="test")

    def test_protocol_version_and_runtime_pin_require_new_cache(self):
        """A legacy normal-type policy or changed SDK cannot reuse committed rewards."""
        with tempfile.TemporaryDirectory() as d:
            judge = CachedJudge(CONFIG, d, runtime_version="test")
            judge.close()
            with self.assertRaises(ValueError):
                CachedJudge(CONFIG, d, runtime_version="different")
            identity_path = Path(d) / "IDENTITY.json"
            identity = json.loads(identity_path.read_text())
            identity["protocol"] = "vest-dual-semantic-api-v1"
            identity_path.write_text(json.dumps(identity))
            with self.assertRaises(ValueError):
                CachedJudge(CONFIG, d, runtime_version="test")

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
