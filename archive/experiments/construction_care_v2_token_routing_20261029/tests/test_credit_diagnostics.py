"""Deterministic CPU checks for credit evidence, denominators and merging."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from credit_diagnostics import UNKNOWN, merge_credit_summaries, summarize_credit_records


def response(label="Abnormal", original=1.0, retained=0.0, reason="ok", reward=0.0,
             assessment=0.0, structure=0.0, accepted=False):
    """Build explicit synthetic audit evidence without a model or tokenizer."""
    applied = reason == "ok"
    localization = original - retained
    return dict(answer="text deliberately not reparsed", rewards={"assessment": reward}, advantage=original,
                assessment_localization_credit=dict(
                    reason=reason, modified_tokens=1 if applied else 0, label=label,
                    original_advantage=original, class_advantage=retained,
                    component_contributions=dict(assessment=assessment, structure=structure,
                                                 object_iou=localization, situation_iou=0.0),
                    removed_localization_credit=localization, parser_version="test-v2",
                    completion_terminated=not accepted, answer_closed=not accepted,
                    accepted_incomplete_tail=accepted))


def record(responses, gt="Normal", scenario="N-23", identity="sample"):
    """Wrap a complete sampled response group with explicit ground truth."""
    return dict(id=identity, gt_assessment=gt, scenario=scenario, responses=responses)


class CreditDiagnosticsTests(unittest.TestCase):
    """Verify semantics using tiny hand-computable groups and no external data."""

    def test_wrong_class_is_separate_from_zero_reward_and_unparsed(self):
        """Only a parsed class unequal to GT is wrong; reward zero is separate."""
        data = [record([
            response("Abnormal", 2.0, 0.0),
            response("Normal", 1.0, 1.0, reward=0.0, assessment=1.0),
            response("", 2.0, reason="missing_assessment"),
        ])]
        summary = summarize_credit_records(data)
        counts, rates = summary["overall"]["counts"], summary["overall"]["rates"]
        self.assertEqual(counts["wrong_class"], 1)
        self.assertEqual(counts["correct_class"], 1)
        self.assertEqual(counts["unknown_classification"], 1)
        self.assertEqual(counts["assessment_reward_failed"], 3)
        self.assertEqual(rates["wrong_class"], dict(numerator=1, denominator=2, rate=0.5))
        self.assertEqual(rates["classification_coverage"]["denominator"], 3)
        self.assertEqual(counts["wrong_class_all_positive_before"], 1)
        self.assertEqual(counts["wrong_class_all_positive_after"], 0)
        self.assertEqual(counts["effective_class_advantage_observed"], 2)
        self.assertEqual(summary["groups"]["overall"]["counts"]["all_wrong_groups"], 0)

    def test_parsed_fallback_retains_original_and_has_its_own_denominator(self):
        """A known unsafe-token fallback keeps positive original class credit."""
        data = [record([
            response(original=2.0, retained=-1.0, assessment=-1.0),
            response(original=3.0, retained=-9.0, reason="class_token_crosses_other_field_content"),
            response("", 10.0, reason="duplicate_assessment"),
        ])]
        summary = summarize_credit_records(data)["overall"]
        counts = summary["counts"]
        self.assertEqual((counts["applied"], counts["fallback"]), (1, 2))
        self.assertEqual(counts["wrong_class_all_responses"], 2)
        self.assertEqual(counts["wrong_class_all_positive_before"], 2)
        self.assertEqual(counts["wrong_class_all_positive_after"], 1)
        self.assertEqual(summary["rates"]["wrong_class_applied_positive_after"]["rate"], 0.0)
        self.assertEqual(summary["rates"]["wrong_class_fallback_positive_after"]["rate"], 1.0)
        self.assertEqual(summary["rates"]["wrong_class_fallback_positive_after"]["denominator"], 1)
        self.assertEqual(summary["fallback_reasons"], {
            "class_token_crosses_other_field_content": 1, "duplicate_assessment": 1})

    def test_missing_label_is_not_recovered_from_answer(self):
        """Diagnostics cannot override parser safety by reparsing output text."""
        value = response("", reason="malformed_assessment")
        value["answer"] = "<answer>\nAssessment: Abnormal\n</answer>"
        result = summarize_credit_records([record([value])])["overall"]["counts"]
        self.assertEqual(result["unknown_classification"], 1)
        self.assertEqual(result["wrong_class"], 0)
        self.assertEqual(result["effective_class_advantage_observed"], 0)

    def test_missing_ground_truth_keeps_effective_credit_but_classification_unknown(self):
        """Known tokens do not imply correctness when GT was not logged."""
        result = summarize_credit_records([record([response(retained=.2, assessment=.2)], gt=None)])
        counts = result["overall"]["counts"]
        self.assertEqual(counts["gt_label_unknown"], 1)
        self.assertEqual(counts["effective_class_positive"], 1)
        self.assertEqual(counts["wrong_class"], 0)
        self.assertEqual(result["by_gt_class"][UNKNOWN]["counts"]["responses"], 1)

    def test_old_missing_audit_is_unknown_and_original_advantage_still_observed(self):
        """Historical reward-only records cannot manufacture class evidence."""
        value = dict(answer="Assessment: Abnormal", rewards={"assessment": 0}, advantage=2)
        result = summarize_credit_records([record([value])])["overall"]
        self.assertEqual(result["counts"]["unknown_classification"], 1)
        self.assertEqual(result["counts"]["original_positive"], 1)
        self.assertEqual(result["counts"]["wrong_class"], 0)
        self.assertEqual(result["errors"]["missing_audit"], 1)
        self.assertEqual(result["fallback_reasons"], {"missing_reason": 1})

    def test_incomplete_tail_and_routing_definition(self):
        """Accepted unfinished tails are tracked independently of termination."""
        accepted = response(accepted=True)
        no_tokens = response()
        no_tokens["assessment_localization_credit"]["modified_tokens"] = 0
        result = summarize_credit_records([record([accepted, no_tokens])])["overall"]
        self.assertEqual(result["counts"]["applied"], 1)
        self.assertEqual(result["counts"]["fallback"], 1)
        self.assertEqual(result["counts"]["incomplete_tail_accepted_applied"], 1)
        self.assertEqual(result["rates"]["incomplete_tail_accepted_among_applied"]["rate"], 1)
        self.assertEqual(result["rates"]["completion_terminated"]["rate"], 0.5)
        self.assertEqual(result["errors"]["inconsistent_routing_audit"], 1)

    def test_disabled_audit_accepts_missing_component_values(self):
        """The disabled helper's explicit None components are absent evidence."""
        value = response("", reason="disabled")
        value["assessment_localization_credit"]["component_contributions"] = None
        value["assessment_localization_credit"]["answer_closed"] = None
        result = summarize_credit_records([record([value])])["overall"]
        self.assertEqual(result["counts"]["fallback"], 1)
        self.assertEqual(result["counts"]["structure_attribution_observed"], 0)
        self.assertIsNone(result["rates"]["answer_closed"]["rate"])

    def test_direct_retained_structure_attribution(self):
        """Positive retained structure is counted only when assessment is nonpositive."""
        data = [record([
            response(retained=.3, assessment=-.2, structure=.5),
            response(retained=.3, assessment=.1, structure=.2),
            response(retained=-.3, assessment=-.5, structure=.2),
            response(retained=.3, assessment=-.2, structure=.5, reason="unsafe_span"),
            response("Normal", retained=.2, assessment=0, structure=.2),
        ])]
        result = summarize_credit_records(data)["overall"]
        self.assertEqual(result["counts"]["structure_attribution_observed"], 4)
        self.assertEqual(result["counts"]["retained_structure_positive"], 2)
        self.assertEqual(result["counts"]["wrong_class_retained_structure_positive"], 1)
        self.assertEqual(result["rates"]["wrong_class_retained_structure_positive"],
                         dict(numerator=1, denominator=3, rate=1/3))

    def test_inconsistent_component_sum_excluded_from_attribution(self):
        """Contradictory component audits cannot justify structure attribution."""
        value = response(retained=3.0, assessment=0.0, structure=1.0)
        result = summarize_credit_records([record([value])])["overall"]
        self.assertEqual(result["counts"]["wrong_class_all_positive_after"], 1)
        self.assertEqual(result["counts"]["structure_attribution_observed"], 0)
        self.assertEqual(result["errors"]["inconsistent_retained_component_sum"], 1)

    def test_epsilon_treats_residual_as_zero_and_is_configurable(self):
        """Cancellation residuals and exactly epsilon are not positive signals."""
        data = [record([response(original=1e-16, retained=1e-16, assessment=1e-16),
                        response(original=1e-8, retained=1e-8, assessment=1e-8),
                        response(original=2e-8, retained=2e-8, assessment=2e-8)])]
        default = summarize_credit_records(data)["overall"]["counts"]
        exact = summarize_credit_records(data, 0)["overall"]["counts"]
        self.assertEqual(default["wrong_class_all_positive_before"], 1)
        self.assertEqual(default["wrong_class_all_positive_after"], 1)
        self.assertEqual(exact["wrong_class_all_positive_after"], 3)

    def test_class_imbalance_and_scenarios_use_own_counts(self):
        """Class rates retain true supports instead of averaging classes equally."""
        data = [record([response("Normal", reward=1)] * 9),
                record([response("Normal")], gt="Abnormal", scenario="Y-28")]
        summary = summarize_credit_records(data)
        self.assertEqual(summary["overall"]["rates"]["wrong_class"]["rate"], .1)
        self.assertEqual(summary["by_gt_class"]["Normal"]["counts"]["responses"], 9)
        self.assertEqual(summary["by_gt_class"]["Abnormal"]["rates"]["wrong_class"]["rate"], 1)
        self.assertEqual(summary["by_predicted_class"]["Abnormal"]["rates"]["wrong_class"]["rate"], None)
        self.assertEqual(summary["by_scenario"]["Y-28"]["counts"]["wrong_class"], 1)

    def test_all_wrong_groups_require_all_responses_to_be_classified(self):
        """All reward failures and all known-wrong responses are distinct groups."""
        data = [record([response(), response(reason="unsafe_span")]),
                record([response(), response("", reason="missing_assessment")]),
                record([response("Normal"), response()]),
                record([])]
        result = summarize_credit_records(data)["groups"]["overall"]
        self.assertEqual(result["counts"]["groups"], 4)
        self.assertEqual(result["counts"]["fully_classified_groups"], 2)
        self.assertEqual(result["counts"]["all_wrong_groups"], 1)
        self.assertEqual(result["counts"]["all_reward_failed_groups"], 3)
        self.assertEqual(result["counts"]["mixed_correct_wrong_groups"], 1)
        self.assertEqual(result["rates"]["all_wrong"], dict(numerator=1, denominator=2, rate=.5))
        self.assertEqual(result["rates"]["all_wrong_among_nonempty"]["rate"], 1/3)

    def test_missing_advantages_use_observed_denominator(self):
        """Absent before/after evidence is not silently treated as zero credit."""
        value = response()
        value.pop("advantage")
        value["assessment_localization_credit"].pop("original_advantage")
        value["assessment_localization_credit"].pop("class_advantage")
        result = summarize_credit_records([record([value])])["overall"]
        self.assertEqual(result["counts"]["wrong_class_all_responses"], 1)
        self.assertEqual(result["rates"]["wrong_class_all_positive_after"]["denominator"], 0)
        self.assertIsNone(result["rates"]["wrong_class_all_positive_after"]["rate"])
        self.assertEqual(result["rates"]["wrong_class_all_after_coverage"]["rate"], 0)
        self.assertEqual(result["errors"]["missing_class_advantage"], 1)

    def test_empty_result_is_json_safe_and_has_no_invented_rates(self):
        """No evidence returns explicit zero counts and None for every ratio."""
        result = summarize_credit_records([])
        json.dumps(result, allow_nan=False)
        self.assertTrue(all(value == 0 for value in result["overall"]["counts"].values()))
        self.assertTrue(all(value["rate"] is None for value in result["overall"]["rates"].values()))
        self.assertEqual(merge_credit_summaries([]), result)

    def test_merge_matches_single_pass_and_ignores_stale_rates(self):
        """Unequal shards merge integer counts rather than averaging ratios."""
        first = [record([response("Normal", reward=1)] * 9)]
        second = [record([response()], scenario="Y-47", identity="other")]
        shards = [summarize_credit_records(first), summarize_credit_records(second)]
        shards[0]["overall"]["rates"]["wrong_class"]["rate"] = .999
        before = copy.deepcopy(shards)
        actual = merge_credit_summaries(shards)
        self.assertEqual(actual, summarize_credit_records(first + second))
        self.assertEqual(shards, before)
        self.assertEqual(merge_credit_summaries([merge_credit_summaries(shards[:1]), shards[1]]), actual)

    def test_merge_rejects_mixed_epsilon_schema_and_noninteger_counts(self):
        """Incompatible thresholds and corrupt sufficient statistics fail clearly."""
        original = summarize_credit_records([])
        with self.assertRaisesRegex(ValueError, "different positive_epsilon"):
            merge_credit_summaries([original, summarize_credit_records([], 0)])
        wrong_version = copy.deepcopy(original)
        wrong_version["schema_version"] = 1000
        with self.assertRaisesRegex(ValueError, "schema"):
            merge_credit_summaries([wrong_version])
        wrong_count = copy.deepcopy(original)
        wrong_count["overall"]["counts"]["responses"] = .5
        with self.assertRaisesRegex(ValueError, "integer"):
            merge_credit_summaries([wrong_count])
        missing_groups = copy.deepcopy(original)
        missing_groups.pop("groups")
        with self.assertRaisesRegex(ValueError, "groups mapping"):
            merge_credit_summaries([missing_groups])

    def test_invalid_numbers_are_rejected_even_in_unused_metadata(self):
        """NaN/Infinity can never become a misleading JSON diagnostic result."""
        for invalid in (float("nan"), float("inf"), float("-inf")):
            value = response()
            value["assessment_localization_credit"]["original_common_divisor"] = invalid
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "nonfinite"):
                summarize_credit_records([record([value])])
        for epsilon in (-1, float("nan"), True, None):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                summarize_credit_records([], epsilon)

    def test_input_not_mutated_and_labels_are_case_normalized(self):
        """Diagnostics remain pure and tolerate canonical-label letter case."""
        data = [record([response(" abnormal ")], gt=" NORMAL ")]
        before = copy.deepcopy(data)
        result = summarize_credit_records(data)
        self.assertEqual(data, before)
        self.assertEqual(result["overall"]["counts"]["wrong_class"], 1)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
