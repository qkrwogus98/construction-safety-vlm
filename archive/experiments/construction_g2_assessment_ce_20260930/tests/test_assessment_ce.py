"""Pure standard-library tests for generated-prefix CE planning."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assessment_ce import build_assessment_ce_plan, ce_enabled, summarize_plans


PREFIX = (
    "<focus>\nSituation Box: [1, 2, 3, 4]\n</focus>\n"
    "<grounding>\nObject: scaffold; Box: [5, 6, 7, 8]\n</grounding>\n"
    "<answer>\nAssessment:"
)
FUTURE = "\nSituation: OLD FUTURE MUST NOT SURVIVE\nRelated objects: scaffold\n</answer>"


class FakeTokenizer:
    """A reversible greedy tokenizer with controllable multi-token class labels."""

    def __init__(self, pieces=()):
        """Install named pieces, then dynamically allocate character fallbacks."""
        self.ids = {}
        self.pieces = {}
        for piece in pieces:
            self.token(piece)

    def token(self, piece):
        """Return one token ID for exactly this text, including artificial pieces."""
        if piece not in self.ids:
            index = len(self.ids) + 1
            self.ids[piece] = index
            self.pieces[index] = piece
        return self.ids[piece]

    def encode(self, text, add_special_tokens=False):
        """Greedily encode without implicitly inserting special tokens."""
        if add_special_tokens:
            raise AssertionError("Planning must disable added special tokens")
        result = []
        while text:
            candidates = [piece for piece in self.ids if text.startswith(piece)]
            piece = max(candidates, key=len) if candidates else text[0]
            result.append(self.token(piece))
            text = text[len(piece):]
        return result

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        """Expose exact token concatenation and reject whitespace cleanup requests."""
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Planner must preserve text and all special tokens")
        return "".join(self.pieces[int(index)] for index in ids)


class AssessmentPlanTests(unittest.TestCase):
    """Verify target replacement, prefix provenance, and conservative rejection."""

    def setUp(self):
        """Use a two-token Abnormal target and a one-token Normal target."""
        self.tokenizer = FakeTokenizer(("Assessment", " Normal", " Ab", "normal"))

    def plan(self, text, truth="abnormal"):
        """Build a plan from a source completion without any GT answer text."""
        return build_assessment_ce_plan(self.tokenizer, self.tokenizer.encode(text), truth)

    def test_wrong_class_replaced_and_all_future_removed(self):
        """Correct a wrong class while preserving sampled boxes and object names."""
        plan = self.plan(PREFIX + " Normal" + FUTURE)
        self.assertTrue(plan.valid)
        self.assertEqual(plan.source_class, "Normal")
        self.assertEqual(plan.target_class, "Abnormal")
        self.assertEqual(self.tokenizer.decode(plan.completion_ids), PREFIX + " Abnormal")
        self.assertNotIn("OLD FUTURE", self.tokenizer.decode(plan.completion_ids))
        self.assertEqual(plan.target_length, 2)

    def test_correct_class_remains_a_valid_supervision_target(self):
        """Correct sampled classes still have a supervised likelihood objective."""
        plan = self.plan(PREFIX + " Normal" + FUTURE, "normal")
        self.assertTrue(plan.valid)
        self.assertEqual(plan.target_length, 1)
        self.assertEqual(plan.source_class, plan.target_class)

    def test_prefix_original_token_ids_are_preserved(self):
        """Do not canonicalize alternative sampled tokenizations of the prefix."""
        before_marker = PREFIX[:-len("Assessment:")]
        prefix_ids = self.tokenizer.encode(before_marker) + [
            self.tokenizer.token("Assess"), self.tokenizer.token("ment"), self.tokenizer.token(":")
        ]
        source = prefix_ids + self.tokenizer.encode(" Normal" + FUTURE)
        plan = build_assessment_ce_plan(self.tokenizer, source, "abnormal")
        self.assertTrue(plan.valid)
        self.assertEqual(plan.completion_ids[:plan.prefix_length], tuple(prefix_ids))

    def test_counterfactual_target_uses_its_own_multi_token_sequence(self):
        """The replacement can have a different number of tokens than the old class."""
        plan = self.plan(PREFIX + " Normal" + FUTURE)
        target_ids = plan.completion_ids[plan.prefix_length:]
        self.assertEqual([self.tokenizer.pieces[token] for token in target_ids], [" Ab", "normal"])
        self.assertEqual(plan.prefix_length + plan.target_length, len(plan.completion_ids))

    def test_separator_spaces_tabs_and_crlf_are_preserved(self):
        """Whitespace is part of the supervised suffix with no automatic cleanup."""
        plan = self.plan(PREFIX + " \t  Normal\r\nSituation: ignored")
        self.assertTrue(plan.valid)
        self.assertEqual(plan.target_text, " \t  Abnormal")
        self.assertEqual(plan.prefix_text, PREFIX)

    def test_no_separator_is_not_silently_inserted(self):
        """A token-aligned no-space field remains exactly as generated."""
        plan = self.plan(PREFIX + "Normal" + FUTURE)
        self.assertTrue(plan.valid)
        self.assertEqual(plan.target_text, "Abnormal")

    def test_missing_assessment_rejected(self):
        """Missing class fields must not fall back to a GT full response."""
        self.assertEqual(self.plan(PREFIX.replace("Assessment:", "Decision:") + " Normal").reason,
                         "missing_assessment")

    def test_duplicate_assessment_rejected_even_if_second_is_malformed(self):
        """A second field makes target selection ambiguous regardless of its value."""
        for duplicate in ("Assessment: Abnormal", "Assessment ???"):
            with self.subTest(duplicate=duplicate):
                self.assertEqual(self.plan(PREFIX + " Normal\n" + duplicate).reason,
                                 "duplicate_assessment")

    def test_malformed_or_incomplete_class_rejected(self):
        """Incomplete labels and added prose are not silently interpreted as classes."""
        for value in ("", " Nor", " Abnorm", " Normal or Abnormal", " Normalish", " Normal.\n"):
            with self.subTest(value=value):
                self.assertEqual(self.plan(PREFIX + value).reason, "malformed_assessment")

    def test_complete_class_survives_later_truncation(self):
        """No future Situation is needed when the class itself is complete."""
        for future in ("", "\nSituation: trunc"):
            with self.subTest(future=future):
                self.assertTrue(self.plan(PREFIX + " Normal" + future).valid)

    def test_normal_is_not_matched_inside_abnormal(self):
        """Treat the two class values as complete strings, not substrings."""
        plan = self.plan(PREFIX + " Abnormal" + FUTURE, "normal")
        self.assertTrue(plan.valid)
        self.assertEqual(plan.source_class, "Abnormal")
        self.assertEqual(plan.target_class, "Normal")

    def test_case_and_outer_ground_truth_whitespace_canonicalized(self):
        """Only source spelling and GT class casing may be canonicalized."""
        plan = self.plan(PREFIX + " normal" + FUTURE, "  ABNORMAL  ")
        self.assertTrue(plan.valid)
        self.assertEqual(plan.target_text, " Abnormal")

    def test_invalid_ground_truth_rejected(self):
        """Unknown labels must not silently select a class."""
        for truth in (None, 1, "dangerous", "not normal", ""):
            with self.subTest(truth=truth):
                self.assertEqual(self.plan(PREFIX + " Normal" + FUTURE, truth).reason,
                                 "invalid_ground_truth_assessment")

    def test_marker_token_crossing_old_class_is_rejected(self):
        """Never preserve an old class fragment just to obtain a token boundary."""
        tokenizer = FakeTokenizer(("Assessment: Normal", " Ab", "normal"))
        source = tokenizer.encode(PREFIX + " Normal" + FUTURE)
        plan = build_assessment_ce_plan(tokenizer, source, "abnormal")
        self.assertEqual(plan.reason, "marker_boundary_not_token_aligned")

    def test_incomplete_or_duplicate_structure_rejected(self):
        """Prevent borrowing an Assessment from a malformed response block."""
        cases = (
            (PREFIX.replace("</grounding>", ""), "invalid_structure_grounding_close"),
            (PREFIX.replace("<answer>", "<answer>\n<answer>"), "invalid_structure_answer_open"),
            (PREFIX.replace("<answer>", "<answer>\n</answer>"), "invalid_structure_answer_close"),
            (PREFIX.replace("<focus>", "<focus>\n<focus>"), "invalid_structure_focus_open"),
        )
        for prefix, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(self.plan(prefix + " Normal" + FUTURE).reason, reason)

    def test_assessment_after_closed_answer_rejected(self):
        """A class outside the single answer block is not a usable prefix."""
        text = PREFIX.replace("<answer>", "<answer>\n</answer>") + " Normal"
        self.assertEqual(self.plan(text).reason, "assessment_outside_answer")

    def test_target_roundtrip_is_checked(self):
        """A tokenizer that rewrites the target cannot silently change supervision."""
        tokenizer = FakeTokenizer(("Assessment", " Normal", " Ab", "normal"))
        source = tokenizer.encode(PREFIX + " Normal" + FUTURE)
        original_encode = tokenizer.encode

        def faulty_encode(text, add_special_tokens=False):
            """Simulate normalization that changes only the replacement suffix."""
            return original_encode(" WRONG" if text == " Abnormal" else text,
                                   add_special_tokens=add_special_tokens)

        tokenizer.encode = faulty_encode
        plan = build_assessment_ce_plan(tokenizer, source, "abnormal")
        self.assertEqual(plan.reason, "target_roundtrip_mismatch")

    def test_empty_completion_rejected(self):
        """An empty rollout cannot produce a CE model input."""
        self.assertEqual(build_assessment_ce_plan(self.tokenizer, [], "normal").reason,
                         "empty_completion")

    def test_summary_counts_failures_and_corrected_classes(self):
        """The runtime can log coverage without treating skips as zero loss targets."""
        plans = [self.plan(PREFIX + " Normal" + FUTURE), self.plan("no fields"),
                 self.plan(PREFIX + " Abnormal" + FUTURE)]
        result = summarize_plans(plans)
        self.assertEqual(result["prefixes_total"], 3)
        self.assertEqual(result["prefixes_valid"], 2)
        self.assertEqual(result["corrected_prefixes"], 1)
        self.assertEqual(result["reason_counts"], {"missing_assessment": 1, "ok": 2})
        self.assertEqual(summarize_plans([])["target_tokens_mean"], None)

    def test_zero_alpha_supports_exact_work_bypass(self):
        """Zero disables CE; negative or nonfinite weights fail early."""
        self.assertFalse(ce_enabled(0.0))
        self.assertTrue(ce_enabled(0.1))
        for alpha in (-0.1, float("inf"), float("nan"), "0"):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    ce_enabled(alpha)


if __name__ == "__main__":
    unittest.main()
