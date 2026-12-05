"""Regression checks for forced scoring and geometry independence (no API calls)."""
import unittest
from semantic_judge_v6 import combine_score, semantic_text, summary


class SemanticJudgeTests(unittest.TestCase):
    """Check changed policy boundaries independently of external model responses."""

    def test_conflicts_and_uncertainty_do_not_abstain(self):
        """Both diagnostic flags must preserve a valid supplied score."""
        review = dict(score=4, reason='Supporting detail omitted', reference_conflict=True, uncertain_evidence=True)
        result = combine_score({'assessment': 'normal'}, 'Assessment: Normal', review)
        self.assertEqual(result['score'], 4)
        self.assertFalse(result['needs_review'])
        self.assertEqual(summary([result])['reference_conflicts'], 1)

    def test_wrong_status_remains_one(self):
        """Reference-relative assessment policy remains explicit even during a conflict."""
        review = dict(score=5, reason='Visible evidence', reference_conflict=True, uncertain_evidence=False)
        result = combine_score({'assessment': 'abnormal'}, 'Assessment: Normal', review)
        self.assertEqual(result['score'], 1)

    def test_coordinates_cannot_change_semantic_input(self):
        """Good, bad and out-of-range numeric boxes yield identical semantic text."""
        template = '<grounding>Object: ladder; Box: {}</grounding>\nAssessment: Normal'
        texts = [semantic_text(template.format(box)) for box in
                 ['[0, 0, 1000, 1000]', '[900, 900, 910, 910]', '[-4, 0, 3000, 10]']]
        self.assertEqual(len(set(texts)), 1)
        self.assertIn('ladder', texts[0])

    def test_null_is_execution_error_not_a_score(self):
        """Malformed API outputs cannot masquerade as successful judgments."""
        with self.assertRaises(ValueError):
            combine_score({'assessment': 'normal'}, 'Assessment: Normal',
                          dict(score=None, reason='unclear', reference_conflict=True, uncertain_evidence=True))
        with self.assertRaises(ValueError):
            summary([{'score': None}])


if __name__ == '__main__':
    unittest.main()
