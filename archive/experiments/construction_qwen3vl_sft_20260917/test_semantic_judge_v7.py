"""Check scoring scope, forced score boundaries and the actual API payload offline."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from semantic_judge_v7 import combine_score, semantic_fields, judge_one, summary


class SemanticScopeTests(unittest.TestCase):
    """Use fixed fake reviews; no external calls or claims about judge accuracy."""

    def answer(self, grounding='Object: ladder; Box: [0,0,1,1]', related='ladder'):
        """Vary fields that must not affect semantic judgment."""
        return f'<grounding>{grounding}</grounding>\n<answer>\nAssessment: Normal\nSituation: The opening is covered.\nRelated objects: {related}\n</answer>'

    def test_grounding_and_related_objects_do_not_change_input(self):
        """Omitted, wrong and hallucinated separate detections are outside this score."""
        expected = {'assessment': 'Normal', 'situation': 'The opening is covered.'}
        for text in [self.answer(), self.answer('', ''), self.answer('Object: dragon', 'dragon')]:
            self.assertEqual(semantic_fields(text), expected)

    def test_multiline_and_untagged_fields(self):
        """Preserve multiline Situation without importing a subsequent Reason field."""
        text = 'Assessment: Abnormal\nSituation: A worker stands\nnear an unprotected opening.\nReason: EXCLUDED'
        self.assertEqual(semantic_fields(text)['situation'], 'A worker stands\nnear an unprotected opening.')

    def test_missing_or_wrong_assessment_and_missing_situation(self):
        """All deterministic failure paths force 1 rather than using a spurious 5."""
        for text in ['Situation: Covered opening.', 'Assessment: Abnormal\nSituation: Covered opening.', 'Assessment: Normal']:
            self.assertEqual(combine_score({'assessment': 'normal'}, text, {'score': 5, 'reason': 'mock'})['score'], 1)

    def test_score_levels_are_preserved(self):
        """Valid semantic scores, including the revised 3/4 boundary, have no box caps."""
        for score in range(1, 6):
            result = combine_score({'assessment': 'normal'}, self.answer(), {'score': score, 'reason': 'mock'})
            self.assertEqual(result['score'], score)
            self.assertEqual(summary([result])['mean_score'], score)

    def test_null_is_rejected(self):
        """Invalid API output remains an execution error, not a fabricated grade."""
        with self.assertRaises(ValueError):
            combine_score({'assessment': 'normal'}, self.answer(), {'score': None, 'reason': 'mock'})

    def test_api_payload_excludes_ungraded_fields(self):
        """Capture actual request construction to prevent full-answer leakage to GPT."""
        captured = {}
        def create(**kwargs):
            """Emulate one completed response and retain the outbound payload."""
            captured.update(kwargs)
            return SimpleNamespace(status='completed', output_text='{"score":5,"reason":"Core evidence sufficient"}',
                                   usage={}, id='mock', model='mock')
        fake_image = SimpleNamespace(save=lambda stream, format: stream.write(b'image'))
        with patch.dict('sys.modules', {'modeling': SimpleNamespace(load_image=lambda row: fake_image)}):
            result = judge_one(SimpleNamespace(responses=SimpleNamespace(create=create)), 'mock',
                               {'assessment': 'normal', 'answer': self.answer('REFERENCE_SECRET', 'REFERENCE_SECRET')},
                               self.answer('CANDIDATE_SECRET', 'CANDIDATE_SECRET'))
        payload = captured['input'][0]['content'][1]['text']
        self.assertNotIn('SECRET', payload)
        self.assertEqual(set(json.loads(payload)['candidate']), {'assessment', 'situation'})
        self.assertEqual(result['score'], 5)


if __name__ == '__main__':
    unittest.main()
