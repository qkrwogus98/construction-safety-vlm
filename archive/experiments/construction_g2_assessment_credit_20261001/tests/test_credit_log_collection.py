"""Check offline report integrity, duplicate guards and legacy evidence rejection."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize_credit_logs import collect


def window(step):
    """Create a wrong, safely routed class with location-driven positive old A."""
    return dict(step=step, records=[dict(id=f'image-{step}', scenario='N-23',
        gt_assessment='abnormal', responses=[dict(answer='synthetic test',
        tokens=3, generated_token_ids=[1, 2, 3], advantage=.8,
        rewards=dict(assessment=0.), assessment_localization_credit=dict(
        parser_version='v2', reason='ok', modified_tokens=1, token_start=1,
        token_end=2, label='Normal', original_advantage=.8, class_advantage=-.2,
        component_contributions=dict(assessment=-.2, structure=0., object_iou=.6,
                                     situation_iou=.4), removed_localization_credit=1.,
        completion_terminated=False, answer_closed=False, accepted_incomplete_tail=True))])])


class CollectionTests(unittest.TestCase):
    """Verify counts can be traced to immutable current optimizer windows."""

    def setUp(self):
        """Use isolated files so tests never touch real training output."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def save(self, name, value):
        """Persist a fixture with actual JSON number and list types."""
        path = self.root/name
        path.write_text(json.dumps(value))
        return path

    def test_counts_merge_and_hashes(self):
        """Before/after numerators retain the same wrong-class denominator."""
        paths = [self.save(f'{i}.json', window(i)) for i in (1, 2)]
        result = collect(paths)
        counts = result['summary']['overall']['counts']
        self.assertEqual(counts['responses'], 2)
        self.assertEqual(counts['wrong_class_all_positive_before'], 2)
        self.assertEqual(counts['wrong_class_all_positive_after'], 0)
        self.assertEqual(counts['incomplete_tail_accepted'], 2)
        self.assertEqual(result['step_range'], [1, 2])
        self.assertTrue(all(len(f['sha256']) == 64 for f in result['source_files']))

    def test_duplicates_are_not_counted_twice(self):
        """Neither repeated paths nor same-step copies are separate updates."""
        a = self.save('one.json', window(1))
        b = self.save('copy.json', window(1))
        for paths in ([a, a], [a, b]):
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                collect(paths)

    def test_missing_ids_gt_or_audit_rejected(self):
        """Legacy text is not silently promoted to exact token routing evidence."""
        for key in ('generated_token_ids', 'assessment_localization_credit', 'gt_assessment'):
            value = window(1)
            target = value['records'][0] if key == 'gt_assessment' else value['records'][0]['responses'][0]
            del target[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                collect([self.save(key+'.json', value)])

    def test_bad_span_and_token_count_rejected(self):
        """A saved audit cannot claim to modify positions outside its token IDs."""
        original = window(1)
        for bad in ('count', 'span', 'boolean'):
            value = copy.deepcopy(original)
            response = value['records'][0]['responses'][0]
            if bad == 'count':
                response['tokens'] = 4
            elif bad == 'span':
                response['assessment_localization_credit']['token_end'] = 8
            else:
                response['generated_token_ids'][0] = True
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                collect([self.save(bad+'.json', value)])


if __name__ == '__main__':
    unittest.main()
