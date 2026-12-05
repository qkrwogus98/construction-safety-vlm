"""Failure-oriented parser, geometry, evaluation and artifact-gate tests."""
import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vest_parser import parse
from region_metrics import union_area, union_iou, source_situation_boxes
from evaluate_saved import score
from check_pre_grpo import verify
from common import atomic_json, sha256


def response(box='', where='think', status='Exist'):
    """Build a minimal response without ground-truth repair or a teacher call."""
    think = 'A railing gap is visible. ' + (box if where == 'think' else '')
    bridge = box if where == 'bridge' else ''
    reflect = 'The gap supports the decision. ' + (box if where == 'reflect' else '')
    return f'<think>{think}</think>{bridge}<reflect>{reflect}</reflect><answer>Hazard Name: Railing gap; Existence: {status}.</answer>'


class ParserTests(unittest.TestCase):
    def test_exact_quoted_and_bare_keys_in_both_coordinate_placements(self):
        """Read exact key fragments without requiring a whole JSON document."""
        for key in ('bbox_2d', '"bbox_2d"', "'bbox_2d'"):
            for where, location in [('think', 'think'), ('bridge', 'before_reflect')]:
                with self.subTest(key=key, where=where):
                    p = parse(response(f'Coordinates: {key}: [10,20,40,80] are visible.', where))
                    self.assertTrue(p['coordinate_valid'])
                    self.assertEqual(p['boxes'], [{'xyxy': [10.,20.,40.,80.], 'location': location}])

    def test_wrong_key_tokens_and_unpaired_quotes_are_ignored(self):
        """A longer key or mismatched quotes must not expose a bbox_2d substring."""
        keys = ('not_bbox_2d', 'invalid_bbox_2d', 'prefixbbox_2d', 'bbox_2dsuffix',
                'bbox_2d_suffix', 'prefix-bbox_2d', 'bbox_2d-suffix',
                '"not_bbox_2d"', "'invalid_bbox_2d'", '"bbox_2d_suffix"',
                '"prefix bbox_2d"', 'prefix"bbox_2d"',
                "\"bbox_2d'", "'bbox_2d\"", '"bbox_2d', "'bbox_2d",
                'bbox_2d"', "bbox_2d'")
        for key in keys:
            for where in ('think', 'bridge', 'reflect'):
                with self.subTest(key=key, where=where):
                    p = parse(response(f'{{{key}: [10,20,40,80]}}', where))
                    self.assertFalse(p['coordinate_valid'])
                    self.assertEqual(p['boxes'], [])
                    self.assertEqual(p['ignored_post_reflection_bbox_keys'], 0)

    def test_main_text_and_appendix_placements(self):
        """Both documented placements work, with location provenance retained."""
        for where, expected in [('think', 'think'), ('bridge', 'before_reflect')]:
            p = parse(response('{"bbox_2d": [[10,20,40,80]]}', where))
            self.assertTrue(p['format_valid'])
            self.assertTrue(p['coordinate_valid'])
            self.assertEqual(p['boxes'][0]['location'], expected)

    def test_appendix_adjacent_lists_not_silently_repaired(self):
        """The printed multi-box variant remains explicitly distinguishable."""
        p = parse(response('{"bbox_2d": [10,20,40,80], [60,20,90,80]}', 'bridge'))
        self.assertEqual(len(p['boxes']), 2)
        self.assertEqual(p['box_variants'], ['appendix_adjacent_lists'])

    def test_reflection_coordinates_are_not_new_evidence(self):
        """A reflected quotation alone cannot earn pre-reflection grounding credit."""
        p = parse(response('{"bbox_2d": [10,20,40,80]}', 'reflect'))
        self.assertFalse(p['coordinate_valid'])
        self.assertEqual(p['ignored_post_reflection_bbox_keys'], 1)

    def test_malformed_coordinates_preserve_assessment(self):
        """Judgment accuracy and spatial format are separate failure dimensions."""
        for box in ('[80,20,10,50]', '[0,0,1001,50]', '[false,0,10,20]', '[NaN,0,10,20]', '[1,2,3]', '[1,2,3,4'):
            p = parse(response('{"bbox_2d": ' + box + '}'))
            self.assertFalse(p['coordinate_valid'], box)
            self.assertEqual(p['assessment'], 'abnormal')

    def test_duplicate_answers_and_labels_are_ambiguous(self):
        """Do not pick the answer that happens to match GT."""
        text = response()
        self.assertIsNone(parse(text + '<answer>Hazard Name: none; Existence: Not exist.</answer>')['assessment'])
        self.assertIsNone(parse(text.replace('Exist.', 'Exist; Existence: Not exist.'))['assessment'])

    def test_safe_and_unsafe_aliases(self):
        """Negated existence must never match the positive substring 'exist'."""
        self.assertEqual(parse(response(status='Not exist'))['assessment'], 'normal')
        self.assertEqual(parse(response(status='The hazard exists'))['assessment'], 'abnormal')
        self.assertIsNone(parse(response(status='Exist or not exist'))['assessment'])

    def test_truncated_answer_is_not_scored_from_think(self):
        """An incomplete final answer stays invalid even if the rationale has labels."""
        self.assertIsNone(parse(response()[:-9])['assessment'])

    def test_warmup_text_output_has_judgment_but_no_grounding(self):
        """Text-only warmup is a valid judgment baseline, not an object detector."""
        p = parse(response())
        self.assertTrue(p['format_valid'])
        self.assertFalse(p['coordinate_valid'])


class GeometryTests(unittest.TestCase):
    def test_union_is_not_enclosing_rectangle(self):
        """A wide predicted box filling the gap between GT boxes is penalized."""
        gt = [[0,0,10,10], [20,0,30,10]]
        self.assertAlmostEqual(union_iou([[0,0,30,10]], gt), 2/3)
        self.assertEqual(union_area(gt), 200)

    def test_duplicate_and_overlapping_boxes_do_not_double_count(self):
        """Repeating identical coordinates cannot inflate intersection area."""
        gt = [[0,0,10,10], [5,0,15,10]]
        self.assertEqual(union_iou(gt * 3, gt), 1)
        self.assertEqual(union_area(gt), 150)

    def test_missing_annotation_vs_missing_prediction(self):
        """Unavailable labels are not zero-valued observations."""
        self.assertIsNone(union_iou([[0,0,10,10]], []))
        self.assertEqual(union_iou([], [[0,0,10,10]]), 0)

    def test_exact_geometry_against_independent_grid(self):
        """Compare continuous integer-coordinate rectangles with exact cell sets."""
        rng = random.Random(73)
        for _ in range(100):
            collections = []
            for side in range(2):
                boxes = []
                for _ in range(4):
                    x1, x2 = sorted(rng.sample(range(11), 2))
                    y1, y2 = sorted(rng.sample(range(11), 2))
                    boxes.append([x1,y1,x2,y2])
                collections.append(boxes)
            a, b = [{(x,y) for r in boxes for x in range(r[0],r[2]) for y in range(r[1],r[3])} for boxes in collections]
            self.assertAlmostEqual(union_iou(*collections), len(a & b) / len(a | b))

    def test_original_pixel_gt_is_scaled_once(self):
        """Our dataset mixes normalized focus boxes and original pixel metadata."""
        row = {'id':'a', 'width':2000, 'height':1000, 'metadata':{'situation_bboxes_xyxy_px':[[200,100,800,800]]}}
        self.assertEqual(source_situation_boxes(row), [[100,100,400,800]])

    def test_gt_clipping_matches_existing_focus_and_never_repairs_predictions(self):
        """Validation contains an out-of-frame source GT already clipped in Focus."""
        row = {'id':'a', 'width':2000, 'height':1000,
               'metadata':{'situation_bboxes_xyxy_px':[[200,100,800,1002]]},
               'focus_bbox_normalized_1000':[100,100,400,1000]}
        self.assertEqual(source_situation_boxes(row), [[100,100,400,1000]])
        self.assertFalse(parse(response('{"bbox_2d": [100,100,400,1002]}'))['coordinate_valid'])
        row['focus_bbox_normalized_1000'] = [100,100,400,900]
        with self.assertRaises(ValueError):
            source_situation_boxes(row)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        """Use both classes and annotated/unannotated images for metric denominators."""
        self.rows = [{'id':'a', 'assessment':'normal', 'width':1000,'height':1000,
                      'metadata':{'situation_bboxes_xyxy_px':[[10,20,40,80]]}},
                     {'id':'b', 'assessment':'abnormal', 'width':1000,'height':1000,'metadata':{}}]

    def test_invalid_answers_stay_in_denominator_and_na_stays_na(self):
        """A parse failure on an abnormal image is a missed hazard, not dropped data."""
        preds = [{'id':'a','text':response(status='Not exist')}, {'id':'b','text':'truncated'}]
        report, _ = score(self.rows, preds)
        self.assertEqual(report['count'], 2)
        self.assertEqual(report['assessment_accuracy'], .5)
        self.assertEqual(report['per_class']['abnormal']['recall'], 0)
        self.assertIsNone(report['named_object_recall'])
        self.assertIsNone(report['coarse_situation_union_iou'])
        self.assertEqual(report['coarse_situation_union_iou_diagnostic'], 0)
        self.assertEqual(report['region_annotated_count'], 1)

    def test_mixed_bad_and_good_boxes_do_not_get_cherry_picked(self):
        """Malformed coordinate claims fail the whole geometry diagnostic."""
        text = response('{"bbox_2d": [[10,20,40,80], [90,80,10,20]]}', status='Not exist')
        report, _ = score(self.rows, [{'id':'a','text':text}, {'id':'b','text':response()}], True)
        self.assertEqual(report['coarse_situation_union_iou'], 0)

    def test_missing_or_duplicate_predictions_fail_closed(self):
        """Subset scores must not be reported as full validation."""
        with self.assertRaises(ValueError):
            score(self.rows, [{'id':'a','text':response()}])
        with self.assertRaises(ValueError):
            score(self.rows, [{'id':'a','text':response()}]*2)

    def test_ground_truth_does_not_change_parser(self):
        """Swapping GT changes accuracy, never the extracted prediction."""
        preds = [{'id':'a','text':response(status='Not exist')}, {'id':'b','text':response()}]
        changed = copy.deepcopy(self.rows)
        for row in changed:
            row['assessment'] = 'abnormal' if row['assessment'] == 'normal' else 'normal'
        before, d1 = score(self.rows, preds)
        after, d2 = score(changed, preds)
        self.assertEqual(before['assessment_accuracy'], 1)
        self.assertEqual(after['assessment_accuracy'], 0)
        self.assertEqual([r['parsed'] for r in d1], [r['parsed'] for r in d2])

    def test_pre_grpo_check_detects_changed_predictions(self):
        """Checkpoint selection cannot rely on a stale report after outputs change."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ident = {'key':'abc','config':{'expected_count':2}}
            atomic_json(root/'IDENTITY.json', ident)
            for name in ('predictions.jsonl','per_sample.jsonl'):
                (root/name).write_text('{"id":"a"}\n{"id":"b"}\n')
            report = {'identity_key':'abc','status':'complete','stage':'vest_sft_before_grpo',
                      'split':'validation','count':2,'assessment_accuracy':1,
                      'predictions_sha256':sha256(root/'predictions.jsonl'),
                      'per_sample_sha256':sha256(root/'per_sample.jsonl')}
            atomic_json(root/'REPORT.json', report)
            self.assertEqual(verify(root,ident)['status'], 'passed')
            (root/'predictions.jsonl').write_text('{"id":"a"}\n')
            with self.assertRaises(ValueError):
                verify(root,ident)


if __name__ == '__main__':
    unittest.main()
