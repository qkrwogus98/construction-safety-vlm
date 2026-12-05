"""Protect score boundaries, incomplete GT, same-type instances and no-Observation export."""
import copy
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from build_situation_v5_dataset import convert_row
from joint_judge_v5 import combine_score, geometry_evidence, judge_one, summary
from periodic_bert import extract_text
from situation_prompt_v5 import PROTOCOL, build_prompt, parse_structure, scoring_text, unique_types
from rescore_name_iou_v2 import score_saved
from object_matching_v2 import ObjectOntology
from pathlib import Path


def row():
    """Use a nonsquare image so an accidental second coordinate conversion is detectable."""
    return {'id': 'fixture', 'width': 200, 'height': 100, 'image': '/not-sent.jpg',
            'image_sha256': 'fake', 'scenario': 'N-01', 'assessment': 'abnormal', 'metadata': {},
            'coordinate_space': 'normalized_1000_xyxy', 'object_coordinate_space': 'original_pixels_xyxy',
            'objects': [{'name': 'ladder', 'bbox_xyxy_px': [0, 0, 100, 100]}],
            'answer': '<grounding>\nThe visible construction scene shows improper ladder placement.\n</grounding>\n'
                      '<answer>\nAssessment: Abnormal.\n</answer>'}


def answer(box='[0, 0, 500, 1000]', extra=''):
    """Return a typed answer whose geometry can be varied independently of its Situation."""
    return ('<grounding>\nObject: ladder; Box: ' + box + '\n' + extra + '</grounding>\n'
            '<answer>\nAssessment: Abnormal\nSituation: Improper ladder placement.\nRelated objects: ladder\n</answer>')


def review(geometry, semantic_score=5):
    """Supply an explicit synthetic visual review; this is not model performance evidence."""
    return {'semantic_score': semantic_score, 'reason': 'fixture', 'needs_review': False, 'reference_conflict': False,
            'additional_missed_objects': [],
            'gt_reviews': [{'index': i, 'role': 'core', 'reason': 'needed'} for i in range(len(geometry['truths']))],
            'prediction_reviews': [{'index': i, 'visibility': 'visible', 'relevance': 'core',
                                    'used_as_core_evidence': True, 'reason': 'visible'}
                                   for i in range(len(geometry['predictions']))]}


def test_no_observation_export_preserves_multiple_instances_and_deduplicates_types():
    """Two ladders need two boxes, while the type list contains ladder only once."""
    original = row()
    original['objects'].append({'name': 'ladder', 'bbox_xyxy_px': [120, 0, 200, 100]})
    target = convert_row(original)
    assert target['objects'] == original['objects']
    assert target['answer'].count('Object: ladder;') == 2
    assert 'Observation:' not in target['answer'] and 'O1' not in target['answer']
    assert target['answer'].count('Related objects: ladder') == 1
    assert parse_structure(target['answer'])['valid_structure']
    assert unique_types(['worker', 'worker', 'ladder']) == ['worker', 'ladder']
    assert 'SECRET' not in build_prompt({**original, 'answer': 'SECRET', 'assessment': 'SECRET'})


def test_situation_only_excludes_object_lists_status_and_coordinates():
    """A changed object list cannot change the BERTScore text pair."""
    candidate = answer(extra='Object: worker; Box: [600, 0, 800, 1000]\n')
    assert extract_text(candidate, 'situation_only') == 'Improper ladder placement.'
    assert extract_text(row()['answer'], 'situation_only', reference=True) == 'improper ladder placement'
    assert extract_text('<answer>Assessment: Normal</answer>', 'situation_only') == ''


def test_name_iou_score_reads_new_grammar_once_and_ignores_related_types():
    """The real metric adapter must recover one instance and keep pixel scaling correct."""
    sample = {**row(), 'prompt_version': PROTOCOL}
    ontology = ObjectOntology.load(Path(__file__).with_name('object_ontology_v2.json'))
    metrics, details, _ = score_saved([sample], {'fixture': {'answer': answer()}}, ontology)
    assert metrics['metrics']['canonical']['iou_0.5']['recall'] == 1
    assert len(details[0]['parsed']['objects']) == 1
    assert details[0]['parsed']['objects'][0]['bbox_2d'] == [0, 0, 100, 100]


@pytest.mark.parametrize('box,expected', [('[0, 0, 250, 1000]', 5), ('[0, 0, 249.9, 1000]', 3)])
def test_half_iou_boundary_and_single_pixel_conversion(box, expected):
    """IoU exactly 0.5 passes; just below 0.5 caps a core-object answer at 3."""
    candidate = answer(box)
    evidence = geometry_evidence(row(), candidate)
    result = combine_score(row(), candidate, review(evidence), evidence)
    assert result['score'] == expected


def test_missing_core_and_missing_explanation_are_not_subtracted_twice():
    """One absent core bbox plus weak explanation stays at the shared cap of 3."""
    candidate = answer().replace('Object: ladder; Box: [0, 0, 500, 1000]\n', '')
    evidence = geometry_evidence(row(), candidate)
    result = combine_score(row(), candidate, review(evidence, 3), evidence)
    assert result['score'] == 3


def test_secondary_localization_failure_caps_at_four():
    """Role, rather than arbitrary error count, distinguishes the 3/4 boundary."""
    candidate = answer('[0, 0, 100, 1000]')
    evidence = geometry_evidence(row(), candidate)
    judged = review(evidence)
    judged['gt_reviews'][0]['role'] = 'supporting'
    assert combine_score(row(), candidate, judged, evidence)['score'] == 4


def test_explicit_invalid_box_is_a_geometry_failure_not_uncertain_visibility():
    """A known invalid normalized box is a failed detection, with no invented absence label."""
    candidate = answer('[0, 0, 1001, 1000]')
    evidence = geometry_evidence(row(), candidate)
    result = combine_score(row(), candidate, review(evidence), evidence)
    assert result['score'] == 3 and not result['needs_review']


@pytest.mark.parametrize('visibility,relevance,core,expected', [
    ('absent', 'supporting', False, 3), ('absent', 'core', True, 2),
    ('visible', 'unrelated', False, 4), ('visible', 'unrelated', True, 2),
    ('visible', 'supporting', False, 5),
])
def test_unmatched_is_not_absent_and_visual_findings_have_defined_caps(visibility, relevance, core, expected):
    """An unannotated real relevant worker is accepted; actual hallucination needs visual evidence."""
    candidate = answer(extra='Object: worker; Box: [600, 0, 800, 1000]\n')
    evidence = geometry_evidence(row(), candidate)
    judged = review(evidence)
    judged['prediction_reviews'][1].update(visibility=visibility, relevance=relevance, used_as_core_evidence=core)
    assert evidence['matching']['unmatched_prediction_indices'] == [1]
    assert combine_score(row(), candidate, judged, evidence)['score'] == expected


def test_wrong_assessment_overrides_good_objects():
    """Accurate boxes cannot compensate for the wrong binary decision."""
    candidate = answer().replace('Assessment: Abnormal', 'Assessment: Normal')
    evidence = geometry_evidence(row(), candidate)
    assert combine_score(row(), candidate, review(evidence), evidence)['score'] == 1


def test_visible_unannotated_required_object_miss_is_capped_without_requiring_absent_objects():
    """Image review can catch a necessary miss outside incomplete GT, with a recorded reason."""
    candidate = answer()
    evidence = geometry_evidence(row(), candidate)
    judged = review(evidence)
    judged['additional_missed_objects'] = [{'name': 'mobile scaffold', 'role': 'core',
                                           'reason': 'Visible scaffold supports the ladder but is unlisted.'}]
    assert combine_score(row(), candidate, judged, evidence)['score'] == 3


def test_uncertain_visibility_is_pending_not_an_automatic_false_positive():
    """Pending visual review must be exposed and excluded from finalized score denominators."""
    candidate = answer()
    evidence = geometry_evidence(row(), candidate)
    judged = review(evidence)
    judged['prediction_reviews'][0]['visibility'] = 'uncertain'
    result = combine_score(row(), candidate, judged, evidence)
    assert result['score'] is None and result['provisional_score'] == 5
    assert summary([result])['mean_score'] is None
    assert summary([result])['finalized_samples'] == 0


def test_duplicate_review_indices_rejected():
    """A model cannot skip an object or count one object twice in the visual review."""
    evidence = geometry_evidence(row(), answer())
    judged = review(evidence)
    judged['gt_reviews'].append(copy.deepcopy(judged['gt_reviews'][0]))
    with pytest.raises(ValueError, match='exactly once'):
        combine_score(row(), answer(), judged, evidence)


def test_schema_mock_uses_exact_geometry_and_no_private_metadata(monkeypatch):
    """Exercise the actual API payload and hybrid combiner without a paid API call."""
    monkeypatch.setattr('modeling.load_image', lambda row: Image.new('RGB', (200, 100)))
    captured = {}

    def create(**kwargs):
        """Return a complete review derived from supplied fixture geometry."""
        captured.update(kwargs)
        payload = json.loads(kwargs['input'][0]['content'][1]['text'])
        return SimpleNamespace(status='completed', incomplete_details=None,
                               output_text=json.dumps(review(payload['computed_geometry'])), id='mock-response', model='mock',
                               usage={'input_tokens': 100, 'output_tokens': 50})

    result = judge_one(SimpleNamespace(responses=SimpleNamespace(create=create)), 'mock', row(), answer(), 2048)
    assert result['score'] == 5 and result['geometry']['matching']['matched'] == 1
    assert '/not-sent.jpg' not in json.dumps(captured)
    assert 'N-01' not in json.dumps(captured)
    assert captured['max_output_tokens'] == 2048 and captured['store'] is False


def test_parser_accepts_two_same_type_instances_but_rejects_repeated_types():
    """Type-list diagnostics cannot collapse the actual instance-level detections."""
    text = answer(extra='Object: ladder; Box: [600, 0, 800, 1000]\n')
    assert parse_structure(text)['valid_structure']
    assert not parse_structure(text.replace('Related objects: ladder', 'Related objects: ladder, ladder'))['valid_structure']
    assert scoring_text(text).count('The ladder at') == 2
