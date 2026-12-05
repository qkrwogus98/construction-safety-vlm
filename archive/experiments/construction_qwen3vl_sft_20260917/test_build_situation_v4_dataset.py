"""Unit tests for the non-destructive v4 dataset conversion rules."""
from build_situation_v4_dataset import build_answer, convert_row, normalized_box
from situation_prompt_v4 import parse_links


def source_row():
    """Return one minimal v3-like row with only source-supported supervision."""
    return {
        'id': 'example', 'image': '/image.jpg', 'image_sha256': 'a' * 64,
        'width': 200, 'height': 100, 'scenario': 'N-01', 'assessment': 'abnormal',
        'objects_exhaustive': False,
        'objects': [
            {'name': 'ladder', 'bbox_xyxy_px': [20, 10, 80, 90]},
            {'name': 'worker', 'bbox_xyxy_px': [90, 10, 150, 95]},
        ],
        'metadata': {'situation_id': 'N-01'},
        'answer': '''<grounding>
The visible construction scene shows ladder used unsafely.
The ladder at [100, 100, 400, 900] is visible and relevant to this assessment.
</grounding>
<answer>
Assessment: Abnormal.
This assessment is limited to the depicted safety-related situation: ladder used unsafely.
</answer>''',
    }


def test_normalized_box_uses_source_dimensions():
    """Scale x and y independently into Qwen's 0--1000 coordinate frame."""
    assert normalized_box([20, 10, 80, 90], 200, 100) == '[100, 100, 400, 900]'


def test_conversion_uses_conservative_observation_and_one_situation():
    """Avoid inventing object state while retaining all source-relevant object boxes."""
    answer, assessment, situation = build_answer(source_row())
    assert assessment == 'abnormal'
    assert situation == 'ladder used unsafely'
    assert 'Object O1: ladder; Box: [100, 100, 400, 900]; Observation: The ladder is visible and relevant' in answer
    assert 'Object O2: worker; Box: [450, 100, 750, 950]; Observation: The worker is visible and relevant' in answer
    assert 'Observation: The ladder is unstable' not in answer
    assert parse_links(answer)['valid_structure']


def test_conversion_does_not_change_annotation_fields():
    """Keep v3 provenance and original-pixel annotations outside the model response."""
    source = source_row()
    converted = convert_row(source)
    assert converted['objects'] == source['objects']
    assert converted['metadata'] == source['metadata']
    assert converted['image_sha256'] == source['image_sha256']
    assert converted['prompt_version'] == 'single_situation_v4_3_binary_clear_primary'
    assert converted['observation_supervision'] == 'source_visible_relevant_only'
