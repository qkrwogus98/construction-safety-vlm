"""Protect one-situation/multiple-object links and format-neutral text extraction."""
from situation_prompt_v4 import build_prompt, parse_links, scoring_text, situation_text
from object_matching_v2 import parse_objects_v2
from syntax_audit_v3 import parse_status

EXAMPLE = '''<grounding>
Object O1: worker; Box: [100, 200, 300, 800];
Observation: The worker stands near O2.
Object O2: excavator; Box: [350, 100, 800, 900]; Observation: The excavator is beside O1.
</grounding>
<answer>
Assessment: Abnormal.
Situation: Equipment proximity.
Related objects: O1, O2.
</answer>'''


def test_single_situation_multiobject_links():
    """One situation references multiple observations without requiring a Reason field."""
    parsed = parse_links(EXAMPLE)
    assert parsed['valid_structure']
    assert parsed['link']['objects'] == ['O1', 'O2']
    assert parsed['situation_count'] == 1
    assert parse_status(EXAMPLE)['prediction'] == 'abnormal'


def test_grounding_uses_names_not_ids_and_pixel_conversion():
    """Recover actual names without counting reason references as extra boxes."""
    parsed = parse_objects_v2(scoring_text(EXAMPLE), 1920, 1080)
    assert [o['name'] for o in parsed['objects']] == ['worker', 'excavator']
    assert parsed['objects'][0]['bbox_2d'] == [192, 216, 576, 864]


def test_broken_references_duplicate_ids_unexpected_reason():
    """Structural diagnostics fail closed without fabricating missing links."""
    assert not parse_links(EXAMPLE.replace('Related objects: O1, O2.', 'Related objects: O1, O99.'))['valid_structure']
    assert not parse_links(EXAMPLE.replace('Object O2:', 'Object O1:'))['valid_structure']
    assert not parse_links(EXAMPLE.replace('Situation:', 'Situation: Another situation.\nSituation:'))['valid_structure']
    assert not parse_links(EXAMPLE.replace('Situation:', 'Finding F1:'))['valid_structure']
    assert not parse_links(EXAMPLE.replace('</answer>', 'Reason: Extra field.\n</answer>'))['valid_structure']


def test_bertscore_extracts_only_situation_and_legacy_reference():
    """Prevent objects, observations, boxes and status words dominating BERTScore."""
    assert situation_text(EXAMPLE) == 'Equipment proximity.'
    assert situation_text('<answer>Assessment: Abnormal.\nNo situation here.</answer>') == ''
    legacy = '<grounding>The visible construction scene shows improper guardrail installation.</grounding>'
    assert situation_text(legacy, allow_legacy_reference=True) == 'improper guardrail installation'
    assert situation_text(legacy) == ''


def test_prompt_has_no_reference_leakage_and_old_answers_still_parse():
    """Only dimensions enter the prompt; legacy source references remain unmodified."""
    prompt = build_prompt({'width': 1920, 'height': 1080, 'assessment': 'SECRET_LABEL', 'answer': 'SECRET_GT'})
    assert 'SECRET' not in prompt and 'width=1920' in prompt
    assert '{object name}' in prompt and 'several objects' in prompt
    assert 'Finding F1' not in prompt and 'ONE primary' in prompt
    assert 'do not assume that a hazard exists' in prompt
    assert 'Reason:' not in prompt and 'answer text in English' in prompt
    assert 'assessable situation' not in prompt and 'Choose exactly one Assessment value' in prompt
    old = '<grounding>\nThe worker at [10, 20, 30, 40] is visible.\n</grounding>'
    assert scoring_text(old) == old
