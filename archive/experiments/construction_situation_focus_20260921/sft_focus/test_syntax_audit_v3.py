"""Regression tests for syntax recovery without changing judgment semantics."""
from syntax_audit_v3 import repair_syntax, parse_status
from object_matching_v2 import parse_objects_v2
from validation_format_v3 import format_prompt, OLD_BODY, OLD_ANSWER, panel


def objects(body):
    """Parse a public grounding block through both compatibility layers."""
    text, edits = repair_syntax('<grounding>\n' + body + '\n</grounding>')
    return parse_objects_v2(text, 1920, 1080)['objects'], edits


def test_explicit_objects_and_coordinates():
    """Preserve names and xyxy coordinates across supported separator forms."""
    for text in ['worker [100, 200, 300, 400] standing.',
                 'Object: worker; Box: [100, 200, 300, 400]; Observation: standing.',
                 'The object name at [100, 200, 300, 400] worker observable condition: standing.']:
        values, edits = objects(text)
        assert len(values) == 1 and values[0]['name'] == 'worker'
        assert values[0]['bbox_2d'] == [192, 216, 576, 432]
        assert len(edits) == 1


def test_ambiguous_names_not_inferred():
    """Do not infer a missing noun or strip part names to inflate a score."""
    values, _ = objects('A worker is standing near equipment [100, 200, 300, 400].')
    assert not values
    values, _ = objects('excavator bucket [100, 200, 300, 400] raised.')
    assert values[0]['name'] == 'excavator bucket'
    _, edits = objects('The object name at [100, 200, 300, 400] worker the person stands.')
    assert not edits


def test_old_grammar_unchanged_and_bad_boxes_rejected():
    """Avoid duplicate matches and retain existing coordinate validation."""
    text = '<grounding>\nThe worker at [1, 2, 3, 4] stands.\n</grounding>'
    assert repair_syntax(text) == (text, [])
    assert not objects('worker [100, 200, 1200, 400] standing.')[0]


def test_status_no_semantic_guess():
    """Recover typography only, keeping mixed or repeated assessments unresolved."""
    assert parse_status('**Assessment: Normal.**')['prediction'] == 'normal'
    for text in ['Assessment: Mostly normal, with a minor abnormality.',
                 'Assessment: Normal.\nAssessment: Abnormal.', 'This is abnormal.']:
        assert parse_status(text)['prediction'] is None


def test_prompt_changes_only_format():
    """Preserve task instructions and deterministic membership of both arms."""
    text = 'TASK\n<grounding>\n' + OLD_BODY + '\n</grounding>\n<answer>\n' + OLD_ANSWER + '\n</answer>\nReplace the example wording with your answer. SAFETY'
    changed = format_prompt(text)
    assert changed.startswith('TASK\n') and changed.endswith(' SAFETY')
    assert 'Object: {object name}; Box:' in changed
    rows = [{'id': f'{s}-{n:02d}-{j}', 'scenario': f'{s}-{n:02d}'}
            for s in 'NY' for n in range(1, 51) for j in range(3)]
    assert len(panel(rows, 42)) == 200
    assert panel(rows, 42) == panel(list(reversed(rows)), 42)
