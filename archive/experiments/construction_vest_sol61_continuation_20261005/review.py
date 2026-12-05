"""Full VEST explanation review: keep fixed answers, revise only deficient text.

The transport runs the requested subscription model on original image bytes.
Full generation/audit files stay distinct from original and partial revisions.
"""
import copy
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import transport as g

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'construction_vest_astra_server_20261004'
AUTH_PATH = Path('/home/user/.local/share/vest-sol-review-auth-20261004/auth.json')
EXPECTED = 13176
MODEL = 'gpt-6.1-sol'
REASONS = ('unsupported_visual_detail', 'missing_relevant_condition', 'reflect_not_verification',
    'label_meta_comment', 'scope_drift', 'think_reflect_duplication', 'format_issue', 'other')
FITS = ('supported', 'limited_visibility', 'definition_ambiguous', 'unresolved_visual_conflict')
META_PATTERNS = (
    r'\b(?:provided|source|ground[- ]truth|given|annotated)\s+(?:(?:normal|abnormal)\s+)?(?:labels?|assessment|answers?|classification)\b',
    r'\b(?:doubt\w*|question\w*|inconsistent|conflict\w*)\b[^.!?]{0,70}\b(?:normal|abnormal)\s+(?:assessment|label)\b',
)
ORIGINALS = {}
SOURCE_ORDER = []
SOURCE_BY_ID = {}
OLD_AUDIT = {}
CACHE = {}
original_process = g.process

INHERITED = json.loads((ROOT / 'INHERITED.json').read_text())
INHERITED_IDS = set(INHERITED['ids'])
DEFAULT_BATCH_PATH = g.batch_path

def batch_path(number):
    """Read inherited commits from the preserved parent; write only new batches here."""
    name = f'batch_{number:05}'
    if name in INHERITED['commits']:
        return Path(INHERITED['parent']) / 'batches' / name
    return DEFAULT_BATCH_PATH(number)

def reviewer_model(record_id):
    """Preserve per-record reviewer attribution across the requested model switch."""
    return INHERITED['inherited_model'] if record_id in INHERITED_IDS else MODEL

g.batch_path = batch_path



def parse_blocks(answer):
    """Extract existing blocks exactly, preserving keep decisions byte-for-byte."""
    matches = re.fullmatch(r'<think>(.*?)</think>\s*<reflect>(.*?)</reflect>\s*<answer>(.*?)</answer>\s*', answer, re.S)
    if not matches:
        raise ValueError('Existing teacher answer does not have the expected three blocks')
    return matches.groups()


def schema():
    """Separate review edits from audit metadata and immutable final labels."""
    props = {'id': {'type': 'string'}, 'image_inspected': {'type': 'boolean'},
        'source_labels_read': {'type': 'boolean'}, 'prior_explanation_read': {'type': 'boolean'},
        'decision': {'type': 'string', 'enum': ['keep', 'revise']},
        'think': {'type': 'string'}, 'reflect': {'type': 'string'},
        'change_reasons': {'type': 'array', 'items': {'type': 'string', 'enum': list(REASONS)}},
        'review_note': {'type': 'string'},
        'source_explanation_fit': {'type': 'string', 'enum': list(FITS)},
        'audit_note': {'type': 'string'}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['records'],
        'properties': {'records': {'type': 'array', 'items': {'type': 'object',
            'additionalProperties': False, 'properties': props, 'required': list(props)}}}}


def validate(result, sources):
    """Validate identity/edits and explicit meta phrases without banning ordinary words."""
    if not isinstance(result, dict) or set(result) != {'records'} or not isinstance(result['records'], list):
        raise ValueError('Invalid result object')
    records = result['records']
    if [r.get('id') for r in records] != [r['id'] for r in sources]:
        raise ValueError('Missing, duplicate, shuffled or unexpected IDs')
    required = set(schema()['properties']['records']['items']['properties'])
    for row, source in zip(records, sources):
        if set(row) != required:
            raise ValueError('Unexpected output fields')
        if any(row[k] is not True for k in ('image_inspected', 'source_labels_read', 'prior_explanation_read')):
            raise ValueError('Image/source/existing explanation not inspected')
        if row['decision'] not in ('keep', 'revise') or row['source_explanation_fit'] not in FITS:
            raise ValueError('Invalid decision or audit category')
        if not isinstance(row['change_reasons'], list) or any(x not in REASONS for x in row['change_reasons']):
            raise ValueError('Invalid change reasons')
        for key in ('think', 'reflect', 'review_note', 'audit_note'):
            if not isinstance(row[key], str):
                raise ValueError('Non-string explanation')
        if any(not row[k].strip() for k in ('think', 'reflect', 'review_note')):
            raise ValueError('Missing explanation or review note')
        if row['source_explanation_fit'] != 'supported' and not row['audit_note'].strip():
            raise ValueError('Residual limitation needs a separate note')
        text = row['think'] + ' ' + row['reflect']
        if len(text.split()) > 160:
            raise ValueError('Explanation exceeds 160-word recipe limit')
        if re.search(r'<\s*/?\s*(think|reflect|answer|focus|grounding)\b|bbox|Hazard Name:|Existence:|Related objects:|Situation Box:', text, re.I):
            raise ValueError('Forbidden tags or output fields in explanation')
        if re.search(r'\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){3}\s*\]', text):
            raise ValueError('Coordinate tuple in explanation')
        if any(re.search(p, text, re.I) for p in META_PATTERNS):
            raise ValueError('Explicit ground-truth meta-commentary in explanation for '+row['id']+': '+text+'; revise the offending clause into observed evidence and its safety significance; put label disagreement only in audit_note')
        unchanged = row['think'] == source['existing_think'] and row['reflect'] == source['existing_reflect']
        if row['decision'] == 'keep' and (not unchanged or row['change_reasons']):
            raise ValueError('Keep decision must preserve both strings and have no change reasons')
        if row['decision'] == 'revise' and (unchanged or not row['change_reasons']):
            raise ValueError('Revise decision requires an actual edit and reason')
    return records


def contract_module():
    """Load the real SFT teacher contract for all original and revised outputs."""
    path = ROOT.parent / 'construction_vest_training_20261003/data_contract.py'
    spec = importlib.util.spec_from_file_location('vest_teacher_contract', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_manifest(batch_size):
    """Pin all train inputs, current-account identity and recipe before model calls."""
    selection = json.loads((ROOT / 'SELECTION.json').read_text())
    for name, digest in selection['source_sha256'].items():
        if g.sha(PARENT / name) != digest:
            raise ValueError('Original artifact changed: ' + name)
    auth = json.loads(AUTH_PATH.read_text())
    account_id = auth.get('tokens', {}).get('account_id')
    if auth.get('auth_mode') != 'chatgpt' or not account_id:
        raise ValueError('Separate ChatGPT account login required')
    fingerprint = hashlib.sha256(account_id.encode()).hexdigest()
    if fingerprint != selection['expected_account_fingerprint']:
        raise ValueError('Server review login does not match requested current local account')
    # No credentials are copied into identity, logs or exported dataset.
    originals = g.rows(PARENT / 'exports/train.teacher.jsonl')
    sources = json.loads((PARENT / 'train_manifest.json').read_text())
    if len(sources) != EXPECTED or [r['id'] for r in originals] != [r['id'] for r in sources]:
        raise ValueError('Original train inventory/order mismatch')
    if len(selection['ids']) != EXPECTED or set(selection['ids']) != {r['id'] for r in sources}:
        raise ValueError('Review selection must be exactly ALL train IDs')
    checker = contract_module()
    for row, source in zip(originals, sources):
        if source['split'] != 'train':
            raise ValueError('Heldout input prohibited')
        checker._teacher_answer(row, source)
    ORIGINALS.update({r['id']: r for r in originals})
    SOURCE_ORDER[:] = [r['id'] for r in sources]
    SOURCE_BY_ID.update({r['id']: r for r in sources})
    OLD_AUDIT.update({r['id']: r for r in json.loads((PARENT / 'exports/train.audit.json').read_text())})
    manifest = []
    for record_id in selection['ids']:
        think, reflect, _ = parse_blocks(ORIGINALS[record_id]['answer'])
        manifest.append(SOURCE_BY_ID[record_id] | {'existing_think': think, 'existing_reflect': reflect,
            'required_edits': ['label_meta_comment'] if any(re.search(p, think+' '+reflect, re.I) for p in META_PATTERNS) else []})
    identity = {'count': EXPECTED, 'model': MODEL, 'reasoning_effort': 'high', 'batch_size': batch_size,
        'protocol_sha256': g.sha(ROOT / 'REVIEW_PROTOCOL.md'), 'runner_sha256': g.sha(Path(__file__)),
        'transport_sha256': g.sha(ROOT / 'transport.py'), 'selection_sha256': g.sha(ROOT / 'SELECTION.json'),
        'source_sha256': selection['source_sha256'], 'account_fingerprint': fingerprint,
        'inherited_manifest_sha256': g.sha(ROOT / 'INHERITED.json'),
        'source_labels_visible': True, 'existing_explanation_visible': True, 'prior_conflict_flag_visible': False,
        'human_review': False, 'input_transport': 'original_server_image_bytes_sha256_verified',
        'paid_api_fallback': False, 'auth_directory': str(AUTH_PATH.parent),
        'codex_version': subprocess.check_output([g.CODEX, '--version'], text=True).strip()}
    for filename, value in [('IDENTITY.json', identity), ('review_manifest.json', manifest)]:
        path = ROOT / filename
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError('Identity changed; preserve run and create separate version')
        if not path.exists():
            g.atomic(path, value)
    return manifest, identity


def committed(number, sources, identity):
    """Revalidate every completed batch on startup; cache only verified immutable data."""
    path = g.batch_path(number) / 'COMMIT.json'
    if not path.exists():
        return None
    if number in CACHE:
        return CACHE[number]
    commit = json.loads(path.read_text())
    expected_identity = identity
    if path.parent.name in INHERITED['commits']:
        if g.sha(path) != INHERITED['commits'][path.parent.name]:
            raise ValueError('Inherited commit changed')
        expected_identity = INHERITED['identity']
    if commit['identity'] != expected_identity:
        raise ValueError('Committed batch identity mismatch')
    for name, digest in commit['sha256'].items():
        if g.sha(path.parent / name) != digest:
            raise ValueError('Committed bytes changed: ' + str(path.parent / name))
    records = validate(json.loads((path.parent / commit['result_file']).read_text()), sources)
    CACHE[number] = records
    return records


def make_teacher(source, row, identity):
    """Keep accepted targets unchanged; update authorship only for actual revisions."""
    if row['decision'] == 'keep':
        return copy.deepcopy(ORIGINALS[source['id']])
    return {'id': source['id'], 'answer':
        f"<think>{row['think']}</think>\n<reflect>{row['reflect']}</reflect>\n"
        f"<answer>Hazard Name: {source['hazard_name_target']}; Existence: {source['existence_target']}.</answer>",
        'provenance': {'teacher_model': reviewer_model(source['id']), 'teacher_prompt_sha256': identity['protocol_sha256'],
            'review_authority': 'model_generated_not_human_reviewed', 'source_bbox_used': False,
            'coordinates_supervised': False}}


def write_jsonl(path, records):
    """Atomically expose complete per-record JSON without truncating accepted results."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records))
    temporary.replace(path)


def publish(manifest, groups, identity, status, error=None):
    """Export in original train order, preserving decisions, provenance and limitations."""
    teachers, audits, durations = {}, {}, []
    for number, sources in enumerate(groups):
        generated = committed(number, sources, identity)
        if generated is None:
            continue
        commit = json.loads((g.batch_path(number) / 'COMMIT.json').read_text())
        durations.append(commit['elapsed_seconds'])
        for source, row in zip(sources, generated):
            record_id = source['id']
            teachers[record_id] = make_teacher(source, row, identity)
            audits[record_id] = {**row, 'batch': number, 'scenario': source['scenario'],
                'source_assessment': source['assessment'], 'previous_alignment': OLD_AUDIT[record_id]['alignment'],
                'reviewer_model': reviewer_model(record_id), 'reasoning_effort': 'high', 'human_review': False,
                'approved_for_training': False, 'final_labels_unchanged': True,
                'original_answer_sha256': hashlib.sha256(ORIGINALS[record_id]['answer'].encode()).hexdigest()}
    complete = [teachers[k] for k in SOURCE_ORDER if k in teachers]
    audit = [audits[k] for k in SOURCE_ORDER if k in audits]
    full = len(complete) == EXPECTED
    out = ROOT / 'exports'
    out.mkdir(exist_ok=True)
    # Partial outputs are inspectable but must not be mistaken for full training data.
    write_jsonl(out / 'review.audit.jsonl', audit)
    export = out / ('train.teacher.candidate.jsonl' if full else 'train.partial.teacher.jsonl')
    if full:
        checker = contract_module()
        for row in complete:
            checker._teacher_answer(row, SOURCE_BY_ID[row['id']])
        if [r['id'] for r in complete] != SOURCE_ORDER or len(set(SOURCE_ORDER)) != EXPECTED:
            raise ValueError('Final order/coverage check failed')
        for name, digest in identity['source_sha256'].items():
            if g.sha(PARENT / name) != digest:
                raise ValueError('Original artifact changed during review')
        # Re-read all batch hashes at completion rather than trusting the running cache.
        CACHE.clear()
        for n, batch in enumerate(groups):
            if committed(n, batch, identity) is None:
                raise ValueError('Missing final batch')
    write_jsonl(export, complete)
    summary = {'status': 'complete' if full else status, 'completed': len(complete), 'expected': EXPECTED,
        'remaining': EXPECTED-len(complete), 'completed_batches': len(durations), 'error': error,
        'decision_counts': dict(Counter(r['decision'] for r in audit)),
        'change_reason_counts': dict(Counter(x for r in audit for x in r['change_reasons'])),
        'source_explanation_fit_counts': dict(Counter(r['source_explanation_fit'] for r in audit)),
        'original_conflict_records_reviewed': sum(r['previous_alignment']=='apparent_conflict' for r in audit),
        'mean_batch_seconds': sum(durations)/len(durations) if durations else None,
        'pid': os.getpid(), 'updated_at_utc': datetime.now(timezone.utc).isoformat(),
        'model': MODEL, 'reviewer_model_counts': dict(Counter(r['reviewer_model'] for r in audit)),
        'reasoning_effort': 'high', 'account_fingerprint': identity['account_fingerprint'],
        'training_started': False, 'production_config_changed': False, 'validation_test_modified': False,
        'original_source_labels_modified': False, 'human_review': False, 'export_path': str(export),
        'export_sha256': g.sha(export)}
    if full:
        summary.update({'contract_pass': EXPECTED, 'unique_ids': EXPECTED, 'missing_ids': 0,
            'final_labels_unchanged': True, 'original_artifact_hashes_unchanged': True})
        g.atomic(ROOT / 'COMPLETION_REPORT.json', summary)
    g.atomic(ROOT / 'STATUS.json', summary)
    return summary


def process(number, sources, identity):
    """Recheck account identity before every request without exposing credentials."""
    auth = json.loads(AUTH_PATH.read_text())
    account = auth.get('tokens', {}).get('account_id')
    if not account or hashlib.sha256(account.encode()).hexdigest() != identity['account_fingerprint']:
        g.STOP.set()
        raise ValueError('Review account changed; stopping before any model request')
    return original_process(number, sources, identity)


def main():
    """Resume accepted batches with a locked queue and bounded subscription calls."""
    g.ROOT, g.MODEL, g.EXPECTED = ROOT, MODEL, EXPECTED
    g.schema, g.validate = schema, validate
    g.load_manifest, g.committed, g.publish = load_manifest, committed, publish
    g.process = process
    g.main()


if __name__ == '__main__':
    main()
