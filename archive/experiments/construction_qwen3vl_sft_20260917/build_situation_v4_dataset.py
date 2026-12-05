"""Create a new single-situation VQA export without changing the v3 source data.

The source annotations establish a situation label and boxes for related objects, but
they do not provide human-verified, object-level visual state descriptions.  This
export therefore uses only the conservative statement ``visible and relevant`` in
each Observation.  It must not be represented as detailed visual-rationale
supervision.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

from common import log, read_rows, sha, write_json, write_rows
from situation_prompt_v4 import build_prompt, parse_links, situation_text


ASSESSMENT = re.compile(r"(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$")
VERSION = "construction-safety-single-situation-v4.3-source-structural-v1"


def normalized_box(box, width, height):
    """Convert one verified source-pixel xyxy box to Qwen's 0--1000 frame."""
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError("Expected one four-value source-pixel box")
    coords = [float(value) for value in box]
    if not all(math.isfinite(value) for value in coords):
        raise ValueError("Box contains a non-finite value")
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Source-pixel box is outside image bounds or degenerate")
    scaled = [x1 * 1000 / width, y1 * 1000 / height,
              x2 * 1000 / width, y2 * 1000 / height]
    return '[' + ', '.join(f'{value:.4f}'.rstrip('0').rstrip('.') for value in scaled) + ']'


def source_assessment(row):
    """Read and cross-check the binary source label without inferring a new one."""
    values = ASSESSMENT.findall(row['answer'])
    if len(values) != 1:
        raise ValueError("Expected exactly one source Assessment line")
    answer_assessment = values[0].lower()
    if str(row.get('assessment', '')).lower() != answer_assessment:
        raise ValueError("Top-level assessment conflicts with source answer")
    return values[0]


def source_situation(row):
    """Extract only the legacy scenario sentence, never free-form rationale text."""
    value = situation_text(row['answer'], allow_legacy_reference=True)
    if not value:
        raise ValueError("Source answer has no unique legacy situation sentence")
    return value


def observation(name):
    """Return the strongest object statement supported uniformly by source labels."""
    return f'The {name} is visible and relevant to the described safety-related situation.'


def build_answer(row):
    """Render a v4 answer using only source situation, status, object names and boxes."""
    assessment = source_assessment(row)
    situation = source_situation(row)
    entries, ids = [], []
    for index, obj in enumerate(row.get('objects', []), 1):
        name = str(obj.get('name', '')).strip()
        if not name:
            raise ValueError("Object annotation has no name")
        object_id = f'O{index}'
        box = normalized_box(obj.get('bbox_xyxy_px'), row['width'], row['height'])
        entries.append(f'Object {object_id}: {name}; Box: {box}; Observation: {observation(name)}')
        ids.append(object_id)
    if not entries:
        raise ValueError("A v4 answer requires at least one source-annotated relevant object")
    answer = ('<grounding>\n' + '\n'.join(entries) + '\n</grounding>\n'
              '<answer>\n'
              f'Assessment: {assessment}\n'
              f'Situation: {situation}\n'
              f"Related objects: {', '.join(ids)}\n"
              '</answer>')
    parsed = parse_links(answer)
    if not parsed['valid_structure']:
        raise ValueError(f"Rendered v4 answer violates its structural contract: {parsed}")
    return answer, assessment.lower(), situation


def convert_row(row):
    """Copy source fields and replace only model-facing prompt/answer contract fields."""
    required = {'id', 'image', 'image_sha256', 'width', 'height', 'objects', 'metadata', 'scenario'}
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f'Missing source fields: {missing}')
    answer, assessment, situation = build_answer(row)
    converted = dict(row)
    converted.update(
        prompt=build_prompt(row),
        answer=answer,
        assessment=assessment,
        prompt_version='single_situation_v4_3_binary_clear_primary',
        answer_version=VERSION,
        source_situation=situation,
        observation_supervision='source_visible_relevant_only',
        primary_situation_review='unreviewed_source_scenario',
    )
    return converted


def count_values(rows, field):
    """Summarize a scalar field deterministically for the provenance manifest."""
    return dict(sorted(collections.Counter(str(row[field]) for row in rows).items()))


def build_contract(parent, parent_manifest):
    """Record the exact new contract and its supervision boundary."""
    return {
        'schema_version': 'construction-safety-vqa-4.3',
        'prompt_version': 'single_situation_v4_3_binary_clear_primary',
        'answer_version': VERSION,
        'coordinate_space': 'normalized_1000_xyxy',
        'object_coordinate_space': 'original_pixels_xyxy',
        'model_prompt_template': build_prompt({'width': '__SOURCE_WIDTH__', 'height': '__SOURCE_HEIGHT__'}),
        'output_contract': {
            'grounding': 'one or more Object O# entries with Box and Observation',
            'answer': 'one Assessment, one Situation, and one Related objects field',
            'assessment_values': ['Normal', 'Abnormal'],
            'reason_field': 'prohibited',
        },
        'source_reference_scope': parent_manifest['reference_scope'],
        'observation_supervision': (
            'Each Observation is generated only as source-annotated object visibility and relevance. '
            'It is not a human-verified detailed condition, relation, defect, or safeguard description.'
        ),
        'single_situation_selection': (
            'The source scenario is treated as the intended primary situation. Clear visual singularity '
            'has not been independently reviewed; a manually verified evaluation subset is required before '
            'claiming that every image contains exactly one clearly observable primary situation.'
        ),
        'parent_dataset': str(parent),
        'parent_manifest_sha256': sha(parent / 'manifest.json'),
        'parent_contract_sha256': sha(parent / 'contract.json'),
    }


def write_readme(path, manifest):
    """Describe reproducibility and the data-quality boundary beside the new export."""
    lines = [
        '# Construction safety single-situation VQA v4.3 export',
        '',
        f"- Parent dataset: `{manifest['parent_dataset']}`.",
        f"- Parent manifest SHA256: `{manifest['parent_manifest_sha256']}`.",
        f"- Rows: train {manifest['counts']['train']:,}; validation {manifest['counts']['validation']:,}; test {manifest['counts']['test']:,}.",
        '- Train/validation/test membership, images, image hashes, source object boxes and source metadata are copied from v3 unchanged.',
        '- The model question and assistant answer follow the v4.3 single-situation Object/Observation/Situation/Related objects contract.',
        '- Every source object receives one unique Object ID and its source-pixel box is converted to 0–1000 normalized coordinates only in the assistant answer.',
        '- **Observation limitation:** source labels establish object visibility/relevance only. They do not justify detailed object states, relations, defects or safeguards. This export deliberately does not synthesize those claims.',
        '- **Selection limitation:** the source scenario is the intended primary situation. Images have not yet been manually screened to prove that exactly one primary safety-related situation is visually clear.',
        '- Do not overwrite v3 or compare v3 results with v4 results as the same prompt/answer protocol.',
        '',
        '## Verification',
        '',
        '- Every row was structurally parsed under the v4.3 answer grammar during export.',
        '- Every source object name and original-pixel box was validated before coordinate conversion.',
        '- Checksums and row counts are in `manifest.json`.',
        '',
    ]
    (path / 'README.md').write_text('\n'.join(lines))


def main():
    """Build a separate, checksum-audited v4 dataset directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', required=True, help='Existing immutable v3 dataset directory')
    parser.add_argument('--out', required=True, help='New v4 directory; must not exist')
    args = parser.parse_args()
    parent, out = Path(args.parent).resolve(), Path(args.out).resolve()
    if not parent.is_dir():
        raise ValueError(f'Parent dataset does not exist: {parent}')
    if out.exists():
        raise ValueError(f'Output exists and will not be overwritten: {out}')
    parent_manifest = json.loads((parent / 'manifest.json').read_text())
    parent_contract = parent / 'contract.json'
    if sha(parent_contract) != parent_manifest['contract_sha256']:
        raise ValueError('Parent contract checksum mismatch')
    source_rows = {}
    for split in ('train', 'validation', 'test'):
        source = parent / f'{split}.jsonl'
        if sha(source) != parent_manifest['export_sha256'][split]:
            raise ValueError(f'Parent {split} checksum mismatch')
        source_rows[split] = read_rows(source)
    ids = [row['id'] for rows in source_rows.values() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Parent dataset has an ID overlap across splits')
    if out.parent.exists() is False:
        raise ValueError(f'Output parent does not exist: {out.parent}')
    stage = Path(tempfile.mkdtemp(prefix=f'.{out.name}.', dir=out.parent))
    try:
        contract = build_contract(parent, parent_manifest)
        write_json(stage / 'contract.json', contract)
        converted = {}
        for split, rows in source_rows.items():
            converted[split] = []
            for index, row in enumerate(rows, 1):
                try:
                    converted[split].append(convert_row(row))
                except Exception as exc:
                    raise ValueError(f'{split}/{row["id"]}: {exc}') from exc
                if index % 100 == 0 or index == len(rows):
                    log('v4_conversion_progress', split=split, done=index, total=len(rows))
            write_rows(stage / f'{split}.jsonl', converted[split])
        for split in converted:
            if [row['id'] for row in converted[split]] != [row['id'] for row in source_rows[split]]:
                raise ValueError(f'{split} membership or order changed')
            for source, target in zip(source_rows[split], converted[split]):
                for field in ('image', 'image_sha256', 'width', 'height', 'objects', 'metadata', 'scenario'):
                    if source[field] != target[field]:
                        raise ValueError(f'{split}/{source["id"]}: source field changed: {field}')
        manifest = {
            'build_version': VERSION,
            'parent_dataset': str(parent),
            'parent_manifest_sha256': sha(parent / 'manifest.json'),
            'parent_export_sha256': parent_manifest['export_sha256'],
            'parent_contract_sha256': sha(parent_contract),
            'export_sha256': {split: sha(stage / f'{split}.jsonl') for split in converted},
            'contract_sha256': sha(stage / 'contract.json'),
            'counts': {split: len(rows) for split, rows in converted.items()},
            'scenarios': {split: count_values(rows, 'scenario') for split, rows in converted.items()},
            'assessments': {split: count_values(rows, 'assessment') for split, rows in converted.items()},
            'source_row_membership_preserved': True,
            'source_object_boxes_preserved': True,
            'coordinate_space': 'normalized_1000_xyxy',
            'object_coordinate_space': 'original_pixels_xyxy',
            'observation_supervision': 'source_visible_relevant_only',
            'primary_situation_review': 'unreviewed_source_scenario',
            'selection_protocol': 'No automatic exclusion: manual clear-primary-situation review is pending.',
        }
        write_json(stage / 'manifest.json', manifest)
        write_readme(stage, manifest)
        os.replace(stage, out)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    log('v4_export_complete', out=str(out), **manifest['counts'])


if __name__ == '__main__':
    main()
