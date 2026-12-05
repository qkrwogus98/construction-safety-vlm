"""Build an immutable no-Observation VQA version from the existing v3 annotations."""
import argparse
import collections
import json
import os
import shutil
import tempfile
from pathlib import Path

from build_situation_v4_dataset import normalized_box, source_assessment, source_situation
from common import log, read_rows, sha, write_json, write_rows
from situation_prompt_v5 import PROTOCOL, build_prompt, parse_structure, unique_types

VERSION = 'construction-safety-v5-no-observation-types-v1'


def convert_row(row):
    """Replace model-facing text only; retain source boxes, splits and supervision scope."""
    if row['coordinate_space'] != 'normalized_1000_xyxy' or row['object_coordinate_space'] != 'original_pixels_xyxy':
        raise ValueError('Expected normalized-output v3 data with original-pixel object annotations')
    if not row['objects']:
        raise ValueError('Required visible object annotation missing')
    lines, names = [], []
    for obj in row['objects']:
        name = obj['name'].strip()
        if not name or any(char in name for char in ';\n,'):
            raise ValueError('Object name cannot be serialized without changing its meaning')
        names.append(name)
        box = normalized_box(obj['bbox_xyxy_px'], row['width'], row['height'])
        lines.append(f'Object: {name}; Box: {box}')
    # Remove only exactly repeated name/box lines; original objects metadata remains untouched.
    lines = list(dict.fromkeys(lines))
    answer = ('<grounding>\n' + '\n'.join(lines) + '\n</grounding>\n<answer>\n'
              f"Assessment: {source_assessment(row)}\nSituation: {source_situation(row)}\n"
              f"Related objects: {', '.join(unique_types(names))}\n</answer>")
    if not parse_structure(answer)['valid_structure']:
        raise ValueError('Generated answer does not meet the v5 syntax contract')
    return {**row, 'prompt': build_prompt(row), 'answer': answer, 'prompt_version': PROTOCOL,
            'answer_version': VERSION, 'observation_supervision': 'not_in_output',
            'primary_situation_review': 'unreviewed_source_scenario',
            'reference_scope': 'source situation label and annotated objects; detailed state/relations not newly annotated'}


def main():
    """Hash sources, export all splits, replay every row, and publish only after validation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    parent, out = Path(args.parent).resolve(), Path(args.out).resolve()
    if out.exists():
        raise ValueError('Use a new output directory; no dataset is overwritten')
    manifest = json.loads((parent / 'manifest.json').read_text())
    if sha(parent / 'contract.json') != manifest['contract_sha256']:
        raise ValueError('Parent contract checksum mismatch')
    stage = Path(tempfile.mkdtemp(prefix=f'.{out.name}.', dir=out.parent))
    events = []

    def event(name, **values):
        """Record a durable event sequence as well as timestamped console progress."""
        events.append({'event': name, **values})
        log(name, **values)

    try:
        event('v5_build_start', parent=str(parent), out=str(out))
        counts, scenarios, assessments, all_ids = {}, {}, {}, set()
        for split in ('train', 'validation', 'test'):
            source = parent / f'{split}.jsonl'
            if sha(source) != manifest['export_sha256'][split]:
                raise ValueError(f'{split}: source checksum mismatch')
            rows = read_rows(source)
            if all_ids & {row['id'] for row in rows}:
                raise ValueError('Cross-split ID overlap')
            all_ids.update(row['id'] for row in rows)
            target = []
            for index, row in enumerate(rows, 1):
                target.append(convert_row(row))
                if index % 2000 == 0 or index == len(rows):
                    event('v5_conversion_progress', split=split, done=index, total=len(rows))
            write_rows(stage / f'{split}.jsonl', target)
            reread = read_rows(stage / f'{split}.jsonl')
            if [r['id'] for r in reread] != [r['id'] for r in rows]:
                raise ValueError('Split membership or order changed')
            for before, after in zip(rows, reread):
                if after != convert_row(before):
                    raise ValueError('Non-reproducible conversion')
                for key in set(before) - {'prompt', 'answer'}:
                    if after[key] != before[key]:
                        raise ValueError(f'Source field changed: {key}')
            if sha(source) != manifest['export_sha256'][split]:
                raise ValueError('Source changed during export')
            counts[split] = len(rows)
            scenarios[split] = dict(sorted(collections.Counter(r['scenario'] for r in rows).items()))
            assessments[split] = dict(sorted(collections.Counter(r['assessment'] for r in rows).items()))
        contract = {'schema_version': VERSION, 'prompt_version': PROTOCOL,
                    'coordinate_space': 'normalized_1000_xyxy', 'object_coordinate_space': 'original_pixels_xyxy',
                    'model_prompt_template': build_prompt({'width': '__SOURCE_WIDTH__', 'height': '__SOURCE_HEIGHT__'}),
                    'related_objects': 'unique object type names; same-type instances have separate grounding boxes',
                    'reference_scope': 'source situation labels and object annotations; no new detailed visual rationale',
                    'primary_situation_review': 'pending; source-scenario labels are not visual screening',
                    'judge_protocol': 'joint_safety_v5_min_caps', 'bertscore_scope': 'situation_only'}
        write_json(stage / 'contract.json', contract)
        (stage / 'COMMON_PROMPT.txt').write_text(contract['model_prompt_template'])
        report = {'build_version': VERSION, 'parent_dataset': str(parent),
                  'parent_manifest_sha256': sha(parent / 'manifest.json'),
                  'parent_export_sha256': manifest['export_sha256'],
                  'export_sha256': {s: sha(stage / f'{s}.jsonl') for s in counts},
                  'contract_sha256': sha(stage / 'contract.json'), 'counts': counts,
                  'scenarios': scenarios, 'assessments': assessments,
                  'reference_scope': contract['reference_scope'], 'split_membership_preserved': True,
                  'source_fields_preserved_except_prompt_answer': True, 'all_rows_replayed': True,
                  'primary_situation_review': 'unreviewed_source_scenario',
                  'code_sha256': {n: sha(Path(__file__).with_name(n)) for n in
                                 ['build_situation_v5_dataset.py', 'situation_prompt_v5.py',
                                  'build_situation_v4_dataset.py', 'situation_prompt_v4.py',
                                  'common.py', 'object_matching_v2.py', 'object_ontology_v2.json']}}
        write_json(stage / 'manifest.json', report)
        (stage / 'README.md').write_text(
            '# Construction VQA v5\n\nNo Observation/Reason fields or object IDs. '
            'Separate boxes per instance; Related objects contains unique type names.\n\n'
            'Source split membership and annotations preserved. No additional visual state/relationship '
            'annotations were invented. Clear-primary-situation visual screening remains pending.\n\n'
            'Joint judge: GPT semantic/visual review plus code-computed name+IoU caps; no additive penalties. '
            'BERTScore uses Situation only. Old scores use different protocols. '
            'Training/token-budget/profile and paid API evaluation have not been run.\n')
        event('v5_build_complete', counts=counts, all_rows_replayed=True)
        write_json(stage / 'build_events.json', events)
        os.replace(stage, out)
    except Exception:
        shutil.rmtree(stage)
        raise


if __name__ == '__main__':
    main()
