"""CPU-only independent roundtrip checks for the new VQA export; not model scoring."""
import argparse
import collections
import json
from pathlib import Path

from common import log, read_rows, sha, write_json
from object_matching_v2 import parse_objects_v2
from situation_prompt_v5 import PROTOCOL, build_prompt, parse_structure, scoring_text, situation_text


def audit(parent, dataset):
    """Verify split identity, immutable fields, Situation content and pixel-frame roundtrip."""
    original_manifest = json.loads((parent / 'manifest.json').read_text())
    manifest = json.loads((dataset / 'manifest.json').read_text())
    report = {'is_model_performance': False, 'splits': {}, 'reviewed_images': 0, 'api_calls': 0}
    if sha(dataset / 'contract.json') != manifest['contract_sha256']:
        raise ValueError('New contract checksum mismatch')
    for split in ('train', 'validation', 'test'):
        source, target = parent / f'{split}.jsonl', dataset / f'{split}.jsonl'
        if sha(source) != original_manifest['export_sha256'][split] or sha(target) != manifest['export_sha256'][split]:
            raise ValueError('Source or target file checksum mismatch')
        before, after = read_rows(source), read_rows(target)
        if [row['id'] for row in before] != [row['id'] for row in after]:
            raise ValueError('Split IDs or order changed')
        total_objects, maximum_error, duplicates = 0, 0.0, 0
        for index, (old, new) in enumerate(zip(before, after), 1):
            for field in set(old) - {'prompt', 'answer'}:
                if old[field] != new[field]:
                    raise ValueError(f'Original field changed: {field}')
            if new['prompt'] != build_prompt(new) or new['prompt_version'] != PROTOCOL:
                raise ValueError('Question does not match frozen v5 prompt')
            if not parse_structure(new['answer'])['valid_structure'] or 'Observation:' in new['answer']:
                raise ValueError('No-Observation contract violated')
            if situation_text(new['answer']) != situation_text(old['answer'], allow_legacy_reference=True):
                raise ValueError('Source Situation meaning changed')
            parsed = parse_objects_v2(scoring_text(new['answer']), new['width'], new['height'])
            if parsed['warnings']:
                raise ValueError(f'Unexpected parser warning: {parsed["warnings"]}')
            unique = []
            keys = set()
            for obj in old['objects']:
                key = (obj['name'], *obj['bbox_xyxy_px'])
                if key not in keys:
                    keys.add(key)
                    unique.append(obj)
            duplicates += len(old['objects']) - len(unique)
            if len(parsed['objects']) != len(unique):
                raise ValueError('Object parser lost or added an instance')
            for expected, actual in zip(unique, parsed['objects']):
                if expected['name'] != actual['name']:
                    raise ValueError('Object name changed')
                error = max(abs(a - b) for a, b in zip(expected['bbox_xyxy_px'], actual['bbox_2d']))
                if error > max(new['width'], new['height']) * 0.00005 / 1000 + 1e-8:
                    raise ValueError('Roundtrip coordinate error exceeds four-decimal rounding bound')
                maximum_error = max(maximum_error, error)
            total_objects += len(unique)
            if index % 3000 == 0 or index == len(before):
                log('v5_independent_audit_progress', split=split, done=index, total=len(before))
        report['splits'][split] = {'rows': len(after), 'scenario_ids': len({r['scenario'] for r in after}),
                                   'objects': total_objects, 'duplicate_source_objects': duplicates,
                                   'maximum_roundtrip_error_pixels': maximum_error,
                                   'assessments': dict(collections.Counter(r['assessment'] for r in after)),
                                   'source_sha256_unchanged': sha(source), 'target_sha256': sha(target)}
    report['passed'] = True
    return report


def main():
    """Write one auditable report without loading model weights or making API calls."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if Path(args.out).exists():
        raise ValueError('Use a new report path')
    log('v5_independent_audit_start')
    report = audit(Path(args.parent), Path(args.dataset))
    write_json(args.out, report)
    log('v5_independent_audit_complete', **report)


if __name__ == '__main__':
    main()
