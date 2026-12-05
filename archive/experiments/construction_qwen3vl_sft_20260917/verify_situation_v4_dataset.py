"""Independently audit a completed v4 export against its immutable v3 parent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_situation_v4_dataset import VERSION, build_answer
from common import log, read_rows, sha
from situation_prompt_v4 import build_prompt, parse_links


def main():
    """Verify hashes, membership, copied annotations and deterministic v4 answers."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', required=True)
    parser.add_argument('--dataset', required=True)
    args = parser.parse_args()
    parent, dataset = Path(args.parent), Path(args.dataset)
    parent_manifest = json.loads((parent / 'manifest.json').read_text())
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if manifest['build_version'] != VERSION:
        raise ValueError('Unexpected v4 build version')
    if manifest['parent_manifest_sha256'] != sha(parent / 'manifest.json'):
        raise ValueError('Parent manifest identity mismatch')
    if manifest['parent_contract_sha256'] != sha(parent / 'contract.json'):
        raise ValueError('Parent contract identity mismatch')
    for split in ('train', 'validation', 'test'):
        source_path, target_path = parent / f'{split}.jsonl', dataset / f'{split}.jsonl'
        if sha(source_path) != parent_manifest['export_sha256'][split]:
            raise ValueError(f'{split}: parent checksum mismatch')
        if sha(target_path) != manifest['export_sha256'][split]:
            raise ValueError(f'{split}: v4 checksum mismatch')
        source, target = read_rows(source_path), read_rows(target_path)
        if len(source) != len(target) or [r['id'] for r in source] != [r['id'] for r in target]:
            raise ValueError(f'{split}: membership or order changed')
        for index, (before, after) in enumerate(zip(source, target), 1):
            for field in ('image', 'image_sha256', 'width', 'height', 'objects', 'metadata', 'scenario'):
                if before[field] != after[field]:
                    raise ValueError(f'{split}/{before["id"]}: changed source field {field}')
            answer, assessment, situation = build_answer(before)
            if after['prompt'] != build_prompt(after) or after['answer'] != answer:
                raise ValueError(f'{split}/{before["id"]}: prompt or answer is not reproducible')
            if after['assessment'] != assessment or after['source_situation'] != situation:
                raise ValueError(f'{split}/{before["id"]}: label/situation disagreement')
            if after['observation_supervision'] != 'source_visible_relevant_only':
                raise ValueError(f'{split}/{before["id"]}: unexpected observation scope')
            if not parse_links(after['answer'])['valid_structure']:
                raise ValueError(f'{split}/{before["id"]}: invalid v4 answer structure')
            if index % 1000 == 0 or index == len(source):
                log('v4_verify_progress', split=split, done=index, total=len(source))
    log('v4_verify_complete', dataset=str(dataset), counts=manifest['counts'])


if __name__ == '__main__':
    main()
