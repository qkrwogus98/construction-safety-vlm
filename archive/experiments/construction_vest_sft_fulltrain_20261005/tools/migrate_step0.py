"""Explicit schedule-only migration before any SFT update; preserve the source run."""
import argparse
import json
from pathlib import Path
import shutil
import sys


def read(path):
    """Read a recorded JSON artifact without changing it."""
    return json.loads(Path(path).read_text())


def main():
    """Copy verified step-zero state/cache under a new, audited schedule identity."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--trainer', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--preflight', type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.trainer.resolve()))
    from recovery import RunLock, _verify_checkpoint, atomic_json, canonical_hash, file_sha256, log_event
    old = read(args.source / 'IDENTITY.json')
    preflight = read(args.preflight)
    new = preflight['identity']
    assert preflight['status'] == 'ready'
    assert preflight['plan']['total_steps'] == 6588
    assert preflight['plan']['planned_image_exposures'] == 13176
    for identity in (old, new):
        assert identity['key'] == canonical_hash({k:v for k,v in identity.items() if k != 'key'})
    assert {k:v for k,v in old.items() if k not in ('config','key')} == {k:v for k,v in new.items() if k not in ('config','key')}
    changed = {k for k in old['config'].keys() | new['config'].keys() if old['config'].get(k) != new['config'].get(k)}
    assert changed == {'max_steps', 'eval_steps', 'output_dir', 'configuration_status', 'adaptation_note'}, changed
    assert old['config']['max_steps'] == 200 and new['config']['max_steps'] == 6588
    assert new['config']['eval_steps'] == 3294 and new['config']['prompts_per_step'] == 2
    output = Path(new['config']['output_dir'])
    assert not output.exists(), 'Never overwrite another study run'
    with RunLock(args.source):
        status = read(args.source / 'STATUS.json')
        assert status['status'] == 'interrupted' and status['step'] == 0
        assert not list((args.source / 'steps').glob('*.json'))
        checkpoints = list(args.source.glob('checkpoint-*'))
        assert [p.name for p in checkpoints] == ['checkpoint-0']
        checkpoint = checkpoints[0]
        state = _verify_checkpoint(checkpoint, old['key'])
        assert state['step'] == state['epoch'] == state['offset'] == 0
        assert state['phase'] == 'validation' and state['stage'] == 'sft'
        source_files = [p for p in checkpoint.iterdir() if p.is_file()]
        cache = sorted((args.source / 'validation/step-00000000/samples').glob('*.json'))
        source_files += cache + [args.source / 'IDENTITY.json']
        before = {str(p): file_sha256(p) for p in source_files}
        dataset = Path(new['config']['original_dataset_dir']) / 'validation.jsonl'
        allowed_ids = {json.loads(line)['id'] for line in dataset.read_text().splitlines()}
        assert len(allowed_ids) == 1647
        seen, fingerprints = set(), set()
        records = []
        for path in cache:
            row = read(path)
            assert row['id'] in allowed_ids and path.stem == row['id'] and row['id'] not in seen
            assert row['identity_key'] == old['key']
            seen.add(row['id']); fingerprints.add(row['adapter_sha256'])
            records.append((path, row))
        assert len(fingerprints) == 1 and cache
        staging = output.with_name('.' + output.name + '.migration')
        staging.mkdir(exist_ok=False)
        target = staging / 'checkpoint-0'
        shutil.copytree(checkpoint, target)
        state['identity_key'] = new['key']
        atomic_json(target / 'state.json', state)
        manifest = read(target / 'MANIFEST.json')
        manifest['files']['state.json'] = file_sha256(target / 'state.json')
        atomic_json(target / 'MANIFEST.json', manifest)
        complete = read(target / 'COMPLETE.json')
        complete.update(identity_key=new['key'], manifest_sha256=file_sha256(target / 'MANIFEST.json'))
        atomic_json(target / 'COMPLETE.json', complete)
        _verify_checkpoint(target, new['key'])
        unchanged_payloads = {}
        for name in manifest['files']:
            if name != 'state.json':
                assert file_sha256(target/name) == file_sha256(checkpoint/name)
                unchanged_payloads[name] = file_sha256(target/name)
        copied = []
        for path, row in records:
            row['identity_key'] = new['key']
            dest = staging / 'validation/step-00000000/samples' / path.name
            atomic_json(dest, row)
            copied.append({'id':row['id'], 'source_sha256':before[str(path)], 'destination_sha256':file_sha256(dest)})
        atomic_json(staging/'IDENTITY.json', new)
        atomic_json(staging/'LATEST.json', {'checkpoint':'checkpoint-0','step':0,'identity_key':new['key']})
        atomic_json(staging/'STATUS.json', {'status':'ready_for_resume', **state})
        atomic_json(staging/'BASELINE_CACHE_MIGRATION.json', {
            'status':'passed', 'scope':'Schedule-only migration at step zero; not a trained checkpoint conversion',
            'source':str(args.source), 'source_identity':old['key'], 'destination_identity':new['key'],
            'changed_config_keys':sorted(changed), 'reused_samples':len(cache),
            'unchanged_checkpoint_payloads':unchanged_payloads, 'cached_adapter_fingerprint':next(iter(fingerprints)),
            'source_files_sha256':before, 'sample_copies':copied,
            'runtime_guard':'Trainer checks every cached sample against loaded adapter fingerprint before use'})
        assert before == {str(p):file_sha256(p) for p in source_files}
        staging.rename(output)
        log_event(output, 'baseline_cache_migrated', source=str(args.source), reused_samples=len(cache), step=0)


if __name__ == '__main__':
    main()
