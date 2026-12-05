"""Explicitly import a verified parent checkpoint into a new-code continuation."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import shutil
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train


def digest(path):
    """Verify actual bytes before importing an adapter or optimizer/RNG state."""
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    """Retain original identities and mark every inherited checkpoint/result."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    parent = args.parent.resolve()
    if args.output.exists():
        raise FileExistsError('Continuation output must be new')
    cfg = json.loads(args.config.read_text())
    original = json.loads((parent / 'identity.json').read_text())
    # A previous run's recorded code is an immutable scientific input here.
    for name, expected in original['code'].items():
        if digest(name) != expected:
            raise ValueError(f'Parent code changed: {name}')
    identity, _, _ = train.build_identity(cfg)
    identity.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    for key in original:
        if key not in ('code', 'config_without_arm_and_profile_path') and original[key] != identity[key]:
            raise ValueError(f'Continuation changes protected identity field: {key}')
    after = dict(identity['config_without_arm_and_profile_path'])
    for key in ('objective_numerics_version', 'pre_step_checkpoint_steps'):
        after.pop(key)
    if after != original['config_without_arm_and_profile_path']:
        raise ValueError('Reward, sampling, optimizer or data configuration changed')
    profile = json.loads(Path(cfg['profile_report']).read_text())
    if not profile['success'] or profile['identity'] != identity:
        raise ValueError('A real matching successful GPU profile is required')
    parent_latest = json.loads((parent / 'LATEST.json').read_text())
    if parent_latest['step'] != 7200:
        raise ValueError('Reviewed parent checkpoint changed')
    parent_marker = json.loads((parent / parent_latest['checkpoint'] / 'COMPLETE.json').read_text())
    parent_hash = parent_marker['identity']
    new_hash = train.canonical_hash(dict(identity=identity, arm=cfg['arm'], mode='train', horizon=cfg['train_steps']))
    inherited = []
    # Validation reports keep their original identity hashes. They are explicitly
    # inherited measurements, not new evaluations under the modified objective.
    validations = []
    steps = {7200}
    for report in sorted((parent / 'validation').glob('step-*.json')):
        item = json.loads(report.read_text())
        if item['step'] <= 7200 and item['complete'] and item['samples'] == 1647:
            steps.add(item['step'])
            validations.append(dict(step=item['step'], parent_report=str(report), sha256=digest(report),
                                    identity_hash=item['identity_hash'], inherited=True))
    args.output.mkdir(parents=True)
    for step in sorted(steps):
        source = parent / f'checkpoint-{step}'
        train.recovery.verify_checkpoint(source, parent_hash)
        destination = args.output / source.name
        shutil.copytree(source, destination)
        marker = json.loads((source / 'COMPLETE.json').read_text())
        marker.update(identity=new_hash, inherited_from_parent=dict(path=str(source),
                      identity=parent_hash, complete_marker_sha256=digest(source / 'COMPLETE.json')))
        train.write_json(destination / 'COMPLETE.json', marker)
        train.recovery.verify_checkpoint(destination, new_hash)
        inherited.append(dict(step=step, parent_checkpoint=str(source),
                              file_hashes=marker['files'], parent_identity=parent_hash))
    optimizer = torch.load(parent / 'checkpoint-7200/state.pt', map_location='cpu', weights_only=False)
    if optimizer['step'] != 7200 or not optimizer.get('rng'):
        raise ValueError('Missing parent optimizer/RNG state')
    parameter_steps = {int(value['step']) for value in optimizer['optimizer']['state'].values() if 'step' in value}
    if parameter_steps != {7200}:
        raise ValueError(f'Unexpected optimizer parameter step counts: {parameter_steps}')
    for report in validations:
        source = Path(report['parent_report'])
        destination = args.output / 'validation' / source.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(source, destination)
        if digest(destination) != report['sha256']:
            raise ValueError('Inherited validation bytes changed')
    (args.output / 'steps').mkdir()
    for source in (parent / 'steps').glob('step-*.json'):
        if int(source.stem.split('-')[1]) <= 7200:
            shutil.copy2(source, args.output / 'steps' / source.name)
    lineage = dict(time=datetime.now(timezone.utc).isoformat(), parent_run=str(parent),
        parent_run_hash=parent_hash, continuation_run_hash=new_hash, inherited_through_step=7200,
        new_objective_from_step=7201, actual_inherited_optimizer_steps=sorted(parameter_steps),
        inherited_checkpoints=inherited, inherited_validation=validations,
        parent_results_are_pre_patch=True, initialization='verified adapter + optimizer + RNG; no SFT restart',
        source_origin_sha256=digest(ROOT / 'SOURCE_ORIGIN.json'),
        new_objective_sha256=digest(ROOT / 'finite_objective.py'))
    train.write_json(args.output / 'CONTINUATION.json', lineage)
    train.write_json(args.output / 'identity.json', identity)
    train.write_json(args.output / 'LATEST.json', dict(step=7200, checkpoint='checkpoint-7200'))
    print(json.dumps(dict(event='continuation_prepared', output=str(args.output), step=7200,
                         run_hash=new_hash, parent_run_hash=parent_hash), indent=2), flush=True)


if __name__ == '__main__':
    main()
