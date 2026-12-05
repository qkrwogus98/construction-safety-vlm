"""Explicit epoch continuation, preserving the completed parent experiment."""
from __future__ import annotations
import json
from pathlib import Path
from core import stable_order
from recovery import digest, verify_checkpoint


def epoch_plan(rows, batch_size, epochs, seed):
    """Build deterministic complete passes; an optimizer batch never crosses an epoch."""
    if len(rows) % batch_size or epochs < 1 or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Epochs require unique rows and a divisible prompt batch')
    return [row for epoch in range(epochs) for row in stable_order(rows, seed, epoch)]


def continuation_schedule(start, horizon, interval):
    """Evaluate every additional interval and at the final boundary, without redoing the parent."""
    if not 0 <= start < horizon or interval < 1:
        raise ValueError('Invalid continuation validation schedule')
    return sorted({horizon, *range(start + interval, horizon + 1, interval)})


def verify_parent(config, identity):
    """Bind continuation to a completed G2 run, unchanged training recipe and checked state bytes."""
    source = Path(config['source_run'])
    control = json.loads((source / 'run_control.json').read_text())
    parent = json.loads((source / 'identity.json').read_text())
    report = json.loads((source / 'REPORT.json').read_text())
    step = config['continuation_step']
    if (not report.get('success') or report.get('mode') != 'train'
            or report['step'] != step or report['horizon'] != step
            or control['arm'] != 'separate_norm' or config['arm'] != 'separate_norm'
            or report['completed_validation_steps'] != report['full_validation_schedule']):
        raise ValueError('Parent must be completed G2 including full final validation')
    previous = parent['config_without_arm_and_profile_path']
    for key, value in previous.items():
        if key != 'train_steps' and config.get(key) != value:
            raise ValueError(f'Continuation changes the original recipe: {key}')
    if (config['total_epochs'] != 2 or step != previous['train_steps']
            or config['train_steps'] != 2 * step):
        raise ValueError('This continuation adds exactly one epoch to the completed first epoch')
    for key in ('dataset_manifest_sha256', 'dataset_counts', 'focus_sft_training_report_sha256',
                'sft_config_sha256', 'initial_adapter_files_sha256', 'packages'):
        if parent[key] != identity[key]:
            raise ValueError(f'Parent inputs changed: {key}')
    # Frozen reward, likelihood, data and model code must still match the first epoch.
    for name, expected in parent['code'].items():
        if digest(name) != expected:
            raise ValueError(f'Original code changed since the first epoch: {name}')
    for name in ('core.py', 'optimized_runtime.py', 'validation.py', 'recovery.py'):
        original = [h for p, h in parent['code'].items() if Path(p).name == name
                    and 'construction_situation_iou_grpo_optimized_20260923' in p]
        if len(original) != 1 or digest(Path(__file__).parent / name) != original[0]:
            raise ValueError(f'Continuation altered frozen algorithm module: {name}')
    checkpoint = source / f'checkpoint-{step}'
    if verify_checkpoint(checkpoint, control['run_hash']) != step:
        raise ValueError('Parent checkpoint step mismatch')
    final = json.loads((source / 'validation' / f'step-{step:06d}.json').read_text())
    if not final.get('complete') or final.get('samples') != config['validation_expected_samples']:
        raise ValueError('Parent final full validation is missing')
    return dict(source_run=str(source), step=step, run_hash=control['run_hash'],
                checkpoint=str(checkpoint), checkpoint_complete_sha256=digest(checkpoint / 'COMPLETE.json'),
                identity_sha256=digest(source / 'identity.json'),
                reference_adapter=config['adapter_path'])
