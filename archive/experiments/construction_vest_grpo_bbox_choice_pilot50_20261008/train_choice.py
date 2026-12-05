"""Bounded, resumable GRPO for selecting a supplied situation-region box.

This is a four-action policy, not free-form bbox generation or VEST reproduction.
Only train-split boxes construct candidates. No judge service is contacted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import time

STOP = False
ROOT = Path(__file__).resolve().parent


def stop_after_step(signum, frame):
    """Save a complete optimizer boundary before honoring an interruption."""
    global STOP
    STOP = True


def sha256(path):
    """Hash immutable bytes without loading a checkpoint into memory."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    """Produce stable JSON bytes and reject invalid floating-point diagnostics."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def atomic_json(path, value):
    """Commit one JSON result atomically, so interruption cannot leave partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        stream.write(canonical(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def event(folder, name, **details):
    """Persist Korean-local timestamps and stream concise progress to the launcher."""
    record = {'time': datetime.now(timezone(timedelta(hours=9))).isoformat(), 'event': name, **details}
    Path(folder).mkdir(parents=True, exist_ok=True)
    with (Path(folder) / 'events.jsonl').open('ab') as stream:
        stream.write(canonical(record) + b'\n')
    print(canonical(record).decode(), flush=True)


def read_rows(path):
    """Read every row without silently skipping malformed or duplicate examples."""
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream]
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate source IDs')
    return rows


def seed_for(seed, step, identifier):
    """Derive independent deterministic sampling seeds without Python hash salt."""
    return int.from_bytes(hashlib.sha256(f'{seed}:{step}:{identifier}'.encode()).digest()[:8], 'big') % (2**63 - 1)


def preflight(config_path, output):
    """Lock source data, selected SFT weights, code, runtime and the train-only split."""
    from choice_data import make_example, make_splits, nonvisual_baselines
    config = json.loads(config_path.read_text())
    required = {'task': 'bbox_choice_grpo', 'source_split': 'train', 'max_steps': 50,
                'prompts_per_step': 2, 'num_generations': 4, 'probe_count': 32,
                'reward': 'selected_candidate_iou', 'external_judge_enabled': False,
                'original_paper_reproduction': False, 'physical_gpu': 0}
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f'Unexpected pilot contract: {key}')
    dataset = Path(config['original_dataset_dir'])
    rows = read_rows(dataset / 'train.jsonl')
    if len(rows) != 13176:
        raise ValueError('Train split count changed')
    train_ids = {row['id'] for row in rows}
    for split in ('validation', 'test'):
        # Only identifiers are used to prove isolation; their boxes never enter this task.
        other = read_rows(dataset / (split + '.jsonl'))
        if len(other) != 1647 or train_ids.intersection(row['id'] for row in other):
            raise ValueError('Frozen split count/isolation failed')
    policies = read_rows(Path(config['prepared_data_dir']) / 'train.policy_inputs.jsonl')
    policy_by_id = {row['id']: row for row in policies}
    metadata = ('image', 'image_sha256', 'width', 'height', 'exif_orientation', 'image_orientation_policy')
    if len(policies) != len(rows):
        raise ValueError('Prepared source count changed')
    for row in rows:
        if any(row[key] != policy_by_id[row['id']][key] for key in metadata):
            raise ValueError('Image metadata differs from the existing SFT dataset')
        if row['coordinate_space'] != 'normalized_1000_xyxy':
            raise ValueError('GT coordinate frame changed')
    training, probes = make_splits(rows, config['seed'], train_count=100, probe_count=32)
    examples = {'train': [make_example(row, config['seed']) for row in training],
                'probe': [make_example(row, config['seed']) for row in probes]}
    adapter = Path(config['initial_adapter_path'])
    hashes = {name: sha256(adapter / name) for name in config['expected_adapter_sha256']}
    if hashes != config['expected_adapter_sha256']:
        raise ValueError('Initial adapter is not the selected SFT endpoint')
    source = json.loads(Path(config['source_sft_identity']).read_text())
    model_hashes = {name: sha256(Path(config['model_path']) / name) for name in source['model_files']}
    if model_hashes != source['model_files']:
        raise ValueError('Pinned base-model bytes changed')
    packages = {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft', 'pillow', 'safetensors')}
    identity = {'config': config, 'adapter': hashes, 'model': model_hashes,
                'data': {split: sha256(dataset / (split + '.jsonl')) for split in ('train', 'validation', 'test')},
                'code': {str(path.relative_to(ROOT)): sha256(path) for path in sorted(ROOT.rglob('*.py'))},
                'packages': packages, 'examples_sha256': hashlib.sha256(canonical(examples)).hexdigest()}
    key = hashlib.sha256(canonical(identity)).hexdigest()
    identity['key'] = key
    lock = output / 'IDENTITY.json'
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError('Run identity changed; preserve this run and use a new output directory')
    atomic_json(lock, identity)
    atomic_json(output / 'CANDIDATES.json', examples)
    atomic_json(output / 'PREFLIGHT.json', {'identity': key, 'train': 100, 'probe': 32,
        'probe_scope': 'GRPO-held-out train images; previously seen during SFT',
        'reward_reference': 'source coarse situation box, not object boxes',
        'test_used': False, 'baselines': {name: nonvisual_baselines(values) for name, values in examples.items()}})
    return config, examples, key


def make_engine(config, adapter, folder):
    """Reserve only the idle physical GPU 0 and load the SFT policy/reference."""
    import torch
    from choice_runtime import ChoiceRuntime
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(config['physical_gpu']) or torch.cuda.device_count() != 1:
        raise ValueError('Expose physical GPU 0 only')
    free, total = torch.cuda.mem_get_info(0)
    if free / 2**30 < config['minimum_free_gib'] or (total - free) / 2**30 > 2:
        raise RuntimeError('GPU 0 is occupied or has insufficient free memory')
    return ChoiceRuntime(config, initial_adapter=str(adapter), log=lambda name, **kw: event(folder, name, **kw))


def make_optimizer(engine, config):
    """Optimize existing language LoRA weights only, without changing the SFT adapter."""
    return engine.torch.optim.AdamW(engine.parameters(), lr=config['learning_rate'],
        betas=tuple(config['adam_betas']), eps=config['adam_epsilon'], weight_decay=config['weight_decay'])


def tensor_digest(engine, optimizer):
    """Hash parameter and optimizer tensors for a bit-exact resume comparison."""
    digest = hashlib.sha256()
    def visit(value):
        """Recursively hash tensors with their shape/dtype and ordered metadata."""
        if isinstance(value, engine.torch.Tensor):
            value = value.detach().cpu().contiguous()
            digest.update(str((str(value.dtype), tuple(value.shape))).encode())
            digest.update(value.reshape(-1).view(engine.torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(str(key).encode())
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        else:
            digest.update(canonical(value))
    for name, parameter in engine.model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            visit(parameter)
    visit(optimizer.state_dict())
    return digest.hexdigest()


def save_checkpoint(engine, optimizer, folder, step, identity):
    """Commit adapter, optimizer and RNG together, then publish a complete marker."""
    import numpy as np
    destination = Path(folder)
    folder = destination.with_name(destination.name + f'.pending-{time.time_ns()}')
    folder.mkdir(parents=True, exist_ok=False)
    engine.model.save_pretrained(folder / 'adapter', safe_serialization=True)
    state = {'optimizer': optimizer.state_dict(), 'python_rng': random.getstate(),
             'numpy_rng': np.random.get_state(), 'torch_rng': engine.torch.get_rng_state(),
             'cuda_rng': engine.torch.cuda.get_rng_state_all(), 'step': step, 'identity': identity}
    engine.torch.save(state, folder / 'state.pt')
    atomic_json(folder / 'COMPLETE.json', {'step': step, 'identity': identity,
        'state_sha256': sha256(folder / 'state.pt'),
        'adapter_sha256': sha256(folder / 'adapter' / 'adapter_model.safetensors')})
    folder.rename(destination)


def restore_checkpoint(engine, optimizer, folder, identity):
    """Restore trusted local optimizer/RNG after verifying complete checkpoint hashes."""
    import numpy as np
    record = json.loads((folder / 'COMPLETE.json').read_text())
    if record['identity'] != identity or record['state_sha256'] != sha256(folder / 'state.pt') or record['adapter_sha256'] != sha256(folder / 'adapter' / 'adapter_model.safetensors'):
        raise ValueError('Checkpoint identity or checksum mismatch')
    state = engine.torch.load(folder / 'state.pt', map_location='cpu', weights_only=False)
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    engine.torch.set_rng_state(state['torch_rng'])
    engine.torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['step']


def update(engine, optimizer, examples, step, config):
    """Sample from the same four-action policy used by the one-update GRPO loss."""
    from choice_runtime import sample_actions, choice_grpo_loss
    torch = engine.torch
    torch.cuda.synchronize()
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    records = []
    for example in examples:
        current = engine.distribution(example['policy'])
        with torch.no_grad():
            reference = engine.distribution(example['policy'], reference=True)
        actions = sample_actions(current, seed_for(config['seed'], step, example['id']), config['num_generations'])
        rewards = [example['ious'][index] for index in actions.tolist()]
        loss, audit = choice_grpo_loss(current, reference, actions, rewards, beta=config['beta'])
        (loss / len(examples)).backward()
        records.append({'id': example['id'], 'actions': actions.tolist(), 'rewards': rewards,
                        'probabilities': current.detach().exp().cpu().tolist(),
                        'target_index': example['target_index'], 'audit': audit})
        del current, reference, loss
    for parameter in engine.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError('Nonfinite policy gradient')
    scope = engine.scope_audit(gradients=True)
    norm = torch.nn.utils.clip_grad_norm_(engine.parameters(), config['max_grad_norm'])
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite gradient norm')
    optimizer.step()
    torch.cuda.synchronize()
    return {'step': step, 'records': records, 'gradient_norm': float(norm),
            'seconds': time.monotonic() - started, 'scope': scope['mode'],
            'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}


def evaluate(engine, examples, folder, name):
    """Measure choice accuracy/IoU on fixed probes, never free-generation grounding."""
    results = []
    started = time.monotonic()
    with engine.torch.no_grad():
        for index, example in enumerate(examples):
            log_probs = engine.distribution(example['policy'])
            action = int(log_probs.argmax())
            results.append({'id': example['id'], 'action': action,
                'target_index': example['target_index'], 'correct': action == example['target_index'],
                'iou': example['ious'][action], 'probabilities': log_probs.exp().cpu().tolist(),
                'target_probability': float(log_probs[example['target_index']].exp()),
                'expected_iou': sum(float(p) * r for p, r in zip(log_probs.exp(), example['ious']))})
            if (index + 1) % 8 == 0:
                event(folder, 'choice_probe_progress', phase=name, completed=index + 1, total=len(examples))
    summary = {'count': len(results), 'accuracy': sum(r['correct'] for r in results) / len(results),
        'mean_iou': sum(r['iou'] for r in results) / len(results),
        'mean_target_probability': sum(r['target_probability'] for r in results) / len(results),
        'mean_expected_iou': sum(r['expected_iou'] for r in results) / len(results),
        'seconds': time.monotonic() - started, 'results': results}
    atomic_json(Path(folder) / (name + '.json'), summary)
    event(folder, 'choice_probe_complete', phase=name, **{key: value for key, value in summary.items() if key != 'results'})
    return summary


def profile(config, examples, identity, output):
    """Benchmark actual forwards/backwards and prove identical interrupted continuation."""
    profile_root = output / 'profile'
    if (profile_root / 'REPORT.json').exists():
        report = json.loads((profile_root / 'REPORT.json').read_text())
        if report['identity'] != identity or not report['exact_resume']:
            raise ValueError('Existing profile identity/check failed')
        return report
    folder = profile_root / f'attempt-{time.time_ns()}'
    selected = sorted(examples['train'], key=lambda ex: (-ex['policy']['width'] * ex['policy']['height'], ex['id']))[:4]
    engine = make_engine(config, config['initial_adapter_path'], folder)
    optimizer = make_optimizer(engine, config)
    first = update(engine, optimizer, selected[:2], 1, config)
    checkpoint = folder / 'checkpoint-1'
    save_checkpoint(engine, optimizer, checkpoint, 1, identity)
    second = update(engine, optimizer, selected[2:], 2, config)
    expected = tensor_digest(engine, optimizer)
    reference_before = {name: p.detach().cpu().clone() for name, p in engine.reference.named_parameters() if 'lora_' in name}
    peak = engine.torch.cuda.max_memory_reserved() / 2**30
    del optimizer
    engine.close()
    del engine
    gc.collect()
    engine = make_engine(config, checkpoint / 'adapter', folder)
    optimizer = make_optimizer(engine, config)
    restore_checkpoint(engine, optimizer, checkpoint, identity)
    replay = update(engine, optimizer, selected[2:], 2, config)
    exact = expected == tensor_digest(engine, optimizer) and second['records'] == replay['records']
    frozen = all(engine.torch.equal(p.detach().cpu(), reference_before[name]) for name, p in engine.reference.named_parameters() if name in reference_before)
    # Clone snapshots must not retain any GPU memory beyond this profile.
    del reference_before
    if not exact or not frozen:
        raise ValueError('Exact replay or fixed SFT reference check failed')
    groups = first['records'] + second['records']
    varying = sum(len(set(row['rewards'])) > 1 for row in groups)
    if not varying or first['gradient_norm'] + second['gradient_norm'] == 0:
        raise ValueError('Profile produced no task-reward variation or nonzero gradients')
    mean_seconds = (first['seconds'] + second['seconds']) / 2
    report = {'identity': identity, 'exact_resume': exact, 'reference_unchanged': frozen,
        'groups_with_reward_variation': varying, 'groups': len(groups),
        'mean_seconds_per_step': mean_seconds, 'estimated_50_step_seconds': 50 * mean_seconds,
        'peak_reserved_gib': peak, 'first': first, 'second': second}
    atomic_json(profile_root / 'REPORT.json', report)
    event(folder, 'profile_complete', mean_seconds_per_step=mean_seconds, peak_reserved_gib=peak, exact_resume=exact)
    del optimizer
    engine.close()
    del engine
    gc.collect()
    return report


def run(config_path):
    """Preflight, profile, evaluate, train 50 steps, and save a self-contained result."""
    config = json.loads(config_path.read_text())
    output = Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'RUN.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / 'REPORT.json').exists():
            event(output, 'already_complete', report=str(output / 'REPORT.json'))
            return
        event(output, 'preflight_started')
        config, examples, identity = preflight(config_path, output)
        event(output, 'preflight_complete', identity=identity, train=100, probe=32)
        measured = profile(config, examples, identity, output)
        checkpoints = sorted(path for path in output.glob('checkpoint-*') if path.name.removeprefix('checkpoint-').isdigit() and (path / 'COMPLETE.json').exists())
        checkpoint = checkpoints[-1] if checkpoints else None
        engine = make_engine(config, checkpoint / 'adapter' if checkpoint else config['initial_adapter_path'], output)
        optimizer = make_optimizer(engine, config)
        start_step = restore_checkpoint(engine, optimizer, checkpoint, identity) if checkpoint else 0
        if start_step:
            if not (output / 'BEFORE.json').exists():
                raise ValueError('Resume cannot evaluate a changed model as the SFT baseline')
            before = json.loads((output / 'BEFORE.json').read_text())
        else:
            before = evaluate(engine, examples['probe'], output, 'BEFORE')
        event(output, 'training_started', resumed_from=start_step, max_steps=config['max_steps'])
        started = time.monotonic()
        for step in range(start_step + 1, config['max_steps'] + 1):
            selected = examples['train'][(step - 1) * 2:step * 2]
            record = update(engine, optimizer, selected, step, config)
            atomic_json(output / 'steps' / f'{step:05d}.json', record)
            atomic_json(output / 'STATUS.json', {'status': 'training', 'step': step, 'max_steps': 50,
                'identity': identity, 'time': datetime.now(timezone(timedelta(hours=9))).isoformat()})
            event(output, 'training_step', step=step, seconds=record['seconds'], gradient_norm=record['gradient_norm'],
                  reward_mean=sum(sum(r['rewards']) for r in record['records']) / 8,
                  reward_varying_groups=sum(len(set(r['rewards'])) > 1 for r in record['records']))
            if step % 10 == 0 or STOP:
                target = output / f'checkpoint-{step:05d}'
                if not target.exists():
                    save_checkpoint(engine, optimizer, target, step, identity)
            if STOP:
                atomic_json(output / 'STATUS.json', {'status': 'interrupted_saved', 'step': step, 'identity': identity})
                event(output, 'interrupted_saved', step=step)
                return
        after = evaluate(engine, examples['probe'], output, 'AFTER')
        engine.model.save_pretrained(output / 'final_adapter', safe_serialization=True)
        all_steps = [json.loads(path.read_text()) for path in sorted((output / 'steps').glob('*.json'))]
        if len(all_steps) != 50 or [row['step'] for row in all_steps] != list(range(1, 51)):
            raise ValueError('Incomplete final step ledger')
        records = [row for step in all_steps for row in step['records']]
        report = {'status': 'complete', 'identity': identity, 'steps': 50, 'train_images': 100,
            'sampled_choices': 400, 'probe_images': 32, 'test_evaluated': False,
            'probe_scope': 'GRPO-held-out train examples previously seen by SFT; not validation/test accuracy',
            'free_bbox_generation_measured': False, 'external_judge_calls': 0,
            'reward_varying_groups': sum(len(set(row['rewards'])) > 1 for row in records),
            'nonzero_advantage_choices': sum(row['audit']['nonzero_advantages'] for row in records),
            'steps_with_task_reward_signal': sum(any(row['audit']['nonzero_advantages'] for row in step['records']) for step in all_steps),
            'nonzero_gradient_steps': sum(row['gradient_norm'] > 0 for row in all_steps),
            'mean_sampled_iou': sum(sum(row['rewards']) for row in records) / 400,
            'before': {k: v for k, v in before.items() if k != 'results'},
            'after': {k: v for k, v in after.items() if k != 'results'},
            'baselines': json.loads((output / 'PREFLIGHT.json').read_text())['baselines'],
            'profile': {k: v for k, v in measured.items() if k not in ('first', 'second')},
            'last_invocation_seconds': time.monotonic() - started,
            'adapter_sha256': sha256(output / 'final_adapter' / 'adapter_model.safetensors'),
            'limitations': ['Choice candidates include the GT box; results are not free-form detection IoU.',
                           'Candidate geometry may expose shortcuts; inspect nonvisual baselines.',
                           'The action mask guarantees a valid choice, not independently learned bbox syntax.',
                           'Bit-exact restart checked only in the same software/hardware environment.']}
        atomic_json(output / 'REPORT.json', report)
        atomic_json(output / 'STATUS.json', {'status': 'complete', 'step': 50, 'identity': identity})
        event(output, 'complete', before_accuracy=before['accuracy'], after_accuracy=after['accuracy'], report=str(output / 'REPORT.json'))


def main():
    """Use an explicit config and record failures without continuing a damaged run."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    args = parser.parse_args()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop_after_step)
    try:
        run(args.config.resolve())
    except Exception as exc:
        output = Path(json.loads(args.config.read_text())['output_dir'])
        event(output, 'failed', error_type=type(exc).__name__, error=str(exc))
        atomic_json(output / 'FAILURE.json', {'type': type(exc).__name__, 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
