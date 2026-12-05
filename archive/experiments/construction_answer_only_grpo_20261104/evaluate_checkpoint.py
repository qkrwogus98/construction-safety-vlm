"""Evaluate an explicitly selected checkpoint on the frozen held-out test split."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import time

import train


def checked_test_rows(config: dict, training_ids: set, validation_ids: set) -> list[dict]:
    """Require exact frozen test coverage and disjoint IDs before any generation."""
    rows = train.load_rows(Path(config['dataset_dir']) / 'test.jsonl')
    if len(rows) != config['test_expected_samples']:
        raise ValueError('Incomplete test population')
    if {row['id'] for row in rows} & (training_ids | validation_ids):
        raise ValueError('Test split overlaps train/validation')
    return train.stable_order(rows, config['seed'])


def initialize_test_control(output: Path, run_hash: str, step: int) -> Path:
    """Give test evaluation its own cooperative stop file and acknowledge old requests."""
    folder = output / 'test'
    folder.mkdir(parents=True, exist_ok=True)
    request = folder / 'STOP_REQUEST.json'
    if request.exists():
        archive = folder / 'stop_requests'
        archive.mkdir(exist_ok=True)
        request.rename(archive / f'acknowledged-{time.time_ns()}.json')
    train.write_json(folder / 'run_control.json', dict(mode='test', run_hash=run_hash,
                     selected_step=step, parent_run=str(output)))
    return folder


def main() -> None:
    """Load no optimizer and never use test metrics for checkpoint selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True,
                        help='Preselect using a fixed epoch or full validation, before testing')
    parser.add_argument('--split', choices=('test',), default='test')
    args = parser.parse_args()
    if args.step < 0:
        parser.error('--step must be nonnegative')
    config = json.loads(args.config.read_text())
    train.validate_config(config, 'train')
    if os.environ.get('PYTHONHASHSEED') != str(config['seed']):
        raise ValueError(f"Launch with PYTHONHASHSEED={config['seed']}")
    output = args.run.resolve()
    train.log('test_preflight_started', run=str(output), step=args.step)
    # Share the trainer lock: evaluation cannot race a live training/resume process.
    train.RUN_LOCK = (output.parent / ('.' + output.name + '.lock')).open('a+')
    fcntl.flock(train.RUN_LOCK.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity, training_rows, validation_rows = train.build_identity(config)
    control = json.loads((output / 'run_control.json').read_text())
    if (control['mode'] != 'train' or control['arm'] != config['arm']
            or control['horizon'] != config['train_steps'] or args.step > control['horizon']):
        raise ValueError('Test requires a matching training run, not a resource probe')
    rows = checked_test_rows(config, {r['id'] for r in training_rows}, {r['id'] for r in validation_rows})
    runtime = train.load_runtime(config)
    backend, _, _, _, _, _, load_processor, Ontology = runtime
    import torch
    from transformers import set_seed
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError('Expose exactly one BF16-capable GPU')
    torch.cuda.set_per_process_memory_fraction(config['cuda_memory_fraction'], 0)
    set_seed(config['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(config['sdpa_backend'] == 'flash')
    torch.backends.cuda.enable_math_sdp(config['sdpa_backend'] == 'math')
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    identity.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    if identity != json.loads((output / 'identity.json').read_text()):
        raise ValueError('Test config/code/data/runtime differs from the frozen training identity')
    run_hash = train.canonical_hash(dict(identity=identity, arm=config['arm'], mode='train', horizon=config['train_steps']))
    if control['run_hash'] != run_hash:
        raise ValueError('Training run hash does not match its identity')
    checkpoint = output / f'checkpoint-{args.step}'
    if backend.verify_checkpoint(checkpoint, run_hash) != args.step:
        raise ValueError('Selected checkpoint is incomplete or changed')
    source_config = json.loads(Path(config['sft_config']).read_text())
    processor = load_processor(source_config)
    ontology = Ontology.load(Path(config['sft_code']) / 'object_ontology_v2.json')
    model = backend.load_policy(source_config, checkpoint, False)
    signal.signal(signal.SIGINT, train.request_stop)
    signal.signal(signal.SIGTERM, train.request_stop)
    train.RUN_OUTPUT = initialize_test_control(output, run_hash, args.step)
    result = train.evaluate(model, processor, rows, runtime, ontology, config, output,
                            args.step, run_hash, 'full_test', source_config)
    train.log('test_complete' if result['complete'] else 'test_paused',
              step=args.step, samples=result['samples'],
              report=str(output / 'test' / f'step-{args.step:06d}.json'))
    if not result['complete']:
        raise SystemExit(130)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        train.log('test_failed', error=type(error).__name__, reason=str(error))
        raise
