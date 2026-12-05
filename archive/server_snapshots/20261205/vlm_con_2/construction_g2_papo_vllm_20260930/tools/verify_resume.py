"""Disposable two-step GPU profiles and exact separate-process resume comparison.

No full training is launched by this script. It needs an explicit opt-in and
uses the trainer's occupancy checks. An interrupt creates a cooperative stop
request and waits; it never kills another process or reuses production outputs.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stop_control import has_stop_request, write_stop_request
STOP = False


def log(event, **values):
    """Print structured timestamps while child output is saved by the launcher."""
    record = dict(values)
    record.update(time=datetime.now(timezone.utc).isoformat(), event=event)
    print(json.dumps(record), flush=True)


def request_stop(_signum, _frame):
    """Request a checkpoint boundary without sending a process kill signal."""
    global STOP
    STOP = True


def equal(left, right, path='root'):
    """Require exact tensor, optimizer, RNG and scientific-record equality."""
    import numpy as np
    import torch
    if isinstance(left, torch.Tensor):
        okay = isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu())
    elif isinstance(left, np.ndarray):
        okay = isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right)
    elif isinstance(left, dict):
        okay = isinstance(right, dict) and left.keys() == right.keys()
        if okay:
            for key in left:
                equal(left[key], right[key], f'{path}.{key}')
    elif isinstance(left, (tuple, list)):
        okay = type(left) is type(right) and len(left) == len(right)
        if okay:
            for index, (a, b) in enumerate(zip(left, right)):
                equal(a, b, f'{path}[{index}]')
    else:
        okay = left == right
    if not okay:
        raise AssertionError(f'Resume mismatch: {path}')


def read(path):
    """Read a saved JSON artifact without mutating the run."""
    return json.loads(path.read_text())


def run_stage(config_path, output, gpu, resume=False, stop_after=None, allow_shared_gpu=False):
    """Run one disposable profile process with cooperative interruption handling."""
    if STOP:
        raise SystemExit(130)
    command = [sys.executable, '-u', str(ROOT/'tools/launch.py'), 'profile',
               '--config', str(config_path), '--output', str(output), '--gpu', gpu,
               '--allow-optimizer-updates']
    if resume:
        command.append('--resume')
    if allow_shared_gpu:
        command.append('--allow-shared-gpu')
    if stop_after is not None:
        command.extend(['--stop-after-step', str(stop_after)])
    log('verification_stage_started', output=str(output), resume=resume, stop_after=stop_after)
    child = subprocess.Popen(command, start_new_session=True)
    while child.poll() is None:
        if STOP and (output/'run_control.json').exists() and not has_stop_request(output):
            write_stop_request(output, dict(reason='verification_interrupted', time=time.time()))
        time.sleep(0.5)
    if STOP:
        raise SystemExit(130)
    expected = 130 if stop_after is not None else 0
    if child.returncode != expected:
        raise RuntimeError(f'Profile failed: expected {expected}, got {child.returncode}; see logs/')


def compare(continuous, resumed):
    """Compare actual complete checkpoints and validation outputs, not just flags."""
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, str(ROOT))
    import recovery
    identities = [read(folder/'identity.json') for folder in (continuous, resumed)]
    equal(*identities, path='identity')
    for folder in (continuous, resumed):
        report = read(folder/'profile_report.json')
        if not report['success'] or report['step'] != 2 or not report['profile_validation']['complete']:
            raise ValueError('Both two-step profiles must complete including validation')
        run_hash = read(folder/'run_control.json')['run_hash']
        if recovery.verify_checkpoint(folder/'checkpoint-2', run_hash) != 2:
            raise ValueError('Unverified final profile checkpoint')
    equal(*[load_file(str(folder/'checkpoint-2/adapter_model.safetensors')) for folder in (continuous, resumed)], path='adapter')
    states = [torch.load(folder/'checkpoint-2/state.pt', map_location='cpu', weights_only=False) for folder in (continuous, resumed)]
    equal(*states, path='optimizer_rng_step')
    # Resource occupancy is observational, not part of scientific replay equality.
    omit = {'seconds', 'phase_seconds', 'peak_allocated_gib', 'peak_reserved_gib', 'whole_gpu_memory'}
    for step in (1, 2):
        records = [read(folder/'steps'/f'step-{step:06d}.json') for folder in (continuous, resumed)]
        equal(*[{k:v for k,v in item.items() if k not in omit} for item in records], path=f'step{step}')
    results = [read(folder/'validation/step-000002.json') for folder in (continuous, resumed)]
    for result in results:
        if not result['complete'] or result['scope'] != 'resource_probe_not_performance':
            raise ValueError('Missing profile validation')
    equal(*[[{k:v for k,v in row.items() if k != 'seconds'} for row in result['records']] for result in results], path='validation')
    identity_hash = hashlib.sha256(json.dumps(identities[0], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return dict(success=True, identity_sha256=identity_hash,
                checks=dict(adapter_exact=True, optimizer_exact=True, rng_exact=True,
                            step_records_exact=True, validation_answers_exact=True),
                excluded_resource_fields=sorted(omit), continuous=str(continuous), resumed=str(resumed),
                time=datetime.now(timezone.utc).isoformat(),
                verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='two-step real-model separate-process GPU replay; not a cross-platform reproducibility claim')


def main():
    """Run four disposable updates, compare, and publish a certificate only on pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--allow-disposable-updates', action='store_true')
    parser.add_argument('--allow-shared-gpu', action='store_true',
                        help='Explicitly permit sharing an occupied GPU; timing is not an isolated benchmark')
    args = parser.parse_args()
    if not args.allow_disposable_updates:
        parser.error('Explicit --allow-disposable-updates required; no full training will be started')
    config = read(args.config)
    if config['profile_steps'] != 2:
        raise ValueError('Exact verifier currently requires profile_steps=2')
    continuous = Path(config['profile_report']).parent
    resumed = continuous.with_name(continuous.name+'_resume_check')
    certificate = Path(config['process_resume_report'])
    if any(path.exists() for path in (continuous, resumed, certificate)):
        raise FileExistsError('Verification output exists; preserve it and choose new configured paths')
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    run_stage(args.config.resolve(), continuous, args.gpu, allow_shared_gpu=args.allow_shared_gpu)
    run_stage(args.config.resolve(), resumed, args.gpu, stop_after=1, allow_shared_gpu=args.allow_shared_gpu)
    run_stage(args.config.resolve(), resumed, args.gpu, resume=True, allow_shared_gpu=args.allow_shared_gpu)
    result = compare(continuous, resumed)
    profile = read(continuous/'profile_report.json')
    validation = profile['profile_validation']
    val_seconds_per_image = validation['generation_seconds']/validation['samples']
    validation_hours = val_seconds_per_image*config['validation_expected_samples']*len(profile['full_validation_schedule'])/3600
    result['resource_profile'] = dict(mean_step_seconds=profile['mean_step_seconds'],
        shared_gpu_opt_in=args.allow_shared_gpu,
        memory_scope='HF trainer fields exclude separate vLLM worker; see whole_gpu_memory',
        whole_gpu_memory=profile['whole_gpu_memory'],
        peak_allocated_gib=profile['peak_allocated_gib'], peak_reserved_gib=profile['peak_reserved_gib'],
        estimated_training_only_hours=profile['estimated_training_only_hours'],
        estimated_full_validation_hours=validation_hours,
        estimated_total_hours=profile['estimated_training_only_hours']+validation_hours,
        limitation='Two hard training steps and eight validation images; not a worst-case memory bound or guaranteed completion time')
    certificate.parent.mkdir(parents=True, exist_ok=True)
    temporary = certificate.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temporary.replace(certificate)
    log('exact_resume_verification_complete', certificate=str(certificate), **result)


if __name__ == '__main__':
    main()
