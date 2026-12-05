"""Verify the finite objective on GPU 1, then continue the saved training state."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import hashlib

BASE = Path('/mnt/nvme0ssd/vlm_con_2')
ROOT = BASE / 'construction_g2_assessment_ce_continuation_20261003'
CONFIG = ROOT / 'configs/ce_continuation_3epoch_1024.json'
PARENT = BASE / 'runs/g2_assessment_ce_3epoch_1024_20260930'
OUTPUT = BASE / 'runs/g2_ce_finite_continuation_20261003'
FIXTURE = BASE / 'runs/g2_ce_finite_resume_fixture_20261003'
VERIFY = ROOT / 'verification'
PYTHON = BASE / '.venv/bin/python'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='1', PYTHONHASHSEED='20260917')


def event(state, **values):
    """Publish current phase and an append-only timeline with UTC timestamps."""
    record = dict(time=datetime.now(timezone.utc).isoformat(), state=state, gpu=1,
                  run=str(OUTPUT), **values)
    target = ROOT / 'STATUS.json'
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2) + '\n')
    tmp.replace(target)
    with (ROOT / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


def phase(label, command, expected=0):
    """Run one isolated verification; never continue after an unexpected exit."""
    event('verifying', phase=label)
    with (ROOT / 'logs' / f'{label}.log').open('a') as stream:
        result = subprocess.run(list(map(str, command)), cwd=BASE, env=ENV,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode != expected:
        raise RuntimeError(f'{label} exited {result.returncode}, expected {expected}')
    event('verification_phase_complete', phase=label)


def train_command(output, stop=None):
    """Use the unchanged optimizer/configuration and explicit new identity."""
    command = [PYTHON, '-u', ROOT / 'train.py', '--config', CONFIG, '--output', output,
               '--mode', 'train', '--resume', '--allow-optimizer-updates']
    if stop is not None:
        command += ['--stop-after-step', str(stop)]
    return command


def equal_tree(first, second):
    """Compare optimizer and all RNG state values across separate OS processes."""
    import torch
    import numpy as np
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first, second)
    if isinstance(first, np.ndarray):
        return isinstance(second, np.ndarray) and np.array_equal(first, second)
    if isinstance(first, dict):
        return isinstance(second, dict) and first.keys() == second.keys() and all(equal_tree(first[k], second[k]) for k in first)
    if isinstance(first, (list, tuple)):
        return type(first) == type(second) and len(first) == len(second) and all(equal_tree(a, b) for a, b in zip(first, second))
    return first == second


def verify_resume():
    """Require matching LoRA weights, optimizer, RNG, answers, rewards and losses."""
    import torch
    a = FIXTURE / 'checkpoint-7202'
    b = OUTPUT / 'checkpoint-7202'
    hashes = [hashlib.sha256((p / 'adapter_model.safetensors').read_bytes()).hexdigest() for p in (a, b)]
    if hashes[0] != hashes[1]:
        raise AssertionError('Separate-process resume changed LoRA bytes')
    states = [torch.load(p / 'state.pt', map_location='cpu', weights_only=False) for p in (a, b)]
    if not equal_tree(states[0], states[1]):
        raise AssertionError('Separate-process resume changed optimizer/RNG')
    for step in (7201, 7202):
        reports = [json.loads((p / 'steps' / f'step-{step:06d}.json').read_text()) for p in (FIXTURE, OUTPUT)]
        for key in ('mean_loss', 'gradient_norm', 'rl_loss', 'ce_loss', 'total_loss', 'records', 'batch_normalization'):
            if reports[0][key] != reports[1][key]:
                raise AssertionError(f'Resume mismatch: step {step}, {key}')
    result = dict(time=datetime.now(timezone.utc).isoformat(), success=True,
                  adapter_sha256=hashes[0], separate_os_processes=True,
                  optimizer_and_rng_values_equal=True, steps=[7201, 7202],
                  generated_answers_rewards_and_gradients_equal=True)
    (VERIFY / 'GPU_RESUME_VERIFIED.json').write_text(json.dumps(result, indent=2) + '\n')
    event('resume_equivalence_passed', **{k: v for k, v in result.items() if k != 'time'})


def main():
    """Run bounded probes then leave the training subprocess in tmux on GPU 1."""
    (ROOT / 'logs').mkdir(exist_ok=True)
    if OUTPUT.exists() or FIXTURE.exists():
        raise FileExistsError('Existing output: inspect status before repeating the launcher')
    phase('cpu_tests', [PYTHON, '-m', 'unittest', 'discover', '-s', ROOT / 'tests', '-p', 'test_*.py', '-v'])
    phase('trained_problem_batch_probe', [PYTHON, '-u', ROOT / 'tools/verify_trained_window.py', '--config', CONFIG,
          '--output', BASE / 'runs/g2_ce_finite_trained_probe_20261003'])
    phase('resource_profile', [PYTHON, '-u', ROOT / 'train.py', '--config', CONFIG,
          '--output', BASE / 'runs/g2_ce_finite_profile_20261003', '--mode', 'profile', '--allow-optimizer-updates'])
    phase('prepare_continuation', [PYTHON, ROOT / 'tools/prepare_continuation.py', '--config', CONFIG,
          '--parent', PARENT, '--output', OUTPUT])
    shutil.copytree(OUTPUT, FIXTURE)
    phase('uninterrupted_two_steps', train_command(FIXTURE, 7202), expected=130)
    phase('interrupted_first_step', train_command(OUTPUT, 7201), expected=130)
    phase('resumed_second_step', train_command(OUTPUT, 7202), expected=130)
    verify_resume()
    event('running', phase='train', resume_step=7202, known_failure_step=7397)
    with (ROOT / 'logs/train.log').open('a') as stream:
        child = subprocess.Popen(list(map(str, train_command(OUTPUT))), cwd=BASE, env=ENV,
                                 stdout=stream, stderr=subprocess.STDOUT)
        event('running', phase='train', resume_step=7202, pid=child.pid, known_failure_step=7397)
        passed = False
        while child.poll() is None:
            gate = OUTPUT / 'steps/step-007397.json'
            if not passed and gate.exists():
                record = json.loads(gate.read_text())
                result = dict(time=datetime.now(timezone.utc).isoformat(), success=True, step=7397,
                              mean_loss=record['mean_loss'], gradient_norm=record['gradient_norm'],
                              checkpoint_before_step='checkpoint-7396',
                              reference_gaps=[{k: r.get(k) for k in ('reference_log_gap_min', 'reference_log_gap_max',
                                  'reference_abs_log_gap_gt20_tokens', 'kl', 'fp64_overflow_fallback')}
                                  for image in record['records'] for r in image['responses']])
                (VERIFY / 'KNOWN_FAILURE_STEP_PASSED.json').write_text(json.dumps(result, indent=2) + '\n')
                event('running', phase='train', pid=child.pid, known_failure_step_passed=7397)
                passed = True
            time.sleep(15)
        if child.returncode:
            event('stopped' if child.returncode == 130 else 'failed', phase='train', returncode=child.returncode)
            return child.returncode
    event('complete', step=19764)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        event('failed', error=type(error).__name__, reason=str(error))
        raise
