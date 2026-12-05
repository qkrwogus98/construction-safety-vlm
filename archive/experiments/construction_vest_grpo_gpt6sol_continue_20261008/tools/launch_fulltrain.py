"""Privately receive a judge key and launch the approved full-epoch VEST GRPO run."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import getpass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery import RunLock, atomic_json, file_sha256, log_event

TOTAL_STEPS = 6588


def status(phase, **fields):
    """Write timestamped nonsecret launcher progress without exception messages."""
    record = {'status': phase, 'time': datetime.now(timezone(timedelta(hours=9))).isoformat(), **fields}
    atomic_json(ROOT / 'LAUNCH_STATUS.json', record)
    log_event(ROOT, 'fulltrain_launcher_state', **record)


def validate_contract(config, judge_config):
    """Require the approved free-form full epoch, rejecting pilot and choice recipes."""
    expected = {'stage': 'grpo', 'prompts_per_step': 2, 'epochs': 1, 'max_steps': None,
                'num_generations': 4, 'iou_reward_enabled': False,
                'validation_scope': 'full', 'validation_expected_samples': 1647,
                'evaluate_at_start': True, 'evaluate_at_end': True,
                'original_paper_reproduction': False, 'adaptation_acknowledged': True}
    for name, value in expected.items():
        if name not in config or config[name] != value:
            raise ValueError(f'Unapproved full-epoch contract: {name}')
    if config.get('expected_counts') != {'train': 13176, 'validation': 1647, 'test': 1647}:
        raise ValueError('The frozen dataset split counts must be unchanged')
    if config.get('run_purpose') == 'coordinate_signal_pilot' or config.get('task') == 'bbox_choice_grpo':
        raise ValueError('This launcher does not run a bounded or bbox-choice pilot')
    if config.get('max_new_tokens') != 1024 or config.get('coordinate_contract') != 'normalized_1000_xyxy':
        raise ValueError('The existing free-form VEST answer contract must be unchanged')
    initial = config.get('initial_adapter_path')
    if not isinstance(initial, str) or not initial or config.get('reference_adapter_path') != initial:
        raise ValueError('Policy and fixed reference must both initialize from the completed SFT adapter')
    if 'vest_sft_fulltrain_1epoch_20261005/final_adapter' not in initial:
        raise ValueError('Use the completed SFT endpoint, not either GRPO pilot adapter')
    if judge_config.get('model') != 'gpt-6-sol' or judge_config.get('api_key_env') != 'OPENAI_API_KEY':
        raise ValueError('The approved GPT-6 Sol judge and private key environment are required')
    if judge_config.get('transport_retries') != 0:
        raise ValueError('Automatic paid API retries must remain disabled')
    total = config['epochs'] * math.ceil(config['expected_counts']['train'] / config['prompts_per_step'])
    if total != TOTAL_STEPS:
        raise ValueError('The approved full epoch must contain exactly 6588 optimizer updates')
    return total


def child_environment(config, inherited=None):
    """Expose physical GPU 0 and deterministic settings without mutating the parent env."""
    return dict(os.environ if inherited is None else inherited, CUDA_VISIBLE_DEVICES='0',
                PYTHONHASHSEED=str(config['seed']), CUBLAS_WORKSPACE_CONFIG=':4096:8',
                TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')


def commands(config_path, config, resume=False):
    """Build secret-free argv while retaining every existing training verification gate."""
    verification = ROOT / 'verification'
    common = [sys.executable, '-B', '-u']
    judge = common + [str(ROOT / 'judge_benchmark.py'), '--config', str(config_path),
                     '--resource-profile', str(verification / 'profile2/PROFILE.json'),
                     '--output', str(verification / 'judge'), '--live', '--rubric']
    finish = common + [str(ROOT / 'tools/finish_verification.py')]
    train = common + [str(ROOT / 'train.py'), 'train', '--config', str(config_path),
                     '--output', config['output_dir'],
                     '--profile', str(verification / 'profile2/PROFILE.json'),
                     '--resume-verification', str(verification / 'resume/RESUME_VERIFICATION.json'),
                     '--judge-profile', str(verification / 'judge/JUDGE_PROFILE.json'),
                     '--accept-adaptation', '--live-judge']
    if resume:
        train.append('--resume')
    return judge, finish, train


def run_logged(command, env, name):
    """Run a child with memory-only credentials and append its output to a stage log."""
    folder = ROOT / 'logs'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open('a') as log:
        result = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Child stage failed: {name}; exit code {result.returncode}')


def wait_for_resources(timeout_seconds=7200):
    """Wait a bounded time for hash-pinned matching GPU and exact-resume evidence."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('Resource timeout must be finite and positive')
    verification = ROOT / 'verification'
    ready_path = verification / 'RESOURCE_READY.json'
    started = time.monotonic()
    next_update = started + 60
    while True:
        if ready_path.exists():
            ready = json.loads(ready_path.read_text())
            if ready.get('status') != 'passed' or not ready.get('identity_key'):
                raise ValueError('Resource readiness did not pass')
            expected = {'profile2/PROFILE.json': 'complete', 'resume/RESUME_VERIFICATION.json': 'passed'}
            for name, wanted_status in expected.items():
                path = verification / name
                if ready.get('gates_sha256', {}).get(name) != file_sha256(path):
                    raise ValueError('Resource evidence hash changed')
                result = json.loads(path.read_text())
                if (result.get('status') != wanted_status or result.get('full_settings') is not True
                        or result.get('identity_key') != ready['identity_key']):
                    raise ValueError('Resource evidence does not match one complete run identity')
                if name.startswith('profile2/') and result.get('sampled_tokens_repeat_exact') is not True:
                    raise ValueError('Resource profile did not reproduce sampled tokens exactly')
            return ready
        if (verification / 'FAILED.json').exists():
            raise RuntimeError('GPU/replay verification failed')
        now = time.monotonic()
        if now - started >= timeout_seconds:
            raise TimeoutError('GPU/replay readiness deadline exceeded')
        if now >= next_update:
            status('waiting_for_resource_verification', training_started=False,
                   elapsed_seconds=round(now - started), timeout_seconds=timeout_seconds)
            next_update = now + 60
        time.sleep(min(5, timeout_seconds - (now - started)))


def validate_judge_profile(expected_identity):
    """Require matching live Sol rubric evidence before the paid training process starts."""
    profile = json.loads((ROOT / 'verification/judge/JUDGE_PROFILE.json').read_text())
    expected = {'status': 'complete', 'identity_key': expected_identity, 'live_api_measured': True,
                'rubric_status': 'passed', 'model_requested': 'gpt-6-sol', 'model_returned': 'gpt-6-sol'}
    if any(profile.get(key) != value for key, value in expected.items()):
        raise ValueError('The full-epoch judge audit must match the verified GPT-6 Sol identity')
    return profile


def existing_run(config, resume):
    """Prevent duplicate fresh launches and return true for a verified completed run."""
    output = Path(config['output_dir'])
    identity_path = output / 'IDENTITY.json'
    state_path = output / 'STATUS.json'
    if not identity_path.exists():
        if resume:
            raise ValueError('Cannot resume a run that has not initialized')
        return False
    identity = json.loads(identity_path.read_text())
    if identity.get('config') != config:
        raise ValueError('Existing training config differs; do not reuse this output directory')
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get('status') == 'complete':
        if state.get('step') != TOTAL_STEPS or not (output / 'final_adapter').is_dir():
            raise ValueError('Completed run lacks its full-epoch step or final adapter')
        status('complete', training_started=True, completed_step=TOTAL_STEPS, already_complete=True)
        return True
    if not resume:
        raise ValueError('An initialized run requires explicit --resume')
    return False


def launch(resume=False, resource_timeout_seconds=7200):
    """Receive a private key before resource checks, then run one complete train epoch."""
    config_path = ROOT / 'configs/grpo_vest_fulltrain.json'
    config = json.loads(config_path.read_text())
    judge_config = json.loads(Path(config['judge_config']).read_text())
    total = validate_contract(config, judge_config)
    if existing_run(config, resume):
        return
    env = child_environment(config)
    variable = judge_config['api_key_env']
    status('awaiting_private_key', training_started=False, model='gpt-6-sol', physical_gpu=0,
           total_steps=total, train_images=13176, resume=resume)
    try:
        key = env.get(variable)
        if not key:
            if not sys.stdin.isatty():
                raise RuntimeError('API key input requires a private terminal or an existing key environment')
            # Fail instead of letting getpass fall back to visible terminal input.
            with warnings.catch_warnings():
                warnings.simplefilter('error', getpass.GetPassWarning)
                key = getpass.getpass('OPENAI_API_KEY (hidden; memory only): ').strip()
        if not key:
            raise RuntimeError('No API key was provided')
        env[variable] = key
        del key
        status('waiting_for_resource_verification', training_started=False, total_steps=total,
               timeout_seconds=resource_timeout_seconds)
        print('Key accepted in memory. Waiting for GPU 0 and exact-resume verification.', flush=True)
        ready = wait_for_resources(resource_timeout_seconds)
        judge_command, finish_command, train_command = commands(config_path, config, resume)
        status('judge_verification', training_started=False, model='gpt-6-sol', identity_key=ready['identity_key'])
        # Re-running this immutable benchmark validates all cached request hashes.
        # Completed requests are reused; only previously missing requests can call
        # the service. A mismatched identity fails before making training updates.
        run_logged(judge_command, env, 'fulltrain_judge_verification.log')
        validate_judge_profile(ready['identity_key'])
        gate_env = {name: value for name, value in env.items() if name != variable}
        run_logged(finish_command, gate_env, 'fulltrain_launch_gate.log')
        status('training_process_running', training_started=True, total_steps=total,
               physical_gpu=0, resume=resume, identity_key=ready['identity_key'],
               note='The process includes initial and periodic full validation.')
        run_logged(train_command, env, 'fulltrain_train.log')
        state = json.loads((Path(config['output_dir']) / 'STATUS.json').read_text())
        if state.get('status') == 'complete' and state.get('step') != total:
            raise ValueError('Training exited complete before all 6588 updates finished')
        if state.get('status') not in ('complete', 'interrupted'):
            raise RuntimeError('Training child exited without a complete or saved-interruption status')
        status(state['status'], training_started=True, completed_step=state.get('step'),
               total_steps=total, physical_gpu=0)
        print('Full-epoch GRPO ended with status:', state['status'], flush=True)
    finally:
        env.pop(variable, None)


def main():
    """Lock one launcher and record only sanitized failure types, never API key values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resource-timeout-seconds', type=float, default=7200)
    args = parser.parse_args()
    with RunLock(ROOT / 'fulltrain_launcher_lock'):
        try:
            launch(args.resume, args.resource_timeout_seconds)
        except Exception as exc:
            status('failed', error_type=type(exc).__name__)
            print('Launcher stopped; inspect stage logs. Error type:', type(exc).__name__, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main()
