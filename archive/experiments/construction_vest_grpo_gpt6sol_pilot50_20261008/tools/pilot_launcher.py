"""Receive a private API key, validate GPT-6 Sol, then run only the 50-step pilot."""
import argparse
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery import atomic_json, log_event, RunLock


def status(phase, **fields):
    """Publish timestamped nonsecret progress for the user and monitor."""
    atomic_json(ROOT / 'LAUNCH_STATUS.json', {'status': phase, **fields})
    log_event(ROOT, 'pilot_launcher_state', status=phase, **fields)


def run_logged(command, env, name):
    """Log child output while credentials travel only in process memory."""
    with (ROOT / 'logs' / name).open('a') as log:
        result = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{name} failed with exit code {result.returncode}; inspect its log')


def launch(resume=False):
    """Enforce separate Sol identity and stop if any readiness check fails."""
    config_path = ROOT / 'configs/pilot50.json'
    config = json.loads(config_path.read_text())
    judge_config = json.loads(Path(config['judge_config']).read_text())
    if (config['max_steps'] != 50 or config['prompts_per_step'] != 2
            or config['run_purpose'] != 'coordinate_signal_pilot'
            or judge_config['model'] != 'gpt-6-sol'):
        raise ValueError('Only the approved GPT-6 Sol 50-step pilot is supported')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', PYTHONHASHSEED=str(config['seed']),
               CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false')
    variable = judge_config['api_key_env']
    status('awaiting_private_key', training_started=False, model='gpt-6-sol')
    key = env.get(variable)
    if not key:
        if not sys.stdin.isatty():
            raise RuntimeError('A private terminal is required for API key input')
        key = getpass.getpass('OPENAI_API_KEY (hidden; memory only): ').strip()
    if not key:
        raise RuntimeError('No API key entered')
    env[variable] = key
    del key
    try:
        status('waiting_for_resource_verification', training_started=False)
        print('Key accepted in memory. Waiting for GPU/replay checks.', flush=True)
        v = ROOT / 'verification'
        while not (v / 'RESOURCE_READY.json').exists():
            if (v / 'FAILED.json').exists():
                raise RuntimeError('GPU/replay verification failed')
            time.sleep(5)
        if json.loads((v / 'RESOURCE_READY.json').read_text())['status'] != 'passed':
            raise RuntimeError('GPU/replay verification did not pass')
        status('judge_verification', training_started=False, model='gpt-6-sol')
        run_logged([sys.executable, '-B', '-u', str(ROOT / 'judge_benchmark.py'),
                    '--config', str(config_path), '--resource-profile', str(v / 'profile2/PROFILE.json'),
                    '--output', str(v / 'judge'), '--live', '--rubric'], env, 'judge_verification.log')
        run_logged([sys.executable, '-B', '-u', str(ROOT / 'tools/finish_verification.py')],
                   env, 'launch_gate.log')
        command = [sys.executable, '-B', '-u', str(ROOT / 'train.py'), 'train',
                   '--config', str(config_path), '--output', config['output_dir'],
                   '--profile', str(v / 'profile2/PROFILE.json'),
                   '--resume-verification', str(v / 'resume/RESUME_VERIFICATION.json'),
                   '--judge-profile', str(v / 'judge/JUDGE_PROFILE.json'),
                   '--accept-adaptation', '--live-judge']
        if resume:
            command.append('--resume')
        status('launching_training', training_started=False, max_steps=50, resume=resume)
        run_logged(command, env, 'train.log')
        state = json.loads((Path(config['output_dir']) / 'STATUS.json').read_text())
        if state['status'] == 'complete' and state['step'] == 50:
            run_logged([sys.executable, '-B', str(ROOT / 'tools/summarize_pilot.py')], env, 'summary.log')
        status(state['status'], training_started=True, completed_step=state.get('step'))
        print('Pilot ended with status:', state['status'], flush=True)
    finally:
        env.pop(variable, None)


def main():
    """Prevent duplicate launchers and record only a sanitized failure type."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with RunLock(ROOT / 'launcher_lock'):
        try:
            launch(args.resume)
        except Exception as exc:
            status('failed', error_type=type(exc).__name__)
            print('Launcher stopped; inspect stage logs. Error type:', type(exc).__name__, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main()
