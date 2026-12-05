"""Run the authorized GRPO test evaluation on GPU 0 after resource and parity checks."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from common import atomic_json, event, sha256

ROOT = Path(__file__).resolve().parent


def run_stage(mode, config, adapter, output, env, profile=None):
    """Run one measured phase and preserve its stdout, failure, and exact resume cache."""
    command = [sys.executable, '-B', '-u', str(ROOT/'evaluate_sft.py'), mode,
               '--config', str(config), '--adapter', adapter, '--output', str(output)]
    if profile is not None:
        command.extend(['--profile', str(profile)])
    if mode != 'preflight' and (output/'IDENTITY.json').exists():
        command.append('--resume')
    event(ROOT/'events.jsonl', 'stage_started', mode=mode, output=str(output), physical_gpu=0)
    atomic_json(ROOT/'LAUNCH_STATUS.json', {'status':'running', 'phase':mode, 'physical_gpu':0})
    with (ROOT/'logs'/f'{mode}.log').open('a') as stream:
        result = subprocess.run(command, env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{mode} failed; inspect logs/{mode}.log')


def main():
    """Lock the run and execute CPU preflight, GPU profile, then the complete frozen test split."""
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'.launch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = ROOT/'eval_config.json'
        config = json.loads(config_path.read_text())
        output = Path(config['evaluation_output_dir'])
        if (output/'test/REPORT.json').exists():
            raise FileExistsError('Completed test report already exists; refusing a duplicate evaluation')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONHASHSEED=str(config['seed']),
                   CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        env.pop('OPENAI_API_KEY', None)
        event(ROOT/'events.jsonl', 'launch_started', split='test', expected_count=1647,
              selected_step=config['selected_step'], physical_gpu=0, config_sha256=sha256(config_path))
        try:
            run_stage('preflight', config_path, config['selected_checkpoint'], output/'preflight', env)
            run_stage('profile', config_path, config['selected_checkpoint'], output/'profile', env)
            run_stage('full', config_path, config['selected_checkpoint'], output/'test', env,
                      output/'profile/PROFILE.json')
            report_path = output/'test/REPORT.json'
            if not report_path.exists():
                atomic_json(ROOT/'LAUNCH_STATUS.json', {'status':'interrupted', 'phase':'full'})
                return
            report = json.loads(report_path.read_text())
            if report['status'] != 'complete' or report['count'] != 1647 or report['split'] != 'test':
                raise ValueError('Full test report is incomplete')
            result = {'status':'complete', 'count':1647, 'report':str(report_path),
                      'assessment_accuracy':report['assessment_accuracy'], 'macro_f1':report['macro_f1']}
            atomic_json(ROOT/'LAUNCH_STATUS.json', result)
            event(ROOT/'events.jsonl', 'launch_completed', **result)
        except Exception as exc:
            atomic_json(ROOT/'LAUNCH_STATUS.json', {'status':'failed', 'error_type':type(exc).__name__,
                                                   'reason':str(exc)})
            event(ROOT/'events.jsonl', 'launch_failed', error_type=type(exc).__name__, reason=str(exc))
            raise


if __name__ == '__main__':
    main()
