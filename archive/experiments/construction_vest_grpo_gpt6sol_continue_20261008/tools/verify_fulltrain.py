"""Measure the approved full-epoch VEST configuration before private API launch."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery import atomic_json, log_event, RunLock
from data_contract import read_config, stage_plan


def verify():
    """Run fresh CPU/GPU/replay gates on GPU 0 without any judge credentials."""
    config_path = ROOT / 'configs/grpo_vest_fulltrain.json'
    config = read_config(config_path, 'grpo')
    plan = stage_plan(config, config['expected_counts']['train'])
    if plan['total_steps'] != 6588 or config['max_steps'] is not None or config['epochs'] != 1:
        raise ValueError('The approved verification scope is one full train epoch')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONHASHSEED=str(config['seed']),
               CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env.pop('OPENAI_API_KEY', None)
    folder = ROOT / 'verification'
    folder.mkdir(exist_ok=True)
    with RunLock(folder / 'runner_lock'):
        try:
            for mode, name, artifact, success in (
                ('preflight', 'preflight', 'PREFLIGHT.json', 'ready'),
                ('profile', 'profile2', 'PROFILE.json', 'complete'),
                ('verify-resume', 'resume', 'RESUME_VERIFICATION.json', 'passed'),
            ):
                destination = folder / name
                existing = destination / artifact
                if existing.exists():
                    if json.loads(existing.read_text()).get('status') != success:
                        raise ValueError('Existing verification did not pass; preserve and inspect it')
                    continue
                command = [sys.executable, '-B', '-u', str(ROOT / 'train.py'), mode,
                           '--config', str(config_path), '--output', str(destination)]
                log_event(ROOT, 'fulltrain_verification_stage', mode=mode, gpu=0, api_calls=0)
                subprocess.run(command, cwd=ROOT, env=env, check=True)
            subprocess.run([sys.executable, '-B', str(ROOT / 'tools/finish_verification.py'),
                            '--resources-only'], cwd=ROOT, env=env, check=True)
        except Exception as exc:
            atomic_json(folder / 'FAILED.json', {'status': 'failed', 'error_type': type(exc).__name__})
            log_event(ROOT, 'fulltrain_verification_failed', error_type=type(exc).__name__)
            raise SystemExit(1) from None


if __name__ == '__main__':
    verify()
