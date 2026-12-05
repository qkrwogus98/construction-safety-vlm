"""Run only the approved 50-step pilot, keeping the judge credential in memory."""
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
from recovery import atomic_json, log_event


def main():
    """Wait for real GPU/replay gates, then launch live rewards without key persistence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config_path = ROOT / 'configs/pilot50.json'
    config = json.loads(config_path.read_text())
    if config['max_steps'] != 50 or config['prompts_per_step'] != 2:
        raise ValueError('Only the approved 100-image/50-update pilot is executable')
    if config['run_purpose'] != 'coordinate_signal_pilot':
        raise ValueError('This launcher cannot run the full study')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', PYTHONHASHSEED=str(config['seed']),
               CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false')
    variable = json.loads(Path(config['judge_config']).read_text())['api_key_env']
    atomic_json(ROOT / 'LAUNCH_STATUS.json', {'status':'awaiting_private_key','training_started':False})
    key = env.get(variable) or getpass.getpass('OPENAI_API_KEY (hidden; memory only): ').strip()
    if not key:
        raise SystemExit('No key entered; training was not started')
    env[variable] = key
    del key
    atomic_json(ROOT / 'LAUNCH_STATUS.json', {'status':'waiting_for_verification','training_started':False})
    print('Key accepted in memory. Waiting for resource/replay verification.', flush=True)
    while not (ROOT / 'verification/READY.json').exists():
        if (ROOT / 'verification/FAILED.json').exists():
            atomic_json(ROOT / 'LAUNCH_STATUS.json', {'status':'verification_failed','training_started':False})
            raise SystemExit('Verification failed; training was not started')
        time.sleep(5)
    ready = json.loads((ROOT / 'verification/READY.json').read_text())
    if ready['status'] != 'passed':
        raise SystemExit('Verification did not pass')
    v = ROOT / 'verification'
    command = [sys.executable,'-B','-u',str(ROOT/'train.py'),'train',
        '--config',str(config_path),'--output',config['output_dir'],
        '--profile',str(v/'profile2/PROFILE.json'),
        '--resume-verification',str(v/'resume/RESUME_VERIFICATION.json'),
        '--judge-profile',str(v/'judge/JUDGE_PROFILE.json'),'--accept-adaptation','--live-judge']
    if args.resume:
        command.append('--resume')
    log_event(ROOT, 'pilot_launch_requested', max_steps=50, images=100, gpu=1,
              api_key_persisted=False, full_validation=False, resume=args.resume)
    atomic_json(ROOT / 'LAUNCH_STATUS.json', {'status':'training','training_started':True,'max_steps':50})
    with (ROOT/'logs/train.log').open('a') as log:
        result = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    env.pop(variable, None)
    atomic_json(ROOT / 'LAUNCH_STATUS.json', {'status':'finished' if result.returncode==0 else 'failed',
                'exit_code':result.returncode,'training_started':True})
    if result.returncode == 0:
        subprocess.run([sys.executable,'-B',str(ROOT/'tools/summarize_pilot.py')], check=True)
    print('Pilot process finished with exit code', result.returncode, flush=True)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
