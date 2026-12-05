"""Server-tmux orchestration: successful profile -> real resume verification -> LoRA train."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from common import log,sha,write_json


def main():
    """Fail closed on profile/resume/audit errors; never start the full-weight candidate."""
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);args=p.parse_args()
    root=Path(args.root).resolve();reports=root/'reports';code=root/'sft'
    config=root/'configs/experiment_a_lora_bert.json'
    cfg=json.loads(config.read_text());config_sha=sha(config)
    if cfg['training_mode']!='llm_lora':
        raise ValueError('This launcher is only authorized for the LoRA run')
    full=root/'runs/profile_lora_811_bert';partial=root/'runs/profile_lora_811_bert_resumed'
    train=root/'runs/sft_lora_811_bert_seed20260917'
    state_path=reports/'lora_training_launch_state.json'

    def state(stage,**extra):
        """Persist human-readable phase and timestamps without recording credentials."""
        write_json(state_path,dict(stage=stage,time_unix=time.time(),config=str(config),config_sha256=config_sha,**extra))
        log('lora_pipeline',stage=stage,**extra)

    try:
        state('waiting_for_profile')
        started=time.monotonic()
        while not (full/'profile_report.json').exists():
            if time.monotonic()-started>1800:
                raise TimeoutError('Profile did not finish within 30 minutes')
            if subprocess.run(['tmux','has-session','-t','vlm-lora-profile-bert'],capture_output=True).returncode:
                raise RuntimeError('Profile session ended without a successful report')
            time.sleep(5)
        profile=json.loads((full/'profile_report.json').read_text())
        if not profile['success'] or not profile['reached_training_horizon'] or profile['fixture_only']:
            raise ValueError('Real-data profile failed')
        if profile['identity']['config']!=cfg:
            raise ValueError('Profile and full-run configurations differ')
        if profile['peak_reserved_gib']>85:
            raise ValueError('Insufficient memory headroom; inspect before starting')
        state('checking_resume',profile=str(full/'profile_report.json'))
        subprocess.run([sys.executable,str(code/'verify_monitor_resume.py'),'--config',str(config),
                        '--full-run',str(full),'--resumed-run',str(partial),
                        '--report',str(reports/'resume_lora_811_bert.json')],check=True,timeout=1500)
        if not json.loads((reports/'resume_lora_811_bert.json').read_text())['success']:
            raise ValueError('Resume did not reproduce the uninterrupted run')
        state('waiting_for_complete_token_audit')
        audit=Path(cfg['token_audit_path']);started=time.monotonic()
        while not audit.exists():
            if time.monotonic()-started>1800:
                raise TimeoutError('Complete token audit not available')
            if subprocess.run(['tmux','has-session','-t','vlm-token-audit-811'],capture_output=True).returncode:
                raise RuntimeError('Token audit session ended without a report')
            time.sleep(5)
        if not json.loads(audit.read_text())['success'] or sha(config)!=config_sha:
            raise ValueError('Token audit failed or launch config changed')
        if train.exists():
            raise ValueError('Training output already exists; do not overwrite or restart implicitly')
        command=[sys.executable,str(code/'train.py'),'--config',str(config),'--mode','train',
                 '--profile-report',str(full/'profile_report.json'),'--output',str(train)]
        with (reports/'train_lora_811_bert.log').open('w') as stream:
            process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
            state('training',pid=process.pid,output=str(train),log=str(reports/'train_lora_811_bert.log'))
            code_result=process.wait()
        if code_result:
            raise RuntimeError(f'Training process exited with {code_result}; inspect its log')
        report=json.loads((train/'training_report.json').read_text())
        state('completed' if report['reached_training_horizon'] else 'stopped_safely',
              output=str(train),step=report['optimizer_steps'],report=str(train/'training_report.json'))
    except BaseException as exc:
        state('failed',error=type(exc).__name__+': '+str(exc))
        raise


if __name__=='__main__':
    main()
