"""GPU-0-only sequential profile, process-resume verification and matched CE pilot queue."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def read(path):
    """Read persisted run evidence instead of inferring success from exit alone."""
    return json.loads(path.read_text())


def sha(path):
    """Check exact source/config bytes before using a prior verification result."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path,value):
    """Publish queue status atomically for later inspection."""
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


class Queue:
    """Own one sequential GPU workflow and stop cooperatively between completed steps."""
    def __init__(self,args):
        """Bind the workflow to verification, configs and output paths before any launch."""
        self.args=args;self.root=args.root.resolve();self.base=self.root.parent
        self.output=self.root/getattr(args,'execution_name','execution'); self.output.mkdir(exist_ok=True)
        self.lock=(self.output/'queue.lock').open('a+')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.stop=self.output/'STOP_QUEUE.json';self.current=None
        self.env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONHASHSEED='20260917')
        self.python=self.base/'.venv/bin/python'
        self.configs=[self.root/name for name in getattr(args,'config_names',('configs/g2_baseline_pilot.json','configs/ce_pilot.json'))]
        self.frozen={str(p):sha(p) for p in [*self.root.glob('*.py'),*self.root.glob('tools/*.py'),*self.configs]}
        meta=self.output/'LOCKED_INPUTS.json'
        if meta.exists():
            assert read(meta)['sha256']==self.frozen,'Queue code/config changed'
        else:
            atomic(meta,dict(sha256=self.frozen,verification=str(args.verification),verification_sha256=sha(args.verification)))
        assert read(meta)['verification_sha256']==sha(args.verification)
        if self.stop.exists():
            if not args.resume:raise RuntimeError('Queue stop is pending; explicit --resume required')
            self.stop.rename(self.output/f'STOP_ACK_{time.time_ns()}.json')
        signal.signal(signal.SIGINT,self.request_stop);signal.signal(signal.SIGTERM,self.request_stop)

    def event(self,state,**values):
        """Record current phase and a timestamped append-only event."""
        data=dict(time=datetime.now(timezone.utc).isoformat(),state=state,gpu=0,**values)
        atomic(self.output/'STATUS.json',data)
        with (self.output/'events.jsonl').open('a') as f:f.write(json.dumps(data,ensure_ascii=False)+'\n')
        print(json.dumps(data,ensure_ascii=False),flush=True)

    def request_stop(self,*_):
        """Request checkpoint-safe child termination without sending signals to its PID."""
        atomic(self.stop,dict(reason='queue signal or user cooperative request',time=time.time()))
        if self.current is not None and (self.current/'run_control.json').exists():
            atomic(self.current/'STOP_REQUEST.json',dict(reason='pilot queue stop',time=time.time()))

    def check(self):
        """Keep frozen inputs intact and honor a pending queue stop before a new phase."""
        if self.stop.exists():
            self.event('stopped');raise SystemExit(130)
        assert all(sha(Path(p))==h for p,h in self.frozen.items()),'Queue code/config changed'

    def execute(self,label,cmd,run=None,expected=0):
        """Run one child and poll only to relay cooperative stop requests, never kill it."""
        self.check();self.current=run
        logfile=self.output/f'{label}.log'
        self.event('running',phase=label,run=str(run) if run else None,log=str(logfile))
        with logfile.open('a') as stream:
            child=subprocess.Popen([str(self.python),'-u',*map(str,cmd)],cwd=self.base,
                env=self.env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                if self.stop.exists():self.request_stop()
                time.sleep(1)
            code=child.returncode
        self.current=None
        if self.stop.exists():
            self.event('stopped',phase=label,returncode=code);raise SystemExit(130)
        if code!=expected:
            raise RuntimeError(f'{label} exited {code}; see {logfile}')
        self.event('phase_complete',phase=label,returncode=code)

    def trainer(self,config,mode,out,extra=(),expected=0):
        """Skip only complete verified phase reports; otherwise resume explicitly."""
        report=out/('profile_report.json' if mode=='profile' else 'REPORT.json')
        if report.exists() and read(report).get('success'):
            assert read(report)['assessment_ce_alpha']==read(config)['assessment_ce_alpha']
            self.event('already_complete',phase=out.name);return
        cmd=[self.root/'train.py','--config',config,'--output',out,'--mode',mode,'--allow-optimizer-updates',*extra]
        if out.exists():
            if not self.args.resume:
                raise RuntimeError(f'Incomplete output {out}; explicit queue --resume needed')
            cmd.append('--resume')
        self.execute(out.name,cmd,run=out,expected=expected)
        if expected==0:assert read(report)['success'],f'Incomplete {mode} report'

    def run(self):
        """Profiles and resume equality gate both new pilots; no existing model is overwritten."""
        self.check();cert=read(self.args.verification)
        assert cert['success'] and cert['alpha_zero_equal_adapter_and_rollouts'] and cert['exact_disk_resume']
        assert cert['frozen_reference_unchanged'] and cert['source_sft_files_unchanged']
        assert all(sha(Path(p))==h for p,h in cert['identity']['code'].items()),'Verified runtime changed'
        a,b=map(read,self.configs)
        assert a['assessment_ce_alpha']==0 and b['assessment_ce_alpha']==cert['alpha']
        ignored={'assessment_ce_alpha','profile_report'}
        assert {k:v for k,v in a.items() if k not in ignored}=={k:v for k,v in b.items() if k not in ignored}
        profiles=[Path(c['profile_report']).parent for c in (a,b)]
        for cfg,out in zip(self.configs,profiles):self.trainer(cfg,'profile',out)
        restart=self.base/'runs/assessment_ce_process_resume_20260930'
        resume_cert=self.output/'PROCESS_RESUME_VERIFIED.json'
        if not resume_cert.exists():
            if not restart.exists():
                self.trainer(self.configs[1],'profile',restart,extra=('--stop-after-step','1'),expected=130)
            assert read(restart/'LATEST.json')['step'] in (1,2)
            cmd=[self.root/'train.py','--config',self.configs[1],'--output',restart,'--mode','profile','--allow-optimizer-updates','--resume']
            if not (restart/'profile_report.json').exists() or not read(restart/'profile_report.json')['success']:
                self.execute('ce_profile_process_resume',cmd,run=restart)
            self.execute('compare_process_resume',[self.root/'tools/compare_resume.py','--continuous-dir',profiles[1],'--resumed-dir',restart,'--output',resume_cert])
        assert read(resume_cert)['success']
        self.event('all_pretraining_checks_passed',alpha=b['assessment_ce_alpha'])
        runs=[self.base/'runs/g2_assessment_ce_baseline_pilot500_20260930',self.base/'runs/g2_assessment_ce_pilot500_20260930']
        for cfg,out in zip(self.configs,runs):
            self.trainer(cfg,'train',out)
            for step in (0,250,500):
                self.execute(f'{out.name}_metrics_{step}',[self.root/'tools/supplement_validation.py',
                    '--source',out/'validation'/f'step-{step:06d}.json',
                    '--output',out/'validation_metrics'/f'step-{step:06d}'])
        self.event('complete',runs=list(map(str,runs)),alpha=b['assessment_ce_alpha'])


def main():
    """Start only when the user-approved GPU execution flag is explicitly present."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--verification',type=Path,required=True)
    parser.add_argument('--allow-optimizer-updates',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if not args.allow_optimizer_updates:parser.error('Explicit optimizer execution authorization required')
    queue=Queue(args)
    try:queue.run()
    except Exception as error:
        queue.event('failed',error=type(error).__name__,reason=str(error));raise


if __name__=='__main__':
    main()
