"""Profile, verify and launch G2 epoch 2 beside the explicitly authorized G3 on GPU 1."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))
from best_checkpoint import atomic, log

PYTHON = ROOT/'.venv/bin/python'
CONFIG = EXP/'config_g2_2epoch.json'
TRAIN = ROOT/'runs/grpo_situation_g2_2epoch_20260928'
CONTINUOUS = ROOT/'runs/profile_g2_epoch2_continuous_20260928'
RESUMED = ROOT/'runs/profile_g2_epoch2_resumed_20260928'
VERIFY = EXP/'verification'
PEER = ROOT/'runs/grpo_situation_g3_adaptive_1epoch_20260925'
STATUS = EXP/'STATUS.json'
CURRENT_CHILD = None
STOP_REQUESTED = False


def gpu_state():
    """Measure the selected device only and enumerate processes before shared admission."""
    def query(fields, kind):
        return subprocess.check_output(['nvidia-smi','-i','1',f'--query-{kind}={fields}',
                    '--format=csv,noheader,nounits'], text=True, timeout=15).strip()
    used,total=map(int, query('memory.used,memory.total','gpu').split(','))
    pids=[int(v) for v in query('pid','compute-apps').splitlines() if v.strip()]
    return dict(used_mib=used,total_mib=total,pids=pids,measured_at=time.time())


def command_line(pid):
    """Read argv from procfs so a recycled PID cannot masquerade as the approved peer."""
    try:return (Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\0')
    except FileNotFoundError:return []


def admit():
    """Allow the existing G3 and its metric worker only, with measured peak plus headroom."""
    state=gpu_state()
    for pid in state['pids']:
        argv=command_line(pid)
        peer_train=str(PEER) in argv and any(p.endswith('/train.py') for p in argv)
        peer_metrics=any(p.endswith('/score_saved.py') for p in argv) and any(str(PEER) in p for p in argv)
        if not (peer_train or peer_metrics):
            raise ValueError(f'Unexpected GPU 1 process {pid}; refusing duplicate or unknown shared job')
    config=json.loads(CONFIG.read_text())
    parent=json.loads((Path(config['source_run'])/'REPORT.json').read_text())
    required=parent['peak_reserved_gib']+6
    if (state['total_mib']-state['used_mib'])/1024 < required:
        raise ValueError(f'GPU 1 needs at least {required:.2f} GiB free including margin')
    log('shared_gpu_admitted',**state,required_free_gib=required)
    return state


def request_stop(signum, _frame):
    """Stop only our new child gracefully; never signal the G3 trainer."""
    global STOP_REQUESTED
    STOP_REQUESTED=True
    if CURRENT_CHILD is not None and CURRENT_CHILD.poll() is None:
        CURRENT_CHILD.send_signal(signal.SIGTERM)


def run_child(command, label, expected_codes=(0,), gpu=True):
    """Persist logs/resources and propagate failures instead of silently proceeding to training."""
    global CURRENT_CHILD
    if STOP_REQUESTED:raise SystemExit(130)
    initial=admit() if gpu else None
    VERIFY.mkdir(parents=True,exist_ok=True)
    (EXP/'logs').mkdir(exist_ok=True)
    stamp=time.strftime('%Y%m%dT%H%M%S')
    log_path=EXP/'logs'/f'{label}_{stamp}.log'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',PYTHONHASHSEED='20260917')
    receipt=dict(stage=label,status='starting',wrapper_pid=os.getpid(),gpu=1,command=command,
                 log=str(log_path),started_at=time.time(),initial_gpu=initial,peak_used_mib=0)
    atomic(STATUS,receipt)
    with log_path.open('a') as stream, (EXP/'logs'/f'{label}_{stamp}_resources.jsonl').open('a') as resource:
        CURRENT_CHILD=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        receipt.update(status='running',child_pid=CURRENT_CHILD.pid);atomic(STATUS,receipt)
        log('continuation_child_started',**receipt)
        while CURRENT_CHILD.poll() is None:
            if gpu:
                state=gpu_state();resource.write(json.dumps(state)+'\n');resource.flush()
                receipt['peak_used_mib']=max(receipt['peak_used_mib'],state['used_mib'])
                if state['used_mib'] > .92*state['total_mib'] and not receipt.get('memory_stop_requested'):
                    receipt['memory_stop_requested']=True
                    CURRENT_CHILD.send_signal(signal.SIGTERM)
                    log('continuation_memory_stop_requested',**state)
                atomic(STATUS,receipt)
            try:CURRENT_CHILD.wait(timeout=5)
            except subprocess.TimeoutExpired:pass
        code=CURRENT_CHILD.returncode
        receipt.update(status='completed' if code==0 else ('stopped' if code==130 else 'failed'),
                       exit_code=code,ended_at=time.time())
        atomic(STATUS,receipt)
        atomic(VERIFY/f'{label}_PROCESS.json',receipt)
        log('continuation_child_finished',**receipt)
    if STOP_REQUESTED:raise SystemExit(130)
    if receipt.get('memory_stop_requested') or code not in expected_codes:
        raise RuntimeError(f'{label} failed/stopped; see {log_path}')
    CURRENT_CHILD=None


def trainer(mode, output, *extras):
    """Use a single frozen config for every GPU verification and production continuation."""
    return [str(PYTHON),'-u',str(EXP/'train.py'),'--config',str(CONFIG),
            '--output',str(output),'--mode',mode,*extras]


def main():
    """Hold the output lock across preparation and training; permit explicit production resume."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    with Path(str(TRAIN)+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.resume:
            if not TRAIN.exists():raise ValueError('Cannot resume a missing continuation output')
        else:
            if TRAIN.exists():raise FileExistsError('Continuation exists; use --resume')
            preflight=ROOT/'runs/preflight_g2_epoch2_20260928'
            if preflight.exists():
                from train import build_identity
                identity,_,_=build_identity(json.loads(CONFIG.read_text()))
                if json.loads((preflight/'IDENTITY.json').read_text()) != identity:
                    raise ValueError('Existing preflight is stale')
                log('preflight_reused',output=str(preflight))
            else:
                run_child(trainer('preflight',preflight),'preflight',gpu=False)
            run_child(trainer('profile',CONTINUOUS),'profile_continuous')
            run_child(trainer('profile',RESUMED,'--stop-after-step','6589'),'profile_interrupted',(130,))
            run_child(trainer('profile',RESUMED,'--resume'),'profile_resumed')
            run_child([str(PYTHON),str(EXP/'tools/compare_resume.py'),str(CONTINUOUS),str(RESUMED),
                       '--output',str(VERIFY/'RESUME.json')],'compare_resume',gpu=False)
        if not args.prepare_only:
            run_child(trainer('train',TRAIN,*(['--resume'] if args.resume else [])),'train',(0,130))


if __name__=='__main__':
    try:main()
    except Exception as error:
        previous=json.loads(STATUS.read_text()) if STATUS.exists() else {}
        atomic(STATUS,dict(previous,status='failed',reason=str(error),ended_at=time.time()))
        log('continuation_pipeline_failed',reason=str(error))
        raise
