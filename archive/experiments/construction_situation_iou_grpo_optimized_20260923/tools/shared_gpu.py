"""Explicitly run G1 alongside G0, retaining per-experiment locking and frozen training code."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/mnt/nvme0ssd/vlm_con_2')
EXP = ROOT / 'construction_situation_iou_grpo_optimized_20260923'
SHARED = EXP / 'shared_gpu0'
PROBE = ROOT / 'runs/profile_situation_optimized_g1_shared_gpu0_20260923'
TRAIN = ROOT / 'runs/grpo_situation_optimized_g1_1epoch_20260923'
PEER = ROOT / 'runs/grpo_situation_optimized_g0_1epoch_20260923'
RECEIPT = SHARED / 'g1_train.json'


def stamp():
    """Timestamp every admission, process transition and resource sample in UTC."""
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    """Publish scheduler metadata without ever editing frozen trainer source/config."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def log(event, **values):
    """Keep the external scheduler's progress distinguishable from trainer events."""
    print(json.dumps(dict(time=stamp(), event=event, **values)), flush=True)


def gpu_state():
    """Query only the healthy GPU, since global NVML enumeration includes a broken GPU 1."""
    base = ['nvidia-smi', '-i', '0']
    result = subprocess.run(base + ['--query-gpu=memory.used,memory.total,utilization.gpu',
                    '--format=csv,noheader,nounits'], text=True, capture_output=True, check=True, timeout=10)
    used, total, utilization = [int(v.strip()) for v in result.stdout.strip().split(',')]
    result = subprocess.run(base + ['--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                    text=True, capture_output=True, check=True, timeout=10)
    pids = [int(v.strip()) for v in result.stdout.splitlines() if v.strip()]
    return dict(time=stamp(), used_mib=used, total_mib=total, utilization=utilization, compute_pids=pids)


def process_matches(pid, output):
    """Reject reused process IDs; a recorded PID alone does not identify a live trainer."""
    try:
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode().split('\0')
    except FileNotFoundError:
        return False
    return str(output) in command and str(EXP / 'train.py') in command


def validate_admission(state, allowed_peer_pid, required_free_gib):
    """Permit at most the explicitly identified G0 peer, with measured memory headroom."""
    unexpected = set(state['compute_pids']) - ({allowed_peer_pid} if allowed_peer_pid else set())
    if unexpected:
        raise ValueError(f'Unexpected GPU processes; refusing a third/unknown job: {sorted(unexpected)}')
    free = (state['total_mib'] - state['used_mib']) / 1024
    if free < required_free_gib:
        raise ValueError(f'Only {free:.2f} GiB free; need {required_free_gib:.2f} GiB including margin')


def completed_report(output):
    """Require the complete one-epoch result, including all full validations, before releasing G2."""
    path = output / 'REPORT.json'
    if not path.exists():
        return False
    r = json.loads(path.read_text())
    return (r.get('success') is True and r.get('mode') == 'train' and r.get('arm') == 'raw_sum'
            and r.get('step') == r.get('horizon') == 6588
            and r.get('completed_validation_steps') == [0, 1000, 2000, 3000, 4000, 5000, 6000, 6588])


def join_external():
    """Let the original G0→G1→G2 queue wait for externally launched G1 instead of duplicating it."""
    log('queue_waiting_for_shared_g1', receipt=str(RECEIPT))
    last_status = None
    while True:
        receipt = json.loads(RECEIPT.read_text())
        status = receipt['status']
        if status != last_status:
            log('shared_g1_status', status=status, child_pid=receipt.get('child_pid'))
            last_status = status
        if status == 'completed':
            if not completed_report(TRAIN):
                raise ValueError('Shared G1 receipt has no matching completed full-training report')
            if receipt.get('child_pid') in gpu_state()['compute_pids']:
                time.sleep(5)
                continue
            log('shared_g1_join_complete')
            return
        if status in {'failed', 'stopped'}:
            raise SystemExit(receipt.get('exit_code') or 1)
        wrapper = Path('/proc') / str(receipt['wrapper_pid']) / 'cmdline'
        if not wrapper.exists() or 'shared_gpu.py' not in wrapper.read_bytes().decode():
            raise ValueError('Shared G1 supervisor exited before publishing a terminal status')
        time.sleep(30)


def run(mode, resume):
    """Profile or train G1 on GPU 0 while leaving G0's process/config/checkpoints untouched."""
    SHARED.mkdir(parents=True, exist_ok=True)
    output = PROBE if mode == 'profile' else TRAIN
    receipt_path = SHARED / 'g1_profile.json' if mode == 'profile' else RECEIPT
    config_path = EXP / 'config_raw_sum_1epoch.json'
    config = json.loads(config_path.read_text())
    profile = json.loads(Path(config['profile_report']).read_text())
    if not profile.get('success'):
        raise ValueError('The frozen solo production profile must have passed')
    if mode == 'train':
        shared_profile = json.loads((PROBE / 'profile_report.json').read_text())
        sharing = json.loads((SHARED / 'g1_profile.json').read_text())
        if (not shared_profile.get('success') or shared_profile['identity'] != profile['identity']
                or sharing['status'] != 'completed' or sharing.get('peak_used_mib', 10**9) > 88 * 1024):
            raise ValueError('Successful shared profile with memory headroom is required')
    if output.exists() and not resume:
        raise FileExistsError(f'Output exists; use --resume: {output}')
    # Same output lock as run.sh: sharing a device must never permit duplicate experiment writers.
    with Path(str(output) + '.lock').open('a') as output_lock:
        fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (SHARED / 'admission.lock').open('a') as admission_lock:
            fcntl.flock(admission_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            peer = json.loads((PEER / 'trainer_process.json').read_text())
            peer_pid = peer['pid'] if process_matches(peer['pid'], PEER) else None
            state = gpu_state()
            validate_admission(state, peer_pid, profile['peak_reserved_gib'] + 6.)
            receipt = dict(status='starting', mode=mode, output=str(output), wrapper_pid=os.getpid(),
                           peer_pid=peer_pid, peer_output=str(PEER), started_at=stamp(),
                           config=str(config_path), admission=state, peak_used_mib=state['used_mib'],
                           memory_cap_unchanged=config['cuda_memory_fraction'], gpu=0)
            atomic_json(receipt_path, receipt)
            command = [str(ROOT/'.venv/bin/python'), '-u', str(EXP/'train.py'), '--config', str(config_path),
                       '--output', str(output), '--mode', mode] + (['--resume'] if resume else [])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONHASHSEED=str(config['seed']))
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
            receipt.update(status='running', child_pid=child.pid)
            atomic_json(receipt_path, receipt)
            log('shared_g1_started', **receipt)

        def stop_child(signum, _frame):
            """Forward graceful stop to G1 only; G0 is never signalled by this wrapper."""
            if child.poll() is None:
                child.send_signal(signum)

        signal.signal(signal.SIGINT, stop_child)
        signal.signal(signal.SIGTERM, stop_child)
        monitor = SHARED / f'{mode}_resources_{child.pid}.jsonl'
        with monitor.open('a') as stream:
            while child.poll() is None:
                try:
                    state = gpu_state()
                    receipt['peak_used_mib'] = max(receipt['peak_used_mib'], state['used_mib'])
                    stream.write(json.dumps(state) + '\n')
                    stream.flush()
                    if state['used_mib'] > 0.92 * state['total_mib'] and not receipt.get('memory_stop_requested'):
                        receipt['memory_stop_requested'] = stamp()
                        child.send_signal(signal.SIGTERM)
                        log('shared_memory_graceful_stop_requested', **state)
                    atomic_json(receipt_path, receipt)
                except (subprocess.SubprocessError, ValueError) as error:
                    log('shared_resource_query_failed', reason=str(error))
                try:
                    child.wait(timeout=2 if mode == 'profile' else 15)
                except subprocess.TimeoutExpired:
                    pass
        code = child.returncode
        receipt.update(status='completed' if code == 0 else ('stopped' if code == 130 else 'failed'),
                       exit_code=code, ended_at=stamp())
        atomic_json(receipt_path, receipt)
        log('shared_g1_finished', **receipt)
        raise SystemExit(code)


def main():
    """Expose explicit shared profile/train and queue-join operations."""
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['profile', 'train', 'join'])
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.mode == 'join':
        join_external()
    else:
        run(args.mode, args.resume)


if __name__ == '__main__':
    main()
