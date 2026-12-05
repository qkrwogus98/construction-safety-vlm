"""Run B on GPU 0 in tmux: preflight, shared-resource profile, exact resume, then train."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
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
PYTHON = ROOT / '.venv/bin/python'
CONFIG = EXP / 'config_b_1epoch.json'
PROFILE = ROOT / 'runs/profile_situation_b_conditional_20260926'
RESUMED = ROOT / 'runs/profile_situation_b_conditional_resume_20260926'
TRAIN = ROOT / 'runs/grpo_situation_b_conditional_1epoch_20260926'
VERIFY = EXP / 'verification/RESUME.json'
CHILD = None
STOP = False


def stamp():
    """Return an unambiguous UTC timestamp for persistent workflow records."""
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    """Atomically publish stage status so interrupted writers cannot corrupt readers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def log(event, **values):
    """Write stage transitions and resource results to the tmux pipeline log."""
    print(json.dumps(dict(time=stamp(), event=event, **values)), flush=True)


def stop_child(signum, _frame):
    """Request a graceful checkpoint from this experiment only; never signal peer jobs."""
    global STOP
    STOP = True
    if CHILD is not None and CHILD.poll() is None:
        CHILD.send_signal(signum)
    log('b_stop_requested', signal=signum)


def gpu_state():
    """Read the requested physical GPU and its actual compute processes."""
    base = ['nvidia-smi', '-i', '0']
    gpu = subprocess.run(base + ['--query-gpu=memory.used,memory.total,utilization.gpu',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=10)
    used, total, utilization = [int(v.strip()) for v in gpu.stdout.strip().split(',')]
    processes = subprocess.run(base + ['--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, check=True, timeout=10)
    return dict(time=stamp(), used_mib=used, total_mib=total, utilization=utilization,
                compute_pids=[int(v.strip()) for v in processes.stdout.splitlines() if v.strip()])


def is_allowed_evaluation(command):
    """Allow only the existing capped G0/G1 test generation or its capped BERT scoring."""
    evaluator = str(ROOT / 'construction_focus_test_20260925/evaluate_test_1024.py')
    scorer = str(ROOT / 'construction_sft_compatible_eval_20260925/score_saved.py')
    valid_outputs = [str(ROOT / f'runs/eval_test_optimized_{arm}_step6588_1024_20260925')
                     for arm in ('g0', 'g1')]
    def option(name):
        """Read one CLI option without accepting malformed or incomplete commands."""
        index = command.index(name) + 1 if name in command else len(command)
        return command[index] if index < len(command) else None
    if evaluator in command:
        return option('--memory-fraction') in ('0.20', '0.2') and option('--output') in valid_outputs
    if scorer in command:
        return option('--source') in [str(Path(output) / 'REPORT.json') for output in valid_outputs]
    return False


def wait_for_admission(memory_fraction):
    """Wait for enough memory and only recognized evaluation peers, with no peer mutation."""
    previous = None
    while not STOP:
        state = gpu_state()
        unexpected = []
        peers = []
        for pid in state['compute_pids']:
            try:
                command = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode().split('\0')
            except FileNotFoundError:
                continue
            if not is_allowed_evaluation(command):
                unexpected.append(pid)
            peers.append(dict(pid=pid, command=command))
        free = (state['total_mib'] - state['used_mib']) / 1024
        required = state['total_mib'] / 1024 * memory_fraction + 8.
        if not unexpected and len(peers) <= 1 and free >= required:
            log('gpu0_admitted', state=state, peers=peers, required_free_gib=required)
            return state
        reason = dict(unexpected_pids=unexpected, peer_count=len(peers), free_gib=round(free, 2), required_gib=round(required, 2))
        if reason != previous:
            log('waiting_for_gpu0', **reason)
            previous = reason
        write_json(EXP / 'PIPELINE.json', dict(status='waiting_for_gpu0', time=stamp(), **reason))
        time.sleep(30)
    raise SystemExit(130)


def run_stage(name, command, expected=0, monitor=False):
    """Persist each subprocess log and abort the pipeline on failed or stopped verification."""
    global CHILD
    if STOP:
        raise SystemExit(130)
    logfile = EXP / 'logs' / f'{name}_{datetime.now().strftime("%Y%m%dT%H%M%S")}_{os.getpid()}.log'
    status = dict(status='running', stage=name, started_at=stamp(), supervisor_pid=os.getpid(),
                  command=list(map(str, command)), logfile=str(logfile), gpu=0)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONHASHSEED='20260917',
               TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    log('stage_started', **status)
    with logfile.open('a') as stream:
        CHILD = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env,
                                 stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        status['child_pid'] = CHILD.pid
        write_json(EXP / 'PIPELINE.json', status)
        with (EXP / 'logs' / 'resources.jsonl').open('a') as resources:
            while CHILD.poll() is None:
                if monitor:
                    snapshot = gpu_state()
                    resources.write(json.dumps(dict(stage=name, **snapshot)) + '\n')
                    resources.flush()
                    status['peak_total_used_mib'] = max(status.get('peak_total_used_mib', 0), snapshot['used_mib'])
                    if snapshot['used_mib'] > .90 * snapshot['total_mib'] and not status.get('memory_stop_requested'):
                        status['memory_stop_requested'] = stamp()
                        CHILD.send_signal(signal.SIGTERM)
                        log('b_memory_graceful_stop_requested', **snapshot)
                    status['last_resource'] = snapshot
                    write_json(EXP / 'PIPELINE.json', status)
                try:
                    CHILD.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        code = CHILD.returncode
    status.update(status='completed' if code == expected else 'failed', ended_at=stamp(), exit_code=code)
    write_json(EXP / 'verification' / f'{name}_stage.json', status)
    write_json(EXP / 'PIPELINE.json', status)
    log('stage_finished', stage=name, exit_code=code, expected=expected, logfile=str(logfile))
    CHILD = None
    if STOP or code != expected:
        raise SystemExit(130 if STOP else code or 1)


def trainer_command(mode, output, resume=False):
    """Build a fixed B invocation; production initialization always points to Focus SFT."""
    command = [PYTHON, '-u', EXP / 'train.py', '--config', CONFIG, '--output', output, '--mode', mode]
    if resume:
        command.append('--resume')
    return command


def profile_complete(output):
    """Skip only completed resource probes; training later checks the full identity again."""
    path = output / 'profile_report.json'
    return path.exists() and json.loads(path.read_text()).get('success') is True


def estimate_cost():
    """Estimate train plus eight validations from measured samples, without promising an ETA."""
    report = json.loads((PROFILE / 'profile_report.json').read_text())
    config = json.loads(CONFIG.read_text())
    validation = report['profile_validation']
    val_hours = validation['generation_seconds'] / validation['samples'] * config['validation_expected_samples'] * 8 / 3600
    steps = [json.loads(p.read_text())['seconds'] for p in sorted((PROFILE / 'steps').glob('step-*.json'))]
    estimate = dict(measured_at=stamp(), profile_step_seconds=steps,
                    measured_peak_allocated_gib=report['peak_allocated_gib'],
                    measured_peak_reserved_gib=report['peak_reserved_gib'],
                    estimated_training_hours=report['estimated_training_only_hours'],
                    estimated_validation_hours=val_hours,
                    estimated_total_hours_excluding_load_save=report['estimated_training_only_hours'] + val_hours,
                    limitation='Two hard training steps and eight validation images; shared GPU throughput and response lengths vary.')
    write_json(EXP / 'verification/COST_ESTIMATE.json', estimate)
    log('resource_profile_estimate', **estimate)


def main():
    """Hold experiment/GPU locks through verified preparation and the full one-epoch run."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    for name in ('logs', 'verification'):
        (EXP / name).mkdir(exist_ok=True)
    signal.signal(signal.SIGINT, stop_child)
    signal.signal(signal.SIGTERM, stop_child)
    with ExitStack() as stack:
        for path in (EXP / 'pipeline.lock', ROOT / 'runs/.construction_optimized_gpu_0.lock', Path(str(TRAIN) + '.lock')):
            handle = stack.enter_context(path.open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads(CONFIG.read_text())
        run_stage('tests', [PYTHON, '-m', 'unittest', 'discover', '-s', EXP / 'tests', '-v'])
        preflight = ROOT / 'runs' / f'preflight_situation_b_conditional_{datetime.now().strftime("%Y%m%dT%H%M%S")}_{os.getpid()}'
        run_stage('preflight', trainer_command('preflight', preflight))
        wait_for_admission(config['cuda_memory_fraction'])
        if not profile_complete(PROFILE):
            run_stage('profile', trainer_command('profile', PROFILE, (PROFILE / 'identity.json').exists()), monitor=True)
        if not (RESUMED / 'identity.json').exists():
            run_stage('intentional_stop', trainer_command('profile', RESUMED) + ['--stop-after-step', '1'],
                      expected=130, monitor=True)
        if not profile_complete(RESUMED):
            run_stage('resume_profile', trainer_command('profile', RESUMED, True), monitor=True)
        run_stage('verify_resume', [PYTHON, EXP / 'tools/compare_resume.py', PROFILE, RESUMED, '--output', VERIFY])
        if not json.loads(VERIFY.read_text()).get('success'):
            raise ValueError('GPU resume verification failed')
        estimate_cost()
        if args.prepare_only:
            write_json(EXP / 'PIPELINE.json', dict(status='ready', time=stamp(), gpu=0))
            return
        wait_for_admission(config['cuda_memory_fraction'])
        run_stage('train', trainer_command('train', TRAIN, (TRAIN / 'identity.json').exists()) +
                  ['--resume-verification', VERIFY], monitor=True)
        write_json(EXP / 'PIPELINE.json', dict(status='completed', time=stamp(), output=str(TRAIN), gpu=0))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        if CHILD is not None and CHILD.poll() is None:
            CHILD.send_signal(signal.SIGTERM)
        log('b_pipeline_exited', error=type(error).__name__, reason=str(error))
        raise
