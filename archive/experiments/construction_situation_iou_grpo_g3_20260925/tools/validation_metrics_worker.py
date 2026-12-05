"""Finish the 8 validation metric jobs as their immutable generation reports appear."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, '/mnt/nvme0ssd/vlm_con_2/construction_sft_compatible_eval_20260925')
from score_saved import ROOT, read, sha
SCORER = ROOT / 'construction_sft_compatible_eval_20260925/score_saved.py'

STEPS = (0, 1000, 2000, 3000, 4000, 5000, 6000, 6588)
OUTPUT = ROOT / 'runs/g3_sft_metrics_20260925'


def log(event, **values):
    """Write timestamped workflow events to the tmux log."""
    print(json.dumps(dict(time=datetime.now().astimezone().isoformat(), event=event, **values)), flush=True)


def atomic(path, value):
    """Publish the current result index without exposing a partial JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def scan():
    """Score only completed current-attempt reports and leave training outputs untouched."""
    index = []
    for arm in ('g3',):
        for step in STEPS:
            source = ROOT / f'runs/grpo_situation_g3_adaptive_1epoch_20260925/validation/step-{step:06d}.json'
            if not source.exists():
                continue
            summary = read(source)
            if not summary.get('complete') or summary.get('samples') != 1647:
                continue
            fingerprint = sha(source)
            # A resumed/replaced source gets its own immutable derived folder.
            scorer_hash = sha(SCORER)
            out = OUTPUT / 'validation' / arm / f'step-{step:06d}' / fingerprint / scorer_hash
            result_path = out / 'metrics.json'
            if not result_path.exists():
                log('supplement_started', arm=arm, step=step, source=str(source))
                subprocess.run([sys.executable, '-u', str(SCORER),
                                '--source', str(source), '--split', 'validation', '--output', str(out)], check=True)
            result = read(result_path)
            assert result['complete'] and result['source_report_sha256'] == fingerprint
            if not source.exists() or sha(source) != fingerprint:
                log('source_superseded', arm=arm, step=step)
                continue
            index.append(dict(arm=arm, step=step, source_sha256=fingerprint, metrics=str(result_path),
                              assessment=result['assessment_accuracy'],
                              legacy_assessment=result['status_accuracy_diagnostic'],
                              assessment_parser_differences=result['assessment_parser_differences'],
                              name_iou_recall_05=result['name_iou_recall_05'],
                              name_iou_recall_075=result['name_iou_recall_075'],
                              bert_raw=result['bertscore']['mean_raw_f1'],
                              bert_rescaled=result['bertscore']['mean_rescaled_f1']))
            atomic(OUTPUT/'INDEX.json', dict(updated_at=datetime.now().astimezone().isoformat(),
                    expected=8, completed=len(index), complete=len(index)==8, results=index))
    atomic(OUTPUT/'INDEX.json', dict(updated_at=datetime.now().astimezone().isoformat(),
           expected=8, completed=len(index), complete=len(index)==8, results=index))
    return len(index)


def main():
    """Run once or remain as a bounded postprocessing stage until all 8 jobs finish."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT/'worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log('validation_metrics_worker_started', follow=args.follow)
        previous = None
        while True:
            completed = scan()
            if completed != previous:
                log('validation_metric_jobs', completed=completed, total=8)
            previous = completed
            if completed == 8 or not args.follow:
                break
            # No model is retained during the wait; each scoring process releases its GPU memory.
            time.sleep(60)
        log('validation_metrics_worker_finished', completed=completed, total=8)


if __name__ == '__main__':
    main()
