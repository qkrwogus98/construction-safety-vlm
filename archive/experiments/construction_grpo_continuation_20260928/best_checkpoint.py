"""CPU-only, full-validation Macro F1 selection; never modify LATEST or model bytes."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import time
from recovery import digest, verify_checkpoint
from validation import summarize, digest as json_digest


def atomic(path, value):
    """Publish selection metadata atomically, permitting independent per-run readers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def log(event, **values):
    """Record selection changes and verification failures with timestamps."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **values)), flush=True)


def candidate(run, path, expected):
    """Reject partial or mismatched validation and recompute F1 including invalid predictions as misses."""
    data = json.loads(path.read_text())
    if data.get('scope') != 'full_validation' or data.get('complete') is not True:
        return None
    step = data['step']
    folder = run / 'validation' / f'step-{step:06d}'
    identity = json.loads((folder / 'identity.json').read_text())
    records = data.get('records', [])
    ids = [r['id'] for r in records]
    if (data.get('samples') != expected or len(ids) != expected or len(set(ids)) != expected
            or ids != identity['ids'] or data['identity_hash'] != json_digest(identity)
            or identity.get('greedy') is not True or identity.get('scope') != 'full_validation'):
        raise ValueError(f'Incomplete/mismatched validation: {path}')
    metrics = summarize(records)
    if (not math.isfinite(data['macro_f1'])
            or not math.isclose(data['macro_f1'], metrics['macro_f1'], abs_tol=1e-12)
            or data['classes'] != metrics['classes'] or data['means'] != metrics['means']):
        raise ValueError(f'Published metrics disagree with saved predictions: {path}')
    checkpoint = run / f'checkpoint-{step}'
    control = json.loads((run / 'run_control.json').read_text())
    if (identity['run_hash'] != control['run_hash']
            or identity['checkpoint_sha256'] != digest(checkpoint / 'COMPLETE.json')):
        raise ValueError(f'Validation checkpoint identity changed: {path}')
    marker = json.loads((checkpoint / 'COMPLETE.json').read_text())
    if marker['step'] != step or marker['identity'] != control['run_hash']:
        raise ValueError(f'Invalid checkpoint marker: {checkpoint}')
    return dict(step=step, checkpoint=str(checkpoint),
                source_run=str(run), validation_report=str(path), validation_report_sha256=digest(path),
                run_hash=control['run_hash'], checkpoint_complete_sha256=identity['checkpoint_sha256'],
                max_new_tokens=identity['max_new_tokens'], greedy=True,
                population_sha256=json_digest(sorted(ids)), **metrics)


def update_best(output, parents=(), expected=1647):
    """Choose the highest full-validation score (earliest step on ties), retaining every checkpoint."""
    output = Path(output)
    if not output.exists():
        return None
    # Separate lock from the trainer: this selector cannot permit duplicate training writers.
    with (output / '.best_macro_f1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        candidates = []
        for run in [*(Path(p) for p in parents), output]:
            for path in sorted((run / 'validation').glob('step-*.json')):
                item = candidate(run, path, expected)
                if item is not None:
                    candidates.append(item)
        if not candidates:
            return None
        contracts = {(c['population_sha256'], c['max_new_tokens'], c['greedy']) for c in candidates}
        if len(contracts) != 1:
            raise ValueError('Cannot select across different validation populations/decoding conditions')
        candidates.sort(key=lambda c: (-c['macro_f1'], c['step'], c['source_run']))
        best = candidates[0]
        destination = output / 'BEST_MACRO_F1.json'
        previous = json.loads(destination.read_text()) if destination.exists() else {}
        changed = (previous.get('checkpoint'), previous.get('validation_report_sha256')) != (
            best['checkpoint'], best['validation_report_sha256'])
        if changed:
            verify_checkpoint(Path(best['checkpoint']), best['run_hash'])
            atomic(destination, dict(selection_metric='validation_macro_f1', include_focus_sft_step0=True,
                   tie_break='earliest_step', selected_at=datetime.now(timezone.utc).isoformat(),
                   **best))
            log('best_macro_f1_updated', output=str(output), step=best['step'], macro_f1=best['macro_f1'])
        history = dict(selection_metric='validation_macro_f1', candidates=sorted(candidates, key=lambda c:c['step']))
        history_path = output / 'BEST_MACRO_F1_HISTORY.json'
        if not history_path.exists() or json.loads(history_path.read_text()) != history:
            atomic(history_path, history)
        return best


def scan_registry(registry):
    """Handle each experiment independently; failures remain visible and never select test results."""
    outcomes = []
    for item in registry['runs']:
        try:
            best = update_best(item['output'], item.get('parents', []), registry.get('expected_samples', 1647))
            outcomes.append(dict(name=item['name'], success=True, step=best['step'] if best else None,
                                 macro_f1=best['macro_f1'] if best else None))
        except Exception as error:
            log('best_selection_failed', name=item['name'], error=str(error))
            outcomes.append(dict(name=item['name'], success=False, error=str(error)))
    return outcomes


def main():
    """Backfill once or watch already-running trainers without changing their frozen source."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--interval', type=int, default=60)
    args = parser.parse_args()
    with args.registry.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log('best_selector_started', registry=str(args.registry), follow=args.follow)
        while True:
            result = scan_registry(json.loads(args.registry.read_text()))
            atomic(args.registry.with_suffix('.status.json'), dict(updated_at=datetime.now(timezone.utc).isoformat(), runs=result))
            if not args.follow:
                if not all(r['success'] for r in result):
                    raise SystemExit(1)
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
