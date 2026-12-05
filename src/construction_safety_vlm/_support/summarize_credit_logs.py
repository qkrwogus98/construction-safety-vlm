"""Aggregate current saved routing audits without a model, GPU, or retokenization."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .credit_diagnostics import merge_credit_summaries, summarize_credit_records


def log(event, **values):
    """Emit timestamped progress for an offline audit that never calls a model."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **values),
                     ensure_ascii=False, allow_nan=False), flush=True)


def write_json(path, value):
    """Publish a complete JSON artifact atomically on its target filesystem."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def collect(paths, positive_epsilon=1e-8, progress=None):
    """Sum disjoint saved windows, rejecting legacy records with missing evidence.

    A directory scan is deliberately limited to current ``steps/step-*.json``;
    archived logs and validation predictions are never included implicitly.
    Callers selecting explicit files must choose non-overlapping windows.
    """
    seen_paths, seen_steps = set(), set()
    summaries, sources, token_id_responses = [], [], 0
    for index, path in enumerate(paths, 1):
        path = Path(path).resolve()
        if path in seen_paths:
            raise ValueError(f'Duplicate source path: {path}')
        seen_paths.add(path)
        raw = path.read_bytes()
        payload = json.loads(raw)
        if 'records' not in payload or not isinstance(payload['records'], list):
            raise ValueError(f'Missing optimizer-window records: {path}')
        if not payload['records']:
            raise ValueError(f'Empty optimizer window: {path}')
        step = payload.get('step')
        if step is not None:
            if not isinstance(step, int) or isinstance(step, bool) or step < 1:
                raise ValueError(f'Invalid step: {path}')
            if step in seen_steps:
                raise ValueError('Duplicate steps: audit one run/trajectory at a time')
            seen_steps.add(step)
        for record in payload['records']:
            if str(record.get('gt_assessment', '')).lower() not in ('normal', 'abnormal'):
                raise ValueError(f'Missing explicit ground-truth class: {path}')
            if not isinstance(record.get('responses'), list) or not record['responses']:
                raise ValueError(f'Missing complete response group: {path}')
            for response in record.get('responses', []):
                audit = response.get('assessment_localization_credit')
                ids = response.get('generated_token_ids')
                if not isinstance(audit, dict) or not audit.get('parser_version'):
                    raise ValueError(f'Legacy/missing routing audit: {path}; no exact backfill from text')
                if not isinstance(ids, list) or not ids or any(
                    not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in ids
                ):
                    raise ValueError(f'Missing actual sampled token IDs: {path}; do not substitute re-encoded text')
                if response.get('tokens') != len(ids):
                    raise ValueError(f'Sampled token count mismatch: {path}')
                if audit.get('reason') == 'ok':
                    start, end = audit.get('token_start'), audit.get('token_end')
                    if any(not isinstance(n, int) or isinstance(n, bool) for n in (start, end)) or not (
                        0 <= start < end <= len(ids)
                    ) or audit.get('modified_tokens') != end-start:
                        raise ValueError(f'Invalid saved class-token interval: {path}')
                token_id_responses += 1
        summaries.append(summarize_credit_records(payload['records'], positive_epsilon))
        if len(summaries) >= 64:
            summaries = [merge_credit_summaries(summaries)]
        sources.append(dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                            step=step, image_groups=len(payload['records'])))
        if progress is not None and (index == 1 or index % 100 == 0):
            progress('aggregation_progress', files=index, responses_with_sampled_ids=token_id_responses)
    if not sources:
        raise ValueError('No saved optimizer windows found')
    result = merge_credit_summaries(summaries)
    return dict(success=True, summary=result, source_files=sources,
                evidence=dict(actual_token_ids_present=token_id_responses,
                              retokenization_used=False, parser_replayed=False,
                              scope='saved routing decisions; direct surrogate advantages, not net updates'),
                step_range=[min(seen_steps), max(seen_steps)] if seen_steps else None)


def main():
    """Create one reproducible aggregate from a run or explicitly selected windows."""
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--run-dir', type=Path)
    sources.add_argument('--inputs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--positive-epsilon', type=float, default=1e-8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    log('aggregation_started', output=str(args.output), model_loaded=False)
    try:
        paths = sorted((args.run_dir/'steps').glob('step-*.json')) if args.run_dir else args.inputs
        result = collect(paths, args.positive_epsilon, log)
        result.update(started_at=started, completed_at=datetime.now(timezone.utc).isoformat(),
                      run_dir=str(args.run_dir.resolve()) if args.run_dir else None)
        if args.run_dir:
            for name in ('identity.json', 'IDENTITY.json'):
                identity_path = args.run_dir/name
                if identity_path.exists():
                    result['run_identity_path'] = str(identity_path.resolve())
                    result['run_identity_sha256'] = hashlib.sha256(identity_path.read_bytes()).hexdigest()
                    break
        write_json(args.output/'SUMMARY.json', result)
        log('aggregation_complete', source_files=len(result['source_files']),
            report=str(args.output/'SUMMARY.json'), success=True)
    except Exception as error:
        write_json(args.output/'FAILED.json', dict(started_at=started,
                   failed_at=datetime.now(timezone.utc).isoformat(), error=type(error).__name__, reason=str(error)))
        log('aggregation_failed', error=type(error).__name__, reason=str(error))
        raise


if __name__ == '__main__':
    main()
