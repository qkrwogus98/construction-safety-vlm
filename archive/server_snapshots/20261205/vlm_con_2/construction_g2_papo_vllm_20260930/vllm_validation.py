"""Full validation with immutable vLLM batches and interruption-safe per-image records."""
from __future__ import annotations

import json
import time
from pathlib import Path

from core import score_components
from validation import ValidationStore, summarize


def fixed_batches(rows, batch_size):
    """Keep the original image order and the final incomplete batch without dropping rows."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Validation batch size must be a positive integer')
    return [rows[start:start + batch_size] for start in range(0, len(rows), batch_size)]


def scientific_record(record):
    """Exclude only elapsed time when verifying a regenerated partially saved batch."""
    return {key: value for key, value in record.items() if key != 'seconds'}


def evaluate(model, processor, rows, runtime, ontology, config, output: Path, step: int,
             run_hash: str, scope: str, source_config: dict, *, engine, should_stop,
             update_best, sha256, write_json, log) -> dict:
    """Evaluate an exact saved adapter, preserving each batch on stop and resume.

    A completely cached batch needs no generation. If even one record is missing,
    the entire ORIGINAL batch is generated again; cached scientific fields must
    agree before any new records are committed. Stopping is checked only between
    batches, so a cooperative stop never changes the remaining batch composition.
    """
    from rewards import assessment

    backend, _, object_scorer, focus_parser, structure_parser, _, _, _ = runtime
    output = Path(output)
    checkpoint = output / f'checkpoint-{step}'
    if backend.verify_checkpoint(checkpoint, run_hash) != step:
        raise ValueError('Evaluation requires a verified checkpoint at this exact step')
    batch_size = config['vllm']['validation_batch_size']
    batches = fixed_batches(rows, batch_size)
    folder = output / 'validation' / f'step-{step:06d}'
    evaluation_identity = dict(
        run_hash=run_hash, step=step, scope=scope,
        checkpoint_sha256=sha256(checkpoint / 'COMPLETE.json'),
        ids=[row['id'] for row in rows], greedy=True,
        max_new_tokens=config['max_new_tokens'], engine='vllm',
        # Snapshot the complete engine settings, including explicitly pinned
        # environment/worker identity supplied by the trainer configuration.
        engine_config=json.loads(json.dumps(config['vllm'], sort_keys=True)),
        batch_plan=[[row['id'] for row in batch] for batch in batches],
        batch_resume_policy='regenerate_original_partial_batch_and_verify_cached',
    )
    store = ValidationStore(folder, evaluation_identity)
    summary_path = output / 'validation' / f'step-{step:06d}.json'
    if summary_path.exists():
        result = json.loads(summary_path.read_text())
        if (result.get('identity_hash') != store.identity_hash
                or not result.get('complete') or result.get('step') != step
                or result.get('scope') != scope):
            raise ValueError('Invalid cached validation summary')
        cached_records = store.completed_records()
        if result.get('records') != cached_records:
            raise ValueError('Cached summary records differ from verified image records')
        for key, value in summarize(cached_records).items():
            if result.get(key) != value:
                raise ValueError(f'Cached validation aggregate changed: {key}')
        update_best(output, result)
        log('validation_already_complete', step=step, samples=len(rows), scope=scope)
        return result

    records = []
    batch_timings = []
    started = time.perf_counter()
    training_mode = model.training
    synchronized = False
    log('validation_started', step=step, population=len(rows), scope=scope,
        engine='vllm', batch_size=batch_size, batches=len(batches))
    try:
        model.eval()
        with backend.evaluation_rng():
            for batch_index, batch in enumerate(batches):
                cached = [store.read(row['id']) for row in batch]
                if all(item is not None for item in cached):
                    records.extend(cached)
                    continue
                if should_stop():
                    break
                for row in batch:
                    if sha256(Path(row['image'])) != row['image_sha256']:
                        raise ValueError(f"Validation image changed: {row['id']}")
                if not synchronized:
                    engine.sync(model, step)
                    synchronized = True
                before = time.perf_counter()
                generated = engine.generate(
                    batch, processor, backend, source_config, step,
                    count=1, greedy=True, expected_version=step)
                batch_seconds = time.perf_counter() - before
                if len(generated) != len(batch) or any(len(group) != 1 for group in generated):
                    raise ValueError('Validation generation count differs from the fixed batch')
                batch_records = []
                for row, group in zip(batch, generated):
                    candidate = group[0]
                    if 'id' in candidate and candidate['id'] != row['id']:
                        raise ValueError('Validation candidate order differs from the fixed batch')
                    ids = candidate['ids']
                    token_ids = ids.tolist() if hasattr(ids, 'tolist') else list(ids)
                    if not token_ids or any(type(token) is not int for token in token_ids):
                        raise ValueError('Validation needs a nonempty one-dimensional token sequence')
                    if len(token_ids) > config['max_new_tokens']:
                        raise ValueError('Validation completion exceeds the configured token budget')
                    answer = candidate['answer']
                    rewards = score_components(answer, row, ontology, object_scorer,
                                               focus_parser, structure_parser)
                    batch_records.append(dict(
                        id=row['id'], scenario=row['scenario'], answer=answer,
                        gt_assessment=row['assessment'], predicted_assessment=assessment(answer),
                        terminated=bool(candidate['terminated']), tokens=len(token_ids),
                        token_ids=token_ids, generation_seed=candidate['seed'],
                        hit_token_budget=len(token_ids) >= config['max_new_tokens'], rewards=rewards,
                        seconds=batch_seconds / len(batch)))

                # Validate every existing record before committing ANY missing
                # record; a changed replay must leave the prior cache intact.
                for previous, regenerated in zip(cached, batch_records):
                    if previous is not None and scientific_record(previous) != scientific_record(regenerated):
                        raise ValueError(f"Partial validation batch replay changed: {regenerated['id']}")
                for previous, regenerated in zip(cached, batch_records):
                    record = previous if previous is not None else regenerated
                    if previous is None:
                        store.save(record)
                    records.append(record)
                    log('validation_progress', step=step, done=len(records), total=len(rows),
                        id=record['id'], seconds=record['seconds'], scope=scope,
                        batch_index=batch_index, timing='batch_generation_seconds_divided_by_batch_size')
                timing = dict(batch_index=batch_index, ids=[row['id'] for row in batch],
                              samples=len(batch), generation_seconds=batch_seconds,
                              cached_samples=sum(item is not None for item in cached))
                batch_timings.append(timing)
                log('validation_batch_complete', step=step, scope=scope, **timing)
                write_json(folder / 'PROGRESS.json', dict(
                    step=step, completed=len(records), total=len(rows), complete=False,
                    scope=scope, identity_hash=store.identity_hash))
    finally:
        model.train(training_mode)
    if len(records) != len(rows):
        log('validation_paused', step=step, completed=len(records), total=len(rows))
        return dict(complete=False, samples=len(records), total=len(rows))
    records = store.completed_records()
    result = dict(
        step=step, complete=True, scope=scope, identity_hash=store.identity_hash,
        seconds_this_invocation=time.perf_counter() - started,
        generation_seconds=sum(record['seconds'] for record in records),
        generation_batches_this_invocation=batch_timings,
        timing_policy='per_image_seconds_are_apportioned_fixed_batch_generation_time',
        **summarize(records), records=records)
    write_json(summary_path, result)
    write_json(folder / 'PROGRESS.json', dict(
        step=step, completed=len(rows), total=len(rows), complete=True,
        scope=scope, identity_hash=store.identity_hash))
    update_best(output, result)
    log('validation_complete', step=step, scope=scope, samples=len(records), **result['means'])
    return result
