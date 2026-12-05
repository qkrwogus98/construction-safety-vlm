"""Profile then measure Focus-SFT sampled accuracy on a fixed training-only panel."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import time
import calibration_contract as contract
import train
from core import rollout_seed, score_components
from optimized_runtime import sample_group


def main():
    """Resume atomic per-image results; use one frozen model, never update its weights."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('profile', 'calibrate'), required=True)
    parser.add_argument('--profile', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    train.validate_config(config, 'preflight')
    if os.environ.get('PYTHONHASHSEED') != str(config['seed']):
        raise ValueError('PYTHONHASHSEED must match the experiment seed')
    rows = contract.panel(config)
    if args.mode == 'profile':
        pool = train.load_rows(Path(config['dataset_dir']) / 'train.jsonl')
        rows = sorted(pool, key=lambda r: (len(r['answer']), r['width'] * r['height']), reverse=True)[:4]
    runtime = train.load_runtime(config)
    backend, _, scorer, focus, structure, _, load_processor, Ontology = runtime
    import torch
    from transformers import set_seed
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError('Expose one BF16-capable GPU')
    torch.cuda.set_per_process_memory_fraction(.20, 0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(config['sdpa_backend'] == 'flash')
    torch.backends.cuda.enable_math_sdp(config['sdpa_backend'] == 'math')
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    set_seed(config['seed'])
    identity = dict(sampling_contract=contract.sampling_contract(config), fingerprints=contract.fingerprints(config),
                    gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, memory_fraction=.20,
                    sdpa=config['sdpa_backend'], selection='sha256(seed:epoch731:id)',
                    mode=args.mode, ids=[row['id'] for row in rows])
    if args.mode == 'calibrate':
        if args.profile is None:
            raise ValueError('A measured calibration profile is required')
        profile = json.loads(args.profile.read_text())
        keys = ('sampling_contract', 'fingerprints', 'gpu', 'cuda', 'memory_fraction', 'sdpa')
        if not profile['complete'] or not profile['repeated_tokens_exact'] or any(profile[k] != identity[k] for k in keys):
            raise ValueError('Calibration profile mismatch or failed deterministic repeat')
    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / 'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Calibration resume identity changed')
    train.write_json(identity_path, identity)
    report_path = args.output / 'REPORT.json'
    if report_path.exists() and json.loads(report_path.read_text()).get('complete'):
        train.log('calibration_already_complete', mode=args.mode, output=str(args.output))
        return
    source = json.loads(Path(config['sft_config']).read_text())
    processor = load_processor(source)
    ontology = Ontology.load(Path(config['sft_code']) / 'object_ontology_v2.json')
    model = backend.load_policy(source, Path(config['adapter_path']), False)
    signal.signal(signal.SIGTERM, train.request_stop)
    signal.signal(signal.SIGINT, train.request_stop)
    train.write_json(args.output / 'process.json', dict(pid=os.getpid(), output=str(args.output)))
    records = []
    repeated = None
    started = time.perf_counter()
    train.log('calibration_started', mode=args.mode, images=len(rows), generations=config['num_generations'])
    for row in rows:
        record_path = args.output / 'records' / f"{row['id']}.json"
        if record_path.exists():
            records.append(json.loads(record_path.read_text()))
            continue
        if train.STOP:
            break
        if contract.digest(row['image']) != row['image_sha256']:
            raise ValueError('Calibration image changed')
        before = time.perf_counter()
        prefix = backend.prompt_inputs(processor, row)
        if prefix['input_ids'].shape[1] + config['max_new_tokens'] > source['max_length']:
            raise ValueError('Calibration context overflow')
        seed = rollout_seed(config['seed'], 0, row['id'], 0)
        train.sample_seed(torch, seed)
        samples = sample_group(model, processor, prefix, config['max_new_tokens'], config['num_generations'], backend)
        record_repeat = None
        if args.mode == 'profile':
            train.sample_seed(torch, seed)
            again = sample_group(model, processor, prefix, config['max_new_tokens'], config['num_generations'], backend)
            record_repeat = all(torch.equal(a[0], b[0]) and a[1:] == b[1:] for a, b in zip(samples, again))
            if not record_repeat:
                raise AssertionError('Identical calibration seed changed sampled tokens')
            del again
        responses = []
        for ids, answer, terminated in samples:
            rewards = score_components(answer, row, ontology, scorer, focus, structure)
            responses.append(dict(answer=answer, token_ids=ids.tolist(), terminated=bool(terminated),
                                  assessment_reward=rewards['assessment'], rewards=rewards))
        record = dict(id=row['id'], seed=seed, image_sha256=row['image_sha256'],
                      responses=responses, seconds=time.perf_counter() - before,
                      repeated_tokens_exact=record_repeat)
        train.write_json(record_path, record)
        records.append(record)
        correct = sum(r['assessment_reward'] for item in records for r in item['responses'])
        train.write_json(args.output / 'PROGRESS.json', dict(complete=False, completed=len(records), total=len(rows),
                         correct=correct, responses=len(records)*config['num_generations']))
        train.log('calibration_progress', completed=len(records), total=len(rows), id=row['id'],
                  seconds=record['seconds'], peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        del prefix, samples
    complete = len(records) == len(rows)
    correct = sum(r['assessment_reward'] for item in records for r in item['responses'])
    count = sum(len(item['responses']) for item in records)
    repeated = all(r['repeated_tokens_exact'] for r in records) if args.mode == 'profile' else None
    report = dict(**identity, complete=complete, split='train', samples=len(records), responses=count,
                  correct=correct, accuracy=correct/count if count else None, repeated_tokens_exact=repeated,
                  seconds_this_invocation=time.perf_counter()-started,
                  generation_seconds=sum(r['seconds'] for r in records),
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  record_sha256={r['id']: contract.digest(args.output/'records'/f"{r['id']}.json") for r in records})
    train.write_json(report_path, report)
    train.log('calibration_complete' if complete else 'calibration_paused', samples=len(records), accuracy=report['accuracy'])
    if not complete:
        raise SystemExit(130)


if __name__ == '__main__':
    main()
