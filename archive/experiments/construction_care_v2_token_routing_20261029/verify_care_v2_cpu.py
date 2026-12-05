"""Run all regression tests and real-tokenizer routing audits without a GPU or VLM."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time
import unittest

# Set this before importing torch/transformers, including through test discovery.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def log(event, **fields):
    """Emit UTC start/progress/result events suitable for a persistent run log."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **fields)), flush=True)


def sha256(path):
    """Hash local source/tokenizer/rollout evidence without modifying it."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_real_tokenizer(tokenizer, output):
    """Verify known valid/malformed examples and target-only CE with the actual vocabulary."""
    import torch
    from token_credit import build_token_credit_plan, token_credit_loss_arguments
    from assessment_ce import build_assessment_ce_plan, assessment_nll
    template = ('<focus>\nSituation Box: [10, 20, 900, 950]\n</focus>\n'
                '<grounding>\nObject: mobile scaffold; Box: [30, 40, 800, 920]\n'
                'Object: worker; Box: [60, 80, 200, 300]\n</grounding>\n'
                '<answer>\nAssessment: {label}\nSituation: Workers stand on the scaffold.\n'
                'Related objects: mobile scaffold, worker\n</answer>')
    cases = []
    for label in ('Normal', 'Abnormal'):
        text = template.format(label=label)
        ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        plan = build_token_credit_plan(tokenizer, ids, True)
        assert plan.reason in ('ok', 'partial_fallback'), plan.reason
        assert all(role in plan.roles for role in ('assessment', 'object_iou', 'situation_iou', 'shared', 'structure'))
        parts = dict(assessment=-.4, structure=.2, object_iou=.7, situation_iou=.5)
        values, audit = token_credit_loss_arguments(torch.zeros(len(ids)), tokenizer, ids, True, 1., parts)
        for interval in audit['token_intervals']:
            if interval['role'] == 'assessment':
                assert torch.allclose(values[interval['start']:interval['end']], torch.tensor(-.4))
        assert plan.roles[-1] == 'structure'
        for target in ('Normal', 'Abnormal'):
            ce = build_assessment_ce_plan(tokenizer, ids, target)
            assert ce.valid, ce.reason
            assert list(ce.completion_ids[:ce.prefix_length]) == ids[:ce.prefix_length]
            probabilities = torch.zeros(len(ce.completion_ids), requires_grad=True)
            assessment_nll(probabilities, ce).backward()
            expected = torch.zeros_like(probabilities)
            expected[ce.prefix_length:ce.prefix_length + ce.target_length] = -1
            assert torch.equal(probabilities.grad, expected)
        cases.append(dict(label=label, token_ids=ids, audit=audit))
    broken = template.format(label='Normal').replace('</answer>', '')
    ids = tokenizer.encode(broken, add_special_tokens=False)
    assert set(build_token_credit_plan(tokenizer, ids, False).roles) == {'care_v1'}
    (output / 'REAL_TOKENIZER_CASES.json').write_text(json.dumps(cases, indent=2) + '\n')
    log('real_tokenizer_complete', cases=len(cases), reasons=[case['audit']['reason'] for case in cases])
    return dict(cases=len(cases), roles_covered=True, class_ce_checked=True,
                malformed_tail_fallback_checked=True,
                role_counts=dict(sum((Counter(case['audit']['role_counts']) for case in cases), Counter())))


def audit_saved_rollouts(tokenizer, paths, output):
    """Replay a declared bounded sample of historical IDs; never regenerate from text."""
    from token_credit import build_token_credit_plan
    records, elapsed, token_counts = [], [], []
    for path in paths:
        document = json.loads(path.read_text())
        for group in document['records']:
            for response in group['responses']:
                ids = response['generated_token_ids']
                assert len(ids) == response['tokens']
                before = time.perf_counter()
                plan = build_token_credit_plan(tokenizer, ids, response['terminated'])
                seconds = time.perf_counter() - before
                elapsed.append(seconds)
                token_counts.append(len(ids))
                records.append(dict(path=str(path), step=document['step'], image_id=group['id'],
                    candidate_index=response['candidate_index'], tokens=len(ids), reason=plan.reason,
                    role_counts=dict(Counter(plan.roles)),
                    fallback_reason_counts=dict(Counter(reason for reason in plan.reasons if reason != 'ok')),
                    parser_seconds=seconds))
        log('historical_file_audited', path=str(path), cumulative_responses=len(records))
    counts = sum((Counter(record['role_counts']) for record in records), Counter())
    total = sum(counts.values())
    summary = dict(files=[dict(path=str(path), sha256=sha256(path)) for path in paths],
                   responses=len(records), tokens=total, role_counts=dict(counts),
                   response_reason_counts=dict(Counter(record['reason'] for record in records)),
                   fallback_reason_counts=dict(sum((Counter(record['fallback_reason_counts']) for record in records), Counter())),
                   routed_token_fraction=(total - counts['care_v1']) / total if total else None,
                   mean_parser_seconds=sum(elapsed) / len(elapsed) if elapsed else None,
                   max_parser_seconds=max(elapsed) if elapsed else None,
                   min_response_tokens=min(token_counts) if token_counts else None,
                   max_response_tokens=max(token_counts) if token_counts else None,
                   sampling_scope='Explicit selected historical steps; not a population or quality estimate')
    (output / 'HISTORICAL_ROUTING_AUDIT.json').write_text(json.dumps(dict(summary=summary, records=records), indent=2) + '\n')
    return summary


def main():
    """Fail on skipped tests, hash mismatches or any CPU correctness assertion."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rollout-files', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    started = time.perf_counter()
    report = dict(success=False, started_at=datetime.now(timezone.utc).isoformat(), scope='CPU tests and tokenizer only')
    log('cpu_verification_started', output=str(args.output))
    try:
        config = json.loads(args.config.read_text())
        from train import validate_config
        validate_config(config, 'profile')
        import torch
        torch.set_num_threads(1)
        assert not torch.cuda.is_initialized()
        suite = unittest.defaultTestLoader.discover(str(root / 'tests'))
        with (args.output / 'UNIT_TESTS.txt').open('w') as stream:
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        report['unit_tests'] = dict(run=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped))
        if not result.wasSuccessful() or result.skipped:
            raise RuntimeError('CPU tests failed or skipped; inspect UNIT_TESTS.txt')
        log('unit_tests_passed', **report['unit_tests'])
        assert sha256(root / 'tests/fixtures/objective.py') == sha256(Path(config['training_backend']) / 'objective.py')
        assert sha256(root / 'reference/g5_runtime.py') == sha256(root.parent / 'construction_g5_batch_generation_20261001/optimized_runtime.py')
        from transformers import AutoTokenizer, AutoProcessor
        tokenizer = AutoTokenizer.from_pretrained(config['adapter_path'], local_files_only=True)
        source = json.loads(Path(config['sft_config']).read_text())
        processor = AutoProcessor.from_pretrained(source['model_path'], local_files_only=True)
        assert tokenizer.get_vocab() == processor.tokenizer.get_vocab()
        assert tokenizer.special_tokens_map == processor.tokenizer.special_tokens_map
        report['tokenizer'] = audit_real_tokenizer(processor.tokenizer, args.output)
        report['historical_rollouts'] = audit_saved_rollouts(processor.tokenizer, args.rollout_files, args.output)
        # This identity check reads dataset/adapters only; it loads no weights into a model.
        from train import build_identity, canonical_hash
        identity, train_rows, validation_rows = build_identity(config)
        assert str(root / 'token_credit.py') in identity['code']
        assert identity['credit_assignment']['mode'] == 'care_v2_fields_v1'
        report['identity'] = dict(sha256=canonical_hash(identity), credit_assignment=identity['credit_assignment'],
                                  train_samples=len(train_rows), validation_samples=len(validation_rows))
        assert not torch.cuda.is_initialized()
        report.update(success=True, cuda_initialized=False, vlm_loaded=False, training_started=False,
                      gpu_profile_completed=False, cpu_tiny_optimizer_tests=True,
                      unchanged_objective_verified=True, original_runtime_verified=True,
                      source_sha256={str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*.py'))},
                      config_sha256=sha256(args.config),
                      packages={name:importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft', 'numpy')})
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        report.update(seconds=time.perf_counter() - started, finished_at=datetime.now(timezone.utc).isoformat(),
                      process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if sys.platform == 'darwin' else 1024))
        (args.output / 'CPU_VERIFIED.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        log('cpu_verification_complete', success=report['success'], seconds=report['seconds'], output=str(args.output))


if __name__ == '__main__':
    main()
