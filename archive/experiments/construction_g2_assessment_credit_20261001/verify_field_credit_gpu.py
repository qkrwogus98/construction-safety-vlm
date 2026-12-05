"""Bounded GPU equivalence/resource/resume tests; never starts the full experiment."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def digest_tensors(values):
    """Hash named tensor bytes, including BF16, without retaining GPU tensors."""
    import torch
    h = hashlib.sha256()
    for name, value in sorted(values.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def snapshot(model):
    """Copy only the test policy's trainable parameters to CPU."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def restore(model, weights):
    """Reset the disposable policy between matched verification conditions."""
    import torch
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in weights:
                parameter.copy_(weights[name].to(parameter.device))
    model.zero_grad(set_to_none=True)


def scientific_fingerprint(result):
    """Exclude timing/audit additions but include outputs, rewards, loss and gradient."""
    records, losses, norm, audit, _ = result
    data = dict(responses=[[(r['id'], c['answer'], c['rewards'], c['advantage'])
                           for c in r['responses']] for r in records],
                losses=losses, gradient_norm=norm,
                ce=audit.get('assessment_ce'))
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def main():
    """Run a few disposable optimizer windows or independently replay a saved window."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original-code', type=Path, required=True)
    parser.add_argument('--phase', choices=('main', 'resume'), default='main')
    parser.add_argument('--allow-disposable-updates', action='store_true')
    args = parser.parse_args()
    if not args.allow_disposable_updates:
        parser.error('Explicit opt-in required for isolated optimizer verification')
    import torch
    import train
    from core import stable_order
    from optimized_runtime import optimizer_window, configure_checkpointing
    from transformers import set_seed
    cfg = json.loads(args.config.read_text())
    train.validate_config(cfg, 'profile')
    if cfg.get('assessment_localization_credit') is not True:
        raise ValueError('Use the field-credit configuration')
    if cfg['assessment_ce_alpha'] != .001:
        raise ValueError('This test must preserve the approved CE coefficient')
    if cfg['sdpa_backend'] != 'flash':
        raise ValueError('This verifier is explicitly limited to the approved flash configuration')
    if args.phase == 'main':
        args.output.mkdir(parents=True, exist_ok=False)
    elif not (args.output / 'MAIN_VERIFIED.json').exists():
        raise ValueError('Main verification must complete first')
    if os.environ.get('PYTHONHASHSEED') != str(cfg['seed']):
        raise ValueError('Explicit PYTHONHASHSEED required')
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU')
    torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'], 0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    set_seed(cfg['seed'])
    identity, rows, _ = train.build_identity(cfg)
    run_hash = train.canonical_hash(dict(identity=identity, purpose='field_credit_bounded_gpu_test'))
    runtime = train.load_runtime(cfg)
    backend, _, _, _, _, audit_scope, load_processor, Ontology = runtime
    source = json.loads(Path(cfg['sft_config']).read_text())
    processor = load_processor(source)
    ontology = Ontology.load(Path(cfg['sft_code']) / 'object_ontology_v2.json')
    from assessment_credit import build_assessment_span
    token_checks = []
    for label in ('Normal', 'Abnormal'):
        text = ('<focus>\nSituation Box: [10, 20, 900, 950]\n</focus>\n'
                '<grounding>\nObject: worker; Box: [10, 20, 900, 950]\n</grounding>\n'
                f'<answer>\nAssessment: {label}\nSituation: unchanged\nRelated objects: worker\n</answer>')
        ids = processor.tokenizer.encode(text, add_special_tokens=False)
        span = build_assessment_span(processor.tokenizer, ids, True)
        assert span.valid, span.reason
        assert span.token_text.strip() == label
        token_checks.append(dict(label=label, token_start=span.token_start,
                                 token_end=span.token_end, token_text=span.token_text,
                                 token_ids=ids[span.token_start:span.token_end]))
    ordered = stable_order(rows, cfg['seed'])
    # Cover both one-/two-token classes and two difficult scenario families.
    selected = [next(r for r in ordered if r['scenario'] == s)
                for s in ('N-23', 'Y-23', 'N-28', 'Y-28')]
    manifest = [dict(id=r['id'], scenario=r['scenario'], image_sha256=r['image_sha256']) for r in selected]
    for row in selected:
        if train.sha256(Path(row['image'])) != row['image_sha256']:
            raise ValueError('Probe image hash mismatch')
    inputs = {str(Path(cfg[key]) / name): train.sha256(Path(cfg[key]) / name)
              for key in ('adapter_path', 'reference_adapter_path')
              for name in ('adapter_config.json', 'adapter_model.safetensors')}
    train.log('field_credit_gpu_loading', phase=args.phase, images=4,
              gpu=torch.cuda.get_device_name(0), scope='implementation_checks_not_performance')
    model = backend.load_policy(source, Path(cfg['adapter_path']), True)
    configure_checkpointing(model, cfg['gradient_checkpointing'])
    reference = backend.load_policy(source, Path(cfg['reference_adapter_path']), False)
    assert not any(p.requires_grad for p in reference.parameters())
    audit_scope(model, 'llm_lora', gradients=False)
    ref_hash = digest_tensors({n: p for n, p in reference.named_parameters() if 'lora_' in n})

    def optimizer():
        """Use identical fresh AdamW settings for matched conditions."""
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], foreach=False)

    def window(implementation, batch, configuration, opt, step):
        """Measure synchronized time and memory for a bounded optimizer window."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = implementation(model, reference, processor, batch, runtime, ontology,
                                configuration, source, opt, step, train.sample_seed, train.log)
        torch.cuda.synchronize()
        resources = dict(seconds=time.perf_counter()-started,
                         peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                         peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        return result, resources

    if args.phase == 'main':
        train.write_json(args.output / 'PROBE_MANIFEST.json', manifest)
        train.write_json(args.output / 'IDENTITY.json', identity)
        initial = snapshot(model)
        spec = importlib.util.spec_from_file_location('original_assessment_ce_runtime', args.original_code/'optimized_runtime.py')
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        disabled = dict(cfg, assessment_localization_credit=False)
        original, original_resources = window(old.optimizer_window, selected[:2], disabled, optimizer(), 1)
        expected_off = digest_tensors(snapshot(model))
        restore(model, initial)
        off, off_resources = window(optimizer_window, selected[:2], disabled, optimizer(), 1)
        assert digest_tensors(snapshot(model)) == expected_off, 'Feature-off adapter mismatch'
        assert scientific_fingerprint(off) == scientific_fingerprint(original), 'Feature-off objective mismatch'
        train.log('field_credit_off_equivalence_passed')
        restore(model, initial)
        opt = optimizer()
        first, first_resources = window(optimizer_window, selected[:2], cfg, opt, 1)
        enabled_weights = digest_tensors(snapshot(model))
        # Sampling precedes the update; enabled and disabled must see identical candidates.
        old_outputs = [[c['answer'] for c in r['responses']] for r in original[0]]
        new_outputs = [[c['answer'] for c in r['responses']] for r in first[0]]
        assert old_outputs == new_outputs, 'Feature changed candidate generation'
        credits = [c['assessment_localization_credit'] for r in first[0] for c in r['responses']]
        applied = [c for c in credits if c.get('modified_tokens', 0) > 0]
        nonzero = [c for c in applied if abs(c.get('removed_localization_credit', 0.0)) > 1e-10]
        assert applied and nonzero, 'Probe did not exercise a nonzero class-credit change'
        assert enabled_weights != expected_off, 'Nonzero field-credit change produced no adapter difference'
        train.write_json(args.output/'FIRST_WINDOW.json', dict(records=first[0], losses=first[1],
                         gradient_norm=first[2], batch_audit=first[3], resources=first_resources))
        fixture = args.output / 'resume_fixture'
        fixture.mkdir()
        checkpoint = backend.save_checkpoint(fixture, model, opt, 1, run_hash)
        saved_weights = digest_tensors(snapshot(model))
        second, second_resources = window(optimizer_window, selected[2:], cfg, opt, 2)
        expected_weights = digest_tensors(snapshot(model))
        expected_result = scientific_fingerprint(second)
        train.write_json(args.output/'SECOND_WINDOW.json', dict(records=second[0], losses=second[1],
                         gradient_norm=second[2], batch_audit=second[3], resources=second_resources))
        train.recovery.verify_checkpoint(checkpoint, run_hash)
        from peft import load_peft_weights, set_peft_model_state_dict
        set_peft_model_state_dict(model, load_peft_weights(str(checkpoint), device='cpu'))
        assert digest_tensors(snapshot(model)) == saved_weights
        state = torch.load(checkpoint/'state.pt', map_location='cpu', weights_only=False)
        opt2 = optimizer()
        opt2.load_state_dict(state['optimizer'])
        backend.restore_rng(state['rng'])
        replay, replay_resources = window(optimizer_window, selected[2:], cfg, opt2, 2)
        assert digest_tensors(snapshot(model)) == expected_weights
        assert scientific_fingerprint(replay) == expected_result
        report = dict(success=True, full_training_started=False, gpu=torch.cuda.get_device_name(0),
                      probe_manifest=manifest, source_files=inputs, run_hash=run_hash,
                      flag_off_matches_original_ce=True, sampling_unchanged=True,
                      enabled_update_differs=True, real_tokenizer_cases=token_checks,
                      span_coverage=dict(responses=len(credits), applied=len(applied),
                                         nonzero_localization=len(nonzero),
                                         observed_classes=sorted({c['label'] for c in applied})),
                      same_process_disk_resume_exact=True, saved_weights=saved_weights,
                      expected_weights=expected_weights, expected_result=expected_result,
                      resources=dict(original=original_resources, flag_off=off_resources,
                                     enabled_first=first_resources, enabled_second=second_resources,
                                     replay=replay_resources),
                      limitation='Four training images; not a speed benchmark or worst-case VRAM bound; no accuracy claim')
        assert inputs == {p: train.sha256(Path(p)) for p in inputs}
        assert ref_hash == digest_tensors({n: p for n,p in reference.named_parameters() if 'lora_' in n})
        report.update(source_adapters_unchanged=True, frozen_reference_unchanged=True)
        train.write_json(args.output/'MAIN_VERIFIED.json', report)
        train.log('field_credit_gpu_main_complete', success=True, full_training_started=False)
    else:
        expected = json.loads((args.output/'MAIN_VERIFIED.json').read_text())
        assert expected['run_hash'] == run_hash, 'Changed code/config cannot resume verification'
        assert expected['probe_manifest'] == manifest
        checkpoint = args.output/'resume_fixture/checkpoint-1'
        train.recovery.verify_checkpoint(checkpoint, run_hash)
        from peft import load_peft_weights, set_peft_model_state_dict
        set_peft_model_state_dict(model, load_peft_weights(str(checkpoint), device='cpu'))
        assert digest_tensors(snapshot(model)) == expected['saved_weights']
        state = torch.load(checkpoint/'state.pt', map_location='cpu', weights_only=False)
        opt = optimizer()
        opt.load_state_dict(state['optimizer'])
        backend.restore_rng(state['rng'])
        replay, resources = window(optimizer_window, selected[2:], cfg, opt, 2)
        assert digest_tensors(snapshot(model)) == expected['expected_weights']
        assert scientific_fingerprint(replay) == expected['expected_result']
        assert inputs == expected['source_files'] == {p:train.sha256(Path(p)) for p in inputs}
        assert ref_hash == digest_tensors({n:p for n,p in reference.named_parameters() if 'lora_' in n})
        train.write_json(args.output/'PROCESS_RESUME_VERIFIED.json', dict(success=True,
                         separate_process_resume_exact=True, run_hash=run_hash,
                         resources=resources, full_training_started=False))
        train.log('field_credit_gpu_process_resume_complete', success=True, **resources)


if __name__ == '__main__':
    main()
