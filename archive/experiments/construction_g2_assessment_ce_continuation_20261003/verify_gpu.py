"""Bounded real-model checks before permitting the Assessment CE pilot."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def tensor_digest(values):
    """Fingerprint named tensors exactly, including BF16 tensors via raw bytes."""
    h = hashlib.sha256()
    for name, value in sorted(values.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().view(__import__('torch').uint8).numpy().tobytes())
    return h.hexdigest()


def snapshot(model):
    """Copy only trainable LoRA tensors; frozen base/reference weights stay untouched."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def restore(model, weights):
    """Reset the trainable adapter without changing the frozen base or reference."""
    import torch
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in weights:
                parameter.copy_(weights[name].to(parameter.device))
    model.zero_grad(set_to_none=True)


def response_fingerprint(records):
    """Compare scientific outputs while excluding timings and diagnostic-only fields."""
    data = [[(r['id'], c['answer'], c['rewards'], c['advantage']) for c in r['responses']] for r in records]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def select_alpha(windows):
    """Pick a predeclared small CE gradient contribution using training data only."""
    import statistics
    ratios = []
    for item in windows:
        norms = (item['rl_gradient_norm'], item['ce_gradient_norm'])
        if not all(math.isfinite(n) and n > 0 for n in norms) or item['valid_images'] == 0:
            raise ValueError('No informative valid gradient ratio; pilot remains blocked')
        ratios.append(item['ce_gradient_norm'] / item['rl_gradient_norm'])
    if not ratios or not all(math.isfinite(r) for r in ratios):
        raise ValueError('Missing or nonfinite gradient ratios; pilot remains blocked')
    passing = [a for a in (.001, .003, .01, .03, .1)
               if statistics.median(a*r for r in ratios) <= .10 and max(a*r for r in ratios) <= .30]
    if not passing:
        raise ValueError('No candidate satisfies the predeclared gradient bounds')
    # Prefer the original .01/.03/.1 range; smaller fallbacks are only used if necessary.
    return max(passing), ratios


def main():
    """Run token, baseline, gradient, checkpoint-resume and resource checks on GPU 0."""
    import torch
    from transformers import set_seed
    import train
    from core import stable_order
    from optimized_runtime import optimizer_window, baseline_window, configure_checkpointing
    from assessment_ce import build_assessment_ce_plan, assessment_nll
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-optimizer-verification', action='store_true', help='Explicit opt-in: changes only disposable in-memory/test checkpoint adapters')
    args = parser.parse_args()
    if not args.allow_optimizer_verification:
        parser.error('GPU update verification is on hold; explicit opt-in required')
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    train.validate_config(cfg, 'profile')
    identity, rows, _ = train.build_identity(cfg)
    if os.environ.get('PYTHONHASHSEED') != str(cfg['seed']):
        raise ValueError('Explicit PYTHONHASHSEED required')
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose one GPU only')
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
    runtime = train.load_runtime(cfg)
    backend, _, _, _, _, audit, load_processor, Ontology = runtime
    source = json.loads(Path(cfg['sft_config']).read_text())
    processor = load_processor(source)
    ontology = Ontology.load(Path(cfg['sft_code']) / 'object_ontology_v2.json')
    original_files = {n: train.sha256(Path(cfg['adapter_path']) / n) for n in ('adapter_config.json', 'adapter_model.safetensors')}
    token_checks = []
    for predicted in ('Normal', 'Abnormal'):
        answer = ('<focus>\nSituation Box: [10, 20, 900, 950]\n</focus>\n'
                  '<grounding>\nObject: scaffold; Box: [10, 20, 900, 950]\n</grounding>\n'
                  f'<answer>\nAssessment: {predicted}\nSituation: sentinel_future_text\nRelated objects: scaffold\n</answer>')
        ids = processor.tokenizer.encode(answer, add_special_tokens=False)
        for truth in ('normal', 'abnormal'):
            plan = build_assessment_ce_plan(processor.tokenizer, ids, truth)
            if not plan.valid:
                raise AssertionError(f'Real tokenizer rejected canonical field: {plan.reason}')
            lp = torch.zeros(len(plan.completion_ids), requires_grad=True)
            loss = assessment_nll(lp, plan)
            loss.backward()
            expected = torch.zeros_like(lp)
            expected[plan.prefix_length:plan.prefix_length + plan.target_length] = -1
            assert torch.equal(lp.grad, expected)
            decoded = processor.tokenizer.decode(plan.completion_ids, skip_special_tokens=False)
            assert 'sentinel_future_text' not in decoded
            token_checks.append(dict(predicted=predicted, truth=truth, target_text=plan.target_text,
                                     target_ids=list(plan.completion_ids[plan.prefix_length:]),
                                     target_length=plan.target_length, exact_gradient_mask=True))
    train.write_json(args.output/'TOKENIZATION.json', token_checks)
    train.log('gpu_verification_loading', scope='train_only_eight_images', gpu=torch.cuda.get_device_name(0))
    model = backend.load_policy(source, Path(cfg['adapter_path']), True)
    configure_checkpointing(model, cfg['gradient_checkpointing'])
    reference = backend.load_policy(source, Path(cfg['reference_adapter_path']), False)
    assert not any(p.requires_grad for p in reference.parameters())
    audit(model, 'llm_lora', gradients=False)
    initial = snapshot(model)
    reference_lora = {n:p for n,p in reference.named_parameters() if 'lora_' in n}
    ref_hash = tensor_digest(reference_lora)
    ordered = stable_order(rows, cfg['seed'])[:8]
    train.write_json(args.output/'PROBE_MANIFEST.json', [dict(id=r['id'], assessment=r['assessment'], image_sha256=r['image_sha256']) for r in ordered])
    for row in ordered:
        assert train.sha256(Path(row['image'])) == row['image_sha256']
    def optimizer():
        """Create the same fresh AdamW state for each independent verification path."""
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], foreach=False)
    def window(impl, rows_, config_, opt, step):
        """Run one bounded optimizer window and record truthful wall time."""
        started = time.perf_counter()
        result = impl(model, reference, processor, rows_, runtime, ontology, config_, source,
                      opt, step, train.sample_seed, train.log)
        return result, time.perf_counter()-started
    zero_cfg = dict(cfg, assessment_ce_alpha=0.0)
    before = tensor_digest(initial)
    base_result, base_time = window(baseline_window(), ordered[:2], zero_cfg, optimizer(), 1)
    base_hash = tensor_digest(snapshot(model))
    base_response = response_fingerprint(base_result[0])
    restore(model, initial)
    zero_result, zero_time = window(optimizer_window, ordered[:2], zero_cfg, optimizer(), 1)
    assert tensor_digest(snapshot(model)) == base_hash
    assert response_fingerprint(zero_result[0]) == base_response
    assert base_result[1] == zero_result[1] and base_result[2] == zero_result[2]
    train.log('alpha_zero_equivalence_passed', adapter_hash=base_hash)
    probe_cfg = dict(cfg, assessment_ce_alpha=1.0, gradient_probe_only=True)
    gradient_windows, times = [], []
    for n in range(4):
        restore(model, initial)
        result, elapsed = window(optimizer_window, ordered[2*n:2*n+2], probe_cfg, optimizer(), n+1)
        assert tensor_digest(snapshot(model)) == before
        gradient_windows.append(result[3]['assessment_ce'])
        times.append(elapsed)
        train.write_json(args.output/'GRADIENT_PROGRESS.json', dict(windows=gradient_windows, seconds=times))
    alpha, ratios = select_alpha(gradient_windows)
    train.log('ce_coefficient_selected', alpha=alpha, unscaled_ratios=ratios)
    # Disk round trip of adapter/optimizer/RNG, then the exact same second window.
    live_cfg = dict(cfg, assessment_ce_alpha=alpha)
    restore(model, initial)
    opt = optimizer()
    first, first_time = window(optimizer_window, ordered[:2], live_cfg, opt, 1)
    run_hash = train.canonical_hash(dict(identity=identity, verification='ce_resume', alpha=alpha))
    (args.output/'resume_fixture').mkdir()
    checkpoint = backend.save_checkpoint(args.output/'resume_fixture', model, opt, 1, run_hash)
    weights1 = snapshot(model)
    second, second_time = window(optimizer_window, ordered[2:4], live_cfg, opt, 2)
    expected_weights = tensor_digest(snapshot(model))
    expected_responses = response_fingerprint(second[0])
    train.recovery.verify_checkpoint(checkpoint, run_hash)
    # Load the serialized adapter, not only an in-memory copy.
    from peft import load_peft_weights, set_peft_model_state_dict
    adapter_state = load_peft_weights(str(checkpoint), device='cpu')
    set_peft_model_state_dict(model, adapter_state)
    assert tensor_digest(snapshot(model)) == tensor_digest(weights1)
    state = torch.load(checkpoint/'state.pt', map_location='cpu', weights_only=False)
    resumed_opt = optimizer()
    resumed_opt.load_state_dict(state['optimizer'])
    backend.restore_rng(state['rng'])
    resumed, resumed_time = window(optimizer_window, ordered[2:4], live_cfg, resumed_opt, 2)
    assert tensor_digest(snapshot(model)) == expected_weights
    assert response_fingerprint(resumed[0]) == expected_responses
    assert second[1] == resumed[1] and second[2] == resumed[2]
    assert tensor_digest(reference_lora) == ref_hash
    assert original_files == {n:train.sha256(Path(cfg['adapter_path'])/n) for n in original_files}
    report = dict(success=True, identity=identity, alpha=alpha, probe_images=8,
        class_counts={c:sum(r['assessment']==c for r in ordered) for c in ('normal','abnormal')},
        alpha_zero_equal_adapter_and_rollouts=True, exact_disk_resume=True,
        frozen_reference_unchanged=True, source_sft_files_unchanged=True,
        gradient_windows=gradient_windows, unscaled_gradient_ratios=ratios,
        mean_probe_window_seconds=sum(times)/len(times),
        baseline_window_seconds=base_time, ce_window_seconds=(first_time+second_time)/2,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        tokenization=token_checks, gpu=torch.cuda.get_device_name(0),
        limitation='Implementation/resource checks only; no validation performance claim')
    train.write_json(args.output/'VERIFIED.json', report)
    train.log('gpu_verification_complete', **{k:v for k,v in report.items() if k not in ('identity','gradient_windows','tokenization')})

if __name__ == '__main__':
    main()
