"""Bounded GPU verification before adopting the optimized common runtime."""
from pathlib import Path
import argparse
import gc
import json
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from optimized_runtime import configure_checkpointing, sample_group


def sync_time(torch):
    """Measure completed GPU work, not asynchronous dispatch time."""
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    """Test actual gradients, generation replay, and the longest allowed completion."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/'config_separate_norm_1epoch.json').read_text())
    runtime = train.load_runtime(config)
    backend, loss_fn, _, _, _, _, load_processor, _ = runtime
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.set_per_process_memory_fraction(config['cuda_memory_fraction'])
    train.sample_seed(torch, config['seed'])
    source = json.loads(Path(config['sft_config']).read_text())
    processor = load_processor(source)
    model = backend.load_policy(source, Path(config['adapter_path']), True)
    reference = backend.load_policy(source, Path(config['adapter_path']), False)
    params = [p for p in model.parameters() if p.requires_grad]
    rows = train.load_rows(Path(config['dataset_dir'])/'train.jsonl')
    hard = max(rows, key=lambda r: (len(r['answer']), r['width']*r['height']))
    prefix = backend.prompt_inputs(processor, hard)
    train.log('benchmark_start', image=hard['id'], prefix_tokens=prefix['input_ids'].shape[1])
    report = dict(image=hard['id'], prefix_tokens=prefix['input_ids'].shape[1], generation=[], gradient_checks=[], stress=[])
    # Full-budget sampled generation twice under the same seed (no parameter updates).
    outputs = []
    for repetition in range(2):
        train.sample_seed(torch, 91357)
        start = sync_time(torch)
        samples = sample_group(model, processor, prefix, 640, 4, backend)
        seconds = sync_time(torch)-start
        outputs.append([ids.tolist() for ids, _, _ in samples])
        item = dict(mode='batched', repetition=repetition, seconds=seconds,
                    tokens=[len(ids) for ids, _, _ in samples], terminated=[end for _, _, end in samples],
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        report['generation'].append(item)
        train.log('generation_benchmark', **item)
    report['generation_replay_exact'] = outputs[0] == outputs[1]
    if not report['generation_replay_exact']:
        raise AssertionError('Batched generation failed exact seed replay')
    # Serial time is a throughput observation, not an identical-output speed claim.
    start = sync_time(torch)
    serial_lengths = []
    for n in range(4):
        train.sample_seed(torch, 91357+n)
        ids, _, _ = backend.sample(model, processor, prefix, 640, True)
        serial_lengths.append(len(ids))
    item = dict(mode='serial', seconds=sync_time(torch)-start, tokens=serial_lengths)
    report['generation'].append(item)
    train.log('generation_benchmark', **item)
    ids = torch.tensor(outputs[0][0], device='cuda')
    # Verify loss, all LoRA gradients, and one AdamW update with/without old forward.
    initial = [p.detach().cpu().clone() for p in params]
    for checkpointing in [True, False]:
        configure_checkpointing(model, checkpointing)
        records = []
        for explicit_old in [True, False]:
            with torch.no_grad():
                for p, value in zip(params, initial):
                    p.copy_(value)
            model.zero_grad(set_to_none=True)
            optimizer = torch.optim.AdamW(params, lr=config['learning_rate'], weight_decay=config['weight_decay'], foreach=False)
            start = sync_time(torch)
            model.eval()
            with torch.no_grad():
                ref = backend.response_log_probs(reference, prefix, ids, source['max_length'])
                old = backend.response_log_probs(model, prefix, ids, source['max_length']) if explicit_old else None
            model.train()
            current = backend.response_log_probs(model, prefix, ids, source['max_length'])
            discrepancy = float((current.detach()-old).abs().max()) if old is not None else 0.
            loss, _ = loss_fn(current, old if old is not None else current.detach(), ref, .75, config['clip'], config['beta'])
            loss.backward()
            gradients = [p.grad.detach().cpu().clone() for p in params]
            norm = torch.nn.utils.clip_grad_norm_(params, config['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step()
            records.append(dict(loss=float(loss.detach()), gradients=gradients,
                                updated=[p.detach().cpu().clone() for p in params],
                                seconds=sync_time(torch)-start, discrepancy=discrepancy, norm=float(norm)))
            del optimizer, current, old, ref, loss
        a, b = records
        item = dict(checkpointing=checkpointing, explicit_seconds=a['seconds'], shortcut_seconds=b['seconds'],
                    old_current_logprob_max_difference=a['discrepancy'], loss_abs_difference=abs(a['loss']-b['loss']),
                    gradients_exact=all(torch.equal(x,y) for x,y in zip(a['gradients'],b['gradients'])),
                    update_exact=all(torch.equal(x,y) for x,y in zip(a['updated'],b['updated'])),
                    max_gradient_abs_difference=max(float((x-y).abs().max()) for x,y in zip(a['gradients'],b['gradients'])))
        report['gradient_checks'].append(item)
        train.log('old_policy_equivalence', **item)
        if not item['gradients_exact'] or not item['update_exact'] or item['loss_abs_difference'] != 0:
            raise AssertionError('Old-forward removal changed the actual optimizer update')
        del records,a,b
    with torch.no_grad():
        for p, value in zip(params, initial): p.copy_(value)
    # Stress BOTH high-resolution and long-target inputs, 640 response tokens.
    stress_rows = list({r['id']:r for r in [hard, max(rows,key=lambda r:r['width']*r['height'])]}.values())
    for row in stress_rows:
        prefix = backend.prompt_inputs(processor, row)
        completion = torch.tensor((outputs[0][0]*20)[:640], device='cuda')
        for checkpointing in [True, False]:
            configure_checkpointing(model, checkpointing)
            for repeat in range(2):
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                model.train()
                start = sync_time(torch)
                current = backend.response_log_probs(model, prefix, completion, source['max_length'])
                with torch.no_grad(): ref = backend.response_log_probs(reference,prefix,completion,source['max_length'])
                loss,_ = loss_fn(current,current.detach(),ref,.75,config['clip'],config['beta'])
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
                seconds=sync_time(torch)-start
                item=dict(image=row['id'], checkpointing=checkpointing, repetition=repeat,
                          prefix_tokens=prefix['input_ids'].shape[1], response_tokens=len(completion),
                          seconds=seconds,gradient_norm=float(norm),
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                report['stress'].append(item)
                train.log('checkpointing_stress',**item)
                del current,ref,loss
    report['success']=True
    report['code_sha256']={p.name:train.sha256(p) for p in root.glob('*.py')}
    train.write_json(args.output/'REPORT.json',report)
    train.log('benchmark_complete',success=True)

if __name__ == '__main__':
    main()
