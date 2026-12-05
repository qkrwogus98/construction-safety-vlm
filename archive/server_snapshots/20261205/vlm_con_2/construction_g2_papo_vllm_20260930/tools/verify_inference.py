"""Bounded GPU inference/adapter-refresh audit; never constructs an optimizer.

The only parameter perturbation is a temporary in-memory LoRA-B change in the
frozen private model. It is exported only inside the fresh probe output folder,
then restored exactly. Source checkpoints/configuration are never overwritten.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parser():
    """Expose explicit device/resource consent and a bounded generation budget."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--config', type=Path, required=True)
    result.add_argument('--output', type=Path, required=True)
    result.add_argument('--gpu', required=True)
    result.add_argument('--allow-shared-gpu', action='store_true')
    result.add_argument('--max-tokens', type=int, default=64)
    result.add_argument('--perturbation', type=float, default=0.05)
    return result


def hash_file(path):
    """Hash source artifacts before and after the private probe."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    """Publish complete reports atomically without allowing NaN diagnostics."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + '\n')
    temporary.replace(path)


def encode_groups(groups):
    """Store every generated token and behavior logprob for exact rechecks."""
    return [[dict(ids=item['ids'].tolist(), logprobs=item['old_logps'].tolist(),
                  answer=item['answer'], terminated=item['terminated'], seed=item['seed'])
             for item in group] for group in groups]


def compare_groups(left, right):
    """Separate token identity from exact behavior-probability identity."""
    if len(left) != len(right) or any(len(a) != len(b) for a, b in zip(left, right)):
        raise ValueError('Compared groups differ in number of prompts or candidates')
    import torch
    pairs = [(a, b) for ga, gb in zip(left, right) for a, b in zip(ga, gb)]
    return dict(completions=len(pairs),
                tokens_exact=all(torch.equal(a['ids'], b['ids']) for a, b in pairs),
                logprobs_exact=all(torch.equal(a['old_logps'], b['old_logps']) for a, b in pairs),
                answers_exact=all(a['answer'] == b['answer'] for a, b in pairs))


def gpu_snapshot(device):
    """Record full-device occupancy separately from this HF process's allocation."""
    result = subprocess.run(['nvidia-smi', '-i', device,
        '--query-gpu=uuid,memory.used,memory.total,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True, capture_output=True)
    return dict(returncode=result.returncode, gpu=result.stdout.strip(),
                diagnostic=result.stderr.strip())


def run(args):
    """Run clean/repeated/perturbed/restored inference without a training update."""
    if not args.gpu or ',' in args.gpu:
        raise ValueError('Expose one physical GPU index or UUID')
    if args.max_tokens < 1 or not 0 < args.perturbation <= .1:
        raise ValueError('Positive token budget and perturbation in (0,.1] required')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import train
    from vllm_client import start_client, close_client
    from validation import profile_rows
    config = json.loads(args.config.read_text())
    train.validate_config(config, 'profile')
    if args.max_tokens > config['max_new_tokens']:
        raise ValueError('Probe token budget cannot exceed intended training budget')
    guard = train.require_available_gpu(args.allow_shared_gpu)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    events = (output / 'events.jsonl').open('a', buffering=1)

    def log(event, **fields):
        """Persist each stage and echo concise progress to the enclosing tmux log."""
        record = dict(time=time.time(), event=event, **fields)
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        events.write(line + '\n')
        print(line, flush=True)

    interrupted = [False]

    def request_stop(_signum, _frame):
        """Honor interruption between RPCs without killing any GPU process."""
        interrupted[0] = True
        log('stop_requested')

    def boundary():
        """Do not start another inference stage after a cooperative stop request."""
        if interrupted[0] or (output / 'STOP_REQUEST.json').exists():
            raise InterruptedError('Probe stopped cooperatively between inference stages')

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    started = time.monotonic()
    report = dict(success=False, optimizer_constructed=False, optimizer_updates=0,
                  validation_performance_measured=False, gpu_guard=guard,
                  requested_max_tokens=args.max_tokens, same_process_repeat_only=True,
                  separate_process_resume_verified=False, production_modified=False)
    model = None
    changed_parameter = None
    original_parameter = None
    paths = [args.config.resolve(), Path(config['sft_config']),
             Path(config['adapter_path']) / 'adapter_config.json',
             Path(config['adapter_path']) / 'adapter_model.safetensors']
    source_hashes = {str(path): hash_file(path) for path in paths}
    try:
        log('inference_probe_started', config=str(args.config), output=str(output),
            gpu=guard, max_tokens=args.max_tokens)
        report['gpu_before'] = gpu_snapshot(args.gpu)
        runtime = train.load_runtime(config)
        backend, _, _, _, _, _, load_processor, _ = runtime
        source = json.loads(Path(config['sft_config']).read_text())
        rows = train.load_rows(Path(config['dataset_dir']) / 'validation.jsonl')
        selected = profile_rows(rows, 3, config['seed'])
        if len(selected) != 3:
            raise ValueError('Probe requires three distinct validation images')
        report['sample_ids'] = [row['id'] for row in selected]
        report['selection'] = 'long target, largest original raster, stable validation order'
        report['not_worst_case_proof'] = True
        import torch
        from transformers import set_seed
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError('Expected exactly one BF16-capable CUDA device')
        torch.cuda.set_per_process_memory_fraction(config['cuda_memory_fraction'], 0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(config['sdpa_backend'] == 'flash')
        torch.backends.cuda.enable_math_sdp(config['sdpa_backend'] == 'math')
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        set_seed(config['seed'])
        processor = load_processor(source)
        model = backend.load_policy(source, Path(config['adapter_path']), False)
        model.eval()
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError('Probe model must be fully frozen')
        torch.cuda.reset_peak_memory_stats()
        probe_config = copy.deepcopy(config)
        probe_config['max_new_tokens'] = args.max_tokens
        report['configured_training_max_tokens'] = config['max_new_tokens']
        report['probe_config'] = probe_config
        client = start_client(probe_config, source, output, log)
        client.sync(model, 0)

        def generate(label, chosen, count, greedy, version):
            """Persist one deterministic batch with phase time and device occupancy."""
            boundary()
            phase_start = time.monotonic()
            result = client.generate(chosen, processor, backend, source, step=0,
                    count=count, greedy=greedy, expected_version=version)
            atomic_json(output / (label + '.json'), encode_groups(result))
            log('inference_probe_phase_complete', phase=label,
                seconds=time.monotonic()-phase_start,
                prompts=len(chosen), candidates=count, greedy=greedy,
                gpu=gpu_snapshot(args.gpu))
            return result

        sampled = generate('sampled_initial', selected[:2], 4, False, 0)
        sampled_repeat = generate('sampled_repeat', selected[:2], 4, False, 0)
        report['sampled_repeat'] = compare_groups(sampled, sampled_repeat)
        if not all(report['sampled_repeat'][key] for key in
                   ('tokens_exact', 'logprobs_exact', 'answers_exact')):
            raise ValueError('Same-engine seeded generation did not repeat exactly')
        greedy = generate('greedy_initial_partial_batch', selected, 1, True, 0)
        greedy_repeat = generate('greedy_repeat_partial_batch', selected, 1, True, 0)
        report['greedy_repeat'] = compare_groups(greedy, greedy_repeat)
        if not all(report['greedy_repeat'][key] for key in
                   ('tokens_exact', 'logprobs_exact', 'answers_exact')):
            raise ValueError('Same-engine greedy generation did not repeat exactly')
        # Compare likelihoods on the actual vLLM responses. Differences are logged,
        # not hidden by old=current.detach() or mislabelled as engine equivalence.
        gaps = []
        boundary()
        for row, group in zip(selected[:2], sampled):
            prefix = backend.prompt_inputs(processor, row)
            for completion in group:
                with torch.no_grad():
                    hf = backend.response_log_probs(model, prefix,
                            completion['ids'].to('cuda'), source['max_length']).float().cpu()
                old = completion['old_logps']
                if hf.shape != old.shape or not torch.isfinite(hf).all():
                    raise ValueError('HF likelihood shape/finiteness audit failed')
                delta = hf - old
                gaps.append(dict(id=row['id'], tokens=len(hf),
                    mean_abs=float(delta.abs().mean()), max_abs=float(delta.abs().max()),
                    mean_signed=float(delta.mean())))
            del prefix
        report['hf_minus_vllm_logprob_audit'] = gaps
        log('hf_vllm_likelihood_audit_complete', completions=len(gaps),
            max_abs=max(item['max_abs'] for item in gaps))
        # Change one complete LoRA-B tensor in this private model only. A full
        # tensor perturbation makes stale-cache detection observable at BF16.
        candidates = [(name, parameter) for name, parameter in model.named_parameters()
                      if 'lora_B' in name and '.language_model.' in name]
        if not candidates:
            raise ValueError('No language-model LoRA-B tensor available for sync audit')
        name, changed_parameter = sorted(candidates, key=lambda item: item[0])[0]
        original_parameter = changed_parameter.detach().clone()
        with torch.no_grad():
            changed_parameter.add_(args.perturbation)
        if torch.equal(changed_parameter, original_parameter):
            raise ValueError('Requested private perturbation rounded away')
        boundary()
        client.sync(model, 1)
        perturbed = generate('greedy_perturbed', selected, 1, True, 1)
        report['perturbation'] = dict(parameter=name, delta=args.perturbation,
            shape=list(changed_parameter.shape), source_checkpoint_mutated=False,
            comparison=compare_groups(greedy, perturbed))
        if (report['perturbation']['comparison']['tokens_exact'] and
                report['perturbation']['comparison']['logprobs_exact']):
            raise ValueError('Changed adapter produced identical behavior; stale sync or weak probe')
        with torch.no_grad():
            changed_parameter.copy_(original_parameter)
        if not torch.equal(changed_parameter, original_parameter):
            raise ValueError('Private model perturbation could not be restored exactly')
        client.sync(model, 2)
        restored = generate('greedy_restored', selected, 1, True, 2)
        report['restored_adapter'] = compare_groups(greedy, restored)
        if not all(report['restored_adapter'][key] for key in
                   ('tokens_exact', 'logprobs_exact', 'answers_exact')):
            raise ValueError('Restored adapter did not reproduce original engine behavior')
        report['hf_peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
        report['hf_peak_reserved_gib'] = torch.cuda.max_memory_reserved()/2**30
        report['memory_note'] = 'HF frozen model only; no reference/optimizer/backward peak measured'
        report['success'] = True
    except BaseException as error:
        report.update(error=type(error).__name__, reason=str(error))
        log('inference_probe_failed', error=type(error).__name__, reason=str(error))
        raise
    finally:
        if changed_parameter is not None and original_parameter is not None:
            import torch
            with torch.no_grad():
                changed_parameter.copy_(original_parameter)
        close_client()
        after_hashes = {str(path): hash_file(path) for path in paths}
        report['source_hashes'] = source_hashes
        report['source_artifacts_unchanged'] = source_hashes == after_hashes
        if not report['source_artifacts_unchanged']:
            report['success'] = False
        report['elapsed_seconds'] = time.monotonic()-started
        report['gpu_after_worker_close'] = gpu_snapshot(args.gpu)
        atomic_json(output / 'REPORT.json', report)
        log('inference_probe_finished', success=report['success'],
            seconds=report['elapsed_seconds'], output=str(output))
        events.close()
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(run(parser().parse_args()))
