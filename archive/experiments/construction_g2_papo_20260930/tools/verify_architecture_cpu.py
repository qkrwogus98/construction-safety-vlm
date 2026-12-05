"""Bounded CPU integration of real Qwen3-VL/PEFT with random tiny weights.

This verifies architecture and probability/gradient plumbing, not 4B GPU training,
performance, task correctness or production checkpoint publication. Only local
config/tokenizer files are read. No original model weights or CUDA context load.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def log(event, **values):
    """Emit bounded JSON progress with an explicit UTC timeline."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **values)), flush=True)


def sha(path):
    """Record exact tested source/config contents rather than only their paths."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_equal(left, right):
    """Compare saved optimizer/model/RNG structures exactly, including tensor dtype."""
    import torch
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(tree_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(tree_equal(a, b) for a, b in zip(left, right))
    return left == right


def build_fixture(config, output):
    """Use a deterministic RGB fixture and the actual local processor/tokenizer."""
    import numpy as np
    import torch
    from PIL import Image
    from modeling import load_processor, load_image
    from common import chat
    source = json.loads(Path(config['sft_config']).read_text())
    source.update(min_pixels=128 * 128, max_pixels=128 * 128)
    processor = load_processor(source)
    yy, xx = np.mgrid[:128, :128]
    raster = np.stack(((xx * 3 + yy) % 256, (xx + yy * 5) % 256, (xx * 7 + yy * 11) % 256), axis=-1).astype('uint8')
    image_path = output / 'fixture.png'
    Image.fromarray(raster).save(image_path)
    row = dict(id='cpu-architecture-fixture', image=str(image_path), prompt='Describe this image.', exif_orientation=1)
    text = processor.apply_chat_template(chat(row, False), tokenize=False, add_generation_prompt=True)
    prefix = dict(processor(text=[text], images=[load_image(row)], return_tensors='pt'))
    assert all(value.device.type == 'cpu' for value in prefix.values())
    return source, processor, row, prefix


def build_models(source):
    """Instantiate the real architecture with a tiny random config and LLM-only LoRA."""
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from modeling import set_training_scope
    conf = Qwen3VLConfig.from_pretrained(source['model_path'], local_files_only=True)
    text = conf.text_config
    text.hidden_size = 64
    text.intermediate_size = 128
    text.num_hidden_layers = 2
    text.num_attention_heads = 2
    text.num_key_value_heads = 2
    text.head_dim = 32
    text.max_position_embeddings = 1024
    text.rope_scaling = {'mrope_interleaved': True, 'mrope_section': [8, 4, 4], 'rope_type': 'default'}
    # transformers 5 carries normalized RoPE parameters as well as legacy config.
    if hasattr(text, 'rope_parameters'):
        text.rope_parameters = dict(text.rope_scaling, rope_theta=5000000.0)
    text.dtype = 'float32'
    vision = conf.vision_config
    vision.depth = 2
    vision.hidden_size = 32
    vision.intermediate_size = 64
    vision.num_heads = 2
    vision.out_hidden_size = 64
    vision.deepstack_visual_indexes = [0, 1]
    vision.dtype = 'float32'
    conf._attn_implementation = 'eager'
    base = Qwen3VLForConditionalGeneration(conf).float()
    setup = dict(training_mode='llm_lora', lora_rank=2, lora_alpha=4, lora_dropout=0.0)
    model = set_training_scope(base, setup).eval()
    model.config.use_cache = False
    reference = copy.deepcopy(model).requires_grad_(False).eval()
    assert not any(p.device.type != 'cpu' for p in model.parameters())
    assert all(('lora_' in name and 'language_model.' in name and 'visual' not in name)
               for name, p in model.named_parameters() if p.requires_grad)
    return model, reference, conf.to_dict()


def worker(config, output, stage):
    """Run one/two tiny optimizer steps or resume step two in a fresh OS process."""
    import torch
    sys.path.insert(0, config['sft_code'])
    sys.path.insert(0, config['training_backend'])
    sys.path.insert(0, str(ROOT))
    import train_grpo as backend
    from objective import grpo_loss
    from optimized_runtime import sample_group
    from papo_masking import masked_prompt_inputs
    from papo_objective import papo_loss
    from modeling import audit_training_scope
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1731)
    source, processor, row, prefix = build_fixture(config, output)
    model, reference, tiny_config = build_models(source)
    trainables = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainables, lr=1e-3)
    initial_frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    reference_initial = {n: p.detach().clone() for n, p in reference.named_parameters()}
    records = []
    begin = 1
    if stage == 'resume':
        state = torch.load(output / 'first.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        records = state['records']
        begin = 2
    end = 1 if stage == 'first' else 2
    for step in range(begin, end + 1):
        started = time.perf_counter()
        samples = sample_group(model, processor, prefix, 4, 4, backend)
        assert len(samples) == 4 and all(0 < len(ids) <= 4 for ids, _, _ in samples)
        masked, mask_audit = masked_prompt_inputs(processor, row, prefix, config['papo'], 1731, step)
        assert not torch.equal(masked['pixel_values'], prefix['pixel_values'])
        assert all(torch.equal(masked[k], prefix[k]) for k in prefix if k != 'pixel_values')
        optimizer.zero_grad(set_to_none=True)
        total_losses, gradient_comparisons = [], []
        for i, (ids, _, _) in enumerate(samples):
            with torch.no_grad():
                masked_logp = backend.response_log_probs(model, masked, ids, 1024)
                reference_logp = backend.response_log_probs(reference, prefix, ids, 1024)
            assert not masked_logp.requires_grad and not reference_logp.requires_grad
            clean = backend.response_log_probs(model, prefix, ids, 1024)
            # Independently index full logits: token at P uses logit at P-1.
            if i == 0:
                backend.reset_rope(model)
                with torch.no_grad():
                    logits = model(**backend.full_inputs(prefix, ids, 1024), use_cache=False).logits
                    start = prefix['input_ids'].shape[1] - 1
                    manual = logits[0, start:start + len(ids)].float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1)
                torch.testing.assert_close(clean.detach(), manual, rtol=1e-6, atol=1e-6)
            rl, _ = grpo_loss(clean, clean.detach(), reference_logp, [-1., 1., -1., 1.][i],
                              clip=config['clip'], beta=config['beta'])
            addition, diagnostics = papo_loss(clean, masked_logp, config['papo'])
            if i == 0:
                perception_only, _ = papo_loss(clean, masked_logp,
                    config['papo'] | {'eta_clean': 0.0, 'eta_masked': 0.0})
                perceptiongrad = torch.autograd.grad(perception_only, trainables, retain_graph=True, allow_unused=False)
                perceptionnorm = float(torch.linalg.vector_norm(torch.cat([g.flatten() for g in perceptiongrad])))
                assert perceptionnorm > 0, 'Masking must produce a nonzero actual perception gradient'
                papograd = torch.autograd.grad(addition, trainables, retain_graph=True, allow_unused=False)
                rlgrad = torch.autograd.grad(rl, trainables, retain_graph=True, allow_unused=False)
                totalgrad = torch.autograd.grad(rl + addition, trainables, retain_graph=True, allow_unused=False)
                paponorm = float(torch.linalg.vector_norm(torch.cat([g.flatten() for g in papograd])))
                assert paponorm > 0 and all(torch.isfinite(g).all() for g in papograd)
                for r, p, combined in zip(rlgrad, papograd, totalgrad):
                    torch.testing.assert_close(combined, r + p, rtol=2e-4, atol=1e-8)
                gradient_comparisons.append(dict(papo_lora_gradient_norm=paponorm,
                    perception_only_lora_gradient_norm=perceptionnorm, combined_equals_rl_plus_papo=True))
            loss = rl + addition
            assert torch.isfinite(loss)
            (loss / 4).backward()
            total_losses.append(float(loss.detach()))
        audit_training_scope(model, 'llm_lora', gradients=True)
        assert all(p.grad is None for p in reference.parameters())
        gradnorm = float(torch.nn.utils.clip_grad_norm_(trainables, 1.0, error_if_nonfinite=True))
        assert gradnorm > 0
        before = [p.detach().clone() for p in trainables]
        optimizer.step()
        assert any(not torch.equal(a, b) for a, b in zip(before, trainables))
        assert all(torch.equal(initial_frozen[n], p) for n, p in model.named_parameters() if n in initial_frozen)
        assert all(torch.equal(reference_initial[n], p) for n, p in reference.named_parameters())
        record = dict(step=step, ids=[ids.tolist() for ids, _, _ in samples], losses=total_losses,
                      gradient_norm=gradnorm, mask=mask_audit, gradient_checks=gradient_comparisons)
        records.append(record)
        log('cpu_architecture_step', stage=stage, step=step, seconds=time.perf_counter()-started,
            loss=sum(total_losses)/4, gradient_norm=gradnorm)
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state(), records=records)
    torch.save(state, output / (stage + '.pt'))
    metadata = dict(stage=stage, model_class=type(model.get_base_model()).__name__,
                    parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=sum(p.numel() for p in trainables),
                    tiny_config=tiny_config, prefix_tokens=prefix['input_ids'].shape[1], image_grid_thw=prefix['image_grid_thw'].tolist(),
                    generated_candidates=4, max_generated_tokens=4, cuda_initialized=torch.cuda.is_initialized(),
                    peak_process_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                    package_versions={name: importlib.metadata.version(name)
                                      for name in ['torch', 'transformers', 'peft', 'numpy', 'Pillow']})
    assert not metadata['cuda_initialized']
    (output / (stage + '.json')).write_text(json.dumps(metadata, indent=2) + '\n')


def main():
    """Run three bounded CPU subprocesses and publish an exact replay certificate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--worker', choices=['first', 'continuous', 'resume'])
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Run explicitly with CUDA_VISIBLE_DEVICES=\'\' to keep GPUs invisible')
    config = json.loads(args.config.read_text())
    if args.worker:
        worker(config, args.output_dir, args.worker)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    tested_sources = [Path(__file__), ROOT/'papo_objective.py', ROOT/'papo_masking.py',
        ROOT/'optimized_runtime.py', args.config, Path(config['training_backend'])/'train_grpo.py',
        Path(config['training_backend'])/'objective.py', Path(config['sft_code'])/'modeling.py',
        Path(config['sft_code'])/'common.py']
    before_hashes = {str(p): sha(p) for p in tested_sources}
    log('cpu_architecture_start', output=str(args.output_dir), scope='tiny random CPU architecture only')
    for stage in ['first', 'continuous', 'resume']:
        command = [sys.executable, str(Path(__file__).resolve()), '--config', str(args.config.resolve()),
                   '--output-dir', str(args.output_dir.resolve()), '--worker', stage]
        env = os.environ | {'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': '',
                            'TOKENIZERS_PARALLELISM': 'false', 'PYTHONHASHSEED': '1731'}
        subprocess.run(command, check=True, env=env, timeout=120)
    import torch
    continuous = torch.load(args.output_dir / 'continuous.pt', map_location='cpu', weights_only=False)
    resumed = torch.load(args.output_dir / 'resume.pt', map_location='cpu', weights_only=False)
    checks = {name + '_exact': tree_equal(continuous[name], resumed[name]) for name in continuous}
    assert all(checks.values()), checks
    metadata = json.loads((args.output_dir / 'continuous.json').read_text())
    after_hashes = {str(p): sha(p) for p in tested_sources}
    assert before_hashes == after_hashes, 'A tested source changed during architecture verification'
    report = dict(success=True, time=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter()-started,
                  scope='Real installed Qwen3VL class, actual local processor, tiny random CPU weights; not 4B GPU verification',
                  exclusions=['BF16/Flash SDPA/CUDA memory', 'full training optimizer_window device dispatch',
                              'production checkpoint publication', 'model quality or 1024-token resource peak'],
                  subprocesses=3, checks=checks, fixture_and_model=metadata,
                  source_sha256=before_hashes)
    (args.output_dir/'ARCHITECTURE_CPU.json').write_text(json.dumps(report, indent=2)+'\n')
    # Large random checkpoints are disposable fixtures. Keep the result and logs.
    for stage in ['first', 'continuous', 'resume']:
        (args.output_dir/(stage+'.pt')).unlink()
    log('cpu_architecture_complete', success=True, seconds=report['seconds'], checks=checks)


if __name__ == '__main__':
    main()
