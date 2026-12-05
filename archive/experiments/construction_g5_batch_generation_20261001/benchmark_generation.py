"""Isolated G5 multi-prompt generation, objective, memory and resume checks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def log(event, **values):
    """Record each bounded stage and its resource measurements with UTC time."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **values),
                     allow_nan=False), flush=True)


def save(path, value):
    """Publish complete finite JSON without partially overwriting an artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def tensor_digest(values):
    """Hash exact tensor bytes and names, including BF16 without casting values."""
    import torch
    h = hashlib.sha256()
    for name, value in sorted(values.items()):
        cpu = value.detach().cpu().contiguous()
        h.update(str((name, str(cpu.dtype), tuple(cpu.shape))).encode())
        h.update(cpu.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def weights(model):
    """Own independent CPU copies of only the trainable adapter parameters."""
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def restore(model, state):
    """Reset only the disposable policy adapter before a matched comparison."""
    import torch
    with torch.no_grad():
        for n,p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.device))
    model.zero_grad(set_to_none=True)


def science(result):
    """Compare numerical training results while excluding timing and RNG metadata."""
    records, losses, gradient, audit, _ = result
    selected = [dict(id=r['id'], responses=[{k:c[k] for k in
        ('answer','terminated','tokens','rewards','advantage','kl','clipped_fraction',
         'assessment_localization_credit','generated_token_ids')}
        for c in r['responses']], normalization=r['normalization'],
        conflicts=r['conflicts'], ce=r.get('assessment_ce')) for r in records]
    return dict(records=selected, losses=losses, gradient=gradient,
                batch_audit=audit)


def main():
    """Benchmark frozen generation, prove fixed-rollout equivalence, then check resume."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--original-code', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--phase', choices=('main','resume'), default='main')
    ap.add_argument('--allow-disposable-updates', action='store_true')
    args = ap.parse_args()
    if not args.allow_disposable_updates:
        ap.error('Explicit disposable-update verification opt-in required')
    if args.phase == 'main':
        args.output.mkdir(parents=True, exist_ok=False)
    elif not (args.output/'MAIN_VERIFIED.json').exists():
        ap.error('Successful main phase required')
    import torch
    import train
    import optimized_runtime as new
    import batch_generation as batch
    from core import stable_order, rollout_seed, score_components
    from transformers import set_seed
    cfg = json.loads(args.config.read_text())
    train.validate_config(cfg, 'profile')
    assert cfg['prompts_per_step'] == 2 and cfg['num_generations'] == 4
    assert cfg['prompt_generation_batch_size'] == 2 and cfg['max_new_tokens'] == 1024
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    assert os.environ.get('PYTHONHASHSEED') == str(cfg['seed'])
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'],0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    set_seed(cfg['seed'])
    identity, rows, _ = train.build_identity(cfg)
    original_sha256 = train.sha256(args.original_code/'optimized_runtime.py')
    run_hash = train.canonical_hash(dict(identity=identity,purpose='g5_two_prompt_benchmark_v1',
                                         original_runtime_sha256=original_sha256))
    runtime = train.load_runtime(cfg)
    backend, _, scorer, focus, structure, _, load_processor, Ontology = runtime
    source=json.loads(Path(cfg['sft_config']).read_text())
    processor=load_processor(source)
    ontology=Ontology.load(Path(cfg['sft_code'])/'object_ontology_v2.json')
    ordered=stable_order(rows,cfg['seed'])
    # Include ordinary and deliberately difficult rows; this is not a random accuracy sample.
    candidates=(ordered[:4]+sorted(rows,key=lambda r:len(r['answer']),reverse=True)[:2]
                +sorted(rows,key=lambda r:r['width']*r['height'],reverse=True)[:2]+ordered)
    chosen=list({r['id']:r for r in candidates}.values())[:8]
    assert len(chosen)==8
    for r in chosen:
        assert train.sha256(Path(r['image']))==r['image_sha256']
    manifest=[dict(id=r['id'],scenario=r['scenario'],image_sha256=r['image_sha256']) for r in chosen]
    source_files={str(Path(cfg[k])/n):train.sha256(Path(cfg[k])/n)
                  for k in ('adapter_path','reference_adapter_path')
                  for n in ('adapter_model.safetensors','adapter_config.json')}
    spec=importlib.util.spec_from_file_location('original_g5_serial_runtime',args.original_code/'optimized_runtime.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    serial_cfg=dict(cfg,prompt_generation_batch_size=1,sampling_seed_scheme='group_v1')
    log('benchmark_loading',phase=args.phase,images=len(chosen),full_training=False)
    model=backend.load_policy(source,Path(cfg['adapter_path']),True)
    new.configure_checkpointing(model,cfg['gradient_checkpointing'])
    reference=backend.load_policy(source,Path(cfg['reference_adapter_path']),False)
    ref_hash=tensor_digest({n:p for n,p in reference.named_parameters() if 'lora_' in n})

    def optimizer():
        """Use the existing constant learning rate and AdamW settings unchanged."""
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
            lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],foreach=False)

    def measured(call):
        """Measure synchronized wall time and total allocated/reserved GPU memory."""
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        result=call()
        torch.cuda.synchronize()
        return result,dict(seconds=time.perf_counter()-start,
             peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)

    def window(implementation,selected,configuration,opt,step):
        """Run an isolated complete optimizer window including unchanged CE and reference."""
        return measured(lambda:implementation(model,reference,processor,selected,runtime,ontology,
                         configuration,source,opt,step,train.sample_seed,log))

    if args.phase=='resume':
        expected=json.loads((args.output/'MAIN_VERIFIED.json').read_text())
        assert expected['run_hash']==run_hash and expected['manifest']==manifest
        checkpoint=args.output/'resume_fixture/checkpoint-1'
        train.recovery.verify_checkpoint(checkpoint,run_hash)
        from peft import load_peft_weights,set_peft_model_state_dict
        set_peft_model_state_dict(model,load_peft_weights(str(checkpoint),device='cpu'))
        assert tensor_digest(weights(model))==expected['saved_weights']
        state=torch.load(checkpoint/'state.pt',map_location='cpu',weights_only=False)
        opt=optimizer();opt.load_state_dict(state['optimizer']);backend.restore_rng(state['rng'])
        replay,resources=window(new.optimizer_window,chosen[2:4],cfg,opt,2)
        assert science(replay)==expected['expected_science']
        assert tensor_digest(weights(model))==expected['expected_weights']
        assert source_files==expected['source_files']=={p:train.sha256(Path(p)) for p in source_files}
        assert ref_hash==tensor_digest({n:p for n,p in reference.named_parameters() if 'lora_' in n})
        save(args.output/'PROCESS_RESUME_VERIFIED.json',dict(success=True,resources=resources,
             exact_separate_process_resume=True,full_training_started=False,run_hash=run_hash))
        log('benchmark_resume_complete',**resources)
        return

    save(args.output/'IDENTITY.json',dict(identity=identity,manifest=manifest,source_files=source_files,
                                        original_runtime_sha256=original_sha256))
    prefixes=[]
    for r in chosen:
        p=backend.prompt_inputs(processor,r)
        prefixes.append({k:v.cpu() for k,v in p.items()});del p
    prefix_hash=tensor_digest({f'{i}.{k}':v for i,p in enumerate(prefixes) for k,v in p.items()})
    assert len({tensor_digest(p) for p in prefixes}) == len(prefixes), 'Duplicate benchmark input'
    # Compare our collation with the installed processor, preserving its original setting.
    from common import chat
    from modeling import load_image
    for offset in range(0,len(chosen),2):
        subset=chosen[offset:offset+2]
        original_padding=processor.tokenizer.padding_side
        try:
            processor.tokenizer.padding_side='left'
            texts=[processor.apply_chat_template(chat(r,False),tokenize=False,add_generation_prompt=True) for r in subset]
            official=processor(text=texts,images=[load_image(r) for r in subset],padding=True,return_tensors='pt')
        finally:
            processor.tokenizer.padding_side=original_padding
        packed=batch.pack_prefixes(prefixes[offset:offset+2],processor.tokenizer.pad_token_id)
        assert set(packed)==set(official)
        assert all(torch.equal(packed[k].cpu(),official[k].cpu()) for k in packed)
        assert packed['input_ids'].shape[1]+cfg['max_new_tokens']<=source['max_length']
        base=model.get_base_model()
        expanded_ids,expanded=base._expand_inputs_for_generation(expand_size=4,is_encoder_decoder=False,
            input_ids=packed['input_ids'],**{k:v for k,v in packed.items() if k!='input_ids'})
        assert torch.equal(expanded_ids,packed['input_ids'].repeat_interleave(4,dim=0))
        assert torch.equal(expanded['image_grid_thw'],packed['image_grid_thw'].repeat_interleave(4,dim=0))
        expected_pixels=torch.cat([prefixes[i]['pixel_values'] for i in range(offset,offset+2) for _ in range(4)])
        assert torch.equal(expanded['pixel_values'],expected_pixels)
    log('prefix_and_native_image_expansion_verified',images=8)

    def generate_pair(offset,mode,step,budget=1024):
        """Generate the same two images with original serial or new simultaneous processing."""
        ps=[{k:v.to('cuda') for k,v in p.items()} for p in prefixes[offset:offset+2]]
        ids=[r['id'] for r in chosen[offset:offset+2]]
        if mode=='serial':
            result=[]
            for p,row_id in zip(ps,ids):
                train.sample_seed(torch,rollout_seed(cfg['seed'],step,row_id,0))
                result.append(old.sample_group(model,processor,p,budget,4,backend))
            return result
        seed=batch.window_seed(cfg['seed'],step,ids)
        return batch.sample_prompt_batch(model,processor,ps,budget,4,backend,seed,train.sample_seed)

    generate_pair(0,'batch',9000,8)
    passes=[];frozen={}
    for pass_index,mode in enumerate(('serial','batch','batch','serial'),1):
        torch.cuda.empty_cache()
        records=[];elapsed=[];peaks=[]
        for offset in range(0,8,2):
            outputs,resources=measured(lambda:generate_pair(offset,mode,10000+offset))
            elapsed.append(resources['seconds']);peaks.append(resources)
            for local,completions in enumerate(outputs):
                row=chosen[offset+local]
                if pass_index==1:
                    frozen[tensor_digest(prefixes[offset+local])]=completions
                for candidate,(ids,answer,terminated) in enumerate(completions):
                    records.append(dict(id=row['id'],candidate=candidate,ids=ids.tolist(),answer=answer,
                         terminated=terminated,tokens=len(ids),rewards=score_components(answer,row,ontology,scorer,focus,structure)))
            log('generation_pair_complete',pass_index=pass_index,mode=mode,images_done=offset+2,**resources)
        total=sum(elapsed);token_count=sum(r['tokens'] for r in records)
        entry=dict(mode=mode,seconds=total,images_per_second=8/total,tokens_per_second=token_count/total,
                   generated_tokens=token_count,peak_allocated_gib=max(p['peak_allocated_gib'] for p in peaks),
                   peak_reserved_gib=max(p['peak_reserved_gib'] for p in peaks),records=records)
        save(args.output/f'PASS_{pass_index}.json',entry);passes.append(entry)
    assert passes[0]['records']==passes[3]['records']
    assert passes[1]['records']==passes[2]['records']
    assert tensor_digest({f'{i}.{k}':v for i,p in enumerate(prefixes) for k,v in p.items()})==prefix_hash
    log('generation_reproducibility_verified',serial=True,batch=True)

    # Feed identical sampled IDs into both complete training paths: RNG differences
    # must not hide changes in rewards, normalization, token credit, CE or gradients.
    initial=weights(model)

    def fixed_group(_model,_processor,prefix,*_args):
        """Replay saved generated IDs for one unchanged unpadded image prefix."""
        _model.eval()
        return frozen[tensor_digest(prefix)]

    def fixed_batch(_model,_processor,ps,*_args):
        """Preserve per-image ownership while bypassing only stochastic generation."""
        _model.eval()
        return [frozen[tensor_digest(p)] for p in ps]

    with ExitStack() as stack:
        stack.enter_context(patch.object(old,'sample_group',fixed_group))
        stack.enter_context(patch.object(new,'sample_group',fixed_group))
        stack.enter_context(patch.object(batch,'sample_prompt_batch',fixed_batch))
        if hasattr(new,'sample_prompt_batch'):
            stack.enter_context(patch.object(new,'sample_prompt_batch',fixed_batch))
        original,_=window(old.optimizer_window,chosen[:2],serial_cfg,optimizer(),1)
        original_weights=tensor_digest(weights(model));restore(model,initial)
        serial,_=window(new.optimizer_window,chosen[:2],serial_cfg,optimizer(),1)
        assert science(serial)==science(original) and tensor_digest(weights(model))==original_weights
        restore(model,initial)
        simultaneous,_=window(new.optimizer_window,chosen[:2],cfg,optimizer(),1)
        assert science(simultaneous)==science(original) and tensor_digest(weights(model))==original_weights
    log('fixed_rollout_optimizer_equivalence_verified',exact_weights=True)

    restore(model,initial)
    original_actual,original_resources=window(old.optimizer_window,chosen[:2],serial_cfg,optimizer(),1)
    restore(model,initial);opt=optimizer()
    first,first_resources=window(new.optimizer_window,chosen[:2],cfg,opt,1)
    fixture=args.output/'resume_fixture';fixture.mkdir()
    checkpoint=backend.save_checkpoint(fixture,model,opt,1,run_hash)
    saved_weights=tensor_digest(weights(model))
    second,second_resources=window(new.optimizer_window,chosen[2:4],cfg,opt,2)
    expected_weights=tensor_digest(weights(model));expected_science=science(second)
    save(args.output/'FIRST_WINDOW.json',dict(records=first[0],losses=first[1],batch_audit=first[3],resources=first_resources))
    save(args.output/'SECOND_WINDOW.json',dict(records=second[0],losses=second[1],batch_audit=second[3],resources=second_resources))

    # Force a full token budget only for a memory stress test, never for training.
    pair=max(range(0,8,2),key=lambda i:max(p['input_ids'].shape[1] for p in prefixes[i:i+2]))
    actual_generate=model.generate

    def forced_budget(*a,**kw):
        """Suppress early EOS for this resource-only probe; keep production defaults intact."""
        generation=deepcopy(kw['generation_config']);generation.min_new_tokens=1024
        kw['generation_config']=generation
        return actual_generate(*a,**kw)

    with patch.object(model,'generate',forced_budget):
        stress,stress_resources=measured(lambda:generate_pair(pair,'batch',20000))
    assert all(len(ids)==1024 for group in stress for ids,_,_ in group)
    assert tensor_digest(weights(model))==expected_weights
    assert source_files=={p:train.sha256(Path(p)) for p in source_files}
    assert ref_hash==tensor_digest({n:p for n,p in reference.named_parameters() if 'lora_' in n})
    serial_seconds=statistics.mean(p['seconds'] for p in passes if p['mode']=='serial')
    batch_seconds=statistics.mean(p['seconds'] for p in passes if p['mode']=='batch')
    report=dict(success=True,full_training_started=False,run_hash=run_hash,manifest=manifest,
        source_files=source_files,prefix_processor_equal=True,native_image_expansion_verified=True,
        within_mode_generation_exact=True,fixed_rollout_optimizer_exact=True,
        old_vs_new_generation_exact=sum(a['ids']==b['ids'] for a,b in zip(passes[0]['records'],passes[1]['records'])),
        serial_generation_seconds=serial_seconds,batch_generation_seconds=batch_seconds,
        generation_speedup=serial_seconds/batch_seconds,
        pass_resources=[{k:v for k,v in p.items() if k!='records'} for p in passes],
        actual_windows=dict(serial=original_resources,batch_first=first_resources,batch_second=second_resources),
        stress_1024=dict(resources=stress_resources,images=[r['id'] for r in chosen[pair:pair+2]],responses=8,
                         purpose='forced-length resource probe; not sampled task performance'),
        saved_weights=saved_weights,expected_weights=expected_weights,expected_science=expected_science,
        source_and_reference_unchanged=True,separate_process_resume_pending=True,
        limitation='Eight selected train images; different sampling streams; no accuracy or full-dataset VRAM claim')
    save(args.output/'MAIN_VERIFIED.json',report)
    log('benchmark_main_complete',generation_speedup=report['generation_speedup'],stress_resources=stress_resources)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        log('benchmark_failed',error=type(exc).__name__,reason=str(exc))
        raise
