"""Ordinary assistant-only CE SFT, with profile gates and resumable HF checkpoints."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from common import log, read_rows, write_json, sha
from modeling import SingleImageCollator, load_model, load_processor, audit_training_scope
from monitor import StepMonitor, latest_checkpoint, verify_checkpoint, reconcile_history, preserve_rng
from audit_tokens import audit_identity
from focus_contract import PROMPT_VERSION as FOCUS_PROMPT_VERSION


class Rows(torch.utils.data.Dataset):
    """Return complete rows; the collator selects only approved model-facing fields."""
    def __init__(self, rows):
        """Keep deterministic manifest order."""
        self.rows=rows
    def __len__(self):
        """Return number of examples."""
        return len(self.rows)
    def __getitem__(self, index):
        """Read one example without augmentation or randomness."""
        return self.rows[index]


class TokenMeanTrainer(Trainer):
    """Normalize CE by all valid answer tokens in an accumulation window."""
    def evaluate(self, *args, **kwargs):
        """Keep full validation's loader and callbacks from consuming training RNG."""
        with preserve_rng():
            return super().evaluate(*args, **kwargs)
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Keep image/question labels masked and use the Trainer's accumulation denominator."""
        labels=inputs['labels']
        forward={k:v for k,v in inputs.items() if k!='labels'}
        outputs=model(**forward,use_cache=False)
        shifted=labels[:,1:].contiguous()
        denominator=num_items_in_batch if num_items_in_batch is not None else shifted.ne(-100).sum()
        if int(denominator)<=0:
            raise ValueError('No supervised answer tokens')
        loss=F.cross_entropy(outputs.logits[:,:-1,:].float().reshape(-1,outputs.logits.shape[-1]),
                             shifted.reshape(-1),ignore_index=-100,reduction='sum')/denominator
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite SFT loss')
        return (loss,outputs) if return_outputs else loss


class Progress(TrainerCallback):
    """Record optimizer-step wall time, memory and first-step gradient flow."""
    def __init__(self, output, stop_at=None, training_mode='llm_lora'):
        """Use stop_at only for the controlled resume check, not scheduler length changes."""
        self.output=Path(output)
        self.stop_at=stop_at
        self.start=None
        self.last=None
        self.elapsed=[]
        self.window_examples=[]
        self.micro_count=1
        self.gradient_checked=False
        self.training_mode=training_mode
    def on_train_begin(self,args,state,control,**kwargs):
        """Start timing after model construction."""
        torch.cuda.synchronize()
        self.start=self.last=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        log('training_start',step=state.global_step)
    def on_pre_optimizer_step(self,args,state,control,model=None,**kwargs):
        """Check nonzero adapter gradients while ensuring frozen vision stays gradient-free."""
        if not self.gradient_checked:
            audit_training_scope(model,self.training_mode,gradients=True)
            norms={name:float(p.grad.float().norm()) for name,p in model.named_parameters() if p.grad is not None}
            if not any(v>0 for v in norms.values()):
                raise ValueError('Incorrect gradient scope or no adapter learning signal')
            write_json(self.output/'gradient_audit.json',norms)
            self.gradient_checked=True
    def on_step_begin(self,args,state,control,**kwargs):
        """Exclude previous checkpoint/evaluation time from optimizer-window timing."""
        torch.cuda.synchronize()
        self.last=time.perf_counter()
        self.micro_count=1
    def on_substep_end(self,args,state,control,**kwargs):
        """Count microbatches in partial final windows as well as full windows."""
        self.micro_count+=1
    def on_step_end(self,args,state,control,**kwargs):
        """Log each optimizer step and optionally save a controlled early-stop checkpoint."""
        torch.cuda.synchronize()
        current=time.perf_counter()
        seconds=current-self.last
        self.last=current
        self.elapsed.append(seconds)
        self.window_examples.append(self.micro_count)
        log('optimizer_step',step=state.global_step,seconds=seconds,
            microbatch_examples=self.micro_count,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        if self.stop_at is not None and state.global_step>=self.stop_at:
            control.should_save=True
            control.should_training_stop=True
        return control


def configure_reproducibility(seed):
    """Fail on nondeterministic kernels rather than silently claim reproducibility."""
    if os.environ.get('PYTHONHASHSEED')!=str(seed):
        raise ValueError(f'Launch with PYTHONHASHSEED={seed}')
    set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def main():
    """Audit model/data identity, then profile or run an explicitly requested training job."""
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--mode',choices=['profile','train'],default='profile')
    p.add_argument('--output',required=True)
    p.add_argument('--resume')
    p.add_argument('--profile-report')
    p.add_argument('--stop-after',type=int)
    p.add_argument('--max-steps',type=int,default=4)
    args=p.parse_args()
    if args.max_steps<=0 or (args.stop_after is not None and not 0<args.stop_after<=args.max_steps):
        raise ValueError('Profile max-steps must be positive and stop-after within that horizon')
    config=json.loads(Path(args.config).read_text())
    configure_reproducibility(config['seed'])
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise ValueError('Expose exactly one BF16-capable GPU with CUDA_VISIBLE_DEVICES')
    dataset=Path(config['dataset_dir'])
    manifest=json.loads((dataset/'manifest.json').read_text())
    if sha(dataset/'contract.json')!=manifest['contract_sha256']:
        raise ValueError('Common prompt contract changed after export')
    for split in ['train','validation']:
        if sha(dataset/f'{split}.jsonl')!=manifest['export_sha256'][split]:
            raise ValueError('Prepared data changed after audit')
    rows=read_rows(dataset/'train.jsonl')
    valid=read_rows(dataset/'validation.jsonl')
    if {r['id'] for r in rows}&{r['id'] for r in valid}:
        raise ValueError('Train/validation overlap')
    out=Path(args.output)
    if out.exists() and not args.resume:
        raise ValueError('Output exists: choose a fresh run or explicit --resume checkpoint')
    if args.resume and args.resume!='auto' and Path(args.resume).resolve().parent!=out.resolve():
        raise ValueError('Resume checkpoint must belong to this output directory')
    identity=dict(config=config,source_manifest_sha256=sha(dataset/'manifest.json'),
                  model_revision=json.loads(Path(config['model_lock']).read_text()),
                  source_sha256={name:sha(Path(__file__).parent/name) for name in
                                 ['common.py','modeling.py','train.py','monitor.py','monitor_metrics.py','object_aliases.json','periodic_bert.py','audit_tokens.py']})
    if config.get('initial_adapter_path'):
        adapter=Path(config['initial_adapter_path'])
        required=['adapter_config.json','adapter_model.safetensors']
        if any(not (adapter/name).is_file() for name in required):
            raise ValueError('Initial SFT adapter is missing required files')
        identity['initial_adapter_files_sha256']={name:sha(adapter/name) for name in required}
    if rows and rows[0].get('prompt_version') in {'single_situation_v5_types_no_observation', FOCUS_PROMPT_VERSION}:
        from joint_judge_v5 import code_identity
        identity['v5_dependencies'] = code_identity()
        if rows[0].get('prompt_version') == FOCUS_PROMPT_VERSION:
            identity['focus_contract_sha256'] = sha(Path(__file__).with_name('focus_contract.py'))
        if config.get('bertscore', {}).get('scope') != 'situation_only':
            raise ValueError('V5 requires BERTScore scope=situation_only')
    if config.get('bertscore',{}).get('enabled',False):
        identity['bertscore_model_lock_sha256']=sha(config['bertscore']['model_lock'])
    import importlib.metadata
    identity['packages']={name:importlib.metadata.version(name) for name in ['torch','transformers','peft','accelerate','bert-score']}
    for key in ['monitor_steps','monitor_samples','monitor_max_new_tokens','eval_steps','save_steps']:
        if not isinstance(config.get(key),int) or config[key]<=0:
            raise ValueError(f'{key} must be a positive integer')
    if Path(config['model_path']).resolve()!=Path(identity['model_revision']['snapshot_path']).resolve():
        raise ValueError('Model path does not match the pinned model lock')
    if args.resume:
        if json.loads((out/'run_identity.json').read_text())!=identity:
            raise ValueError('Code, model, configuration or data changed since checkpoint')
        if json.loads((out/'run_control.json').read_text())!={'mode':args.mode,'profile_max_steps':args.max_steps if args.mode=='profile' else None}:
            raise ValueError('Resume must preserve the original mode and scheduler horizon')
        identity_sha=sha(out/'run_identity.json')
        if args.resume=='auto':
            args.resume=latest_checkpoint(out,identity_sha)
        resume_step=verify_checkpoint(args.resume,identity_sha)
        reconcile_history(out/'monitor',resume_step)
        log('resume_verified',checkpoint=args.resume,step=resume_step)
    out.mkdir(parents=True,exist_ok=True)
    if args.mode=='train':
        if not args.profile_report:
            raise ValueError('Real optimizer/memory profile required before full SFT')
        report=json.loads(Path(args.profile_report).read_text())
        if report['identity']!=identity or not report.get('success') or report['fixture_only'] or not report.get('reached_training_horizon'):
            raise ValueError('Profile must pass on this real dataset/model/configuration')
        if args.stop_after:
            raise ValueError('Controlled stop is for profile mode only')
    write_json(out/'run_identity.json',identity)
    write_json(out/'run_control.json',{'mode':args.mode,'profile_max_steps':args.max_steps if args.mode=='profile' else None})
    log('load_start',mode=args.mode,model=config['model_path'],train=len(rows),validation=len(valid))
    processor=load_processor(config)
    collator=SingleImageCollator(processor,config['max_length'])
    monitor=StepMonitor(out,valid,config,processor,collator,
                        interval=config.get('profile_monitor_steps',2) if args.mode=='profile' else None)
    if args.mode=='profile':
        # Long answers and largest images are deliberately included, not only first/easy rows.
        ranked=sorted(rows,key=lambda r:(len(r['answer']),r['width']*r['height']),reverse=True)
        selected={r['id']:r for r in ranked[:8]}
        selected.update({r['id']:r for r in sorted(rows,key=lambda r:r['width']*r['height'],reverse=True)[:8]})
        selected.update({r['id']:r for r in rows[:8]})
        rows=list(selected.values())
    token_audit=[]
    audit_rows=rows+(valid if args.mode=='train' else monitor.rows)
    cached_path=config.get('token_audit_path')
    if args.mode=='train' and cached_path and Path(cached_path).exists():
        cached=json.loads(Path(cached_path).read_text())
        if not cached.get('success') or cached['identity']!=audit_identity(config) or {r['id'] for r in cached['records']}!={r['id'] for r in audit_rows}:
            raise ValueError('Cached token audit differs from current data/processor/code')
        token_audit=cached['records']
        audit_rows=rows[:2]
        log('verified_token_audit_reused',count=len(token_audit),sha256=sha(cached_path))
    # Full training audits all train/validation lengths; profile audits its selected sample.
    for i,row in enumerate(audit_rows,1):
        if sha(row['image'])!=row['image_sha256']:
            raise ValueError('Image bytes changed after export')
        batch=collator.encode(row)
        if not (args.mode=='train' and cached_path and Path(cached_path).exists()):
            token_audit.append(dict(id=row['id'],tokens=batch['input_ids'].numel(),answer_tokens=int(batch['labels'].ne(-100).sum())))
        if i<=2:
            write_json(out/f'mask_example_{i}.json',dict(id=row['id'],supervised_text=processor.tokenizer.decode(batch['labels'][batch['labels']!=-100]),
                       prefix_text=processor.tokenizer.decode(batch['input_ids'][batch['labels']==-100])))
        if i%100==0:
            log('token_audit_progress',done=i,total=len(rows)+(len(valid) if args.mode=='train' else len(monitor.rows)))
    write_json(out/'token_audit.json',token_audit)
    model=load_model(config)
    trainable={n:p.numel() for n,p in model.named_parameters() if p.requires_grad}
    write_json(out/'trainable_parameters.json',trainable)
    progress=Progress(out,args.stop_after,config.get('training_mode','llm_lora'))
    planned_steps=args.max_steps if args.mode=='profile' else math.ceil(len(rows)/config['gradient_accumulation_steps'])*config['epochs']
    if args.resume and resume_step>=planned_steps:
        raise ValueError('Checkpoint already reached the unchanged scheduler horizon')
    training_args=TrainingArguments(
        output_dir=str(out),num_train_epochs=config['epochs'],
        max_steps=args.max_steps if args.mode=='profile' else -1,
        per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        learning_rate=config['learning_rate'],weight_decay=config['weight_decay'],
        lr_scheduler_type='cosine',warmup_steps=math.ceil(planned_steps*config['warmup_ratio']),
        bf16=True,tf32=False,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False},
        optim='adamw_torch',seed=config['seed'],data_seed=config['seed'],
        dataloader_num_workers=0,dataloader_pin_memory=False,remove_unused_columns=False,
        logging_steps=1,report_to=[],save_strategy='steps',
        save_steps=2 if args.mode=='profile' else config['save_steps'],
        save_total_limit=config.get('save_total_limit',3),save_only_model=False,
        eval_strategy='no' if args.mode=='profile' else 'steps',
        eval_steps=config['eval_steps'],prediction_loss_only=True,
        load_best_model_at_end=False,disable_tqdm=True,
        full_determinism=True,restore_callback_states_from_checkpoint=False)
    trainer=TokenMeanTrainer(model=model,args=training_args,train_dataset=Rows(rows),
                            eval_dataset=Rows(valid),data_collator=collator,callbacks=[progress,monitor])
    # Tells Trainer that compute_loss already uses the accumulation-window denominator.
    trainer.model_accepts_loss_kwargs=True
    monitor.install_handlers()
    try:
        result=trainer.train(resume_from_checkpoint=args.resume)
    finally:
        monitor.close()
    artifact='adapter' if config.get('training_mode','llm_lora')=='llm_lora' else 'model'
    trainer.save_model(str(out/artifact))
    processor.save_pretrained(out/artifact)
    trainer.save_state()
    times=progress.elapsed[1:] or progress.elapsed
    example_counts=progress.window_examples[1:] or progress.window_examples
    average=sum(times)/len(times)
    seconds_per_example=sum(times)/sum(example_counts)
    total_steps=math.ceil(manifest['counts']['train']/config['gradient_accumulation_steps'])*config['epochs']
    report=dict(success=True,identity=identity,fixture_only=manifest.get('fixture_only',False),
                mode=args.mode,optimizer_steps=trainer.state.global_step,
                measured_steps=len(progress.elapsed),step_seconds=progress.elapsed,
                profile_sample_count=len(rows),window_examples=progress.window_examples,
                compute_seconds_per_example_after_first=seconds_per_example,
                mean_seconds_after_first=average,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                monitoring_seconds=monitor.evaluation_seconds,
                mean_monitoring_seconds=sum(monitor.evaluation_seconds)/len(monitor.evaluation_seconds) if monitor.evaluation_seconds else None,
                stop_reason=monitor.stop_reason,
                reached_training_horizon=trainer.state.global_step>=planned_steps,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                estimated_train_hours_excluding_io_eval_save=None if manifest.get('fixture_only',False) else seconds_per_example*manifest['counts']['train']*config['epochs']/3600,
                estimate_scope='Optimizer-window sample estimate only; excludes batch preload/audit/loading/evaluation/saving; fixture-only runs have no full-data estimate',
                trainable_parameters=sum(trainable.values()),metrics=result.metrics,
                python=platform.python_version(),torch=torch.__version__)
    write_json(out/'profile_report.json' if args.mode=='profile' else out/'training_report.json',report)
    log('run_complete',**{k:v for k,v in report.items() if k!='identity'})


if __name__=='__main__':
    main()
