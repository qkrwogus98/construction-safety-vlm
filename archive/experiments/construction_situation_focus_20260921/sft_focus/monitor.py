"""Validation generation, durable step records and safe optimizer-boundary stopping."""
import csv
import hashlib
import json
import random
import re
import signal
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import TrainerCallback
from common import chat, log, sha, write_json, prediction_coordinate_mode
from modeling import load_image
from monitor_metrics import parse_legacy_objects, maximum_matches
from periodic_bert import PeriodicBERT
from focus_contract import PROMPT_VERSION as FOCUS_PROMPT_VERSION, focus_metrics


def timestamp():
    """Record UTC wall time independently of the logical optimizer step."""
    return datetime.now(timezone.utc).isoformat()


def choose_monitor(rows, size, seed):
    """Fix a balanced validation-only subset using hashed IDs, independent of file order."""
    if size < 2 or size % 2:
        raise ValueError('monitor_samples must be positive, even and at least two')
    selected = []
    for status in ('normal', 'abnormal'):
        pool = sorted((r for r in rows if r['assessment'] == status),
                      key=lambda r: hashlib.sha256(f'{seed}:{r["id"]}'.encode()).hexdigest())
        if len(pool) < size // 2:
            raise ValueError('Insufficient validation examples of both states')
        if all('scenario' in row for row in pool):
            # Round-robin across seed-ranked scenarios before selecting a second image.
            buckets={s:[r for r in pool if r['scenario']==s] for s in sorted({r['scenario'] for r in pool},
                key=lambda s:hashlib.sha256(f'{seed}:{s}'.encode()).hexdigest())}
            pool=[bucket[depth] for depth in range(max(map(len,buckets.values()))) for bucket in buckets.values() if depth<len(bucket)]
        selected.extend(pool[:size // 2])
    return selected


@contextmanager
def preserve_rng():
    """Prevent evaluation or generation from consuming the training random stream."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count()))
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def mark_checkpoint(path, identity_sha):
    """Publish a completion marker only after all resume-critical files have been written."""
    path = Path(path)
    required = ['optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','training_args.bin']
    if (path/'adapter_config.json').exists():
        required+=['adapter_model.safetensors','adapter_config.json']
    elif (path/'model.safetensors.index.json').exists():
        index=json.loads((path/'model.safetensors.index.json').read_text())
        shards=sorted(set(index['weight_map'].values()))
        if any(Path(name).name!=name for name in shards):
            raise ValueError('Unsafe full-model checkpoint shard path')
        required+=['config.json','model.safetensors.index.json',*shards]
    else:
        required+=['config.json','model.safetensors']
    hashes = {name: sha(path / name) for name in required}
    step = json.loads((path / 'trainer_state.json').read_text())['global_step']
    if path.name != f'checkpoint-{step}':
        raise ValueError('Checkpoint folder and saved global step disagree')
    write_json(path / 'COMPLETE.json', dict(step=step, identity_sha256=identity_sha,
                                          files_sha256=hashes, time=timestamp()))


def verify_checkpoint(path, identity_sha):
    """Reject partial/corrupted checkpoints before restoring optimizer/RNG state."""
    path = Path(path)
    marker = json.loads((path / 'COMPLETE.json').read_text())
    if marker['identity_sha256'] != identity_sha or path.name != f'checkpoint-{marker["step"]}':
        raise ValueError('Checkpoint identity mismatch')
    for name, expected in marker['files_sha256'].items():
        if Path(name).name != name or sha(path / name) != expected:
            raise ValueError('Checkpoint file checksum mismatch')
    return marker['step']


def latest_checkpoint(output, identity_sha):
    """Choose the newest complete, checksum-valid checkpoint; log skipped partial saves."""
    paths = sorted((p for p in Path(output).glob('checkpoint-*')
                    if re.fullmatch(r'checkpoint-\d+', p.name)),
                   key=lambda p: int(p.name.split('-')[-1]), reverse=True)
    for path in paths:
        try:
            verify_checkpoint(path, identity_sha)
            return str(path.resolve())
        except (OSError, ValueError, KeyError) as exc:
            log('checkpoint_skipped', path=str(path), reason=str(exc))
    raise ValueError('No complete compatible checkpoint; cannot resume')


def rebuild_csv(directory):
    """Rebuild one compact curve from committed per-step JSON files without duplicate steps."""
    directory = Path(directory)
    rows = []
    for path in sorted(directory.glob('step-*.json')):
        if not re.fullmatch(r'step-\d+\.json', path.name):
            continue
        record = json.loads(path.read_text())
        metric = record.get('validation', {})
        training = record.get('training', {})
        rows.append(dict(step=record['step'], train_loss=training.get('loss'),
                         learning_rate=training.get('learning_rate'),
                         validation_loss=metric.get('answer_token_loss'),
                         status_accuracy_diagnostic=metric.get('status_accuracy'),
                         name_iou_05=metric.get('recall_05'), name_iou_075=metric.get('recall_075'),
                         focus_format_accuracy=metric.get('focus_format_accuracy'),
                         focus_mean_iou=metric.get('focus_mean_iou'),
                         focus_iou_05=metric.get('focus_iou_05'),
                         bertscore_raw_f1=metric.get('bertscore',{}).get('mean_raw_f1') if isinstance(metric.get('bertscore'),dict) else None,
                         bertscore_rescaled_f1=metric.get('bertscore',{}).get('mean_rescaled_f1') if isinstance(metric.get('bertscore'),dict) else None,
                         evaluation_seconds=metric.get('seconds'),
                         full_validation_loss=record.get('full_validation', {}).get('eval_loss')))
    path = directory / 'curve.csv'
    if rows:
        with path.with_suffix('.tmp').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix('.tmp').replace(path)


def reconcile_history(directory, checkpoint_step):
    """Archive observations after the restored checkpoint instead of mixing abandoned updates."""
    directory = Path(directory)
    archive = directory / f'rolled_back_{time.time_ns()}'
    for path in sorted(directory.glob('step-*')):
        match = re.fullmatch(r'step-(\d+)\.(json|predictions\.json|bertscore\.json)', path.name)
        if match and int(match.group(1)) > checkpoint_step:
            archive.mkdir(exist_ok=True)
            path.rename(archive / path.name)
    rebuild_csv(directory)


class StepMonitor(TrainerCallback):
    """Evaluate fixed validation examples and save a complete state on graceful stop."""
    def __init__(self, output, rows, config, processor, collator, interval=None):
        """Freeze subset and exact-name mapping before any optimizer updates."""
        self.output = Path(output)
        self.directory = self.output / 'monitor'
        self.directory.mkdir(exist_ok=True)
        self.rows = choose_monitor(rows, config['monitor_samples'], config['seed'])
        if len({prediction_coordinate_mode(r) for r in rows})!=1:
            raise ValueError('Mixed prediction coordinate contracts in validation')
        self.config, self.processor, self.collator = config, processor, collator
        versions={r.get('prompt_version') for r in rows}
        self.focus = versions == {FOCUS_PROMPT_VERSION}
        self.v5 = versions <= {'single_situation_v5_types_no_observation', FOCUS_PROMPT_VERSION}
        if not self.v5:
            raise ValueError(f'Unsupported validation prompt versions: {sorted(versions)}')
        if self.v5 and config.get('bertscore', {}).get('scope') != 'situation_only':
            raise ValueError('V5 monitoring requires Situation-only BERTScore')
        self.interval=interval or config['monitor_steps']
        self.bert=None
        self.aliases = json.loads((Path(__file__).parent / 'object_aliases.json').read_text())
        if not isinstance(self.aliases, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) or
                k != ' '.join(k.lower().split()) or v != ' '.join(v.lower().split())
                for k, v in self.aliases.items()):
            raise ValueError('Aliases must be an audited lowercase/whitespace-normalized string map')
        self.stop_reason = None
        self.evaluation_seconds = []
        self.old_handlers = {}
        manifest = dict(ids=[r['id'] for r in self.rows], split='validation', seed=config['seed'],
                        selection='seed-ranked scenarios then round-robin images; equal normal/abnormal counts',
                        aliases=self.aliases, interpretation='fixed development monitor, not a test estimate',
                        coordinate_space=self.rows[0]['coordinate_space'],
                        parsed_object_coordinate_space='original_pixels_xyxy')
        path = self.directory / 'subset.json'
        if self.v5:
            from joint_judge_v5 import code_identity
            manifest.update(name_policy='canonical ontology v2', v5_dependencies=code_identity())
        if self.focus:
            manifest.update(focus_contract=FOCUS_PROMPT_VERSION,
                            focus_metric='strict format plus ordinary IoU against coarse source situation bbox')
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError('Monitoring subset changed during resume')
        write_json(path, manifest)

    def request_stop(self, signum, frame):
        """Only set a flag inside the signal handler; CUDA/checkpoint writes happen later."""
        self.stop_reason = signal.Signals(signum).name

    def install_handlers(self):
        """Make Ctrl+C/SIGTERM request a save at the next completed optimizer step."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.old_handlers[sig] = signal.signal(sig, self.request_stop)

    def close(self):
        """Restore signal handlers even if training or evaluation raises an error."""
        for sig, old in self.old_handlers.items():
            signal.signal(sig, old)

    def update(self, step, key, value):
        """Atomically merge loss/evaluation records belonging to the same optimizer step."""
        path = self.directory / f'step-{step:08d}.json'
        record = json.loads(path.read_text()) if path.exists() else dict(step=step)
        record.update(time=timestamp())
        record[key] = value
        write_json(path, record)
        rebuild_csv(self.directory)

    def evaluate_subset(self, model, step):
        """Compute token-weighted CE and label-free greedy generation without changing training RNG."""
        started = time.perf_counter()
        was_training = model.training
        predictions, total_nll, total_tokens = [], 0., 0
        correct, gt_count, matches = 0, 0, {0.5: 0, 0.75: 0}
        focus_rows=[]
        device = next(model.parameters()).device
        try:
            with preserve_rng(), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                model.eval()
                for row in self.rows:
                    if sha(row['image']) != row['image_sha256']:
                        raise ValueError('Validation image changed after export')
                    batch = {k: v.to(device) for k, v in self.collator.encode(row).items()}
                    labels = batch.pop('labels')[:, 1:]
                    outputs = model(**batch, use_cache=False)
                    nll = F.cross_entropy(outputs.logits[:, :-1].float().reshape(-1, outputs.logits.shape[-1]),
                                          labels.reshape(-1), ignore_index=-100, reduction='sum')
                    total_nll += float(nll)
                    total_tokens += int(labels.ne(-100).sum())
                    del outputs, batch, labels, nll
                    prompt = self.processor.apply_chat_template(chat(row, False), tokenize=False, add_generation_prompt=True)
                    inputs = self.processor(text=[prompt], images=[load_image(row)], return_tensors='pt').to(device)
                    result = model.generate(**inputs, do_sample=False, use_cache=True,
                                            max_new_tokens=self.config['monitor_max_new_tokens'])
                    generated = result[0, inputs['input_ids'].shape[1]:]
                    answer = self.processor.tokenizer.decode(generated, skip_special_tokens=True)
                    status = re.findall(r'(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$', answer)
                    status = status[0].lower() if len(status) == 1 else None
                    correct += status == row['assessment']
                    parsed = parse_legacy_objects(answer, row['width'], row['height'], prediction_coordinate_mode(row))
                    truth = [dict(name=o['name'], bbox_2d=o['bbox_xyxy_px']) for o in row['objects']]
                    v5 = row.get('prompt_version') in {'single_situation_v5_types_no_observation', FOCUS_PROMPT_VERSION}
                    if v5:
                        from joint_judge_v5 import geometry_evidence
                        from object_matching_v2 import match_objects, ObjectOntology
                        evidence = geometry_evidence(row, answer)
                        parsed = {'objects': evidence['predictions'], 'warnings': evidence['parser_warnings']}
                        truth = evidence['truths']
                        ontology = ObjectOntology.load(Path(__file__).with_name('object_ontology_v2.json'))
                    gt_count += len(truth)
                    matching = {}
                    for threshold in matches:
                        matching[str(threshold)] = (match_objects(parsed['objects'], truth, threshold, ontology, 'canonical')
                                                   if v5 else maximum_matches(parsed['objects'], truth, threshold, self.aliases))
                        matches[threshold] += matching[str(threshold)]['matched']
                    focus = (focus_metrics(answer, row['focus_bbox_normalized_1000'])
                             if row.get('prompt_version') == FOCUS_PROMPT_VERSION else None)
                    if focus is not None:
                        focus_rows.append(focus)
                    predictions.append(dict(id=row['id'], answer=answer, reference_answer=row['answer'],
                        assessment=status, reference_assessment=row['assessment'], image=row['image'],
                        image_sha256=row['image_sha256'], width=row['width'], height=row['height'],
                        generated_tokens=generated.numel(), hit_token_budget=generated.numel() >= self.config['monitor_max_new_tokens'],
                        coordinate_space=row['coordinate_space'], parsed_object_coordinate_space='original_pixels_xyxy',
                        parsed=parsed, matching=matching, focus=focus))
                    log('monitor_sample', step=step, done=len(predictions), total=len(self.rows), id=row['id'])
                    del inputs, result, generated
                torch.cuda.synchronize()
        finally:
            model.train(was_training)
        elapsed = time.perf_counter() - started
        write_json(self.directory / f'step-{step:08d}.predictions.json', predictions)
        bert_result='disabled'
        if self.config.get('bertscore',{}).get('enabled',False):
            with preserve_rng():
                if self.bert is None:
                    self.bert=PeriodicBERT(self.config['bertscore'])
                bert_result,bert_rows=self.bert.score(predictions)
            write_json(self.directory/f'step-{step:08d}.bertscore.json',dict(summary=bert_result,rows=bert_rows))
        elapsed=time.perf_counter()-started
        self.evaluation_seconds.append(elapsed)
        metrics = dict(answer_token_loss=total_nll / total_tokens, status_accuracy=correct / len(self.rows),
                       recall_05=matches[0.5] / gt_count if gt_count else None,
                       recall_075=matches[0.75] / gt_count if gt_count else None,
                       matched_05=matches[0.5], matched_075=matches[0.75], annotated_gt=gt_count,
                       sample_count=len(self.rows), seconds=elapsed,
                       truncated=sum(r['hit_token_budget'] for r in predictions),
                       name_policy='fixed aliases' if self.aliases else 'exact case/whitespace-normalized; aliases not yet audited',
                       gpt_judge='not_run_periodically', bertscore=bert_result,
                       scope='fixed small validation monitor; unmatched predictions retained for review; no precision/F1')
        if getattr(self, 'v5', False):
            metrics['name_policy'] = 'canonical ontology v2; normalized predictions converted to pixels'
        if self.focus:
            metrics.update(
                focus_format_accuracy=sum(item['focus_format_valid'] for item in focus_rows)/len(focus_rows),
                focus_mean_iou=sum(item['focus_iou'] for item in focus_rows)/len(focus_rows),
                focus_iou_05=sum(item['focus_iou'] >= .5 for item in focus_rows)/len(focus_rows),
                focus_iou_075=sum(item['focus_iou'] >= .75 for item in focus_rows)/len(focus_rows),
                focus_target='coarse source situation bbox; diagnostic localization metric, not factuality')
        self.update(step, 'validation', metrics)
        log('monitor_complete', step=step, **metrics)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        """Monitor each configured optimizer step; honor a stop request at a safe boundary."""
        stop_file = self.output / 'STOP'
        if stop_file.exists():
            self.stop_reason = 'STOP_file'
        if not self.stop_reason and (state.global_step % getattr(self,'interval',self.config['monitor_steps']) == 0 or state.global_step>=state.max_steps):
            self.evaluate_subset(model, state.global_step)
        # A signal or STOP file can also arrive during the generation pass.
        if stop_file.exists():
            self.stop_reason = 'STOP_file'
        if self.stop_reason:
            control.should_save = True
            control.should_training_stop = True
            control.should_evaluate = False
            write_json(self.output / 'stop_request.json', dict(step=state.global_step, reason=self.stop_reason, time=timestamp()))
            log('graceful_stop_requested', step=state.global_step, reason=self.stop_reason)
        if state.global_step >= state.max_steps:
            control.should_save = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Persist Trainer's training/full-validation diagnostics in the same step history."""
        if logs and 'loss' in logs:
            self.update(state.global_step, 'training', logs)
        if logs and 'eval_loss' in logs:
            self.update(state.global_step, 'full_validation', logs)

    def on_save(self, args, state, control, **kwargs):
        """Mark checkpoint complete last; consume STOP only after the safe state exists."""
        mark_checkpoint(self.output / f'checkpoint-{state.global_step}', sha(self.output / 'run_identity.json'))
        if self.stop_reason and (self.output / 'STOP').exists():
            (self.output / 'STOP').rename(self.output / f'STOP.consumed-{time.time_ns()}')
        log('checkpoint_complete', step=state.global_step)
