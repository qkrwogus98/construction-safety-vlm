"""Batched sampling and a single-update GRPO optimizer window."""
from __future__ import annotations
import time
import importlib.util
from pathlib import Path
from core import batch_advantages, discordance_rate, rollout_seed, score_components
from assessment_credit import decompose_batch_contributions, credit_loss_arguments
from credit_diagnostics import summarize_credit_records
from token_credit import (ROUTING_VERSION, token_credit_loss_arguments,
                          summarize_token_credit, validate_token_credit_config)


def trim_completion(tokens, eos_ids):
    """Keep the first EOS itself; exclude all subsequent padding, including pad==EOS."""
    eos = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    for index, token in enumerate(tokens):
        if int(token) in eos:
            return tokens[:index + 1], True
    return tokens, False


def sample_group(model, processor, prefix, max_new_tokens, count, backend):
    """Use Qwen's native multimodal expansion to sample G candidates in one generate call."""
    import torch
    from transformers import GenerationConfig
    backend.reset_rope(model)
    model.eval()
    cfg = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            repetition_penalty=1.0, max_new_tokens=max_new_tokens, use_cache=True,
            num_return_sequences=count, bos_token_id=model.generation_config.bos_token_id,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id)
    with torch.no_grad():
        generated = model.generate(**prefix, generation_config=cfg)
    if generated.shape[0] != count:
        raise ValueError('Unexpected number of batched completions')
    result = []
    for candidate in generated[:, prefix['input_ids'].shape[1]:]:
        ids, terminated = trim_completion(candidate, cfg.eos_token_id)
        if not len(ids):
            raise ValueError('Empty rollout')
        # Own CPU storage, so short completions do not retain a full GPU generation tensor.
        ids = ids.detach().cpu().clone()
        result.append((ids, processor.tokenizer.decode(ids, skip_special_tokens=True), terminated))
    return result


def configure_checkpointing(model, enabled):
    """Apply one explicit checkpointing setting shared by all comparison arms."""
    if enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    else:
        model.gradient_checkpointing_disable()



def _sample_window_groups(model, processor, rows, backend, config, source_config,
                          step, seed_fn, log, timings):
    """Yield unchanged per-image prefixes after serial or paired prompt generation.

    The default path keeps the original per-image RNG reset and generation order.
    The paired path uses one explicitly versioned seed for each ordered chunk;
    it intentionally does not promise the serial sampler's generated responses.
    Reference and policy scoring still consume each original unpadded prefix.
    """
    import torch
    size = config.get('prompt_generation_batch_size', 1)
    if type(size) is not int or size not in (1, 2) or len(rows) % size:
        raise ValueError('Generation batch must be 1 or 2 and exactly divide the optimizer window')
    scheme = config.get('sampling_seed_scheme', 'group_v1')
    if scheme != ('group_v1' if size == 1 else 'multi_prompt_v1'):
        raise ValueError('Sampling seed scheme does not match prompt generation batch size')
    for offset in range(0, len(rows), size):
        chunk = rows[offset:offset + size]
        prefixes = [backend.prompt_inputs(processor, row) for row in chunk]
        if any(prefix['input_ids'].shape[1] + config['max_new_tokens'] > source_config['max_length']
               for prefix in prefixes):
            raise ValueError('Prompt plus generation exceeds context budget')
        if size == 1:
            seed = rollout_seed(config['seed'], step, chunk[0]['id'], 0)
            seed_fn(torch, seed)
            torch.cuda.synchronize()
            started = time.perf_counter()
            samples = sample_group(model, processor, prefixes[0], config['max_new_tokens'],
                                   config['num_generations'], backend)
            torch.cuda.synchronize()
            timings['generation'] += time.perf_counter() - started
            yield chunk[0], prefixes[0], samples, seed, {}
            del samples
        else:
            from batch_generation import sample_prompt_batch, window_seed
            row_ids = [row['id'] for row in chunk]
            seed = window_seed(config['seed'], step, row_ids)
            torch.cuda.synchronize()
            started = time.perf_counter()
            sampled = sample_prompt_batch(model, processor, prefixes, config['max_new_tokens'],
                                          config['num_generations'], backend, seed, seed_fn)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            timings['generation'] += seconds
            if len(sampled) != size or any(len(samples) != config['num_generations'] for samples in sampled):
                raise ValueError('Unexpected image/candidate count from paired prompt generation')
            metadata = dict(generation_batch_size=size, generation_batch_row_ids=row_ids,
                            sampling_seed_scheme=scheme)
            log('rollout_generation_batch_complete', arm=config['arm'], step=step,
                row_ids=row_ids, seed=seed, prompt_generation_batch_size=size,
                generations_per_image=config['num_generations'], seconds=seconds,
                sampling_seed_scheme=scheme)
            for row, prefix, samples in zip(chunk, prefixes, sampled):
                yield row, prefix, samples, seed, metadata
            del row, prefix, samples, sampled
        del prefixes


def _ce_optimizer_window(model, reference, processor, rows, runtime, ontology, config,
                     source_config, optimizer, step, seed_fn, log):
    """Collect the entire batch before whitening; accumulate gradients once per fresh batch."""
    import torch
    backend, loss_fn, scorer, focus_parser, structure_parser, audit_scope, _, _ = runtime
    optimizer.zero_grad(set_to_none=True)
    groups = []
    timings = dict(generation=0.0, reference=0.0, backward=0.0, optimizer=0.0)
    sampled_groups = _sample_window_groups(model, processor, rows, backend, config,
                                          source_config, step, seed_fn, log, timings)
    for row, prefix, samples, seed, generation_metadata in sampled_groups:
        completions, rewards = [], []
        for generation, (ids, answer, terminated) in enumerate(samples, 1):
            reward = score_components(answer, row, ontology, scorer, focus_parser, structure_parser)
            started = time.perf_counter()
            with torch.no_grad():
                ref = backend.response_log_probs(reference, prefix, ids.to('cuda'), source_config['max_length']).cpu()
            torch.cuda.synchronize()
            timings['reference'] += time.perf_counter() - started
            completions.append(dict(ids=ids, answer=answer, terminated=terminated, tokens=len(ids),
                    hit_token_budget=len(ids) >= config['max_new_tokens'], seed=seed,
                    candidate_index=generation, reference=ref, **generation_metadata))
            rewards.append(reward)
            log('rollout_complete', arm=config['arm'], step=step, id=row['id'], generation=generation,
                tokens=len(ids), **reward)
        groups.append(dict(row=row, prefix={k: v.cpu() for k, v in prefix.items()},
                           completions=completions, rewards=rewards))
        del prefix, samples
    advantages, audits, batch_audit = batch_advantages([g['rewards'] for g in groups], config['arm'], config['reward_weights'])
    credit_enabled = config.get('assessment_localization_credit', False)
    routing_enabled = config.get('token_credit_routing', 'care_v1') == ROUTING_VERSION
    legacy_credit_enabled = credit_enabled and not routing_enabled
    contributions = None
    if credit_enabled or routing_enabled:
        contributions, decomposition = decompose_batch_contributions(
            advantages, audits, batch_audit, config['reward_weights'])
        credit_key = 'token_credit_routing' if routing_enabled else 'assessment_localization_credit'
        batch_audit[credit_key] = dict(enabled=True, **decomposition)
    if routing_enabled:
        timings['token_credit_planning'] = 0.0
    losses, records = [], []
    model.train()
    # No optimizer update occurs between sampling and these forwards. Dropout is zero.
    # Thus old=current.detach is valid for mu=1, while the reference remains a fixed SFT.
    for group_index, (group, group_adv, audit) in enumerate(zip(groups, advantages, audits)):
        prefix = {k: v.to('cuda') for k, v in group['prefix'].items()}
        responses = []
        for response_index, (completion, reward, advantage) in enumerate(zip(group['completions'], group['rewards'], group_adv)):
            started = time.perf_counter()
            current = backend.response_log_probs(model, prefix, completion['ids'].to('cuda'), source_config['max_length'])
            ref = completion['reference'].to('cuda')
            loss_advantage = advantage
            credit_audit = None
            if routing_enabled:
                planning_started = time.perf_counter()
                loss_advantage, credit_audit = token_credit_loss_arguments(
                    current, processor.tokenizer, completion['ids'].tolist(), completion['terminated'],
                    advantage, contributions[group_index][response_index], config['shared_credit_scale'])
                timings['token_credit_planning'] += time.perf_counter() - planning_started
            elif legacy_credit_enabled:
                loss_advantage, credit_audit = credit_loss_arguments(
                    current, processor.tokenizer, completion['ids'].tolist(), completion['terminated'],
                    advantage, contributions[group_index][response_index], True)
            loss, diagnostics = loss_fn(current, current.detach(), ref, loss_advantage, config['clip'], config['beta'])
            (loss / batch_audit['responses']).backward()
            torch.cuda.synchronize()
            timings['backward'] += time.perf_counter() - started
            losses.append(float(loss.detach()))
            responses.append({k: v for k, v in completion.items() if k not in ('ids', 'reference')}
                             | dict(rewards=reward, advantage=advantage, **diagnostics))
            if credit_enabled or routing_enabled:
                responses[-1][credit_key] = credit_audit
                # Preserve actual sampled IDs, including EOS, for exact future
                # boundary audits. Decoding and re-encoding is not equivalent.
                responses[-1]['generated_token_ids'] = completion['ids'].tolist()
            del current, ref, loss
        rewards = group['rewards']
        records.append(dict(id=group['row']['id'], scenario=group['row']['scenario'], responses=responses,
                normalization=audit, conflicts=dict(
                    assessment_vs_situation=discordance_rate(rewards, 'assessment', 'situation_iou'),
                    object_vs_situation=discordance_rate(rewards, 'object_iou', 'situation_iou'))))
        if credit_enabled or routing_enabled:
            # Keep parse failures separate from an identifiable but wrong class.
            records[-1]['gt_assessment'] = group['row']['assessment']
        del prefix
    if routing_enabled:
        batch_audit['token_credit_routing'].update(summarize_token_credit(records))
        log('token_credit_routing_complete', step=step,
            planning_seconds=timings['token_credit_planning'], **batch_audit['token_credit_routing'])
    if legacy_credit_enabled:
        from collections import Counter
        plans = [response['assessment_localization_credit'] for record in records for response in record['responses']]
        batch_audit['assessment_localization_credit'].update(
            responses=len(plans), applied_responses=sum(plan['reason'] == 'ok' for plan in plans),
            modified_tokens=sum(plan['modified_tokens'] for plan in plans),
            reason_counts=dict(Counter(plan['reason'] for plan in plans)))
        log('assessment_localization_credit_complete', step=step, **batch_audit['assessment_localization_credit'])
        diagnostics = summarize_credit_records(records)
        batch_audit['assessment_credit_diagnostics'] = diagnostics
        log('assessment_credit_diagnostics_complete', step=step,
            overall=diagnostics['overall'], groups=diagnostics['groups'])
    if config['assessment_ce_alpha'] == 0:
        # Feature-on alpha=0 still applies credit, but never invokes a CE forward.
        audit_scope(model, 'llm_lora', gradients=True)
        trainables = [p for p in model.parameters() if p.requires_grad]
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainables, config['max_grad_norm'], error_if_nonfinite=True)
        if float(gradient_norm) == 0:
            log('zero_gradient_step', step=step, arm=config['arm'])
        started = time.perf_counter()
        if not config.get('gradient_probe_only', False):
            optimizer.step()
        torch.cuda.synchronize()
        timings['optimizer'] = time.perf_counter() - started
        return records, losses, float(gradient_norm), batch_audit, timings
    # Keep the original RL accumulation untouched; CE is a separate supervised term.
    from assessment_ce import build_assessment_ce_plan, assessment_nll, summarize_plans
    alpha = config['assessment_ce_alpha']
    trainables = [p for p in model.parameters() if p.requires_grad]
    rl_has_grad = [p.grad is not None for p in trainables]
    rl_grad = [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
               for p in trainables]
    optimizer.zero_grad(set_to_none=True)
    planned = [[build_assessment_ce_plan(processor.tokenizer, c['ids'].tolist(), group['row']['assessment'])
                for c in group['completions']] for group in groups]
    valid_images = sum(any(p.valid for p in plans) for plans in planned)
    ce_image_values = []
    ce_started = time.perf_counter()
    for group, plans, record in zip(groups, planned, records):
        record['assessment_ce'] = summarize_plans(plans)
        record['assessment_ce']['gt_assessment'] = group['row']['assessment']
        valid = [plan for plan in plans if plan.valid]
        if not valid:
            continue
        prefix = {k: v.to('cuda') for k, v in group['prefix'].items()}
        image_nll = 0.0
        for plan in valid:
            ce_ids = torch.tensor(plan.completion_ids, dtype=torch.long, device='cuda')
            ce_log_probs = backend.response_log_probs(model, prefix, ce_ids, source_config['max_length'])
            nll = assessment_nll(ce_log_probs, plan)
            if not torch.isfinite(nll):
                raise FloatingPointError('Nonfinite Assessment CE')
            (nll / (valid_images * len(valid))).backward()
            image_nll += float(nll.detach()) / len(valid)
            del ce_ids, ce_log_probs, nll
        ce_image_values.append(image_nll)
        record['assessment_ce']['mean_sequence_nll'] = image_nll
        del prefix
    torch.cuda.synchronize()
    timings['assessment_ce'] = time.perf_counter() - ce_started
    # Measure actual parameter gradients; loss values alone have incompatible scales.
    ce_has_grad = [p.grad is not None for p in trainables]
    ce_grad = [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
               for p in trainables]
    rl_norm = float(torch.stack([g.double().square().sum() for g in rl_grad]).sum().sqrt())
    ce_norm = float(torch.stack([g.double().square().sum() for g in ce_grad]).sum().sqrt())
    dot = float(torch.stack([(a.double() * b.double()).sum() for a, b in zip(rl_grad, ce_grad)]).sum())
    batch_audit['assessment_ce'] = dict(alpha=alpha, valid_images=valid_images,
        images=len(groups), valid_prefixes=sum(sum(p.valid for p in plans) for plans in planned),
        total_prefixes=sum(map(len, planned)), mean_sequence_nll=sum(ce_image_values)/len(ce_image_values) if ce_image_values else None,
        rl_gradient_norm=rl_norm, ce_gradient_norm=ce_norm,
        gradient_measurement='separate_unscaled_backward_then_linear_combination',
        scaled_gradient_ratio=alpha*ce_norm/rl_norm if rl_norm else None,
        gradient_cosine=dot/(rl_norm*ce_norm) if rl_norm and ce_norm else None,
        reduction='mean_valid_images(mean_valid_prefixes(sum_target_token_nll))',
        probe_only=bool(config.get('gradient_probe_only', False)))
    log('assessment_ce_complete', step=step, **batch_audit['assessment_ce'])
    for parameter, rl_value, ce_value, has_rl, has_ce in zip(trainables, rl_grad, ce_grad, rl_has_grad, ce_has_grad):
        # Preserve unused parameters: a zero tensor would activate AdamW weight decay.
        parameter.grad = (rl_value + alpha * ce_value).to(parameter.dtype) if has_rl or has_ce else None
    del rl_grad, ce_grad
    audit_scope(model, 'llm_lora', gradients=True)
    trainables = [p for p in model.parameters() if p.requires_grad]
    gradient_norm = torch.nn.utils.clip_grad_norm_(trainables, config['max_grad_norm'], error_if_nonfinite=True)
    if float(gradient_norm) == 0:
        log('zero_gradient_step', step=step, arm=config['arm'])
    started = time.perf_counter()
    if not config.get('gradient_probe_only', False):
        optimizer.step()
    torch.cuda.synchronize()
    timings['optimizer'] = time.perf_counter() - started
    return records, losses, float(gradient_norm), batch_audit, timings


_BASELINE = None

def baseline_window():
    """Load the byte-preserved server baseline; alpha zero bypasses all CE work."""
    global _BASELINE
    if _BASELINE is None:
        spec = importlib.util.spec_from_file_location('assessment_ce_frozen_baseline', Path(__file__).parent / 'baseline' / 'optimized_runtime.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BASELINE = module.optimizer_window
    return _BASELINE


def optimizer_window(model, reference, processor, rows, runtime, ontology, config,
                     source_config, optimizer, step, seed_fn, log):
    """Use unmodified G2 at alpha=0, otherwise add CE before the single optimizer step."""
    validate_token_credit_config(config)
    if config['assessment_ce_alpha'] == 0 and not config.get('assessment_localization_credit', False):
        if config.get('gradient_probe_only'):
            raise ValueError('Gradient-only probe expects positive alpha')
        if config.get('prompt_generation_batch_size', 1) == 1:
            return baseline_window()(model, reference, processor, rows, runtime, ontology, config,
                                     source_config, optimizer, step, seed_fn, log)
    return _ce_optimizer_window(model, reference, processor, rows, runtime, ontology, config,
                                source_config, optimizer, step, seed_fn, log)
