"""Batched sampling and a single-update GRPO optimizer window."""
from __future__ import annotations
import time
from core import batch_advantages, discordance_rate, rollout_seed, score_components
from conditional_rewards import conditional_batch_advantages, conflict_summary, signal_summary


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


def optimizer_window(model, reference, processor, rows, runtime, ontology, config,
                     source_config, optimizer, step, seed_fn, log):
    """Collect the entire batch before whitening; accumulate gradients once per fresh batch."""
    import torch
    backend, loss_fn, scorer, focus_parser, structure_parser, audit_scope, _, _ = runtime
    optimizer.zero_grad(set_to_none=True)
    groups = []
    timings = dict(generation=0.0, reference=0.0, backward=0.0, optimizer=0.0)
    for row in rows:
        prefix = backend.prompt_inputs(processor, row)
        if prefix['input_ids'].shape[1] + config['max_new_tokens'] > source_config['max_length']:
            raise ValueError('Prompt plus generation exceeds context budget')
        seed = rollout_seed(config['seed'], step, row['id'], 0)
        seed_fn(torch, seed)
        torch.cuda.synchronize()
        started = time.perf_counter()
        samples = sample_group(model, processor, prefix, config['max_new_tokens'], config['num_generations'], backend)
        torch.cuda.synchronize()
        timings['generation'] += time.perf_counter() - started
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
                    candidate_index=generation, reference=ref))
            rewards.append(reward)
            log('rollout_complete', arm=config['arm'], step=step, id=row['id'], generation=generation,
                tokens=len(ids), **reward)
        groups.append(dict(row=row, prefix={k: v.cpu() for k, v in prefix.items()},
                           completions=completions, rewards=rewards))
        del prefix, samples
    advantages, audits, batch_audit, shaped_groups = conditional_batch_advantages(
        [g['rewards'] for g in groups], config['reward_weights'])
    for group, shaped in zip(groups, shaped_groups):
        group['optimization_rewards'] = shaped
    batch_audit['conditional_signal'] = signal_summary(groups, advantages)
    log('conditional_reward_batch', step=step, **batch_audit['conditional_signal'])
    losses, records = [], []
    model.train()
    # No optimizer update occurs between sampling and these forwards. Dropout is zero.
    # Thus old=current.detach is valid for mu=1, while the reference remains a fixed SFT.
    for group, group_adv, audit in zip(groups, advantages, audits):
        prefix = {k: v.to('cuda') for k, v in group['prefix'].items()}
        responses = []
        for completion, reward, shaped, advantage in zip(
                group['completions'], group['rewards'], group['optimization_rewards'], group_adv):
            started = time.perf_counter()
            current = backend.response_log_probs(model, prefix, completion['ids'].to('cuda'), source_config['max_length'])
            ref = completion['reference'].to('cuda')
            loss, diagnostics = loss_fn(current, current.detach(), ref, advantage, config['clip'], config['beta'])
            (loss / batch_audit['responses']).backward()
            torch.cuda.synchronize()
            timings['backward'] += time.perf_counter() - started
            losses.append(float(loss.detach()))
            responses.append({k: v for k, v in completion.items() if k not in ('ids', 'reference')}
                             | dict(rewards=reward, raw_rewards=reward, optimization_rewards=shaped,
                                    token_ids=completion['ids'].tolist(), advantage=advantage, **diagnostics))
            del current, ref, loss
        rewards = group['rewards']
        records.append(dict(id=group['row']['id'], scenario=group['row']['scenario'],
                gt_assessment=group['row']['assessment'], responses=responses,
                normalization=audit, normalization_reward_basis='optimization_rewards',
                conflicts=conflict_summary(rewards),
                optimization_conflicts=conflict_summary(group['optimization_rewards'])))
        del prefix
    audit_scope(model, 'llm_lora', gradients=True)
    trainables = [p for p in model.parameters() if p.requires_grad]
    gradient_norm = torch.nn.utils.clip_grad_norm_(trainables, config['max_grad_norm'], error_if_nonfinite=True)
    if float(gradient_norm) == 0:
        log('zero_gradient_step', step=step, arm=config['arm'])
    started = time.perf_counter()
    optimizer.step()
    torch.cuda.synchronize()
    timings['optimizer'] = time.perf_counter() - started
    return records, losses, float(gradient_norm), batch_audit, timings
