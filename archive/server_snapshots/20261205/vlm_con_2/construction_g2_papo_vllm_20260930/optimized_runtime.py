"""Batched sampling and a single-update GRPO optimizer window."""
from __future__ import annotations
import time
import importlib.util
from pathlib import Path
from papo_objective import papo_loss, validate_papo_config
from papo_masking import masked_prompt_inputs
from core import batch_advantages, discordance_rate, rollout_seed, score_components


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


def validate_policy_contract(model, reference):
    """Fail if the single-update old=current shortcut could see dropout or a trainable reference."""
    import torch
    if any(parameter.requires_grad for parameter in reference.parameters()):
        raise ValueError('SFT reference must be frozen')
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and module.p != 0:
            raise ValueError('Batched rollout/current likelihoods require zero dropout')
        value = getattr(module, 'attention_dropout', 0.0)
        if isinstance(value, (int, float)) and value != 0:
            raise ValueError('Functional attention dropout must be zero')


def _papo_optimizer_window(model, reference, processor, rows, runtime, ontology, config,
                     source_config, optimizer, step, seed_fn, log):
    """Collect the entire batch before whitening; accumulate gradients once per fresh batch."""
    import torch
    backend, loss_fn, scorer, focus_parser, structure_parser, audit_scope, _, _ = runtime
    optimizer.zero_grad(set_to_none=True)
    groups = []
    timings = dict(generation=0.0, reference=0.0, masked_forward=0.0, backward=0.0, optimizer=0.0)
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
        masked_prefix, mask_audit = masked_prompt_inputs(processor, row, prefix, config['papo'], config['seed'], step)
        masked_prefix = {k: v.to('cuda') for k, v in masked_prefix.items()}
        log('papo_mask_created', step=step, id=row['id'], **mask_audit)
        completions, rewards = [], []
        for generation, (ids, answer, terminated) in enumerate(samples, 1):
            reward = score_components(answer, row, ontology, scorer, focus_parser, structure_parser)
            started = time.perf_counter()
            with torch.no_grad():
                ref = backend.response_log_probs(reference, prefix, ids.to('cuda'), source_config['max_length']).cpu()
            torch.cuda.synchronize()
            timings['reference'] += time.perf_counter() - started
            started = time.perf_counter()
            # Same current policy as clean sampling; no update has occurred. These
            # selected-token likelihoods are constants, following official main.
            with torch.no_grad():
                masked_logp = backend.response_log_probs(model, masked_prefix, ids.to('cuda'), source_config['max_length']).cpu()
            if not torch.isfinite(masked_logp).all():
                raise FloatingPointError('Nonfinite masked branch likelihood')
            torch.cuda.synchronize()
            timings['masked_forward'] += time.perf_counter() - started
            completions.append(dict(ids=ids, answer=answer, terminated=terminated, tokens=len(ids),
                    hit_token_budget=len(ids) >= config['max_new_tokens'], seed=seed,
                    candidate_index=generation, reference=ref, masked_logp=masked_logp))
            rewards.append(reward)
            log('rollout_complete', arm=config['arm'], step=step, id=row['id'], generation=generation,
                tokens=len(ids), **reward)
        groups.append(dict(row=row, prefix={k: v.cpu() for k, v in prefix.items()},
                           completions=completions, rewards=rewards, mask_audit=mask_audit))
        del prefix, samples, masked_prefix
    advantages, audits, batch_audit = batch_advantages([g['rewards'] for g in groups], config['arm'], config['reward_weights'])
    losses, records, all_papo, rl_losses = [], [], [], []
    model.train()
    # No optimizer update occurs between sampling and these forwards. Dropout is zero.
    # Thus old=current.detach is valid for mu=1, while the reference remains a fixed SFT.
    for group, group_adv, audit in zip(groups, advantages, audits):
        prefix = {k: v.to('cuda') for k, v in group['prefix'].items()}
        responses = []
        for completion, reward, advantage in zip(group['completions'], group['rewards'], group_adv):
            started = time.perf_counter()
            current = backend.response_log_probs(model, prefix, completion['ids'].to('cuda'), source_config['max_length'])
            ref = completion['reference'].to('cuda')
            rl_loss, diagnostics = loss_fn(current, current.detach(), ref, advantage, config['clip'], config['beta'])
            addition, papo_diagnostics = papo_loss(current, completion['masked_logp'].to('cuda'), config['papo'])
            # Compose BEFORE backward. Assigning an old loss alias and later
            # rebinding rl_loss would silently omit the PAPO gradient.
            loss = rl_loss + addition
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite combined G2+PAPO loss')
            (loss / batch_audit['responses']).backward()
            all_papo.append(papo_diagnostics)
            rl_losses.append(float(rl_loss.detach()))
            torch.cuda.synchronize()
            timings['backward'] += time.perf_counter() - started
            losses.append(float(loss.detach()))
            responses.append({k: v for k, v in completion.items() if k not in ('ids', 'reference', 'masked_logp')}
                             | dict(rewards=reward, advantage=advantage, papo=papo_diagnostics, **diagnostics))
            del current, ref, loss, rl_loss, addition
        rewards = group['rewards']
        records.append(dict(id=group['row']['id'], scenario=group['row']['scenario'], responses=responses,
                normalization=audit, papo_mask=group['mask_audit'], conflicts=dict(
                    assessment_vs_situation=discordance_rate(rewards, 'assessment', 'situation_iou'),
                    object_vs_situation=discordance_rate(rewards, 'object_iou', 'situation_iou'))))
        del prefix
    keys = ('addition', 'perception_k3', 'clean_sampled_nll', 'masked_sampled_nll',
            'weighted_perception_loss', 'weighted_clean_nll', 'weighted_masked_constant',
            'clean_minus_masked_logp', 'delta_clipped_fraction', 'k3_clipped_fraction')
    batch_audit['papo'] = {'mean_' + key: sum(item[key] for item in all_papo)/len(all_papo) for key in keys}
    batch_audit['papo'].update(enabled=True, mean_rl_loss=sum(rl_losses)/len(rl_losses),
                              masked_entropy_has_gradient=False, masked_branch_has_gradient=False,
                              reduction='mean_responses(mean_actual_response_tokens)',
                              source_commit=config['papo']['source_commit'])
    log('papo_complete', step=step, **batch_audit['papo'])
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


_BASELINE = None


def baseline_window():
    """Load the frozen G2 optimizer for an exact disabled-PAPO fallback."""
    global _BASELINE
    if _BASELINE is None:
        spec = importlib.util.spec_from_file_location('papo_frozen_g2', Path(__file__).parent/'baseline'/'optimized_runtime.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BASELINE = module.optimizer_window
    return _BASELINE


def optimizer_window(model, reference, processor, rows, runtime, ontology, config,
                     source_config, optimizer, step, seed_fn, log):
    """Preserve G2 rewards/reference KL; add PAPO without CE or a fifth reward."""
    if config.get('generation_mode') == 'vllm':
        from vllm_runtime import optimizer_window as vllm_window
        return vllm_window(model, reference, processor, rows, runtime, ontology, config,
                           source_config, optimizer, step, seed_fn, log)
    validate_papo_config(config['papo'])
    if not config['papo']['enabled']:
        return baseline_window()(model, reference, processor, rows, runtime, ontology, config,
                                 source_config, optimizer, step, seed_fn, log)
    return _papo_optimizer_window(model, reference, processor, rows, runtime, ontology, config,
                                  source_config, optimizer, step, seed_fn, log)
