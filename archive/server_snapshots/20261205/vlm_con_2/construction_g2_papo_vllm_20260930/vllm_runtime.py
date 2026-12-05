"""G2+PAPO with batch vLLM generation and actual behavior-policy ratios."""
from __future__ import annotations
import time
from core import batch_advantages, score_components, discordance_rate
from papo_masking import masked_prompt_inputs
from papo_objective import papo_loss


def optimizer_window(model, reference, processor, rows, runtime, ontology, config,
                     source_config, optimizer, step, seed_fn, log):
    """Collect the entire batch before whitening; accumulate gradients once per fresh batch."""
    import torch
    backend, loss_fn, scorer, focus_parser, structure_parser, audit_scope, _, _ = runtime
    from vllm_client import get_client
    from papo_objective import validate_papo_config
    validate_papo_config(config['papo'])
    engine = get_client()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    before_generation = time.perf_counter()
    engine.sync(model, step-1)
    sampled_groups = engine.generate(rows, processor, backend, source_config, step,
        config['num_generations'], False, expected_version=step-1)
    if len(sampled_groups) != len(rows) or any(len(group) != config['num_generations'] for group in sampled_groups):
        raise ValueError('vLLM did not return every requested prompt/candidate')
    generation_seconds = time.perf_counter()-before_generation
    groups = []
    timings = dict(generation=generation_seconds, reference=0.0, masked_forward=0.0, backward=0.0, optimizer=0.0)
    for row, samples in zip(rows, sampled_groups):
        prefix = backend.prompt_inputs(processor, row)
        if prefix['input_ids'].shape[1] + config['max_new_tokens'] > source_config['max_length']:
            raise ValueError('Prompt plus generation exceeds context budget')
        masked_prefix, mask_audit = None, {}
        if config['papo']['enabled']:
            masked_prefix, mask_audit = masked_prompt_inputs(processor, row, prefix, config['papo'], config['seed'], step)
            masked_prefix = {k: v.to('cuda') for k, v in masked_prefix.items()}
            log('papo_mask_created', step=step, id=row['id'], **mask_audit)
        completions, rewards = [], []
        for generation, sample in enumerate(samples, 1):
            ids, answer, terminated = sample['ids'], sample['answer'], sample['terminated']
            seed = sample['seed']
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
                masked_logp = (backend.response_log_probs(model, masked_prefix, ids.to('cuda'), source_config['max_length']).cpu()
                               if config['papo']['enabled'] else torch.zeros_like(ref))
            if not torch.isfinite(masked_logp).all():
                raise FloatingPointError('Nonfinite masked branch likelihood')
            torch.cuda.synchronize()
            timings['masked_forward'] += time.perf_counter() - started
            completions.append(dict(ids=ids, answer=answer, terminated=terminated, tokens=len(ids),
                    hit_token_budget=len(ids) >= config['max_new_tokens'], seed=seed,
                    candidate_index=generation, reference=ref, masked_logp=masked_logp, old_logps=sample['old_logps']))
            rewards.append(reward)
            log('rollout_complete', arm=config['arm'], step=step, id=row['id'], generation=generation,
                tokens=len(ids), **reward)
        groups.append(dict(row=row, prefix={k: v.cpu() for k, v in prefix.items()},
                           completions=completions, rewards=rewards, mask_audit=mask_audit))
        del prefix, samples, masked_prefix
    advantages, audits, batch_audit = batch_advantages([g['rewards'] for g in groups], config['arm'], config['reward_weights'])
    losses, records, all_papo, rl_losses = [], [], [], []
    model.train()
    # The behavior denominator is vLLM, not the numerically different HF forward.
    # Selected-token ratios expose engine mismatch even before any optimizer update.
    for group, group_adv, audit in zip(groups, advantages, audits):
        prefix = {k: v.to('cuda') for k, v in group['prefix'].items()}
        responses = []
        for completion, reward, advantage in zip(group['completions'], group['rewards'], group_adv):
            started = time.perf_counter()
            current = backend.response_log_probs(model, prefix, completion['ids'].to('cuda'), source_config['max_length'])
            ref = completion['reference'].to('cuda')
            old = completion['old_logps'].to('cuda')
            if old.shape != current.shape or old.requires_grad or not torch.isfinite(old).all():
                raise ValueError('Invalid vLLM behavior likelihood vector')
            rl_loss, diagnostics = loss_fn(current, old, ref, advantage, config['clip'], config['beta'])
            diagnostics.update(behavior_mean_abs_logprob_gap=float((current.detach()-old).abs().mean()),
                               behavior_max_abs_logprob_gap=float((current.detach()-old).abs().max()),
                               behavior_mean_ratio=float((current.detach()-old).exp().mean()))
            if config['papo']['enabled']:
                addition, papo_diagnostics = papo_loss(current, completion['masked_logp'].to('cuda'), config['papo'])
            else:
                addition, papo_diagnostics = current.sum()*0., {}
            # Compose BEFORE backward. Assigning an old loss alias and later
            # rebinding rl_loss would silently omit the PAPO gradient.
            loss = rl_loss + addition
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite combined G2+PAPO loss')
            (loss / batch_audit['responses']).backward()
            if papo_diagnostics:
                all_papo.append(papo_diagnostics)
            rl_losses.append(float(rl_loss.detach()))
            torch.cuda.synchronize()
            timings['backward'] += time.perf_counter() - started
            losses.append(float(loss.detach()))
            responses.append({k: v for k, v in completion.items() if k not in ('ids', 'reference', 'masked_logp', 'old_logps')}
                             | dict(token_ids=completion['ids'].tolist(), behavior_logprobs=completion['old_logps'].tolist(),
                                    policy_version=step-1, rewards=reward, advantage=advantage, papo=papo_diagnostics, **diagnostics))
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
    batch_audit['papo'] = {'mean_' + key: sum(item[key] for item in all_papo)/len(all_papo) if all_papo else 0. for key in keys}
    batch_audit['papo'].update(enabled=config['papo']['enabled'], mean_rl_loss=sum(rl_losses)/len(rl_losses),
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

