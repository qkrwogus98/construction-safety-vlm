"""Arm B: condition only raw localization rewards on judgment correctness."""
from __future__ import annotations
import math
from core import COMPONENTS, batch_advantages, discordance_rate


def optimization_rewards(raw_rewards):
    """Copy scores and gate both IoUs before normalization; preserve assessment and format."""
    result = []
    for raw in raw_rewards:
        if set(raw) != set(COMPONENTS):
            raise ValueError('Expected the four unchanged G2 reward components')
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in raw.values()):
            raise ValueError('Raw rewards must be finite values in [0,1]')
        if raw['assessment'] not in (0., 1.):
            raise ValueError('Conditional IoU requires binary assessment correctness')
        shaped = dict(raw)
        for key in ('object_iou', 'situation_iou'):
            shaped[key] = raw['assessment'] * raw[key]
        result.append(shaped)
    return result


def conditional_batch_advantages(raw_groups, weights):
    """Use the unchanged G2 normalization on copied, conditioned reward dictionaries."""
    shaped = [optimization_rewards(group) for group in raw_groups]
    advantages, audits, batch = batch_advantages(shaped, 'separate_norm', weights)
    batch['reward_basis'] = 'assessment_conditioned_raw_iou'
    batch['conditional_iou'] = True
    batch['response_filter'] = None
    batch['query_reweighting'] = False
    return advantages, audits, batch, shaped


def conflict_summary(rewards):
    """Measure each reward pair on a clearly identified raw or optimization reward list."""
    return {f'{a}_vs_{b}': discordance_rate(rewards, a, b) for a, b in
            [('assessment', 'object_iou'), ('assessment', 'situation_iou'),
             ('object_iou', 'situation_iou')]}


def signal_summary(groups, advantages):
    """Log raw class accuracy and signal loss without treating shaped scores as IoU quality."""
    kinds = dict(all_correct=0, mixed=0, all_wrong=0)
    classes = {label: dict(responses=0, correct=0) for label in ('normal', 'abnormal')}
    raw = [reward for group in groups for reward in group['rewards']]
    shaped = [reward for group in groups for reward in group['optimization_rewards']]
    wrong_positive = wrong_zero = 0
    for group, scores in zip(groups, advantages):
        correct = sum(reward['assessment'] for reward in group['rewards'])
        total = len(group['rewards'])
        kind = 'all_correct' if correct == total else 'all_wrong' if correct == 0 else 'mixed'
        kinds[kind] += 1
        label = group['row']['assessment']
        if label not in classes:
            raise ValueError(f'Unknown GT assessment class: {label}')
        classes[label]['responses'] += total
        classes[label]['correct'] += correct
        for reward, score in zip(group['rewards'], scores):
            wrong_positive += reward['assessment'] == 0 and score > 1e-8
            wrong_zero += reward['assessment'] == 0 and abs(score) <= 1e-8
    for value in classes.values():
        value['sampled_accuracy'] = value['correct'] / value['responses'] if value['responses'] else None
    return dict(group_types=kinds, classes=classes,
                raw_reward_means={key: sum(r[key] for r in raw) / len(raw) for key in COMPONENTS},
                optimization_reward_means={key: sum(r[key] for r in shaped) / len(shaped) for key in COMPONENTS},
                wrong_positive_advantages=wrong_positive, wrong_zero_advantages=wrong_zero,
                zero_task_batch=all(abs(a) <= 1e-8 for group in advantages for a in group))
