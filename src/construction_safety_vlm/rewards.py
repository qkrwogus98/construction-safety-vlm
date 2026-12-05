"""Step 2 — score four response properties and compute relative advantages.

Read score_components, then batch_advantages. Constant reward groups produce
zero learning signal; equal component weights need not imply equal gradients.
"""
from __future__ import annotations

import hashlib
import itertools
import math


COMPONENTS = ("assessment", "structure", "object_iou", "situation_iou")
ARMS = ("raw_sum", "separate_norm")


def sample_std(values: list[float]) -> float:
    """Return the within-group sample standard deviation used by GRPO."""
    if len(values) < 2 or any(not math.isfinite(value) for value in values):
        raise ValueError("At least two finite values are required")
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def normalize(values: list[float], epsilon: float = 1e-4) -> tuple[list[float], float]:
    """Normalize one rollout group; a constant reward produces exact zero signal."""
    deviation = sample_std(values)
    if deviation == 0.0:
        return [0.0] * len(values), deviation
    mean = sum(values) / len(values)
    return [(value - mean) / (deviation + epsilon) for value in values], deviation


def score_components(text, row, ontology, object_scorer, focus_parser, v5_structure_parser) -> dict[str, float]:
    """Score four independent components without using situation IoU as an object gate."""
    # The frozen continuous-IoU scorer consumes the evaluation parser's
    # ``The {name} at [box]`` representation.  Reuse the audited v5 converter
    # instead of adding a second Object-line parser here.
    from ._support.situation_prompt_v5 import scoring_text
    grounding = object_scorer(scoring_text(text), row, ontology)
    focus = focus_parser(text)
    v5_valid = False
    if focus["valid"]:
        v5_valid = bool(v5_structure_parser(focus["remainder"])["valid_structure"])
    target = row["focus_bbox_normalized_1000"]
    situation_iou = 0.0
    if focus["valid"]:
        from ._support.focus_contract import box_iou
        situation_iou = box_iou(focus["bbox"], target)
    object_iou = grounding["grounding"]
    if object_iou is None:
        raise ValueError(f"{row['id']}: object annotations are required for this comparison")
    result = {
        "assessment": float(grounding["state"]),
        "structure": float(focus["valid"] and v5_valid),
        "object_iou": float(object_iou),
        "situation_iou": float(situation_iou),
    }
    if any(not 0.0 <= value <= 1.0 or not math.isfinite(value) for value in result.values()):
        raise ValueError("Reward components must be finite values in [0,1]")
    return result


def group_advantages(rewards: list[dict[str, float]], arm: str, weights: dict[str, float], epsilon: float = 1e-4):
    """Compute either one normalization after summation or GDPO-style separate normalization."""
    if arm not in ARMS or len(rewards) < 2 or set(weights) != set(COMPONENTS):
        raise ValueError("Invalid arm, group, or component weights")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Weights must be finite and nonnegative")
    if any(set(item) != set(COMPONENTS) for item in rewards):
        raise ValueError("Every rollout must contain all reward components")
    raw_totals = [sum(weights[name] * item[name] for name in COMPONENTS) for item in rewards]
    component_normalized, component_std = {}, {}
    for name in COMPONENTS:
        component_normalized[name], component_std[name] = normalize([item[name] for item in rewards], epsilon)
    if arm == "raw_sum":
        advantages, total_std = normalize(raw_totals, epsilon)
    else:
        advantages = [sum(weights[name] * component_normalized[name][index] for name in COMPONENTS)
                      for index in range(len(rewards))]
        total_std = sample_std(raw_totals)
    audit = {
        "arm": arm,
        "raw_total_rewards": raw_totals,
        "raw_total_std": total_std,
        "component_std": component_std,
        "zero_variance_components": [name for name, value in component_std.items() if value == 0.0],
        "component_normalized": component_normalized,
    }
    return advantages, audit


def discordance_rate(rewards: list[dict[str, float]], left: str, right: str) -> dict:
    """Measure rollout pairs for which two components prefer opposite candidates."""
    if left not in COMPONENTS or right not in COMPONENTS:
        raise ValueError("Unknown reward component")
    comparable = discordant = 0
    for first, second in itertools.combinations(rewards, 2):
        delta_left = first[left] - second[left]
        delta_right = first[right] - second[right]
        if delta_left != 0 and delta_right != 0:
            comparable += 1
            discordant += delta_left * delta_right < 0
    return {
        "left": left,
        "right": right,
        "comparable_pairs": comparable,
        "discordant_pairs": discordant,
        "rate": discordant / comparable if comparable else None,
    }


def batch_advantages(groups, arm, weights, epsilon=1e-4):
    """Normalize per image, then whiten G0/G2 over all responses in the optimizer batch."""
    intermediate, audits = zip(*(group_advantages(group, arm, weights, epsilon) for group in groups))
    flat = [value for group in intermediate for value in group]
    if arm == 'separate_norm':
        final, deviation = normalize(flat, epsilon)
    else:
        final, deviation = flat, sample_std(flat)
    result, cursor = [], 0
    for group in intermediate:
        result.append(final[cursor:cursor + len(group)])
        cursor += len(group)
    audit = dict(applied=arm == 'separate_norm', responses=len(flat),
                 intermediate_mean=sum(flat) / len(flat), intermediate_std=deviation,
                 final_mean=sum(final) / len(final), final_std=sample_std(final),
                 epsilon=epsilon, weighting='one weight per response', intermediate=list(intermediate))
    return result, list(audits), audit


def stable_order(rows: list[dict], seed: int, epoch: int = 0) -> list[dict]:
    """Create a deterministic full-pool order independent of Python hash randomization."""
    return sorted(rows, key=lambda row: hashlib.sha256(f"{seed}:{epoch}:{row['id']}".encode()).hexdigest())


def rollout_seed(seed: int, step: int, row_id: str, generation: int) -> int:
    """Derive one reproducible 63-bit seed for every sampled candidate."""
    digest = hashlib.sha256(f"{seed}:{step}:{row_id}:{generation}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def select_validation(rows: list[dict], count: int, seed: int) -> list[dict]:
    """Select an equal normal/abnormal fixed monitor with stable scenario diversity."""
    if count < 2 or count % 2:
        raise ValueError("Validation monitor size must be a positive even number")
    selected = []
    for assessment in ("normal", "abnormal"):
        candidates = [row for row in stable_order(rows, seed) if row["assessment"] == assessment]
        buckets = {}
        for row in candidates:
            buckets.setdefault(row["scenario"], []).append(row)
        keys = sorted(buckets, key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest())
        ordered = [buckets[key][depth] for depth in range(max(map(len, buckets.values())))
                   for key in keys if depth < len(buckets[key])]
        selected.extend(ordered[: count // 2])
    return selected
