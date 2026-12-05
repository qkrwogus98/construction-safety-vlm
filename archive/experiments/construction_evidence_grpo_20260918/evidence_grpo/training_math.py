"""Pure helpers for the reviewability-aware evidence-constrained objective."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .masked_stats import NormalizationResult


def combine_separated_advantages(
    normalized: Mapping[str, NormalizationResult],
    objective_weights: Mapping[str, float],
    *,
    constraint_component: str,
    lambda_value: float,
) -> tuple[list[float], dict[str, Any]]:
    """Add separately normalized evidence terms and the accuracy constraint.

    A masked or constant component contributes exactly zero. We do not divide by
    the number of active components: two independently verified errors may create
    a stronger update than one error, and missing annotations never become a
    negative observation.
    """
    if not math.isfinite(lambda_value) or lambda_value < 0:
        raise ValueError("lambda_value must be finite and nonnegative")
    if constraint_component not in normalized:
        raise KeyError(constraint_component)
    size = len(normalized[constraint_component].advantages)
    combined = [0.0] * size
    active: list[str] = []
    for name, weight in objective_weights.items():
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid objective weight for {name}: {weight}")
        result = normalized[name]
        if len(result.advantages) != size:
            raise ValueError("All component groups must have equal rollout counts")
        if result.status == "ok" and weight:
            active.append(name)
        for index, advantage in enumerate(result.advantages):
            combined[index] += weight * advantage
    constraint = normalized[constraint_component]
    for index, advantage in enumerate(constraint.advantages):
        combined[index] += lambda_value * advantage
    if any(not math.isfinite(value) for value in combined):
        raise FloatingPointError("Combined advantage is nonfinite")
    return combined, {
        "active_objective_components": active,
        "constraint_has_group_signal": constraint.status == "ok",
        "lambda_used": lambda_value,
    }

