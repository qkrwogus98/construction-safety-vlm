"""Mask-preserving statistics for component-wise GRPO advantages."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .schemas import RewardResult


@dataclass(frozen=True)
class NormalizationResult:
    """Normalized advantages plus enough metadata to diagnose lost signal."""

    advantages: tuple[float, ...]
    valid_mask: tuple[bool, ...]
    valid_count: int
    mean: float | None
    std: float | None
    status: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "advantages": list(self.advantages),
            "valid_mask": list(self.valid_mask),
            "valid_count": self.valid_count,
            "mean": self.mean,
            "std": self.std,
            "status": self.status,
        }


def masked_mean(results: Sequence[RewardResult]) -> tuple[float | None, int]:
    """Compute a mean over applicable rewards only."""
    values = [float(result.value) for result in results if result.valid]
    return (sum(values) / len(values), len(values)) if values else (None, 0)


def masked_group_normalize(
    results: Sequence[RewardResult],
    *,
    epsilon: float = 1e-8,
) -> NormalizationResult:
    """Normalize one reward component within a rollout group.

    Invalid entries get a numerical zero only in the returned advantage tensor;
    ``valid_mask`` remains false so callers can exclude them from objectives and
    denominators. A group with no variation carries no learning signal.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    mask = tuple(result.valid for result in results)
    values = [float(result.value) for result in results if result.valid]
    if not values:
        return NormalizationResult(tuple(0.0 for _ in results), mask, 0, None, None, "all_invalid")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return NormalizationResult(
            tuple(0.0 for _ in results), mask, 1, mean, 0.0, "single_valid"
        )
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    if std <= epsilon:
        return NormalizationResult(
            tuple(0.0 for _ in results), mask, len(values), mean, std, "zero_variance"
        )
    iterator = iter(values)
    advantages = tuple(
        (next(iterator) - mean) / (std + epsilon) if valid else 0.0 for valid in mask
    )
    return NormalizationResult(advantages, mask, len(values), mean, std, "ok")
