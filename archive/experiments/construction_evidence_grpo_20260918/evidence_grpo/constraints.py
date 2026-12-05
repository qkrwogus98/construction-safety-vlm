"""Adaptive Lagrange multiplier with explicit applicability masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .masked_stats import masked_mean
from .schemas import RewardResult


@dataclass(frozen=True)
class DualUpdate:
    """Audit record for one multiplier update attempt."""

    old_lambda: float
    new_lambda: float
    observed_mean: float | None
    valid_count: int
    target: float
    updated: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return self.__dict__.copy()


@dataclass
class DualConstraint:
    """Maintain a nonnegative multiplier for a lower-bound constraint."""

    target: float
    learning_rate: float
    lambda_value: float = 0.0
    lambda_max: float | None = None

    def __post_init__(self) -> None:
        """Reject invalid optimizer settings before training starts."""
        if not 0 <= self.target <= 1:
            raise ValueError("target must be between zero and one")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.lambda_value < 0:
            raise ValueError("lambda_value must be nonnegative")
        if self.lambda_max is not None and self.lambda_max < self.lambda_value:
            raise ValueError("lambda_max must not be below the initial lambda")

    def update(self, results: Sequence[RewardResult]) -> DualUpdate:
        """Increase lambda when the valid-batch mean is below the target.

        When every item is masked, the multiplier remains exactly unchanged.
        """
        observed, valid_count = masked_mean(results)
        old = float(self.lambda_value)
        if observed is None:
            return DualUpdate(old, old, None, 0, self.target, False, "all_invalid_skip")
        candidate = max(0.0, old + self.learning_rate * (self.target - observed))
        if self.lambda_max is not None:
            candidate = min(candidate, self.lambda_max)
        self.lambda_value = candidate
        return DualUpdate(old, candidate, observed, valid_count, self.target, True, "updated")
