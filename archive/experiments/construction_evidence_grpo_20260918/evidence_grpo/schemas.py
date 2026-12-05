"""Small immutable data contracts shared by parsing and verifier code."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PredictedObject:
    """One object name and its model-produced normalized 0--1000 box."""

    name: str
    box_norm: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {"name": self.name, "box_norm": list(self.box_norm)}


@dataclass(frozen=True)
class ParsedAnswer:
    """Syntactic parse of one v5 response, including explicit format errors."""

    objects: tuple[PredictedObject, ...]
    assessment: str | None
    situation: str | None
    related_types: tuple[str, ...]
    full_structure_valid: bool
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "objects": [value.to_dict() for value in self.objects],
            "assessment": self.assessment,
            "situation": self.situation,
            "related_types": list(self.related_types),
            "full_structure_valid": self.full_structure_valid,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class RewardResult:
    """A reward value and its applicability mask.

    An unreviewable or unannotated item is represented by ``valid=False`` and
    ``value=None``.  It must never be silently converted into a zero reward.
    """

    value: float | None
    valid: bool
    reason: str
    role: str = "objective"
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject contradictory masks and non-finite reward values."""
        if self.valid != (self.value is not None):
            raise ValueError("RewardResult requires valid iff value is not None")
        if self.value is not None and not math.isfinite(float(self.value)):
            raise ValueError("Reward values must be finite")
        if self.role not in {"objective", "constraint", "diagnostic"}:
            raise ValueError(f"Unknown reward role: {self.role}")

    @classmethod
    def scored(
        cls,
        value: float,
        reason: str,
        *,
        role: str = "objective",
        details: dict[str, Any] | None = None,
    ) -> "RewardResult":
        """Construct an applicable reward."""
        return cls(float(value), True, reason, role, details or {})

    @classmethod
    def masked(
        cls,
        reason: str,
        *,
        role: str = "objective",
        details: dict[str, Any] | None = None,
    ) -> "RewardResult":
        """Construct an inapplicable reward without treating it as failure."""
        return cls(None, False, reason, role, details or {})

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)
