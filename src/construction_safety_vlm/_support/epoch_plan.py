"""Deterministic multi-epoch batches indexed by the global optimizer window."""
from __future__ import annotations

import hashlib
import json
from typing import Sequence

from ..rewards import stable_order


def _positive_integer(value: int, name: str) -> None:
    """Reject fractional, boolean and nonpositive counts before scheduling work."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class EpochBatches:
    """Reconstruct each epoch from the seed; retain only the current sorted epoch.

    A global zero-based index is the number of already-completed optimizer steps.
    Thus resuming at a completed epoch boundary automatically selects the first
    batch of the following epoch. The original core.stable_order defines all
    ordering, including epoch zero; no additional RNG state is needed.
    """

    def __init__(self, rows: Sequence[dict], seed: int, batch_size: int):
        """Require a nonempty unique-ID pool that divides into complete batches."""
        _positive_integer(batch_size, "batch_size")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self._rows = tuple(rows)
        if not self._rows:
            raise ValueError("Training pool must not be empty")
        ids = [row.get("id") for row in self._rows]
        if any(not isinstance(row_id, str) or not row_id for row_id in ids):
            raise ValueError("Every training row needs a nonempty string ID")
        if len(set(ids)) != len(ids):
            raise ValueError("Training IDs must be unique")
        if len(self._rows) % batch_size:
            raise ValueError("Training pool must divide exactly by batch_size; no rows may be dropped")
        self.seed = seed
        self.batch_size = batch_size
        self.steps_per_epoch = len(self._rows) // batch_size
        self._cached_epoch: int | None = None
        self._ordered: list[dict] = []
        self._order_hash: str | None = None

    def batch(self, index0: int) -> tuple[list[dict], int, int, str]:
        """Return rows, one-based epoch/within-epoch step and the epoch ID hash.

        The hash is SHA-256 of the complete ordered ID list encoded as compact
        UTF-8 JSON. Callers can place it in their normal progress/checkpoint logs
        without storing all epoch permutations. Requests may arrive out of order,
        as during resume tests; each order is regenerated deterministically.
        """
        if isinstance(index0, bool) or not isinstance(index0, int) or index0 < 0:
            raise ValueError("Global batch index must be a nonnegative integer")
        epoch0, within0 = divmod(index0, self.steps_per_epoch)
        if self._cached_epoch != epoch0:
            self._ordered = stable_order(self._rows, self.seed, epoch0)
            payload = json.dumps([row["id"] for row in self._ordered],
                                 ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._order_hash = hashlib.sha256(payload).hexdigest()
            self._cached_epoch = epoch0
        start = within0 * self.batch_size
        selected = self._ordered[start:start + self.batch_size]
        if len(selected) != self.batch_size or self._order_hash is None:
            raise RuntimeError("Internal epoch plan produced an incomplete batch")
        return selected, epoch0 + 1, within0 + 1, self._order_hash


def full_validation_schedule(horizon: int, interval: int, epoch_steps: int,
                             evaluate_at_start: bool = True) -> list[int]:
    """Evaluate global intervals, epoch ends and final; optionally evaluate step zero.

    Intervals never restart at epoch boundaries. A final partial epoch is also
    evaluated, while overlapping interval/epoch/final steps appear only once.
    """
    for value, name in ((horizon, "horizon"), (interval, "interval"), (epoch_steps, "epoch_steps")):
        _positive_integer(value, name)
    if not isinstance(evaluate_at_start, bool):
        raise ValueError('evaluate_at_start must be a boolean')
    steps = {horizon, *range(interval, horizon + 1, interval),
             *range(epoch_steps, horizon + 1, epoch_steps)}
    if evaluate_at_start:
        steps.add(0)
    return sorted(steps)
