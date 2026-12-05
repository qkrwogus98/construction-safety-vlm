#!/usr/bin/env python3
"""Explain G5 credit routing using synthetic rewards and the original source.

This standard-library-only example does not load a model, inspect an image,
train, or measure performance. Token pieces are explicitly invented. A small
list-backed vector supplies the assignment interface used by the production
routing helper; it does not implement PyTorch tensors or automatic gradients.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time


def log(event: str, **fields: object) -> None:
    """Emit timestamped JSON progress and results without creating output files."""
    print(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                      "event": event, **fields}, allow_nan=False), flush=True)


class SyntheticTokenizer:
    """Decode fixed synthetic pieces, preserving their declared boundaries."""

    def __init__(self, pieces: list[str]) -> None:
        """Declare the final synthetic piece to be the end-of-sequence marker."""
        self.pieces = pieces
        self.eos_token_id = len(pieces) - 1
        self.all_special_ids = [self.eos_token_id]

    def decode(self, ids: list[int], **_kwargs: object) -> str:
        """Join the supplied pieces; this is not a real model tokenizer."""
        return "".join(self.pieces[index] for index in ids)


class ListVector:
    """Provide only the vector operations needed by the real routing helper."""

    def __init__(self, values: list[float]) -> None:
        """Keep plain numbers with a one-dimensional shape; no gradients exist."""
        self.values = values
        self.ndim = 1
        self.shape = (len(values),)

    def numel(self) -> int:
        """Return the count of synthetic log-probability positions."""
        return len(self.values)

    def new_full(self, shape: tuple[int, ...], value: float) -> ListVector:
        """Create a filled list for the production helper's per-token credits."""
        if len(shape) != 1:
            raise ValueError("The demo supports one-dimensional vectors only")
        return ListVector([value] * shape[0])

    def __setitem__(self, interval: slice, value: float) -> None:
        """Fill an interval selected by the original token-routing implementation."""
        for index in range(*interval.indices(len(self.values))):
            self.values[index] = value


def main() -> int:
    """Show why strong localization can reward a wrong class, then route credit."""
    started = time.monotonic()
    log("demo_started", scope="synthetic arithmetic and routing only",
        randomness="none; fixed rewards and token pieces")
    try:
        from construction_safety_vlm.rewards import COMPONENTS, batch_advantages
        from construction_safety_vlm.credit_assignment import (
            credit_loss_arguments,
            decompose_batch_contributions,
        )

        # Two invented images each have four candidate responses. The first
        # image's true class is Abnormal. Its first candidate says Normal but
        # has the best box scores. Both groups share one batch normalization.
        groups = [
            [
                dict(assessment=0.0, structure=1.0, object_iou=1.0, situation_iou=1.0),
                dict(assessment=1.0, structure=1.0, object_iou=0.1, situation_iou=0.1),
                dict(assessment=1.0, structure=1.0, object_iou=0.2, situation_iou=0.2),
                dict(assessment=0.0, structure=1.0, object_iou=0.3, situation_iou=0.3),
            ],
            [
                dict(assessment=0.0, structure=1.0, object_iou=0.8, situation_iou=0.9),
                dict(assessment=1.0, structure=1.0, object_iou=0.2, situation_iou=0.3),
                dict(assessment=0.0, structure=1.0, object_iou=0.3, situation_iou=0.2),
                dict(assessment=1.0, structure=1.0, object_iou=0.4, situation_iou=0.1),
            ],
        ]
        weights = dict.fromkeys(COMPONENTS, 1.0)
        advantages, audits, batch = batch_advantages(groups, "separate_norm", weights)
        contributions, conservation = decompose_batch_contributions(
            advantages, audits, batch, weights
        )
        log("rewards_normalized", inspected_image_ground_truth="Abnormal",
            synthetic_reward_groups=groups, response_advantages=advantages,
            component_contributions=contributions,
            maximum_conservation_error=conservation["maximum_conservation_error"])

        # Large prefix/suffix pieces are deliberate simplifications. Actual
        # model tokens have different boundaries; the original parser still
        # decides which supplied positions are safe to route in this example.
        pieces = [
            "<focus>\nSituation Box: [0, 0, 1000, 1000]\n</focus>\n"
            "<grounding>\nObject: worker; Box: [0, 0, 1000, 1000]\n"
            "</grounding>\n<answer>\nAssessment:",
            " Normal",
            "\nSituation: synthetic example only\nRelated objects: worker\n</answer>",
            "<synthetic_eos>",
        ]
        original = advantages[0][0]
        routed, audit = credit_loss_arguments(
            ListVector([0.0] * len(pieces)), SyntheticTokenizer(pieces),
            list(range(len(pieces))), True, original, contributions[0][0], True
        )
        if not isinstance(routed, ListVector) or audit["reason"] != "ok":
            raise RuntimeError(f"Synthetic class span was not routed: {audit}")
        if not (original > 0.0 and audit["class_advantage"] < 0.0):
            raise RuntimeError("The fixed demonstration no longer shows the expected sign change")
        log("class_credit_routed", generated_class="Normal", ground_truth="Abnormal",
            original_response_advantage=original, routing=audit,
            token_pieces=pieces, routed_token_advantages=routed.values)
        print(
            "The invented response makes the wrong Normal decision. Its strong box "
            "scores give it a positive mixed advantage. G5 removes the object/situation "
            "contributions only at the identified class token, making that token's "
            "advantage negative in this example. Other positions keep the original "
            "advantage. Structure credit remains by design (zero here because all "
            "synthetic structure rewards are equal). This illustrates direct credit "
            "assignment, not an accuracy gain or a full training update."
        )
    except Exception as exc:
        log("demo_complete", success=False, error=f"{type(exc).__name__}: {exc}",
            elapsed_seconds=round(time.monotonic() - started, 6))
        return 1
    log("demo_complete", success=True,
        limitations="no real tokenizer, image, model inference, CE/KL loss, or autograd",
        elapsed_seconds=round(time.monotonic() - started, 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
