"""Masked reward and diagnostic functions for the construction v5 contract."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .parsing import canonical_type_equality, normalize_surface
from .schemas import ParsedAnswer, RewardResult


def assessment_reward(parsed: ParsedAnswer, reference: str) -> RewardResult:
    """Score the binary decision for every sample with a parseable Assessment."""
    if parsed.assessment is None:
        return RewardResult.scored(0.0, "assessment_unparseable", role="constraint")
    correct = parsed.assessment == normalize_surface(reference)
    return RewardResult.scored(float(correct), "assessment_compared", role="constraint")


def structure_reward(
    parsed: ParsedAnswer,
    canonicalize: Callable[[str], str],
) -> RewardResult:
    """Check output grammar and equality of Related and grounding type sets."""
    equality, details = canonical_type_equality(parsed, canonicalize)
    value = float(parsed.full_structure_valid and equality)
    return RewardResult.scored(
        value,
        "structure_and_type_equality_checked",
        details={**details, "parser_errors": list(parsed.errors)},
    )


def situation_label_reward(
    parsed: ParsedAnswer,
    reference: ParsedAnswer,
    assessment: RewardResult,
) -> RewardResult:
    """Check source scenario wording only for assessment-correct rollouts."""
    if not assessment.valid or assessment.value != 1.0:
        return RewardResult.masked("assessment_incorrect_condition")
    if parsed.situation is None or reference.situation is None:
        return RewardResult.masked("situation_unparseable")
    equal = normalize_surface(parsed.situation) == normalize_surface(reference.situation)
    return RewardResult.scored(float(equal), "source_situation_label_compared")


def name_iou_reward(
    match_bundle: Mapping[str, Any],
    threshold: float,
    *,
    role: str = "objective",
) -> RewardResult:
    """Score annotated-object recall while ignoring unannotated extra predictions."""
    truth_count = len(match_bundle["truth"])
    if truth_count == 0:
        return RewardResult.masked("no_annotated_objects", role=role)
    matching = match_bundle["matching"]
    matched = int(matching["matched"])
    return RewardResult.scored(
        matched / truth_count,
        "canonical_annotated_object_recall",
        role=role,
        details={
            "threshold": threshold,
            "matched": matched,
            "annotated_gt": truth_count,
            "matched_pairs": matching["matched_pairs"],
            "unmatched_truth_indices": matching["unmatched_truth_indices"],
            "unmatched_prediction_indices": matching["unmatched_prediction_indices"],
        },
    )


def _center_inside(box: tuple[float, float, float, float], region: list[float]) -> bool:
    """Return whether one normalized prediction center lies in a pixel-frame region."""
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def situation_bbox_center_diagnostic(
    parsed: ParsedAnswer,
    source_row: Mapping[str, Any],
) -> RewardResult:
    """Report whether every predicted center falls inside a situation region.

    The return role is permanently ``diagnostic``. Callers must not add it to
    the learning objective because situation boxes can cover broad context.
    """
    regions = source_row.get("metadata", {}).get("situation_bboxes_xyxy_px", [])
    if not parsed.objects:
        return RewardResult.masked("no_parsed_objects", role="diagnostic")
    if not regions:
        return RewardResult.masked("no_situation_bbox", role="diagnostic")
    width, height = source_row["width"], source_row["height"]
    pixel_boxes = [
        (
            value.box_norm[0] * width / 1000,
            value.box_norm[1] * height / 1000,
            value.box_norm[2] * width / 1000,
            value.box_norm[3] * height / 1000,
        )
        for value in parsed.objects
    ]
    flags = [any(_center_inside(box, region) for region in regions) for box in pixel_boxes]
    return RewardResult.scored(
        float(all(flags)),
        "predicted_centers_checked_against_situation_bbox",
        role="diagnostic",
        details={"per_object_center_inside": flags},
    )


def _optional_boolean(value: Any) -> bool | None:
    """Parse human-review booleans while preserving missing values."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    return None


def factuality_reward(review: Mapping[str, Any] | None) -> RewardResult:
    """Average only human-reviewed target, state, and relation judgments."""
    if not review:
        return RewardResult.masked("reviewability_missing")
    reviewability = str(review.get("reviewability", "")).strip().casefold()
    if reviewability not in {"clear", "partial"}:
        return RewardResult.masked(
            "unreviewable_or_missing_reviewability", details={"reviewability": reviewability or None}
        )
    fields = ("target_object_correct", "state_correct", "relation_correct")
    parsed = {field: _optional_boolean(review.get(field)) for field in fields}
    valid = [value for value in parsed.values() if value is not None]
    if not valid:
        return RewardResult.masked(
            "no_reviewed_factuality_fields", details={"reviewability": reviewability}
        )
    return RewardResult.scored(
        sum(valid) / len(valid),
        "reviewed_factuality_mean",
        details={"reviewability": reviewability, "fields": parsed},
    )


def instance_link_reward(review: Mapping[str, Any] | None) -> RewardResult:
    """Score instance linkage only when a dedicated human label exists."""
    if not review:
        return RewardResult.masked("instance_link_label_missing")
    reviewability = str(review.get("reviewability", "")).strip().casefold()
    if reviewability not in {"clear", "partial"}:
        return RewardResult.masked(
            "unreviewable_or_missing_reviewability", details={"reviewability": reviewability or None}
        )
    for field in ("grounding_target_link_correct", "instance_link_correct"):
        value = _optional_boolean(review.get(field))
        if value is not None:
            return RewardResult.scored(
                float(value), "reviewed_instance_link", details={"source_field": field}
            )
    return RewardResult.masked("instance_link_label_missing")
