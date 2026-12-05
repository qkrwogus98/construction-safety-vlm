"""Training-only situation-focus contract and deterministic geometry utilities."""
from __future__ import annotations

import math
import re


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
BOX = re.compile(
    r"\[\s*(" + NUMBER + r")\s*,\s*(" + NUMBER + r")\s*,\s*(" + NUMBER
    + r")\s*,\s*(" + NUMBER + r")\s*\]"
)
FOCUS = re.compile(
    r"\A\s*<focus>\s*\n[ \t]*Situation Box:[ \t]*(?P<box>"
    + BOX.pattern
    + r")[ \t]*\n\s*</focus>\s*(?P<remainder><grounding>.*</answer>)\s*\Z",
    re.S,
)

PROMPT_VERSION = "single_situation_v6_focus_types_no_observation"
ANSWER_VERSION = "construction-safety-v6-focus-types-v1"


def format_coordinate(value: float) -> str:
    """Format normalized coordinates deterministically without meaningless zeroes."""
    return f"{value:.4f}".rstrip("0").rstrip(".")


def format_box(box: list[float]) -> str:
    """Render one xyxy box using the frozen four-decimal output convention."""
    return "[" + ", ".join(format_coordinate(value) for value in box) + "]"


def normalize_situation_box(
    pixel_box: list[float], width: int, height: int, max_clip_px: float = 5.0
) -> tuple[list[float], dict]:
    """Clip only tiny annotation overshoots, then map pixel xyxy to 0--1000."""
    if len(pixel_box) != 4 or width <= 0 or height <= 0:
        raise ValueError("A four-value box and positive image dimensions are required")
    values = [float(value) for value in pixel_box]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Situation box contains a nonfinite coordinate")
    x1, y1, x2, y2 = values
    overshoot = max(0.0, -x1, -y1, x2 - width, y2 - height)
    if overshoot > max_clip_px:
        raise ValueError(f"Situation box exceeds image by {overshoot:.4f}px")
    clipped = [max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)]
    if not (clipped[0] < clipped[2] and clipped[1] < clipped[3]):
        raise ValueError("Situation box is degenerate after boundary clipping")
    normalized = [
        clipped[0] * 1000.0 / width,
        clipped[1] * 1000.0 / height,
        clipped[2] * 1000.0 / width,
        clipped[3] * 1000.0 / height,
    ]
    audit = {
        "original_bbox_xyxy_px": values,
        "clipped_bbox_xyxy_px": clipped,
        "was_clipped": clipped != values,
        "max_overshoot_px": overshoot,
        "max_clip_px": max_clip_px,
    }
    return normalized, audit


def add_focus_to_prompt(prompt: str) -> str:
    """Insert the focus task into the exact v5 prompt without changing its other rules."""
    anchor = "Return exactly one <grounding> block followed by one <answer> block:"
    if prompt.count(anchor) != 1 or "<focus>" in prompt:
        raise ValueError("Unexpected source prompt; focus contract cannot be inserted safely")
    explanation = (
        "Before grounding, predict one coarse Situation Box covering the primary safety-related "
        "situation and the surrounding context needed to judge it. This is one situation region, "
        "not an object box. Use the same 0–1000 normalized coordinate system.\n\n"
        "Return exactly one focus block followed by one grounding block and one answer block:\n"
        "<focus>\nSituation Box: [x_min, y_min, x_max, y_max]\n</focus>"
    )
    return prompt.replace(anchor, explanation)


def add_focus_to_answer(answer: str, normalized_box: list[float]) -> str:
    """Prefix the approved v5 answer while preserving it byte-for-byte afterward."""
    if not re.fullmatch(r"\s*<grounding>.*?</grounding>\s*<answer>.*?</answer>\s*", answer, re.S):
        raise ValueError("Source answer does not follow the v5 grounding/answer contract")
    return f"<focus>\nSituation Box: {format_box(normalized_box)}\n</focus>\n" + answer.strip()


def parse_focus_response(text: str) -> dict:
    """Parse exactly one leading focus box and return the untouched v5 remainder."""
    match = FOCUS.fullmatch(text)
    if match is None:
        return {"valid": False, "bbox": None, "remainder": None, "reason": "invalid_focus_structure"}
    box_match = BOX.fullmatch(match.group("box"))
    if box_match is None:
        return {"valid": False, "bbox": None, "remainder": None, "reason": "invalid_focus_box_syntax"}
    box = [float(value) for value in box_match.groups()]
    if not all(math.isfinite(value) for value in box) or not (
        0.0 <= box[0] < box[2] <= 1000.0 and 0.0 <= box[1] < box[3] <= 1000.0
    ):
        return {"valid": False, "bbox": box, "remainder": match.group("remainder"), "reason": "invalid_focus_geometry"}
    return {"valid": True, "bbox": box, "remainder": match.group("remainder"), "reason": None}


def box_iou(first: list[float], second: list[float]) -> float:
    """Compute ordinary intersection-over-union for two valid xyxy boxes."""
    ix1, iy1 = max(first[0], second[0]), max(first[1], second[1])
    ix2, iy2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union > 0 else 0.0


def focus_metrics(text: str, target_box: list[float]) -> dict:
    """Score focus syntax and IoU without assigning semantic correctness to the coarse box."""
    parsed = parse_focus_response(text)
    return {
        "focus_format_valid": parsed["valid"],
        "focus_iou": box_iou(parsed["bbox"], target_box) if parsed["valid"] else 0.0,
        "focus_bbox": parsed["bbox"],
        "focus_parse_reason": parsed["reason"],
    }
