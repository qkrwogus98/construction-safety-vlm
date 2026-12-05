"""Deterministic candidate-box data for train-only GRPO selection experiments.

Only ``example['policy']`` may be passed to the model. The remaining fields are
private reward metadata. Random candidate order removes fixed answer positions;
it does not remove geometric shortcuts, which ``nonvisual_baselines`` audits.
"""

import hashlib
import json
import logging
import math
import random
from collections.abc import Mapping, Sequence


LOGGER = logging.getLogger(__name__)
POLICY_FIELDS = (
    "id", "image", "image_sha256", "width", "height", "exif_orientation",
    "image_orientation_policy",
)
LETTERS = "ABCD"


def _box(value):
    """Validate finite, positive-area xyxy coordinates in the 0–1000 frame."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 4:
        raise ValueError("A box must contain exactly four numeric coordinates")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        raise ValueError("Box coordinates must be real numbers, not labels or booleans")
    box = tuple(float(x) for x in value)
    if not all(math.isfinite(x) and 0 <= x <= 1000 for x in box):
        raise ValueError("Box coordinates must be finite and within [0, 1000]")
    if not (box[0] < box[2] and box[1] < box[3]):
        raise ValueError("Box coordinates must have positive width and height")
    return box


def iou(a, b):
    """Return intersection over union for two valid normalized xyxy boxes."""
    a, b = _box(a), _box(b)
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def _digest(seed, sample_id, purpose):
    """Create a stable seed/order key without Python's process-randomized hash."""
    payload = json.dumps([seed, sample_id, purpose], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).digest()


def _rounded(box):
    """Give every candidate the same four-decimal coordinate precision."""
    return tuple(round(float(x), 4) for x in box)


def _fit_box(cx, cy, width, height):
    """Move a rectangle inside the image, preserving size whenever possible."""
    width, height = min(1000.0, max(0.0001, width)), min(1000.0, max(0.0001, height))
    x1 = min(max(cx - width / 2, 0.0), 1000.0 - width)
    y1 = min(max(cy - height / 2, 0.0), 1000.0 - height)
    return _rounded((x1, y1, x1 + width, y1 + height))


def _negative(target, existing, rng, kind):
    """Build a distinct non-target box using bounded attempts and safe fallbacks."""
    width, height = target[2] - target[0], target[3] - target[1]
    cx, cy = (target[0] + target[2]) / 2, (target[1] + target[3]) / 2
    low, high = (0.10, 0.85) if kind == "moderate_overlap" else (0.0, 0.35)
    for _ in range(128):
        if kind == "moderate_overlap":
            box = _fit_box(
                cx + rng.uniform(-0.65, 0.65) * width,
                cy + rng.uniform(-0.65, 0.65) * height,
                width * rng.uniform(0.65, 1.35), height * rng.uniform(0.65, 1.35),
            )
        elif kind == "displaced":
            box = _fit_box(
                rng.uniform(0, 1000), rng.uniform(0, 1000),
                width * rng.uniform(0.2, 0.9), height * rng.uniform(0.2, 0.9),
            )
        else:
            box = _fit_box(
                rng.uniform(0, 1000), rng.uniform(0, 1000),
                rng.uniform(30, 800), rng.uniform(30, 800),
            )
        try:
            score = iou(box, target)
        except ValueError:
            continue
        if box not in existing and low <= score <= high:
            return box, kind

    # Very narrow boxes can make a moderate-overlap candidate unrepresentable.
    # A disjoint corner box still provides a valid wrong choice and score spread.
    corners = [(0, 0, 100, 100), (900, 0, 1000, 100),
               (0, 900, 100, 1000), (900, 900, 1000, 1000)]
    rng.shuffle(corners)
    for corner in corners:
        box = _rounded(corner)
        if box not in existing and iou(box, target) <= 0.35:
            return box, kind + "_corner_fallback"
    raise ValueError("Could not build distinct negative candidate boxes")


def _check_train_row(row):
    """Reject explicitly non-training rows and missing policy-safe input fields."""
    if not isinstance(row, Mapping):
        raise ValueError("Each row must be a mapping")
    if "split" in row and row["split"] not in ("train", "training"):
        raise ValueError("Candidate construction accepts training rows only")
    missing = [key for key in POLICY_FIELDS if key not in row]
    if missing:
        raise ValueError("Missing policy fields: " + ", ".join(missing))
    if row["id"] is None or row["id"] == "":
        raise ValueError("A nonempty sample id is required")


def make_example(row, seed):
    """Create four shuffled choices and isolated GT metadata from one train row."""
    _check_train_row(row)
    target = _box(row["focus_bbox_normalized_1000"])
    rounded_target = _rounded(target)
    try:
        target_iou = iou(rounded_target, target)
    except ValueError as exc:
        raise ValueError("GT box collapses at four-decimal candidate precision") from exc
    if target_iou < 0.98:
        raise ValueError("GT box cannot retain IoU >= 0.98 at four-decimal precision")
    rng = random.Random(int.from_bytes(_digest(seed, row["id"], "candidates-v1"), "big"))
    candidates = [(rounded_target, "target")]
    for kind in ("moderate_overlap", "displaced", "random_region"):
        candidates.append(_negative(target, {box for box, _ in candidates}, rng, kind))
    rng.shuffle(candidates)
    boxes = [list(box) for box, _ in candidates]
    kinds = [kind for _, kind in candidates]
    scores = [iou(box, target) for box in boxes]
    target_index = kinds.index("target")
    if len({tuple(box) for box in boxes}) != 4 or any(
        scores[index] >= scores[target_index] for index in range(4) if index != target_index
    ):
        raise ValueError("Candidate construction failed uniqueness or best-target checks")
    choices = "\n".join(
        f"{letter}: [" + ", ".join(f"{coordinate:.4f}" for coordinate in box) + "]"
        for letter, box in zip(LETTERS, boxes)
    )
    prompt = (
        "Inspect this image and choose the ONE coarse region that best covers its "
        "primary construction safety-related situation. The situation may be safe "
        "or unsafe; a visible hazard is not required. Each candidate is an "
        "[x_min, y_min, x_max, y_max] box in the image's 0–1000 coordinate frame. "
        "Use the image to compare the candidate regions.\n"
        + choices
        + "\nRespond with exactly one uppercase letter: A, B, C, or D. "
        "Do not add explanation, punctuation, or other text."
    )
    LOGGER.debug("Prepared candidate choices for sample %s", row["id"])
    return {
        "id": row["id"],
        "policy": {**{key: row[key] for key in POLICY_FIELDS}, "prompt": prompt},
        "candidates": boxes, "target_box": list(target), "target_index": target_index,
        "ious": scores, "candidate_kinds": kinds,
    }


def make_splits(rows, seed, train_count=100, probe_count=32):
    """Take reproducible disjoint training/probe subsets from training-source rows."""
    LOGGER.info("Starting deterministic train-only split: train=%s probe=%s", train_count, probe_count)
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in (train_count, probe_count)):
        raise ValueError("Split counts must be nonnegative integers")
    rows = list(rows)
    seen = set()
    for row in rows:
        _check_train_row(row)
        key = json.dumps(row["id"], ensure_ascii=False, sort_keys=True)
        if key in seen:
            raise ValueError("Duplicate sample id in training pool: " + str(row["id"]))
        seen.add(key)
    if len(rows) < train_count + probe_count:
        raise ValueError("Not enough training rows for disjoint training and probe subsets")
    ordered = sorted(rows, key=lambda row: _digest(seed, row["id"], "split-v1"))
    training = [dict(row) for row in ordered[:train_count]]
    probes = [dict(row) for row in ordered[train_count:train_count + probe_count]]
    LOGGER.info("Finished deterministic split: pool=%s train=%s probe=%s", len(rows), len(training), len(probes))
    return training, probes


def nonvisual_baselines(examples):
    """Measure coordinate-only shortcuts; ties use the first displayed candidate."""
    examples = list(examples)
    selectors = {
        "largest_area": lambda areas, distances: max(range(4), key=lambda i: areas[i]),
        "smallest_area": lambda areas, distances: min(range(4), key=lambda i: areas[i]),
        "closest_center": lambda areas, distances: min(range(4), key=lambda i: distances[i]),
        "always_A": lambda areas, distances: 0,
    }
    totals = {name: {"correct": 0, "iou_sum": 0.0} for name in selectors}
    for example in examples:
        boxes = [_box(box) for box in example["candidates"]]
        if len(boxes) != 4:
            raise ValueError("Baseline evaluation requires exactly four candidates")
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        distances = [((b[0] + b[2]) / 2 - 500) ** 2 + ((b[1] + b[3]) / 2 - 500) ** 2 for b in boxes]
        for name, selector in selectors.items():
            chosen = selector(areas, distances)
            totals[name]["correct"] += int(chosen == example["target_index"])
            totals[name]["iou_sum"] += iou(boxes[chosen], example["target_box"])
    count = len(examples)
    return {
        name: {"count": count, "selection_accuracy": values["correct"] / count if count else None,
               "mean_iou": values["iou_sum"] / count if count else None}
        for name, values in totals.items()
    }
