"""Exact continuous rectangle-union overlap, without a pixel mask dependency."""
import math
from vest_parser import valid_box


def union_area(boxes):
    """Integrate merged y-intervals across x-slabs; do not use the enclosing box."""
    if not boxes:
        return 0.0
    xs = sorted({b[i] for b in boxes for i in (0, 2)})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        intervals = sorted((b[1], b[3]) for b in boxes if b[0] < right and b[2] > left)
        length, end = 0.0, float("-inf")
        for low, high in intervals:
            length += max(0.0, high - max(low, end))
            end = max(end, high)
        area += (right - left) * length
    return area


def union_iou(predictions, targets):
    """Return zero for absent predictions, None for absent reference annotation."""
    if not targets:
        return None
    if not all(valid_box(list(b)) for b in predictions + targets):
        raise ValueError("Invalid normalized-1000 rectangles")
    intersections = []
    for a in predictions:
        for b in targets:
            box = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
            if box[0] < box[2] and box[1] < box[3]:
                intersections.append(box)
    overlap = union_area(intersections)
    denominator = union_area(predictions) + union_area(targets) - overlap
    return overlap / denominator if denominator else None


def source_situation_boxes(row):
    """Clip GT to the image like the existing Focus GT, then normalize once.

    This is annotation preprocessing only. Predicted boxes are never repaired.
    Fail if the result disagrees with the existing single-box Focus reference.
    """
    raw = row.get("metadata", {}).get("situation_bboxes_xyxy_px")
    if not raw:
        return []
    w, h = row["width"], row["height"]
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {row['id']}")
    result = []
    for b in raw:
        if len(b) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in b):
            raise ValueError(f"Invalid GT rectangle: {row['id']}")
        box = [b[0] * 1000 / w, b[1] * 1000 / h, b[2] * 1000 / w, b[3] * 1000 / h]
        box = [max(0.0, min(1000.0, v)) for v in box]
        if not valid_box(box):
            raise ValueError(f"Out-of-contract GT rectangle: {row['id']}")
        result.append(box)
    canonical = row.get("focus_bbox_normalized_1000")
    if len(result) == 1 and canonical is not None:
        if not valid_box(canonical) or any(abs(a-b) > 1e-6 for a,b in zip(result[0], canonical)):
            raise ValueError(f"GT transform disagrees with canonical Focus reference: {row['id']}")
    return result


def source_gt_was_clipped(row):
    """Expose boundary preprocessing in diagnostics rather than silently altering GT."""
    return any(b[0] < 0 or b[1] < 0 or b[2] > row["width"] or b[3] > row["height"]
               for b in (row.get("metadata", {}).get("situation_bboxes_xyxy_px") or []))
