"""Frozen pure parser/matcher from the existing evaluation code; see metric_provenance.json."""

import math

import re

from collections import Counter

def valid_box(box, width, height):
    """Check xyxy geometry in original pixels without silently clipping coordinates."""
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) for x in box)
            and 0 <= box[0] < box[2] <= width
            and 0 <= box[1] < box[3] <= height)

def normalized_name(name, aliases=None):
    """Normalize whitespace/case and apply only a user-audited explicit alias map."""
    name = " ".join(str(name).lower().split())
    return (aliases or {}).get(name, name)

def iou(a, b):
    """Compute intersection-over-union for two already validated xyxy boxes."""
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area
    return area / union if union else 0.0

COORDINATE_MODES = ("original_pixels", "normalized_1000")

SCORER_VERSION = "legacy-bracketed-bbox-diagnostic-v1"

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

BOX_TEXT = rf"({NUMBER})\s*,\s*({NUMBER})\s*,\s*({NUMBER})\s*,\s*({NUMBER})"

ANY_NUMERIC_BOX = re.compile(rf"\[\s*{BOX_TEXT}\s*\]")

BRACKETED_ENTRY = re.compile(r"\[([^\[\]\r\n]+?)\]\s+at\s+\[([^\]]*)\]", re.I)

PLAIN_ENTRY = re.compile(r"\bThe\s+([A-Za-z0-9][A-Za-z0-9 _/'()\-]{0,79}?)\s+at\s+\[([^\]]*)\]", re.I)

POTENTIAL_ENTRY = re.compile(r"\bat\s*\[", re.I)

def parse_legacy_objects(text, width, height, coordinate_mode):
    """Extract every bracketed legacy object entry without semantic repair or clipping."""
    if coordinate_mode not in COORDINATE_MODES:
        raise ValueError(f"coordinate_mode must be one of {COORDINATE_MODES}")
    if not isinstance(text, str):
        raise ValueError("Legacy candidate answer must be a string")
    objects, warning_counts = [], Counter()
    matches = [(match, "bracketed_name") for match in BRACKETED_ENTRY.finditer(text)]
    matches.extend((match, "plain_the_name") for match in PLAIN_ENTRY.finditer(text))
    matches.sort(key=lambda item: item[0].start())
    all_boxes = list(ANY_NUMERIC_BOX.finditer(text))
    if not matches:
        warning_counts["no_supported_object_entries"] += 1
    entry_spans = [match.span() for match, _ in matches]
    orphan_boxes = [box for box in all_boxes
                    if not any(start <= box.start() and box.end() <= end for start, end in entry_spans)]
    if orphan_boxes:
        warning_counts["unpaired_numeric_box"] += len(orphan_boxes)
    unparsed_entries = [entry for entry in POTENTIAL_ENTRY.finditer(text)
                        if not any(start <= entry.start() < end for start, end in entry_spans)]
    if unparsed_entries:
        warning_counts["unparsed_potential_object_entry"] += len(unparsed_entries)
    for match, syntax in matches:
        name = " ".join(match.group(1).split())
        if not name:
            warning_counts["empty_object_name"] += 1
            continue
        pieces = [value.strip() for value in match.group(2).split(",")]
        if len(pieces) != 4:
            warning_counts["malformed_coordinate_count"] += 1
            continue
        try:
            coords = [float(value) for value in pieces]
        except ValueError:
            warning_counts["non_numeric_bbox"] += 1
            continue
        if not all(math.isfinite(value) for value in coords):
            warning_counts["nonfinite_bbox"] += 1
            continue
        if coordinate_mode == "normalized_1000":
            if not valid_box(coords, 1000, 1000):
                warning_counts["invalid_normalized_1000_bbox"] += 1
                continue
            coords = [coords[0] * width / 1000, coords[1] * height / 1000,
                      coords[2] * width / 1000, coords[3] * height / 1000]
        if not valid_box(coords, width, height):
            warning_counts["invalid_original_pixel_bbox"] += 1
            continue
        objects.append({"name": name, "bbox_2d": coords, "syntax": syntax})
    warnings = [{"code": code, "count": warning_counts[code]} for code in sorted(warning_counts)]
    return {"objects": objects, "warnings": warnings,
            "object_entries_found": len(matches), "numeric_boxes_found": len(all_boxes)}

def maximum_matches(predictions, truths, threshold, aliases=None):
    """Return maximum-cardinality name+IoU matches and unmatched indices."""
    edges = [[j for j, truth in enumerate(truths)
              if normalized_name(prediction["name"], aliases) == normalized_name(truth["name"], aliases)
              and iou(prediction["bbox_2d"], truth["bbox_2d"]) >= threshold]
             for prediction in predictions]
    assigned = {}

    def augment(pred_index, seen):
        """Find one augmenting path in the thresholded bipartite graph."""
        for truth_index in edges[pred_index]:
            if truth_index in seen:
                continue
            seen.add(truth_index)
            if truth_index not in assigned or augment(assigned[truth_index], seen):
                assigned[truth_index] = pred_index
                return True
        return False

    for index in range(len(predictions)):
        augment(index, set())
    matched_pred = set(assigned.values())
    matched_truth = set(assigned)
    return {"matched": len(assigned),
            "matched_prediction_indices": sorted(matched_pred),
            "matched_truth_indices": sorted(matched_truth),
            "unmatched_prediction_indices": [i for i in range(len(predictions)) if i not in matched_pred],
            "unmatched_truth_indices": [i for i in range(len(truths)) if i not in matched_truth]}
