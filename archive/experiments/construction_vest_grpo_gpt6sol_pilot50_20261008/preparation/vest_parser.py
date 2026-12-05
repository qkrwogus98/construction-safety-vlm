"""VEST output reader. No label-based repairs or semantic LLM calls.

Main-text coordinates in <think> and appendix coordinates between </think>
and <reflect> are read separately. Reflection citations are never new boxes.
The normalized-1000 coordinate contract is OUR explicit adaptation.
"""
import json
import math
import re

VERSION = "vest-adaptation-parser-v2-exact-key"
TAG = re.compile(r"</?(?:think|reflect|answer)>", re.I)
# A key starts at a token delimiter and has paired quotes or no quotes.
# Recognize coordinate fragments without validating the surrounding document.
BOX_KEY = re.compile(r'''(?<![^\s{[(,;:=])(?:"bbox_2d"|'bbox_2d'|bbox_2d)\s*:''', re.I)


def valid_box(box):
    """Reject invalid coordinates instead of clipping, swapping, or guessing units."""
    return (isinstance(box, list) and len(box) == 4
            and all(type(v) in (int, float) and math.isfinite(v) for v in box)
            and 0 <= box[0] < box[2] <= 1000
            and 0 <= box[1] < box[3] <= 1000)


def _boxes(segment, location):
    """Read explicit bbox_2d values, including the appendix's adjacent-list form."""
    values, problems, variants = [], [], []
    decoder = json.JSONDecoder()
    for key in BOX_KEY.finditer(segment):
        tail = segment[key.end():].lstrip()
        try:
            value, end = decoder.raw_decode(tail)
        except (ValueError, json.JSONDecodeError):
            problems.append(f"{location}:malformed_bbox_value")
            continue
        candidates = value if isinstance(value, list) and value and isinstance(value[0], list) else [value]
        remaining = tail[end:]
        # Fig. A.15 prints adjacent coordinate lists without an outer list.
        # Accept this documented display variant, but record the deviation.
        while re.match(r"\s*,\s*\[", remaining):
            remaining = re.sub(r"^\s*,\s*", "", remaining)
            try:
                other, end = decoder.raw_decode(remaining)
            except ValueError:
                problems.append(f"{location}:malformed_adjacent_bbox")
                break
            candidates.append(other)
            variants.append("appendix_adjacent_lists")
            remaining = remaining[end:]
        for candidate in candidates:
            if valid_box(candidate):
                values.append({"xyxy": [float(v) for v in candidate], "location": location})
            else:
                problems.append(f"{location}:invalid_bbox_coordinates")
    return values, problems, variants


def parse(text):
    """Extract final judgment independently of format; retain ambiguity as invalid."""
    if not isinstance(text, str):
        raise TypeError("Prediction text must be a string")
    blocks, spans, issues = {}, {}, []
    for tag in ("think", "reflect", "answer"):
        matches = list(re.finditer(rf"<{tag}>(.*?)</{tag}>", text, re.I | re.S))
        if len(matches) == 1:
            blocks[tag] = matches[0].group(1).strip()
            spans[tag] = matches[0].span()
        else:
            blocks[tag] = None
            issues.append(f"{tag}_block_count:{len(matches)}")
    expected = ["<think>", "</think>", "<reflect>", "</reflect>", "<answer>", "</answer>"]
    format_valid = [m.group().lower() for m in TAG.finditer(text)] == expected
    if not format_valid:
        issues.append("tag_order_or_count_invalid")
    answer = blocks["answer"]
    hazard, assessment, existence = None, None, None
    if answer is not None:
        names = re.findall(r"\bHazard\s+Name\s*:\s*(.*?)(?=;|\n|\bExistence\s*:|$)", answer, re.I | re.S)
        labels = re.findall(r"\bExistence\s*:\s*([^;\n]*)", answer, re.I)
        if len(names) == 1 and names[0].strip():
            hazard = names[0].strip().rstrip(".")
        else:
            issues.append("hazard_name_missing_or_ambiguous")
        if len(labels) == 1:
            existence = re.sub(r"\s+", " ", labels[0].strip().lower().rstrip(".!"))
            statuses = {
                "exist": "abnormal", "exists": "abnormal", "the hazard exists": "abnormal",
                "not exist": "normal", "does not exist": "normal", "the hazard does not exist": "normal",
            }
            assessment = statuses.get(existence)
        if assessment is None:
            issues.append("existence_missing_or_ambiguous")
    boxes, box_issues, variants = [], [], []
    if blocks["think"] is not None:
        b, e, v = _boxes(blocks["think"], "think")
        boxes.extend(b); box_issues.extend(e); variants.extend(v)
    if "think" in spans and "reflect" in spans and spans["think"][1] <= spans["reflect"][0]:
        bridge = text[spans["think"][1]:spans["reflect"][0]]
        b, e, v = _boxes(bridge, "before_reflect")
        boxes.extend(b); box_issues.extend(e); variants.extend(v)
    # Do not silently accept boxes echoed in reflection/final answer.
    ignored = sum(len(BOX_KEY.findall(blocks[t] or "")) for t in ("reflect", "answer"))
    return {
        "parser_version": VERSION, **blocks, "hazard_name": hazard,
        "existence_text": existence, "assessment": assessment,
        "tag_order_valid": format_valid,
        "format_valid": bool(format_valid and all(blocks.values()) and hazard is not None and assessment is not None),
        "boxes": boxes, "coordinate_valid": bool(boxes) and not box_issues,
        "integer_coordinates": bool(boxes) and not box_issues and all(v.is_integer() for b in boxes for v in b["xyxy"]),
        "ignored_post_reflection_bbox_keys": ignored,
        "box_variants": sorted(set(variants)), "box_issues": box_issues, "issues": issues,
        "decision_justification": "\n".join(x for x in (blocks["reflect"], answer) if x),
        "explanation_for_common_review": "\n".join(blocks[t] for t in ("think", "reflect", "answer") if blocks[t]),
        "full_answer_for_reference_alignment": text,
    }
