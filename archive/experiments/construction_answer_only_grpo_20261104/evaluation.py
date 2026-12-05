"""Evaluation-only safety errors and canonical object/judgment joint success.

These measurements never replace the frozen training reward components.  Object
coverage follows the retained 2026-10-15 analysis: canonical one-to-one matches,
all annotated objects required for image success, and extra predictions reported
but not penalized by recall or joint success.
"""
from __future__ import annotations

import math
from numbers import Real

from location_contract import parse_location_fields


EVALUATION_SCHEMA = "answer_only_safety_joint_v1"
THRESHOLDS = (("05", 0.5), ("075", 0.75))


def _finite_positive(value, name: str) -> float:
    """Reject missing, nonnumeric, boolean, or nonfinite image dimensions."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _checked_box(box, width: float, height: float, name: str) -> list[float]:
    """Validate GT geometry instead of silently clipping or repairing annotations."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"{name} must contain four xyxy coordinates")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) for value in box):
        raise ValueError(f"{name} must contain finite numeric coordinates")
    values = [float(value) for value in box]
    if not (0 <= values[0] < values[2] <= width and 0 <= values[1] < values[3] <= height):
        raise ValueError(f"{name} must be ordered and within the image")
    return values


def evaluation_details(answer: str, row: dict, ontology, assessment_success: bool) -> dict:
    """Measure generated boxes independently of format, using frozen class success.

    The caller supplies the existing assessment reward's boolean success and
    merges this dictionary into its saved image record.  The configured SFT code
    must already be on sys.path, as it is after train.load_runtime().
    """
    from object_matching_v2 import box_iou, match_objects, resolve_and_deduplicate

    if not isinstance(answer, str) or type(assessment_success) is not bool:
        raise ValueError("A text answer and boolean assessment_success are required")
    width = _finite_positive(row.get("width"), "width")
    height = _finite_positive(row.get("height"), "height")
    annotated = row.get("objects")
    if not isinstance(annotated, list) or not annotated:
        raise ValueError(f"{row.get('id', '<unknown>')}: object coverage requires nonempty GT objects")
    truths = []
    for index, item in enumerate(annotated):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            raise ValueError(f"GT object {index} requires a nonempty name")
        resolution = ontology.resolve(item["name"])
        if not resolution["known"]:
            raise ValueError(f"Unknown GT object name: {item['name']!r}")
        truths.append(dict(name=item["name"],
                           bbox_2d=_checked_box(item.get("bbox_xyxy_px"), width, height, f"GT object {index}"),
                           name_resolution=resolution))
    target = _checked_box(row.get("focus_bbox_normalized_1000"), 1000, 1000, "GT situation box")
    fields = parse_location_fields(answer)
    scale = [width / 1000, height / 1000] * 2
    raw_predictions = [dict(name=item["name"], bbox_2d=[value * factor for value, factor in zip(item["bbox"], scale)])
                       for item in fields["objects"]]
    predictions, duplicate_count = resolve_and_deduplicate(raw_predictions, ontology)
    focus_iou = box_iou(fields["focus_bbox"], target) if fields["focus_bbox"] is not None else 0.0
    details = dict(evaluation_schema=EVALUATION_SCHEMA,
                   assessment_success=assessment_success,
                   gt_object_count=len(truths),
                   output_box_count=len(raw_predictions),
                   deduplicated_object_count=len(predictions),
                   duplicate_prediction_count=duplicate_count,
                   invalid_or_incomplete_object_lines=fields["invalid_or_incomplete_object_lines"],
                   grounding_sections=fields["grounding_sections"],
                   answer_closed=fields["answer_closed"],
                   focus_available=fields["focus_bbox"] is not None,
                   focus_iou=focus_iou)
    for suffix, threshold in THRESHOLDS:
        matched = int(match_objects(predictions, truths, threshold, ontology, "canonical")["matched"])
        full = matched == len(truths)
        region = focus_iou >= threshold
        details.update({f"object_matched_{suffix}": matched,
                        f"object_recall_{suffix}": matched / len(truths),
                        f"object_full_{suffix}": full,
                        f"unmatched_prediction_count_{suffix}": len(predictions) - matched,
                        f"joint_object_{suffix}": assessment_success and full,
                        f"region_success_{suffix}": region,
                        f"joint_region_{suffix}": assessment_success and region})
    return details


def _label(value, name: str, allow_none: bool = False):
    """Accept only the two defined labels; a missing prediction remains explicit."""
    if allow_none and value is None:
        return None
    if not isinstance(value, str) or value.strip().lower() not in ("normal", "abnormal"):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value.strip().lower()


def _count(value, name: str, maximum=None) -> int:
    """Validate exact nonnegative integer counts before aggregating records."""
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid count {name}: {value!r}")
    return value


def _validate_record(record: dict) -> tuple[str, str | None]:
    """Reject mixed schemas and corrupted joint/count fields rather than guessing."""
    if record.get("evaluation_schema") != EVALUATION_SCHEMA:
        raise ValueError("Missing or mismatched evaluation schema")
    gt = _label(record.get("gt_assessment"), "ground-truth assessment")
    predicted = _label(record.get("predicted_assessment"), "predicted assessment", allow_none=True)
    success = record.get("assessment_success")
    reward = record.get("rewards", {}).get("assessment")
    if type(success) is not bool or isinstance(reward, bool) or reward not in (0, 1):
        raise ValueError("Frozen binary assessment reward and boolean success are required")
    if success != (reward == 1) or success != (predicted == gt):
        raise ValueError("Assessment success disagrees with its frozen reward or predicted label")
    truth_count = _count(record.get("gt_object_count"), "gt_object_count")
    if truth_count == 0:
        raise ValueError("Object coverage is undefined without annotated objects")
    output_count = _count(record.get("output_box_count"), "output_box_count")
    prediction_count = _count(record.get("deduplicated_object_count"), "deduplicated_object_count", output_count)
    duplicates = _count(record.get("duplicate_prediction_count"), "duplicate_prediction_count", output_count)
    if prediction_count + duplicates != output_count:
        raise ValueError("Prediction and duplicate counts do not add up")
    overlap = record.get("focus_iou")
    if isinstance(overlap, bool) or not isinstance(overlap, Real) or not math.isfinite(overlap) or not 0 <= overlap <= 1:
        raise ValueError("Invalid evaluation focus IoU")
    previous_matched = truth_count
    for suffix, threshold in THRESHOLDS:
        matched = _count(record.get(f"object_matched_{suffix}"), f"object_matched_{suffix}", min(truth_count, prediction_count))
        if matched > previous_matched:
            raise ValueError("Object match count increased at the higher IoU threshold")
        previous_matched = matched
        recall = record.get(f"object_recall_{suffix}")
        if isinstance(recall, bool) or not isinstance(recall, Real) or not math.isfinite(recall) or not math.isclose(recall, matched / truth_count, abs_tol=1e-12, rel_tol=0):
            raise ValueError("Object recall disagrees with saved counts")
        expected = {f"object_full_{suffix}": matched == truth_count,
                    f"joint_object_{suffix}": success and matched == truth_count,
                    f"region_success_{suffix}": overlap >= threshold,
                    f"joint_region_{suffix}": success and overlap >= threshold}
        if any(type(record.get(key)) is not bool or record[key] != value for key, value in expected.items()):
            raise ValueError("Full-coverage or joint indicators disagree with saved counts")
        if _count(record.get(f"unmatched_prediction_count_{suffix}"), f"unmatched_prediction_count_{suffix}") != prediction_count - matched:
            raise ValueError("Unmatched prediction count is inconsistent")
    return gt, predicted


def summarize_evaluation(records: list[dict]) -> dict:
    """Aggregate all images; keep binary errors separate from parse failures.

    FN means an abnormal image explicitly called normal; FP means a normal image
    explicitly called abnormal.  Parse failures stay in class denominators but
    receive separate counts, while abnormal_not_detected includes FN plus failed
    parses.  Zero-support class rates are None, never fabricated zeroes.
    """
    if not records:
        raise ValueError("Cannot summarize empty evaluation records")
    ids = [record.get("id") for record in records]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Evaluation records require nonempty, unique image IDs")
    labels = [_validate_record(record) for record in records]
    n = len(records)
    normal = sum(gt == "normal" for gt, _ in labels)
    abnormal = n - normal
    false_negative = sum(gt == "abnormal" and predicted == "normal" for gt, predicted in labels)
    false_positive = sum(gt == "normal" and predicted == "abnormal" for gt, predicted in labels)
    normal_parse = sum(gt == "normal" and predicted is None for gt, predicted in labels)
    abnormal_parse = sum(gt == "abnormal" and predicted is None for gt, predicted in labels)
    correct = sum(record["assessment_success"] for record in records)
    truth_objects = sum(record["gt_object_count"] for record in records)
    result = dict(evaluation_schema=EVALUATION_SCHEMA,
                  evaluation_samples=n,
                  assessment_success_count=correct,
                  assessment_accuracy=correct / n,
                  normal_support=normal, abnormal_support=abnormal,
                  false_negative_normal_count=false_negative,
                  false_negative_normal_rate=false_negative / abnormal if abnormal else None,
                  false_positive_abnormal_count=false_positive,
                  false_positive_abnormal_rate=false_positive / normal if normal else None,
                  normal_parse_failure_count=normal_parse,
                  normal_parse_failure_rate=normal_parse / normal if normal else None,
                  abnormal_parse_failure_count=abnormal_parse,
                  abnormal_parse_failure_rate=abnormal_parse / abnormal if abnormal else None,
                  abnormal_not_detected_count=false_negative + abnormal_parse,
                  abnormal_not_detected_rate=(false_negative + abnormal_parse) / abnormal if abnormal else None,
                  evaluation_gt_object_count=truth_objects,
                  evaluation_focus_iou_mean=math.fsum(record["focus_iou"] for record in records) / n,
                  evaluation_output_box_count=sum(record["output_box_count"] for record in records),
                  evaluation_duplicate_prediction_count=sum(record["duplicate_prediction_count"] for record in records))
    for suffix, _ in THRESHOLDS:
        matched = sum(record[f"object_matched_{suffix}"] for record in records)
        result.update({f"object_matched_{suffix}_count": matched,
                       f"object_recall_micro_{suffix}": matched / truth_objects,
                       f"object_recall_image_mean_{suffix}": math.fsum(record[f"object_recall_{suffix}"] for record in records) / n,
                       f"unmatched_prediction_count_{suffix}": sum(record[f"unmatched_prediction_count_{suffix}"] for record in records)})
        for metric in ("object_full", "joint_object", "region_success", "joint_region"):
            count = sum(record[f"{metric}_{suffix}"] for record in records)
            result[f"{metric}_{suffix}_count"] = count
            result[f"{metric}_{suffix}"] = count / n
    return result
