"""Evaluate VEST-style saved outputs. CPU only; no judge API or model load."""
import argparse
import json
import time
from pathlib import Path
from common import atomic_json, code_hashes, event, read_jsonl, sha256
from region_metrics import source_situation_boxes, source_gt_was_clipped, union_iou
from vest_parser import parse


def score(dataset, predictions, grounding_expected=False):
    """Score matched IDs; invalid predictions remain in the full denominator."""
    data = {r["id"]: r for r in dataset}
    pred = {r["id"]: r for r in predictions}
    if len(data) != len(dataset) or len(pred) != len(predictions):
        raise ValueError("Duplicate sample ID")
    if set(data) != set(pred):
        raise ValueError(f"ID mismatch: missing={len(set(data)-set(pred))}, extra={len(set(pred)-set(data))}")
    if not data:
        raise ValueError("Empty evaluation is not a result")
    counts = {label: {p: 0 for p in ("normal", "abnormal", "invalid")} for label in ("normal", "abnormal")}
    details, overlaps = [], []
    for row in dataset:
        p = pred[row["id"]]
        parsed = parse(p["text"])
        label = row["assessment"].lower()
        if label not in counts:
            raise ValueError(f"Unknown GT assessment: {label}")
        counts[label][parsed["assessment"] or "invalid"] += 1
        gt = source_situation_boxes(row)
        # Any malformed coordinate declaration fails this sample's geometry
        # diagnostic. Do not improve scores by keeping only its valid boxes.
        boxes = [b["xyxy"] for b in parsed["boxes"]] if parsed["coordinate_valid"] else []
        overlap = union_iou(boxes, gt)
        if overlap is not None:
            overlaps.append(overlap)
        details.append({"id": row["id"], "gt_assessment": label, "parsed": parsed,
                        "assessment_correct": parsed["assessment"] == label,
                        "coarse_situation_union_iou_diagnostic": overlap,
                        "gt_region_count": len(gt), "terminated": p.get("terminated"),
                        "gt_clipped_to_image": source_gt_was_clipped(row),
                        "generated_tokens": p.get("generated_tokens"),
                        "image": row.get("image"), "raw_text": p["text"]})
    n = len(details)
    per_class, f1s = {}, []
    for label in counts:
        tp = counts[label][label]
        support = sum(counts[label].values())
        fp = sum(counts[other][label] for other in counts if other != label)
        fn = support - tp  # Includes parsing failures.
        recall = tp / support if support else None
        f1 = 2 * tp / (2 * tp + fp + fn) if support else None
        per_class[label] = {"support": support, "recall": recall, "f1": f1}
        if f1 is not None:
            f1s.append(f1)
    geometry = sum(overlaps) / len(overlaps) if overlaps else None
    report = {
        "count": n, "assessment_accuracy": sum(d["assessment_correct"] for d in details) / n,
        "macro_f1": sum(f1s) / len(f1s), "per_class": per_class, "confusion": counts,
        "format_valid_rate": sum(bool(d["parsed"]["format_valid"]) for d in details) / n,
        "valid_bbox_output_rate": sum(d["parsed"]["coordinate_valid"] for d in details) / n,
        "invalid_assessment_count": sum(counts[c]["invalid"] for c in counts),
        "length_limit_count": sum(d["terminated"] is False for d in details),
        "termination_unknown_count": sum(d["terminated"] is None for d in details),
        "coarse_situation_union_iou": geometry if grounding_expected else None,
        "coarse_situation_union_iou_diagnostic": geometry,
        "region_annotated_count": len(overlaps), "grounding_expected": grounding_expected,
        "gt_clipped_to_image_count": sum(d["gt_clipped_to_image"] for d in details),
        "gt_preprocessing": "Clip source rectangles to the image; normalize; verify agreement with canonical Focus GT. Never clip predictions.",
        "named_object_recall": None, "named_object_recall_reason": "VEST does not require named object instances",
        "situation_only_bertscore": None, "situation_only_bertscore_reason": "No equivalent Situation field",
        "image_grounded_explanation_factuality": None,
        "image_grounded_explanation_factuality_reason": "Requires a separate common image-based protocol",
        "metric_scope": "Source coarse situation boxes, exact union of rectangles; not original VEST hazard-evidence annotation",
    }
    return report, details


def main():
    """Write complete reports with input hashes; never overwrite an earlier run."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--expected-count", type=int, default=1647)
    ap.add_argument("--grounding-expected", action="store_true")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    log = args.output / "events.jsonl"
    start = time.monotonic()
    event(log, "evaluation_started", dataset=str(args.dataset), predictions=str(args.predictions))
    try:
        data, preds = read_jsonl(args.dataset), read_jsonl(args.predictions)
        if len(data) != args.expected_count:
            raise ValueError("Dataset count does not equal --expected-count")
        report, details = score(data, preds, args.grounding_expected)
        path = args.output / "per_sample.jsonl"
        with path.open("w") as stream:
            for d in details:
                stream.write(json.dumps(d, ensure_ascii=False, allow_nan=False) + "\n")
        report.update({"status": "complete", "dataset_sha256": sha256(args.dataset),
                       "predictions_sha256": sha256(args.predictions), "code_sha256": code_hashes(),
                       "elapsed_seconds": time.monotonic() - start})
        atomic_json(args.output / "REPORT.json", report)
        event(log, "evaluation_completed", count=report["count"], assessment_accuracy=report["assessment_accuracy"])
    except Exception as exc:
        event(log, "evaluation_failed", error=type(exc).__name__, reason=str(exc))
        raise


if __name__ == "__main__":
    main()
