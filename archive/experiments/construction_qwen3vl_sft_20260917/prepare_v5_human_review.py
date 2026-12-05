#!/usr/bin/env python3
"""Build a reproducible human-review bundle for the fixed v5 monitor sample.

The script reads copied evidence only. It never changes the source dataset,
model outputs, or remote files. The final checkpoint (step 3294) is the primary
pilot output; step 3200 is retained only for a small checkpoint-sensitivity
comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


GROUNDING_RE = re.compile(
    r"^Object:\s*(?P<name>.+?);\s*Box:\s*\[(?P<box>[^\]]+)\]\s*$",
    re.MULTILINE,
)
FIELD_RE = {
    name: re.compile(rf"^{re.escape(name)}:\s*(.*)$", re.MULTILINE)
    for name in ("Assessment", "Situation", "Related objects")
}


def configure_logging() -> None:
    """Emit timestamped progress logs required for reproducible execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one local evidence file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL while preserving file order and rejecting blank records."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{path}: blank line at {line_number}")
            rows.append(json.loads(line))
    return rows


def normalize_name(value: str) -> str:
    """Normalize whitespace and case for contract-level type comparisons."""
    return " ".join(value.strip().lower().split())


def parse_answer(text: str) -> dict[str, Any]:
    """Parse v5 grounding and answer fields without semantic inference."""
    objects: list[dict[str, Any]] = []
    for match in GROUNDING_RE.finditer(text):
        values = [float(value.strip()) for value in match.group("box").split(",")]
        if len(values) != 4:
            raise ValueError(f"Expected four box coordinates: {match.group(0)}")
        objects.append({"name": match.group("name").strip(), "box_norm": values})

    fields: dict[str, str] = {}
    for name, pattern in FIELD_RE.items():
        match = pattern.search(text)
        fields[name] = match.group(1).strip() if match else ""

    related_types = {
        normalize_name(value)
        for value in fields["Related objects"].split(",")
        if value.strip()
    }
    grounding_types = {normalize_name(obj["name"]) for obj in objects}
    return {
        "objects": objects,
        "assessment": fields["Assessment"].lower(),
        "situation": fields["Situation"],
        "related_types": sorted(related_types),
        "grounding_types": sorted(grounding_types),
        "related_equals_grounding_types": related_types == grounding_types,
    }


def normalized_box_to_pixels(box: list[float], width: int, height: int) -> list[float]:
    """Convert Qwen's 0-1000 xyxy coordinates into stored-image pixels."""
    return [box[0] * width / 1000, box[1] * height / 1000,
            box[2] * width / 1000, box[3] * height / 1000]


def intersection_over_box(box: list[float], region: list[float]) -> float:
    """Measure what fraction of a predicted object box lies in a situation box."""
    x1, y1 = max(box[0], region[0]), max(box[1], region[1])
    x2, y2 = min(box[2], region[2]), min(box[3], region[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return intersection / area if area else 0.0


def box_in_situation_diagnostics(
    objects: list[dict[str, Any]],
    situation_boxes: list[list[float]],
    width: int,
    height: int,
) -> tuple[str, str]:
    """Return center-in-region and object-coverage diagnostics, not correctness."""
    if not objects or not situation_boxes:
        return "", ""

    center_flags: list[bool] = []
    coverages: list[float] = []
    for obj in objects:
        box = normalized_box_to_pixels(obj["box_norm"], width, height)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        center_flags.append(
            any(region[0] <= cx <= region[2] and region[1] <= cy <= region[3]
                for region in situation_boxes)
        )
        coverages.append(max(intersection_over_box(box, region) for region in situation_boxes))
    return str(all(center_flags)).lower(), f"{min(coverages):.6f}"


def find_local_image(raw_root: Path, remote_path: str) -> Path:
    """Resolve a copied image using its path below the remote dataset root."""
    prefix = "/mnt/hdd1/construction_safety/"
    if not remote_path.startswith(prefix):
        raise ValueError(f"Unexpected remote image root: {remote_path}")
    return raw_root / remote_path[len(prefix):]


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: list[float],
    color: str,
    label: str,
    width: int,
) -> None:
    """Draw one labeled rectangle using a legible fixed-width outline."""
    draw.rectangle(tuple(box), outline=color, width=width)
    x, y = max(0, int(box[0])), max(0, int(box[1]) - 18)
    draw.text((x, y), label, fill=color, font=ImageFont.load_default())


def create_overlay(
    image_path: Path,
    output_path: Path,
    dataset_row: dict[str, Any],
    parsed_prediction: dict[str, Any],
) -> None:
    """Render model boxes in red, source-answer boxes in blue, and situation in amber."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(3, round(min(image.size) / 300))

    for index, box in enumerate(dataset_row["metadata"].get("situation_bboxes_xyxy_px", []), 1):
        draw_box(draw, box, "#ffb000", f"SITUATION {index}", line_width)
    for index, obj in enumerate(dataset_row["objects"], 1):
        draw_box(draw, obj["bbox_xyxy_px"], "#1261d8", f"ANSWER {index}: {obj['name']}", line_width)
    for index, obj in enumerate(parsed_prediction["objects"], 1):
        box = normalized_box_to_pixels(obj["box_norm"], dataset_row["width"], dataset_row["height"])
        draw_box(draw, box, "#e32636", f"MODEL {index}: {obj['name']}", line_width)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=92, subsampling=0)


def profile_validation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Profile validation grain, keys, required fields, and bbox coverage."""
    ids = [row.get("id") for row in rows]
    required = ("id", "image", "answer", "assessment", "scenario", "objects", "metadata")
    missing_required = {
        field: sum(field not in row or row[field] in (None, "") for row in rows)
        for field in required
    }
    bbox_count_distribution = Counter()
    situation_area_ratios: list[float] = []
    object_count = 0
    object_centers_inside = 0
    rows_all_object_centers_inside = 0
    for row in rows:
        situation_boxes = row["metadata"].get("situation_bboxes_xyxy_px", [])
        bbox_count_distribution[len(situation_boxes)] += 1
        image_area = row["width"] * row["height"]
        for box in situation_boxes:
            area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            situation_area_ratios.append(area / image_area if image_area else 0.0)

        row_flags: list[bool] = []
        for obj in row["objects"]:
            box = obj["bbox_xyxy_px"]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            inside = any(
                region[0] <= cx <= region[2] and region[1] <= cy <= region[3]
                for region in situation_boxes
            )
            object_count += 1
            object_centers_inside += int(inside)
            row_flags.append(inside)
        rows_all_object_centers_inside += int(bool(row_flags) and all(row_flags))

    def quantile(values: list[float], probability: float) -> float | None:
        """Calculate a deterministic linear-interpolated quantile."""
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * probability
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1 - weight) + ordered[upper] * weight

    return {
        "row_count": len(rows),
        "unique_id_count": len(set(ids)),
        "duplicate_id_count": len(ids) - len(set(ids)),
        "missing_required": missing_required,
        "assessment_counts": dict(Counter(row["assessment"] for row in rows)),
        "scenario_count": len({row["scenario"] for row in rows}),
        "situation_bbox_present_count": sum(
            bool(row["metadata"].get("situation_bboxes_xyxy_px")) for row in rows
        ),
        "situation_bbox_present_rate": sum(
            bool(row["metadata"].get("situation_bboxes_xyxy_px")) for row in rows
        ) / len(rows),
        "situation_bbox_count_distribution": {
            str(key): value for key, value in sorted(bbox_count_distribution.items())
        },
        "situation_bbox_area_ratio_quantiles": {
            "q25": quantile(situation_area_ratios, 0.25),
            "median": quantile(situation_area_ratios, 0.5),
            "q75": quantile(situation_area_ratios, 0.75),
        },
        "annotated_object_count": object_count,
        "annotated_object_center_in_situation_bbox_count": object_centers_inside,
        "annotated_object_center_in_situation_bbox_rate": (
            object_centers_inside / object_count if object_count else None
        ),
        "rows_all_annotated_object_centers_in_situation_bbox_count": (
            rows_all_object_centers_inside
        ),
        "repeated_object_type_row_count": sum(
            len([obj["name"] for obj in row["objects"]])
            != len(set(obj["name"] for obj in row["objects"]))
            for row in rows
        ),
        "objects_exhaustive_true_count": sum(bool(row.get("objects_exhaustive")) for row in rows),
        "human_verified_true_count": sum(
            bool(row["metadata"].get("human_verified")) for row in rows
        ),
    }


def build_review_rows(
    prediction_rows: list[dict[str, Any]],
    dataset_by_id: dict[str, dict[str, Any]],
    raw_root: Path,
    blind_images_root: Path,
    overlays_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join predictions to source rows, verify files, and create review artifacts."""
    csv_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    for order, prediction in enumerate(prediction_rows, start=1):
        sample_id = prediction["id"]
        source = dataset_by_id[sample_id]
        parsed = parse_answer(prediction["answer"])
        parsed_reference = parse_answer(prediction["reference_answer"])
        image_path = find_local_image(raw_root, source["image"])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image_hash_ok = sha256(image_path) == source["image_sha256"]

        centers_inside, min_coverage = box_in_situation_diagnostics(
            parsed["objects"],
            source["metadata"].get("situation_bboxes_xyxy_px", []),
            source["width"],
            source["height"],
        )
        overlay_name = f"{order:02d}_{sample_id}.jpg"
        blind_image_name = f"{order:02d}_{sample_id}{image_path.suffix.lower()}"
        blind_images_root.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image_path, blind_images_root / blind_image_name)
        create_overlay(image_path, overlays_root / overlay_name, source, parsed)

        match = prediction["matching"]["0.5"]
        gt_count = len(source["objects"])
        gt_recall = match["matched"] / gt_count if gt_count else None
        csv_row = {
            "order": order,
            "id": sample_id,
            "scenario": source["scenario"],
            "gt_assessment": prediction["reference_assessment"],
            "pred_assessment": prediction["assessment"],
            "code_assessment_correct": prediction["assessment"] == prediction["reference_assessment"],
            "gt_situation": parsed_reference["situation"],
            "pred_situation": parsed["situation"],
            "code_situation_exact": parsed["situation"] == parsed_reference["situation"],
            "code_related_equals_grounding_types": parsed["related_equals_grounding_types"],
            "gt_object_count": gt_count,
            "pred_object_count": len(parsed["objects"]),
            "code_name_iou50_matched": match["matched"],
            "code_name_iou50_gt_recall": f"{gt_recall:.6f}" if gt_recall is not None else "",
            "diag_all_pred_centers_in_situation_bbox": centers_inside,
            "diag_min_pred_box_fraction_in_situation_bbox": min_coverage,
            "image_sha256_verified": image_hash_ok,
            "blind_image_path": f"blind_images/{blind_image_name}",
            "overlay_path": f"overlays/{overlay_name}",
            "human_reviewability": "",
            "human_image_assessment_correct": "",
            "human_target_object_correct": "",
            "human_state_correct": "",
            "human_relation_correct": "",
            "human_grounding_target_link_correct": "",
            "human_evidence_overall_correct": "",
            "human_error_types": "",
            "human_notes": "",
        }
        csv_rows.append(csv_row)
        evidence_rows.append({
            "review": csv_row,
            "prediction_answer": prediction["answer"],
            "reference_answer": prediction["reference_answer"],
            "source_record": source,
            "parsed_prediction": parsed,
        })
        logging.info("Prepared %02d/%02d: %s", order, len(prediction_rows), sample_id)
    return csv_rows, evidence_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a stable UTF-8 CSV with a header derived from the first row."""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write complete machine-readable evidence, one sample per line."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_gallery(
    path: Path,
    rows: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
) -> None:
    """Create a gallery showing prediction first and source answer below it."""
    cards: list[str] = []
    evidence_by_id = {item["review"]["id"]: item for item in evidence_rows}
    for row in rows:
        evidence = evidence_by_id[row["id"]]
        assessment = "correct" if row["code_assessment_correct"] else "wrong"
        cards.append(f"""
<article>
  <h2>{int(row['order']):02d}. {html.escape(row['id'])}</h2>
  <img src="{html.escape(row['overlay_path'])}" alt="box overlay for {html.escape(row['id'])}">
  <div class="legend">
    <span><i class="red"></i>모델 bbox</span>
    <span><i class="blue"></i>정답 객체 bbox</span>
    <span><i class="amber"></i>상황 bbox (참고)</span>
  </div>
  <section class="answer model">
    <h3>모델 답변 <small>코드 Assessment 비교: {assessment}</small></h3>
    <pre>{html.escape(evidence['prediction_answer'])}</pre>
  </section>
  <section class="answer reference">
    <h3>실제 정답</h3>
    <pre>{html.escape(evidence['reference_answer'])}</pre>
  </section>
  <p class="diagnostics"><b>자동 진단:</b> Name+IoU@0.5 {row['code_name_iou50_matched']}/{row['gt_object_count']} ·
     Situation 문자열 일치 {row['code_situation_exact']} ·
     모델 박스 중심이 상황 bbox 안에 모두 있는가 {row['diag_all_pred_centers_in_situation_bbox']}</p>
</article>""")
    document = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>v5 pilot-20 근거 검수</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 1180px; margin: 1.5rem auto; padding: 0 1rem; line-height: 1.5; color: #202124; }}
article {{ border-top: 2px solid #bbb; padding: 1.2rem 0 2.2rem; }}
img {{ display: block; max-width: 100%; height: auto; margin: .8rem 0; }}
.legend {{ display: flex; gap: 1.2rem; flex-wrap: wrap; margin: .7rem 0 1rem; font-size: .95rem; }}
.legend span {{ display: inline-flex; align-items: center; gap: .4rem; }}
.legend i {{ display: inline-block; width: 1rem; height: .22rem; }}
.red {{ background: #e32636; }} .blue {{ background: #1261d8; }} .amber {{ background: #ffb000; }}
.answer {{ margin: .8rem 0; padding: .7rem 1rem; border-radius: .45rem; }}
.model {{ background: #fff5f5; border-left: 5px solid #e32636; }}
.reference {{ background: #f1f6ff; border-left: 5px solid #1261d8; }}
h3 {{ margin: .15rem 0 .5rem; }} small {{ color: #5f6368; font-weight: normal; margin-left: .4rem; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; margin: 0; font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; }}
.diagnostics {{ color: #5f6368; font-size: .9rem; }}
</style></head><body>
<h1>v5 pilot 20장 근거 검수 — SFT step 3294</h1>
<p>모델 bbox는 <b style="color:#e32636">빨강</b>, 실제 정답 객체 bbox는 <b style="color:#1261d8">파랑</b>입니다. 상황 bbox는 보조 참고용으로 주황색으로 표시했습니다. 모델의 정규화 좌표(0–1000)를 원본 이미지 픽셀 좌표로 변환해 그렸습니다.</p>
{''.join(cards)}
</body></html>"""
    path.write_text(document, encoding="utf-8")


def write_blind_csv(path: Path, rows: list[dict[str, Any]], evidence_rows: list[dict[str, Any]]) -> None:
    """Write phase-A review fields without references or automatic scores."""
    answers_by_id = {
        row["review"]["id"]: row["prediction_answer"] for row in evidence_rows
    }
    blind_rows = []
    for row in rows:
        blind_rows.append({
            "order": row["order"],
            "id": row["id"],
            "image_path": row["blind_image_path"],
            "model_answer": answers_by_id[row["id"]],
            "reviewability": "",
            "image_assessment_correct": "",
            "target_object_correct": "",
            "state_correct": "",
            "relation_correct": "",
            "textual_evidence_overall_correct": "",
            "error_types": "",
            "notes": "",
        })
    write_csv(path, blind_rows)


def write_blind_gallery(path: Path, rows: list[dict[str, Any]], evidence_rows: list[dict[str, Any]]) -> None:
    """Create a phase-A gallery that hides references, labels, and code scores."""
    answers_by_id = {
        row["review"]["id"]: row["prediction_answer"] for row in evidence_rows
    }
    cards: list[str] = []
    for row in rows:
        cards.append(f"""
<article>
  <h2>{row['order']:02d}. {html.escape(row['id'])}</h2>
  <img src="{html.escape(row['blind_image_path'])}" alt="original image for {html.escape(row['id'])}">
  <pre>{html.escape(answers_by_id[row['id']])}</pre>
</article>""")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Blind v5 pilot-20 review</title>
<style>
body {{ font-family: sans-serif; max-width: 1200px; margin: 2rem auto; line-height: 1.45; }}
article {{ border-top: 2px solid #bbb; padding: 1rem 0 2rem; }}
img {{ max-width: 100%; height: auto; }}
pre {{ white-space: pre-wrap; background: #f5f5f5; padding: 1rem; }}
</style></head><body>
<h1>Blind phase A — image and model answer only</h1>
<p>Judge visible target, state, and relationship before opening the reference/overlay gallery.</p>
{''.join(cards)}
</body></html>"""
    path.write_text(document, encoding="utf-8")


def checkpoint_comparison(
    step3200: list[dict[str, Any]],
    step3294: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare the two stored checkpoints without declaring either superior."""
    a = {row["id"]: row for row in step3200}
    b = {row["id"]: row for row in step3294}
    if set(a) != set(b):
        raise ValueError("Checkpoint monitor samples do not contain the same IDs")
    changed = [sample_id for sample_id in a if a[sample_id]["answer"] != b[sample_id]["answer"]]
    return {
        "same_id_set": True,
        "sample_count": len(a),
        "answer_changed_count": len(changed),
        "answer_changed_ids": changed,
        "step3200_assessment_correct": sum(
            row["assessment"] == row["reference_assessment"] for row in step3200
        ),
        "step3294_assessment_correct": sum(
            row["assessment"] == row["reference_assessment"] for row in step3294
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse paths while providing reproducible defaults."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run checks, generate overlays, and publish review-ready evidence files."""
    configure_logging()
    args = parse_args()
    root = args.bundle_dir.resolve()
    logging.info("Starting v5 human-review preparation in %s", root)

    validation = read_jsonl(root / "validation.jsonl")
    step3200 = json.loads((root / "step-00003200.predictions.json").read_text(encoding="utf-8"))
    step3294 = json.loads((root / "step-00003294.predictions.json").read_text(encoding="utf-8"))
    validation_by_id = {row["id"]: row for row in validation}
    if len(validation_by_id) != len(validation):
        raise ValueError("validation IDs are not unique")
    missing_ids = [row["id"] for row in step3294 if row["id"] not in validation_by_id]
    if missing_ids:
        raise ValueError(f"Predictions missing from validation: {missing_ids}")

    csv_rows, evidence_rows = build_review_rows(
        step3294,
        validation_by_id,
        root / "raw_images",
        root / "blind_images",
        root / "overlays",
    )
    write_csv(root / "human_review_step3294.csv", csv_rows)
    write_blind_csv(root / "blind_human_review_step3294.csv", csv_rows, evidence_rows)
    write_jsonl(root / "review_evidence_step3294.jsonl", evidence_rows)
    write_blind_gallery(root / "blind_review_gallery_step3294.html", csv_rows, evidence_rows)
    write_gallery(root / "review_gallery_step3294.html", csv_rows, evidence_rows)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "rubric-calibration pilot only; not an error-rate estimate",
        "primary_checkpoint": 3294,
        "validation_profile": profile_validation(validation),
        "pilot_profile": profile_validation([validation_by_id[row["id"]] for row in step3294]),
        "pilot_image_hash_verified_count": sum(
            row["image_sha256_verified"] for row in csv_rows
        ),
        "pilot_assessment_correct_count": sum(
            row["code_assessment_correct"] for row in csv_rows
        ),
        "pilot_situation_exact_count": sum(
            row["code_situation_exact"] for row in csv_rows
        ),
        "pilot_related_equals_grounding_count": sum(
            row["code_related_equals_grounding_types"] for row in csv_rows
        ),
        "pilot_all_pred_centers_in_situation_bbox_count": sum(
            row["diag_all_pred_centers_in_situation_bbox"] == "true" for row in csv_rows
        ),
        "checkpoint_comparison": checkpoint_comparison(step3200, step3294),
        "source_sha256": {
            "validation.jsonl": sha256(root / "validation.jsonl"),
            "step-00003200.predictions.json": sha256(root / "step-00003200.predictions.json"),
            "step-00003294.predictions.json": sha256(root / "step-00003294.predictions.json"),
        },
    }
    (root / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logging.info("Completed: %d review rows, %d validation rows", len(csv_rows), len(validation))


if __name__ == "__main__":
    main()
