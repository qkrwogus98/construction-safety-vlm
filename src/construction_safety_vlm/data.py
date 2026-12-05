"""Step 1 — derive situation-region targets while preserving split membership.

Read derive_row first: source pixels become normalized output supervision.
The generated prompt receives no ground-truth box or safety label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

from ._support.focus_contract import (  # noqa: E402
    ANSWER_VERSION,
    PROMPT_VERSION,
    add_focus_to_answer,
    add_focus_to_prompt,
    normalize_situation_box,
)


def log(event: str, **values) -> None:
    """Emit durable timestamped progress records suitable for tee-based run logs."""
    print(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": event, **values}, ensure_ascii=False), flush=True)


def sha256(path: Path) -> str:
    """Hash a file incrementally for source and export identity checks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    """Write one JSON artifact atomically on the destination filesystem."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def derive_row(row: dict, split: str, max_clip_px: float) -> tuple[dict, dict]:
    """Create one v6 row and a private derivation record from one approved v5 row."""
    boxes = row.get("metadata", {}).get("situation_bboxes_xyxy_px")
    if not isinstance(boxes, list) or len(boxes) != 1:
        raise ValueError(f"{row.get('id')}: exactly one source situation box is required")
    normalized, audit = normalize_situation_box(boxes[0], row["width"], row["height"], max_clip_px)
    derived = dict(row)
    derived["prompt"] = add_focus_to_prompt(row["prompt"])
    derived["answer"] = add_focus_to_answer(row["answer"], normalized)
    derived["prompt_version"] = PROMPT_VERSION
    derived["answer_version"] = ANSWER_VERSION
    derived["reference_scope"] = (
        "source situation label, coarse situation region and annotated objects; "
        "detailed state/relations not newly annotated"
    )
    derived["focus_bbox_normalized_1000"] = normalized
    derived["focus_supervision"] = "source_situation_bbox_coarse_region"
    record = {"id": row["id"], "split": split, **audit, "normalized_bbox_xyxy": normalized}
    return derived, record


def derive_split(source_path: Path, target_path: Path, split: str, max_clip_px: float) -> tuple[dict, list[dict]]:
    """Stream one complete split in stable order while logging long-running progress."""
    count = 0
    scenarios, assessments = Counter(), Counter()
    clipping = []
    temporary = target_path.with_suffix(target_path.suffix + ".tmp")
    with source_path.open() as source, temporary.open("w") as target:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            derived, audit = derive_row(row, split, max_clip_px)
            target.write(json.dumps(derived, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
            scenarios[row["scenario"]] += 1
            assessments[row["assessment"]] += 1
            if audit["was_clipped"]:
                clipping.append(audit)
            if count % 1000 == 0:
                log("derive_progress", split=split, completed=count, source_line=line_number)
    temporary.replace(target_path)
    log("derive_split_complete", split=split, count=count, clipped=len(clipping))
    return {
        "count": count,
        "scenarios": dict(sorted(scenarios.items())),
        "assessments": dict(sorted(assessments.items())),
    }, clipping


def build_contract(source_contract: dict) -> dict:
    """Freeze the model-facing focus format and the meaning of its supervision."""
    template = source_contract["model_prompt_template"]
    return {
        **source_contract,
        "schema_version": ANSWER_VERSION,
        "prompt_version": PROMPT_VERSION,
        "model_prompt_template": add_focus_to_prompt(template),
        "focus_field": "one coarse situation region in normalized_1000_xyxy",
        "focus_source": "source situation bbox; not an object-instance annotation",
        "focus_training_role": "separate training trajectory field; no safety-factuality claim",
        "reference_scope": (
            "source situation labels, coarse situation regions and object annotations; "
            "no new detailed visual rationale"
        ),
    }


def main() -> None:
    """Create a fresh full-data export and bind it to sources, code and clipping decisions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-clip-px", type=float, default=5.0)
    args = parser.parse_args()
    source = Path(args.source_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if args.max_clip_px < 0:
        raise ValueError("max-clip-px must be nonnegative")
    output.mkdir(parents=True)
    log("derive_start", source=str(source), output=str(output), max_clip_px=args.max_clip_px)
    source_manifest = json.loads((source / "manifest.json").read_text())
    source_contract = json.loads((source / "contract.json").read_text())
    contract = build_contract(source_contract)
    write_json(output / "contract.json", contract)
    stats, all_clipping = {}, []
    source_hashes, export_hashes = {}, {}
    for split in ("train", "validation", "test"):
        source_path, target_path = source / f"{split}.jsonl", output / f"{split}.jsonl"
        source_hashes[split] = sha256(source_path)
        stats[split], clipping = derive_split(source_path, target_path, split, args.max_clip_px)
        all_clipping.extend(clipping)
        export_hashes[split] = sha256(target_path)
        if stats[split]["count"] != source_manifest["counts"][split]:
            raise ValueError(f"{split}: source manifest count mismatch")
    manifest = {
        "build_version": ANSWER_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "parent_dataset": str(source),
        "parent_manifest_sha256": sha256(source / "manifest.json"),
        "parent_contract_sha256": sha256(source / "contract.json"),
        "parent_export_sha256": source_hashes,
        "export_sha256": export_hashes,
        "contract_sha256": sha256(output / "contract.json"),
        "counts": {split: stats[split]["count"] for split in stats},
        "scenarios": {split: stats[split]["scenarios"] for split in stats},
        "assessments": {split: stats[split]["assessments"] for split in stats},
        "split_membership_and_order_preserved": True,
        "source_rows_preserved_except_declared_focus_fields": True,
        "all_rows_replayed": True,
        "fixture_only": False,
        "focus_supervision": "source_situation_bbox_coarse_region",
        "clipping_policy": {"maximum_boundary_overshoot_px": args.max_clip_px, "exclude_if_larger": True},
        "clipped_annotations": all_clipping,
        "code_sha256": {
            "data.py": sha256(Path(__file__)),
            "focus_contract.py": sha256(HERE / "_support" / "focus_contract.py"),
        },
    }
    write_json(output / "manifest.json", manifest)
    log("derive_complete", counts=manifest["counts"], clipped=len(all_clipping), manifest=str(output / "manifest.json"))


if __name__ == "__main__":
    main()
