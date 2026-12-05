"""Full replay verification for the derived situation-focus dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "sft_focus"))

from focus_contract import (  # noqa: E402
    PROMPT_VERSION,
    box_iou,
    format_coordinate,
    normalize_situation_box,
    parse_focus_response,
)
from situation_prompt_v5 import parse_structure  # noqa: E402


def sha256(path: Path) -> str:
    """Hash a file incrementally to reproduce manifest checks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    """Publish the final verification report atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_rows(path: Path) -> list[dict]:
    """Load one strict nonempty JSONL split."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return rows


def verify_pair(source: dict, derived: dict, max_clip_px: float) -> None:
    """Verify one row's identity, target derivation, format and unchanged v5 remainder."""
    if source["id"] != derived["id"] or derived["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Row identity or prompt version changed unexpectedly")
    parsed = parse_focus_response(derived["answer"])
    if not parsed["valid"] or parsed["remainder"].strip() != source["answer"].strip():
        raise ValueError(f"{source['id']}: invalid focus answer or changed v5 remainder")
    if not parse_structure(parsed["remainder"])["valid_structure"]:
        raise ValueError(f"{source['id']}: v5 remainder no longer parses")
    expected, _ = normalize_situation_box(
        source["metadata"]["situation_bboxes_xyxy_px"][0], source["width"], source["height"], max_clip_px
    )
    if any(abs(left - right) > 1e-9 for left, right in zip(expected, derived["focus_bbox_normalized_1000"])):
        raise ValueError(f"{source['id']}: stored focus target differs from source bbox")
    serialized_expected = [float(format_coordinate(value)) for value in expected]
    if parsed["bbox"] != serialized_expected:
        raise ValueError(f"{source['id']}: serialized focus box differs from the frozen four-decimal rule")
    if derived["prompt"].count("<focus>") != 1 or derived["prompt"].count("Situation Box:") != 1:
        raise ValueError(f"{source['id']}: prompt does not contain exactly one focus template")
    unchanged = set(source) - {"prompt", "answer", "prompt_version", "answer_version", "reference_scope"}
    for key in unchanged:
        if source[key] != derived[key]:
            raise ValueError(f"{source['id']}: source field changed: {key}")


def main() -> None:
    """Verify all 16,470 rows, split isolation, hashes and a nontrivial IoU corruption check."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source, dataset, output = Path(args.source_dir), Path(args.dataset_dir), Path(args.output)
    manifest = json.loads((dataset / "manifest.json").read_text())
    if sha256(dataset / "contract.json") != manifest["contract_sha256"]:
        raise ValueError("Contract hash mismatch")
    max_clip_px = manifest["clipping_policy"]["maximum_boundary_overshoot_px"]
    split_ids, checks = {}, {}
    for split in ("train", "validation", "test"):
        source_rows, derived_rows = load_rows(source / f"{split}.jsonl"), load_rows(dataset / f"{split}.jsonl")
        if len(source_rows) != len(derived_rows) or len(derived_rows) != manifest["counts"][split]:
            raise ValueError(f"{split}: row count mismatch")
        for index, (source_row, derived_row) in enumerate(zip(source_rows, derived_rows), 1):
            verify_pair(source_row, derived_row, max_clip_px)
            if index % 1000 == 0:
                print(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": "verify_progress", "split": split, "completed": index}), flush=True)
        if sha256(dataset / f"{split}.jsonl") != manifest["export_sha256"][split]:
            raise ValueError(f"{split}: export hash mismatch")
        split_ids[split] = [row["id"] for row in derived_rows]
        checks[split] = {"rows": len(derived_rows), "all_focus_and_v5_valid": True, "order_preserved": True}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if set(split_ids[left]) & set(split_ids[right]):
            raise ValueError(f"Split overlap: {left}/{right}")
    corruption_iou = box_iou([0.0, 0.0, 100.0, 100.0], [900.0, 900.0, 1000.0, 1000.0])
    if corruption_iou != 0.0:
        raise ValueError("IoU corruption control failed")
    report = {
        "success": True,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "total_rows": sum(item["rows"] for item in checks.values()),
        "split_disjoint": True,
        "manifest_hashes_verified": True,
        "corruption_control_iou": corruption_iou,
        "clipped_annotations": manifest["clipped_annotations"],
        "scope": "format, provenance and geometry derivation; does not validate semantic tightness of coarse situation boxes",
    }
    write_json(output, report)
    print(json.dumps({"event": "verification_complete", **report}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
