#!/usr/bin/env python3
"""Verify that an SFT baseline run is complete, immutable, and update-free."""
from __future__ import annotations

import argparse
from pathlib import Path

from bootstrap import ROOT
from evidence_grpo.io_utils import read_json, read_jsonl, sha256, write_json_atomic
from evidence_grpo.trainer_smoke import canonical_hash


def verify(panel_dir: Path, run_dir: Path) -> dict:
    """Check panel membership, per-image identity, and absence of training state."""
    panel_rows = read_jsonl(panel_dir / "validation.jsonl")
    expected_ids = {row["id"] for row in panel_rows}
    row_dir = run_dir / "baseline_rows"
    row_paths = sorted(row_dir.glob("*.json"))
    records = [read_json(path) for path in row_paths]
    record_ids = [record["id"] for record in records]
    report = read_json(run_dir / "REPORT.json")
    validation = read_json(run_dir / "validation.json")
    identity = read_json(run_dir / "identity.json")
    identity_hash = canonical_hash(identity)

    checks = {
        "report_complete": report.get("complete") is True,
        "validation_complete": validation.get("complete") is True,
        "report_matches_validation": report == validation,
        "expected_image_count": report.get("expected_images") == len(expected_ids),
        "evaluated_image_count": report.get("evaluated_images") == len(expected_ids),
        "one_file_per_image": len(row_paths) == len(expected_ids),
        "unique_record_ids": len(record_ids) == len(set(record_ids)),
        "exact_panel_membership": set(record_ids) == expected_ids,
        "identity_matches_every_record": all(
            record.get("identity") == identity_hash for record in records
        ),
        "all_state_scores_pending": all(
            record.get("state_score_pending") is True for record in records
        ),
        "weights_not_updated": report.get("weights_updated") is False,
        "optimizer_not_created": report.get("optimizer_created") is False,
        "no_training_checkpoints": not any(run_dir.glob("checkpoint-*")),
        "no_adapter_outputs": not any(run_dir.glob("adapter*")),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    result = {
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "panel_images": len(expected_ids),
        "row_files": len(row_paths),
        "identity_hash": identity_hash,
        "files": {
            name: sha256(run_dir / name)
            for name in ("identity.json", "REPORT.json", "validation.json")
        },
        "metrics": report.get("all_validation"),
        "runtime": {
            key: report.get(key)
            for key in (
                "saved_generation_seconds", "peak_allocated_gib", "peak_reserved_gib"
            )
        },
    }
    write_json_atomic(run_dir / "BASELINE_VERIFICATION.json", result)
    if failed:
        raise ValueError(f"SFT baseline verification failed: {failed}")
    return result


def main() -> None:
    """Parse explicit paths and write a machine-readable verification receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.panel_dir.resolve(), args.run_dir.resolve())
    print(f"SFT baseline verified: {result['panel_images']} images")


if __name__ == "__main__":
    main()
