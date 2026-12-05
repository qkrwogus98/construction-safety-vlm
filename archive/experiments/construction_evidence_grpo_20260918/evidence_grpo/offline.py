"""Replay saved v5 answers through masked evidence verifiers without a model."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .constraints import DualConstraint
from .io_utils import (
    configure_logging,
    peak_rss_mb,
    read_json,
    read_jsonl,
    read_review_csv,
    sha256,
    utc_now,
    write_json,
    write_jsonl,
)
from .legacy_adapter import FrozenV5Matcher
from .parsing import normalize_surface, parse_v5_answer
from .schemas import RewardResult
from .verifiers import (
    assessment_reward,
    factuality_reward,
    instance_link_reward,
    name_iou_reward,
    situation_bbox_center_diagnostic,
    situation_label_reward,
    structure_reward,
)


COMPONENT_ROLES = {
    "assessment": "constraint",
    "structure_consistency": "objective",
    "situation_label_exact": "objective",
    "name_iou_05": "objective",
    "name_iou_075": "diagnostic",
    "factuality": "objective",
    "instance_link": "objective",
    "situation_bbox_center": "diagnostic",
}
OBJECTIVE_COMPONENTS = tuple(
    name for name, role in COMPONENT_ROLES.items() if role == "objective"
)


def _unique_by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    """Build an ID index and fail before scoring on duplicate membership."""
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = row.get("id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in result:
            raise ValueError(f"{label} contains a missing or duplicate ID: {sample_id!r}")
        result[sample_id] = row
    return result


def _aggregate_component(rows: list[dict[str, Any]], component: str) -> dict[str, Any]:
    """Aggregate only valid values and retain how many items were masked."""
    values = [
        float(row["rewards"][component]["value"])
        for row in rows
        if row["rewards"][component]["valid"]
    ]
    return {
        "role": COMPONENT_ROLES[component],
        "valid_count": len(values),
        "masked_count": len(rows) - len(values),
        "sum": sum(values) if values else None,
        "mean": sum(values) / len(values) if values else None,
        "positive_count": sum(value == 1.0 for value in values),
    }


def _raw_situation_exact(candidate: str, reference: str) -> bool:
    """Compare source Situation labels independently of assessment conditioning."""
    candidate_parsed = parse_v5_answer(candidate)
    reference_parsed = parse_v5_answer(reference)
    return bool(
        candidate_parsed.situation
        and reference_parsed.situation
        and normalize_surface(candidate_parsed.situation)
        == normalize_surface(reference_parsed.situation)
    )


def score_one(
    prediction: dict[str, Any],
    source: dict[str, Any],
    review: dict[str, Any] | None,
    matcher: FrozenV5Matcher,
) -> dict[str, Any]:
    """Recompute every verifier from raw answer text and source annotations."""
    parsed = parse_v5_answer(prediction["answer"])
    reference = parse_v5_answer(source["answer"])
    assessment = assessment_reward(parsed, source["assessment"])
    structure = structure_reward(parsed, matcher.canonical_type)
    match05 = matcher.score(prediction["answer"], source, 0.5)
    match075 = matcher.score(prediction["answer"], source, 0.75)
    rewards: dict[str, RewardResult] = {
        "assessment": assessment,
        "structure_consistency": structure,
        "situation_label_exact": situation_label_reward(parsed, reference, assessment),
        "name_iou_05": name_iou_reward(match05, 0.5),
        "name_iou_075": name_iou_reward(match075, 0.75, role="diagnostic"),
        "factuality": factuality_reward(review),
        "instance_link": instance_link_reward(review),
        "situation_bbox_center": situation_bbox_center_diagnostic(parsed, source),
    }
    for name, reward in rewards.items():
        if reward.role != COMPONENT_ROLES[name]:
            raise AssertionError(f"Role mismatch for {name}: {reward.role}")
    return {
        "id": source["id"],
        "scenario": source.get("scenario"),
        "parsed": parsed.to_dict(),
        "raw_situation_exact": _raw_situation_exact(prediction["answer"], source["answer"]),
        "rewards": {name: value.to_dict() for name, value in rewards.items()},
        "annotation_scope": {
            "objects_exhaustive": source.get("objects_exhaustive") is True,
            "primary_situation_review": source.get("primary_situation_review"),
            "reviewability": (review or {}).get("reviewability") or None,
        },
    }


def _known_case(rows: list[dict[str, Any]], sample_id: str) -> dict[str, Any]:
    """Expose which automatic checks catch and miss one repeated-instance case."""
    selected = next((row for row in rows if row["id"] == sample_id), None)
    if selected is None:
        return {"id": sample_id, "present": False}
    rewards = selected["rewards"]
    geometry = rewards["name_iou_05"]["details"]
    return {
        "id": sample_id,
        "present": True,
        "structure_passes": rewards["structure_consistency"]["value"] == 1.0,
        "situation_label_passes": rewards["situation_label_exact"]["value"] == 1.0,
        "name_iou_05_matched": geometry["matched"],
        "annotated_gt": geometry["annotated_gt"],
        "name_iou_catches_missing_instance": geometry["matched"] < geometry["annotated_gt"],
        "dedicated_instance_link_valid": rewards["instance_link"]["valid"],
        "interpretation": (
            "Annotated-object recall detects an unmatched GT instance; type-set structure "
            "cannot distinguish two instances of the same type, and dedicated semantic "
            "instance linkage remains masked without a reviewed label."
        ),
    }


def _golden_actual(summary: dict[str, Any]) -> dict[str, Any]:
    """Select stable integer/boolean invariants for the 20-sample regression test."""
    components = summary["components"]
    return {
        "samples": summary["samples"],
        "assessment_correct": components["assessment"]["positive_count"],
        "related_structure_pass": components["structure_consistency"]["positive_count"],
        "raw_situation_exact": summary["raw_situation_exact_count"],
        "annotated_gt": summary["geometry_micro"]["annotated_gt"],
        "name_iou_05_matched": summary["geometry_micro"]["name_iou_05_matched"],
        "name_iou_075_matched": summary["geometry_micro"]["name_iou_075_matched"],
        "situation_bbox_center_pass": components["situation_bbox_center"]["positive_count"],
        "factuality_valid": components["factuality"]["valid_count"],
        "instance_link_valid": components["instance_link"]["valid_count"],
        "situation_bbox_excluded_from_objective": summary["policy"][
            "situation_bbox_excluded_from_objective"
        ],
        "all_invalid_dual_update_skipped": not summary["all_invalid_dual_probe"]["updated"],
        "known_case_name_iou_matched": summary["known_repeated_instance_case"].get(
            "name_iou_05_matched"
        ),
        "known_case_annotated_gt": summary["known_repeated_instance_case"].get(
            "annotated_gt"
        ),
    }


def verify_golden(summary: dict[str, Any], expected_path: Path) -> dict[str, Any]:
    """Compare recomputed invariants against the hand-checked pilot contract."""
    expected = read_json(expected_path)
    actual = _golden_actual(summary)
    mismatches = {
        key: {"expected": value, "actual": actual.get(key)}
        for key, value in expected.items()
        if actual.get(key) != value
    }
    return {"passed": not mismatches, "expected": expected, "actual": actual, "mismatches": mismatches}


def run(args: argparse.Namespace) -> int:
    """Execute an immutable offline replay and write full audit artifacts."""
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; choose a new directory: {output_dir}")
    output_dir.mkdir(parents=True)
    logger = configure_logging(output_dir / "run.log")
    started_wall = utc_now()
    started = time.perf_counter()
    timeline: list[dict[str, Any]] = []

    def event(name: str, **details: Any) -> None:
        """Store a machine-readable timeline entry and a concise progress log."""
        value = {"timestamp_utc": utc_now(), "event": name, **details}
        timeline.append(value)
        logger.info("%s | %s", name, json.dumps(details, ensure_ascii=False, sort_keys=True))

    event("run_started", dataset=str(args.dataset), predictions=str(args.predictions))
    dataset_rows = read_jsonl(args.dataset)
    prediction_rows = read_json(args.predictions)
    if not isinstance(prediction_rows, list):
        raise ValueError("Predictions JSON must contain a list")
    dataset_by_id = _unique_by_id(dataset_rows, "dataset")
    _unique_by_id(prediction_rows, "predictions")
    missing = [row["id"] for row in prediction_rows if row["id"] not in dataset_by_id]
    if missing:
        raise ValueError(f"Prediction IDs missing from dataset: {missing[:5]}")
    reviews = read_review_csv(args.review_csv)
    matcher = FrozenV5Matcher(args.legacy_eval_dir)
    event(
        "inputs_loaded",
        dataset_rows=len(dataset_rows),
        predictions=len(prediction_rows),
        review_rows=len(reviews),
    )

    scored_rows: list[dict[str, Any]] = []
    for index, prediction in enumerate(prediction_rows, start=1):
        sample_id = prediction["id"]
        scored_rows.append(
            score_one(prediction, dataset_by_id[sample_id], reviews.get(sample_id), matcher)
        )
        if index == 1 or index % 5 == 0 or index == len(prediction_rows):
            event("scoring_progress", completed=index, total=len(prediction_rows), id=sample_id)

    components = {
        name: _aggregate_component(scored_rows, name) for name in COMPONENT_ROLES
    }
    annotated_gt = sum(
        row["rewards"]["name_iou_05"]["details"].get("annotated_gt", 0)
        for row in scored_rows
    )
    matched05 = sum(
        row["rewards"]["name_iou_05"]["details"].get("matched", 0)
        for row in scored_rows
    )
    matched075 = sum(
        row["rewards"]["name_iou_075"]["details"].get("matched", 0)
        for row in scored_rows
    )
    invalid_factuality = [
        RewardResult.masked("offline_probe")
        for _ in range(components["factuality"]["masked_count"])
    ]
    constraint = DualConstraint(target=0.8, learning_rate=0.1, lambda_value=0.5, lambda_max=10.0)
    dual_probe = constraint.update(invalid_factuality).to_dict()
    elapsed = time.perf_counter() - started
    summary = {
        "protocol": "reviewability_aware_evidence_verifier_offline_v1",
        "run_started_at_utc": started_wall,
        "samples": len(scored_rows),
        "raw_situation_exact_count": sum(row["raw_situation_exact"] for row in scored_rows),
        "components": components,
        "geometry_micro": {
            "annotated_gt": annotated_gt,
            "name_iou_05_matched": matched05,
            "name_iou_05_recall": matched05 / annotated_gt if annotated_gt else None,
            "name_iou_075_matched": matched075,
            "name_iou_075_recall": matched075 / annotated_gt if annotated_gt else None,
            "precision_and_f1": None,
            "reason": "source object annotations are non-exhaustive",
        },
        "policy": {
            "component_roles": COMPONENT_ROLES,
            "objective_components": list(OBJECTIVE_COMPONENTS),
            "situation_bbox_excluded_from_objective": (
                "situation_bbox_center" not in OBJECTIVE_COMPONENTS
                and COMPONENT_ROLES["situation_bbox_center"] == "diagnostic"
            ),
            "masked_semantics": "valid=false is excluded from reward means and dual updates",
        },
        "all_invalid_dual_probe": dual_probe,
        "known_repeated_instance_case": _known_case(scored_rows, args.known_case_id),
        "runtime": {
            "elapsed_seconds": elapsed,
            "samples_per_second": len(scored_rows) / elapsed if elapsed else None,
            "peak_process_rss_mb": peak_rss_mb(),
            "gpu_loaded": False,
        },
    }
    manifest = {
        "protocol": summary["protocol"],
        "python": sys.version,
        "platform": platform.platform(),
        "pid": os.getpid(),
        "inputs": {
            "dataset": {"path": str(args.dataset.resolve()), "sha256": sha256(args.dataset)},
            "predictions": {
                "path": str(args.predictions.resolve()),
                "sha256": sha256(args.predictions),
            },
            "review_csv": (
                {"path": str(args.review_csv.resolve()), "sha256": sha256(args.review_csv)}
                if args.review_csv
                else None
            ),
        },
        "frozen_matcher_sha256": matcher.identity(),
        "scored_id_order": [row["id"] for row in scored_rows],
    }
    write_jsonl(output_dir / "per_sample.jsonl", scored_rows)
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "run_manifest.json", manifest)

    exit_code = 0
    if args.expected is not None:
        golden = verify_golden(summary, args.expected)
        write_json(output_dir / "golden_report.json", golden)
        if not golden["passed"]:
            exit_code = 2
            event("golden_regression_failed", mismatches=golden["mismatches"])
        else:
            event("golden_regression_passed", checks=len(golden["expected"]))
    event(
        "run_completed",
        exit_code=exit_code,
        elapsed_seconds=round(elapsed, 6),
        peak_process_rss_mb=round(summary["runtime"]["peak_process_rss_mb"], 3),
    )
    write_jsonl(output_dir / "timeline.jsonl", timeline)
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    """Define explicit paths so the replay never depends on the current directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="v5 validation JSONL")
    parser.add_argument("--predictions", type=Path, required=True, help="saved prediction list JSON")
    parser.add_argument("--review-csv", type=Path, help="optional human-review CSV")
    parser.add_argument("--legacy-eval-dir", type=Path, required=True, help="frozen v5 matcher directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="new immutable result directory")
    parser.add_argument("--expected", type=Path, help="optional golden invariant JSON")
    parser.add_argument(
        "--known-case-id",
        default="cvqa2_fc88e38f6140ccb5",
        help="repeated-instance case reported separately",
    )
    return parser


def main() -> None:
    """CLI entry point with nonzero status on golden-regression failure."""
    parser = build_parser()
    args = parser.parse_args()
    for field in ("dataset", "predictions", "legacy_eval_dir", "expected"):
        value = getattr(args, field)
        if value is not None and not value.exists():
            parser.error(f"--{field.replace('_', '-')} does not exist: {value}")
    if args.review_csv is not None and not args.review_csv.is_file():
        parser.error(f"--review-csv does not exist: {args.review_csv}")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
