"""Rejudge only unresolved v5 results while preserving the complete first pass."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from common import read_rows, sha, write_json
from judge_gpt51_full_test import verify_predictions
from judge_gpt51_pilot import judge_one


def load_selection(rows, predictions, source_dir):
    """Select score-null source judgments and verify their row and candidate identities."""
    selected = []
    for position, (row, prediction, prediction_path) in enumerate(predictions, 1):
        source_path = source_dir / f"judge-{position:04d}.json"
        if not source_path.is_file():
            raise ValueError(f"Missing first-pass judgment: {source_path.name}")
        source = json.loads(source_path.read_text())
        candidate_sha = sha(prediction_path)
        if source.get("id") != row["id"] or source.get("candidate_sha256") != candidate_sha:
            raise ValueError(f"First-pass identity mismatch: {source_path.name}")
        if source.get("score") is None:
            selected.append((position, row, prediction, prediction_path, source_path))
    return selected


def retry_one(client, model, row, answer, max_output_tokens, attempts):
    """Retry cross-field validation failures without accepting malformed structured reviews."""
    errors = []
    for attempt in range(1, attempts + 1):
        try:
            return judge_one(client, model, row, answer, max_output_tokens), errors
        except Exception as exc:  # Preserve the exact failure and continue the batch after all attempts.
            errors.append({"attempt": attempt, "type": type(exc).__name__, "message": str(exc)})
    return None, errors


def main():
    """Run a provenance-locked second pass over only first-pass null judgments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--predictions-dir", required=True)
    parser.add_argument("--source-judge-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Export OPENAI_API_KEY before running")
    model = os.environ.get("OPENAI_JUDGE_MODEL")
    if not model:
        raise ValueError("Export OPENAI_JUDGE_MODEL")
    if args.attempts < 1:
        raise ValueError("--attempts must be positive")

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    dataset = Path(config["dataset_dir"])
    manifest = json.loads((dataset / "manifest.json").read_text())
    test_path = dataset / "test.jsonl"
    if sha(test_path) != manifest["export_sha256"]["test"]:
        raise ValueError("Frozen test split checksum mismatch")

    rows = read_rows(test_path)
    predictions_dir = Path(args.predictions_dir).resolve()
    predictions = verify_predictions(rows, predictions_dir)
    source_dir = Path(args.source_judge_dir).resolve()
    source_identity = source_dir / "identity.json"
    source_summary = source_dir / "summary.json"
    if not source_identity.is_file() or not source_summary.is_file():
        raise ValueError("First-pass identity or summary is missing")
    selected = load_selection(rows, predictions, source_dir)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "protocol": "joint_safety_v5_null_second_pass_v1",
        "model": model,
        "max_output_tokens": args.max_output_tokens,
        "attempts_per_item": args.attempts,
        "selected_samples": len(selected),
        "selected": [
            {
                "position": position,
                "id": row["id"],
                "candidate_sha256": sha(prediction_path),
                "source_judgment_sha256": sha(source_path),
            }
            for position, row, _, prediction_path, source_path in selected
        ],
        "source_identity_sha256": sha(source_identity),
        "source_summary_sha256": sha(source_summary),
        "test_sha256": sha(test_path),
        "code_sha256": sha(Path(__file__)),
    }
    identity_path = out / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Retry output belongs to a different protocol, model, or selection")
    write_json(identity_path, identity)

    from openai import OpenAI

    client = OpenAI(max_retries=0, timeout=120)
    results = []
    failed = []
    for completed, (position, row, prediction, prediction_path, _) in enumerate(selected, 1):
        result_path = out / f"judge-{position:04d}.json"
        candidate_sha = sha(prediction_path)
        if result_path.exists():
            value = json.loads(result_path.read_text())
            if value.get("id") != row["id"] or value.get("candidate_sha256") != candidate_sha:
                raise ValueError(f"Cached retry identity mismatch: {result_path.name}")
        else:
            retried, errors = retry_one(
                client, model, row, prediction["answer"], args.max_output_tokens, args.attempts
            )
            if retried is None:
                error_path = out / f"error-{position:04d}.json"
                write_json(error_path, {"id": row["id"], "position": position, "errors": errors})
                failed.append({"id": row["id"], "position": position, "errors": errors})
                print(json.dumps({"done": completed, "total": len(selected), "id": row["id"],
                                  "status": "failed_after_retries"}), flush=True)
                continue
            value = {
                "id": row["id"],
                "scenario": row["scenario"],
                "assessment": row["assessment"],
                "candidate_sha256": candidate_sha,
                "source_position": position,
                "retry_failures_before_success": errors,
                **retried,
            }
            write_json(result_path, value)
        results.append(value)
        print(json.dumps({"done": completed, "total": len(selected), "id": row["id"],
                          "score": value.get("score")}), flush=True)

    finalized = [item["score"] for item in results if item.get("score") is not None]
    summary = {
        "status": "completed" if len(results) + len(failed) == len(selected) else "partial",
        "model_requested": model,
        "selected_first_pass_nulls": len(selected),
        "completed_second_pass": len(results),
        "failed_after_retries": len(failed),
        "second_pass_finalized": len(finalized),
        "second_pass_still_null": len(results) - len(finalized),
        "mean_score_finalized_second_pass": sum(finalized) / len(finalized) if finalized else None,
        "score_counts": dict(sorted(Counter(finalized).items())),
        "usage": {
            "input_tokens": sum(item["usage"].get("input_tokens", 0) for item in results),
            "output_tokens": sum(item["usage"].get("output_tokens", 0) for item in results),
            "reasoning_tokens": sum(
                item["usage"].get("output_tokens_details", {}).get("reasoning_tokens", 0)
                for item in results
            ),
        },
        "aggregation_policy": (
            "Independent second pass only. Do not overwrite first-pass judgments or replace nulls "
            "without a predeclared adjudication rule and human calibration."
        ),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
