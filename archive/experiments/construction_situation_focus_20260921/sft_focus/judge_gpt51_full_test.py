"""Judge every frozen test prediction produced by Qwen, with resumable writes."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from common import read_rows, sha, write_json
from judge_gpt51_pilot import INSTRUCTIONS, SCHEMA, judge_one


def verify_predictions(rows, predictions_dir):
    """Require one ID-aligned, non-empty Qwen answer for every test row."""
    verified = []
    for index, row in enumerate(rows, 1):
        path = predictions_dir / f"prediction-{index:06d}.json"
        if not path.is_file():
            raise ValueError(f"Qwen full test is incomplete: missing {path.name}")
        value = json.loads(path.read_text())
        if value.get("id") != row.get("id"):
            raise ValueError(f"Prediction and frozen test row disagree: {path.name}")
        if not isinstance(value.get("answer"), str) or not value["answer"].strip():
            raise ValueError(f"Qwen prediction has no answer: {path.name}")
        verified.append((row, value, path))
    return verified


def main():
    """Run or resume a full-test GPT judge without regenerating Qwen answers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--predictions-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Export OPENAI_API_KEY before running; never store it in project files")
    model = os.environ.get("OPENAI_JUDGE_MODEL")
    if not model:
        raise ValueError("Export OPENAI_JUDGE_MODEL, preferably a pinned snapshot")

    config = json.loads(Path(args.config).resolve().read_text())
    dataset = Path(config["dataset_dir"])
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    test_path = dataset / "test.jsonl"
    if sha(test_path) != manifest["export_sha256"]["test"]:
        raise ValueError("Frozen test split checksum mismatch")
    rows = read_rows(test_path)
    predictions_dir = Path(args.predictions_dir).resolve()
    source_identity = predictions_dir / "identity.json"
    if not source_identity.is_file():
        raise ValueError("Missing source Qwen evaluation identity")
    chosen = verify_predictions(rows, predictions_dir)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "protocol": "image_judge_full_test_v3_evidence_hierarchy",
        "model": model,
        "reasoning_effort": "none",
        "image_detail": "high",
        "max_output_tokens": args.max_output_tokens,
        "samples": len(chosen),
        "seed": config["seed"],
        "ids": [row["id"] for row, _, _ in chosen],
        "scenarios": [row["scenario"] for row, _, _ in chosen],
        "source_identity_sha256": sha(source_identity),
        "test_sha256": sha(test_path),
        "instructions": INSTRUCTIONS,
        "schema": SCHEMA,
        "code_sha256": sha(Path(__file__)),
    }
    joint = bool(chosen) and all(row.get('prompt_version') == 'single_situation_v5_types_no_observation' for row, _, _ in chosen)
    if joint:
        import semantic_judge_v7 as joint_judge_v5
        identity.update(protocol=joint_judge_v5.PROTOCOL + '_full_test', instructions=joint_judge_v5.INSTRUCTIONS,
                        schema=joint_judge_v5.SCHEMA, joint_code_sha256=joint_judge_v5.code_identity())
    identity_path = out / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Judge output belongs to a different protocol, model, or test set")
    write_json(identity_path, identity)

    from openai import OpenAI

    client = OpenAI(max_retries=0, timeout=120)
    results = []
    for position, (row, prediction, prediction_path) in enumerate(chosen, 1):
        path = out / f"judge-{position:04d}.json"
        candidate_sha = sha(prediction_path)
        if path.exists():
            value = json.loads(path.read_text())
            if value.get("id") != row["id"] or value.get("candidate_sha256") != candidate_sha:
                raise ValueError(f"Cached judge identity mismatch: {path.name}")
        else:
            value = {
                "id": row["id"],
                "scenario": row["scenario"],
                "assessment": row["assessment"],
                "candidate_sha256": candidate_sha,
                **judge_one(client, model, row, prediction["answer"], args.max_output_tokens),
            }
            write_json(path, value)
        results.append(value)
        print(json.dumps({"done": position, "total": len(chosen), "id": row["id"], "score": value["score"]}), flush=True)

    total_input = sum(item["usage"].get("input_tokens", 0) for item in results)
    total_output = sum(item["usage"].get("output_tokens", 0) for item in results)
    reasoning = sum(item["usage"].get("output_tokens_details", {}).get("reasoning_tokens", 0) for item in results)
    summary = {
        "status": "completed",
        "model_requested": model,
        "returned_models": dict(Counter(item["returned_model"] for item in results)),
        "samples": len(results),
        "mean_score": sum(item["score"] for item in results if item['score'] is not None) / max(1, sum(item['score'] is not None for item in results)),
        "score_counts": dict(sorted(Counter(item["score"] for item in results if item['score'] is not None).items())),
        "needs_review": sum(item["needs_review"] for item in results),
        "usage": {"input_tokens": total_input, "output_tokens": total_output, "reasoning_tokens": reasoning},
        "human_validation_required": True,
    }
    if joint:
        summary.update(joint_judge_v5.summary(results))
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
