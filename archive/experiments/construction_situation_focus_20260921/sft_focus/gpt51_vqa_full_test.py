"""Run GPT-5.1 on every frozen held-out test image for comparison with Qwen."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from common import read_rows, sha, write_json
from gpt51_vqa_pilot import (
    generate_one,
    generation_function_sha256,
    preserve_compatible_generation_identity,
)
from gpt_vqa_metrics import score_gpt_vqa_outputs
from periodic_bert import PeriodicBERT


def verify_qwen_counterparts(rows, qwen_dir):
    """Require one ID-aligned Qwen prediction for every held-out test row."""
    counterparts = {}
    missing = []
    for index, row in enumerate(rows, 1):
        path = qwen_dir / f"prediction-{index:06d}.json"
        if not path.is_file():
            missing.append(path.name)
            continue
        value = json.loads(path.read_text())
        if value.get("id") != row["id"]:
            raise ValueError(f"Qwen prediction ID mismatch: {path.name}")
        counterparts[row["id"]] = sha(path)
    if missing:
        raise ValueError(
            f"Qwen full test is incomplete: {len(missing)} prediction files missing; "
            f"first missing={missing[0]}"
        )
    return counterparts


def main():
    """Generate resumable GPT answers and apply the same local test metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--qwen-predictions-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Reuse completed API answers and calculate metrics without requiring an API key",
    )
    parser.add_argument("--bertscore", action="store_true")
    parser.add_argument("--bertscore-device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    identity_path = out / "identity.json"
    if args.metrics_only and not identity_path.is_file():
        raise ValueError("--metrics-only requires an existing output identity")
    if not args.metrics_only and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Export OPENAI_API_KEY before running; never store it in project files")
    existing_identity = json.loads(identity_path.read_text()) if identity_path.is_file() else None
    model = existing_identity.get("model") if args.metrics_only else os.environ.get("OPENAI_GENERATOR_MODEL")
    if not model:
        raise ValueError("Export OPENAI_GENERATOR_MODEL, preferably a pinned snapshot")

    config = json.loads(Path(args.config).read_text())
    dataset = Path(config["dataset_dir"])
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    test_path = dataset / "test.jsonl"
    if sha(test_path) != manifest["export_sha256"]["test"]:
        raise ValueError("Frozen test split checksum mismatch")
    rows = read_rows(test_path)

    qwen_dir = Path(args.qwen_predictions_dir).resolve()
    qwen_identity = qwen_dir / "identity.json"
    if not qwen_identity.is_file():
        raise ValueError("Qwen evaluation identity is missing")
    counterparts = verify_qwen_counterparts(rows, qwen_dir)

    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "protocol": "gpt51_vqa_same_prompt_full_test_v1",
        "model": model,
        "reasoning_effort": "none",
        "image_detail": "high",
        "max_output_tokens": args.max_output_tokens,
        "samples": len(rows),
        "seed": config["seed"],
        "ids": [row["id"] for row in rows],
        "test_sha256": sha(test_path),
        "manifest_sha256": sha(manifest_path),
        "qwen_identity_sha256": sha(qwen_identity),
        "qwen_counterpart_sha256": counterparts,
        "code_sha256": sha(Path(__file__)),
        "generation_function_sha256": generation_function_sha256(),
        "input_policy": "same frozen image and row.prompt as Qwen; no reference answer or metadata",
    }
    preserved_identity = preserve_compatible_generation_identity(identity_path, identity)
    if preserved_identity.get("code_sha256") != identity["code_sha256"]:
        write_json(out / "scoring_upgrade_name_iou_v2.json", {
            "legacy_identity_sha256": sha(identity_path),
            "previous_code_sha256": preserved_identity.get("code_sha256"),
            "current_code_sha256": identity["code_sha256"],
            "generation_function_sha256": identity["generation_function_sha256"],
            "scope": "scoring-only upgrade; saved API answers are reused unchanged",
        })

    client = None
    if not args.metrics_only:
        from openai import OpenAI
        client = OpenAI(max_retries=0, timeout=120)
    predictions = []
    evaluated_rows = []
    comparison_rows = []
    for index, row in enumerate(rows, 1):
        prediction_path = out / f"prediction-{index:06d}.json"
        qwen_path = qwen_dir / f"prediction-{index:06d}.json"
        if prediction_path.exists():
            prediction = json.loads(prediction_path.read_text())
            if prediction.get("id") != row["id"]:
                raise ValueError(f"Cached GPT prediction ID mismatch: {prediction_path.name}")
        else:
            if args.metrics_only:
                continue
            prediction = generate_one(client, model, row, args.max_output_tokens)
            write_json(prediction_path, prediction)
        qwen_prediction = json.loads(qwen_path.read_text())
        predictions.append(prediction)
        evaluated_rows.append(row)
        comparison_rows.append({
            "id": row["id"],
            "scenario": row["scenario"],
            "assessment": row["assessment"],
            "test_index_one_based": index,
            "question": row["prompt"],
            "reference_answer": row["answer"],
            "qwen_answer": qwen_prediction["answer"],
            "gpt_answer": prediction["answer"],
        })
        print(json.dumps({"done": index, "total": len(rows), "id": row["id"]}), flush=True)

    if not predictions:
        raise ValueError("No completed GPT predictions are available to score")
    local_metrics, bbox_details, scenario_metrics, status_rows = score_gpt_vqa_outputs(
        evaluated_rows,
        predictions,
    )
    write_json(out / "bbox_details.json", bbox_details)
    write_json(out / "scenario_metrics.json", scenario_metrics)
    write_json(out / "status_details.json", status_rows)
    with (out / "comparison.jsonl").open("w") as stream:
        for value in comparison_rows:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")

    summary = {
        **local_metrics,
        "planned_samples": len(rows),
        "completed_samples": len(predictions),
        "partial_evaluation": len(predictions) != len(rows),
        "model_requested": model,
        "returned_models": dict(Counter(value["returned_model"] for value in predictions)),
        "api_usage": {
            "input_tokens": sum(value["usage"].get("input_tokens", 0) for value in predictions),
            "output_tokens": sum(value["usage"].get("output_tokens", 0) for value in predictions),
            "reasoning_tokens": sum(
                value["usage"].get("output_tokens_details", {}).get("reasoning_tokens", 0)
                for value in predictions
            ),
        },
        "bertscore": {"status": "not_requested"},
        "gpt_judge": {
            "status": "not_run",
            "warning": "Do not use GPT-5.1 as the sole judge of GPT-5.1 generated answers",
        },
    }
    if args.bertscore:
        bert_config = dict(config["bertscore"])
        bert_config["device"] = args.bertscore_device
        engine = PeriodicBERT(bert_config)
        bert_summary, bert_rows = engine.score(predictions)
        summary["bertscore"] = bert_summary
        write_json(out / "bertscore_details.json", {"summary": bert_summary, "rows": bert_rows})
    write_json(out / "metrics.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
