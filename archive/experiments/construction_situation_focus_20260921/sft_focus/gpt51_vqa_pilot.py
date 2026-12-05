"""Generate GPT-5.1 answers for the exact images used in a Qwen pilot."""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import io
import json
import os
import time
from collections import Counter
from pathlib import Path

from common import read_rows, sha, write_json
from gpt_vqa_metrics import score_gpt_vqa_outputs
from judge_gpt51_pilot import paired_pilot, usage_dict
from modeling import load_image
from periodic_bert import PeriodicBERT


def generation_function_sha256():
    """Hash only the API request builder so metric-only edits do not invalidate generation."""
    return hashlib.sha256(inspect.getsource(generate_one).encode()).hexdigest()


def preserve_compatible_generation_identity(path, expected):
    """Allow a reviewed scoring-only upgrade while rejecting generation protocol changes."""
    path = Path(path)
    if not path.exists():
        write_json(path, expected)
        return expected
    actual = json.loads(path.read_text())
    ignored = {"code_sha256", "generation_function_sha256"}
    actual_core = {key: value for key, value in actual.items() if key not in ignored}
    expected_core = {key: value for key, value in expected.items() if key not in ignored}
    if actual_core != expected_core:
        raise ValueError("Output directory belongs to a different GPT/model/sample protocol")
    return actual


def select_comparison_rows(rows, predictions_dir, size, seed, selection_identity=None):
    """Freeze the same test IDs as an existing pilot or choose ready Qwen pairs."""
    if selection_identity:
        identity = json.loads(Path(selection_identity).read_text())
        ids = identity.get("ids")
        if not isinstance(ids, list) or len(ids) != size or len(set(ids)) != size:
            raise ValueError("Selection identity does not contain the requested unique sample IDs")
        by_id = {row["id"]: (index, row) for index, row in enumerate(rows)}
        try:
            selected = [by_id[sample_id] for sample_id in ids]
        except KeyError as error:
            raise ValueError(f"Selection ID is absent from frozen test split: {error}") from error
    else:
        ready = {
            index
            for index in range(len(rows))
            if (predictions_dir / f"prediction-{index + 1:06d}.json").is_file()
        }
        selected = paired_pilot(rows, size, seed, ready)

    for index, row in selected:
        path = predictions_dir / f"prediction-{index + 1:06d}.json"
        if not path.is_file():
            raise ValueError(f"Qwen counterpart is missing: {path.name}")
        value = json.loads(path.read_text())
        if value.get("id") != row["id"]:
            raise ValueError(f"Qwen prediction ID mismatch: {path.name}")
    return selected


def generate_one(client, model, row, max_output_tokens):
    """Send only the same image and approved user question that Qwen receives."""
    image = load_image(row)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    started = time.perf_counter()
    response = client.responses.create(
        model=model,
        reasoning={"effort": "none"},
        store=False,
        input=[{
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(),
                    "detail": "high",
                },
                {"type": "input_text", "text": row["prompt"]},
            ],
        }],
        max_output_tokens=max_output_tokens,
    )
    if response.status != "completed":
        raise RuntimeError(f"GPT response did not complete: {response.status}; {response.incomplete_details}")
    if not isinstance(response.output_text, str) or not response.output_text.strip():
        raise ValueError("GPT returned an empty answer")
    usage = usage_dict(response)
    return {
        "id": row["id"],
        "answer": response.output_text,
        "reference_answer": row["answer"],
        "seconds": time.perf_counter() - started,
        "hit_token_budget": usage.get("output_tokens", 0) >= max_output_tokens,
        "response_id": response.id,
        "returned_model": response.model,
        "status": response.status,
        "usage": usage,
    }


def main():
    """Run or resume GPT generation, then score status and name-aware geometry."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--qwen-predictions-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--selection-identity")
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Reuse completed API answers and calculate metrics without requiring an API key",
    )
    parser.add_argument(
        "--bertscore",
        action="store_true",
        help="Also run pinned BERTScore; use only when enough GPU memory is available",
    )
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

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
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
    selection_source = args.selection_identity or (identity_path if identity_path.is_file() else None)
    selected = select_comparison_rows(
        rows,
        qwen_dir,
        args.samples,
        config["seed"],
        selection_source,
    )

    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "protocol": "gpt51_vqa_same_prompt_pilot_v1",
        "model": model,
        "reasoning_effort": "none",
        "image_detail": "high",
        "max_output_tokens": args.max_output_tokens,
        "samples": len(selected),
        "seed": config["seed"],
        "ids": [row["id"] for _, row in selected],
        "test_indices_one_based": [index + 1 for index, _ in selected],
        "scenarios": [row["scenario"] for _, row in selected],
        "test_sha256": sha(test_path),
        "manifest_sha256": sha(manifest_path),
        "qwen_identity_sha256": sha(qwen_identity),
        "qwen_counterpart_sha256": {
            row["id"]: sha(qwen_dir / f"prediction-{index + 1:06d}.json")
            for index, row in selected
        },
        "selection_identity_sha256": sha(args.selection_identity) if args.selection_identity else None,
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
    for position, (test_index, row) in enumerate(selected, 1):
        prediction_path = out / f"prediction-{test_index + 1:06d}.json"
        qwen_path = qwen_dir / f"prediction-{test_index + 1:06d}.json"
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
            "test_index_one_based": test_index + 1,
            "question": row["prompt"],
            "reference_answer": row["answer"],
            "qwen_answer": qwen_prediction["answer"],
            "gpt_answer": prediction["answer"],
        })
        print(json.dumps({"done": position, "total": len(selected), "id": row["id"]}), flush=True)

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

    input_tokens = sum(value["usage"].get("input_tokens", 0) for value in predictions)
    output_tokens = sum(value["usage"].get("output_tokens", 0) for value in predictions)
    reasoning_tokens = sum(
        value["usage"].get("output_tokens_details", {}).get("reasoning_tokens", 0)
        for value in predictions
    )
    summary = {
        **local_metrics,
        "planned_samples": len(selected),
        "completed_samples": len(predictions),
        "partial_evaluation": len(predictions) != len(selected),
        "model_requested": model,
        "returned_models": dict(Counter(value["returned_model"] for value in predictions)),
        "api_usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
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
