"""Re-score saved answers with a frozen construction-object ontology without regenerating them."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .common import log, read_rows, sha, write_json
from .object_matching_v2 import ObjectOntology, match_objects, parse_objects_v2, resolve_and_deduplicate

POLICIES = ("legacy_exact", "canonical", "hierarchical", "geometry_only")
THRESHOLDS = (0.5, 0.75)


def load_saved_predictions(directory):
    """Load any completed prediction files by ID, supporting full and sparse pilot runs."""
    predictions = {}
    paths = {}
    for path in sorted(Path(directory).glob("prediction-*.json")):
        value = json.loads(path.read_text())
        sample_id = value.get("id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in predictions:
            raise ValueError(f"Missing or duplicate prediction ID: {path}")
        if not isinstance(value.get("answer"), str):
            raise ValueError(f"Prediction has no text answer: {path}")
        predictions[sample_id] = value
        paths[sample_id] = path
    if not predictions:
        raise ValueError("No prediction-*.json files found")
    return predictions, paths


def _dimensions(row):
    """Read the normalized evaluation export's original raster dimensions."""
    width = row.get("width", row.get("image_width"))
    height = row.get("height", row.get("image_height"))
    if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
        raise ValueError(f"Missing image dimensions for {row.get('id')}")
    return width, height


def score_saved(rows, predictions, ontology):
    """Compute four separately reported name policies at IoU 0.5 and 0.75."""
    totals = {policy: {str(value): 0.0 for value in THRESHOLDS} for policy in POLICIES}
    match_counts = {
        policy: {str(value): Counter() for value in THRESHOLDS} for policy in POLICIES
    }
    counts = Counter()
    scenario_totals = defaultdict(lambda: Counter(gt=0, samples=0))
    details = []
    for row in rows:
        if row["id"] not in predictions:
            continue
        prediction = predictions[row["id"]]
        width, height = _dimensions(row)
        text = prediction["answer"]
        if row.get('prompt_version') == 'single_situation_v5_types_no_observation':
            from .situation_prompt_v5 import scoring_text
            text = scoring_text(text)
        parsed = parse_objects_v2(text, width, height, "normalized_1000")
        predicted, duplicate_count = resolve_and_deduplicate(parsed["objects"], ontology)
        truths = []
        for value in row["objects"]:
            resolution = ontology.resolve(value["name"])
            if not resolution["known"]:
                raise ValueError(f"GT class absent from frozen ontology: {value['name']}")
            truths.append({
                "name": value["name"],
                "bbox_2d": value["bbox_xyxy_px"],
                "name_resolution": resolution,
            })
        counts["samples"] += 1
        counts["annotated_gt"] += len(truths)
        counts["parsed_predictions"] += len(predicted)
        counts["known_predictions"] += sum(value["name_resolution"]["known"] for value in predicted)
        counts["unknown_predictions"] += sum(not value["name_resolution"]["known"] for value in predicted)
        counts["deduplicated_predictions"] += duplicate_count
        counts["numeric_boxes_found"] += parsed["numeric_boxes_found"]
        scenario = row.get("scenario", "unknown")
        scenario_totals[scenario]["samples"] += 1
        scenario_totals[scenario]["gt"] += len(truths)
        matching = {}
        for policy in POLICIES:
            matching[policy] = {}
            for threshold in THRESHOLDS:
                result = match_objects(predicted, truths, threshold, ontology, policy)
                matching[policy][str(threshold)] = result
                credit = result["weighted_credit"] if policy == "hierarchical" else result["matched"]
                totals[policy][str(threshold)] += credit
                match_counts[policy][str(threshold)].update({
                    "matched_pairs": result["matched"],
                    "full_matches": result["full_matches"],
                    "partial_matches": result["partial_matches"],
                })
                scenario_totals[scenario][f"{policy}_{threshold}"] += credit
        details.append({
            "id": row["id"],
            "scenario": scenario,
            "assessment": row.get("assessment"),
            "parsed": {**parsed, "objects": predicted, "duplicates_removed": duplicate_count},
            "truth": truths,
            "matching": matching,
        })
    if not counts["samples"]:
        raise ValueError("None of the saved prediction IDs belong to the requested split")
    denominator = counts["annotated_gt"]
    summary = {
        "samples_scored": counts["samples"],
        "annotated_gt": denominator,
        "prediction_parsing": {
            "numeric_boxes_found": counts["numeric_boxes_found"],
            "parsed_after_deduplication": counts["parsed_predictions"],
            "known_names": counts["known_predictions"],
            "unknown_names": counts["unknown_predictions"],
            "duplicates_removed": counts["deduplicated_predictions"],
        },
        "metrics": {},
        "coordinate_conversion": "prediction x*original_width/1000 and y*original_height/1000; GT remains original pixels",
        "aggregation": "micro annotated-object recall; hierarchical uses summed 1.0/0.5 credit divided by annotated GT",
        "precision_f1": "not computed because source object annotations are non-exhaustive",
        "semantic_embedding_fallback": "disabled until threshold and top1-top2 margin are calibrated on validation",
        "reporting_policy": {
            "primary": "canonical recall at IoU 0.5",
            "strict_localization_secondary": "canonical recall at IoU 0.75",
            "hierarchical_secondary": "weighted recall; 1.0 for same/more-specific, 0.5 for too-general",
            "legacy_auxiliary": "lowercase/punctuation/spacing-normalized exact surface name plus IoU",
            "geometry_diagnostic": "name ignored; never substitute for the primary metric"
        },
    }
    for policy in POLICIES:
        summary["metrics"][policy] = {}
        for threshold in THRESHOLDS:
            key = str(threshold)
            summary["metrics"][policy][f"iou_{key}"] = {
                "credit": totals[policy][key],
                "recall": totals[policy][key] / denominator if denominator else None,
                **dict(match_counts[policy][key]),
            }
    summary["primary_result"] = summary["metrics"]["canonical"]["iou_0.5"]
    scenario_rows = []
    for scenario in sorted(scenario_totals):
        values = scenario_totals[scenario]
        output = {"scenario": scenario, "samples": values["samples"], "annotated_gt": values["gt"]}
        for policy in POLICIES:
            for threshold in THRESHOLDS:
                key = f"{policy}_{threshold}"
                output[f"{policy}_recall_iou_{threshold}"] = values[key] / values["gt"] if values["gt"] else None
        scenario_rows.append(output)
    return summary, details, scenario_rows


def main():
    """Preserve prior metrics and publish a hash-identified v2 re-score in a new directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", choices=["validation", "test"], required=True)
    parser.add_argument("--predictions-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument(
        "--ontology",
        default=str(Path(__file__).parent / "object_ontology_v2.json"),
    )
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise ValueError("Choose a new output directory; versioned re-scores are immutable")
    config = json.loads(Path(args.config).read_text())
    dataset = Path(config["dataset_dir"])
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    split_path = dataset / f"{args.phase}.jsonl"
    if sha(split_path) != manifest["export_sha256"][args.phase]:
        raise ValueError("Frozen split checksum mismatch")
    all_rows = read_rows(split_path)
    row_by_id = {row["id"]: row for row in all_rows}
    predictions, paths = load_saved_predictions(args.predictions_dir)
    unknown_ids = sorted(set(predictions) - set(row_by_id))
    if unknown_ids:
        raise ValueError(f"Prediction IDs outside {args.phase}: {unknown_ids[:3]}")
    if args.require_complete and set(predictions) != set(row_by_id):
        raise ValueError(f"Incomplete predictions: {len(row_by_id) - len(predictions)} missing")
    rows = [row for row in all_rows if row["id"] in predictions]
    ontology_path = Path(args.ontology)
    ontology = ObjectOntology.load(ontology_path)
    output.mkdir(parents=True)
    log("name_iou_v2_rescore_start", phase=args.phase, predictions=len(predictions))
    summary, details, scenarios = score_saved(rows, predictions, ontology)
    identity = {
        "protocol": "construction_name_iou_v2",
        "phase": args.phase,
        "complete_split": len(rows) == len(all_rows),
        "split_samples": len(all_rows),
        "scored_samples": len(rows),
        "ids": [row["id"] for row in rows],
        "split_sha256": sha(split_path),
        "manifest_sha256": sha(manifest_path),
        "ontology_sha256": sha(ontology_path),
        "code_sha256": {
            "rescorer": sha(Path(__file__)),
            "matcher": sha(Path(__file__).parent / "object_matching_v2.py"),
        },
        "prediction_files_sha256": {sample_id: sha(paths[sample_id]) for sample_id in sorted(paths)},
    }
    if rows and all(row.get('prompt_version') == 'single_situation_v5_types_no_observation' for row in rows):
        identity['code_sha256']['v5_parser'] = sha(Path(__file__).with_name('situation_prompt_v5.py'))
        identity['output_contract'] = 'single_situation_v5_types_no_observation'
    write_json(output / "identity.json", identity)
    write_json(output / "metrics.json", summary)
    write_json(output / "details.json", details)
    write_json(output / "scenario_metrics.json", scenarios)
    log("name_iou_v2_rescore_complete", out=str(output), samples=len(rows), complete=identity["complete_split"])


if __name__ == "__main__":
    main()
