"""Shared status and construction-object v2 metrics for GPT VQA baselines."""
from __future__ import annotations

import re
from pathlib import Path

from common import sha
from object_matching_v2 import ObjectOntology
from rescore_name_iou_v2 import score_saved


def score_gpt_vqa_outputs(rows, predictions, ontology_path=None):
    """Score aligned GPT answers with canonical name+IoU as the primary object metric."""
    if [row["id"] for row in rows] != [value["id"] for value in predictions]:
        raise ValueError("GPT prediction IDs/order do not match evaluation rows")
    ontology_path = Path(ontology_path or Path(__file__).parent / "object_ontology_v2.json")
    ontology = ObjectOntology.load(ontology_path)
    by_id = {value["id"]: value for value in predictions}
    name_summary, details, scenarios = score_saved(rows, by_id, ontology)

    correct = 0
    status_rows = []
    for row, prediction in zip(rows, predictions):
        statuses = re.findall(
            r"(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$",
            prediction["answer"],
        )
        predicted = statuses[0].lower() if len(statuses) == 1 else None
        correct += predicted == row["assessment"]
        status_rows.append({
            "id": row["id"],
            "prediction": predicted,
            "reference": row["assessment"],
            "correct": predicted == row["assessment"],
        })

    primary_05 = name_summary["metrics"]["canonical"]["iou_0.5"]
    primary_075 = name_summary["metrics"]["canonical"]["iou_0.75"]
    summary = {
        "samples": len(rows),
        "status_accuracy_diagnostic": correct / len(rows) if rows else None,
        "annotated_gt": name_summary["annotated_gt"],
        "matched_05": primary_05["matched_pairs"],
        "matched_075": primary_075["matched_pairs"],
        "name_iou_recall_05": primary_05["recall"],
        "name_iou_recall_075": primary_075["recall"],
        "name_policy": "canonical ontology v2; same or more-specific concept receives full credit",
        "name_iou_primary": "canonical micro annotated-object recall at IoU 0.5",
        "name_iou_v2": name_summary,
        "metric_provenance": {
            "ontology_sha256": sha(ontology_path),
            "object_matching_code_sha256": sha(Path(__file__).parent / "object_matching_v2.py"),
            "rescore_code_sha256": sha(Path(__file__).parent / "rescore_name_iou_v2.py"),
            "gpt_metric_adapter_sha256": sha(Path(__file__)),
        },
    }
    if rows and all(row.get('prompt_version') == 'single_situation_v5_types_no_observation' for row in rows):
        summary['metric_provenance']['v5_parser_sha256'] = sha(Path(__file__).with_name('situation_prompt_v5.py'))
        summary['metric_provenance']['output_contract'] = 'single_situation_v5_types_no_observation'
    return summary, details, scenarios, status_rows
