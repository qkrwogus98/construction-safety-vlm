"""Offline tests for canonical object-name metrics used by GPT VQA baselines."""
from gpt_vqa_metrics import score_gpt_vqa_outputs


def test_gpt_metrics_use_canonical_name_iou_as_primary():
    """A synonym earns canonical credit while surface exact remains diagnostic only."""
    rows = [{
        "id": "x",
        "scenario": "Y-01",
        "assessment": "normal",
        "width": 2000,
        "height": 1000,
        "objects": [{"name": "worker", "bbox_xyxy_px": [200, 100, 600, 400]}],
    }]
    predictions = [{
        "id": "x",
        "answer": "<grounding>\nThe construction worker at [100, 100, 300, 400] is visible.\n"
                  "</grounding>\n<answer>\nAssessment: Normal.\n</answer>",
    }]
    summary, details, scenarios, statuses = score_gpt_vqa_outputs(rows, predictions)
    assert summary["name_iou_recall_05"] == 1
    assert summary["name_iou_v2"]["metrics"]["legacy_exact"]["iou_0.5"]["recall"] == 0
    assert summary["name_iou_v2"]["metrics"]["canonical"]["iou_0.5"]["recall"] == 1
    assert summary["status_accuracy_diagnostic"] == 1
    assert len(details) == len(scenarios) == len(statuses) == 1


def test_gpt_metrics_keep_generic_parent_out_of_primary():
    """A generic truck is partial hierarchy credit, not a canonical mixer-truck match."""
    rows = [{
        "id": "x",
        "scenario": "N-01",
        "assessment": "abnormal",
        "width": 1000,
        "height": 1000,
        "objects": [{"name": "concrete mixer truck", "bbox_xyxy_px": [0, 0, 500, 500]}],
    }]
    predictions = [{
        "id": "x",
        "answer": "The truck at [0, 0, 500, 500] is visible.\nAssessment: Abnormal.",
    }]
    summary, *_ = score_gpt_vqa_outputs(rows, predictions)
    assert summary["name_iou_recall_05"] == 0
    hierarchy = summary["name_iou_v2"]["metrics"]["hierarchical"]["iou_0.5"]
    assert hierarchy["recall"] == 0.5 and hierarchy["partial_matches"] == 1
