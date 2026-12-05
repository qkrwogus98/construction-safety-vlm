"""Offline tests for same-prompt GPT-5.1 construction VQA generation."""
import json
from types import SimpleNamespace

from PIL import Image

from gpt51_vqa_pilot import generate_one, select_comparison_rows


def test_select_comparison_rows_uses_existing_identity(tmp_path):
    """An existing pilot identity must freeze exact IDs and order."""
    rows = [
        {"id": "a", "assessment": "normal", "scenario": "Y-01"},
        {"id": "b", "assessment": "abnormal", "scenario": "N-01"},
    ]
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    for index, row in enumerate(rows, 1):
        (predictions / f"prediction-{index:06d}.json").write_text(json.dumps({"id": row["id"], "answer": "x"}))
    identity = tmp_path / "selection.json"
    identity.write_text(json.dumps({"ids": ["b", "a"]}))
    selected = select_comparison_rows(rows, predictions, 2, 7, identity)
    assert [row["id"] for _, row in selected] == ["b", "a"]


def test_generate_one_sends_same_question_without_reference(monkeypatch):
    """GPT input must contain the approved question but no label or reference answer."""
    monkeypatch.setattr("gpt51_vqa_pilot.load_image", lambda row: Image.new("RGB", (2, 2)))
    captured = {}

    def create(**kwargs):
        """Capture a Responses request without a real network call."""
        captured.update(kwargs)
        usage = SimpleNamespace(model_dump=lambda mode: {
            "input_tokens": 100,
            "output_tokens": 30,
            "output_tokens_details": {"reasoning_tokens": 0},
        })
        return SimpleNamespace(
            status="completed",
            incomplete_details=None,
            output_text="<grounding>Visible evidence.</grounding>\n<answer>Assessment: Normal.</answer>",
            id="response-id",
            model="gpt-5.1-2025-11-13",
            usage=usage,
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    row = {"id": "x", "prompt": "APPROVED QUESTION", "answer": "SECRET REFERENCE"}
    result = generate_one(client, "gpt-5.1-2025-11-13", row, 512)
    payload = json.dumps(captured)
    assert "APPROVED QUESTION" in payload and "SECRET REFERENCE" not in payload
    assert captured["reasoning"] == {"effort": "none"}
    assert captured["store"] is False and captured["max_output_tokens"] == 512
    assert captured["input"][0]["content"][0]["detail"] == "high"
    assert result["usage"]["output_tokens"] == 30
