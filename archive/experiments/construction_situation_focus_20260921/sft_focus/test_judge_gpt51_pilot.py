"""Offline tests for fixed pilot selection and OpenAI response accounting."""
import json
from types import SimpleNamespace

from PIL import Image

from judge_gpt51_pilot import judge_one, paired_pilot


def test_paired_pilot_uses_matching_normal_abnormal_scenarios():
    """Each chosen base scenario must contribute exactly one Y and one N image."""
    rows = []
    for number in range(1, 31):
        for prefix, state in (("Y", "normal"), ("N", "abnormal")):
            rows.append({"id": f"{prefix}{number}", "scenario": f"{prefix}-{number:02d}", "assessment": state})
    selected = paired_pilot(rows, 50, 17)
    assert len(selected) == 50
    bases = [row["scenario"][2:] for _, row in selected]
    assert len(set(bases)) == 25 and all(bases.count(base) == 2 for base in set(bases))


def test_paired_pilot_can_limit_selection_to_ready_indices():
    """Ready-only mode must never select a missing Qwen prediction."""
    rows = []
    ready = []
    for number in range(1, 31):
        for prefix, state in (("Y", "normal"), ("N", "abnormal")):
            rows.append({"id": f"{prefix}{number}", "scenario": f"{prefix}-{number:02d}", "assessment": state})
            if number <= 25:
                ready.append(len(rows) - 1)
    selected = paired_pilot(rows, 50, 17, ready)
    assert len(selected) == 50
    assert all(index in ready for index, _ in selected)


def test_judge_records_usage_and_disables_reasoning(monkeypatch):
    """Mock the network while checking the exact vision/judge protocol."""
    monkeypatch.setattr("judge_gpt51_pilot.load_image", lambda row: Image.new("RGB", (2, 2)))
    captured = {}

    def create(**kwargs):
        """Return one SDK-shaped completed response without a real API call."""
        captured.update(kwargs)
        usage = SimpleNamespace(model_dump=lambda mode: {
            "input_tokens": 100,
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 0},
        })
        return SimpleNamespace(
            status="completed",
            incomplete_details=None,
            output_text=json.dumps({"score": 4, "reason": "Correct but brief.", "needs_review": False}),
            id="response-id",
            model="gpt-5.1-2025-11-13",
            usage=usage,
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    value = judge_one(client, "gpt-5.1-2025-11-13", {"answer": "reference"}, "candidate", 512)
    assert value["score"] == 4 and value["usage"]["input_tokens"] == 100
    assert captured["reasoning"] == {"effort": "none"}
    assert captured["store"] is False and captured["max_output_tokens"] == 512
    assert captured["input"][0]["content"][0]["detail"] == "high"
