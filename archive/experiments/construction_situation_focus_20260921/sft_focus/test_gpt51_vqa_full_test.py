"""Offline checks for the full held-out GPT-5.1 comparison protocol."""
import json

import pytest

from gpt51_vqa_full_test import verify_qwen_counterparts


def test_verify_qwen_counterparts_requires_every_aligned_prediction(tmp_path):
    """Full-test mode must not silently compare different test memberships."""
    rows = [{"id": "a"}, {"id": "b"}]
    (tmp_path / "prediction-000001.json").write_text(json.dumps({"id": "a", "answer": "x"}))
    with pytest.raises(ValueError, match="1 prediction files missing"):
        verify_qwen_counterparts(rows, tmp_path)
    (tmp_path / "prediction-000002.json").write_text(json.dumps({"id": "b", "answer": "y"}))
    hashes = verify_qwen_counterparts(rows, tmp_path)
    assert set(hashes) == {"a", "b"}
