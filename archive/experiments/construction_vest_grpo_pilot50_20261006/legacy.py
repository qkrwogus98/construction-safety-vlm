"""Load the existing VEST preparation modules without importing active trainers."""
from __future__ import annotations
import importlib
from pathlib import Path
import sys


def load_preparation(config):
    """Reject ambiguous generic module names instead of silently using other code."""
    folder = Path(config["preparation_code_dir"]).resolve()
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    names = ("common", "vest_parser", "region_metrics", "evaluate_saved", "reward_rules", "judge_protocol")
    loaded = {}
    for name in names:
        expected = folder / (name + ".py")
        if not expected.is_file():
            raise FileNotFoundError(expected)
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError(f"Module collision: {name}; use a fresh Python process")
        loaded[name] = module
    return loaded


class ProfileJudge:
    """Deterministic synthetic scores ONLY for optimizer/resource smoke tests.

    It never claims image/semantic correctness and is refused for real training.
    Index-varying fixture scores exercise nonzero advantages even when all
    pretrained model candidates give the same conclusion.
    """
    def __init__(self):
        """Reset one fixture counter for each optimizer window."""
        self.calls = 0

    def score(self, reference, candidate, question):
        """Use the paper's normal-GT type gate in synthetic resource fixtures."""
        index = self.calls
        self.calls += 1
        if reference.get("assessment") not in ("normal", "abnormal"):
            raise ValueError("Profile fixture requires a validated source assessment")
        return {"type": 0.0 if reference["assessment"] == "normal" else (0.0, 0.5, 1.0, 0.5)[index % 4],
                "existence": float(index % 4 >= 2)}

    def close(self):
        """Match the cache-judge interface without network/file side effects."""
        return None
