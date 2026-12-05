"""Locate the frozen evidence verifier package beside this experiment."""
from pathlib import Path
import sys


def setup():
    """Use sibling project paths identically on the Mac and remote server."""
    root = Path(__file__).resolve().parent
    evidence = root.parent / "construction_evidence_grpo_20260918"
    if not (evidence / "evidence_grpo").is_dir():
        raise FileNotFoundError(f"Missing existing verifier package: {evidence}")
    sys.path.insert(0, str(evidence))
    return root


ROOT = setup()
