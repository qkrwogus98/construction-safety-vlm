#!/usr/bin/env python3
"""Launch the direct-PyTorch evidence-constrained GRPO smoke trainer."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evidence_grpo.trainer_smoke import main  # noqa: E402


if __name__ == "__main__":
    main()
