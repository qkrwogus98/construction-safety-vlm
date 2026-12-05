"""CPU regression checks for the exact GPU replay evidence checker.

These tests use synthetic records and CPU tensors. Passing them establishes the
checker's rejection behavior; it does not establish GPU execution or replay.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import verify_gpu_replay as replay


def step_record():
    """Make a complete miniature optimizer record with explicit sampled IDs."""
    return {
        "step": 1, "seconds": 2.0, "phase_seconds": {"generation": 1.0},
        "peak_allocated_gib": 3.0, "peak_reserved_gib": 4.0,
        "mean_loss": 0.125, "rl_loss": 0.125, "total_loss": 0.125,
        "gradient_norm": 0.25, "batch_normalization": {"scale": 1.0},
        "records": [{
            "sample_id": "synthetic-0", "normalization": {"raw_total_std": 0.5},
            "responses": [{
                "text": "Abnormal", "tokens": 3, "generated_token_ids": [2, 7, 11],
                "rewards": {"assessment": 1.0, "location": 0.0},
                "advantage": 0.75, "kl": 0.01, "clipped_fraction": 0.0,
            }],
        }],
    }


class GpuReplayCheckerTests(unittest.TestCase):
    """Exercise exact comparisons without loading a model or touching CUDA."""

    def test_only_timing_and_allocator_fields_are_ignored(self):
        """Resource variance may pass while sampled tokens and science remain."""
        original = step_record()
        changed = deepcopy(original)
        changed.update(seconds=99.0, phase_seconds={"generation": 98.0},
                       peak_allocated_gib=8.0, peak_reserved_gib=10.0)
        cleaned = replay.scientific_record(original)
        replay.require_exact(cleaned, replay.scientific_record(changed))
        self.assertEqual(set(original) - set(cleaned), set(replay.RESOURCE_FIELDS))
        self.assertEqual(cleaned["records"], original["records"])
        self.assertEqual(cleaned["gradient_norm"], original["gradient_norm"])
        self.assertEqual(cleaned["total_loss"], original["total_loss"])
        self.assertIn("seconds", original)

    def test_scientific_differences_are_not_hidden(self):
        """One-token, reward, advantage, loss, or gradient differences must fail."""
        original = step_record()
        cases = []
        tokens = deepcopy(original)
        tokens["records"][0]["responses"][0]["generated_token_ids"][1] += 1
        cases.append(("generated_token_ids", tokens))
        reward = deepcopy(original)
        reward["records"][0]["responses"][0]["rewards"]["assessment"] = 0.0
        cases.append(("rewards", reward))
        advantage = deepcopy(original)
        advantage["records"][0]["responses"][0]["advantage"] += 1e-12
        cases.append(("advantage", advantage))
        for field in ("total_loss", "gradient_norm"):
            changed = deepcopy(original)
            changed[field] += 1e-12
            cases.append((field, changed))
        for field, changed in cases:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                replay.require_exact(replay.scientific_record(original),
                                     replay.scientific_record(changed))

    def test_nested_optimizer_and_rng_comparison_is_exact(self):
        """CPU tensors, array RNG state, dtype, and shapes cannot differ silently."""
        original = {
            "step": 2,
            "optimizer": {"state": {0: {"exp_avg": torch.tensor([0.25, -0.5])}}},
            "rng": {
                "torch": torch.tensor([1, 2, 3], dtype=torch.uint8),
                "numpy": ("MT19937", np.array([5, 6], dtype=np.uint32), 2, 0, 0.0),
                "python": (3, (17, 19), None),
            },
        }
        replay.require_exact(original, deepcopy(original))
        cases = []
        changed = deepcopy(original)
        changed["optimizer"]["state"][0]["exp_avg"][0] += 1e-7
        cases.append(("exp_avg", changed))
        changed = deepcopy(original)
        changed["rng"]["torch"][1] += 1
        cases.append(("rng.torch", changed))
        changed = deepcopy(original)
        changed["rng"]["numpy"][1][0] += 1
        cases.append(("rng.numpy", changed))
        changed = deepcopy(original)
        changed["optimizer"]["state"][0]["exp_avg"] = changed["optimizer"]["state"][0]["exp_avg"].double()
        cases.append(("exp_avg", changed))
        changed = deepcopy(original)
        changed["rng"]["torch"] = changed["rng"]["torch"].reshape(1, 3)
        cases.append(("rng.torch", changed))
        for path, changed in cases:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, path):
                replay.require_exact(original, changed)

    def test_actual_generated_tokens_are_required(self):
        """Decoded text alone, truncated IDs, and noninteger tokens are rejected."""
        original = step_record()
        self.assertEqual(replay.check_token_records(original, "synthetic"), 1)
        for malformed in (None, [], [2, 7], [2, 7, -1], [2, 7, 1.5], [2, 7, True]):
            changed = deepcopy(original)
            changed["records"][0]["responses"][0]["generated_token_ids"] = malformed
            with self.subTest(ids=malformed), self.assertRaisesRegex(ValueError, "token IDs"):
                replay.check_token_records(changed, "synthetic")
        changed = deepcopy(original)
        del changed["records"][0]["responses"][0]["generated_token_ids"]
        with self.assertRaisesRegex(ValueError, "token IDs"):
            replay.check_token_records(changed, "synthetic")

    def test_incomplete_training_records_are_rejected(self):
        """A report cannot pass by omitting losses, gradients, or reward evidence."""
        for field in ("mean_loss", "rl_loss", "total_loss", "gradient_norm", "batch_normalization"):
            changed = step_record()
            del changed[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                replay.check_token_records(changed, "synthetic")
        changed = step_record()
        del changed["records"][0]["responses"][0]["rewards"]
        with self.assertRaisesRegex(ValueError, "science record"):
            replay.check_token_records(changed, "synthetic")

    def test_profile_report_requires_gpu_and_completed_validation(self):
        """Synthetic profile metadata must contain GPU/CUDA and the expected stop."""
        complete = {
            "mode": "profile", "horizon": 2, "step": 2,
            "success": True, "reached_horizon": True,
            "profile_validation": {"complete": True},
            "identity": {"gpu": "SYNTHETIC_TEST_GPU", "cuda": "synthetic"},
        }
        with tempfile.TemporaryDirectory(prefix="answer-only-checker-") as temp:
            folder = Path(temp)
            path = folder / "profile_report.json"
            path.write_text(json.dumps(complete))
            self.assertEqual(replay.check_profile_report(folder, 2, True), complete)
            for field in ("gpu", "cuda"):
                changed = deepcopy(complete)
                del changed["identity"][field]
                path.write_text(json.dumps(changed))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "GPU/CUDA"):
                    replay.check_profile_report(folder, 2, True)
            changed = deepcopy(complete)
            changed["profile_validation"]["complete"] = False
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "resource validation"):
                replay.check_profile_report(folder, 2, True)
            interrupted = deepcopy(complete)
            interrupted.update(step=1, success=False, reached_horizon=False, profile_validation={})
            path.write_text(json.dumps(interrupted))
            self.assertEqual(replay.check_profile_report(folder, 2, False), interrupted)
            with self.assertRaisesRegex(ValueError, "completion state"):
                replay.check_profile_report(folder, 2, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
