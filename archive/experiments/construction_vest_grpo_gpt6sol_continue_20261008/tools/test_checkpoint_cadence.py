"""Exercise the original training loop's checkpoint decisions without GPU work."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train
import checkpoint_cadence


class CadenceTests(unittest.TestCase):
    """Verify real loop control flow at the new 100-step and old validation boundaries."""

    def test_real_loop_saves_100_and_preserves_validation(self):
        """Replay 4800→5001 with simulated updates and inspect actual save calls."""
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            output = Path(folder)
            config = {"stage": "sft", "save_steps": 200, "eval_steps": 1000,
                      "prompts_per_step": 2, "seed": 1, "warmup_recipe": "fixture"}
            identity = {"key": "fixture-identity", "config": copy.deepcopy(config)}
            (output / "IDENTITY.json").write_text(json.dumps(identity))
            state = {"step": 4800, "epoch": 0, "offset": 9600, "stage": "sft",
                     "mode": "train", "phase": "train", "identity_key": identity["key"]}
            saves, validations = [], []
            last_step = [4800]

            def window(runtime, batch, effective, optimizer, step, *rest):
                """Simulate one completed optimizer update; preserve effective settings."""
                self.assertEqual(effective, {**config, "save_steps": 100})
                last_step[0] = step
                return {"loss": 0.1, "gradient_norm": 1.0, "seconds": 0.01, "peak_allocated_gib": 0}

            def save(out, step, model, optimizer, current_state, key, torch):
                """Stub tensor writes while exercising cadence and provenance commits."""
                saves.append((step, current_state["phase"]))
                path = Path(out) / f"checkpoint-{step}"
                path.mkdir()
                (path / "COMPLETE.json").write_text(json.dumps({"step": step, "identity_key": key}))
                return path

            def validate(runtime, effective, rows, modules, out, step, key):
                """Record validation timing independently of checkpoint timing."""
                validations.append(step)
                return {"status": "complete"}

            runtime = SimpleNamespace(model=None, torch=SimpleNamespace(cuda=SimpleNamespace(
                          reset_peak_memory_stats=lambda: None)), close=lambda: None)
            patches = {
                "profile_gate": lambda *args: None,
                "find_checkpoint": lambda *args: (output / "checkpoint-4800", copy.deepcopy(state)),
                "reconcile_outputs": lambda *args: None,
                "runtime_config": lambda value: value,
                "optimizer_for": lambda *args: object(),
                "load_training_state": lambda *args: None,
                "stage_plan": lambda *args: {"total_steps": 6588},
                "stable_order": lambda rows, *args: rows,
                "train_window": window,
                "save_checkpoint": save,
                "full_validation": validate,
                "stopped": lambda *args: last_step[0] >= 5001,
                "log_event": lambda *args, **kwargs: None,
            }
            for name, replacement in patches.items():
                stack.enter_context(patch.object(train, name, replacement))
            stack.enter_context(patch.dict(sys.modules, {"runtime": SimpleNamespace(VestRuntime=lambda *a, **k: runtime)}))
            stack.enter_context(patch.object(train, "train_run", train.train_run))
            stack.enter_context(patch.object(checkpoint_cadence, "log_event", lambda *a, **k: None))
            checkpoint_cadence.install(train, "test-cadence")
            try:
                args = SimpleNamespace(output=output, accept_adaptation=True, resume=True, live_judge=False)
                train.train_run(args, config, identity, [None] * 13176, [], {}, {})
                self.assertEqual(saves, [(4900, "train"), (5000, "validation"), (5001, "train")])
                self.assertEqual(validations, [5000])
                self.assertEqual(config["save_steps"], 200)
                self.assertEqual(identity["config"], config)
                self.assertEqual(json.loads((output / "STATUS.json").read_text())["step"], 5001)
                self.assertTrue((output / "execution_extensions/checkpoints/checkpoint-4900.json").is_file())
                with self.assertRaises(ValueError):
                    train.train_run(args, {**config, "prompts_per_step": 4}, identity, [], [], {}, {})
            finally:
                del train._cadence_extension_key


if __name__ == "__main__":
    unittest.main(verbosity=2)
