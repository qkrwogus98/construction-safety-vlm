"""CPU-only failure/recovery tests using lightweight model/Torch substitutes."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import random
import tempfile
import unittest
from unittest import mock

MODULE = Path(__file__).resolve().parents[1] / "recovery.py"
SPEC = importlib.util.spec_from_file_location("vest_recovery_under_test", MODULE)
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


class FakeCuda:
    """Represent a CPU test environment without initializing any GPU."""

    @staticmethod
    def is_available():
        """CUDA is deliberately absent in these tests."""
        return False


class FakeTorch:
    """Persist arbitrary optimizer/RNG tuples using the same call signatures."""

    cuda = FakeCuda()
    rng = b"initial CPU RNG"

    @classmethod
    def get_rng_state(cls):
        """Return the deterministic fake CPU generator state."""
        return cls.rng

    @classmethod
    def set_rng_state(cls, value):
        """Restore the fake CPU generator state."""
        cls.rng = value

    @staticmethod
    def save(value, path):
        """Write a test-only pickle analogous to torch.save."""
        with Path(path).open("wb") as stream:
            pickle.dump(value, stream)

    @staticmethod
    def load(path, map_location=None, weights_only=None):
        """Load test bytes while verifying the intended trusted-state options."""
        if map_location != "cpu" or weights_only is not False:
            raise AssertionError("Unexpected loading options")
        with Path(path).open("rb") as stream:
            return pickle.load(stream)


class FakeModel:
    """Write a small adapter instead of loading a language model."""

    def save_pretrained(self, path, safe_serialization=True):
        """Emit realistic adapter filenames for checksum tests."""
        Path(path, "adapter_config.json").write_text('{"r":16}\n')
        Path(path, "adapter_model.safetensors").write_bytes(b"fake adapter weights")


class FakeOptimizer:
    """Track a small step/momentum state that must survive resume."""

    def __init__(self, step=2):
        """Initialize an observable state for restore checks."""
        self.state = dict(step=step, momentum=[0.25, -0.5])

    def state_dict(self):
        """Return all optimizer state, not just model weights."""
        return self.state

    def load_state_dict(self, value):
        """Replace local state with the recovered optimizer snapshot."""
        self.state = value


class RecoveryTests(unittest.TestCase):
    """Test failure modes that can corrupt a long-running model comparison."""

    def setUp(self):
        """Create a fully isolated run directory for each test."""
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name)
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()

    def tearDown(self):
        """Remove temporary artifacts and restore normal stdout."""
        self.stdout.__exit__(None, None, None)
        self.temporary.cleanup()

    def save(self, step=2):
        """Save a valid adapter/optimizer/RNG checkpoint for focused tests."""
        return recovery.save_checkpoint(self.output, step, FakeModel(), FakeOptimizer(step),
                    dict(next_sample=step * 2), "identity-A", FakeTorch)

    def test_stale_latest_and_interrupted_latest_are_recovered(self):
        """Published checkpoints remain recoverable if pointer publication fails."""
        first = self.save(2)
        original_atomic_json = recovery.atomic_json

        def fail_pointer(path, value):
            """Simulate power loss after checkpoint rename and before LATEST."""
            if Path(path).name == "LATEST.json":
                raise OSError("simulated interruption")
            return original_atomic_json(path, value)

        with mock.patch.object(recovery, "atomic_json", side_effect=fail_pointer):
            with self.assertRaises(OSError):
                self.save(4)
        self.assertEqual(json.loads((self.output / "LATEST.json").read_text())["step"], 2)
        recovered, state = recovery.find_checkpoint(self.output, "identity-A")
        self.assertEqual(recovered.name, "checkpoint-4")
        self.assertEqual(state["step"], 4)
        self.assertEqual(json.loads((self.output / "LATEST.json").read_text())["step"], 4)
        self.assertTrue(first.exists())

    def test_incomplete_staging_and_partial_public_dirs_are_ignored(self):
        """An interrupted save does not masquerade as the latest complete state."""
        valid = self.save()
        (self.output / ".checkpoint-9-interrupted").mkdir()
        (self.output / "checkpoint-8").mkdir()
        path, state = recovery.find_checkpoint(self.output, "identity-A")
        self.assertEqual(path, valid)
        self.assertEqual(state["step"], 2)

    def test_model_save_interruption_leaves_only_ignored_staging(self):
        """Failure while writing the adapter cannot publish a complete checkpoint."""
        valid = self.save(2)

        class InterruptedModel(FakeModel):
            """Fail after emitting one partial adapter file."""

            def save_pretrained(self, path, safe_serialization=True):
                """Simulate process interruption inside save_pretrained."""
                Path(path, "adapter_config.json").write_text("{}")
                raise OSError("simulated adapter save interruption")

        with self.assertRaises(OSError):
            recovery.save_checkpoint(self.output, 4, InterruptedModel(), FakeOptimizer(),
                    dict(next_sample=8), "identity-A", FakeTorch)
        self.assertFalse((self.output / "checkpoint-4").exists())
        self.assertTrue(list(self.output.glob(".checkpoint-4-*")))
        self.assertEqual(recovery.find_checkpoint(self.output, "identity-A")[0], valid)

    def test_corrupt_complete_checkpoint_cannot_silently_roll_back(self):
        """Hash mismatch in a newer published checkpoint aborts recovery."""
        self.save(2)
        latest = self.save(4)
        (latest / "adapter_model.safetensors").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            recovery.find_checkpoint(self.output, "identity-A")

    def test_malformed_complete_and_identity_mismatch_fail(self):
        """Configuration changes and malformed completion markers are explicit."""
        checkpoint = self.save()
        with self.assertRaisesRegex(ValueError, "different configuration"):
            recovery.find_checkpoint(self.output, "identity-B")
        (checkpoint / "COMPLETE.json").write_text("not JSON")
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint metadata"):
            recovery.find_checkpoint(self.output, "identity-A")

    def test_optimizer_python_numpy_and_torch_rng_restore(self):
        """Resume restores update state and future random draws, not only weights."""
        original_python_state = random.getstate()
        original_torch_state = FakeTorch.rng
        try:
            import numpy as np
        except ImportError:
            np = None
        original_numpy_state = None if np is None else np.random.get_state()
        try:
            random.seed(923)
            if np is not None:
                np.random.seed(924)
            FakeTorch.rng = b"saved torch RNG"
            checkpoint = self.save()
            expected = random.random()
            expected_numpy = None if np is None else float(np.random.random())
            random.seed(44)
            if np is not None:
                np.random.seed(45)
            FakeTorch.rng = b"different torch RNG"
            optimizer = FakeOptimizer(step=99)
            state = recovery.load_training_state(checkpoint, optimizer, FakeTorch)
            self.assertEqual(random.random(), expected)
            if np is not None:
                self.assertEqual(float(np.random.random()), expected_numpy)
            self.assertEqual(FakeTorch.rng, b"saved torch RNG")
            self.assertEqual(optimizer.state["step"], 2)
            self.assertEqual(state["next_sample"], 4)
        finally:
            random.setstate(original_python_state)
            FakeTorch.rng = original_torch_state
            if np is not None:
                np.random.set_state(original_numpy_state)

    def test_lock_contention_and_release(self):
        """A second writer is rejected and a later restart can reacquire the lock."""
        with recovery.RunLock(self.output):
            with self.assertRaisesRegex(RuntimeError, "run lock"):
                with recovery.RunLock(self.output):
                    self.fail("Second lock unexpectedly acquired")
        with recovery.RunLock(self.output):
            self.assertTrue((self.output / ".run.lock").exists())

    def test_resume_separates_future_steps_logs_and_validation(self):
        """Active results stop at the checkpoint while originals remain auditable."""
        for folder in ("steps", "validation"):
            (self.output / folder).mkdir()
            recovery.atomic_json(self.output / folder / "step-00000002.json", dict(step=2))
            recovery.atomic_json(self.output / folder / "step-00000003.json", dict(step=3))
        (self.output / "validation" / "step-00000004").mkdir()
        (self.output / "validation" / "step-00000004" / "records.json").write_text("[]")
        original_rows = [{"step": 1}, {"step": 2}, {"step": 3}, {"event": "metadata"}]
        (self.output / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in original_rows))
        recovery.log_event(self.output, "original_future_step", step=3)
        recovery.atomic_json(self.output / "REPORT.json", dict(step=3, success=True))
        archive = recovery.reconcile_outputs(self.output, 2)
        self.assertTrue((self.output / "steps" / "step-00000002.json").exists())
        self.assertFalse((self.output / "steps" / "step-00000003.json").exists())
        self.assertTrue((archive / "steps" / "step-00000003.json").exists())
        self.assertTrue((archive / "validation" / "step-00000004" / "records.json").exists())
        rows = [json.loads(x) for x in (self.output / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual(rows, [original_rows[0], original_rows[1], original_rows[3]])
        self.assertEqual(len((archive / "metrics.jsonl").read_text().splitlines()), 4)
        events = [json.loads(x) for x in (self.output / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[0]["event"], "original_future_step")
        self.assertEqual(events[-1]["event"], "resume_outputs_reconciled")
        self.assertTrue((archive / "REPORT.json").exists())

    def test_stop_request_is_consumed_once(self):
        """A safe-boundary stop is distinct from abruptly killing a process."""
        recovery.request_stop(self.output)
        self.assertTrue(recovery.stop_requested(self.output))
        self.assertTrue(recovery.consume_stop(self.output))
        self.assertFalse(recovery.consume_stop(self.output))

    def test_resume_archives_a_truncated_final_jsonl_row(self):
        """A crash during log append retains the bytes without blocking resume."""
        (self.output / "metrics.jsonl").write_text('{"step": 2}\n{"step": 3')
        archive = recovery.reconcile_outputs(self.output, 2)
        self.assertEqual((self.output / "metrics.jsonl").read_text(), '{"step": 2}\n')
        self.assertEqual((archive / "metrics.jsonl").read_text(), '{"step": 2}\n{"step": 3')
        manifest = json.loads((archive / "RESUME.json").read_text())
        self.assertEqual(manifest["rewritten"][0]["truncated_rows"], 1)

    def test_canonical_identity_is_order_independent(self):
        """Reordered config keys do not change an experiment's content identity."""
        self.assertEqual(recovery.canonical_hash({"b": 2, "a": 1}), recovery.canonical_hash({"a": 1, "b": 2}))

    def initial_restart(self):
        """Audit an exact initial-only identity with the trainer's checkpoint0 state."""
        identity = {"key": "identity-A", "config": {"stage": "sft"}}
        state = {"step": 0, "epoch": 0, "offset": 0, "stage": "sft", "mode": "train", "phase": "validation"}
        if not (self.output / "IDENTITY.json").exists():
            recovery.atomic_json(self.output / "IDENTITY.json", identity)
        return recovery.prepare_initial_restart(self.output, identity, state)

    def test_initial_staging_archive_is_auditable_across_repeated_failures(self):
        """Repeated pre-checkpoint0 failures retain each incomplete save separately."""
        first = self.output / ".checkpoint-0-first"
        first.mkdir()
        (first / "adapter_config.json").write_text("partial-one")
        archive = self.initial_restart()
        self.assertFalse(first.exists())
        self.assertEqual((archive / first.name / "adapter_config.json").read_text(), "partial-one")
        second = self.output / ".checkpoint-0-second"
        second.mkdir()
        (second / "adapter_config.json").write_text("partial-two")
        next_archive = self.initial_restart()
        self.assertNotEqual(archive, next_archive)
        self.assertEqual((next_archive / second.name / "adapter_config.json").read_text(), "partial-two")
        self.assertEqual(len(list((self.output / "initialization_history").iterdir())), 2)

    def test_partial_published_or_advanced_checkpoints_cannot_restart_initialization(self):
        """Only hidden initial staging is distinguishable from lost committed state."""
        for name in ("checkpoint-0", "checkpoint-1", ".checkpoint-1-partial", "LATEST.json", "pending", "validation", "steps", "final_adapter"):
            with self.subTest(name=name):
                path = self.output / name
                if name == "LATEST.json":
                    recovery.atomic_json(path, {"step": 0, "checkpoint": "checkpoint-0", "identity_key": "identity-A"})
                else:
                    path.mkdir()
                with self.assertRaisesRegex(ValueError, "existing run artifact"):
                    self.initial_restart()
                self.assertTrue(path.exists())
                if path.is_dir():
                    path.rmdir()
                else:
                    path.unlink()

    def test_no_checkpoint_with_started_validation_or_optimizer_events_is_rejected(self):
        """Even step0 validation proves checkpoint0 existed before it was lost."""
        for event, fields in (("checkpoint_saved", {"step": 0}), ("training_started", {"step": 0}),
                              ("validation_started", {"step": 0}), ("step_completed", {"step": 1}),
                              ("training_initializing", {"checkpoint_initialized": True}),
                              ("command_completed", {"mode": "train"}),
                              ("runtime_ready", {"optimizer_step": 1})):
            with self.subTest(event=event, fields=fields):
                recovery.atomic_json(self.output / "IDENTITY.json", {"key": "identity-A", "config": {"stage": "sft"}})
                (self.output / "events.jsonl").write_text(json.dumps({"event": event, **fields}) + "\n")
                with self.assertRaises(ValueError):
                    self.initial_restart()
        (self.output / "events.jsonl").write_text('{"event":"runtime_loading"')
        with self.assertRaisesRegex(ValueError, "malformed log"):
            self.initial_restart()

    def test_advanced_failed_or_ambiguous_status_is_rejected_without_checkpoint(self):
        """A missing checkpoint never converts interrupted training into an initial run."""
        statuses = [
            {"status": "failed", "last_completed_step": 0, "resume_from_verified_checkpoint": True},
            {"status": "failed", "identity_key": "identity-A", "failure_phase": "training", "checkpoint_initialized": False},
            {"status": "interrupted", "step": 0, "phase": "validation"},
            {"status": "complete", "step": 4},
            {"status": "failed", "identity_key": "identity-A", "failure_phase": "optimizer", "checkpoint_initialized": False, "step": 1},
        ]
        for status in statuses:
            with self.subTest(status=status):
                recovery.atomic_json(self.output / "STATUS.json", status)
                with self.assertRaisesRegex(ValueError, "cannot prove"):
                    self.initial_restart()

    def test_initial_staging_rejects_changed_identity_or_nonzero_progress(self):
        """A hidden name alone cannot bypass written identity/progress metadata."""
        staging = self.output / ".checkpoint-0-interrupted"
        staging.mkdir()
        valid_state = {"step": 0, "epoch": 0, "offset": 0, "stage": "sft", "mode": "train",
                       "phase": "validation", "identity_key": "identity-A"}
        for alteration in ({"identity_key": "identity-B"}, {"step": 1}, {"offset": 2}, {"phase": "train"}):
            with self.subTest(alteration=alteration):
                recovery.atomic_json(staging / "state.json", {**valid_state, **alteration})
                with self.assertRaisesRegex(ValueError, "different identity or training progress"):
                    self.initial_restart()
                self.assertTrue(staging.exists())

    def test_complete_initial_staging_hashes_are_verified_before_archiving(self):
        """A complete but unpublished checkpoint0 never conceals payload corruption."""
        state = {"step": 0, "epoch": 0, "offset": 0, "stage": "sft", "mode": "train", "phase": "validation"}
        checkpoint = recovery.save_checkpoint(self.output, 0, FakeModel(), FakeOptimizer(0), state, "identity-A", FakeTorch)
        staging = self.output / ".checkpoint-0-before-rename"
        checkpoint.rename(staging)
        # Remove publication evidence to model the actual before-rename boundary.
        (self.output / "LATEST.json").unlink()
        (self.output / "events.jsonl").unlink()
        original = (staging / "adapter_model.safetensors").read_bytes()
        (staging / "adapter_model.safetensors").write_bytes(b"damaged initial weights")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.initial_restart()
        self.assertTrue(staging.exists())
        (staging / "adapter_model.safetensors").write_bytes(original)
        archive = self.initial_restart()
        self.assertTrue((archive / staging.name / "COMPLETE.json").exists())

    def test_judge_cache_without_scoring_can_survive_initial_restart(self):
        """Judge setup does not prove an update, while any scored/requested item does."""
        cache = self.output / "judge_cache"
        cache.mkdir()
        (cache / ".lock").touch()
        recovery.atomic_json(cache / "IDENTITY.json", {"key": "judge-identity"})
        recovery.atomic_json(cache / "RETURNED_MODEL.json", {"model": "pinned-model"})
        (cache / "events.jsonl").write_text('{"event":"judge_cache_opened"}\n')
        self.assertIsNone(self.initial_restart())
        recovery.atomic_json(cache / "score-one.json", {"score": 1})
        with self.assertRaisesRegex(ValueError, "beyond initialization"):
            self.initial_restart()
        (cache / "score-one.json").unlink()
        (cache / "events.jsonl").write_text('{"event":"judge_request_started"}\n')
        with self.assertRaisesRegex(ValueError, "beyond initialization"):
            self.initial_restart()


if __name__ == "__main__":
    unittest.main()
