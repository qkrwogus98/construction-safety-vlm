"""CPU-only tests for trainer safety gates, initialization and resume exposure."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

try:
    # Preload an optional RNG dependency before temporary sys.modules patches.
    import numpy as _numpy
except ImportError:
    _numpy = None

DIRECTORY = Path(__file__).resolve().parents[1]
if str(DIRECTORY) not in sys.path:
    sys.path.insert(0, str(DIRECTORY))
SPEC = importlib.util.spec_from_file_location("vest_train_contract_under_test", DIRECTORY / "train.py")
train = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train)


class FakeCuda:
    """Provide CPU substitutes for memory statistics and RNG availability."""

    @staticmethod
    def is_available():
        """Do not claim that a CPU contract test exercised a GPU."""
        return False

    @staticmethod
    def reset_peak_memory_stats():
        """Accept the trainer's measurement boundary without touching CUDA."""
        return None


class FakeTorch:
    """Persist checkpoint state through the actual recovery utility's interface."""

    cuda = FakeCuda()

    @staticmethod
    def get_rng_state():
        """Return a small fake CPU generator state."""
        return b"CPU contract fixture"

    @staticmethod
    def set_rng_state(value):
        """Validate that the saved fixture state is being restored."""
        if value != b"CPU contract fixture":
            raise AssertionError("Incorrect restored RNG fixture")

    @staticmethod
    def save(value, path):
        """Write test-only optimizer/RNG pickle state."""
        with Path(path).open("wb") as stream:
            pickle.dump(value, stream)

    @staticmethod
    def load(path, map_location=None, weights_only=None):
        """Load local test state through the verified recovery call."""
        with Path(path).open("rb") as stream:
            return pickle.load(stream)


class FakeModel:
    """Expose a mutable adapter counter instead of allocating real model weights."""

    def __init__(self, initial_adapter=None):
        """Restore the tiny model counter when resuming an actual checkpoint."""
        self.updates = 0
        if initial_adapter is not None:
            path = Path(initial_adapter) / "adapter_model.safetensors"
            self.updates = int(path.read_text())

    def save_pretrained(self, path, safe_serialization=True):
        """Write names used by actual final-adapter/checkpoint publication."""
        Path(path, "adapter_config.json").write_text('{"r":16}')
        Path(path, "adapter_model.safetensors").write_text(str(self.updates))


class FakeOptimizer:
    """Retain an update counter so the real resume path restores state."""

    def __init__(self):
        """Initialize a fresh optimizer fixture."""
        self.updates = 0

    def state_dict(self):
        """Return all fixture optimizer state."""
        return {"updates": self.updates}

    def load_state_dict(self, state):
        """Restore the update counter from a verified checkpoint."""
        self.updates = state["updates"]

    def zero_grad(self, set_to_none=True):
        """Allow trainer failure cleanup without a tensor implementation."""
        return None


class FakeRuntime:
    """Exercise trainer orchestration while bypassing model/GPU construction."""

    instances = []

    def __init__(self, config, stage, initial_adapter=None, log=None):
        """Record actual initializer arguments and load a tiny adapter fixture."""
        self.config, self.stage = config, stage
        self.initial_adapter = initial_adapter
        self.model = FakeModel(initial_adapter)
        self.torch = FakeTorch
        self.closed = False
        self.instances.append(self)

    def close(self):
        """Record deterministic resource teardown."""
        self.closed = True


class TrainerContractTests(unittest.TestCase):
    """Verify contracts that affect long training without measuring GPU kernels."""

    def setUp(self):
        """Create isolated outputs, fake runtime module and valid resource reports."""
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name) / "train"
        self.output.mkdir()
        self.identity = {"key": "identity-A", "config": {"stage": "sft"}}
        self.device = {"name": "CPU test GPU fixture", "total_gib": 96.0, "memory_fraction": 0.35}
        self.profile = self.output.parent / "PROFILE.json"
        self.verification = self.output.parent / "RESUME_VERIFICATION.json"
        self.profile_value = {"status": "complete", "identity_key": "identity-A", "full_settings": True,
                              "sampled_tokens_repeat_exact": True, "actual_max_new_tokens": 1024,
                              "mock_judge": True, "stage": "grpo"}
        self.profile_value["device"] = self.device
        self.verification_value = {"status": "passed", "identity_key": "identity-A", "full_settings": True,
                                   "adapter_bytes_exact": True, "sampled_token_ids_exact": True,
                                   "loss_exact": True, "fixed_reference_unchanged": True}
        self.verification_value["device"] = self.device
        self.write_profiles()
        self.args = types.SimpleNamespace(output=self.output, accept_adaptation=True, resume=False,
                    profile=self.profile, resume_verification=self.verification, live_judge=False,
                    judge_profile=None, profile_initial_adapter=None, smoke_token_cap=None)
        self.config = {"stage": "sft", "seed": 17, "epochs": 1, "prompts_per_step": 2,
                       "max_steps": None, "max_context_tokens": 4096, "max_new_tokens": 1024,
                       "num_generations": 4, "eval_steps": 100, "save_steps": 1,
                       "warmup_recipe": "source_short_v1", "model_revision": "model-revision"}
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.fake_module = types.ModuleType("runtime")
        self.fake_module.VestRuntime = FakeRuntime
        FakeRuntime.instances = []

    def tearDown(self):
        """Release temporary files/stdout even if a contract assertion fails."""
        self.stdout.__exit__(None, None, None)
        self.temporary.cleanup()

    def write_profiles(self):
        """Write concrete probe reports for the gate under test."""
        self.profile.write_text(json.dumps(self.profile_value))
        self.verification.write_text(json.dumps(self.verification_value))

    def test_import_preflight_dependencies_do_not_import_gpu_libraries(self):
        """Importing the entrypoint must succeed even when ML imports are blocked."""
        program = """
import importlib.abc, importlib.util, sys
from pathlib import Path
class BlockML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'peft'}:
            raise RuntimeError('Unexpected model/GPU import: ' + fullname)
sys.meta_path.insert(0, BlockML())
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location('cpu_preflight_import', Path(sys.argv[1]) / 'train.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert callable(module.build_identity)
print('CPU_ENTRYPOINT_IMPORT_OK')
"""
        result = subprocess.run([sys.executable, "-c", program, str(DIRECTORY)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CPU_ENTRYPOINT_IMPORT_OK", result.stdout)

    def test_short_or_different_identity_profiles_are_rejected(self):
        """A 64-token probe or another configuration cannot authorize production."""
        for altered in ({"full_settings": False, "actual_max_new_tokens": 64}, {"identity_key": "different-run"}):
            with self.subTest(altered=altered):
                self.profile.write_text(json.dumps({**self.profile_value, **altered}))
                with self.assertRaisesRegex(ValueError, "production settings"):
                    train.profile_gate(self.args, self.identity, self.device)

    def test_other_gpu_hardware_cannot_authorize_training(self):
        """A profile cannot authorize a smaller/different GPU or allocator cap."""
        for alteration in ({"name": "different GPU"}, {"total_gib": 48.0}, {"memory_fraction": 0.5}):
            with self.subTest(alteration=alteration):
                with self.assertRaisesRegex(ValueError, "GPU hardware"):
                    train.profile_gate(self.args, self.identity, {**self.device, **alteration})
        with self.assertRaisesRegex(ValueError, "snapshot"):
            train.profile_gate(self.args, self.identity, {})

    def test_mock_resource_profile_does_not_authorize_mock_training(self):
        """Synthetic resource probes may pass, but GRPO updates require a live judge."""
        self.identity["config"]["stage"] = "grpo"
        self.args.judge_profile = self.output.parent / "JUDGE_PROFILE.json"
        self.args.judge_profile.write_text(json.dumps({"status": "complete", "identity_key": "identity-A",
                                                      "live_api_measured": True, "rubric_status": "passed"}))
        train.profile_gate(self.args, self.identity, self.device)
        config = {**self.config, "stage": "grpo"}
        with mock.patch.dict(sys.modules, {"runtime": self.fake_module}):
            with self.assertRaisesRegex(ValueError, "live-judge"):
                train.train_run(self.args, config, self.identity, [], [], {}, self.device)
        self.assertFalse(FakeRuntime.instances)

    def test_grpo_without_api_profile_is_rejected_before_runtime_loading(self):
        """Passing --live-judge alone cannot skip API latency/schema validation."""
        self.args.live_judge = True
        self.identity["config"]["stage"] = "grpo"
        config = {**self.config, "stage": "grpo", "initial_adapter_path": "/prepared/vest-sft",
                  "reference_adapter_path": "/prepared/vest-sft", "judge_config": str(self.output.parent / "judge.json")}
        Path(config["judge_config"]).write_text("{}")
        with mock.patch.dict(sys.modules, {"runtime": self.fake_module}):
            with self.assertRaisesRegex(ValueError, "judge|API|api"):
                train.train_run(self.args, config, self.identity, [], [], {}, self.device)
        self.assertFalse(FakeRuntime.instances)

    def test_grpo_probes_use_the_configured_sft_initializer(self):
        """Normal resource/replay tests start from the same SFT policy as training."""
        config = {**self.config, "stage": "grpo", "initial_adapter_path": "/prepared/vest-sft",
                  "reference_adapter_path": "/prepared/vest-sft"}
        captured = []

        class ConstructorReached(Exception):
            """Stop before even creating the fake model at the constructor boundary."""

        def capture_runtime(actual, stage, initial_adapter=None, log=None):
            """Inspect initialization arguments without executing any GPU operation."""
            captured.append((actual, stage, initial_adapter))
            raise ConstructorReached()

        module = types.ModuleType("runtime")
        module.VestRuntime = capture_runtime
        for function in (train.profile_run, train.verify_resume_run):
            with self.subTest(function=function.__name__):
                with mock.patch.dict(sys.modules, {"runtime": module}):
                    with self.assertRaises(ConstructorReached):
                        function(self.args, config, self.identity, [], {}, {})
                self.assertEqual(str(captured[-1][2]), config["initial_adapter_path"])
                self.assertEqual(captured[-1][0]["reference_adapter"], config["reference_adapter_path"])

    def _fake_window(self, seen):
        """Return an update fixture recording each actual image exposure."""
        def window(runtime, rows, config, optimizer, step, modules, judge=None, output=None, identity_key=None):
            """Update tiny model/optimizer counters and record the partial batch size."""
            seen.append([row["id"] for row in rows])
            runtime.model.updates += 1
            optimizer.updates += 1
            return {"step": step, "loss": 0.25, "gradient_norm": 0.1, "seconds": 0.01,
                    "peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0,
                    "images": len(rows), "records": [{"id": row["id"]} for row in rows]}
        return window

    def _fake_validation(self, runtime, config, rows, modules, output, step, identity_key):
        """Write a tiny completion artifact while preserving the real checkpoint flow."""
        value = {"status": "complete", "count": 1647, "macro_f1": 0.8, "step": step}
        train.atomic_json(output / "validation" / f"step-{step:08d}" / "REPORT.json", value)
        return value

    def _training_patches(self, seen, stop):
        """Replace GPU/evaluation work while retaining real recovery and epoch logic."""
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.dict(sys.modules, {"runtime": self.fake_module}))
        stack.enter_context(mock.patch.object(train, "profile_gate", return_value=None))
        stack.enter_context(mock.patch.object(train, "optimizer_for", side_effect=lambda runtime, config: FakeOptimizer()))
        stack.enter_context(mock.patch.object(train, "train_window", side_effect=self._fake_window(seen)))
        stack.enter_context(mock.patch.object(train, "full_validation", side_effect=self._fake_validation))
        stack.enter_context(mock.patch.object(train, "stopped", side_effect=stop))
        return stack

    def test_one_epoch_exposure_partial_batch_and_immutable_final_checkpoint(self):
        """Five rows at batch two produce three updates and only one final save."""
        seen = []
        rows = [{"id": f"image-{index}"} for index in range(5)]
        with self._training_patches(seen, lambda output: False):
            with mock.patch.object(train, "save_checkpoint", wraps=train.save_checkpoint) as saved:
                train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertEqual([len(batch) for batch in seen], [2, 2, 1])
        self.assertEqual(set(sum(seen, [])), {row["id"] for row in rows})
        self.assertEqual([call.args[1] for call in saved.call_args_list], [0, 1, 2, 3])
        checkpoint, state = train.find_checkpoint(self.output, self.identity["key"])
        self.assertEqual((state["step"], state["epoch"], state["offset"]), (3, 1, 0))
        self.assertEqual(state["phase"], "validation")
        self.assertEqual(json.loads((self.output / "STATUS.json").read_text())["status"], "complete")
        self.assertTrue((self.output / "final_adapter" / "adapter_model.safetensors").exists())
        self.assertTrue(all(runtime.closed for runtime in FakeRuntime.instances))

    def test_interruption_resumes_exact_next_batch_without_duplicate_exposure(self):
        """Resume restores offset/optimizer and continues the remaining first epoch."""
        seen = []
        rows = [{"id": f"image-{index}"} for index in range(5)]
        with self._training_patches(seen, lambda output: len(seen) >= 1):
            train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        _, interrupted = train.find_checkpoint(self.output, self.identity["key"])
        self.assertEqual((interrupted["step"], interrupted["offset"]), (1, 2))
        self.args.resume = True
        with self._training_patches(seen, lambda output: False):
            train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertEqual([len(batch) for batch in seen], [2, 2, 1])
        self.assertEqual(len(sum(seen, [])), 5)
        self.assertEqual(len(set(sum(seen, []))), 5)
        _, final = train.find_checkpoint(self.output, self.identity["key"])
        self.assertEqual((final["step"], final["epoch"], final["offset"]), (3, 1, 0))
        self.assertEqual(FakeRuntime.instances[-1].model.updates, 3)

    def test_constructor_failure_records_initial_status_and_resumes_same_initializer(self):
        """A runtime load failure is logged locally and --resume recreates checkpoint0."""
        seen = []
        rows = [{"id": "image-0"}, {"id": "image-1"}]
        with self._training_patches(seen, lambda output: False):
            with mock.patch.object(self.fake_module, "VestRuntime", side_effect=OSError("model load failed")):
                with self.assertRaisesRegex(OSError, "model load failed"):
                    train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        failed = json.loads((self.output / "STATUS.json").read_text())
        self.assertEqual(failed["failure_phase"], "runtime")
        self.assertFalse(failed["checkpoint_initialized"])
        self.assertFalse(failed["resume_from_verified_checkpoint"])
        self.assertNotIn("last_completed_step", failed)
        self.assertFalse(FakeRuntime.instances)
        with self.assertRaises(FileNotFoundError):
            train.find_checkpoint(self.output, self.identity["key"])
        self.args.resume = True
        with self._training_patches(seen, lambda output: False):
            train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertIsNone(FakeRuntime.instances[-1].initial_adapter)
        self.assertEqual(FakeRuntime.instances[-1].model.updates, 1)
        self.assertEqual((self.output / "checkpoint-0" / "adapter_model.safetensors").read_text(), "0")
        events = [json.loads(line) for line in (self.output / "events.jsonl").read_text().splitlines()]
        self.assertIn("training_failed", [event["event"] for event in events])
        self.assertIn("initial_restart_recovered", [event["event"] for event in events])

    def test_optimizer_failure_closes_runtime_then_resumes_initial_policy(self):
        """Optimizer construction failure closes its runtime without saving weights."""
        seen = []
        rows = [{"id": "image-0"}, {"id": "image-1"}]
        with self._training_patches(seen, lambda output: False):
            with mock.patch.object(train, "optimizer_for", side_effect=RuntimeError("optimizer allocation failed")):
                with self.assertRaisesRegex(RuntimeError, "optimizer allocation failed"):
                    train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertTrue(FakeRuntime.instances[-1].closed)
        failed = json.loads((self.output / "STATUS.json").read_text())
        self.assertEqual(failed["failure_phase"], "optimizer")
        self.assertFalse(failed["checkpoint_initialized"])
        self.args.resume = True
        with self._training_patches(seen, lambda output: False):
            train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertEqual(seen, [[row["id"] for row in train.stable_order(rows, self.config["seed"], 0)]])
        self.assertTrue(all(runtime.closed for runtime in FakeRuntime.instances))

    def test_cleanup_failure_retains_the_original_initialization_error(self):
        """A failed close is logged without hiding the optimizer's root failure."""
        with self._training_patches([], lambda output: False):
            with mock.patch.object(train, "optimizer_for", side_effect=RuntimeError("original optimizer failure")), \
                    mock.patch.object(FakeRuntime, "close", side_effect=OSError("cleanup failed")):
                with self.assertRaisesRegex(RuntimeError, "original optimizer failure"):
                    train.train_run(self.args, self.config, self.identity, [{"id": "image-0"}], [], {}, {})
        events = [json.loads(line) for line in (self.output / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["event"], "training_cleanup_failed")

    def test_legacy_identity_only_failure_resumes_but_nonresume_stays_rejected(self):
        """Existing constructor failures need explicit resume and identical identity."""
        train.atomic_json(self.output / "IDENTITY.json", self.identity)
        train.log_event(self.output, "runtime_loading", stage="sft")
        train.log_event(self.output, "command_failed", mode="train", error_type="OSError")
        rows = [{"id": "image-0"}]
        with self._training_patches([], lambda output: False):
            with self.assertRaisesRegex(ValueError, "--resume"):
                train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
            self.args.resume = True
            with self.assertRaisesRegex(ValueError, "unchanged run identity"):
                train.train_run(self.args, self.config, {**self.identity, "key": "identity-B"}, rows, [], {}, {})
            self.assertFalse(FakeRuntime.instances)
            train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertEqual(FakeRuntime.instances[-1].model.updates, 1)

    def test_initial_save_failure_archives_staging_before_creating_checkpoint0(self):
        """Partial checkpoint0 adapter bytes survive in history and are never loaded."""
        rows = [{"id": "image-0"}]

        def fail_save(model, path, safe_serialization=True):
            """Interrupt the first adapter save after writing a diagnostic fragment."""
            Path(path, "adapter_config.json").write_text("partial initial adapter")
            raise OSError("initial adapter save failed")

        with self._training_patches([], lambda output: False):
            with mock.patch.object(FakeModel, "save_pretrained", side_effect=fail_save, autospec=True):
                with self.assertRaisesRegex(OSError, "initial adapter save failed"):
                    train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertEqual(json.loads((self.output / "STATUS.json").read_text())["failure_phase"], "checkpoint0")
        partial = next(self.output.glob(".checkpoint-0-*"))
        self.args.resume = True
        with self._training_patches([], lambda output: False):
            train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertFalse(partial.exists())
        archived = next((self.output / "initialization_history").glob("initial-restart-*/.checkpoint-0-*/adapter_config.json"))
        self.assertEqual(archived.read_text(), "partial initial adapter")
        self.assertIsNone(FakeRuntime.instances[-1].initial_adapter)

    def test_corrupt_checkpoint0_does_not_restart_initialization(self):
        """Missing/corrupt committed state cannot silently turn into fresh training."""
        train.atomic_json(self.output / "IDENTITY.json", self.identity)
        state = {"step": 0, "epoch": 0, "offset": 0, "stage": "sft", "mode": "train", "phase": "validation"}
        checkpoint = train.save_checkpoint(self.output, 0, FakeModel(), FakeOptimizer(), state, self.identity["key"], FakeTorch)
        (checkpoint / "adapter_model.safetensors").write_text("damaged")
        self.args.resume = True
        with self._training_patches([], lambda output: False):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                train.train_run(self.args, self.config, self.identity, [{"id": "image-0"}], [], {}, {})
        self.assertFalse(FakeRuntime.instances)
        self.assertEqual((checkpoint / "adapter_model.safetensors").read_text(), "damaged")

    def test_step0_validation_checkpoint_uses_existing_resume_path(self):
        """Interrupting initial validation retains checkpoint0 and its saved samples."""
        seen = []
        rows = [{"id": "image-0"}]
        sample = self.output / "validation" / "step-00000000" / "samples" / "validation-0.json"

        def interrupt_validation(runtime, config, validation_rows, modules, output, step, identity_key):
            """Persist a first image as real validation does before cooperative stop."""
            train.atomic_json(sample, {"id": "validation-0", "identity_key": identity_key, "text": "saved"})
            return None

        with self._training_patches(seen, lambda output: False):
            with mock.patch.object(train, "full_validation", side_effect=interrupt_validation):
                train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        before = sample.read_bytes()
        self.assertEqual(train.find_checkpoint(self.output, self.identity["key"])[1]["phase"], "validation")
        self.args.resume = True
        with self._training_patches(seen, lambda output: False):
            with mock.patch.object(train, "prepare_initial_restart", side_effect=AssertionError("Initial restart used for valid checkpoint")):
                train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertEqual(sample.read_bytes(), before)
        self.assertEqual(FakeRuntime.instances[-1].initial_adapter, self.output / "checkpoint-0")

    def test_pending_transaction_remains_available_when_resuming_checkpoint0(self):
        """An update failure with checkpoint0 resumes through its existing pending file."""
        seen = []
        rows = [{"id": "image-0"}]
        pending = self.output / "pending" / "step-00000001" / "image-0.json"
        created = []
        normal_window = self._fake_window(seen)

        def pending_window(runtime, batch, config, optimizer, step, modules, judge=None, output=None, identity_key=None):
            """Commit a tiny transaction on the first try and consume it on retry."""
            if not pending.exists():
                train.atomic_json(pending, {"identity_key": identity_key, "text": "stored rollout"})
                created.append(step)
                raise RuntimeError("judge transaction interrupted")
            self.assertEqual(json.loads(pending.read_text()), {"identity_key": identity_key, "text": "stored rollout"})
            return normal_window(runtime, batch, config, optimizer, step, modules, judge, output, identity_key)

        with self._training_patches(seen, lambda output: False):
            with mock.patch.object(train, "train_window", side_effect=pending_window):
                with self.assertRaisesRegex(RuntimeError, "judge transaction interrupted"):
                    train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        before = pending.read_bytes()
        self.args.resume = True
        with self._training_patches(seen, lambda output: False):
            with mock.patch.object(train, "train_window", side_effect=pending_window), \
                    mock.patch.object(train, "prepare_initial_restart", side_effect=AssertionError("Existing pending transaction was reset")):
                train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertEqual(created, [1])
        self.assertEqual(pending.read_bytes(), before)
        self.assertEqual(FakeRuntime.instances[-1].model.updates, 1)

    def test_failed_update_never_publishes_damaged_model_or_optimizer(self):
        """A failure rolls back to the prior verified boundary rather than saving NaNs."""
        seen = []
        rows = [{"id": f"image-{index}"} for index in range(5)]
        normal_window = self._fake_window(seen)

        def fail_second(runtime, batch, config, optimizer, step, modules, judge=None, output=None, identity_key=None):
            """Simulate damaged in-memory tensors after the first persisted update."""
            if step == 2:
                runtime.model.updates = 99
                optimizer.updates = 99
                raise FloatingPointError("simulated nonfinite update")
            return normal_window(runtime, batch, config, optimizer, step, modules, judge, output, identity_key)

        with self._training_patches(seen, lambda output: False):
            with mock.patch.object(train, "train_window", side_effect=fail_second):
                with self.assertRaises(FloatingPointError):
                    train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        checkpoint, state = train.find_checkpoint(self.output, self.identity["key"])
        self.assertEqual(state["step"], 1)
        self.assertEqual((checkpoint / "adapter_model.safetensors").read_text(), "1")
        self.assertFalse((self.output / "checkpoint-2").exists())
        failed = json.loads((self.output / "STATUS.json").read_text())
        self.assertEqual(failed["status"], "failed")
        self.args.resume = True
        with self._training_patches(seen, lambda output: False):
            train.train_run(self.args, self.config, self.identity, rows, [], {}, {})
        self.assertEqual(FakeRuntime.instances[-1].model.updates, 3)
        self.assertEqual([len(batch) for batch in seen], [2, 2, 1])


if __name__ == "__main__":
    unittest.main()
