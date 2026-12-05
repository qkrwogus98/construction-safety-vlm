"""CPU-only contracts for bounded train coordinate diagnostics and command effects."""
from contextlib import contextmanager, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vest_coordinate_diagnostic_test_module", ROOT / "tools" / "check_coordinate_rollouts.py")
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)
MODULES = diagnostic.load_preparation({"preparation_code_dir": str(ROOT / "preparation")})


def candidate_rows():
    """Create 100 unique train scenarios with three images per scenario."""
    rows = []
    for assessment, prefix in (("normal", "Y"), ("abnormal", "N")):
        for scenario in range(1, 51):
            for image in range(3):
                identifier = f"opaque-{prefix}-{scenario:02d}-{image}"
                rows.append({"id": identifier, "image": f"/source/{identifier}.jpg", "prompt": "fixed approved prompt",
                             "image_sha256": "a" * 64, "width": 640, "height": 480,
                             "image_orientation_policy": "stored_pixels_no_exif", "exif_orientation": 1,
                             "answer": "must never reach sampling",
                             "reference": {"split": "train", "scenario": f"{prefix}-{scenario:02d}",
                                           "assessment": assessment, "source_situation": "audit only"}})
    return rows


def answer(box=""):
    """Make a complete parser response with optional evidence coordinates."""
    return f"<think>Visible scene. {box}</think><reflect>Review.</reflect><answer>Hazard Name: hazard; Existence: Exist.</answer>"


class FakeIds(list):
    """Provide native completion serialization without importing Torch or CUDA."""

    def tolist(self):
        """Return an independent plain integer vector."""
        return list(self)


class FakeTorch:
    """Observe inference scopes and peak resets while keeping every operation on CPU."""

    def __init__(self):
        """Build a fake CUDA measurement interface without accessing a GPU."""
        self.inference_active = False
        self.resets = 0
        self.cuda = types.SimpleNamespace(is_initialized=lambda: False, synchronize=lambda: None,
            reset_peak_memory_stats=self.reset, max_memory_allocated=lambda: 2**30,
            max_memory_reserved=lambda: 2 * 2**30)

    def reset(self):
        """Count load and inference peak resets."""
        self.resets += 1

    @contextmanager
    def inference_mode(self):
        """Track that native generation occurs under an explicit inference scope."""
        self.inference_active = True
        try:
            yield
        finally:
            self.inference_active = False


class FakeRuntime:
    """Return four deterministic parser fixtures, recording only permitted inputs."""

    def __init__(self):
        """Initialize text/IDs mappings and a fake resource ownership counter."""
        self.torch, self.sample_calls, self.closed = FakeTorch(), [], 0
        self.texts = [answer('{"bbox_2d": [10,20,40,80]}'), answer(),
                      answer('{"bbox_2d": [40,20,10,80]}'), answer()]
        self.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
            decode=lambda ids, skip_special_tokens: self.texts[list(ids)[0] - 10]))

    def sample(self, row, seed, count):
        """Reject annotation leakage and record every explicit native G4 request."""
        if set(row) != diagnostic.POLICY_FIELDS or not self.torch.inference_active or count != 4:
            raise AssertionError("Sampling requires policy-only inputs and native G4 inference")
        self.sample_calls.append({"row": row, "seed": seed, "count": count})
        return [{"ids": FakeIds([index + 10, 2]), "text": text, "tokens": 2,
                 "terminated": True, "hit_token_budget": False, "seed": seed, "candidate_index": index}
                for index, text in enumerate(self.texts)]

    def close(self):
        """Record resource release without model/GPU operations."""
        self.closed += 1


class CoordinateSelectionTests(unittest.TestCase):
    """Verify deterministic balancing/diversity and rejection of unsafe candidates."""

    def test_balanced_unique_scenarios_and_order_independence(self):
        """Thirty-two images cover 32 scenarios with 16 images in each label class."""
        rows = candidate_rows()
        selected = diagnostic.choose_rows(rows, 32, 17)
        self.assertEqual(selected, diagnostic.choose_rows(list(reversed(rows)), 32, 17))
        self.assertEqual(len({row["id"] for row in selected}), 32)
        self.assertEqual(len({row["reference"]["scenario"] for row in selected}), 32)
        self.assertEqual(sum(row["reference"]["assessment"] == "normal" for row in selected), 16)
        self.assertNotEqual([row["id"] for row in selected], [row["id"] for row in diagnostic.choose_rows(rows, 32, 18)])

    def test_rejects_any_held_out_or_duplicate_id(self):
        """Even an unselected validation/test record cannot enter the candidate pool."""
        for split in ("validation", "test"):
            rows = candidate_rows()
            rows[-1]["reference"]["split"] = split
            with self.assertRaisesRegex(ValueError, "train only"):
                diagnostic.choose_rows(rows)
        rows = candidate_rows()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            diagnostic.choose_rows(rows + [rows[0]])

    def test_rejects_invalid_counts_or_insufficient_unique_scenarios(self):
        """The bounded command cannot silently unbalance or reuse a scenario."""
        for count in (0, 1, 3, 101, 102, True):
            with self.assertRaises(ValueError):
                diagnostic.choose_rows(candidate_rows(), count)
        rows = [row for row in candidate_rows() if row["reference"]["scenario"].endswith("01")]
        with self.assertRaisesRegex(ValueError, "balanced quotas"):
            diagnostic.choose_rows(rows, 4)

    def test_policy_projection_excludes_source_scenario_and_target(self):
        """Source metadata is audit information and cannot be text for the policy."""
        payload = diagnostic.policy_input(candidate_rows()[0])
        self.assertEqual(set(payload), diagnostic.POLICY_FIELDS)
        for field in ("reference", "answer", "scenario", "assessment", "source_situation"):
            self.assertNotIn(field, payload)


class CoordinateRuleTests(unittest.TestCase):
    """Measure only available rule signals without semantic/total-score fabrication."""

    def records(self, texts):
        """Build a native four-response group with exact token metadata."""
        row, seed = candidate_rows()[0], 7
        samples = [{"ids": FakeIds([10 + index, 2]), "text": text, "tokens": 2,
                    "terminated": True, "hit_token_budget": False, "seed": seed, "candidate_index": index}
                   for index, text in enumerate(texts)]
        records = [diagnostic.candidate_diagnostic(sample, row, seed, index, MODULES, {"max_new_tokens": 1024})
                   for index, sample in enumerate(samples)]
        return row, records

    def test_population_rule_variance_and_unavailable_total_advantages(self):
        """One coordinate-positive candidate yields variance 3/16 in four responses."""
        row, records = self.records([answer('{"bbox_2d": [10,20,40,80]}'), answer(), answer(), answer()])
        group = diagnostic.group_diagnostic(row, records)
        self.assertEqual(group["rule_components"]["coordinate"]["variance"], 3 / 16)
        self.assertEqual(group["rule_components"]["format"]["variance"], 0)
        self.assertEqual(group["total_advantages"], "N/A")
        self.assertEqual(group["semantic_variance"], "N/A")
        for record in records:
            self.assertEqual(record["semantic_rewards"], "N/A")
            self.assertEqual(record["total_reward"], "N/A")
            self.assertEqual(record["total_advantage"], "N/A")
            self.assertEqual(record["generated_ids_sha256"], diagnostic.canonical_hash(record["generated_ids"]))
        totals = diagnostic.summary(records, [group])
        self.assertEqual(totals["coordinate_positive_rate"], 0.25)
        self.assertEqual(totals["nonzero_variance_groups"], {"coordinate": 1, "format": 0})

    def test_all_no_box_is_distinct_from_zero_coordinate_reward(self):
        """Fractional boxes remain parsed boxes even when integer reward is zero."""
        row, records = self.records([answer()] * 4)
        no_box = diagnostic.group_diagnostic(row, records)
        self.assertTrue(no_box["all_candidates_no_box"])
        row, records = self.records([answer('{"bbox_2d": [10.5,20,40,80]}')] * 4)
        fractional = diagnostic.group_diagnostic(row, records)
        self.assertFalse(fractional["all_candidates_no_box"])
        self.assertTrue(fractional["all_candidates_coordinate_reward_zero"])

    def test_refuses_native_token_count_mismatch(self):
        """Token provenance errors cannot be hidden behind correctly formatted text."""
        sample = {"ids": FakeIds([10, 2]), "text": answer(), "tokens": 3,
                  "terminated": True, "hit_token_budget": False, "seed": 7, "candidate_index": 0}
        with self.assertRaisesRegex(ValueError, "mismatch"):
            diagnostic.candidate_diagnostic(sample, candidate_rows()[0], 7, 0, MODULES, {"max_new_tokens": 1024})


class CoordinateCommandTests(unittest.TestCase):
    """Exercise the full file/report path using CPU fixtures and prohibited-effect spies."""

    def fixture(self, root):
        """Create small immutable local inputs accepted by the mocked data contract."""
        for name in ("prepared", "original", "model", "adapter", "production"):
            (root / name).mkdir()
        (root / "model" / "config.json").write_text("{}")
        (root / "adapter" / "adapter_config.json").write_text("{}")
        (root / "adapter" / "adapter_model.safetensors").write_bytes(b"fixed CPU adapter fixture")
        (root / "SFT_PROVENANCE.json").write_text('{"status":"complete"}')
        config = {"stage": "grpo", "seed": 17, "num_generations": 4, "max_new_tokens": 1024,
                  "sampling_seed_scheme": "candidate_prompt_v1", "temperature": 1.0, "top_p": 1.0, "top_k": 0,
                  "max_context_tokens": 8192, "min_pixels": 65536, "max_pixels": 1048576,
                  "prepared_data_dir": str(root / "prepared"), "original_dataset_dir": str(root / "original"),
                  "preparation_code_dir": str(ROOT / "preparation"), "model_path": str(root / "model"),
                  "initial_adapter_path": str(root / "adapter"), "reference_adapter_path": str(root / "adapter"),
                  "initial_adapter_provenance": str(root / "SFT_PROVENANCE.json"), "output_dir": str(root / "production")}
        path = root / "config.json"
        path.write_text(json.dumps(config))
        identity = {"key": "b" * 64, "model_files": {"config.json": diagnostic.file_sha256(root / "model" / "config.json")}}
        weights = {"base": {"sha256": "c" * 64, "parameters": 16},
                   "adapter": {"sha256": "d" * 64, "parameters": 4}}
        return path, config, identity, weights

    def invoke(self, root, name="diagnostic", changed_weights=False, sampler_failure=False):
        """Run the real command with CPU sampling and traps on API/optimizer/process calls."""
        path, config, identity, weights = self.fixture(root)
        runtime = FakeRuntime()
        if sampler_failure:
            runtime.sample = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("CPU injected failure"))
        other = {**weights, "base": {"sha256": "e" * 64, "parameters": 16}} if changed_weights else weights
        before = path.read_bytes()
        with patch.object(diagnostic, "read_config", return_value=config) as read, \
             patch.object(diagnostic, "load_rows", return_value=candidate_rows()) as rows, \
             patch.object(diagnostic, "verified_sft_initializer", return_value={"status": "complete"}), \
             patch.object(diagnostic, "build_identity", return_value=identity), \
             patch.object(diagnostic, "load_preparation", return_value=MODULES), \
             patch.object(diagnostic, "gpu_guard", return_value={"visible_device": "1"}), \
             patch.object(diagnostic, "make_runtime", return_value=runtime) as make, \
             patch.object(diagnostic, "weight_fingerprints", side_effect=[weights, other]), \
             patch.dict(sys.modules, {"torch": runtime.torch}), \
             patch("train.optimizer_for", side_effect=AssertionError("No optimizer allowed")) as optimizer, \
             patch("legacy.ProfileJudge", side_effect=AssertionError("No synthetic judge allowed")) as judge, \
             patch("socket.create_connection", side_effect=AssertionError("No external network allowed")) as network, \
             patch("subprocess.run", side_effect=AssertionError("No subprocess allowed")) as process, \
             redirect_stdout(io.StringIO()):
            try:
                report = diagnostic.run(path, root / name, 4, "1")
            finally:
                optimizer.assert_not_called()
                judge.assert_not_called()
                network.assert_not_called()
                process.assert_not_called()
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(runtime.closed, 1)
            read.assert_called_once_with(path.resolve(), stage="grpo")
            rows.assert_called_once_with(config, "train")
            make.assert_called_once_with(config, (root / name).resolve())
        return report, runtime, root / name

    def test_command_loads_once_has_no_optimizer_network_or_heldout_outputs(self):
        """A full CPU fixture produces auditable G4 rules and releases its single runtime."""
        with tempfile.TemporaryDirectory() as folder:
            report, runtime, output = self.invoke(Path(folder))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["actual_api_calls"], 0)
            self.assertEqual(report["optimizer_updates"], 0)
            self.assertFalse(report["model_selection_performed"])
            self.assertEqual(report["validation_test_predictions_created"], 0)
            self.assertEqual(runtime.torch.resets, 2)
            self.assertEqual(len(runtime.sample_calls), 4)
            self.assertTrue(report["fixed_base_and_adapter_tensors_unchanged"])
            self.assertEqual(report["weights_before"], report["weights_after"])
            records = [json.loads(line) for line in (output / "responses.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 16)
            self.assertEqual(len({record["candidate_id"] for record in records}), 16)
            self.assertEqual(report["summary"]["coordinate_positive_rate"], 0.25)
            self.assertEqual(report["summary"]["total_advantages"], "N/A")
            self.assertEqual(report["summary"]["nonzero_variance_groups"], {"coordinate": 4, "format": 0})
            selection = json.loads((output / "SELECTION.json").read_text())
            self.assertEqual(selection.pop("canonical_sha256"), diagnostic.canonical_hash(selection))
            self.assertFalse(selection["source_scenario_is_policy_input"])
            for call in runtime.sample_calls:
                self.assertEqual(call["seed"], diagnostic.candidate_seed(17, 0, call["row"]["id"]))
            self.assertEqual(json.loads((output / "STATUS.json").read_text())["status"], "complete")
            events = [json.loads(line)["event"] for line in (output / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events[0], "coordinate_diagnostic_started")
            self.assertEqual(events.count("coordinate_group_completed"), 4)
            self.assertIn("coordinate_diagnostic_completed", events)
            self.assertFalse((output / "validation").exists())
            self.assertFalse((output / "test").exists())

    def test_changed_weights_fail_and_close_without_complete_report(self):
        """Tensor-byte differences prevent a successful frozen-model diagnostic claim."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "tensor bytes changed"):
                self.invoke(root, changed_weights=True)
            self.assertEqual(json.loads((root / "diagnostic" / "STATUS.json").read_text())["status"], "failed")
            self.assertFalse((root / "diagnostic" / "REPORT.json").exists())

    def test_sampling_failure_is_logged_and_runtime_closed(self):
        """Model ownership is released even when the first native group fails."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(RuntimeError, "CPU injected"):
                self.invoke(root, sampler_failure=True)
            status = json.loads((root / "diagnostic" / "STATUS.json").read_text())
            self.assertEqual(status["completed_groups"], 0)
            self.assertEqual(status["status"], "failed")

    def test_existing_output_rejected_before_reading_or_loading(self):
        """A repeated command cannot overwrite any previous diagnostic evidence."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(diagnostic, "read_config") as read, patch.object(diagnostic, "make_runtime") as make:
                with self.assertRaises(FileExistsError):
                    diagnostic.run(root / "config.json", root)
            read.assert_not_called()
            make.assert_not_called()

    def test_protected_output_rejected_before_data_reading(self):
        """Fresh paths below immutable inputs or production output are also refused."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, config, _, _ = self.fixture(root)
            with patch.object(diagnostic, "read_config", return_value=config), patch.object(diagnostic, "load_rows") as rows:
                for name in ("prepared", "original", "model", "adapter", "production"):
                    with self.assertRaisesRegex(ValueError, "protected"):
                        diagnostic.run(path, root / name / "new")
            rows.assert_not_called()

    def test_cli_defaults_and_has_no_training_or_judge_switch(self):
        """The CLI permits only config/output, bounded sample count and one GPU."""
        with patch.object(diagnostic, "run", return_value={}) as run:
            diagnostic.main(["--config", "/tmp/pinned.json", "--output", "/tmp/fresh-coordinate"])
        run.assert_called_once_with(Path("/tmp/pinned.json"), Path("/tmp/fresh-coordinate"), 32, "1")
        with redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                diagnostic.main(["--config", "/tmp/pinned.json", "--output", "/tmp/fresh-coordinate", "--train"])

    def test_offline_gpu_environment_is_restored(self):
        """Temporary offline/single-GPU settings do not mutate the caller's environment."""
        fake = FakeTorch()
        with patch.dict(sys.modules, {"torch": fake}), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7", "HF_HUB_OFFLINE": "0"}):
            before = {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
            with diagnostic.offline_environment("1"):
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(before, {key: os.environ.get(key) for key in before})
            with self.assertRaises(ValueError):
                with diagnostic.offline_environment("0,1"):
                    pass

    def test_runtime_load_role_freezes_one_completed_adapter_and_cleans_partial_load(self):
        """One-model loading preserves settings and cleans weights if construction fails."""
        calls = []

        class StubRuntime:
            """Observe the real factory without importing model libraries."""

            def __init__(self, config, stage, initial_adapter, log):
                """Record model role/adapter and optionally fail after acquiring resources."""
                self.torch = FakeTorch()
                self.model = types.SimpleNamespace(requires_grad_=lambda enabled: calls.append(("grad", enabled)),
                                                   eval=lambda: calls.append(("eval",)))
                calls.append(("load", config, stage, initial_adapter))
                if config.get("fail_load"):
                    raise RuntimeError("partial model load")

            def close(self):
                """Observe cleanup after either a full or partial model load."""
                calls.append(("close",))

        config = {"initial_adapter_path": "/pinned/sft", "max_new_tokens": 1024}
        with patch.dict(sys.modules, {"runtime": types.SimpleNamespace(VestRuntime=StubRuntime)}), \
             patch.object(diagnostic, "runtime_config", side_effect=lambda value: dict(value)):
            model = diagnostic.make_runtime(config, Path("/tmp/fresh-coordinate"))
            self.assertEqual(calls[0], ("load", config, "sft", "/pinned/sft"))
            self.assertEqual(calls[1:], [("grad", False), ("eval",)])
            model.close()
            calls.clear()
            with self.assertRaisesRegex(RuntimeError, "partial model load"):
                diagnostic.make_runtime({**config, "fail_load": True}, Path("/tmp/fresh-coordinate"))
            self.assertEqual(calls[-1], ("close",))


if __name__ == "__main__":
    unittest.main()
