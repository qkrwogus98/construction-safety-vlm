"""CPU-only revalidation of historical fixture judgments with transport prohibited."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name, path):
    """Load the existing benchmark fixture and tool without generic import collisions."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = _load("vest_cache_revalidation_fixture", ROOT / "tests/test_judge_benchmark.py")
tool = _load("vest_cache_revalidation_tool", ROOT / "tools/revalidate_judge_cache.py")


class JudgeCacheRevalidationTests(unittest.TestCase):
    """Reject contract drift before reading scores and preserve immutable source bytes."""

    def setUp(self):
        """Create a complete original benchmark using the existing injected transport."""
        self.fixture = fixture.JudgeBenchmarkTests(methodName="runTest")
        self.fixture.setUp()
        fixture.benchmark.benchmark(self.fixture.args)
        self.source = self.fixture.args.output
        self.new_profile = self.fixture.root / "new_resource/PROFILE.json"
        (self.new_profile.parent / "steps").mkdir(parents=True)
        shutil.copyfile(self.fixture.step_file, self.new_profile.parent / "steps" / self.fixture.step_file.name)
        self.device = {"name": "CPU test fixture GPU metadata", "total_gib": 24, "memory_fraction": 0.9}
        profile = dict(self.fixture.profile, identity_key="new-production-identity",
                       sampled_tokens_repeat_exact=True, device=self.device)
        self.new_profile.write_text(json.dumps(profile))
        self.args = types.SimpleNamespace(config=self.fixture.args.config, resource_profile=self.new_profile,
            source=self.source, output=self.fixture.root / "revalidated")
        self.patches = [
            mock.patch.object(tool, "read_config", return_value=self.fixture.config),
            mock.patch.object(tool, "verified_sft_initializer", return_value={"status": "complete"}),
            mock.patch.object(tool, "build_identity", return_value={"key": "new-production-identity"}),
            mock.patch.object(tool, "load_rows", side_effect=lambda *_: self.fixture.rows),
            mock.patch.object(tool, "load_preparation", return_value={"judge_protocol": self.fixture.fixture_protocol}),
            mock.patch.object(fixture.REAL_JUDGE, "_api", side_effect=AssertionError("Network forbidden")),
        ]
        for patch in self.patches:
            patch.start()
        self.api_calls = len(self.fixture.transport.calls)

    def tearDown(self):
        """Release all mocks, temporary locks and the source benchmark fixture."""
        for patch in reversed(self.patches):
            patch.stop()
        self.fixture.tearDown()

    def snapshot_source(self):
        """Include source logs/locks as well as score evidence in immutability checks."""
        return {str(path.relative_to(self.source)): path.read_bytes()
                for path in self.source.rglob("*") if path.is_file()}

    def change_json(self, path, change):
        """Apply one deliberate source-contract corruption for failure tests."""
        value = json.loads(path.read_text())
        change(value)
        path.write_text(json.dumps(value))

    def expect_preflight_failure(self):
        """Prove invalid evidence cannot reach any score call or mutate its source."""
        before = self.snapshot_source()
        with mock.patch.object(self.fixture.fixture_protocol.CachedJudge, "score",
                               side_effect=AssertionError("Scoring before complete preflight")) as score:
            with self.assertRaises((ValueError, FileNotFoundError)):
                tool.revalidate(self.args)
            score.assert_not_called()
        self.assertEqual(self.snapshot_source(), before)
        self.assertEqual(len(self.fixture.transport.calls), self.api_calls)
        failed = json.loads((self.args.output / "JUDGE_PROFILE.json").read_text())
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["new_api_requests_this_process"], 0)

    def test_success_rebinds_identity_without_transport_or_source_changes(self):
        """Reuse exact score bytes while labeling all API timing/usage as historical."""
        (self.source / "cache/unrelated_sentinel.txt").write_text("never copied")
        before = self.snapshot_source()
        report = tool.revalidate(self.args)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["identity_key"], "new-production-identity")
        self.assertEqual(report["rubric_status"], "passed")
        self.assertTrue(report["live_api_measured"])
        self.assertTrue(report["source_live_measurement_reused"])
        self.assertFalse(report["api_availability_checked_this_process"])
        self.assertFalse(report["api_transport_enabled"])
        self.assertEqual(report["new_api_requests_this_process"], 0)
        self.assertEqual(report["cache_hits_this_process"], 15)
        self.assertEqual(len(self.fixture.transport.calls), self.api_calls)
        self.assertEqual(self.snapshot_source(), before)
        pinned = json.loads((self.args.output / "BENCHMARK_IDENTITY.json").read_text())
        original = json.loads((self.source / "BENCHMARK_IDENTITY.json").read_text())
        self.assertEqual(pinned["requests"], original["requests"])
        self.assertEqual(pinned["source_input_sha256"], tool._source_hashes(self.source))
        self.assertNotEqual(pinned["resource_profile_sha256"], original["resource_profile_sha256"])
        self.assertEqual(report["benchmark_identity_sha256"], tool.file_sha256(self.args.output / "BENCHMARK_IDENTITY.json"))
        historical = json.loads((self.source / "JUDGE_PROFILE.json").read_text())
        for field in ("usage", "mean_observed_api_seconds", "mean_observed_rubric_api_seconds"):
            self.assertEqual(report[field], historical[field])
        for name in pinned["source_input_sha256"]:
            if name.startswith("cache/"):
                self.assertEqual((self.source / name).read_bytes(), (self.args.output / name).read_bytes())
        self.assertFalse((self.args.output / "cache/unrelated_sentinel.txt").exists())
        from train import profile_gate
        resume = self.fixture.root / "RESUME_VERIFICATION.json"
        resume.write_text(json.dumps({"status": "passed", "identity_key": "new-production-identity",
                                      "full_settings": True, "device": self.device}))
        gate_args = types.SimpleNamespace(profile=self.new_profile, resume_verification=resume,
                                         judge_profile=self.args.output / "JUDGE_PROFILE.json")
        profile_gate(gate_args, {"key": "new-production-identity", "config": {"stage": "grpo"}}, self.device)

    def test_incomplete_source_is_rejected(self):
        """A partial historical benchmark cannot authorize the new identity."""
        self.change_json(self.source / "JUDGE_PROFILE.json", lambda value: value.update(status="failed"))
        self.expect_preflight_failure()

    def test_protected_output_is_rejected_before_any_write(self):
        """Fresh subdirectories inside sources/weights cannot become cache output."""
        for key in ("prepared_data_dir", "preparation_code_dir", "original_dataset_dir", "model_path",
                    "initial_adapter_path", "reference_adapter_path", "output_dir", "teacher_data_dir",
                    "selected_source_targets_dir"):
            with self.subTest(key=key):
                protected = self.fixture.root / f"protected-{key}"
                self.args.output = protected / "new-cache"
                config = dict(self.fixture.config, **{key: str(protected)})
                with mock.patch.object(tool, "read_config", return_value=config):
                    with self.assertRaisesRegex(ValueError, "protected"):
                        tool.revalidate(self.args)
                self.assertFalse(protected.exists())

    def test_source_report_hash_link_is_rejected(self):
        """The source report must still bind the exact original benchmark identity."""
        self.change_json(self.source / "JUDGE_PROFILE.json", lambda value: value.update(benchmark_identity_sha256="changed"))
        self.expect_preflight_failure()

    def test_changed_benchmark_code_contract_is_rejected(self):
        """Updating the hash link cannot disguise different benchmark code."""
        self.change_json(self.source / "BENCHMARK_IDENTITY.json", lambda value: value.update(benchmark_code_sha256="changed"))
        digest = tool.file_sha256(self.source / "BENCHMARK_IDENTITY.json")
        self.change_json(self.source / "JUDGE_PROFILE.json", lambda value: value.update(benchmark_identity_sha256=digest))
        self.expect_preflight_failure()

    def test_missing_original_resource_hash_is_rejected_before_scoring(self):
        """Incomplete historical input provenance cannot be inferred from a fresh profile."""
        self.change_json(self.source / "BENCHMARK_IDENTITY.json", lambda value: value.pop("resource_profile_sha256"))
        digest = tool.file_sha256(self.source / "BENCHMARK_IDENTITY.json")
        self.change_json(self.source / "JUDGE_PROFILE.json", lambda value: value.update(benchmark_identity_sha256=digest))
        self.expect_preflight_failure()

    def test_changed_judge_config_is_rejected(self):
        """Even a valid timeout/config edit requires separate provenance."""
        self.change_json(self.fixture.judge_config_path, lambda value: value.update(timeout_seconds=value["timeout_seconds"] + 1))
        self.expect_preflight_failure()

    def test_changed_sdk_identity_is_rejected(self):
        """Historical SDK/model identities cannot silently be relabeled as current."""
        self.change_json(self.source / "cache/IDENTITY.json", lambda value: value.update(sdk_version="another-sdk"))
        self.expect_preflight_failure()

    def test_changed_candidate_plan_is_rejected(self):
        """A new resource profile must reproduce the exact historical request texts."""
        path = self.new_profile.parent / "steps" / self.fixture.step_file.name
        self.change_json(path, lambda value: value["records"][0]["responses"][0].update(text="new candidate"))
        self.change_json(self.new_profile, lambda value: value["step_files_sha256"].update({path.name: tool.file_sha256(path)}))
        self.expect_preflight_failure()

    def test_missing_cached_request_is_rejected(self):
        """An incomplete cache cannot fall through to a live call."""
        next((self.source / "cache").glob("score-*.json")).unlink()
        self.expect_preflight_failure()

    def test_changed_result_hash_is_rejected(self):
        """All source result hashes are checked before the first score lookup."""
        path = next((self.source / "cache").glob("score-*.json"))
        self.change_json(path, lambda value: value.update(result_hash="changed"))
        self.expect_preflight_failure()

    def test_changed_returned_model_is_rejected(self):
        """Scores remain tied to the historical returned model revision."""
        self.change_json(self.source / "cache/RETURNED_MODEL.json", lambda value: value.update(model="another-revision"))
        self.expect_preflight_failure()

    def test_rubric_expectation_drift_is_rejected(self):
        """A claimed passed rubric cannot conceal changed expected scores."""
        self.change_json(self.source / "RUBRIC_RESULTS.json", lambda value: value[0]["expected"].update(type=0))
        self.expect_preflight_failure()

    def test_historical_timing_or_usage_corruption_is_rejected(self):
        """A historical report cannot invent latency or usage inconsistent with cache."""
        self.change_json(self.source / "JUDGE_PROFILE.json", lambda value: value["usage"].update(total_tokens=99999))
        self.expect_preflight_failure()

    def test_source_output_overlap_and_existing_output_are_rejected(self):
        """Read-only source evidence cannot also become the revalidation destination."""
        before = self.snapshot_source()
        self.args.output = self.source / "inside"
        with self.assertRaises(ValueError):
            tool.revalidate(self.args)
        self.assertEqual(self.snapshot_source(), before)
        self.args.output = self.fixture.root / "existing"
        self.args.output.mkdir()
        (self.args.output / "keep.txt").write_text("untouched")
        with self.assertRaises(ValueError):
            tool.revalidate(self.args)
        self.assertEqual((self.args.output / "keep.txt").read_text(), "untouched")


if __name__ == "__main__":
    unittest.main()
