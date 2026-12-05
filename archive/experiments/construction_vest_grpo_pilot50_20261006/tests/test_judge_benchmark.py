"""Offline injected-transport tests for judge budget, rubric and cache recovery."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

DIRECTORY = Path(__file__).resolve().parents[1]
if str(DIRECTORY) not in sys.path:
    sys.path.insert(0, str(DIRECTORY))
SPEC = importlib.util.spec_from_file_location("vest_judge_benchmark_under_test", DIRECTORY / "judge_benchmark.py")
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)
protocol = benchmark.load_preparation({"preparation_code_dir": str(DIRECTORY / "preparation")})["judge_protocol"]
REAL_JUDGE = protocol.CachedJudge


class InjectedTransport:
    """Return synthetic rubric scores without a network or credential lookup."""

    def __init__(self):
        """Keep call details for assertions and an optional deterministic failure."""
        self.calls = []
        self.fail_at = None
        self.wrong_score = False
        self.returned_model = "gpt-5.6-luna-test-revision"

    def __call__(self, payload):
        """Interpret only known synthetic final fields; never claim image accuracy."""
        self.calls.append(payload)
        if self.fail_at == len(self.calls):
            raise RuntimeError("Synthetic capacity error")
        data = json.loads(payload["input"][0]["content"][0]["text"])
        candidate = data["candidate"]
        reference = data["reference"]
        component = payload["text"]["format"]["name"].removeprefix("vest_")
        name = re.search(r"Hazard Name: (.*?); Existence:", candidate).group(1)
        existence = re.search(r"Existence: (.*?)\.</answer>", candidate).group(1)
        if component == "type":
            score = 1 if name == reference["hazard_name_target"] else 0.5 if name == "scaffold safety issue" else 0
        else:
            score = int(existence == reference["existence_target"])
        if self.wrong_score:
            score = 0
        return {"result": {"score": score, "reason": "Injected synthetic fixture only"},
                "returned_model": self.returned_model, "response_id": f"fixture-{len(self.calls)}",
                "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}}


class JudgeBenchmarkTests(unittest.TestCase):
    """Check behavioral contracts, including failures after partially paid work."""

    def setUp(self):
        """Create immutable profile responses, both GT classes and injected judge."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.transport = InjectedTransport()
        transport = self.transport

        class FixtureJudge(REAL_JUDGE):
            """Run the actual cache/gating code with a nonnetwork transport."""

            def __init__(self, config, cache, live=False):
                """Pin a test SDK identity and inject deterministic provider responses."""
                super().__init__(config, cache, live=live, transport=transport, runtime_version="test-sdk")

        self.fixture_protocol = types.SimpleNamespace(**{name: getattr(protocol, name)
            for name in ("active_components", "make_request", "digest", "validate_result")},
            CachedJudge=FixtureJudge)
        self.judge_config = json.loads((DIRECTORY / "preparation" / "judge_config.json").read_text())
        self.judge_config_path = self.root / "judge_config.json"
        self.judge_config_path.write_text(json.dumps(self.judge_config))
        self.config = {"judge_config": str(self.judge_config_path), "num_generations": 4}
        suite = benchmark.rubric_cases("Inspect the primary condition.")
        self.rows = [{"id": "a", "reference": suite[0]["reference"], "prompt": suite[0]["question"]},
                     {"id": "n", "reference": suite[4]["reference"], "prompt": suite[4]["question"]}]
        self.texts = {"a": suite[0]["candidate"] + "\n", "n": suite[4]["candidate"] + "\n"}
        steps = self.root / "steps"
        steps.mkdir()
        self.step_file = steps / "step-000001.json"
        self.step_file.write_text(json.dumps({"records": [{"id": row["id"],
            "responses": [{"text": self.texts[row["id"]]}]} for row in self.rows]}))
        self.profile_path = self.root / "PROFILE.json"
        self.profile = {"identity_key": "production-identity", "status": "complete", "full_settings": True,
                        "step_files_sha256": {self.step_file.name: benchmark.file_sha256(self.step_file)}}
        self.profile_path.write_text(json.dumps(self.profile))
        self.args = types.SimpleNamespace(live=True, rubric=True, config=self.root / "config.json",
            resource_profile=self.profile_path, output=self.root / "benchmark")
        self.patches = [
            mock.patch.object(benchmark, "read_config", return_value=self.config),
            mock.patch.object(benchmark, "verified_sft_initializer", return_value={"status": "complete"}),
            mock.patch.object(benchmark, "build_identity", return_value={"key": "production-identity"}),
            mock.patch.object(benchmark, "load_rows", side_effect=lambda *_: self.rows),
            mock.patch.object(benchmark, "load_preparation", return_value={"judge_protocol": self.fixture_protocol}),
        ]
        for patch in self.patches:
            patch.start()
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()

    def tearDown(self):
        """Always release patches and temporary lock/cache files."""
        self.stdout.__exit__(None, None, None)
        for patch in reversed(self.patches):
            patch.stop()
        self.temporary.cleanup()

    def test_epoch_budget_derived_from_gt_and_generation_count(self):
        """Normal type requests are skipped; full counts are not hardcoded."""
        result = benchmark.epoch_api_budget(self.rows, 4, protocol)
        self.assertEqual(result["eligible_api_requests"], 12)
        self.assertEqual(result["requests_by_component"], {"type": 4, "existence": 8})
        self.assertEqual(result["deterministic_normal_type_scores"], 4)
        self.assertEqual(benchmark.epoch_api_budget(self.rows, 2, protocol)["eligible_api_requests"], 6)
        complete_rows = [{**self.rows[1], "id": f"n-{index}"} for index in range(6684)]
        complete_rows += [{**self.rows[0], "id": f"a-{index}"} for index in range(6492)]
        self.assertEqual(benchmark.epoch_api_budget(complete_rows, 4, protocol)["eligible_api_requests"], 78672)

    def test_budget_invalid_reference_or_duplicate_id_is_rejected(self):
        """Malformed source polarity must not silently earn the normal skip rule."""
        with self.assertRaises(ValueError):
            benchmark.epoch_api_budget(self.rows + self.rows, 4, protocol)
        bad = {**self.rows[0], "reference": {**self.rows[0]["reference"], "existence_target": "Not exist"}}
        with self.assertRaises(ValueError):
            benchmark.epoch_api_budget([bad], 4, protocol)
        with self.assertRaises(ValueError):
            benchmark.epoch_api_budget(self.rows, True, protocol)

    def test_rubric_plan_has_eight_cases_twelve_eligible_requests(self):
        """Audit covers type errors, partial matches, false alarms and negation."""
        cases = benchmark.rubric_cases("Inspect.")
        self.assertEqual(len(cases), 8)
        self.assertEqual(sum(len(protocol.active_components(case["reference"])) for case in cases), 12)
        self.assertEqual({case["expected"]["type"] for case in cases}, {0, 0.5, 1})

    def test_benchmark_pins_plan_runs_rubric_and_reuses_completed_cache(self):
        """Second invocation never repeats the committed synthetic API requests."""
        report = benchmark.benchmark(self.args)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["rubric_status"], "passed")
        self.assertEqual(report["eligible_api_requests"], 15)
        self.assertEqual(report["new_api_requests_this_process"], 15)
        self.assertEqual(report["cache_hits_this_process"], 0)
        self.assertEqual(len(self.transport.calls), 15)
        self.assertIn("excludes generation", report["estimate_scope"])
        self.assertEqual(report["rollout_latency_sample_unique_requests"], 3)
        self.assertEqual(report["rubric_latency_sample_unique_requests"], 12)
        self.assertEqual(report["model_returned"], self.transport.returned_model)
        pinned = json.loads((self.args.output / "BENCHMARK_IDENTITY.json").read_text())
        self.assertIn("judge_identity", pinned)
        self.assertEqual(len(pinned["requests"]), 10)
        resumed = benchmark.benchmark(self.args)
        self.assertEqual(resumed["new_api_requests_this_process"], 0)
        self.assertEqual(resumed["cache_hits_this_process"], 15)
        self.assertEqual(len(self.transport.calls), 15)

    def test_partial_failure_retains_first_component_and_resumes_exactly(self):
        """A failed existence call never becomes zero and its successful type stays."""
        self.transport.fail_at = 2
        with self.assertRaises(RuntimeError):
            benchmark.benchmark(self.args)
        failed = json.loads((self.args.output / "JUDGE_PROFILE.json").read_text())
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["completed_candidates"], 0)
        self.assertEqual(failed["new_api_requests_this_process"], 1)
        self.assertEqual(failed["rubric_status"], "incomplete")
        self.transport.fail_at = None
        report = benchmark.benchmark(self.args)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["prior_cached_requests"], 1)
        self.assertEqual(report["new_api_requests_this_process"], 14)
        self.assertEqual(report["cache_hits_this_process"], 1)
        self.assertEqual(len(self.transport.calls), 16)  # one rejected transport attempt

    def test_rubric_mismatch_cannot_authorize_training(self):
        """All controlled cases are recorded, but incorrect scores fail the profile."""
        self.transport.wrong_score = True
        with self.assertRaises(ValueError):
            benchmark.benchmark(self.args)
        report = json.loads((self.args.output / "JUDGE_PROFILE.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["rubric_status"], "failed")
        self.assertEqual(report["error_type"], "RubricMismatch")
        self.assertTrue(report["rubric_disagreements"])

    def test_profile_hash_and_changed_prompt_are_rejected_before_new_api(self):
        """Resource snapshots and request payloads cannot drift on resume."""
        benchmark.benchmark(self.args)
        original_calls = len(self.transport.calls)
        self.rows[0]["prompt"] = "A different prompt."
        with self.assertRaises(ValueError):
            benchmark.benchmark(self.args)
        self.assertEqual(len(self.transport.calls), original_calls)
        self.step_file.write_text("changed")
        with self.assertRaises(ValueError):
            benchmark.benchmark(self.args)
        self.assertEqual(len(self.transport.calls), original_calls)

    def test_without_live_no_cache_or_transport_is_created(self):
        """The explicit paid-call switch is required even for this small command."""
        self.args.live = False
        with self.assertRaises(ValueError):
            benchmark.benchmark(self.args)
        self.assertFalse(self.args.output.exists())
        self.assertFalse(self.transport.calls)

    def test_eta_needs_observations_for_every_eligible_component(self):
        """A normal-only probe cannot claim measured abnormal type latency."""
        budget = benchmark.epoch_api_budget(self.rows, 4, protocol)
        summary = benchmark.summarize_cache({"k": {"component": "existence", "seconds": 2, "usage": {}}}, budget)
        self.assertIsNone(summary["rough_uncached_full_epoch_api_hours"])
        summary = benchmark.summarize_cache({"e": {"component": "existence", "seconds": 2, "usage": {}},
                                             "t": {"component": "type", "seconds": 4, "usage": {}}}, budget)
        self.assertEqual(summary["rough_uncached_full_epoch_api_hours"], 32 / 3600)

    def test_epoch_eta_excludes_short_synthetic_rubric_latency(self):
        """Audit calls cannot bias real candidate latency or fill missing coverage."""
        budget = benchmark.epoch_api_budget(self.rows, 4, protocol)
        records = {"rollout-e": {"component": "existence", "seconds": 2, "usage": {"total_tokens": 20}},
                   "rollout-t": {"component": "type", "seconds": 4, "usage": {"total_tokens": 30}},
                   "rubric-e": {"component": "existence", "seconds": 100, "usage": {"total_tokens": 3}},
                   "rubric-t": {"component": "type", "seconds": 200, "usage": {"total_tokens": 4}}}
        summary = benchmark.summarize_cache(records, budget,
            {"rollout-e", "rollout-t"}, {"rubric-e", "rubric-t"})
        self.assertEqual(summary["rough_uncached_full_epoch_api_hours"], 32 / 3600)
        self.assertEqual(summary["mean_observed_api_seconds"], 3)
        self.assertEqual(summary["mean_observed_rubric_api_seconds"], 150)
        self.assertEqual(summary["rollout_latency_sample_unique_requests"], 2)
        self.assertEqual(summary["rubric_latency_sample_unique_requests"], 2)
        self.assertEqual(summary["unique_cached_requests"], 4)
        self.assertEqual(summary["usage"]["total_tokens"], 57)
        summary = benchmark.summarize_cache(records, budget, {"rollout-e"}, {"rubric-e", "rubric-t"})
        self.assertIsNone(summary["rough_uncached_full_epoch_api_hours"])
        self.assertIsNone(summary["mean_observed_api_seconds_by_component"]["type"])


if __name__ == "__main__":
    unittest.main()
