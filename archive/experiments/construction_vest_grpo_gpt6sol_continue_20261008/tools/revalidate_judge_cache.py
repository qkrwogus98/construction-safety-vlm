"""Revalidate unchanged historical judge requests without credentials or API calls."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import judge_benchmark as benchmark
from data_contract import read_config, load_rows
from legacy import load_preparation
from recovery import atomic_json, canonical_hash, file_sha256, log_event, RunLock
from train import build_identity, verified_sft_initializer

VERSION = "vest-judge-cache-revalidation-v1"


def _disabled_transport(payload):
    """Refuse any transport attempt even if an offline invariant is violated."""
    raise RuntimeError("API transport is disabled during cache-only revalidation")


def _source_hashes(source):
    """Pin only benchmark evidence and successful cache files, never credentials."""
    names = ["BENCHMARK_IDENTITY.json", "JUDGE_PROFILE.json", "RESULTS.json",
             "RUBRIC_RESULTS.json", "cache/IDENTITY.json", "cache/RETURNED_MODEL.json"]
    names += [str(path.relative_to(source)) for path in sorted((source / "cache").glob("score-*.json"))]
    return {name: file_sha256(source / name) for name in names}


def _check_source(source, hashes, judge, plan, suite, candidate_count, budget, protocol, config):
    """Validate all historical evidence before permitting even an offline score read."""
    pinned = json.loads((source / "BENCHMARK_IDENTITY.json").read_text())
    report = json.loads((source / "JUDGE_PROFILE.json").read_text())
    eligible = sum(len(case["eligible_components"]) for case in plan)
    expected_keys = {key for case in plan for key in case["request_hashes"].values()}
    if (not isinstance(pinned.get("identity_key"), str) or not pinned["identity_key"]
            or not isinstance(pinned.get("resource_profile_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", pinned["resource_profile_sha256"])
            or type(report.get("elapsed_seconds")) not in (int, float)
            or not math.isfinite(report["elapsed_seconds"]) or report["elapsed_seconds"] < 0):
        raise ValueError("Historical input hash or elapsed measurement is incomplete")
    if (report.get("status") != "complete" or report.get("live_api_measured") is not True
            or report.get("rubric_status") != "passed" or report.get("rubric_disagreements") != []
            or report.get("error_type") is not None
            or report.get("benchmark_identity_sha256") != hashes["BENCHMARK_IDENTITY.json"]
            or report.get("identity_key") != pinned.get("identity_key")
            or pinned.get("version") != benchmark.VERSION or pinned.get("rubric_enabled") is not True
            or pinned.get("benchmark_code_sha256") != file_sha256(benchmark.__file__)
            or pinned.get("judge_config_sha256") != file_sha256(config["judge_config"])
            or pinned.get("requests") != plan or report.get("request_plan_sha256") != canonical_hash(plan)
            or pinned.get("judge_identity") != judge.identity
            or pinned.get("judge_identity_key") != judge.identity_key
            or report.get("judge_identity_key") != judge.identity_key
            or json.loads((source / "cache/IDENTITY.json").read_text()) != judge.identity
            or pinned.get("full_epoch_api_budget") != budget or report.get("full_epoch_api_budget") != budget):
        raise ValueError("Historical benchmark/hash/request/config/code/SDK contract changed or incomplete")
    returned = json.loads((source / "cache/RETURNED_MODEL.json").read_text()).get("model")
    if not isinstance(returned, str) or not returned or report.get("model_returned") != returned:
        raise ValueError("Historical returned-model pin is missing or changed")
    if report.get("model_requested") != judge.config["model"]:
        raise ValueError("Historical requested model changed")
    probe = SimpleNamespace(identity_key=judge.identity_key, returned_model=returned)
    cached = benchmark.cache_records(source / "cache", probe, plan, protocol)
    if set(cached) != expected_keys or any(record.get("result_hash") != protocol.digest(record["result"])
                                          for record in cached.values()):
        raise ValueError("Historical score missing or result hash changed")
    counts = {"candidates": candidate_count, "completed_candidates": candidate_count,
              "rubric_cases": len(suite) - candidate_count, "completed_rubric_cases": len(suite) - candidate_count,
              "logical_requests": eligible, "eligible_api_requests": eligible,
              "unique_planned_requests": len(expected_keys), "unique_cached_requests": len(expected_keys)}
    if any(report.get(key) != value for key, value in counts.items()):
        raise ValueError("Historical benchmark counts are incomplete")
    rollout_keys = {key for case in plan[:candidate_count] for key in case["request_hashes"].values()}
    rubric_keys = {key for case in plan[candidate_count:] for key in case["request_hashes"].values()}
    summary = benchmark.summarize_cache(cached, budget, rollout_keys, rubric_keys)
    if any(report.get(key) != value for key, value in summary.items()):
        raise ValueError("Historical timing/usage report disagrees with committed scores")
    saved = json.loads((source / "RESULTS.json").read_text()) + json.loads((source / "RUBRIC_RESULTS.json").read_text())
    if len(saved) != len(suite):
        raise ValueError("Historical candidate/rubric results are incomplete")
    for index, (case, request, record) in enumerate(zip(suite, plan, saved)):
        scores = {"type": 0} if "type" not in request["eligible_components"] else {}
        scores.update({component: cached[key]["result"]["score"]
                       for component, key in request["request_hashes"].items()})
        if record.get("id") != case["id"] or record.get("candidate") != case["candidate"] or record.get("scores") != scores:
            raise ValueError("Historical results disagree with the exact requests/cache")
        if index >= candidate_count and (record.get("expected") != case["expected"]
                or record.get("matches") != {component: True for component in ("type", "existence")}
                or scores != case["expected"]):
            raise ValueError("Historical controlled rubric no longer passes")
    return pinned, report, cached, returned


def revalidate(args):
    """Bind an exact unchanged live measurement to new code/profile provenance offline."""
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Use a fresh output outside the historical source directory")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Cache revalidation requires a fresh empty output directory")
    config = read_config(args.config, "grpo")
    # Reject protected destinations before RunLock/logging creates any files.
    protected = ("prepared_data_dir", "preparation_code_dir", "original_dataset_dir", "model_path",
                 "initial_adapter_path", "reference_adapter_path", "output_dir", "teacher_data_dir",
                 "selected_source_targets_dir")
    for key in protected:
        if config.get(key) and (output == Path(config[key]).resolve() or Path(config[key]).resolve() in output.parents):
            raise ValueError(f"Output overlaps protected inputs/training output: {key}")
    started, judge = time.perf_counter(), None
    with RunLock(output):
        log_event(output, "judge_cache_revalidation_started", source=str(source), api_transport_enabled=False)
        try:
            identity = build_identity(config, verified_sft_initializer(config))
            profile = json.loads(Path(args.resource_profile).read_text())
            if (profile.get("identity_key") != identity["key"] or profile.get("status") != "complete"
                    or profile.get("full_settings") is not True):
                raise ValueError("Use a complete full-setting resource profile for the current initializer/code")
            rows = load_rows(config, "train")
            candidates = benchmark.load_candidates(Path(args.resource_profile), profile, {row["id"]: row for row in rows})
            protocol = load_preparation(config)["judge_protocol"]
            budget = benchmark.epoch_api_budget(rows, config["num_generations"], protocol)
            judge_config = json.loads(Path(config["judge_config"]).read_text())
            suite = candidates + benchmark.rubric_cases(candidates[0]["question"])
            hashes = _source_hashes(source)
            judge = protocol.CachedJudge(judge_config, output / "cache", live=False)
            if judge.live or judge.client is not None:
                raise ValueError("Revalidation requires an offline judge with no API client")
            plan = benchmark.request_plan(suite, judge_config, judge, protocol)
            source_pin, source_report, cached, returned = _check_source(
                source, hashes, judge, plan, suite, len(candidates), budget, protocol, config)
            judge.close()
            judge = None
            for name in hashes:
                if name.startswith("cache/"):
                    shutil.copyfile(source / name, output / name)
            judge = protocol.CachedJudge(judge_config, output / "cache", live=False)
            judge.transport = judge._api = _disabled_transport
            if judge.live or judge.client is not None:
                raise ValueError("Revalidation cannot enable a live judge")
            if any(file_sha256(output / name) != digest for name, digest in hashes.items() if name.startswith("cache/")):
                raise ValueError("Copied cache bytes differ from the historical source")
            benchmark.cache_records(output / "cache", judge, plan, protocol)
            pinned = {"version": VERSION, "identity_key": identity["key"],
                      "resource_profile_sha256": file_sha256(args.resource_profile),
                      "judge_config_sha256": file_sha256(config["judge_config"]),
                      "benchmark_code_sha256": file_sha256(benchmark.__file__),
                      "revalidation_code_sha256": file_sha256(__file__),
                      "judge_identity_key": judge.identity_key, "judge_identity": judge.identity,
                      "requests": plan, "rubric_enabled": True, "full_epoch_api_budget": budget,
                      "source_directory": str(source), "source_input_sha256": hashes,
                      "source_benchmark_identity": source_pin,
                      "api_transport_enabled": False, "cache_only": True}
            atomic_json(output / "BENCHMARK_IDENTITY.json", pinned)
            results, rubric, hits = [], [], 0
            for index, (case, request) in enumerate(zip(suite, plan)):
                begin = time.perf_counter()
                scores = judge.score(case["reference"], case["candidate"], case["question"])
                record = {"id": case["id"], "candidate": case["candidate"], "scores": scores,
                          "cache_lookup_wall_seconds": time.perf_counter() - begin,
                          "eligible_api_requests": len(request["eligible_components"]),
                          "source_live_measurement_reused": True}
                hits += len(request["eligible_components"])
                if index < len(candidates):
                    results.append(record)
                else:
                    record.update(expected=case["expected"], matches={component: scores[component] == case["expected"][component]
                        for component in ("type", "existence")}, provenance=case["provenance"])
                    if not all(record["matches"].values()):
                        raise ValueError("Cached controlled rubric failed revalidation")
                    rubric.append(record)
                log_event(output, "judge_cache_revalidation_progress", completed=index + 1, total=len(suite),
                          cache_hits_this_process=hits, new_api_requests_this_process=0)
            if _source_hashes(source) != hashes:
                raise ValueError("Historical source files changed during revalidation")
            if any(file_sha256(output / name) != digest for name, digest in hashes.items() if name.startswith("cache/")):
                raise ValueError("Historical score bytes changed during cache lookup")
            atomic_json(output / "RESULTS.json", results)
            atomic_json(output / "RUBRIC_RESULTS.json", rubric)
            rollout_keys = {key for case in plan[:len(candidates)] for key in case["request_hashes"].values()}
            rubric_keys = {key for case in plan[len(candidates):] for key in case["request_hashes"].values()}
            report = {"status": "complete", "identity_key": identity["key"], "live_api_measured": True,
                      "source_live_measurement_reused": True, "api_availability_checked_this_process": False,
                      "api_transport_enabled": False, "cache_only": True, "new_api_requests_this_process": 0,
                      "model_requested": judge_config["model"], "model_returned": returned,
                      "judge_identity_key": judge.identity_key,
                      "benchmark_identity_sha256": file_sha256(output / "BENCHMARK_IDENTITY.json"),
                      "request_plan_sha256": canonical_hash(plan), "candidates": len(candidates),
                      "completed_candidates": len(results), "rubric_cases": len(rubric),
                      "completed_rubric_cases": len(rubric), "rubric_status": "passed", "rubric_disagreements": [],
                      "logical_requests": hits, "eligible_api_requests": hits, "unique_planned_requests": len(cached),
                      "prior_cached_requests": len(cached), "cache_hits_this_process": hits, "full_epoch_api_budget": budget,
                      "elapsed_seconds": time.perf_counter() - started, "error_type": None,
                      "source_directory": str(source), "source_input_sha256": hashes,
                      "source_resource_profile_sha256": source_pin["resource_profile_sha256"],
                      "source_live_benchmark_elapsed_seconds": source_report["elapsed_seconds"],
                      "timing_and_usage_scope": "Historical source API measurements reused; no current API latency or usage measured.",
                      "limitation": "Cached contract/rubric validation only; current API availability and image factuality are unverified.",
                      **benchmark.summarize_cache(cached, budget, rollout_keys, rubric_keys)}
            atomic_json(output / "JUDGE_PROFILE.json", report)
            log_event(output, "judge_cache_revalidation_completed", completed_candidates=len(results),
                      rubric_status="passed", new_api_requests_this_process=0)
            return report
        except Exception as exc:
            atomic_json(output / "JUDGE_PROFILE.json", {"status": "failed", "error_type": type(exc).__name__,
                        "live_api_measured": False, "api_transport_enabled": False, "cache_only": True,
                        "new_api_requests_this_process": 0, "api_availability_checked_this_process": False})
            log_event(output, "judge_cache_revalidation_failed", error_type=type(exc).__name__, new_api_requests_this_process=0)
            raise
        finally:
            if judge is not None:
                judge.close()


def main():
    """Expose only local inputs and a fresh output; no live or credential switches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resource-profile", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    revalidate(parser.parse_args())


if __name__ == "__main__":
    main()
