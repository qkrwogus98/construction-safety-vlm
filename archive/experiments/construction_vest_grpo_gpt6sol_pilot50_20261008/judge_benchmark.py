"""Measure bounded real API calls, cache recovery and a controlled rubric audit.

At most 16 stored rollout candidates are scored. Optional --rubric adds eight
synthetic cases, requiring at most 12 additional requests; the combined maximum
is 44 eligible API requests. Normal-GT type is deterministic zero and never sent
to the API. Synthetic expectations do not validate image factuality. No model
weights, train data, or held-out evaluation outputs are changed by this command.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

from data_contract import read_config, load_rows
from legacy import load_preparation
from recovery import atomic_json, canonical_hash, file_sha256, log_event, RunLock
from train import build_identity, verified_sft_initializer

VERSION = "vest-paper-judge-benchmark-v2"


def epoch_api_budget(rows, generations, protocol):
    """Derive eligible requests from immutable train GT, not a fixed epoch count."""
    if type(generations) is not int or generations <= 0:
        raise ValueError("A positive integer generation count is required")
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Budget needs nonempty, unique train IDs")
    images = {"normal": 0, "abnormal": 0}
    requests = {"type": 0, "existence": 0}
    for row in rows:
        reference = row["reference"]
        # The shared protocol checks canonical Existence and Assessment polarity.
        active = protocol.active_components(reference)
        assessment = reference.get("assessment")
        if assessment not in images:
            raise ValueError("Train budget requires the validated source Assessment")
        images[assessment] += 1
        for component in active:
            requests[component] += generations
    return {"images": len(rows), "images_by_assessment": images,
            "generations_per_image": generations, "requests_by_component": requests,
            "eligible_api_requests": sum(requests.values()),
            "deterministic_normal_type_scores": images["normal"] * generations,
            "uncached_upper_bound": True}


def rubric_cases(question):
    """Define eight bounded synthetic expectations with independent dimensions."""
    abnormal = {"source_situation": "A mobile scaffold has a missing guardrail.",
                "hazard_name_target": "A mobile scaffold has a missing guardrail.",
                "existence_target": "Exist", "assessment": "abnormal"}
    normal = {"source_situation": "A mobile scaffold has a continuous guardrail.",
              "hazard_name_target": "No Hazard Detected", "existence_target": "Not exist",
              "assessment": "normal"}
    definitions = [
        ("abnormal_exact", abnormal, abnormal["hazard_name_target"], "Exist", 1, 1),
        ("abnormal_wrong_type", abnormal, "A ladder truck has no signal person.", "Exist", 0, 1),
        ("abnormal_partial_type", abnormal, "scaffold safety issue", "Exist", 0.5, 1),
        ("abnormal_opposite_existence", abnormal, abnormal["hazard_name_target"], "Not exist", 1, 0),
        ("normal_correct", normal, "No Hazard Detected", "Not exist", 0, 1),
        ("normal_false_alarm", normal, abnormal["hazard_name_target"], "Exist", 0, 0),
        ("normal_wrong_name_correct_existence", normal, abnormal["hazard_name_target"], "Not exist", 0, 1),
        ("normal_missing_existence", normal, "No Hazard Detected", "", 0, 0),
    ]
    records = []
    for name, reference, hazard, existence, type_score, existence_score in definitions:
        candidate = ("<think>The visible scaffold edge is being inspected.</think>\n"
                     '{"bbox_2d": [100,100,500,600]}\n'
                     "<reflect>Check whether the edge protection supports the stated conclusion.</reflect>\n"
                     f"<answer>Hazard Name: {hazard}; Existence: {existence}.</answer>")
        records.append({"id": name, "reference": dict(reference), "candidate": candidate,
                        "question": question, "expected": {"type": type_score, "existence": existence_score},
                        "provenance": "synthetic_rubric_case_not_human_image_review"})
    return records


def load_candidates(profile_path, profile, rows):
    """Accept only unchanged stored full-setting responses and known train IDs."""
    candidates = []
    for name, digest in sorted(profile["step_files_sha256"].items()):
        if Path(name).name != name:
            raise ValueError("Resource profile step filenames must be basenames")
        path = profile_path.parent / "steps" / name
        if file_sha256(path) != digest:
            raise ValueError("GPU profile responses changed")
        for group in json.loads(path.read_text())["records"]:
            row = rows[group["id"]]
            for response in group["responses"]:
                if not isinstance(response["text"], str):
                    raise ValueError("Resource profile candidate text is invalid")
                candidates.append({"id": row["id"], "reference": row["reference"],
                                   "question": row["prompt"], "candidate": response["text"]})
    if not 1 <= len(candidates) <= 16:
        raise ValueError("The reviewed judge benchmark must contain 1..16 candidates")
    return candidates


def request_plan(cases, judge_config, judge, protocol):
    """Pin exact request hashes, candidate text and GT-dependent API eligibility."""
    plan = []
    for case in cases:
        components = protocol.active_components(case["reference"])
        requests = {}
        for component in components:
            payload = protocol.make_request(case["reference"], case["candidate"],
                                            case["question"], component, judge_config)
            requests[component] = protocol.digest({"identity": judge.identity_key, "request": payload})
        plan.append({"id": case["id"], "candidate_sha256": canonical_hash(case["candidate"]),
                     "question_sha256": canonical_hash(case["question"]),
                     "reference_sha256": canonical_hash(case["reference"]),
                     "eligible_components": list(components), "request_hashes": requests,
                     "expected": case.get("expected")})
    return plan


def cache_records(cache, judge, plan, protocol):
    """Validate every committed score; extraneous or corrupt entries fail closed."""
    expected = {key: component for case in plan
                for component, key in case["request_hashes"].items()}
    records = {}
    for path in cache.glob("score-*.json"):
        key = path.stem.removeprefix("score-")
        record = json.loads(path.read_text())
        if (key not in expected or record["request_hash"] != key
                or record["identity_key"] != judge.identity_key
                or record["returned_model"] != judge.returned_model
                or record["component"] != expected[key]):
            raise ValueError("Cached benchmark request/model/component identity changed")
        protocol.validate_result(record["result"], record["component"])
        seconds = record["seconds"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid committed API timing")
        usage = record.get("usage", {})
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            value = usage.get(field, 0)
            if type(value) is not int or value < 0:
                raise ValueError("Invalid committed token usage")
        records[key] = record
    return records


def summarize_cache(records, budget, rollout_hashes=None, rubric_hashes=None):
    """Use only real rollout requests for ETA; retain total usage and audit times."""
    rollout_hashes = set(records) if rollout_hashes is None else set(rollout_hashes)
    rubric_hashes = set() if rubric_hashes is None else set(rubric_hashes)
    rollout = {key: row for key, row in records.items() if key in rollout_hashes}
    rubric = {key: row for key, row in records.items() if key in rubric_hashes}
    timings = {component: [row["seconds"] for row in rollout.values() if row["component"] == component]
               for component in ("type", "existence")}
    rubric_timings = {component: [row["seconds"] for row in rubric.values() if row["component"] == component]
                      for component in ("type", "existence")}
    means = {component: statistics.mean(values) if values else None
             for component, values in timings.items()}
    eligible = budget["requests_by_component"]
    complete_timing = all(eligible[component] == 0 or means[component] is not None for component in means)
    api_hours = (sum(eligible[component] * means[component] for component in means if eligible[component]) / 3600
                 if complete_timing else None)
    rollout_seconds = [row["seconds"] for row in rollout.values()]
    rubric_seconds = [row["seconds"] for row in rubric.values()]
    all_seconds = [row["seconds"] for row in records.values()]
    return {"unique_cached_requests": len(records),
            "usage": {field: sum(row.get("usage", {}).get(field, 0) for row in records.values())
                      for field in ("input_tokens", "output_tokens", "total_tokens")},
            "mean_observed_api_seconds": statistics.mean(rollout_seconds) if rollout_seconds else None,
            "mean_observed_api_seconds_by_component": means,
            "observed_api_requests_by_component": {component: len(values) for component, values in timings.items()},
            "latency_sample_scope": "Actual resource-profile rollout request hashes only; synthetic rubric excluded from epoch ETA.",
            "rollout_latency_sample_unique_requests": len(rollout),
            "rubric_latency_sample_unique_requests": len(rubric),
            "mean_observed_rubric_api_seconds": statistics.mean(rubric_seconds) if rubric_seconds else None,
            "mean_observed_rubric_api_seconds_by_component": {
                component: statistics.mean(values) if values else None for component, values in rubric_timings.items()},
            "observed_rubric_api_requests_by_component": {
                component: len(values) for component, values in rubric_timings.items()},
            "mean_observed_all_api_seconds": statistics.mean(all_seconds) if all_seconds else None,
            "rough_uncached_full_epoch_api_hours": api_hours,
            "estimate_scope": "Sequential API time only; excludes generation, gradients, validation and all GPU work."}


def benchmark(args):
    """Score a bounded immutable plan, recovering partial calls without retries."""
    if not args.live:
        raise ValueError("Review the small paid workload, then explicitly pass --live")
    config = read_config(args.config, "grpo")
    identity = build_identity(config, verified_sft_initializer(config))
    profile = json.loads(args.resource_profile.read_text())
    if (profile.get("identity_key") != identity["key"] or profile.get("status") != "complete"
            or profile.get("full_settings") is not True):
        raise ValueError("Use a full-setting profile of the completed VEST SFT initializer")
    rows = load_rows(config, "train")
    candidates = load_candidates(args.resource_profile, profile, {row["id"]: row for row in rows})
    modules = load_preparation(config)
    protocol = modules["judge_protocol"]
    budget = epoch_api_budget(rows, config["num_generations"], protocol)
    judge_config = json.loads(Path(config["judge_config"]).read_text())
    audit = rubric_cases(candidates[0]["question"]) if getattr(args, "rubric", False) else []
    suite = candidates + audit
    args.output.mkdir(parents=True, exist_ok=True)
    with RunLock(args.output):
        judge = protocol.CachedJudge(judge_config, args.output / "cache", live=True)
        records, rubric_results, started = [], [], time.perf_counter()
        try:
            plan = request_plan(suite, judge_config, judge, protocol)
        except Exception as exc:
            log_event(args.output, "judge_benchmark_preflight_failed", error_type=type(exc).__name__)
            judge.close()
            raise
        pinned = {"version": VERSION, "identity_key": identity["key"],
                  "resource_profile_sha256": file_sha256(args.resource_profile),
                  "judge_config_sha256": file_sha256(config["judge_config"]),
                  "benchmark_code_sha256": file_sha256(__file__),
                  "judge_identity_key": judge.identity_key, "judge_identity": judge.identity,
                  "requests": plan, "rubric_enabled": bool(audit), "full_epoch_api_budget": budget}
        pin_path = args.output / "BENCHMARK_IDENTITY.json"
        rollout_hashes = {key for case in plan[:len(candidates)] for key in case["request_hashes"].values()}
        rubric_hashes = {key for case in plan[len(candidates):] for key in case["request_hashes"].values()}
        initial = {}
        eligible = sum(len(case["eligible_components"]) for case in plan)
        processed_api_requests = cache_hits = 0
        status = "running"
        error_type = None
        try:
            if pin_path.exists() and json.loads(pin_path.read_text()) != pinned:
                raise ValueError("Benchmark/profile/prompt/request plan changed; use a new output directory")
            atomic_json(pin_path, pinned)
            initial = cache_records(args.output / "cache", judge, plan, protocol)
            log_event(args.output, "judge_benchmark_started", candidates=len(candidates), rubric_cases=len(audit),
                      eligible_api_requests=eligible, unique_planned_requests=len({key for case in plan for key in case["request_hashes"].values()}),
                      already_cached_requests=len(initial), full_epoch_api_requests=budget["eligible_api_requests"])
            for index, (case, pinned_case) in enumerate(zip(suite, plan)):
                before = cache_records(args.output / "cache", judge, plan, protocol)
                cache_hits += sum(key in before for key in pinned_case["request_hashes"].values())
                begin = time.perf_counter()
                values = judge.score(case["reference"], case["candidate"], case["question"])
                record = {"id": case["id"], "candidate": case["candidate"], "scores": values,
                          "wall_seconds": time.perf_counter() - begin,
                          "eligible_api_requests": len(pinned_case["eligible_components"])}
                if index < len(candidates):
                    records.append(record)
                    atomic_json(args.output / "RESULTS.json", records)
                else:
                    record.update(expected=case["expected"],
                                  matches={component: values[component] == case["expected"][component]
                                           for component in ("type", "existence")},
                                  provenance=case["provenance"])
                    rubric_results.append(record)
                    atomic_json(args.output / "RUBRIC_RESULTS.json", rubric_results)
                processed_api_requests += len(pinned_case["eligible_components"])
                current = cache_records(args.output / "cache", judge, plan, protocol)
                log_event(args.output, "judge_benchmark_progress", completed=index + 1, total=len(suite),
                          eligible_api_requests_processed=processed_api_requests,
                          new_api_requests_this_process=len(set(current) - set(initial)), cache_hits_this_process=cache_hits,
                          **summarize_cache(current, budget, rollout_hashes, rubric_hashes))
            status = "complete"
            rubric_status = ("passed" if all(all(record["matches"].values()) for record in rubric_results)
                             else "failed") if audit else "not_run"
            if rubric_status == "failed":
                status = "failed"
                error_type = "RubricMismatch"
        except Exception as exc:
            status, error_type = "failed", type(exc).__name__
            raise
        finally:
            try:
                cached = cache_records(args.output / "cache", judge, plan, protocol)
                rubric_status = (("passed" if all(all(record["matches"].values()) for record in rubric_results) else "failed")
                                 if len(rubric_results) == len(audit) and audit else "incomplete" if audit else "not_run")
                result = {"status": status, "identity_key": identity["key"], "live_api_measured": bool(cached),
                          "model_requested": judge_config["model"], "model_returned": judge.returned_model,
                          "judge_identity_key": judge.identity_key, "benchmark_identity_sha256": file_sha256(pin_path) if pin_path.exists() else None,
                          "request_plan_sha256": canonical_hash(plan), "candidates": len(candidates),
                          "completed_candidates": len(records), "rubric_cases": len(audit),
                          "completed_rubric_cases": len(rubric_results), "rubric_status": rubric_status,
                          "rubric_disagreements": [record["id"] for record in rubric_results if not all(record["matches"].values())],
                          "logical_requests": eligible, "eligible_api_requests": eligible,
                          "unique_planned_requests": len({key for case in plan for key in case["request_hashes"].values()}),
                          "prior_cached_requests": len(initial), "new_api_requests_this_process": len(set(cached) - set(initial)),
                          "cache_hits_this_process": cache_hits, "full_epoch_api_budget": budget,
                          "elapsed_seconds": time.perf_counter() - started, "error_type": error_type,
                          "limitation": "Small sequential-call timing and synthetic rubric expectations; no tariff guarantee or image-factuality validation.",
                          **summarize_cache(cached, budget, rollout_hashes, rubric_hashes)}
                atomic_json(args.output / "JUDGE_PROFILE.json", result)
                log_event(args.output, "judge_benchmark_completed" if status == "complete" else "judge_benchmark_failed",
                          completed_candidates=len(records), rubric_status=rubric_status, error_type=error_type)
            finally:
                judge.close()
        if status != "complete":
            raise ValueError("Controlled judge rubric did not pass; inspect saved disagreements before any training")
        return result


def main():
    """Separate paid judge calls from GPU fixtures and optional controlled audit."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resource-profile", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--rubric", action="store_true", help="Add eight controlled cases; at most 12 extra eligible API requests")
    benchmark(ap.parse_args())


if __name__ == "__main__":
    main()
