"""Measure a small real API judge workload separately from mocked GPU probes."""
import argparse
import json
from pathlib import Path
import statistics
import time
from data_contract import read_config, load_rows
from legacy import load_preparation
from recovery import atomic_json, file_sha256, log_event, RunLock
from train import build_identity, verified_sft_initializer


def benchmark(args):
    """Score at most 16 stored candidates; never update a model or call implicitly."""
    if not args.live:
        raise ValueError("Review the small paid workload, then explicitly pass --live")
    config = read_config(args.config, "grpo")
    identity = build_identity(config, verified_sft_initializer(config))
    profile = json.loads(args.resource_profile.read_text())
    if profile.get("identity_key") != identity["key"] or profile.get("status") != "complete" or profile.get("full_settings") is not True:
        raise ValueError("Use a full-setting profile of the completed VEST SFT initializer")
    rows = {r["id"]: r for r in load_rows(config, "train")}
    candidates = []
    for name, digest in sorted(profile["step_files_sha256"].items()):
        path = args.resource_profile.parent / "steps" / name
        if file_sha256(path) != digest:
            raise ValueError("GPU profile responses changed")
        for group in json.loads(path.read_text())["records"]:
            row = rows[group["id"]]
            candidates.extend((row, response["text"]) for response in group["responses"])
    if not 1 <= len(candidates) <= 16:
        raise ValueError("The reviewed judge benchmark must contain 1..16 candidates")
    modules = load_preparation(config)
    args.output.mkdir(parents=True, exist_ok=True)
    with RunLock(args.output):
        log_event(args.output, "judge_benchmark_started", candidates=len(candidates), logical_requests=2 * len(candidates))
        judge_config = json.loads(Path(config["judge_config"]).read_text())
        judge = modules["judge_protocol"].CachedJudge(judge_config, args.output / "cache", live=True)
        records, started = [], time.perf_counter()
        try:
            for row, candidate in candidates:
                begin = time.perf_counter()
                values = judge.score(row["reference"], candidate, row["prompt"])
                records.append({"id": row["id"], "candidate": candidate, "scores": values, "wall_seconds": time.perf_counter() - begin})
                atomic_json(args.output / "RESULTS.json", records)
                log_event(args.output, "judge_benchmark_progress", completed=len(records), total=len(candidates))
            cached = [json.loads(p.read_text()) for p in (args.output / "cache").glob("score-*.json")]
            seconds = [r["seconds"] for r in cached]
            usage = {key: sum(r.get("usage", {}).get(key, 0) for r in cached) for key in ("input_tokens", "output_tokens", "total_tokens")}
            mean = statistics.mean(seconds) if seconds else None
            result = {"status": "complete", "identity_key": identity["key"], "live_api_measured": True,
                      "model_requested": judge_config["model"], "model_returned": judge.returned_model,
                      "candidates": len(candidates), "logical_requests": len(candidates) * 2,
                      "unique_cached_requests": len(cached), "usage": usage,
                      "mean_observed_api_seconds": mean, "elapsed_seconds": time.perf_counter() - started,
                      "rough_uncached_full_epoch_api_hours": mean * 105408 / 3600 if mean is not None else None,
                      "limitation": "Small sequential-call timing; no tariff/cost guarantee, no visual-factuality validation."}
            atomic_json(args.output / "JUDGE_PROFILE.json", result)
            log_event(args.output, "judge_benchmark_completed", logical_requests=result["logical_requests"])
        finally:
            judge.close()


def main():
    """A separate command makes real judge calls distinct from GPU smoke fixtures."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resource-profile", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--live", action="store_true")
    benchmark(ap.parse_args())


if __name__ == "__main__":
    main()
