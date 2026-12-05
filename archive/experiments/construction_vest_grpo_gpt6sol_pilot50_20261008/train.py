"""Isolated VEST adaptation: source/teacher SFT and four-reward native GRPO.

No active G0-G5 trainer is imported or edited. Real training requires full
resource/replay probes and an independent live-judge benchmark. Mock scores
exercise resource probes only; short-token probes cannot authorize training.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from data_contract import read_config, load_rows, data_identity, stable_order, candidate_seed, stage_plan
from legacy import load_preparation, ProfileJudge
from objective import grpo_loss, serialize_sample, replay_signature
from recovery import (atomic_json, canonical_hash, file_sha256, log_event, RunLock,
                      save_checkpoint, find_checkpoint, load_training_state, reconcile_outputs,
                      capture_rng, restore_rng, prepare_initial_restart)

STOP = False


def request_stop(_signum, _frame):
    """Record a cooperative stop; the current optimizer transaction finishes."""
    global STOP
    STOP = True


def stopped(output):
    """Check SIGINT/SIGTERM or an explicit stop request at safe boundaries."""
    return STOP or (Path(output) / "STOP_REQUEST.json").exists()


def package_versions():
    """Pin installed libraries without importing/loading CUDA or any model."""
    versions = {}
    for name in ("torch", "transformers", "peft", "numpy", "Pillow", "openai", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def model_fingerprint(runtime, reference=False):
    """Hash only adapter tensors, not gigabytes of frozen backbone weights."""
    from peft import get_peft_model_state_dict
    model = runtime.reference if reference else runtime.model
    digest = hashlib.sha256()
    for name, value in sorted(get_peft_model_state_dict(model).items()):
        cpu = value.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(cpu.dtype).encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(cpu.view(runtime.torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def optimizer_fingerprint(optimizer, torch_module):
    """Compare actual moment tensors and optimizer settings after resume."""
    digest = hashlib.sha256()
    state = optimizer.state_dict()
    digest.update(json.dumps(state["param_groups"], sort_keys=True).encode())
    for parameter, values in sorted(state["state"].items()):
        digest.update(str(parameter).encode())
        for key, value in sorted(values.items()):
            digest.update(key.encode())
            if torch_module.is_tensor(value):
                cpu = value.detach().cpu().contiguous()
                digest.update(str(cpu.dtype).encode())
                digest.update(cpu.reshape(-1).view(torch_module.uint8).numpy().tobytes())
            else:
                digest.update(json.dumps(value, sort_keys=True).encode())
    return digest.hexdigest()


def adapter_hashes(folder):
    """Fingerprint every adapter weight/config shard, including an index if any."""
    folder = Path(folder)
    files = sorted(set(folder.glob("adapter_model*")) | {folder / "adapter_config.json"})
    if not files or any(not p.is_file() for p in files) or not any(p.suffix in (".bin", ".safetensors") for p in files):
        raise FileNotFoundError("Adapter config and weights are required")
    return {p.name: file_sha256(p) for p in files}


def verified_sft_initializer(config, probe=None):
    """Require measured VEST SFT provenance for training, never a Focus adapter."""
    if config["stage"] == "sft":
        return None
    if probe is not None:
        adapter_hashes(probe)
        return {"status": "profile_fixture_only", "adapter": str(probe)}
    path = Path(config["initial_adapter_provenance"])
    provenance = json.loads(path.read_text())
    adapter = Path(config["initial_adapter_path"])
    if provenance.get("status") != "complete" or provenance.get("stage") != "vest_sft":
        raise ValueError("A completed VEST SFT provenance artifact is required")
    if provenance.get("model_revision") != config["model_revision"] or provenance.get("warmup_recipe") != config["warmup_recipe"]:
        raise ValueError("VEST SFT model/recipe differs from the declared initializer")
    if provenance.get("adapter") != str(adapter) or provenance.get("adapter_hashes") != adapter_hashes(adapter):
        raise ValueError("VEST SFT adapter changed after finalization")
    evaluation = Path(provenance["validation_report"])
    report = json.loads(evaluation.read_text())
    if file_sha256(evaluation) != provenance.get("validation_report_sha256") or report.get("status") != "complete" or report.get("count") != 1647:
        raise ValueError("GRPO requires completed full SFT validation, including parse failures")
    return provenance


def build_identity(config, initializer):
    """Pin input data, new/legacy code, runtime and actual initial adapter bytes."""
    model = Path(config["model_path"])
    shards = sorted(model.glob("*.safetensors"))
    if not shards or not (model / "config.json").is_file():
        raise FileNotFoundError("Pinned local base model snapshot is missing")
    # Hashing the full base model is intentional preflight work, done before GPU.
    model_hashes = {p.name: file_sha256(p) for p in sorted(model.iterdir())
                    if p.is_file() and p.suffix in (".json", ".safetensors", ".txt", ".model", ".tiktoken")}
    files = {p.name: file_sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    data = data_identity(config)
    original_hashes = {split: file_sha256(Path(config["original_dataset_dir"]) / f"{split}.jsonl")
                       for split in config["expected_counts"]}
    if original_hashes != data["source_split_sha256"]:
        raise ValueError("Original split bytes differ from the prepared VEST references")
    payload = {"config": config, "data": data, "original_split_sha256": original_hashes, "code": files,
               "model_files": model_hashes, "runtime": package_versions(),
               "initializer": initializer}
    if config["stage"] == "grpo":
        payload["judge_config_sha256"] = file_sha256(config["judge_config"])
    return {"key": canonical_hash(payload), **payload}


def gpu_guard(config, allow_shared=False):
    """Refuse occupied devices by default and enforce a bounded allocator budget."""
    import torch
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or not torch.cuda.is_available():
        raise ValueError("Set exactly one CUDA_VISIBLE_DEVICES for a GPU command")
    free, total = torch.cuda.mem_get_info(0)
    snapshot = {"visible_device": visible, "name": torch.cuda.get_device_name(0),
                "total_gib": total / 2**30, "free_gib": free / 2**30,
                "memory_fraction": config["cuda_memory_fraction"], "allow_shared": allow_shared}
    if free / 2**30 < config["minimum_free_gib"]:
        raise RuntimeError("Free GPU memory below the configured profile guard")
    occupied = total - free > 2 * 2**30
    if occupied and not allow_shared:
        raise RuntimeError("GPU is occupied; select an idle GPU or explicitly allow a bounded shared probe")
    return snapshot


def runtime_config(config, probe=None, token_cap=None):
    """Resolve internal aliases; short probes never modify production settings."""
    result = dict(config, max_length=config["max_context_tokens"])
    if config["stage"] == "grpo":
        result["reference_adapter"] = str(probe or config["reference_adapter_path"])
    if token_cap is not None:
        if not 1 <= token_cap <= config["max_new_tokens"]:
            raise ValueError("Invalid smoke-token cap")
        result["max_new_tokens"] = token_cap
    return result


def optimizer_for(runtime, config):
    """Use the same explicit AdamW settings for every resume of this stage."""
    return runtime.torch.optim.AdamW(runtime.parameters(), lr=config["learning_rate"],
                                   weight_decay=config["weight_decay"],
                                   betas=tuple(config["adam_betas"]), eps=config["adam_epsilon"])


def train_window(runtime, rows, config, optimizer, step, modules, judge=None, output=None, identity_key=None):
    """Generate/score a complete group before accepting exactly one update."""
    torch = runtime.torch
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    losses, records = [], []
    timings = {"generation": 0.0, "judge": 0.0, "forward_backward": 0.0}
    runtime.model.train()
    if config["stage"] == "sft":
        for row in rows:
            begin = time.perf_counter()
            loss = runtime.sft_loss(row)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite answer-only SFT CE")
            (loss / len(rows)).backward()
            losses.append(float(loss.detach()))
            timings["forward_backward"] += time.perf_counter() - begin
            records.append({"id": row["id"], "loss": losses[-1], "target_provenance": config["warmup_recipe"]})
            del loss
    else:
        if judge is None:
            raise ValueError("A judge is required; mocks are only for explicit profiles")
        # Store each pending rollout against actual parent adapter bytes. This
        # preserves expensive candidate text/API cache across an interrupted step.
        parent_hash = model_fingerprint(runtime)
        for row in rows:
            seed = candidate_seed(config["seed"], step, row["id"])
            pending = Path(output) / "pending" / f"step-{step:08d}" / (row["id"] + ".json") if output else None
            if pending and pending.exists():
                cached = json.loads(pending.read_text())
                payload = {k: v for k, v in cached.items() if k != "payload_sha256"}
                if (cached.get("identity_key") != identity_key or cached.get("parent_adapter_sha256") != parent_hash
                        or cached.get("seed") != seed or cached.get("id") != row["id"]
                        or cached.get("payload_sha256") != canonical_hash(payload)):
                    raise ValueError("Pending rollout belongs to another policy state/configuration")
                rng_path = pending.with_suffix(".rng.pt")
                if file_sha256(rng_path) != cached.get("post_sampling_rng_sha256"):
                    raise ValueError("Pending sampler RNG record changed")
                restore_rng(torch, torch.load(rng_path, map_location="cpu", weights_only=False))
                samples = [{**s, "ids": torch.tensor(s["ids"], dtype=torch.long)} for s in cached["samples"]]
                if len(samples) != config["num_generations"] or any(
                    len(s["ids"]) != s["tokens"] or runtime.processor.tokenizer.decode(s["ids"], skip_special_tokens=True) != s["text"]
                    for s in samples):
                    raise ValueError("Cached generated IDs/text/count mismatch")
            else:
                begin = time.perf_counter()
                samples = runtime.sample(row, seed, count=config["num_generations"])
                torch.cuda.synchronize()
                timings["generation"] += time.perf_counter() - begin
                if pending:
                    pending.parent.mkdir(parents=True, exist_ok=True)
                    rng_path = pending.with_suffix(".rng.pt")
                    rng_temp = rng_path.with_suffix(".pt.tmp")
                    torch.save(capture_rng(torch), rng_temp)
                    with rng_temp.open("rb") as stream: os.fsync(stream.fileno())
                    rng_temp.replace(rng_path)
                    payload = {"identity_key": identity_key, "parent_adapter_sha256": parent_hash,
                               "id": row["id"], "seed": seed, "samples": [serialize_sample(s) for s in samples],
                               "post_sampling_rng_sha256": file_sha256(rng_path)}
                    atomic_json(pending, {**payload, "payload_sha256": canonical_hash(payload)})
            begin = time.perf_counter()
            reward = modules["reward_rules"].score_group(row["reference"], [s["text"] for s in samples], row["prompt"],
                            judge, config["reward_weights"], config["num_generations"])
            timings["judge"] += time.perf_counter() - begin
            prefix = runtime.prefix(row)
            responses = []
            runtime.model.train()
            for sample, components, advantage in zip(samples, reward["rewards"], reward["advantages"]):
                begin = time.perf_counter()
                reference = runtime.response_log_probs(prefix, sample["ids"], reference=True)
                current = runtime.response_log_probs(prefix, sample["ids"])
                loss, audit = grpo_loss(current, reference, advantage, config["beta"], config["clip"])
                (loss / (len(rows) * config["num_generations"])).backward()
                losses.append(float(loss.detach()))
                responses.append({"generated_ids": sample["ids"].tolist(),
                    **{k: v for k, v in sample.items() if k != "ids"},
                    "rewards": components, "advantage": advantage, **audit})
                del reference, current, loss
                torch.cuda.synchronize()
                timings["forward_backward"] += time.perf_counter() - begin
            records.append({"id": row["id"], "responses": responses,
                            "zero_variance": reward["zero_variance"],
                            "zero_variance_by_component": reward["zero_variance_by_component"],
                            "group_mean": reward["mean"], "group_std": reward["std"]})
            del prefix, samples
    runtime.scope_audit(gradients=True)
    norm = torch.nn.utils.clip_grad_norm_(runtime.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
    if not math.isfinite(float(norm)):
        raise FloatingPointError("Nonfinite gradient; optimizer transaction rejected")
    optimizer.step()
    torch.cuda.synchronize()
    result = {"step": step, "loss": sum(losses) / len(losses), "gradient_norm": float(norm),
              "records": records, "images": len(rows), "seconds": time.perf_counter() - started,
              "timings": timings, "mock_judge": isinstance(judge, ProfileJudge),
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
              "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    return result


def write_jsonl(path, rows):
    """Commit a complete evaluation table with actual newlines atomically."""
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def validation_checkpoint_eligible(config, step):
    """Keep the untrained baseline in results while excluding it from GRPO selection."""
    return not (step == 0 and config.get("selection_policy", {}).get("exclude_baseline_step0", False))


def full_validation(runtime, config, rows, modules, output, step, identity_key):
    """Resume individual greedy images; every report includes all 1,647 IDs."""
    directory = output / "validation" / f"step-{step:08d}"
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = model_fingerprint(runtime)
    records = []
    log_event(output, "validation_started", step=step, total=len(rows), max_new_tokens=config["max_new_tokens"])
    for row in rows:
        path = directory / "samples" / (row["id"] + ".json")
        if path.exists():
            record = json.loads(path.read_text())
            if record.get("identity_key") != identity_key or record.get("adapter_sha256") != fingerprint or record.get("id") != row["id"]:
                raise ValueError("Validation sample identity/adapter mismatch")
        else:
            sample = runtime.sample(row, candidate_seed(config["seed"], 0, row["id"]), count=1, greedy=True)[0]
            record = {"id": row["id"], "text": sample["text"], "generated_ids": sample["ids"].tolist(),
                      "generated_tokens": sample["tokens"], "terminated": sample["terminated"],
                      "identity_key": identity_key, "adapter_sha256": fingerprint}
            atomic_json(path, record)
        records.append(record)
        if len(records) == 1 or len(records) % 20 == 0 or len(records) == len(rows):
            atomic_json(directory / "PROGRESS.json", {"completed": len(records), "total": len(rows), "step": step})
            log_event(output, "validation_progress", step=step, completed=len(records), total=len(rows))
        if stopped(output):
            return None
    original_path = Path(config["original_dataset_dir"]) / "validation.jsonl"
    original = [json.loads(line) for line in original_path.read_text().splitlines() if line.strip()]
    if len(original) != config["validation_expected_samples"]:
        raise ValueError("Original validation count changed")
    report, details = modules["evaluate_saved"].score(original, records, config["evaluate_grounding_expected"])
    write_jsonl(directory / "predictions.jsonl", records)
    write_jsonl(directory / "per_sample.jsonl", details)
    report.update(status="complete", split="validation", stage="vest_" + config["stage"], step=step,
                  identity_key=identity_key, adapter_sha256=fingerprint, decoding="greedy", max_new_tokens=1024)
    atomic_json(directory / "REPORT.json", report)
    best = output / "BEST_MACRO_F1.json"
    old = json.loads(best.read_text()) if best.exists() else None
    if validation_checkpoint_eligible(config, step) and (old is None or (report["macro_f1"], -step) > (old["macro_f1"], -old["step"])):
        atomic_json(best, {"step": step, "macro_f1": report["macro_f1"], "report": str(directory / "REPORT.json"),
            "report_sha256": file_sha256(directory / "REPORT.json"), "checkpoint": str(output / f"checkpoint-{step}"),
            "selection_policy": config.get("selection_policy"), "test_used": False})
    log_event(output, "validation_completed", step=step, assessment_accuracy=report["assessment_accuracy"], macro_f1=report["macro_f1"], count=report["count"])
    return report


def profile_run(args, config, identity, rows, modules, device, validation_rows=None):
    """Measure bounded updates and exact sampled-token repeat; never train a model."""
    from runtime import VestRuntime
    actual = runtime_config(config, args.profile_initial_adapter, args.smoke_token_cap)
    initial = (args.profile_initial_adapter or config["initial_adapter_path"]) if config["stage"] == "grpo" else None
    runtime = VestRuntime(actual, config["stage"], initial_adapter=initial,
                          log=lambda event, **fields: log_event(args.output, event, **fields))
    optimizer = optimizer_for(runtime, config)
    selected = sorted(rows, key=lambda r: (-r["width"] * r["height"], r["id"]))[:2 * config["prompts_per_step"]]
    results = []
    try:
        runtime.torch.cuda.reset_peak_memory_stats()
        for offset in range(0, len(selected), config["prompts_per_step"]):
            judge = ProfileJudge() if config["stage"] == "grpo" else None
            result = train_window(runtime, selected[offset:offset + config["prompts_per_step"]], config, optimizer,
                                  len(results) + 1, modules, judge)
            results.append(result)
            atomic_json(args.output / "steps" / f"step-{len(results):08d}.json", result)
            log_event(args.output, "profile_step_complete", step=result["step"], seconds=result["seconds"], gradient_norm=result["gradient_norm"])
        seed = candidate_seed(config["seed"], 999, selected[0]["id"])
        a = runtime.sample(selected[0], seed, count=config["num_generations"] if config["stage"] == "grpo" else 1)
        b = runtime.sample(selected[0], seed, count=config["num_generations"] if config["stage"] == "grpo" else 1)
        repeated = all(x["ids"].tolist() == y["ids"].tolist() for x, y in zip(a, b))
        # Small greedy timing is separate from full validation and never selects
        # a checkpoint. It uses the same coordinate-requesting GRPO prompt.
        evaluation_probe = []
        evaluation_rows = validation_rows if validation_rows is not None else selected
        probe_rows = sorted(evaluation_rows, key=lambda r: (-r["width"] * r["height"], r["id"]))[:config.get("profile_validation_samples", 8)]
        for row in probe_rows:
            begin = time.perf_counter()
            sample = runtime.sample(row, candidate_seed(config["seed"], 0, row["id"]), count=1, greedy=True)[0]
            runtime.torch.cuda.synchronize()
            parsed = modules["vest_parser"].parse(sample["text"])
            evaluation_probe.append({"id": row["id"], "seconds": time.perf_counter() - begin,
                "generated_tokens": sample["tokens"], "terminated": sample["terminated"],
                "format_valid": parsed["format_valid"], "coordinate_valid": parsed["coordinate_valid"]})
        atomic_json(args.output / "GREEDY_RESOURCE_PROBE.json", {"samples": evaluation_probe,
            "full_validation": False, "used_for_checkpoint_selection": False})
        seconds = sum(r["seconds"] for r in results) / len(results)
        mean_greedy = sum(r["seconds"] for r in evaluation_probe) / len(evaluation_probe) if evaluation_probe else None
        report = {"status": "complete" if repeated else "failed", "mode": "profile", "stage": config["stage"],
                  "identity_key": identity["key"], "device": device, "sampled_tokens_repeat_exact": repeated,
                  "full_settings": args.smoke_token_cap is None,
                  "actual_max_new_tokens": actual["max_new_tokens"], "configured_max_new_tokens": config["max_new_tokens"],
                  "mock_judge": config["stage"] == "grpo", "api_latency_measured": False,
                  "updates": len(results), "mean_seconds_per_update": seconds,
                  "greedy_probe_samples": len(evaluation_probe), "mean_greedy_seconds": mean_greedy,
                  "rough_full_validation_hours": mean_greedy * config["validation_expected_samples"] / 3600 if mean_greedy is not None else None,
                  "rough_optimizer_hours": seconds * stage_plan(config, len(rows))["total_steps"] / 3600 if args.smoke_token_cap is None else None,
                  "peak_allocated_gib": runtime.torch.cuda.max_memory_allocated() / 2**30,
                  "peak_reserved_gib": runtime.torch.cuda.max_memory_reserved() / 2**30,
                  "limitations": ["Small sample is not a worst-case VRAM bound.",
                      "Shared GPU timings include contention.", "ETA excludes validation and API judge delay.",
                      "Mock scores are resource-test fixtures, not performance/semantic evaluations."]}
        state = {"step": len(results), "stage": config["stage"], "mode": "profile", "phase": "complete"}
        checkpoint = save_checkpoint(args.output, len(results), runtime.model, optimizer, state, identity["key"], runtime.torch)
        report["profile_adapter"] = str(checkpoint)
        report["step_files_sha256"] = {p.name: file_sha256(p) for p in sorted((args.output / "steps").glob("*.json"))}
        atomic_json(args.output / "PROFILE.json", report)
        if not repeated:
            raise RuntimeError("Sampled tokens differ across identical seed replay")
        return report
    finally:
        runtime.close()


def verify_resume_run(args, config, identity, rows, modules, device):
    """Compare actual adapter bytes/rollout IDs after continuous vs restored step 2."""
    from runtime import VestRuntime
    actual = runtime_config(config, args.profile_initial_adapter, args.smoke_token_cap)
    initial = (args.profile_initial_adapter or config["initial_adapter_path"]) if config["stage"] == "grpo" else None
    runtime = VestRuntime(actual, config["stage"], initial_adapter=initial,
                          log=lambda event, **fields: log_event(args.output, event, **fields))
    optimizer = optimizer_for(runtime, config)
    ordered = stable_order(rows, config["seed"], 0)
    size = config["prompts_per_step"]
    try:
        train_window(runtime, ordered[:size], config, optimizer, 1, modules, ProfileJudge() if config["stage"] == "grpo" else None)
        checkpoint = save_checkpoint(args.output, 1, runtime.model, optimizer,
                                     {"step": 1, "stage": config["stage"], "mode": "verify-resume"}, identity["key"], runtime.torch)
        continuous = train_window(runtime, ordered[size:2 * size], config, optimizer, 2, modules, ProfileJudge() if config["stage"] == "grpo" else None)
        expected = model_fingerprint(runtime)
        expected_optimizer = optimizer_fingerprint(optimizer, runtime.torch)
        reference_before = model_fingerprint(runtime, reference=True) if config["stage"] == "grpo" else None
        runtime.close()
        del optimizer
        runtime = VestRuntime(actual, config["stage"], initial_adapter=checkpoint,
                              log=lambda event, **fields: log_event(args.output, event, **fields))
        optimizer = optimizer_for(runtime, config)
        load_training_state(checkpoint, optimizer, runtime.torch)
        resumed = train_window(runtime, ordered[size:2 * size], config, optimizer, 2, modules, ProfileJudge() if config["stage"] == "grpo" else None)
        adapter_exact = expected == model_fingerprint(runtime)
        token_exact = replay_signature(continuous["records"]) == replay_signature(resumed["records"])
        loss_exact = continuous["loss"] == resumed["loss"]
        reference_exact = reference_before == (model_fingerprint(runtime, reference=True) if config["stage"] == "grpo" else None)
        optimizer_exact = expected_optimizer == optimizer_fingerprint(optimizer, runtime.torch)
        report = {"status": "passed" if adapter_exact and token_exact and loss_exact and reference_exact and optimizer_exact else "failed",
                  "identity_key": identity["key"], "stage": config["stage"], "device": device,
                  "adapter_bytes_exact": adapter_exact, "sampled_token_ids_exact": token_exact,
                  "loss_exact": loss_exact, "fixed_reference_unchanged": reference_exact,
                  "optimizer_state_exact": optimizer_exact,
                  "full_settings": args.smoke_token_cap is None, "actual_max_new_tokens": actual["max_new_tokens"],
                  "mock_judge": config["stage"] == "grpo", "continuous_loss": continuous["loss"],
                  "resumed_loss": resumed["loss"], "claim_scope": "Measured same device/runtime/config only; not cross-platform reproducibility."}
        atomic_json(args.output / "RESUME_VERIFICATION.json", report)
        if report["status"] != "passed":
            raise RuntimeError("Continuous/restored optimizer step differs")
        return report
    finally:
        runtime.close()


def profile_gate(args, identity, device):
    """Require full probes on the same GPU model, capacity and allocator budget."""
    hardware_keys = ("name", "total_gib", "memory_fraction")
    if any(key not in device for key in hardware_keys):
        raise ValueError("Training needs an actual GPU hardware snapshot")
    for path, kind in ((args.profile, "profile"), (args.resume_verification, "resume")):
        if path is None:
            raise ValueError("Training requires --profile and --resume-verification")
        value = json.loads(path.read_text())
        expected_status = "complete" if kind == "profile" else "passed"
        if value.get("status") != expected_status or value.get("identity_key") != identity["key"] or value.get("full_settings") is not True:
            raise ValueError("Resource/resume profile does not match full production settings")
        measured = value.get("device", {})
        if any(measured.get(key) != device[key] for key in hardware_keys):
            raise ValueError("Resource/resume profile was measured on different GPU hardware or allocator settings")
        if kind == "profile" and not value.get("sampled_tokens_repeat_exact"):
            raise ValueError("Resource profile has no exact token replay")
    if identity["config"]["stage"] == "grpo":
        if args.judge_profile is None:
            raise ValueError("GRPO requires a separately measured --judge-profile")
        judge = json.loads(args.judge_profile.read_text())
        if judge.get("status") != "complete" or judge.get("identity_key") != identity["key"] or judge.get("live_api_measured") is not True:
            raise ValueError("Live API judge profile does not match this VEST initializer/config")
        if judge.get("rubric_status") != "passed":
            raise ValueError("Live judge must pass the controlled semantic rubric cases")


def train_run(args, config, identity, train_rows, validation_rows, modules, device):
    """Train/resume only verified optimizer boundaries; validate the complete split."""
    from runtime import VestRuntime
    if not args.accept_adaptation:
        raise ValueError("Review proposed recipe/settings, then explicitly pass --accept-adaptation")
    if config["stage"] == "grpo" and not args.live_judge:
        raise ValueError("Real VEST GRPO requires --live-judge; mock scores are prohibited")
    profile_gate(args, identity, device)
    output = args.output
    identity_path = output / "IDENTITY.json"
    saved = None
    initial_state = {"step": 0, "epoch": 0, "offset": 0, "stage": config["stage"], "mode": "train", "phase": "validation" if config.get("evaluate_at_start", True) else "train"}
    if identity_path.exists():
        if not args.resume or json.loads(identity_path.read_text()) != identity:
            raise ValueError("Use --resume with unchanged run identity or a fresh output directory")
        try:
            saved = find_checkpoint(output, identity["key"])
        except FileNotFoundError:
            # A constructor or initial save may fail before any optimizer update.
            # Published corruption and evidence of training never use this path.
            prepare_initial_restart(output, identity, initial_state)
    elif args.resume:
        raise ValueError("Cannot resume an uninitialized run")
    else:
        atomic_json(identity_path, identity)
    state = saved[1] if saved else initial_state
    if saved:
        reconcile_outputs(output, state["step"])
    runtime = optimizer = judge = None
    checkpoint_initialized = saved is not None
    failure_phase = "runtime"
    failed = False
    try:
        atomic_json(output / "STATUS.json", {"status": "initializing", "phase": failure_phase,
                    "identity_key": identity["key"], "checkpoint_initialized": checkpoint_initialized})
        log_event(output, "training_initializing", phase=failure_phase, identity_key=identity["key"],
                  checkpoint_initialized=checkpoint_initialized)
        actual = runtime_config(config)
        initial = saved[0] if saved else config.get("initial_adapter_path")
        runtime = VestRuntime(actual, config["stage"], initial_adapter=initial,
                              log=lambda event, **fields: log_event(output, event, **fields))
        failure_phase = "optimizer"
        optimizer = optimizer_for(runtime, config)
        failure_phase = "judge"
        if config["stage"] == "grpo":
            judge_config = json.loads(Path(config["judge_config"]).read_text())
            judge = modules["judge_protocol"].CachedJudge(judge_config, output / "judge_cache", live=True)
            expected_model = json.loads(args.judge_profile.read_text())["model_returned"]
            if judge.returned_model is not None and judge.returned_model != expected_model:
                raise ValueError("Training judge revision differs from the measured API profile")
            if judge.returned_model is None:
                # Enforce the measured revision from the very first paid call;
                # the existing cache rejects any different returned model.
                judge.returned_model = expected_model
                atomic_json(output / "judge_cache" / "RETURNED_MODEL.json", {"model": expected_model})
        failure_phase = "checkpoint_restore" if saved else "checkpoint0"
        if saved:
            load_training_state(saved[0], optimizer, runtime.torch)
            log_event(output, "resume_recovered", step=state["step"], checkpoint=str(saved[0]))
        else:
            save_checkpoint(output, 0, runtime.model, optimizer, state, identity["key"], runtime.torch)
        checkpoint_initialized = True
        failure_phase = "training"
        if (output / "STOP_REQUEST.json").exists():
            (output / "STOP_REQUEST.json").unlink()
        plan = stage_plan(config, len(train_rows))
        total = plan["total_steps"]
        log_event(output, "training_started", stage=config["stage"], step=state["step"], total_steps=total, device=device,
                  recipe=config["warmup_recipe"], original_paper_reproduction=False)
        while state["step"] <= total:
            if state.get("phase") == "validation":
                report = full_validation(runtime, config, validation_rows, modules, output, state["step"], identity["key"])
                if report is None:
                    atomic_json(output / "STATUS.json", {"status": "interrupted", **state})
                    return
                state["phase"] = "train"
            if state["step"] == total:
                break
            ordered = stable_order(train_rows, config["seed"], state["epoch"])
            offset = state["offset"]
            batch = ordered[offset:offset + config["prompts_per_step"]]
            if not batch:
                raise ValueError("Invalid resume offset or exhausted epoch")
            runtime.torch.cuda.reset_peak_memory_stats()
            result = train_window(runtime, batch, config, optimizer, state["step"] + 1, modules,
                                  judge, output, identity["key"])
            state["step"] += 1
            state["offset"] += len(batch)
            epoch_end = state["offset"] == len(train_rows)
            if epoch_end:
                state["epoch"] += 1; state["offset"] = 0
            result.update(epoch=state["epoch"], next_offset=state["offset"], identity_key=identity["key"])
            atomic_json(output / "steps" / f"step-{state['step']:08d}.json", result)
            log_event(output, "step_completed", step=state["step"], total_steps=total, loss=result["loss"],
                      gradient_norm=result["gradient_norm"], seconds=result["seconds"], images=len(batch),
                      peak_allocated_gib=result["peak_allocated_gib"])
            # Only this isolated, explicitly bounded pilot may omit validation.
            validation_due = (False if config.get("run_purpose") == "coordinate_signal_pilot" else
                              state["step"] % config["eval_steps"] == 0 or epoch_end or state["step"] == total)
            if validation_due:
                state["phase"] = "validation"
            if validation_due or state["step"] == total or state["step"] % config["save_steps"] == 0 or stopped(output):
                save_checkpoint(output, state["step"], runtime.model, optimizer, state, identity["key"], runtime.torch)
            if stopped(output):
                atomic_json(output / "STATUS.json", {"status": "interrupted", **state})
                log_event(output, "training_interrupted", step=state["step"], checkpoint_saved=True)
                return
        # The epoch-end checkpoint was committed before validation. Validation
        # changes phase bookkeeping but no weights. Keep checkpoints immutable.
        verified = find_checkpoint(output, identity["key"])
        if verified is not None and verified[1]["step"] == state["step"]:
            checkpoint = verified[0]
        else:
            checkpoint = save_checkpoint(output, state["step"], runtime.model, optimizer, state, identity["key"], runtime.torch)
        final = output / "final_adapter"
        if not final.exists():
            temporary = output / ".final_adapter.tmp"
            if temporary.exists(): shutil.rmtree(temporary)
            temporary.mkdir()
            for p in checkpoint.iterdir():
                if p.name.startswith("adapter_model") or p.name == "adapter_config.json":
                    shutil.copy2(p, temporary / p.name)
            temporary.replace(final)
        if config["stage"] == "sft":
            report_path = output / "validation" / f"step-{state['step']:08d}" / "REPORT.json"
            atomic_json(output / "SFT_PROVENANCE.json", {"status": "complete", "stage": "vest_sft", "identity_key": identity["key"],
                "step": state["step"], "warmup_recipe": config["warmup_recipe"], "model_revision": config["model_revision"],
                "adapter": str(final), "adapter_hashes": adapter_hashes(final), "validation_report": str(report_path),
                "validation_report_sha256": file_sha256(report_path), "source_bboxes_supervised": False,
                "reasoning_data_authority": "external_teacher" if config["warmup_recipe"] == "external_teacher_v1" else "deterministic_source_template"})
        atomic_json(output / "STATUS.json", {"status": "complete", **state, "final_adapter": str(final)})
        log_event(output, "training_completed", step=state["step"], final_adapter=str(final))
    except Exception as exc:
        failed = True
        # Do not serialize possibly damaged optimizer/model tensors after an
        # update failure. Recovery rolls back to an already verified checkpoint.
        if optimizer is not None:
            try:
                optimizer.zero_grad(set_to_none=True)
            except Exception as cleanup_exc:
                log_event(output, "training_cleanup_failed", resource="optimizer_gradients", error_type=type(cleanup_exc).__name__)
        failure_status = {"status": "failed", "failure_phase": failure_phase, "identity_key": identity["key"],
                          "checkpoint_initialized": checkpoint_initialized,
                          "resume_from_verified_checkpoint": checkpoint_initialized}
        if checkpoint_initialized:
            failure_status["last_completed_step"] = state["step"]
        atomic_json(output / "STATUS.json", failure_status)
        log_event(output, "training_failed", failure_phase=failure_phase, checkpoint_initialized=checkpoint_initialized,
                  error_type=type(exc).__name__)
        raise
    finally:
        # Optimizers own parameter tensors; release this owner before CUDA cleanup.
        optimizer = None
        cleanup_error = None
        for name, resource in (("judge", judge), ("runtime", runtime)):
            if resource is not None:
                try:
                    resource.close()
                except Exception as cleanup_exc:
                    log_event(output, "training_cleanup_failed", resource=name, error_type=type(cleanup_exc).__name__)
                    cleanup_error = cleanup_error or cleanup_exc
        # Attempt every teardown, retaining the original initialization/update error.
        if cleanup_error is not None and not failed:
            raise cleanup_error


def main():
    """Expose CPU preflight, GPU tests and explicit train/resume commands."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("preflight", "profile", "verify-resume", "train", "stop"))
    ap.add_argument("--config", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--profile", type=Path)
    ap.add_argument("--resume-verification", type=Path)
    ap.add_argument("--judge-profile", type=Path)
    ap.add_argument("--profile-initial-adapter", type=Path)
    ap.add_argument("--smoke-token-cap", type=int)
    ap.add_argument("--allow-shared-gpu", action="store_true")
    ap.add_argument("--live-judge", action="store_true")
    ap.add_argument("--accept-adaptation", action="store_true")
    args = ap.parse_args()
    if args.mode == "stop":
        if not args.output.is_dir(): raise FileNotFoundError(args.output)
        atomic_json(args.output / "STOP_REQUEST.json", {"requested_by": "cooperative_cli"})
        print("Stop requested; current optimizer step/evaluation image will finish.", flush=True)
        return
    if args.config is None:
        ap.error("--config is required")
    if args.mode == "train" and (args.smoke_token_cap is not None or args.profile_initial_adapter is not None):
        ap.error("Probe overrides cannot be used for training")
    config = read_config(args.config)
    args.output = args.output.resolve()
    if args.mode == "train" and args.output != Path(config["output_dir"]):
        raise ValueError("Train output must equal the explicit configured output_dir")
    if args.mode in ("profile", "verify-resume") and args.output.exists():
        raise FileExistsError("Use a fresh probe output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)
    with RunLock(args.output):
        log_event(args.output, "command_started", mode=args.mode, stage=config["stage"])
        try:
            train_rows = load_rows(config, "train")
            validation_rows = load_rows(config, "validation")
            initializer = None
            try:
                initializer = verified_sft_initializer(config, args.profile_initial_adapter)
            except FileNotFoundError:
                if args.mode != "preflight": raise
                initializer = {"status": "awaiting_vest_sft_completion"}
            identity = build_identity(config, initializer)
            modules = load_preparation(config)
            if args.mode == "preflight":
                atomic_json(args.output / "PREFLIGHT.json", {"status": "ready" if initializer is None or initializer.get("status") == "complete" else "dependency_pending",
                    "identity": identity, "plan": stage_plan(config, len(train_rows)), "gpu_loaded": False,
                    "api_calls": 0, "train_count": len(train_rows), "validation_count": len(validation_rows)})
                log_event(args.output, "preflight_completed", gpu_loaded=False, api_calls=0)
                return
            device = gpu_guard(config, args.allow_shared_gpu)
            if args.mode == "profile":
                report = profile_run(args, config, identity, train_rows, modules, device, validation_rows)
            elif args.mode == "verify-resume":
                report = verify_resume_run(args, config, identity, train_rows, modules, device)
            else:
                report = train_run(args, config, identity, train_rows, validation_rows, modules, device)
            log_event(args.output, "command_completed", mode=args.mode, result_status=report.get("status") if report else None)
        except Exception as exc:
            # API SDK errors can include server body text. Never print chained
            # provider exceptions or credentials; cache events record safe codes.
            log_event(args.output, "command_failed", mode=args.mode, error_type=type(exc).__name__)
            raise RuntimeError(f"VEST {args.mode} failed ({type(exc).__name__}); inspect events.jsonl") from None


if __name__ == "__main__":
    main()
