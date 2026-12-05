"""Diagnose frozen VEST SFT coordinate rollouts on diverse train scenarios only.

The approved GRPO sampling settings remain unchanged. No optimizer, semantic
judge, held-out prediction, checkpoint selection or training launch is present.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_contract import POLICY_FIELDS, candidate_seed, load_rows, read_config
from legacy import load_preparation
from recovery import atomic_json, canonical_hash, file_sha256, log_event
from train import (adapter_hashes, build_identity, gpu_guard, runtime_config,
                   verified_sft_initializer)

VERSION = "vest-coordinate-rollout-diagnostic-v1"
SELECTION_SCHEME = "balanced_unique_train_scenario_hash_v1"
MAX_SAMPLES = 100
SAMPLING_STEP = 0
NA = "N/A"


def selection_rank(seed, kind, value):
    """Rank scenarios/images deterministically with unambiguous canonical values."""
    return canonical_hash([SELECTION_SCHEME, seed, kind, value])


def choose_rows(rows, samples=32, seed=20260917):
    """Choose equal label quotas and one image per distinct train scenario.

    Scenario labels are used only for this audit selection. Row order and global
    RNG state do not influence it, and no held-out or repeated-ID fallback exists.
    """
    if type(samples) is not int or samples < 2 or samples > MAX_SAMPLES or samples % 2:
        raise ValueError(f"Samples must be even and within 2..{MAX_SAMPLES}")
    if type(seed) is not int:
        raise ValueError("Selection seed must be an integer")
    groups = {label: defaultdict(list) for label in ("normal", "abnormal")}
    identifiers, scenario_labels = set(), {}
    for row in rows:
        identifier, reference = row.get("id"), row.get("reference", {})
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Invalid or duplicate train IDs")
        identifiers.add(identifier)
        if reference.get("split") != "train":
            raise ValueError("Coordinate diagnostic requires train only")
        label, scenario = reference.get("assessment"), reference.get("scenario")
        if label not in groups or not isinstance(scenario, str) or not scenario:
            raise ValueError("Valid train assessment/scenario required")
        if scenario in scenario_labels and scenario_labels[scenario] != label:
            raise ValueError("A scenario must have one frozen assessment")
        scenario_labels[scenario] = label
        groups[label][scenario].append(row)
    quota, selected = samples // 2, []
    for label in ("normal", "abnormal"):
        scenarios = sorted(groups[label], key=lambda value: (selection_rank(seed, "scenario", value), value))
        if len(scenarios) < quota:
            raise ValueError("Insufficient distinct train scenarios for balanced quotas")
        for scenario in scenarios[:quota]:
            selected.append(min(groups[label][scenario], key=lambda row: (selection_rank(seed, "image", row["id"]), row["id"])))
    return sorted(selected, key=lambda row: (selection_rank(seed, "presentation", row["id"]), row["id"]))


def policy_input(row):
    """Pass only approved policy fields; source labels/targets cannot reach sampling."""
    return {key: row[key] for key in sorted(POLICY_FIELDS)}


@contextmanager
def offline_environment(gpu):
    """Expose one GPU and force local Hugging Face loading for this command only."""
    if not isinstance(gpu, str) or not re.fullmatch(r"\d+", gpu):
        raise ValueError("--gpu must identify exactly one CUDA device")
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
        raise RuntimeError("Use a fresh process before selecting the CUDA device")
    settings = {"CUDA_VISIBLE_DEVICES": gpu, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def make_runtime(config, output):
    """Load completed SFT once in the runtime's single-policy role and freeze it."""
    from runtime import VestRuntime
    # The SFT runtime role avoids allocating an unused second reference model;
    # configuration, adapter, prompt and native G4 sampling stay unchanged.
    runtime = VestRuntime.__new__(VestRuntime)
    try:
        runtime.__init__(runtime_config(config), "sft", initial_adapter=config["initial_adapter_path"],
                         log=lambda event, **fields: log_event(output, event, **fields))
        runtime.model.requires_grad_(False)
        runtime.model.eval()
        return runtime
    except BaseException:
        # Failed construction may already own a backbone. Once Torch has been
        # assigned, VestRuntime.close can also release partially loaded objects.
        if hasattr(runtime, "torch"):
            runtime.close()
        raise


def weight_fingerprints(runtime):
    """Hash base/adapter tensors exactly with bounded 16 MiB CPU transfer chunks."""
    digests = {name: hashlib.sha256() for name in ("base", "adapter")}
    counts = Counter()
    for name, tensor in sorted(runtime.model.named_parameters()):
        kind = "adapter" if "lora_" in name else "base"
        if tensor.requires_grad or tensor.grad is not None:
            raise ValueError("Inference diagnostic requires all parameters/gradients frozen")
        digest = digests[kind]
        digest.update(canonical_hash([name, str(tensor.dtype), list(tensor.shape)]).encode())
        elements = max(1, (16 * 2**20) // tensor.element_size())
        for chunk in tensor.detach().reshape(-1).split(elements):
            cpu = chunk.cpu().contiguous()
            digest.update(cpu.view(runtime.torch.uint8).numpy().tobytes())
            del cpu
        counts[kind] += tensor.numel()
    if not all(counts[name] for name in digests):
        raise ValueError("Both a base model and a loaded LoRA adapter are required")
    return {kind: {"sha256": digest.hexdigest(), "parameters": counts[kind]} for kind, digest in digests.items()}


def candidate_diagnostic(sample, row, seed, index, modules, config):
    """Persist exact completion IDs and CPU rules without invented semantic scores."""
    ids = sample["ids"].tolist()
    if (sample.get("candidate_index") != index or sample.get("seed") != seed
            or sample.get("tokens") != len(ids) or not 1 <= len(ids) <= config["max_new_tokens"]
            or any(type(token) is not int or token < 0 for token in ids)):
        raise ValueError("Native candidate IDs/index/seed/token count mismatch")
    parsed = modules["vest_parser"].parse(sample["text"])
    rules = modules["reward_rules"].rule_rewards(sample["text"])
    return {"id": row["id"], "candidate_id": canonical_hash([VERSION, row["id"], seed, index]),
            "candidate_index": index, "seed": seed, "generated_ids": ids,
            "generated_ids_sha256": canonical_hash(ids), "generated_tokens": len(ids),
            "text": sample["text"], "terminated": sample["terminated"],
            "hit_token_budget": sample["hit_token_budget"], "rule_rewards": rules,
            "parsed": parsed, "semantic_rewards": NA, "total_reward": NA, "total_advantage": NA}


def group_diagnostic(row, records):
    """Measure population variance of each available raw rule within native G4."""
    components = {}
    for component in ("coordinate", "format"):
        values = [record["rule_rewards"][component] for record in records]
        components[component] = {"values": values, "mean": statistics.mean(values),
                                 "variance": statistics.pvariance(values),
                                 "zero_variance": len(set(values)) == 1}
    return {"id": row["id"], "source_scenario_audit_only": row["reference"]["scenario"],
            "source_assessment_audit_only": row["reference"]["assessment"],
            "candidate_ids": [record["candidate_id"] for record in records],
            "rule_components": components,
            "all_candidates_no_box": all(not record["parsed"]["boxes"] for record in records),
            "all_candidates_coordinate_reward_zero": all(record["rule_rewards"]["coordinate"] == 0 for record in records),
            "semantic_variance": NA, "total_reward_variance": NA, "total_advantages": NA}


def summary(records, groups):
    """Summarize observed rules, termination and lengths with explicit limitations."""
    tokens = [record["generated_tokens"] for record in records]
    count = len(records)
    return {"candidate_count": count, "group_count": len(groups),
            "coordinate_positive_count": sum(record["rule_rewards"]["coordinate"] > 0 for record in records),
            "coordinate_positive_rate": sum(record["rule_rewards"]["coordinate"] > 0 for record in records) / count,
            "parsed_box_count": sum(len(record["parsed"]["boxes"]) for record in records),
            "format_positive_rate": sum(record["rule_rewards"]["format"] > 0 for record in records) / count,
            "format_valid_rate": sum(record["parsed"]["format_valid"] for record in records) / count,
            "nonzero_variance_groups": {component: sum(not group["rule_components"][component]["zero_variance"] for group in groups)
                                        for component in ("coordinate", "format")},
            "all_candidates_no_box_groups": [group["id"] for group in groups if group["all_candidates_no_box"]],
            "all_candidates_coordinate_reward_zero_groups": [group["id"] for group in groups if group["all_candidates_coordinate_reward_zero"]],
            "terminated_count": sum(record["terminated"] for record in records),
            "terminated_rate": sum(record["terminated"] for record in records) / count,
            "hit_token_budget_count": sum(record["hit_token_budget"] for record in records),
            "generated_tokens": {"total": sum(tokens), "mean": statistics.mean(tokens), "min": min(tokens), "max": max(tokens)},
            "semantic_rewards": NA, "total_rewards": NA, "total_advantages": NA,
            "interpretation": "Numeric coordinate validity is not grounding correctness. Zero rule variance does not establish zero total-reward variance. Train audit only; no held-out performance or training-approval claim."}


def append_records(path, records):
    """Durably retain each completed group's responses if a later group fails."""
    with Path(path).open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def verify_disk_inputs(config_path, config, identity, initial_hashes):
    """Recheck immutable config/provenance, adapter and base-file bytes at completion."""
    checks = {"config_unchanged": file_sha256(config_path) == initial_hashes["config"],
              "provenance_unchanged": file_sha256(config["initial_adapter_provenance"]) == initial_hashes["provenance"],
              "adapter_files_unchanged": adapter_hashes(config["initial_adapter_path"]) == initial_hashes["adapter"],
              "base_files_unchanged": all(file_sha256(Path(config["model_path"]) / name) == digest
                                          for name, digest in identity["model_files"].items())}
    if not all(checks.values()):
        raise ValueError("Fixed base/adapter/config/provenance files changed during the diagnostic")
    return checks


def run(config_path, output, samples=32, gpu="1"):
    """Run one fresh, bounded inference audit and release GPU ownership on every exit."""
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Diagnostic output must be a fresh directory")
    config = read_config(config_path, stage="grpo")
    protected = ("prepared_data_dir", "preparation_code_dir", "original_dataset_dir", "model_path",
                 "initial_adapter_path", "reference_adapter_path", "output_dir", "teacher_data_dir",
                 "selected_source_targets_dir")
    for key in protected:
        if config.get(key) and (output == Path(config[key]).resolve() or Path(config[key]).resolve() in output.parents):
            raise ValueError(f"Output overlaps protected inputs/training output: {key}")
    selected = choose_rows(load_rows(config, "train"), samples, config["seed"])
    output.mkdir(parents=True, exist_ok=False)
    started, runtime = time.perf_counter(), None
    log_event(output, "coordinate_diagnostic_started", version=VERSION, split="train", samples=samples,
              candidates_per_group=config["num_generations"], gpu=gpu, actual_api_calls=0, optimizer_updates=0)
    status = {"status": "running", "version": VERSION, "split": "train", "requested_samples": samples,
              "completed_groups": 0, "actual_api_calls": 0, "optimizer_updates": 0,
              "model_selection_performed": False, "validation_test_predictions_created": 0}
    atomic_json(output / "STATUS.json", status)
    try:
        if config["num_generations"] != 4:
            raise ValueError("Frozen diagnostic requires native G4")
        initializer = verified_sft_initializer(config)
        identity = build_identity(config, initializer)
        initial_hashes = {"config": file_sha256(config_path),
                          "provenance": file_sha256(config["initial_adapter_provenance"]),
                          "adapter": adapter_hashes(config["initial_adapter_path"])}
        code = {str(Path(__file__).relative_to(ROOT)): file_sha256(__file__)}
        selection = {"scheme": SELECTION_SCHEME, "seed": config["seed"], "split": "train",
                     "requested_samples": samples, "selected": [{"id": row["id"],
                     "scenario_audit_only": row["reference"]["scenario"],
                     "assessment_audit_only": row["reference"]["assessment"],
                     "image_sha256": row["image_sha256"], "policy_input_sha256": canonical_hash(policy_input(row))}
                     for row in selected], "source_scenario_is_policy_input": False}
        selection_hash = canonical_hash(selection)
        atomic_json(output / "SELECTION.json", {**selection, "canonical_sha256": selection_hash})
        diagnostic_identity = {"parent_identity": identity, "input_hashes": initial_hashes,
                               "diagnostic_code_sha256": code, "selection_sha256": selection_hash,
                               "sampling_step": SAMPLING_STEP, "sampling_seed_scheme": config["sampling_seed_scheme"]}
        identity_key = canonical_hash(diagnostic_identity)
        atomic_json(output / "IDENTITY.json", {"key": identity_key, **diagnostic_identity})
        modules = load_preparation(config)
        log_event(output, "coordinate_inputs_verified", identity_key=identity_key, selection_sha256=selection_hash,
                  selected_ids=[row["id"] for row in selected], unique_scenarios=len(selected),
                  label_counts=dict(Counter(row["reference"]["assessment"] for row in selected)))
        with offline_environment(gpu):
            device = gpu_guard(config, allow_shared=False)
            import torch
            torch.cuda.reset_peak_memory_stats()
            load_started = time.perf_counter()
            runtime = make_runtime(config, output)
            runtime.torch.cuda.synchronize()
            load_seconds = time.perf_counter() - load_started
            load_peak = {"allocated_gib": runtime.torch.cuda.max_memory_allocated() / 2**30,
                         "reserved_gib": runtime.torch.cuda.max_memory_reserved() / 2**30}
            weights_before = weight_fingerprints(runtime)
            log_event(output, "coordinate_frozen_weights_verified", weights=weights_before, load_seconds=load_seconds)
            runtime.torch.cuda.reset_peak_memory_stats()
            generation_started = time.perf_counter()
            records, groups, generation_seconds = [], [], 0.0
            for index, row in enumerate(selected, 1):
                seed = candidate_seed(config["seed"], SAMPLING_STEP, row["id"])
                begin = time.perf_counter()
                with runtime.torch.inference_mode():
                    candidates = runtime.sample(policy_input(row), seed, count=config["num_generations"])
                runtime.torch.cuda.synchronize()
                seconds = time.perf_counter() - begin
                if len(candidates) != config["num_generations"]:
                    raise ValueError("Native sampler returned an incomplete G4 group")
                for candidate in candidates:
                    if runtime.processor.tokenizer.decode(candidate["ids"], skip_special_tokens=True) != candidate["text"]:
                        raise ValueError("Generated completion IDs and decoded text differ")
                group_records = [candidate_diagnostic(candidate, row, seed, position, modules, config)
                                 for position, candidate in enumerate(candidates)]
                group = {**group_diagnostic(row, group_records), "sampling_seconds": seconds}
                append_records(output / "responses.jsonl", group_records)
                append_records(output / "groups.jsonl", [group])
                records.extend(group_records)
                groups.append(group)
                generation_seconds += seconds
                status.update(completed_groups=index, completed_candidates=len(records))
                atomic_json(output / "STATUS.json", status)
                log_event(output, "coordinate_group_completed", completed=index, total=samples, id=row["id"],
                          seconds=seconds, coordinate_values=group["rule_components"]["coordinate"]["values"],
                          format_values=group["rule_components"]["format"]["values"],
                          all_candidates_no_box=group["all_candidates_no_box"])
                del candidates
            inference_wall_seconds = time.perf_counter() - generation_started
            peak = {"allocated_gib": runtime.torch.cuda.max_memory_allocated() / 2**30,
                    "reserved_gib": runtime.torch.cuda.max_memory_reserved() / 2**30}
            weights_after = weight_fingerprints(runtime)
            if weights_before != weights_after:
                raise ValueError("Fixed base/adapter tensor bytes changed during inference")
            unchanged = verify_disk_inputs(config_path, config, identity, initial_hashes)
            report = {**status, "status": "complete", "identity_key": identity_key,
                      "selection_sha256": selection_hash, "selected_ids": [row["id"] for row in selected],
                      "label_counts": dict(Counter(row["reference"]["assessment"] for row in selected)),
                      "unique_scenarios": len({row["reference"]["scenario"] for row in selected}),
                      "native_g4": True, "max_new_tokens": config["max_new_tokens"],
                      "sampling": {key: config[key] for key in ("num_generations", "temperature", "top_p", "top_k", "max_context_tokens", "max_new_tokens", "min_pixels", "max_pixels")},
                      "device": device, "weights_before": weights_before, "weights_after": weights_after,
                      "fixed_base_and_adapter_tensors_unchanged": True, **unchanged,
                      "single_sft_model_load": True, "reference_model_loaded": False,
                      "runtime_role": "sft_single_policy_inference_with_completed_adapter",
                      "summary": summary(records, groups),
                      "profile": {"load_seconds": load_seconds, "load_peak_gib": load_peak,
                                  "generation_seconds": generation_seconds, "inference_wall_seconds": inference_wall_seconds,
                                  "inference_peak_gib": peak, "seconds_per_group": generation_seconds / samples,
                                  "generated_tokens_per_second": sum(r["generated_tokens"] for r in records) / generation_seconds},
                      "seconds": time.perf_counter() - started,
                      "outputs_sha256": {name: file_sha256(output / name) for name in ("responses.jsonl", "groups.jsonl", "SELECTION.json", "IDENTITY.json")}}
            atomic_json(output / "REPORT.json", report)
            status.update(status="complete", report_sha256=file_sha256(output / "REPORT.json"))
            atomic_json(output / "STATUS.json", status)
            log_event(output, "coordinate_diagnostic_completed", status="complete", seconds=report["seconds"],
                      coordinate_positive_rate=report["summary"]["coordinate_positive_rate"],
                      nonzero_variance_groups=report["summary"]["nonzero_variance_groups"],
                      fixed_base_and_adapter_tensors_unchanged=True)
            return report
    except BaseException as exc:
        status.update(status="failed", error_type=type(exc).__name__, seconds=time.perf_counter() - started)
        atomic_json(output / "STATUS.json", status)
        log_event(output, "coordinate_diagnostic_failed", error_type=type(exc).__name__, completed=status["completed_groups"])
        raise
    finally:
        if runtime is not None:
            runtime.close()


def main(argv=None):
    """Expose only frozen-config inference controls; defaults are 32 images/GPU 1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32, help="Even number of distinct train scenarios, 2..100")
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args(argv)
    return run(args.config, args.output, args.samples, args.gpu)


if __name__ == "__main__":
    main()
