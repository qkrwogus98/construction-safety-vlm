"""Generate fixed stochastic rollout groups and measure verifier signal only.

This program loads the final SFT policy but performs no backward pass, optimizer
step, policy update, or dual update. Each rollout is saved immediately so a
long 200 x G run can resume without changing sample or rollout seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .io_utils import (
    configure_logging,
    read_json,
    read_jsonl,
    read_review_csv,
    sha256,
    utc_now,
    write_json,
    write_json_atomic,
    write_jsonl,
)
from .legacy_adapter import FrozenV5Matcher
from .masked_stats import masked_group_normalize
from .offline import COMPONENT_ROLES, OBJECTIVE_COMPONENTS, score_one
from .schemas import RewardResult


STOP_REQUESTED = False
TRAINING_COMPONENTS = tuple(
    name for name, role in COMPONENT_ROLES.items() if role in {"objective", "constraint"}
)


def request_stop(signum: int, _frame: Any) -> None:
    """Request a clean stop after the current generated response is saved."""
    global STOP_REQUESTED
    STOP_REQUESTED = True


def canonical_hash(value: Any) -> str:
    """Hash nested JSON independently of whitespace and key order."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rollout_seed(base_seed: int, sample_id: str, rollout_index: int) -> int:
    """Derive an independent deterministic CUDA seed for one response."""
    payload = f"{base_seed}:{sample_id}:{rollout_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def select_balanced_rows(
    dataset_rows: list[dict[str, Any]],
    panel_ids: list[str],
    count: int,
) -> list[dict[str, Any]]:
    """Select an equal Normal/Abnormal prefix from the frozen 200-ID panel."""
    if count <= 0 or count % 2:
        raise ValueError("--samples must be a positive even number")
    if len(panel_ids) != len(set(panel_ids)):
        raise ValueError("Selection manifest contains duplicate IDs")
    by_id = {row["id"]: row for row in dataset_rows}
    if len(by_id) != len(dataset_rows):
        raise ValueError("Dataset contains duplicate IDs")
    missing = [sample_id for sample_id in panel_ids if sample_id not in by_id]
    if missing:
        raise ValueError(f"Panel IDs absent from validation: {missing[:5]}")
    ordered = [by_id[sample_id] for sample_id in panel_ids]
    quota = count // 2
    selected: list[dict[str, Any]] = []
    for assessment in ("normal", "abnormal"):
        pool = [row for row in ordered if row.get("assessment") == assessment]
        if len(pool) < quota:
            raise ValueError(f"Frozen panel has fewer than {quota} {assessment} samples")
        selected.extend(pool[:quota])
    if len(selected) != count or len({row["id"] for row in selected}) != count:
        raise AssertionError("Balanced selection failed")
    return selected


def _verify_locked_inputs(config: dict[str, Any]) -> dict[str, str]:
    """Reject changed datasets, adapter files, configs, or verifier dependencies."""
    actual: dict[str, str] = {}
    for item in config["locked_files"]:
        path = Path(item["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256(path)
        if digest != item["sha256"]:
            raise ValueError(f"Locked file changed: {path}")
        actual[str(path)] = digest
    return actual


def build_preflight(config: dict[str, Any], samples: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate immutable inputs and return the exact selected membership."""
    locked = _verify_locked_inputs(config)
    rows = read_jsonl(Path(config["validation_jsonl"]))
    panel = read_json(Path(config["selection_manifest"]))
    panel_ids = panel.get("ids")
    if not isinstance(panel_ids, list) or len(panel_ids) != 200:
        raise ValueError("Expected an explicit frozen 200-ID validation panel")
    selected = select_balanced_rows(rows, panel_ids, samples)
    counts = Counter(row["assessment"] for row in selected)
    review_path = Path(config["review_csv"]) if config.get("review_csv") else None
    reviews = read_review_csv(review_path)
    reviewability_counts = Counter(
        (value.get("reviewability") or "missing").strip().casefold() for value in reviews.values()
    )
    report = {
        "protocol": "reviewability_aware_rollout_variance_v1",
        "locked_files_sha256": locked,
        "validation_rows": len(rows),
        "frozen_panel_count": len(panel_ids),
        "selected_count": len(selected),
        "assessment_counts": dict(counts),
        "selected_ids": [row["id"] for row in selected],
        "num_generations": config["num_generations"],
        "planned_rollouts": len(selected) * config["num_generations"],
        "review_csv": str(review_path) if review_path else None,
        "review_csv_sha256": sha256(review_path) if review_path else None,
        "review_rows": len(reviews),
        "reviewability_counts": dict(reviewability_counts),
        "sampling": {
            "seed": config["seed"],
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "top_k": config["top_k"],
            "max_new_tokens": config["max_new_tokens"],
        },
        "training_operations": {
            "backward": False,
            "optimizer_step": False,
            "lambda_update": False,
        },
    }
    return report, selected


def _component_result(value: dict[str, Any]) -> RewardResult:
    """Reconstruct a typed reward from a stored rollout JSON record."""
    return RewardResult(
        value=value["value"],
        valid=value["valid"],
        reason=value["reason"],
        role=value["role"],
        details=value.get("details", {}),
    )


def analyze_complete_groups(
    groups: list[list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Measure component-wise group variation without combining raw reward scales."""
    group_rows: list[dict[str, Any]] = []
    component_status: dict[str, Counter[str]] = {
        name: Counter() for name in COMPONENT_ROLES
    }
    component_values: dict[str, list[float]] = {name: [] for name in COMPONENT_ROLES}
    groups_with_any_objective_signal = 0
    groups_with_any_training_signal = 0
    for group in groups:
        sample_id = group[0]["id"]
        diagnostics: dict[str, Any] = {}
        for component in COMPONENT_ROLES:
            rewards = [_component_result(row["scores"]["rewards"][component]) for row in group]
            normalized = masked_group_normalize(rewards)
            diagnostics[component] = normalized.to_dict()
            component_status[component][normalized.status] += 1
            component_values[component].extend(
                float(reward.value) for reward in rewards if reward.valid
            )
        any_signal = any(
            diagnostics[name]["status"] == "ok" for name in OBJECTIVE_COMPONENTS
        )
        any_training_signal = any(
            diagnostics[name]["status"] == "ok" for name in TRAINING_COMPONENTS
        )
        groups_with_any_objective_signal += int(any_signal)
        groups_with_any_training_signal += int(any_training_signal)
        group_rows.append(
            {
                "id": sample_id,
                "scenario": group[0].get("scenario"),
                "rollouts": len(group),
                "any_objective_signal": any_signal,
                "any_training_signal": any_training_signal,
                "components": diagnostics,
            }
        )

    count = len(groups)
    component_summary: dict[str, Any] = {}
    for component in COMPONENT_ROLES:
        statuses = component_status[component]
        values = component_values[component]
        no_signal = sum(statuses[key] for key in ("all_invalid", "single_valid", "zero_variance"))
        component_summary[component] = {
            "role": COMPONENT_ROLES[component],
            "group_count": count,
            "status_counts": dict(statuses),
            "signal_group_count": statuses["ok"],
            "signal_group_rate": statuses["ok"] / count if count else None,
            "zero_variance_group_count": statuses["zero_variance"],
            "zero_variance_group_rate": statuses["zero_variance"] / count if count else None,
            "all_invalid_group_count": statuses["all_invalid"],
            "all_invalid_group_rate": statuses["all_invalid"] / count if count else None,
            "no_learning_signal_group_count": no_signal,
            "no_learning_signal_group_rate": no_signal / count if count else None,
            "valid_value_count": len(values),
            "valid_value_mean": sum(values) / len(values) if values else None,
        }
    signal_summary = {
        "group_count": count,
        "groups_with_any_objective_signal": groups_with_any_objective_signal,
        "groups_with_any_objective_signal_rate": (
            groups_with_any_objective_signal / count if count else None
        ),
        "groups_with_any_training_signal": groups_with_any_training_signal,
        "groups_with_any_training_signal_rate": (
            groups_with_any_training_signal / count if count else None
        ),
    }
    return group_rows, {"components": component_summary, "group_signal": signal_summary}


def _reset_rope(model: Any) -> None:
    """Clear cached Qwen multimodal position offsets between independent samples."""
    base = model.get_base_model()
    if hasattr(base.model, "rope_deltas"):
        base.model.rope_deltas = None


def _set_rollout_rng(seed: int) -> None:
    """Reset Python, NumPy, CPU Torch, and CUDA RNGs for one rollout."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _gpu_snapshot() -> dict[str, Any]:
    """Capture current compute processes without failing the experiment on NVML errors."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def _load_policy(config: dict[str, Any]) -> tuple[Any, Any, Any, Any, float]:
    """Load the pinned Qwen base, final SFT LoRA, processor, and image helpers."""
    import torch
    from peft import PeftModel
    from transformers import Qwen3VLForConditionalGeneration

    sft_dir = Path(config["sft_code"]).resolve()
    if str(sft_dir) not in sys.path:
        sys.path.insert(0, str(sft_dir))
    from common import chat  # type: ignore[import-not-found]
    from modeling import load_image, load_processor  # type: ignore[import-not-found]

    source_config = read_json(Path(config["sft_config"]))
    started = time.perf_counter()
    processor = load_processor(source_config)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        source_config["model_path"],
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=source_config["attention_implementation"],
    )
    model = PeftModel.from_pretrained(base, config["adapter_path"], is_trainable=False)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    for value in model.peft_config.values():
        value.lora_dropout = 0.0
    model.requires_grad_(False)
    model.config.use_cache = True
    model.to("cuda").eval()
    torch.cuda.synchronize()
    return model, processor, chat, load_image, time.perf_counter() - started


def _prompt_inputs(processor: Any, chat: Any, load_image: Any, row: dict[str, Any]) -> Any:
    """Encode only the approved image and question; never expose reference labels."""
    prompt = processor.apply_chat_template(
        chat(row, False), tokenize=False, add_generation_prompt=True
    )
    return processor(text=[prompt], images=[load_image(row)], return_tensors="pt").to("cuda")


def _generate_one(
    model: Any,
    processor: Any,
    prefix: Any,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Generate one sampled response and record time, termination, and CUDA memory."""
    import torch
    from transformers import GenerationConfig

    _set_rollout_rng(seed)
    _reset_rope(model)
    generation_config = GenerationConfig(
        do_sample=True,
        temperature=config["temperature"],
        top_p=config["top_p"],
        top_k=config["top_k"],
        repetition_penalty=1.0,
        max_new_tokens=config["max_new_tokens"],
        use_cache=True,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**prefix, generation_config=generation_config)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    ids = generated[0, prefix["input_ids"].shape[1] :]
    if ids.numel() == 0:
        raise ValueError("Model produced an empty rollout")
    eos = generation_config.eos_token_id
    eos_values = eos if isinstance(eos, list) else [eos]
    terminated = int(ids[-1]) in eos_values
    return {
        "answer": processor.tokenizer.decode(ids, skip_special_tokens=True),
        "generated_tokens": int(ids.numel()),
        "terminated": terminated,
        "hit_token_budget": int(ids.numel()) >= config["max_new_tokens"] and not terminated,
        "generation_seconds": elapsed,
        "cuda_allocated_gib": torch.cuda.memory_allocated() / 2**30,
        "cuda_reserved_gib": torch.cuda.memory_reserved() / 2**30,
        "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def _runtime_identity(config: dict[str, Any], preflight: dict[str, Any]) -> dict[str, Any]:
    """Freeze code, data membership, packages, GPU, and sampling settings for resume."""
    import torch

    project = Path(__file__).resolve().parents[1]
    code_files = sorted((project / "evidence_grpo").glob("*.py"))
    packages = {}
    for name in ("torch", "transformers", "peft", "numpy", "Pillow"):
        packages[name] = importlib.metadata.version(name)
    return {
        "protocol": preflight["protocol"],
        "config": config,
        "selected_ids": preflight["selected_ids"],
        "locked_files_sha256": preflight["locked_files_sha256"],
        "review_csv_sha256": preflight["review_csv_sha256"],
        "code_sha256": {path.name: sha256(path) for path in code_files},
        "packages": packages,
        "python": sys.version,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }


def _configure_torch(config: dict[str, Any]) -> None:
    """Apply deterministic single-GPU settings before loading the model."""
    import torch

    if os.environ.get("PYTHONHASHSEED") != str(config["seed"]):
        raise ValueError("Set PYTHONHASHSEED to the configured seed")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 support is required")
    torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def run(args: argparse.Namespace) -> int:
    """Run preflight or resumable rollout generation and publish variance diagnostics."""
    config = read_json(args.config)
    if config["num_generations"] < 4:
        raise ValueError("Variance diagnosis requires num_generations >= 4")
    preflight, selected = build_preflight(config, args.samples)
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(f"Output exists; pass --resume or choose a new path: {output}")
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output / "run.log")
    if args.preflight_only:
        write_json_atomic(output / "PREFLIGHT.json", preflight)
        logger.info("preflight_complete | %s", json.dumps(preflight, sort_keys=True))
        return 0

    _configure_torch(config)
    import torch

    identity = _runtime_identity(config, preflight)
    identity_hash = canonical_hash(identity)
    identity_path = output / "identity.json"
    if args.resume:
        if not identity_path.is_file() or read_json(identity_path) != identity:
            raise ValueError("Resume identity differs in code, data, packages, GPU, or sampling")
    else:
        write_json_atomic(identity_path, identity)
        write_json_atomic(output / "selection.json", preflight)
    rollout_dir = output / "rollouts"
    rollout_dir.mkdir(exist_ok=True)
    matcher = FrozenV5Matcher(Path(config["sft_code"]))
    reviews = read_review_csv(Path(config["review_csv"])) if config.get("review_csv") else {}
    before_gpu = _gpu_snapshot()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    logger.info(
        "rollout_run_started | samples=%d generations=%d output=%s",
        len(selected),
        config["num_generations"],
        output,
    )
    model, processor, chat, load_image, load_seconds = _load_policy(config)
    after_load_gpu = _gpu_snapshot()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    generated_this_invocation = 0
    total_planned = len(selected) * config["num_generations"]
    stop = False
    for sample_index, row in enumerate(selected, start=1):
        if sha256(Path(row["image"])) != row["image_sha256"]:
            raise ValueError(f"Image changed since dataset export: {row['id']}")
        prefix = _prompt_inputs(processor, chat, load_image, row)
        if prefix["input_ids"].shape[1] + config["max_new_tokens"] > config["max_length"]:
            raise ValueError(f"Prompt plus generation budget exceeds context for {row['id']}")
        sample_dir = rollout_dir / f"{sample_index:03d}_{row['id']}"
        sample_dir.mkdir(exist_ok=True)
        for rollout_index in range(1, config["num_generations"] + 1):
            path = sample_dir / f"rollout_{rollout_index:02d}.json"
            seed = rollout_seed(config["seed"], row["id"], rollout_index)
            if path.exists():
                stored = read_json(path)
                if (
                    stored.get("identity_hash") != identity_hash
                    or stored.get("id") != row["id"]
                    or stored.get("rollout_index") != rollout_index
                    or stored.get("seed") != seed
                ):
                    raise ValueError(f"Stored rollout identity mismatch: {path}")
                continue
            generated = _generate_one(model, processor, prefix, config, seed)
            scores = score_one(
                {"id": row["id"], "answer": generated["answer"]},
                row,
                reviews.get(row["id"]),
                matcher,
            )
            record = {
                "identity_hash": identity_hash,
                "id": row["id"],
                "scenario": row.get("scenario"),
                "assessment": row["assessment"],
                "sample_index": sample_index,
                "rollout_index": rollout_index,
                "seed": seed,
                **generated,
                "scores": scores,
            }
            write_json_atomic(path, record)
            generated_this_invocation += 1
            completed = sum(1 for _ in rollout_dir.glob("*/rollout_*.json"))
            write_json_atomic(
                output / "progress.json",
                {
                    "updated_at_utc": utc_now(),
                    "completed_rollouts": completed,
                    "planned_rollouts": total_planned,
                    "last_id": row["id"],
                    "last_rollout": rollout_index,
                },
            )
            logger.info(
                "rollout_saved | sample=%d/%d rollout=%d/%d id=%s tokens=%d seconds=%.3f",
                sample_index,
                len(selected),
                rollout_index,
                config["num_generations"],
                row["id"],
                generated["generated_tokens"],
                generated["generation_seconds"],
            )
            if STOP_REQUESTED:
                stop = True
                break
        del prefix
        if stop:
            break

    elapsed = time.perf_counter() - started
    saved = [read_json(path) for path in sorted(rollout_dir.glob("*/rollout_*.json"))]
    by_id: dict[str, list[dict[str, Any]]] = {}
    for record in saved:
        by_id.setdefault(record["id"], []).append(record)
    complete_groups = [
        sorted(group, key=lambda value: value["rollout_index"])
        for group in by_id.values()
        if len(group) == config["num_generations"]
    ]
    group_rows, variance_analysis = analyze_complete_groups(complete_groups)
    write_jsonl(output / "group_diagnostics.jsonl", group_rows)
    generation_times = [row["generation_seconds"] for row in saved]
    completed = len(saved)
    remaining = total_planned - completed
    mean_generation = sum(generation_times) / len(generation_times) if generation_times else None
    summary = {
        "protocol": preflight["protocol"],
        "identity_hash": identity_hash,
        "completed": completed == total_planned,
        "stop_requested": stop,
        "selected_samples": len(selected),
        "num_generations": config["num_generations"],
        "planned_rollouts": total_planned,
        "saved_rollouts": completed,
        "complete_groups": len(complete_groups),
        "generated_this_invocation": generated_this_invocation,
        "terminated_count": sum(bool(row["terminated"]) for row in saved),
        "hit_token_budget_count": sum(bool(row["hit_token_budget"]) for row in saved),
        "full_structure_valid_count": sum(
            bool(row["scores"]["parsed"]["full_structure_valid"]) for row in saved
        ),
        "components": variance_analysis["components"],
        "group_signal": variance_analysis["group_signal"],
        "objective_components": list(OBJECTIVE_COMPONENTS),
        "training_components": list(TRAINING_COMPONENTS),
        "situation_bbox_in_objective": "situation_bbox_center" in OBJECTIVE_COMPONENTS,
        "runtime": {
            "model_load_seconds": load_seconds,
            "generation_loop_seconds_this_invocation": elapsed,
            "mean_saved_rollout_generation_seconds": mean_generation,
            "estimated_remaining_generation_seconds": (
                remaining * mean_generation if mean_generation is not None else None
            ),
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        },
        "gpu_context": {
            "before_model_load": before_gpu,
            "after_model_load": after_load_gpu,
            "after_generation": _gpu_snapshot(),
            "cuda_memory_fraction": config["cuda_memory_fraction"],
        },
        "training_operations": preflight["training_operations"],
    }
    write_json_atomic(output / "summary.json", summary)
    logger.info(
        "rollout_run_complete | completed=%s rollouts=%d/%d groups=%d elapsed=%.3f",
        summary["completed"],
        completed,
        total_planned,
        len(complete_groups),
        elapsed,
    )
    return 0 if summary["completed"] else 3


def build_parser() -> argparse.ArgumentParser:
    """Define preflight, fresh-run, and exact-resume command arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=int, required=True, choices=(2, 20, 200))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    """CLI entry point that reports failures as structured JSON before re-raising."""
    args = build_parser().parse_args()
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    try:
        raise SystemExit(run(args))
    except Exception as exc:
        print(
            json.dumps(
                {"event": "rollout_variance_failed", "error": type(exc).__name__, "reason": str(exc)},
                ensure_ascii=False,
            ),
            flush=True,
        )
        raise


if __name__ == "__main__":
    main()
