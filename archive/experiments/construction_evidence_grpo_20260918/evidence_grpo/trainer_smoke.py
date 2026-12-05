"""Run a five-step direct-PyTorch smoke test for evidence-constrained GRPO."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

from .constraints import DualConstraint
from .io_utils import configure_logging, read_json, read_jsonl, read_review_csv, sha256, write_json_atomic
from .legacy_adapter import FrozenV5Matcher
from .masked_stats import masked_group_normalize
from .offline import OBJECTIVE_COMPONENTS, score_one
from .policy_objective import grpo_loss
from .schemas import RewardResult
from .training_math import combine_separated_advantages

STOP_REQUESTED = False


def request_stop(_signum: int, _frame: Any) -> None:
    """Request a clean stop after the current optimizer step is checkpointed."""
    global STOP_REQUESTED
    STOP_REQUESTED = True


def canonical_hash(value: Any) -> str:
    """Hash nested JSON independently of key order and whitespace."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def rollout_seed(base_seed: int, step: int, sample_id: str, rollout: int) -> int:
    """Derive a deterministic independent seed for one freshly sampled response."""
    payload = f"{base_seed}:{step}:{sample_id}:{rollout}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def _reward(value: dict[str, Any]) -> RewardResult:
    """Restore one serialized verifier result as a typed masked reward."""
    return RewardResult(value["value"], value["valid"], value["reason"], value["role"], value.get("details", {}))


def select_smoke_rows(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Select a deterministic balanced train-only panel and interleave its classes."""
    if count <= 0 or count % 2:
        raise ValueError("Smoke sample count must be positive and even")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Training data contains duplicate IDs")
    selected: dict[str, list[dict[str, Any]]] = {}
    for label in ("normal", "abnormal"):
        pool = [row for row in rows if row.get("assessment") == label]
        pool.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest())
        selected[label] = pool[: count // 2]
        if len(selected[label]) != count // 2:
            raise ValueError(f"Not enough {label} training samples")
    return [row for pair in zip(selected["normal"], selected["abnormal"]) for row in pair]


def _locked_inputs(config: dict[str, Any]) -> dict[str, str]:
    """Reject any data, model, or reused backend file that changed since configuration."""
    actual = {}
    for item in config["locked_files"]:
        path = Path(item["path"])
        digest = sha256(path)
        if digest != item["sha256"]:
            raise ValueError(f"Locked file changed: {path}")
        actual[str(path)] = digest
    return actual


def _load_backend(config: dict[str, Any]) -> Any:
    """Load the previously GPU-tested Qwen multimodal input and log-prob helpers."""
    for path in (config["sft_code"], config["training_backend"]):
        if path not in sys.path:
            sys.path.insert(0, path)
    import train_grpo as backend  # type: ignore[import-not-found]

    return backend


def _configure_torch(config: dict[str, Any]) -> None:
    """Apply the same deterministic single-GPU policy as the validated backend."""
    import torch
    from transformers import set_seed

    if os.environ.get("PYTHONHASHSEED") != str(config["seed"]):
        raise ValueError("Set PYTHONHASHSEED to the configured seed")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], 0)
    set_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def _save_checkpoint(
    output: Path,
    model: Any,
    optimizer: Any,
    backend: Any,
    dual: DualConstraint,
    step: int,
    identity_hash: str,
) -> Path:
    """Atomically save adapter, optimizer, RNG, λ, and a checksum marker."""
    import torch

    target = output / f"checkpoint-{step}"
    if target.exists():
        return target
    temporary = output / f".checkpoint-{step}-{time.time_ns()}"
    temporary.mkdir()
    model.save_pretrained(temporary, safe_serialization=True)
    torch.save(
        {"step": step, "optimizer": optimizer.state_dict(), "rng": backend.capture_rng(), "lambda": dual.lambda_value},
        temporary / "state.pt",
    )
    files = {path.name: sha256(path) for path in temporary.iterdir() if path.is_file()}
    write_json_atomic(temporary / "COMPLETE.json", {"step": step, "identity": identity_hash, "files": files})
    temporary.rename(target)
    write_json_atomic(output / "LATEST.json", {"checkpoint": target.name, "step": step})
    return target


def _verify_checkpoint(path: Path, identity_hash: str) -> int:
    """Reject incomplete, corrupted, or foreign checkpoints before resume."""
    marker = read_json(path / "COMPLETE.json")
    if marker["identity"] != identity_hash or path.name != f"checkpoint-{marker['step']}":
        raise ValueError("Checkpoint identity mismatch")
    for name, digest in marker["files"].items():
        if Path(name).name != name or sha256(path / name) != digest:
            raise ValueError("Checkpoint checksum mismatch")
    return int(marker["step"])


def _identity(config: dict[str, Any], selected: list[dict[str, Any]], locked: dict[str, str]) -> dict[str, Any]:
    """Freeze code, packages, GPU, data membership, and every mathematical setting."""
    import torch

    project = Path(__file__).resolve().parents[1]
    return {
        "protocol": config["protocol"],
        "config": config,
        "selected_ids": [row["id"] for row in selected],
        "locked_files_sha256": locked,
        "code_sha256": {path.name: sha256(path) for path in sorted((project / "evidence_grpo").glob("*.py"))},
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy", "Pillow")},
        "python": sys.version,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }


def run(args: argparse.Namespace) -> int:
    """Run preflight or a resumable five-step optimizer smoke test."""
    config = read_json(args.config)
    if (config["temperature"], config["top_p"], config["top_k"]) != (1.0, 1.0, 0):
        raise ValueError("Validated backend requires unwarped sampling: temperature=1, top_p=1, top_k=0")
    if args.stop_after is not None and not 0 < args.stop_after <= config["steps"]:
        raise ValueError("--stop-after must lie within the configured smoke horizon")
    target = config["accuracy_baseline"] - config["accuracy_tolerance"]
    if not 0 <= target <= 1:
        raise ValueError("Derived accuracy target must lie in [0,1]")
    if set(config["objective_weights"]) != set(OBJECTIVE_COMPONENTS):
        raise ValueError("objective_weights must enumerate every objective component")
    locked = _locked_inputs(config)
    rows = read_jsonl(Path(config["train_jsonl"]))
    count = config["steps"] * config["prompts_per_step"]
    selected = select_smoke_rows(rows, count, config["seed"])
    preflight = {
        "protocol": config["protocol"], "train_rows": len(rows), "selected_count": len(selected),
        "selected_ids": [row["id"] for row in selected], "assessment_counts": {label: sum(row["assessment"] == label for row in selected) for label in ("normal", "abnormal")},
        "planned_rollouts": count * config["num_generations"], "accuracy_target": target,
        "training_operations": {"backward": True, "optimizer_step": True, "lambda_update": True},
    }
    output = args.output.resolve()
    if args.preflight_only:
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        write_json_atomic(output / "PREFLIGHT.json", preflight)
        return 0
    if output.exists() and not args.resume:
        raise FileExistsError(f"Output exists; choose a new path or pass --resume: {output}")

    _configure_torch(config)
    import torch

    backend = _load_backend(config)
    from modeling import SingleImageCollator, audit_training_scope, load_processor  # type: ignore[import-not-found]
    identity = _identity(config, selected, locked)
    identity_hash = canonical_hash(identity)
    output.mkdir(parents=True, exist_ok=True)
    (output / "steps").mkdir(exist_ok=True)
    logger = configure_logging(output / "run.log")
    source_config = read_json(Path(config["sft_config"]))
    processor = load_processor(source_config)
    collator = SingleImageCollator(processor, source_config["max_length"])
    start_step, resume_state = 0, None
    adapter = Path(config["adapter_path"])
    if args.resume:
        if read_json(output / "identity.json") != identity:
            raise ValueError("Resume identity differs in code, data, packages, GPU, or configuration")
        adapter = output / read_json(output / "LATEST.json")["checkpoint"]
        start_step = _verify_checkpoint(adapter, identity_hash)
        resume_state = torch.load(adapter / "state.pt", map_location="cpu", weights_only=False)
    else:
        write_json_atomic(output / "identity.json", identity)
        write_json_atomic(output / "selection.json", preflight)
    model = backend.load_policy(source_config, adapter, True)
    reference = backend.load_policy(source_config, Path(config["adapter_path"]), False)
    trainables = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainables, lr=config["learning_rate"], weight_decay=config["weight_decay"], foreach=False)
    dual = DualConstraint(target, config["lambda_learning_rate"], config["lambda_initial"], config["lambda_max"])
    if resume_state:
        optimizer.load_state_dict(resume_state["optimizer"])
        backend.restore_rng(resume_state["rng"])
        dual.lambda_value = float(resume_state["lambda"])
    else:
        _save_checkpoint(output, model, optimizer, backend, dual, 0, identity_hash)
    matcher = FrozenV5Matcher(Path(config["sft_code"]))
    reviews = read_review_csv(Path(config["review_csv"])) if config.get("review_csv") else {}
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    step = start_step
    logger.info("smoke_started | start_step=%d horizon=%d target=%.6f", start_step, config["steps"], target)
    for index in range(start_step, config["steps"]):
        tick = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        records, rl_losses, sft_losses, batch_assessment = [], [], [], []
        batch_rows = selected[index * config["prompts_per_step"] : (index + 1) * config["prompts_per_step"]]
        for row in batch_rows:
            if sha256(Path(row["image"])) != row["image_sha256"]:
                raise ValueError(f"Image changed: {row['id']}")
            prefix = backend.prompt_inputs(processor, row)
            completions, scored = [], []
            for rollout in range(1, config["num_generations"] + 1):
                seed = rollout_seed(config["seed"], index + 1, row["id"], rollout)
                torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed)
                ids, text, terminated = backend.sample(model, processor, prefix, config["max_new_tokens"], True)
                score = score_one({"id": row["id"], "answer": text}, row, reviews.get(row["id"]), matcher)
                with torch.no_grad():
                    old = backend.response_log_probs(model, prefix, ids, config["max_length"]).detach()
                    ref = backend.response_log_probs(reference, prefix, ids, config["max_length"]).detach()
                completions.append((ids, text, terminated, old, ref, seed))
                scored.append(score)
            normalized = {}
            for component in ("assessment", *OBJECTIVE_COMPONENTS):
                values = [_reward(item["rewards"][component]) for item in scored]
                normalized[component] = masked_group_normalize(values)
                if component == "assessment":
                    batch_assessment.extend(values)
            advantages, combination = combine_separated_advantages(
                normalized, config["objective_weights"], constraint_component="assessment", lambda_value=dual.lambda_value
            )
            model.train()
            responses = []
            for completion, score, advantage in zip(completions, scored, advantages):
                ids, text, terminated, old, ref, seed = completion
                current = backend.response_log_probs(model, prefix, ids, config["max_length"])
                loss, diagnostics = grpo_loss(current, old, ref, advantage, clip=config["clip"], beta=config["beta"])
                (loss / (config["num_generations"] * config["prompts_per_step"])).backward()
                rl_losses.append(float(loss.detach()))
                responses.append({"seed": seed, "answer": text, "tokens": len(ids), "terminated": terminated, "advantage": advantage, "scores": score, **diagnostics})
            ce = backend.supervised_loss(model, collator, row)
            if not torch.isfinite(ce):
                raise FloatingPointError("Nonfinite SFT anchor loss")
            (config["sft_anchor_weight"] * ce / config["prompts_per_step"]).backward()
            sft_losses.append(float(ce.detach()))
            records.append({"id": row["id"], "scenario": row.get("scenario"), "combination": combination, "normalized": {name: value.to_dict() for name, value in normalized.items()}, "responses": responses})
            del prefix, completions, ce
        audit_training_scope(model, "llm_lora", gradients=True)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainables, config["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        dual_update = dual.update(batch_assessment)
        torch.cuda.synchronize()
        step = index + 1
        record = {
            "step": step, "seconds": time.perf_counter() - tick, "records": records,
            "mean_rl_loss": sum(rl_losses) / len(rl_losses), "mean_sft_ce": sum(sft_losses) / len(sft_losses),
            "gradient_norm": float(grad_norm), "dual_update": dual_update.to_dict(),
            "valid_counts": {name: sum(item["normalized"][name]["valid_count"] for item in records) for name in ("assessment", *OBJECTIVE_COMPONENTS)},
            "zero_variance_groups": {name: sum(item["normalized"][name]["status"] == "zero_variance" for item in records) for name in ("assessment", *OBJECTIVE_COMPONENTS)},
            "signal_groups": {name: sum(item["normalized"][name]["status"] == "ok" for item in records) for name in ("assessment", *OBJECTIVE_COMPONENTS)},
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
        write_json_atomic(output / "steps" / f"step-{step:06d}.json", record)
        logger.info("smoke_step_complete | step=%d seconds=%.3f grad=%.6f lambda=%.6f", step, record["seconds"], record["gradient_norm"], dual.lambda_value)
        stopping = STOP_REQUESTED or (args.stop_after is not None and step >= args.stop_after)
        if step % config["save_steps"] == 0 or step == config["steps"] or stopping:
            _save_checkpoint(output, model, optimizer, backend, dual, step, identity_hash)
        if stopping:
            break
    all_steps = [read_json(path) for path in sorted((output / "steps").glob("step-*.json"))]
    report = {
        "identity": identity, "completed": step == config["steps"], "step": step, "horizon": config["steps"],
        "seconds_this_invocation": time.perf_counter() - started,
        "mean_step_seconds": sum(item["seconds"] for item in all_steps) / len(all_steps),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "final_lambda": dual.lambda_value, "training_backend": "direct_pytorch_transformers_peft", "trl_used": False,
    }
    write_json_atomic(output / "REPORT.json", report)
    return 0 if report["completed"] or STOP_REQUESTED or args.stop_after else 3


def build_parser() -> argparse.ArgumentParser:
    """Define explicit preflight, fresh-run, and resume arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    return parser


def main() -> None:
    """CLI entry point with structured failure reporting."""
    try:
        raise SystemExit(run(build_parser().parse_args()))
    except Exception as exc:
        print(json.dumps({"event": "trainer_smoke_failed", "error": type(exc).__name__, "reason": str(exc)}, ensure_ascii=False), flush=True)
        raise


if __name__ == "__main__":
    main()
