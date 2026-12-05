"""Direct PyTorch/PEFT state GRPO: preflight, profile, calibration, train, eval."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from bootstrap import ROOT
from evidence_grpo.constraints import DualConstraint
from evidence_grpo.io_utils import configure_logging, read_json, read_jsonl, sha256, write_json_atomic
from evidence_grpo.legacy_adapter import FrozenV5Matcher
from evidence_grpo.offline import score_one
from evidence_grpo.policy_objective import grpo_loss
from evidence_grpo.parsing import normalize_surface, parse_v5_answer
from evidence_grpo.schemas import RewardResult
from evidence_grpo.trainer_smoke import (
    _configure_torch, _load_backend, _locked_inputs, _verify_checkpoint, canonical_hash, rollout_seed,
)
from state_core import (
    ARMS, COMPONENTS, StateCatalog, batch_advantages, check_disjoint,
    baseline_evaluation_summary, evaluation_summary, load_labels, stable_order, state_reward,
)

STOP = False


def request_stop(_signum, _frame):
    """Finish and checkpoint the current optimizer window before stopping."""
    global STOP
    STOP = True


def validate(config, mode):
    """Check labels, split membership, source locks, and settings before CUDA."""
    if config["arm"] not in ARMS:
        raise ValueError("Unknown experiment arm")
    if (config["temperature"], config["top_p"], config["top_k"]) != (1.0, 1.0, 0):
        raise ValueError("This backend requires unwarped sampling: T=1, top_p=1, top_k=0")
    if config.get("sft_anchor_weight", 0) != 0:
        raise ValueError("Full source-text SFT anchor would reintroduce masked state labels")
    for key in ("steps", "prompts_per_step", "save_steps", "eval_steps", "num_generations", "max_new_tokens", "max_length"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"Positive integer required: {key}")
    if config["num_generations"] < 2 or not 0 <= config["accuracy_tolerance"] < 1:
        raise ValueError("Invalid G or accuracy tolerance")
    for key in ("learning_rate", "lambda_learning_rate", "max_grad_norm", "cuda_memory_fraction"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"Positive finite value required: {key}")
    if not 0 < config["clip"] < 1 or config["beta"] < 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid loss/optimizer settings")
    if set(config["objective_weights"]) != set(COMPONENTS) - {"assessment"}:
        raise ValueError("Unexpected reward components")
    if any(not math.isfinite(v) or v < 0 for v in config["objective_weights"].values()):
        raise ValueError("Reward weights must be nonnegative and finite")
    panel = Path(config["panel_dir"])
    manifest = read_json(panel / "manifest.json")
    locked = _locked_inputs(config)
    for name, digest in manifest["panels"].items():
        if sha256(panel / name) != digest:
            raise ValueError(f"Frozen panel changed: {name}")
    if sha256(Path(config["catalog"])) != manifest["catalog_sha256"]:
        raise ValueError("Catalog changed after panel creation; version a new experiment")
    train, evaluation = read_jsonl(panel / "train.jsonl"), read_jsonl(panel / "validation.jsonl")
    source_train_path = next(Path(p) for p in manifest["source_files"] if Path(p).name == "train.jsonl")
    source_eval_path = next(Path(p) for p in manifest["source_files"] if Path(p).name == "validation.jsonl")
    for path, digest in manifest["source_files"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Original split changed: {path}")
    source_train = {r["id"]: r for r in read_jsonl(source_train_path)}
    source_eval = {r["id"]: r for r in read_jsonl(source_eval_path)}
    for rows in (train, evaluation):
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate sample IDs")
    if any(source_train.get(r["id"]) != r for r in train):
        raise ValueError("Training panel differs from the original train split")
    if any(source_eval.get(r["id"]) != r for r in evaluation):
        raise ValueError("Evaluation panel differs from the original validation split")
    if config["prompts_per_step"] > len(train):
        raise ValueError("Batch exceeds training panel")
    check_disjoint(train, evaluation)
    catalog = StateCatalog(read_json(Path(config["catalog"])))
    state_mode, adaptive = ARMS[config["arm"]]
    require_labels = state_mode in {"reviewed", "source_masked"} and mode not in {"calibrate", "evaluate"}
    labels = load_labels(config.get("train_labels"), train, catalog, complete=require_labels)
    evaluation_labels = load_labels(config.get("validation_labels"), evaluation, catalog,
                                    complete=mode in {"train", "evaluate"})
    eligible = sum(label["state_reviewability"] == "clear" for label in labels.values())
    if require_labels and not eligible:
        raise ValueError("No clear state labels: state GRPO has no eligible training images")
    if mode in {"train", "evaluate"} and not any(x["state_reviewability"] == "clear" for x in evaluation_labels.values()):
        raise ValueError("No clear state labels in evaluation panel")
    inputs = {**locked, **{str(panel / name): sha256(panel / name) for name in ("manifest.json", "train.jsonl", "validation.jsonl")}}
    inputs[str(Path(config["catalog"]))] = sha256(Path(config["catalog"]))
    for key in ("train_labels", "validation_labels"):
        if config.get(key) and Path(config[key]).exists():
            inputs[config[key]] = sha256(Path(config[key]))
    matcher = FrozenV5Matcher(Path(config["sft_code"]))
    inputs.update({str(Path(config["sft_code"]) / key): value for key, value in matcher.identity().items()})
    code = {str(p): sha256(p) for p in sorted(ROOT.glob("*.py"))}
    # Hash all reused Python modules, including backend helper imports.
    for directory in (ROOT.parent / "construction_evidence_grpo_20260918" / "evidence_grpo",
                      Path(config["training_backend"]), Path(config["sft_code"])):
        code.update({str(p): sha256(p) for p in sorted(directory.glob("*.py"))})
    source_config = read_json(Path(config["sft_config"]))
    model_dir = Path(source_config["model_path"])
    # Tokenizer, image processor, model config and shard hashes lock actual inputs.
    model_files = {str(p): sha256(p) for p in sorted(model_dir.iterdir()) if p.is_file()}
    environment = {"python": sys.version,
                   "packages": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "peft", "numpy", "Pillow")}}
    calibration_key = canonical_hash({
        "train_panel": manifest["panels"]["train.jsonl"], "model": model_files,
        "locked": locked, "code": code, "environment": environment,
        "sampling": {k: config[k] for k in ("seed", "num_generations", "max_new_tokens", "max_length", "temperature", "top_p", "top_k")},
    })
    baseline = None
    if mode == "train":
        baseline = read_json(Path(config["calibration"]))
        if not baseline.get("complete") or baseline["calibration_key"] != calibration_key:
            raise ValueError("SFT calibration is missing or belongs to different data/code/settings")
        if baseline["rollouts"] != len(train) * config["num_generations"]:
            raise ValueError("Incomplete accuracy calibration")
    data = dict(train=train, evaluation=evaluation, labels=labels, evaluation_labels=evaluation_labels,
                catalog=catalog, manifest=manifest, matcher=matcher, source_config=source_config,
                state_mode=state_mode, adaptive=adaptive, baseline=baseline)
    identity = {"config": config, "inputs": inputs, "code": code, "model_files": model_files,
                "calibration_key": calibration_key}
    report = {"train_images": len(train), "evaluation_images": len(evaluation), "human_clear_train_states": eligible,
              "train_label_rows": len(labels), "arm": config["arm"], "state_mode": state_mode,
              "adaptive_lambda": adaptive, "accuracy_target": max(0.0, baseline["accuracy"] - config["accuracy_tolerance"]) if baseline else None,
              "sft_anchor_weight": 0.0, "trl_used": False}
    return data, identity, report


def score(answer, row, label, data, mode):
    """Reuse automatic verifiers without reusing static old-answer judgments."""
    result = score_one({"answer": answer}, row, None, data["matcher"])
    rewards = {k: RewardResult(**result["rewards"][k]) for k in COMPONENTS if k != "state"}
    rewards["state"] = state_reward(answer, row, label, data["catalog"], mode)
    return rewards


def sample_seed(torch, seed):
    """Seed each generated candidate independently of evaluation and resume."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(output, model, optimizer, backend, dual, step, identity_hash):
    """Publish checksummed adapter, optimizer, λ, and RNG atomically."""
    import torch
    target = output / f"checkpoint-{step}"
    if target.exists():
        _verify_checkpoint(target, identity_hash)
    else:
        temp = output / f".checkpoint-{step}-{time.time_ns()}"
        temp.mkdir()
        model.save_pretrained(temp, safe_serialization=True)
        torch.save({"step": step, "optimizer": optimizer.state_dict(), "rng": backend.capture_rng(),
                    "lambda": dual.lambda_value}, temp / "state.pt")
        write_json_atomic(temp / "COMPLETE.json", {"step": step, "identity": identity_hash,
                          "files": {p.name: sha256(p) for p in temp.iterdir() if p.is_file()}})
        temp.rename(target)
    write_json_atomic(output / "LATEST.json", {"checkpoint": target.name, "step": step})


def evaluate(model, processor, backend, data, config, path, logger):
    """Save greedy validation outputs with separate broad and state-panel metrics."""
    records = []
    started = time.perf_counter()
    with backend.evaluation_rng():
        for number, row in enumerate(data["evaluation"], 1):
            prefix = backend.prompt_inputs(processor, row)
            ids, answer, ended = backend.sample(model, processor, prefix, config["max_new_tokens"], False)
            rewards = score(answer, row, data["evaluation_labels"].get(row["id"]), data, "reviewed")
            records.append({"id": row["id"], "answer": answer, "terminated": ended, "tokens": len(ids),
                            "assessment": rewards["assessment"].value, "state": rewards["state"].to_dict(),
                            "structure": rewards["structure_consistency"].value, "name_iou": rewards["name_iou_05"].value})
            if number == 1 or number % 20 == 0:
                logger.info("evaluation_progress | images=%d/%d", number, len(data["evaluation"]))
            del prefix, ids
    broad = set(data["manifest"]["overall_validation_ids"])
    narrow = set(data["manifest"]["state_validation_ids"])
    document = {"overall_panel": evaluation_summary([r for r in records if r["id"] in broad]),
                "state_panel": evaluation_summary([r for r in records if r["id"] in narrow]),
                "seconds": time.perf_counter() - started, "records": records}
    write_json_atomic(path, document)
    return document


def evaluate_sft_baseline(model, processor, backend, data, config, output, identity_hash, logger):
    """Generate a resumable greedy SFT baseline without requiring state labels.

    One atomic file is written after each image.  This makes an interrupted GPU
    run resumable while preserving the exact answer used by every later reward
    implementation.  No optimizer or weight update is created in this mode.
    """
    import torch

    destination = output / "baseline_rows"
    destination.mkdir(exist_ok=True)
    records = []
    invocation_started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with backend.evaluation_rng():
        for number, row in enumerate(data["evaluation"], 1):
            record_path = destination / f"{row['id']}.json"
            if record_path.exists():
                record = read_json(record_path)
                if record.get("identity") != identity_hash or record.get("id") != row["id"]:
                    raise ValueError(f"Foreign baseline record: {record_path}")
            else:
                started = time.perf_counter()
                prefix = backend.prompt_inputs(processor, row)
                ids, answer, ended = backend.sample(
                    model, processor, prefix, config["max_new_tokens"], False
                )
                rewards = score(answer, row, None, data, "off")
                parsed = parse_v5_answer(answer)
                record = {
                    "identity": identity_hash,
                    "id": row["id"],
                    "scenario": row.get("scenario"),
                    "answer": answer,
                    "terminated": ended,
                    "tokens": len(ids),
                    "generation_seconds": time.perf_counter() - started,
                    "expected_assessment": normalize_surface(row["assessment"]),
                    "predicted_assessment": parsed.assessment,
                    "assessment": rewards["assessment"].value,
                    "structure": rewards["structure_consistency"].value,
                    "name_iou": rewards["name_iou_05"].to_dict(),
                    "automatic_rewards": {
                        name: reward.to_dict() for name, reward in rewards.items()
                        if name != "state"
                    },
                    "state_score_pending": True,
                    "parser": parsed.to_dict(),
                }
                write_json_atomic(record_path, record)
                del prefix, ids
            records.append(record)
            if number == 1 or number % 20 == 0 or number == len(data["evaluation"]):
                logger.info("baseline_progress | images=%d/%d", number, len(data["evaluation"]))
            if STOP:
                break

    broad = set(data["manifest"]["overall_validation_ids"])
    narrow = set(data["manifest"]["state_validation_ids"])
    complete = len(records) == len(data["evaluation"])
    report = {
        "protocol": "sft_greedy_baseline_v1",
        "complete": complete,
        "evaluated_images": len(records),
        "expected_images": len(data["evaluation"]),
        "decoding": {"do_sample": False, "max_new_tokens": config["max_new_tokens"]},
        "all_validation": baseline_evaluation_summary(records),
        "overall_panel": baseline_evaluation_summary([
            record for record in records if record["id"] in broad
        ]),
        "state_panel_automatic_only": baseline_evaluation_summary([
            record for record in records if record["id"] in narrow
        ]),
        "invocation_seconds": time.perf_counter() - invocation_started,
        "saved_generation_seconds": sum(record["generation_seconds"] for record in records),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "weights_updated": False,
        "optimizer_created": False,
        "records": records if complete else [],
    }
    if complete:
        write_json_atomic(output / "validation.json", report)
    return report


def calibrate(model, processor, backend, data, config, output, identity, logger):
    """Measure the SFT sampled accuracy on the exact train panel, resumably."""
    import torch
    destination = output / "calibration_rows"
    destination.mkdir(exist_ok=True)
    records = []
    for number, row in enumerate(data["train"], 1):
        path = destination / f"{row['id']}.json"
        if path.exists():
            saved = read_json(path)
            if saved["calibration_key"] != identity["calibration_key"]:
                raise ValueError("Foreign calibration record")
        else:
            prefix = backend.prompt_inputs(processor, row)
            responses = []
            for j in range(config["num_generations"]):
                sample_seed(torch, rollout_seed(config["seed"], 0, row["id"], j + 1))
                ids, answer, ended = backend.sample(model, processor, prefix, config["max_new_tokens"], True)
                rewards = score(answer, row, None, data, "off")
                responses.append({"answer": answer, "accuracy": rewards["assessment"].value, "terminated": ended})
            saved = {"id": row["id"], "calibration_key": identity["calibration_key"], "responses": responses}
            write_json_atomic(path, saved)
        records.extend(saved["responses"])
        logger.info("calibration_progress | images=%d/%d", number, len(data["train"]))
        if STOP:
            return {"complete": False, "images": number}
    result = {"complete": True, "calibration_key": identity["calibration_key"],
              "accuracy": sum(r["accuracy"] for r in records) / len(records), "rollouts": len(records),
              "sampling": {k: config[k] for k in ("seed", "num_generations", "temperature", "top_p", "top_k", "max_new_tokens")}}
    write_json_atomic(output / "BASELINE.json", result)
    return result


def train_loop(model, reference, processor, backend, data, config, output, identity_hash,
               optimizer, dual, start_step, args, logger):
    """Generate online groups, accumulate serial gradients, and checkpoint updates."""
    import torch
    from modeling import audit_training_scope
    steps = 2 if args.mode == "profile" else config["steps"]
    batch_size = config["prompts_per_step"]
    (output / "steps").mkdir(exist_ok=True)
    durations = []
    torch.cuda.reset_peak_memory_stats()
    step = start_step
    for index in range(start_step, steps):
        started = time.perf_counter()
        selected = []
        for offset in range(batch_size):
            epoch, pos = divmod(index * batch_size + offset, len(data["train"]))
            selected.append(stable_order(data["train"], config["seed"], epoch)[pos])
        optimizer.zero_grad(set_to_none=True)
        batches, groups = [], []
        for row in selected:
            prefix = backend.prompt_inputs(processor, row)
            responses = []
            group = {k: [] for k in COMPONENTS}
            for j in range(config["num_generations"]):
                seed = rollout_seed(config["seed"], index + 1, row["id"], j + 1)
                sample_seed(torch, seed)
                ids, answer, ended = backend.sample(model, processor, prefix, config["max_new_tokens"], True)
                rewards = score(answer, row, data["labels"].get(row["id"]), data, data["state_mode"])
                with torch.no_grad():
                    old = backend.response_log_probs(model, prefix, ids, config["max_length"]).detach().cpu()
                    ref = backend.response_log_probs(reference, prefix, ids, config["max_length"]).detach().cpu()
                responses.append({"ids": ids.cpu(), "old": old, "ref": ref, "answer": answer, "seed": seed,
                                  "terminated": ended, "tokens": len(ids), "rewards": {k: v.to_dict() for k, v in rewards.items()}})
                for k in COMPONENTS:
                    group[k].append(rewards[k])
            batches.append(responses)
            groups.append(group)
            del prefix
            logger.info("rollout_group_complete | step=%d id=%s", index + 1, row["id"])
        advantages, normalized, stats = batch_advantages(groups, config["objective_weights"], dual.lambda_value)
        loss_values, logs, ratio_errors = [], [], []
        for row, responses, adv, norm in zip(selected, batches, advantages, normalized):
            prefix = backend.prompt_inputs(processor, row)
            model.train()
            response_logs = []
            for response, advantage in zip(responses, adv):
                current = backend.response_log_probs(model, prefix, response["ids"].to("cuda"), config["max_length"])
                old, ref = response["old"].to("cuda"), response["ref"].to("cuda")
                ratio_errors.append(float((current.detach() - old).abs().max()))
                loss, diagnostics = grpo_loss(current, old, ref, advantage, clip=config["clip"], beta=config["beta"])
                (loss / (batch_size * config["num_generations"])).backward()
                loss_values.append(float(loss.detach()))
                response_logs.append({**{k: v for k, v in response.items() if k not in {"ids", "old", "ref"}},
                                      "advantage": advantage, **diagnostics})
                del current, old, ref, loss
            logs.append({"id": row["id"], "scenario": row["scenario"], "responses": response_logs,
                         "normalized": {k: v.to_dict() for k, v in norm.items()}})
            del prefix
        audit_training_scope(model, "llm_lora", gradients=True)
        grad = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], config["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        observed = [v for group in groups for v in group["assessment"]]
        before = dual.lambda_value
        if data["adaptive"] and args.mode != "profile":
            update = dual.update(observed).to_dict()
        else:
            update = {"updated": False, "reason": "fixed_weight_or_profile", "old_lambda": before,
                      "new_lambda": before, "observed_mean": sum(v.value for v in observed) / len(observed)}
        torch.cuda.synchronize()
        step = index + 1
        duration = time.perf_counter() - started
        durations.append(duration)
        record = {"step": step, "seconds": duration, "loss": sum(loss_values) / len(loss_values),
                  "gradient_norm": float(grad), "dual_update": update, "components": stats, "records": logs,
                  "old_current_logprob_max_difference": max(ratio_errors),
                  "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                  "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
        write_json_atomic(output / "steps" / f"step-{step:06d}.json", record)
        logger.info("train_step_complete | step=%d seconds=%.2f grad=%.6f lambda=%.6f state_signal_groups=%d",
                    step, duration, float(grad), dual.lambda_value, stats["state"]["signal_groups"])
        stopping = STOP or (args.stop_after is not None and step >= args.stop_after)
        if step % config["save_steps"] == 0 or step == steps or stopping or args.mode == "profile":
            save_checkpoint(output, model, optimizer, backend, dual, step, identity_hash)
        if args.mode == "train" and (step % config["eval_steps"] == 0 or step == steps) and not stopping:
            evaluate(model, processor, backend, data, config, output / f"validation-{step}.json", logger)
        if stopping:
            break
    total = sum(durations)
    return {"completed": step == steps, "step": step, "horizon": steps,
            "mean_step_seconds_this_invocation": total / len(durations) if durations else None,
            "estimated_50_step_training_hours": total / len(durations) * 50 / 3600 if durations else None,
            "estimate_excludes_evaluation_loading_calibration": True,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "final_lambda": dual.lambda_value, "profile_is_not_effectiveness_evidence": args.mode == "profile"}


def run(args):
    """Run a version-locked experiment and reject incomplete inputs before loading."""
    global STOP
    STOP = False
    config = read_json(args.config)
    if args.output.exists() and not args.resume:
        raise FileExistsError("Output exists: use a fresh path or --resume")
    if args.resume and args.mode not in {"train", "profile", "calibrate", "baseline"}:
        raise ValueError("Resume is supported for train/profile/calibrate/baseline only")
    if args.mode == "baseline" and args.checkpoint:
        raise ValueError("Baseline always evaluates the frozen SFT adapter from the config")
    data, identity, preflight = validate(config, args.mode)
    if args.stop_after is not None and not 0 < args.stop_after <= (2 if args.mode == "profile" else config["steps"]):
        raise ValueError("stop-after must be within the training horizon")
    args.output.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(args.output / "run.log")
    logger.info("run_started | mode=%s arm=%s", args.mode, config["arm"])
    write_json_atomic(args.output / "PREFLIGHT.json", preflight)
    # Verify actual pixels before GPU work; image paths alone are insufficient.
    for i, row in enumerate(data["train"] + data["evaluation"], 1):
        if sha256(Path(row["image"])) != row["image_sha256"]:
            raise ValueError(f"Image changed: {row['id']}")
        if i % 100 == 0:
            logger.info("image_integrity_progress | images=%d", i)
    if args.mode == "preflight":
        write_json_atomic(args.output / "IDENTITY_INPUTS.json", identity)
        logger.info("preflight_completed | %s", json.dumps(preflight))
        return 0
    _configure_torch(config)
    import torch
    backend = _load_backend(config)
    from modeling import load_processor
    identity.update({"mode": args.mode, "python": sys.version, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0),
                     "packages": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "peft", "numpy", "Pillow")}})
    if data["baseline"]:
        identity["baseline"] = data["baseline"]
    if args.mode == "evaluate" and args.checkpoint:
        identity["evaluation_adapter"] = {str(p): sha256(p) for p in args.checkpoint.glob("adapter*") if p.is_file()}
    identity_hash = canonical_hash(identity)
    if args.resume:
        if read_json(args.output / "identity.json") != identity:
            raise ValueError("Resume identity changed: code/data/labels/settings/packages/GPU")
    else:
        write_json_atomic(args.output / "identity.json", identity)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    processor = load_processor(data["source_config"])
    start_step, state = 0, None
    adapter = Path(config["adapter_path"])
    if args.mode == "evaluate" and args.checkpoint:
        adapter = args.checkpoint
    if args.resume and args.mode in {"train", "profile"}:
        adapter = args.output / read_json(args.output / "LATEST.json")["checkpoint"]
        start_step = _verify_checkpoint(adapter, identity_hash)
        state = torch.load(adapter / "state.pt", map_location="cpu", weights_only=False)
    training = args.mode in {"train", "profile"}
    model = backend.load_policy(data["source_config"], adapter, training)
    if args.mode == "calibrate":
        report = calibrate(model, processor, backend, data, config, args.output, identity, logger)
    elif args.mode == "baseline":
        report = evaluate_sft_baseline(
            model, processor, backend, data, config, args.output, identity_hash, logger
        )
    elif args.mode == "evaluate":
        report = evaluate(model, processor, backend, data, config, args.output / "validation.json", logger)
    else:
        reference = backend.load_policy(data["source_config"], Path(config["adapter_path"]), False)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=config["learning_rate"], weight_decay=config["weight_decay"], foreach=False)
        target = preflight["accuracy_target"] or 0.0
        dual = DualConstraint(target, config["lambda_learning_rate"], config["lambda_initial"], config["lambda_max"])
        if state:
            optimizer.load_state_dict(state["optimizer"])
            dual.lambda_value = state["lambda"]
            backend.restore_rng(state["rng"])
        else:
            save_checkpoint(args.output, model, optimizer, backend, dual, 0, identity_hash)
        if args.mode == "train" and start_step == 0 and not (args.output / "validation-0.json").exists():
            evaluate(model, processor, backend, data, config, args.output / "validation-0.json", logger)
        report = train_loop(model, reference, processor, backend, data, config, args.output, identity_hash,
                            optimizer, dual, start_step, args, logger)
    write_json_atomic(args.output / "REPORT.json", report)
    logger.info("run_completed | mode=%s", args.mode)
    return 0


def main():
    """CLI with structured errors and explicit fresh/resume semantics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["preflight", "profile", "calibrate", "baseline", "train", "evaluate"],
        required=True,
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except Exception as exc:
        event = {"event": "state_grpo_failed", "error": type(exc).__name__, "reason": str(exc)}
        print(json.dumps(event, ensure_ascii=False), flush=True)
        if args.output.is_dir():
            write_json_atomic(args.output / "LAST_ERROR.json", event)
        raise


if __name__ == "__main__":
    main()
