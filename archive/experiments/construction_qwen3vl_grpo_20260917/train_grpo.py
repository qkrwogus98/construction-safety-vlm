"""Single-GPU Qwen3-VL GRPO + supervised anchor, with audited checkpoint resume.

Uses the installed Torch/Transformers/PEFT stack, avoiding an in-place environment
upgrade. The explicit loop exposes every loss term and uses serial completions
for conservative memory use. GPU profiling is mandatory before the pilot stage.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from prepare import bootstrap

STOP = False


def request_stop(signum, frame):
    """Finish the current optimizer window before publishing a resumable checkpoint."""
    global STOP
    STOP = True


def canonical_hash(value):
    """Hash a JSON identity independently of serialization indentation."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reset_rope(model):
    """Clear Qwen's cached multimodal position offsets between independent samples."""
    base = model.get_base_model()
    if hasattr(base.model, "rope_deltas"):
        base.model.rope_deltas = None


def load_policy(config, adapter, trainable):
    """Load the existing SFT adapter; never initialize a fresh LoRA over the base."""
    import torch
    from peft import PeftModel
    from transformers import Qwen3VLForConditionalGeneration
    from modeling import audit_training_scope
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        config["model_path"], local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=config["attention_implementation"])
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=trainable)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0  # Keep rollout/old/current likelihoods on the same policy.
    for value in model.peft_config.values():
        value.lora_dropout = 0.0
    if trainable:
        audit_training_scope(model, "llm_lora")
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.requires_grad_(False)
    model.config.use_cache = False
    return model.to("cuda").eval()


def prompt_inputs(processor, row):
    """Encode image plus the approved question only; labels never enter generation."""
    from common import chat
    from modeling import load_image
    text = processor.apply_chat_template(chat(row, False), tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[load_image(row)], return_tensors="pt").to("cuda")


def full_inputs(prefix, completion, max_length):
    """Append generated tokens without decoding/re-tokenizing or truncating image input."""
    import torch
    ids = torch.cat((prefix["input_ids"], completion[None]), dim=1)
    if ids.shape[1] > max_length:
        raise ValueError("Full rollout exceeds context limit; no silent truncation")
    batch = {k: v for k, v in prefix.items() if k in ("pixel_values", "image_grid_thw")}
    batch.update(input_ids=ids, attention_mask=torch.ones_like(ids))
    if "mm_token_type_ids" in prefix:
        batch["mm_token_type_ids"] = torch.cat(
            (prefix["mm_token_type_ids"], torch.zeros_like(completion)[None]), dim=1)
    return batch


def response_log_probs(model, prefix, completion, max_length):
    """Compute only response-token logits while preserving the multimodal prefix."""
    from objective import selected_log_probs
    reset_rope(model)
    batch = full_inputs(prefix, completion, max_length)
    output = model(**batch, use_cache=False, logits_to_keep=len(completion) + 1)
    logits = output.logits[:, :-1, :]
    if logits.shape[1] != len(completion):
        raise ValueError("Unexpected Qwen response-logit alignment")
    return selected_log_probs(logits, completion[None])[0]


def sample(model, processor, prefix, max_new_tokens, stochastic=True):
    """Generate from the actual unwarped policy; retain the terminal EOS token."""
    import torch
    from transformers import GenerationConfig
    reset_rope(model)
    model.eval()
    cfg = GenerationConfig(
        do_sample=stochastic, temperature=1.0, top_p=1.0, top_k=0,
        repetition_penalty=1.0, max_new_tokens=max_new_tokens, use_cache=True,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id)
    with torch.no_grad():
        ids = model.generate(**prefix, generation_config=cfg)[0, prefix["input_ids"].shape[1]:]
    eos = cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]
    terminated = len(ids) > 0 and int(ids[-1]) in eos
    return ids, processor.tokenizer.decode(ids, skip_special_tokens=True), terminated


def supervised_loss(model, collator, row):
    """Anchor the policy to existing assistant targets, with prompt/image labels masked."""
    import torch.nn.functional as F
    batch = {k: v.to("cuda") for k, v in collator.encode(row).items()}
    labels = batch.pop("labels")
    boundary = int(labels[0].ne(-100).nonzero()[0])
    count = labels.shape[1] - boundary
    reset_rope(model)
    logits = model(**batch, use_cache=False, logits_to_keep=count + 1).logits[:, :-1].float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, boundary:].reshape(-1))


def capture_rng():
    """Save all randomness needed to replay sampling after a checkpoint."""
    import numpy as np
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    """Restore RNG only after model/optimizer initialization has completed."""
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


@contextmanager
def evaluation_rng():
    """Keep monitoring from changing future sampled rollouts."""
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)


def save_checkpoint(out, model, optimizer, step, identity_hash):
    """Atomically publish adapter, optimizer and RNG with checksums; never prune SFT."""
    import torch
    from common import sha, write_json, log
    target = out / f"checkpoint-{step}"
    if target.exists():
        verify_checkpoint(target, identity_hash)
        return target
    temp = out / f".checkpoint-{step}-{time.time_ns()}"
    temp.mkdir()
    model.save_pretrained(temp, safe_serialization=True)
    torch.save(dict(step=step, optimizer=optimizer.state_dict(), rng=capture_rng()), temp / "state.pt")
    files = {p.name: sha(p) for p in temp.iterdir() if p.is_file()}
    write_json(temp / "COMPLETE.json", dict(step=step, identity=identity_hash, files=files))
    temp.rename(target)
    write_json(out / "LATEST.json", dict(checkpoint=target.name, step=step))
    log("grpo_checkpoint_saved", step=step, path=str(target))
    return target


def verify_checkpoint(path, identity_hash):
    """Reject foreign or partially written checkpoints before loading trusted local state."""
    from common import sha
    marker = json.loads((path / "COMPLETE.json").read_text())
    if marker["identity"] != identity_hash or path.name != f"checkpoint-{marker['step']}":
        raise ValueError("Checkpoint identity mismatch")
    for name, expected in marker["files"].items():
        if Path(name).name != name or sha(path / name) != expected:
            raise ValueError("Checkpoint checksum mismatch")
    return marker["step"]


def evaluate(model, processor, collator, rows, ontology, config, out, step):
    """Generate fixed validation answers, including canonical IoU and optional BERTScore."""
    import torch
    from common import write_json, log
    from rescore_name_iou_v2 import score_saved
    from rewards import assessment
    folder = out / "validation" / f"step-{step:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    predictions, losses = {}, []
    model.eval()
    started = time.perf_counter()
    with evaluation_rng(), torch.no_grad():
        for i, row in enumerate(rows, 1):
            prefix = prompt_inputs(processor, row)
            _, text, terminated = sample(model, processor, prefix, config["max_new_tokens"], False)
            value = dict(id=row["id"], answer=text, reference_answer=row["answer"],
                         terminated=terminated)
            predictions[row["id"]] = value
            write_json(folder / f"prediction-{i:06d}.json", value)
            losses.append(float(supervised_loss(model, collator, row)))
            log("grpo_validation_progress", step=step, done=i, total=len(rows))
        # score_saved returns aggregate metrics, per-image details, and per-scenario metrics.
        # Validation persists the aggregate here; the other two are not needed in this call.
        local, _, _ = score_saved(rows, predictions, ontology)
        summary = dict(step=step, samples=len(rows), name_iou=local,
                       state_accuracy=sum(assessment(predictions[r["id"]]["answer"]) == r["assessment"]
                                          for r in rows) / len(rows),
                       mean_sample_answer_ce=sum(losses) / len(losses), gpt_judge="not_requested")
        if config["bertscore"]["enabled"]:
            from periodic_bert import PeriodicBERT
            engine = PeriodicBERT(config["bertscore"])
            summary["bertscore"], details = engine.score(list(predictions.values()))
            write_json(folder / "bertscore_details.json", details)
            del engine
        summary["seconds"] = time.perf_counter() - started
        write_json(folder / "metrics.json", summary)
    torch.cuda.empty_cache()
    log("grpo_validation_complete", step=step, state_accuracy=summary["state_accuracy"])
    return summary


def main():
    """Audit identities, run a controlled profile or gated pilot, and preserve progress."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=["profile", "pilot"], default="profile")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--profile-report")
    parser.add_argument("--resume-report")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    sft = bootstrap(cfg["sft_code"])
    import numpy as np
    import torch
    from common import log, read_rows, sha, write_json
    from modeling import SingleImageCollator, load_processor, audit_training_scope
    from object_matching_v2 import ObjectOntology
    from objective import grpo_loss
    from rewards import score_response, group_advantages
    from transformers import set_seed

    if os.environ.get("PYTHONHASHSEED") != str(cfg["seed"]):
        raise ValueError("Set PYTHONHASHSEED to the configured seed before launching")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose one GPU using CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 support required")
    torch.cuda.set_per_process_memory_fraction(cfg["cuda_memory_fraction"], device=0)
    set_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    prepared = Path(cfg["prepared_dir"])
    manifest = json.loads((prepared / "manifest.json").read_text())
    for split, expected in manifest["exports"].items():
        if sha(prepared / f"{split}.jsonl") != expected:
            raise ValueError("Prepared dataset checksum mismatch")
    for name, expected in manifest["checkpoint_hashes"].items():
        if sha(Path(manifest["checkpoint"]) / name) != expected:
            raise ValueError("Initial SFT adapter changed")
    if sha(sft / "object_ontology_v2.json") != manifest["ontology_sha256"]:
        raise ValueError("Frozen name ontology changed")
    rows, valid = (read_rows(prepared / f"{v}.jsonl") for v in ("train", "validation"))
    source_cfg = manifest["source_config"]
    horizon = cfg["profile_steps"] if args.mode == "profile" else cfg["pilot_steps"]
    if not 0 < horizon * cfg["prompts_per_step"] <= len(rows):
        raise ValueError("This pilot uses at most one pass over unique selected prompts")
    if args.stop_after and not 0 < args.stop_after <= horizon:
        raise ValueError("Invalid controlled-stop horizon")
    code = Path(__file__).parent
    identity = dict(config=cfg, data=sha(prepared / "manifest.json"),
                    code={p.name: sha(p) for p in sorted(code.glob("*.py"))},
                    sft_code={name: sha(sft / name) for name in ["common.py", "modeling.py",
                        "object_matching_v2.py", "rescore_name_iou_v2.py", "periodic_bert.py"]},
                    packages={name: importlib.metadata.version(name) for name in
                              ["torch", "transformers", "peft", "numpy", "bert-score"]},
                    gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    identity_hash = canonical_hash(dict(identity=identity, mode=args.mode, horizon=horizon))
    out = Path(args.out).resolve()
    if out.exists() and not args.resume:
        raise ValueError("Output exists; explicit --resume required")
    if out.is_relative_to(Path(manifest["checkpoint"]).resolve().parent):
        raise ValueError("Never write GRPO output inside the SFT run")
    if args.mode == "pilot":
        if not args.profile_report or not args.resume_report:
            raise ValueError("Pilot requires GPU profile and exact resume comparison reports")
        profile = json.loads(Path(args.profile_report).read_text())
        resume = json.loads(Path(args.resume_report).read_text())
        if (not profile.get("completed") or profile["identity"] != identity
                or not resume.get("passed") or resume["identity"] != identity):
            raise ValueError("GPU profile/resume gates did not pass with this exact code and data")
    start_step, resume_state, adapter = 0, None, Path(manifest["checkpoint"])
    if args.resume:
        if json.loads((out / "identity.json").read_text()) != identity:
            raise ValueError("Code, configuration, environment or data changed")
        adapter = out / json.loads((out / "LATEST.json").read_text())["checkpoint"]
        start_step = verify_checkpoint(adapter, identity_hash)
        resume_state = torch.load(adapter / "state.pt", map_location="cpu", weights_only=False)
        if resume_state["step"] != start_step:
            raise ValueError("Optimizer state and marker disagree")
        # Preserve abandoned post-checkpoint output without mixing it into resumed history.
        for folder_name in ("steps", "validation"):
            folder = out / folder_name
            for path in folder.glob("step-*") if folder.exists() else []:
                if int(path.name.split("-")[1].split(".")[0]) > start_step:
                    archive = out / "abandoned" / str(time.time_ns())
                    archive.mkdir(parents=True)
                    path.rename(archive / path.name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "steps").mkdir(exist_ok=True)
    write_json(out / "identity.json", identity)
    write_json(out / "run_control.json", dict(mode=args.mode, horizon=horizon, identity_hash=identity_hash))
    snapshot = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    write_json(out / f"gpu_context_{time.time_ns()}.json", dict(
        shared_gpu_authorized=cfg["shared_gpu_authorized"], allocator_fraction=cfg["cuda_memory_fraction"],
        process_snapshot=snapshot.stdout, query_returncode=snapshot.returncode))
    ontology = ObjectOntology.load(sft / "object_ontology_v2.json")
    processor = load_processor(source_cfg)
    collator = SingleImageCollator(processor, source_cfg["max_length"])
    model = load_policy(source_cfg, adapter, True)
    reference = load_policy(source_cfg, Path(manifest["checkpoint"]), False)
    trainables = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainables, lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"], foreach=False)
    if resume_state:
        optimizer.load_state_dict(resume_state["optimizer"])
        restore_rng(resume_state["rng"])
    else:
        # Reinitialize sampling RNG independently of model-loading initialization.
        set_seed(cfg["seed"])
    order = list(range(len(rows)))
    random.Random(cfg["seed"]).shuffle(order)
    if args.mode == "profile":
        # Profile includes the longest targets and largest rasters before random rows.
        hard = sorted(order, key=lambda i: len(rows[i]["answer"]), reverse=True)[:8]
        hard += sorted(order, key=lambda i: rows[i]["width"] * rows[i]["height"], reverse=True)[:8]
        order = list(dict.fromkeys(hard + order))
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    if not args.resume:
        save_checkpoint(out, model, optimizer, 0, identity_hash)
    if args.mode == "pilot" and start_step == 0 and not (out / "validation/step-000000/metrics.json").exists():
        evaluate(model, processor, collator, valid, ontology, cfg, out, 0)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    log("grpo_start", mode=args.mode, start_step=start_step, horizon=horizon,
        prompts_per_step=cfg["prompts_per_step"], generations=cfg["num_generations"])
    step = start_step
    for index in range(start_step, horizon):
        tick = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        records, sft_losses, rl_losses = [], [], []
        for position in order[index * cfg["prompts_per_step"]:(index + 1) * cfg["prompts_per_step"]]:
            row = rows[position]
            if sha(row["image"]) != row["image_sha256"]:
                raise ValueError("Image changed since preparation")
            prefix = prompt_inputs(processor, row)
            if prefix["input_ids"].shape[1] + cfg["max_new_tokens"] > source_cfg["max_length"]:
                raise ValueError("Prompt plus generation budget exceeds context limit")
            completions, scores = [], []
            for g in range(cfg["num_generations"]):
                ids, text, terminated = sample(model, processor, prefix, cfg["max_new_tokens"])
                if not len(ids):
                    raise ValueError("Empty token rollout")
                reward = score_response(text, row, ontology)
                with torch.no_grad():
                    old = response_log_probs(model, prefix, ids, source_cfg["max_length"]).detach()
                    ref = response_log_probs(reference, prefix, ids, source_cfg["max_length"]).detach()
                completions.append((ids, text, terminated, old, ref))
                scores.append(reward)
                log("grpo_rollout", step=index + 1, id=row["id"], rollout=g + 1,
                    tokens=len(ids), terminated=terminated, reward=reward["total"])
            advantages, std = group_advantages([s["total"] for s in scores])
            model.train()
            diagnostics = []
            for (ids, text, terminated, old, ref), advantage in zip(completions, advantages):
                current = response_log_probs(model, prefix, ids, source_cfg["max_length"])
                loss, diag = grpo_loss(current, old, ref, advantage, cfg["clip"], cfg["beta"])
                # Truncated responses remain explicit logged rollouts; no length bonus.
                (loss / (cfg["num_generations"] * cfg["prompts_per_step"])).backward()
                rl_losses.append(float(loss.detach()))
                diagnostics.append(diag)
                del current, loss
            ce = supervised_loss(model, collator, row)
            if not torch.isfinite(ce):
                raise FloatingPointError("Nonfinite SFT anchor loss")
            (cfg["sft_weight"] * ce / cfg["prompts_per_step"]).backward()
            sft_losses.append(float(ce.detach()))
            records.append(dict(id=row["id"], scenario=row["scenario"], reward_std=std,
                responses=[dict(answer=c[1], tokens=len(c[0]), terminated=c[2], reward=s,
                                advantage=a, **d)
                           for c, s, a, d in zip(completions, scores, advantages, diagnostics)]))
            del prefix, completions, ce
        audit_training_scope(model, "llm_lora", gradients=True)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainables, cfg["max_grad_norm"], error_if_nonfinite=True)
        if float(grad_norm) == 0:
            raise ValueError("No trainable gradient signal")
        optimizer.step()
        torch.cuda.synchronize()
        step = index + 1
        record = dict(step=step, seconds=time.perf_counter() - tick, records=records,
            mean_sft_ce=sum(sft_losses) / len(sft_losses), mean_rl_loss=sum(rl_losses) / len(rl_losses),
            gradient_norm=float(grad_norm), peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            zero_variance_groups=sum(r["reward_std"] == 0 for r in records))
        write_json(out / "steps" / f"step-{step:06d}.json", record)
        log("grpo_step_complete", **{k: v for k, v in record.items() if k != "records"})
        stopping = STOP or (args.stop_after is not None and step >= args.stop_after)
        if step % cfg["save_steps"] == 0 or step == horizon or stopping:
            save_checkpoint(out, model, optimizer, step, identity_hash)
        if args.mode == "pilot" and not stopping and (step % cfg["eval_steps"] == 0 or step == horizon):
            panel = valid if step == horizon else valid[:cfg["monitor_samples"]]
            evaluate(model, processor, collator, panel, ontology, cfg, out, step)
        if stopping:
            break
    if args.mode == "pilot" and step == horizon and not (
            out / "validation" / f"step-{step:06d}" / "metrics.json").exists():
        evaluate(model, processor, collator, valid, ontology, cfg, out, step)
    steps = [json.loads(p.read_text()) for p in sorted((out / "steps").glob("step-*.json"))]
    report = dict(identity=identity, mode=args.mode, completed=step == horizon,
        step=step, horizon=horizon, seconds_this_invocation=time.perf_counter() - started,
        mean_step_seconds=sum(r["seconds"] for r in steps) / len(steps) if steps else None,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        sampled_responses=sum(len(r["records"]) * cfg["num_generations"] for r in steps),
        gradient_scope="language_attention_lora_only", reward_judge=False, bertscore_reward=False)
    write_json(out / "REPORT.json", report)
    log("grpo_complete" if report["completed"] else "grpo_stopped", step=step, output=str(out))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps(dict(event="grpo_failed", error=type(exc).__name__, reason=str(exc)),
                         ensure_ascii=False), flush=True)
        raise
