"""VEST pre-GRPO evaluation: preflight -> measured profile -> full validation.

This is an evaluation adapter, not a VEST SFT/GRPO trainer. Evaluation is
greedy, batch size 1, bf16, Flash SDPA. No semantic judge is called.
"""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import signal
import time
from pathlib import Path
from common import atomic_json, code_hashes, event, read_jsonl, sha256
from evaluate_saved import score

STOP = False


def request_stop(signum, frame):
    """Finish and save the current image before stopping on SIGINT/SIGTERM."""
    global STOP
    STOP = True


def identity(config_path, adapter):
    """Fingerprint model, adapter, data, prompt, code and installed runtime."""
    config = json.loads(config_path.read_text())
    if config.get("initial_adapter_path"):
        raise ValueError("No inherited Focus SFT adapter is allowed")
    if config.get("coordinate_contract") != "normalized_1000_xyxy" or config.get("dtype") != "bfloat16" or config.get("attention") != "sdpa_flash_only":
        raise ValueError("Unsupported coordinate/dtype/attention contract; change implementation explicitly")
    prompt_path = config_path.parent / config["prompt_file"]
    rows = read_jsonl(config["dataset"])
    if len(rows) != config["expected_count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Dataset count/unique ID mismatch")
    # Check input paths without importing torch or reserving GPU memory.
    missing = [r["id"] for r in rows if not Path(r["image"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing images: {len(missing)}")
    if not adapter.is_dir() or not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError("A trained VEST SFT adapter with adapter_config.json is required")
    weights = list(adapter.glob("adapter_model*.safetensors")) + list(adapter.glob("adapter_model*.bin"))
    if not weights:
        raise FileNotFoundError("VEST adapter weights are missing")
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    if str(adapter_config.get("base_model_name_or_path")) not in (config["model_path"], "Qwen/Qwen3-VL-4B-Instruct"):
        raise ValueError("Adapter base model does not match Qwen3-VL-4B-Instruct")
    model = Path(config["model_path"])
    model_files = [p for p in model.iterdir() if p.is_file() and p.suffix in (".json", ".safetensors", ".bin", ".txt", ".jinja")]
    if not any(p.suffix in (".safetensors", ".bin") for p in model_files):
        raise FileNotFoundError("Base-model weight files are missing")
    runtime = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "pillow", "safetensors")}
    record = {
        "config": config, "config_sha256": sha256(config_path),
        "prompt_sha256": sha256(prompt_path), "dataset_sha256": sha256(config["dataset"]),
        "adapter_path": str(adapter.resolve()),
        "adapter_sha256": {p.name: sha256(p) for p in sorted([adapter / "adapter_config.json"] + weights)},
        "base_model_sha256": {p.name: sha256(p) for p in sorted(model_files)},
        "code_sha256": code_hashes(), "runtime": runtime, "python": platform.python_version(),
    }
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return config, rows, prompt_path.read_text(), {"key": key, **record}


def load_runtime(config, adapter):
    """Load only the explicit adapter on the original base, with fixed inference settings."""
    import random
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    processor.image_processor.size = {"shortest_edge": config["min_pixels"], "longest_edge": config["max_pixels"]}
    processor.tokenizer.padding_side = "right"
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        config["model_path"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    model.requires_grad_(False)
    return torch, processor, model.to("cuda").eval()


def infer(row, prompt, config, runtime):
    """Generate from image+fixed prompt only; GT labels/boxes never enter the model."""
    torch, processor, model = runtime
    from PIL import Image
    from transformers import GenerationConfig
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if sha256(row["image"]) != row["image_sha256"]:
        raise ValueError(f"Image hash changed: {row['id']}")
    with Image.open(row["image"]) as source:
        if source.size != (row["width"], row["height"]) or int(source.getexif().get(274, 1)) != 1:
            raise ValueError(f"Image dimensions/orientation mismatch: {row['id']}")
        image = Image.new("RGB", source.size)
        image.paste(source.convert("RGB"))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[template], images=[image], return_tensors="pt").to("cuda")
    length = inputs["input_ids"].shape[1]
    if length + config["max_new_tokens"] > config["max_context_tokens"]:
        raise ValueError(f"Context limit exceeded: {row['id']}")
    sample_seed = (config["seed"] + int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16)) % (2**32)
    torch.manual_seed(sample_seed); torch.cuda.manual_seed_all(sample_seed)
    base = model.get_base_model()
    if hasattr(base.model, "rope_deltas"):
        base.model.rope_deltas = None
    eos = model.generation_config.eos_token_id
    generation = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=config["max_new_tokens"], use_cache=True,
        repetition_penalty=1.0, bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=eos, pad_token_id=processor.tokenizer.pad_token_id)
    torch.cuda.synchronize(); start = time.monotonic()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        ids = model.generate(**inputs, generation_config=generation)[0, length:].tolist()
    torch.cuda.synchronize()
    eos_values = eos if isinstance(eos, list) else [eos]
    return {"id": row["id"], "text": processor.tokenizer.decode(ids, skip_special_tokens=True),
            "generated_ids": ids, "generated_tokens": len(ids), "input_tokens": length,
            "terminated": bool(ids and ids[-1] in eos_values), "seconds": time.monotonic() - start}


def run(args):
    """Measure first; resume exact completed samples and persist stop/failure state."""
    if args.mode != "preflight" and (not os.environ.get("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]):
        raise ValueError("Set exactly one CUDA_VISIBLE_DEVICES before GPU execution")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    log = args.output / "events.jsonl"
    event(log, "started", mode=args.mode, adapter=str(args.adapter))
    try:
        config, rows, prompt, ident = identity(args.config, args.adapter)
        if args.mode == "preflight":
            atomic_json(args.output / "PREFLIGHT.json", {"status": "ready", "identity": ident, "count": len(rows)})
            event(log, "preflight_completed", count=len(rows), gpu_loaded=False)
            return
        identity_file = args.output / "IDENTITY.json"
        if identity_file.exists():
            if not args.resume:
                raise ValueError("Output already initialized; use --resume or a new output path")
            if json.loads(identity_file.read_text()) != ident:
                raise ValueError("Resume identity mismatch; use a new directory")
        else:
            atomic_json(identity_file, ident)
        if args.mode == "full":
            if not args.profile:
                raise ValueError("--profile PROFILE.json is mandatory before full validation")
            profile = json.loads(args.profile.read_text())
            if profile.get("identity_key") != ident["key"] or profile.get("status") != "complete" or profile.get("token_repeat_exact") is not True:
                raise ValueError("Profile identity/completion/determinism check failed")
        runtime = load_runtime(config, args.adapter)
        torch = runtime[0]
        device = {"name": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
                  "total_memory_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
                  "torch_cuda": torch.version.cuda}
        device_file = args.output / "DEVICE.json"
        if device_file.exists() and json.loads(device_file.read_text()) != device:
            raise ValueError("Device changed; restart profile/evaluation in a new directory")
        if args.mode == "full" and profile.get("device") != device:
            raise ValueError("Profile device differs from full evaluation")
        atomic_json(device_file, device)
        torch.cuda.reset_peak_memory_stats()
        signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)
        selected = rows if args.mode == "full" else sorted(rows, key=lambda r: (-r["width"]*r["height"], r["id"]))[:4]
        cache = args.output / "samples"; cache.mkdir(exist_ok=True)
        records = []
        start = time.monotonic()
        for i, row in enumerate(selected):
            path = cache / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
            if path.exists():
                record = json.loads(path.read_text())
                if record.get("identity_key") != ident["key"] or record.get("id") != row["id"]:
                    raise ValueError("Cached sample identity mismatch")
            else:
                record = {**infer(row, prompt, config, runtime), "identity_key": ident["key"]}
                atomic_json(path, record)
            records.append(record)
            if i == 0 or (i+1) % 20 == 0 or i+1 == len(selected):
                event(log, "progress", completed=i+1, total=len(selected), last_id=row["id"])
            if STOP:
                atomic_json(args.output / "STATUS.json", {"status": "interrupted", "completed": len(records), "identity_key": ident["key"]})
                event(log, "interrupted", completed=len(records), resume_supported=True)
                return
        if args.mode == "profile":
            repeated = [infer(r, prompt, config, runtime) for r in selected]
            exact = all(a["generated_ids"] == b["generated_ids"] for a, b in zip(records, repeated))
            mean_seconds = sum(r["seconds"] for r in repeated) / len(repeated)
            result = {"status": "complete" if exact else "failed", "identity_key": ident["key"],
                      "device": device, "token_repeat_exact": exact, "samples": [r["id"] for r in selected],
                      "mean_seconds_per_image": mean_seconds,
                      "rough_full_validation_hours": mean_seconds * len(rows) / 3600,
                      "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                      "limitation": "Four images, batch=1; ETA excludes model load. Not a worst-case VRAM bound or a cross-hardware determinism guarantee."}
            atomic_json(args.output / "PROFILE.json", result)
            event(log, "profile_completed", **result)
            if not exact:
                raise RuntimeError("Repeated greedy output differs")
        else:
            report, details = score(rows, records, config["grounding_expected"])
            for name, collection in (("predictions.jsonl", records), ("per_sample.jsonl", details)):
                path = args.output / name
                temp = path.with_suffix(".jsonl.tmp")
                with temp.open("w") as stream:
                    for record in collection:
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush(); os.fsync(stream.fileno())
                os.replace(temp, path)
            report.update({"status": "complete", "stage": "vest_sft_before_grpo", "split": config["split"],
                           "identity_key": ident["key"], "device": device, "dataset_sha256": ident["dataset_sha256"],
                           "predictions_sha256": sha256(args.output / "predictions.jsonl"),
                           "per_sample_sha256": sha256(args.output / "per_sample.jsonl"),
                           "elapsed_this_invocation_seconds": time.monotonic() - start})
            atomic_json(args.output / "REPORT.json", report)
            atomic_json(args.output / "STATUS.json", {"status": "complete", "count": len(records)})
            event(log, "evaluation_completed", count=len(records), assessment_accuracy=report["assessment_accuracy"])
    except Exception as exc:
        event(log, "failed", error=type(exc).__name__, reason=str(exc))
        raise
    finally:
        lock.close()


def main():
    """Parse paths explicitly so no pre-existing SFT adapter is selected by default."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("preflight", "profile", "full"))
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("eval_config.json"))
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--profile", type=Path)
    ap.add_argument("--resume", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
