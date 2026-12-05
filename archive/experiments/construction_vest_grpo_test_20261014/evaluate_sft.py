"""Evaluate the validation-selected VEST GRPO checkpoint on the frozen test split.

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
from data_contract import POLICY_FIELDS, candidate_seed

STOP = False


def request_stop(signum, frame):
    """Finish and save the current image before stopping on SIGINT/SIGTERM."""
    global STOP
    STOP = True


def verify_selection(config, adapter, selection):
    """Require an intact completed checkpoint selected by full validation only."""
    if (selection.get('selection_policy', {}).get('criterion') != 'full_validation_macro_f1'
            or selection.get('test_used') is not False):
        raise ValueError('Checkpoint selection must use validation Macro F1, never test')
    report_path = Path(selection['report'])
    if sha256(report_path) != selection['report_sha256']:
        raise ValueError('Selected validation report changed')
    report = json.loads(report_path.read_text())
    if (report.get('status') != 'complete' or report.get('split') != 'validation'
            or report.get('count') != 1647 or report.get('step') != config['selected_step']
            or report.get('macro_f1') != selection['macro_f1']):
        raise ValueError('Selected validation report is incomplete or inconsistent')
    source = json.loads(Path(config['source_run_identity']).read_text())
    complete = json.loads((adapter / 'COMPLETE.json').read_text())
    if (complete['step'] != config['selected_step'] or complete['identity_key'] != source['key']
            or complete['manifest_sha256'] != sha256(adapter / 'MANIFEST.json')):
        raise ValueError('Checkpoint completion marker is inconsistent')
    manifest = json.loads((adapter / 'MANIFEST.json').read_text())
    for name, expected in manifest['files'].items():
        if Path(name).name != name or sha256(adapter / name) != expected:
            raise ValueError('Checkpoint file changed: ' + name)


def identity(config_path, adapter):
    """Fingerprint model, adapter, data, prompt, code and installed runtime."""
    config = json.loads(config_path.read_text())
    if config['split'] != 'test' or config['expected_count'] != 1647:
        raise ValueError('This execution is locked to the complete 1647-image test split')
    selection = json.loads(Path(config['source_selection']).read_text())
    if (selection['step'] != config['selected_step'] or selection['test_used']
            or adapter.resolve() != Path(selection['checkpoint']).resolve()):
        raise ValueError('Adapter must be the checkpoint selected using validation only')
    if config.get('evaluation_only') is not True or config.get('stage') != 'grpo':
        raise ValueError('This entrypoint only evaluates a completed VEST GRPO checkpoint')
    verify_selection(config, adapter, selection)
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
        raise FileNotFoundError("A trained VEST GRPO adapter with adapter_config.json is required")
    weights = list(adapter.glob("adapter_model*.safetensors")) + list(adapter.glob("adapter_model*.bin"))
    if not weights:
        raise FileNotFoundError("VEST adapter weights are missing")
    actual_adapter_hashes = {p.name: sha256(p) for p in [adapter / 'adapter_config.json'] + weights}
    if actual_adapter_hashes != config['expected_adapter_sha256']:
        raise ValueError('Selected GRPO adapter bytes changed')
    if sha256(config['dataset']) != config['expected_dataset_sha256']:
        raise ValueError('Frozen G5/VEST test dataset changed')
    policies = read_jsonl(config['prepared_policy_dataset'])
    prompt = prompt_path.read_text().strip()
    if len(policies) != len(rows):
        raise ValueError('Prepared test policy count changed')
    for row, policy in zip(rows, policies):
        if set(policy) != POLICY_FIELDS or policy['prompt'] != prompt:
            raise ValueError('Policy fields or frozen VEST prompt changed')
        if any(row[key] != policy[key] for key in POLICY_FIELDS - {'prompt'}):
            raise ValueError('Test image metadata differs from frozen policy inputs')
    test_ids = {r['id'] for r in rows}
    for split in ('train', 'validation'):
        other = read_jsonl(Path(config['original_dataset_dir']) / (split + '.jsonl'))
        if test_ids.intersection(r['id'] for r in other):
            raise ValueError('Test IDs overlap another split')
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
        "prepared_policy_sha256": sha256(config['prepared_policy_dataset']),
        "source_selection_sha256": sha256(config['source_selection']),
        "source_run_identity_sha256": sha256(config['source_run_identity']),
    }
    source = json.loads(Path(config['source_run_identity']).read_text())
    for name in ('seed', 'max_new_tokens', 'min_pixels', 'max_pixels', 'model_path',
                 'max_context_tokens', 'lora_rank', 'lora_alpha', 'dtype', 'attention'):
        if config[name] != source['config'][name]:
            raise ValueError('Evaluation differs from GRPO validation: ' + name)
    for name, version in record['runtime'].items():
        source_name = 'Pillow' if name == 'pillow' else name
        if version != source['runtime'][source_name]:
            raise ValueError('Installed runtime changed: ' + name)
    for name in ('runtime.py', 'data_contract.py'):
        if record['code_sha256'][name] != source['code'][name]:
            raise ValueError('Inference source differs from the completed GRPO run')
    if record['base_model_sha256'] != source['model_files']:
        raise ValueError('Base model differs from the completed GRPO run')
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return config, rows, prompt, {"key": key, **record}


def load_runtime(config, adapter):
    """Reuse the completed GRPO validation runtime, freeze all weights, and guard GPU 0."""
    import torch
    from runtime import VestRuntime
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or torch.cuda.device_count() != 1:
        raise ValueError('This test evaluation requires physical GPU 0 only')
    free, total = torch.cuda.mem_get_info(0)
    if free / 2**30 < config['minimum_free_gib'] or (total-free) / 2**30 > 2:
        raise RuntimeError('GPU 0 is occupied or has insufficient free memory')
    # The runtime's sft mode loads one policy only. The adapter is the GRPO
    # checkpoint above; no SFT training or frozen reference is needed for inference.
    engine = VestRuntime(config, 'sft', initial_adapter=str(adapter))
    engine.model.requires_grad_(False)
    engine.model.eval()
    return torch, engine.processor, engine


def infer(row, prompt, config, runtime):
    """Use the same seed/pixels/tokens as GRPO validation; omit all GT fields."""
    torch, _, engine = runtime
    policy = {key: row[key] for key in POLICY_FIELDS - {'prompt'}}
    policy['prompt'] = prompt
    torch.cuda.synchronize(); start = time.monotonic()
    sample = engine.sample(policy, candidate_seed(config['seed'], 0, row['id']), count=1, greedy=True)[0]
    torch.cuda.synchronize()
    return {'id': row['id'], 'text': sample['text'], 'generated_ids': sample['ids'].tolist(),
            'generated_tokens': sample['tokens'], 'terminated': sample['terminated'],
            'seconds': time.monotonic() - start}


def profile_rows(rows):
    """Probe large images and an existing EXIF-rotated raster without changing its pixels."""
    selected = sorted(rows, key=lambda r: (-r['width']*r['height'], r['id']))[:4]
    rotated = next((r for r in rows if r['exif_orientation'] != 1), None)
    if rotated is not None and not any(r['exif_orientation'] != 1 for r in selected):
        selected[-1] = rotated
    return selected


def validation_parity(config, prompt, runtime):
    """Check exact generated token IDs against saved validation; never select on test scores."""
    rows = read_jsonl(Path(config['original_dataset_dir']) / 'validation.jsonl')
    saved = {r['id']: r for r in read_jsonl(config['validation_predictions'])}
    chosen = {rows[0]['id']: rows[0], max(rows, key=lambda r:r['width']*r['height'])['id']: max(rows, key=lambda r:r['width']*r['height'])}
    rotated = next((r for r in rows if r['exif_orientation'] != 1), None)
    if rotated is not None:
        chosen[rotated['id']] = rotated
    matches = {identifier: infer(row, prompt, config, runtime)['generated_ids'] == saved[identifier]['generated_ids']
               for identifier, row in chosen.items()}
    if not all(matches.values()):
        raise ValueError('Greedy outputs differ from the saved GRPO validation')
    return matches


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
    runtime = None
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
            if (profile.get("identity_key") != ident["key"] or profile.get("status") != "complete"
                    or profile.get("token_repeat_exact") is not True
                    or profile.get('validation_token_parity_exact') is not True):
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
        selected = rows if args.mode == "full" else profile_rows(rows)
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
                atomic_json(args.output / 'STATUS.json', {'status':'running', 'mode':args.mode,
                            'split':'test', 'completed':i+1, 'total':len(selected),
                            'physical_gpu':0, 'identity_key':ident['key']})
                event(log, "progress", completed=i+1, total=len(selected), last_id=row["id"])
            if STOP:
                atomic_json(args.output / "STATUS.json", {"status": "interrupted", "completed": len(records), "identity_key": ident["key"]})
                event(log, "interrupted", completed=len(records), resume_supported=True)
                return
        if args.mode == "profile":
            repeated = [infer(r, prompt, config, runtime) for r in selected]
            exact = all(a["generated_ids"] == b["generated_ids"] for a, b in zip(records, repeated))
            mean_seconds = sum(r["seconds"] for r in repeated) / len(repeated)
            parity = validation_parity(config, prompt, runtime)
            result = {"status": "complete" if exact else "failed", "identity_key": ident["key"],
                      "device": device, "token_repeat_exact": exact, "samples": [r["id"] for r in selected],
                      "mean_seconds_per_image": mean_seconds,
                      "rough_full_test_hours": mean_seconds * len(rows) / 3600,
                      "validation_token_parity": parity, "validation_token_parity_exact": True,
                      "selected_step":config['selected_step'], "physical_gpu":1,
                      "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                      "limitation": "Four images, batch=1; ETA excludes model load. Not a worst-case VRAM bound or a cross-hardware determinism guarantee."}
            atomic_json(args.output / "PROFILE.json", result)
            atomic_json(args.output / 'STATUS.json', {'status':result['status'], 'mode':'profile'})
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
            report.update({"status": "complete", "stage": "vest_grpo", "split": config["split"],
                           "identity_key": ident["key"], "device": device, "dataset_sha256": ident["dataset_sha256"],
                           "predictions_sha256": sha256(args.output / "predictions.jsonl"),
                           "per_sample_sha256": sha256(args.output / "per_sample.jsonl"),
                           "elapsed_this_invocation_seconds": time.monotonic() - start})
            report.update(selected_step=config['selected_step'], physical_gpu=0, decoding='greedy',
                          max_new_tokens=config['max_new_tokens'], api_calls=0,
                          total_inference_seconds=sum(r['seconds'] for r in records))
            atomic_json(args.output / "REPORT.json", report)
            atomic_json(args.output / "STATUS.json", {"status": "complete", "count": len(records)})
            event(log, "evaluation_completed", count=len(records), assessment_accuracy=report["assessment_accuracy"])
    except Exception as exc:
        atomic_json(args.output / 'STATUS.json', {'status':'failed', 'mode':args.mode,
                    'error_type':type(exc).__name__, 'reason':str(exc)})
        event(log, "failed", error=type(exc).__name__, reason=str(exc))
        raise
    finally:
        if runtime is not None:
            runtime[2].close()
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
