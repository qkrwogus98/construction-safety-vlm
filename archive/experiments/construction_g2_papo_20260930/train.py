"""Isolated G2 plus PAPO training with guarded GPU use and verified resumability."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from core import (
    ARMS,
    COMPONENTS,
    discordance_rate,
    group_advantages,
    rollout_seed,
    score_components,
    stable_order,
)
from optimized_runtime import optimizer_window, configure_checkpointing, validate_policy_contract
import recovery
from validation import ValidationStore, full_validation_rows, profile_rows, summarize, validation_schedule
from epoch_plan import EpochBatches, full_validation_schedule
from checkpoint_catalog import refresh_catalog
from papo_objective import validate_papo_config
from stop_control import acknowledge_stop_requests, has_stop_request, snapshot_stop_requests

STOP = False
RUN_OUTPUT = None
RUN_LOCK = None
GPU_LOCK = None


def require_available_gpu(allow_shared: bool = False) -> dict:
    """Reject occupied visible GPUs before loading weights; sharing needs explicit opt-in."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible:
        raise ValueError('CUDA_VISIBLE_DEVICES must name exactly one physical GPU index or UUID')
    query = subprocess.run(['nvidia-smi', '-i', visible, '--query-gpu=uuid', '--format=csv,noheader'],
                           text=True, capture_output=True, check=True)
    uuid = query.stdout.strip()
    if not uuid.startswith('GPU-') or '\n' in uuid:
        raise ValueError('Could not establish the visible physical GPU UUID')
    query = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                            '--format=csv,noheader,nounits'], text=True, capture_output=True, check=True)
    processes = []
    for line in query.stdout.splitlines():
        fields = [item.strip() for item in line.split(',')]
        if len(fields) >= 3 and fields[0] == uuid and fields[1] != str(os.getpid()):
            processes.append(dict(pid=fields[1], used_memory_mib=fields[2]))
    if processes and not allow_shared:
        raise RuntimeError(f'GPU {visible} is occupied: {processes}; wait for availability or explicitly use --allow-shared-gpu')
    return dict(visible=visible, uuid=uuid, existing_processes=processes, shared_opt_in=allow_shared)


def validate_training_certificates(config: dict, identity: dict) -> None:
    """Require measured profiling and exact separate-process resume checks for this identity."""
    profile_path = Path(config['profile_report'])
    certificate_path = Path(config['process_resume_report'])
    if not profile_path.is_file() or not certificate_path.is_file():
        raise ValueError('Full training requires existing GPU profile and process-resume certificates')
    profile = json.loads(profile_path.read_text())
    if (not profile.get('success') or profile.get('identity') != identity or not profile.get('reached_horizon')
            or profile.get('arm') != config['arm'] or profile.get('mode') != 'profile'
            or not profile.get('profile_validation', {}).get('complete')):
        raise ValueError('Matching successful GPU profile is required')
    certificate = json.loads(certificate_path.read_text())
    required = ('adapter_exact', 'optimizer_exact', 'rng_exact', 'step_records_exact', 'validation_answers_exact')
    if (certificate.get('success') is not True
            or certificate.get('identity_sha256') != canonical_hash(identity)
            or any(certificate.get('checks', {}).get(key) is not True for key in required)):
        raise ValueError('Exact process-resume verification is missing or does not match current identity')


def request_stop(_signum, _frame):
    """Request a checkpoint after the current optimizer step finishes."""
    global STOP
    STOP = True


def should_stop():
    """Honor the cooperative stop file only between completed steps/evaluation images."""
    global STOP
    if RUN_OUTPUT is not None and has_stop_request(RUN_OUTPUT):
        STOP = True
    return STOP


def update_best(output, result):
    """Select only complete full-validation Macro F1; earlier checkpoints win ties."""
    if not result.get('complete') or result.get('scope') != 'full_validation':
        return
    path = output / 'BEST_MACRO_F1.json'
    old = json.loads(path.read_text()) if path.exists() else None
    if old is None or (result['macro_f1'], -result['step']) > (old['macro_f1'], -old['step']):
        write_json(path, dict(step=result['step'], macro_f1=result['macro_f1'],
                   checkpoint=f"checkpoint-{result['step']}", samples=result['samples'],
                   classes=result['classes'], means=result['means'], rule='full_validation_macro_f1_earliest_tie'))


def canonical_hash(value) -> str:
    """Hash structured identity independently of JSON indentation."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha256(path: Path) -> str:
    """Hash one file incrementally for immutable run identities."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    """Write an artifact atomically on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def log(event: str, **values) -> None:
    """Emit machine-readable progress that the outer launcher persists with tee."""
    from datetime import datetime, timezone
    print(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": event, **values}, ensure_ascii=False), flush=True)


def load_rows(path: Path) -> list[dict]:
    """Read strict JSONL and reject duplicate sample identifiers."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [row["id"] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError(f"Empty or duplicate-ID dataset: {path}")
    return rows


def load_runtime(config: dict):
    """Load the frozen backend first, then expose focus-SFT evaluation utilities."""
    backend_path = str(Path(config["training_backend"]).resolve())
    sft_path = str(Path(config["sft_code"]).resolve())
    sys.path.insert(0, backend_path)
    import train_grpo as backend
    from objective import grpo_loss
    backend.verify_checkpoint = recovery.verify_checkpoint
    backend.save_checkpoint = lambda out, model, optimizer, step, identity: recovery.save_checkpoint(
        out, model, optimizer, step, identity, backend.capture_rng)
    sys.path.insert(0, sft_path)
    from rewards import score_response as object_scorer
    from focus_contract import parse_focus_response
    from situation_prompt_v5 import parse_structure
    from modeling import audit_training_scope, load_processor
    from object_matching_v2 import ObjectOntology
    return backend, grpo_loss, object_scorer, parse_focus_response, parse_structure, audit_training_scope, load_processor, ObjectOntology


def validate_config(config: dict, mode: str) -> None:
    """Reject changes that would make the two arms incomparable or unsafe to run."""
    if 'assessment_ce_alpha' in config or 'ce_reduction' in config:
        raise ValueError('Assessment CE is not part of the G2 plus PAPO experiment')
    if not isinstance(config.get('papo'), dict):
        raise ValueError('Explicit PAPO configuration dictionary is required')
    validate_papo_config(config['papo'])
    if config.get('study_stage') not in ('controlled_pilot', 'full_epoch', 'full_epochs') or config.get('train_expected_samples') != 13176:
        raise ValueError('Explicit full training pool and study stage required')
    if config['study_stage'] == 'full_epoch' and config.get('train_steps', 0) * config.get('prompts_per_step', 0) != config['train_expected_samples']:
        raise ValueError('Full epoch must expose every training image exactly once')
    if config['study_stage'] == 'full_epochs':
        if type(config.get('epochs')) is not int or config['epochs'] < 1:
            raise ValueError('Positive integer epoch count required')
        if config.get('train_steps',0)*config.get('prompts_per_step',0) != config['train_expected_samples']*config['epochs']:
            raise ValueError('Horizon must cover the full pool exactly once per epoch')
        if config.get('epoch_shuffle_scheme') != 'stable_order_epoch_v1':
            raise ValueError('Explicit reproducible per-epoch shuffle required')
    if config.get('gradient_probe_only'):
        raise ValueError('Gradient probe cannot enter the training executable')
    if config.get("arm") != 'separate_norm':
        raise ValueError('This experiment preserves the G2 separate_norm arm')
    if (config.get("temperature"), config.get("top_p"), config.get("top_k")) != (1.0, 1.0, 0):
        raise ValueError("Likelihood-correct sampling requires T=1, top_p=1, top_k=0")
    if set(config.get("reward_weights", {})) != set(COMPONENTS):
        raise ValueError("Every reward component needs one explicit weight")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0 for value in config["reward_weights"].values()):
        raise ValueError("Reward weights must be finite and nonnegative")
    for key in ("profile_steps", "train_steps", "prompts_per_step", "num_generations", "max_new_tokens",
                "eval_steps", "save_steps", "validation_expected_samples", "profile_validation_samples"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"Positive integer required: {key}")
    if config["num_generations"] < 2:
        raise ValueError("Need G>=2")
    if config.get('validation_scope') != 'full' or 'monitor_samples' in config:
        raise ValueError('This trainer requires full validation; sampled monitors are not allowed')
    if config['profile_validation_samples'] > config['validation_expected_samples']:
        raise ValueError('Resource profile cannot exceed full validation size')
    for key in ("learning_rate", "max_grad_norm", "cuda_memory_fraction"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Positive finite value required: {key}")
    if (any(isinstance(config.get(key), bool) or not isinstance(config.get(key), (int, float))
            or not math.isfinite(config[key]) for key in ('clip', 'beta', 'weight_decay'))
            or not 0 < config["clip"] < 1 or config["beta"] < 0 or config["weight_decay"] < 0):
        raise ValueError("Invalid optimizer or GRPO loss settings")
    if type(config.get('seed')) is not int:
        raise ValueError('Integer seed is required')
    if not 0 < config['cuda_memory_fraction'] <= 1:
        raise ValueError('CUDA memory fraction must be in (0, 1]')
    if mode == 'train' and (not config.get('profile_report') or not config.get('process_resume_report')):
        raise ValueError('Training requires GPU profile and exact process-resume report paths')
    if type(config.get('evaluate_at_start')) is not bool:
        raise ValueError('Explicit boolean evaluate_at_start is required')
    if config.get('policy_updates_per_rollout') != 1 or config.get('old_policy_mode') != 'current_detach':
        raise ValueError('The old-policy shortcut requires exactly one update per fresh rollout')
    if config.get('generation_mode') != 'batched' or config.get('sampling_seed_scheme') != 'group_v1':
        raise ValueError('Expected deterministic batched sampling with group_v1 seed scheme')
    if not isinstance(config.get('gradient_checkpointing'), bool):
        raise ValueError('Explicit gradient checkpointing setting required')
    if config.get('advantage_batch_normalization') != (config['arm'] == 'separate_norm'):
        raise ValueError('Final batch normalization is mandatory in G0/G2 and absent in G1')
    if config.get("sdpa_backend") not in {"flash", "math"}:
        raise ValueError("Explicit flash or math SDPA backend required")


def build_identity(config: dict) -> tuple[dict, list[dict], list[dict]]:
    """Bind code, full data, initial focus-SFT adapter and runtime versions."""
    dataset = Path(config["dataset_dir"])
    manifest = json.loads((dataset / "manifest.json").read_text())
    for split in ("train", "validation", "test"):
        if sha256(dataset / f"{split}.jsonl") != manifest["export_sha256"][split]:
            raise ValueError(f"Changed dataset split: {split}")
    if sha256(dataset / "contract.json") != manifest["contract_sha256"]:
        raise ValueError("Changed focus dataset contract")
    sft_report = json.loads(Path(config["sft_training_report"]).read_text())
    if not sft_report.get("success") or sft_report.get("optimizer_steps") != 3294:
        raise ValueError("Completed 3,294-step focus SFT report is required")
    adapter = Path(config["adapter_path"])
    adapter_hashes = {name: sha256(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    reference_adapter = Path(config['reference_adapter_path'])
    reference_hashes = {name: sha256(reference_adapter / name) for name in adapter_hashes}
    if adapter.resolve() == reference_adapter.resolve() or reference_hashes != adapter_hashes:
        raise ValueError('Independent identical SFT adapter copies required for policy/reference')
    clone_manifest = json.loads(Path(config['clone_manifest']).read_text())
    if Path(clone_manifest['source']).resolve() in (adapter.resolve(), reference_adapter.resolve()):
        raise ValueError('Both policy and reference must use independent copies of the original SFT directory')
    for name, digest in adapter_hashes.items():
        if clone_manifest['source_sha256'][name] != digest:
            raise ValueError('SFT copy changed since independent clone verification')
    root = Path(__file__).resolve().parent
    backend = Path(config["training_backend"])
    sft = Path(config["sft_code"])
    code = {str(path): sha256(path) for path in sorted(root.glob("*.py"))}
    code.update({str(path): sha256(path) for path in sorted((root / 'baseline').glob('*.py'))})
    code.update({str(path): sha256(path) for path in sorted((root / 'tools').glob('*.py'))})
    code.update({str(path): sha256(path) for path in sorted(backend.glob("*.py"))})
    for name in ("common.py", "modeling.py", "focus_contract.py", "situation_prompt_v5.py",
                 "situation_prompt_v4.py", "object_matching_v2.py", "object_ontology_v2.json"):
        code[str(sft / name)] = sha256(sft / name)
    identity = {
        "config_without_arm_and_profile_path": {key: value for key, value in config.items()
                                                 if key not in {"arm", "profile_report", "process_resume_report"}},
        "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
        "dataset_counts": manifest["counts"],
        "focus_sft_training_report_sha256": sha256(Path(config["sft_training_report"])),
        "sft_config_sha256": sha256(Path(config['sft_config'])),
        "initial_adapter_files_sha256": adapter_hashes,
        "reference_adapter_files_sha256": reference_hashes,
        "clone_manifest_sha256": sha256(Path(config["clone_manifest"])),
        "code": code,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "peft", "numpy", "Pillow")},
    }
    train, validation = load_rows(dataset / "train.jsonl"), load_rows(dataset / "validation.jsonl")
    if len(validation) != manifest['counts']['validation'] or len(validation) != config['validation_expected_samples']:
        raise ValueError('Validation must cover the entire manifest population')
    if len(train) != config['train_expected_samples']:
        raise ValueError('Full training pool count changed')
    if config['train_steps'] * config['prompts_per_step'] > len(train)*config.get('epochs',1):
        raise ValueError('Training horizon exceeds the declared data exposures')
    if {row["id"] for row in train} & {row["id"] for row in validation}:
        raise ValueError("Train/validation ID overlap")
    return identity, train, validation


def sample_seed(torch, seed: int) -> None:
    """Reset Python and CUDA RNG for one deterministic rollout candidate."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, processor, rows, runtime, ontology, config, output: Path, step: int,
             run_hash: str, scope: str, source_config: dict) -> dict:
    """Evaluate a saved checkpoint; resume per image and never publish partial accuracy."""
    backend, _, object_scorer, focus_parser, structure_parser, _, _, _ = runtime
    from rewards import assessment
    checkpoint = output / f'checkpoint-{step}'
    if backend.verify_checkpoint(checkpoint, run_hash) != step:
        raise ValueError('Evaluation requires a verified checkpoint at this exact step')
    folder = output / 'validation' / f'step-{step:06d}'
    evaluation_identity = dict(run_hash=run_hash, step=step, scope=scope,
                               checkpoint_sha256=sha256(checkpoint / 'COMPLETE.json'),
                               ids=[row['id'] for row in rows], greedy=True,
                               max_new_tokens=config['max_new_tokens'])
    store = ValidationStore(folder, evaluation_identity)
    summary_path = output / 'validation' / f'step-{step:06d}.json'
    if summary_path.exists():
        result = json.loads(summary_path.read_text())
        if result.get('identity_hash') != store.identity_hash or not result.get('complete'):
            raise ValueError('Invalid cached validation summary')
        store.completed_records()
        update_best(output, result)
        log('validation_already_complete', step=step, samples=len(rows), scope=scope)
        return result
    records = []
    started = time.perf_counter()
    training_mode = model.training
    log('validation_started', step=step, population=len(rows), scope=scope)
    try:
        with backend.evaluation_rng():
            for index, row in enumerate(rows, 1):
                cached = store.read(row['id'])
                if cached is not None:
                    records.append(cached)
                    continue
                if should_stop():
                    break
                if sha256(Path(row['image'])) != row['image_sha256']:
                    raise ValueError(f"Validation image changed: {row['id']}")
                before = time.perf_counter()
                prefix = backend.prompt_inputs(processor, row)
                if prefix['input_ids'].shape[1] + config['max_new_tokens'] > source_config['max_length']:
                    raise ValueError('Validation prompt plus generation exceeds context budget')
                ids, answer, terminated = backend.sample(model, processor, prefix, config['max_new_tokens'], False)
                rewards = score_components(answer, row, ontology, object_scorer, focus_parser, structure_parser)
                record = dict(id=row['id'], scenario=row['scenario'], answer=answer,
                              gt_assessment=row['assessment'], predicted_assessment=assessment(answer),
                              terminated=bool(terminated), tokens=len(ids),
                              hit_token_budget=len(ids) >= config['max_new_tokens'], rewards=rewards,
                              seconds=time.perf_counter() - before)
                store.save(record)
                records.append(record)
                write_json(folder / 'PROGRESS.json', dict(step=step, completed=len(records),
                           total=len(rows), complete=False, scope=scope, identity_hash=store.identity_hash))
                log('validation_progress', step=step, done=len(records), total=len(rows), id=row['id'],
                    seconds=record['seconds'], scope=scope)
                del prefix, ids
    finally:
        model.train(training_mode)
    complete = len(records) == len(rows)
    if not complete:
        log('validation_paused', step=step, completed=len(records), total=len(rows))
        return dict(complete=False, samples=len(records), total=len(rows))
    records = store.completed_records()
    result = dict(step=step, complete=True, scope=scope, identity_hash=store.identity_hash,
                  seconds_this_invocation=time.perf_counter() - started,
                  generation_seconds=sum(r['seconds'] for r in records),
                  **summarize(records), records=records)
    write_json(summary_path, result)
    write_json(folder / 'PROGRESS.json', dict(step=step, completed=len(rows), total=len(rows),
                                            complete=True, scope=scope, identity_hash=store.identity_hash))
    update_best(output, result)
    log('validation_complete', step=step, scope=scope, samples=len(records), **result['means'])
    return result


def main() -> None:
    """Profile or train one arm with resumable checkpoints and exhaustive step logs."""
    global RUN_OUTPUT, RUN_LOCK, GPU_LOCK
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("preflight", "profile", "train"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-optimizer-updates", action="store_true", help="Explicit opt-in for profile/train parameter updates")
    parser.add_argument('--allow-shared-gpu', action='store_true', help='Explicitly allow an already occupied GPU; default refuses it')
    parser.add_argument("--stop-after-step", type=int, help="Gracefully stop at a boundary; verification only, does not change horizon")
    args = parser.parse_args()
    if args.stop_after_step is not None and args.stop_after_step < 1:
        parser.error('--stop-after-step must identify a positive completed optimizer step')
    if args.mode != "preflight" and not args.allow_optimizer_updates:
        parser.error("Model updates are on hold; explicitly pass --allow-optimizer-updates when authorized")
    # Capture prior requests before hashing/loading. A direct stop.py request
    # arriving during resume initialization must not be acknowledged as old.
    resume_stop_snapshot = snapshot_stop_requests(args.output) if args.resume else None
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    config = json.loads(args.config.read_text())
    validate_config(config, args.mode)
    identity, train_rows, validation_rows = build_identity(config)
    horizon = config["profile_steps"] if args.mode == "profile" else config["train_steps"]
    epoch_batches = EpochBatches(train_rows, config['seed'], config['prompts_per_step'])
    epochs = config.get('epochs', 1)
    if horizon > epoch_batches.steps_per_epoch * epochs:
        raise ValueError('Horizon exceeds the declared number of epochs')
    validation = full_validation_rows(validation_rows, config['validation_expected_samples'], config['seed'])
    schedule = full_validation_schedule(config['train_steps'], config['eval_steps'],
                                        epoch_batches.steps_per_epoch, config.get('evaluate_at_start', True))
    preflight = {"arm": config["arm"], "mode": args.mode, "train_pool": len(train_rows),
                 "planned_unique_train_images": min(len(train_rows), horizon * config["prompts_per_step"]),
                 "planned_image_exposures": horizon * config['prompts_per_step'],
                 "epochs": epochs, "steps_per_epoch": epoch_batches.steps_per_epoch,
                 "validation_scope": 'full', "validation_samples": len(validation),
                 "validation_ids": [row['id'] for row in validation],
                 "validation_schedule": schedule, 'checkpoint_interval': config['save_steps'],
                 "normalization": "one normalization after raw sum" if config["arm"] == "raw_sum"
                                  else "component-wise group normalization, weighted sum, optimizer-batch normalization",
                 "situation_bbox_object_gate": False, "semantic_state_factuality_reward": False}
    preflight['papo'] = config['papo']
    preflight['assessment_ce_enabled'] = False
    if args.mode == "preflight":
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "IDENTITY.json", identity)
        write_json(args.output / "PREFLIGHT.json", preflight)
        log('preflight_complete', **{k: v for k, v in preflight.items() if k != 'validation_ids'})
        return

    if os.environ.get("PYTHONHASHSEED") != str(config["seed"]):
        raise ValueError(f"Launch with PYTHONHASHSEED={config['seed']}")
    gpu_context = require_available_gpu(args.allow_shared_gpu)
    lock_folder = Path(__file__).resolve().parent / 'gpu_locks'
    lock_folder.mkdir(exist_ok=True)
    GPU_LOCK = (lock_folder / f"{gpu_context['uuid']}.lock").open('a+')
    fcntl.flock(GPU_LOCK.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Query again while holding our experiment's GPU lock to prevent two launchers
    # from both observing an idle device before either starts the CUDA context.
    gpu_context = require_available_gpu(args.allow_shared_gpu)
    log('gpu_guard_passed', **gpu_context)
    runtime = load_runtime(config)
    backend, grpo_loss, object_scorer, focus_parser, structure_parser, audit_scope, load_processor, Ontology = runtime
    import torch
    from transformers import set_seed
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Expose exactly one BF16-capable GPU")
    torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], 0)
    set_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(config["sdpa_backend"] == "flash")
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(config["sdpa_backend"] == "math")
    torch.backends.cuda.enable_cudnn_sdp(False)
    log("attention_backend", backend=config["sdpa_backend"],
        flash=torch.backends.cuda.flash_sdp_enabled(), math=torch.backends.cuda.math_sdp_enabled(),
        deterministic=torch.are_deterministic_algorithms_enabled())
    identity.update({"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda})
    if args.mode == "train":
        validate_training_certificates(config, identity)
    run_hash = canonical_hash({"identity": identity, "arm": config["arm"], "mode": args.mode, "horizon": horizon})
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    RUN_LOCK = (output.parent / ('.' + output.name + '.lock')).open('a+')
    fcntl.flock(RUN_LOCK.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    RUN_OUTPUT = output
    start_step, state, adapter = 0, None, Path(config["adapter_path"])
    if output.exists() and not args.resume:
        raise FileExistsError("Output exists; pass --resume or choose a fresh path")
    if args.resume:
        if json.loads((output / "identity.json").read_text()) != identity:
            raise ValueError("Resume identity changed")
        adapter, start_step = recovery.recover_latest(output, run_hash)
        state = torch.load(adapter / "state.pt", map_location="cpu", weights_only=False)
        if state["step"] != start_step:
            raise ValueError("Checkpoint optimizer step mismatch")
        archive = recovery.archive_superseded(output, start_step)
        log("resume_recovered", step=start_step, checkpoint=str(adapter), previous_attempt=str(archive))
    output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        acknowledged = acknowledge_stop_requests(output, resume_stop_snapshot)
        log('previous_stop_requests_acknowledged', requests=acknowledged,
            new_request_pending=has_stop_request(output))
    write_json(output / "identity.json", identity)
    write_json(output / "PREFLIGHT.json", preflight)
    write_json(output / "run_control.json", {"arm": config["arm"], "mode": args.mode,
                                               "horizon": horizon, "run_hash": run_hash})
    write_json(output / 'trainer_process.json', dict(pid=os.getpid(), output=str(output),
               gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), start_time=time.time(), run_hash=run_hash))
    snapshot = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              text=True, capture_output=True)
    write_json(output / "gpu_context.json", {"returncode": snapshot.returncode, "processes": snapshot.stdout})
    source_config = json.loads(Path(config["sft_config"]).read_text())
    processor = load_processor(source_config)
    ontology = Ontology.load(Path(config["sft_code"]) / "object_ontology_v2.json")
    model = backend.load_policy(source_config, adapter, True)
    configure_checkpointing(model, config["gradient_checkpointing"])
    reference = backend.load_policy(source_config, Path(config["reference_adapter_path"]), False)
    validate_policy_contract(model, reference)
    audit_scope(model, 'llm_lora', gradients=False)
    trainables = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainables, lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"], foreach=False)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        backend.restore_rng(state["rng"])
    else:
        set_seed(config["seed"])
    ordered = stable_order(train_rows, config["seed"])
    if args.mode == "profile":
        hard = sorted(train_rows, key=lambda row: (len(row["answer"]), row["width"] * row["height"]), reverse=True)
        ordered = list({row["id"]: row for row in hard[:16] + ordered}.values())
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if start_step == 0 and state is None:
        backend.save_checkpoint(output, model, optimizer, 0, run_hash)
    # Save before evaluation so a several-hour interrupted evaluation can resume at
    # the exact adapter/optimizer/RNG state, without repeating any optimizer update.
    if args.mode == 'train' and start_step in schedule and not should_stop():
        evaluate(model, processor, validation, runtime, ontology, config, output, start_step,
                 run_hash, 'full_validation', source_config)
        refresh_catalog(output, epoch_batches.steps_per_epoch, epochs, len(validation))
    torch.cuda.reset_peak_memory_stats()
    durations = []
    log("grpo_start", arm=config["arm"], mode=args.mode, start_step=start_step, horizon=horizon,
        prompts_per_step=config["prompts_per_step"], generations=config["num_generations"])
    step = start_step
    for index in range(start_step, horizon):
        if should_stop():
            backend.save_checkpoint(output, model, optimizer, step, run_hash)
            break
        started = time.perf_counter()
        if args.mode == 'profile':
            rows = ordered[index * config['prompts_per_step']:(index + 1) * config['prompts_per_step']]
            epoch_number, step_in_epoch, epoch_order_hash = 1, index+1, None
        else:
            rows, epoch_number, step_in_epoch, epoch_order_hash = epoch_batches.batch(index)
        for row in rows:
            if sha256(Path(row['image'])) != row['image_sha256']:
                raise ValueError(f"Image changed: {row['id']}")
        step_records, losses, gradient_norm, batch_audit, phase_seconds = optimizer_window(
            model, reference, processor, rows, runtime, ontology, config, source_config,
            optimizer, index + 1, sample_seed, log)
        step = index + 1
        seconds = time.perf_counter() - started
        durations.append(seconds)
        component_signal = {name: sum(record["normalization"]["component_std"][name] > 0
                                      for record in step_records) for name in COMPONENTS}
        record = {"step": step, "seconds": seconds, "arm": config["arm"],
                  "epoch": epoch_number, "step_in_epoch": step_in_epoch, "epoch_order_hash": epoch_order_hash,
                  "mean_loss": sum(losses) / len(losses), "gradient_norm": float(gradient_norm),
                  "papo": batch_audit.get('papo', {}),
                  "rl_loss": batch_audit.get('papo', {}).get('mean_rl_loss', sum(losses) / len(losses)),
                  "total_loss": sum(losses) / len(losses),
                  "old_policy_mode": "current_detach_mu1",
                  "batch_normalization": batch_audit, "phase_seconds": phase_seconds,
                  "component_signal_groups": component_signal,
                  "raw_total_signal_groups": sum(record["normalization"]["raw_total_std"] > 0 for record in step_records),
                  "hit_token_budget_rollouts": sum(response["hit_token_budget"] for item in step_records
                                                   for response in item["responses"]),
                  "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                  "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                  "records": step_records}
        write_json(output / "steps" / f"step-{step:06d}.json", record)
        log("grpo_step_complete", **{key: value for key, value in record.items() if key != "records"})
        if args.stop_after_step is not None and step >= args.stop_after_step:
            request_stop(None, None)
        validation_due = args.mode == 'train' and step in schedule
        if validation_due or step % config['save_steps'] == 0 or STOP or args.mode == 'profile':
            backend.save_checkpoint(output, model, optimizer, step, run_hash)
        if args.mode == 'train' and step % epoch_batches.steps_per_epoch == 0:
            refresh_catalog(output, epoch_batches.steps_per_epoch, epochs, len(validation))
            log('epoch_checkpoint_saved', epoch=epoch_number, step=step, checkpoint=f'checkpoint-{step}')
        if validation_due and not should_stop():
            evaluate(model, processor, validation, runtime, ontology, config, output, step,
                     run_hash, 'full_validation', source_config)
            refresh_catalog(output, epoch_batches.steps_per_epoch, epochs, len(validation))
        if should_stop():
            backend.save_checkpoint(output, model, optimizer, step, run_hash)
            break
    profile_validation = None
    if args.mode == 'profile' and step == horizon and not should_stop():
        probe = profile_rows(validation, config['profile_validation_samples'], config['seed'])
        profile_validation = evaluate(model, processor, probe, runtime, ontology, config, output, step,
                                      run_hash, 'resource_probe_not_performance', source_config)
    completed_validation_steps = []
    if args.mode == 'train':
        for required_step in schedule:
            path = output / 'validation' / f'step-{required_step:06d}.json'
            if path.exists():
                result = json.loads(path.read_text())
                if result.get('complete') and result.get('scope') == 'full_validation' and result.get('samples') == len(validation):
                    completed_validation_steps.append(required_step)
    validation_ready = (completed_validation_steps == schedule if args.mode == 'train' else
                        bool(profile_validation and profile_validation.get('complete')))
    report = {"success": step == horizon and validation_ready, "reached_horizon": step == horizon, "identity": identity,
              "arm": config["arm"], "mode": args.mode, "step": step, "horizon": horizon,
              "mean_step_seconds": sum(durations) / len(durations) if durations else None,
              "estimated_training_only_hours": (sum(durations) / len(durations) * config['train_steps'] / 3600) if durations else None,
              'full_validation_schedule': schedule, 'completed_validation_steps': completed_validation_steps,
              'papo': config['papo'], 'assessment_ce_enabled': False, 'study_stage': config['study_stage'],
              'profile_validation': {k: v for k, v in (profile_validation or {}).items() if k != 'records'},
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
              "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
              "situation_bbox_object_gate": False, "semantic_state_factuality_reward": False,
              "trl_used": False, "training_pool_size": len(train_rows),
              "unique_training_images_presented": min(len(train_rows), step * config["prompts_per_step"]),
              "training_image_exposures": step * config['prompts_per_step'],
              "epochs_planned": epochs, "epochs_completed": step // epoch_batches.steps_per_epoch,
              "steps_per_epoch": epoch_batches.steps_per_epoch}
    write_json(output / ("profile_report.json" if args.mode == "profile" else "REPORT.json"), report)
    log("grpo_run_complete" if report["success"] else "grpo_run_stopped", **{k: v for k, v in report.items() if k != "identity"})
    if not report['success']:
        raise SystemExit(130)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"event": "situation_iou_grpo_failed", "error": type(error).__name__,
                          "reason": str(error)}, ensure_ascii=False), flush=True)
        raise
