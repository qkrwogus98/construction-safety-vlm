"""Verify exact GPU profile replay across fresh trainer processes.

This command performs disposable profile updates, never a full training run.
It must be explicitly invoked on the training host; installing this file is not
evidence that GPU memory, execution, or replay has been verified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RESOURCE_FIELDS = frozenset({"seconds", "phase_seconds", "peak_allocated_gib", "peak_reserved_gib"})


def timestamp():
    """Return an unambiguous timestamp for verification artifacts and progress."""
    return datetime.now(timezone.utc).isoformat()


def log(event, **values):
    """Emit concise progress without loading a model or dumping tensor contents."""
    print(json.dumps(dict(time=timestamp(), event=event, **values), allow_nan=False), flush=True)


def file_hash(path):
    """Hash exact bytes without deserializing the file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    """Publish a finite JSON result atomically inside this fresh verifier folder."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def read_json(path):
    """Read one trainer artifact whose producing process has already exited."""
    return json.loads(Path(path).read_text())


def source_hashes():
    """Freeze the local executable sources, including this verification procedure."""
    files = set(ROOT.glob("*.py"))
    files.update((ROOT / "baseline").glob("*.py"))
    files.update((ROOT / "tests" / "fixtures").glob("*.py"))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in sorted(files)}


def check_inputs(config_path, expected_config_hash, expected_sources):
    """Refuse to compare attempts after any config or local source modification."""
    if file_hash(config_path) != expected_config_hash:
        raise ValueError("Input configuration changed during GPU verification")
    if source_hashes() != expected_sources:
        raise ValueError("Local executable sources changed during GPU verification")


def scientific_record(value):
    """Remove only known timing and allocator fields; retain every training value."""
    if isinstance(value, dict):
        return {key: scientific_record(item) for key, item in value.items() if key not in RESOURCE_FIELDS}
    if isinstance(value, list):
        return [scientific_record(item) for item in value]
    return value


def require_exact(left, right, path="root"):
    """Compare nested state with exact dtype/shape/value equality and no tolerance."""
    import numpy as np
    import torch

    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        if not (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left, right)):
            raise ValueError(f"Tensor mismatch at {path}")
    elif isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        if not (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                and left.dtype == right.dtype and left.shape == right.shape
                and np.array_equal(left, right)):
            raise ValueError(f"Array mismatch at {path}")
    elif type(left) is not type(right):
        raise ValueError(f"Type mismatch at {path}: {type(left).__name__} versus {type(right).__name__}")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"Mapping keys differ at {path}")
        for key in left:
            require_exact(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError(f"Sequence length differs at {path}")
        for index, (first, second) in enumerate(zip(left, right)):
            require_exact(first, second, f"{path}[{index}]")
    elif left != right:
        raise ValueError(f"Value mismatch at {path}")


def run_attempt(name, command, log_path, environment, attempts, expected_exit):
    """Run one real trainer process with its own exclusive log and periodic status."""
    attempt = dict(name=name, command=command, log=str(log_path), started_at=timestamp(),
                   expected_exit_code=expected_exit)
    attempts.append(attempt)
    started = time.perf_counter()
    log("gpu_replay_attempt_started", name=name, log=str(log_path), expected_exit_code=expected_exit)
    with Path(log_path).open("x") as output:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        attempt["pid"] = process.pid
        try:
            while True:
                try:
                    return_code = process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    log("gpu_replay_attempt_running", name=name,
                        elapsed_seconds=round(time.perf_counter() - started, 1), log=str(log_path))
        except BaseException:
            # Clean up only the child process group created by this attempt.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=30)
            attempt.update(exit_code=process.returncode, completed_at=timestamp(),
                           elapsed_seconds=time.perf_counter() - started, interrupted=True)
            raise
    attempt.update(exit_code=return_code, completed_at=timestamp(),
                   elapsed_seconds=time.perf_counter() - started)
    log("gpu_replay_attempt_finished", name=name, exit_code=return_code,
        elapsed_seconds=round(attempt["elapsed_seconds"], 1))
    if return_code != expected_exit:
        raise RuntimeError(f"{name} exited {return_code}; expected {expected_exit}; see {log_path}")


def check_profile_report(folder, horizon, complete):
    """Require real trainer reports for either the deliberate stop or completion."""
    report = read_json(folder / "profile_report.json")
    expected_step = horizon if complete else 1
    if (report.get("mode") != "profile" or report.get("horizon") != horizon
            or report.get("step") != expected_step or report.get("success") is not complete
            or report.get("reached_horizon") is not complete):
        raise ValueError(f"Unexpected profile completion state: {folder}")
    if complete and not report.get("profile_validation", {}).get("complete"):
        raise ValueError(f"GPU resource validation did not complete: {folder}")
    identity = report.get("identity", {})
    if not identity.get("gpu") or not identity.get("cuda"):
        raise ValueError(f"Report has no actual GPU/CUDA identity: {folder}")
    return report


def check_token_records(record, path):
    """Require actual sampled IDs for every rollout rather than decoded text alone."""
    groups = record.get("records")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"Missing optimizer-window groups: {path}")
    count = 0
    for group in groups:
        responses = group.get("responses")
        if not isinstance(responses, list) or not responses:
            raise ValueError(f"Missing group rollouts: {path}")
        for response in responses:
            ids = response.get("generated_token_ids")
            if (not isinstance(ids, list) or not ids or len(ids) != response.get("tokens")
                    or any(type(token) is not int or token < 0 for token in ids)):
                raise ValueError(f"Missing or malformed actual generated token IDs: {path}")
            if not {"rewards", "advantage", "kl", "clipped_fraction"} <= response.keys():
                raise ValueError(f"Incomplete rollout science record: {path}")
            count += 1
    for key in ("mean_loss", "rl_loss", "total_loss", "gradient_norm", "batch_normalization"):
        if key not in record:
            raise ValueError(f"Missing {key} in {path}")
    return count


def compare_completed_runs(first, second, horizon):
    """Compare all update records plus verified final adapter/optimizer/RNG state."""
    import torch
    import recovery

    expected_names = {f"step-{step:06d}.json" for step in range(1, horizon + 1)}
    for folder in (first, second):
        actual_names = {path.name for path in (folder / "steps").glob("step-*.json")}
        if actual_names != expected_names:
            raise ValueError(f"Unexpected or missing optimizer step records: {folder}")
    comparisons = []
    for step in range(1, horizon + 1):
        relative = Path("steps") / f"step-{step:06d}.json"
        left, right = read_json(first / relative), read_json(second / relative)
        left_count = check_token_records(left, first / relative)
        right_count = check_token_records(right, second / relative)
        if left_count != right_count:
            raise ValueError(f"Rollout counts differ at optimizer step {step}")
        require_exact(scientific_record(left), scientific_record(right), f"step[{step}]")
        comparisons.append(dict(step=step, rollouts=left_count, exact=True,
                                uninterrupted_sha256=file_hash(first / relative),
                                resumed_sha256=file_hash(second / relative)))
    controls = [read_json(folder / "run_control.json") for folder in (first, second)]
    require_exact(controls[0], controls[1], "run_control")
    run_hash = controls[0]["run_hash"]
    checkpoints = [folder / f"checkpoint-{horizon}" for folder in (first, second)]
    for checkpoint in checkpoints:
        if recovery.verify_checkpoint(checkpoint, run_hash) != horizon:
            raise ValueError(f"Wrong final checkpoint step: {checkpoint}")
    adapter_hashes = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        hashes = [file_hash(folder / name) for folder in checkpoints]
        if hashes[0] != hashes[1]:
            raise ValueError(f"Final adapter file bytes differ: {name}")
        adapter_hashes[name] = hashes[0]
    # These state files were produced in this invocation and checksum-verified above.
    states = [torch.load(folder / "state.pt", map_location="cpu", weights_only=False)
              for folder in checkpoints]
    if any(state.get("step") != horizon or not {"optimizer", "rng"} <= state.keys() for state in states):
        raise ValueError("Final state lacks the expected optimizer/RNG checkpoint")
    require_exact(states[0], states[1], "checkpoint_state")
    return dict(step_comparisons=comparisons, compared_rollouts=sum(row["rollouts"] for row in comparisons),
                final_adapter_files_sha256=adapter_hashes, final_optimizer_rng_exact=True,
                exact_step_records=True, run_hash=run_hash,
                final_checkpoints=[str(path) for path in checkpoints])


def main():
    """Run uninterrupted and split/resumed profiles in three separate OS processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-optimizer-updates", action="store_true",
                        help="Explicitly authorize disposable GPU profile updates")
    args = parser.parse_args()
    if not args.allow_optimizer_updates:
        parser.error("This verifier runs disposable optimizer updates; --allow-optimizer-updates is required")
    config_path = args.config.resolve(strict=True)
    config = read_json(config_path)
    import train
    train.validate_config(config, "profile")
    horizon = config["profile_steps"]
    if type(horizon) is not int or horizon < 2:
        parser.error("profile_steps must be an integer of at least 2")
    if config.get("record_generated_token_ids") is not True:
        parser.error("record_generated_token_ids=true is required for exact replay evidence")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    config_hash = file_hash(config_path)
    sources = source_hashes()
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(config["seed"])
    environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")
    started = time.perf_counter()
    report = dict(success=False, status="running", started_at=timestamp(),
                  scope="disposable_gpu_profile_separate_process_replay", full_training_started=False,
                  profile_steps=horizon, input_config=str(config_path), input_config_sha256=config_hash,
                  verifier_source_sha256=sources, python_executable=sys.executable,
                  environment={name: environment.get(name) for name in
                               ("CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG")},
                  attempts=[], limitation="Configured profile windows only; not a worst-case memory or cross-hardware guarantee")
    save_json(output / "CONFIG_INPUT.json", config)
    save_json(output / "GPU_REPLAY_REPORT.json", report)
    uninterrupted, resumed = output / "uninterrupted", output / "split_resume"

    def command(folder, *extra):
        """Pass unchanged configuration to the actual training entry point."""
        return [sys.executable, str(ROOT / "train.py"), "--config", str(config_path),
                "--output", str(folder), "--mode", "profile", "--allow-optimizer-updates", *extra]

    try:
        check_inputs(config_path, config_hash, sources)
        run_attempt("uninterrupted", command(uninterrupted), output / "logs" / "uninterrupted.log",
                    environment, report["attempts"], expected_exit=0)
        check_inputs(config_path, config_hash, sources)
        original_report = check_profile_report(uninterrupted, horizon, complete=True)
        save_json(output / "GPU_REPLAY_REPORT.json", report)
        run_attempt("split_first_step", command(resumed, "--stop-after-step", "1"),
                    output / "logs" / "split_first_step.log", environment, report["attempts"], expected_exit=130)
        check_inputs(config_path, config_hash, sources)
        split_report = check_profile_report(resumed, horizon, complete=False)
        save_json(output / "SPLIT_FIRST_STEP_REPORT.json", split_report)
        save_json(output / "GPU_REPLAY_REPORT.json", report)
        run_attempt("resume_remaining_steps", command(resumed, "--resume"),
                    output / "logs" / "resume_remaining_steps.log", environment, report["attempts"], expected_exit=0)
        check_inputs(config_path, config_hash, sources)
        resumed_report = check_profile_report(resumed, horizon, complete=True)
        require_exact(original_report["identity"], split_report["identity"], "split_initial_identity")
        require_exact(original_report["identity"], resumed_report["identity"], "resumed_final_identity")
        verification = compare_completed_runs(uninterrupted, resumed, horizon)
        resource_fields = ("mean_step_seconds", "peak_allocated_gib", "peak_reserved_gib",
                           "estimated_training_only_hours", "profile_validation")
        report.update(verification, success=True, status="verified", completed_at=timestamp(),
                      elapsed_seconds=time.perf_counter() - started,
                      actual_gpu=original_report["identity"]["gpu"], actual_cuda=original_report["identity"]["cuda"],
                      actual_training_identity=original_report["identity"],
                      uninterrupted_profile_report=str(uninterrupted / "profile_report.json"),
                      resumed_profile_report=str(resumed / "profile_report.json"),
                      uninterrupted_resources={key: original_report.get(key) for key in resource_fields},
                      resumed_resources={key: resumed_report.get(key) for key in resource_fields},
                      comparison_excluded_fields=sorted(RESOURCE_FIELDS),
                      separate_process_resume_exact=True,
                      gradient_evidence="Exact per-step aggregate gradient norms plus final adapter and optimizer tensor equality; individual gradient tensors are not persisted")
        save_json(output / "GPU_REPLAY_REPORT.json", report)
        log("gpu_replay_verified", report=str(output / "GPU_REPLAY_REPORT.json"),
            steps=horizon, rollouts=report["compared_rollouts"], gpu=report["actual_gpu"])
    except BaseException as error:
        report.update(success=False, status="failed", completed_at=timestamp(),
                      elapsed_seconds=time.perf_counter() - started,
                      error_type=type(error).__name__, error=str(error))
        save_json(output / "GPU_REPLAY_REPORT.json", report)
        log("gpu_replay_failed", report=str(output / "GPU_REPLAY_REPORT.json"),
            error_type=type(error).__name__, reason=str(error))
        raise


if __name__ == "__main__":
    main()
