"""Probe real VLM pending-rollout retry on GPU 1 with synthetic scores only.

This performs one uninterrupted optimizer update, injects a first-group judge
failure in a fresh runtime, then reloads checkpoint 0 and retries that window.
It never calls an API, trains a production run, or changes production settings.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_contract import read_config, load_rows, stable_order
from legacy import ProfileJudge, load_preparation
from objective import replay_signature
from recovery import (RunLock, atomic_json, canonical_hash, file_sha256,
                      load_training_state, log_event, save_checkpoint)
from train import (build_identity, gpu_guard, model_fingerprint,
                   optimizer_fingerprint, optimizer_for, runtime_config,
                   train_window, verified_sft_initializer)


class InjectedJudgeFailure(RuntimeError):
    """Identify the intentional failure without accepting unrelated exceptions."""


class FailAfterTwoScores(ProfileJudge):
    """Preserve ProfileJudge's original index mapping, failing in the first group."""

    def score(self, reference, candidate, question):
        """After exactly two successful calls, fail before any forward/backward."""
        if self.calls == 2:
            raise InjectedJudgeFailure("Intentional third candidate score failure")
        return super().score(reference, candidate, question)


def instrument(runtime, optimizer):
    """Count real sampler and optimizer calls without changing returned values."""
    counters = {"sample_calls": 0, "sample_image_ids": [], "optimizer_steps": 0}
    sample_method, step_method = runtime.sample, optimizer.step

    def counted_sample(row, seed, count):
        """Record which image genuinely reaches the GPU generation boundary."""
        counters["sample_calls"] += 1
        counters["sample_image_ids"].append(row["id"])
        return sample_method(row, seed, count)

    def counted_step(*args, **kwargs):
        """Record every accepted optimizer update before delegating unchanged."""
        counters["optimizer_steps"] += 1
        return step_method(*args, **kwargs)

    runtime.sample, optimizer.step = counted_sample, counted_step
    return counters


def dispose(runtime, optimizer):
    """Drop instrumentation references and release CUDA before the next runtime."""
    if runtime is not None:
        # Instrumented closures reference the runtime/optimizer. Remove them
        # before close so a previous model cannot retain VRAM between probes.
        runtime.__dict__.pop("sample", None)
        if optimizer is not None:
            optimizer.__dict__.pop("step", None)
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()
            optimizer.param_groups.clear()
        torch = runtime.torch
        runtime.close()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def run(args):
    """Compare a real uninterrupted update against checkpoint-0 pending replay."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise ValueError("This verification must expose GPU 1 only: CUDA_VISIBLE_DEVICES=1")
    config = read_config(args.config)
    if (config["stage"] != "grpo" or config["num_generations"] != 4
            or config["prompts_per_step"] != 2 or config["max_new_tokens"] != 1024):
        raise ValueError("Pending verification requires frozen GRPO G=4, 2 images, 1024 tokens")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Use a fresh pending-rollout verification output directory")
    output.mkdir(parents=True)
    runtime = optimizer = None
    started = time.perf_counter()
    with RunLock(output):
        log_event(output, "pending_gpu_verification_started", actual_api_calls=0,
                  fixture_only=True, tool_sha256=file_sha256(Path(__file__)))
        try:
            initializer = verified_sft_initializer(config)
            identity = build_identity(config, initializer)
            modules = load_preparation(config)
            rows = stable_order(load_rows(config, "train"), config["seed"], 0)[:2]
            if len(rows) != 2 or len({r["id"] for r in rows}) != 2:
                raise ValueError("Two distinct verified train images are required")
            device = gpu_guard(config, allow_shared=False)
            atomic_json(output / "IDENTITY.json", identity)
            actual = runtime_config(config)
            from runtime import VestRuntime

            def new_runtime(initial_adapter):
                """Construct the actual pinned policy and fixed reference from disk."""
                return VestRuntime(actual, "grpo", initial_adapter=initial_adapter,
                                   log=lambda event, **fields: log_event(output, event, **fields))

            # A: uninterrupted update on the original, verified SFT adapter.
            runtime = new_runtime(config["initial_adapter_path"])
            optimizer = optimizer_for(runtime, config)
            baseline_counts = instrument(runtime, optimizer)
            initial_adapter = model_fingerprint(runtime)
            initial_optimizer = optimizer_fingerprint(optimizer, runtime.torch)
            initial_reference = model_fingerprint(runtime, reference=True)
            baseline = train_window(runtime, rows, config, optimizer, 1, modules,
                                    ProfileJudge(), output / "baseline", identity["key"])
            expected_adapter = model_fingerprint(runtime)
            expected_optimizer = optimizer_fingerprint(optimizer, runtime.torch)
            baseline_reference = model_fingerprint(runtime, reference=True)
            atomic_json(output / "BASELINE_UPDATE.json", baseline)
            log_event(output, "uninterrupted_update_complete", counters=baseline_counts,
                      loss=baseline["loss"])
            dispose(runtime, optimizer)
            runtime = optimizer = None

            # B: checkpoint 0 plus a saved first-image rollout, but no update.
            failed_output = output / "retry"
            runtime = new_runtime(config["initial_adapter_path"])
            optimizer = optimizer_for(runtime, config)
            checkpoint = save_checkpoint(failed_output, 0, runtime.model, optimizer,
                                         {"step": 0, "stage": "grpo", "mode": "pending-resource-probe"},
                                         identity["key"], runtime.torch)
            failed_counts = instrument(runtime, optimizer)
            failing_judge = FailAfterTwoScores()
            failure_observed = False
            try:
                train_window(runtime, rows, config, optimizer, 1, modules, failing_judge,
                             failed_output, identity["key"])
            except InjectedJudgeFailure:
                failure_observed = True
            first_pending = failed_output / "pending" / "step-00000001" / (rows[0]["id"] + ".json")
            failed_no_update = (failure_observed and failed_counts["optimizer_steps"] == 0
                                and model_fingerprint(runtime) == initial_adapter
                                and optimizer_fingerprint(optimizer, runtime.torch) == initial_optimizer)
            failed_reference = model_fingerprint(runtime, reference=True)
            pending_files = sorted((failed_output / "pending" / "step-00000001").glob("*.json"))
            if (not failed_no_update or failing_judge.calls != 2 or failed_counts["sample_calls"] != 1
                    or pending_files != [first_pending]):
                raise RuntimeError("Injected failure did not preserve exactly one rollout before an update")
            pending_hash = file_sha256(first_pending)
            log_event(output, "intentional_failure_verified", completed_fixture_scores=failing_judge.calls,
                      optimizer_unchanged=failed_no_update, pending_count=len(pending_files), counters=failed_counts)
            dispose(runtime, optimizer)
            runtime = optimizer = None

            # C: fresh runtime/optimizer, restore checkpoint-0 RNG, retry scores.
            runtime = new_runtime(checkpoint)
            optimizer = optimizer_for(runtime, config)
            state = load_training_state(checkpoint, optimizer, runtime.torch)
            if state["step"] != 0:
                raise ValueError("The recovery checkpoint must precede the failed transaction")
            resumed_counts = instrument(runtime, optimizer)
            resumed = train_window(runtime, rows, config, optimizer, 1, modules,
                                   ProfileJudge(), failed_output, identity["key"])
            atomic_json(output / "RESUMED_UPDATE.json", resumed)
            checks = {
                "failure_observed_after_two_scores": failure_observed and failing_judge.calls == 2,
                "failed_transaction_no_optimizer_update": failed_no_update,
                "pending_first_image_unchanged": file_sha256(first_pending) == pending_hash,
                "first_image_reused_without_generation": resumed_counts["sample_image_ids"] == [rows[1]["id"]],
                "second_image_generated_once": resumed_counts["sample_calls"] == 1,
                "uninterrupted_two_images_generated": baseline_counts["sample_image_ids"] == [r["id"] for r in rows],
                "single_accepted_update": baseline_counts["optimizer_steps"] == resumed_counts["optimizer_steps"] == 1,
                "adapter_bytes_exact": model_fingerprint(runtime) == expected_adapter,
                "optimizer_state_exact": optimizer_fingerprint(optimizer, runtime.torch) == expected_optimizer,
                "loss_exact": resumed["loss"] == baseline["loss"],
                "gradient_norm_exact": resumed["gradient_norm"] == baseline["gradient_norm"],
                "records_exact": resumed["records"] == baseline["records"],
                "sampled_token_ids_exact": replay_signature(resumed["records"]) == replay_signature(baseline["records"]),
                "fixed_reference_unchanged": initial_reference == baseline_reference == failed_reference
                                             == model_fingerprint(runtime, reference=True),
            }
            report = {"status": "passed" if all(checks.values()) else "failed", **checks,
                      "identity_key": identity["key"], "device": device,
                      "full_settings": True, "actual_max_new_tokens": 1024,
                      "num_generations": 4, "images": 2,
                      "image_ids": [r["id"] for r in rows], "mock_judge": True,
                      "actual_api_calls": 0, "fixture_only": True,
                      "baseline_counters": baseline_counts, "failed_counters": failed_counts,
                      "resumed_counters": resumed_counts,
                      "baseline_loss": baseline["loss"], "resumed_loss": resumed["loss"],
                      "record_sha256": canonical_hash(baseline["records"]),
                      "seconds": time.perf_counter() - started,
                      "claim_scope": "Same actual GPU/runtime/config, real VLM tokens and optimizer; synthetic scores only. No claim of live API reliability or cross-platform reproducibility."}
            atomic_json(output / "PENDING_RESUME_VERIFICATION.json", report)
            log_event(output, "pending_gpu_verification_complete", status=report["status"], checks=checks)
            if report["status"] != "passed":
                raise RuntimeError("Pending-rollout replay differs from uninterrupted VLM update")
            return report
        except Exception as exc:
            atomic_json(output / "FAILED.json", {"status": "failed", "error_type": type(exc).__name__,
                                                 "actual_api_calls": 0, "fixture_only": True})
            log_event(output, "pending_gpu_verification_failed", error_type=type(exc).__name__)
            raise
        finally:
            dispose(runtime, optimizer)


def main():
    """Run only an explicitly requested fresh-output GPU resource/replay probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "grpo_vest_fulltrain.json")
    parser.add_argument("--output", type=Path, default=ROOT / "verification" / "pending_resume_full")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
