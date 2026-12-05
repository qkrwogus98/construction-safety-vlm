"""Audit and load the retry extension without rewriting historical identities."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery import atomic_json, canonical_hash, file_sha256, find_checkpoint, log_event, RunLock
from judge_retry import POLICY, install
import checkpoint_cadence

MANIFEST = ROOT / "tools/RETRY_EXTENSION.json"


def verify_extension():
    """Fail closed on changed extension files, frozen inputs or checkpoint bytes."""
    manifest = json.loads(MANIFEST.read_text())
    key = manifest.pop("key")
    if (canonical_hash(manifest) != key or manifest["policy"] != POLICY
            or manifest["operational_overrides"] != checkpoint_cadence.OVERRIDE):
        raise ValueError("Retry extension manifest mismatch")
    for name, expected in manifest["files"].items():
        if file_sha256(ROOT / name) != expected:
            raise ValueError("Retry extension source changed: " + name)
    import train
    config = train.read_config(ROOT / "configs/grpo_vest_fulltrain.json")
    output = Path(config["output_dir"])
    existing = json.loads((output / "IDENTITY.json").read_text())
    identity = train.build_identity(config, train.verified_sft_initializer(config))
    if identity != existing or identity["key"] != manifest["base_identity_key"]:
        raise ValueError("Frozen training/data/runtime identity changed")
    with RunLock(output):
        checkpoint, _ = find_checkpoint(output, identity["key"])
    if checkpoint.name != "checkpoint-" + str(manifest["resume_step"]):
        raise ValueError("Latest checkpoint differs from the explicitly requested resume step")
    if file_sha256(checkpoint / "COMPLETE.json") != manifest["checkpoint_complete_sha256"]:
        raise ValueError("Resume checkpoint commit changed")
    modules = train.load_preparation(config)
    info = {"key": key, **manifest}
    return info, config, modules, checkpoint


def record_extension(info, config, checkpoint):
    """Record runtime mutation explicitly alongside the original training identity."""
    output = Path(config["output_dir"])
    destination = output / "execution_extensions" / (info["key"] + ".json")
    if destination.exists() and json.loads(destination.read_text()) != info:
        raise ValueError("Execution extension record changed")
    atomic_json(destination, info)
    log_event(output, "retry_extension_verified", extension_key=info["key"],
              base_identity_key=info["base_identity_key"], checkpoint=str(checkpoint),
              policy=info["policy"], historical_code_identity_covers_extension=False)


def live_probe(info, config, modules):
    """Make one fresh synthetic judge request before allocating GPU memory."""
    protocol = modules["judge_protocol"]
    judge_config = json.loads(Path(config["judge_config"]).read_text())
    output = Path(config["output_dir"])
    judge = protocol.CachedJudge(judge_config, output / "judge_cache", live=True)
    try:
        reference = {"source_situation": "The walkway is clear.",
                     "hazard_name_target": "No Hazard Detected", "existence_target": "Not exist"}
        payload = protocol.make_request(reference,
                    "Hazard Name: No Hazard Detected; Existence: Not exist.",
                    "Assess the construction safety situation.", "existence", judge_config)
        log_event(output, "retry_live_probe_started", extension_key=info["key"],
                  synthetic_probe=True, contributes_training_reward=False, gpu_loaded=False)
        result = judge._api(payload)
        protocol.validate_result(result["result"], "existence")
        if result["returned_model"] != judge.returned_model or result["result"]["score"] != 1:
            raise ValueError("Live probe model or basic judge contract differs")
        log_event(output, "retry_live_probe_passed", extension_key=info["key"],
                  returned_model=result["returned_model"], response_id=result["response_id"],
                  usage=result["usage"], contributes_training_reward=False)
    finally:
        judge.close()


def main():
    """Verify before any paid calls, then execute the unchanged trainer with retries."""
    info, config, modules, checkpoint = verify_extension()
    output = Path(config["output_dir"])
    if sys.argv[1:] in (["--check"], ["--probe"]):
        with RunLock(output):
            record_extension(info, config, checkpoint)
            if sys.argv[1:] == ["--probe"]:
                install(modules["judge_protocol"], info["key"])
                live_probe(info, config, modules)
        return
    # The original CLI will independently validate the complete identity and lock.
    import train
    from launch_fulltrain import commands
    expected = commands(ROOT / "configs/grpo_vest_fulltrain.json", config, True)[2][4:]
    if sys.argv[1:] != expected:
        raise ValueError("Only the exact approved full-epoch resume argv is accepted")
    record_extension(info, config, checkpoint)
    install(modules["judge_protocol"], info["key"])
    checkpoint_cadence.install(train, info["key"])
    train.main()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_event(ROOT, "retry_entry_failed", error_type=type(exc).__name__)
        raise SystemExit(1) from None
