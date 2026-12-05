"""Audited checkpoint-frequency override; learning and evaluation stay unchanged."""
from __future__ import annotations

from pathlib import Path
from recovery import atomic_json, file_sha256, log_event

OVERRIDE = {"save_steps": {"original": 200, "effective": 100}}


def install(trainer, extension_key):
    """Apply only save_steps after the original full training identity is verified."""
    if getattr(trainer, "_cadence_extension_key", None) is not None:
        raise RuntimeError("Checkpoint cadence extension already installed")
    original_run, original_save = trainer.train_run, trainer.save_checkpoint

    def train_run(args, config, identity, *rest):
        """Record the effective setting separately from the frozen base identity."""
        if config != identity["config"] or config.get("save_steps") != OVERRIDE["save_steps"]["original"]:
            raise ValueError("Unexpected base config for checkpoint cadence override")
        effective = {**config, "save_steps": OVERRIDE["save_steps"]["effective"]}
        output = Path(args.output)
        atomic_json(output / "execution_extensions" / (extension_key + ".effective_config.json"),
                    {"extension_key": extension_key, "base_identity_key": identity["key"],
                     "overrides": OVERRIDE, "effective_config": effective})
        log_event(output, "checkpoint_cadence_enabled", extension_key=extension_key,
                  original_save_steps=200, effective_save_steps=100,
                  evaluation_steps=config["eval_steps"])
        return original_run(args, effective, identity, *rest)

    def save_checkpoint(output, step, model, optimizer, state, identity_key, torch_module):
        """Use the original atomic save and link each commit to its execution version."""
        path = original_save(output, step, model, optimizer, state, identity_key, torch_module)
        atomic_json(Path(output) / "execution_extensions" / "checkpoints" / (path.name + ".json"),
                    {"step": step, "extension_key": extension_key, "base_identity_key": identity_key,
                     "complete_sha256": file_sha256(path / "COMPLETE.json"), "save_steps": 100})
        log_event(output, "checkpoint_cadence_saved", step=step, save_steps=100,
                  checkpoint=str(path), extension_key=extension_key)
        return path

    trainer.train_run, trainer.save_checkpoint = train_run, save_checkpoint
    trainer._cadence_extension_key = extension_key
