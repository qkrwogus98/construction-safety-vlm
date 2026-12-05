"""Explicit contracts for the two correctness-only GRPO controls."""
from __future__ import annotations

import math

PRESETS = {
    "chan_adapted": ("raw_sum", False),
    "care_matched_answer_only": ("separate_norm", True),
}
ANSWER_ONLY_WEIGHTS = {
    "assessment": 1.0, "structure": 0.0, "object_iou": 0.0, "situation_iou": 0.0,
}


def validate_answer_only(config: dict) -> None:
    """Reject accidental auxiliary rewards, CE, routing, or ambiguous normalization."""
    preset = config.get("answer_only_preset")
    if preset not in PRESETS:
        raise ValueError("Explicit answer_only_preset is required")
    arm, whiten = PRESETS[preset]
    if config.get("arm") != arm or config.get("advantage_batch_normalization") is not whiten:
        raise ValueError("Normalization differs from the named answer-only preset")
    weights = config.get("reward_weights", {})
    if weights != ANSWER_ONLY_WEIGHTS or any(type(v) not in (int, float) for v in weights.values()):
        raise ValueError("Only assessment reward may be active, with weight exactly 1")
    if type(config.get("assessment_ce_alpha")) not in (int, float) or config["assessment_ce_alpha"] != 0:
        raise ValueError("Answer-only GRPO requires assessment_ce_alpha=0")
    if config.get("assessment_localization_credit") is not False:
        raise ValueError("Answer-only GRPO requires token reward exclusion disabled")
    if config.get("record_generated_token_ids") is not True:
        raise ValueError("Exact sampled token IDs must be retained for replay audits")
    if config.get("study_stage") != "full_epochs":
        raise ValueError("Publication presets require explicit complete epochs")
    if (config.get("prompt_generation_batch_size") != 2
            or config.get("sampling_seed_scheme") != "multi_prompt_v1"):
        raise ValueError("Keep the matched CARE paired-prompt generation protocol")
    if type(config.get("test_expected_samples")) is not int or config["test_expected_samples"] != 1647:
        raise ValueError("This frozen data split requires all 1,647 test samples")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("A nonnegative integer seed is required")
    for key in ("clip", "beta", "weight_decay", "cuda_memory_fraction"):
        value = config.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Finite numeric value required: {key}")
    if not 0 < config["cuda_memory_fraction"] <= 1:
        raise ValueError("CUDA memory fraction must be in (0, 1]")
    if not 1 <= config.get("profile_steps", 0) <= config.get("train_steps", 0):
        raise ValueError("Resource probe must fit within the declared training budget")


def validate_profile(profile: dict, identity: dict, arm: str) -> None:
    """Require a completed resource measurement from this exact code/config/runtime."""
    if (not profile.get("success") or profile.get("identity") != identity
            or not profile.get("reached_horizon") or profile.get("arm") != arm
            or profile.get("mode") != "profile"
            or not profile.get("profile_validation", {}).get("complete")):
        raise ValueError("Matching successful GPU profile is required")
    for key in ("mean_step_seconds", "peak_allocated_gib", "peak_reserved_gib"):
        value = profile.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"GPU profile lacks a positive resource measurement: {key}")
