"""Strict, CPU-only inputs for a documented VEST source-short adaptation.

Prepared drafts deliberately remain ``training_ready=false``.  This module
permits their *specific* short-source recipe only after explicit configuration
acknowledgment; it never changes the preparation report or silently promotes
drafts to an original VEST reasoning corpus.  Evaluation annotations cannot
enter the policy payload.
"""

import hashlib
import json
import math
from pathlib import Path
import re


EXPECTED_COUNTS = {"train": 13176, "validation": 1647, "test": 1647}
MODEL_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
POLICY_FIELDS = {"id", "image", "prompt", "image_sha256", "width", "height",
                 "image_orientation_policy", "exif_orientation"}
REFERENCE_FIELDS = {"id", "split", "scenario", "assessment", "source_situation",
                    "condition_id", "hazard_condition", "hazard_name_target",
                    "existence_target", "label_authority"}
DRAFT_FIELDS = {"id", "answer", "training_ready", "provenance", "coordinates_supervised"}
DRAFT_PROVENANCE = "deterministic_source_template_draft_not_human_reasoning"
EXPORT_NAMES = ("policy_inputs", "reward_references", "warmup_DRAFT", "evaluation_ONLY")
WARMUP_RECIPES = {"source_short_v1", "external_teacher_v1"}


def _sha256(path):
    """Hash file bytes incrementally without loading checkpoints into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value):
    """Hash a stable JSON encoding, rejecting non-finite numbers."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path):
    """Read one strict UTF-8 JSON object with no recovery or implicit defaults."""
    with Path(path).open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def _read_jsonl(path):
    """Read JSONL and reject blank/damaged records instead of dropping samples."""
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Blank row in {path}:{line_number}")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Non-object row in {path}:{line_number}")
            records.append(row)
    return records


def _number(config, key, lower=None, upper=None, integer=False):
    """Require a finite numeric setting and its explicit supported range."""
    value = config.get(key)
    if type(value) not in ((int,) if integer else (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid numeric setting: {key}")
    if lower is not None and value < lower or upper is not None and value > upper:
        raise ValueError(f"Out-of-range setting: {key}")
    return value


def read_config(path, stage=None):
    """Validate the adaptation, resource guards and shared comparison contract.

    Paths are absolute to prevent a launch from another shell directory reading
    different data.  This is configuration validation only: it does not load a
    model, make API calls, change existing runs or approve a training launch.
    """
    config = _read_json(path)
    selected_stage = config.get("stage")
    if selected_stage not in ("sft", "grpo") or stage is not None and stage != selected_stage:
        raise ValueError("Stage must be sft/grpo and match the entrypoint")
    if config.get("schema_version") != "vest-training-v1":
        raise ValueError("Unsupported configuration schema")
    if config.get("warmup_recipe") not in WARMUP_RECIPES or config.get("adaptation_acknowledged") is not True:
        raise ValueError("Explicit supported warm-up adaptation acknowledgment required")
    if config["warmup_recipe"] == "external_teacher_v1":
        teacher_dir = config.get("teacher_data_dir")
        if not isinstance(teacher_dir, str) or not Path(teacher_dir).is_absolute():
            raise ValueError("external_teacher_v1 requires an absolute teacher_data_dir")
    selected_dir = config.get("selected_source_targets_dir")
    selected_hash = config.get("selected_source_targets_report_sha256")
    if selected_dir is not None or selected_hash is not None:
        if config["warmup_recipe"] != "source_short_v1" or not isinstance(selected_dir, str) or not Path(selected_dir).is_absolute():
            raise ValueError("Selected source targets require source_short_v1 and an absolute directory")
        if not isinstance(selected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", selected_hash):
            raise ValueError("Pin the selected source-target REPORT.json SHA256")
    if config.get("original_paper_reproduction") is not False:
        raise ValueError("This source-short recipe is an adaptation, not exact reproduction")
    if config.get("expected_counts") != EXPECTED_COUNTS:
        raise ValueError("Production split counts must be 13176/1647/1647")
    if config.get("model_revision") != MODEL_REVISION:
        raise ValueError("Use the pinned common Qwen3-VL-4B model revision")
    for key in ("model_path", "prepared_data_dir", "preparation_code_dir", "original_dataset_dir", "output_dir"):
        value = config.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"Absolute path required: {key}")
    if Path(config["model_path"]).name != MODEL_REVISION:
        raise ValueError("model_path and model_revision do not agree")
    if Path(config["output_dir"]) == Path(config["prepared_data_dir"]):
        raise ValueError("Training output cannot overwrite immutable prepared inputs")
    if config.get("lora_scope") != "language_model_only" or config.get("lora_target_modules") != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise ValueError("Freeze fresh LoRA to the explicit language attention projection scope")
    if config.get("freeze_vision") is not True or config.get("freeze_connector") is not True:
        raise ValueError("Vision and connector parameters must remain frozen")
    model_hashes = config.get("model_files_sha256", {})
    if not isinstance(model_hashes, dict) or any(not isinstance(name, str) or not isinstance(value, str)
                                               or not re.fullmatch(r"[0-9a-f]{64}", value)
                                               for name, value in model_hashes.items()):
        raise ValueError("Invalid configurable model file hash lock")
    for key, expected in {"dtype": "bfloat16", "attention": "sdpa_flash_only",
                          "coordinate_contract": "normalized_1000_xyxy",
                          "epoch_shuffle_scheme": "stable_hash_epoch_v1",
                          "sampling_seed_scheme": "candidate_prompt_v1",
                          "reward_aggregation": "weighted_raw_sum_then_group_normalization",
                          "validation_scope": "full", "validation_decoding": "greedy"}.items():
        if config.get(key) != expected:
            raise ValueError(f"Unsupported contract setting: {key}")
    for key in ("seed", "prompts_per_step", "epochs", "min_pixels", "max_pixels", "max_context_tokens",
                "max_new_tokens", "num_generations", "eval_steps", "save_steps", "lora_rank", "lora_alpha"):
        _number(config, key, lower=0 if key == "seed" else 1, integer=True)
    if config["min_pixels"] > config["max_pixels"]:
        raise ValueError("min_pixels exceeds max_pixels")
    if config["max_context_tokens"] < config["max_new_tokens"] + 1:
        raise ValueError("Context budget must contain prompt and answer")
    if config["max_new_tokens"] != 1024 or config.get("validation_batch_size") != 1:
        raise ValueError("Freeze validation to greedy 1024 tokens, batch size 1")
    if config.get("validation_expected_samples") != EXPECTED_COUNTS["validation"]:
        raise ValueError("Full validation requires all 1647 samples")
    for key in ("evaluate_at_start", "evaluate_at_end", "save_at_validation", "save_at_end", "gradient_checkpointing"):
        if type(config.get(key)) is not bool:
            raise ValueError(f"Explicit boolean setting required: {key}")
    if config.get("run_purpose") == "coordinate_signal_pilot":
        # A bounded train-only diagnostic cannot select a checkpoint or claim validation performance.
        if (selected_stage != "grpo" or type(config.get("max_steps")) is not int
                or not 1 <= config["max_steps"] <= 50
                or config["evaluate_at_start"] or config["evaluate_at_end"]
                or config["eval_steps"] <= config["max_steps"]
                or not config["save_at_end"]
                or config.get("selection_policy", {}).get("criterion") != "none_train_signal_pilot"):
            raise ValueError("Train-signal pilot requires <=50 steps, no validation and no checkpoint selection")
    elif not all(config[key] for key in ("evaluate_at_start", "evaluate_at_end", "save_at_validation", "save_at_end")):
        raise ValueError("Start/end evaluation and validation/end checkpoints are required")
    for key in ("learning_rate", "advantage_epsilon", "max_grad_norm", "minimum_free_gib"):
        _number(config, key, lower=1e-12)
    if config["advantage_epsilon"] != 1e-6:
        raise ValueError("Legacy VEST group normalization fixes advantage_epsilon to 1e-6")
    for key in ("weight_decay", "beta", "lora_dropout"):
        _number(config, key, lower=0, upper=1 if key == "lora_dropout" else None)
    if config["lora_dropout"] != 0 or config.get("advantage_std_ddof") != 0:
        raise ValueError("Require zero dropout and the documented population advantage std")
    _number(config, "clip", lower=1e-12, upper=1)
    _number(config, "cuda_memory_fraction", lower=1e-12, upper=0.35)
    if config["minimum_free_gib"] < 42:
        raise ValueError("Require at least 42 GiB free before the guarded GPU profile")
    if config.get("max_steps") is not None:
        _number(config, "max_steps", lower=1, integer=True)
    if config.get("optimizer") != "adamw" or config.get("policy_updates_per_rollout") != 1:
        raise ValueError("Supported optimizer is AdamW; one update per rollout is required")
    betas = config.get("adam_betas")
    if not isinstance(betas, list) or len(betas) != 2 or any(type(value) not in (int, float)
                                                          or not math.isfinite(value) or not 0 <= value < 1 for value in betas):
        raise ValueError("AdamW betas must be two finite values in [0,1)")
    _number(config, "adam_epsilon", lower=1e-12)
    if config.get("learning_rate_schedule") != "constant" or config.get("warmup_steps") != 0:
        raise ValueError("This implementation explicitly uses constant LR without scheduler warm-up")
    if config.get("iou_reward_enabled") is not False or config.get("advantage_batch_normalization") is not False:
        raise ValueError("VEST adaptation uses no IoU reward or GDPO batch whitening")
    weights = config.get("reward_weights")
    if not isinstance(weights, dict) or set(weights) != {"format", "coordinate", "semantic"}:
        raise ValueError("Explicit three VEST reward coefficients required")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values()) or not any(weights.values()):
        raise ValueError("Invalid VEST reward coefficients")
    if config.get("reward_coefficients_provenance") != "proposed_adaptation_not_verified_original":
        raise ValueError("Declare coefficient provenance explicitly")
    if selected_stage == "sft":
        if config.get("initial_adapter_path") is not None or config.get("reference_adapter_path") is not None:
            raise ValueError("Source-short SFT must start with fresh LoRA from the base model")
        if config.get("evaluate_grounding_expected") is not False:
            raise ValueError("Source-short SFT does not supervise evidence coordinates")
    else:
        if (config["num_generations"] != 4 or config["epochs"] != 1
                or config.get("max_steps") is not None and config.get("run_purpose") != "coordinate_signal_pilot"):
            raise ValueError("Freeze GRPO to full train one epoch with G=4")
        for key in ("initial_adapter_path", "reference_adapter_path", "initial_adapter_provenance"):
            value = config.get(key)
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ValueError(f"VEST SFT adapter/provenance path required: {key}")
        if "focus" in config["initial_adapter_path"].lower():
            raise ValueError("Do not inherit a Focus SFT adapter into VEST")
        if config["reference_adapter_path"] != config["initial_adapter_path"]:
            raise ValueError("The fixed reference must be the same VEST SFT endpoint")
        if config.get("evaluate_grounding_expected") is not True:
            raise ValueError("GRPO evaluation must check the requested evidence coordinates")
        _number(config, "temperature", lower=1e-12)
        _number(config, "top_p", lower=1e-12, upper=1)
        _number(config, "top_k", lower=0, integer=True)
        # The single-update objective uses raw-policy log probabilities as old
        # probabilities; a temperature or filtering warp changes that policy.
        if (config["temperature"], config["top_p"], config["top_k"]) != (1, 1, 0):
            raise ValueError("Single-update GRPO requires unwarped sampling: temperature=1, top_p=1, top_k=0")
        judge_path = config.get("judge_config")
        if not isinstance(judge_path, str) or not Path(judge_path).is_absolute():
            raise ValueError("Absolute semantic judge configuration required")
    return config


def _preparation(config):
    """Verify immutable preparation provenance and all exported byte hashes."""
    prepared = Path(config["prepared_data_dir"])
    report = _read_json(prepared / "REPORT.json")
    required = {"status": "complete", "version": "vest-source-conversion-v1",
                "ids_and_order_preserved": True, "split_id_overlap": 0,
                "dropped_rows": 0, "source_bbox_used_in_training_payload": False,
                "warmup_training_ready": False}
    for key, expected in required.items():
        if report.get(key) != expected or type(report.get(key)) is not type(expected):
            raise ValueError(f"Preparation provenance mismatch: {key}")
    if config.get("warmup_recipe") not in WARMUP_RECIPES or config.get("adaptation_acknowledged") is not True:
        raise ValueError("Draft use requires an explicit adaptation, without changing source flags")
    counts = config["expected_counts"]
    for split, count in counts.items():
        if report.get("counts", {}).get(split, {}).get("count") != count:
            raise ValueError(f"Preparation count mismatch: {split}")
    required_files = {f"{split}.{name}.jsonl" for split in counts for name in EXPORT_NAMES}
    required_files.update(("taxonomy.json", "scenario_review.jsonl"))
    supplied = report.get("outputs_sha256", {})
    if not required_files.issubset(supplied):
        raise ValueError("Preparation report is missing exported file hashes")
    for name in sorted(required_files):
        if _sha256(prepared / name) != supplied[name]:
            raise ValueError(f"Prepared data hash mismatch: {name}")
    prompt_path = Path(config["preparation_code_dir"]) / "evaluation_prompt.txt"
    if _sha256(prompt_path) != report.get("prompt_sha256"):
        raise ValueError("Frozen VEST prompt content changed after preparation")
    taxonomy = _read_json(prepared / "taxonomy.json")
    if taxonomy.get("derived_from") != "train only" or taxonomy.get("version") != "vest-source-conversion-v1":
        raise ValueError("Taxonomy must come from train only")
    return prepared, report, taxonomy, prompt_path.read_text(encoding="utf-8").strip()


def _ids(rows, split, expected):
    """Check split length and unique string IDs while preserving source order."""
    identifiers = [row.get("id") for row in rows]
    if len(rows) != expected or any(not isinstance(value, str) or not value for value in identifiers):
        raise ValueError(f"Unexpected sample count or invalid ID in {split}")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"Duplicate IDs in {split}")
    return identifiers


def _source_answer(reference):
    """Reconstruct exactly the source-only short draft, adding no visual facts."""
    sentence, decision = reference["source_situation"], reference["assessment"]
    return (f"<think>{sentence}.</think>\n"
            f"<reflect>Based on this condition, the primary situation is classified as {decision}.</reflect>\n"
            f"<answer>Hazard Name: {reference['hazard_name_target']}; Existence: {reference['existence_target']}.</answer>")


def _selected_source_targets(config, preparation_report):
    """Read an explicitly selected, checksummed train artifact without promoting old drafts."""
    directory = config.get("selected_source_targets_dir")
    if directory is None:
        return None, {}
    if config["warmup_recipe"] != "source_short_v1":
        raise ValueError("Selected source targets cannot be mixed with an external teacher")
    root = Path(directory)
    report_path = root / "REPORT.json"
    if _sha256(report_path) != config.get("selected_source_targets_report_sha256"):
        raise ValueError("Selected source-target report hash changed")
    report = _read_json(report_path)
    required = {"version": "vest-approved-source-targets-v1", "status": "complete",
                "recipe": "source_short_v1", "recipe_approved": True,
                "provenance": "deterministic_source_template", "split": "train",
                "count": config["expected_counts"]["train"],
                "source_train_sha256": preparation_report["source_sha256"]["train"]}
    if any(report.get(key) != value or type(report.get(key)) is not type(value) for key, value in required.items()):
        raise ValueError("Selected source-target provenance differs from the source preparation")
    names = {"train.sft_targets.jsonl", "scenario_audit.jsonl", "RECIPE.json"}
    hashes = report.get("outputs_sha256", {})
    if set(hashes) != names or any(_sha256(root / name) != hashes[name] for name in names):
        raise ValueError("Selected source-target file hash changed")
    rows = _read_jsonl(root / "train.sft_targets.jsonl")
    for row in rows:
        if set(row) != {"id", "answer", "provenance"} or row["provenance"] != "deterministic_source_template":
            raise ValueError("Selected source-target row has invalid fields or provenance")
    return rows, {**hashes, "REPORT.json": _sha256(report_path)}


def _teacher_files(config):
    """Require an external train corpus and identify optional held-out targets.

    This function only reads existing files.  Subscription conversations and
    API access are deliberately absent; their exported teacher data is an
    explicit input, with honest model-generated provenance.
    """
    if config.get("warmup_recipe") != "external_teacher_v1":
        return {}
    root = config.get("teacher_data_dir")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("external_teacher_v1 requires an absolute teacher_data_dir")
    train = Path(root) / "train.teacher.jsonl"
    if not train.is_file():
        raise ValueError("External teacher train.teacher.jsonl is absent; no draft substitution")
    return {split: Path(root) / f"{split}.teacher.jsonl" for split in config["expected_counts"]
            if (Path(root) / f"{split}.teacher.jsonl").is_file()}


def _teacher_answer(row, reference):
    """Validate an external reasoning trace without calling it human annotation."""
    if set(row) != {"id", "answer", "provenance"}:
        raise ValueError("Teacher row requires only id, answer and provenance")
    provenance = row["provenance"]
    required = {"teacher_model", "teacher_prompt_sha256", "review_authority", "source_bbox_used", "coordinates_supervised"}
    if not isinstance(provenance, dict) or set(provenance) != required:
        raise ValueError("Teacher provenance fields are incomplete or unsupported")
    if not isinstance(provenance["teacher_model"], str) or not provenance["teacher_model"].strip():
        raise ValueError("Teacher model must be named")
    if not isinstance(provenance["teacher_prompt_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", provenance["teacher_prompt_sha256"]):
        raise ValueError("Teacher prompt SHA256 must pin the actual generation instruction")
    if provenance["review_authority"] not in {"model_generated_not_human_reviewed", "independent_model_review_not_human"}:
        raise ValueError("Teacher data cannot claim an unverified human review")
    if provenance["source_bbox_used"] is not False or provenance["coordinates_supervised"] is not False:
        raise ValueError("Teacher warm-up may not supervise ground-truth coordinates")
    answer = row["answer"]
    if not isinstance(answer, str):
        raise ValueError("Teacher answer must be text")
    pattern = r"\s*<think>(.+?)</think>\s*<reflect>(.+?)</reflect>\s*<answer>(.+?)</answer>\s*"
    match = re.fullmatch(pattern, answer, flags=re.S)
    if any(answer.count(tag) != 1 for tag in ("<think>", "</think>", "<reflect>", "</reflect>", "<answer>", "</answer>")):
        raise ValueError("Teacher warm-up cannot nest or duplicate reasoning blocks")
    if not match or any(token in answer for token in ("bbox_2d", "<focus>", "<grounding>", "Object:", "Related objects:", "Situation Box:")):
        raise ValueError("Teacher warm-up needs three reasoning blocks without coordinate/object targets")
    if re.search(r"\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]", answer):
        raise ValueError("Teacher warm-up contains a coordinate target")
    final = match.group(3).strip().rstrip(".")
    expected = f"Hazard Name: {reference['hazard_name_target']}; Existence: {reference['existence_target']}"
    if final != expected:
        raise ValueError("Teacher final type/existence differs from frozen source targets")
    return answer


def load_rows(config, split):
    """Merge only policy, exact source-short answer and reward reference fields.

    Coordinate/object evaluation files are byte-hashed for identity, but are
    never opened as labels here.  Image paths are metadata for opening bytes;
    only ``prompt`` becomes model text.  All split IDs are checked to prevent
    accidental held-out overlap, and exported order cannot silently change.
    """
    if split not in config["expected_counts"]:
        raise ValueError("Unknown split")
    prepared, preparation_report, taxonomy, prompt = _preparation(config)
    teacher_files = _teacher_files(config)
    policy_by_split = {}
    for name, expected in config["expected_counts"].items():
        policies = _read_jsonl(prepared / f"{name}.policy_inputs.jsonl")
        policy_by_split[name] = (policies, _ids(policies, name, expected))
    all_ids = [identifier for _, identifiers in policy_by_split.values() for identifier in identifiers]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("ID overlap across train/validation/test")
    policies, ids = policy_by_split[split]
    references = _read_jsonl(prepared / f"{split}.reward_references.jsonl")
    drafts = _read_jsonl(prepared / f"{split}.warmup_DRAFT.jsonl")
    if _ids(references, split, len(ids)) != ids or _ids(drafts, split, len(ids)) != ids:
        raise ValueError("Policy/reference/draft IDs or exact order do not agree")
    teacher_rows = None
    if split in teacher_files:
        teacher_rows = _read_jsonl(teacher_files[split])
        if _ids(teacher_rows, split, len(ids)) != ids:
            raise ValueError("Teacher IDs/order must match the prepared split exactly")
    selected_rows, _ = _selected_source_targets(config, preparation_report) if split == "train" else (None, {})
    if selected_rows is not None and _ids(selected_rows, split, len(ids)) != ids:
        raise ValueError("Selected source targets must preserve the complete train ID order")
    merged = []
    for index, (policy, reference, draft) in enumerate(zip(policies, references, drafts)):
        if set(policy) != POLICY_FIELDS or set(reference) != REFERENCE_FIELDS or set(draft) != DRAFT_FIELDS:
            raise ValueError(f"Unexpected fields or annotation leakage: {policy['id']}")
        if policy["prompt"] != prompt:
            raise ValueError(f"Model prompt differs from frozen prompt: {policy['id']}")
        if not isinstance(policy["image"], str) or not Path(policy["image"]).is_absolute():
            raise ValueError("Policy image must be an absolute metadata path")
        if not re.fullmatch(r"[0-9a-f]{64}", policy["image_sha256"]):
            raise ValueError("Invalid image SHA256")
        if any(type(policy[key]) is not int or policy[key] <= 0 for key in ("width", "height")):
            raise ValueError("Invalid original image dimensions")
        if not isinstance(policy["image_orientation_policy"], str) or not policy["image_orientation_policy"]:
            raise ValueError("Explicit image orientation policy required")
        if type(policy["exif_orientation"]) is not int or not 1 <= policy["exif_orientation"] <= 8:
            raise ValueError("Invalid EXIF orientation")
        frozen = taxonomy.get("scenarios", {}).get(reference["scenario"])
        if frozen is None or any(reference.get(key) != value for key, value in frozen.items()):
            raise ValueError("Held-out reference is outside the frozen train taxonomy")
        if reference["split"] != split or reference["label_authority"] != taxonomy.get("label_authority"):
            raise ValueError("Reward reference split/provenance mismatch")
        if reference["assessment"] not in ("normal", "abnormal"):
            raise ValueError("Invalid reference Assessment")
        expected_existence = "Exist" if reference["assessment"] == "abnormal" else "Not exist"
        expected_type = reference["source_situation"] if reference["assessment"] == "abnormal" else "No Hazard Detected"
        if reference["existence_target"] != expected_existence or reference["hazard_name_target"] != expected_type:
            raise ValueError("Reference type/existence polarity mismatch")
        if draft["training_ready"] is not False or draft["coordinates_supervised"] is not False or draft["provenance"] != DRAFT_PROVENANCE:
            raise ValueError("Unexpected source-short draft provenance")
        if draft["answer"] != _source_answer(reference):
            raise ValueError("Draft added facts or changed the deterministic source-short recipe")
        if any(token in draft["answer"] for token in ("bbox_2d", "<focus>", "<grounding>", "Object:", "Related objects:", "Situation Box:")):
            raise ValueError("Ground-truth coordinates/objects leaked into SFT answer")
        answer = _teacher_answer(teacher_rows[index], reference) if teacher_rows is not None else draft["answer"]
        if selected_rows is not None:
            if selected_rows[index]["answer"] != _source_answer(reference):
                raise ValueError("Selected source target changed the approved source_short_v1 answer")
            answer = selected_rows[index]["answer"]
        merged.append({**policy, "answer": answer, "reference": dict(reference)})
    return merged


def data_identity(config):
    """Pin all preparation exports, prompt/code bytes and configurable model lock.

    There are 13 JSONL exports (3 splits × 4 files plus scenario review), one
    taxonomy and one report in the existing preparation.  Runtime/checkpoint
    provenance should combine this small identity with trainer source hashes.
    """
    prepared, report, _, _ = _preparation(config)
    names = [f"{split}.{name}.jsonl" for split in config["expected_counts"] for name in EXPORT_NAMES]
    names.extend(("scenario_review.jsonl", "taxonomy.json", "REPORT.json"))
    legacy = Path(config["preparation_code_dir"])
    _, selected_hashes = _selected_source_targets(config, report)
    result = {"version": "vest-training-data-identity-v1", "warmup_recipe": config["warmup_recipe"],
              "prepared_files_sha256": {name: _sha256(prepared / name) for name in sorted(names)},
              "source_split_sha256": report["source_sha256"], "prompt_sha256": report["prompt_sha256"],
              "preparation_code_sha256": {path.name: _sha256(path) for path in sorted(legacy.glob("*.py"))},
              "model_lock": {"path": config["model_path"], "revision": config["model_revision"],
                             "files_sha256": config.get("model_files_sha256", {})},
              "teacher_files_sha256": {split: _sha256(path) for split, path in sorted(_teacher_files(config).items())},
              "selected_source_targets_sha256": selected_hashes,
              "expected_counts": dict(config["expected_counts"]),
              "source_flags_unchanged": {"warmup_training_ready": False, "coordinates_supervised": False}}
    result["identity_sha256"] = _canonical_hash(result)
    return result


def stable_order(rows, seed, epoch):
    """Return a deterministic ID-based epoch permutation, independent of RNG state."""
    if type(seed) is not int or type(epoch) is not int or epoch < 0:
        raise ValueError("Integer seed and nonnegative epoch required")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Cannot order duplicate IDs")
    return sorted(rows, key=lambda row: (hashlib.sha256(f"stable_hash_epoch_v1|{seed}|{epoch}|{row['id']}".encode()).digest(), row["id"]))


def candidate_seed(seed, step, identifier):
    """Derive a prompt-group sampling seed without depending on prior draws."""
    if type(seed) is not int or type(step) is not int or step < 0 or not isinstance(identifier, str) or not identifier:
        raise ValueError("Invalid candidate seed inputs")
    digest = hashlib.sha256(f"candidate_prompt_v1|{seed}|{step}|{identifier}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 31 - 1)


def stage_plan(config, train_count):
    """Describe exact exposure and partial-batch denominators, without oversampling.

    Runtime divides each update by its actual number of images, including the
    final short batch.  SFT can explicitly cap a source-short warm-up; GRPO
    consumes the whole train once.  Epoch zero means the first permutation.
    """
    if type(train_count) is not int or train_count <= 0:
        raise ValueError("Positive training row count required")
    prompts = config["prompts_per_step"]
    epochs = config["epochs"]
    if type(prompts) is not int or prompts < 1 or type(epochs) is not int or epochs < 1:
        raise ValueError("Positive integer batch size and epochs required")
    per_epoch = math.ceil(train_count / prompts)
    full_steps = epochs * per_epoch
    maximum = config.get("max_steps")
    if maximum is not None and (type(maximum) is not int or maximum < 1 or maximum > full_steps):
        raise ValueError("max_steps must fit the configured epochs without sample repetition")
    total = maximum if maximum is not None else full_steps
    step_in_epoch = (total - 1) % per_epoch
    last_size = min(prompts, train_count - step_in_epoch * prompts)
    full_epochs, partial_steps = divmod(total, per_epoch)
    exposure = full_epochs * train_count + min(partial_steps * prompts, train_count)
    return {"total_steps": total, "steps_per_epoch": per_epoch, "batches_per_epoch": per_epoch,
            "epochs": epochs, "requested_max_steps": maximum, "prompts_per_step": prompts,
            "train_count": train_count, "full_epoch_last_batch_size": train_count % prompts or prompts,
            "last_batch_size": last_size, "planned_image_exposures": exposure,
            "partial_final_batch_denominator": "actual_images_in_batch",
            "epoch_index_base": 0}
