"""Export a train-only teacher-review pilot; never call a teacher or train a model.

This is a proposed external-teacher warm-up preparation.  It does not convert
source labels into observed visual facts, and it does not create annotations
that can be mistaken for human reviews.  A 30-row export is a pilot, not a
complete ``train.teacher.jsonl`` accepted by the production data loader.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time


_SPEC = importlib.util.spec_from_file_location("vest_teacher_pilot_data_contract", Path(__file__).with_name("data_contract.py"))
data_contract = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(data_contract)
VERSION = "vest-teacher-pilot-export-v1"


def _sha256(path):
    """Hash exported bytes incrementally for a verifiable immutable pilot."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(seed, kind, value):
    """Rank selection candidates with an explicit seed instead of global RNG."""
    return hashlib.sha256(f"{VERSION}|{seed}|{kind}|{value}".encode()).hexdigest()


def _write_json(path, value):
    """Write one complete finite JSON object through an atomic replacement."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path, values):
    """Persist complete JSONL records without placeholder teacher judgments."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _event(path, name, **details):
    """Persist timestamped export progress and show concise console events."""
    value = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": name, **details}
    line = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def choose_pilot(rows, count=30, seed=20260917):
    """Select balanced decisions with diverse condition IDs from train only.

    Conditions are ranked independently of row order.  Distinct condition IDs
    are preferred across both decision classes; if more than the available
    conditions are requested, each class still covers conditions before taking
    a second image from a condition.  No held-out row is a fallback candidate.
    """
    if type(count) is not int or count < 2 or count % 2:
        raise ValueError("Pilot count must be a positive even number of at least 2")
    if type(seed) is not int:
        raise ValueError("Pilot seed must be an integer")
    identifiers = [row.get("id") for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate train IDs in pilot candidates")
    groups = {label: defaultdict(list) for label in ("normal", "abnormal")}
    for row in rows:
        reference = row.get("reference", {})
        if reference.get("split") != "train":
            raise ValueError("Teacher pilot must use train only; held-out candidates rejected")
        label, condition = reference.get("assessment"), reference.get("condition_id")
        if label not in groups or not isinstance(condition, str) or not condition:
            raise ValueError("Pilot requires valid decision and frozen condition ID")
        groups[label][condition].append(row)
    quota = count // 2
    if any(sum(len(values) for values in groups[label].values()) < quota for label in groups):
        raise ValueError("Insufficient train samples to meet balanced pilot quotas")
    for label in groups:
        for condition in groups[label]:
            groups[label][condition].sort(key=lambda row: (_digest(seed, "image", row["id"]), row["id"]))
    used_conditions, selected = set(), []
    for label in ("abnormal", "normal"):
        conditions = sorted(groups[label], key=lambda value: (_digest(seed, "condition", value), value))
        conditions.sort(key=lambda value: value in used_conditions)
        chosen = []
        for round_index in range(max(len(values) for values in groups[label].values())):
            for condition in conditions:
                values = groups[label][condition]
                if round_index < len(values):
                    chosen.append(values[round_index])
                    used_conditions.add(condition)
                    if len(chosen) == quota:
                        break
            if len(chosen) == quota:
                break
        selected.extend(chosen)
    # Mix polarity/condition presentation without changing deterministic selection.
    return sorted(selected, key=lambda row: (_digest(seed, "presentation", row["id"]), row["id"]))


def teacher_schema():
    """Specify only actual trainable teacher fields supported by data_contract."""
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "Accepted external teacher record",
            "type": "object", "additionalProperties": False, "required": ["id", "answer", "provenance"],
            "properties": {
                "id": {"type": "string", "minLength": 1},
                "answer": {"type": "string", "minLength": 1},
                "provenance": {"type": "object", "additionalProperties": False,
                    "required": ["teacher_model", "teacher_prompt_sha256", "review_authority", "source_bbox_used", "coordinates_supervised"],
                    "properties": {"teacher_model": {"type": "string", "minLength": 1},
                                   "teacher_prompt_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                                   "review_authority": {"enum": ["model_generated_not_human_reviewed", "independent_model_review_not_human"]},
                                   "source_bbox_used": {"const": False}, "coordinates_supervised": {"const": False}}}}}


def review_needed_schema():
    """Represent an unsupported source claim without fabricating a trainable answer."""
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "Non-training review-needed record",
            "type": "object", "additionalProperties": False,
            "required": ["id", "review_needed", "reason", "training_ready"],
            "properties": {"id": {"type": "string", "minLength": 1}, "review_needed": {"const": True},
                           "reason": {"type": "string", "minLength": 1}, "training_ready": {"const": False}}}


def pilot_prompt():
    """Ask a teacher for visually justified short reasoning, never source imitation."""
    return """# VEST external-teacher warm-up pilot

Inspect the actual image attached for each manifest record. You are generating
model-authored training candidates, not human annotations and not an independent
blind benchmark. The supplied source Situation and final target are source
annotations to audit; they are not proof of what the image shows.

Use only the visible image and the supplied source text. Do not inspect the
image filename, directory name, source scenario code, or other label-bearing
metadata as visual evidence. The original path is for opening image bytes only;
it must never be inserted into a model prompt or answer. Do not use any original
object boxes, situation boxes, coordinates, or object lists. No crop or additional
view is supplied.

For a visually supported source claim, return exactly one JSON object matching
teacher_output_schema.json. Preserve the supplied id. The answer is English:

<think>Describe the visible objects, condition and relationship relevant to the
primary source claim. Distinguish what is visible from what cannot be verified.
Use concise image-specific evidence, without inventing a detailed hidden thought
process, safety measurements, off-image objects or missing components.</think>
<reflect>Check whether that visible evidence supports the proposed source claim.
Explain a limitation when appropriate. Do not claim a second image or crop was
examined. A safe judgment is local to the depicted primary situation.</reflect>
<answer>Hazard Name: EXACT hazard_name_target; Existence: EXACT existence_target.</answer>

Replace explanatory placeholders with your actual observations and the exact
manifest final targets. Use each block once. Do not output bbox_2d, coordinate
arrays, object annotation lists, <focus> or <grounding>. This warm-up does not
teach evidence coordinates; the subsequent GRPO coordinate-validity reward has
that separate role. Do not pad the answer with generic descriptions.

If the image contradicts the source claim, is ambiguous, or cannot establish the
claimed condition, DO NOT force an answer to agree with the source. Instead
return one object matching review_needed_schema.json with review_needed=true,
training_ready=false and a concrete visible reason. These flagged records are
kept outside train.teacher.jsonl and need source/definition review. A missing or
flagged item cannot be silently replaced by a source-short answer for training.

Accepted-record provenance must name the actual teacher model and the SHA256 of
this exact PROMPT.md. Set review_authority to model_generated_not_human_reviewed
(or independent_model_review_not_human only if a separate model really reviewed
it), source_bbox_used=false and coordinates_supervised=false. Never claim human
review. Do not invent the teacher model identity, reviewer identity or prompt
hash; the export operator supplies them.

This export contains only a train pilot. It is not a complete train corpus, not
an executed teacher run, and not an approval to launch SFT or paid API calls.
"""


def export_pilot(config_path, output, count=30, seed=None):
    """Export only manifests/instructions/schemas into a fresh folder with logs."""
    start = time.perf_counter()
    config = data_contract.read_config(config_path, stage="sft")
    if config["warmup_recipe"] != "source_short_v1":
        raise ValueError("Pilot export starts from immutable source_short_v1 prepared inputs")
    chosen_seed = config["seed"] if seed is None else seed
    output = Path(output).resolve()
    input_paths = {Path(config[key]).resolve() for key in ("prepared_data_dir", "preparation_code_dir", "original_dataset_dir")}
    if any(output == folder or folder in output.parents for folder in input_paths):
        raise ValueError("Pilot output cannot be inside immutable inputs")
    output.mkdir(parents=True, exist_ok=False)
    events = output / "events.jsonl"
    _event(events, "pilot_export_started", config=str(Path(config_path).resolve()), seed=chosen_seed, requested_count=count,
           teacher_calls=0, model_loaded=False)
    try:
        identity = data_contract.data_identity(config)
        rows = data_contract.load_rows(config, "train")
        selected = choose_pilot(rows, count, chosen_seed)
        manifest = []
        for index, row in enumerate(selected, 1):
            reference = row["reference"]
            manifest.append({"pilot_index": index, "id": row["id"], "split": "train",
                             "image_path": row["image"], "image_sha256": row["image_sha256"],
                             "width": row["width"], "height": row["height"],
                             "image_orientation_policy": row["image_orientation_policy"], "exif_orientation": row["exif_orientation"],
                             "image_path_usage": "open_bytes_only_do_not_show_filename_to_teacher",
                             "source_situation": reference["source_situation"],
                             "hazard_name_target": reference["hazard_name_target"],
                             "existence_target": reference["existence_target"],
                             "label_authority": reference["label_authority"], "training_ready": False})
            _event(events, "pilot_manifest_progress", completed=index, total=len(selected), id=row["id"])
        _write_jsonl(output / "manifest.jsonl", manifest)
        (output / "PROMPT.md").write_text(pilot_prompt(), encoding="utf-8")
        _write_json(output / "teacher_output_schema.json", teacher_schema())
        _write_json(output / "review_needed_schema.json", review_needed_schema())
        _write_json(output / "INPUT_IDENTITY.json", identity)
        actual_counts = dict(sorted(Counter(row["reference"]["assessment"] for row in selected).items()))
        report = {"version": VERSION, "status": "export_complete_teacher_not_run", "count": len(selected), "seed": chosen_seed,
                  "split": "train", "assessment_counts": actual_counts,
                  "condition_count": len({row["reference"]["condition_id"] for row in selected}),
                  "assessment_condition_count": len({(row["reference"]["assessment"], row["reference"]["condition_id"]) for row in selected}),
                  "selected_ids": [row["id"] for row in selected], "input_identity_sha256": identity["identity_sha256"],
                  "source_config_sha256": _sha256(config_path), "teacher_api_calls": 0, "model_loaded": False,
                  "human_reviews_created": 0, "trainable_teacher_records_created": 0,
                  "production_train_count": config["expected_counts"]["train"],
                  "pilot_is_not_full_training_corpus": True, "source_annotations_mutated": False,
                  "prompt_sha256": _sha256(output / "PROMPT.md"),
                  "outputs_sha256": {path.name: _sha256(path) for path in sorted(output.iterdir()) if path.is_file() and path.name != "events.jsonl"},
                  "elapsed_seconds": time.perf_counter() - start,
                  "limitations": ["Image bytes are declared by source hashes; export does not load or inspect them.",
                                  "Balanced pilot is not a prevalence or performance estimate.",
                                  "Pilot target quality and subscription export workflow remain unverified.",
                                  "Thirty teacher records cannot pass the full train count/order contract."]}
        _write_json(output / "REPORT.json", report)
        _event(events, "pilot_export_completed", count=len(selected), elapsed_seconds=report["elapsed_seconds"],
               manifest_sha256=report["outputs_sha256"]["manifest.jsonl"], prompt_sha256=report["prompt_sha256"])
        return report
    except Exception as exc:
        _write_json(output / "FAILED.json", {"error_type": type(exc).__name__, "reason": str(exc)})
        _event(events, "pilot_export_failed", error_type=type(exc).__name__, reason=str(exc))
        raise


def main(argv=None):
    """Expose export-only CLI with a fresh destination and no implicit execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=None, help="Defaults to the configuration seed")
    args = parser.parse_args(argv)
    return export_pilot(args.config.resolve(), args.output, args.count, args.seed)


if __name__ == "__main__":
    main()
