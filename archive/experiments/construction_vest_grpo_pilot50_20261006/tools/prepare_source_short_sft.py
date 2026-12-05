"""Publish the approved source_short_v1 train targets without models or held-out labels."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data_contract as data
from recovery import atomic_json, log_event

VERSION = "vest-approved-source-targets-v1"
PROVENANCE = "deterministic_source_template"
OUTPUTS = ("train.sft_targets.jsonl", "scenario_audit.jsonl", "RECIPE.json")
FORBIDDEN = ("bbox_2d", "<focus>", "<grounding>", "Object:", "Related objects:", "Situation Box:")
COORDINATES = re.compile(r"\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){3}\s*\]")


def write_jsonl(path, rows):
    """Atomically write canonical UTF-8 lines so repeated exports have identical bytes."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_fields(row):
    """Independently read only the original Situation, Assessment and scenario labels."""
    situations = re.findall(r"^Situation:\s*(.+)$", row["answer"], re.M)
    assessments = re.findall(r"^Assessment:\s*(.+)$", row["answer"], re.M)
    if len(situations) != 1 or len(assessments) != 1:
        raise ValueError("Original train needs exactly one Situation and Assessment")
    assessment, scenario = row["assessment"], row["scenario"]
    if assessment not in ("normal", "abnormal") or assessments[0].strip().lower() != assessment:
        raise ValueError("Original train Assessment fields disagree")
    if not re.fullmatch(r"[NY]-\d{2}", scenario) or (scenario.startswith("N-") != (assessment == "abnormal")):
        raise ValueError("Original scenario polarity disagrees with Assessment")
    return situations[0].strip(), assessment, scenario


def validate_records(config, original, policies, references, drafts, taxonomy, prompt, progress=None):
    """Audit every source row and reuse the existing formatter without filtering any sample."""
    expected = config["expected_counts"]["train"]
    ids = data._ids(original, "train", expected)
    for rows in (policies, references, drafts):
        if data._ids(rows, "train", expected) != ids:
            raise ValueError("Original/policy/reference/draft train IDs or order differ")
    required_scenarios = {f"{polarity}-{index:02d}" for polarity in ("N", "Y") for index in range(1, 51)}
    if set(taxonomy["scenarios"]) != required_scenarios or taxonomy.get("derived_from") != "train only":
        raise ValueError("Expected the frozen 100 train scenarios")
    targets, scenarios = [], {}
    for index, (source, policy, reference, draft) in enumerate(zip(original, policies, references, drafts), 1):
        if set(policy) != data.POLICY_FIELDS or set(reference) != data.REFERENCE_FIELDS or set(draft) != data.DRAFT_FIELDS:
            raise ValueError("Unexpected prepared fields or annotation leakage")
        situation, assessment, scenario = source_fields(source)
        hazard = situation if assessment == "abnormal" else "No Hazard Detected"
        existence = "Exist" if assessment == "abnormal" else "Not exist"
        if reference["split"] != "train" or any(reference[key] != value for key, value in {
            "source_situation": situation, "assessment": assessment, "scenario": scenario,
            "hazard_name_target": hazard, "existence_target": existence}.items()):
            raise ValueError("Prepared target disagrees with original train labels")
        if reference["label_authority"] != taxonomy["label_authority"] or any(
            reference.get(key) != value for key, value in taxonomy["scenarios"][scenario].items()):
            raise ValueError("Train reference differs from frozen taxonomy")
        if policy["prompt"] != prompt or any(policy[key] != source[key] for key in data.POLICY_FIELDS - {"prompt"}):
            raise ValueError("Prepared policy metadata differs from the original train sample")
        answer = data._source_answer(reference)
        expected_draft = {"id": source["id"], "answer": answer, "training_ready": False,
                          "coordinates_supervised": False, "provenance": data.DRAFT_PROVENANCE}
        if draft != expected_draft:
            raise ValueError("Immutable draft is not the unchanged source_short_v1 template")
        if any(marker in answer for marker in FORBIDDEN) or COORDINATES.search(answer):
            raise ValueError("Coordinates or grounding annotations found in a target")
        if any(answer.count(tag) != 1 for tag in ("<think>", "</think>", "<reflect>", "</reflect>", "<answer>", "</answer>")):
            raise ValueError("Unexpected nested or duplicated output blocks")
        targets.append({"id": source["id"], "answer": answer, "provenance": PROVENANCE})
        audit = {"scenario": scenario, "assessment": assessment, "source_situation": situation,
                 "hazard_name_target": hazard, "existence_target": existence, "answer": answer}
        if scenario in scenarios and any(scenarios[scenario][key] != value for key, value in audit.items()):
            raise ValueError("A scenario has inconsistent canonical targets")
        if scenario not in scenarios:
            scenarios[scenario] = {**audit, "count": 0, "first_train_id": source["id"],
                                   "checked_against_all_original_rows": True,
                                   "visual_review_performed": False}
        scenarios[scenario]["count"] += 1
        if progress and (index == 1 or index % 2000 == 0 or index == expected):
            progress(index, expected)
    if set(scenarios) != required_scenarios:
        raise ValueError("Train rows do not cover all 100 scenarios")
    return targets, [scenarios[key] for key in sorted(scenarios)]


def export_targets(config_path, output):
    """Export train only, preserve immutable inputs, and log elapsed time and CPU memory."""
    started = time.perf_counter()
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config = data.read_config(config_path, "sft")
    if config["warmup_recipe"] != "source_short_v1":
        raise ValueError("This approved export is source_short_v1 only")
    input_dirs = [Path(config[key]).resolve() for key in ("prepared_data_dir", "preparation_code_dir", "original_dataset_dir")]
    if any(output == folder or folder in output.parents or output in folder.parents for folder in input_dirs):
        raise ValueError("Output must be separate from immutable source directories")
    output.mkdir(parents=True, exist_ok=False)
    log_event(output, "source_targets_started", config=str(config_path), recipe="source_short_v1",
              split="train", teacher_calls=0, gpu_loaded=False)
    try:
        prepared = Path(config["prepared_data_dir"])
        paths = {"original_train": Path(config["original_dataset_dir"]) / "train.jsonl",
                 "preparation_report": prepared / "REPORT.json", "taxonomy": prepared / "taxonomy.json",
                 "policy": prepared / "train.policy_inputs.jsonl",
                 "references": prepared / "train.reward_references.jsonl",
                 "draft": prepared / "train.warmup_DRAFT.jsonl",
                 "prompt": Path(config["preparation_code_dir"]) / "evaluation_prompt.txt"}
        before = {key: data._sha256(path) for key, path in paths.items()}
        report = data._read_json(paths["preparation_report"])
        if report.get("status") != "complete" or report.get("warmup_training_ready") is not False:
            raise ValueError("Expected the preserved complete preparation and unpromoted drafts")
        if before["original_train"] != report["source_sha256"]["train"] or before["prompt"] != report["prompt_sha256"]:
            raise ValueError("Original train or frozen policy prompt changed")
        for key in ("policy", "references", "draft", "taxonomy"):
            if before[key] != report["outputs_sha256"][paths[key].name]:
                raise ValueError(f"Prepared train file hash mismatch: {key}")
        original, policies, references, drafts = [data._read_jsonl(paths[key]) for key in ("original_train", "policy", "references", "draft")]
        targets, scenarios = validate_records(config, original, policies, references, drafts,
            data._read_json(paths["taxonomy"]), paths["prompt"].read_text().strip(),
            lambda completed, total: log_event(output, "source_targets_progress", completed=completed, total=total))
        recipe = {"version": VERSION, "recipe": "source_short_v1", "recipe_approved": True,
                  "approval_basis": "User approved source-label-only structured SFT targets on 2026-10-03",
                  "provenance": PROVENANCE, "split": "train", "selection": "all_train_no_filter",
                  "think": "Exact source Situation followed by a period",
                  "reflect": "Based on this condition, the primary situation is classified as {assessment}.",
                  "answer": "Hazard Name: {hazard_name_target}; Existence: {existence_target}.",
                  "normal_scope": "primary annotated situation only; not whole-site safety",
                  "coordinates_supervised": False, "teacher_generation": False,
                  "visual_review_performed": False, "original_paper_reproduction": False,
                  "training_budget_decided": False, "training_launch_authorized_by_export": False}
        write_jsonl(output / OUTPUTS[0], targets)
        write_jsonl(output / OUTPUTS[1], scenarios)
        atomic_json(output / OUTPUTS[2], recipe)
        after = {key: data._sha256(path) for key, path in paths.items()}
        if before != after:
            raise ValueError("An input changed during export")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result = {"version": VERSION, "status": "complete", "recipe": "source_short_v1",
                  "recipe_approved": True, "provenance": PROVENANCE, "split": "train",
                  "count": len(targets), "scenario_count": len(scenarios),
                  "assessment_counts": dict(sorted(Counter(row["assessment"] for row in references).items())),
                  "unique_target_texts": len({row["answer"] for row in targets}),
                  "checks": {"ids_and_order_preserved": True, "missing": 0, "duplicates": 0,
                             "source_label_mismatches": 0, "coordinate_targets": 0,
                             "scenarios_checked": len(scenarios), "unchanged_draft_answers": True,
                             "source_files_unchanged": True},
                  "source_train_sha256": before["original_train"], "input_sha256": before,
                  "source_config_sha256": data._sha256(config_path),
                  "code_sha256": {"exporter": data._sha256(__file__), "formatter_and_loader": data._sha256(data.__file__)},
                  "outputs_sha256": {name: data._sha256(output / name) for name in OUTPUTS},
                  "held_out_label_files_read": [], "held_out_targets_created": 0,
                  "teacher_calls": 0, "gpu_loaded": False, "images_visually_reviewed": 0,
                  "training_started": False, "training_budget_decided": False,
                  "elapsed_seconds": time.perf_counter() - started,
                  "peak_process_rss_mib": rss / (1024**2 if sys.platform == "darwin" else 1024),
                  "limitations": ["Source-label formatting audit, not an image factuality review.",
                                  "Source annotations can retain their original errors.",
                                  "SFT step budget is independent of the full target corpus."]}
        atomic_json(output / "REPORT.json", result)
        log_event(output, "source_targets_completed", count=len(targets), scenarios=len(scenarios),
                  target_sha256=result["outputs_sha256"][OUTPUTS[0]], elapsed_seconds=result["elapsed_seconds"])
        return result
    except Exception as exc:
        atomic_json(output / "FAILED.json", {"error_type": type(exc).__name__, "reason": str(exc)})
        log_event(output, "source_targets_failed", error_type=type(exc).__name__, reason=str(exc))
        raise


def main():
    """Require explicit paths; exporting never launches training or model judging."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_targets(args.config, args.output)


if __name__ == "__main__":
    main()
