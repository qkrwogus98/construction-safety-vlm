"""Audit finished VEST teacher exports without generating data or starting training."""
import hashlib
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_module(name, path):
    """Load the existing CPU-only validators from their recorded source files."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    """Hash exact artifact bytes for subsequent server/local transfer checks."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    """Abort on a failed invariant rather than report partial checks as success."""
    if not condition:
        raise ValueError(message)


def main():
    """Verify every source association, committed batch and exported teacher target."""
    started = datetime.now(timezone.utc).isoformat()
    print(json.dumps({"event": "completion_audit_started", "time_utc": started}), flush=True)
    gen = load_module("vest_generation_audit", ROOT / "generate_train.py")
    contract_path = ROOT.parent / "construction_vest_training_20261003/data_contract.py"
    contract = load_module("vest_teacher_contract_audit", contract_path)
    status = json.loads((ROOT / "STATUS.json").read_text())
    require(status["status"] == "complete" and status["completed"] == 13176, "Generation is not complete")
    manifest, identity = gen.load_manifest(4)
    source_ids = [row["id"] for row in manifest]
    teacher_path = ROOT / "exports/train.teacher.jsonl"
    teachers = gen.rows(teacher_path)
    candidates = json.loads((ROOT / "exports/train.teacher_candidates.json").read_text())
    audit = json.loads((ROOT / "exports/train.audit.json").read_text())
    require(len(teachers) == len(set(source_ids)) == 13176, "Incorrect record count")
    require([row["id"] for row in teachers] == source_ids, "Teacher IDs/order differ from train")
    require([row["id"] for row in audit] == source_ids, "Audit IDs/order differ from train")
    require(candidates == teachers, "JSON and JSONL exports disagree")
    require(sha(teacher_path) == status["export_sha256"], "Status export hash mismatch")
    generated, expected_audit = [], []
    hashed_batch_files = 0
    for number, offset in enumerate(range(0, len(manifest), 4)):
        sources = manifest[offset:offset + 4]
        rows = gen.committed(number, sources, identity)
        require(rows is not None, f"Missing committed batch {number}")
        commit = json.loads((gen.batch_path(number) / "COMMIT.json").read_text())
        hashed_batch_files += len(commit["sha256"])
        for source, row in zip(sources, rows):
            answer = (f"<think>{row['think']}</think>\n<reflect>{row['reflect']}</reflect>\n"
                      f"<answer>Hazard Name: {source['hazard_name_target']}; Existence: {source['existence_target']}.</answer>")
            generated.append(answer)
            expected_audit.append({"id": source["id"], "alignment": row["alignment"],
                "annotation_note": row["annotation_note"], "batch": number, "split": "train",
                "source_final_labels_preserved": True, "approved_for_training": False})
        if (number + 1) % 500 == 0:
            print(json.dumps({"event": "batches_verified", "batches": number + 1,
                              "time_utc": datetime.now(timezone.utc).isoformat()}), flush=True)
    require(len(generated) == 13176, "Missing generated explanations")
    require(audit == expected_audit, "Audit differs from committed model records")
    for row, source, answer in zip(teachers, manifest, generated):
        require(row["answer"] == answer, "Export differs from committed model output")
        require(contract._teacher_answer(row, source) == answer, "Teacher loader mismatch")
        provenance = row["provenance"]
        require(provenance["teacher_model"] == "gpt-6-astra", "Unexpected teacher model")
        require(provenance["teacher_prompt_sha256"] == identity["protocol_sha256"], "Teacher prompt mismatch")
        require(provenance["review_authority"] == "model_generated_not_human_reviewed", "Review authority changed")
    heldout_counts = {}
    for split in ("validation", "test"):
        refs = gen.rows(gen.SNAPSHOT / f"{split}.reward_references.jsonl")
        heldout_counts[split] = len(refs)
        require(len(refs) == 1647, "Held-out count changed")
        require(not (set(source_ids) & {r["id"] for r in refs}), "Train/held-out ID overlap")
        require(not (ROOT / f"exports/{split}.teacher.jsonl").exists(), "Unexpected held-out teacher generation")
    alignment = dict(Counter(row["alignment"] for row in audit))
    require(alignment == status["alignment_counts"], "Alignment summary mismatch")
    scenario_counts = dict(Counter(str(row["scenario"]) for row in manifest))
    require(len(scenario_counts) == 100, "Expected all 100 source scenarios")
    old_hash = hashlib.sha256(b"".join(teacher_path.read_bytes().splitlines(keepends=True)[:7808])).hexdigest()
    require(old_hash == "7928bf0d30f7d55f0e228bf03ee5181bc840b8fd7828608af57a8df8605247ff", "Pre-resume results changed")
    paths = [ROOT / name for name in ("STATUS.json", "IDENTITY.json", "IMPORTS.json", "train_manifest.json",
             "GENERATION_PROTOCOL.md", "generate_train.py", "verify_completion.py", "events.jsonl")]
    paths += [ROOT / "exports" / name for name in ("train.teacher.jsonl", "train.teacher_candidates.json", "train.audit.json")]
    report = {"status": "passed", "started_at_utc": started,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "generation_completed_at_utc": status["updated_at_utc"], "records": len(teachers),
        "committed_batches": 3294, "hashed_batch_files": hashed_batch_files,
        "missing_ids": 0, "duplicate_ids": 0, "unexpected_ids": 0, "source_order_exact": True,
        "source_final_label_mismatches": 0, "coordinate_targets": 0,
        "teacher_loader_passed": len(teachers), "export_matches_committed_records": True,
        "original_7808_unchanged": True, "alignment_counts": alignment,
        "assessment_counts": dict(Counter(row["assessment"] for row in manifest)),
        "scenario_count": len(scenario_counts), "scenario_counts": scenario_counts,
        "heldout_reference_counts": heldout_counts, "heldout_teacher_generation": False,
        "human_reviewed": False, "semantic_factuality_independently_verified": False,
        "training_started_by_this_audit": False, "production_config_changed": False,
        "teacher_contract_path": str(contract_path), "teacher_contract_sha256": sha(contract_path),
        "files_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    gen.atomic(ROOT / "verification/COMPLETION_REPORT.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("scenario_counts", "files_sha256")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
