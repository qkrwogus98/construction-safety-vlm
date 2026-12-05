"""Export bbox-free VEST references and explicitly provisional warm-up seeds.

Only train determines the taxonomy. Held-out rows must fit it without adding
categories. Original rows, images and their split/order are never modified.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import resource
import time

from common import atomic_json, code_hashes, event, read_jsonl, sha256

VERSION = "vest-source-conversion-v1"
COUNTS = {"train": 13176, "validation": 1647, "test": 1647}
NO_HAZARD = "No Hazard Detected"


def source_label(row):
    """Require one canonical source sentence and an explicit source assessment."""
    sentences = re.findall(r"^Situation:\s*(.+)$", row["answer"], re.M)
    decisions = re.findall(r"^Assessment:\s*(.+)$", row["answer"], re.M)
    if len(sentences) != 1 or len(decisions) != 1:
        raise ValueError(f"Ambiguous source fields: {row['id']}")
    decision = row["assessment"]
    if decision not in ("normal", "abnormal") or decisions[0].strip().lower() != decision:
        raise ValueError(f"Inconsistent source assessment: {row['id']}")
    code = row["scenario"]
    if not re.fullmatch(r"[NY]-\d{2}", code):
        raise ValueError(f"Unexpected scenario: {code}")
    if (code.startswith("N-") and decision != "abnormal") or (code.startswith("Y-") and decision != "normal"):
        raise ValueError(f"Scenario polarity mismatch: {row['id']}")
    sentence = sentences[0].strip()
    if any(x in sentence for x in ("<", ">", "bbox", "[", "]")):
        raise ValueError("Source sentence contains unexpected markup/coordinates")
    return code, decision, sentence


def taxonomy_from_train(rows):
    """Make 50 paired condition names from train; do not force VEST's six classes."""
    catalog = {}
    for row in rows:
        code, decision, sentence = source_label(row)
        value = {"assessment": decision, "source_situation": sentence}
        if code in catalog and catalog[code] != value:
            raise ValueError(f"More than one canonical label for {code}")
        catalog[code] = value
    required = {f"{p}-{i:02d}" for p in ("N", "Y") for i in range(1, 51)}
    if set(catalog) != required:
        raise ValueError("Expected all 100 train scenarios (50 N/Y pairs)")
    for code, value in catalog.items():
        value["condition_id"] = code[2:]
        value["hazard_condition"] = catalog["N-" + code[2:]]["source_situation"]
        value["hazard_name_target"] = value["source_situation"] if value["assessment"] == "abnormal" else NO_HAZARD
        value["existence_target"] = "Exist" if value["assessment"] == "abnormal" else "Not exist"
    return {"version": VERSION, "derived_from": "train only", "scenario_count": len(catalog),
            "condition_count": 50, "normal_type_policy": "final_no_hazard_category",
            "label_authority": "source_annotation; no new visual/human verification",
            "scenarios": dict(sorted(catalog.items()))}


def transform(row, taxonomy, prompt, split):
    """Separate policy input, reward targets, draft SFT targets and evaluation GT."""
    code, decision, sentence = source_label(row)
    ref = taxonomy["scenarios"].get(code)
    if ref is None or ref["assessment"] != decision or ref["source_situation"] != sentence:
        raise ValueError(f"Held-out/source label not covered by frozen train taxonomy: {row['id']}")
    # The loader must open the path as image bytes; its label-bearing filename is
    # never text for the model. No scenario, reference or coordinate is in prompt.
    policy = {"id": row["id"], "image": row["image"], "prompt": prompt,
              **{k: row[k] for k in ("image_sha256", "width", "height", "image_orientation_policy", "exif_orientation")}}
    reference = {"id": row["id"], "split": split, "scenario": code, **ref,
                 "label_authority": taxonomy["label_authority"]}
    answer = (f"<think>{sentence}.</think>\n"
              f"<reflect>Based on this condition, the primary situation is classified as {decision}.</reflect>\n"
              f"<answer>Hazard Name: {ref['hazard_name_target']}; Existence: {ref['existence_target']}.</answer>")
    # This is a short source-derived seed, NOT an image-reviewed reasoning trace.
    # It is kept out of executable training inputs until warm-up is decided.
    draft = {"id": row["id"], "answer": answer, "training_ready": False,
             "provenance": "deterministic_source_template_draft_not_human_reasoning",
             "coordinates_supervised": False}
    evaluation = {"id": row["id"], "assessment": decision, "source_situation": sentence,
                  "source_answer": row["answer"], "objects": row["objects"],
                  "focus_bbox_normalized_1000": row["focus_bbox_normalized_1000"],
                  "width": row["width"], "height": row["height"],
                  "metadata": row["metadata"], "usage": "evaluation_only_never_reward_input"}
    return policy, reference, draft, evaluation


def write_jsonl(path, rows):
    """Write deterministic UTF-8 records through a temporary file before commit."""
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def build(source, output, prompt_path):
    """Audit all splits before exporting, with immutable inputs and progress logs."""
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    log = output / "events.jsonl"
    event(log, "conversion_started", source=str(source), output=str(output))
    try:
        before = {s: sha256(source / f"{s}.jsonl") for s in COUNTS}
        prompt_hash = sha256(prompt_path)
        prompt = prompt_path.read_text().strip()
        rows = {s: read_jsonl(source / f"{s}.jsonl") for s in COUNTS}
        ids = {}
        for split, dataset in rows.items():
            ids[split] = [r["id"] for r in dataset]
            if len(dataset) != COUNTS[split] or len(set(ids[split])) != len(dataset):
                raise ValueError(f"Unexpected count or duplicate IDs in {split}")
        if len(set().union(*(set(v) for v in ids.values()))) != sum(COUNTS.values()):
            raise ValueError("ID overlap across splits")
        taxonomy = taxonomy_from_train(rows["train"])
        atomic_json(output / "taxonomy.json", taxonomy)
        counts, samples = {}, []
        for split, dataset in rows.items():
            exports = [[], [], [], []]
            for index, row in enumerate(dataset, 1):
                converted = transform(row, taxonomy, prompt, split)
                for target, item in zip(exports, converted):
                    target.append(item)
                if split == "train" and row["scenario"] not in {x["scenario"] for x in samples}:
                    samples.append({"scenario": row["scenario"], "reference": converted[1], "draft": converted[2]})
                if index % 1000 == 0 or index == len(dataset):
                    event(log, "conversion_progress", split=split, completed=index, total=len(dataset))
            for name, data in zip(("policy_inputs", "reward_references", "warmup_DRAFT", "evaluation_ONLY"), exports):
                write_jsonl(output / f"{split}.{name}.jsonl", data)
                if [r["id"] for r in data] != ids[split]:
                    raise ValueError("Export changed sample order")
            counts[split] = {"count": len(dataset), "assessment": dict(sorted(Counter(r["assessment"] for r in dataset).items())),
                             "scenarios": len({r["scenario"] for r in dataset})}
        write_jsonl(output / "scenario_review.jsonl", sorted(samples, key=lambda x: x["scenario"]))
        after = {s: sha256(source / f"{s}.jsonl") for s in COUNTS}
        if before != after or prompt_hash != sha256(prompt_path):
            raise ValueError("Input changed during conversion")
        report = {"status": "complete", "version": VERSION, "counts": counts,
                  "source_sha256": before, "prompt_sha256": prompt_hash, "code_sha256": code_hashes(),
                  "outputs_sha256": {p.name: sha256(p) for p in sorted(output.glob("*.json*")) if p.name != "events.jsonl"},
                  "ids_and_order_preserved": True, "split_id_overlap": 0, "dropped_rows": 0,
                  "source_bbox_used_in_training_payload": False, "warmup_training_ready": False,
                  "judge_api_calls": 0, "gpu_loaded": False,
                  "elapsed_seconds": time.perf_counter() - start,
                  "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "rss_units_note": "Linux KiB / macOS bytes",
                  "limitations": ["Image bytes not rehashed here; inference preflight checks them.",
                                  "Source labels not visually revalidated.",
                                  "Normal GT type is deterministically zero under the paper-v2 reward contract and cannot validate state details.",
                                  "Warm-up draft repeats source labels; not an original VEST reasoning corpus."]}
        atomic_json(output / "REPORT.json", report)
        event(log, "conversion_completed", count=sum(COUNTS.values()), elapsed_seconds=report["elapsed_seconds"])
        return report
    except Exception as exc:
        atomic_json(output / "FAILED.json", {"error_type": type(exc).__name__, "reason": str(exc)})
        event(log, "conversion_failed", error_type=type(exc).__name__)
        raise


def main():
    """Require explicit source and fresh destination; never overwrite source data."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--prompt", type=Path, default=Path(__file__).with_name("evaluation_prompt.txt"))
    args = cli.parse_args()
    build(args.source.resolve(), args.output.resolve(), args.prompt.resolve())


if __name__ == "__main__":
    main()
