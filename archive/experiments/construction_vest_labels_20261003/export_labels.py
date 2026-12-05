"""Export frozen VEST validation/test references without teacher explanations."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

COUNTS = {"train": 13176, "validation": 1647, "test": 1647}


def sha(path):
    """Hash exact source bytes so an unnoticed source revision cannot pass."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    """Read every JSONL row, rejecting blanks and duplicate sample IDs."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"Empty or blank source rows: {path}")
    rows = [json.loads(line) for line in lines]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs: {path}")
    return rows


def encode(value):
    """Use a deterministic UTF-8 JSON encoding for repeatable exports."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False) + "\n"


def save_immutable(path, content):
    """Create new output or verify identical existing bytes; never overwrite labels."""
    raw = content.encode("utf-8")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing output differs; select a new directory: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


def event(log, name, **fields):
    """Append timed execution records independently of deterministic dataset bytes."""
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": name, **fields}
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


def export(snapshot, output):
    """Preserve split/order/final labels and omit think, reflect and all coordinates."""
    output.mkdir(parents=True, exist_ok=True)
    log = output / "events.jsonl"
    started = time.monotonic()
    event(log, "export_started", snapshot=str(snapshot))
    preparation = json.loads((snapshot / "REPORT.json").read_text(encoding="utf-8"))
    ids, sources, exported = {}, {}, {}
    for split, expected in COUNTS.items():
        paths = {name: snapshot / f"{split}.{name}.jsonl"
                 for name in ("policy_inputs", "reward_references")}
        for path in paths.values():
            actual = sha(path)
            if actual != preparation["outputs_sha256"][path.name]:
                raise ValueError(f"Source digest changed: {path}")
            sources[path.name] = actual
        inputs, refs = (read_rows(paths[name]) for name in ("policy_inputs", "reward_references"))
        if len(inputs) != expected or [r["id"] for r in inputs] != [r["id"] for r in refs]:
            raise ValueError(f"Source count/order mismatch: {split}")
        if any(r["split"] != split for r in refs):
            raise ValueError(f"Unexpected source split: {split}")
        ids[split] = {r["id"] for r in inputs}
        if split == "train":
            continue
        rows = []
        for image, ref in zip(inputs, refs):
            assessment = ref["assessment"]
            if assessment not in ("normal", "abnormal"):
                raise ValueError(f"Unknown assessment: {ref['id']}")
            hazard = ref["source_situation"] if assessment == "abnormal" else "No Hazard Detected"
            existence = "Exist" if assessment == "abnormal" else "Not exist"
            if (ref["hazard_name_target"], ref["existence_target"]) != (hazard, existence):
                raise ValueError(f"Unexpected source mapping: {ref['id']}")
            row = {key: image[key] for key in ("id", "image", "image_sha256", "width", "height")}
            row.update({"split": split, "scenario": ref["scenario"], "assessment": assessment,
                        "source_situation": ref["source_situation"],
                        "hazard_name": hazard, "existence": existence,
                        "answer": f"<answer>Hazard Name: {hazard}; Existence: {existence}.</answer>",
                        "provenance": "deterministic_source_label_conversion_not_visual_review"})
            rows.append(row)
        exported[split] = rows
    if any(ids[a] & ids[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Split ID overlap")
    hashes, summaries = {}, {}
    for split, rows in exported.items():
        for extension in ("json", "jsonl"):
            filename = f"vest_{split}_labels.{extension}"
            content = encode(rows) if extension == "json" else "".join(
                json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows)
            save_immutable(output / filename, content)
            hashes[filename] = sha(output / filename)
        summaries[split] = {"count": len(rows), "assessment_counts": dict(Counter(r["assessment"] for r in rows)),
                            "scenario_count": len({r["scenario"] for r in rows}),
                            "source_order_preserved": True, "label_mismatch_count": 0}
        event(log, "split_exported", split=split, count=len(rows))
    report = {"status": "complete", "recipe": "vest-heldout-final-labels-only-v1", "splits": summaries,
              "split_id_overlap": 0, "duplicate_ids": 0, "dropped_rows": 0,
              "think_reflect_included": False, "bbox_included": False,
              "astra_calls": 0, "human_review": False, "training_started": False,
              "role": "evaluation_reference_only; never feed target fields to the policy",
              "source_dataset_sha256": preparation["source_sha256"],
              "source_snapshot_sha256": sources, "output_sha256": hashes,
              "exporter_sha256": sha(Path(__file__)),
              "image_paths": "original server paths; images are not embedded",
              "metrics_note": "Assessment/existence references are source-preserving. Hazard text is not an independently verified explanation. This export does not run evaluation or alter the native inference prompt."}
    save_immutable(output / "REPORT.json", encode(report))
    event(log, "export_completed", elapsed_seconds=round(time.monotonic() - started, 3), counts=COUNTS,
          sha256=hashes)


def main():
    """Expose an explicit, CPU-only export command with separate input/output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.snapshot, args.output)


if __name__ == "__main__":
    main()
