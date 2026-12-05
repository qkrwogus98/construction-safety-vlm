"""Freeze train-only state annotation and independent validation panels."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from bootstrap import ROOT
from evidence_grpo.io_utils import configure_logging, read_json, read_jsonl, sha256, write_json_atomic, write_jsonl
from state_core import ARMS, LABEL_FIELDS, StateCatalog, check_disjoint, stable_order


def select(rows, scenarios, per_scenario, seed):
    """Select each stratum by hash, preferring distinct filming groups first."""
    buckets = defaultdict(list)
    for row in stable_order(rows, seed):
        buckets[row["scenario"]].append(row)
    selected = []
    for scenario in sorted(scenarios):
        seen, first, later = set(), [], []
        for row in buckets[scenario]:
            group = row.get("metadata", {}).get("raw_data_id", row["id"])
            (later if group in seen else first).append(row)
            seen.add(group)
        pool = first + later
        if len(pool) < per_scenario:
            raise ValueError(f"Insufficient rows: {scenario}")
        selected.extend(pool[:per_scenario])
    return selected


def write_labels(path, rows, catalog):
    """Write pending image labels, leaving all human judgments blank."""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        for row in rows:
            attribute, state = catalog.scenarios[row["scenario"]]
            writer.writerow({**{k: row[k] for k in ("id", "image_sha256", "scenario", "image")},
                             "attribute": attribute, "source_state": state})


def prepare(args):
    """Preserve existing source files, lock panels, and emit remote-ready configs."""
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh directory: {args.output}")
    base = read_json(args.base_config)
    dataset = Path(base["train_jsonl"]).parent
    catalog = StateCatalog(read_json(ROOT / "catalog.json"))
    train = read_jsonl(dataset / "train.jsonl")
    validation = read_jsonl(dataset / "validation.jsonl")
    check_disjoint(train, validation)
    selected = select(train, catalog.scenarios, args.train_per_scenario, base["seed"])
    state_eval = select(validation, catalog.scenarios, args.eval_per_scenario, base["seed"] + 1)
    overall = select(validation, {r["scenario"] for r in validation}, 2, base["seed"] + 2)
    union = {r["id"]: r for r in overall + state_eval}
    args.output.mkdir(parents=True)
    logger = configure_logging(args.output / "prepare.log")
    logger.info("prepare_started | seed=%s", base["seed"])
    write_jsonl(args.output / "train.jsonl", selected)
    write_jsonl(args.output / "validation.jsonl", list(union.values()))
    # CSV must cover all supported evaluation rows, including the broad panel.
    state_eval_union = [r for r in union.values() if r["scenario"] in catalog.scenarios]
    write_labels(args.output / "train_state_labels.csv", selected, catalog)
    write_labels(args.output / "validation_state_labels.csv", state_eval_union, catalog)
    manifest = {
        "seed": base["seed"], "source_files": {str(dataset / f): sha256(dataset / f) for f in ("train.jsonl", "validation.jsonl")},
        "panels": {f: sha256(args.output / f) for f in ("train.jsonl", "validation.jsonl")},
        "train_ids": [r["id"] for r in selected], "overall_validation_ids": [r["id"] for r in overall],
        "state_validation_ids": [r["id"] for r in state_eval],
        "train_scenarios": dict(Counter(r["scenario"] for r in selected)),
        "catalog_sha256": sha256(ROOT / "catalog.json"),
        "notes": "Labels pending; no image review has been performed by this script. Existing split retained. Test unopened.",
    }
    write_json_atomic(args.output / "manifest.json", manifest)
    config = {k: base[k] for k in (
        "sft_code", "training_backend", "sft_config", "adapter_path", "seed", "num_generations",
        "temperature", "top_p", "top_k", "max_new_tokens", "max_length", "learning_rate",
        "weight_decay", "clip", "beta", "max_grad_norm", "lambda_initial", "lambda_learning_rate",
        "lambda_max", "cuda_memory_fraction", "locked_files",
    )}
    config.update({
        "protocol": "state_reviewability_grpo_pilot_v1", "panel_dir": str(args.output.resolve()),
        "catalog": str(ROOT / "catalog.json"), "steps": 50, "prompts_per_step": 4,
        "save_steps": 10, "eval_steps": 25, "accuracy_tolerance": 0.02,
        "objective_weights": {"structure_consistency": 0.1, "name_iou_05": 1.0, "state": 1.0},
        "sft_anchor_weight": 0.0, "calibration": str(args.output / "calibration" / "BASELINE.json"),
        "train_labels": str(args.output / "train_state_labels.csv"),
        "validation_labels": str(args.output / "validation_state_labels.csv"),
    })
    for arm in ARMS:
        write_json_atomic(args.output / f"{arm}.json", {**config, "arm": arm})
    logger.info("prepare_completed | train=%d overall_validation=%d state_validation=%d union=%d pending_labels=%d",
                len(selected), len(overall), len(state_eval), len(union), len(selected) + len(state_eval_union))
    return manifest


def main():
    """Parse explicit input/output paths and report failures without overwriting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-per-scenario", type=int, default=10)
    parser.add_argument("--eval-per-scenario", type=int, default=10)
    args = parser.parse_args()
    try:
        prepare(args)
    except Exception as exc:
        print(json.dumps({"event": "prepare_failed", "error": str(exc)}), flush=True)
        raise


if __name__ == "__main__":
    main()
