"""Freeze a train-only pilot and shared validation panel without editing SFT data."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def bootstrap(sft_code):
    """Import the existing project's audited processor and evaluation utilities."""
    path = Path(sft_code).resolve()
    for name in ("common.py", "modeling.py", "object_matching_v2.py", "object_ontology_v2.json"):
        if not (path / name).is_file():
            raise ValueError(f"Missing SFT dependency: {path / name}")
    sys.path.insert(0, str(path))
    return path


def select_panel(rows, count, seed):
    """Round-robin deterministic scenario buckets, preferring diverse raw-data groups."""
    if not 0 < count <= len(rows):
        raise ValueError("Panel size outside dataset size")
    def rank(value):
        """Stable hash ranking independent of Python hash randomization."""
        return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()
    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda r: rank(r["id"])):
        buckets[row["scenario"]].append(row)
    for key, values in buckets.items():
        groups, first, later = set(), [], []
        for row in values:
            group = row.get("raw_data_id", row.get("metadata", {}).get("raw_data_id", row["id"]))
            (later if group in groups else first).append(row)
            groups.add(group)
        buckets[key] = first + later
    ordered = sorted(buckets, key=rank)
    chosen = [buckets[key][depth] for depth in range(max(map(len, buckets.values())))
              for key in ordered if depth < len(buckets[key])]
    return chosen[:count]


def main():
    """Validate sources and atomically publish a reproducible, separate pilot manifest."""
    p = argparse.ArgumentParser()
    p.add_argument("--sft-code", required=True)
    p.add_argument("--sft-config", required=True)
    p.add_argument("--sft-checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--validation-samples", type=int, default=200)
    args = p.parse_args()
    sft = bootstrap(args.sft_code)
    from common import log, read_rows, sha, write_json, write_rows
    from object_matching_v2 import ObjectOntology
    from rewards import assessment, score_response
    config = json.loads(Path(args.sft_config).read_text())
    checkpoint, dataset, out = map(Path, (args.sft_checkpoint, config["dataset_dir"], args.out))
    if out.exists():
        raise ValueError("Choose a fresh preparation directory; source data is read-only")
    required = ["adapter_config.json", "adapter_model.safetensors"]
    hashes = {name: sha(checkpoint / name) for name in required}
    manifest = json.loads((dataset / "manifest.json").read_text())
    if sha(dataset / "contract.json") != manifest["contract_sha256"]:
        raise ValueError("SFT contract checksum changed")
    splits = {}
    for split in ("train", "validation", "test"):
        if sha(dataset / f"{split}.jsonl") != manifest["export_sha256"][split]:
            raise ValueError(f"Changed {split} dataset")
        splits[split] = read_rows(dataset / f"{split}.jsonl")
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if {r["id"] for r in splits[a]} & {r["id"] for r in splits[b]}:
            raise ValueError("Split ID overlap")
    ontology = ObjectOntology.load(sft / "object_ontology_v2.json")
    panels = {"train": select_panel(splits["train"], args.samples, config["seed"]),
              "validation": select_panel(splits["validation"], args.validation_samples, config["seed"])}
    log("grpo_prepare_start", samples=args.samples, validation=args.validation_samples)
    for split, rows in panels.items():
        for i, row in enumerate(rows, 1):
            if assessment(row["answer"]) != row["assessment"]:
                raise ValueError(f"Explicit state and answer disagree: {row['id']}")
            reward = score_response(row["answer"], row, ontology)
            if reward["total"] < 0.995:
                raise ValueError(f"Source answer does not match its targets: {row['id']}: {reward}")
            if sha(row["image"]) != row["image_sha256"]:
                raise ValueError(f"Image checksum changed: {row['id']}")
            if i % 100 == 0 or i == len(rows):
                log("grpo_prepare_progress", split=split, done=i, total=len(rows))
    out.mkdir(parents=True)
    for split, rows in panels.items():
        write_rows(out / f"{split}.jsonl", rows)
    evidence = dict(source_config=config, sft_code=str(sft), checkpoint=str(checkpoint.resolve()),
                    checkpoint_hashes=hashes, source_manifest_sha256=sha(dataset / "manifest.json"),
                    ontology_sha256=sha(sft / "object_ontology_v2.json"),
                    exports={k: sha(out / f"{k}.jsonl") for k in panels},
                    counts={k: dict(samples=len(v), scenarios=dict(Counter(r["scenario"] for r in v)))
                            for k, v in panels.items()},
                    test_used_for_training=False)
    write_json(out / "manifest.json", evidence)
    run_config = dict(sft_code=str(sft), prepared_dir=str(out.resolve()), seed=config["seed"],
        num_generations=4, prompts_per_step=4, max_new_tokens=512,
        learning_rate=1e-6, weight_decay=0.01, clip=0.2, beta=0.02, sft_weight=0.1,
        max_grad_norm=1.0, profile_steps=8, pilot_steps=args.samples // 4,
        save_steps=25, eval_steps=200, monitor_samples=20, bertscore=config["bertscore"],
        cuda_memory_fraction=0.55, shared_gpu_authorized=True)
    if args.samples < 32 or args.samples % 4:
        raise ValueError("Pilot sample count must be >=32 and divisible by four")
    write_json(out / "grpo_config.json", run_config)
    log("grpo_prepare_complete", output=str(out), counts=evidence["counts"])


if __name__ == "__main__":
    main()
