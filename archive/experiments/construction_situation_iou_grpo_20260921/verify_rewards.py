"""Replay all reference answers through the four GRPO reward components."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import train
from core import COMPONENTS, score_components


def write_json(path: Path, value) -> None:
    """Write the verification report atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def main() -> None:
    """Require every reference answer to receive near-perfect component scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh verification output")
    config = json.loads(args.config.read_text())
    runtime = train.load_runtime(config)
    _, _, object_scorer, focus_parser, structure_parser, _, _, Ontology = runtime
    ontology = Ontology.load(Path(config["sft_code"]) / "object_ontology_v2.json")
    started = time.perf_counter()
    summary = {}
    for split in ("train", "validation", "test"):
        values = {name: [] for name in COMPONENTS}
        path = Path(config["dataset_dir"]) / f"{split}.jsonl"
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                scores = score_components(row["answer"], row, ontology, object_scorer,
                                          focus_parser, structure_parser)
                for name, value in scores.items():
                    values[name].append(value)
        summary[split] = {name: {"count": len(items), "minimum": min(items),
                                 "mean": sum(items) / len(items),
                                 "below_0_999": sum(value < .999 for value in items)}
                          for name, items in values.items()}
    success = all(statistics["below_0_999"] == 0 for split in summary.values()
                  for statistics in split.values())
    report = {"success": success, "threshold": .999, "summary": summary,
              "seconds": time.perf_counter() - started,
              "interpretation": "reference wiring check only; not model effectiveness"}
    write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
