"""Verify the completed full-validation artifact before a future VEST GRPO run."""
import argparse
import json
from pathlib import Path
from common import event, read_jsonl, sha256
from evaluate_sft import identity


def verify(report_dir, expected_identity):
    """Require the same adapter/prompt/data and complete, unmodified predictions."""
    report = json.loads((report_dir / "REPORT.json").read_text())
    saved_identity = json.loads((report_dir / "IDENTITY.json").read_text())
    if saved_identity != expected_identity or report.get("identity_key") != expected_identity["key"]:
        raise ValueError("SFT evaluation identity does not match the intended GRPO initializer")
    if report.get("status") != "complete" or report.get("stage") != "vest_sft_before_grpo" or report.get("split") != "validation":
        raise ValueError("Only a completed VEST SFT validation report satisfies this check")
    count = expected_identity["config"]["expected_count"]
    if report.get("count") != count:
        raise ValueError("Incomplete validation count")
    for filename, field in (("predictions.jsonl", "predictions_sha256"), ("per_sample.jsonl", "per_sample_sha256")):
        if sha256(report_dir / filename) != report.get(field):
            raise ValueError(f"Result contents changed: {filename}")
        rows = read_jsonl(report_dir / filename)
        if len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"Invalid/duplicate result IDs: {filename}")
    return {"status": "passed", "count": count, "identity_key": expected_identity["key"],
            "assessment_accuracy": report["assessment_accuracy"],
            "note": "Artifact validation only. No claim that SFT quality is sufficient; GRPO trainer is not implemented here."}


def main():
    """Expose a fail-closed shell check; this command never starts training."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("eval_config.json"))
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    args = ap.parse_args()
    log = args.eval_dir / "pre_grpo_check_events.jsonl"
    event(log, "pre_grpo_check_started")
    try:
        _, _, _, expected = identity(args.config, args.adapter)
        event(log, "pre_grpo_check_passed", **verify(args.eval_dir, expected))
    except Exception as exc:
        event(log, "pre_grpo_check_failed", error=type(exc).__name__, reason=str(exc))
        raise


if __name__ == "__main__":
    main()
