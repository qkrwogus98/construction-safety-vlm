"""VEST-style raw reward composition, independent of any trainer or GT boxes."""
import math
import statistics

from vest_parser import parse

VERSION = "vest-reward-rules-v1"


def rule_rewards(text):
    """Keep tag order and numeric coordinate validity independent of correctness.

    Coordinate-list syntax and documented adjacent lists follow the evaluation
    parser; these are NOT a full JSON-document validity score. Integers and
    normalized-1000 range follow our explicit task adaptation. No IoU is read.
    """
    parsed = parse(text)
    return {"format": float(parsed["tag_order_valid"]),
            "coordinate": float(parsed["coordinate_valid"] and parsed["integer_coordinates"]),
            "diagnostics": {k: parsed[k] for k in ("format_valid", "box_variants", "issues", "box_issues")}}


def combine(rules, semantic, weights):
    """Combine raw rewards with explicitly supplied fixed nonnegative weights."""
    if set(weights) != {"format", "coordinate", "semantic"}:
        raise ValueError("Explicit format/coordinate/semantic weights required")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values()) or not any(weights.values()):
        raise ValueError("Invalid weights")
    values = {"format": rules["format"], "coordinate": rules["coordinate"],
              "type": semantic["type"], "existence": semantic["existence"]}
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
        raise ValueError("Missing/invalid rewards must not become zero observations")
    dual = (values["type"] + values["existence"]) / 2
    return {**values, "dual_semantic": dual,
            "total": weights["format"] * values["format"] + weights["coordinate"] * values["coordinate"] + weights["semantic"] * dual}


def group_advantages(totals, epsilon=1e-6):
    """Normalize the weighted raw sum ONCE within one prompt's rollout group.

    Population std (ddof=0) is an explicit reimplementation choice, not a paper
    detail claimed as verified. No GDPO or final batch whitening is applied.
    """
    if len(totals) < 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in totals):
        raise ValueError("A complete finite candidate group is required")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    mean, std = statistics.mean(totals), statistics.pstdev(totals)
    return {"advantages": [0.0] * len(totals) if std == 0 else [(x - mean) / (std + epsilon) for x in totals],
            "mean": mean, "std": std, "zero_variance": std == 0, "std_ddof": 0}


def score_group(reference, completions, question, judge, weights, group_size=4):
    """Produce a complete group's rewards or fail before an optimizer can use it.

    A wrong Assessment is NOT a gate on coordinates/type. Judge infrastructure
    failure is an exception, while a judged wrong answer is a valid zero score.
    """
    if len(completions) != group_size or group_size < 2:
        raise ValueError("Wrong number of candidates in the prompt group")
    # Validate coefficients before any paid request.
    combine({"format": 0, "coordinate": 0}, {"type": 0, "existence": 0}, weights)
    results = [combine(rule_rewards(text), judge.score(reference, text, question), weights) for text in completions]
    return {"rewards": results, **group_advantages([r["total"] for r in results]),
            "zero_variance_by_component": {k: len({r[k] for r in results}) == 1 for k in ("format", "coordinate", "type", "existence")}}
