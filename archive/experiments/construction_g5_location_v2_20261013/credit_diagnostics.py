"""CPU-only, additive diagnostics for sampled Assessment credit routing.

Labels come only from the routing audit, never from reward zero or a second text
parser. Each input record is one image's complete response group. For merging,
partition on record boundaries: splitting a group changes group-level counts.
Summaries retain integer sufficient statistics; merging never averages rates.
These statistics describe direct additive advantage contributions, not the net
parameter update after clipping, KL, shared parameters, or optimizer state.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real


SCHEMA_VERSION = 1
UNKNOWN = "__unknown__"
COMPONENTS = ("assessment", "structure", "object_iou", "situation_iou")
INTERPRETATION = {
    "classification": "audit label compared with gt_assessment; reward zero is separate",
    "applied": "a safely routed nonempty token span, even when its numerical credit change is zero",
    "positive": "advantage > positive_epsilon; smaller residuals are not positive",
    "effective_class_advantage": "applied: class_advantage; fallback with known label: original_advantage",
    "structure_attribution": "direct additive attribution, not a net parameter-step claim",
    "normalization": "original shared divisor is unchanged; this summary performs no renormalization",
    "groups": "one input record is one complete group; merge only disjoint whole records",
}
COUNT_KEYS = (
    "responses", "applied", "fallback", "classification_known", "correct_class", "wrong_class",
    "unknown_classification", "predicted_label_unknown", "gt_label_unknown",
    "assessment_reward_observed", "assessment_reward_failed",
    "original_advantage_observed", "original_positive", "effective_class_advantage_observed",
    "effective_class_positive", "completion_terminated_observed", "completion_terminated",
    "answer_closed_observed", "answer_closed", "incomplete_tail_accepted",
    "incomplete_tail_accepted_applied", "structure_attribution_observed",
    "retained_structure_positive", "wrong_class_structure_attribution_observed",
    "wrong_class_retained_structure_positive",
) + tuple(
    f"wrong_class_{route}_{metric}"
    for route in ("all", "applied", "fallback")
    for metric in ("responses", "before_observed", "after_observed", "positive_before", "positive_after")
)
RATE_SPECS = {
    "applied": ("applied", "responses"),
    "fallback": ("fallback", "responses"),
    "classification_coverage": ("classification_known", "responses"),
    "wrong_class": ("wrong_class", "classification_known"),
    "unknown_classification": ("unknown_classification", "responses"),
    "assessment_reward_failed": ("assessment_reward_failed", "assessment_reward_observed"),
    "original_positive": ("original_positive", "original_advantage_observed"),
    "effective_class_positive": ("effective_class_positive", "effective_class_advantage_observed"),
    "completion_terminated": ("completion_terminated", "completion_terminated_observed"),
    "answer_closed": ("answer_closed", "answer_closed_observed"),
    "incomplete_tail_accepted": ("incomplete_tail_accepted", "responses"),
    "incomplete_tail_accepted_among_applied": ("incomplete_tail_accepted_applied", "applied"),
    "retained_structure_positive": ("retained_structure_positive", "structure_attribution_observed"),
    "wrong_class_retained_structure_positive": (
        "wrong_class_retained_structure_positive", "wrong_class_structure_attribution_observed"),
}
for _route in ("all", "applied", "fallback"):
    for _phase in ("before", "after"):
        RATE_SPECS[f"wrong_class_{_route}_positive_{_phase}"] = (
            f"wrong_class_{_route}_positive_{_phase}", f"wrong_class_{_route}_{_phase}_observed")
        RATE_SPECS[f"wrong_class_{_route}_{_phase}_coverage"] = (
            f"wrong_class_{_route}_{_phase}_observed", f"wrong_class_{_route}_responses")
GROUP_KEYS = (
    "groups", "nonempty_groups", "empty_groups", "fully_classified_groups",
    "groups_with_unknown_classification", "groups_with_wrong_class", "all_wrong_groups",
    "all_correct_groups", "mixed_correct_wrong_groups", "all_reward_failed_groups",
    "fully_reward_observed_groups",
)
GROUP_RATE_SPECS = {
    "classification_coverage": ("fully_classified_groups", "nonempty_groups"),
    "all_wrong": ("all_wrong_groups", "fully_classified_groups"),
    "all_wrong_among_nonempty": ("all_wrong_groups", "nonempty_groups"),
    "all_reward_failed": ("all_reward_failed_groups", "fully_reward_observed_groups"),
}


def _number(value, path):
    """Accept a missing number, but reject malformed or nonfinite evidence."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{path} must be a finite real number or None")
    return float(value)


def _check_finite_tree(value, path="records"):
    """Reject NaN/Infinity even in metadata that is not used in a rate."""
    if isinstance(value, Real) and not isinstance(value, bool) and not math.isfinite(value):
        raise ValueError(f"{path} contains a nonfinite number")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _check_finite_tree(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _check_finite_tree(child, f"{path}[{index}]")


def _label(value):
    """Canonicalize the two supported labels without inferring a missing one."""
    return {"normal": "Normal", "abnormal": "Abnormal"}.get(
        value.strip().lower() if isinstance(value, str) else "", UNKNOWN)


def _increment(histogram, key, amount=1):
    """Accumulate an integer histogram, including explicit unknown metadata."""
    histogram[key] = histogram.get(key, 0) + amount


def _new_bin(group=False):
    """Create independent integer sufficient statistics for a response/group bin."""
    result = {"counts": dict.fromkeys(GROUP_KEYS if group else COUNT_KEYS, 0)}
    if not group:
        result.update(fallback_reasons={}, parser_versions={}, errors={})
    return result


def _rates(counts, specs):
    """Expose both denominators and numerators; an empty ratio is unknown."""
    return {name: {"numerator": counts[numerator], "denominator": counts[denominator],
                   "rate": counts[numerator] / counts[denominator] if counts[denominator] else None}
            for name, (numerator, denominator) in specs.items()}


def _finish_bin(bin_value, group=False):
    """Attach derived rates without changing integer counts."""
    bin_value["rates"] = _rates(bin_value["counts"], GROUP_RATE_SPECS if group else RATE_SPECS)
    return bin_value


def _new_summary(epsilon):
    """Start a stable summary, preserving absent classes as explicit zero bins."""
    return dict(schema_version=SCHEMA_VERSION, positive_epsilon=epsilon,
                interpretation=dict(INTERPRETATION), overall=_new_bin(),
                by_predicted_class={key: _new_bin() for key in ("Normal", "Abnormal", UNKNOWN)},
                by_gt_class={key: _new_bin() for key in ("Normal", "Abnormal", UNKNOWN)},
                by_scenario={}, groups={"overall": _new_bin(True), "by_scenario": {}})


def _finish_summary(summary):
    """Calculate every rate only after all counts have been accumulated."""
    _finish_bin(summary["overall"])
    for dimension in ("by_predicted_class", "by_gt_class", "by_scenario"):
        for bin_value in summary[dimension].values():
            _finish_bin(bin_value)
    _finish_bin(summary["groups"]["overall"], True)
    for bin_value in summary["groups"]["by_scenario"].values():
        _finish_bin(bin_value, True)
    return summary


def _response_evidence(response, gt, epsilon):
    """Read audit evidence conservatively and produce mergeable response counts."""
    if not isinstance(response, Mapping):
        raise ValueError("Each response must be a mapping")
    result = _new_bin()
    counts, errors = result["counts"], result["errors"]
    counts["responses"] = 1
    audit = response.get("assessment_localization_credit")
    if audit is None:
        audit = {}
        _increment(errors, "missing_audit")
    if not isinstance(audit, Mapping):
        raise ValueError("assessment_localization_credit must be a mapping")
    reason = audit.get("reason")
    reason = reason if isinstance(reason, str) and reason else "missing_reason"
    modified = _number(audit.get("modified_tokens", 0), "modified_tokens")
    if modified is None or modified < 0 or not modified.is_integer():
        raise ValueError("modified_tokens must be a nonnegative integer")
    applied = reason == "ok" and modified > 0
    route = "applied" if applied else "fallback"
    counts[route] = 1
    if not applied:
        _increment(result["fallback_reasons"], reason)
    if (reason == "ok") != (modified > 0):
        _increment(errors, "inconsistent_routing_audit")
    version = audit.get("parser_version")
    _increment(result["parser_versions"], str(version) if version is not None else UNKNOWN)
    predicted = _label(audit.get("label"))
    known = predicted != UNKNOWN and gt != UNKNOWN
    wrong = known and predicted != gt
    counts["predicted_label_unknown"] = int(predicted == UNKNOWN)
    counts["gt_label_unknown"] = int(gt == UNKNOWN)
    counts["classification_known"] = int(known)
    counts["unknown_classification"] = int(not known)
    counts["wrong_class"] = int(wrong)
    counts["correct_class"] = int(known and not wrong)
    if applied and predicted == UNKNOWN:
        _increment(errors, "applied_without_known_label")
    reward_map = response.get("rewards", {})
    if not isinstance(reward_map, Mapping):
        raise ValueError("rewards must be a mapping")
    reward = _number(reward_map.get("assessment"), "rewards.assessment")
    counts["assessment_reward_observed"] = int(reward is not None)
    counts["assessment_reward_failed"] = int(reward == 0)
    original = _number(audit.get("original_advantage", response.get("advantage")), "original_advantage")
    retained = _number(audit.get("class_advantage"), "class_advantage")
    effective = retained if applied else original if predicted != UNKNOWN else None
    # An invalid applied label provides no identifiable class-token evidence.
    if predicted == UNKNOWN:
        effective = None
    counts["original_advantage_observed"] = int(original is not None)
    counts["original_positive"] = int(original is not None and original > epsilon)
    counts["effective_class_advantage_observed"] = int(effective is not None)
    counts["effective_class_positive"] = int(effective is not None and effective > epsilon)
    if original is None:
        _increment(errors, "missing_original_advantage")
    if applied and retained is None:
        _increment(errors, "missing_class_advantage")
    if wrong:
        for subset in ("all", route):
            prefix = f"wrong_class_{subset}_"
            counts[prefix + "responses"] = 1
            counts[prefix + "before_observed"] = int(original is not None)
            counts[prefix + "after_observed"] = int(effective is not None)
            counts[prefix + "positive_before"] = int(original is not None and original > epsilon)
            counts[prefix + "positive_after"] = int(effective is not None and effective > epsilon)
    for flag in ("completion_terminated", "answer_closed"):
        value = audit.get(flag)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{flag} must be bool or None")
        counts[flag + "_observed"] = int(value is not None)
        counts[flag] = int(value is True)
    accepted = audit.get("accepted_incomplete_tail", False)
    if not isinstance(accepted, bool):
        raise ValueError("accepted_incomplete_tail must be bool")
    counts["incomplete_tail_accepted"] = int(accepted)
    counts["incomplete_tail_accepted_applied"] = int(accepted and applied)
    if accepted and not applied:
        _increment(errors, "incomplete_tail_accepted_without_application")
    components = audit.get("component_contributions")
    if components is None:
        components = {}
    if not isinstance(components, Mapping):
        raise ValueError("component_contributions must be a mapping")
    parts = {name: _number(components.get(name), f"component_contributions.{name}") for name in COMPONENTS}
    _number(audit.get("removed_localization_credit"), "removed_localization_credit")
    structure_observed = applied and effective is not None and all(v is not None for v in parts.values())
    if structure_observed and not math.isclose(effective, parts["assessment"] + parts["structure"],
                                                abs_tol=1e-10, rel_tol=1e-9):
        _increment(errors, "inconsistent_retained_component_sum")
        structure_observed = False
    counts["structure_attribution_observed"] = int(structure_observed)
    counts["wrong_class_structure_attribution_observed"] = int(structure_observed and wrong)
    structure_drives = (structure_observed and effective > epsilon and parts["assessment"] <= epsilon
                        and parts["structure"] > epsilon and parts["assessment"] + parts["structure"] > epsilon)
    counts["retained_structure_positive"] = int(structure_drives)
    counts["wrong_class_retained_structure_positive"] = int(structure_drives and wrong)
    return result, predicted


def _add_bin(target, source, group=False):
    """Combine integer sufficient statistics, deliberately ignoring source rates."""
    keys = GROUP_KEYS if group else COUNT_KEYS
    if not isinstance(source, Mapping) or not isinstance(source.get("counts"), Mapping):
        raise ValueError("Summary bin requires a counts mapping")
    if set(source["counts"]) != set(keys):
        raise ValueError("Summary count schema does not match this version")
    for key in keys:
        value = source["counts"][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Summary counts must be nonnegative integers")
        target["counts"][key] += value
    if not group:
        for name in ("fallback_reasons", "parser_versions", "errors"):
            histogram = source.get(name)
            if not isinstance(histogram, Mapping):
                raise ValueError(f"Summary {name} must be a mapping")
            for key, value in histogram.items():
                if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError("Summary histograms need string keys and nonnegative integer counts")
                _increment(target[name], key, value)


def _group_evidence(responses):
    """Exclude partial/unknown classifications from claims that all were wrong."""
    result = _new_bin(True)
    counts = result["counts"]
    counts["groups"] = 1
    total = len(responses)
    counts["nonempty_groups"] = int(total > 0)
    counts["empty_groups"] = int(total == 0)
    known = sum(item["counts"]["classification_known"] for item in responses)
    wrong = sum(item["counts"]["wrong_class"] for item in responses)
    observed = sum(item["counts"]["assessment_reward_observed"] for item in responses)
    failed = sum(item["counts"]["assessment_reward_failed"] for item in responses)
    counts["fully_classified_groups"] = int(total > 0 and known == total)
    counts["groups_with_unknown_classification"] = int(known < total)
    counts["groups_with_wrong_class"] = int(wrong > 0)
    counts["all_wrong_groups"] = int(total > 0 and wrong == total)
    counts["all_correct_groups"] = int(total > 0 and known == total and wrong == 0)
    counts["mixed_correct_wrong_groups"] = int(0 < wrong < known)
    counts["fully_reward_observed_groups"] = int(total > 0 and observed == total)
    counts["all_reward_failed_groups"] = int(total > 0 and failed == total)
    return result


def summarize_credit_records(records, positive_epsilon=1e-8):
    """Summarize complete image records without model, tokenizer, mutation or I/O.

    Old records lacking ``gt_assessment``/audit labels remain unknown, even when
    reward is zero. Missing audit original advantages use response ``advantage``;
    unavailable values remain outside the corresponding observed denominator.
    Nonfinite numbers raise ValueError. Returned data is JSON-safe (allow_nan=False).
    """
    epsilon = _number(positive_epsilon, "positive_epsilon")
    if epsilon is None or epsilon < 0:
        raise ValueError("positive_epsilon must be finite and nonnegative")
    if not isinstance(records, (list, tuple)):
        raise ValueError("records must be a list or tuple of complete groups")
    _check_finite_tree(records)
    summary = _new_summary(epsilon)
    for record in records:
        if not isinstance(record, Mapping) or not isinstance(record.get("responses"), (list, tuple)):
            raise ValueError("Each record must contain a responses list")
        gt = _label(record.get("gt_assessment"))
        scenario = record.get("scenario")
        scenario = scenario if isinstance(scenario, str) and scenario else UNKNOWN
        scenario_bin = summary["by_scenario"].setdefault(scenario, _new_bin())
        response_bins = []
        for response in record["responses"]:
            evidence, predicted = _response_evidence(response, gt, epsilon)
            response_bins.append(evidence)
            for target in (summary["overall"], summary["by_predicted_class"][predicted],
                           summary["by_gt_class"][gt], scenario_bin):
                _add_bin(target, evidence)
        group = _group_evidence(response_bins)
        _add_bin(summary["groups"]["overall"], group, True)
        _add_bin(summary["groups"]["by_scenario"].setdefault(scenario, _new_bin(True)), group, True)
    return _finish_summary(summary)


def merge_credit_summaries(summaries):
    """Merge disjoint whole-record summaries using counts, never averaged rates.

    Inputs must come from this schema with identical positive_epsilon. No IDs are
    retained, so callers must prevent duplicate records and group splitting.
    Empty input returns an empty default-epsilon summary. Rates in inputs are
    ignored and recomputed, allowing safe merges of highly unequal shard sizes.
    """
    if not isinstance(summaries, (list, tuple)):
        raise ValueError("summaries must be a list or tuple")
    if not summaries:
        return summarize_credit_records([])
    if not isinstance(summaries[0], Mapping):
        raise ValueError("Each summary must be a mapping")
    epsilon = _number(summaries[0].get("positive_epsilon"), "positive_epsilon")
    if epsilon is None or epsilon < 0:
        raise ValueError("Summary requires a finite nonnegative positive_epsilon")
    result = _new_summary(epsilon)
    for summary in summaries:
        if not isinstance(summary, Mapping) or summary.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Incompatible credit summary schema")
        if _number(summary.get("positive_epsilon"), "positive_epsilon") != epsilon:
            raise ValueError("Cannot merge summaries with different positive_epsilon")
        for key in ("overall", "by_predicted_class", "by_gt_class", "by_scenario", "groups"):
            if not isinstance(summary.get(key), Mapping):
                raise ValueError(f"Summary requires a {key} mapping")
        for key in ("overall", "by_scenario"):
            if not isinstance(summary["groups"].get(key), Mapping):
                raise ValueError(f"Summary groups requires a {key} mapping")
        _add_bin(result["overall"], summary["overall"])
        for dimension in ("by_predicted_class", "by_gt_class", "by_scenario"):
            for key, bin_value in summary[dimension].items():
                if not isinstance(key, str):
                    raise ValueError("Summary bin keys must be strings")
                _add_bin(result[dimension].setdefault(key, _new_bin()), bin_value)
        _add_bin(result["groups"]["overall"], summary["groups"]["overall"], True)
        for key, bin_value in summary["groups"]["by_scenario"].items():
            if not isinstance(key, str):
                raise ValueError("Summary scenario keys must be strings")
            _add_bin(result["groups"]["by_scenario"].setdefault(key, _new_bin(True)), bin_value, True)
    return _finish_summary(result)
