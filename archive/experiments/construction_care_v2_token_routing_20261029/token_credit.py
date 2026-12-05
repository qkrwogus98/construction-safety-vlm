"""Route existing CARE contributions to sampled output fields, without retokenizing.

This changes direct surrogate weights, not the model's attention/gradient paths.
KL, sequence means, batch divisors and class CE remain the caller's responsibility.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re

from assessment_ce import _decode
from assessment_credit import credit_loss_arguments
from core import COMPONENTS

ROUTING_VERSION = "care_v2_fields_v1"
PARSER_VERSION = "complete_fields_prefix_decode_v1"
ROLES = (*COMPONENTS, "shared", "care_v1")
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
BOX = r"\[[ \t]*" + NUMBER + (r"[ \t]*,[ \t]*" + NUMBER) * 3 + r"[ \t]*\]"
DOCUMENT = re.compile(
    r"\A\s*<focus>[ \t]*\r?\n[ \t]*Situation Box:[ \t]*(?P<focus>" + BOX + r")"
    r"[ \t]*\r?\n\s*</focus>\s*<grounding>[ \t]*\r?\n(?P<grounding>.*?)"
    r"</grounding>\s*<answer>[ \t]*\r?\n[ \t]*Assessment:[ \t]*"
    r"(?P<assessment>Normal|Abnormal)[ \t]*\r?\n[ \t]*Situation:[ \t]*"
    r"(?P<situation>[^\r\n<>]+)\r?\n[ \t]*Related objects:[ \t]*"
    r"(?P<related>[^\r\n<>]+)\r?\n\s*</answer>\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
OBJECT_LINE = re.compile(
    r"[ \t]*Object[ \t]*:[ \t]*(?P<name>[^;\r\n<>]+);[ \t]*Box:[ \t]*"
    r"(?P<box>" + BOX + r")[ \t]*\.?[ \t]*(?:\r?\n)?", re.IGNORECASE,
)


@dataclass(frozen=True)
class TokenCreditPlan:
    """One role/reason per original sampled ID, including an actual final EOS."""

    roles: tuple[str, ...]
    reasons: tuple[str, ...]
    reason: str
    object_count: int = 0


def validate_token_credit_config(config):
    """Reject silent routing changes and unbounded shared-credit coefficients."""
    mode = config.get("token_credit_routing", "care_v1")
    if mode not in ("care_v1", ROUTING_VERSION):
        raise ValueError("Unknown token_credit_routing")
    if mode == "care_v1":
        return
    if (config.get("arm") != "separate_norm"
            or config.get("advantage_batch_normalization") is not True
            or config.get("assessment_localization_credit") is not True):
        raise ValueError("CARE-v2 requires separate_norm, batch normalization and CARE-v1 fallback")
    scale = config.get("shared_credit_scale")
    if (type(scale) not in (float, int) or not math.isfinite(scale) or not 0 <= scale <= 1):
        raise ValueError("shared_credit_scale must be finite and between zero and one")
    if config.get("invalid_span_fallback") != "care_v1":
        raise ValueError("The only supported invalid_span_fallback is care_v1")


def credit_identity(config):
    """Expose the routing contract in the already hash-bound training identity."""
    return dict(mode=config.get("token_credit_routing", "care_v1"),
                parser_version=PARSER_VERSION,
                shared_credit_scale=config.get("shared_credit_scale"),
                invalid_span_fallback=config.get("invalid_span_fallback"),
                box_punctuation="structure", boundary_policy="whole_token_care_v1")


def _fallback(count, reason):
    """Retain all existing CARE-v1 weights when field scope cannot be certified."""
    return TokenCreditPlan(("care_v1",) * count, (reason,) * count, reason)


def _character_roles(text):
    """Recognize the output grammar, not correctness of labels, boxes or objects.

    Numeric geometry is deliberately unchecked: wrong/out-of-range predictions
    still need localization credit. Only numeric characters receive IoU credit;
    brackets, commas, labels, separators and tags receive structure credit.
    """
    document = DOCUMENT.fullmatch(text)
    if document is None:
        return None, "incomplete_or_ambiguous_document", 0
    roles = ["structure"] * len(text)

    def mark(start, end, role):
        """Mark semantic characters while leaving surrounding spaces as syntax."""
        while start < end and text[start] in " \t":
            start += 1
        while end > start and text[end - 1] in " \t":
            end -= 1
        if start == end:
            return False
        roles[start:end] = [role] * (end - start)
        return True

    def mark_box(start, end, role):
        """Assign only the four coordinate values, preserving box punctuation."""
        for number in re.finditer(NUMBER, text[start:end]):
            mark(start + number.start(), start + number.end(), role)

    mark(*document.span("assessment"), "assessment")
    mark_box(*document.span("focus"), "situation_iou")
    if not all(mark(*document.span(name), "shared") for name in ("situation", "related")):
        return None, "empty_shared_field", 0
    offset = document.start("grounding")
    objects = 0
    for line in document.group("grounding").splitlines(keepends=True):
        if line.strip():
            entry = OBJECT_LINE.fullmatch(line)
            if entry is None:
                return None, "ambiguous_object_line", 0
            if not mark(offset + entry.start("name"), offset + entry.end("name"), "object_iou"):
                return None, "empty_object_name", 0
            mark_box(offset + entry.start("box"), offset + entry.end("box"), "object_iou")
            objects += 1
        offset += len(line)
    if not objects:
        return None, "missing_object", 0
    return roles, "ok", objects


def build_token_credit_plan(tokenizer, generated_ids, terminated):
    """Map decoded field spans back to actual sampled IDs, never calling encode.

    Only complete documents receive v2 routing; a truncated/malformed document
    uses CARE-v1 for the entire response. Within a valid document, tokens that
    cross roles retain CARE-v1 individually. Leading/trailing horizontal spaces
    may accompany a value, but newline/punctuation crossings are not widened.
    Byte-token fragments are grouped until their decoded prefix is stable, and
    the whole group must belong to one role. Padding must already be trimmed.
    """
    ids = tuple(int(value) for value in generated_ids)
    if not ids:
        return _fallback(0, "empty_completion")
    eos = getattr(tokenizer, "eos_token_id", None)
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
    specials = set(getattr(tokenizer, "all_special_ids", ()) or ()) | eos_ids
    final_eos = bool(terminated and ids[-1] in eos_ids)
    body_ids = ids[:-1] if final_eos else ids
    if specials.intersection(body_ids):
        return _fallback(len(ids), "unexpected_special_or_untrimmed_padding")
    try:
        text = _decode(tokenizer, body_ids)
        characters, reason, objects = _character_roles(text)
        if characters is None:
            return _fallback(len(ids), reason)
        roles, reasons = ["care_v1"] * len(ids), ["unresolved_token_boundary"] * len(ids)
        previous_count = previous_end = 0
        for count in range(1, len(body_ids) + 1):
            prefix = _decode(tokenizer, body_ids[:count])
            if not text.startswith(prefix):
                continue  # A byte-level token may end in an incomplete Unicode character.
            end = len(prefix)
            if end < previous_end:
                return _fallback(len(ids), "nonmonotonic_decode")
            indices = [index for index in range(previous_end, end) if text[index] not in " \t"]
            found = {characters[index] for index in indices}
            if end == previous_end:
                role, token_reason = "care_v1", "empty_decoded_token"
            elif not indices:
                role, token_reason = "structure", "ok"
            elif len(found) == 1:
                role, token_reason = found.pop(), "ok"
            else:
                role, token_reason = "care_v1", "token_crosses_roles"
            roles[previous_count:count] = [role] * (count - previous_count)
            reasons[previous_count:count] = [token_reason] * (count - previous_count)
            previous_count, previous_end = count, end
        if previous_count != len(body_ids) or previous_end != len(text):
            return _fallback(len(ids), "unresolved_decode_tail")
        if final_eos:
            roles[-1], reasons[-1] = "structure", "ok"
        status = "partial_fallback" if "care_v1" in roles else "ok"
        return TokenCreditPlan(tuple(roles), tuple(reasons), status, objects)
    except (TypeError, ValueError, OverflowError, KeyError):
        return _fallback(len(ids), "decode_failed")


def _runs(roles, reasons):
    """Compress exact token intervals for audits without storing another long mask."""
    result = []
    for index, (role, reason) in enumerate(zip(roles, reasons)):
        if result and (result[-1]["role"], result[-1]["reason"]) == (role, reason):
            result[-1]["end"] = index + 1
        else:
            result.append(dict(start=index, end=index + 1, role=role, reason=reason))
    return result


def token_credit_loss_arguments(current, tokenizer, ids, terminated, advantage, contributions,
                                shared_credit_scale=0.25):
    """Replace only direct surrogate weights, keeping the original common divisor.

    There is no centering or renormalization after routing. All objects share the
    response's object-IoU contribution; this is not individual-object attribution.
    CE is a separate supervised forward and is never added to these advantages.
    """
    if current.ndim != 1 or current.numel() != len(ids) or not len(ids):
        raise ValueError("Expected nonempty, unpadded sampled-token log probabilities")
    if (set(contributions) != set(COMPONENTS)
            or not all(math.isfinite(value) for value in contributions.values())
            or not math.isfinite(advantage)):
        raise ValueError("Finite contributions for all reward components required")
    if not math.isclose(sum(contributions.values()), advantage, abs_tol=1e-10, rel_tol=1e-10):
        raise AssertionError("Response contribution conservation failed")
    if type(shared_credit_scale) not in (float, int) or not 0 <= shared_credit_scale <= 1:
        raise ValueError("shared_credit_scale must be between zero and one")
    plan = build_token_credit_plan(tokenizer, ids, terminated)
    legacy = None
    if "care_v1" in plan.roles:
        original, legacy = credit_loss_arguments(current, tokenizer, ids, terminated,
                                                 advantage, contributions, True)
        values = (current.new_full(current.shape, original) if isinstance(original, (float, int))
                  else original.clone())
    else:
        values = current.new_full(current.shape, advantage)
    role_values = dict(contributions, shared=shared_credit_scale * advantage)
    for interval in _runs(plan.roles, plan.reasons):
        if interval["role"] != "care_v1":
            values[interval["start"]:interval["end"]] = role_values[interval["role"]]
    counts = {role: plan.roles.count(role) for role in ROLES}
    audit = dict(mode=ROUTING_VERSION, parser_version=PARSER_VERSION, reason=plan.reason,
                 sequence_tokens=len(ids), routed_tokens=len(ids) - counts["care_v1"],
                 fallback_tokens=counts["care_v1"], role_counts=counts,
                 fallback_reason_counts=dict(Counter(reason for reason in plan.reasons if reason != "ok")),
                 token_intervals=_runs(plan.roles, plan.reasons), object_count=plan.object_count,
                 original_advantage=advantage, component_contributions=dict(contributions),
                 role_advantages=role_values, shared_credit_scale=shared_credit_scale,
                 legacy_fallback_audit=legacy, completion_terminated=bool(terminated))
    return values, audit


def summarize_token_credit(records):
    """Report routing coverage and coefficient magnitude separately from signal frequency."""
    plans = [response["token_credit_routing"] for record in records for response in record["responses"]]
    total = sum(plan["sequence_tokens"] for plan in plans)
    counts = {role: sum(plan["role_counts"][role] for plan in plans) for role in ROLES}
    return dict(responses=len(plans), total_tokens=total, role_counts=counts,
                routed_tokens=total - counts["care_v1"], fallback_tokens=counts["care_v1"],
                routed_token_fraction=(total - counts["care_v1"]) / total if total else 0.,
                response_reason_counts=dict(Counter(plan["reason"] for plan in plans)),
                fallback_reason_counts=dict(sum((Counter(plan["fallback_reason_counts"]) for plan in plans), Counter())),
                mean_sequence_absolute_credit={role: sum(
                    plan["role_counts"][role] * abs(plan["role_advantages"][role]) / plan["sequence_tokens"]
                    for plan in plans) / len(plans) if plans else 0.
                    for role in ROLES if role != "care_v1"})
