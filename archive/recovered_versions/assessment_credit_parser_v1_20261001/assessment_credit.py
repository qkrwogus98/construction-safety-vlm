"""Remove localization credit at sampled Assessment class tokens only.

This module does not re-tokenize generated text, alter any reward, recompute a
normalization denominator, or mask the KL term. Planning is CPU-only.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

from assessment_ce import _decode, _structure_reason
from core import COMPONENTS


@dataclass(frozen=True)
class AssessmentSpan:
    """An exact sampled-token interval, or an explicit conservative fallback."""

    reason: str
    token_start: int = 0
    token_end: int = 0
    label: str = ""
    token_text: str = ""

    @property
    def valid(self):
        """Report whether a nonempty class interval was safely identified."""
        return self.reason == "ok" and self.token_end > self.token_start


def build_assessment_span(tokenizer, generated_ids, terminated: bool):
    """Locate the generated class without rebuilding it from ground truth.

    A BPE token such as ``' Normal'`` necessarily contains separator whitespace;
    it is a class token and is included. Tokens also containing a colon, newline,
    tag, or any other non-class content cause fallback, not a broader edit.
    Truncated, duplicate, unclosed, and non-token-aligned fields retain original
    GRPO behavior. EOS/padding are never edited.
    """
    if not terminated:
        return AssessmentSpan("truncated_completion")
    try:
        ids = tuple(int(value) for value in generated_ids)
        text = _decode(tokenizer, ids)
    except (TypeError, ValueError, OverflowError, KeyError):
        return AssessmentSpan("decode_failed")
    if not ids:
        return AssessmentSpan("empty_completion")
    headers = list(re.finditer(r"^[ \t]*Assessment\b", text, re.IGNORECASE | re.MULTILINE))
    if len(headers) != 1:
        return AssessmentSpan("missing_assessment" if not headers else "duplicate_assessment")
    header = headers[0]
    field = re.match(r"[ \t]*Assessment[ \t]*:[ \t]*(?P<label>Normal|Abnormal)[ \t]*(?=\r?\n|$)",
                     text[header.start():], re.IGNORECASE)
    if field is None:
        return AssessmentSpan("malformed_assessment")
    reason = _structure_reason(text, header.start())
    if reason:
        return AssessmentSpan(reason)
    closes = list(re.finditer(r"</answer\s*>", text, re.IGNORECASE))
    start, end = (header.start() + field.start("label"), header.start() + field.end("label"))
    if len(closes) != 1 or closes[0].start() < end:
        return AssessmentSpan("unclosed_answer")
    # Prefix decoding, unlike per-token decoding, handles byte-level tokenizers.
    boundaries = [(0, 0)]
    for count in range(1, len(ids) + 1):
        prefix = _decode(tokenizer, ids[:count])
        if text.startswith(prefix):
            boundaries.append((count, len(prefix)))
    left = [(n, pos) for n, pos in boundaries if pos <= start]
    right = [(n, pos) for n, pos in boundaries if pos >= end]
    if not left or not right:
        return AssessmentSpan("class_boundary_not_token_aligned")
    token_start, char_start = max(left, key=lambda pair: (pair[1], pair[0]))
    token_end, char_end = min(right, key=lambda pair: (pair[1], pair[0]))
    before, after = text[char_start:start], text[end:char_end]
    if any(character not in " \t" for character in before + after):
        return AssessmentSpan("class_token_crosses_other_field_content")
    if token_end <= token_start:
        return AssessmentSpan("empty_class_span")
    return AssessmentSpan("ok", token_start, token_end, field.group("label"), text[char_start:char_end])


def decompose_batch_contributions(advantages, audits, batch_audit, weights):
    """Decompose existing final advantages using their unchanged common divisor.

    c[i,k] = (w[k]*z[i,k] - mean_batch(w[k]*z[:,k])) / (s_batch + eps).
    The component sum equals the existing scalar A to floating-point tolerance.
    When the total batch standard deviation is exactly zero, the original
    normalizer returns zero. All decomposed credits must also be zero, even if
    nonzero components canceled one another before normalization.
    """
    if not batch_audit.get("applied") or any(audit.get("arm") != "separate_norm" for audit in audits):
        raise ValueError("Assessment localization credit requires separate_norm")
    if len(advantages) != len(audits) or set(weights) != set(COMPONENTS):
        raise ValueError("Mismatched advantages, normalization audits, or weights")
    count = sum(map(len, advantages))
    if count != batch_audit["responses"] or count == 0:
        raise ValueError("Response count mismatch")
    weighted = []
    for group, audit in zip(advantages, audits):
        if any(len(audit["component_normalized"][name]) != len(group) for name in COMPONENTS):
            raise ValueError("Component normalization count mismatch")
        weighted.append([{name: weights[name] * audit["component_normalized"][name][index]
                          for name in COMPONENTS} for index in range(len(group))])
    means = {name: sum(item[name] for group in weighted for item in group) / count for name in COMPONENTS}
    deviation, epsilon = batch_audit["intermediate_std"], batch_audit["epsilon"]
    denominator = deviation + epsilon
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("Invalid existing normalization denominator")
    result = [[{name: (item[name] - means[name]) / denominator if deviation else 0.0
                for name in COMPONENTS} for item in group] for group in weighted]
    errors = [abs(sum(item.values()) - advantage)
              for group, original in zip(result, advantages) for item, advantage in zip(group, original)]
    maximum_error = max(errors)
    if not all(math.isfinite(error) and error <= 1e-10 for error in errors):
        raise AssertionError(f"Component-credit conservation failed: {maximum_error}")
    return result, dict(component_batch_means=means, common_denominator=denominator,
                        total_zero_variance=deviation == 0.0,
                        maximum_conservation_error=maximum_error)


def credit_loss_arguments(current, tokenizer, ids, terminated, advantage, contributions, enabled):
    """Return the original scalar or an aligned per-token advantage for GRPO.

    The returned tensor goes into the existing clipped surrogate. The caller
    leaves the KL term, sequence mean, and batch response divisor untouched.
    Invalid spans retain original RL and are logged, never silently dropped.
    """
    if not enabled:
        return advantage, dict(enabled=False, reason="disabled", modified_tokens=0)
    if current.ndim != 1 or len(ids) != current.numel():
        raise ValueError("Expected one current log probability per sampled token")
    if set(contributions) != set(COMPONENTS):
        raise ValueError("All component contributions required")
    if not math.isclose(sum(contributions.values()), advantage, abs_tol=1e-10, rel_tol=1e-10):
        raise AssertionError("Response contribution conservation failed")
    span = build_assessment_span(tokenizer, ids, terminated)
    audit = dict(enabled=True, reason=span.reason, modified_tokens=0, original_advantage=advantage)
    if not span.valid:
        return advantage, audit
    localization = contributions["object_iou"] + contributions["situation_iou"]
    retained = advantage - localization
    values = current.new_full(current.shape, advantage)
    values[span.token_start:span.token_end] = retained
    audit.update(token_start=span.token_start, token_end=span.token_end, label=span.label,
                 token_text=span.token_text, modified_tokens=span.token_end-span.token_start,
                 removed_localization_credit=localization, class_advantage=retained,
                 component_contributions=dict(contributions))
    return values, audit
