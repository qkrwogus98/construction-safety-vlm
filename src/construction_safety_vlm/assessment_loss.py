"""Step 4: supervise the assessment while retaining the sampled evidence prefix.

Planning uses only the standard library. It never supplies a ground-truth box or
Situation to the model. The loss helpers import torch only when called.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class CEPlan:
    """A rebuilt completion and the exact token interval receiving class CE.

    ``prefix_length`` excludes the original image/question prompt. Therefore a
    backend returning one selected log probability per completion token can use
    ``[prefix_length:prefix_length + target_length]`` directly. Invalid plans
    contain no completion and must never cause a model forward.
    """

    completion_ids: tuple[int, ...] = ()
    prefix_length: int = 0
    target_length: int = 0
    reason: str = "uninitialized"
    prefix_text: str = ""
    target_text: str = ""
    target_class: str = ""
    source_class: str = ""

    @property
    def valid(self) -> bool:
        """Report whether the plan can be passed to the CE forward."""
        return self.reason == "ok"


def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    """Decode without dropping special tokens or rewriting whitespace."""
    return tokenizer.decode(
        list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def _canonical_class(value: Any) -> str | None:
    """Accept only the two documented labels; never use substring matching."""
    if not isinstance(value, str):
        return None
    return {"normal": "Normal", "abnormal": "Abnormal"}.get(value.strip().lower())


def _structure_reason(text: str, assessment_start: int) -> str | None:
    """Require completed generated focus/grounding before the open answer block.

    This checks field boundaries only. It does not assert that predicted boxes,
    object names, or their relationship to the image are correct.
    """
    patterns = {
        "focus_open": r"<focus\s*>",
        "focus_close": r"</focus\s*>",
        "grounding_open": r"<grounding\s*>",
        "grounding_close": r"</grounding\s*>",
        "answer_open": r"<answer\s*>",
        "answer_close": r"</answer\s*>",
    }
    matches = {
        name: list(re.finditer(pattern, text, flags=re.IGNORECASE))
        for name, pattern in patterns.items()
    }
    for name in ("focus_open", "focus_close", "grounding_open", "grounding_close", "answer_open"):
        if len(matches[name]) != 1:
            return "invalid_structure_" + name
    if len(matches["answer_close"]) > 1:
        return "invalid_structure_answer_close"
    ordered = [matches[name][0] for name in (
        "focus_open", "focus_close", "grounding_open", "grounding_close", "answer_open"
    )]
    if any(left.end() > right.start() for left, right in zip(ordered, ordered[1:])):
        return "invalid_structure_order"
    if ordered[-1].end() > assessment_start:
        return "assessment_outside_answer"
    if matches["answer_close"] and matches["answer_close"][0].start() < assessment_start:
        return "assessment_outside_answer"
    return None


def _token_boundary(tokenizer: Any, ids: tuple[int, ...], prefix_text: str) -> int | None:
    """Find an exact sampled-token boundary, never re-tokenizing the prefix.

    Searching decoded prefixes also handles tokenizers whose individual byte
    tokens do not decode correctly in isolation. Responses here are short; the
    conservative search is CPU-only and its duration can be logged by the caller.
    """
    for count in range(len(ids), 0, -1):
        if _decode(tokenizer, ids[:count]) == prefix_text:
            return count
    return None


def build_assessment_ce_plan(
    tokenizer: Any, generated_ids: Sequence[int], assessment: Any
) -> CEPlan:
    """Replace the generated Assessment and all future text with the true class.

    The original IDs through ``Assessment:`` are kept byte-for-byte. The target
    contains the original horizontal separator plus ``Normal`` or ``Abnormal``.
    Encoding the target separately avoids re-tokenizing generated object/focus
    text; an exact decoded-concatenation check verifies the resulting suffix.
    If a token straddles the colon and the old class, the example is skipped.

    A complete class followed by a newline or response end is sufficient even
    when later fields are truncated. An incomplete/ambiguous class, duplicate
    Assessment, or malformed surrounding block is explicitly rejected.
    """
    target_class = _canonical_class(assessment)
    if target_class is None:
        return CEPlan(reason="invalid_ground_truth_assessment")
    try:
        ids = tuple(int(token) for token in generated_ids)
    except (TypeError, ValueError, OverflowError):
        return CEPlan(reason="invalid_generated_ids", target_class=target_class)
    if not ids:
        return CEPlan(reason="empty_completion", target_class=target_class)
    try:
        text = _decode(tokenizer, ids)
    except (TypeError, ValueError, OverflowError, KeyError):
        return CEPlan(reason="decode_failed", target_class=target_class)

    headers = list(re.finditer(r"^[ \t]*Assessment\b", text, flags=re.IGNORECASE | re.MULTILINE))
    if len(headers) != 1:
        reason = "missing_assessment" if not headers else "duplicate_assessment"
        return CEPlan(reason=reason, target_class=target_class)
    header = headers[0]
    field = re.match(
        r"[ \t]*Assessment[ \t]*:(?P<space>[ \t]*)(?P<label>Normal|Abnormal)[ \t]*(?=\r?\n|$)",
        text[header.start():], flags=re.IGNORECASE,
    )
    if field is None:
        return CEPlan(reason="malformed_assessment", target_class=target_class)
    structure_reason = _structure_reason(text, header.start())
    if structure_reason is not None:
        return CEPlan(reason=structure_reason, target_class=target_class)

    # Interview checkpoint: keep generated evidence, change only the supervised class.
    # The separator belongs to the supervised suffix, not to preserved IDs.
    marker_end = header.start() + field.start("space")
    prefix_text = text[:marker_end]
    prefix_length = _token_boundary(tokenizer, ids, prefix_text)
    source_class = _canonical_class(field.group("label")) or ""
    if prefix_length is None:
        return CEPlan(reason="marker_boundary_not_token_aligned", target_class=target_class,
                      source_class=source_class)
    target_text = field.group("space") + target_class
    try:
        target_ids = tuple(int(token) for token in tokenizer.encode(target_text, add_special_tokens=False))
    except (TypeError, ValueError, OverflowError, KeyError):
        return CEPlan(reason="target_encoding_failed", target_class=target_class,
                      source_class=source_class)
    if not target_ids:
        return CEPlan(reason="empty_target_encoding", target_class=target_class,
                      source_class=source_class)
    rebuilt = ids[:prefix_length] + target_ids
    if _decode(tokenizer, rebuilt) != prefix_text + target_text:
        return CEPlan(reason="target_roundtrip_mismatch", target_class=target_class,
                      source_class=source_class)
    return CEPlan(
        completion_ids=rebuilt, prefix_length=prefix_length,
        target_length=len(target_ids), reason="ok", prefix_text=prefix_text,
        target_text=target_text, target_class=target_class, source_class=source_class,
    )


def assessment_nll(response_log_probs: Any, plan: CEPlan) -> Any:
    """Sum target-token NLL from a normal, gradient-carrying rebuilt forward.

    The caller must compute these probabilities on ``plan.completion_ids``;
    probabilities of the original sampled class are not interchangeable. Only
    the target positions enter this scalar, but gradients may flow through the
    model's computation of the preserved prefix. This is not a two-class softmax.
    """
    import torch

    if not plan.valid or plan.target_length <= 0:
        raise ValueError("CE requires a valid, nonempty target plan")
    if response_log_probs.ndim != 1 or response_log_probs.numel() != len(plan.completion_ids):
        raise ValueError("Expected one log probability per rebuilt completion token")
    target = response_log_probs[plan.prefix_length:plan.prefix_length + plan.target_length]
    if not bool(torch.isfinite(target).all()):
        raise FloatingPointError("Nonfinite Assessment target log probabilities")
    return -target.float().sum()


def mean_image_nll(valid_prefix_losses: Iterable[Any]) -> Any | None:
    """Average valid prefix losses for one image; return None for no CE coverage.

    The caller chooses and records the optimizer-batch image denominator. In
    particular, do not divide this image mean by G again. Skipping an image with
    no valid prefix must not suppress its existing GRPO loss.
    """
    losses = list(valid_prefix_losses)
    if not losses:
        return None
    import torch

    if any(loss.ndim != 0 for loss in losses):
        raise ValueError("Each prefix NLL must be a scalar")
    return torch.stack(losses).mean()


def summarize_plans(plans: Iterable[CEPlan]) -> dict[str, Any]:
    """Produce JSON-safe coverage and rejection counts for the caller's logs."""
    values = list(plans)
    valid = [plan for plan in values if plan.valid]
    return {
        "prefixes_total": len(values),
        "prefixes_valid": len(valid),
        "prefixes_invalid": len(values) - len(valid),
        "reason_counts": dict(sorted(Counter(plan.reason for plan in values).items())),
        "target_tokens_total": sum(plan.target_length for plan in valid),
        "target_tokens_mean": (sum(plan.target_length for plan in valid) / len(valid)) if valid else None,
        "corrected_prefixes": sum(plan.source_class != plan.target_class for plan in valid),
    }


def ce_enabled(alpha: float) -> bool:
    """Validate alpha and let callers bypass all CE work exactly when it is zero."""
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Assessment CE alpha must be a finite nonnegative number")
    return alpha > 0
