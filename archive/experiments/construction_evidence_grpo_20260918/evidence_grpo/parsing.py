"""Strict but failure-tolerant parser for the v5 construction response."""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from .schemas import ParsedAnswer, PredictedObject


FULL_RESPONSE_RE = re.compile(
    r"\A\s*<grounding>\s*(?P<grounding>.*?)\s*</grounding>\s*"
    r"<answer>\s*(?P<answer>.*?)\s*</answer>\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
OBJECT_LINE_RE = re.compile(
    r"^\s*Object:\s*(?P<name>[^;\r\n]+?)\s*;\s*Box:\s*"
    r"\[\s*(?P<x1>[-+0-9.eE]+)\s*,\s*(?P<y1>[-+0-9.eE]+)\s*,\s*"
    r"(?P<x2>[-+0-9.eE]+)\s*,\s*(?P<y2>[-+0-9.eE]+)\s*\]\s*$",
    re.IGNORECASE,
)
FIELD_RE = {
    name: re.compile(rf"^\s*{re.escape(name)}:\s*(.*?)\s*$", re.IGNORECASE)
    for name in ("Assessment", "Situation", "Related objects")
}


def normalize_surface(value: str) -> str:
    """Normalize case and whitespace without inventing semantic synonyms."""
    return " ".join(value.strip().casefold().split())


def parse_assessment_anywhere(text: str) -> str | None:
    """Read one binary Assessment line even when the rest of the format fails."""
    matches = re.findall(
        r"(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$", text or ""
    )
    return matches[0].casefold() if len(matches) == 1 else None


def _valid_normalized_box(box: tuple[float, float, float, float]) -> bool:
    """Check finite, ordered coordinates in the declared 0--1000 frame."""
    return (
        all(math.isfinite(value) for value in box)
        and 0 <= box[0] < box[2] <= 1000
        and 0 <= box[1] < box[3] <= 1000
    )


def _parse_fields(answer_block: str, errors: list[str]) -> dict[str, str | None]:
    """Parse exactly one occurrence of every answer field."""
    fields: dict[str, str | None] = {}
    lines = [line for line in answer_block.splitlines() if line.strip()]
    consumed: set[int] = set()
    for field_name, pattern in FIELD_RE.items():
        matches = [(index, pattern.fullmatch(line)) for index, line in enumerate(lines)]
        matches = [(index, match) for index, match in matches if match is not None]
        if len(matches) != 1:
            errors.append(f"{field_name.casefold().replace(' ', '_')}_count_{len(matches)}")
            fields[field_name] = None
            continue
        index, match = matches[0]
        consumed.add(index)
        value = match.group(1).strip()
        if not value:
            errors.append(f"{field_name.casefold().replace(' ', '_')}_empty")
            fields[field_name] = None
        else:
            fields[field_name] = value
    if len(consumed) != len(lines):
        errors.append("unexpected_answer_line")
    return fields


def parse_v5_answer(text: str) -> ParsedAnswer:
    """Parse a v5 response while returning errors instead of raising on bad output."""
    errors: list[str] = []
    if not isinstance(text, str):
        return ParsedAnswer((), None, None, (), False, ("answer_not_text",))
    full = FULL_RESPONSE_RE.fullmatch(text)
    if full is None:
        return ParsedAnswer(
            (), parse_assessment_anywhere(text), None, (), False, ("block_structure_invalid",)
        )

    objects: list[PredictedObject] = []
    grounding_lines = [line for line in full.group("grounding").splitlines() if line.strip()]
    if not grounding_lines:
        errors.append("grounding_empty")
    for line in grounding_lines:
        match = OBJECT_LINE_RE.fullmatch(line)
        if match is None:
            errors.append("unsupported_grounding_line")
            continue
        try:
            box = tuple(float(match.group(key)) for key in ("x1", "y1", "x2", "y2"))
        except ValueError:
            errors.append("bbox_not_numeric")
            continue
        if not _valid_normalized_box(box):
            errors.append("bbox_out_of_contract")
            continue
        objects.append(PredictedObject(match.group("name").strip(), box))

    fields = _parse_fields(full.group("answer"), errors)
    assessment_raw = fields["Assessment"]
    assessment = normalize_surface(assessment_raw) if assessment_raw else None
    if assessment not in {"normal", "abnormal"}:
        errors.append("assessment_not_binary")
        assessment = None

    related_raw = fields["Related objects"]
    related = tuple(value.strip() for value in related_raw.split(",")) if related_raw else ()
    if any(not value for value in related):
        errors.append("related_type_empty")
    situation = fields["Situation"]
    return ParsedAnswer(tuple(objects), assessment, situation, related, not errors, tuple(errors))


def canonical_type_equality(
    parsed: ParsedAnswer,
    canonicalize: Callable[[str], str],
) -> tuple[bool, dict[str, object]]:
    """Check that Related objects equals unique grounding types after ontology mapping."""
    grounding_keys = [canonicalize(value.name) for value in parsed.objects]
    related_keys = [canonicalize(value) for value in parsed.related_types]
    related_unique = len(related_keys) == len(set(related_keys))
    equal = bool(grounding_keys and related_keys) and related_unique and (
        set(grounding_keys) == set(related_keys)
    )
    return equal, {
        "grounding_types": sorted(set(grounding_keys)),
        "related_types": related_keys,
        "related_types_unique": related_unique,
    }
