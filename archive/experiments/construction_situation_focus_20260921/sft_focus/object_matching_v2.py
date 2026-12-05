"""Versioned parsing and ontology-aware name+IoU matching for construction objects."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
BOX_BODY = rf"(?P<x1>{NUMBER})\s*,\s*(?P<y1>{NUMBER})\s*,\s*(?P<x2>{NUMBER})\s*,\s*(?P<y2>{NUMBER})"
ANY_BOX = re.compile(rf"\[\s*{NUMBER}\s*,\s*{NUMBER}\s*,\s*{NUMBER}\s*,\s*{NUMBER}\s*\]")
BRACKETED_ENTRY = re.compile(
    rf"\[(?P<name>[^\[\]\r\n]+?)\]\s+at\s+\[\s*{BOX_BODY}\s*\]", re.I
)
NATURAL_ENTRY = re.compile(
    rf"(?:^|[\n.;])\s*(?:[-*•]\s*)?(?:(?:The|An|A)\s+)?"
    rf"(?P<name>[A-Za-z0-9][A-Za-z0-9 _/'()\-]{{0,119}}?)\s+at\s+"
    rf"\[\s*{BOX_BODY}\s*\]",
    re.I | re.M,
)
FOLLOWING_BOX = re.compile(rf"\s*(?:,|and)\s*\[\s*{BOX_BODY}\s*\]", re.I)


def _text_key(text):
    """Normalize harmless typography without guessing object semantics."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = text.replace("’", "'").replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return " ".join(text.split())


def _plural_forms(alias):
    """Generate only regular English plural variants for an audited alias."""
    words = alias.split()
    if not words:
        return set()
    last = words[-1]
    if last.endswith(("s", "x", "z", "ch", "sh")):
        plural = last + "es"
    elif len(last) > 1 and last.endswith("y") and last[-2] not in "aeiou":
        plural = last[:-1] + "ies"
    else:
        plural = last + "s"
    return {" ".join(words[:-1] + [plural])}


class ObjectOntology:
    """Resolve free noun phrases to a frozen concept graph and score directionality."""

    def __init__(self, payload):
        """Validate aliases and parent links so ambiguous mappings fail loudly."""
        self.payload = payload
        self.concepts = payload["concepts"]
        self.modifiers = set(payload.get("safe_leading_modifiers", []))
        self.markers = sorted(payload.get("relation_clause_markers", []), key=len, reverse=True)
        self.alias_to_concept = {}
        for concept, spec in self.concepts.items():
            if spec.get("parent") and spec["parent"] not in self.concepts:
                raise ValueError(f"Unknown parent for {concept}: {spec['parent']}")
            aliases = {_text_key(concept), *(_text_key(value) for value in spec.get("aliases", []))}
            aliases |= {plural for alias in list(aliases) for plural in _plural_forms(alias)}
            for alias in aliases:
                previous = self.alias_to_concept.get(alias)
                if previous and previous != concept:
                    raise ValueError(f"Ambiguous ontology alias {alias!r}: {previous}, {concept}")
                self.alias_to_concept[alias] = concept
        for concept in self.concepts:
            self._ancestors(concept)

    @classmethod
    def load(cls, path):
        """Load the versioned JSON ontology used by one evaluation run."""
        return cls(json.loads(Path(path).read_text()))

    def _ancestors(self, concept):
        """Return ancestors while rejecting cycles in the concept hierarchy."""
        result, seen = [], {concept}
        parent = self.concepts[concept].get("parent")
        while parent:
            if parent in seen:
                raise ValueError(f"Cycle in object ontology at {parent}")
            seen.add(parent)
            result.append(parent)
            parent = self.concepts[parent].get("parent")
        return result

    def resolve(self, phrase):
        """Resolve exact aliases first, then remove only approved syntax and modifiers."""
        normalized = _text_key(phrase)
        candidates = [(normalized, "exact_or_spelling")]
        stripped = re.sub(r"^(?:a|an|the|one|two|three|pair of|set of)\s+", "", normalized)
        if stripped != normalized:
            candidates.append((stripped, "article_or_count_removed"))
        for base, _ in list(candidates):
            for marker in self.markers:
                token = f" {marker} "
                if token in base:
                    candidates.append((base.split(token, 1)[0], "relation_clause_removed"))
                    break
        for base, _ in list(candidates):
            words = base.split()
            while words and words[0] in self.modifiers:
                words = words[1:]
                if words:
                    candidates.append((" ".join(words), "leading_modifier_removed"))
        seen = set()
        for candidate, method in candidates:
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            concept = self.alias_to_concept.get(candidate)
            if concept:
                return {
                    "raw": phrase,
                    "normalized": normalized,
                    "resolved_phrase": candidate,
                    "concept": concept,
                    "method": method,
                    "known": True,
                }
        return {
            "raw": phrase,
            "normalized": normalized,
            "resolved_phrase": None,
            "concept": None,
            "method": "unresolved",
            "known": False,
        }

    def semantic_score(self, prediction_concept, truth_concept):
        """Score same/specific as 1, a too-general prediction as 0.5, others as 0."""
        if not prediction_concept or not truth_concept:
            return 0.0, "unresolved"
        if prediction_concept == truth_concept:
            return 1.0, "same_concept"
        if truth_concept in self._ancestors(prediction_concept):
            return 1.0, "prediction_more_specific"
        if prediction_concept in self._ancestors(truth_concept):
            return 0.5, "prediction_more_general"
        return 0.0, "siblings_part_whole_or_unrelated"


def _valid_box(box, width, height):
    """Check finite xyxy geometry without silently clipping a prediction."""
    return (
        len(box) == 4
        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in box)
        and 0 <= box[0] < box[2] <= width
        and 0 <= box[1] < box[3] <= height
    )


def box_iou(first, second):
    """Compute intersection over union for two validated xyxy boxes."""
    intersection = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )
    union = (
        (first[2] - first[0]) * (first[3] - first[1])
        + (second[2] - second[0]) * (second[3] - second[1])
        - intersection
    )
    return intersection / union if union else 0.0


def _box_from_match(match):
    """Read a regex bbox through named groups shared by all supported syntaxes."""
    return [float(match.group(key)) for key in ("x1", "y1", "x2", "y2")]


def parse_objects_v2(text, width, height, coordinate_mode="normalized_1000"):
    """Parse explicit noun-phrase-at-box entries and convert normalized boxes to pixels."""
    if coordinate_mode not in {"normalized_1000", "original_pixels"}:
        raise ValueError("Unsupported coordinate mode")
    if not isinstance(text, str):
        raise ValueError("Candidate answer must be text")
    entries = []
    spans = []
    warning_counts = Counter()
    matches = [(value, "bracketed_name") for value in BRACKETED_ENTRY.finditer(text)]
    matches += [(value, "natural_noun_phrase") for value in NATURAL_ENTRY.finditer(text)]
    matches.sort(key=lambda item: item[0].start())
    accepted_spans = []
    for match, syntax in matches:
        if any(start <= match.start() < end for start, end in accepted_spans):
            continue
        name = " ".join(match.group("name").split())
        found = [(match.span(), _box_from_match(match))]
        if syntax == "natural_noun_phrase":
            position = match.end()
            while True:
                follower = FOLLOWING_BOX.match(text, position)
                if not follower:
                    break
                found.append((follower.span(), _box_from_match(follower)))
                position = follower.end()
        accepted_spans.append((match.start(), found[-1][0][1]))
        for span, coordinates in found:
            if coordinate_mode == "normalized_1000":
                if not _valid_box(coordinates, 1000, 1000):
                    warning_counts["invalid_normalized_1000_bbox"] += 1
                    continue
                coordinates = [
                    coordinates[0] * width / 1000,
                    coordinates[1] * height / 1000,
                    coordinates[2] * width / 1000,
                    coordinates[3] * height / 1000,
                ]
            if not _valid_box(coordinates, width, height):
                warning_counts["invalid_original_pixel_bbox"] += 1
                continue
            entries.append({"name": name, "bbox_2d": coordinates, "syntax": syntax})
            spans.append(span)
    numeric_boxes = list(ANY_BOX.finditer(text))
    orphan_count = sum(
        not any(start <= box.start() and box.end() <= end for start, end in spans)
        for box in numeric_boxes
    )
    if orphan_count:
        warning_counts["unpaired_numeric_box"] += orphan_count
    if not entries:
        warning_counts["no_supported_object_entries"] += 1
    warnings = [{"code": key, "count": warning_counts[key]} for key in sorted(warning_counts)]
    return {
        "objects": entries,
        "warnings": warnings,
        "object_entries_found": len(entries),
        "numeric_boxes_found": len(numeric_boxes),
    }


def resolve_and_deduplicate(objects, ontology):
    """Attach ontology concepts and remove exact repeated concept-box predictions."""
    result, seen = [], set()
    duplicate_count = 0
    for value in objects:
        resolution = ontology.resolve(value["name"])
        identity_name = resolution["concept"] or resolution["normalized"]
        key = (identity_name, *(round(float(item), 4) for item in value["bbox_2d"]))
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        result.append({**value, "name_resolution": resolution})
    return result, duplicate_count


def _maximum_weight_assignment(predictions, truths, threshold, ontology, policy):
    """Use deterministic min-cost flow for one-to-one, maximum-weight matching."""
    prediction_count, truth_count = len(predictions), len(truths)
    source = 0
    prediction_offset = 1
    truth_offset = prediction_offset + prediction_count
    sink = truth_offset + truth_count
    graph = [[] for _ in range(sink + 1)]

    def add_edge(start, end, capacity, cost, metadata=None):
        """Add paired residual edges; metadata is kept only on forward match edges."""
        graph[start].append([end, len(graph[end]), capacity, cost, metadata])
        graph[end].append([start, len(graph[start]) - 1, 0, -cost, None])

    for index in range(prediction_count):
        add_edge(source, prediction_offset + index, 1, 0)
    for index in range(truth_count):
        add_edge(truth_offset + index, sink, 1, 0)
    max_pairs = min(prediction_count, truth_count)
    semantic_base = (max_pairs + 1) * 1001
    for pred_index, prediction in enumerate(predictions):
        for truth_index, truth in enumerate(truths):
            overlap = box_iou(prediction["bbox_2d"], truth["bbox_2d"])
            if overlap < threshold:
                continue
            if policy == "geometry_only":
                semantic, relationship = 1.0, "name_ignored"
            elif policy == "legacy_exact":
                semantic = float(_text_key(prediction["name"]) == _text_key(truth["name"]))
                relationship = "legacy_exact" if semantic else "different_string"
            else:
                semantic, relationship = ontology.semantic_score(
                    prediction["name_resolution"]["concept"], truth["name_resolution"]["concept"]
                )
                if policy == "canonical" and semantic < 1.0:
                    semantic = 0.0
            if semantic <= 0:
                continue
            semantic_units = int(round(semantic * 2))
            utility = semantic_units * semantic_base + int(round(overlap * 1000))
            metadata = {
                "prediction_index": pred_index,
                "truth_index": truth_index,
                "name_score": semantic,
                "relationship": relationship,
                "iou": overlap,
            }
            add_edge(prediction_offset + pred_index, truth_offset + truth_index, 1, -utility, metadata)

    while True:
        distances = [math.inf] * len(graph)
        previous = [None] * len(graph)
        distances[source] = 0
        for _ in range(len(graph) - 1):
            changed = False
            for node, edges in enumerate(graph):
                if distances[node] == math.inf:
                    continue
                for edge_index, edge in enumerate(edges):
                    target, _, capacity, cost, _ = edge
                    candidate = distances[node] + cost
                    if capacity and candidate < distances[target]:
                        distances[target] = candidate
                        previous[target] = (node, edge_index)
                        changed = True
            if not changed:
                break
        if previous[sink] is None or distances[sink] >= 0:
            break
        node = sink
        while node != source:
            parent, edge_index = previous[node]
            edge = graph[parent][edge_index]
            edge[2] -= 1
            graph[node][edge[1]][2] += 1
            node = parent

    pairs = []
    for pred_index in range(prediction_count):
        node = prediction_offset + pred_index
        for edge in graph[node]:
            target, _, capacity, _, metadata = edge
            if metadata is not None and truth_offset <= target < sink and capacity == 0:
                pairs.append(metadata)
    pairs.sort(key=lambda value: (value["truth_index"], value["prediction_index"]))
    matched_predictions = {value["prediction_index"] for value in pairs}
    matched_truths = {value["truth_index"] for value in pairs}
    return {
        "matched_pairs": pairs,
        "matched": len(pairs),
        "weighted_credit": sum(value["name_score"] for value in pairs),
        "full_matches": sum(value["name_score"] == 1.0 for value in pairs),
        "partial_matches": sum(value["name_score"] == 0.5 for value in pairs),
        "unmatched_prediction_indices": [i for i in range(prediction_count) if i not in matched_predictions],
        "unmatched_truth_indices": [i for i in range(truth_count) if i not in matched_truths],
    }


def match_objects(predictions, truths, threshold, ontology, policy):
    """Match one-to-one using legacy, canonical, hierarchical, or name-agnostic policy."""
    if policy not in {"legacy_exact", "canonical", "hierarchical", "geometry_only"}:
        raise ValueError(f"Unknown matching policy: {policy}")
    return _maximum_weight_assignment(predictions, truths, threshold, ontology, policy)
