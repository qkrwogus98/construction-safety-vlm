"""Verifiable status and canonical-name/continuous-IoU rewards; no text judge."""
from __future__ import annotations

import math
import re

from .object_matching_v2 import (
    box_iou, parse_objects_v2, resolve_and_deduplicate,
)


def maximum_weight_pairs(weights):
    """Find a deterministic maximum-weight partial matching, allowing unmatched boxes.

    Successive shortest augmenting paths support reassignment; greedy IoU matching
    is incorrect when two predictions compete for the same annotated object.
    """
    if not weights:
        return []
    rows, cols = len(weights), len(weights[0])
    if any(len(row) != cols for row in weights):
        raise ValueError("Nonrectangular matching matrix")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for row in weights for v in row):
        raise ValueError("Matching weights must be finite in [0,1]")
    sink = rows + cols + 1
    graph = [[] for _ in range(sink + 1)]

    def edge(a, b, cost, pair=None):
        """Add a unit-capacity edge and its cancellation edge."""
        graph[a].append([b, len(graph[b]), 1, cost, pair])
        graph[b].append([a, len(graph[a]) - 1, 0, -cost, None])

    for i in range(rows):
        edge(0, 1 + i, 0)
        for j in range(cols):
            if weights[i][j] > 0:
                edge(1 + i, 1 + rows + j, -weights[i][j], (i, j))
    for j in range(cols):
        edge(1 + rows + j, sink, 0)
    while True:
        distance, previous = [math.inf] * len(graph), [None] * len(graph)
        distance[0] = 0
        for _ in range(len(graph) - 1):
            changed = False
            for a, edges in enumerate(graph):
                for k, (b, _, capacity, cost, _) in enumerate(edges):
                    if capacity and distance[a] + cost < distance[b] - 1e-12:
                        distance[b], previous[b] = distance[a] + cost, (a, k)
                        changed = True
            if not changed:
                break
        if previous[sink] is None or distance[sink] >= -1e-12:
            break
        node = sink
        while node:
            a, k = previous[node]
            target, rev, _, _, _ = graph[a][k]
            graph[a][k][2] -= 1
            graph[target][rev][2] += 1
            node = a
    return sorted(pair for edges in graph for _, _, cap, _, pair in edges
                  if pair is not None and cap == 0)


def assessment(text):
    """Read one Assessment line in the answer block, rejecting contradictory repeats."""
    blocks = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    if len(blocks) != 1:
        return None
    statuses = re.findall(r"(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$", blocks[0])
    return statuses[0].lower() if len(statuses) == 1 else None


def score_response(text, row, ontology):
    """Score original-pixel GT against normalized-1000 predictions without GT leakage.

    Grounding rewards only the existing grounding block. Unknown prediction names
    get no matching credit; unknown or malformed GT fails preflight instead of
    silently punishing the model. No unmatched-prediction precision penalty is used.
    """
    if row.get("coordinate_space") != "normalized_1000_xyxy":
        raise ValueError("Expected normalized-1000 answer contract")
    if row.get("object_coordinate_space") != "original_pixels_xyxy":
        raise ValueError("Expected original-pixel annotation boxes")
    if row.get("assessment") not in {"normal", "abnormal"}:
        raise ValueError("Missing explicit state target")
    width, height = row["width"], row["height"]
    truth = []
    for obj in row["objects"]:
        name = ontology.resolve(obj["name"])
        box = obj["bbox_xyxy_px"]
        if not name["known"]:
            raise ValueError(f"Unknown GT name: {obj['name']}")
        if (len(box) != 4 or not all(math.isfinite(v) for v in box)
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            raise ValueError("Invalid GT pixel box")
        truth.append((name["concept"], box))
    blocks = re.findall(r"<grounding>(.*?)</grounding>", text, re.S)
    parsed = parse_objects_v2(blocks[0] if len(blocks) == 1 else "", width, height,
                             "normalized_1000")
    predictions, duplicates = resolve_and_deduplicate(parsed["objects"], ontology)
    weights = []
    for pred in predictions:
        scores = []
        for concept, box in truth:
            # Match the frozen evaluation's canonical policy (including approved
            # more-specific concepts); do not introduce semantic embedding guesses.
            name_score, _ = ontology.semantic_score(pred["name_resolution"]["concept"], concept)
            scores.append(box_iou(pred["bbox_2d"], box) if name_score == 1 else 0.0)
        weights.append(scores)
    pairs = maximum_weight_pairs(weights)
    ground = sum(weights[i][j] for i, j in pairs) / len(truth) if truth else None
    predicted_state = assessment(text)
    state = float(predicted_state == row["assessment"])
    return dict(state=state, grounding=ground,
                total=state if ground is None else 0.5 * state + 0.5 * ground,
                predicted_state=predicted_state, gt_count=len(truth),
                prediction_count=len(predictions), duplicates=duplicates,
                unmatched_prediction_count=len(predictions) - len(pairs),
                unknown_name_count=sum(not p["name_resolution"]["known"] for p in predictions),
                pairs=[dict(prediction=i, truth=j, iou=weights[i][j]) for i, j in pairs],
                parsing_warnings=parsed["warnings"])


def group_advantages(rewards, epsilon=1e-4):
    """Normalize within one prompt's rollout group; equal rewards produce zero signal."""
    if len(rewards) < 2 or any(not math.isfinite(v) for v in rewards):
        raise ValueError("Need >=2 finite rewards")
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((v - mean) ** 2 for v in rewards) / (len(rewards) - 1))
    return [(v - mean) / (std + epsilon) for v in rewards], std
