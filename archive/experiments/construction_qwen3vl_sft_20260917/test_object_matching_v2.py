"""Regression tests for construction object parsing and ontology-aware matching."""
from pathlib import Path

import pytest

from object_matching_v2 import ObjectOntology, match_objects, parse_objects_v2, resolve_and_deduplicate

ONTOLOGY = Path(__file__).parent / "object_ontology_v2.json"


def ontology():
    """Load the exact versioned ontology shipped with the evaluator."""
    return ObjectOntology.load(ONTOLOGY)


def test_parser_handles_natural_attributes_and_repeated_boxes():
    """Parse noun phrases and two coordinates tied to one plural noun phrase."""
    text = (
        "<grounding>\n"
        "An A-frame extension ladder at [100, 100, 300, 800] is unstable.\n"
        "A pair of ladder stabilizer bases at [90, 750, 180, 900] and [280, 750, 370, 900] are visible.\n"
        "</grounding>"
    )
    parsed = parse_objects_v2(text, 2000, 1000)
    assert len(parsed["objects"]) == 3
    assert parsed["objects"][0]["bbox_2d"] == [200, 100, 600, 800]
    assert parsed["objects"][1]["name"].lower().endswith("ladder stabilizer bases")


def test_attribute_and_synonym_canonicalization_is_conservative():
    """Accept harmless modifiers but keep a ladder base distinct from a shoring plate."""
    graph = ontology()
    assert graph.resolve("red construction worker with a vest")["concept"] == "worker"
    assert graph.resolve("A-frame extension ladder")["concept"] == "ladder"
    assert graph.resolve("toolbox")["concept"] == "tool box"
    assert graph.resolve("ladder stabilizer base")["concept"] is None


def test_hierarchy_is_directional_and_siblings_do_not_match():
    """Specific predictions may satisfy coarse GT; coarse predictions earn partial credit."""
    graph = ontology()
    assert graph.semantic_score("signal person", "worker") == (1.0, "prediction_more_specific")
    assert graph.semantic_score("worker", "signal person") == (0.5, "prediction_more_general")
    assert graph.semantic_score("dump truck", "concrete pump truck")[0] == 0
    assert graph.semantic_score("opening", "opening cover")[0] == 0


def test_one_to_one_matching_prevents_duplicate_credit():
    """Two repeated predictions cannot both claim one annotated object."""
    graph = ontology()
    parsed = [
        {"name": "construction worker", "bbox_2d": [0, 0, 100, 100], "syntax": "test"},
        {"name": "person", "bbox_2d": [0, 0, 100, 100], "syntax": "test"},
    ]
    predictions, duplicates = resolve_and_deduplicate(parsed, graph)
    truths = [{
        "name": "worker",
        "bbox_2d": [0, 0, 100, 100],
        "name_resolution": graph.resolve("worker"),
    }]
    result = match_objects(predictions, truths, 0.5, graph, "canonical")
    assert result["matched"] == 1
    assert result["weighted_credit"] == 1
    assert duplicates == 1


def test_generic_parent_is_partial_only_and_geometry_remains_diagnostic():
    """A generic truck cannot receive full credit for a specific mixer truck."""
    graph = ontology()
    parsed = [{"name": "truck", "bbox_2d": [0, 0, 100, 100], "syntax": "test"}]
    predictions, _ = resolve_and_deduplicate(parsed, graph)
    truths = [{
        "name": "concrete mixer truck",
        "bbox_2d": [0, 0, 100, 100],
        "name_resolution": graph.resolve("concrete mixer truck"),
    }]
    assert match_objects(predictions, truths, 0.5, graph, "canonical")["matched"] == 0
    hierarchy = match_objects(predictions, truths, 0.5, graph, "hierarchical")
    assert hierarchy["matched"] == 1 and hierarchy["weighted_credit"] == pytest.approx(0.5)
    assert match_objects(predictions, truths, 0.5, graph, "geometry_only")["matched"] == 1
