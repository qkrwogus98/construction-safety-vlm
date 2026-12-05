"""Adapter around the frozen v5 ontology and one-to-one matching implementation."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    """Return the SHA-256 digest used to identify reused evaluation code."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FrozenV5Matcher:
    """Reuse the exact ontology and matching logic used for v5 checkpoint metrics."""

    REQUIRED_FILES = (
        "object_matching_v2.py",
        "object_ontology_v2.json",
        "situation_prompt_v5.py",
        "situation_prompt_v4.py",
    )

    def __init__(self, legacy_eval_dir: Path):
        """Load the frozen matcher only after validating all source files exist."""
        self.directory = legacy_eval_dir.resolve()
        missing = [name for name in self.REQUIRED_FILES if not (self.directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Frozen v5 matcher files are missing: {missing}")
        directory_text = str(self.directory)
        if directory_text not in sys.path:
            sys.path.insert(0, directory_text)
        from object_matching_v2 import (  # type: ignore[import-not-found]
            ObjectOntology,
            match_objects,
            parse_objects_v2,
            resolve_and_deduplicate,
        )
        from situation_prompt_v5 import scoring_text  # type: ignore[import-not-found]

        self._match_objects = match_objects
        self._parse_objects = parse_objects_v2
        self._resolve_and_deduplicate = resolve_and_deduplicate
        self._scoring_text = scoring_text
        self.ontology = ObjectOntology.load(self.directory / "object_ontology_v2.json")

    def identity(self) -> dict[str, str]:
        """Record the exact external code and ontology versions used by a run."""
        return {name: sha256(self.directory / name) for name in self.REQUIRED_FILES}

    def canonical_type(self, name: str) -> str:
        """Map a reviewed synonym to its concept and preserve unknown text safely."""
        resolution = self.ontology.resolve(name)
        return resolution["concept"] or resolution["normalized"]

    def score(
        self,
        answer: str,
        source_row: dict[str, Any],
        threshold: float,
    ) -> dict[str, Any]:
        """Recompute canonical one-to-one name+IoU matching from raw response text."""
        text = self._scoring_text(answer)
        parsed = self._parse_objects(
            text,
            source_row["width"],
            source_row["height"],
            "normalized_1000",
        )
        predicted, duplicates_removed = self._resolve_and_deduplicate(
            parsed["objects"], self.ontology
        )
        truths = []
        for value in source_row.get("objects", []):
            resolution = self.ontology.resolve(value["name"])
            if not resolution["known"]:
                raise ValueError(f"GT type absent from frozen ontology: {value['name']}")
            truths.append(
                {
                    "name": value["name"],
                    "bbox_2d": value["bbox_xyxy_px"],
                    "name_resolution": resolution,
                }
            )
        matching = self._match_objects(predicted, truths, threshold, self.ontology, "canonical")
        return {
            "parsed": {**parsed, "objects": predicted, "duplicates_removed": duplicates_removed},
            "truth": truths,
            "matching": matching,
        }
