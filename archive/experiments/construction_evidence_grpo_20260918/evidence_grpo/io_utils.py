"""Deterministic file input, hashing, and timestamped run logging."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import platform
import resource
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def utc_now() -> str:
    """Return a timezone-aware timestamp for the execution timeline."""
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    """Hash a file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    """Read one UTF-8 JSON document."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL and reject blank records that could shift row membership."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{path}: blank line at {line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}: line {line_number} is not an object")
            rows.append(value)
    return rows


def read_review_csv(path: Path | None) -> dict[str, dict[str, str]]:
    """Read optional human labels keyed by sample ID."""
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = row.get("id", "").strip()
        if not sample_id or sample_id in result:
            raise ValueError(f"Missing or duplicate review ID in {path}: {sample_id!r}")
        result[sample_id] = row
    return result


def write_json(path: Path, value: Any) -> None:
    """Write stable, readable JSON with a final newline."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_json_atomic(path: Path, value: Any) -> None:
    """Atomically replace one JSON file after its full contents reach disk."""
    temporary = path.with_name(f".{path.name}.tmp")
    write_json(temporary, value)
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write compact JSONL in the supplied deterministic order."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def configure_logging(log_path: Path) -> logging.Logger:
    """Log start, progress, finish, and failures to both terminal and disk."""
    logger = logging.getLogger("construction_evidence_grpo")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def peak_rss_mb() -> float:
    """Report process peak resident memory in MiB on Linux or macOS."""
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024 * 1024) if platform.system() == "Darwin" else value / 1024
