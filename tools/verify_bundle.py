#!/usr/bin/env python3
"""Verify packaged original files against their recorded SHA-256 manifest.

The check reads files only. It verifies listed bytes, not authorship, scientific
results, model availability, environment compatibility, or unlisted new helpers.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import time


def log(event: str, **fields: object) -> None:
    """Print machine-readable progress with an explicit UTC timestamp."""
    print(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                      "event": event, **fields}, allow_nan=False), flush=True)


def sha256(path: Path) -> str:
    """Hash the exact file bytes in bounded one-megabyte chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(value: object, field: str) -> PurePosixPath:
    """Accept a nonempty relative POSIX path without parent traversal."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a nonempty relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid relative {field}: {value!r}")
    return path


def load_manifest(path: Path) -> list[dict]:
    """Validate the source-manifest schema before inspecting any listed file."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("files"), list):
        raise ValueError("Manifest must contain a files list")
    if not document["files"]:
        raise ValueError("Manifest files list is empty")
    seen = set()
    for index, entry in enumerate(document["files"]):
        if not isinstance(entry, dict):
            raise ValueError(f"files[{index}] must be an object")
        normalized = str(relative_path(entry.get("path"), "path"))
        relative_path(entry.get("source"), "source")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"Invalid SHA-256 for {normalized}")
        if normalized in seen:
            raise ValueError(f"Duplicate manifest path: {normalized}")
        seen.add(normalized)
    return document["files"]


def verify_files(root: Path, entries: list[dict]) -> tuple[int, list[dict]]:
    """Check every listed original, collecting missing, escaped, or changed files."""
    verified = 0
    failures = []
    for index, entry in enumerate(entries, start=1):
        relative = str(relative_path(entry["path"], "path"))
        path = root / relative
        reason = None
        actual = None
        try:
            # Resolving before reading also prevents a symlink from redirecting
            # verification outside the chosen bundle root.
            if not path.resolve().is_relative_to(root):
                reason = "path_resolves_outside_bundle"
            elif not path.is_file():
                reason = "missing_or_not_a_file"
            else:
                actual = sha256(path)
                if actual != entry["sha256"].lower():
                    reason = "sha256_mismatch"
        except (OSError, RuntimeError) as exc:
            reason = f"read_error: {exc}"
        if reason:
            failure = {"path": relative, "reason": reason}
            if actual is not None:
                failure.update(expected_sha256=entry["sha256"].lower(), actual_sha256=actual)
            failures.append(failure)
            log("file_failed", **failure)
        else:
            verified += 1
        if index % 25 == 0 or index == len(entries):
            log("verification_progress", checked=index, total=len(entries),
                verified=verified, failed=len(failures))
    return verified, failures


def main() -> int:
    """Verify the default bundle or an explicitly supplied root and manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Bundle directory (default: this script's repository)")
    parser.add_argument("--manifest", type=Path,
                        help="Manifest path, relative to --root unless absolute")
    args = parser.parse_args()
    started = time.monotonic()
    root = args.root.resolve()
    manifest = args.manifest or Path("provenance/SOURCE_MANIFEST.json")
    if not manifest.is_absolute():
        manifest = root / manifest
    log("verification_started", root=str(root), manifest=str(manifest))
    try:
        entries = load_manifest(manifest)
        verified, failures = verify_files(root, entries)
    except (OSError, ValueError, TypeError) as exc:
        log("verification_complete", success=False, error=f"{type(exc).__name__}: {exc}",
            elapsed_seconds=round(time.monotonic() - started, 6))
        return 1
    log("verification_complete", success=not failures, listed_files=len(entries),
        verified=verified, failed=len(failures),
        scope="listed original-file bytes only; unlisted helpers are not checked",
        elapsed_seconds=round(time.monotonic() - started, 6))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
