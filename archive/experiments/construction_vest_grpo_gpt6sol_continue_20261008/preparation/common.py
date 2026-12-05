"""Small provenance/logging helpers shared by CPU and inference entrypoints."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    """Hash file contents in bounded memory, including checkpoint/config contents."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    """Replace a JSON result only after the complete new contents reach disk."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def event(path, name, **details):
    """Persist timestamped progress and show a concise console event."""
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": name, **details}
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with Path(path).open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def read_jsonl(path):
    """Read JSONL strictly; a damaged trailing line requires explicit recovery."""
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def code_hashes():
    """Pin executable source contents so cached evaluations cannot cross versions."""
    root = Path(__file__).parent
    return {p.name: sha256(p) for p in sorted(root.glob("*.py"))}
