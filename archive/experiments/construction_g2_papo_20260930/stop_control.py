"""Immutable cooperative stop requests that survive concurrent resume startup."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time
import uuid


@contextmanager
def _stop_lock(output: Path):
    """Serialize request publication and acknowledgment within an existing run."""
    with (output / '.stop-control.lock').open('a+') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _legacy_digest(output: Path) -> str | None:
    """Fingerprint the legacy fixed-name request without interpreting its payload."""
    path = output / 'STOP_REQUEST.json'
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def snapshot_stop_requests(output: Path) -> dict:
    """Remember only requests already present when resume begins, before slow setup."""
    output = Path(output)
    if not output.is_dir():
        return dict(pending=[], legacy_sha256=None)
    with _stop_lock(output):
        pending = sorted(path.name for path in (output / 'stop_requests' / 'pending').glob('*.json'))
        return dict(pending=pending, legacy_sha256=_legacy_digest(output))


def write_stop_request(output: Path, payload: dict | None = None) -> str:
    """Publish one immutable request and return its ID; never send a process signal."""
    output = Path(output)
    if not output.is_dir():
        raise ValueError('Not a started G2/PAPO run output')
    with _stop_lock(output):
        if not (output / 'run_control.json').is_file():
            raise ValueError('Not a started G2/PAPO run output')
        request_id = f'{time.time_ns()}-{uuid.uuid4().hex}'
        pending = output / 'stop_requests' / 'pending'
        pending.mkdir(parents=True, exist_ok=True)
        record = dict(payload or {})
        record.update(request_id=request_id, requested_at=datetime.now(timezone.utc).isoformat())
        # Readers hold the same lock, so a partially written request is never visible.
        with (pending / f'{request_id}.json').open('x') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        return request_id


def has_stop_request(output: Path) -> bool:
    """Recognize both immutable requests and requests from the legacy CLI."""
    output = Path(output)
    if not output.is_dir():
        return False
    with _stop_lock(output):
        return ((output / 'STOP_REQUEST.json').is_file()
                or next((output / 'stop_requests' / 'pending').glob('*.json'), None) is not None)


def acknowledge_stop_requests(output: Path, snapshot: dict) -> list[str]:
    """Archive only the exact pre-resume snapshot, leaving all newer requests pending."""
    output = Path(output)
    acknowledged = []
    with _stop_lock(output):
        archive = output / 'stop_requests' / 'acknowledged'
        for name in snapshot['pending']:
            if Path(name).name != name or not name.endswith('.json'):
                raise ValueError('Invalid captured stop request name')
            source = output / 'stop_requests' / 'pending' / name
            if source.is_file():
                archive.mkdir(parents=True, exist_ok=True)
                source.rename(archive / name)
                acknowledged.append(name)
        # All current writers use immutable requests. A legacy request is
        # acknowledged only if its bytes still match the startup snapshot.
        legacy_hash = snapshot.get('legacy_sha256')
        if legacy_hash is not None and _legacy_digest(output) == legacy_hash:
            archive.mkdir(parents=True, exist_ok=True)
            target = archive / f'legacy-{time.time_ns()}-{uuid.uuid4().hex}.json'
            (output / 'STOP_REQUEST.json').rename(target)
            acknowledged.append(target.name)
    return acknowledged
