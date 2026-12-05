"""Atomic, verified checkpoints and resume bookkeeping without importing Torch.

The caller owns model construction and device placement. Optimizer/RNG pickle
state is loaded only after this module verifies the locally produced manifest.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    """Return an unambiguous UTC timestamp for operational records."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _fsync_directory(path: Path) -> None:
    """Persist rename metadata where the filesystem supports directory fsync."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        try:
            os.fsync(descriptor)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF):
                raise
    finally:
        os.close(descriptor)


def atomic_json(path: str | Path, value: Any) -> None:
    """Write complete JSON by fsync and same-directory atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def file_sha256(path: str | Path) -> str:
    """Hash file bytes in bounded chunks without loading model weights into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(obj: Any) -> str:
    """Hash stable JSON values independently of dictionary insertion order."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def log_event(output: str | Path, event: str, **fields: Any) -> dict[str, Any]:
    """Append a durable UTC event and print the exact same record for tmux logs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    record = dict(fields)
    record.update(timestamp=_utc_now(), event=event)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    print(line, flush=True)
    return record


class RunLock:
    """Prevent two training processes from mutating the same output directory."""

    def __init__(self, output: str | Path):
        """Store the output path without acquiring a process lock yet."""
        self.output = Path(output)
        self._stream = None

    def __enter__(self):
        """Acquire a nonblocking exclusive lock; stale files are harmless."""
        self.output.mkdir(parents=True, exist_ok=True)
        stream = (self.output / ".run.lock").open("a+", encoding="utf-8")
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            stream.close()
            raise RuntimeError(f"Another process holds the run lock: {self.output}") from exc
        stream.seek(0)
        stream.truncate()
        json.dump(dict(pid=os.getpid(), acquired_at=_utc_now()), stream)
        stream.flush()
        os.fsync(stream.fileno())
        self._stream = stream
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Release the lock while retaining its inode to avoid unlink races."""
        if self._stream is not None:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
            self._stream.close()
            self._stream = None
        return False


def capture_rng(torch_module) -> dict[str, Any]:
    """Capture Python, NumPy, Torch CPU and every visible CUDA RNG state."""
    try:
        import numpy as np
    except ImportError:
        np = None
    cuda_states = None
    if torch_module.cuda.is_available():
        cuda_states = torch_module.cuda.get_rng_state_all()
    return dict(
        python=random.getstate(),
        numpy=None if np is None else np.random.get_state(),
        torch_cpu=torch_module.get_rng_state(),
        torch_cuda=cuda_states,
    )


def restore_rng(torch_module, value: dict[str, Any]) -> None:
    """Restore saved generators, rejecting a changed CUDA device count."""
    if value.get("numpy") is not None:
        import numpy as np
        np.random.set_state(value["numpy"])
    random.setstate(value["python"])
    torch_module.set_rng_state(value["torch_cpu"])
    cuda_states = value.get("torch_cuda")
    if cuda_states is not None:
        if not torch_module.cuda.is_available() or len(cuda_states) != torch_module.cuda.device_count():
            raise ValueError("CUDA device count changed; exact RNG restoration is unavailable")
        torch_module.cuda.set_rng_state_all(cuda_states)


def _read_json(path: Path) -> Any:
    """Read UTF-8 JSON, annotating malformed checkpoint metadata with its path."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid checkpoint metadata: {path}") from exc


def _verify_checkpoint(path: Path, identity_key: str | None = None) -> dict[str, Any]:
    """Fail closed on corrupted complete checkpoints before loading pickle state."""
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    try:
        complete = _read_json(path / "COMPLETE.json")
        manifest = _read_json(path / "MANIFEST.json")
        state = _read_json(path / "state.json")
        step = state["step"]
        if (not match or isinstance(step, bool) or not isinstance(step, int) or step < 0
                or int(match[1]) != step or complete["step"] != step
                or complete["identity_key"] != state["identity_key"]):
            raise ValueError("Invalid step or identity metadata")
        if identity_key is not None and state["identity_key"] != identity_key:
            raise ValueError("Checkpoint belongs to a different configuration")
        if file_sha256(path / "MANIFEST.json") != complete["manifest_sha256"]:
            raise ValueError("Manifest hash mismatch")
        files = manifest["files"]
        if not isinstance(files, dict) or not {"training_state.pt", "state.json"} <= files.keys():
            raise ValueError("Missing optimizer/RNG or training metadata")
        all_paths = list(path.rglob("*"))
        if any(p.is_symlink() for p in all_paths):
            raise ValueError("Checkpoint contains a symbolic link")
        actual = {p.relative_to(path).as_posix() for p in all_paths if p.is_file()}
        if actual != set(files) | {"MANIFEST.json", "COMPLETE.json"}:
            raise ValueError("Checkpoint file list differs from manifest")
        for name, expected in files.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or name in ("MANIFEST.json", "COMPLETE.json"):
                raise ValueError("Unsafe manifest path")
            target = path / relative
            if target.is_symlink() or not target.is_file() or file_sha256(target) != expected:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
        return state
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise ValueError(f"Corrupt or incompatible complete checkpoint: {path}: {exc}") from exc


def _update_latest(output: Path, path: Path, state: dict[str, Any]) -> None:
    """Publish the verified recovery location independently of checkpoint creation."""
    atomic_json(output / "LATEST.json", dict(checkpoint=path.name, step=state["step"], identity_key=state["identity_key"]))


def save_checkpoint(output, step, model, optimizer, state, identity_key, torch_module) -> Path:
    """Publish adapter and optimizer/RNG atomically, then commit the latest pointer.

    A crash before directory rename leaves an ignored hidden staging directory;
    a crash after rename is recovered by scanning COMPLETE checkpoints. The run
    lock must be held by the caller for the entire training operation.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("Checkpoint step must be a nonnegative integer")
    metadata = dict(state)
    metadata.update(step=step, identity_key=identity_key)
    # Refuse non-JSON metadata before spending time writing weights.
    canonical_hash(metadata)
    target = output / f"checkpoint-{step}"
    if target.exists():
        if not (target / "COMPLETE.json").is_file():
            raise FileExistsError(f"Incomplete published checkpoint must be inspected: {target}")
        existing = _verify_checkpoint(target, identity_key)
        if existing != metadata:
            raise ValueError(f"Checkpoint retry has different training metadata: {target}")
    else:
        staging = Path(tempfile.mkdtemp(prefix=f".checkpoint-{step}-", dir=output))
        # Failed saves are intentionally retained for diagnosis, never published.
        model.save_pretrained(staging, safe_serialization=True)
        if not any(p.is_file() for p in staging.rglob("*")):
            raise ValueError("Model save produced no adapter files")
        torch_module.save(dict(optimizer=optimizer.state_dict(), rng=capture_rng(torch_module)), staging / "training_state.pt")
        atomic_json(staging / "state.json", metadata)
        payload_files = [p for p in staging.rglob("*") if p.is_file()]
        for path in payload_files:
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        files = {p.relative_to(staging).as_posix(): file_sha256(p) for p in sorted(payload_files)}
        atomic_json(staging / "MANIFEST.json", dict(version=1, files=files))
        atomic_json(staging / "COMPLETE.json", dict(version=1, step=step, identity_key=identity_key,
                    manifest_sha256=file_sha256(staging / "MANIFEST.json")))
        _fsync_directory(staging)
        staging.rename(target)
        _fsync_directory(output)
        _verify_checkpoint(target, identity_key)
    previous = None
    if (output / "LATEST.json").is_file():
        try:
            previous = _read_json(output / "LATEST.json")
        except ValueError:
            previous = None
    previous_step = previous.get("step", -1) if isinstance(previous, dict) else -1
    if not isinstance(previous_step, int) or previous_step <= step:
        _update_latest(output, target, metadata)
    log_event(output, "checkpoint_saved", step=step, checkpoint=target.name)
    return target


def find_checkpoint(output, identity_key=None) -> tuple[Path, dict[str, Any]]:
    """Recover the highest complete step despite a stale or missing LATEST pointer."""
    output = Path(output)
    candidates = []
    for path in sorted(output.glob("checkpoint-*")):
        if path.is_dir() and re.fullmatch(r"checkpoint-\d+", path.name):
            if not (path / "COMPLETE.json").exists():
                continue
            state = _verify_checkpoint(path, identity_key)
            candidates.append((state["step"], path, state))
    if not candidates:
        raise FileNotFoundError(f"No complete checkpoint is available: {output}")
    _, path, state = max(candidates, key=lambda item: item[0])
    _update_latest(output, path, state)
    return path, state


def load_training_state(path, optimizer, torch_module) -> dict[str, Any]:
    """Restore a verified local optimizer/RNG snapshot; caller loads the adapter.

    weights_only=False is needed for NumPy/Python RNG tuples. Never call this on
    externally supplied pickle state; manifests here belong to our own runs.
    """
    path = Path(path)
    state = _verify_checkpoint(path)
    payload = torch_module.load(path / "training_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(payload["optimizer"])
    restore_rng(torch_module, payload["rng"])
    return state


def _archive_directory(output: Path, resume_step: int) -> Path:
    """Create a timestamped archive without reusing an earlier resume attempt."""
    base = output / "history" / f"resume-step-{resume_step}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    target = base
    suffix = 0
    while target.exists():
        suffix += 1
        target = base.with_name(f"{base.name}-{suffix:03d}")
    target.mkdir(parents=True)
    return target


def _row_step(row: Any) -> int | None:
    """Read numerical step fields while excluding booleans and summary strings."""
    if not isinstance(row, dict):
        return None
    for key in ("step", "global_step", "optimizer_step"):
        value = row.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def reconcile_outputs(output, resume_step) -> Path:
    """Archive post-checkpoint results before replay, preserving the event timeline.

    Step/validation files above the recovery point leave active paths. JSONL
    records above that point are removed from active analysis logs while a full
    original copy remains in history. events.jsonl stays chronological, with a
    marker indicating that older post-checkpoint events are superseded.
    """
    output = Path(output)
    if isinstance(resume_step, bool) or not isinstance(resume_step, int) or resume_step < 0:
        raise ValueError("Resume step must be a nonnegative integer")
    archive = _archive_directory(output, resume_step)
    moved = []
    rewritten = []
    for folder in ("steps", "validation"):
        directory = output / folder
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            match = re.match(r"step[-_](\d+)(?:\D|$)", path.name)
            artifact_step = int(match[1]) if match else None
            if artifact_step is None and path.is_file() and path.suffix == ".json":
                try:
                    artifact_step = _row_step(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    artifact_step = None
            if artifact_step is not None and artifact_step > resume_step:
                destination = archive / folder / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.rename(destination)
                moved.append(str(path.relative_to(output)))
    for path in sorted(output.glob("*.jsonl")):
        if path.name == "events.jsonl":
            continue
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        keep = []
        discarded = 0
        truncated_rows = 0
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except ValueError as exc:
                # A crash can leave a partially written final row. Preserve it
                # in history, then remove only that incomplete trailing row.
                if index == len(lines) - 1 and not line.endswith("\n"):
                    truncated_rows += 1
                    discarded += 1
                    continue
                raise ValueError(f"Cannot safely reconcile malformed log: {path}") from exc
            step = _row_step(row)
            if step is not None and step > resume_step:
                discarded += 1
            else:
                keep.append(line)
        if discarded:
            shutil.copy2(path, archive / path.name)
            descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=output)
            temporary = Path(temporary_name)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    stream.writelines(keep)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
                _fsync_directory(output)
            finally:
                temporary.unlink(missing_ok=True)
            rewritten.append(dict(path=path.name, superseded_rows=discarded, truncated_rows=truncated_rows))
    for name in ("REPORT.json", "PROGRESS.json", "BEST_MACRO_F1.json", "BEST.json"):
        path = output / name
        if path.is_file():
            try:
                step = _row_step(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                step = None
            if step is not None and step > resume_step:
                path.rename(archive / name)
                moved.append(name)
    atomic_json(archive / "RESUME.json", dict(resume_step=resume_step, moved=moved, rewritten=rewritten,
                timestamp=_utc_now(), events_preserved=True))
    log_event(output, "resume_outputs_reconciled", resume_step=resume_step,
              superseded_event_steps_above=resume_step, archive=str(archive), moved=moved, rewritten=rewritten)
    return archive


def request_stop(output: str | Path) -> Path:
    """Request a checkpointed stop without killing the process mid-update."""
    output = Path(output)
    path = output / "STOP"
    atomic_json(path, dict(requested_at=_utc_now(), requester_pid=os.getpid()))
    log_event(output, "stop_requested")
    return path


def consume_stop(output: str | Path) -> bool:
    """Consume one stop request at a caller-defined safe update/evaluation boundary."""
    output = Path(output)
    path = output / "STOP"
    if not path.exists():
        return False
    path.unlink()
    _fsync_directory(output)
    log_event(output, "stop_request_consumed")
    return True


def stop_requested(output: str | Path) -> bool:
    """Check for a request without consuming it before saving a checkpoint."""
    return (Path(output) / "STOP").exists()
