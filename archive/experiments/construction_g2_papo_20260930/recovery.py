"""Verified checkpoint recovery and isolation of superseded attempt artifacts."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
from validation import atomic_json


def digest(path):
    """Hash checkpoint bytes before any trusted local torch state is loaded."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(path, identity):
    """Require the adapter, optimizer/RNG, identity and all recorded checksums."""
    path = Path(path)
    marker = json.loads((path / 'COMPLETE.json').read_text())
    step = marker['step']
    required = {'adapter_config.json', 'adapter_model.safetensors', 'state.pt'}
    if (not isinstance(step, int) or step < 0 or marker['identity'] != identity
            or path.name != f'checkpoint-{step}' or not required <= marker['files'].keys()):
        raise ValueError(f'Invalid checkpoint identity/files: {path}')
    for name, expected in marker['files'].items():
        if Path(name).name != name or digest(path / name) != expected:
            raise ValueError(f'Checkpoint checksum mismatch: {path}/{name}')
    return step


def recover_latest(output, identity):
    """Find the highest complete verified checkpoint, even if LATEST was not published."""
    output = Path(output)
    candidates = []
    # A corrupt published checkpoint fails closed; incomplete dot-folders are ignored.
    for path in output.glob('checkpoint-*'):
        if path.is_dir() and re.fullmatch(r'checkpoint-\d+', path.name):
            candidates.append((verify_checkpoint(path, identity), path))
    if not candidates:
        raise ValueError('No complete verified checkpoint is available')
    step, path = max(candidates)
    atomic_json(output / 'LATEST.json', dict(checkpoint=path.name, step=step))
    return path, step


def save_checkpoint(output, model, optimizer, step, identity, capture_rng):
    """Publish checkpoint atomically, then repair LATEST even on idempotent retry."""
    import torch
    output = Path(output)
    target = output / f'checkpoint-{step}'
    if target.exists():
        verify_checkpoint(target, identity)
    else:
        temp = output / f'.checkpoint-{step}-{time.time_ns()}'
        temp.mkdir()
        model.save_pretrained(temp, safe_serialization=True)
        torch.save(dict(step=step, optimizer=optimizer.state_dict(), rng=capture_rng()), temp / 'state.pt')
        files = {p.name: digest(p) for p in temp.iterdir() if p.is_file()}
        atomic_json(temp / 'COMPLETE.json', dict(step=step, identity=identity, files=files))
        temp.rename(target)
    # Avoid rescanning/hashing all historical checkpoints on every save.
    latest = output / 'LATEST.json'
    previous = json.loads(latest.read_text()) if latest.exists() else {}
    if previous.get('step', -1) <= step:
        atomic_json(latest, dict(checkpoint=target.name, step=step))
    print(json.dumps(dict(event='checkpoint_saved', step=step, path=str(target))), flush=True)
    return target


def archive_superseded(output, step):
    """Keep previous attempts, removing post-checkpoint results from active analysis paths."""
    output = Path(output)
    archive = output / 'attempts' / f'resume-{time.time_ns()}'
    moved, copied = [], []
    for folder in ('steps', 'validation'):
        for path in (output / folder).glob('step-*'):
            match = re.fullmatch(r'step-(\d+)(?:\.json)?', path.name)
            if match and int(match[1]) > step:
                target = archive / folder / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                path.rename(target)
                moved.append(str(path.relative_to(output)))
    for name in ('REPORT.json', 'profile_report.json', 'run_control.json'):
        path = output / name
        if path.exists():
            archive.mkdir(parents=True, exist_ok=True)
            if name == 'run_control.json':
                # Keep the started-run marker readable by the direct stop CLI
                # until train.py atomically replaces it for the resumed attempt.
                shutil.copy2(path, archive / name)
                copied.append(name)
            else:
                path.rename(archive / name)
                moved.append(name)
    atomic_json(archive / 'RESUME.json', dict(resume_step=step, moved=moved, copied=copied,
                checkpoint_validation_preserved=True, timestamp_ns=time.time_ns()))
    return archive
