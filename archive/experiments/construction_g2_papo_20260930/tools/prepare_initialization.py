"""Create independent policy/reference copies without changing the original SFT."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    """Hash copied files for a reproducible initialization manifest."""
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def files(path):
    """List regular files, rejecting symlinks that would share a mutable adapter."""
    result = {}
    for item in sorted(path.rglob('*')):
        if item.is_symlink():
            raise ValueError(f'Symlink is not an independent copy: {item}')
        if item.is_file():
            result[str(item.relative_to(path))] = digest(item)
    if not {'adapter_model.safetensors', 'adapter_config.json'} <= set(result):
        raise ValueError('Not a complete LoRA adapter directory')
    return result


def main():
    """Copy to new destinations or verify existing copies; never overwrite a model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    source = args.source.resolve(strict=True)
    original = files(source)
    destinations = [Path(config[key]).resolve() for key in ('adapter_path', 'reference_adapter_path')]
    if len({source, *destinations}) != 3:
        raise ValueError('Source, policy, reference must be distinct directories')
    print(json.dumps(dict(event='clone_started', time=datetime.now(timezone.utc).isoformat(), source=str(source))), flush=True)
    for destination in destinations:
        if source in destination.parents or destination in source.parents:
            raise ValueError('Source and copies must not be nested')
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
        if files(destination) != original:
            raise ValueError(f'Existing copy differs; not overwriting: {destination}')
        for name in original:
            if (source/name).stat().st_ino == (destination/name).stat().st_ino and (source/name).stat().st_dev == (destination/name).stat().st_dev:
                raise ValueError('Hard-linked source is not an independent copy')
    if files(source) != original:
        raise ValueError('Original SFT changed during copy')
    manifest = Path(config['clone_manifest'])
    record = dict(source=str(source), source_sha256=original, copies=list(map(str, destinations)),
                  original_preserved=True, time=datetime.now(timezone.utc).isoformat())
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if {k:v for k,v in old.items() if k != 'time'} != {k:v for k,v in record.items() if k != 'time'}:
            raise ValueError('Existing clone manifest differs')
    else:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(dict(event='clone_verified', manifest=str(manifest), files=len(original))), flush=True)


if __name__ == '__main__':
    main()
