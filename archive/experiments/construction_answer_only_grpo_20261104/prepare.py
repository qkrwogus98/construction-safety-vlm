"""Prepare an explicit answer-only experiment config without launching training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from answer_only import PRESETS
from train import log, validate_config

DEFAULT_SERVER_ROOT = Path('/mnt/nvme0ssd/vlm_con_2')
PATH_KEYS = ('training_backend', 'sft_code', 'sft_config', 'sft_training_report',
             'adapter_path', 'reference_adapter_path', 'clone_manifest',
             'dataset_dir', 'profile_report')


def prepare_config(preset: str, epochs: int, server_root: Path, seed: int | None = None) -> dict:
    """Load a frozen preset and relocate only the explicit server resource paths."""
    if preset not in PRESETS or epochs not in (1, 2, 3) or not server_root.is_absolute():
        raise ValueError('Choose a named preset, 1/2/3 epochs, and an absolute server root')
    source = Path(__file__).parent / 'configs' / f'{preset}_{epochs}epoch.json'
    config = json.loads(source.read_text())
    for key in PATH_KEYS:
        config[key] = str(server_root / Path(config[key]).relative_to(DEFAULT_SERVER_ROOT))
    if seed is not None:
        config['seed'] = seed
        path = Path(config['profile_report'])
        config['profile_report'] = str(path.parent.with_name(path.parent.name + f'_seed{seed}') / path.name)
    validate_config(config, 'preflight')
    return config


def main() -> None:
    """Write a new config exclusively; changing it requires a fresh GPU profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=tuple(PRESETS), required=True)
    parser.add_argument('--epochs', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--server-root', type=Path, default=DEFAULT_SERVER_ROOT)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    log('config_preparation_started', preset=args.preset, epochs=args.epochs)
    config = prepare_config(args.preset, args.epochs, args.server_root, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(config, indent=2, allow_nan=False) + '\n')
    log('config_preparation_complete', output=str(args.output.resolve()), seed=config['seed'],
        profile_report=config['profile_report'], optimizer_steps=config['train_steps'],
        image_exposures=config['train_steps'] * config['prompts_per_step'],
        note='Nested paths in existing SFT configs/manifests/data are not rewritten')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        log('config_preparation_failed', error=type(error).__name__, reason=str(error))
        raise
