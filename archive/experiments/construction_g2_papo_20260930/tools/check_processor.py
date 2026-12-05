"""CPU-only check of real Qwen3-VL masking, text alignment and dataset inputs."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    """Load only the processor and train images; do not allocate a policy or GPU."""
    import torch
    import train
    from papo_masking import masked_prompt_inputs
    from core import stable_order
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = json.loads(args.config.read_text())
    train.validate_config(cfg, 'preflight')
    identity, rows, _ = train.build_identity(cfg)
    sys.path.insert(0, cfg['sft_code'])
    from modeling import load_processor, load_image
    from common import chat
    source = json.loads(Path(cfg['sft_config']).read_text())
    processor = load_processor(source)
    checks = []
    for row in stable_order(rows, cfg['seed'])[:4]:
        if train.sha256(Path(row['image'])) != row['image_sha256']:
            raise ValueError('Train image hash changed')
        text = processor.apply_chat_template(chat(row, False), tokenize=False, add_generation_prompt=True)
        clean = processor(text=[text], images=[load_image(row)], return_tensors='pt')
        paired, audit = masked_prompt_inputs(processor, row, clean, cfg['papo'], cfg['seed'], 1)
        replay, replay_audit = masked_prompt_inputs(processor, row, clean, cfg['papo'], cfg['seed'], 1)
        if audit != replay_audit or any(not torch.equal(paired[k], replay[k]) for k in paired):
            raise AssertionError('Real processor masked replay differs')
        if torch.equal(clean['pixel_values'], paired['pixel_values']):
            raise AssertionError('Real image pixels did not change')
        checks.append(dict(id=row['id'], image_sha256=row['image_sha256'], **audit,
                           image_grid_thw=clean['image_grid_thw'].tolist(),
                           tokens=clean['input_ids'].shape[1], nonpixel_inputs_equal=True,
                           replay_exact=True, pixel_mean_absolute_difference=float((clean['pixel_values']-paired['pixel_values']).abs().mean())))
        train.log('processor_check_sample', id=row['id'], completed=len(checks), total=4)
    report = dict(success=True, time=datetime.now(timezone.utc).isoformat(),
                  identity_sha256=train.canonical_hash(identity), checks=checks,
                  scope='CPU real processor only; policy forward and GPU resource use not tested')
    train.write_json(args.output, report)
    train.log('processor_checks_complete', output=str(args.output), samples=len(checks))


if __name__ == '__main__':
    main()
