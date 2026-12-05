"""Probe the known problem images using trained weights, without updating them."""
from pathlib import Path
import argparse
import json
import math
import os
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train
from epoch_plan import EpochBatches
from optimized_runtime import optimizer_window, configure_checkpointing


def main():
    """Measure revised objective gradients/VRAM on the former failure-step batch."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text())
    runtime = train.load_runtime(config)
    backend, _, _, _, _, _, loader, ontology_class = runtime
    _, rows, _ = train.build_identity(config)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.set_per_process_memory_fraction(config['cuda_memory_fraction'], 0)
    source = json.loads(Path(config['sft_config']).read_text())
    processor = loader(source)
    ontology = ontology_class.load(Path(config['sft_code']) / 'object_ontology_v2.json')
    parent = Path('/mnt/nvme0ssd/vlm_con_2/runs/g2_assessment_ce_3epoch_1024_20260930/checkpoint-7200')
    model = backend.load_policy(source, parent, True)
    configure_checkpointing(model, config['gradient_checkpointing'])
    reference = backend.load_policy(source, Path(config['reference_adapter_path']), False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    before = [parameter.detach().cpu().clone() for parameter in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'], foreach=False)
    batch, epoch, epoch_step, _ = EpochBatches(rows, config['seed'], 2).batch(7396)
    torch.cuda.reset_peak_memory_stats()
    train.log('trained_probe_start', checkpoint=7200, probe_step=7397, images=[row['id'] for row in batch],
              scope='no optimizer update; not exact lost step7396 policy replay')
    started = time.perf_counter()
    records, losses, norm, audit, phases = optimizer_window(model, reference, processor, batch, runtime,
        ontology, dict(config, gradient_probe_only=True), source, optimizer, 7397, train.sample_seed, train.log)
    unchanged = all(torch.equal(original, parameter.detach().cpu()) for original, parameter in zip(before, parameters))
    if not unchanged or not all(math.isfinite(value) for value in [*losses, norm]):
        raise AssertionError('Trained probe changed parameters or produced a nonfinite result')
    train.write_json(args.output / 'REPORT.json', dict(success=True, optimizer_updates=0, unchanged_weights=unchanged,
        checkpoint=7200, probe_step=7397, exact_failed_policy_replayed=False, images=[row['id'] for row in batch],
        losses=losses, gradient_norm=norm, records=records, phase_seconds=phases,
        elapsed_seconds=time.perf_counter()-started, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    train.log('trained_probe_complete', unchanged_weights=unchanged, gradient_norm=norm)


if __name__ == '__main__':
    main()
