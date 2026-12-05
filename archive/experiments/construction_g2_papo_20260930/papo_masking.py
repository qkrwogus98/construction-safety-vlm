"""Seeded PAPO RGB-black patches; never reads labels, object boxes or focus boxes."""
from __future__ import annotations
import hashlib
import json
import math


def mask_seed(seed, step, sample_id):
    """Use a private namespace so masking cannot consume rollout RNG state."""
    payload = json.dumps(['papo_mask_v1', seed, step, sample_id], separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], 'big')


def random_patch_blackening(image, patch_size, probability, seed):
    """Apply independent Bernoulli black patches, including partial image edges.

    Unlike official global np.random calls, a private RandomState is resumable
    by sample/step and does not change sampling randomness. We keep G2's original
    raster and HF resize pipeline; the official worker's intermediate generic
    resize after masking is NOT added to the existing G2 processor pipeline.
    """
    import numpy as np
    from PIL import Image
    if image.mode != 'RGB' or type(patch_size) is not int or patch_size < 1:
        raise ValueError('Expected RGB image and positive integer patch size')
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Invalid patch probability')
    pixels = np.array(image, dtype=np.uint8, copy=True)
    height, width = pixels.shape[:2]
    grid = np.random.RandomState(seed).rand(math.ceil(height/patch_size), math.ceil(width/patch_size)) < probability
    for y, x in np.argwhere(grid):
        pixels[y*patch_size:min((y+1)*patch_size, height),
               x*patch_size:min((x+1)*patch_size, width), :] = 0
    audit = dict(seed=seed, patch_size=patch_size, requested_probability=probability,
                 masked_patches=int(grid.sum()), total_patches=int(grid.size),
                 realized_patch_fraction=float(grid.mean()), width=width, height=height,
                 selection_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
                 masked_image_sha256=hashlib.sha256(pixels.tobytes()).hexdigest())
    return Image.fromarray(pixels), audit


def masked_prompt_inputs(processor, row, clean_prefix, config, seed, step):
    """Re-encode only a masked visual input and verify all text/grid inputs match.

    clean_prefix is encoded by the original G2 backend. Re-encoding the same
    stored raster must produce the same text tokens and multimodal grid. Any
    changed tokenization fails closed rather than comparing different answers.
    """
    import torch
    from common import chat
    from modeling import load_image
    image = load_image(row)
    masked, audit = random_patch_blackening(image, config['mask_patch_size'],
                                            config['mask_ratio'], mask_seed(seed, step, row['id']))
    text = processor.apply_chat_template(chat(row, False), tokenize=False, add_generation_prompt=True)
    result = processor(text=[text], images=[masked], return_tensors='pt')
    if set(result) != set(clean_prefix):
        raise ValueError('Masked processor keys differ from clean input')
    for name, value in result.items():
        if value.shape != clean_prefix[name].shape:
            raise ValueError(f'Masked input shape changed: {name}')
        if name != 'pixel_values' and not torch.equal(value.cpu(), clean_prefix[name].cpu()):
            raise ValueError(f'Masking changed nonpixel input: {name}')
    if 'pixel_values' not in result or not torch.isfinite(result['pixel_values']).all():
        raise ValueError('Missing or invalid masked visual input')
    return dict(result), audit
