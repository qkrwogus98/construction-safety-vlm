"""Collate audited single-image inputs and sample one ordered multi-image group."""
from __future__ import annotations

import hashlib
import json


SEED_SCHEME = 'multi_prompt_v1'
REQUIRED_FIELDS = frozenset({'input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw'})
OPTIONAL_FIELDS = frozenset({'mm_token_type_ids'})


def _positive_integer(value, name, *, allow_zero=False):
    """Reject booleans and fractional configuration values instead of coercing them."""
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ValueError(f'{name} must be a {"nonnegative" if allow_zero else "positive"} integer')


def window_seed(seed, step, row_ids):
    """Bind sampling randomness to the global update and the exact ordered image IDs."""
    _positive_integer(seed, 'seed', allow_zero=True)
    _positive_integer(step, 'step', allow_zero=True)
    if not isinstance(row_ids, (list, tuple)) or not row_ids:
        raise ValueError('row_ids must be a nonempty ordered list or tuple')
    if any(not isinstance(value, str) or not value for value in row_ids):
        raise ValueError('Every image ID must be a nonempty string')
    if len(set(row_ids)) != len(row_ids):
        raise ValueError('Duplicate image IDs in one generation window')
    encoded = json.dumps([SEED_SCHEME, seed, step, list(row_ids)],
                         ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], 'big') % (2**63 - 1)


def pack_prefixes(prefixes, pad_token_id):
    """Left-pad token fields and concatenate each image's unchanged patch tensors.

    Inputs must be unpadded single-image outputs of backend.prompt_inputs. No
    processor settings, input tensor contents, image resizing, or row order are
    changed here. Unknown fields fail closed until their batching is audited.
    """
    import torch

    _positive_integer(pad_token_id, 'pad_token_id', allow_zero=True)
    if not isinstance(prefixes, (list, tuple)) or not prefixes:
        raise ValueError('prefixes must be a nonempty ordered list or tuple')
    integer_types = {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}
    fields = set(prefixes[0]) if hasattr(prefixes[0], 'keys') else set()
    if not REQUIRED_FIELDS <= fields or fields - REQUIRED_FIELDS - OPTIONAL_FIELDS:
        raise ValueError(f'Missing or unaudited prefix fields: {sorted(fields)}')
    reference = prefixes[0]
    for index, prefix in enumerate(prefixes):
        if not hasattr(prefix, 'keys') or set(prefix) != fields:
            raise ValueError(f'Prefix {index} fields differ from the first image')
        if any(not isinstance(value, torch.Tensor) for value in prefix.values()):
            raise ValueError(f'Prefix {index} contains a non-tensor field')
        device = prefix['input_ids'].device
        for key, value in prefix.items():
            if value.device != device or value.device != reference[key].device:
                raise ValueError(f'Prefix {index} has inconsistent tensor devices')
            if value.dtype != reference[key].dtype:
                raise ValueError(f'Prefix {index} has inconsistent dtype for {key}')
        ids = prefix['input_ids']
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or ids.dtype not in integer_types:
            raise ValueError(f'Prefix {index} input_ids must be a nonempty integer [1,L] tensor')
        if bool((ids < 0).any()):
            raise ValueError(f'Prefix {index} has negative token IDs')
        mask = prefix['attention_mask']
        if mask.shape != ids.shape or mask.dtype not in integer_types | {torch.bool} or not bool((mask == 1).all()):
            raise ValueError(f'Prefix {index} must have an unpadded all-one attention_mask')
        if 'mm_token_type_ids' in prefix:
            token_types = prefix['mm_token_type_ids']
            if token_types.shape != ids.shape or token_types.dtype not in integer_types:
                raise ValueError(f'Prefix {index} mm_token_type_ids must match [1,L]')
            if not bool(((token_types == 0) | (token_types == 1)).all()):
                raise ValueError(f'Prefix {index} contains unaudited non-image multimodal token types')
        grid = prefix['image_grid_thw']
        if grid.shape != (1, 3) or grid.dtype not in integer_types or not bool((grid > 0).all()):
            raise ValueError(f'Prefix {index} image_grid_thw must be positive integer [1,3]')
        pixels = prefix['pixel_values']
        if pixels.ndim != 2 or not pixels.is_floating_point() or pixels.shape[1] < 1:
            raise ValueError(f'Prefix {index} pixel_values must contain flattened image patches [N,D]')
        if pixels.shape[0] != int(grid.to(dtype=torch.int64).prod().item()):
            raise ValueError(f'Prefix {index} image patch count does not equal grid product')
        if pixels.shape[1:] != reference['pixel_values'].shape[1:]:
            raise ValueError(f'Prefix {index} image patch shape differs from the first image')
        if not bool(torch.isfinite(pixels).all()):
            raise ValueError(f'Prefix {index} has nonfinite image pixels')

    width = max(prefix['input_ids'].shape[1] for prefix in prefixes)
    result = {}
    sequence_fields = ['input_ids', 'attention_mask']
    if 'mm_token_type_ids' in fields:
        sequence_fields.append('mm_token_type_ids')
    for key in sequence_fields:
        fill = pad_token_id if key == 'input_ids' else 0
        padded = []
        for prefix in prefixes:
            item = prefix[key]
            left = item.new_full((1, width - item.shape[1]), fill)
            padded.append(torch.cat((left, item), dim=1))
        result[key] = torch.cat(padded, dim=0)
    for key in ('pixel_values', 'image_grid_thw'):
        result[key] = torch.cat([prefix[key] for prefix in prefixes], dim=0)
    return result


def _eos_ids(value):
    """Normalize the model's declared EOS IDs without treating padding as EOS."""
    values = list(value) if isinstance(value, (list, tuple)) else [value]
    if not values:
        raise ValueError('At least one explicit EOS ID is required')
    for item in values:
        _positive_integer(item, 'eos_token_id', allow_zero=True)
    return set(values)


def sample_prompt_batch(model, processor, prefixes, max_new_tokens, count, backend, seed, seed_fn):
    """Sample B image prompts × G candidates and verify their token-prefix order.

    The caller supplies the batch-window seed. Native Qwen generation expands
    each image's inputs G times; returned rows must repeat the padded source
    prefix in precisely that order. Identical text/image-grid prefixes cannot
    detect swapped visual features; the installed Qwen image expansion must also
    pass the separate native-expansion audit. Each completion owns CPU storage and keeps
    its first EOS, excluding subsequent padding even when pad equals EOS.
    """
    import torch
    from transformers import GenerationConfig

    _positive_integer(max_new_tokens, 'max_new_tokens')
    _positive_integer(count, 'count')
    _positive_integer(seed, 'seed', allow_zero=True)
    packed = pack_prefixes(prefixes, processor.tokenizer.pad_token_id)
    eos_ids = _eos_ids(model.generation_config.eos_token_id)
    cfg = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            repetition_penalty=1.0, max_new_tokens=max_new_tokens, use_cache=True,
            num_return_sequences=count, bos_token_id=model.generation_config.bos_token_id,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id)
    backend.reset_rope(model)
    model.eval()
    seed_fn(torch, seed)
    with torch.no_grad():
        generated = model.generate(**packed, generation_config=cfg)
    width = packed['input_ids'].shape[1]
    expected = packed['input_ids'].repeat_interleave(count, dim=0)
    if not isinstance(generated, torch.Tensor) or generated.ndim != 2:
        raise ValueError('Generation must return a [B*G,L] token tensor')
    if generated.shape[0] != len(prefixes) * count or not 0 < generated.shape[1] - width <= max_new_tokens:
        raise ValueError('Unexpected batched generation row count or completion length')
    if generated.dtype != expected.dtype or generated.device != expected.device:
        raise ValueError('Generated tokens have an unexpected dtype or device')
    if not torch.equal(generated[:, :width], expected):
        raise ValueError('Generated prefix order differs from repeat_interleave(G) image order')
    result = [[] for _ in prefixes]
    # Copy the small completion matrix once rather than synchronizing each GPU
    # token while locating its first EOS. Individual outputs still own storage.
    tails = generated[:, width:].detach().cpu()
    for index, candidate in enumerate(tails):
        terminated = False
        end = len(candidate)
        for position, token in enumerate(candidate.tolist()):
            if token in eos_ids:
                end, terminated = position + 1, True
                break
        ids = candidate[:end].clone()
        if not len(ids):
            raise ValueError('Empty rollout')
        result[index // count].append(
            (ids, processor.tokenizer.decode(ids, skip_special_tokens=True), terminated))
    return result
