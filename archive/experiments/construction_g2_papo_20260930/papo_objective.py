"""PAPO main-branch objective, with its masked stop-gradient made explicit.

Source: MikeWangWZHL/PAPO, commit fb63bf4533b78da5a2bb17bc812375dcb620887d.
This is NOT full-distribution KL or Shannon entropy. It follows the published
code's selected-token k3 and negative-log-probability surrogates. The masked
entropy term is a logged constant under the official default stop-gradient.
"""
from __future__ import annotations
import math

SOURCE_COMMIT = 'fb63bf4533b78da5a2bb17bc812375dcb620887d'


def validate_papo_config(config):
    """Reject ambiguous variants instead of silently mixing paper/code objectives."""
    required = {'enabled', 'gamma', 'eta_clean', 'eta_masked', 'mask_ratio',
                'mask_patch_size', 'mask_fill', 'mask_stage', 'masked_gradient',
                'variant', 'source_commit'}
    if set(config) != required:
        raise ValueError(f'PAPO config keys differ: {set(config) ^ required}')
    if type(config['enabled']) is not bool or config['masked_gradient'] is not False:
        raise ValueError('This version requires explicit enabled bool and detached masked branch')
    if config['variant'] != 'official_detached_masked_k3' or config['source_commit'] != SOURCE_COMMIT:
        raise ValueError('Unsupported or unpinned PAPO objective')
    for key in ('gamma', 'eta_clean', 'eta_masked'):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid PAPO coefficient: {key}')
    if config['enabled'] and config['gamma'] <= 0:
        raise ValueError('Enabled PAPO requires a positive perception coefficient')
    if isinstance(config['mask_ratio'], bool) or not isinstance(config['mask_ratio'], (int, float)) or not 0 < config['mask_ratio'] < 1:
        raise ValueError('Training mask probability must be strictly between zero and one')
    if type(config['mask_patch_size']) is not int or config['mask_patch_size'] <= 0:
        raise ValueError('Mask patch size must be a positive integer')
    if (config['mask_fill'], config['mask_stage']) != ('rgb_black', 'native_raster_before_processor'):
        raise ValueError('Only explicitly documented native-raster RGB-black masking is supported')


def papo_loss(clean_logp, masked_logp, config):
    """Return the minimized PAPO addition; mean only actual response tokens incl. EOS.

    clean_logp and masked_logp are unpadded one-dimensional vectors for the SAME
    sampled sequence. Frozen masked likelihoods use the current pre-update policy.
    Keeping every clamp in the official code avoids an undocumented objective.
    FP32 is used for BF16/FP16 inputs; FP64 is preserved for derivative tests.
    """
    import torch
    validate_papo_config(config)
    if not config['enabled']:
        raise ValueError('Disabled PAPO must bypass this function and use the frozen G2 runtime')
    if clean_logp.ndim != 1 or masked_logp.shape != clean_logp.shape or not clean_logp.numel():
        raise ValueError('Expected equal nonempty response-token vectors, without padding')
    if not torch.isfinite(clean_logp).all() or not torch.isfinite(masked_logp).all():
        raise FloatingPointError('Nonfinite response log probability before PAPO clipping')
    dtype = torch.float64 if clean_logp.dtype == torch.float64 else torch.float32
    clean = clean_logp.to(dtype)
    masked = masked_logp.detach().to(dtype)
    if bool((clean > 1e-5).any()) or bool((masked > 1e-5).any()):
        raise ValueError('Log probabilities must be nonpositive')
    delta = masked - clean  # ratio = p_masked / p_clean, matching official CODE.
    clipped_delta = delta.clamp(-20.0, 20.0)
    raw_k3 = clipped_delta.exp() - clipped_delta - 1.0
    k3 = raw_k3.clamp(-10.0, 10.0)
    perception = k3.mean()
    clean_nll, masked_nll = -clean.mean(), -masked.mean()
    addition = (-config['gamma'] * perception + config['eta_clean'] * clean_nll
                + config['eta_masked'] * masked_nll)
    if not torch.isfinite(addition):
        raise FloatingPointError('Nonfinite PAPO loss')
    diagnostics = dict(
        addition=float(addition.detach()), perception_k3=float(perception.detach()),
        weighted_perception_loss=float((-config['gamma'] * perception).detach()),
        weighted_clean_nll=float((config['eta_clean'] * clean_nll).detach()),
        weighted_masked_constant=float(config['eta_masked'] * masked_nll),
        clean_sampled_nll=float(clean_nll.detach()), masked_sampled_nll=float(masked_nll),
        clean_minus_masked_logp=float((-delta).mean().detach()),
        delta_clipped_fraction=float((delta.abs() > 20).float().mean().detach()),
        k3_clipped_fraction=float((raw_k3 > 10).float().mean().detach()),
        masked_branch_has_gradient=False, masked_entropy_has_gradient=False,
        tokens=clean.numel())
    return addition, diagnostics
