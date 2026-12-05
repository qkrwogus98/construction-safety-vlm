"""Keep finite GRPO/KL computations; do not reject a valid log gap by magnitude."""
import torch


def _finite(name, value):
    """Reject nonfinite inputs before an optimizer can receive invalid gradients."""
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f'Nonfinite {name} in GRPO objective')


def grpo_loss(current, old, reference, advantage, clip=0.2, beta=0.02):
    """Use the original formula and reductions, with a wide-dtype overflow fallback.

    The former absolute-log-gap cutoff of 20 is diagnostic only. In particular,
    a large negative reference/current gap has a bounded exponential term and is
    not an overflow. Normal-range arithmetic remains the original fp32 path.
    No reward, probability ratio, KL value or gradient is silently clamped.
    """
    for name, value in [('current', current), ('old', old), ('reference', reference)]:
        _finite(name, value)
    advantage = torch.as_tensor(advantage, dtype=current.dtype, device=current.device)
    _finite('advantage', advantage)
    log_ratio = current - old.detach()
    delta = reference.detach() - current
    _finite('policy log ratio', log_ratio)
    _finite('reference log gap', delta)
    max_ratio = float(log_ratio.detach().max())
    max_delta = float(delta.detach().max())
    min_delta = float(delta.detach().min())
    # Keep exactly the original arithmetic until a positive exponent approaches
    # fp32 overflow. fp64 changes precision, never the mathematical objective.
    wide = max(max_ratio, max_delta) > 80.0
    work_ratio = log_ratio.double() if wide else log_ratio
    work_delta = delta.double() if wide else delta
    ratio = work_ratio.exp()
    kl = work_delta.exp() - work_delta - 1
    _finite('probability ratio', ratio)
    _finite('sampled KL', kl)
    surrogate = torch.minimum(ratio * advantage,
                              ratio.clamp(1 - clip, 1 + clip) * advantage)
    loss = (-surrogate + beta * kl).mean()
    _finite('GRPO loss', loss)
    return loss, dict(
        kl=float(kl.detach().mean()),
        clipped_fraction=float((ratio.detach().sub(1).abs() > clip).float().mean()),
        objective_numerics_version='finite_probability_v1',
        reference_log_gap_min=min_delta, reference_log_gap_max=max_delta,
        reference_abs_log_gap_gt20_tokens=int((delta.detach().abs() > 20).sum()),
        reference_log_gap_min_token_index=int(delta.detach().argmin()),
        reference_log_gap_max_token_index=int(delta.detach().argmax()),
        kl_max=float(kl.detach().max()), fp64_overflow_fallback=wide,
    )
