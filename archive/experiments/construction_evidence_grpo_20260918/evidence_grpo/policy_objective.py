"""Token-level GRPO objective used by the evidence-constrained smoke run."""

from __future__ import annotations

from typing import Any


def selected_log_probs(logits: Any, tokens: Any) -> Any:
    """Return fp32 log probabilities for response tokens aligned to ``logits``."""
    import torch.nn.functional as functional

    return -functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        tokens.reshape(-1),
        reduction="none",
    ).reshape(tokens.shape)


def grpo_loss(
    current: Any,
    old: Any,
    reference: Any,
    advantage: float,
    *,
    clip: float,
    beta: float,
) -> tuple[Any, dict[str, float]]:
    """Compute sequence-normalized clipped GRPO loss and sampled reverse KL."""
    import torch

    log_ratio = current - old.detach()
    delta = reference.detach() - current
    if max(float(log_ratio.detach().abs().max()), float(delta.detach().abs().max())) > 20:
        raise FloatingPointError("Policy log-ratio divergence exceeds safety bound")
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    kl = delta.exp() - delta - 1
    loss = (-surrogate + beta * kl).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite GRPO loss")
    return loss, {
        "kl": float(kl.detach().mean()),
        "clipped_fraction": float((ratio.detach().sub(1).abs() > clip).float().mean()),
    }

