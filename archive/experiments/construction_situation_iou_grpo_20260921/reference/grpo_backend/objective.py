"""Small, independently testable GRPO objective and assistant-only CE helpers."""
import torch
import torch.nn.functional as F


def selected_log_probs(logits, tokens):
    """Return fp32 log probabilities for already aligned target tokens."""
    return -F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                            tokens.reshape(-1), reduction="none").reshape(tokens.shape)


def grpo_loss(current, old, reference, advantage, clip=0.2, beta=0.02):
    """Compute one completion's token-mean clipped surrogate plus sampled KL.

    All tensors contain only response tokens, including EOS and excluding padding.
    Old/reference probabilities are constants. This is sequence-normalized GRPO,
    with one update per fresh rollout group, not a value-network PPO trainer.
    """
    log_ratio = current - old.detach()
    delta = reference.detach() - current
    if max(float(log_ratio.detach().abs().max()), float(delta.detach().abs().max())) > 20:
        raise FloatingPointError("Policy log-ratio divergence exceeds safety bound")
    ratio = log_ratio.exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    kl = delta.exp() - delta - 1
    loss = (-surrogate + beta * kl).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite GRPO loss")
    return loss, dict(kl=float(kl.detach().mean()),
                      clipped_fraction=float((ratio.detach().sub(1).abs() > clip).float().mean()))
