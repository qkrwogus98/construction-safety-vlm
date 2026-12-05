"""Single-update GRPO loss; reward composition lives in the pinned VEST adapter."""
from __future__ import annotations


def grpo_loss(current, reference, advantage, beta, clip):
    """Keep task advantage and a positive fixed-reference KL cost separate.

    Sampling and this forward occur before one optimizer update (mu=1), with
    dropout disabled. Therefore old=current.detach is an equivalent old-policy
    probability, without another policy forward. The reference is NOT old.
    """
    import torch
    if current.ndim != 1 or current.numel() == 0 or reference.shape != current.shape:
        raise ValueError("Expected equal nonempty response-token vectors")
    if reference.requires_grad or not (0 <= beta and 0 < clip < 1):
        raise ValueError("Frozen reference and valid beta/clip are required")
    if not torch.isfinite(current).all() or not torch.isfinite(reference).all():
        raise FloatingPointError("Nonfinite response log probabilities")
    adv = torch.as_tensor(advantage, dtype=torch.float32, device=current.device)
    if adv.ndim != 0 or not torch.isfinite(adv):
        raise ValueError("One finite sequence advantage required")
    ratio = torch.exp(current - current.detach())
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    delta = reference.detach() - current
    # expm1 avoids cancellation close to zero. Overflow fails the transaction;
    # no silent clamp changes the objective and no optimizer update is accepted.
    kl = torch.expm1(delta) - delta
    loss = (-surrogate + beta * kl).mean()
    if not torch.isfinite(loss) or not torch.isfinite(kl).all():
        raise FloatingPointError("Nonfinite GRPO loss or KL estimator")
    return loss, {"policy_loss": float((-surrogate).mean().detach()),
                  "kl": float(kl.mean().detach()), "loss": float(loss.detach()),
                  "clip_fraction": float(((ratio - 1).abs() > clip).float().mean().detach()),
                  "tokens": current.numel(), "old_policy_mode": "current_detach_mu1"}


def serialize_sample(sample):
    """Persist sampled IDs, including EOS, without retaining GPU tensors."""
    return {k: (v.tolist() if k == "ids" else v) for k, v in sample.items()}


def replay_signature(records):
    """Compare actual token IDs/order, not text re-encoding or rounded losses."""
    return [{"id": r["id"], "generated_ids": [s["generated_ids"] for s in r.get("responses", [])]}
            for r in records]
