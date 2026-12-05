"""Four-action bbox-choice policy and one-update, on-policy GRPO objective.

Actions are single next-token labels A--D, normalized over those four tokens.
No externally written completion is treated as a sampled policy response.
"""
from __future__ import annotations

import math

from runtime import VestRuntime, reset_rope


ACTION_LABELS = ("A", "B", "C", "D")
VERSION = "bbox-choice-categorical-grpo-v1"


def _validate_distribution(log_probs, name):
    """Reject malformed/nonfinite or non-normalized four-action log probabilities."""
    import torch
    if not isinstance(log_probs, torch.Tensor) or log_probs.shape != (4,) or not log_probs.is_floating_point():
        raise ValueError(f"{name} must be a floating four-action tensor")
    if not torch.isfinite(log_probs).all():
        raise FloatingPointError(f"{name} contains nonfinite action log probabilities")
    if not torch.allclose(torch.logsumexp(log_probs.detach().double(), dim=0),
                          torch.zeros((), dtype=torch.float64, device=log_probs.device), atol=1e-5, rtol=0):
        raise ValueError(f"{name} must be normalized over exactly four actions")


class ChoiceRuntime(VestRuntime):
    """Reuse pinned image/LoRA loading while exposing only a categorical A--D policy."""

    def __init__(self, config, initial_adapter=None, log=None):
        """Load SFT policy/reference and verify distinct literal single-token actions."""
        initial_adapter = initial_adapter or config.get("initial_adapter_path")
        super().__init__(config, stage="grpo", initial_adapter=initial_adapter, log=log)
        tokenizer = self.processor.tokenizer
        action_ids = []
        for label in ACTION_LABELS:
            encoded = tokenizer.encode(label, add_special_tokens=False)
            if len(encoded) != 1 or tokenizer.decode(encoded, skip_special_tokens=False) != label:
                self.close()
                raise ValueError(f"Action {label!r} must encode/decode as exactly one literal token")
            if encoded[0] in tokenizer.all_special_ids:
                self.close()
                raise ValueError("A categorical action must not be a special token")
            action_ids.append(int(encoded[0]))
        if len(set(action_ids)) != 4:
            self.close()
            raise ValueError("All four action token IDs must be distinct")
        self.action_ids = tuple(action_ids)
        self.action_labels = ACTION_LABELS
        # Train mode enables checkpointing. The inherited runtime explicitly
        # rejects every nonzero dropout, so no-grad sampling uses the same policy.
        self.model.train()
        self.reference.eval()
        self._emit("choice_runtime_ready", version=VERSION, action_labels=list(ACTION_LABELS),
                   action_ids=list(self.action_ids), normalization="four_action_log_softmax",
                   rollout="on_policy_categorical_with_replacement", reference="frozen_initial_sft",
                   policy_mode="train_zero_dropout", answer_tokens=1)

    def distribution(self, policy_row, reference=False):
        """Return normalized next-token A--D log probabilities from image and prompt.

        The inherited prefix builder validates image bytes and never forwards GT
        reference fields. Policy gradients follow the caller's outer grad mode;
        the frozen reference always runs without gradients. Sampling and the loss
        must both use this distribution, not full-vocabulary token probabilities.
        """
        self._check_open()
        torch = self.torch
        model = self.reference if reference else self.model
        if model is None:
            raise ValueError("A frozen SFT reference is required for bbox-choice GRPO")
        if reference:
            model.eval()
        else:
            model.train()
        prefix = self.prefix(policy_row)
        reset_rope(model)
        with torch.set_grad_enabled(not reference and torch.is_grad_enabled()):
            output = model(**prefix, use_cache=False, logits_to_keep=1)
            if output.logits.ndim != 3 or output.logits.shape[:2] != (1, 1):
                raise ValueError("Expected exactly one next-token vocabulary distribution")
            action_ids = torch.tensor(self.action_ids, dtype=torch.long, device=output.logits.device)
            log_probs = output.logits[0, -1].index_select(0, action_ids).float().log_softmax(dim=0)
        _validate_distribution(log_probs, "policy" if not reference else "reference")
        return log_probs


def sample_actions(log_probs, seed, count=4):
    """Sample independent actions with replacement using an isolated CPU RNG.

    Counts and duplicates follow the policy probabilities: no positive/negative
    quota or forced candidate coverage is imposed. The result is a CPU LongTensor
    of action indices 0--3, not vocabulary token IDs. Global RNG state is untouched.
    """
    import torch
    _validate_distribution(log_probs, "sampling policy")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Sampling seed must be an integer in [0, 2**63)")
    if type(count) is not int or count < 1:
        raise ValueError("The sample count must be a positive integer")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    probabilities = log_probs.detach().to(device="cpu", dtype=torch.float64).exp()
    return torch.multinomial(probabilities, count, replacement=True, generator=generator)


def choice_grpo_loss(log_probs, ref_log_probs, actions, rewards, beta=0.02, epsilon=1e-6):
    """Use sampled-action group advantages plus the exact four-action reference KL.

    ``rewards`` contains one IoU per sampled action, in the same order as
    ``actions``; it is not the four-candidate reward lookup table. Rollout and
    likelihood forward must precede exactly one optimizer update (mu=1), with
    unchanged weights and zero dropout. Consequently old=log_probs.detach and
    the importance ratio is one in value, while retaining the policy gradient.
    Clipping is inactive at this single-update point; no entropy bonus is added.
    """
    import torch
    _validate_distribution(log_probs, "policy")
    _validate_distribution(ref_log_probs, "reference")
    if ref_log_probs.requires_grad:
        raise ValueError("Reference action probabilities must be detached/frozen")
    if ref_log_probs.device != log_probs.device:
        raise ValueError("Policy and reference probabilities must be on the same device")
    if type(beta) not in (int, float) or not math.isfinite(beta) or beta < 0:
        raise ValueError("KL beta must be finite and nonnegative")
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Advantage epsilon must be finite and positive")
    if not isinstance(actions, torch.Tensor) or actions.dtype != torch.long or actions.ndim != 1 or len(actions) < 2:
        raise ValueError("Actions must be a one-dimensional LongTensor with at least two samples")
    if ((actions < 0) | (actions >= 4)).any():
        raise ValueError("Sampled actions must index the four candidates")
    if isinstance(rewards, torch.Tensor) and rewards.requires_grad:
        raise ValueError("IoU rewards must be fixed observations, not differentiable predictions")
    observed = torch.as_tensor(rewards, dtype=torch.float64, device=log_probs.device)
    if observed.shape != actions.shape or not torch.isfinite(observed).all() or ((observed < 0) | (observed > 1)).any():
        raise ValueError("Each sampled action requires one finite IoU reward in [0, 1]")
    mean = observed.mean()
    std = observed.std(unbiased=False)
    zero_variance = bool(std == 0)
    advantages = torch.zeros_like(observed) if zero_variance else (observed - mean) / (std + epsilon)
    selected = log_probs.index_select(0, actions.to(device=log_probs.device))
    ratios = torch.exp(selected - selected.detach())
    policy_loss = -(ratios * advantages).mean()
    # Normalize again in float64 solely to remove float32 summation roundoff.
    # This represents the same categorical probabilities used by multinomial.
    p_log = log_probs.double() - torch.logsumexp(log_probs.double(), dim=0)
    q_log = ref_log_probs.detach().double() - torch.logsumexp(ref_log_probs.detach().double(), dim=0)
    probabilities = p_log.exp()
    kl = (probabilities * (p_log - q_log)).sum()
    if not torch.isfinite(kl) or float(kl.detach()) < -1e-12:
        raise FloatingPointError("Exact categorical KL must be finite and nonnegative")
    loss = policy_loss + beta * kl
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite bbox-choice GRPO loss")
    coverage = torch.bincount(actions.detach().cpu(), minlength=4)
    audit = {
        "loss": float(loss.detach()), "policy_loss": float(policy_loss.detach()), "kl": float(kl.detach()),
        "entropy": float(-(probabilities * p_log).sum().detach()),
        "action_probabilities": probabilities.detach().cpu().tolist(),
        "reference_probabilities": q_log.exp().detach().cpu().tolist(),
        "sampled_actions": actions.detach().cpu().tolist(), "action_counts": coverage.tolist(),
        "action_coverage": int((coverage > 0).sum()), "group_size": len(actions),
        "rewards": observed.detach().cpu().tolist(), "reward_mean": float(mean),
        "reward_std": float(std), "reward_variance": float(std.square()),
        "zero_variance": zero_variance, "advantages": advantages.detach().cpu().tolist(),
        "nonzero_advantages": int((advantages != 0).sum()), "advantage_std_ddof": 0,
        "old_policy_mode": "current_detach_mu1", "policy_updates_per_rollout": 1,
        "clip_fraction": 0.0, "clipping_active": False, "entropy_bonus": 0.0,
        "kl_mode": "exact_four_action_categorical",
    }
    return loss, audit
