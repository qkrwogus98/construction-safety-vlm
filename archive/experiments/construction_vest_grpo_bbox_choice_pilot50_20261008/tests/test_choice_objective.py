"""Meaningful CPU checks for on-policy bbox selection and categorical GRPO."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from choice_runtime import choice_grpo_loss, sample_actions


class ChoiceObjectiveTests(unittest.TestCase):
    """Check learning direction, zero signal, reference KL, and sampled behavior."""

    def test_reward_gradient_favors_higher_iou(self):
        """An actual optimizer direction raises the best box's selection probability."""
        logits = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        log_probs = logits.log_softmax(0)
        before = log_probs.exp().detach()
        loss, audit = choice_grpo_loss(log_probs, log_probs.detach(), torch.arange(4), [0, 0.25, 0.5, 1], beta=0)
        loss.backward()
        after = (logits.detach() - 0.1 * logits.grad).softmax(0)
        self.assertGreater(float(after[3]), float(before[3]))
        self.assertLess(float(after[0]), float(before[0]))
        self.assertEqual(audit["group_size"], 4)
        self.assertEqual(audit["action_counts"], [1, 1, 1, 1])
        self.assertAlmostEqual(sum(audit["advantages"]), 0, places=12)
        self.assertLess(audit["advantages"][0], 0)
        self.assertGreater(audit["advantages"][3], 0)

    def test_equal_rewards_supply_no_policy_gradient(self):
        """Identical rewards do not create an invented coordinate learning signal."""
        logits = torch.tensor([-1.0, 0.5, 0.1, 0.3], requires_grad=True)
        log_probs = logits.log_softmax(0)
        loss, audit = choice_grpo_loss(log_probs, log_probs.detach(), torch.tensor([0, 1, 1, 3]), [0.4] * 4, beta=0)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))
        self.assertTrue(audit["zero_variance"])
        self.assertEqual(audit["advantages"], [0.0] * 4)
        self.assertEqual(audit["nonzero_advantages"], 0)

    def test_exact_kl_matches_categorical_and_pulls_toward_reference(self):
        """Zero reward variation still permits a correctly directed reference KL term."""
        logits = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64, requires_grad=True)
        log_probs = logits.log_softmax(0)
        reference = torch.zeros(4, dtype=torch.float64).log_softmax(0)
        loss, audit = choice_grpo_loss(log_probs, reference, torch.tensor([0, 0, 1, 3]), [0.0] * 4, beta=1.0)
        expected = torch.distributions.kl_divergence(torch.distributions.Categorical(logits=log_probs),
                                                   torch.distributions.Categorical(logits=reference))
        self.assertGreaterEqual(audit["kl"], 0)
        self.assertAlmostEqual(audit["kl"], float(expected), places=12)
        loss.backward()
        self.assertGreater(float(logits.grad[0]), 0)
        self.assertEqual(audit["policy_loss"], 0)

    def test_identical_policy_reference_kl_is_zero(self):
        """The initial SFT policy/reference pair has zero exact categorical KL."""
        log_probs = torch.tensor([0.0, 1, -0.5, 2], dtype=torch.float64).log_softmax(0)
        _, audit = choice_grpo_loss(log_probs, log_probs.detach(), torch.tensor([0, 1, 2, 3]), [0, 0.2, 0.3, 1])
        self.assertEqual(audit["kl"], 0.0)

    def test_reference_requires_grad_is_rejected(self):
        """A mistakenly trainable reference cannot silently receive policy updates."""
        policy = torch.zeros(4, requires_grad=True).log_softmax(0)
        reference = torch.zeros(4, requires_grad=True).log_softmax(0)
        with self.assertRaisesRegex(ValueError, "detached/frozen"):
            choice_grpo_loss(policy, reference, torch.arange(4), [0, 0, 0, 1])

    def test_sampling_is_reproducible_without_global_rng_side_effects(self):
        """An explicit per-prompt seed preserves replay and leaves other RNG users alone."""
        log_probs = torch.tensor([0.1, 0.2, 0.3, 0.4]).log()
        state = torch.get_rng_state().clone()
        first = sample_actions(log_probs, 1234)
        second = sample_actions(log_probs, 1234)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(first.shape, (4,))
        self.assertEqual(first.dtype, torch.long)
        self.assertEqual(first.device.type, "cpu")

    def test_sampling_matches_policy_and_is_not_forced_coverage(self):
        """Empirical frequencies follow probabilities rather than one-box-each quotas."""
        probabilities = torch.tensor([0.05, 0.15, 0.30, 0.50], dtype=torch.float64)
        samples = sample_actions(probabilities.log(), 98765, count=40000)
        observed = torch.bincount(samples, minlength=4).double() / len(samples)
        self.assertTrue(torch.allclose(observed, probabilities, atol=0.012, rtol=0))
        concentrated = torch.tensor([1 - 3e-12, 1e-12, 1e-12, 1e-12], dtype=torch.float64).log()
        self.assertEqual(sample_actions(concentrated, 7).tolist(), [0, 0, 0, 0])

    def test_joint_candidate_permutation_preserves_loss(self):
        """Renaming candidate labels does not change rewards or the GRPO objective."""
        policy = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64).log()
        reference = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64).log()
        actions = torch.tensor([0, 3, 3, 1])
        rewards = [0.1, 0.9, 0.9, 0.3]
        permutation = torch.tensor([2, 0, 3, 1])
        inverse = torch.argsort(permutation)
        original, _ = choice_grpo_loss(policy, reference, actions, rewards)
        renamed, _ = choice_grpo_loss(policy[permutation], reference[permutation], inverse[actions], rewards)
        self.assertAlmostEqual(float(original), float(renamed), places=12)

    def test_rejects_full_vocab_or_invalid_reward_contract(self):
        """Reject unnormalized vocabulary likelihoods and mismatched sampled rewards."""
        normalized = torch.zeros(4).log_softmax(0)
        with self.assertRaisesRegex(ValueError, "normalized"):
            sample_actions(normalized - 3.0, 12)
        with self.assertRaisesRegex(ValueError, "finite IoU"):
            choice_grpo_loss(normalized, normalized, torch.tensor([0, 1, 2, 3]), [0.0, 1.1, 0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "finite IoU"):
            choice_grpo_loss(normalized, normalized, torch.tensor([0, 1, 2, 3]), [0.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
