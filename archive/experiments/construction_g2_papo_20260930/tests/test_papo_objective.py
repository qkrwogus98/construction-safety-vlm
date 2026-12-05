"""Numerical and derivative checks of the explicitly pinned PAPO adaptation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from papo_objective import papo_loss, validate_papo_config


def configuration(**overrides):
    """Load the experiment's published-code variant without duplicating defaults."""
    config = json.loads((ROOT / 'configs/papo_3epoch_1024.json').read_text())['papo']
    return config | overrides


def source_expression(clean, masked, config):
    """Evaluate the selected-token main-branch expression independently of helpers.

    The code ratio is masked/clean, and the masked forward is stop-gradient.
    This intentionally does not substitute the differently described paper ratio.
    """
    ratio_log = torch.clamp(masked.detach() - clean, min=-20, max=20)
    k3 = torch.clamp(torch.exp(ratio_log) - ratio_log - 1, min=-10, max=10)
    return (-config['gamma'] * k3 - config['eta_clean'] * clean
            - config['eta_masked'] * masked.detach()).sum() / clean.numel()


class PapoObjectiveTests(unittest.TestCase):
    """Catch sign, ratio direction, detach, clipping, and reduction regressions."""

    def test_values_and_gradients_equal_source_expression(self):
        """Both KL directions and clipped extremes must match the pinned formula."""
        config = configuration()
        clean = torch.tensor([-.2, -1.8, -.8, -1., -30.], dtype=torch.float64,
                             requires_grad=True)
        masked = torch.tensor([-2.5, -.3, -.8, -30., -.1], dtype=torch.float64,
                              requires_grad=True)
        actual, audit = papo_loss(clean, masked, config)
        expected = source_expression(clean, masked, config)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-15)
        actual_grad, = torch.autograd.grad(actual, clean)
        expected_grad, = torch.autograd.grad(expected, clean)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=1e-15)
        self.assertEqual(audit['tokens'], 5)
        self.assertEqual(audit['masked_branch_has_gradient'], False)
        self.assertGreater(audit['k3_clipped_fraction'], 0)

    def test_gradients_match_finite_difference(self):
        """Check the implemented loss derivative independently of torch's graph."""
        config = configuration(gamma=.2, eta_clean=.07, eta_masked=.03)
        clean = torch.tensor([-.4, -1.3, -2.], dtype=torch.float64, requires_grad=True)
        masked = torch.tensor([-1.2, -.2, -2.4], dtype=torch.float64)
        value, _ = papo_loss(clean, masked, config)
        grad, = torch.autograd.grad(value, clean)
        estimates = []
        for index in range(clean.numel()):
            plus, minus = clean.detach().clone(), clean.detach().clone()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            estimates.append((papo_loss(plus, masked, config)[0]
                              - papo_loss(minus, masked, config)[0]) / 2e-6)
        torch.testing.assert_close(grad, torch.stack(estimates), rtol=1e-6, atol=1e-10)

    def test_perception_pushes_apart_in_both_directions(self):
        """The original objective can suppress clean likelihood when masked is larger."""
        config = configuration(gamma=1., eta_clean=0., eta_masked=0.)
        clean = torch.tensor([-.2, -2.], dtype=torch.float64, requires_grad=True)
        masked = torch.tensor([-2., -.2], dtype=torch.float64)
        loss, _ = papo_loss(clean, masked, config)
        grad, = torch.autograd.grad(loss, clean)
        self.assertLess(float(grad[0]), 0)  # Gradient descent increases clean logp.
        self.assertGreater(float(grad[1]), 0)  # Gradient descent decreases clean logp.

    def test_masked_branch_and_masked_entropy_have_no_gradient(self):
        """Changing the detached entropy coefficient changes value, not learning."""
        clean = torch.tensor([-.5, -2.], dtype=torch.float64, requires_grad=True)
        masked = torch.tensor([-1., -.5], dtype=torch.float64, requires_grad=True)
        first, _ = papo_loss(clean, masked, configuration(eta_masked=0.))
        second, audit = papo_loss(clean, masked, configuration(eta_masked=5.))
        first_grad, first_masked = torch.autograd.grad(first, (clean, masked), allow_unused=True)
        second_grad, second_masked = torch.autograd.grad(second, (clean, masked), allow_unused=True)
        self.assertIsNone(first_masked)
        self.assertIsNone(second_masked)
        torch.testing.assert_close(first_grad, second_grad, rtol=0, atol=0)
        self.assertAlmostEqual(float((second - first).detach()), 5 * float(-masked.detach().mean()))
        self.assertFalse(audit['masked_entropy_has_gradient'])

    def test_identical_likelihoods_have_zero_perception_gradient(self):
        """When likelihoods coincide, only the clean sampled-NLL term has gradient."""
        config = configuration(gamma=.9, eta_clean=.04, eta_masked=.3)
        clean = torch.tensor([-1., -2.], dtype=torch.float64, requires_grad=True)
        loss, audit = papo_loss(clean, clean.detach().clone(), config)
        grad, = torch.autograd.grad(loss, clean)
        self.assertEqual(audit['perception_k3'], 0.)
        torch.testing.assert_close(grad, torch.full_like(clean, -.04 / 2), rtol=0, atol=0)

    def test_saturated_clipping_has_no_perception_gradient(self):
        """Large selected-token ratios must clip and cannot provide hidden gradients."""
        config = configuration(gamma=1., eta_clean=0., eta_masked=0.)
        clean = torch.tensor([-1., -40.], dtype=torch.float64, requires_grad=True)
        masked = torch.tensor([-40., -1.], dtype=torch.float64)
        loss, audit = papo_loss(clean, masked, config)
        grad, = torch.autograd.grad(loss, clean)
        self.assertEqual(float(loss), -10.)
        self.assertEqual(audit['delta_clipped_fraction'], 1.)
        self.assertEqual(audit['k3_clipped_fraction'], 1.)
        torch.testing.assert_close(grad, torch.zeros_like(clean), rtol=0, atol=0)

    def test_low_precision_input_computes_in_fp32(self):
        """The exponential must not overflow FP16 before the official clipping."""
        config = configuration()
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                clean = torch.tensor([-.5, -40.], dtype=dtype, requires_grad=True)
                masked = torch.tensor([-40., -.5], dtype=dtype)
                value, _ = papo_loss(clean, masked, config)
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(torch.isfinite(value))
                value.backward()
                self.assertTrue(torch.isfinite(clean.grad).all())

    def test_nonfinite_inputs_are_rejected_before_clamping(self):
        """Clipping must not hide broken model outputs as a finite loss."""
        for invalid in (float('nan'), float('inf'), -float('inf')):
            for branch in ('clean', 'masked'):
                with self.subTest(invalid=invalid, branch=branch):
                    clean, masked = torch.tensor([-1.]), torch.tensor([-2.])
                    (clean if branch == 'clean' else masked)[0] = invalid
                    with self.assertRaises(FloatingPointError):
                        papo_loss(clean, masked, configuration())

    def test_invalid_vector_and_probability_inputs_fail(self):
        """The caller must remove padding and supply same-sequence token vectors."""
        pairs = [(torch.empty(0), torch.empty(0)),
                 (torch.ones(2, 2) * -1, torch.ones(2, 2) * -1),
                 (torch.tensor([-1., -2.]), torch.tensor([-1.])),
                 (torch.tensor([.5]), torch.tensor([-1.]))]
        for clean, masked in pairs:
            with self.subTest(shape=clean.shape):
                with self.assertRaises(ValueError):
                    papo_loss(clean, masked, configuration())

    def test_configuration_rejects_unpinned_or_ambiguous_variants(self):
        """Explicit source, detach, and masking choices are an identity contract."""
        changes = [{'gamma': float('nan')}, {'gamma': -1}, {'gamma': True},
                   {'gamma': 0}, {'eta_clean': float('inf')}, {'masked_gradient': True},
                   {'source_commit': 'HEAD'}, {'variant': 'full_distribution_kl'},
                   {'mask_stage': 'after_processor'}, {'mask_ratio': 0},
                   {'mask_ratio': 1}, {'mask_patch_size': True}, {'enabled': 1}]
        for change in changes:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_papo_config(configuration(**change))
        config = copy.deepcopy(configuration())
        config['unknown_option'] = True
        with self.assertRaises(ValueError):
            validate_papo_config(config)

    def test_disabled_loss_cannot_accidentally_train(self):
        """Disabled PAPO must enter the frozen baseline path before this helper."""
        with self.assertRaises(ValueError):
            papo_loss(torch.tensor([-1.]), torch.tensor([-2.]), configuration(enabled=False))


if __name__ == '__main__':
    unittest.main(verbosity=2)
