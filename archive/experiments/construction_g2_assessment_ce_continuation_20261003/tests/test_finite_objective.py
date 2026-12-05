"""Check mathematical identity and the repeated-failure cutoff independently."""
import importlib.util
from pathlib import Path
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    """Load immutable original and revised functions in separate module namespaces."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grpo_loss


OLD = load('original', ROOT / 'verification/original_objective.py')
NEW = load('revised', ROOT / 'finite_objective.py')


class FiniteObjectiveTests(unittest.TestCase):
    def test_normal_range_loss_and_gradient_are_identical(self):
        """Accepting a wider domain must not change any previously accepted result."""
        generator = torch.Generator().manual_seed(20260917)
        for advantage in [-2.0, 0.0, 1.7]:
            for beta in [0.0, 0.02]:
                current = -torch.rand(127, generator=generator) * 10
                old = current + torch.rand(127, generator=generator) - .5
                ref = current + torch.rand(127, generator=generator) * 10 - 5
                a = current.clone().requires_grad_()
                b = current.clone().requires_grad_()
                first, _ = OLD(a, old, ref, advantage, .2, beta)
                second, _ = NEW(b, old, ref, advantage, .2, beta)
                first.backward(); second.backward()
                self.assertTrue(torch.equal(first, second))
                self.assertTrue(torch.equal(a.grad, b.grad))

    def test_large_negative_reference_gap_is_finite(self):
        """A legitimate low reference probability must not kill training."""
        current = torch.tensor([-1., -2.], requires_grad=True)
        ref = torch.tensor([-26., -1002.])
        with self.assertRaises(FloatingPointError):
            OLD(current, current.detach(), ref, 1.0)
        loss, metrics = NEW(current, current.detach(), ref, 1.0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(bool(torch.isfinite(current.grad).all()))
        self.assertEqual(metrics['reference_abs_log_gap_gt20_tokens'], 2)
        self.assertFalse(metrics['fp64_overflow_fallback'])

    def test_large_positive_reference_gap_keeps_true_kl(self):
        """A positive gap uses its actual penalty, not a hidden KL cap."""
        current = torch.tensor([-26.], requires_grad=True)
        reference = torch.tensor([-1.])
        loss, metrics = NEW(current, current.detach(), reference, 0.0)
        expected = .02 * (torch.exp(torch.tensor(25.)) - 26.)
        self.assertTrue(torch.equal(loss, expected))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(current.grad).all()))
        self.assertGreater(metrics['kl'], 1e10)

    def test_fp64_avoids_fp32_exponent_overflow(self):
        """Widen only the exponent path; preserve finite true values above fp32 range."""
        current = torch.tensor([-91.], dtype=torch.float64, requires_grad=True)
        ref = torch.tensor([-1.], dtype=torch.float64)
        loss, metrics = NEW(current, current.detach(), ref, 0.0)
        loss.backward()
        self.assertTrue(metrics['fp64_overflow_fallback'])
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(bool(torch.isfinite(current.grad).all()))

    def test_nonfinite_inputs_still_fail(self):
        """Removing a magnitude cutoff must not permit NaN/Inf parameters or rewards."""
        for value in [float('nan'), float('inf'), -float('inf')]:
            for name in ['current', 'old', 'reference', 'advantage']:
                args = dict(current=torch.tensor([-1.], requires_grad=True),
                            old=torch.tensor([-1.]), reference=torch.tensor([-2.]), advantage=1.0)
                args[name] = value if name == 'advantage' else torch.tensor([value])
                with self.assertRaises(FloatingPointError):
                    NEW(**args)

    def test_unrepresentable_exponent_still_fails(self):
        """Actually unrepresentable KL is detected, rather than silently discarded."""
        with self.assertRaises(FloatingPointError):
            NEW(torch.tensor([-1001.]), torch.tensor([-1001.]), torch.tensor([-1.]), 1.0)

    def test_reference_gradient_is_detached(self):
        """The fixed SFT reference stays fixed in the revised function."""
        current = torch.tensor([-1.], requires_grad=True)
        reference = torch.tensor([-26.], requires_grad=True)
        loss, _ = NEW(current, current.detach(), reference, 1.0)
        loss.backward()
        self.assertIsNone(reference.grad)


if __name__ == '__main__':
    unittest.main()
