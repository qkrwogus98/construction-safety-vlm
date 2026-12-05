"""Check the actual objective's sign/alignment independently of a VLM."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objective import grpo_loss, serialize_sample


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch CPU tests run in server venv")
class ObjectiveTests(unittest.TestCase):
    """A high-advantage response increases its probability; KL discourages drift."""

    def test_task_gradient_has_correct_sign(self):
        """Minimizing loss must increase log probability for a positive advantage."""
        import torch
        current = torch.tensor([-2.0, -1.0], requires_grad=True)
        loss, audit = grpo_loss(current, current.detach().clone(), 1.0, 0.02, 0.2)
        loss.backward()
        self.assertTrue((current.grad < 0).all())
        self.assertEqual(audit["clip_fraction"], 0.0)

    def test_positive_kl_cost_moves_toward_reference(self):
        """With no task signal, descent approaches the frozen reference."""
        import torch
        current = torch.tensor([-1.0, -3.0], requires_grad=True)
        reference = torch.tensor([-2.0, -2.0])
        loss, audit = grpo_loss(current, reference, 0.0, 0.1, 0.2)
        loss.backward()
        self.assertGreater(audit["kl"], 0)
        self.assertGreater(float(current.grad[0]), 0)
        self.assertLess(float(current.grad[1]), 0)

    def test_nonfinite_is_not_an_optimizer_observation(self):
        """Overflow must fail, never be silently clipped to an altered objective."""
        import torch
        with self.assertRaises(FloatingPointError):
            grpo_loss(torch.tensor([-1000.0], requires_grad=True), torch.tensor([0.0]), 1.0, .02, .2)

    def test_shape_and_reference_grad_are_rejected(self):
        """Prevent answer-token misalignment and an accidentally trained reference."""
        import torch
        current = torch.tensor([-1.0], requires_grad=True)
        with self.assertRaises(ValueError):
            grpo_loss(current, current, 1.0, .02, .2)
        with self.assertRaises(ValueError):
            grpo_loss(current, torch.zeros(2), 1.0, .02, .2)


if __name__ == "__main__":
    unittest.main()
