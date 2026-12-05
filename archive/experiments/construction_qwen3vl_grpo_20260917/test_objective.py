"""CPU gradient and alignment checks; actual Qwen/CUDA resume is tested separately."""
import unittest
import torch
from objective import grpo_loss, selected_log_probs


class ObjectiveTest(unittest.TestCase):
    """Check signs, masks-by-construction and reference-gradient isolation."""
    def test_positive_advantage_increases_likelihood(self):
        """Gradient descent should increase selected log probabilities."""
        current = torch.tensor([-.8, -1.2], requires_grad=True)
        old = current.detach().clone().requires_grad_()
        ref = current.detach().clone().requires_grad_()
        loss, _ = grpo_loss(current, old, ref, 1.0)
        loss.backward()
        self.assertTrue(bool((current.grad < 0).all()))
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)

    def test_negative_advantage_decreases_likelihood(self):
        """Incorrect relative responses get the opposite update direction."""
        cur = torch.tensor([-.8, -1.2], requires_grad=True)
        loss, _ = grpo_loss(cur, cur.detach(), cur.detach(), -1)
        loss.backward()
        self.assertTrue(bool((cur.grad > 0).all()))

    def test_zero_advantage_and_equal_reference(self):
        """No reward difference and no policy drift produce exactly zero gradient."""
        cur = torch.tensor([-.8, -1.2], requires_grad=True)
        loss, _ = grpo_loss(cur, cur.detach(), cur.detach(), 0)
        loss.backward()
        self.assertEqual(float(loss), 0)
        self.assertTrue(torch.equal(cur.grad, torch.zeros_like(cur)))

    def test_selected_probs(self):
        """Gathered token scores equal a direct log-softmax calculation."""
        x = torch.tensor([[[1., 2., 3.], [3., 2., 1.]]], requires_grad=True)
        targets = torch.tensor([[2, 0]])
        expected = x.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        self.assertTrue(torch.allclose(selected_log_probs(x, targets), expected))

    def test_clipping(self):
        """Positive advantage stops increasing probability beyond upper clipping."""
        cur = torch.tensor([-.1], requires_grad=True)
        old = torch.tensor([-1.])
        loss, _ = grpo_loss(cur, old, cur.detach(), 1, beta=0)
        loss.backward()
        self.assertEqual(float(cur.grad), 0)


if __name__ == "__main__":
    unittest.main()
