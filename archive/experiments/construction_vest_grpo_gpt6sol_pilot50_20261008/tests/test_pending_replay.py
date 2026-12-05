"""Verify real CPU tensors and RNG when a paid-judge transaction is retried."""
import importlib.util
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import train_window
from legacy import ProfileJudge


@unittest.skipUnless(importlib.util.find_spec("torch"), "Server CPU Torch required")
class PendingReplayTests(unittest.TestCase):
    """A cached rollout must reproduce update and post-sampling RNG, not call again."""

    def test_cached_transaction_preserves_update_and_rng(self):
        """Crash/retry cached token text remains exactly the same optimizer input."""
        import torch
        class TinyRuntime:
            """Supply CPU likelihoods so this exercises real gradients without a VLM."""
            def __init__(self):
                """Use identical initial policy weights in both transaction attempts."""
                self.torch, self.model = torch, torch.nn.Linear(1, 1, bias=False)
                self.model.weight.data.fill_(.1)
                self.processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids, **kw: ','.join(map(str, ids.tolist()))))
                self.calls = 0
            def parameters(self):
                """One CPU parameter is sufficient to test accepted updates."""
                return list(self.model.parameters())
            def scope_audit(self, gradients=False):
                """The real VLM scope is covered separately; this fixture is CPU only."""
                return {}
            def sample(self, row, seed, count):
                """Consume actual RNG, exercising the stored post-sampler state."""
                self.calls += 1; random.seed(seed); torch.manual_seed(seed)
                result = []
                for i in range(count):
                    ids = torch.randint(0, 5, (3,))
                    result.append(dict(ids=ids, text=self.processor.tokenizer.decode(ids), tokens=3, seed=seed,
                                       terminated=True, hit_token_budget=False, candidate_index=i))
                return result
            def prefix(self, row):
                """No image/model load is needed to test retry transaction behavior."""
                return {}
            def response_log_probs(self, prefix, ids, reference=False):
                """Token-dependent likelihoods produce a finite, nontrivial gradient."""
                if reference: return torch.full((3,), -.8)
                return -torch.nn.functional.softplus(self.model.weight.reshape(()) * (ids.float() + 1))
        def score_group(reference, texts, question, judge, weights, size):
            """Use fixture advantages, separate from the image semantic judge."""
            return dict(rewards=[{}] * 4, advantages=[-1., -.5, .5, 1.], zero_variance=False,
                        zero_variance_by_component={}, mean=0., std=1.)
        config = dict(stage="grpo", seed=77, num_generations=4, reward_weights={}, beta=.02, clip=.2, max_grad_norm=1.)
        row = dict(id="image_one", prompt="question", reference={})
        modules = {"reward_rules": SimpleNamespace(score_group=score_group)}
        with tempfile.TemporaryDirectory() as folder, patch("train.model_fingerprint", return_value="same_parent"), \
                patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "max_memory_allocated", return_value=0), \
                patch.object(torch.cuda, "max_memory_reserved", return_value=0), patch.object(torch.cuda, "is_available", return_value=False):
            a = TinyRuntime(); first = train_window(a, [row], config, torch.optim.AdamW(a.parameters(), lr=.01), 1,
                                                    modules, ProfileJudge(), folder, "identity")
            expected_rng = torch.get_rng_state().clone(); expected_python = random.getstate()
            b = TinyRuntime(); second = train_window(b, [row], config, torch.optim.AdamW(b.parameters(), lr=.01), 1,
                                                     modules, ProfileJudge(), folder, "identity")
            self.assertEqual(a.calls, 1); self.assertEqual(b.calls, 0)
            self.assertTrue(torch.equal(a.model.weight, b.model.weight))
            self.assertEqual(first["records"], second["records"])
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
            self.assertEqual(expected_python, random.getstate())


if __name__ == "__main__":
    unittest.main()
