"""Exercise the real optimizer window with an analytic CPU policy and no GPU."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import optimized_runtime as rt
from papo_objective import papo_loss


class ToyPolicy(torch.nn.Module):
    """Expose a differentiable selected-token likelihood with a visible image effect."""

    def __init__(self, trainable=True):
        """Give policy and reference independent scalar storage."""
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.3, dtype=torch.float64),
                                         requires_grad=trainable)


def likelihood(model, prefix, ids):
    """Return negative log probabilities with nontrivial clean and masked derivatives."""
    return -torch.nn.functional.softplus(model.weight + ids.to(torch.float64) * .03
                                         - prefix['pixel_values'].mean())


class RuntimeTests(unittest.TestCase):
    """Catch an auxiliary objective that is logged but omitted from actual backward."""

    def setUp(self):
        """Create two prompts and four unequal-length completions per prompt."""
        self.config = json.loads((ROOT / 'configs/papo_3epoch_1024.json').read_text())
        self.config.update(max_new_tokens=20, max_grad_norm=100.)
        self.rows = [{'id': 'A', 'scenario': 'S'}, {'id': 'B', 'scenario': 'S'}]
        self.samples = [(torch.tensor(list(range(1, n)) + [9]), f'answer-{n}', True)
                        for n in (2, 3, 4, 5)]
        self.calls = []
        self.logs = []
        self.loss_checks = []
        self.prefix = {'input_ids': torch.tensor([[1, 2]]),
                       'pixel_values': torch.ones(2, dtype=torch.float64)}
        outer = self

        def response_log_probs(model, prefix, ids, max_length):
            """Record branch, exact tokens, and autograd state for every real call."""
            outer.calls.append((model, tuple(ids.tolist()), float(prefix['pixel_values'].mean()),
                                torch.is_grad_enabled()))
            return likelihood(model, prefix, ids)

        def rl_loss(current, old, reference, advantage, clip, beta):
            """Keep a zero GRPO graph so only an actually connected PAPO loss can train."""
            outer.loss_checks.append((old.requires_grad, reference.requires_grad, advantage))
            return current.sum() * 0., {'rl_loss': 0.}

        self.backend = types.SimpleNamespace(prompt_inputs=lambda *_: copy.deepcopy(self.prefix),
                                             response_log_probs=response_log_probs)
        self.runtime = (self.backend, rl_loss, None, None, None, lambda *_args, **_kwargs: None, None, None)

    def patched_runtime(self):
        """Map CUDA moves to CPU without changing the optimizer-window implementation."""
        stack = ExitStack()
        original_to = torch.Tensor.to

        def cpu_to(tensor, *args, **kwargs):
            """Rewrite only requested CUDA devices; preserve dtype and other to options."""
            if args and str(args[0]).startswith('cuda'):
                args = ('cpu',) + args[1:]
            if 'device' in kwargs and str(kwargs['device']).startswith('cuda'):
                kwargs = dict(kwargs, device='cpu')
            return original_to(tensor, *args, **kwargs)

        def sample(model, *_args):
            """Mimic sampling's eval mode and return detached fixed CPU token sequences."""
            model.eval()
            return [(ids.clone(), answer, end) for ids, answer, end in self.samples]

        def masked_inputs(*_args):
            """Perturb only visual content, with identical prompt tokens."""
            prefix = copy.deepcopy(self.prefix)
            prefix['pixel_values'].fill_(.2)
            return prefix, {'selection_sha256': 'toy-mask'}

        def rewards(*_args):
            """Make all advantages zero, isolating the added perception gradient."""
            return dict(assessment=1., structure=1., object_iou=.7, situation_iou=.8)

        stack.enter_context(mock.patch.object(torch.Tensor, 'to', cpu_to))
        stack.enter_context(mock.patch.object(torch.cuda, 'synchronize'))
        stack.enter_context(mock.patch.object(rt, 'sample_group', sample))
        stack.enter_context(mock.patch.object(rt, 'score_components', rewards))
        stack.enter_context(mock.patch.object(rt, 'masked_prompt_inputs', masked_inputs))
        stack.enter_context(mock.patch.dict(rt.baseline_window().__globals__,
                                           {'sample_group': sample, 'score_components': rewards}))
        return stack

    def run_window(self, enabled=True, direct_baseline=False):
        """Run one true optimizer update without changing global RNG or model assets."""
        model, reference = ToyPolicy(), ToyPolicy(False)
        config = copy.deepcopy(self.config)
        config['papo']['enabled'] = enabled
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        window = rt.baseline_window() if direct_baseline else rt.optimizer_window
        with self.patched_runtime():
            result = window(model, reference, None, self.rows, self.runtime, None, config,
                            {'max_length': 100}, optimizer, 1, lambda *_: None,
                            lambda event, **fields: self.logs.append((event, fields)))
        return model, reference, result

    def test_combined_loss_changes_parameters_with_exact_response_mean_gradient(self):
        """Unlike the upstream rebinding bug, PAPO must affect the optimizer update."""
        expected_model = ToyPolicy()
        masked_prefix = copy.deepcopy(self.prefix)
        masked_prefix['pixel_values'].fill_(.2)
        expected_terms = []
        for _row in self.rows:
            for ids, _answer, _end in self.samples:
                clean = likelihood(expected_model, self.prefix, ids)
                masked = likelihood(expected_model, masked_prefix, ids).detach()
                expected_terms.append(papo_loss(clean, masked, self.config['papo'])[0])
        expected_loss = torch.stack(expected_terms).mean()
        expected_grad, = torch.autograd.grad(expected_loss, expected_model.weight)
        expected_weight = expected_model.weight.detach() - .1 * expected_grad
        model, reference, (records, losses, norm, audit, timing) = self.run_window()
        torch.testing.assert_close(model.weight, expected_weight, rtol=0, atol=1e-15)
        self.assertNotEqual(float(model.weight), .3)
        self.assertIsNone(reference.weight.grad)
        self.assertEqual(len(records), 2)
        self.assertEqual(audit['responses'], 8)
        self.assertAlmostEqual(sum(losses) / len(losses), float(expected_loss), places=14)
        self.assertTrue(all(not old and not ref and advantage == 0
                            for old, ref, advantage in self.loss_checks))
        self.assertEqual(audit['papo']['reduction'], 'mean_responses(mean_actual_response_tokens)')

    def test_same_generated_tokens_used_in_frozen_masked_and_clean_branches(self):
        """There is one clean rollout group; masked inputs never sample another answer."""
        model, reference, _result = self.run_window()
        clean_calls = [call for call in self.calls if call[0] is model and call[2] == 1.]
        masked_calls = [call for call in self.calls if call[0] is model and call[2] == .2]
        reference_calls = [call for call in self.calls if call[0] is reference]
        expected_ids = [tuple(ids.tolist()) for _row in self.rows for ids, _, _ in self.samples]
        self.assertEqual([call[1] for call in clean_calls], expected_ids)
        self.assertEqual([call[1] for call in masked_calls], expected_ids)
        self.assertEqual([call[1] for call in reference_calls], expected_ids)
        self.assertTrue(all(call[3] for call in clean_calls))
        self.assertTrue(all(not call[3] for call in masked_calls + reference_calls))

    def test_disabled_papo_equals_frozen_g2_window(self):
        """The disabled control executes the frozen baseline with identical updates."""
        model, _reference, actual = self.run_window(enabled=False)
        baseline, _reference, expected = self.run_window(enabled=False, direct_baseline=True)
        torch.testing.assert_close(model.weight, baseline.weight, rtol=0, atol=0)
        self.assertEqual(actual[:4], expected[:4])
        self.assertEqual(float(model.weight), .3)
        self.assertTrue(all(call[2] == 1. for call in self.calls))

    def test_trim_completion_includes_first_eos_and_removes_padding(self):
        """An EOS that also serves as padding must contribute once, never repeatedly."""
        result, terminated = rt.trim_completion(torch.tensor([4, 5, 9, 9, 9]), [9, 10])
        self.assertEqual(result.tolist(), [4, 5, 9])
        self.assertTrue(terminated)
        result, terminated = rt.trim_completion(torch.tensor([4, 5, 6]), [9, 10])
        self.assertEqual(result.tolist(), [4, 5, 6])
        self.assertFalse(terminated)


if __name__ == '__main__':
    unittest.main(verbosity=2)
