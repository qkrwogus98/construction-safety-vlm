"""Check the real GRPO backend plus PAPO with a differentiable CPU policy."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import optimized_runtime as runtime_module
from core import batch_advantages
import test_papo_runtime as fixtures


class RealBackendObjectiveTests(unittest.TestCase):
    """Do not replace the GRPO term with the zero-loss stub used by unit fixtures."""

    def test_grpo_reference_kl_and_papo_share_the_actual_backward_graph(self):
        """Compare the real combined update with an explicit FP64 CPU derivative."""
        config = json.loads((ROOT / 'configs/papo_3epoch_1024.json').read_text())
        backend = Path(os.environ.get('PAPO_BACKEND_PATH', config['training_backend']))
        objective_path = backend / 'objective.py'
        if not objective_path.is_file():
            self.skipTest(f'Actual GRPO backend is unavailable: {objective_path}; run on the server or set PAPO_BACKEND_PATH')
        spec = importlib.util.spec_from_file_location('papo_review_actual_backend_objective', objective_path)
        objective = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(objective)

        fixture = fixtures.RuntimeTests()
        fixture.setUp()
        config = fixture.config
        rewards = [dict(assessment=float(index % 2), structure=1.,
                        object_iou=.25 + .1 * index, situation_iou=.75 - .1 * index)
                   for index in range(4)]
        advantages, _, _ = batch_advantages([rewards, rewards], config['arm'], config['reward_weights'])
        self.assertTrue(any(value != 0. for group in advantages for value in group))
        model, reference, expected = fixtures.ToyPolicy(), fixtures.ToyPolicy(False), fixtures.ToyPolicy()
        with torch.no_grad():
            reference.weight.fill_(-.2)
        masked_prefix = copy.deepcopy(fixture.prefix)
        masked_prefix['pixel_values'].fill_(.2)
        terms = []
        reference_kl_terms = []
        for group in advantages:
            for (ids, _answer, _end), advantage in zip(fixture.samples, group):
                clean = fixtures.likelihood(expected, fixture.prefix, ids)
                reference_logp = fixtures.likelihood(reference, fixture.prefix, ids).detach()
                masked = fixtures.likelihood(expected, masked_prefix, ids).detach()
                # Spell out both objectives independently instead of calling
                # either production loss helper for the expected derivative.
                ratio = (clean - clean.detach()).exp()
                surrogate = torch.minimum(ratio * advantage,
                                          ratio.clamp(1 - config['clip'], 1 + config['clip']) * advantage)
                delta_reference = reference_logp - clean
                reference_kl = delta_reference.exp() - delta_reference - 1
                delta_masked = (masked - clean).clamp(-20, 20)
                perception = (delta_masked.exp() - delta_masked - 1).clamp(-10, 10)
                addition = (-config['papo']['gamma'] * perception
                            - config['papo']['eta_clean'] * clean
                            - config['papo']['eta_masked'] * masked)
                terms.append((-surrogate + config['beta'] * reference_kl).mean() + addition.mean())
                reference_kl_terms.append(reference_kl.detach().mean())
        self.assertGreater(float(torch.stack(reference_kl_terms).mean()), 0.)
        expected_loss = torch.stack(terms).mean()
        expected_gradient, = torch.autograd.grad(expected_loss, expected.weight)
        expected_weight = expected.weight.detach() - .1 * expected_gradient

        reward_stream = iter(rewards * len(fixture.rows))
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        actual_runtime = (fixture.backend, objective.grpo_loss, None, None, None,
                          lambda *_args, **_kwargs: None, None, None)
        with fixture.patched_runtime(), mock.patch.object(runtime_module, 'score_components',
                                                          lambda *_: next(reward_stream)):
            _records, losses, gradient_norm, _audit, _timing = runtime_module.optimizer_window(
                model, reference, None, fixture.rows, actual_runtime, None, config,
                {'max_length': 100}, optimizer, 1, lambda *_: None, lambda *_args, **_kwargs: None)

        torch.testing.assert_close(model.weight, expected_weight, rtol=0, atol=1e-15)
        self.assertAlmostEqual(gradient_norm, abs(float(expected_gradient)), places=14)
        self.assertAlmostEqual(sum(losses) / len(losses), float(expected_loss.detach()), places=14)
        self.assertIsNone(reference.weight.grad)
        # Fixed toy values make accidental changes to the fixture or test
        # formula visible as well as changes in the production backend.
        self.assertAlmostEqual(float(expected_weight), .2980155480747569, places=14)
        self.assertAlmostEqual(float(expected_gradient), .019844519252430942, places=14)
        self.assertAlmostEqual(float(expected_loss.detach()), .021424655935077697, places=14)


if __name__ == '__main__':
    unittest.main(verbosity=2)
