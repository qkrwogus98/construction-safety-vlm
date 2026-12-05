"""Exercise the real v2 optimizer window with fixed CPU rollouts and an independent oracle."""
from contextlib import ExitStack
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import optimized_runtime
from core import batch_advantages
from assessment_credit import decompose_batch_contributions

HAS_TORCH = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH, 'CPU torch required')
class RoutedWindowTests(unittest.TestCase):
    """Verify routing + KL + CE + clipping + one update, with no CUDA/model downloads."""

    def setUp(self):
        """Create a tiny shared-logit policy and tokens with hand-labeled field roles."""
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        # Distinct lexical pieces expose known boundaries independent of the parser.
        self.pieces = ['<focus>\nSituation Box: [', '10', ', ', '20', '900', '950',
                       ']\n</focus>\n<grounding>\nObject:', ' scaffold', '; Box: [',
                       '30', '40', '800', '920', ']\n</grounding>\n<answer>\nAssessment:',
                       ' Normal', ' Abnormal', '\nSituation:', ' state A', ' state B',
                       '\nRelated objects:', '\n</answer>', '<|im_end|>']
        self.prefix_ids = [0, 1, 2, 3, 2, 4, 2, 5, 6, 7, 8, 9, 2, 10, 2, 11, 2, 12, 13]
        self.prefix_roles = ['structure', 'situation_iou', 'structure', 'situation_iou',
                             'structure', 'situation_iou', 'structure', 'situation_iou',
                             'structure', 'object_iou', 'structure', 'object_iou',
                             'structure', 'object_iou', 'structure', 'object_iou',
                             'structure', 'object_iou', 'structure']
        self.roles = self.prefix_roles + ['assessment', 'structure', 'shared', 'structure', 'shared', 'structure', 'structure']
        pieces = self.pieces

        class Tokenizer:
            """Encode only class CE targets; the router must use sampled IDs."""
            eos_token_id = 21
            pad_token_id = 21
            all_special_ids = [21]

            def decode(self, ids, **kwargs):
                """Decode the known vocabulary with normal EOS handling."""
                return ''.join(pieces[int(index)] for index in ids
                               if not (kwargs.get('skip_special_tokens') and int(index) == 21))

            def encode(self, text, **kwargs):
                """Return exactly one supervised Normal/Abnormal token."""
                return {' Normal': [14], ' Abnormal': [15]}[text]

        class Policy(torch.nn.Module):
            """Use shared parameters so CE and RL genuinely interact at the gradient level."""
            def __init__(self, reference=False):
                """Initialize a deterministic, nonconstant policy/reference difference."""
                super().__init__()
                logits = torch.linspace(-.3, .4, len(pieces), dtype=torch.float64)
                self.logits = torch.nn.Parameter(logits + (torch.linspace(.1, -.1, len(pieces)) if reference else 0))

        self.Policy = Policy
        self.processor = SimpleNamespace(tokenizer=Tokenizer())
        self.rows = [dict(id='one', scenario='N-23', assessment='Normal', marker=1),
                     dict(id='two', scenario='Y-28', assessment='Abnormal', marker=2)]
        self.config = json.loads((ROOT / 'configs/care_v2_fields_3epoch_1024.json').read_text())
        self.config.update(max_grad_norm=.03)
        spec = importlib.util.spec_from_file_location('v2_window_objective', ROOT / 'tests/fixtures/objective.py')
        objective = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(objective)
        self.backend = SimpleNamespace(prompt_inputs=self.prompt_inputs, response_log_probs=self.log_probs)
        self.runtime = (self.backend, objective.grpo_loss, None, None, None,
                        lambda *args, **kwargs: None, None, None)

    def prompt_inputs(self, processor, row):
        """Preserve a different prompt context for the two images."""
        return dict(input_ids=self.torch.tensor([[row['marker']]]))

    def log_probs(self, model, prefix, ids, max_length):
        """Return differentiable selected-token probabilities with prompt dependence."""
        adjustment = self.torch.arange(len(self.pieces), dtype=self.torch.float64) * int(prefix['input_ids'][0, 0]) * .01
        return self.torch.log_softmax(model.logits + adjustment, dim=0)[ids]

    def samples(self, row):
        """Produce four known responses per image with conflicting reward components."""
        labels = (14, 15, 14, 15) if row['marker'] == 1 else (15, 15, 14, 14)
        return [self.torch.tensor(self.prefix_ids + [label, 16, variant, 19, 7, 20, 21])
                for label, variant in zip(labels, (17, 18, 18, 17))]

    def score(self, answer, row, *args):
        """Set independent known signals; syntax is constant and thus has zero advantage."""
        abnormal = 'Assessment: Abnormal' in answer
        return dict(assessment=float(abnormal == (row['assessment'] == 'Abnormal')), structure=1.,
                    object_iou=.8 if 'state A' in answer else .2,
                    situation_iou=.3 if abnormal else .9)

    def execute(self, alpha=.001, snapshot=None, live=None):
        """Run the real optimizer window on CPU and return resumable tiny-model state."""
        torch = self.torch
        model, reference = self.Policy(), self.Policy(reference=True)
        reference.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, foreach=False)
        if live is not None:
            model, optimizer = live
        if snapshot:
            model.load_state_dict(snapshot['model'])
            optimizer.load_state_dict(snapshot['optimizer'])
            torch.set_rng_state(snapshot['rng'])
        before = copy.deepcopy(model.state_dict())
        reference_before = copy.deepcopy(reference.state_dict())
        native_to, native_tensor = torch.Tensor.to, torch.tensor
        events = []

        def cpu_to(tensor, *args, **kwargs):
            """Redirect only the runtime's CUDA device transfers for this CPU test."""
            return native_to(tensor, *('cpu' if isinstance(v, str) and v.startswith('cuda') else v for v in args), **kwargs)

        def cpu_tensor(*args, **kwargs):
            """Redirect CE tensor construction without changing numerical dtypes."""
            if str(kwargs.get('device', '')).startswith('cuda'):
                kwargs['device'] = 'cpu'
            return native_tensor(*args, **kwargs)

        def sampled(model, processor, rows, backend, config, source_config, step, seed_fn, log, timings):
            """Inject original sampled IDs at the existing rollout boundary."""
            for row in rows:
                yield row, self.prompt_inputs(processor, row), [
                    (ids, processor.tokenizer.decode(ids, skip_special_tokens=True), True)
                    for ids in self.samples(row)], 123, {}

        def capture(event, **fields):
            """Keep actual stage events to verify the audit is emitted."""
            events.append((event, fields))

        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda, 'synchronize'))
            stack.enter_context(patch.object(torch.Tensor, 'to', cpu_to))
            stack.enter_context(patch.object(torch, 'tensor', cpu_tensor))
            stack.enter_context(patch.object(optimized_runtime, '_sample_window_groups', sampled))
            stack.enter_context(patch.object(optimized_runtime, 'score_components', self.score))
            step_call = stack.enter_context(patch.object(optimizer, 'step', wraps=optimizer.step))
            result = optimized_runtime.optimizer_window(model, reference, self.processor, self.rows,
                self.runtime, None, dict(self.config, assessment_ce_alpha=alpha), dict(max_length=2048),
                optimizer, 1, None, capture)
            self.assertEqual(step_call.call_count, 1)
        self.assertTrue(torch.equal(reference.logits, reference_before['logits']))
        self.assertIsNone(reference.logits.grad)
        snapshot = dict(model=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
                        rng=torch.get_rng_state().clone())
        return result, model.logits.grad.clone(), snapshot, before, events, (model, optimizer)

    def oracle_gradient(self, alpha, before):
        """Compute independent on-policy surrogate/KL/CE gradients using hand-labeled roles."""
        torch = self.torch
        model, reference = self.Policy(), self.Policy(reference=True)
        model.load_state_dict(before)
        reference.requires_grad_(False)
        rewards = [[self.score(self.processor.tokenizer.decode(ids), row) for ids in self.samples(row)] for row in self.rows]
        advantages, audits, batch = batch_advantages(rewards, 'separate_norm', self.config['reward_weights'])
        parts, _ = decompose_batch_contributions(advantages, audits, batch, self.config['reward_weights'])
        for row, group, group_adv in zip(self.rows, parts, advantages):
            prefix = self.prompt_inputs(self.processor, row)
            for ids, contribution, advantage in zip(self.samples(row), group, group_adv):
                weights = torch.tensor([.25 * advantage if role == 'shared' else contribution[role]
                                        for role in self.roles], dtype=torch.float64)
                current = self.log_probs(model, prefix, ids, 2048)
                ref = self.log_probs(reference, prefix, ids, 2048).detach()
                delta = ref - current
                # At ratio=1, -A*logp has the same derivative as -A*exp(logp-old).
                ((-(weights * current) + .02 * (delta.exp() - delta - 1)).mean() / 8).backward()
        rl_gradient = model.logits.grad.detach().clone()
        if alpha:
            model.zero_grad(set_to_none=True)
            for row in self.rows:
                target = 14 if row['assessment'] == 'Normal' else 15
                ce_ids = torch.tensor(self.prefix_ids + [target])
                for _ in range(4):
                    (-self.log_probs(model, self.prompt_inputs(self.processor, row), ce_ids, 2048)[-1] / 8).backward()
            # Match the existing deliberate fp32 accumulation at the CE merge boundary.
            model.logits.grad = (rl_gradient.float() + alpha * model.logits.grad.float()).double()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .03, error_if_nonfinite=True)
        return model.logits.grad

    def test_optimizer_gradient_matches_independent_oracle(self):
        """Both CE-on and CE-off routes obey their explicit coefficients and clipping."""
        for alpha in (.001, 0.):
            with self.subTest(alpha=alpha):
                result, gradient, snapshot, before, events, _ = self.execute(alpha)
                expected = self.oracle_gradient(alpha, before)
                self.assertTrue(self.torch.allclose(gradient, expected, atol=1e-9, rtol=1e-6))
                self.assertEqual(result[3]['token_credit_routing']['fallback_tokens'], 0)
                self.assertEqual(result[3]['token_credit_routing']['responses'], 8)
                self.assertTrue(any(name == 'token_credit_routing_complete' for name, _ in events))
                self.assertEqual('assessment_ce' in result[3], bool(alpha))
                for record in result[0]:
                    for response in record['responses']:
                        self.assertIn('generated_token_ids', response)
                        self.assertEqual(response['token_credit_routing']['role_advantages']['structure'], 0.)

    def test_saved_optimizer_boundary_replays_exactly_on_cpu(self):
        """A serialized checkpoint matches the next uninterrupted CPU optimizer update."""
        first = self.execute()
        uninterrupted = self.execute(live=first[5])
        buffer = io.BytesIO()
        self.torch.save(first[2], buffer)
        buffer.seek(0)
        state = self.torch.load(buffer, map_location='cpu', weights_only=True)
        self.torch.manual_seed(9348)
        resumed = self.execute(snapshot=state)
        self.assertEqual(resumed[0][:4], uninterrupted[0][:4])
        self.assertTrue(self.torch.equal(resumed[1], uninterrupted[1]))
        self.assertTrue(self.torch.equal(resumed[2]['model']['logits'], uninterrupted[2]['model']['logits']))
        for key, value in resumed[2]['optimizer']['state'][0].items():
            self.assertTrue(self.torch.equal(value, uninterrupted[2]['optimizer']['state'][0][key]))


if __name__ == '__main__':
    unittest.main()
