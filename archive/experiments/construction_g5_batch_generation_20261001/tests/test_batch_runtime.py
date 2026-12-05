"""Guard generation-only batching against optimizer/credit/CE behavior changes."""
from contextlib import ExitStack
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import optimized_runtime as changed
import train

ORIGINAL = ROOT.parent / 'construction_g2_assessment_credit_20261001' / 'optimized_runtime.py'
HAS_TORCH = importlib.util.find_spec('torch') is not None


def configuration(size=1):
    """Read the candidate's approved settings without depending on remote paths."""
    config = json.loads((ROOT / 'configs/g5_batched_3epoch_1024.json').read_text())
    config.update(prompt_generation_batch_size=size,
                  sampling_seed_scheme='group_v1' if size == 1 else 'multi_prompt_v1')
    return config


class ConfigAndSourceTests(unittest.TestCase):
    """Verify explicit seed-version binding and unchanged optimization source."""

    def test_config_accepts_both_explicit_modes_and_legacy_default(self):
        """Single-prompt compatibility remains the default when the new key is absent."""
        for size in (1, 2):
            train.validate_config(configuration(size), 'profile')
        legacy = configuration(1)
        del legacy['prompt_generation_batch_size']
        train.validate_config(legacy, 'profile')

    def test_invalid_batch_or_seed_combination_rejected(self):
        """No silent last-chunk or unversioned RNG behavior is accepted."""
        for size in (True, False, 0, 3, 4, 1.0, 2.0, '2'):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    train.validate_config(dict(configuration(), prompt_generation_batch_size=size), 'profile')
        for size, scheme in ((1, 'multi_prompt_v1'), (2, 'group_v1'), (2, None)):
            with self.subTest(size=size, scheme=scheme):
                with self.assertRaises(ValueError):
                    train.validate_config(dict(configuration(size), sampling_seed_scheme=scheme), 'profile')
        # Isolate the exact-group check from epoch-horizon validation.
        odd = dict(configuration(2), study_stage='controlled_pilot', prompts_per_step=3)
        with self.assertRaises(ValueError):
            train.validate_config(odd, 'profile')

    def test_optimizer_calculation_source_is_byte_preserved(self):
        """Everything from GDPO normalization through optimizer.step stays identical."""
        if not ORIGINAL.exists():
            self.skipTest('Original G5 sibling source is required for source-conservation check')
        old = ORIGINAL.read_text()
        new = (ROOT / 'optimized_runtime.py').read_text()
        start = '    advantages, audits, batch_audit = batch_advantages('
        end = '\n\n_BASELINE = None'
        self.assertEqual(old[old.index(start):old.index(end)], new[new.index(start):new.index(end)])

    def test_batch_two_does_not_bypass_to_serial_frozen_baseline(self):
        """Turning off CE/credit must not silently ignore the selected generator."""
        config = dict(configuration(2), assessment_ce_alpha=0., assessment_localization_credit=False)
        with patch.object(changed, 'baseline_window') as old, patch.object(changed, '_ce_optimizer_window', return_value='new'):
            result = changed.optimizer_window(None, None, None, None, None, None,
                                              config, None, None, 1, None, None)
        self.assertEqual(result, 'new')
        old.assert_not_called()


@unittest.skipUnless(HAS_TORCH, 'CPU torch unavailable; run all tests in server .venv')
class FixedRolloutWindowTests(unittest.TestCase):
    """Use CPU autograd and injected actual-token arrays for strict update parity."""

    def setUp(self):
        """Build only tiny CPU policies; no CUDA or pretrained model is loaded."""
        import torch
        self.torch = torch
        if not ORIGINAL.exists():
            self.skipTest('Original G5 sibling source is required for runtime comparison')
        spec = importlib.util.spec_from_file_location('g5_serial_runtime_test_reference', ORIGINAL)
        self.old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.old)
        objective_spec = importlib.util.spec_from_file_location('batch_runtime_objective', ROOT / 'tests/fixtures/objective.py')
        objective = importlib.util.module_from_spec(objective_spec)
        objective_spec.loader.exec_module(objective)
        pieces = ['<focus>box</focus>\n<grounding>object</grounding>\n<answer>\nAssessment:',
                  ' Normal', ' Abnormal', '\nSituation: state A\nRelated objects: object\n</answer>',
                  '<|im_end|>', '\nSituation: state B\nRelated objects: object\n</answer>']

        class Tokenizer:
            """Keep deterministic class and suffix token boundaries for CE and routing."""
            pad_token_id = 4
            eos_token_id = 4
            all_special_ids = [4]

            def decode(self, ids, **kwargs):
                """Decode fixture IDs, with ordinary special-token handling."""
                return ''.join(pieces[int(index)] for index in ids
                               if not (kwargs.get('skip_special_tokens') and int(index) == 4))

            def encode(self, text, **kwargs):
                """Encode exactly the two class-only CE targets."""
                return {' Normal': [1], ' Abnormal': [2]}[text]

        class Policy(torch.nn.Module):
            """Expose one differentiable vector to verify accumulated optimizer math."""
            def __init__(self, offset=0.):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([.3, -.2, .6, -.4, .1, -.5], dtype=torch.float64) + offset)

        self.Policy = Policy
        self.processor = SimpleNamespace(tokenizer=Tokenizer())
        self.rows = [dict(id='row-a', scenario='N-23', assessment='Normal', marker=1),
                     dict(id='row-b', scenario='Y-28', assessment='Abnormal', marker=2)]
        self.events = []
        self.seed_calls = []

        def prefix_inputs(processor, row):
            """Distinguish original per-image prefixes and their lengths."""
            self.events.append(('prefix', row['id']))
            return dict(input_ids=torch.tensor([[row['marker']] * (row['marker'] + 2)]),
                        attention_mask=torch.ones((1, row['marker'] + 2), dtype=torch.long))

        def log_probs(model, prefix, ids, max_length):
            """Make response likelihood depend on both the unpadded prefix and IDs."""
            self.events.append(('forward', int(prefix['input_ids'][0, 0]), bool(model.logits.requires_grad)))
            adjustment = torch.arange(6, dtype=torch.float64) * int(prefix['input_ids'][0, 0]) * .05
            return torch.log_softmax(model.logits + adjustment, dim=0)[ids]

        self.backend = SimpleNamespace(prompt_inputs=prefix_inputs, response_log_probs=log_probs)
        self.runtime = (self.backend, objective.grpo_loss, None, None, None,
                        lambda *args, **kwargs: None, None, None)

        def samples_for(prefix):
            """Produce G=4 fixed sampled-ID arrays, including EOS, for each image."""
            marker = int(prefix['input_ids'][0, 0])
            labels = (1, 2, 1, 2) if marker == 1 else (2, 2, 1, 1)
            return [(ids, self.processor.tokenizer.decode(ids, skip_special_tokens=True), True)
                    for label, suffix in zip(labels, (3, 5, 5, 3))
                    for ids in [torch.tensor([0, label, suffix, 4], dtype=torch.long)]]

        self.samples_for = samples_for

        def sample_serial(model, processor, prefix, max_new_tokens, count, backend):
            """Inject fixed responses at the serial generator boundary."""
            self.events.append(('sample_serial', int(prefix['input_ids'][0, 0])))
            self.assertEqual(count, 4)
            return samples_for(prefix)

        def sample_paired(model, processor, prefixes, max_new_tokens, count, backend, seed, seed_fn):
            """Inject the same responses after one explicitly seeded paired call."""
            seed_fn(torch, seed)
            self.events.append(('sample_paired', [int(p['input_ids'][0, 0]) for p in prefixes]))
            self.assertEqual(count, 4)
            return [samples_for(prefix) for prefix in prefixes]

        self.sample_serial = sample_serial
        self.sample_paired = sample_paired

        def score(answer, row, *args):
            """Supply nonconstant, partly conflicting rewards without external scorers."""
            predicted = 'Abnormal' if 'Assessment: Abnormal' in answer else 'Normal'
            variant = 'state B' in answer
            return dict(assessment=float(predicted == row['assessment']), structure=1.,
                        object_iou=.9 if variant else .2,
                        situation_iou=.1 if predicted == 'Normal' else .8)

        self.score = score

    def execute(self, implementation, batch_size=1, alpha=.001):
        """Run the real optimizer window with CUDA routing replaced by CPU routing."""
        torch = self.torch
        import batch_generation
        model = self.Policy()
        reference = self.Policy(.03)
        reference.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        config = dict(configuration(batch_size), assessment_ce_alpha=alpha)
        before_reference = reference.logits.detach().clone()
        self.events, self.seed_calls = [], []
        native_to = torch.Tensor.to
        native_tensor = torch.tensor

        def cpu_to(tensor, *args, **kwargs):
            """Map only explicit CUDA transfers to CPU, leaving dtype changes intact."""
            args = tuple('cpu' if isinstance(value, str) and value.startswith('cuda') else value for value in args)
            kwargs = dict(kwargs)
            if str(kwargs.get('device', '')).startswith('cuda'):
                kwargs['device'] = 'cpu'
            return native_to(tensor, *args, **kwargs)

        def cpu_tensor(*args, **kwargs):
            """Map CE's explicit CUDA tensor allocation to CPU."""
            kwargs = dict(kwargs)
            if str(kwargs.get('device', '')).startswith('cuda'):
                kwargs['device'] = 'cpu'
            return native_tensor(*args, **kwargs)

        def seed_fn(module, seed):
            """Record exactly when and which deterministic sampling seed is set."""
            self.seed_calls.append(seed)
            self.events.append(('seed', seed))
            module.manual_seed(seed)

        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda, 'synchronize'))
            stack.enter_context(patch.object(torch.Tensor, 'to', cpu_to))
            stack.enter_context(patch.object(torch, 'tensor', cpu_tensor))
            stack.enter_context(patch.object(self.old, 'sample_group', self.sample_serial))
            stack.enter_context(patch.object(changed, 'sample_group', self.sample_serial))
            stack.enter_context(patch.object(batch_generation, 'sample_prompt_batch', self.sample_paired))
            stack.enter_context(patch.object(self.old, 'score_components', self.score))
            stack.enter_context(patch.object(changed, 'score_components', self.score))
            result = implementation.optimizer_window(model, reference, self.processor,
                        copy.deepcopy(self.rows), self.runtime, None, config,
                        dict(max_length=2048), optimizer, 17, seed_fn, lambda *args, **kwargs: None)
        self.assertTrue(torch.equal(before_reference, reference.logits.detach()))
        return result, model.logits.detach().clone(), model.logits.grad.detach().clone(), list(self.events), list(self.seed_calls)

    def test_serial_default_exactly_matches_running_g5(self):
        """Same injected responses produce identical records, math, gradients, and order."""
        old, old_weights, old_grad, old_events, old_seeds = self.execute(self.old)
        new, new_weights, new_grad, new_events, new_seeds = self.execute(changed)
        self.assertEqual(old[:4], new[:4])
        self.assertTrue(self.torch.equal(old_weights, new_weights))
        self.assertTrue(self.torch.equal(old_grad, new_grad))
        self.assertEqual(old_events, new_events)
        self.assertEqual(old_seeds, new_seeds)

    def test_paired_generation_keeps_exact_rl_ce_gradient_and_update(self):
        """Only sampling organization and truthful seed metadata differ for fixed IDs."""
        for alpha in (.001, 0.):
            with self.subTest(alpha=alpha):
                old, old_weights, old_grad, _, _ = self.execute(self.old, alpha=alpha)
                new, new_weights, new_grad, events, seeds = self.execute(changed, batch_size=2, alpha=alpha)
                self.assertEqual(old[1:4], new[1:4])
                self.assertTrue(self.torch.equal(old_weights, new_weights))
                self.assertTrue(self.torch.equal(old_grad, new_grad))
                self.assertEqual(len(seeds), 1)
                self.assertEqual(sum(event[0] == 'sample_paired' for event in events), 1)
                self.assertFalse(any(event[0] == 'sample_serial' for event in events))
                for old_record, new_record in zip(old[0], new[0]):
                    reduced = copy.deepcopy(new_record)
                    for old_response, new_response in zip(old_record['responses'], reduced['responses']):
                        self.assertEqual(new_response.pop('generation_batch_size'), 2)
                        self.assertEqual(new_response.pop('generation_batch_row_ids'), ['row-a', 'row-b'])
                        self.assertEqual(new_response.pop('sampling_seed_scheme'), 'multi_prompt_v1')
                        self.assertEqual(new_response.pop('seed'), seeds[0])
                        new_response['seed'] = old_response['seed']
                    self.assertEqual(old_record, reduced)

    def test_paired_window_replays_identically(self):
        """Identical window configuration and fixed responses give repeatable updates."""
        first = self.execute(changed, batch_size=2)
        second = self.execute(changed, batch_size=2)
        self.assertEqual(first[0][:4], second[0][:4])
        self.assertTrue(self.torch.equal(first[1], second[1]))
        self.assertEqual(first[3:], second[3:])

    def test_invalid_window_and_long_second_prompt_fail_before_sampling(self):
        """Reject incomplete groups and over-budget prompts before any model generation."""
        with patch.object(self.torch.cuda, 'synchronize'), patch.object(changed, 'sample_group') as serial:
            with self.assertRaises(ValueError):
                list(changed._sample_window_groups(None, self.processor, self.rows[:1], self.backend,
                     configuration(2), dict(max_length=2048), 1, lambda *args: None,
                     lambda *args, **kwargs: None, dict(generation=0.)))
            with self.assertRaises(ValueError):
                list(changed._sample_window_groups(None, self.processor, self.rows, self.backend,
                     configuration(2), dict(max_length=1027), 1, lambda *args: None,
                     lambda *args, **kwargs: None, dict(generation=0.)))
            serial.assert_not_called()


if __name__ == '__main__':
    unittest.main()
