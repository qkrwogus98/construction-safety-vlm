"""Regression checks for component conservation and sampled class-token credit."""
import importlib.util
import math
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import COMPONENTS, batch_advantages
from assessment_credit import PARSER_VERSION, build_assessment_span, decompose_batch_contributions, credit_loss_arguments

PREFIX = '<focus>box</focus>\n<grounding>object</grounding>\n<answer>\nAssessment:'
SUFFIX = '\nSituation: visible state\nRelated objects: object\n</answer>'


class PieceTokenizer:
    """Decode known sampled pieces without pretending to retokenize any text."""

    def __init__(self, pieces, eos_token_id=None, special_ids=()):
        """Remember a fixed completion's token pieces."""
        self.pieces = pieces
        self.eos_token_id = eos_token_id
        self.all_special_ids = list(special_ids)

    def decode(self, ids, **kwargs):
        """Reassemble the specified actual sampled token sequence."""
        return ''.join(self.pieces[index] for index in ids)

    def encode(self, *args, **kwargs):
        """Fail if a parser accidentally re-tokenizes the generated class."""
        raise AssertionError('sampled-token parsing must not call encode')


def setup_span(pieces, terminated=True, eos_token_id=None, special_ids=()):
    """Build a planner result from an explicit synthetic BPE segmentation."""
    tokenizer = PieceTokenizer(pieces, eos_token_id=eos_token_id, special_ids=special_ids)
    ids = list(range(len(pieces)))
    return tokenizer, ids, build_assessment_span(tokenizer, ids, terminated)


class ContributionTests(unittest.TestCase):
    """Check common-denominator decomposition, including cancellation cases."""

    def test_random_weighted_conservation(self):
        """Unequal weights and variable group sizes still recover every original A."""
        generator = random.Random(20261001)
        for _ in range(100):
            weights = {name: generator.random() * 3 for name in COMPONENTS}
            groups = [[{name: generator.random() for name in COMPONENTS} for _ in range(size)] for size in (4, 3)]
            advantages, audits, batch = batch_advantages(groups, 'separate_norm', weights)
            parts, report = decompose_batch_contributions(advantages, audits, batch, weights)
            self.assertEqual(report['common_denominator'], batch['intermediate_std'] + batch['epsilon'])
            for group, values in zip(parts, advantages):
                for part, value in zip(group, values):
                    self.assertAlmostEqual(sum(part.values()), value, places=12)

    def test_exact_cancellation_does_not_create_signal(self):
        """Opposite components with total variance zero remain entirely zero."""
        groups = [[dict(assessment=x, structure=0., object_iou=1.-x, situation_iou=0.) for x in (0., 1., 0., 1.)]]
        weights = dict.fromkeys(COMPONENTS, 1.)
        advantages, audits, batch = batch_advantages(groups, 'separate_norm', weights)
        parts, report = decompose_batch_contributions(advantages, audits, batch, weights)
        self.assertTrue(report['total_zero_variance'])
        self.assertEqual(advantages, [[0.] * 4])
        self.assertTrue(all(value == 0 for group in parts for part in group for value in part.values()))

    def test_invalid_normalization_rejected(self):
        """Raw-sum arms cannot silently use a GDPO-specific decomposition."""
        groups = [[dict.fromkeys(COMPONENTS, x) for x in (0., 1.)]]
        weights = dict.fromkeys(COMPONENTS, 1.)
        values, audits, batch = batch_advantages(groups, 'raw_sum', weights)
        with self.assertRaises(ValueError):
            decompose_batch_contributions(values, audits, batch, weights)


class SpanTests(unittest.TestCase):
    """Conservatively identify only complete actual generated class tokens."""

    def test_multitoken_abnormal(self):
        """A two-token Abnormal span is not confused with the Normal substring."""
        _, _, span = setup_span([PREFIX, ' Ab', 'normal', SUFFIX, '<|im_end|>'])
        self.assertTrue(span.valid)
        self.assertEqual((span.token_start, span.token_end, span.label), (1, 3, 'Abnormal'))

    def test_single_token_normal(self):
        """Leading separator inside a class BPE token is allowed."""
        _, _, span = setup_span([PREFIX, ' Normal', SUFFIX, '<|im_end|>'])
        self.assertTrue(span.valid)
        self.assertEqual((span.token_start, span.token_end), (1, 2))

    def test_standalone_whitespace_untouched(self):
        """Separately tokenized spaces are excluded from the target interval."""
        _, _, span = setup_span([PREFIX, ' ', 'Ab', 'normal', SUFFIX])
        self.assertEqual((span.token_start, span.token_end), (2, 4))

    def test_header_crossing_falls_back(self):
        """A colon and class in one token may not expand the edited span."""
        _, _, span = setup_span([PREFIX[:-1], ': Normal', SUFFIX])
        self.assertEqual(span.reason, 'class_token_crosses_other_field_content')
        self.assertEqual(span.label, 'Normal')

    def test_newline_crossing_falls_back(self):
        """A class token also containing a line terminator remains unmodified."""
        _, _, span = setup_span([PREFIX, ' Normal\n', SUFFIX.lstrip('\n')])
        self.assertEqual(span.reason, 'class_token_crosses_other_field_content')
        self.assertEqual(span.label, 'Normal')

    def test_ambiguous_and_malformed_fallback(self):
        """Malformed and duplicate fields never lose RL, even in a cut tail."""
        cases = [([PREFIX, ' Norma', SUFFIX], True, 'malformed_assessment'),
                 ([PREFIX, ' Normal\nAssessment: Abnormal', SUFFIX], True, 'duplicate_assessment'),
                 ([PREFIX, ' Normal\nAssessment: Abnor'], False, 'duplicate_assessment'),
                 ([PREFIX, ' Normal', '\n</answer>\nAssessment: Abnormal\n'], False, 'duplicate_assessment')]
        for pieces, terminated, reason in cases:
            with self.subTest(reason=reason):
                span = setup_span(pieces, terminated)[2]
                self.assertEqual(span.reason, reason)
                self.assertEqual(span.label, '')
                self.assertFalse(span.accepted_incomplete_tail)

    def test_complete_line_survives_incomplete_tail(self):
        """Only the class interval is accepted when later fields are unfinished."""
        for terminated in (False, True):
            for tail in ('\n', '\r\n', '\nSituation: cut off', '\nSituation: visible\n</ans'):
                with self.subTest(terminated=terminated, tail=tail):
                    _, _, span = setup_span([PREFIX, ' Ab', 'normal', tail], terminated)
                    self.assertTrue(span.valid)
                    self.assertEqual((span.token_start, span.token_end, span.label), (1, 3, 'Abnormal'))
                    self.assertEqual(span.completion_terminated, terminated)
                    self.assertFalse(span.answer_closed)
                    self.assertTrue(span.accepted_incomplete_tail)

    def test_closed_answer_without_eos_is_accepted(self):
        """An EOS-free sample may still contain a fully closed answer block."""
        _, _, span = setup_span([PREFIX, ' Normal', SUFFIX], False)
        self.assertTrue(span.valid)
        self.assertTrue(span.answer_closed)
        self.assertFalse(span.completion_terminated)
        self.assertTrue(span.accepted_incomplete_tail)

    def test_unterminated_class_end_requires_newline(self):
        """A cut word and an undelimited final class cannot be called complete."""
        for label in (' Norma', ' Abnorm', ' Normal', ' Abnormal', ' Normal ', ' Normal\r',
                      ' Normally\n', ' Abnormality\n', ' Normalized\n'):
            with self.subTest(label=label):
                _, _, span = setup_span([PREFIX, label], False)
                self.assertEqual(span.reason, 'malformed_assessment')
                self.assertEqual(span.label, '')
                self.assertFalse(span.accepted_incomplete_tail)

    def test_terminated_class_at_plain_end_is_complete(self):
        """The sampler's termination flag makes an exact class at EOF complete."""
        _, _, span = setup_span([PREFIX, ' Normal'], True)
        self.assertTrue(span.valid)
        self.assertEqual((span.token_start, span.token_end), (1, 2))
        self.assertTrue(span.accepted_incomplete_tail)

    def test_terminated_eos_suffix_is_excluded(self):
        """An explicit EOS completes the line but never enters the class span."""
        cases = [dict(eos_token_id=3), dict(eos_token_id=[3])]
        for settings in cases:
            with self.subTest(settings=settings):
                _, _, span = setup_span([PREFIX, ' Ab', 'normal', '<|im_end|>'], True, **settings)
                self.assertTrue(span.valid)
                self.assertEqual((span.token_start, span.token_end, span.label), (1, 3, 'Abnormal'))
                self.assertEqual(span.token_text, ' Abnormal')
        _, _, span = setup_span([PREFIX, ' Normal', '<|im_end|>'], False, eos_token_id=2)
        self.assertFalse(span.valid)

    def test_other_special_tokens_cannot_certify_class_end(self):
        """An image placeholder or BOS is not a declared Assessment line EOS."""
        for token in ('<|image_pad|>', '<|bos|>', '<|im_end|>'):
            with self.subTest(token=token):
                _, _, span = setup_span([PREFIX, ' Normal', token], True,
                                        eos_token_id=99, special_ids=(2,))
                self.assertFalse(span.valid)

    def test_literal_special_suffix_cannot_fake_termination(self):
        """A textual EOS spelling in an ordinary token is not an EOS token."""
        for pieces in ([PREFIX, ' Normal<|im_end|>'], [PREFIX, ' Normal', '<|im_end|>']):
            with self.subTest(pieces=pieces):
                self.assertFalse(setup_span(pieces, True)[2].valid)

    def test_scope_and_order_checks_remain_strict(self):
        """Closed-before-class, outside-class, duplicate tags, and bad order fail."""
        prefixes = [
            PREFIX.replace('<answer>\n', '<answer>\n</answer>\n'),
            'Assessment:',
            '<answer>\n<focus>box</focus>\n<grounding>object</grounding>\nAssessment:',
            PREFIX.replace('<grounding>object</grounding>', '<grounding>object'),
            PREFIX.replace('<answer>', '<answer><answer>'),
        ]
        for prefix in prefixes:
            with self.subTest(prefix=prefix):
                _, _, span = setup_span([prefix, ' Normal', '\nSituation: cut'], False)
                self.assertFalse(span.valid)
                self.assertEqual(span.label, '')
        _, _, span = setup_span([PREFIX, ' Normal', '\n</answer></answer>'], False)
        self.assertEqual(span.reason, 'invalid_structure_answer_close')

    def test_incomplete_tail_does_not_relax_token_boundaries(self):
        """Colon/newline-spanning tokens still keep the full original credit."""
        cases = [([PREFIX[:-1], ': Normal', '\nSituation: cut'], 'Normal'),
                 ([PREFIX, ' Abnormal\n', 'Situation: cut'], 'Abnormal')]
        for pieces, label in cases:
            with self.subTest(pieces=pieces):
                _, _, span = setup_span(pieces, False)
                self.assertEqual(span.reason, 'class_token_crosses_other_field_content')
                self.assertEqual(span.label, label)
                self.assertFalse(span.accepted_incomplete_tail)

    def test_special_token_cannot_hide_inside_class_interval(self):
        """Even an empty-decoding special ID inside the label must be untouched."""
        _, _, span = setup_span([PREFIX, ' Ab', '', 'normal', '\n'], False, special_ids=(2,))
        self.assertEqual(span.reason, 'class_span_contains_special_token')
        self.assertEqual(span.label, 'Abnormal')

    def test_disabled_returns_original_scalar_without_work(self):
        """Opt-out performs no token parsing or tensor conversion."""
        original = 0.12345
        with patch('assessment_credit.build_assessment_span', side_effect=AssertionError('unexpected work')):
            result, report = credit_loss_arguments(None, None, None, None, original, None, False)
        self.assertIs(result, original)
        self.assertEqual(report['reason'], 'disabled')
        self.assertEqual(report['original_advantage'], original)
        self.assertEqual(report['parser_version'], PARSER_VERSION)


class VectorStandIn:
    """Model only the tensor allocation/slice API needed by CPU-only planning."""

    ndim = 1

    def __init__(self, count, value=None):
        """Keep Python values so routing can be checked without installing torch."""
        self.shape = (count,)
        self.values = [value] * count

    def numel(self):
        """Expose the expected sampled-token count."""
        return len(self.values)

    def new_full(self, shape, value):
        """Allocate a separate vector filled with the original scalar advantage."""
        return VectorStandIn(shape[0], value)

    def __setitem__(self, interval, value):
        """Assign a scalar to the exact class-token slice selected by the parser."""
        for index in range(*interval.indices(len(self.values))):
            self.values[index] = value


class AuditTests(unittest.TestCase):
    """Exercise routing values and fallback diagnostics without a torch runtime."""

    def test_applied_and_fallback_metadata(self):
        """Every enabled response retains its original contribution diagnostics."""
        parts = dict(assessment=.2, structure=.1, object_iou=.8, situation_iou=.4)
        value = sum(parts.values())
        cases = [([PREFIX, ' Normal', SUFFIX], True, 'ok', 'Normal', True, False),
                 ([PREFIX, ' Normal', '\nSituation: cut'], False, 'ok', 'Normal', False, True),
                 ([PREFIX, ' Norma'], False, 'malformed_assessment', '', False, False),
                 ([PREFIX, ' Normal\n', 'Situation: cut'], False,
                  'class_token_crosses_other_field_content', 'Normal', False, False)]
        for pieces, terminated, reason, label, closed, incomplete in cases:
            with self.subTest(pieces=pieces):
                tokenizer, ids, _ = setup_span(pieces, terminated)
                routed, audit = credit_loss_arguments(VectorStandIn(len(ids)), tokenizer, ids,
                                                     terminated, value, parts, True)
                self.assertEqual(audit['parser_version'], 'v2')
                self.assertEqual(audit['reason'], reason)
                self.assertEqual(audit['label'], label)
                self.assertEqual(audit['completion_terminated'], terminated)
                self.assertEqual(audit['answer_closed'], closed)
                self.assertEqual(audit['accepted_incomplete_tail'], incomplete)
                self.assertEqual(audit['component_contributions'], parts)
                self.assertEqual(audit['original_advantage'], value)
                if reason == 'ok':
                    self.assertEqual(routed.values, [value, value - (parts['object_iou'] + parts['situation_iou']), value])
                    self.assertEqual(audit['modified_tokens'], 1)
                else:
                    self.assertIs(routed, value)
                    self.assertEqual(audit['modified_tokens'], 0)

    def test_v1_valid_response_routing_numeric_parity(self):
        """Old-valid complete samples keep the exact v1 arithmetic and indices."""
        generator = random.Random(20261001)
        tokenizer, ids, span = setup_span([PREFIX, ' Ab', 'normal', SUFFIX, '<|im_end|>'])
        for _ in range(100):
            parts = {name: generator.uniform(-3, 3) for name in COMPONENTS}
            value = sum(parts.values())
            routed, audit = credit_loss_arguments(VectorStandIn(len(ids)), tokenizer, ids,
                                                 True, value, parts, True)
            localization = parts['object_iou'] + parts['situation_iou']
            retained = value - localization
            self.assertEqual(routed.values, [value, retained, retained, value, value])
            self.assertEqual((span.token_start, span.token_end), (1, 3))
            self.assertEqual(audit['removed_localization_credit'], localization)
            self.assertEqual(audit['class_advantage'], retained)
            self.assertFalse(audit['accepted_incomplete_tail'])

    def test_eos_advantage_is_preserved(self):
        """Only multi-token class values change when EOS follows the last word."""
        pieces = [PREFIX, ' Ab', 'normal', '<|im_end|>']
        tokenizer, ids, _ = setup_span(pieces, True, eos_token_id=3)
        parts = dict(assessment=.2, structure=.1, object_iou=.8, situation_iou=.4)
        value = sum(parts.values())
        routed, audit = credit_loss_arguments(VectorStandIn(4), tokenizer, ids, True, value, parts, True)
        retained = value - (parts['object_iou'] + parts['situation_iou'])
        self.assertEqual(routed.values, [value, retained, retained, value])
        self.assertEqual(audit['modified_tokens'], 2)


class RoutingTests(unittest.TestCase):
    """Check opt-in and alpha-zero dispatch without touching a model or device."""

    def invoke(self, config):
        """Supply inert objects to the public optimizer-window dispatcher."""
        from optimized_runtime import optimizer_window
        return optimizer_window(None, None, None, None, None, None, config, None, None, 1, None, None)

    def test_alpha_zero_disabled_uses_frozen_baseline(self):
        """Disabled credit and disabled CE take the byte-preserved G2 path."""
        with patch('optimized_runtime.baseline_window') as baseline, patch('optimized_runtime._ce_optimizer_window') as changed:
            baseline.return_value.return_value = 'baseline'
            result = self.invoke(dict(assessment_ce_alpha=0., assessment_localization_credit=False))
            self.assertEqual(result, 'baseline')
            changed.assert_not_called()

    def test_enabled_alpha_zero_does_not_bypass_credit(self):
        """CE alpha zero is independent of the new class-credit switch."""
        with patch('optimized_runtime.baseline_window') as baseline, patch('optimized_runtime._ce_optimizer_window') as changed:
            changed.return_value = 'credit'
            result = self.invoke(dict(assessment_ce_alpha=0., assessment_localization_credit=True))
            self.assertEqual(result, 'credit')
            baseline.assert_not_called()

    def test_positive_alpha_disabled_keeps_ce_path(self):
        """Disabling credit must not accidentally disable existing Assessment CE."""
        with patch('optimized_runtime.baseline_window') as baseline, patch('optimized_runtime._ce_optimizer_window') as changed:
            changed.return_value = 'ce'
            result = self.invoke(dict(assessment_ce_alpha=.001, assessment_localization_credit=False))
            self.assertEqual(result, 'ce')
            baseline.assert_not_called()


HAS_TORCH = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH, 'CPU torch unavailable; execute these tests in server .venv before GPU work')
class ObjectiveTests(unittest.TestCase):
    """Use the frozen real objective on CPU to check loss and gradient routing."""

    def setUp(self):
        """Import torch only for CPU math; never request a CUDA device."""
        import torch
        self.torch = torch
        spec = importlib.util.spec_from_file_location('frozen_objective', ROOT / 'tests/fixtures/objective.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.loss_fn = module.grpo_loss

    def test_only_class_surrogate_gradient_changes(self):
        """Non-class loss gradients and sampled KL remain exactly identical."""
        torch = self.torch
        tokenizer, ids, span = setup_span([PREFIX, ' Ab', 'normal', SUFFIX, '<|im_end|>'])
        parts = dict(assessment=.2, structure=.1, object_iou=.8, situation_iou=.4)
        value = sum(parts.values())
        current = torch.tensor([-.8, -.5, -.9, -1.1, -.6], dtype=torch.float64, requires_grad=True)
        old = torch.tensor([-1., -.6, -.5, -1., -.9], dtype=torch.float64)
        reference = torch.tensor([-.7, -.9, -.8, -.9, -1.], dtype=torch.float64)
        routed, audit = credit_loss_arguments(current, tokenizer, ids, True, value, parts, True)
        expected = torch.full_like(current, value)
        expected[span.token_start:span.token_end] = value - parts['object_iou'] - parts['situation_iou']
        torch.testing.assert_close(routed, expected)
        original_loss, original_report = self.loss_fn(current, old, reference, value)
        changed_loss, changed_report = self.loss_fn(current, old, reference, routed)
        self.assertEqual(original_report, changed_report)
        first = torch.autograd.grad(original_loss, current, retain_graph=True)[0]
        second = torch.autograd.grad(changed_loss, current)[0]
        for index in (0, 3, 4):
            self.assertEqual(first[index].item(), second[index].item())
        self.assertTrue(torch.isfinite(second).all())
        self.assertEqual(audit['modified_tokens'], 2)
        self.assertAlmostEqual(audit['class_advantage'], .3)

    def test_fallback_retains_full_loss(self):
        """An invalid field returns exactly the same scalar objective and gradient."""
        torch = self.torch
        tokenizer, ids, _ = setup_span([PREFIX, ' Norma', SUFFIX])
        current = torch.full((3,), -.5, dtype=torch.float64, requires_grad=True)
        parts = dict(assessment=.2, structure=.1, object_iou=.8, situation_iou=.4)
        original = sum(parts.values())
        routed, report = credit_loss_arguments(current, tokenizer, ids, True, original, parts, True)
        self.assertIs(routed, original)
        self.assertEqual(report['modified_tokens'], 0)

    def test_constant_tensor_equals_scalar_objective(self):
        """A zero-localization contribution changes neither scalar loss nor gradients."""
        torch = self.torch
        tokenizer, ids, _ = setup_span([PREFIX, ' Normal', SUFFIX])
        current = torch.tensor([-.7, -.8, -.9], requires_grad=True)
        parts = dict(assessment=.2, structure=.1, object_iou=0., situation_iou=0.)
        value = sum(parts.values())
        routed, _ = credit_loss_arguments(current, tokenizer, ids, True, value, parts, True)
        old = current.detach() - .1
        reference = current.detach() + .05
        first, _ = self.loss_fn(current, old, reference, value)
        second, _ = self.loss_fn(current, old, reference, routed)
        self.assertEqual(first.item(), second.item())
        a = torch.autograd.grad(first, current, retain_graph=True)[0]
        b = torch.autograd.grad(second, current)[0]
        self.assertTrue(torch.equal(a, b))

    def test_credit_enters_clipped_surrogate_before_minimum(self):
        """A sign reversal uses the retained advantage's clipping branch."""
        torch = self.torch
        tokenizer, ids, _ = setup_span([PREFIX, ' Normal', SUFFIX])
        current = torch.tensor([-.4, -.4, -.4], dtype=torch.float64, requires_grad=True)
        old = current.detach() - math.log(1.4)
        reference = current.detach().clone()
        parts = dict(assessment=-.2, structure=-.1, object_iou=.8, situation_iou=.4)
        value = sum(parts.values())
        routed, _ = credit_loss_arguments(current, tokenizer, ids, True, value, parts, True)
        actual, _ = self.loss_fn(current, old, reference, routed, clip=.2, beta=.02)
        ratio = (current - old).exp()
        expected = -torch.minimum(ratio*routed, ratio.clamp(.8, 1.2)*routed).mean()
        self.assertEqual(actual.item(), expected.item())
        gradient = torch.autograd.grad(actual, current)[0]
        self.assertEqual(gradient[0].item(), 0.)
        self.assertGreater(gradient[1].item(), 0.)
        self.assertEqual(gradient[2].item(), 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
