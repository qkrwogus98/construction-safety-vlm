"""Check field boundaries and direct loss gradients against explicit expectations."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from token_credit import (ROUTING_VERSION, build_token_credit_plan, token_credit_loss_arguments,
                          validate_token_credit_config, credit_identity)
from assessment_credit import credit_loss_arguments
from test_assessment_credit import PieceTokenizer

TEXT = ('<focus>\nSituation Box: [10, 20, 900, 950]\n</focus>\n'
        '<grounding>\nObject: mobile scaffold; Box: [30, 40, 800, 920]\n</grounding>\n'
        '<answer>\nAssessment: Normal\nSituation: Workers stand on the scaffold.\n'
        'Related objects: mobile scaffold\n</answer>')
PARTS = dict(assessment=-0.4, structure=0.2, object_iou=0.7, situation_iou=0.5)
HAS_TORCH = importlib.util.find_spec('torch') is not None


def character_case(text=TEXT, terminated=True):
    """Give every character its own sampled token and append one declared EOS."""
    pieces = list(text) + (['<|im_end|>'] if terminated else [])
    eos = len(pieces) - 1 if terminated else None
    tokenizer = PieceTokenizer(pieces, eos, [eos] if terminated else [])
    return tokenizer, list(range(len(pieces)))


class FieldPlanTests(unittest.TestCase):
    """Exercise valid, wrong, truncated, ambiguous and byte-split completions."""

    def test_values_and_syntax_have_distinct_roles(self):
        """Coordinates/classes/names receive semantic credit; delimiters do not."""
        tokenizer, ids = character_case()
        plan = build_token_credit_plan(tokenizer, ids, True)
        self.assertEqual(plan.reason, 'ok')
        for needle, expected in [('10', 'situation_iou'), ('30', 'object_iou'),
                                 ('mobile scaffold', 'object_iou'), ('Normal', 'assessment'),
                                 ('Workers', 'shared'), ('Assessment:', 'structure'),
                                 ('[', 'structure'), (',', 'structure'), ('</answer>', 'structure')]:
            start = TEXT.index(needle)
            for position in range(start, start + len(needle)):
                if TEXT[position] != ' ':
                    self.assertEqual(plan.roles[position], expected)
        self.assertEqual(plan.roles[-1], 'structure')
        self.assertEqual(plan.object_count, 1)

    def test_multiple_objects_and_wrong_geometry_still_receive_credit(self):
        """The router must not discard a prediction merely because its box is wrong."""
        text = TEXT.replace('[10, 20, 900, 950]', '[-10, 2000, 0, 0]').replace(
            '</grounding>', 'Object: worker; Box: [800, 900, 20, 10]\n</grounding>')
        tokenizer, ids = character_case(text)
        plan = build_token_credit_plan(tokenizer, ids, True)
        self.assertEqual(plan.reason, 'ok')
        self.assertEqual(plan.object_count, 2)
        self.assertEqual(plan.roles[text.index('-10')], 'situation_iou')
        self.assertEqual(plan.roles[text.index('worker;')], 'object_iou')

    def test_malformed_document_falls_back_as_a_whole(self):
        """Duplicate/mis-scoped/partial fields cannot silently receive guessed credit."""
        bad = [TEXT[:TEXT.index('Situation:')], TEXT.replace('</answer>', ''),
               TEXT.replace('Normal\n', 'Normal\nAssessment: Abnormal\n'),
               TEXT.replace('Object: mobile scaffold; Box:', 'Object: ; Box:'),
               TEXT.replace('Situation:', 'Finding:'),
               TEXT.replace('Situation Box:', 'Box:'),
               TEXT.replace('Object: mobile scaffold; Box:', 'Box: mobile scaffold; Object:'),
               TEXT.replace('Workers stand on the scaffold.', '   '),
               TEXT.replace('</grounding>', 'unrecognized text\n</grounding>')]
        for text in bad:
            with self.subTest(text=text):
                tokenizer, ids = character_case(text)
                plan = build_token_credit_plan(tokenizer, ids, True)
                self.assertEqual(set(plan.roles), {'care_v1'})

    def test_closed_document_without_eos_is_safe(self):
        """A fully closed response can be routed even when the token budget ended."""
        tokenizer, ids = character_case(terminated=False)
        self.assertEqual(build_token_credit_plan(tokenizer, ids, False).reason, 'ok')

    def test_horizontal_space_may_share_a_class_token(self):
        """The actual sampled leading-space token is retained without encode()."""
        start = TEXT.index(' Normal')
        pieces = list(TEXT[:start]) + [' Normal'] + list(TEXT[start + len(' Normal'):])
        tokenizer = PieceTokenizer(pieces)
        plan = build_token_credit_plan(tokenizer, range(len(pieces)), False)
        self.assertEqual(plan.reason, 'ok')
        self.assertEqual(plan.roles[start], 'assessment')

    def test_crossing_a_label_or_newline_falls_back_only_for_that_token(self):
        """One ambiguous token does not erase safe routing on the rest of the response."""
        for needle in (': Normal', 'Normal\n', '[10', 'scaffold;'):
            start = TEXT.index(needle)
            pieces = list(TEXT[:start]) + [needle] + list(TEXT[start + len(needle):])
            plan = build_token_credit_plan(PieceTokenizer(pieces), range(len(pieces)), False)
            self.assertEqual(plan.reason, 'partial_fallback')
            self.assertEqual(plan.roles[start], 'care_v1')
            self.assertEqual(plan.roles.count('care_v1'), 1)

    def test_byte_split_unicode_uses_stable_prefix_groups(self):
        """An incomplete UTF-8 prefix is not mistaken for a new field boundary."""
        text = TEXT.replace('Workers', '작업자')
        data = text.encode('utf-8')

        class ByteTokenizer:
            """Expose raw bytes to simulate a byte-level vocabulary."""
            eos_token_id = None
            all_special_ids = []

            def decode(self, ids, **kwargs):
                """Decode incomplete character prefixes with a replacement marker."""
                return bytes(ids).decode('utf-8', errors='replace')

        plan = build_token_credit_plan(ByteTokenizer(), list(data), False)
        start = text[:text.index('작업자')].encode('utf-8')
        self.assertEqual(plan.reason, 'ok')
        self.assertEqual(set(plan.roles[len(start):len(start) + len('작업자'.encode())]), {'shared'})

    def test_internal_specials_or_padding_cannot_be_routed(self):
        """Only a genuine final EOS is syntax; untrimmed padding is rejected."""
        tokenizer, ids = character_case()
        for changed_ids, terminated in [(ids + [ids[-1]], True), (ids, False),
                                        (ids[:3] + [ids[-1]] + ids[3:], True)]:
            plan = build_token_credit_plan(tokenizer, changed_ids, terminated)
            self.assertEqual(plan.reason, 'unexpected_special_or_untrimmed_padding')


class ConfigurationTests(unittest.TestCase):
    """Bind routing changes to explicit validation and run identities."""

    def setUp(self):
        """Load the approved candidate without resolving any remote file path."""
        self.config = json.loads((ROOT / 'configs/care_v2_fields_3epoch_1024.json').read_text())

    def test_invalid_routing_settings_are_rejected(self):
        """No typo, invalid scale or missing fallback can silently become CARE-v1."""
        validate_token_credit_config(self.config)
        bad = [('token_credit_routing', 'care_v3'), ('shared_credit_scale', -1),
               ('shared_credit_scale', 1.1), ('shared_credit_scale', float('nan')),
               ('shared_credit_scale', True), ('invalid_span_fallback', 'zero'),
               ('assessment_localization_credit', False), ('arm', 'raw_sum'),
               ('advantage_batch_normalization', False)]
        for key, value in bad:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_token_credit_config(dict(self.config, **{key: value}))

    def test_run_identity_changes_with_routing_or_scale(self):
        """Resuming with a different credit assignment must change the run hash."""
        from train import canonical_hash, validate_config
        validate_config(self.config, 'train')
        original = canonical_hash(credit_identity(self.config))
        for key, value in [('shared_credit_scale', 0.5), ('token_credit_routing', 'care_v1')]:
            self.assertNotEqual(original, canonical_hash(credit_identity(dict(self.config, **{key: value}))))


@unittest.skipUnless(HAS_TORCH, 'CPU torch required')
class DirectGradientTests(unittest.TestCase):
    """Use independent selected-token probabilities to verify loss coefficients."""

    def setUp(self):
        """Load the unchanged objective fixture without constructing a model."""
        import torch
        self.torch = torch
        spec = importlib.util.spec_from_file_location('v2_test_objective', ROOT / 'tests/fixtures/objective.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.loss = module.grpo_loss

    def test_exact_field_weights_and_kl_gradient(self):
        """dL/dlogp equals (-credit + beta*(1-exp(ref-logp)))/token_count."""
        torch = self.torch
        tokenizer, ids = character_case()
        current = torch.full((len(ids),), -2., dtype=torch.float64, requires_grad=True)
        reference = torch.full_like(current, -1.8)
        vector, audit = token_credit_loss_arguments(current, tokenizer, ids, True, 1., PARTS)
        expected = torch.full_like(current, 0.2)
        # Explicit fixture locations form the oracle, independently of parser masks.
        for needle, value in [('10', .5), ('20', .5), ('900', .5), ('950', .5),
                              ('30', .7), ('40', .7), ('800', .7), ('920', .7),
                              ('mobile scaffold', .7), ('Normal', -.4),
                              ('Workers stand on the scaffold.', .25)]:
            start = TEXT.index(needle)
            for index in range(start, start + len(needle)):
                if TEXT[index] != ' ':
                    expected[index] = value
        start = TEXT.rindex('mobile scaffold')
        for index in range(start, start + len('mobile scaffold')):
            if TEXT[index] != ' ':
                expected[index] = .25
        self.assertTrue(torch.equal(vector, expected))
        loss, diagnostics = self.loss(current, current.detach(), reference, vector, .2, .02)
        loss.backward()
        expected_grad = (-expected + .02 * (1 - (reference - current.detach()).exp())) / len(ids)
        self.assertTrue(torch.allclose(current.grad, expected_grad, atol=1e-14, rtol=1e-12))
        self.assertEqual(audit['fallback_tokens'], 0)
        self.assertGreater(diagnostics['kl'], 0)

    def test_invalid_document_retains_exact_care_v1_gradient(self):
        """Malformed tails retain the old class exception as well as all other weights."""
        torch = self.torch
        tokenizer, ids = character_case(TEXT.replace('</answer>', ''))
        first = torch.full((len(ids),), -2., dtype=torch.float64, requires_grad=True)
        second = first.detach().clone().requires_grad_()
        old, _ = credit_loss_arguments(first, tokenizer, ids, True, 1., PARTS, True)
        new, audit = token_credit_loss_arguments(second, tokenizer, ids, True, 1., PARTS)
        self.assertTrue(torch.equal(old, new))
        self.loss(first, first.detach(), first.detach() + .1, old)[0].backward()
        self.loss(second, second.detach(), second.detach() + .1, new)[0].backward()
        self.assertTrue(torch.equal(first.grad, second.grad))
        self.assertEqual(audit['fallback_tokens'], len(ids))

    def test_zero_rewards_leave_kl_active_and_scale_zero_only_removes_shared_credit(self):
        """Zero/tied rewards cannot invent signal or disable the reference penalty."""
        torch = self.torch
        tokenizer, ids = character_case()
        current = torch.full((len(ids),), -2., requires_grad=True)
        zero, _ = token_credit_loss_arguments(current, tokenizer, ids, True, 0., dict.fromkeys(PARTS, 0.))
        self.assertEqual(float(zero.abs().sum()), 0.)
        self.loss(current, current.detach(), current.detach() + .1, zero)[0].backward()
        self.assertTrue(bool((current.grad != 0).all()))
        vector, _ = token_credit_loss_arguments(current, tokenizer, ids, True, 1., PARTS, 0.)
        self.assertEqual(float(vector[TEXT.index('Workers')]), 0.)
        self.assertAlmostEqual(float(vector[TEXT.index('Normal')]), -.4, places=6)

    def test_ambiguous_token_retains_legacy_credit_without_widening(self):
        """A class/newline fused token keeps v1 weight while safe coordinates still change."""
        torch = self.torch
        start = TEXT.index('Normal\n')
        pieces = list(TEXT[:start]) + ['Normal\n'] + list(TEXT[start + len('Normal\n'):])
        tokenizer, ids = PieceTokenizer(pieces), list(range(len(pieces)))
        current = torch.full((len(ids),), -2., dtype=torch.float64)
        old, _ = credit_loss_arguments(current, tokenizer, ids, False, 1., PARTS, True)
        new, audit = token_credit_loss_arguments(current, tokenizer, ids, False, 1., PARTS)
        self.assertIsInstance(old, float)  # The original class parser also rejects this boundary.
        self.assertEqual(float(new[start]), old)
        self.assertEqual(audit['fallback_tokens'], 1)
        self.assertEqual(float(new[TEXT.index('10')]), .5)


if __name__ == '__main__':
    unittest.main()
