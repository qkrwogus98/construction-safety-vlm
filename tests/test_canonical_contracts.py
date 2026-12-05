"""Run preserved contracts against the canonical code and compare original behavior.

The test-only aliases below let the original unittest files exercise the new
package without editing those archived files. Production imports do not use
these aliases. Tiny injected policies are used for optimizer/gradient checks;
no pretrained model, external API, or GPU is needed.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict
import importlib
import importlib.util
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

from construction_safety_vlm import (
    assessment_loss, credit_assignment, data, evaluation, rewards, trainer,
)
from construction_safety_vlm._support import (
    batch_generation, credit_diagnostics, objective, runner, summarize_credit_logs,
)


REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / 'archive' / 'experiments'
G5 = ARCHIVE / 'construction_g5_batch_generation_20261001'
FOCUS = ARCHIVE / 'construction_situation_focus_20260921'
ALIASES = {
    'core': rewards,
    'assessment_credit': credit_assignment,
    'assessment_ce': assessment_loss,
    'optimized_runtime': trainer,
    'batch_generation': batch_generation,
    'credit_diagnostics': credit_diagnostics,
    'objective': objective,
    'validation': evaluation,
    'train': runner,
    'summarize_credit_logs': summarize_credit_logs,
}
HAS_TORCH = importlib.util.find_spec('torch') is not None


def load_file(path: Path, name: str):
    """Load one immutable source/test under an isolated name, preserving __file__."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load archived fixture: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def original_modules():
    """Load independent reference helpers without leaving legacy aliases installed."""
    old_core = load_file(G5 / 'core.py', 'reference_core')
    old_loss = load_file(G5 / 'assessment_ce.py', 'reference_assessment_loss')
    old_focus = load_file(FOCUS / 'sft_focus/focus_contract.py', 'reference_focus_contract')
    with patch.dict(sys.modules, {'core': old_core, 'assessment_ce': old_loss,
                                 'focus_contract': old_focus}):
        old_credit = load_file(G5 / 'assessment_credit.py', 'reference_credit_assignment')
        old_eval = load_file(G5 / 'validation.py', 'reference_evaluation')
        old_data = load_file(FOCUS / 'prepare_focus_dataset.py', 'reference_data')
    return old_core, old_loss, old_credit, old_eval, old_data


class SyntheticTokenizer:
    """Provide explicit stable pieces for parser/CE parity without model downloads."""

    def __init__(self, label='Normal'):
        """Keep prefix, class, suffix, EOS and both target classes distinguishable."""
        self.pieces = [
            '<focus>box</focus>\n<grounding>object</grounding>\n<answer>\nAssessment:',
            ' ' + label,
            '\nSituation: synthetic state\nRelated objects: object\n</answer>',
            '<EOS>', ' Normal', ' Abnormal',
        ]
        self.eos_token_id = 3
        self.all_special_ids = [3]

    def decode(self, ids, **kwargs):
        """Join fixture pieces and honor the production helper's special-token flag."""
        return ''.join(self.pieces[int(i)] for i in ids
                       if not (kwargs.get('skip_special_tokens') and int(i) == 3))

    def encode(self, text, **kwargs):
        """Encode only the two CE target strings supported by this explicit fixture."""
        return {' Normal': [4], ' Abnormal': [5]}[text]


class CanonicalOriginTests(unittest.TestCase):
    """Prevent a passing suite that accidentally exercises archived implementations."""

    def test_public_functions_belong_to_canonical_package(self):
        """Every function in the six-file walkthrough originates inside src/."""
        expected = {
            data: ('derive_row',), rewards: ('batch_advantages', 'score_components'),
            credit_assignment: ('credit_loss_arguments', 'decompose_batch_contributions'),
            assessment_loss: ('build_assessment_ce_plan', 'assessment_nll'),
            trainer: ('optimizer_window', '_ce_optimizer_window'),
            evaluation: ('summarize',),
        }
        source_root = (REPO / 'src/construction_safety_vlm').resolve()
        for module, names in expected.items():
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(source_root))
            for name in names:
                function = getattr(module, name)
                self.assertEqual(function.__module__, module.__name__)
                self.assertTrue(Path(function.__code__.co_filename).resolve().is_relative_to(source_root))

    def test_legacy_test_imports_point_to_canonical_modules(self):
        """Test-only compatibility names must be the exact canonical module objects."""
        for name, module in ALIASES.items():
            self.assertIs(sys.modules[name], module)
            self.assertTrue(module.__name__.startswith('construction_safety_vlm.'))

    def test_runner_rejects_an_unmarked_historical_config(self):
        """The relocated runner requires explicit opt-in to its new implementation."""
        import json
        historical = json.loads((G5 / 'configs/g5_batched_3epoch_1024.json').read_text())
        for value in (None, 'historical-g5', 'canonical-care-v2'):
            config = dict(historical)
            if value is not None:
                config['implementation'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                runner.validate_config(config, 'profile')
        runner.validate_config(dict(historical, implementation='canonical-care-v1'), 'profile')


class BeforeAfterTests(unittest.TestCase):
    """Compare the extracted research behavior with independent archived helpers."""

    @classmethod
    def setUpClass(cls):
        """Read reference code once; no model or research dataset is opened."""
        cls.old_rewards, cls.old_loss, cls.old_credit, cls.old_eval, cls.old_data = original_modules()

    def row(self):
        """Return a fully synthetic approved-v5-shaped record with a coarse box."""
        return {
            'id': 'synthetic-row', 'width': 1000, 'height': 500,
            'prompt': 'Return exactly one <grounding> block followed by one <answer> block:',
            'answer': '<grounding>Object: worker; Box: [0, 0, 100, 100]</grounding>\n'
                      '<answer>Assessment: Abnormal</answer>',
            'metadata': {'situation_bboxes_xyxy_px': [[-2, 10, 1002, 490]]},
        }

    def test_data_derivation_preserves_answer_and_matches_original(self):
        """The new data entry retains the approved answer and the clipping audit."""
        row = self.row()
        before = copy.deepcopy(row)
        actual = data.derive_row(row, 'train', 5.0)
        expected = self.old_data.derive_row(row, 'train', 5.0)
        self.assertEqual(actual, expected)
        self.assertEqual(row, before)
        self.assertTrue(actual[0]['answer'].endswith(row['answer']))
        self.assertEqual(actual[0]['focus_bbox_normalized_1000'], [0.0, 20.0, 1000.0, 980.0])
        self.assertTrue(actual[1]['was_clipped'])

    def test_data_rejects_large_overshoot_in_both_implementations(self):
        """A refactor may not quietly broaden the source annotation clipping policy."""
        row = self.row()
        row['metadata']['situation_bboxes_xyxy_px'][0][0] = -6
        for module in (data, self.old_data):
            with self.assertRaises(ValueError):
                module.derive_row(row, 'train', 5.0)

    def test_rewards_and_credit_match_across_both_normalization_arms(self):
        """Compare original arithmetic over deterministic varied groups and weights."""
        rng = random.Random(20261205)
        for _ in range(15):
            groups = [[{key: rng.random() for key in rewards.COMPONENTS} for _ in range(n)]
                      for n in (4, 3)]
            weights = {key: rng.random() * 2 for key in rewards.COMPONENTS}
            for arm in ('raw_sum', 'separate_norm'):
                actual = rewards.batch_advantages(groups, arm, weights)
                expected = self.old_rewards.batch_advantages(groups, arm, weights)
                self.assertEqual(actual, expected)
                if arm == 'separate_norm':
                    self.assertEqual(
                        credit_assignment.decompose_batch_contributions(*actual, weights),
                        self.old_credit.decompose_batch_contributions(*expected, weights),
                    )

    def test_ce_plan_and_token_span_match_original(self):
        """Class replacement and exact sampled-ID boundaries survive module renaming."""
        for source_label in ('Normal', 'Abnormal'):
            tokenizer = SyntheticTokenizer(source_label)
            ids = [0, 1, 2, 3]
            for target in ('normal', 'abnormal'):
                actual = assessment_loss.build_assessment_ce_plan(tokenizer, ids, target)
                expected = self.old_loss.build_assessment_ce_plan(tokenizer, ids, target)
                self.assertTrue(actual.valid)
                self.assertEqual(asdict(actual), asdict(expected))
            self.assertEqual(
                asdict(credit_assignment.build_assessment_span(tokenizer, ids, True)),
                asdict(self.old_credit.build_assessment_span(tokenizer, ids, True)),
            )

    @unittest.skipUnless(HAS_TORCH, 'CPU PyTorch required for real CE gradients')
    def test_ce_scalar_and_gradients_match_original(self):
        """A rebuilt CE forward gives identical value and per-token gradients."""
        import torch
        tokenizer = SyntheticTokenizer('Normal')
        new_plan = assessment_loss.build_assessment_ce_plan(tokenizer, [0, 1, 2, 3], 'abnormal')
        old_plan = self.old_loss.build_assessment_ce_plan(tokenizer, [0, 1, 2, 3], 'abnormal')
        new_probs = torch.tensor([-.2, -.8], dtype=torch.float64, requires_grad=True)
        old_probs = new_probs.detach().clone().requires_grad_(True)
        new_value = assessment_loss.assessment_nll(new_probs, new_plan)
        old_value = self.old_loss.assessment_nll(old_probs, old_plan)
        self.assertEqual(new_value.item(), old_value.item())
        self.assertTrue(torch.equal(torch.autograd.grad(new_value, new_probs)[0],
                                    torch.autograd.grad(old_value, old_probs)[0]))
        self.assertEqual(assessment_loss.mean_image_nll([new_value, new_value]).item(),
                         self.old_loss.mean_image_nll([old_value, old_value]).item())

    def test_evaluation_keeps_unparsed_predictions_in_population(self):
        """A missing prediction remains in support and metric denominators."""
        records = []
        for gt, pred, iou in [('normal', 'normal', .8), ('abnormal', None, .6),
                              ('abnormal', 'normal', .1)]:
            records.append({'gt_assessment': gt, 'predicted_assessment': pred,
                            'hit_token_budget': pred is None,
                            'rewards': dict(assessment=float(gt == pred), structure=float(pred is not None),
                                            object_iou=iou, situation_iou=iou)})
        result = evaluation.summarize(records)
        self.assertEqual(result, self.old_eval.summarize(records))
        self.assertEqual(result['samples'], 3)
        self.assertEqual(result['judgment_parse_failures'], 1)
        self.assertEqual(result['classes']['abnormal']['support'], 2)
        self.assertEqual(result['classes']['abnormal']['recall'], 0.0)
        self.assertAlmostEqual(result['macro_f1'], 1 / 3)
        self.assertAlmostEqual(result['situation_iou_at_05'], 2 / 3)


class SemanticAST(ast.NodeTransformer):
    """Ignore import paths/docstrings while retaining the actual optimizer math."""

    def visit_Import(self, node):
        """Imports are intentionally different between flat and package layouts."""
        return None

    def visit_ImportFrom(self, node):
        """Package qualification changes must not hide numerical changes."""
        return None

    def visit_Expr(self, node):
        """Omit explanatory string statements only; retain calls and expressions."""
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return self.generic_visit(node)


def optimizer_math_ast(path):
    """Select the original comparison's normalization-to-update computation block."""
    tree = ast.parse(Path(path).read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == '_ce_optimizer_window')
    start = next(i for i, node in enumerate(function.body)
                 if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Tuple) and
                         [element.id for element in target.elts if isinstance(element, ast.Name)]
                         == ['advantages', 'audits', 'batch_audit'] for target in node.targets))
    block = ast.Module(body=copy.deepcopy(function.body[start:]), type_ignores=[])
    return ast.dump(SemanticAST().visit(block), include_attributes=False)


def load_tests(loader, standard_tests, pattern):
    """Bind all 69 inherited contracts to canonical modules, with explicit guards."""
    if not G5.is_dir():
        raise FileNotFoundError(f'Preserved reference archive is required: {G5}')
    sys.modules.update(ALIASES)
    suites = [standard_tests]
    for path in sorted((G5 / 'tests').glob('test_*.py')):
        module = load_file(path, 'canonical_contract_' + path.stem)
        if path.name == 'test_assessment_credit.py':
            if module.credit_loss_arguments is not credit_assignment.credit_loss_arguments:
                raise AssertionError('Archived credit implementation was accidentally loaded')

            def canonical_objective_setup(self):
                """Exercise the packaged objective, not the archived fixture objective."""
                import torch
                self.torch = torch
                self.loss_fn = objective.grpo_loss

            module.ObjectiveTests.setUp = canonical_objective_setup
        if path.name == 'test_batch_runtime.py':
            if module.changed is not trainer or module.train is not runner:
                raise AssertionError('Archived trainer or validator was accidentally loaded')

            historical_configuration = module.configuration

            def canonical_configuration(size=1, original=historical_configuration):
                """Mark synthetic test configs for the new runner's deliberate opt-in."""
                return dict(original(size), implementation='canonical-care-v1')

            module.configuration = canonical_configuration

            def ast_math_matches(self):
                """The optimizer arithmetic matches, allowing package imports/comments."""
                original = ARCHIVE / 'construction_g2_assessment_credit_20261001/optimized_runtime.py'
                self.assertEqual(optimizer_math_ast(original), optimizer_math_ast(trainer.__file__))

            module.ConfigAndSourceTests.test_optimizer_calculation_source_is_byte_preserved = None
            module.ConfigAndSourceTests.test_optimizer_math_ast_matches_archive = ast_math_matches
            archived_setup = module.FixedRolloutWindowTests.setUp

            def canonical_runtime_setup(self, setup=archived_setup):
                """Keep the independent tiny-policy fixture but use the canonical loss."""
                setup(self)
                runtime = list(self.runtime)
                runtime[1] = objective.grpo_loss
                self.runtime = tuple(runtime)

            module.FixedRolloutWindowTests.setUp = canonical_runtime_setup
        suites.append(loader.loadTestsFromModule(module))
    return unittest.TestSuite(suites)
