"""Protect the scientific control, real assessment parser, and replayable data plan."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT.parent / 'construction_situation_focus_20260921' / 'sft_focus'
BACKEND = ROOT.parent / 'construction_qwen3vl_grpo_20260917'
if not BACKEND.exists():
    BACKEND = ROOT.parent / 'grpo'
sys.path[:0] = [str(ROOT), str(SFT), str(BACKEND)]

from answer_only import validate_profile
from core import score_components
from epoch_plan import EpochBatches, full_validation_schedule
from evaluate_checkpoint import checked_test_rows, initialize_test_control
from focus_contract import parse_focus_response
from object_matching_v2 import ObjectOntology
from prepare import prepare_config
from rewards import assessment, score_response
from situation_prompt_v5 import parse_structure
from train import validate_config
from validation import ValidationStore, summarize, validate_cached_summary
from test_evaluation import record_fixture


def config_fixture() -> dict:
    """Load the actual publication preset rather than maintaining a second config."""
    return json.loads((ROOT / 'configs' / 'chan_adapted_2epoch.json').read_text())


class ProtocolTests(unittest.TestCase):
    """Assert that nominal answer-only configurations cannot silently change method."""

    def test_all_packaged_presets_and_budgets(self):
        """Each shared budget covers the same pool exactly once per epoch."""
        paths = list((ROOT / 'configs').glob('*.json'))
        self.assertGreaterEqual(len(paths), 6)
        for path in paths:
            config = json.loads(path.read_text())
            validate_config(config, 'train')
            self.assertEqual(config['train_steps'] * 2, 13176 * config['epochs'])

    def test_accidental_auxiliary_terms_and_wrong_normalization_rejected(self):
        """Fail closed on non-answer rewards, CE, routing, NaN, and mislabeled arms."""
        edits = [('assessment_ce_alpha', .001), ('assessment_localization_credit', True),
                 ('arm', 'separate_norm'), ('advantage_batch_normalization', True),
                 ('answer_only_preset', 'chan_exact_reproduction'), ('beta', float('nan')),
                 ('weight_decay', float('inf')), ('record_generated_token_ids', False),
                 ('cuda_memory_fraction', 1.1), ('test_expected_samples', 1)]
        for key, value in edits:
            config = config_fixture()
            config[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(config, 'train')
        for component in ('structure', 'object_iou', 'situation_iou'):
            config = config_fixture()
            config['reward_weights'][component] = 1e-9
            with self.subTest(component=component), self.assertRaises(ValueError):
                validate_config(config, 'train')

    def test_prepare_relocates_resources_without_mutating_template(self):
        """Changing deployment paths or seed creates an explicit new configuration."""
        before = config_fixture()
        prepared = prepare_config('chan_adapted', 2, Path('/srv/study'), seed=17)
        self.assertEqual(prepared['dataset_dir'], '/srv/study/data/approved_v6_situation_focus_normalized1000')
        self.assertEqual(prepared['seed'], 17)
        self.assertIn('_seed17', prepared['profile_report'])
        self.assertEqual(before, config_fixture())

    def test_profile_must_match_and_include_actual_measurements(self):
        """Old CARE profiles, incomplete probes, and unmeasured reports cannot pass."""
        identity = dict(code={'train.py': 'sha'}, config={'seed': 17})
        profile = dict(success=True, identity=identity, reached_horizon=True,
                       arm='raw_sum', mode='profile', profile_validation=dict(complete=True),
                       mean_step_seconds=2., peak_allocated_gib=1., peak_reserved_gib=2.)
        validate_profile(profile, identity, 'raw_sum')
        for key, value in [('identity', {}), ('arm', 'separate_norm'), ('success', False),
                           ('profile_validation', {}), ('mean_step_seconds', None),
                           ('peak_reserved_gib', float('nan'))]:
            changed = copy.deepcopy(profile)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_profile(changed, identity, 'raw_sum')

    def test_real_reward_independent_of_missing_boxes_and_bad_focus(self):
        """Use the actual frozen scorer; box/structure failure must not gate correctness."""
        ontology = ObjectOntology({'concepts': {'worker': {'aliases': ['person']}}})
        row = dict(id='example', assessment='normal', width=100, height=100,
                   coordinate_space='normalized_1000_xyxy', object_coordinate_space='original_pixels_xyxy',
                   focus_bbox_normalized_1000=[0, 0, 1000, 1000],
                   objects=[dict(name='worker', bbox_xyxy_px=[0, 0, 50, 50])])
        text = '<focus>broken</focus>\n<grounding>no boxes</grounding>\n<answer>\nAssessment: Normal\n</answer>'
        rewards = score_components(text, row, ontology, score_response, parse_focus_response, parse_structure)
        self.assertEqual(rewards, dict(assessment=1., structure=0., object_iou=0., situation_iou=0.))
        missing = text.replace('</answer>', '')
        contradictory = text.replace('Assessment: Normal', 'Assessment: Normal\nAssessment: Abnormal')
        for invalid in (missing, contradictory):
            self.assertIsNone(assessment(invalid))
            self.assertEqual(score_components(invalid, row, ontology, score_response, parse_focus_response, parse_structure)['assessment'], 0.)

    def test_epoch_reconstruction_at_resume_boundary(self):
        """A fresh planner at any step reconstructs the continuous run's next rows."""
        rows = [dict(id=f'image-{index}') for index in range(12)]
        continuous = EpochBatches(rows, 17, 2)
        expected = [continuous.batch(index) for index in range(18)]
        for index in (0, 5, 6, 11, 12, 17):
            self.assertEqual(EpochBatches(rows, 17, 2).batch(index), expected[index])
        for epoch in range(3):
            observed = [row['id'] for batch, _, _, _ in expected[epoch*6:(epoch+1)*6] for row in batch]
            self.assertEqual(sorted(observed), sorted(row['id'] for row in rows))
        self.assertEqual(full_validation_schedule(13176, 2000, 6588, False),
                         [2000, 4000, 6000, 6588, 8000, 10000, 12000, 13176])

    def test_test_split_rejects_overlap_and_missing_samples(self):
        """Test evaluation must use exactly the declared, previously unseen IDs."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.jsonl'
            path.write_text('{"id":"a"}\n{"id":"b"}\n')
            config = dict(dataset_dir=directory, test_expected_samples=2, seed=17)
            self.assertEqual(len(checked_test_rows(config, set(), set())), 2)
            with self.assertRaises(ValueError):
                checked_test_rows(config, {'a'}, set())
            config['test_expected_samples'] = 3
            with self.assertRaises(ValueError):
                checked_test_rows(config, set(), set())

    def test_evaluation_cache_coverage_checksums_and_combined_summary(self):
        """No partial/corrupt cache may produce a complete scientific result."""
        with tempfile.TemporaryDirectory() as directory:
            store = ValidationStore(Path(directory), dict(ids=['a', 'b'], checkpoint='fixed'))
            records = [record_fixture(identifier) for identifier in ('a', 'b')]
            for record in records:
                record['rewards'].update(structure=1., object_iou=1., situation_iou=1.)
                record['hit_token_budget'] = False
            store.save(records[0])
            with self.assertRaises(ValueError):
                store.completed_records()

            store.save(records[1])
            result = summarize(store.completed_records())
            self.assertEqual(result['joint_object_05'], 1.)
            self.assertEqual(result['samples'], 2)
            self.assertEqual(result['macro_f1'], .5)  # No abnormal support in this fixture.
            summary = dict(complete=True, identity_hash=store.identity_hash, step=1,
                           scope='full_validation', records=records, **result)
            validate_cached_summary(summary, store, 1, 'full_validation')
            for key, value in [('macro_f1', .99), ('scope', 'full_test'), ('step', 2), ('records', [])]:
                corrupted_summary = copy.deepcopy(summary)
                corrupted_summary[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate_cached_summary(corrupted_summary, store, 1, 'full_validation')
            with self.assertRaises(ValueError):
                ValidationStore(Path(directory), dict(ids=['a', 'b'], checkpoint='changed'))
            corrupted = json.loads(store.path('a').read_text())
            corrupted['record']['assessment_success'] = False
            store.path('a').write_text(json.dumps(corrupted))
            with self.assertRaises(ValueError):
                store.completed_records()

    def test_evaluation_stop_control_is_separate_and_resumable(self):
        """Test can stop through stop.py without consuming a training stop request."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / 'STOP_REQUEST.json').write_text('{}')
            folder = initialize_test_control(output, 'fixed-hash', 2)
            self.assertTrue((folder / 'run_control.json').is_file())
            (folder / 'STOP_REQUEST.json').write_text('{"requested":true}')
            self.assertEqual(initialize_test_control(output, 'fixed-hash', 2), folder)
            self.assertFalse((folder / 'STOP_REQUEST.json').exists())
            self.assertEqual(len(list((folder / 'stop_requests').glob('*.json'))), 1)
            self.assertTrue((output / 'STOP_REQUEST.json').is_file())


if __name__ == '__main__':
    unittest.main(verbosity=2)
