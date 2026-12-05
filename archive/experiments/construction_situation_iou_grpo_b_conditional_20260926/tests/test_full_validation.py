"""Guard population coverage and interrupted evaluation, not just happy-path syntax."""
import contextlib
import json
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train
from core import COMPONENTS
from validation import ValidationStore, full_validation_rows, summarize, validation_schedule


class FullValidationTests(unittest.TestCase):
    def test_full_population_includes_odd_count_and_preserves_class_ratio(self):
        """The old balanced sampler would reject 1,647 or silently omit rows."""
        rows = [dict(id=str(i), assessment='normal' if i < 900 else 'abnormal') for i in range(1647)]
        result = full_validation_rows(rows, 1647, 20260917)
        self.assertEqual({r['id'] for r in result}, {r['id'] for r in rows})
        self.assertEqual(sum(r['assessment'] == 'normal' for r in result), 900)
        self.assertEqual(result, full_validation_rows(list(reversed(rows)), 1647, 20260917))
        with self.assertRaises(ValueError):
            full_validation_rows(rows[:20], 1647, 20260917)

    def test_all_arms_have_identical_full_validation_schedule(self):
        """Protect the eight predefined full evaluations, including the nonmultiple final step."""
        for path in ROOT.glob('config_*1epoch.json'):
            c = json.loads(path.read_text())
            train.validate_config(c, 'train')
            self.assertEqual(validation_schedule(c['train_steps'], c['eval_steps']),
                             [0, 1000, 2000, 3000, 4000, 5000, 6000, 6588])
            self.assertEqual(c['validation_expected_samples'], 1647)
            self.assertEqual(c['save_steps'], 200)
        self.assertEqual(validation_schedule(2000, 1000), [0, 1000, 2000])

    def test_foreign_checkpoint_cache_rejected_and_partial_not_summarized(self):
        """Cached answers belong to a specific checkpoint, not just an image ID."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            identity = dict(ids=['a', 'b'], checkpoint='first')
            store = ValidationStore(folder, identity)
            store.save(dict(id='a', answer='saved'))
            with self.assertRaises(ValueError):
                store.completed_records()
            with self.assertRaises(ValueError):
                ValidationStore(folder, dict(identity, checkpoint='second'))
            cached = json.loads(store.path('a').read_text())
            cached['record']['answer'] = 'tampered'
            store.path('a').write_text(json.dumps(cached))
            with self.assertRaises(ValueError):
                store.read('a')

    def test_parse_failure_is_not_dropped_from_accuracy_or_abnormal_recall(self):
        """An unparseable abnormal prediction must remain in the denominator."""
        records = [dict(gt_assessment=gt, predicted_assessment=pred, hit_token_budget=False,
                        rewards=dict.fromkeys(COMPONENTS, float(gt == pred)))
                   for gt, pred in [('normal', 'normal'), ('abnormal', 'abnormal'), ('abnormal', None)]]
        result = summarize(records)
        self.assertAlmostEqual(result['means']['assessment'], 2/3)
        self.assertEqual(result['classes']['abnormal']['recall'], .5)
        self.assertEqual(result['judgment_parse_failures'], 1)
        self.assertFalse(result['semantic_state_factuality_evaluated'])

    def test_actual_evaluator_resumes_images_and_restores_rng(self):
        """Interrupt real evaluation control flow, reload its cache, and verify exact completion."""
        calls = []

        @contextlib.contextmanager
        def preserved_rng():
            """Mimic the backend RNG-preservation contract without requiring a GPU."""
            before = random.getstate()
            try:
                yield
            finally:
                random.setstate(before)

        def sample(model, processor, prefix, budget, stochastic):
            """Return deterministic mock text while simulating a stop after the first image."""
            self.assertFalse(stochastic)
            calls.append(prefix['row_id'])
            random.random()
            if len(calls) == 1:
                train.STOP = True
            return [1, 2], 'Assessment: Normal', True

        class Model:
            """Expose the train/eval mode flag needed by the evaluation wrapper."""
            training = True

            def train(self, flag):
                """Restore the caller's mode after validation."""
                self.training = flag

        backend = types.SimpleNamespace(
            verify_checkpoint=lambda path, hash_: 0, evaluation_rng=preserved_rng,
            prompt_inputs=lambda processor, row: dict(row_id=row['id'], input_ids=types.SimpleNamespace(shape=(1, 3))),
            sample=sample)
        runtime = (backend, None, None, None, None, None, None, None)
        rewards_module = types.SimpleNamespace(assessment=lambda answer: 'normal')
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'rewards': rewards_module}), \
             patch.object(train, 'score_components', return_value=dict.fromkeys(COMPONENTS, 1.0)), \
             patch.object(train, 'log'):
            output = Path(tmp)
            (output/'checkpoint-0').mkdir()
            (output/'checkpoint-0'/'COMPLETE.json').write_text('{}')
            image = output/'image.bin'
            image.write_bytes(b'fixed image')
            rows = [dict(id=x, image=str(image), image_sha256=train.sha256(image),
                         scenario='test', assessment='normal') for x in ['a', 'b', 'c']]
            config, source = dict(max_new_tokens=4), dict(max_length=10)
            train.STOP = False
            rng = random.getstate()
            model = Model()
            first = train.evaluate(model, None, rows, runtime, None, config, output, 0, 'hash', 'full_validation', source)
            self.assertFalse(first['complete'])
            self.assertFalse((output/'validation'/'step-000000.json').exists())
            self.assertEqual(random.getstate(), rng)
            train.STOP = False
            second = train.evaluate(model, None, rows, runtime, None, config, output, 0, 'hash', 'full_validation', source)
            self.assertTrue(second['complete'])
            self.assertEqual(second['samples'], 3)
            self.assertEqual(calls, ['a', 'b', 'c'])
            self.assertEqual(random.getstate(), rng)
            self.assertTrue(model.training)
            train.evaluate(model, None, rows, runtime, None, config, output, 0, 'hash', 'full_validation', source)
            self.assertEqual(calls, ['a', 'b', 'c'])
        train.STOP = False


if __name__ == '__main__':
    unittest.main(verbosity=2)
