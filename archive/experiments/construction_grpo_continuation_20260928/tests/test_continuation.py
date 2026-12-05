"""Regression checks for epoch coverage and trustworthy best-checkpoint selection."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from best_checkpoint import atomic, update_best
from continuation import epoch_plan, continuation_schedule
from core import stable_order
from recovery import digest
from validation import summarize, digest as json_digest


class EpochTests(unittest.TestCase):
    def test_two_complete_deterministic_epochs_and_resume(self):
        """Every epoch covers the pool once and a resumed suffix is identical."""
        rows = [dict(id=str(i)) for i in range(20)]
        plan = epoch_plan(rows, 2, 2, 42)
        self.assertEqual(plan[:20], stable_order(rows, 42, 0))
        self.assertEqual(plan[20:], stable_order(rows, 42, 1))
        self.assertNotEqual(plan[:20], plan[20:])
        self.assertEqual(plan[26:], epoch_plan(list(reversed(rows)), 2, 2, 42)[26:])
        self.assertEqual(len({r['id'] for r in plan[20:]}), 20)

    def test_schedule(self):
        """Additional evaluations occur every 1,000 updates and once at the horizon."""
        self.assertEqual(continuation_schedule(6588, 13176, 1000),
                         [7588, 8588, 9588, 10588, 11588, 12588, 13176])

    def test_partial_batch_rejected(self):
        """No epoch may drop a trailing image or silently create a smaller batch."""
        with self.assertRaises(ValueError):
            epoch_plan([dict(id=str(i)) for i in range(3)], 2, 2, 42)


def fixture(run, step, predictions):
    """Construct checksum-bound complete validation/checkpoint pairs without a model."""
    run.mkdir(parents=True, exist_ok=True)
    atomic(run / 'run_control.json', dict(run_hash='fixture', horizon=10))
    checkpoint = run / f'checkpoint-{step}'
    checkpoint.mkdir()
    for name in ('adapter_model.safetensors', 'adapter_config.json', 'state.pt'):
        (checkpoint / name).write_text(str(step))
    atomic(checkpoint / 'COMPLETE.json', dict(step=step, identity='fixture',
           files={p.name:digest(p) for p in checkpoint.iterdir()}))
    ids = ['n', 'a']
    identity = dict(ids=ids, greedy=True, scope='full_validation', run_hash='fixture',
                    step=step, max_new_tokens=640, checkpoint_sha256=digest(checkpoint/'COMPLETE.json'))
    atomic(run/'validation'/f'step-{step:06d}'/'identity.json', identity)
    records = [dict(id=i, gt_assessment=gt, predicted_assessment=pred,
                    hit_token_budget=False, rewards=dict(assessment=float(gt==pred), structure=1.,
                    object_iou=.9, situation_iou=.9))
               for i,gt,pred in zip(ids, ('normal','abnormal'), predictions)]
    result = dict(step=step, complete=True, scope='full_validation', identity_hash=json_digest(identity),
                  records=records, **summarize(records))
    path=run/'validation'/f'step-{step:06d}.json'
    atomic(path,result)
    return path


class BestTests(unittest.TestCase):
    def test_select_best_keep_latest_and_earliest_tie(self):
        """Best selection does not overwrite recovery state or prefer a later tied model."""
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'
            fixture(run,0,['normal',None])
            fixture(run,5,['normal','abnormal'])
            fixture(run,10,['normal','abnormal'])
            atomic(run/'LATEST.json', dict(step=10))
            self.assertEqual(update_best(run,expected=2)['step'],5)
            self.assertEqual(json.loads((run/'LATEST.json').read_text()),dict(step=10))

    def test_partial_validation_is_never_selected(self):
        """An interrupted validation cannot beat the completed baseline."""
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'
            fixture(run,0,['normal',None])
            path=fixture(run,5,['normal','abnormal'])
            value=json.loads(path.read_text());value['complete']=False;atomic(path,value)
            self.assertEqual(update_best(run,expected=2)['step'],0)

    def test_population_and_metric_tampering_rejected(self):
        """Full counts alone are insufficient: require unique exact IDs and recomputed metrics."""
        for modification in ('ids','macro_f1'):
            with self.subTest(modification=modification), tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)/'run';path=fixture(run,0,['normal','abnormal'])
                value=json.loads(path.read_text())
                if modification=='ids':value['records'][1]['id']='n'
                else:value['macro_f1']=.5
                atomic(path,value)
                with self.assertRaises(ValueError):update_best(run,expected=2)

    def test_parent_best_remains_eligible(self):
        """Continuation compares against the best first-epoch model, not only its last step."""
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/'parent';child=Path(tmp)/'child';child.mkdir()
            fixture(parent,5,['normal','abnormal'])
            fixture(child,10,['normal',None])
            best=update_best(child,[parent],expected=2)
            self.assertEqual(best['source_run'],str(parent))


if __name__=='__main__':
    unittest.main()
