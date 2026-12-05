"""Verify the pilot cannot silently become a short held-out evaluation or full study."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pilot_schedule_fixture',ROOT/'tests/test_trainer_contract.py')
fixture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixture)
import data_contract


class PilotScheduleTests(unittest.TestCase):
    """Exercise scheduling with real checkpoint transactions and CPU-only fake tensors."""

    def test_strict_bounded_pilot_configuration(self):
        """Reject evaluation, excessive budgets and malformed caps rather than weakening production."""
        config = json.loads((ROOT/'configs/pilot50.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'config.json'
            path.write_text(json.dumps(config))
            self.assertEqual(data_contract.read_config(path)['max_steps'],50)
            for change in ({'max_steps':51},{'max_steps':True},{'evaluate_at_start':True},
                           {'evaluate_at_end':True},{'eval_steps':25},{'run_purpose':'other'}):
                with self.subTest(change=change):
                    path.write_text(json.dumps({**config,**change}))
                    with self.assertRaises(ValueError):data_contract.read_config(path)

    def test_pilot_skips_validation_and_saves_exact_budget(self):
        """Three bounded updates preserve all six IDs and save the last partial save interval."""
        f = fixture.TrainerContractTests()
        f.setUp()
        try:
            initial=f.output.parent/'initializer';initial.mkdir()
            fixture.FakeModel().save_pretrained(initial)
            config = {**f.config,'stage':'grpo','max_steps':3,'save_steps':2,
                      'evaluate_at_start':False,'evaluate_at_end':False,
                      'run_purpose':'coordinate_signal_pilot','initial_adapter_path':str(initial), 'reference_adapter_path':str(initial),
                      'judge_config':str(f.output.parent/'judge.json')}
            Path(config['judge_config']).write_text('{}')
            profile=f.output.parent/'judge-profile.json';profile.write_text('{"model_returned":"fixture"}')
            f.args.live_judge=True;f.args.judge_profile=profile
            judge=types.SimpleNamespace(returned_model='fixture',close=lambda:None)
            modules={'judge_protocol':types.SimpleNamespace(CachedJudge=lambda *a,**k:judge)}
            seen=[];rows=[{'id':str(i)} for i in range(10)]
            with f._training_patches(seen,lambda output:False):
                with mock.patch.object(fixture.train,'full_validation',side_effect=AssertionError('pilot evaluated validation')):
                    fixture.train.train_run(f.args,config,f.identity,rows,[],modules,{})
            checkpoint,state=fixture.train.find_checkpoint(f.output,f.identity['key'])
            self.assertEqual((state['step'],state['offset'],state['phase']),(3,6,'train'))
            self.assertEqual(len(set(sum(seen,[]))),6)
            self.assertFalse((f.output/'validation').exists())
            self.assertTrue((f.output/'checkpoint-2').exists())
            self.assertTrue((f.output/'checkpoint-3').exists())
        finally:
            f.tearDown()


if __name__=='__main__':
    unittest.main()
