"""Verify separate best/final/epoch selections and exclusion of unfinished evaluation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checkpoint_catalog import refresh_catalog


class CatalogTests(unittest.TestCase):
    def test_best_tie_final_and_partial_are_distinct(self):
        """An earlier maximum remains best even when the last epoch scores lower."""
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'validation').mkdir()
            for step,f1,done in [(0,.8,True),(2,.9,True),(3,1.,False),(4,.9,True),(6,.85,True)]:
                folder=root/f'checkpoint-{step}';folder.mkdir();(folder/'COMPLETE.json').write_text('{}')
                (root/'validation'/f'step-{step:06d}.json').write_text(json.dumps(dict(step=step,macro_f1=f1,complete=done,scope='full_validation',samples=2,classes={},means={})))
            refresh_catalog(root,2,3,2)
            self.assertEqual(json.loads((root/'BEST_MACRO_F1.json').read_text())['step'],2)
            self.assertEqual(json.loads((root/'FINAL_CHECKPOINT.json').read_text())['step'],6)
            self.assertEqual([r['step'] for r in json.loads((root/'EPOCH_CHECKPOINTS.json').read_text())['checkpoints']],[2,4,6])

    def test_missing_final_validation_is_not_complete(self):
        """A saved final adapter alone cannot be announced as a completed evaluation."""
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'checkpoint-6';folder.mkdir();(folder/'COMPLETE.json').write_text('{}')
            refresh_catalog(root,2,3,2)
            self.assertFalse((root/'FINAL_CHECKPOINT.json').exists())
            self.assertFalse(json.loads((root/'EPOCH_CHECKPOINTS.json').read_text())['checkpoints'][0]['validation_complete'])


if __name__=='__main__':
    unittest.main()
