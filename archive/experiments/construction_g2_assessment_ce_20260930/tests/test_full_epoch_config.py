"""Ensure full-data runs cover one epoch rather than silently retaining pilot steps."""
import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from train import validate_config


class FullEpochConfigTests(unittest.TestCase):
    def test_exact_full_epoch_accepted(self):
        """The approved B=2 schedule consumes all 13,176 images once."""
        cfg=json.loads((ROOT/'configs/ce_1epoch.json').read_text())
        validate_config(cfg,'train')
        self.assertEqual(cfg['train_steps']*cfg['prompts_per_step'],13176)

    def test_partial_or_repeated_epoch_rejected(self):
        """Mislabelled 500-step or extra-epoch runs cannot pass the full-epoch contract."""
        cfg=json.loads((ROOT/'configs/ce_1epoch.json').read_text())
        for count in (500,6587,6589,13176):
            with self.subTest(count=count),self.assertRaises(ValueError):
                validate_config(dict(cfg,train_steps=count),'train')


if __name__=='__main__':
    unittest.main()

class MultiEpochConfigTests(unittest.TestCase):
    def test_three_epoch_1024_contract(self):
        """Three complete passes use 19,764 steps and the requested 1,024-token cap."""
        cfg=json.loads((ROOT/'configs/ce_3epoch_1024.json').read_text())
        validate_config(cfg,'train')
        self.assertEqual(cfg['epochs'],3)
        self.assertEqual(cfg['train_steps']*cfg['prompts_per_step'],3*13176)
        self.assertEqual(cfg['max_new_tokens'],1024)

    def test_mismatched_horizon_or_shuffle_rejected(self):
        """A resume must not silently accept a shorter horizon or unspecified shuffling."""
        cfg=json.loads((ROOT/'configs/ce_3epoch_1024.json').read_text())
        for change in ({'train_steps':19763},{'epochs':2},{'epoch_shuffle_scheme':'none'}):
            with self.assertRaises(ValueError):validate_config(cfg|change,'train')
