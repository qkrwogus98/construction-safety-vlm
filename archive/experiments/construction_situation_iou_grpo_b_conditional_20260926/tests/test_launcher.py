"""Reject unrelated GPU workloads and uncapped evaluation processes."""
import importlib.util
from pathlib import Path
import unittest

EXP = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('b_launcher', EXP / 'tools/launch.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    """Keep the sharing admission rule narrow and deterministic."""

    def test_only_capped_existing_g0_g1_evaluators_are_allowed(self):
        """Exact script and output identity are required; a generic Python process is insufficient."""
        script = str(launcher.ROOT / 'construction_focus_test_20260925/evaluate_test_1024.py')
        output = str(launcher.ROOT / 'runs/eval_test_optimized_g1_step6588_1024_20260925')
        command = ['python', script, '--memory-fraction', '0.20', '--output', output]
        self.assertTrue(launcher.is_allowed_evaluation(command))
        self.assertFalse(launcher.is_allowed_evaluation(['python', 'unrelated.py']))
        self.assertFalse(launcher.is_allowed_evaluation([script, '--memory-fraction']))
        self.assertFalse(launcher.is_allowed_evaluation([v.replace('0.20', '0.80') for v in command]))
        self.assertFalse(launcher.is_allowed_evaluation([v.replace('optimized_g1_', 'unrelated_') for v in command]))

    def test_uncapped_or_unknown_metric_source_is_rejected(self):
        """Only the existing bounded scorer and final G0/G1 reports can share this launch."""
        script = str(launcher.ROOT / 'construction_sft_compatible_eval_20260925/score_saved.py')
        source = str(launcher.ROOT / 'runs/eval_test_optimized_g0_step6588_1024_20260925/REPORT.json')
        self.assertTrue(launcher.is_allowed_evaluation(['python', script, '--source', source]))
        self.assertFalse(launcher.is_allowed_evaluation(['python', script, '--source', '/tmp/other.json']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
