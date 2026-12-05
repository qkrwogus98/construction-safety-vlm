"""Check that baseline/test/partial results cannot enter model selection."""
import unittest
from select_checkpoint import choose, summarize


class SelectionTests(unittest.TestCase):
    """Protect the approved selection denominator, candidate list and tie rule."""

    def report(self):
        """Return a synthetic complete validation report, never a study result."""
        return dict(status='complete',split='validation',count=1647,step=3294,identity_key='fixture',
                    decoding='greedy',max_new_tokens=1024,invalid_assessment_count=2,
                    macro_f1=.8,assessment_accuracy=.81,format_valid_rate=.9,
                    per_class={'normal':{'recall':.8},'abnormal':{'recall':.82}})

    def test_higher_f1_wins(self):
        """Prefer the better validation score, not automatically the last step."""
        self.assertEqual(choose([{'step':3294,'macro_f1':.9},{'step':6588,'macro_f1':.8}])['step'],3294)

    def test_tie_prefers_earlier(self):
        """Use the predeclared deterministic tie rule."""
        self.assertEqual(choose([{'step':6588,'macro_f1':.8},{'step':3294,'macro_f1':.8}])['step'],3294)

    def test_baseline_excluded(self):
        """A high-scoring untrained baseline must not replace the trained candidates."""
        with self.assertRaises(ValueError):
            choose([{'step':0,'macro_f1':1.0},{'step':6588,'macro_f1':.8}])

    def test_parse_denominator(self):
        """Count invalid answers against the full 1,647 images."""
        self.assertAlmostEqual(summarize(self.report(),3294,'fixture')['assessment_parse_success_rate'],1645/1647)

    def test_invalid_reports_rejected(self):
        """Reject test, incomplete counts, changed settings and nonfinite metrics."""
        for key,value in [('split','test'),('count',20),('step',0),('identity_key','other'),
                          ('status','running'),('max_new_tokens',512),('macro_f1',float('nan'))]:
            with self.subTest(key=key):
                report=self.report();report[key]=value
                with self.assertRaises(ValueError):
                    summarize(report,3294,'fixture')


if __name__=='__main__':
    unittest.main()
