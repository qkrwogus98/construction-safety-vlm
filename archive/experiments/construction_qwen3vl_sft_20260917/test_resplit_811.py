"""Leakage and feasibility regression tests for the 8:1:1 allocator."""
import random
import unittest
import importlib.util
from resplit_811 import allocate, audit, components, near_edges, pair_key


def example(index, scenario='N-01', capture=None):
    """Make a metadata-only sample without loading real images."""
    return dict(id=f'{index:05d}',scenario=scenario,image_sha256=f'sha{index}',
                assessment='normal' if scenario.startswith('Y') else 'abnormal',
                metadata=dict(raw_data_id=capture or f'H-220101_A01_{scenario}_{index:03d}',location_id='1'))


class SplitTests(unittest.TestCase):
    """Ensure approximate hashes cannot silently break hard split constraints."""
    def test_bktree_matches_exhaustive_pairs(self):
        """The accelerated neighbor search must match brute force, including exact repeats."""
        rng=random.Random(17)
        values=[rng.getrandbits(64) for _ in range(100)]
        values += [values[0],values[1]^3,values[1]^7,values[2]^15,values[2]^31]
        expected={(i,j,(a^b).bit_count()) for j,b in enumerate(values) for i,a in enumerate(values[:j]) if (a^b).bit_count()<=4}
        self.assertEqual(set(near_edges(values,4)),expected)

    def test_transitive_capture_and_perceptual_links(self):
        """A near duplicate must merge both of its capture families, not just two frames."""
        rows=[example(0,capture='H-220101_A01_N-01_001'),
              example(1,'Y-01',capture='H-220101_A01_Y-01_001'),
              example(2,capture='H-220101_A01_N-01_002'),
              example(3,capture='H-220101_A01_N-01_002')]
        hashes=[dict(dhash64=f'{v:016x}') for v in [0xffff000000000000,0,1,0xffffffff00000000]]
        groups,_=components(rows,hashes,1)
        self.assertEqual(groups,[[0,1,2,3]])

    def test_pairing_keeps_date_site_and_sequence(self):
        """Only N/Y changes may join pairs; different scenarios/dates/sites stay distinct."""
        self.assertEqual(pair_key(example(0,'N-01')),pair_key(example(0,'Y-01')))
        self.assertNotEqual(pair_key(example(0,'N-01')),pair_key(example(0,'Y-02')))
        with self.assertRaises(ValueError):
            pair_key(example(0,capture='unknown'))

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'Run solver tests in .venv-split')
    def test_exact_ratio_coverage_and_replay(self):
        """Every N/Y class appears in all splits while indivisible pairs stay together."""
        rows,groups=[],[]
        for scenario in range(1,51):
            for clip in range(10):
                group=[]
                for state in 'NY':
                    for frame in range(2):
                        i=len(rows); group.append(i)
                        rows.append(example(i,f'{state}-{scenario:02d}',f'H-220101_A01_{state}-{scenario:02d}_{clip:03d}'))
                groups.append(group)
        assignment,stats=allocate(rows,groups,17,30)
        repeated,_=allocate(rows,groups,17,30)
        self.assertEqual(assignment,repeated)
        _,report=audit(rows,groups,[],assignment,stats['targets'])
        self.assertEqual(report['counts'],dict(train=1600,validation=200,test=200))
        self.assertEqual(set(report['ny_scenario_coverage'].values()),{100})

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'Run solver tests in .venv-split')
    def test_infeasible_coverage_is_rejected(self):
        """Do not break groups or silently drop rare scenario IDs to satisfy counts."""
        rows=[example(i,f'{state}-{scenario:02d}') for i,(state,scenario) in enumerate((s,k) for s in 'NY' for k in range(1,51))]
        with self.assertRaisesRegex(ValueError,'infeasible'):
            allocate(rows,[[i] for i in range(100)],17,30)


if __name__=='__main__':
    unittest.main()
