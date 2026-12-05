"""CPU-only checks of epoch coverage, resume boundaries and validation scheduling."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import stable_order
from epoch_plan import EpochBatches, full_validation_schedule


class EpochPlanTests(unittest.TestCase):
    """Ensure extending training does not repeat/drop data within an epoch."""

    def setUp(self):
        """Use enough synthetic rows that independent epoch orders differ clearly."""
        self.rows = [{"id": f"sample-{index:03d}", "value": index} for index in range(24)]
        self.seed = 20260917
        self.plan = EpochBatches(self.rows, self.seed, batch_size=2)

    def epoch_ids(self, plan, epoch0):
        """Flatten exactly one epoch from globally indexed optimizer windows."""
        result = []
        for step0 in range(plan.steps_per_epoch):
            batch, epoch, within, _ = plan.batch(epoch0 * plan.steps_per_epoch + step0)
            self.assertEqual((epoch, within), (epoch0 + 1, step0 + 1))
            result.extend(row["id"] for row in batch)
        return result

    def test_epoch_zero_exactly_preserves_existing_order(self):
        """The extension must not change the first-epoch G2 training permutation."""
        expected = [row["id"] for row in stable_order(self.rows, self.seed, 0)]
        self.assertEqual(self.epoch_ids(self.plan, 0), expected)

    def test_three_epochs_have_unique_full_coverage_and_distinct_orders(self):
        """Every epoch sees each image once and uses core's epoch-dependent ordering."""
        orders = [self.epoch_ids(self.plan, epoch) for epoch in range(3)]
        all_ids = {row["id"] for row in self.rows}
        for epoch, order in enumerate(orders):
            self.assertEqual(len(order), len(all_ids))
            self.assertEqual(set(order), all_ids)
            self.assertEqual(order, [row["id"] for row in stable_order(self.rows, self.seed, epoch)])
        self.assertEqual(len({tuple(order) for order in orders}), 3)

    def test_resume_at_epoch_boundary_selects_next_epoch_first_batch(self):
        """A completed step count is the next zero-based batch index, not index minus one."""
        completed_steps = self.plan.steps_per_epoch
        continuous = self.plan.batch(completed_steps)
        resumed = EpochBatches(self.rows, self.seed, 2).batch(completed_steps)
        self.assertEqual(continuous, resumed)
        self.assertEqual(continuous[1:3], (2, 1))
        expected = stable_order(self.rows, self.seed, 1)[:2]
        self.assertEqual(continuous[0], expected)

    def test_real_6588_boundary_uses_epoch_two(self):
        """Reproduce the exact production boundary with lightweight synthetic IDs."""
        rows = [{"id": f"r-{index}"} for index in range(13176)]
        plan = EpochBatches(rows, self.seed, 2)
        self.assertEqual(plan.steps_per_epoch, 6588)
        self.assertEqual(plan.batch(6587)[1:3], (1, 6588))
        self.assertEqual(plan.batch(6588)[1:3], (2, 1))
        self.assertEqual(plan.batch(13176)[1:3], (3, 1))
        self.assertEqual(plan.batch(19763)[1:3], (3, 6588))

    def test_resume_mid_epoch_matches_continuous_suffix(self):
        """Recreating the planner needs no saved shuffle RNG to reproduce future batches."""
        start = self.plan.steps_per_epoch + 5
        expected = [self.plan.batch(index) for index in range(start, 3 * self.plan.steps_per_epoch)]
        resumed = EpochBatches(self.rows, self.seed, 2)
        actual = [resumed.batch(index) for index in range(start, 3 * resumed.steps_per_epoch)]
        self.assertEqual(actual, expected)

    def test_order_hash_is_epoch_specific_and_resumable(self):
        """Hash one complete permutation, not the current batch or request order."""
        first = self.plan.batch(0)
        same_epoch = self.plan.batch(6)
        next_epoch = self.plan.batch(self.plan.steps_per_epoch)
        again_first = self.plan.batch(0)
        self.assertEqual(first[3], same_epoch[3])
        self.assertNotEqual(first[3], next_epoch[3])
        self.assertEqual(first, again_first)
        self.assertEqual(len(first[3]), 64)
        self.assertEqual(self.plan._cached_epoch, 0)
        self.assertEqual(len(self.plan._ordered), len(self.rows))

    def test_invalid_pools_and_batch_sizes_fail(self):
        """Never silently drop incomplete batches or repeat duplicate identities."""
        cases = [([], 2), ([{"id": "a"}, {"id": "a"}], 2),
                 ([{"id": "a"}, {"id": "b"}, {"id": "c"}], 2),
                 ([{}], 1), ([{"id": ""}], 1), (self.rows, 0),
                 (self.rows, 1.5), (self.rows, True)]
        for rows, batch_size in cases:
            with self.subTest(rows=rows[:2], batch_size=batch_size):
                with self.assertRaises(ValueError):
                    EpochBatches(rows, self.seed, batch_size)

    def test_invalid_global_index_fails(self):
        """Reject negative/fractional indices instead of selecting an unintended epoch."""
        for index in (-1, 1.1, True, "6588"):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    self.plan.batch(index)

    def test_three_epoch_schedule_contains_23_full_validations(self):
        """Global 1000-step intervals coexist with three non-round epoch endings."""
        actual = full_validation_schedule(19764, 1000, 6588)
        expected = [0, 1000, 2000, 3000, 4000, 5000, 6000, 6588,
                    7000, 8000, 9000, 10000, 11000, 12000, 13000, 13176,
                    14000, 15000, 16000, 17000, 18000, 19000, 19764]
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 23)

    def test_schedule_deduplicates_and_includes_partial_final_epoch(self):
        """An interval coinciding with an epoch end must not run validation twice."""
        self.assertEqual(full_validation_schedule(12, 4, 4), [0, 4, 8, 12])
        self.assertEqual(full_validation_schedule(11, 5, 4), [0, 4, 5, 8, 10, 11])
        self.assertEqual(full_validation_schedule(2, 1000, 6588), [0, 2])

    def test_invalid_schedule_counts_fail(self):
        """Catch invalid horizons and zero intervals before entering training."""
        for values in ((0, 1000, 6588), (10, 0, 5), (10, 2, 0), (True, 2, 3), (10, 2.5, 3)):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    full_validation_schedule(*values)


class FinalScheduleTests(unittest.TestCase):
    def test_two_thousand_plus_epoch_ends(self):
        """The revised cadence preserves all three epoch ends and exactly 13 full checks."""
        self.assertEqual(full_validation_schedule(19764,2000,6588),
            [0,2000,4000,6000,6588,8000,10000,12000,13176,14000,16000,18000,19764])

    def test_omit_start_preserves_epoch_end_and_final_validation(self):
        """Skipping initial evaluation must retain all twelve requested later checks."""
        actual = full_validation_schedule(19764, 2000, 6588, evaluate_at_start=False)
        self.assertEqual(actual,
            [2000,4000,6000,6588,8000,10000,12000,13176,14000,16000,18000,19764])

    def test_start_policy_rejects_ambiguous_values(self):
        """A string such as 'false' must not silently enable the initial evaluation."""
        for invalid in ('false', 0, None):
            with self.assertRaises(ValueError):
                full_validation_schedule(19764, 2000, 6588, evaluate_at_start=invalid)


if __name__ == "__main__":
    unittest.main()
