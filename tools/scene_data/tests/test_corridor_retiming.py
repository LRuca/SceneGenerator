import unittest

import numpy as np

from scene_baseline.corridor_retiming import lock_frames, ordered_progress


class CorridorRetimingTests(unittest.TestCase):
    def test_uses_all_frame_costs_and_preserves_witnesses(self):
        grid = np.arange(6, dtype=float)
        initial = np.array([0., 2., 4., 5.])
        costs = np.full((4, 6), 10.)
        target = [0, 1, 4, 4]
        costs[np.arange(4), target] = 0.
        costs[-1, 2] = -1.  # A cheaper final pose would backtrack.
        report = dict(local_occlusion=[dict(subject='sweep', object='obstacle',
            require_overlap=True, after=[dict(frame=2, rays=12, pair_overlap=12, wrong_order=0)])],
            passage_events={'after': []})
        self.assertEqual(lock_frames(report, 'sweep', initial, costs, grid,
                                     np.ones(4, dtype=bool)), [2])
        selected = ordered_progress(costs, grid, initial, np.arange(4), 10.)
        np.testing.assert_array_equal(selected, target)

    def test_retiming_retains_optional_source_overlap_when_it_exists(self):
        support = dict(subject='sweep', object='post',
                       after=[dict(frame=1, rays=12, pair_overlap=5, wrong_order=0)])
        progress = np.array([0., 2., 4.])
        grid = np.arange(5.)
        cost = np.zeros((3, 5))
        report = dict(local_occlusion=[support], passage_events={'after': []})
        self.assertEqual(lock_frames(report, 'sweep', progress, cost, grid, np.ones(3, bool)), [1])
        self.assertEqual(np.flatnonzero(np.isfinite(cost[1])).tolist(), [2])
