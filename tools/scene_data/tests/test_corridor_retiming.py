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
