import unittest

import numpy as np

from scene_baseline.geometry import box_matrix, part_mesh
from scene_baseline.corridor_retiming import lock_frames, ordered_progress, surface_witnesses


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

    def test_source_surface_requires_projection_and_correct_depth(self):
        size = (64, 64)
        bundle = dict(c2w=np.eye(4)[None],
                      K=np.array([[[50., 0., 31.5], [0., 50., 31.5], [0., 0., 1.]]]))
        static = dict(id='fixture', motion='static', entity_to_world=[np.eye(4).tolist()],
                      parts=[dict(id='post', kind='box',
                                  canonical_to_entity=box_matrix([0., 0., 4.], [.2, 1.5, .2]).tolist())])
        shape = [.8, .8, .4]
        candidates = []
        for center in ([0., 0., 3.], [0., 0., 5.], [1., 0., 3.]):
            vertices, faces, _ = part_mesh(dict(kind='box', canonical_to_world=box_matrix(center, shape)))
            candidates.append(vertices)
        actor = dict(id='sweep')
        relation = dict(kind='occludes', require_overlap=True, subject='sweep', object='fixture',
                        object_part='post', source_regions=[
                            dict(frame=0, polygon=[[.44,.44], [.56,.44], [.56,.56], [.44,.56]])])
        groups = [dict(phases=[dict(relations=[relation])])]
        masks = np.ones((1, *size), dtype=bool)
        costs, feasible, rows = surface_witnesses(
            dict(entities=[static, actor]), bundle, actor, np.asarray(candidates), faces, groups, masks)
        np.testing.assert_array_equal(feasible, [[True, False, False]])
        np.testing.assert_array_equal(costs, [[0., 1., 1.]])
        self.assertEqual(rows[0][0]['feasible_progress'], 1)

    def test_retiming_retains_optional_source_overlap_when_it_exists(self):
        support = dict(subject='sweep', object='post',
                       after=[dict(frame=1, rays=12, pair_overlap=5, wrong_order=0)])
        progress = np.array([0., 2., 4.])
        grid = np.arange(5.)
        cost = np.zeros((3, 5))
        report = dict(local_occlusion=[support], passage_events={'after': []})
        self.assertEqual(lock_frames(report, 'sweep', progress, cost, grid, np.ones(3, bool)), [1])
        self.assertEqual(np.flatnonzero(np.isfinite(cost[1])).tolist(), [2])
