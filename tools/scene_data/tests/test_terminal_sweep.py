import unittest

import numpy as np
import torch

from scene_baseline.geometry import box_matrix, part_mesh
from scene_baseline.spline_joint import sampling_basis, swept_vertices
from scene_baseline.terminal_sweep import choose_profiles, observed_success, silhouette_cost, tip_target


class TerminalSweepTests(unittest.TestCase):
    def test_terminal_shape_leaves_leading_geometry_fixed_in_both_directions(self):
        controls = torch.zeros((1, 8, 3), dtype=torch.float64)
        controls[0, :, 0] = torch.linspace(0., 1., 8)
        reference = controls.new_tensor([[0., 1., 0.]])
        section = controls.new_tensor([.2, .2])
        basis, derivative = [controls.new_tensor(v) for v in sampling_basis(controls.shape[1])]
        args = controls, reference, section, basis, derivative
        baseline = swept_vertices(*args).reshape(32, 4, 3)
        for direction in (-1, 1):
            fit = swept_vertices(*args, terminal=(controls.new_tensor([[0., .15, 0.]]),
                                 controls.new_tensor([.5]), direction)).reshape(32, 4, 3)
            leading = slice(0, 16) if direction < 0 else slice(16, None)
            torch.testing.assert_close(fit[leading], baseline[leading])
            trailing = -1 if direction < 0 else 0
            tip = fit[trailing]
            torch.testing.assert_close(tip.mean(0), baseline[trailing].mean(0) + controls.new_tensor([0., .15, 0.]))
            self.assertAlmostEqual(float((tip[0]-tip[1]).norm()), .10)

    def test_fringe_target_and_temporal_selection(self):
        mask = np.zeros((50, 70), bool)
        mask[25:40, :18] = True
        mask[23:27, 18:35] = True
        self.assertLess(tip_target(mask, 'left')[1], .54)
        self.assertGreater(tip_target(mask, 'left')[0], .40)

        offsets = np.array([[0, 0, 0], [.5, 0, 0]])
        tapers = np.array([1., .5])
        rows = [(offsets, tapers, np.array([0., .5])),
                (offsets, tapers, np.array([0., -.02])),
                (offsets, tapers, np.array([0., .5]))]
        self.assertEqual(choose_profiles(rows, 1.), [0, 0, 0])
        rows[1][2][1] = -1.
        self.assertEqual(choose_profiles(rows, 1.), [0, 1, 0])

    def test_crop_cost_accounts_for_the_scene_occluder(self):
        intrinsics = np.array([[100., 0, 80], [0, 100., 45], [0, 0, 1.]])
        bundle = dict(K=intrinsics[None], c2w=np.eye(4)[None], depth=np.ones((1, 90, 160)))
        actor = dict(kind='box', canonical_to_world=box_matrix([-2.2, 0, 3.], [1.2, .8, .2]))
        blocker = dict(kind='box', canonical_to_world=box_matrix([-1.1, 0, 2.], [.4, 1., .1]))
        vertices, faces, _ = part_mesh(actor)
        mask = np.zeros((90, 160), bool)
        mask[30:59, :13] = True
        options = np.ones(1, bool)
        _, bare = silhouette_cost(vertices[None], faces, bundle, 0, mask, 'left', .075, [], options)
        _, shown = silhouette_cost(vertices[None], faces, bundle, 0, mask, 'left', .075, [blocker], options)
        self.assertFalse(bare[0])
        self.assertTrue(shown[0])

    def test_replay_audit_rejects_wrong_order_and_preserves_prior_crop(self):
        events = [dict(kind='occludes', event={'enforce_local_order': True},
                       frames=[dict(frame=4, source_region_overlap=8, source_region_subject_in_front=2),
                               dict(frame=5, source_region_overlap=8, source_region_subject_in_front=6)]),
                  dict(kind='continuous_crop', event={}, frames=[dict(frame=6, matches=True)])]
        self.assertEqual(observed_success(events), {(0, 5), (1, 6)})
