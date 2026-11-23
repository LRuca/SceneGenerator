import unittest

import numpy as np

from scene_baseline.arc_box import validate_hypothesis
from scene_baseline.spline_box import fit_curve, validate, world_mesh


class SplineBoxTests(unittest.TestCase):
    def test_s_bend_uses_square_sections_normal_to_the_axis(self):
        x = np.linspace(-1., 1., 9)
        points = np.column_stack((x, .1*x*x, .5*x**3))
        state = dict(controls=[points.tolist()], section_reference=[[0., 1., 0.]],
                     side=.2, state_source=['source_key'])
        validate(state, 1)
        entity = dict(deformation=state, entity_to_world=[np.eye(4).tolist()])
        vertices, triangles = world_mesh(entity, 0)
        rings = vertices.reshape(-1, 4, 3)
        edges = np.roll(rings, -1, axis=1) - rings
        tangents = fit_curve(points)(np.linspace(0., 1., len(rings)), 1)
        np.testing.assert_allclose(np.linalg.norm(edges, axis=-1), .2)
        np.testing.assert_allclose((edges * np.roll(edges, -1, axis=1)).sum(-1), 0., atol=1e-10)
        np.testing.assert_allclose(np.einsum('nvc,nc->nv', edges, tangents), 0., atol=1e-10)
        centers = rings.mean(axis=1)
        curvature_sign = np.cross(np.diff(centers, axis=0)[:-1],
                                  np.diff(centers, axis=0)[1:])[:, 1]
        self.assertLess(curvature_sign.min(), 0.)
        self.assertGreater(curvature_sign.max(), 0.)
        self.assertTrue((triangles < len(vertices)).all())

    def test_shared_rectangle_keeps_distinct_dimensions_in_both_render_paths(self):
        points = [[-1., 0., .2], [-.5, 0., 0.], [0., 0., 0.],
                  [.5, 0., .2], [1., 0., .4]]
        state = dict(controls=[points], section_reference=[[0., 1., 0.]],
                     section_size=[.30, .18], state_source=['source_key'])
        entity = dict(deformation=state, entity_to_world=[np.eye(4).tolist()])
        validate(state, 1)
        for joint_sweep in (False, True):
            state['joint_sweep'] = joint_sweep
            vertices, _ = world_mesh(entity, 0)
            rings = vertices.reshape(-1, 4, 3)
            np.testing.assert_allclose(np.linalg.norm(rings[:, 1]-rings[:, 0], axis=1), .30)
            np.testing.assert_allclose(np.linalg.norm(rings[:, 0]-rings[:, 3], axis=1), .18)
            np.testing.assert_allclose(rings.mean(axis=1)[:, 1], 0.)

    def test_ordered_spline_trace_hypothesis(self):
        key = dict(frame=0, axis=[[.1,.1],[.2,.3],[.3,.2],[.4,.4]], evidence='visible')
        spec = dict(model='spline', plane='view', section_width=.05, evidence='bend',
                    expected_change='visible inflection', keys=[key],
                    review_keys=[dict(key, frame=1)])
        validate_hypothesis(spec, np.array([True, True]))
        with self.assertRaisesRegex(ValueError, 'Axis points'):
            validate_hypothesis(dict(spec, keys=[dict(key, axis=key['axis'][:3])]),
                                np.array([True, True]))
