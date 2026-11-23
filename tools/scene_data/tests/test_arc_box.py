import unittest

import numpy as np

from scene_baseline.arc_box import axis_points, validate_hypothesis, world_mesh


class ArcBoxTests(unittest.TestCase):
    def test_zero_limit_and_fixed_section(self):
        entity = dict(deformation=dict(size=[3, .8, .5], bend_radians=[0., 1.2]),
                      entity_to_world=np.repeat(np.eye(4)[None], 2, axis=0))
        straight, _ = world_mesh(entity, 0)
        curved, triangles = world_mesh(entity, 1)
        np.testing.assert_allclose(np.ptp(straight, axis=0), [3, .8, .5])
        rings = curved.reshape(-1, 4, 3)
        np.testing.assert_allclose(np.linalg.norm(rings[:,0]-rings[:,1], axis=1), .8)
        np.testing.assert_allclose(np.linalg.norm(rings[:,1]-rings[:,2], axis=1), .5)
        self.assertTrue((triangles < len(curved)).all())
        axis = axis_points(3., 1.2, np.linspace(-.5, .5, 200))
        self.assertAlmostEqual(np.linalg.norm(np.diff(axis, axis=0), axis=1).sum(), 3, places=5)
        np.testing.assert_allclose(axis_points(3., 1e-8, [-.5, 0., .5]),
                                   axis_points(3., 0., [-.5, 0., .5]), atol=1e-8)

    def test_review_observations_cannot_be_fit_keys(self):
        key = dict(frame=0, axis=[[.1,.1],[.2,.2],[.3,.3]], evidence='visible')
        spec = dict(plane='view', size_ratio=[1,.2,.2], evidence='turn',
                    expected_change='open inside bend', keys=[key],
                    review_keys=[dict(key, frame=1)])
        validate_hypothesis(spec, np.array([True, True]))
        with self.assertRaisesRegex(ValueError, 'distinct'):
            validate_hypothesis(dict(spec, review_keys=[key]), np.array([True, True]))
        with self.assertRaisesRegex(ValueError, 'visible'):
            validate_hypothesis(spec, np.array([True, False]))
