import unittest

import numpy as np

from scene_baseline.route_markup_fit import display_point, fit_entity, marks, plane_coordinates, time_weights
from tools.scene_data.route_markup import compare


class RouteMarkupTests(unittest.TestCase):
    def setUp(self):
        self.n = 7
        self.up = np.array([0., 0., 1.])
        self.actor = dict(id='actor', motion='rigid', renderable=[True]*self.n,
                          entity_to_world=np.repeat(np.eye(4)[None], self.n, axis=0).tolist())
        self.top = dict(kind='top', frame=3, basis=[[1.,0.],[0.,1.],[0.,0.]],
                        shift=[120.,40.], size=[240,100], scale=50.)
        self.source = dict(kind='source', frame=3)
        self.request = dict(targets=[dict(entity='actor', frames=[3], landmarks=['root','shoulder'], scale=1.)],
                            evidence=[dict(id='e0', entity='actor', frames=[3])],
                            views={'top_0003':self.top, 'source_0003':self.source},
                            route_plane=[[1.,0.,0.],[0.,1.,0.]])
        self.edit = dict(entity='actor', landmark='root', canvas='top_0003',
                         evidence_id='e0', uv=[.55,.55])
        self.bundle = dict(times_s=np.arange(self.n), depth=np.ones((self.n, 60, 80)))

    def test_top_coordinate_round_trip_and_timed_rigid_fit(self):
        point = np.array([.25, -.2, 18.])
        normalized = (display_point(point, self.top) + .5) / self.top['size']
        np.testing.assert_allclose(plane_coordinates(normalized, self.top), point[:2])
        observed, rejected = marks(dict(points=[self.edit]), self.request, dict(entities=[self.actor]), {})
        self.assertFalse(rejected)
        fitted = fit_entity(self.actor, observed, self.request, self.bundle, 1., 2)
        translations = np.asarray(fitted['entity_to_world'])[:, :3, 3]
        self.assertGreater(translations[3, 0], .12)
        self.assertGreater(translations[3, 1], .12)
        np.testing.assert_allclose(translations[:, 2], 0.)
        np.testing.assert_allclose(translations[[0,6]], 0.)
        self.assertLess(translations[2, 0], translations[3, 0])

    def test_named_source_mark_needs_a_foreground_pixel_and_offered_frame(self):
        mask = np.zeros((self.n, 60, 80), bool)
        mask[3, 30, 40] = True
        good = dict(self.edit, canvas='source_0003', landmark='shoulder', uv=[.5,.5])
        rows = [good, good, dict(good, uv=[.1,.1]), dict(good, evidence_id='fake'),
                dict(good, canvas='source_0004')]
        found, rejected = marks(dict(points=rows), self.request, dict(entities=[self.actor]), {'actor':mask})
        self.assertEqual(len(found), 1)
        self.assertEqual(rejected, [1,2,3,4])

    def test_planar_spline_moves_one_station_and_preserves_height(self):
        actor = dict(self.actor, motion='deformable', deformation=dict(
            schema='scene_baseline.spline_box.v1', ground_normal=self.up.tolist(),
            controls=[[[x, 0., 1.] for x in np.linspace(-.5,.5,9)]]*self.n,
            landmarks={'shoulder':dict(station=.25)},
        ))
        edit = dict(self.edit, landmark='shoulder', frame=3, uv=[.48,.55])
        fitted = fit_entity(actor, [edit], self.request, self.bundle, 1., 1)
        coords = np.array(fitted['deformation']['controls'])
        self.assertGreater(coords[3,2,1], .05)
        np.testing.assert_allclose(coords[:,8,1], 0.)
        np.testing.assert_allclose(coords[...,2], 1.)

    def test_shared_route_keeps_monotone_timing_after_a_timed_mark(self):
        actor = dict(self.actor, motion='deformable', deformation=dict(
            schema='scene_baseline.spline_box.v1', controls=[[[x, 0., 0.] for x in np.linspace(-.5,.5,9)]]*self.n,
            route=dict(points=[[x, 0., 0.] for x in np.linspace(-2., 2., 21)],
                       progress=np.linspace(1.,3.,self.n).tolist(), times_s=list(range(self.n)),
                       station_sign=1, length=.8)))
        edit = dict(self.edit, frame=3, uv=[.54,.47])
        fitted = fit_entity(actor, [edit], self.request, self.bundle, 1., 2)
        route = fitted['deformation']['route']
        self.assertTrue(np.all(np.diff(route['progress']) >= 0))
        self.assertGreater(fitted['entity_to_world'][3][0][3], 0.)
        self.assertGreater(np.max(np.array(route['points'])[:,1]), 0.)
        self.assertAlmostEqual(route['length'], .8)

    def test_temporal_weights_do_not_bridge_unobserved_spans(self):
        shown = np.array([1,1,1,0,1,1,1], bool)
        values = time_weights(7, np.array([2,4]), shown, 2)
        np.testing.assert_allclose(values[3], 0.)
        self.assertEqual(values[2,0], 1.)
        self.assertEqual(values[4,1], 1.)

    def test_candidate_cannot_exchange_a_crop_for_an_occlusion_gain(self):
        occ = dict(kind='occludes', event=dict(enforce_local_order=True),
                   frames=[dict(frame=1, source_region_overlap=8, source_region_subject_visible=0)])
        crop = dict(kind='continuous_crop', event={}, frames=[dict(frame=2, matches=True)])
        fixed = dict(occ, frames=[dict(frame=1, source_region_overlap=8, source_region_subject_visible=8)])
        lost = dict(crop, frames=[dict(frame=2, matches=False)])
        old = dict(events=[occ,crop], source_occupancy_iou={'actor':.7})
        new = dict(old, events=[fixed,lost])
        self.assertFalse(compare(old, new, {}, {}, {'actor'})['accepted'])
        new['events'][1] = crop
        self.assertTrue(compare(old, new, {}, {}, {'actor'})['accepted'])


if __name__ == '__main__':
    unittest.main()
