import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import torch

from scene_baseline.continuous_route_markup import (
    evaluate_route, fit_route, mesh_clearance_loss, mesh_occlusion_loss, parse_route,
)
from scene_baseline.finite_barrier import mesh_edges, sampled_penetration
from scene_baseline.route_markup_fit import display_point, fit_entity, marks, plane_coordinates, time_weights
from scene_baseline.storage import BASE, reference, write_json
from tools.scene_data.route_markup import compare, route_input_checks
from tools.scene_data.run_auto import try_route_markup
from tools.scene_data.bind_scene_parts import resolve_conflicting_sides


class RouteMarkupTests(unittest.TestCase):
    def test_fixed_member_projection_is_distinct_from_actor_overlap(self):
        scene = dict(entities=[dict(id='moving', motion='rigid'), dict(id='wall', motion='static')])
        bundle = dict(depth=np.zeros((3, 90, 160)))
        event = dict(subject='wall', object='moving', subject_part='edge', enforce_local_order=True)
        rows = [dict(frame=t, source_region_pixels=20, source_region_subject_projection=0,
                     source_region_overlap=0) for t in (0, 2)]
        audit = [dict(kind='occludes', event=event, frames=rows)]
        result = route_input_checks(scene, bundle, audit, 'moving')
        self.assertEqual(result['fixtures'][0]['status'], 'projection_conflict')
        rows[1]['source_region_subject_projection'] = 10
        result = route_input_checks(scene, bundle, audit, 'moving')
        self.assertEqual(result['fixtures'][0]['status'], 'observed_or_inconclusive')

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

    def ordered_route(self):
        actor = dict(self.actor, entity_to_world=np.asarray(self.actor['entity_to_world']).copy())
        actor['entity_to_world'][:, :3, 3] = np.stack((np.linspace(-.95, .95, self.n),
                                                       np.zeros(self.n), np.repeat(3., self.n)), axis=1)
        actor['entity_to_world'] = actor['entity_to_world'].tolist()
        stops = [(1, -.60, 'near', .27), (4, .32, 'far', -.27)]
        gates, visits = [], []
        for i, (frame, x, side, y) in enumerate(stops):
            key = f'g{i}'
            gates.append(dict(id=key, index=i, side=side, near_sign=1, center=[x, 0., 0.], forward=[1., 0., 0.],
                              lateral=[0., 1., 0.], radius=.07, time_range=[frame-1,frame+1],
                              witnesses=[dict(frames=[frame-1,frame+1], landmark='same')],
                              boundary_side_allowed=False, boundary_frames=[]))
            visits.append(dict(gate=key, frame=frame, side=side, relation='pass'))
        top_sketch = [(0,-.95,0.), *[(t,x,y) for t,x,_,y in stops], (6,.95,0.)]
        waypoints = [dict(frame=t, uv=((display_point([x,y,0.], self.top) + .5) / self.top['size']).tolist())
                     for t,x,y in top_sketch]
        contract = dict(entity='actor', frames=[0,6], gates=gates)
        plan = dict(entity='actor', waypoints=waypoints, visits=visits)
        return actor, contract, plan

    def test_ordered_route_solves_opposite_sides_in_a_single_timed_fit(self):
        actor, contract, plan = self.ordered_route()
        clean, conflicts = parse_route(dict(route=plan), contract)
        self.assertEqual(conflicts, [])
        bundle = dict(self.bundle, c2w=np.repeat(np.eye(4)[None], self.n, axis=0),
                      K=np.repeat(np.array([[50.,0.,40.],[0.,50.,30.],[0.,0.,1.]])[None], self.n, axis=0))
        fitted = fit_route(actor, bundle, contract, clean, self.top, [], 1.)
        actual = np.asarray(fitted['entity_to_world'])[:, :3, 3]
        self.assertGreater(actual[1, 1], .07)
        self.assertLess(actual[4, 1], -.07)
        np.testing.assert_allclose(actual[:, 2], 3.)

    def test_visit_audit_uses_original_stations_even_if_center_does_not_cross(self):
        _, contract, plan = self.ordered_route()
        loc = dict(part='body', landmark='tail')
        audits = [dict(crossings=[dict(location=loc, hits=[dict(frame=t, side_matches=True,
                                                               clearance_radii=.1)])]) for t in (2., 4.)]
        self.assertEqual([p['matches'] for p in evaluate_route(audits, contract, plan)], [True, True])
        audits[1]['crossings'][0]['hits'][0]['frame'] = 1.
        self.assertEqual([p['matches'] for p in evaluate_route(audits, contract, plan)], [True, False])
        audits[1]['crossings'][0]['location'] = dict(loc, landmark='head')
        self.assertEqual([p['matches'] for p in evaluate_route(audits, contract, plan)], [True, True])

    def test_mesh_clearance_matches_sweep_for_three_solids_and_overhead_route(self):
        vertices = np.array([[[-1., 0., 0.], [-.9, 0., 0.], [-1., 0., .1]],
                             [[1., 0., 0.], [1.1, 0., 0.], [1., 0., .1]]])
        faces = np.array([[0, 1, 2]])
        for kind in ('box', 'sphere', 'cylinder'):
            solids = [('fixed', 'member', kind, np.eye(4))]
            measured = mesh_clearance_loss(vertices, mesh_edges(faces), solids)
            self.assertGreater(measured[0, 0], 0.)
            self.assertAlmostEqual(measured[0, 0], sampled_penetration(vertices, faces, kind))
            above = vertices + [0., 1., 0.]
            np.testing.assert_allclose(mesh_clearance_loss(above, mesh_edges(faces), solids), 0.)

    def test_revisit_and_independent_landmarks_are_kept_on_opposite_sides(self):
        def event(side, station, span):
            return dict(subject='actor', object='fixture', object_part='part', axis='x', side=side,
                        crossings=[dict(part='body', landmark=station, frames=span)])
        visits = [event('near', 'head', [0, 2]), event('far', 'head', [4, 6]),
                  event('far', 'tail', [0, 2])]
        self.assertEqual(len(resolve_conflicting_sides([(None, v) for v in visits], [])), 3)
        conflict = event('far', 'head', [0, 2])
        diagnostics = []
        resolved = resolve_conflicting_sides([(None, v) for v in [*visits, conflict]], diagnostics)
        self.assertEqual([e['crossings'][0]['landmark'] for _, e in resolved], ['head', 'tail'])
        self.assertEqual(diagnostics[0]['frames'], [0, 2])

    def test_reprojection_target_requires_named_part_to_be_actual_first_hit(self):
        faces = torch.tensor([[0, 1, 2]])
        triangle = np.array([[[-1., -1., 2.], [1., -1., 2.], [0., 1., 2.]]])
        blocker = triangle - [0., 0., 1.]
        target = [(0, 'tip', None, True, np.zeros(3), np.array([[0., 0., 1.]]), np.array([3.]))]
        good = mesh_occlusion_loss([('tip', triangle, faces)], target, 1.)
        reversed_order = mesh_occlusion_loss([('tip', triangle, faces), ('root', blocker, faces)], target, 1.)
        self.assertGreater(np.linalg.norm(reversed_order), np.linalg.norm(good) + .5)

    def test_route_can_turn_back_when_the_sketch_and_observations_allow_it(self):
        actor, contract, plan = self.ordered_route()
        pose = np.asarray(actor['entity_to_world'])
        pose[:, 0, 3] = [-.95, -.6, -.1, .4, .2, -.2, -.55]
        actor['entity_to_world'] = pose.tolist()
        plan['visits'] = []
        plan['waypoints'] = [dict(frame=t, uv=((display_point(pose[t, :3, 3], self.top) + .5)
                             / self.top['size']).tolist()) for t in (0, 3, 6)]
        bundle = dict(self.bundle, c2w=np.repeat(np.eye(4)[None], self.n, axis=0),
                      K=np.repeat(np.array([[50., 0., 40.], [0., 50., 30.], [0., 0., 1.]])[None], self.n, axis=0))
        fitted = fit_route(actor, bundle, contract, plan, self.top, [], 1.)
        x = np.asarray(fitted['entity_to_world'])[:, 0, 3]
        self.assertGreater(x[3], x[0] + .5)
        self.assertGreater(x[3], x[6] + .5)

    def test_illegal_gate_side_or_route_order_is_a_semantic_conflict(self):
        _, contract, plan = self.ordered_route()
        plan['visits'][0]['side'] = 'far'
        route, errors = parse_route(dict(route=plan), contract)
        self.assertIsNone(route)
        self.assertIn('side', errors[0])
        plan['visits'][0]['side'] = 'near'
        plan['visits'].reverse()
        route, errors = parse_route(dict(route=plan), contract)
        self.assertIsNone(route)
        self.assertIn('order', errors[0])

    def test_only_a_semantic_conflict_requeries_a_complete_route(self):
        for fit_status, expected_queries in [('retained_baseline', 1), ('semantic_conflict', 2)]:
            with self.subTest(fit_status=fit_status), TemporaryDirectory(dir=BASE) as tmp:
                root = Path(tmp)
                model = root/'model'
                model.mkdir()
                write_json(model/'geometry_review_context.json', {})
                auto = Mock(out=root/'run')

                def query(step, *_):
                    request = auto.out/step
                    request.mkdir(parents=True)
                    write_json(request/'marks.json', {})
                    write_json(request/'report.json', dict(status='proposed', marks=reference(request/'marks.json')))

                def solve(step, _):
                    trial = auto.out/step
                    trial.mkdir()
                    write_json(trial/'report.json', dict(status=fit_status, mode='continuous_route'))

                auto.module.side_effect = query
                auto.run.side_effect = solve
                auto.count.side_effect = lambda step, file: dict(status='proposed', marks=reference(file.parent/'marks.json'))
                actual, report = try_route_markup(auto, 0, model)
                self.assertEqual(actual, model)
                self.assertEqual(report['status'], fit_status)
                self.assertEqual(auto.module.call_count, expected_queries)


if __name__ == '__main__':
    unittest.main()
