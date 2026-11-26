import unittest

import numpy as np
import torch

from scene_baseline.geometry import render_parts, scene_parts
from scene_baseline.terrain import contact_triangles, fit_mesh, surface_contact, validate_mesh


class TerrainTest(unittest.TestCase):
    def test_curved_surface_is_shared_by_contact_and_rendering(self):
        x, y = np.meshgrid(np.linspace(-2, 2, 75), np.linspace(-1.5, 1.5, 65))
        height = .18*x**2 + .12*y
        source = np.stack([x, y, height], axis=-1).reshape(-1, 3)
        pose, vertices, faces = fit_mesh(source, np.array([0.,0.,1.]), np.array([1.,0.,0.]))
        part = dict(kind='terrain', vertices=vertices.tolist(), faces=faces.tolist(),
                    canonical_to_entity=np.eye(4).tolist())
        validate_mesh(part)
        entity = dict(id='ramp', motion='static', entity_to_world=[pose.tolist()],
                      renderable=[True], parts=[part])
        view = np.eye(4)
        view[:3, :3] = np.diag([1, -1,-1])
        view[2,3] = 3
        K = np.array([[35.,0,24],[0,35,24],[0,0,1]])
        depth, _ = render_parts(scene_parts(dict(entities=[entity]), 0), K, view, 49, 49)
        coords = np.array([[12,17],[24,24],[38,27]])
        z = depth[coords[:,1],coords[:,0]]
        rays = np.c_[coords, np.ones(len(coords))] @ np.linalg.inv(K).T
        hit = (rays * z[:,None]) @ view[:3,:3].T + view[:3,3]
        self.assertGreater(np.ptp(hit[:,2]), .08)
        local = (hit - pose[:3,3]) @ pose[:3,:3]
        mesh = contact_triangles(torch.from_numpy(vertices), torch.from_numpy(faces))
        gap, overflow = surface_contact(torch.from_numpy(local), mesh)
        np.testing.assert_allclose(gap, 0, atol=1e-8)
        np.testing.assert_allclose(overflow, 0, atol=1e-8)
        _, outside = surface_contact(torch.tensor([[8.,0.,0.]], dtype=torch.float64), mesh)
        self.assertGreater(outside.item(), 1.)

    def test_contact_adjustment_keeps_terrain_footprint_and_ignores_outside_contact(self):
        from scene_baseline.terrain import fit_support_heights

        vertices = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [1.,1.,0.]])
        faces = np.array([[0,1,2], [1,3,2]])
        anchors = np.array([[.3,.3,.16], [6.,6.,.25]])
        fitted, report = fit_support_heights(vertices, faces, anchors, np.ones(len(anchors)))
        np.testing.assert_array_equal(fitted[:, :2], vertices[:, :2])
        np.testing.assert_array_equal(vertices[:, 2], 0.)
        self.assertEqual(report['within_footprint'], 1)
        self.assertEqual(report['used'], 1)
        self.assertLess(report['median_abs_height_gap_after'], .08)

    def test_local_contact_field_preserves_distant_surface_and_footprint(self):
        from scipy.spatial import Delaunay
        from scene_baseline.terrain import fit_support_heights

        xy = np.array(np.meshgrid(np.linspace(0, 2, 17), np.linspace(0, 2, 17))).reshape(2, -1).T
        vertices = np.c_[xy, .1 * xy[:, 0]]
        faces = Delaunay(xy).simplices
        anchors = np.array([[.5, .5, .11], [4., 4., .25]])
        fitted, report = fit_support_heights(vertices, faces, anchors, np.ones(2), smooth_radius=.35)
        np.testing.assert_array_equal(fitted[:, :2], vertices[:, :2])
        remote = np.linalg.norm(xy - anchors[0, :2], axis=1) >= .35
        np.testing.assert_array_equal(fitted[remote], vertices[remote])
        self.assertEqual(report['used'], 1)
        self.assertLess(report['median_abs_height_gap_after'], .004)

    def test_event_contact_checks_the_mesh_height_and_the_finite_footprint(self):
        import torch
        from scene_baseline.event_review import surface_contact_check
        from scene_baseline.terrain import contact_triangles

        vertices = torch.tensor([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]], dtype=torch.float64)
        triangles = contact_triangles(vertices, torch.tensor([[0,1,2]]))
        surface = dict(kind="cage",canonical_to_world=np.eye(4))
        transform = np.eye(4)
        transform[:3, 3] = [.2, .2, .01]
        actor = dict(kind="box", canonical_to_world=transform)
        self.assertTrue(surface_contact_check(actor,surface,[[0,0,0]],triangles=triangles)["matches"])
        transform[2,3] = .25
        self.assertFalse(surface_contact_check(actor,surface,[[0,0,0]],triangles=triangles)["matches"])
        transform[:3,3] = [2.,2.,0.]
        result = surface_contact_check(actor,surface,[[0,0,0]],triangles=triangles)
        self.assertFalse(result["matches"])
        self.assertGreater(result["surface_overflow_relative"][0], .5)

    def test_object_sfm_pose_contributes_observed_contacts_only(self):
        from scene_baseline.terrain import observed_supports

        shape = np.eye(4).tolist()
        actor = dict(id='actor', motion='rigid', entity_to_world=[shape, shape],
                     renderable=[True, True], parts=[dict(id='foot', canonical_to_entity=shape)],
                     initialization=dict(rigid_pose_source='object_sfm'))
        surface = dict(id='support', entity_to_world=[shape], renderable=[True, True],
                       parts=[dict(id='surface', kind='terrain')])
        contact = dict(kind='supported_by', subject='actor', object='support',
                       subject_part='foot', object_part='surface', subject_anchor=[0, -.5, 0])
        groups = [dict(phases=[dict(relations=[
            dict(contact, evidence_frames=[0], basis='observed'),
            dict(contact, evidence_frames=[1], basis='inferred')])])]
        samples = observed_supports(dict(entities=[actor, surface]), groups)
        np.testing.assert_allclose(np.concatenate(samples['support', 'surface']), [[0, -.5, 0]])


class SourceContactTest(unittest.TestCase):
    def test_observed_contact_can_use_a_finite_tangent_patch(self):
        from scene_baseline.event_review import surface_contact_check
        from scene_baseline.geometry import box_matrix

        actor = dict(kind="box", canonical_to_world=box_matrix([0, 0, 4], [1, 1, 1]))
        floor = dict(kind="box", canonical_to_world=box_matrix([0, -1, 4], [5, 1, 4]))
        K = np.array([[100, 0, 99.5], [0, 100, 49.5], [0, 0, 1.]])
        source = ([.53, .375], np.eye(4), K, np.array([200,100]))
        center = [[0, -.5, 0]]
        self.assertFalse(surface_contact_check(actor, floor, center, source=source)["matches"])
        resolved = surface_contact_check(actor, floor, center, source=source, patch=[.25, .5])
        self.assertTrue(resolved["matches"])
        self.assertGreater(resolved["selected_contact_anchor"][0], .1)

        floor["canonical_to_world"] = box_matrix([0, -1, 4], [.07, 1, 4])
        self.assertFalse(surface_contact_check(actor, floor, center, source=source, patch=[.25, .5])["matches"])

    def test_contact_on_the_wrong_place_of_the_same_surface_fails(self):
        from scene_baseline.event_review import surface_contact_check
        from scene_baseline.geometry import box_matrix

        actor = dict(kind="box", canonical_to_world=box_matrix([0, 0, 4], [1, 1, 1]))
        floor = dict(kind="box", canonical_to_world=box_matrix([0, -1, 4], [5, 1, 4]))
        anchor = [[0, -.5, 0]]
        camera = np.eye(4)
        intrinsics = np.array([[100, 0, 99.5], [0, 100, 49.5], [0, 0, 1.]])
        image = np.array([200, 100])
        point = ([.5, .375], camera, intrinsics, image)
        self.assertTrue(surface_contact_check(actor, floor, anchor, source=point)["matches"])
        wrong = ([.4, .375], camera, intrinsics, image)
        result = surface_contact_check(actor, floor, anchor, source=wrong)
        self.assertIs(result["matches"], False)
        self.assertAlmostEqual(result["source_contact_error_px"], 20.)


class SupportBoundaryTest(unittest.TestCase):
    def test_reprojection_requires_a_visible_shared_edge_and_consistent_inside(self):
        from scene_baseline.support_boundary import fit_boundaries

        shape = (3, 80, 120)
        depth = np.full(shape, 4.)
        K = np.repeat(np.array([[[100., 0., 60.], [0., 100., 40.], [0., 0., 1.]]]), 3, axis=0)
        camera = np.repeat(np.eye(4)[None], 3, axis=0)
        camera[1, 0, 3] = .12
        arrays = dict(depth=depth, K=K, c2w=camera)
        first = dict(id='ledge', frame=0, support_side='right', evidence='Visible landing edge.',
                     points=[[x, .6] for x in (.2, .4, .6, .8)])
        second = dict(first, frame=1, support_side='left',
                      points=[[x-.025, y] for x, y in reversed(first['points'])])
        conflicting = dict(first, frame=2, points=[[x, .7] for x, _ in first['points']])
        masks = np.zeros(shape, bool)
        track, = fit_boundaries([first, second, conflicting], arrays, masks)
        self.assertEqual({track['frame'], *track['heldout_frames']}, {0, 1})
        self.assertEqual(fit_boundaries([first, dict(second, support_side='right')], arrays, masks), [])
        masks[1, 46:57, :] = True
        self.assertEqual(fit_boundaries([first, second], arrays, masks), [])

    def test_repeated_id_keeps_separately_witnessed_visible_fragments(self):
        from scene_baseline.support_boundary import fit_boundaries

        shape = (4, 80, 170)
        K = np.repeat(np.array([[[100., 0., 85.], [0., 100., 40.], [0., 0., 1.]]]), 4, axis=0)
        arrays = dict(depth=np.full(shape, 4.), K=K, c2w=np.repeat(np.eye(4)[None], 4, axis=0))
        rows = [dict(id='ledge', frame=t, support_side='right', evidence='Visible landing edge.',
                     points=[[x, .6] for x in xs]) for t, xs in enumerate(
                         ((.08, .17, .26, .35), (.08, .17, .26, .35),
                          (.61, .71, .81, .91), (.61, .71, .81, .91)))]
        tracks = fit_boundaries(rows, arrays, np.zeros(shape, bool))
        self.assertEqual(len(tracks), 2)
        self.assertEqual([{r['frame'], *r['heldout_frames']} for r in sorted(tracks, key=lambda r: r['frame'])],
                         [{0, 1}, {2, 3}])

    def test_terrain_retains_a_witnessed_fold(self):
        x, y = np.meshgrid(np.linspace(-1., 1., 81), np.linspace(-1., 1., 81))
        cloud = np.c_[x.ravel(), y.ravel(), np.maximum(0., x.ravel())]
        samples = np.linspace(-.8, .8, 17)
        boundary = dict(points=np.c_[np.zeros(len(samples)), samples, np.zeros(len(samples))],
                        inward=np.broadcast_to([-1., 0., 0.], (len(samples), 3)))
        report = {}
        pose, vertices, faces = fit_mesh(cloud, np.array([0., 0., 1.]), np.array([1., 0., 0.]),
                                         boundaries=[boundary], report=report)
        indices = report['boundary_vertices']
        self.assertGreaterEqual(len(indices), 10)
        validate_mesh(dict(vertices=vertices, faces=faces, boundary_vertices=indices))
        from scene_baseline.terrain import fit_support_heights
        contacts = (np.array([[.2, .08, .27], [.3, .11, .37]]) - pose[:3, 3]) @ pose[:3, :3]
        for radius in (None, .25):
            adjusted, stats = fit_support_heights(vertices, faces, contacts, np.ones(len(contacts)),
                                                  smooth_radius=radius, boundary_vertices=indices)
            np.testing.assert_array_equal(adjusted[indices], vertices[indices])
            self.assertGreater(stats['max_height_adjustment'], 0.)
        world = vertices @ pose[:3, :3].T + pose[:3, 3]
        crease = world[np.isclose(world[:, 0], 0.) & np.isclose(world[:, 2], 0.)]
        self.assertGreaterEqual(len(crease), 10)
        self.assertAlmostEqual(np.ptp(crease[:, 1]), 1.6)


class TerrainPoseTest(unittest.TestCase):
    def run_candidate(self, consistent, protect_track=False):
        from copy import deepcopy
        from scene_baseline.geometry import box_matrix
        from scene_baseline.image_track import observed_box
        from scene_baseline.terrain_pose import project, refine_terrain_poses

        camera = np.eye(4)
        K = np.array([[160., 0., 79.5], [0., 160., 49.5], [0., 0., 1.]])
        if protect_track:
            K[1, 2] -= 20
        root = box_matrix([0, .7, 4], [1, 1, 1])
        correct = root.copy()
        correct[1, 3] = .5
        reference = correct if consistent else root
        ground = np.eye(4)
        ground[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        n = 4 if protect_track else 1
        contact_frame = 2 if protect_track else 0
        subject = dict(id='actor', motion='rigid', renderable=[True] * n,
                       entity_to_world=[root.tolist()] * n,
                       initialization=dict(rigid_pose_source='object_sfm'),
                       parts=[dict(id='body', kind='box', canonical_to_entity=np.eye(4).tolist())])
        terrain = dict(id='terrain', motion='static', renderable=[True] * n, entity_to_world=[ground.tolist()],
                       parts=[dict(id='surface', kind='terrain', vertices=[[-3, -7, 0], [3, -7, 0],
                                   [-3, -1, 0], [3, -1, 0]], faces=[[0, 1, 2], [1, 3, 2]])])
        scene = dict(entities=[subject, terrain])
        observed = deepcopy(scene)
        observed_pose = (root + correct) / 2 if protect_track else reference
        observed['entities'][0]['entity_to_world'] = [observed_pose.tolist()] * n
        _, labels = render_parts(scene_parts(observed, 0), K, camera, 100, 160)
        masks = {'actor': np.repeat((labels == 0)[None], n, axis=0)}
        local = [[-.5, -.5, -.5], [.5, -.5, -.5], [0, .5, -.5]]
        dims = np.array([160, 100])
        pixels = project(np.asarray(local) + reference[:3, 3], camera, K) / dims
        spec = dict(entities=[dict(id='actor', rigid_pose=dict(keys=[dict(
            frame=contact_frame, points=[dict(local=p, uv=q) for p, q in zip(local, pixels)])]))])
        if protect_track:
            box = (observed_box(masks['actor'][0]) / dims).ravel().tolist()
            spec['entities'][0]['image_tracks'] = [dict(action_ids=['travel'], measures=['position'],
                samples=[dict(frame=t, box=box) for t in (0, 2, 3)])]
        uv = project(np.array([[0., 0., 4.]]), camera, K)[0] / dims
        relation = dict(kind='supported_by', basis='observed', subject='actor', object='terrain',
                        subject_part='body', object_part='surface', subject_anchor=[0, -.5, 0],
                        source_contacts=[dict(frame=contact_frame, uv=uv)])
        groups = [dict(phases=[dict(relations=[relation])])]
        bundle = dict(c2w=np.repeat(camera[None], n, axis=0), K=np.repeat(K[None], n, axis=0))
        report, = refine_terrain_poses(scene, bundle, groups, spec, masks)
        self.assertEqual(report['baseline_matching_contacts'], 0)
        fitted = np.asarray(subject['entity_to_world'][contact_frame])
        np.testing.assert_array_equal(fitted[:3, :3], root[:3, :3])
        return report, fitted, root

    def test_two_contacts_can_require_tilt_even_with_a_valid_image_pose(self):
        from scipy.spatial.transform import Rotation
        from scene_baseline.geometry import box_matrix
        from scene_baseline.terrain_pose import project, refine_terrain_poses

        camera = np.eye(4)
        K = np.array([[160., 0., 79.5], [0., 160., 49.5], [0., 0., 1.]])
        root = np.eye(4)
        root[:3, 3] = [0., .1, 4.]
        rolled = root.copy()
        rolled[:3, :3] = Rotation.from_rotvec([0., 0., .085]).as_matrix()
        size = np.array([1., .2, 1.])
        local = box_matrix([0., 0., 0.], size)
        actor = dict(id='actor', motion='rigid', renderable=[True], entity_to_world=[root.tolist()],
                     initialization=dict(rigid_pose_source='object_sfm'),
                     parts=[dict(id='body', kind='box', canonical_to_entity=local.tolist())])
        ground = np.eye(4)
        ground[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        support = dict(id='terrain', motion='static', renderable=[True], entity_to_world=[ground.tolist()],
                       parts=[dict(id='surface', kind='terrain', vertices=[[-3, -7, 0], [3, -7, 0],
                                   [-3, -1, 0], [3, -1, 0]], faces=[[0, 1, 2], [1, 3, 2]])])
        scene = dict(entities=[actor, support])
        _, labels = render_parts(scene_parts(scene, 0), K, camera, 100, 160)
        actor['entity_to_world'] = [rolled.tolist()]
        dims = np.array([160, 100])
        anchors = np.array([[-.45, -.5, 0.], [.45, -.5, 0.]])
        contacts = []
        for point, uv in zip(anchors, project(anchors*size + root[:3, 3], camera, K) / dims):
            contacts.append(dict(kind='supported_by', basis='observed', subject='actor', object='terrain',
                                 subject_part='body', object_part='surface', subject_anchor=point.tolist(),
                                 source_contacts=[dict(frame=0, uv=uv.tolist())]))
        points = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [0., .5, -.5]])
        uv = project(points*size + root[:3, 3], camera, K) / dims
        spatial = dict(entities=[dict(id='actor', rigid_pose=dict(keys=[dict(
            frame=0, points=[dict(local=p, uv=v) for p, v in zip(points, uv)])]))])
        report, = refine_terrain_poses(scene, dict(c2w=camera[None], K=K[None]),
                                      [dict(phases=[dict(relations=contacts)])], spatial,
                                      {'actor': (labels == 0)[None]})
        self.assertEqual(report['baseline_matching_contacts'], 0)
        self.assertEqual(report['matching_contacts'], 2)
        self.assertEqual(report['chosen_windows'][0]['direction'], 'tilt')

    def test_contact_and_landmarks_agree(self):
        report, fitted, root = self.run_candidate(consistent=True)
        self.assertEqual(report['status'], 'adjusted')
        self.assertEqual(report['matching_contacts'], 1)
        self.assertLess(fitted[1, 3], root[1, 3])

    def test_contact_cannot_break_a_verified_image_track_change(self):
        report, _, _ = self.run_candidate(consistent=True, protect_track=True)
        full_trial = report['trials'][0]
        self.assertEqual(full_trial['matching_contacts'], 1)
        self.assertIn(('actor', 'travel', 'image', 0, 2), full_trial['lost_projection_checks'])
        self.assertFalse(full_trial['preserved'])
        self.assertFalse(report['selected']['lost_projection_checks'])

    def test_contact_cannot_overrule_source_pose(self):
        report, fitted, root = self.run_candidate(consistent=False)
        self.assertEqual(report['status'], 'protected')
        np.testing.assert_array_equal(fitted, root)
