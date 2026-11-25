import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from scene_baseline.camera_calibration import (
    calibrate, camera_rejection, evaluate, guard_local_poses, heldout_depth_layers,
)
from tools.scene_data.bind_scene_parts import compatible_crossings, order_source_crossings, shared_route, station_direction
from tools.scene_data.compile_hypotheses import human_spatial
from tools.scene_data.observation_timeline import compile_transitions


class ConstraintFitTest(unittest.TestCase):
    def test_local_camera_excursion_and_real_pan(self):
        raw = np.repeat(np.eye(4)[None], 7, axis=0)
        poses = raw.copy()
        poses[3, :3, :3] = Rotation.from_euler("y", 120, degrees=True).as_matrix()
        a = dict(c2w=raw, times_s=np.arange(7), depth=np.ones((7, 10, 12)))
        coverage = np.full(7, 12)
        K = np.repeat(np.eye(3)[None], 7, axis=0)
        (_, corrected), report = guard_local_poses(a, (K, poses), coverage, [])
        np.testing.assert_allclose(corrected, raw, atol=1e-8)
        self.assertEqual(report["repairs"][0]["frames"], [3])
        with patch("scene_baseline.camera_calibration.evaluate",
                   return_value=[[], [], [], [1.]*4, [], [], []]):
            (_, kept), report = guard_local_poses(a, (K, poses), coverage, [])
        np.testing.assert_allclose(kept, poses)
        self.assertEqual(report["repairs"][0]["selected"], "preserved_by_background")

    def test_global_gain_cannot_hide_near_depth_regression(self):
        n, h, w = 5, 90, 160
        camera = np.repeat(np.eye(4)[None], n, axis=0)
        intrinsics = np.repeat(np.array([[125., 0, 80], [0, 125., 45], [0, 0, 1.]])[None], n, axis=0)
        a = dict(depth=np.full((n, h, w), 6.))
        a['depth'][:, :, :47] = 2.
        frames = np.arange(n)
        tracks = []
        for i in range(75):
            near = i < 15
            pixel = [20+(i%10) if near else 70+(i%30), 20+i%45]
            uv = np.repeat(np.array(pixel, float)[None], n, axis=0)
            uv[2, 0] += 1. if near else 3.
            tracks.append((frames, uv))
        layers = heldout_depth_layers(a, tracks)
        baseline = evaluate(a, (intrinsics, camera), tracks, rotation_only=True, depth_layers=layers)
        candidate = dict(baseline, p50_px=1., p90_px=2., depth_layers=dict(baseline['depth_layers']))
        candidate['depth_layers']['near'] = dict(candidate['depth_layers']['near'], p90_px=3.)
        self.assertEqual(len(layers['near']), 15)
        self.assertEqual(camera_rejection(baseline, candidate, .15), 'heldout_depth_layer_regressed')

    def test_translation_is_considered_without_a_rotation_fit(self):
        camera = np.repeat(np.eye(4)[None], 5, axis=0)
        intrinsics = camera[:, :3, :3].copy()
        bundle = dict(depth=np.ones((5, 10, 12)), rgb=None, K=intrinsics, c2w=camera, times_s=np.arange(5))
        tracks = [(np.arange(5), np.zeros((5, 2)))]*25
        repaired = dict(repairs=[])
        with patch("scene_baseline.camera_calibration.background_tracks", return_value=(tracks, tracks, [])), \
             patch("scene_baseline.camera_calibration.rotation_candidate", return_value=None), \
             patch("scene_baseline.camera_calibration.translation_candidate",
                   return_value=(intrinsics, camera, {})) as translation, \
             patch("scene_baseline.camera_calibration.guard_local_poses",
                   side_effect=[((intrinsics, camera), repaired), ((intrinsics, camera), repaired)]), \
             patch("scene_baseline.camera_calibration.evaluate",
                   side_effect=[dict(p50_px=4., p90_px=8.), dict(p50_px=.4, p90_px=1.)]):
            _, report = calibrate(bundle, np.zeros((5, 10, 12), bool))
        translation.assert_called_once()
        self.assertEqual(report['selected'], 'translation')
        self.assertEqual(report['rejected_candidates']['rotation'], 'insufficient_rotation_evidence')

    def test_partial_human_extent_survives_compile_without_fake_ankle(self):
        q = np.zeros((3, 100, 100), bool)
        q[:, 20:55, 40:65] = True
        active = np.ones(3, bool)
        rows = [dict(kind="landmark", part_id="head", geometry_frame=1, geometry_point=[51, 24]),
                dict(kind="extent", visibility="partial", geometry_frame=1, geometry_box_xyxy=[38, 20, 66, 82])]
        human = human_spatial("actor", rows, q, active, active, 100, 100, {})
        key = next(k for k in human["keyframes"] if k["frame"] == 1)
        self.assertEqual(key["amodal_box"][3], .825)
        self.assertIn("ankle", key["unobserved"])
        self.assertNotIn("head", key["unobserved"])

    def test_two_source_boundaries_allow_foreground_handoff(self):
        shape = (8, 40, 40)
        subject, first, last = [np.zeros(shape, bool) for _ in range(3)]
        subject[0:3, 15:23, 16:22] = True
        subject[5:8, 15:23, 20:26] = True
        first[:5, :, :16] = True
        last[4:, :, 26:] = True
        item = dict(id="subject", unseen_intervals=[dict(frames=[3, 4], basis="unresolved_path")])
        observed = {("subject", 2): [dict(subject="a")], ("subject", 5): [dict(subject="b")]}
        compile_transitions(item, dict(subject=subject, a=first, b=last), observed, {})
        gap = item["unseen_intervals"][0]
        self.assertEqual(gap["basis"], "occluded")
        self.assertEqual(gap["disappearance"]["occluders"], ["a"])
        self.assertEqual(gap["reappearance"]["occluders"], ["b"])
        self.assertIsNone(gap["reappearance"]["samples"][0]["visible_box"])

    def test_witnessed_single_ends_do_not_invent_a_hidden_path(self):
        source = np.zeros((8,40,50),bool)
        source[0:3,14:26,16:22] = True
        source[6:,14:26,32:38] = True
        blocker = np.zeros_like(source)
        blocker[:,:,22:28] = True
        observation = {("subject",2):[dict(subject="screen")]}
        gaps = [[3,5],[3,7]]
        for frames in gaps:
            masks = source.copy()
            if frames[1] == 7:
                masks[6:] = False
            gap = dict(frames=frames,basis="unresolved_path",evidence="No observed silhouette")
            compile_transitions(dict(id="subject",unseen_intervals=[gap]),
                                dict(subject=masks,screen=blocker),observation,{})
            self.assertEqual(gap["basis"],"unresolved_path")
            self.assertNotIn("reappearance",gap)
            self.assertEqual(gap["disappearance"]["samples"][-1],dict(frame=3,visible_box=None,partial=False))

    def test_ground_crossings_share_route_and_keep_measured_sides(self):
        parts = []
        for i in range(3):
            matrix = np.eye(4)
            matrix[0, 3] = i
            parts.append(dict(id=f"p{i}", kind="cylinder", canonical_to_entity=matrix.tolist()))
        scene = dict(ground_normal=[0, 1, 0], entities=[
            dict(id="moving", renderable=[True]*8, deformation=dict(
                 ground_normal=[0, 1, 0], reference_length=1., landmarks={"front": {"station": 0.}})),
            dict(id="row", motion="static", parts=parts, entity_to_world=[np.eye(4).tolist()])])
        events = [(None, dict(subject="moving", object="row", object_part=f"p{i}", axis="x", side=side,
                              evidence="source", crossings=[dict(landmark="front", frames=[2*i, 2*i+2])]))
                  for i, side in enumerate(("near", "far", "near"))]
        phases, used = shared_route(scene, events)
        self.assertEqual(len(used), 3)
        route = phases[0]["passage_events"][0]
        self.assertEqual([gate["side"] for gate in route["corridor"]], ["near", "far", "near"])
        self.assertEqual(phases[0]["frames"], [0, 6])

        observations = [dict(kind="occludes", subject="moving", object="row", object_part="p2",
                             subject_landmark="front", require_overlap=True, enforce_local_order=True,
                             source_regions=[dict(frame=frame)]) for frame in (5, 6)]
        phases, used = shared_route(scene, events[:2], relations=observations)
        route = phases[0]["passage_events"][0]
        self.assertEqual(len(used), 2)
        self.assertEqual(route["object_part"], "p1")
        self.assertEqual(route["corridor"][-1]["object_part"], "p2")
        self.assertEqual(route["corridor"][-1]["surface_frames"], [5, 6])
        self.assertNotIn("crossings", route["corridor"][-1])
        self.assertEqual(phases[0]["frames"], [0, 6])

        conflict = dict(observations[0], subject="row", object="moving", subject_part="p2",
                        object_landmark="front")
        phases, _ = shared_route(scene, events[:2], relations=[*observations, conflict])
        self.assertEqual(len(phases[0]["passage_events"][0]["corridor"]), 2)


    def test_same_side_passage_can_share_a_route(self):
        parts = []
        for i in range(2):
            pose = np.eye(4)
            pose[0, 3] = i
            parts.append(dict(id=str(i), kind="cylinder", canonical_to_entity=pose.tolist()))
        actor = dict(id="body", renderable=[True]*4, entity_to_world=[np.eye(4).tolist()]*4,
                     deformation=dict(ground_normal=[0, 1, 0], reference_length=1.,
                                      controls=[[[1, 0, 0], [0, 0, 0]]]*4,
                                      landmarks={"tip": {"station": 0.}}))
        scene = dict(ground_normal=[0, 1, 0], entities=[actor, dict(id="row", motion="static", parts=parts,
                                                                   entity_to_world=[np.eye(4).tolist()])])
        events = [(None, dict(subject="body", object="row", object_part=str(i), axis="x", side="near",
                              evidence="source", crossings=[dict(landmark="tip", frames=[i, i+2])]))
                  for i in range(2)]
        phases, _ = shared_route(scene, events)
        self.assertEqual(phases[0]["passage_events"][0]["station_sign"], -1)
        self.assertEqual(station_direction(actor, np.array([-1., 0., 0.])), 1)

    def test_overlapping_source_windows_follow_observed_body_station_order(self):
        actor = dict(id="actor", renderable=[True]*5, entity_to_world=[np.eye(4).tolist()]*5,
                     deformation=dict(controls=[[[1, 0, 0], [0, 0, 0]]]*5,
                                      landmarks={"front": {"station": 0.}, "rear": {"station": 1.}}))
        obstacle = dict(entity_to_world=[np.eye(4).tolist()])
        event = dict(subject="actor", object="row", axis="x", side="near", source_candidate=True,
                     crossings=[dict(landmark="rear", frames=[1, 4]), dict(landmark="front", frames=[1, 4])])
        order_source_crossings(event, {"actor": actor, "row": obstacle}, np.array([0., 1., 0.]))
        self.assertEqual([row["landmark"] for row in event["crossings"]], ["front", "rear"])

    def test_conflicting_timing_drops_only_the_weak_witness(self):
        gates = [dict(object_part="a", crossings=[dict(landmark="tip", frames=[5, 7], witness_strength=1),
                                                 dict(landmark="end", frames=[3, 5], witness_strength=2)]),
                 dict(object_part="b", crossings=[dict(landmark="tip", frames=[2, 4], witness_strength=2)])]
        selected, rejected = compatible_crossings(gates, {"tip": {"station": 1}, "end": {"station": 0}}, 1)
        self.assertEqual([g["object_part"] for g in selected], ["a", "b"])
        self.assertEqual(rejected, [dict(part="a", landmark="tip", frames=[5, 7])])

    def test_station_reversal_preserves_rendered_controls_and_named_tip(self):
        import torch
        from scene_baseline.route_corridor import sweep_controls, evaluate_sweep

        path = torch.tensor([[0., 0., 0.], [4., 0., 0.]], dtype=torch.float64)
        arc = torch.tensor([0., 4.], dtype=path.dtype)
        forward = sweep_controls(path, arc, torch.tensor([2.]), 1., 5)
        reverse = evaluate_sweep(dict(points=path.tolist(), times_s=[0., 1.], progress=[2., 3.],
                                      length=1., station_sign=-1), 0., 5)
        torch.testing.assert_close(forward[0], reverse.flip(0))
        torch.testing.assert_close(forward[0, -1], reverse[0])

    def test_named_occlusion_is_not_transferred_to_a_different_station(self):
        from tools.scene_data.observed_passages import source_side

        relations = [(4, "near", "rear", None), (4, "far", "front", None)]
        self.assertEqual(source_side(lambda _: (.5, .5), "front", relations), [(4, "far", 2)])

    def test_required_crossing_needs_clearance(self):
        from tools.scene_data.route_acceptance import assessment

        event = dict(subject="body", object="row", object_part="peg", side="far", axis="x")
        location = dict(landmark="tip", frames=[1, 3], witness_frame=2, witness_strength=2)
        key = dict(event=event, kind="passage", crossings=[dict(location=location, hits=[
            dict(side_matches=True, frame=2., clearance_radii=-.5)])])
        self.assertEqual(assessment([key])["required_failures"][0]["reason"], "insufficient_clearance")


    def test_upright_member_height_corrects_without_changing_identity_or_depth(self):
        from tools.scene_data.refit_repeated_parts import refine_endpoints

        transform = np.diag([.1, .4, .1, 1.])
        root = np.diag([1., -1., -1., 1.])
        root[2, 3] = 5.
        part = dict(id="post", kind="cylinder", canonical_to_entity=transform.tolist())
        entity = dict(id="row", parts=[part], entity_to_world=[root.tolist()])
        arrays = dict(depth=np.ones((3, 100, 100)), K=np.repeat([[[100., 0., 49.5],
                      [0., 100., 49.5], [0., 0., 1.]]], 3, axis=0),
                      c2w=np.repeat(np.eye(4)[None], 3, axis=0))
        frames = {t: [dict(id="a", observed_ends=dict(top=[.5, .4], bottom=[.5, .6]))] for t in range(3)}
        fitted, report = refine_endpoints(entity, arrays, frames, {"a": "post"})
        self.assertTrue(report[0]["applied"])
        result = np.asarray(fitted["parts"][0]["canonical_to_entity"])
        self.assertAlmostEqual(result[1, 1], 1., places=1)
        self.assertEqual(result[2, 3], 0.)

    def test_single_scale_anchor_keeps_receding_members_at_different_depths(self):
        from itertools import product

        from scene_baseline.structure_refinement import fit_assembly, project

        h, w, frames = 400, 640, 4
        K = np.repeat([[[610., 0., 319.5], [0., 610., 199.5], [0., 0., 1.]]], frames, axis=0)
        cameras = np.repeat(np.eye(4)[None], frames, axis=0)
        cameras[:, 0, 3] = [-.05, 0., .07, .12]
        bundle = dict(depth=np.full((frames, h, w), 3.), K=K, c2w=cameras)
        base = np.diag([1., -1., -1.])
        rotation = base @ Rotation.from_euler("y", 1.05).as_matrix()
        center, dimensions = np.array([0., .12, 3.]), np.array([1.8, .7, .05])
        local = np.array(list(product([-.5, .5], repeat=3)))
        world = (local*dimensions) @ rotation.T + center
        keys = []
        for t in range(frames):
            uv = (project(world, bundle, t)+.5)/[w, h]
            keys.append(dict(frame=t, corners=[dict(local=x.tolist(), uv=y.tolist()) for x, y in zip(local, uv)]))
        parts = [dict(id=f"part{i}", kind="cylinder", center=[float(x), 0, 0], size=[.02, 1, 1])
                 for i, x in enumerate(np.linspace(-.45, .45, 5))]
        entity = dict(id="row", motion="static", initialization={})
        spec = dict(parts=parts, keyframes=keys, evidence="Visible repeated row.")
        fitted, report = fit_assembly(entity, spec, bundle, base[:, 1], {},
                                      depth_gauge=(center, np.array([0., 0., 1.])))
        pose = np.asarray(fitted["entity_to_world"][0])
        depths = [(pose @ np.asarray(part["canonical_to_entity"]))[2, 3] for part in fitted["parts"]]
        self.assertLess(report["corner_rms_px"], 1.)
        self.assertAlmostEqual(float(np.ptp(depths)), abs(.9*dimensions[0]*rotation[2, 0]), places=1)
