import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from scene_baseline.camera_calibration import guard_local_poses
from tools.scene_data.bind_scene_parts import shared_route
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
