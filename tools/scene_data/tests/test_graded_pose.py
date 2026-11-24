"""Per-frame complete silhouettes, graded rigid keys and the refill request."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scene_baseline.rigid_pose import envelope_error, fit_pose, validate_pose
from tools.scene_data import annotate
from tools.scene_data import compile_hypotheses as ch

N, H, W = 30, 60, 120


def row(t, part, xy):
    return dict(entity_id="bike", kind="landmark", part_id=part, visibility="visible", geometry_frame=t,
                geometry_point=list(xy))


class CompileGradingTests(unittest.TestCase):
    def setUp(self):
        self.masks = np.zeros((N, H, W), bool)
        for t in range(N):
            self.masks[t, 20:40, 20 + t:60 + t] = True
        self.seen, self.shown = ch.visibility(self.masks)

    def test_complete_frames_exclude_border_contact_extent_and_shrink(self):
        masks = self.masks.copy()
        masks[3, :, :2] = True                       # touches the border
        masks[6, 20:40, 40:] = False                 # sudden area drop
        other = np.zeros_like(masks)
        other[9, 20:40, 60 + 9:70 + 9] = True        # another entity adjoins the mask
        seen, shown = ch.visibility(masks)
        complete, reasons = ch.complete_frames("bike", masks, {"car": other}, seen, shown, {12: [0, 0, 1, 1]})
        self.assertEqual(set(reasons), {3, 6, 9, 12})
        self.assertIn("border", reasons[3])
        self.assertIn("car", reasons[9])
        self.assertEqual(len(complete), N - 4)

    def test_three_point_frames_fill_a_long_gap_and_others_become_anchors(self):
        rows = []
        for t in (0, 1, 27, 28):
            rows += [row(t, p, (30 + t, 35)) for p in ("leading_hub",)]
            rows += [row(t, "trailing_hub", (55 + t, 35)), row(t, "handlebar", (35 + t, 25)),
                     row(t, "rider_hip", (50 + t, 22))]
        for t in (10, 14, 20):                        # three points each
            rows += [row(t, "trailing_hub", (55 + t, 35)), row(t, "handlebar", (35 + t, 25)),
                     row(t, "rider_hip", (50 + t, 22))]
        rows += [row(17, "handlebar", (35 + 17, 25))]  # a single point
        report = {}
        pose, _ = ch.rigid_pose("bike", "bicycle_rider", rows, self.masks, self.seen, self.shown, H, W, report,
                                complete=list(range(N)))
        self.assertEqual(report["rigid_keys"][:2], [0, 1])
        self.assertTrue(set(report["sparse_keys"]) <= {10, 14, 20} and report["sparse_keys"])
        self.assertLessEqual(report["max_key_gap"], ch.KEY_GAP)
        self.assertIn(17, report["anchor_frames"])
        self.assertEqual(pose["occupancy"], "per_frame")
        self.assertNotIn("upright", pose)            # bicycle template is not grounded
        validate_pose(pose, self.shown)

    def test_hub_points_get_a_wider_mask_margin(self):
        rows = [row(5, "leading_hub", (20 + 5 - 10, 35)), row(5, "handlebar", (20 + 5 - 10, 30))]
        report = {}
        ch.rigid_pose("bike", "bicycle_rider", rows, self.masks, self.seen, self.shown, H, W, report)
        dropped = {d["part_id"]: d["reason"] for d in report["dropped_landmarks"] if d["part_id"] != "*"}
        self.assertNotIn("leading_hub", dropped)
        self.assertIn("outside", dropped["handlebar"])

    def test_refill_targets_the_longest_unkeyed_stretch(self):
        report = dict(rigid_keys=[0, 1, 28])
        frames = ch.refill_frames(report, {0, 1, 28, 14}, self.seen, self.shown)
        self.assertTrue(frames and all(2 <= t <= 27 and t != 14 for t in frames))
        self.assertLessEqual(len(frames), ch.REFILL_PER_ENTITY)
        self.assertEqual(ch.refill_frames(dict(rigid_keys=list(range(0, N, 4))), set(), self.seen, self.shown), [])


class PoseSpecTests(unittest.TestCase):
    def key(self, t, n, sparse=False):
        points = [dict(local=p, uv=[.3, .4 + .01 * i]) for i, p in
                  enumerate([[.3, -.3, 0], [-.3, -.3, 0], [.2, 0, 0], [-.2, .2, 0]][:n])]
        k = dict(frame=t, points=points, evidence="e")
        if sparse:
            k["sparse"] = True
        return k

    def test_sparse_flag_allows_three_points_only_when_set(self):
        shown = np.ones(10, bool)
        validate_pose(dict(keys=[self.key(0, 4), self.key(5, 3, True)]), shown)
        with self.assertRaises(ValueError):
            validate_pose(dict(keys=[self.key(0, 4), self.key(5, 3)]), shown)

    def test_per_frame_needs_listed_frames_and_evidence(self):
        shown = np.ones(10, bool)
        validate_pose(dict(keys=[self.key(0, 4)], occupancy="per_frame", complete_frames=[0, 3],
                           complete_evidence="x"), shown)
        for bad in (dict(occupancy="per_frame", complete_frames=[3, 0], complete_evidence="x"),
                    dict(occupancy="per_frame", complete_frames=[0]),
                    dict(complete_frames=[0], complete_evidence="x")):
            with self.assertRaises(ValueError):
                validate_pose(dict(keys=[self.key(0, 4)], **bad), shown)

    def test_anchor_frames_differ_from_keys(self):
        shown = np.ones(10, bool)
        anchor = dict(frame=0, points=[dict(local=[.3, -.3, 0], uv=[.5, .5])], evidence="e")
        with self.assertRaises(ValueError):
            validate_pose(dict(keys=[self.key(0, 4)], anchors=[anchor]), shown)
        validate_pose(dict(keys=[self.key(0, 4)], anchors=[dict(anchor, frame=2)]), shown)

    def test_contained_envelope_only_penalises_a_smaller_proxy(self):
        box = np.array([10., 10, 20, 20])
        self.assertTrue(np.allclose(envelope_error(np.array([5., 5, 25, 25]), box, True), 0))
        self.assertTrue(np.all(envelope_error(np.array([12., 12, 18, 18]), box, True) != 0))


class FitPoseTests(unittest.TestCase):
    def test_synthetic_track_with_sparse_key_and_per_frame_selection(self):
        n, h, w = 21, 90, 160
        K = np.array([[120., 0, 80], [0, 120, 45], [0, 0, 1]])
        a = dict(depth=np.ones((n, h, w)), c2w=np.repeat(np.eye(4)[None], n, 0), K=np.repeat(K[None], n, 0))
        size = np.array([2., 1.2, .8])
        truth = np.c_[np.linspace(-1.5, 1.5, n), np.zeros(n), np.full(n, 8.)]
        yaw = Rotation.from_euler("y", np.linspace(0, .5, n)).as_matrix()
        corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
        locals_ = np.array([[.5, -.5, .5], [-.5, -.5, .5], [.5, .5, .5], [-.5, .5, -.5]])
        mask = np.zeros((n, h, w), bool)
        boxes = np.zeros((n, 4))
        for t in range(n):
            uv = (corners * size) @ yaw[t].T + truth[t]
            uv = uv @ K.T
            uv = uv[:, :2] / uv[:, 2:]
            x0, y0 = np.floor(uv.min(0)).astype(int)
            x1, y1 = np.ceil(uv.max(0)).astype(int)
            mask[t, y0:y1, x0:x1] = True
            boxes[t] = [x0, y0, x1, y1]

        def key(t, count, sparse=False):
            world = (locals_[:count] * size) @ yaw[t].T + truth[t]
            uv = world @ K.T
            uv = (uv[:, :2] / uv[:, 2:] + .5) / [w, h]
            item = dict(frame=t, points=[dict(local=l.tolist(), uv=u.tolist()) for l, u in zip(locals_, uv)],
                        evidence="synthetic")
            if sparse:
                item["sparse"] = True
            return item

        spec = dict(keys=[key(0, 4), key(10, 3, True), key(15, 4), key(20, 4)], size_ratio=(size / 2).tolist(),
                    size_evidence="synthetic", occupancy="per_frame", complete_frames=list(range(n)),
                    complete_evidence="synthetic")
        shown = np.ones(n, bool)
        validate_pose(spec, shown)
        centers = truth + [0, .3, .5]
        result, shape, rotations, report = fit_pose(spec, a, boxes, centers, size * 1.1, np.eye(3), shown, mask=mask)
        self.assertEqual(report["sparse_keyframes"], [10])
        self.assertIn(report["occupancy_selection"]["chosen"], ("per_frame", "envelope"))
        self.assertLess(max(report["key_rms_px"]), 3.)
        angle = Rotation.from_matrix(rotations[10].T @ yaw[10]).magnitude()
        self.assertLess(angle, .2)


class RefillPacketTests(unittest.TestCase):
    def test_fixed_selections_are_kept(self):
        images = {"crop_01_01_g010": dict(candidate_id="c1", source_frame=10, geometry_frame=10, time_s=1.,
                                          crop_xyxy=[0, 0, 10, 10], source_to_geometry=np.eye(3).tolist())}
        packet = dict(images=images, observations=[dict(entity_id="bike", candidate_ids=["c1"])])
        doc = dict(selections=[dict(entity_id="bike", candidate_id=None, image_ids=[], reason="x")],
                   observations=[dict(entity_id="bike", part_id="handlebar", image_id="crop_01_01_g010",
                                      kind="landmark", visibility="visible", box_xyxy=[.1, .1, .5, .5],
                                      point=[.2, .2])])
        fixed = [dict(entity_id="bike", candidate_id="c1", candidate_ids=["c1"], image_ids=[], reason="r0")]
        result = annotate.normalize(doc, packet, fixed)
        self.assertEqual(result["selections"], fixed)
        self.assertEqual(len(result["observations"]), 1)
        self.assertEqual(result["unresolved_entities"], [])


if __name__ == "__main__":
    unittest.main()
