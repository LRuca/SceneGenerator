import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scene_baseline.storage import read_json, write_json
from tools.scene_data.compile_hypotheses import support_layout
from tools.scene_data.inspect_terrain import missing_contact_views, support_refill, support_request_frames, validated_regions


class TerrainInspectionTests(unittest.TestCase):
    def test_matches_same_physical_patch_across_multiple_source_frames(self):
        size = 80
        calibration = np.array([[50.,0,39.5],[0,50.,39.5],[0,0,1.]])
        arrays = dict(K=np.repeat(calibration[None],3,axis=0),
                      c2w=np.repeat(np.eye(4)[None],3,axis=0),
                      depth=np.ones((3,size,size)))
        arrays["c2w"][2,0,3] = 1.
        rows = [dict(frame=t, patch="bank", polygon=[[.2,.2],[.6,.2],[.6,.4],[.2,.4]],
                     evidence="Observed rising bank.") for t in range(3)]
        excluded = np.zeros((3,size,size),bool)
        support = np.zeros(3), np.array([0.,-1.,0.]), 1., {}
        self.assertEqual([r["frame"] for r in validated_regions(rows,{0,1,2},arrays,excluded,support)], [0,1])
        excluded[1] = True
        self.assertFalse(validated_regions(rows,{0,1,2},arrays,excluded,support))

    def test_ignores_same_level_support_even_when_visible_in_multiple_views(self):
        size = 80
        calibration = np.array([[50.,0,39.5],[0,50.,39.5],[0,0,1.]])
        arrays = dict(K=np.repeat(calibration[None],2,axis=0), c2w=np.repeat(np.eye(4)[None],2,axis=0),
                      depth=np.ones((2,size,size)))
        rows = [dict(frame=t,patch="flat",polygon=[[.2,.2],[.7,.2],[.7,.5],[.2,.5]],evidence="Visible region.")
                for t in range(2)]
        support = np.array([0.,0.,1.]),np.array([0.,0.,1.]),1.,{}
        self.assertFalse(validated_regions(rows,{0,1},arrays,np.zeros((2,size,size),bool),support))

    def test_missing_support_is_bound_to_source_and_can_compile_without_entity_mask(self):
        size = 80
        calibration = np.array([[50., 0, 39.5], [0, 50., 39.5], [0, 0, 1.]])
        arrays = dict(K=np.repeat(calibration[None], 3, axis=0),
                      c2w=np.repeat(np.eye(4)[None], 3, axis=0),
                      depth=np.ones((3, size, size)))
        excluded = np.zeros((3, size, size), bool)
        regions = [dict(frame=t, patch="ground", polygon=[[.2,.4],[.7,.4],[.7,.8],[.2,.8]],
                        evidence="Visible surface.") for t in [0, 1]]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"rgb.mp4").write_bytes(b"test source")
            compiled = root/"compiled"
            compiled.mkdir()
            write_json(compiled/"report.json", dict(layout=["existing"]))
            plan = dict(entities=[dict(id="actor")], supports=[
                dict(id="existing", evidence="Existing support"), dict(id="floor", evidence="Visible floor")])
            write_json(root/"plan.json", plan)
            contact = dict(kind="contact", related_surface="floor", geometry_frame=1, geometry_point=[26, 49])
            write_json(root/"annotations.json", dict(selections=[], observations=[contact]))
            with patch("tools.scene_data.inspect_terrain.source_arrays", return_value=(arrays, excluded)), \
                 patch("tools.scene_data.inspect_terrain.source_views", return_value=[]), \
                 patch("tools.scene_data.inspect_terrain.chat_json", return_value=({}, dict(regions=regions))) as call:
                support_refill(root, compiled, root/"refill", root/"plan.json", root/"annotations.json")
            call.assert_called_once()
            observations = read_json(root/"refill/annotations.json")["observations"]
            self.assertEqual(observations[0], contact)
            layout, = support_layout(observations, plan, {"actor"}, size, size)
            self.assertEqual(layout["id"], "floor")
            self.assertEqual([row["frame"] for row in layout["regions"]], [0, 1])
            self.assertEqual(read_json(root/"refill/report.json")["status"], "supplemented")


    def test_support_extension_targets_contact_times_far_from_current_regions(self):
        layout = [dict(id="floor", role="ground", regions=[dict(frame=t) for t in (0, 4, 8)])]
        contacts = {"floor": {t: [42, 56] for t in (0, 4, 12, 25, 33, 41, 48)}}
        gaps = missing_contact_views(layout, contacts, n=49)
        self.assertEqual(gaps, {"floor": [25, 33, 41, 48]})
        offered = support_request_frames(49, contacts["floor"], gaps["floor"])
        self.assertTrue(set(gaps["floor"]) <= set(offered))
        self.assertFalse(any(t < 12 for t in offered))
        self.assertLessEqual(len(offered), 9)


    def test_detailed_outline_is_retained_over_a_smaller_same_patch_proposal(self):
        size = 84
        intrinsics = np.array([[50., 0, 41.5], [0, 50., 41.5], [0, 0, 1.]])
        arrays = dict(K=np.repeat(intrinsics[None], 2, axis=0), c2w=np.repeat(np.eye(4)[None], 2, axis=0),
                      depth=np.ones((2, size, size)))
        angles = np.linspace(0., 2*np.pi, 36, endpoint=False)
        full = (np.c_[np.cos(angles), np.sin(angles)]*.3 + .5).tolist()
        small = [[.45, .45], [.55, .45], [.55, .55], [.45, .55]]
        rows = [dict(frame=t, patch="surface", polygon=poly, evidence="Visible source outline")
                for t in (0,1) for poly in (small, full)]
        verified = validated_regions(rows, {0,1}, arrays, np.zeros((2, size, size), bool))
        self.assertEqual([len(row["polygon"]) for row in verified], [36,36])
