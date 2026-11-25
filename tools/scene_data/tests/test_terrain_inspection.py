import unittest

import numpy as np

from tools.scene_data.inspect_terrain import validated_regions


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
