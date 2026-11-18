import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from make_conditioning_ablation import visible_edge_mask


class VisibleEdgesTests(unittest.TestCase):
    def test_edges_cannot_expand_foreground_or_change_screen_bounds(self):
        labels=np.full((30,40),-1);labels[5:25,8:32]=0
        face=np.zeros_like(labels);face[5:25,24:32]=1
        edges=visible_edge_mask(labels,face)
        self.assertFalse((edges&(labels<0)).any())
        for axis in (0,1):
            self.assertEqual(np.nonzero(edges)[axis].min(),np.nonzero(labels>=0)[axis].min())
            self.assertEqual(np.nonzero(edges)[axis].max(),np.nonzero(labels>=0)[axis].max())
        self.assertFalse(edges[15,16]);self.assertTrue(edges[15,24])

    def test_opaque_owner_labels_control_occlusion(self):
        labels=np.full((30,40),-1);labels[4:26,4:36]=0;labels[12:26,20:36]=1
        face=np.zeros_like(labels)
        edges=visible_edge_mask(labels,face)
        self.assertTrue(edges[12,24]);self.assertFalse(edges[19,28])
        # No invented edge from an object's hidden continuation above the occluder.
        self.assertFalse(edges[7,20])

    def test_empty_or_cropped_surfaces(self):
        empty=np.full((15,15),-1)
        self.assertFalse(visible_edge_mask(empty,empty).any())
        cropped=np.zeros((15,15),int)
        edge=visible_edge_mask(cropped,cropped)
        self.assertTrue(edge[0].all());self.assertFalse(edge[7,7])


if __name__=='__main__':unittest.main()
