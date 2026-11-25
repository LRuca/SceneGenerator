import unittest

import numpy as np
import torch

from scene_baseline.continuous_crop import crop_spans, projection_costs, validate_crop
from scene_baseline.corridor_retiming import ordered_progress
from scene_baseline.interaction_refinement import crop_projection_residual
from tools.scene_data.route_acceptance import assessment


class ContinuousCropTests(unittest.TestCase):
    def test_interaction_crop_loss_keeps_gradients_at_either_edge(self):
        for reverse in (False, True):
            inside = torch.tensor([[[.1,.2],[.36,.5]]], requires_grad=True)
            outside = torch.tensor([[[-.08,.2],[.18,.5]]])
            if reverse:
                inside = 1-inside
                outside = 1-outside
            loss = crop_projection_residual(inside, torch.tensor([.18]), 0, reverse, 100)
            self.assertGreater(loss.item(), 0)
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss, inside)[0]).all())
            self.assertEqual(crop_projection_residual(outside, torch.tensor([.18]), 0, reverse, 100).item(), 0)

    def test_detects_exit_and_entry_without_empty_masks(self):
        masks = np.zeros((9,90,120), bool)
        for i, x in enumerate((40,32,24,16,8,0,-6,-12,-18)):
            masks[i,20:65,max(x,0):x+30] = True
        for sequence, direction in ((masks, "exit"), (masks[::-1], "entry")):
            spans = crop_spans(sequence)
            self.assertEqual([(s["side"],s["direction"]) for s in spans], [("left",direction)])
            span = spans[0]
            self.assertEqual(len(span["samples"]), 4)
            validate_crop(span, len(sequence), np.ones(len(sequence),bool))
        self.assertEqual(crop_spans(np.repeat(masks[5,None],9,axis=0)), [])

    def test_partial_crop_projects_beyond_edge_and_keeps_inside_extent(self):
        width, height = 100,60
        n=4
        bundle = dict(c2w=np.repeat(np.eye(4)[None],n,axis=0),
                      K=np.repeat(np.array([[width,0,-.5],[0,height,-.5],[0,0,1.]])[None],n,axis=0),
                      depth=np.zeros((n,height,width)))
        vertices = np.array([[[x,.2,1],[x+.25,.55,1]] for x in (.2,.05,-.05,-.15,-.3)])
        samples = [dict(frame=2,inward_extent=.20),dict(frame=3,inward_extent=.10)]
        penalties, allowed, frames = projection_costs(bundle, vertices, [dict(side="left",samples=samples)])
        self.assertEqual(frames,[2,3])
        self.assertEqual(allowed[2].tolist(),[False,False,True,True,False])
        self.assertLess(penalties[2,2],penalties[2,3])
        costs = np.where(allowed,penalties,np.inf)
        grid = np.arange(len(vertices),dtype=float)
        chosen = ordered_progress(costs,grid,np.array([0,1,2,3]),np.arange(n),2.)
        self.assertEqual(chosen[2:].tolist(),[2,3])

    def test_audit_preserves_unmet_crop(self):
        event = dict(kind="continuous_crop",entity="actor",event=dict(side="left"),
                     frames=[dict(frame=4,matches=True),dict(frame=5,matches=False)])
        failure, = assessment([event])["required_failures"]
        self.assertEqual((failure["stage"],failure["frames"]),("visibility",[5]))


if __name__ == "__main__":
    unittest.main()
