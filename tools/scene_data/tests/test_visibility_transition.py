"""A proxy crosses frame and occlusion boundaries through its geometry."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scene_baseline.geometry import box_matrix, render_parts, scene_parts
from scene_baseline.visibility_transition import bridge_occlusion, edge_candidates, fit_boundary, fit_crop_span, refine, validate_event


def entity(name, roots, size, shown):
    poses = np.repeat(np.eye(4)[None], len(roots), axis=0)
    poses[:, :3, 3] = roots
    return dict(id=name, motion='rigid', entity_to_world=poses.tolist(),
                renderable=shown, parts=[dict(kind='box',
                    canonical_to_entity=box_matrix([0,0,0], size).tolist())])


def event(cause, side, rows, occluder=None):
    value = dict(cause=cause, side=side, evidence='Source boundary',
                 samples=[dict(frame=t, visible_box=box) for t, box in rows])
    if occluder:
        value['occluder'] = occluder
    return value


class VisibilityTransitionTests(unittest.TestCase):
    def setUp(self):
        self.size = 72
        self.cameras = dict(c2w=np.repeat(np.eye(4)[None], 7, axis=0), times_s=np.arange(7)*.2)
        self.K = np.repeat(np.array([[65,0,35.5],[0,65,35.5],[0,0,1.]])[None], 7, axis=0)

    def test_moving_edge_is_automated_and_interior_mask_start_is_reviewed(self):
        mask = np.zeros((7, 60, 100), dtype=bool)
        for frame, start in enumerate((98, 95, 91, 86, 81), start=2):
            mask[frame, 20:40, start:start+6] = True
        for images, name, boundary in ((mask, 'reappearance', 1), (mask[::-1], 'disappearance', 5)):
            candidates, pending = edge_candidates(images, [])
            self.assertFalse(pending)
            self.assertEqual(len(candidates), 1)
            kind, candidate = candidates[0]
            self.assertEqual(kind, name)
            self.assertEqual(candidate['side'], 'right')
            validate_event(candidate, name, boundary, len(images), 'subject')
        candidates, pending = edge_candidates(np.roll(mask, -20, axis=2), [])
        self.assertFalse(candidates)
        self.assertEqual(pending[0]['frames'], [1, 2])

    def test_mask_gap_cannot_override_positive_source_key(self):
        traveler = entity('traveler', [[0, 0, 5]]*7, [.8, 1.6, .4], [True]*7)
        mask = np.zeros((1, 7, 60, 100), dtype=bool)
        for frame, start in enumerate((98, 95, 91, 86, 81), start=2):
            mask[0, frame, 20:40, start:start+6] = True
        spec = dict(entities=[dict(id='traveler', keyframes=[dict(frame=1)])])
        scene = dict(entities=[traveler], masks_manifest='manifest')
        bundle = dict(self.cameras, K=self.K, depth=np.ones((7, 60, 100)))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            data = out/'masks.npz'
            np.savez(data, masks=mask, ids=['traveler'])
            with patch('scene_baseline.visibility_transition.load_scene', return_value=(scene, None, bundle)), \
                 patch('scene_baseline.visibility_transition.verify', side_effect=lambda value: value), \
                 patch('scene_baseline.visibility_transition.read_json', return_value=dict(data=data)), \
                 patch('scene_baseline.visibility_transition.reference', side_effect=str), \
                 patch('scene_baseline.visibility_transition.validate_scene'), \
                 patch('scene_baseline.visibility_transition.fit_boundary') as fit:
                refine('seed', spec, out/'run', scan_masks=True)
            fit.assert_not_called()
            report = json.loads((out/'run/visibility_report.json').read_text())
            conflict, = report['review']
            self.assertEqual(conflict['source_frame'], 1)
            self.assertEqual(conflict['reason'], 'mask_absence_conflicts_with_source_key')

    def test_occluder_edge_fit_uses_both_source_masks_and_preserves_hidden_keys(self):
        from scene_baseline.occlusion_boundary import refine_blockers

        body = entity("body", [[.6,0,5.]]*7, [1.5,1.3,.3], [True]*7)
        source_front = entity("front", [[-.22,0,3.]]*7, [1.,2.,.2], [True]*7)
        fit_front = entity("front", [[.06,0,3.]]*7, [1.,2.,.2], [True]*7)
        source = dict(entities=[body,source_front], ground_normal=[0,1,0])
        candidate = dict(entities=[body,fit_front], ground_normal=[0,1,0])
        width = self.size

        def labels(scene, t):
            return render_parts(scene_parts(scene,t),self.K[t],self.cameras["c2w"][t],width,width)[1]

        truth = np.array([labels(source,t) for t in range(7)])
        masks = dict(body=truth==0,front=truth==1)
        bracket = event("occluder","right",[(2,[.5,.3,.8,.7]),(3,[.5,.3,.8,.7]),(4,None)],"front")
        baseline = labels(candidate,3)
        shifts = refine_blockers(candidate,body,bracket,self.cameras,self.K,width,width,masks)
        self.assertTrue(shifts)
        self.assertTrue(all(row["shift_px"]<0 for row in shifts))
        self.assertGreater(np.count_nonzero((labels(candidate,3)==0) & masks["body"][3]),
                           np.count_nonzero((baseline==0) & masks["body"][3]))
        self.assertEqual(fit_front["entity_to_world"][4][0][3],.06)

    def test_revealed_fragment_fit_locks_observed_contact_frames(self):
        from scene_baseline.occlusion_boundary import refine_fragments

        body = entity("body", [[.85,-.27,5.]]*7, [.9,1.1,.3], [True]*7)
        reference = entity("body", [[.85,0.,5.]]*7, [.9,1.1,.3], [True]*7)
        front = entity("front", [[-.4,0,3.]]*7, [1.,2.,.2], [True]*7)
        scene = dict(entities=[body,front])
        width = self.size
        _, labels = render_parts(scene_parts(dict(entities=[reference,front]),2),
                                 self.K[2],self.cameras["c2w"][2],width,width)
        mask = labels == 0
        y, x = np.nonzero(mask)
        box = (np.array([x.min(),y.min(),x.max()+1,y.max()+1])/width).tolist()
        bracket = event("occluder","right",[(2,box),(3,box),(4,None)],"front")
        updates = refine_fragments(scene,body,bracket,self.cameras,self.K,width,width,
                                   {"body":np.repeat(mask[None],7,axis=0)}, {3})
        self.assertTrue(updates)
        self.assertEqual([row["frame"] for row in updates],[2])
        self.assertGreater(updates[0]["source_iou_after"],updates[0]["source_iou_before"])
        self.assertEqual(body["entity_to_world"][3][1][3],-.27)

    def test_partial_crop_retains_only_the_source_visible_component(self):
        traveler = entity('traveler', [[-2.5, 0, 5]]*7, [.5, .5, .4], [True]*7)
        traveler['parts'][0]['id'] = 'tip'
        traveler['parts'].append(dict(id='body', kind='box',
            canonical_to_entity=box_matrix([-.5, .3, 0], [.55, .8, .4]).tolist()))
        crop = dict(side='left', visible_part='tip', hidden_parts=['body'],
                    samples=[dict(frame=frame, extent=.055) for frame in range(2, 5)])
        self.assertEqual(fit_crop_span(traveler, crop, self.cameras, self.K,
                                       self.size, self.size), 'fitted')
        for t in range(2, 5):
            _, labels = render_parts(scene_parts(dict(entities=[traveler]), t),
                                     self.K[t], self.cameras['c2w'][t], self.size, self.size)
            self.assertTrue((labels[:, 0] == 0).any())
            self.assertFalse((labels == 1).any())

    def test_right_entry_starts_outside_and_is_clipped_on_first_visible_frame(self):
        traveler = entity('traveler', [[0,0,5],[1.8,0,5],[1.5,0,5],[1.3,0,5],
                                     [1,0,5],[.7,0,5],[.3,0,5]], [.8,1.6,.4],
                          [False,True,True,True,True,True,True])
        scene = dict(entities=[traveler])
        entry = event('frame_edge','right',[(0,None),(1,[.962,.3,1,.7]),(2,[.88,.3,1,.7])])
        validate_event(entry, 'reappearance', 0, 7, 'traveler')
        result = fit_boundary(scene, traveler, entry, 'reappearance', self.cameras, self.K,
                              self.size, self.size)
        self.assertTrue(result['geometric_hidden'])
        self.assertTrue(traveler['renderable'][0])
        json.dumps(traveler)
        self.assertEqual(result['frames'][0]['visible_pixels'], 0)
        first = result['frames'][1]
        self.assertGreater(first['visible_pixels'], 0)
        self.assertEqual(first['visible_axis_interval'][1], self.size)
        self.assertGreater(first['total_axis_interval'][1], self.size)

    def test_same_occluder_interpolates_only_if_camera_cannot_see_it(self):
        traveler = entity('traveler', [[x,0,5.] for x in [-2,-.8,-.4,0,.4,.8,2]],
                          [.35,1.5,.35], [True,True,False,False,False,True,True])
        column = entity('column', [[0,0,3.]]*7, [1.35,2.8,.4], [True]*7)
        scene = dict(entities=[traveler,column])
        gap = dict(frames=[1,5], basis='occluded',
                   disappearance=dict(occluder='column', side='left'),
                   reappearance=dict(occluder='column', side='right'))
        self.assertEqual(bridge_occlusion(scene, traveler, gap, self.cameras, self.K,
                                         self.size, self.size), 'plausible_behind_same_occluder')
        for t in range(1,6):
            parts = scene_parts(scene,t)
            _, labels = render_parts(parts,self.K[t],self.cameras['c2w'][t],self.size,self.size)
            self.assertTrue(traveler['renderable'][t])
            self.assertFalse(np.any(labels == 0))
        column['renderable'][3] = False
        self.assertEqual(bridge_occlusion(scene, traveler, gap, self.cameras, self.K,
                                         self.size, self.size), 'interpolation_visible_or_offscreen')
