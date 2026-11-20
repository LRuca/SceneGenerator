"""Occlusion/crop behavior, future evidence, and lifted body consistency."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

path=Path(__file__).resolve().parents[1]/'runtime/temporal_occupancy.py'
if path.exists():
    spec=importlib.util.spec_from_file_location('temporal_occupancy',path)
    temporal=importlib.util.module_from_spec(spec);spec.loader.exec_module(temporal)
else:
    from scene_baseline import temporal_occupancy as temporal


class TemporalOccupancyTests(unittest.TestCase):
    def test_unseen_gap_keeps_one_identity_without_joining_visible_spans(self):
        from unittest.mock import patch

        n = 9
        a = dict(rgb=np.zeros((n, 20, 100, 3)))
        mask = np.ones((n, 20, 100), dtype=bool)
        gap = dict(frames=[3, 5], basis='unresolved_path', evidence='No object in frame between passes')
        spec = dict(kind='box', unseen_intervals=[gap], keyframes=[
            dict(frame=2, anchor=[.2, .5], box=[.1, .3, .3, .7]),
            dict(frame=6, anchor=[.8, .5], box=[.7, .3, .9, .7])])
        with patch.object(temporal, 'track_patch', return_value=[]) as track:
            boxes, report = temporal.propagate(spec, a, mask)
        np.testing.assert_allclose(boxes[:3, 0], 9.5)
        np.testing.assert_allclose(boxes[6:, 0], 69.5)
        self.assertEqual([call.args[1].shape[0] for call in track.call_args_list], [3, 3])
        self.assertEqual(report['unseen_intervals'], [gap])
        self.assertEqual(temporal.spatial_visibility(spec, n).tolist(),
                         [True, True, True, False, False, False, True, True, True])

    def test_reference_frame_facing_holds_in_world_and_can_turn(self):
        n = 5
        a = dict(K=np.repeat(np.eye(3)[None], n, axis=0),
                 c2w=np.repeat(np.eye(4)[None], n, axis=0))
        a['c2w'][:, 0, 3] = np.arange(n) * .5
        points = np.zeros((n, 4, 2))
        points[:, 0, 0] = -a['c2w'][:, 0, 3]/4
        up = np.array([0., -1., 0.])
        depth = np.full(n, 4.)
        facing = dict(keys=[dict(frame=2, offset_deg=0.)])
        rotation = temporal.facing_rotation(facing, points, a, depth, up, 0)
        expected = np.array([1., 0., -4.])/np.sqrt(17)
        np.testing.assert_allclose(rotation[:, :, 0], np.repeat(expected[None], n, axis=0))
        np.testing.assert_allclose(np.linalg.det(rotation), 1.)
        facing = dict(keys=[dict(frame=0, offset_deg=0.), dict(frame=4, offset_deg=90.)])
        rotation = temporal.facing_rotation(facing, points, a, depth, up, 0)
        np.testing.assert_allclose(rotation[0, :, 0], [0, 0, -1], atol=1e-8)
        self.assertGreater(rotation[4, 0, 0], .8)
        self.assertGreater(rotation[4, 2, 0], 0)

    def test_inferred_landmarks_stay_weak_after_propagation(self):
        from unittest.mock import patch
        n = 5
        landmarks = dict(head=[.5,.3], waist=[.5,.5], knee=[.5,.6], ankle=[.5,.7])
        spec = dict(kind='two_hinge_human', keyframes=[
            dict(frame=2, landmarks=landmarks, inferred=['waist', 'knee', 'ankle'])])
        a = dict(rgb=np.zeros((n, 20, 20, 3)))
        mask = np.ones((n, 20, 20), dtype=bool)
        with patch.object(temporal, 'track_patch', return_value=[(1, [9.5, 5.5], .5)]):
            _, report = temporal.propagate(spec, a, mask)
        weights = np.asarray(report['landmark_weights'])
        np.testing.assert_allclose(weights[:, 0], [.1, .5, 1., .1, .1])
        np.testing.assert_allclose(weights[:, 1:], .1)

    def test_future_measurement_revises_earlier_frames(self):
        guide=np.zeros((8,2))
        before=temporal.joint_smooth(guide,[(0,[0,0],2)])
        after=temporal.joint_smooth(guide,[(0,[0,0],2),(6,[8,4],20)])
        self.assertGreater(after[4,0],before[4,0]+1)
        self.assertLess(np.max(np.linalg.norm(np.diff(after,n=2,axis=0),axis=1)),4)

    def test_complete_box_offset_survives_head_only_mask(self):
        from unittest.mock import patch
        n=9;a=dict(rgb=np.zeros((n,80,100,3),dtype=float))
        mask=np.zeros((n,80,100),bool);mask[:,25:35,3:12]=True
        entity=dict(kind='box',keyframes=[
            dict(frame=0,anchor=[.08,.35],box=[-.4,.2,.12,.85]),
            dict(frame=8,anchor=[.85,.35],box=[.37,.2,.89,.85])])
        with patch.object(temporal,'track_patch',return_value=[]):boxes,report=temporal.propagate(entity,a,mask)
        np.testing.assert_allclose(boxes[:,2]-boxes[:,0],52)
        self.assertLess(boxes[0,0],0)
        self.assertLess((boxes[0,0]+boxes[0,2])/2,report['anchor_uv'][0][0]-10)

    def test_source_binding_and_offscreen_contract(self):
        geometry=dict(path='geometry.json',sha256='hash')
        entity=dict(id='dog',kind='box',keyframes=[dict(frame=3,box=[-.4,.2,.1,.8],anchor=[.05,.3],evidence='later body frame establishes extent')])
        document=dict(schema=temporal.SCHEMA,geometry=geometry,coordinate_space='normalized_image_edges',image_hw=[80,100],reviewer='test-agent',analysis='crop hypothesis',entities=[entity])
        self.assertIn('dog',temporal.validate(document,geometry,(9,80,100),['dog']))
        with self.assertRaises(ValueError):temporal.validate(document,dict(path='other',sha256='x'),(9,80,100),['dog'])

    def test_later_patch_tracks_backward_but_stops_when_occluded(self):
        import cv2
        rng=np.random.default_rng(12);texture=rng.integers(0,255,(80,100),dtype=np.uint8)
        gray=[cv2.warpAffine(texture,np.float32([[1,0,2*t],[0,1,0]]),(100,80)) for t in range(7)]
        masks=np.ones((7,80,100),bool);masks[:2]=False
        observations=temporal.track_patch(gray,masks,6,[52,40])
        by_frame={t:point for t,point,weight in observations}
        self.assertIn(2,by_frame)
        self.assertNotIn(1,by_frame)
        np.testing.assert_allclose(by_frame[2],[44,40],atol=1.)

    def test_joint_human_lift_preserves_shared_segments_through_sit(self):
        n=7;K=np.tile([[240.,0,100],[0,240.,100],[0,0,1]],(n,1,1))
        a=dict(K=K,c2w=np.tile(np.eye(4),(n,1,1)),depth=np.full((n,200,200),4.))
        rotation=np.diag([1.,-1.,-1.])
        angles=np.c_[np.linspace(0,1.5,n),-np.linspace(0,1.5,n)]
        roots=np.tile([0.,1.4,4.],(n,1))
        local=temporal.body_landmarks(2.,angles)
        points=temporal.project(local@rotation.T+roots[:,None],a)
        keys=[dict(frame=t,angles=angles[t].tolist()) for t in (0,n-1)]
        root,height,recovered,report=temporal.lift_human(points,dict(keyframes=keys),a,np.ones((n,200,200),bool),rotation)
        self.assertLess(report['reprojection_rms'],.01)
        predicted=temporal.body_landmarks(height,recovered)
        lengths=np.linalg.norm(predicted[:,1]-predicted[:,2],axis=1)
        np.testing.assert_allclose(lengths,lengths[0],atol=1e-8)
        self.assertGreater(recovered[-1,0]-recovered[0,0],1)


if __name__=='__main__':unittest.main()
