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
