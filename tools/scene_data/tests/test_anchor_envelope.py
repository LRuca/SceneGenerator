import unittest
import numpy as np
from scene_baseline.amodal_anchor_v22 import estimate_spherical_anchor


def observation(rx,ry,translation=False):
    n,h,w=9,160,192
    yy,xx=np.mgrid[:h,:w];masks=[];front=[];centers=[]
    for t in range(n):
        cx=96+(2*t if translation else 0);cy=75
        whole=((xx-cx)/rx)**2+((yy-cy)/ry)**2<=1
        occluder=(yy>=78) if t>=5 else np.zeros((h,w),bool)
        masks.append(whole&~occluder);front.append(occluder);centers.append([cx,cy])
    a=dict(depth=np.ones((n,h,w))*4,K=np.tile([[180.,0,96],[0,180.,80],[0,0,1]],(n,1,1)),c2w=np.tile(np.eye(4),(n,1,1)))
    return np.asarray(masks),a,np.asarray(front),np.asarray(centers)


class SourceEnvelopeTests(unittest.TestCase):
    def test_elliptic_source_occlusion_does_not_move_whole_center_upward(self):
        masks,a,front,truth=observation(22,38)
        _,old_diameter,old=estimate_spherical_anchor(masks,a,front,diameter_axis='horizontal')
        _,diameter,new=estimate_spherical_anchor(masks,a,front,diameter_axis='horizontal',center_model='source_envelope')
        old_uv=np.asarray(old['center_uv']);new_uv=np.asarray(new['center_uv'])
        self.assertLess(old_uv[5:,1].mean()-old_uv[:5,1].mean(),-5)
        self.assertLess(abs(new_uv[5:,1].mean()-new_uv[:5,1].mean()),2.)
        self.assertLess(np.max(np.linalg.norm(new_uv-truth,axis=1)),3.)
        self.assertEqual(diameter,old_diameter)

    def test_real_translation_survives_partial_occlusion(self):
        masks,a,front,truth=observation(22,38,True)
        _,_,report=estimate_spherical_anchor(masks,a,front,diameter_axis='horizontal',center_model='source_envelope')
        uv=np.asarray(report['center_uv'])
        np.testing.assert_allclose(uv[:,0]-uv[0,0],truth[:,0]-truth[0,0],atol=1.)
        self.assertLess(np.max(np.abs(uv[:,1]-truth[:,1])),3.)

    def test_round_source_keeps_sphere_and_explicit_prior(self):
        masks,a,front,truth=observation(25,25)
        _,diameter,report=estimate_spherical_anchor(masks,a,front,diameter_axis='horizontal',center_model='source_envelope')
        self.assertGreater(diameter,0)
        self.assertEqual(report['shape'],'sphere')
        self.assertEqual(report['center_model'],'source_envelope')
        # The resized grid is 128x107, so a rasterized source circle does not
        # yield numerically identical fitted axes. Allow one source radius pixel.
        ax,ay=report['source_envelope_semiaxes']
        self.assertLess(abs(ax/ay-1),1/25)
        self.assertLess(np.max(np.linalg.norm(np.asarray(report['center_uv'])-truth,axis=1)),3.)

    def test_no_unoccluded_reference_keeps_envelope_unresolved(self):
        masks,a,front,_=observation(22,38)
        yy=np.mgrid[:masks.shape[1],:masks.shape[2]][0]
        front[:]=yy>=78;masks &=~front
        with self.assertRaisesRegex(ValueError,'unresolved'):
            estimate_spherical_anchor(masks,a,front,diameter_axis='horizontal',center_model='source_envelope')

    def test_maximum_diameter_preserves_extent_convention_under_occlusion(self):
        masks,a,front,_=observation(22,38)
        _,horizontal,_=estimate_spherical_anchor(masks,a,front,diameter_axis='horizontal',center_model='source_envelope')
        _,vertical,_=estimate_spherical_anchor(masks,a,front,diameter_axis='vertical',center_model='source_envelope')
        _,maximum,report=estimate_spherical_anchor(masks,a,front,diameter_axis='maximum',center_model='source_envelope')
        self.assertEqual(maximum,vertical)
        self.assertGreater(maximum,horizontal*1.5)
        self.assertEqual(report['diameter_axis'],'maximum')
        self.assertTrue(all(t<5 for t in report['trusted_scale_frames']))
        with self.assertRaisesRegex(ValueError,'diameter convention'):
            estimate_spherical_anchor(masks,a,front,diameter_axis='unknown')


if __name__=='__main__':unittest.main()
