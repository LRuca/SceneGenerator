import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from anchor_texture import translation_evidence


class AnchorTextureTests(unittest.TestCase):
    def test_lower_occlusion_does_not_invent_upward_anchor_motion(self):
        import cv2
        rng=np.random.default_rng(13);h=w=160
        yy,xx=np.mgrid[:h,:w];shape=((xx-80)/30)**2+((yy-80)/48)**2<=1
        texture=cv2.GaussianBlur(rng.uniform(.1,.9,(h,w,3)).astype('float32'),(3,3),0)
        base=np.full((h,w,3),.15,dtype='float32');base[shape]=texture[shape]
        frames=[];masks=[]
        for t in range(7):
            frame=base.copy();mask=shape.copy()
            if t>=2:
                frame[90:]=.7;mask[90:]=False
            frame=np.roll(frame,t,axis=1);mask=np.roll(mask,t,axis=1)
            frames.append(frame);masks.append(mask)
        report=translation_evidence(np.asarray(frames),np.asarray(masks),[0])
        self.assertTrue(report['passed'],report)
        centers=np.asarray(report['center_uv'])
        np.testing.assert_allclose(centers[:,0]-centers[0,0],np.arange(7),atol=.15)
        np.testing.assert_allclose(centers[:,1],centers[0,1],atol=.15)
        self.assertLess(np.nonzero(masks[-1])[0].mean(),np.nonzero(masks[0])[0].mean()-10)

    def test_textureless_evidence_remains_unknown(self):
        frames=np.zeros((5,64,64,3));masks=np.ones((5,64,64),bool)
        report=translation_evidence(frames,masks,[0])
        self.assertFalse(report['passed']);self.assertIsNone(report['center_uv'])
        self.assertIn('insufficient_anchor_texture',report['issues'])


if __name__=='__main__':unittest.main()
