import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
from static_camera import image_stationarity


class CameraTests(unittest.TestCase):
    def texture(self):
        rng=np.random.default_rng(14)
        return cv2.GaussianBlur(rng.random((128,160,3)).astype('float32'),(3,3),0)

    def test_fixed_texture_with_moving_occluder(self):
        x=np.repeat(self.texture()[None],9,axis=0);moving=np.zeros(x.shape[:3],bool)
        for t in range(len(x)):
            moving[t,48:80,10+t*12:34+t*12]=True;x[t][moving[t]]=0
        report=image_stationarity(x,np.ones(x.shape[:3],bool),moving)
        self.assertTrue(report['passed'],report['issues'])
        self.assertTrue(all(r['grid_cells']>=4 for r in report['frames']))

    def test_translation_is_not_fixed_camera(self):
        texture=self.texture()
        x=np.stack([cv2.warpAffine(texture,np.float32([[1,0,t*2],[0,1,0]]),(160,128),borderMode=cv2.BORDER_REFLECT) for t in range(9)])
        report=image_stationarity(x,np.ones(x.shape[:3],bool))
        self.assertFalse(report['passed']);self.assertIn('source_static_region_moves',report['issues'])

    def test_zoom_rejected_despite_unchanged_mask_centroid(self):
        texture=self.texture()
        x=np.stack([cv2.warpAffine(texture,cv2.getRotationMatrix2D((80,64),0,1+t*.01),(160,128),borderMode=cv2.BORDER_REFLECT) for t in range(9)])
        report=image_stationarity(x,np.ones(x.shape[:3],bool))
        self.assertFalse(report['passed']);self.assertIn('source_static_region_moves',report['issues'])

    def test_textureless_or_concentrated_anchors_are_unknown(self):
        x=np.zeros((9,128,160,3),np.float32)
        self.assertIn('insufficient_static_texture',image_stationarity(x,np.ones(x.shape[:3],bool))['issues'])
        x[:,:40,:40]=self.texture()[:40,:40]
        self.assertFalse(image_stationarity(x,np.ones(x.shape[:3],bool))['passed'])


if __name__=='__main__':unittest.main()
