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

    def test_long_flow_tracks_stop_at_dynamic_masks_and_hold_out_distinct_features(self):
        from scene_baseline.camera_flow import flow_tracks, rotation_residual_layers

        rgb = self.texture()
        frames = np.stack([cv2.warpAffine(rgb, np.float32([[1, 0, t], [0, 1, 0]]), (160,128))
                           for t in range(12)])
        moving = np.zeros(frames.shape[:3], bool)
        moving[5:, :, 50:110] = True
        train, held = flow_tracks(frames, moving)
        self.assertGreater(len(train), 20)
        self.assertGreater(len(held), 20)
        self.assertTrue({tuple(q[0]) for _, q in train}.isdisjoint(tuple(q[0]) for _, q in held))
        for t, q in train + held:
            later = q[t >= 5, 0]
            self.assertFalse(((later >= 50) & (later < 110)).any())
        seed = (np.repeat(np.eye(3)[None], len(frames), axis=0),
                np.repeat(np.eye(4)[None], len(frames), axis=0))
        deviations, largest = rotation_residual_layers(seed, held)
        self.assertGreater(np.median(deviations[largest]), 4.)
        self.assertLess(np.max(deviations), 6.)

    def test_descriptor_holdout_cannot_train_the_flow_candidate(self):
        from scene_baseline.camera_flow import exclude_shared_features

        frames = np.arange(8)
        points = np.stack([18 + frames, np.full_like(frames, 23)], axis=1)
        training = [(frames, points), (frames, points + [6, 0])]
        held = [(frames[::2], points[::2] + [.5, 0])]
        remaining = exclude_shared_features(training, held)
        self.assertEqual(len(remaining), 1)
        np.testing.assert_array_equal(remaining[0][1], points + [6, 0])

    def test_textureless_or_concentrated_anchors_are_unknown(self):
        x=np.zeros((9,128,160,3),np.float32)
        self.assertIn('insufficient_static_texture',image_stationarity(x,np.ones(x.shape[:3],bool))['issues'])
        x[:,:40,:40]=self.texture()[:40,:40]
        self.assertFalse(image_stationarity(x,np.ones(x.shape[:3],bool))['passed'])


if __name__=='__main__':unittest.main()
