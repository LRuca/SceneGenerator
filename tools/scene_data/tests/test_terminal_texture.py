import sys,unittest,json
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_terminal_texture import terminal_texture
from make_phase_variant import phase_instruction
from source_motion import terminal_phase_comparison


class TextureTests(unittest.TestCase):
    def scene(self,camera=False,move=False,silhouette=False):
        rng=np.random.default_rng(841);n=20;h=w=256
        background=rng.integers(40,160,(h,w,3),dtype=np.uint8)
        texture=rng.integers(60,245,(64,80,3),dtype=np.uint8)
        rgb=[];masks=[];statics=[]
        for t in range(n):
            tail=max(0,t-16);shift=tail*2 if move else 0;cam=tail*2 if camera else 0
            frame=background.copy();mask=np.zeros((h,w),bool)
            frame[100:164,80+shift:160+shift]=texture;mask[100:164,80+shift:160+shift]=True
            if silhouette and tail:mask[100:164,80-tail:80]=True
            frame=cv2.warpAffine(frame,np.float32([[1,0,cam],[0,1,0]]),(w,h))
            mask=cv2.warpAffine(mask.astype('uint8'),np.float32([[1,0,cam],[0,1,0]]),(w,h))>0
            static=np.ones((h,w),bool);static[80:190,50:210]=False
            rgb.append(frame);masks.append(mask);statics.append(static)
        return np.array(rgb),np.array(masks),np.array(statics)

    def test_real_object_motion_survives_background_compensation(self):
        r=terminal_texture(*self.scene(move=True));self.assertTrue(r['sufficient'])
        json.dumps(r)
        self.assertGreater(r['compensated_extent_image_fraction'],.02)
        self.assertLess(r['background_extent_px'],.1)

    def test_camera_translation_is_compensated(self):
        r=terminal_texture(*self.scene(camera=True));self.assertTrue(r['sufficient'])
        self.assertGreater(r['background_extent_px'],5.)
        self.assertLess(r['compensated_extent_image_fraction'],.002)

    def test_silhouette_change_does_not_move_interior(self):
        r=terminal_texture(*self.scene(silhouette=True));self.assertTrue(r['sufficient'])
        self.assertLess(r['compensated_extent_image_fraction'],.001)

    def test_textureless_is_unknown(self):
        rgb,mask,static=self.scene();rgb[:]=128
        self.assertFalse(terminal_texture(rgb,mask,static)['sufficient'])

    def test_phase_instruction_requires_evidence(self):
        with self.assertRaises(ValueError):phase_instruction([{'terminal_hold':{'passed':False}}])
        self.assertIn('then stops',phase_instruction([{'label':'moving object','terminal_hold':{'passed':True}}]))

    def test_phase_comparison_preserves_output_failure_and_unknown(self):
        _,source,_=self.scene();_,output,_=self.scene(move=True)
        report=terminal_phase_comparison(source,output)
        self.assertTrue(report['source']['passed']);self.assertFalse(report['passed'])
        self.assertIn('output_missing_terminal_root_hold',report['issues'])
        self.assertEqual(terminal_phase_comparison(source)['status'],'insufficient_output_evidence')
        self.assertFalse(terminal_phase_comparison(output,source)['passed'])


if __name__=='__main__':unittest.main()
