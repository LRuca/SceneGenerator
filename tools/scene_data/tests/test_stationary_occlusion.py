import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from source_motion import lateral_motion_contract


class StationaryOcclusionTests(unittest.TestCase):
    def test_changing_occlusion_is_not_support_motion(self):
        table=np.zeros((20,100,100),bool);table[:,20:90,5:95]=True
        car=np.zeros_like(table)
        for t,x in enumerate(np.linspace(5,65,20).astype(int)):car[t,40:90,x:x+30]=True
        visible=table&~car
        self.assertFalse(lateral_motion_contract(visible,'stationary')['passed'])
        result=lateral_motion_contract(visible,'stationary',occluders=car)
        self.assertTrue(result['passed']);self.assertLess(result['max_center_drift'],1e-8)

    def test_actual_translation_still_rejects(self):
        masks=np.zeros((20,100,100),bool);occluder=np.zeros_like(masks);occluder[:,2:5,2:5]=True
        for t,x in enumerate(np.linspace(5,45,20).astype(int)):masks[t,30:70,x:x+30]=True
        self.assertFalse(lateral_motion_contract(masks,'stationary',occluders=occluder)['passed'])

    def test_little_residual_evidence_is_unknown(self):
        masks=np.ones((20,100,100),bool);occluder=masks.copy();occluder[:,:,0:5]=False
        result=lateral_motion_contract(masks,'stationary',occluders=occluder)
        self.assertEqual(result['issues'],['insufficient_stationary_anchor_evidence'])
        with self.assertRaises(ValueError):lateral_motion_contract(masks,'left_to_right',occluders=occluder)


if __name__=='__main__':unittest.main()
