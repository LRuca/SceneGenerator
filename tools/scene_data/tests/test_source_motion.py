import unittest
import numpy as np
from source_motion import lateral_motion_contract

def masks(xs,size=10):
 q=np.zeros((len(xs),64,100),bool)
 for t,x in enumerate(xs):q[t,25:25+size,int(x):int(x)+size]=True
 return q
class RootMotionTests(unittest.TestCase):
 def test_stationary_background_has_its_own_evidence(self):
  self.assertTrue(lateral_motion_contract(masks([30]*49),'stationary')['passed'])
  self.assertFalse(lateral_motion_contract(masks(np.linspace(10,65,49)),'stationary')['passed'])
  self.assertTrue(lateral_motion_contract(masks([0]*49),'stationary')['passed'])
 def test_correct_direction(self):
  q=masks(np.linspace(10,65,49))
  self.assertTrue(lateral_motion_contract(q,'left_to_right')['passed'])
  self.assertFalse(lateral_motion_contract(q,'right_to_left')['passed'])
 def test_static_reversal_and_crop_rejected(self):
  self.assertFalse(lateral_motion_contract(masks([20]*49),'left_to_right')['passed'])
  self.assertFalse(lateral_motion_contract(masks(np.r_[np.linspace(5,65,25),np.linspace(65,30,24)]),'left_to_right')['passed'])
  self.assertFalse(lateral_motion_contract(masks([0]*49),'left_to_right')['passed'])
 def test_sparse_visibility_cannot_fake_motion(self):
  q=masks(np.linspace(10,65,49));q[5:44]=False
  self.assertIn('insufficient_full_object_motion_evidence',lateral_motion_contract(q,'left_to_right')['issues'])
if __name__=='__main__':unittest.main()
