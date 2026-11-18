import unittest
from unittest.mock import patch
import numpy as np
from source_motion import lateral_motion_contract,observed_root_candidate

def masks(xs,size=10):
 q=np.zeros((len(xs),64,100),bool)
 for t,x in enumerate(xs):q[t,25:25+size,int(x):int(x)+size]=True
 return q
class RootMotionTests(unittest.TestCase):
 def test_observed_candidate_preserves_failed_original_task(self):
  recipe={'observations':[{'id':'boat','label':'fishing boat'},{'id':'pier','label':'wooden pier'}],'appearance':[{'entity':'boat','role':'appearance_only'},{'entity':'pier','role':'appearance_only'}],'root_motion_checks':[{'entity':'boat'},{'entity':'pier','expected':'stationary'}],'expected_action':'left_to_right','scene_plan':{'relations':[]}}
  def checks(trial,*args):return [{'passed':trial['expected_action']=='right_to_left'},{'passed':True}]
  with patch('source_motion.observed_root_checks',side_effect=checks),patch('source_motion.observed_terminal_phases',return_value={'boat':{'passed':True}}):label=observed_root_candidate(recipe,None,None)
  self.assertEqual(recipe['expected_action'],'left_to_right')
  self.assertEqual(label['action'],'right_to_left')
  self.assertFalse(label['source_prompt_fidelity']);self.assertFalse(label['training_accepted'])
  self.assertNotIn('away from',label['prompt'])
  self.assertIn('holds its final position',label['prompt'])
  with patch('source_motion.observed_root_checks',side_effect=checks),patch('source_motion.observed_terminal_phases',return_value={'boat':{'passed':False}}):continuous=observed_root_candidate(recipe,None,None)
  self.assertNotIn('holds its final position',continuous['prompt'])
  with patch('source_motion.observed_root_checks',return_value=[{'passed':True}]):self.assertIsNone(observed_root_candidate(recipe,None,None))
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
