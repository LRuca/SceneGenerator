import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from source_motion import terminal_root_hold_contract
from source_prompt import compile_rigid_move_hold


class ScheduleTests(unittest.TestCase):
    def masks(self,positions):
        q=np.zeros((len(positions),80,240),bool)
        for t,x in enumerate(positions):q[t,30:50,int(x):int(x)+20]=True
        return q

    def test_hold_distinguished_from_continuous_slow_motion(self):
        hold=self.masks(list(np.linspace(20,160,30))+[160]*19)
        continuous=self.masks(np.linspace(20,160,49))
        self.assertTrue(terminal_root_hold_contract(hold)['passed'])
        self.assertFalse(terminal_root_hold_contract(continuous)['passed'])
        hold[-8:]=False
        self.assertEqual(terminal_root_hold_contract(hold)['issues'],['insufficient_terminal_hold_evidence'])

    def test_compiler_is_semantic_and_bidirectional(self):
        d=json.loads((Path(__file__).resolve().parents[1]/'recipes/batch_040/toy_car_desk_c.json').read_text())
        d['motion_schedule']='move_then_hold';d['root_motion_checks'][0]['terminal_hold']=True
        right=compile_rigid_move_hold(d);self.assertIn('already visible left of center',right)
        d['expected_action']='right_to_left'
        left=compile_rigid_move_hold(d);self.assertIn('already visible right of center',left)
        d['observations'][0]['label']='green delivery robot'
        self.assertIn('green delivery robot',compile_rigid_move_hold(d))
        d['root_motion_checks'][0]['terminal_hold']=False
        with self.assertRaises(ValueError):compile_rigid_move_hold(d)


if __name__=='__main__':unittest.main()
