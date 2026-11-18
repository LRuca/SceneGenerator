import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quality import timing_contract


class TimingTests(unittest.TestCase):
    def test_frame_endpoint_convention_is_allowed(self):
        self.assertTrue(timing_contract(4.,97,24.)['passed'])
        self.assertTrue(timing_contract(4.,48,12.)['passed'])

    def test_normalizing_progress_cannot_hide_short_output(self):
        result=timing_contract(4.,89,24.)
        self.assertFalse(result['passed']);self.assertEqual(result['issues'],['output_duration_mismatch'])
        for fps in [0,float('nan')]:
            with self.assertRaises(ValueError):timing_contract(4.,96,fps)


if __name__=='__main__':unittest.main()
