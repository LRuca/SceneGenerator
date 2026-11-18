"""Whole-scene failures cannot be locked into a calibration proposal."""
import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
# Import runtime dependencies only in the deployed test environment.
from calibrate_root import CalibrationRejected,require_calibration_quality
class CalibrationGate(unittest.TestCase):
 def test_no_issues(self):require_calibration_quality({'issues':[]})
 def test_each_geometry_failure_blocks(self):
  for issue in ['visible_iou_regressed','observed_foreground_occluded','insufficient_observed_occupancy']:
   with self.assertRaises(CalibrationRejected):require_calibration_quality({'issues':[{'issue':issue}]})
if __name__=='__main__':unittest.main()
