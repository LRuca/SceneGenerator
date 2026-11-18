import unittest
import numpy as np
from mask_coordinates import map_native_masks
class MappingTests(unittest.TestCase):
 def test_half_pixel_resize(self):
  q=np.zeros((1,2,4,6),bool);q[:,:,1:3,2:4]=True
  A=np.tile([[2,0,.5],[0,2,.5],[0,0,1]],(2,1,1))
  out=map_native_masks(q,(8,12),A)
  np.testing.assert_array_equal(out,np.repeat(np.repeat(q,2,2),2,3))
 def test_unknown_crop_is_rejected(self):
  q=np.zeros((1,2,4,6),bool);A=np.tile(np.eye(3),(2,1,1));A[:,0,2]=2
  with self.assertRaises(ValueError):map_native_masks(q,(4,6),A)
 def test_no_candidates_keeps_geometry_shape(self):
  out=map_native_masks(np.zeros((0,2,4,6),bool),(4,6),np.tile(np.eye(3),(2,1,1)))
  self.assertEqual(out.shape,(0,2,4,6))
if __name__=='__main__':unittest.main()
