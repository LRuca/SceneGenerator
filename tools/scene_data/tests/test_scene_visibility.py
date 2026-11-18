"""Joint visible evidence must give gradients to a wrong foreground occluder."""
import unittest
import torch
from scene_baseline.joint_visibility_v20 import visible_layers,mask_loss

class VisibleSceneEvidence(unittest.TestCase):
 def test_front_swap_has_restoring_depth_gradient(self):
  target=torch.tensor([[1.,1.,0.,0.]])
  alpha_front=torch.tensor([[.98,.98,.98,.98]])
  alpha_back=torch.tensor([[.98,.98,.98,.98]])
  wrong=torch.tensor([[.99,.99,.99,.99]],requires_grad=True)
  table=torch.ones_like(wrong)
  visible=visible_layers([alpha_front,alpha_back],[wrong,table],1.)
  loss=mask_loss(visible[0],1-target)+mask_loss(visible[1],target)
  loss.backward()
  # On true table pixels the wrong front box should move behind it.
  self.assertTrue((wrong.grad[0,:2]<0).all())
  # On true box pixels it should remain in front.
  self.assertTrue((wrong.grad[0,2:]>0).all())
 def test_unrepresented_pixels_do_not_supervise(self):
  pred=torch.tensor([[.2,.3,.9]],requires_grad=True)
  loss=mask_loss(pred,torch.tensor([[1.,0.,0.]]),valid=torch.tensor([[1.,1.,0.]]));loss.backward()
  self.assertEqual(float(pred.grad[0,2]),0.)
  self.assertLess(float(pred.grad[0,0]),0.)
  self.assertGreater(float(pred.grad[0,1]),0.)
if __name__=='__main__':unittest.main()
