"""Contact uses actual transformed slab top, with tilt and articulating boxes."""
import copy,unittest
import numpy as np
import torch
from scene_baseline.support_contact import contact_constraints,project_translation,SupportConstraintError

def matrix(center,size):
 t=np.eye(4);t[:3,:3]=np.diag(size);t[:3,3]=center;return t.tolist()

def fixture():
 angle=.47;c,s=np.cos(angle),np.sin(angle);rot=np.array([[1,0,0],[0,c,-s],[0,s,c]])
 pose=np.eye(4);pose[:3,:3]=rot;pose[:3,3]=[.2,-.3,2.]
 slab={'id':'plane','kind':'box','canonical_to_entity':matrix([0,-.05,0],[2,.1,3])}
 base={'id':'base','kind':'box','canonical_to_entity':matrix([0,0,0],[.4,.2,.4])}
 lid={'id':'lid','kind':'box','canonical_to_entity':matrix([0,.12,0],[.4,.02,.4])}
 childpose=pose.copy();childpose[:3,3]+=[.2,.6,0]
 child={'id':'object','parts':[base,lid],'entity_to_world':[childpose.tolist()]*3,'fit_constraints':{'lock_shape':True,'lock_joint':True,'lock_yaw':True},'deformation':{'part_to_entity':[copy.deepcopy([base['canonical_to_entity'],lid['canonical_to_entity']]) for _ in range(3)]}}
 parent={'id':'support','parts':[slab],'entity_to_world':[pose.tolist()],'initialization':{'representation':'horizontal_surface'}}
 return {'ground_normal':rot[:,1].tolist(),'entities':[child,parent],'relations':[{'subject':'object','object':'support','relation':'supported_by'}]}

class ContactTests(unittest.TestCase):
 def test_tilted_support_top_and_bottom(self):
  scene=fixture();r=contact_constraints(scene,{'object'})['object'];up=np.array(r['normal'])
  parent=np.array(scene['entities'][1]['entity_to_world'])[0]
  self.assertAlmostEqual(r['support_plane_height'],parent[:3,3]@up)
  self.assertAlmostEqual(r['local_bottom_height'],-.1)
  p=np.array([.9,.5,1.3]);q=project_translation(p,up,r['root_height'])
  self.assertAlmostEqual(q@up-.1,r['support_plane_height'])
  np.testing.assert_allclose(q-p,np.dot(q-p,up)*up,atol=1e-12)
 def test_tangent_gradients_and_zero_normal_freedom(self):
  scene=fixture();r=contact_constraints(scene,{'object'})['object'];up=torch.tensor(r['normal'],dtype=torch.double)
  p=torch.tensor([[.2,.4,.7]],dtype=torch.double,requires_grad=True)
  J=torch.autograd.functional.jacobian(lambda x:project_translation(x,up,r['root_height']),p).reshape(3,3)
  torch.testing.assert_close(J,torch.eye(3,dtype=torch.double)-up[:,None]*up[None,:])
 def test_coupled_parent_can_only_have_normal_freedom(self):
  scene=fixture();scene['entities'][1]['fit_constraints']={'lock_shape':True,'lock_yaw':True,'root_translation_mode':'support_normal'}
  r=contact_constraints(scene,{'object'},optimized={'object','support'})['object']
  up=np.array(r['normal']);parent_delta=.027*up
  child=project_translation(np.array([[.3,.6,1.]]),up,r['root_height']+parent_delta@up)
  self.assertAlmostEqual(float((child@up).item())-.1,r['support_plane_height']+.027)
 def test_reject_unsupported_hypotheses(self):
  for mode in ('moving','changing_contact','unlocked','missing_relation','parent_selected','bad_normal'):
   scene=fixture();selected={'object'}
   if mode=='moving':scene['entities'][0]['entity_to_world'][1]=matrix([2,3,4],[1,1,1])
   if mode=='changing_contact':scene['entities'][0]['deformation']['part_to_entity']=copy.deepcopy(scene['entities'][0]['deformation']['part_to_entity']);scene['entities'][0]['deformation']['part_to_entity'][1][0][1][3]-=.2
   if mode=='unlocked':scene['entities'][0]['fit_constraints']['lock_shape']=False
   if mode=='missing_relation':scene['relations']=[]
   if mode=='parent_selected':selected.add('support')
   if mode=='bad_normal':scene['ground_normal']=[0,2,0]
   with self.subTest(mode=mode),self.assertRaises(SupportConstraintError):contact_constraints(scene,selected)
if __name__=='__main__':unittest.main()
