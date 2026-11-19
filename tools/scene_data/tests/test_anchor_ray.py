import copy
import unittest
import numpy as np
import torch
from scene_baseline.anchor_ray import prepare,project


def fixture():
    n=3;poses=np.tile(np.eye(4),(n,1,1));poses[:,:3,3]=[[.2,-.6,3.],[.4,-.5,4.],[-.3,-.2,3.5]]
    local=np.eye(4);local[:3,3]=[.1,.8,.2]
    camera=np.tile(np.eye(4),(n,1,1));camera[:,0,3]=[-.2,0,.1]
    entity=dict(id='proxy',motion='rigid',parts=[dict(id='tip',canonical_to_entity=local.tolist())],
                fit_constraints=dict(root_translation_mode='anchor_ray',anchor_part='tip',lock_shape=True,lock_joint=True,lock_yaw=True))
    return entity,poses,camera,local[:3,3]


class AnchorRayTests(unittest.TestCase):
    def test_child_anchor_image_position_is_preserved_while_depth_changes(self):
        entity,poses,camera,offset=fixture();contract=prepare(entity,poses,camera,'cpu')
        initial=torch.tensor(poses[:,:3,3],dtype=torch.float32)
        proposed=(initial+torch.tensor([[.7,1.,-.4],[1.,-.2,.8],[.5,.9,-.3]])).requires_grad_()
        fitted=project(proposed,initial,contract)
        def uv(root):
            q=root+torch.tensor(offset,dtype=root.dtype)-torch.tensor(camera[:,:3,3],dtype=root.dtype)
            return q[:,:2]/q[:,2:]
        torch.testing.assert_close(uv(fitted),uv(initial),atol=1e-6,rtol=0)
        self.assertGreater(float((fitted[:,2]-initial[:,2]).abs().max()),.1)
        fitted.square().sum().backward();direction=contract['direction']
        transverse=proposed.grad-(proposed.grad*direction).sum(-1,keepdim=True)*direction
        self.assertLess(float(transverse.abs().max()),1e-5)

    def test_free_local_shape_joint_or_orientation_cannot_silently_move_anchor(self):
        entity,poses,camera,_=fixture()
        for key in ['lock_shape','lock_joint','lock_yaw']:
            changed=copy.deepcopy(entity);changed['fit_constraints'][key]=False
            with self.assertRaisesRegex(ValueError,'frozen'):prepare(changed,poses,camera,'cpu')
        with self.assertRaises(ValueError):prepare(entity,poses,camera,'cpu',True)

    def test_camera_crossing_is_prevented(self):
        entity,poses,camera,offset=fixture();contract=prepare(entity,poses,camera,'cpu')
        initial=torch.tensor(poses[:,:3,3],dtype=torch.float32)
        fitted=project(initial-100*contract['direction'],initial,contract)
        camera_anchor=fitted+torch.tensor(offset,dtype=torch.float32)-torch.tensor(camera[:,:3,3],dtype=torch.float32)
        self.assertTrue(bool((camera_anchor[:,2]>0).all()))


if __name__=='__main__':unittest.main()
