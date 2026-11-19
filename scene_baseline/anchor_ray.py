"""Preserve an explicitly declared proxy anchor's initial image-center prior.

Depth can change along the camera ray. This is a hypothesis constraint, never a
claim that the initial center or hidden source geometry is measured ground truth.
"""
import numpy as np
import torch


def prepare(entity,poses,c2w,device,optimize_parts=False):
    spec=entity.get('fit_constraints',{})
    if spec.get('root_translation_mode')!='anchor_ray':return None
    if entity['motion']=='static':raise ValueError('Anchor-ray translation requires a per-frame dynamic root')
    if optimize_parts or not all(spec.get(key) for key in ['lock_shape','lock_yaw','lock_joint']):
        raise ValueError('Anchor ray requires frozen shape, orientation and local joints')
    name=spec.get('anchor_part')
    if name not in [p['id'] for p in entity['parts']]:raise ValueError('Explicit existing anchor_part required')
    poses=np.asarray(poses);c2w=np.asarray(c2w);n=len(c2w)
    if poses.shape!=(n,4,4):raise ValueError('Anchor ray needs one root per camera frame')
    if entity['motion']=='deformable':
        state=entity['deformation'];local=np.asarray(state['part_to_entity'])[:,state['part_ids'].index(name),:3,3]
    else:
        part=next(p for p in entity['parts'] if p['id']==name)
        local=np.tile(np.asarray(part['canonical_to_entity'])[:3,3],(n,1))
    anchor=np.einsum('nij,nj->ni',poses[:,:3,:3],local)+poses[:,:3,3]
    ray=anchor-c2w[:,:3,3];distance=np.linalg.norm(ray,axis=1,keepdims=True)
    camera=np.einsum('nij,nj->ni',np.swapaxes(c2w[:,:3,:3],1,2),ray)
    if not np.isfinite(ray).all() or (distance<=0).any() or (camera[:,2]<=0).any():
        raise ValueError('Anchor must lie in front of every camera')
    f=lambda value:torch.as_tensor(value,dtype=torch.float32,device=device)
    return dict(direction=f(ray/distance),distance=f(distance),part=name,
                scope='Initial proxy anchor projection prior preserved; depth remains adjustable; source center correctness is unproven')


def project(center,initial,contract):
    direction=contract['direction'];distance=contract['distance']
    displacement=((center-initial)*direction).sum(-1,keepdim=True)
    # Never allow optimization to cross the camera origin along this ray.
    displacement=torch.maximum(displacement,-distance*(1-1e-3))
    return initial+displacement*direction
