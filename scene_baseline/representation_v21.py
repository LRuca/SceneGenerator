"""Differentiable primitive state shared by fitting and serialized rendering.

Adapters are representation-specific, never keyed by entity or case name.
Unknown articulated schemas fail closed. Legacy articulation is migrated with
an exact reconstruction check before any optimization is permitted.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .articulated_proxy_v15 import human_transforms, SCHEMA


def rotation(axis, angle):
    axis=axis/torch.linalg.norm(axis)
    x,y,z=axis.unbind();zero=x*0
    skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero]).reshape(3,3)
    eye=torch.eye(3,device=axis.device,dtype=axis.dtype)
    return eye+torch.sin(angle)[...,None,None]*skew+(1-torch.cos(angle))[...,None,None]*(skew@skew)


class PrimitiveState(torch.nn.Module):
    def __init__(self, entity, n, device='cpu', optimize=True, optimize_parts=False):
        super().__init__();self.entity=entity;self.n=n;self.mode='rigid'
        f=lambda v:torch.as_tensor(np.asarray(v),dtype=torch.float32,device=device)
        self.f=f
        if entity['motion']=='deformable':
            d=entity['deformation']
            if d.get('schema')!=SCHEMA:raise ValueError('Unsupported articulated schema; explicit adapter required: '+str(d.get('schema')))
            target=np.asarray(d['part_to_entity']);angles=np.asarray(d['joint_angles'])
            self.register_buffer('initial_angles',f(angles))
            self.angle_delta=torch.nn.Parameter(torch.zeros_like(f(angles)),requires_grad=optimize and not entity.get("fit_constraints",{}).get("lock_joint",False))
            if d.get('joint_names')==['knee','waist']:
                self.mode='two_hinge_human';self.register_buffer('height',f(d['body_height']))
                self.bounds=f([[-.15,1.65],[-1.65,1.65]])
            elif len(d.get('joint_names',[]))==1:
                self.mode='revolute_assembly'
                sizes=np.linalg.norm(target[:,:,:3,:3],axis=2)
                if not np.allclose(sizes,sizes[0],atol=1e-6):raise ValueError('Revolute adapter needs shared rigid part dimensions')
                self.register_buffer('rest',f(target[0]))
                moving=[];axes=[];pivots=[]
                for j in range(target.shape[1]):
                    rel=target[:,j]@np.linalg.inv(target[0,j]);rv=Rotation.from_matrix(rel[:,:3,:3]).as_rotvec()
                    k=int(np.argmax(np.abs(angles[:,0]-angles[0,0])))
                    if np.linalg.norm(rv[k])<1e-6:
                        if not np.allclose(target[:,j],target[0,j],atol=1e-6):raise ValueError('Non-revolute local translation')
                        continue
                    da=angles[k,0]-angles[0,0]
                    if abs(da)<1e-5:raise ValueError('Insufficient joint motion')
                    axis=rv[k]/da;axis/=np.linalg.norm(axis)
                    pivot=np.linalg.lstsq((np.eye(3)-rel[:,:3,:3]).reshape(-1,3),rel[:,:3,3].reshape(-1),rcond=None)[0]
                    moving.append(j);axes.append(axis);pivots.append(pivot)
                if not moving:raise ValueError('No observable revolute part; supply explicit joint definition')
                self.moving=moving;self.register_buffer('axes',f(axes));self.register_buffer('pivots',f(pivots))
                self.bounds=f([[-.05,np.pi]])
                self.lid_loglength=torch.nn.Parameter(torch.zeros(len(moving),device=device),requires_grad=optimize and not entity.get("fit_constraints",{}).get("lock_shape",False))
            else:raise ValueError('Unsupported joint graph; explicit adapter required')
            with torch.no_grad():err=float(torch.max(torch.abs(self.local()-f(target))))
            if err>2e-5:raise ValueError('Adapter changes source articulated state: '+str(err))
            self.migration_max_error=err
        else:
            self.register_buffer('rest',f([p['canonical_to_entity'] for p in entity['parts']]))
            self.part_logscale=torch.nn.Parameter(torch.zeros((len(entity['parts']),3),device=device),requires_grad=optimize and optimize_parts)
            self.part_offset=torch.nn.Parameter(torch.zeros((len(entity['parts']),3),device=device),requires_grad=optimize and optimize_parts)
            self.migration_max_error=0.

    def angles(self):
        return self.initial_angles+self.angle_delta

    def local(self):
        if self.mode=='two_hinge_human':return human_transforms(self.height,self.angles())[0]
        if self.mode=='revolute_assembly':
            result=self.rest[None].expand(self.n,-1,-1,-1).clone()
            for k,j in enumerate(self.moving):
                R=rotation(self.axes[k],self.angles()[:,0]-self.initial_angles[0,0]);pivot=self.pivots[k]
                M=torch.eye(4,device=R.device).expand(self.n,4,4).clone();M[:,:3,:3]=R;M[:,:3,3]=pivot-(R@pivot[:,None]).squeeze(-1)
                rest=self.rest[j].clone()
                # Extend a rotating slab along its hinge-to-free-edge direction.
                # Both center and length change together, preserving the pivot.
                axis_lengths=torch.linalg.norm(self.rest[j,:3,:3],dim=0)
                alignment=torch.abs((self.rest[j,:3,:3]/axis_lengths[None]) .T@self.axes[k])
                candidates=torch.where(alignment<.5,axis_lengths,torch.zeros_like(axis_lengths))
                direction=int(torch.argmax(candidates));factor=torch.exp(self.lid_loglength[k])
                vec=self.rest[j,:3,direction];unit=vec/axis_lengths[direction]
                signed_offset=(self.rest[j,:3,3]-pivot)@unit
                rest[:3,direction]=vec*factor
                rest[:3,3]=self.rest[j,:3,3]+unit*signed_offset*(factor-1)
                result[:,j]=M@rest
            return result
        result=self.rest.clone();result[:,:3,:3]=self.rest[:,:3,:3]*torch.exp(self.part_logscale)[:,None,:]
        extent=torch.linalg.norm(self.rest[:,:3,:3],dim=1).mean(-1)
        result[:,:3,3]=self.rest[:,:3,3]+self.part_offset*extent[:,None]
        return result[None].expand(self.n,-1,-1,-1)

    def regularization(self):
        if self.mode=='rigid':return .02*self.part_logscale.square().mean()+.1*self.part_offset.square().mean()
        return .01*self.angle_delta.square().mean()+.02*torch.diff(self.angle_delta,n=2,dim=0).square().mean()+(.02*self.lid_loglength.square().mean() if self.mode=='revolute_assembly' else 0)

    def constrain(self):
        with torch.no_grad():
            if self.mode=='rigid':self.part_logscale.clamp_(-.5,.5);self.part_offset.clamp_(-.4,.4)
            else:
                bounded=torch.maximum(torch.minimum(self.angles(),self.bounds[:,1]),self.bounds[:,0])
                self.angle_delta.copy_(bounded-self.initial_angles)
                if self.mode=='revolute_assembly':self.lid_loglength.clamp_(-.7,.7)

    def export(self, entity, uniform_scale):
        local=self.local().detach().cpu().numpy().copy();local[:,:,:3,:]*=float(uniform_scale)
        for j,p in enumerate(entity['parts']):p['canonical_to_entity']=local[0,j].tolist()
        if self.mode!='rigid':
            entity['deformation']['part_to_entity']=local.tolist()
            entity['deformation']['joint_angles']=self.angles().detach().cpu().tolist()
            if self.mode=='two_hinge_human':entity['deformation']['body_height']=float(self.height)*float(uniform_scale)
            entity['deformation']['state_source']=['generic_joint_scene_fit_v16']*self.n
