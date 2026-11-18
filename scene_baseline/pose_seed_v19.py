"""Observation-scored coarse knee/waist initialization, no case coordinates.

Shared dimensions and root remain unchanged. Hidden positions are hypotheses;
foreground masks provide permitted projections, not measured hidden landmarks.
"""
import numpy as np
import torch
import torch.nn.functional as F
from .articulated_proxy_v15 import human_transforms

@torch.no_grad()
def seed_pose(nodes,K,w2c,H,W,uu,vv):
    reports=[]
    for node in nodes:
        state=node['state']
        if state.mode!='two_hinge_human' or not state.angle_delta.requires_grad:continue
        head=next((p for p in node['parts'] if p['source']['id']=='head' and 'allowed_sdf' in p),None)
        if head is None:continue
        n=state.n;device=K.device
        candidates=torch.cartesian_prod(torch.linspace(0,1.5,7,device=device),torch.linspace(-1.5,1.5,13,device=device))
        candidates=torch.cat([candidates,state.initial_angles[:1]],0);q=len(candidates)
        mats=human_transforms(state.height,candidates)[0][:,-1]
        local=torch.einsum('qij,pj->qpi',mats[:,:3,:3],head['samples'])+mats[:,None,:3,3]
        R=node['base'].expand(n,-1,-1);C=node['center'].expand(n,-1)
        world=torch.einsum('nij,qpj->nqpi',R,local)+C[:,None,None,:]
        cam=torch.einsum('nij,nqpj->nqpi',w2c[:,:3,:3],world)+w2c[:,None,None,:3,3]
        proj=torch.einsum('nij,nqpj->nqpi',K,cam);uv=proj[...,:2]/cam[...,2:].clamp_min(1e-5)
        grid=torch.stack([2*(uv[...,0]+.5)/W-1,2*(uv[...,1]+.5)/H-1],-1)
        outside=F.grid_sample(head['allowed_sdf'],grid,align_corners=False,padding_mode='border')[:,0].mean(-1)/max(head['allowed_sdf'].shape[-2:])
        scores=outside*head['allowed_available']
        target=torch.as_tensor(np.column_stack([uu.ravel(),vv.ravel()]),device=device,dtype=torch.float32)/max(H,W)
        cm=head['observation_mask']
        for t in range(n):
            visible=target[cm[t]>0]
            if len(visible):scores[t]+=torch.cdist(visible[None],uv[t]/max(H,W)).min(-1).values.mean(-1)
        scores+=.002*(candidates[None]-state.initial_angles[:,None]).square().sum(-1)
        scores+=((cam[...,2]<=0).float().mean(-1)+torch.relu(grid.abs()-1).mean((-1,-2)))
        # Temporal discrete optimization avoids arbitrary framewise pose flips.
        transition=.005*torch.cdist(candidates,candidates).square()
        costs=scores[0];back=[]
        for t in range(1,n):
            best,idx=(costs[:,None]+transition).min(0);back.append(idx);costs=scores[t]+best
        path=[int(costs.argmin())]
        for idx in reversed(back):path.append(int(idx[path[-1]]))
        path=list(reversed(path));selected=candidates[path]
        state.angle_delta.copy_(selected-state.initial_angles)
        reports.append({'entity':node['entity']['id'],'candidate_count':q,'method':'fixed-scale head projection against visible component plus declared foreground; temporal knee/waist candidate search','angles':selected.cpu().tolist(),'hidden_pose_is_inferred':True})
    return reports
