"""Soft primitive ray coverage and joint depth compositing for visible masks.

Training surrogate only. Acceptance must use the independent hard renderer.
"""
import torch

def soft_hit(o,d,kind,world_scale,temperature=.01,return_hit=False):
    eps=1e-7
    if kind=='sphere':
        t=-(o*d).sum(-1)/d.square().sum(-1).clamp_min(eps)
        closest=o+t[...,None]*d
        r=torch.linalg.norm(closest,dim=-1)
        alpha=torch.sigmoid((.5-r)/.025)*torch.sigmoid(t/(world_scale*temperature))
        half=torch.sqrt((.25-r.square()).clamp_min(1e-7)/d.square().sum(-1).clamp_min(eps))
        z=t-half
        hit=(r<=.5)&(t+half>0)
    elif kind in ('box','plane'):
        safe=torch.where(d.abs()>eps,d,torch.where(d>=0,eps,-eps))
        a=(-.5-o)/safe;b=(.5-o)/safe
        near=torch.minimum(a,b).max(-1).values;far=torch.maximum(a,b).min(-1).values
        alpha=torch.sigmoid((far-near)/(world_scale*temperature))*torch.sigmoid(far/(world_scale*temperature))
        z=near
        hit=(far>=near)&(far>0)
    elif kind=='cylinder':
        # Finite unit cylinder around Y. Intersect radial and cap intervals;
        # parallel axial rays retain cap hits instead of dividing by zero.
        radial_d=d[..., [0,2]];radial_o=o[..., [0,2]]
        qa=radial_d.square().sum(-1)
        middle=-(radial_o*radial_d).sum(-1)/qa.clamp_min(eps)
        closest=radial_o+middle[...,None]*radial_d
        radius=torch.linalg.norm(closest,dim=-1)
        half=torch.sqrt((.25-radius.square()).clamp_min(eps)/qa.clamp_min(eps))
        parallel=qa<eps
        radial_near=torch.where(parallel,torch.full_like(middle,-1e4),middle-half)
        radial_far=torch.where(parallel,torch.full_like(middle,1e4),middle+half)
        safe_y=torch.where(d[...,1].abs()>eps,d[...,1],torch.where(d[...,1]>=0,eps,-eps))
        cap_a=(-.5-o[...,1])/safe_y;cap_b=(.5-o[...,1])/safe_y
        near=torch.maximum(radial_near,torch.minimum(cap_a,cap_b))
        far=torch.minimum(radial_far,torch.maximum(cap_a,cap_b))
        alpha=torch.sigmoid((.5-radius)/.025)*torch.sigmoid((far-near)/(world_scale*temperature))*torch.sigmoid(far/(world_scale*temperature))
        z=near
        hit=(far>=near)&(far>0)&(radius<=.5)
    else:raise ValueError('Soft joint visibility requires sphere/box/plane/cylinder adapter')
    return (alpha,z,hit) if return_hit else (alpha,z)

def visible_layers(alphas,depths,world_scale):
    # A part is visible only if every nearer part transmits its ray.
    aa=torch.stack(alphas);zz=torch.stack(depths);out=[]
    for i in range(len(aa)):
        trans=torch.ones_like(aa[i])
        for j in range(len(aa)):
            if i!=j:
                front=torch.sigmoid((zz[i]-zz[j])/(world_scale*.005))
                trans=trans*(1-aa[j]*front)
        out.append(aa[i]*trans)
    return out

def mask_loss(pred,target,valid=None):
    # Each frame matters equally, including almost/fully occluded frames.
    if valid is not None:pred=pred*valid;target=target*valid
    union=pred.sum(-1)+target.sum(-1)
    dice=1-(2*(pred*target).sum(-1)+1)/(union+1)
    return dice.mean()
