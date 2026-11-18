"""Soft primitive ray coverage and joint depth compositing for visible masks.

Training surrogate only. Acceptance must use the independent hard renderer.
"""
import torch

def soft_hit(o,d,kind,world_scale,temperature=.01):
    eps=1e-7
    if kind=='sphere':
        t=-(o*d).sum(-1)/d.square().sum(-1).clamp_min(eps)
        closest=o+t[...,None]*d
        r=torch.linalg.norm(closest,dim=-1)
        alpha=torch.sigmoid((.5-r)/.025)*torch.sigmoid(t/(world_scale*temperature))
        half=torch.sqrt((.25-r.square()).clamp_min(1e-7)/d.square().sum(-1).clamp_min(eps))
        z=t-half
    elif kind in ('box','plane'):
        safe=torch.where(d.abs()>eps,d,torch.where(d>=0,eps,-eps))
        a=(-.5-o)/safe;b=(.5-o)/safe
        near=torch.minimum(a,b).max(-1).values;far=torch.maximum(a,b).min(-1).values
        alpha=torch.sigmoid((far-near)/(world_scale*temperature))*torch.sigmoid(far/(world_scale*temperature))
        z=near
    else:raise ValueError('Soft joint visibility requires sphere/box/plane adapter')
    return alpha,z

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
