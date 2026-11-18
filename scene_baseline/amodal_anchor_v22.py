"""Shared-scale anchor estimation under explicit foreground occlusion.

A spherical semantic anchor is one shape adapter (e.g. head, wheel). Body
proportions belong to a separate semantic prior. This module never interprets
visible point-cloud centroid as complete-object center.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.ndimage import binary_dilation
from PIL import Image


def estimate_spherical_anchor(mask,a,occluder=None,minimum_frames=3, diameter_axis='isotropic'):
    n,H,W=mask.shape
    occluder=np.zeros_like(mask) if occluder is None else occluder
    rows=[]
    for t in range(n):
        yy,xx=np.nonzero(mask[t])
        if len(xx)<12:continue
        x0,x1=np.quantile(xx,[.02,.98]);y0,y1=np.quantile(yy,[.02,.98])
        z=float(np.median(a['depth'][t][mask[t]]))
        dx=x1-x0+1;dy=y1-y0+1
        boundary=bool(x0<2 or y0<2 or x1>W-3 or y1>H-3)
        touching=float((binary_dilation(mask[t],iterations=2)&occluder[t]).sum()/max(len(xx),1))
        rows.append(dict(t=t,z=z,uv=np.array([(x0+x1)/2,(y0+y1)/2]),diameter=(dx/a['K'][t,0,0] if diameter_axis=='horizontal' else np.sqrt(dx*dy/(a['K'][t,0,0]*a['K'][t,1,1])))*z,area=len(xx)*z*z/(a['K'][t,0,0]*a['K'][t,1,1]),border=boundary,touching=touching))
    if len(rows)<minimum_frames:raise ValueError('Amodal scale unobservable: insufficient anchor frames')
    # Reject obvious crop/foreground contact; choose maximal reliable projected
    # area corrected for depth. These are candidates, not certified full visibility.
    candidates=[r for r in rows if not r['border'] and r['touching']<.04]
    if len(candidates)<minimum_frames:raise ValueError('Amodal scale unresolved: no sufficiently unoccluded anchor frames; need additional anchor/shape hypothesis')
    threshold=np.quantile([r['area'] for r in candidates],.65)
    trusted=[r for r in candidates if r['area']>=threshold]
    diameter=float(np.median([r['diameter'] for r in trusted]));radius=diameter/2
    keys=[r['t'] for r in trusted];depth=np.interp(np.arange(n),keys,[r['z']+radius for r in trusted])
    centers=np.column_stack([np.interp(np.arange(n),keys,[r['uv'][k] for r in trusted]) for k in range(2)])
    w=128;h=round(w*H/W);yy,xx=np.mgrid[:h,:w];evidence=[]
    for t in range(n):
        target=np.asarray(Image.fromarray(mask[t]).resize((w,h),Image.Resampling.NEAREST),float)
        foreground=np.asarray(Image.fromarray(occluder[t]).resize((w,h),Image.Resampling.NEAREST),bool)
        # Hidden region supplies no negative evidence. Fit visible anchor boundary
        # while preserving the shared physical radius, not shrinking to a fragment.
        known=~foreground;rx=radius*a['K'][t,0,0]/depth[t]*w/W;ry=radius*a['K'][t,1,1]/depth[t]*h/H
        initial=centers[t]*[w/W,h/H]
        if target.sum()>=4:
            def fun(c):
                distance=np.sqrt(((xx-c[0])/max(rx,.5))**2+((yy-c[1])/max(ry,.5))**2+1e-6)
                occupancy=expit((1-distance)*max(min(rx,ry),1)*2)
                residual=(occupancy-target)[known]
                return np.r_[residual/np.sqrt(max(target.sum(),1)),(c-initial)/max(rx,ry,1)*.08]
            # Partial silhouettes have disconnected minima: interpolation alone
            # can start behind the wrong portion of the foreground. Enumerate
            # centers around observed fragments as well as temporal interpolation.
            ty,tx=np.nonzero(target)
            observed_center=np.array([np.median(tx),np.median(ty)])
            starts=[initial]+[observed_center+np.array([dx*rx,dy*ry]) for dx in [-.8,0,.8] for dy in [-.8,0,.8]]
            candidates=[least_squares(fun,start,max_nfev=60) for start in starts]
            candidates.sort(key=lambda fit:np.sum(fit.fun**2));fit=candidates[0]
            centers[t]=fit.x/[w/W,h/H]
        evidence.append(dict(frame=t,anchor_visible_pixels=int(mask[t].sum()),center_source='partial-visible silhouette with shared scale' if target.sum()>=4 else 'interpolation across invisible anchor',scale_updated=False))
    world=[]
    for t in range(n):
        ray=np.linalg.inv(a['K'][t])@np.r_[centers[t],1.]
        world.append(a['c2w'][t,:3,:3]@(ray*depth[t])+a['c2w'][t,:3,3])
    uncertainty=float(np.std([r['diameter'] for r in trusted])/max(diameter,1e-8))
    return np.asarray(world),diameter,dict(schema='amodal_anchor.v22',shape='sphere',center_search='multi-start visible-fragment candidates plus temporal interpolation',trusted_scale_frames=keys,shared_diameter=diameter,relative_scale_dispersion=uncertainty,center_uv=centers.tolist(),depth_policy='visible surface depth plus spherical radius gives approximate center depth; interpolation from trusted frames; hidden depth not independently measured',frames=evidence,limitations=['largest reliable visibility is not proof of complete shape','shape prior is approximate','single-view scale/depth ambiguity remains'])
