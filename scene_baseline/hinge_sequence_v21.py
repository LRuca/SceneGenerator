"""Signed revolute sequence from shared geometry and whole-clip observations.

No monotonic action assumption. Both hinge sides and angles beyond vertical are
scored; Viterbi selects a temporally coherent sequence before local fitting.
"""
import numpy as np
from PIL import Image,ImageDraw

def lid_matrix(width,thickness,length,height,theta,side=-1):
    # side=-1 is hinge at -Z, opening toward -Z; +1 is the opposite edge.
    c,s=np.cos(theta),np.sin(theta)
    rot=np.array([[1,0,0],[0,c,-side*s],[0,side*s,c]])
    M=np.eye(4);M[:3,:3]=rot@np.diag([width,thickness,length])
    M[:3,3]=[0,height/2+length*.5*s,side*length/2-side*length*.5*c]
    return M

def project_mask(M,T,K,c2w,H,W,resolution=96):
    h=round(resolution*H/W);w=resolution
    pts=np.array([[x,y,z,1] for x in [-.5,.5] for y in [-.5,.5] for z in [-.5,.5]])
    cam=(np.linalg.inv(c2w)@T@M@pts.T).T[:,:3]
    uv=cam@K.T;uv=uv[:,:2]/uv[:,2:]
    from scipy.spatial import ConvexHull
    pix=uv*[w/W,h/H];hull=ConvexHull(pix)
    im=Image.new('1',(w,h));ImageDraw.Draw(im).polygon([tuple(x) for x in pix[hull.vertices]],fill=1)
    return np.asarray(im,bool)

def select_sequence(costs,angles,transition_weight=.2):
    # Costs are per-frame evidence; transitions permit reversal but discourage
    # unsupported changes of interpretation. Missing frames add no evidence.
    trans=transition_weight*(angles[:,None]-angles[None,:])**2
    values=costs[0].copy();back=[]
    for row in costs[1:]:
        pair=values[:,None]+trans;idx=pair.argmin(0);values=row+pair[idx,np.arange(len(angles))];back.append(idx)
    path=[int(values.argmin())]
    for idx in reversed(back):path.append(int(idx[path[-1]]))
    path=path[::-1]
    return angles[path],float(values.min()),path

def solve_hinge(lidpoints,lidmask,base_to_world,width,height,length,thickness,a):
    n,H,W=lidmask.shape;angles=np.deg2rad(np.arange(0,176,2.5));alternatives=[]
    from scipy.ndimage import distance_transform_edt
    for side in [-1,1]:
        costs=np.zeros((n,len(angles)));observed=[]
        for t in range(n):
            mask=lidmask[t];pp=lidpoints[t]
            if mask.sum()<20 or len(pp)<12:continue
            observed.append(t);T=base_to_world[t if len(base_to_world)>1 else 0]
            local=(pp-T[:3,3])@T[:3,:3]
            target=np.asarray(Image.fromarray(mask).resize((96,round(96*H/W)),Image.Resampling.NEAREST),bool)
            for j,theta in enumerate(angles):
                M=lid_matrix(width,thickness,length,height,theta,side)
                q=(local-M[:3,3])@np.linalg.inv(M[:3,:3]).T
                delta=np.maximum(np.abs(q)-.5,0)*[width,thickness,length]
                surface=np.linalg.norm(delta,axis=-1)
                # Median signed geometry distance is robust to hand/mask contamination.
                geometry=float(np.median(surface))/max(length,width)
                pred=project_mask(M,T,a['K'][t],a['c2w'][t],H,W)
                iou=(pred&target).sum()/max((pred|target).sum(),1)
                costs[t,j]=1-iou+2*min(geometry,1)
        if len(observed)<3:raise ValueError('Hinge sequence not observable')
        seq,score,path=select_sequence(costs,angles)
        alternatives.append(dict(side=side,score=score,angles=seq,costs=costs,path=path,observed=observed))
    alternatives.sort(key=lambda x:x['score']);best=alternatives[0]
    # Constrain the selected branch during subsequent local optimization.
    report=dict(schema='hinge_sequence.v21',method='whole-clip signed-angle hypotheses; silhouette+robust depth; reversible temporal path',monotonic_constraint=False,angles_deg=np.rad2deg(best['angles']).tolist(),hinge_side=best['side'],alternatives=[dict(side=x['side'],score=x['score']) for x in alternatives],score_margin=float(alternatives[1]['score']-best['score']),observed_frames=best['observed'],candidate_angles_deg=np.rad2deg(angles).tolist(),max_frame_step_deg=float(np.max(np.abs(np.diff(np.rad2deg(best['angles']))))),uncertainty='Single-view predicted depth can bias hinge-side selection; review motion and competing score margin.')
    return best['angles'],best['side'],report
