import numpy as np
from scene_baseline.hinge_sequence_v21 import select_sequence,lid_matrix,solve_hinge,project_mask
# Branch selection must allow both continued opening and actual reversal.
grid=np.deg2rad(np.arange(0,176,2.5))
for truth in [np.linspace(0,150,21),np.r_[np.linspace(0,125,11),np.linspace(120,25,10)]]:
 costs=(grid[None]-np.deg2rad(truth)[:,None])**2*10;costs[3:6]=0
 seq,score,path=select_sequence(costs,grid)
 assert np.max(abs(np.rad2deg(seq)-truth))<12
 assert np.max(abs(np.diff(np.rad2deg(seq))))<25
# Full signed geometry/projection, including >90deg and an occluded interval.
n=17;H=W=128;K=np.repeat(np.array([[[100.,0,64],[0,100.,70],[0,0,1.]]]),n,0)
c2w=np.repeat(np.eye(4)[None],n,0);c2w[:,1,1]=-1;c2w[:,2,2]=-1;c2w[:,2,3]=4
T=np.repeat(np.eye(4)[None],n,0);truth=np.deg2rad(np.linspace(5,150,n));points=[];masks=[]
for angle in truth:
 M=lid_matrix(1.5,.03,1.,.4,angle,-1)
 xyz=np.array([[x,.5,z,1.] for x in np.linspace(-.45,.45,12) for z in np.linspace(-.45,.45,12)])
 points.append((T[0]@M@xyz.T).T[:,:3]);masks.append(project_mask(M,T[0],K[0],c2w[0],H,W,128).copy())
for t in [8,9]:points[t]=np.empty((0,3));masks[t][:]=False
seq,side,r=solve_hinge(points,np.array(masks),T,1.5,.4,1.,.03,{'K':K,'c2w':c2w})
assert side==-1,r
assert max(abs(np.rad2deg(seq)-np.rad2deg(truth)))<12,r
assert seq[-1]>np.pi/2
print('PASS signed backward opening, genuine reversal, occluded interval, fixed hinge selection',r['max_frame_step_deg'],r['score_margin'])
