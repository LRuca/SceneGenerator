import numpy as np
from scene_baseline.amodal_anchor_v22 import estimate_spherical_anchor
n=9;H=W=128;yy,xx=np.mgrid[:H,:W];mask=np.zeros((n,H,W),bool);occ=np.zeros_like(mask);truth=[]
for t in range(n):
 x=90 if 3<=t<=6 else 35;truth.append([x,45]);mask[t]=(xx-x)**2+(yy-45)**2<=12**2
 if 3<=t<=6:occ[t,43:]=True;mask[t]&=~occ[t]
K=np.repeat(np.array([[[100.,0,64],[0,100.,64],[0,0,1.]]]),n,0);a={'K':K,'c2w':np.repeat(np.eye(4)[None],n,0),'depth':np.ones((n,H,W))*2}
world,d,report=estimate_spherical_anchor(mask,a,occ)
error=np.max(abs(np.array(report['center_uv'])-truth));assert error<3,error
print('PASS shared-scale center recovery when temporal interpolation starts behind wrong occluder region; max error',error)
