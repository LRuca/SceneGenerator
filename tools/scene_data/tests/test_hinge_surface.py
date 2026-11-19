"""Physical and forward-render contracts for the candidate common hinge model."""
import unittest
import numpy as np
from scene_baseline.hinge_surface_v24 import lid_matrix,first_hit,surface_residual,prepare,solve_hinge
from scene_baseline.geometry import primitive_depth,rays


def test_contact_hinge_does_not_translate_when_lid_rotates():
    for side in [-1,1]:
        for angle in [0.,.4,1.6,2.5]:
            M=lid_matrix(2.,.3,1.4,1.,angle,side)
            np.testing.assert_allclose(M@np.array([0.,-.5,side*.5,1.]),[0.,.5,side*.7,1.],atol=1e-10)
        closed=lid_matrix(2.,.3,1.4,1.,0.,side)
        np.testing.assert_allclose((closed@np.array([0.,-.5,0.,1.]))[1],.5)


def test_contained_point_is_not_a_surface_match():
    M=np.diag([2.,2.,2.,1.]);M[2,3]=4.
    origin=np.zeros(3);directions=np.array([[0.,0.,1.]])
    assert surface_residual(M,origin,directions,np.array([4.]),2.)==.5
    assert surface_residual(M,origin,directions,np.array([3.]),2.)==0.
    # The rear boundary is a surface, but the camera cannot see it through a box.
    assert surface_residual(M,origin,directions,np.array([5.]),2.)==1.


def test_misses_do_not_become_fictitious_depth_measurements():
    M=np.eye(4);M[2,3]=4.;origin=np.zeros(3)
    center=np.array([[0.,0.,1.]])
    with_misses=np.array([[0.,0.,1.],[2.,0.,1.],[-2.,0.,1.]])
    assert surface_residual(M,origin,center,np.array([3.5]),1.)==0.
    assert surface_residual(M,origin,with_misses,np.array([3.5,3.5,3.5]),1.)==0.
    assert surface_residual(M,origin,with_misses[1:],np.array([3.5,3.5]),1.)==1.


def test_noninteger_resizing_matches_independent_analytic_renderer():
    H,W=73,101;K=np.array([[90.,0,50.],[0,90.,36.],[0,0,1.]])
    c2w=np.eye(4);T=np.eye(4);T[2,3]=4.
    M=T@lid_matrix(1.8,.2,1.3,1.,.5,-1)
    mask=np.ones((H,W),bool);depth=primitive_depth('box',M,K,c2w,H,W)
    o,d=rays(K,c2w,H,W);valid=np.isfinite(depth.ravel());points=o+d[valid]*depth.ravel()[valid,None]
    p=prepare(mask,points,dict(K=np.array([K]),c2w=np.array([c2w])),0,64)
    h=round(64*H/W);A=np.array([[64/W,0,(64/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    expected=primitive_depth('box',M,A@K,c2w,h,64).ravel()
    np.testing.assert_allclose(first_hit(M,p['origin'],p['dense']),expected)


def test_shared_shape_and_reversible_motion_recover_from_known_camera_surfaces():
    n=7;H=W=64;K=np.array([[60.,0,31.5],[0,60.,31.5],[0,0,1.]])
    c2w=np.eye(4);c2w[1,3]=1.8;T=np.eye(4);T[2,3]=5.
    truth=np.deg2rad([0.,30.,60.,60.,60.,30.,0.]);masks=[];points=[]
    for angle in truth:
        matrix=T@lid_matrix(2.,.2,1.5,1.,angle,-1)
        depth=primitive_depth('box',matrix,K,c2w,H,W);mask=np.isfinite(depth)
        o,d=rays(K,c2w,H,W);valid=mask.ravel();masks.append(mask)
        points.append(o+d[valid]*depth.ravel()[valid,None])
    bundle=dict(K=np.tile(K,(n,1,1)),c2w=np.tile(c2w,(n,1,1)))
    found,side,report=solve_hinge(points,np.array(masks),T[None],2.,1.,1.5,.05,bundle,resolution=64)
    assert side==-1 and abs(report['lid_thickness']-.2)<1e-8
    np.testing.assert_allclose(np.rad2deg(found),np.rad2deg(truth),atol=2.5)
    assert report['shared_shape'] and not report['monotonic_constraint']


if __name__=='__main__':
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in list(globals().items()) if name.startswith('test_'))
    result=unittest.TextTestRunner().run(suite)
    raise SystemExit(not result.wasSuccessful())
