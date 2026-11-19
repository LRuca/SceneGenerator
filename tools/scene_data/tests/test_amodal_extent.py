"""Amodal expansion preserves source-facing surface support without a guessed sign."""
import unittest
import numpy as np
from scene_baseline.amodal_extent import anchored_extent,ExtentUnresolved


def test_single_sided_expansion_preserves_near_face_and_includes_all_observed_support():
    lo=np.array([-1.,-.5,4.]);hi=np.array([1.,.5,4.2]);size=np.array([2.,1.,1.4])
    center,report=anchored_extent(lo,hi,size,np.array([[0.,1.,0.],[.3,1.2,.1]]),[2])
    np.testing.assert_allclose(center-size/2,lo)
    assert ((center+size/2)>=hi).all()
    np.testing.assert_allclose(center[:2],((lo+hi)/2)[:2])
    assert report['decisions'][0]['side']=='lower'
    # A mirrored camera selects the other bound by evidence, not case identity.
    mirrored,other=anchored_extent(lo,hi,size,np.array([[0.,1.,8.]]),[2])
    np.testing.assert_allclose(mirrored+size/2,hi)
    assert other['decisions'][0]['side']=='upper'


def test_multiple_expanded_axes_have_independent_observed_surface_anchors():
    lo=np.array([1.,2.,3.]);hi=np.array([2.,4.,5.]);size=np.array([3.,2.,4.])
    center,report=anchored_extent(lo,hi,size,np.array([[-2.,6.,10.]]),[0,2])
    assert center[0]-size[0]/2==lo[0] and center[2]+size[2]/2==hi[2]
    assert center[1]==3. and len(report['decisions'])==2


def test_two_sided_or_inside_camera_evidence_cannot_invent_a_shared_hidden_center():
    for cameras in [[[0.,0.,0.],[0.,0.,8.]],[[0.,0.,4.1]]]:
        with unittest.TestCase().assertRaises(ExtentUnresolved):
            anchored_extent([-1.,-.5,4.],[1.,.5,4.2],[2.,1.,1.4],cameras,[2])


def test_no_shrinking_away_observed_support_or_undeclared_geometry_change():
    with unittest.TestCase().assertRaises(ExtentUnresolved):
        anchored_extent([0.,0.,0.],[1.,1.,1.],[1.,1.,.5],[[0.,0.,-2.]],[2])
    with unittest.TestCase().assertRaises(ValueError):
        anchored_extent([0.,0.,0.],[1.,1.,1.],[2.,1.,2.],[[0.,0.,-2.]],[2])


if __name__=='__main__':
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in list(globals().items()) if name.startswith('test_'))
    result=unittest.TextTestRunner().run(suite)
    raise SystemExit(not result.wasSuccessful())
