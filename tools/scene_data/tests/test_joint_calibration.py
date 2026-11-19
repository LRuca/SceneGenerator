"""Coupled calibration may change a joint, never its geometry or source evidence."""
import copy,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibrate_joint_state import proposal_policy,joint_only_invariant
from scene_baseline.hinge_surface_v24 import lid_matrix
from scene_baseline.articulated_proxy_v15 import SCHEMA


def assembly(degrees,length=1.5):
    values=np.deg2rad(degrees);local=[]
    bottom=np.diag([2.,.05,1.5,1.]);bottom[1,3]=-.475
    for angle in values:local.append([bottom.copy(),lid_matrix(2.,.2,length,1.,angle,-1)])
    return dict(id='prop',motion='deformable',entity_to_world=np.repeat(np.eye(4)[None],len(values),0).tolist(),
        fit_constraints=dict(lock_root=True,lock_shape=True,lock_joint=True,lock_yaw=True),
        parts=[dict(id=name,kind='box',canonical_to_entity=np.array(local)[0,j].tolist()) for j,name in enumerate(['bottom','lid'])],
        deformation=dict(schema=SCHEMA,part_ids=['bottom','lid'],part_kinds=['box','box'],part_to_entity=np.array(local).tolist(),
                         joint_names=['lid_hinge'],joint_angles=values[:,None].tolist(),state_source=['known']*len(values)))


def test_joint_and_shared_root_translation_are_reconstructible_without_shape_change():
    before=assembly([0.,30.,60.,60.,60.]);after=assembly([1.,28.,64.,65.,63.])
    root=np.array(after['entity_to_world']);root[:,:3,3]=[.1,.2,.3];after['entity_to_world']=root.tolist()
    report=joint_only_invariant(before,after)
    assert report['passed'] and report['max_angle_change_deg']>0


def test_metadata_geometry_pivot_and_shared_root_violations_reject():
    before=assembly([0.,30.,60.,60.,60.])
    for error in ['metadata','shape','pivot','moving_root']:
        after=copy.deepcopy(before)
        if error=='metadata':after['deformation']['joint_angles'][2][0]+=.2
        elif error=='shape':
            for row in after['deformation']['part_to_entity']:row[1][0][0]*=1.1
        elif error=='pivot':
            for row in after['deformation']['part_to_entity']:row[1][2][3]+=.1
        else:after['entity_to_world'][2][0][3]+=.1
        assert not joint_only_invariant(before,after)['passed'],error


def test_policy_changes_only_declared_calibration_variables_and_preserves_input():
    prop=assembly([0.,30.,60.,60.,60.]);person=dict(id='person',deformation=dict(joint_names=['knee','waist']),fit_constraints=dict(lock_shape=True))
    support=dict(id='support',fit_constraints={})
    scene=dict(entities=[prop,person,support],relations=[dict(subject='prop',relation='supported_by',object='support')])
    original=copy.deepcopy(scene);proposal,selected,parents,optimized=proposal_policy(scene)
    assert scene==original and selected==['prop'] and parents=={'support'} and optimized=={'prop','person','support'}
    constraints=proposal['entities'][0]['fit_constraints']
    assert not constraints['lock_root'] and not constraints['lock_joint'] and constraints['lock_shape'] and constraints['lock_yaw']
    assert proposal['entities'][0]['deformation']==prop['deformation']
    assert proposal['entities'][2]['fit_constraints']['root_translation_mode']=='support_normal'


def test_moving_assembly_or_absent_joint_cannot_silently_use_shared_root_calibration():
    prop=assembly([0.,30.,60.,60.,60.]);prop['entity_to_world'][2][0][3]=.1
    for entities in [[prop],[]]:
        with unittest.TestCase().assertRaises(ValueError):proposal_policy(dict(entities=entities,relations=[]))


def contact_fixture(length=1.5):
    prop=assembly([0.,30.,60.,60.,60.],length)
    support=dict(id='support',motion='static',entity_to_world=[np.eye(4).tolist()],
        parts=[dict(id='surface',kind='box',canonical_to_entity=np.diag([8.,.1,8.,1.]).tolist())],
        initialization=dict(representation='horizontal_surface'),fit_constraints={})
    scene=dict(ground_normal=[0.,1.,0.],entities=[prop,support],
               relations=[dict(subject='prop',relation='supported_by',object='support')])
    return proposal_policy(scene)[0]


def test_fixed_contact_envelope_proof_allows_joint_without_relaxing_floor():
    from scene_baseline.support_contact import contact_constraints,_height_extrema
    scene=contact_fixture();record=contact_constraints(scene,{'prop'},optimized={'prop','support'})['prop']
    envelope=record['joint_support_envelope'];assert envelope['fixed_parts']==['bottom']
    assert all(r['minimum_height']>=envelope['fixed_bottom_height']-1e-6 for r in envelope['moving_parts'])
    for angle in np.linspace(-.05,np.pi,101):
        entity=assembly(np.rad2deg([angle]*5));bottom,_=_height_extrema(entity,np.array([0.,1.,0.]),np.eye(4))
        np.testing.assert_allclose(bottom,record['local_bottom_height'],atol=1e-6)


def test_joint_cannot_undercut_fixed_support_or_unlock_without_proof():
    from scene_baseline.support_contact import contact_constraints,SupportConstraintError
    for error in ['undercut','missing_policy','shape_unlocked']:
        scene=contact_fixture(40. if error=='undercut' else 1.5)
        if error=='missing_policy':scene['entities'][0]['fit_constraints'].pop('contact_joint_policy')
        if error=='shape_unlocked':scene['entities'][0]['fit_constraints']['lock_shape']=False
        with unittest.TestCase().assertRaises(SupportConstraintError):
            contact_constraints(scene,{'prop'},optimized={'prop','support'})


def test_analytic_interval_minimum_includes_interior_extrema_and_endpoints():
    from scene_baseline.support_contact import _sinusoid_minimum
    a=np.array([2.,1.,0.]);b=np.array([3.,0.,0.]);c=np.array([.2,-.1,4.])
    np.testing.assert_allclose(_sinusoid_minimum(a,b,c,-np.pi,np.pi),c-np.hypot(a,b),atol=1e-12)
    np.testing.assert_allclose(_sinusoid_minimum(a,b,c,0.,.1),np.minimum(a+c,a*np.cos(.1)+b*np.sin(.1)+c),atol=1e-12)


if __name__=='__main__':
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in list(globals().items()) if name.startswith('test_'))
    result=unittest.TextTestRunner().run(suite)
    raise SystemExit(not result.wasSuccessful())
