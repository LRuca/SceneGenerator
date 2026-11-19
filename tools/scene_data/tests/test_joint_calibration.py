"""Coupled calibration may change a joint, never its geometry or source evidence."""
import copy,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibrate_joint_state import proposal_policy,joint_only_invariant
from scene_baseline.hinge_surface_v24 import lid_matrix
from scene_baseline.articulated_proxy_v15 import SCHEMA


def assembly(degrees):
    values=np.deg2rad(degrees);local=[]
    bottom=np.diag([2.,.05,1.5,1.]);bottom[1,3]=-.475
    for angle in values:local.append([bottom.copy(),lid_matrix(2.,.2,1.5,1.,angle,-1)])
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


if __name__=='__main__':
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in list(globals().items()) if name.startswith('test_'))
    result=unittest.TextTestRunner().run(suite)
    raise SystemExit(not result.wasSuccessful())
