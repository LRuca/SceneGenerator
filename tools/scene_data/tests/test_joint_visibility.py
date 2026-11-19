"""Mutual occlusion must constrain candidates without inventing hidden evidence."""
import unittest
import numpy as np
from scene_baseline.geometry import primitive_depth, rays
from scene_baseline.hinge_surface_v24 import lid_matrix, base_matrices, solve_hinge
from scene_baseline.joint_visibility import (
    dependency_order, constraints_for, prepare_constraints, visibility_rows, contract, VisibilityUnresolved)


def fixture():
    n=7;H=W=160;K=np.array([[150.,0,79.5],[0,150.,79.5],[0,0,1.]])
    camera=np.eye(4);camera[1,3]=1.8
    root=np.eye(4);root[2,3]=5.
    head=np.diag([1.2,1.2,1.2,1.]);head[:3,3]=[0.,1.2,6.]
    truth=np.deg2rad([0.,30.,60.,60.,60.,30.,0.])
    bundle=dict(K=np.repeat(K[None],n,0),c2w=np.repeat(camera[None],n,0))
    base=[root@M for M in base_matrices(2.,1.,1.5,.05)]
    base_depth=np.min([primitive_depth('box',M,K,camera,H,W) for M in base],axis=0)
    back_depth=primitive_depth('sphere',head,K,camera,H,W)
    masks=[];points=[];front=[];back=[]
    origin,directions=rays(K,camera,H,W)
    for angle in truth:
        lid_depth=primitive_depth('box',root@lid_matrix(2.,.2,1.5,1.,angle,-1),K,camera,H,W)
        foreground_depth=np.minimum(lid_depth,base_depth)
        f=np.isfinite(foreground_depth)&(foreground_depth<back_depth)
        b=np.isfinite(back_depth)&(back_depth<foreground_depth)
        visible=np.isfinite(lid_depth)&(lid_depth<back_depth)&(lid_depth<=base_depth)
        masks.append(visible);front.append(f);back.append(b)
        points.append(origin+directions[visible.ravel()]*lid_depth[visible,None])
    constraint=dict(component='actor/head',kind='sphere',matrices=np.repeat(head[None],n,0),
                    source_front=np.array(front),source_back=np.array(back),frames=list(range(n)),
                    binding={'synthetic':'known camera, shared shape, independently rendered positives'})
    return truth,bundle,root,base,np.array(masks),points,constraint


def test_known_camera_mutual_occlusion_and_wrong_state_rejection():
    truth,bundle,root,base,masks,points,c=fixture()
    prepared=prepare_constraints([c],bundle,[base]*len(truth))
    rows=[];wrong=[]
    for t,angle in enumerate(truth):
        rows+=visibility_rows(root@lid_matrix(2.,.2,1.5,1.,angle,-1),prepared[t])
        opposite=truth[2] if t==0 else truth[0]
        wrong+=visibility_rows(root@lid_matrix(2.,.2,1.5,1.,opposite,-1),prepared[t])
    assert contract(rows)['passed']
    assert {row['direction'] for row in rows if row['known']}=={'background_visible','foreground_excludes_background'}
    assert not contract(wrong)['passed']
    found,side,report=solve_hinge(points,masks,root[None],2.,1.,1.5,.05,bundle,
                                  resolution=96,visibility_constraints=[c])
    assert side==-1 and report['joint_visibility']['passed']
    np.testing.assert_allclose(np.rad2deg(found),np.rad2deg(truth),atol=2.5)
    assert report['shared_shape'] and not report['monotonic_constraint']


def test_contradictory_fixed_base_visibility_is_unresolved_not_a_fake_path():
    truth,bundle,root,base,masks,points,c=fixture()
    # Declare all source head pixels visible even behind the fixed opaque base.
    # No lid angle or thickness may remove a contradiction caused by that base.
    H,W=masks.shape[1:];K=bundle['K'][0];camera=bundle['c2w'][0]
    lowered=c['matrices'].copy();lowered[:,:3,3]=[0.,.1,6.]
    depth=primitive_depth('sphere',lowered[0],K,camera,H,W)
    c={**c,'matrices':lowered,'source_front':np.zeros_like(masks),
       'source_back':np.repeat(np.isfinite(depth)[None],len(truth),axis=0)}
    with unittest.TestCase().assertRaises(VisibilityUnresolved) as caught:
        solve_hinge(points,masks,root[None],2.,1.,1.5,.05,bundle,resolution=64,visibility_constraints=[c])
    report=caught.exception.report
    assert report['status']=='unresolved_joint_visibility'
    assert report['alternatives'] and all(row['excluded_frames'] for row in report['alternatives'])
    assert 'angles_deg' not in report


def test_absent_overlap_and_ambiguous_source_are_unknown():
    _,bundle,root,base,masks,_,c=fixture()
    c={**c,'source_front':np.ones_like(masks),'source_back':np.ones_like(masks)}
    prepared=prepare_constraints([c],bundle,[base]*len(masks))
    rows=visibility_rows(root@lid_matrix(2.,.2,1.5,1.,0.,-1),prepared[0])
    assert not any(row['known'] for row in rows)
    assert contract(rows)['known_evidence_rows']==0
    assert all(row['source_ambiguity_pixels']>0 for row in rows)


def test_dependency_order_is_separate_from_source_ownership_order():
    specs=[dict(id='case',representation='hollow_revolute'),dict(id='actor',representation='two_hinge_human'),
           dict(id='table',representation='horizontal_surface')]
    relations=[dict(subject='case',relation='occludes',object='actor')]
    order=dependency_order(specs,relations)
    assert order.index(1)<order.index(0)
    assert [s['id'] for s in specs]==['case','actor','table']
    with unittest.TestCase().assertRaises(ValueError):
        dependency_order([dict(id='a',representation='hollow_revolute'),dict(id='b',representation='hollow_revolute')],
                         [dict(subject='a',relation='occludes',object='b'),dict(subject='b',relation='occludes',object='a')])


def test_only_explicit_observed_components_become_constraints():
    _,_,_,_,masks,_,c=fixture();n=len(masks)
    entity=dict(id='actor',motion='static',entity_to_world=[np.eye(4).tolist()],
                parts=[dict(id='head',kind='sphere',canonical_to_entity=c['matrices'][0].tolist())],
                component_observations={'head':c['binding']})
    relations=[dict(subject='case',relation='occludes',object='actor',frames=[0,1])]
    rows=constraints_for('case',c['source_front'],{'actor':entity},relations,lambda binding:c['source_back'])
    assert len(rows)==1 and rows[0]['frames']==[0,1] and rows[0]['binding']==c['binding']
    assert rows[0]['matrices'].shape==(n,4,4)
    assert constraints_for('other',c['source_front'],{'actor':entity},relations,lambda b:None)==[]


if __name__=='__main__':
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in list(globals().items()) if name.startswith('test_'))
    result=unittest.TextTestRunner().run(suite)
    raise SystemExit(not result.wasSuccessful())
