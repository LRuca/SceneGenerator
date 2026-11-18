from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quality import motion_contract,spatial_contract,component_contract,observed_action_candidate,geometry_contract,hinge_evidence_contract
def linspace(a,b,n):return [a+(b-a)*i/(n-1) for i in range(n)]

def test_real_reversal_is_allowed_but_different_prompt_is_rejected():
    open_close=linspace(0,125,20)+linspace(125,0,20)
    assert motion_contract(open_close,'open_close')['passed']
    assert not motion_contract(open_close,'open_hold')['passed']
    assert motion_contract(linspace(125,0,30)+[0]*10,'close_hold')['passed']

def test_arrival_at_end_is_not_terminal_hold():
    assert not motion_contract([0]*30+linspace(0,80,19),'open_hold')['passed']
    assert motion_contract(linspace(0,80,30)+[80]*19,'open_hold')['passed']

def test_spatial_failure_independent_of_action_success():
    ref=[{'frame':i,'center':[.5,.2],'visible_area':.02,'known':True} for i in range(20)]
    exact=[dict(r) for r in ref];drift=[{**r,'center':[.5,.4]} for r in ref]
    assert spatial_contract(ref,exact)['passed']
    assert not spatial_contract(ref,drift)['passed']
    assert spatial_contract(ref,[{**r,'known':False} for r in ref])['status']=='insufficient_evidence'

def test_sparse_evidence_cannot_hide_drift_or_disappearance():
    ref=[{'frame':i,'center':[.5,.2],'visible_area':.02,'known':True} for i in range(49)]
    partial=[{**r,'known':i<6} for i,r in enumerate(ref)]
    report=spatial_contract(ref,partial)
    assert report['status']=='insufficient_evidence'
    assert report['known_frames']==6 and report['coverage']<.8

def test_reopen_in_middle_cannot_pass_open_hold():
    path=linspace(0,90,15)+linspace(90,0,15)+linspace(0,90,15)+[90]*15
    assert not motion_contract(path,'open_hold')['passed']
    assert observed_action_candidate([0]*49)['action'] is None
    candidate=observed_action_candidate(linspace(0,90,30)+[90]*19)
    assert candidate['action']=='open_hold' and not candidate['training_accepted']

def test_joint_ownership_can_fail_despite_good_components():
    components={'person/head':{'iou':.6,'coverage':.7},'box/lid':{'iou':.8,'coverage':.9}}
    assert geometry_contract(components,[])['passed']
    assert not geometry_contract(components,[{'issue':'observed_foreground_occluded'}])['passed']

def test_hard_render_disagreement_blocks_packaging():
    assert not component_contract({'box/lid':{'iou':.14,'coverage':.17}})['passed']
    assert component_contract({'person/head':{'iou':.47,'coverage':.65},'box/lid':{'iou':.77,'coverage':.85}})['passed']
    assert not component_contract({})['passed']

if __name__=='__main__':
    test_joint_ownership_can_fail_despite_good_components();test_reopen_in_middle_cannot_pass_open_hold();test_hard_render_disagreement_blocks_packaging();test_arrival_at_end_is_not_terminal_hold();test_sparse_evidence_cannot_hide_drift_or_disappearance();test_real_reversal_is_allowed_but_different_prompt_is_rejected();test_spatial_failure_independent_of_action_success();print('PASS motion prompt contract, spatial drift, missing evidence')


def test_rigid_scene_needs_independent_whole_entity_evidence():
    entities={'boat':{'iou':.7,'coverage':.8},'pier':{'iou':.6,'coverage':.7}}
    assert geometry_contract({},[],entities,[])['passed']
    assert not geometry_contract({},[],{},[])['passed']
    assert not geometry_contract({},[],entities,['person/head'])['passed']
    assert not geometry_contract({},[{'issue':'occlusion_error'}],entities,[])['passed']
    entities['boat']['coverage']=.3
    assert not geometry_contract({},[],entities,[])['passed']


def test_missing_state_evidence_cannot_label_interpolated_endpoint():
    angles=linspace(0,90,30)+[90]*19
    assert motion_contract(angles,'open_hold')['passed']
    assert not hinge_evidence_contract(angles,list(range(20,49)))['passed']
    assert not hinge_evidence_contract(angles,list(range(40)))['passed']
    assert hinge_evidence_contract(angles,list(range(49)))['passed']


def test_clip_average_overlap_cannot_hide_early_projection_drift():
    reference=[dict(frame=i,center=[.5,.35],visible_area=.2,known=True) for i in range(49)]
    predicted=[{**r,'center':[.42,.35] if i<10 else [.5,.35]} for i,r in enumerate(reference)]
    # A wide box shifted during only the opening can still have excellent mean IoU.
    mean_iou=(10*((.55-.08)/(.55+.08))+39)/49
    assert mean_iou>.94
    result=spatial_contract(reference,predicted)
    assert not result['passed'] and result['center_error_p90']>.06
