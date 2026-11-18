"""Recheck actual proxy action state after fitting, against frozen source evidence.

Semantic recipes declare action families; observations establish what occurred.
Original prompt failures and explicit candidate relabels remain separate. The
audit reads actual part transforms, not stale initialization action summaries.
"""
import json
from pathlib import Path
import numpy as np
from quality import motion_contract,hinge_evidence_contract
from source_motion import lateral_motion_contract,terminal_root_hold_contract,terminal_phase_comparison


HINGE_ACTIONS={'open_hold','close_hold','open_close'}
ROOT_ACTIONS={'left_to_right','right_to_left'}


def hinge_state(entity):
    state=entity['deformation']
    if state.get('joint_names')!=['lid_hinge']:raise ValueError('Unsupported articulated action topology')
    local=np.asarray(state['part_to_entity'],float);ids=state['part_ids']
    bottom=local[:,ids.index('bottom'),:3,:3];lid=local[:,ids.index('lid'),:3,:3]
    normalize=lambda q:q/np.linalg.norm(q,axis=-1,keepdims=True)
    base_normal=normalize(bottom[:,:,1]);lid_normal=normalize(lid[:,:,1]);axis=normalize(bottom[:,:,0])
    side=entity['initialization']['hinge_sequence']['hinge_side']
    if side not in (-1,1):raise ValueError('Unsupported hinge side')
    angles=np.rad2deg(np.arctan2(side*np.sum(np.cross(base_normal,lid_normal)*axis,axis=-1),
                                 np.sum(base_normal*lid_normal,axis=-1)))
    named=np.rad2deg(np.asarray(state['joint_angles'],float)[:,0])
    if angles.shape!=named.shape or not np.isfinite(angles).all():raise ValueError('Invalid hinge state timeline')
    error=float(np.max(np.abs(angles-named)))
    return {'angles_deg':angles.tolist(),'named_state_max_error_deg':error,
            'named_state_consistent':error<=.001,
            'scope':'Signed lid normal rotation relative to bottom normal around the declared hinge axis; actual render transforms, not initialization summary'}


def root_reports(recipe,masks,expected,source_masks=None):
    reports={};dynamic={e['id'] for e in recipe['observations'] if e['motion']!='static'}
    for spec in recipe['root_motion_checks']:
        eid=spec['entity'];action=spec.get('expected',expected)
        others=[masks[key] for key in dynamic if key!=eid]
        occluders=np.logical_or.reduce(others) if action=='stationary' and others else None
        r=lateral_motion_contract(masks[eid],action,occluders=occluders)
        if action!='stationary':
            source=(source_masks or masks)[eid];hold=terminal_root_hold_contract(source)
            if spec.get('terminal_hold') or hold['passed']:
                comparison=terminal_phase_comparison(source,masks[eid])
                r['terminal_phase']=comparison;r['passed']=r['passed'] and comparison['passed']
                r['issues']+=comparison['issues']
        reports[eid]=r
    return reports


def hinge_reports(scene,expected,source=False):
    reports={}
    for entity in scene['entities']:
        if entity.get('deformation',{}).get('joint_names')!=['lid_hinge']:continue
        if source:
            report=entity['initialization']['hinge_sequence']
            r=motion_contract(report['angles_deg'],expected)
            evidence=hinge_evidence_contract(report['angles_deg'],report['observed_frames'])
            r['observation_evidence']=evidence;r['passed']=r['passed'] and evidence['passed'];r['issues']+=evidence['issues']
        else:
            state=hinge_state(entity);r=motion_contract(state['angles_deg'],expected);r['encoded_state']=state
            if not state['named_state_consistent']:
                r['passed']=False;r['issues'].append('joint_metadata_and_render_transforms_disagree')
        reports[entity['id']]=r
    return reports


def read_source_masks(plan,shape):
    from scene_baseline.storage import read_json,verify
    result={}
    for spec in plan['entities']:
        if 'observation' not in spec:continue
        binding=spec['observation'];doc=read_json(verify(binding['manifest']))
        if doc['geometry_manifest']!=plan['geometry'] or doc['data']!=binding['data']:raise ValueError('Cross-source action observation')
        with np.load(verify(binding['data'])) as z:mask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
        if mask.shape!=shape:raise ValueError('Action observation coordinates/timeline differ')
        result[spec['id']]=mask
    return result


def render_occupancy(scene,bundle,ids,width=256):
    from scene_baseline.geometry import scene_parts,render_parts
    n,H,W=bundle['depth'].shape;h=round(width*H/W)
    A=np.array([[width/W,0,(width/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    result={eid:[] for eid in ids}
    for t in range(n):
        parts=scene_parts(scene,t);_,labels=render_parts(parts,A@bundle['K'][t],bundle['c2w'][t],h,width)
        for eid in result:result[eid].append(np.isin(labels,[i for i,p in enumerate(parts) if p['entity_id']==eid]))
    return {eid:np.asarray(q) for eid,q in result.items()}


def summary(reports):
    return {'passed':bool(reports) and all(r['passed'] for r in reports.values()),'entities':reports}


def audit(run,recipe=None,label=None,include_fit=True):
    from scene_baseline.scene import load_scene
    from scene_baseline.storage import read_json,reference
    run=Path(run);recipe=read_json(run/'recipe.json') if recipe is None else recipe
    if label is None and (run/'observed_action_label.json').exists():label=read_json(run/'observed_action_label.json')
    original=recipe['expected_action'];effective=label['action'] if label else original
    if label and (recipe.get('action_label_policy')!='observed_dataset_candidate' or label.get('policy')!='observed_dataset_candidate'):
        raise ValueError('Action relabel lacks explicit source recipe policy')
    if effective not in (HINGE_ACTIONS if original in HINGE_ACTIONS else ROOT_ACTIONS):raise ValueError('Cross-family or unsupported effective action')
    initial,_,bundle=load_scene(run/'initial/scene.json');plan=read_json(run/'plan.json')
    if initial['geometry_manifest']!=plan['geometry']:raise ValueError('Action plan differs from initialized source')
    source_masks=read_source_masks(plan,bundle['depth'].shape) if original in ROOT_ACTIONS else None
    source_report=lambda action:root_reports(recipe,source_masks,action) if source_masks is not None else hinge_reports(initial,action,source=True)
    requested=summary(source_report(original));source=summary(source_report(effective))
    stages={'source_evidence':source};bindings={};scene_ids={e['id'] for e in initial['entities']}
    for stage in ['initial']+(['fit'] if include_fit else []):
        path=run/stage/'scene.json';scene,_,current=load_scene(path)
        if scene['geometry_manifest']!=initial['geometry_manifest'] or {e['id'] for e in scene['entities']}!=scene_ids:
            raise ValueError('Action stage changed source geometry or entity identities')
        if source_masks is not None:
            masks=render_occupancy(scene,current,source_masks)
            report=root_reports(recipe,masks,effective,source_masks)
        else:report=hinge_reports(scene,effective)
        stages[stage]=summary(report);bindings[stage]=reference(path)
    failed=next((name for name,r in stages.items() if not r['passed']),None)
    return {'schema':'scene_data.action_preservation.v1','recipe':reference(run/'recipe.json'),
            'plan':reference(run/'plan.json'),'scenes':bindings,'requested_action':original,'effective_action':effective,
            'original_source_prompt':requested,'source_prompt_fidelity':requested['passed'],
            'observed_label':reference(run/'observed_action_label.json') if label else None,
            'stages':stages,'first_failed_assessed_stage':failed,'passed':failed is None,
            'code':reference(__file__),'contract_code':reference(Path(__file__).with_name('source_motion.py')),
            'training_accepted':False,'unassessed':['decoded_render_video','decoded_conditioning_video','downstream_semantics'],
            'scope':'Source evidence -> initial proxy -> fitted proxy, using unchanged action contracts and actual analytic rendered occupancy or signed hinge transforms. Relabel candidates preserve original failures; visibility/geometry/provider/appearance gates remain separate.'}


def validate_gate(run,result):
    from scene_baseline.storage import read_json,reference,verify
    run=Path(run);binding=result.get('action_preservation')
    if binding is None:raise ValueError('Missing final-proxy action gate; audit in a new pipeline revision')
    gate=read_json(verify(binding))
    if not gate['passed'] or gate['recipe']!=reference(run/'recipe.json') or gate['plan']!=reference(run/'plan.json') or gate['scenes'].get('fit')!=result['scene']:
        raise ValueError('Final-proxy action gate failed or belongs to changed inputs')
    for path in gate['scenes'].values():verify(path)
    label=run/'observed_action_label.json'
    if gate['observed_label']!=(reference(label) if label.exists() else None):raise ValueError('Action label changed since final-proxy audit')
    current_label=read_json(label) if label.exists() else None
    if result.get('action_label')!=current_label or result.get('source_prompt_fidelity')!=gate['source_prompt_fidelity']:
        raise ValueError('Result action claims differ from audited source evidence')
    plan=read_json(verify(gate['plan']))
    seen=set()
    for entity in plan['entities']:
        for key in ('observation','head_observation','base_observation','lid_observation'):
            if key not in entity:continue
            observation=entity[key];identity=(observation['manifest']['path'],observation['manifest']['sha256'])
            if identity in seen:continue
            seen.add(identity);doc=read_json(verify(observation['manifest']));verify(observation['data'])
            if doc['geometry_manifest']!=plan['geometry'] or doc['data']!=observation['data']:
                raise ValueError('Action evidence observation no longer matches source plan')
    return gate


def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True);ap.add_argument('--initial-only',action='store_true');a=ap.parse_args()
    result=audit(a.run,include_fit=not a.initial_only);payload=json.dumps(result,indent=2)
    with Path(a.out).open('x') as f:f.write(payload)
    print('ACTION PRESERVATION',result['passed'],result['first_failed_assessed_stage'],result['requested_action'],'->',result['effective_action'],flush=True)


if __name__=='__main__':main()
