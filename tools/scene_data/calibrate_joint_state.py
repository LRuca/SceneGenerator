"""Experimental coupled shared-root / revolute-state calibration.

Uses the existing optimizer, budget, weights and source geometry. Only unlocks
the assembly's measured joint state along with its shared root. Every hard gate
is evaluated before this proposal could be frozen; source evidence is retained.
Not enabled by any production recipe or accepted from optimization loss.
"""
import copy,json
from pathlib import Path
import numpy as np


def proposal_policy(scene):
    proposal=copy.deepcopy(scene);selected=[]
    for entity in proposal['entities']:
        if entity.get('deformation',{}).get('joint_names')!=['lid_hinge']:continue
        roots=np.asarray(entity['entity_to_world'])
        if not np.allclose(roots,roots[0],atol=1e-7):raise ValueError('Coupled calibration requires a stationary assembly root')
        entity.setdefault('fit_constraints',{}).update(lock_root=False,lock_shape=True,lock_joint=False,lock_yaw=True,
                                                     contact_joint_policy='fixed_support_envelope')
        selected.append(entity['id'])
    if not selected:raise ValueError('No observed hinged assembly')
    parents={r['object'] for r in proposal.get('relations',[]) if r.get('relation')=='supported_by' and r['subject'] in selected}
    humans={e['id'] for e in proposal['entities'] if e.get('deformation',{}).get('joint_names')==['knee','waist']}
    for entity in proposal['entities']:
        if entity['id'] in parents:
            entity.setdefault('fit_constraints',{}).update(lock_root=False,lock_shape=True,lock_joint=True,lock_yaw=True,root_translation_mode='support_normal')
    return proposal,selected,parents,set(selected)|parents|humans


def joint_only_invariant(before,after):
    """Reconstruct allowed changed local transforms from the original joint graph."""
    import torch
    from scene_baseline.representation_v21 import PrimitiveState
    original=np.asarray(before['deformation']['part_to_entity']);current=np.asarray(after['deformation']['part_to_entity'])
    state=PrimitiveState(before,len(original),optimize=False)
    angles=np.asarray(after['deformation']['joint_angles'])
    with torch.no_grad():state.angle_delta.copy_(torch.as_tensor(angles,dtype=state.initial_angles.dtype)-state.initial_angles)
    reconstructed=state.local().detach().numpy()
    transform_error=float(np.max(np.abs(reconstructed-current)))
    size_error=float(np.max(np.abs(np.linalg.norm(original[:,:,:3,:3],axis=2)-np.linalg.norm(current[:,:,:3,:3],axis=2))))
    angle_change=float(np.max(np.abs(angles-np.asarray(before['deformation']['joint_angles']))))
    oldroot=np.asarray(before['entity_to_world']);newroot=np.asarray(after['entity_to_world'])
    rotation_error=float(np.max(np.abs(newroot[:,:3,:3]-oldroot[:,:3,:3])))
    shared_root=bool(np.allclose(newroot,newroot[0],atol=1e-6))
    passed=transform_error<=2e-5 and size_error<=2e-5 and rotation_error<=1e-6 and shared_root
    return dict(passed=passed,local_reconstruction_error=transform_error,part_size_error=size_error,
                root_rotation_error=rotation_error,shared_root=shared_root,max_angle_change_deg=float(np.rad2deg(angle_change)))


def calibrate(source,out,expected_action,visibility_policy='none'):
    if visibility_policy not in ('none','source_positive'):raise ValueError('Unknown coupled visibility policy')
    from scene_baseline.scene import load_scene
    from scene_baseline.storage import reference,write_json,new_run
    from scene_baseline.fit_scene_v21 import fit
    from scene_baseline.support_contact import contact_constraints,_height_extrema
    from scene_baseline.review_scene_v16 import review
    from scene_baseline.component_quality import evaluate as components
    from action_preservation import hinge_reports,summary
    from component_states import evaluate as states
    from audit_joint_visibility import evaluate as visibility
    from quality import component_contract
    out=new_run(out);scene,_,_=load_scene(source);input_ref=reference(source)
    source_action=summary(hinge_reports(scene,expected_action,source=True))
    if not source_action['passed']:raise ValueError('Frozen source action evidence failed; cannot repair it with a fitted trajectory')
    proposal,selected,parents,optimized=proposal_policy(scene)
    contacts=contact_constraints(proposal,selected,optimized=optimized)
    write_json(out/'preflight.json',dict(input=input_ref,contacts=contacts,source_action=source_action,code=reference(__file__),visibility_policy=visibility_policy))
    folder=new_run(out/'proposal');write_json(folder/'scene.json',proposal)
    fit(folder/'scene.json',out/'fit',steps=400,resolution=96,device='cuda',lr=.002,entity_ids=sorted(optimized),
        joint_visibility=True,term_weights={'depth_order':20.},enforce_support_contacts=True,
        source_positive_constraints=visibility_policy=='source_positive')
    result,_,_=load_scene(out/'fit/scene.json');original={e['id']:e for e in scene['entities']};checks=[]
    for entity in result['entities']:
        if entity['id'] in selected:
            invariant=joint_only_invariant(original[entity['id']],entity)
            if not invariant['passed']:raise ValueError('Coupled calibration changed geometry beyond the declared joint/root variables')
            contact=contacts[entity['id']];parent=next(e for e in result['entities'] if e['id']==contact['parent'])
            normal=np.asarray(contact['normal']);delta=np.asarray(parent['entity_to_world'])[0,:3,3]-np.asarray(original[parent['id']]['entity_to_world'])[0,:3,3]
            if not np.allclose(delta,normal*(delta@normal),atol=1e-6):raise ValueError('Support moved outside its observed normal subspace')
            roots=np.asarray(entity['entity_to_world']);gap=float(np.max(np.abs(roots[:,:3,3]@normal-contact['root_height']-delta@normal)))
            if gap>1e-6:raise ValueError('Coupled calibration broke exact base/support contact')
            actual_bottom,_=_height_extrema(entity,normal,roots[0])
            actual_gap=float(np.max(np.abs(roots[:,:3,3]@normal+actual_bottom-contact['support_plane_height']-delta@normal)))
            if actual_gap>2e-5:raise ValueError('Actual articulated surfaces broke the proven support envelope')
            checks.append(dict(entity=entity['id'],contact_max_error=gap,actual_surface_contact_max_error=actual_gap,**invariant))
        if entity['id'] in parents:
            before=original[entity['id']]
            if not np.allclose([p['canonical_to_entity'] for p in entity['parts']],[p['canonical_to_entity'] for p in before['parts']],atol=2e-5):
                raise ValueError('Coupled calibration changed support shape')
            if not np.allclose(np.asarray(entity['entity_to_world'])[:,:3,:3],np.asarray(before['entity_to_world'])[:,:3,:3],atol=1e-6):
                raise ValueError('Coupled calibration changed support orientation')
    whole=review(source,out/'fit/scene.json',out/'quality_review')
    comp=components(out/'fit/scene.json',out/'components.json')
    critical=states(out/'fit/scene.json',out/'components.json');write_json(out/'component_states.json',critical)
    joint=visibility(out/'fit/scene.json');write_json(out/'joint_visibility.json',joint)
    proxy_action=summary(hinge_reports(result,expected_action))
    gates=dict(whole_scene=not whole['issues'],component_average=component_contract(comp['summary'])['passed'],
               critical_states=critical['passed'],joint_visibility=joint['passed'],source_action=source_action['passed'],proxy_action=proxy_action['passed'])
    if visibility_policy=='source_positive':
        from scene_baseline.storage import read_json
        constraint_report=read_json(out/'fit/source_visibility_constraints.json')
        if constraint_report['scene']!=reference(out/'fit/scene.json'):raise ValueError('Optimizer constraints belong to another proposal')
        gates['optimizer_source_positive']=constraint_report['passed']
    if reference(source)!=input_ref:raise ValueError('Frozen source geometry changed')
    report=dict(input=input_ref,proposal=reference(out/'fit/scene.json'),code=reference(__file__),
                status='calibration_constraints_pass' if all(gates.values()) else 'rejected_joint_calibration',gates=gates,
                checks=checks,whole_scene_issues=whole['issues'],critical_issues=critical['issues'],
                visibility_policy=visibility_policy,
                source_action=source_action,proxy_action=proxy_action,training_accepted=False,
                policy='Existing400-step joint scene optimizer with shared root and joint. Shapes, support contact/orientation and base objective weights/thresholds unchanged. Optional explicit source-positive per-frame inequalities. No final human fit, package or provider call.')
    write_json(out/'calibration.json',report)
    print('JOINT_CALIBRATION',report['status'],gates,flush=True)
    return report


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--scene',required=True);ap.add_argument('--out',required=True);ap.add_argument('--expected-action',required=True,choices=['open_hold','close_hold','open_close'])
    ap.add_argument('--visibility-policy',choices=['none','source_positive'],default='none')
    args=ap.parse_args();calibrate(args.scene,args.out,args.expected_action,args.visibility_policy)
