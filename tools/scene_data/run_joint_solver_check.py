"""One solver-only comparison per frozen initial scene, with no fitting or generation."""
import argparse, copy, hashlib, json, os, subprocess, sys, time
from pathlib import Path


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,data):
    with Path(path).open('x') as stream:json.dump(data,stream,indent=2,allow_nan=False)


def worker(origin,out):
    import numpy as np
    from scene_baseline.scene import load_scene,points_for_mask
    from scene_baseline.storage import verify,read_json
    from scene_baseline.hinge_surface_v24 import solve_hinge,lid_matrix
    from scene_baseline.joint_visibility import constraints_for,VisibilityUnresolved
    from quality import motion_contract,hinge_evidence_contract
    from audit_foreground_exclusion import evaluate as exclusion
    out.mkdir(exist_ok=False)
    files=['initial/scene.json','plan.json','recipe.json','result.json']
    before={name:ref(origin/name) for name in files}
    scene,_,bundle=load_scene(origin/'initial/scene.json')
    plan=read_json(origin/'plan.json');recipe=read_json(origin/'recipe.json')
    if plan['geometry']!=scene['geometry_manifest']:raise ValueError('Cross-source plan')
    source_doc=read_json(verify(scene['masks_manifest']))
    if source_doc['geometry_manifest']!=scene['geometry_manifest']:raise ValueError('Cross-source ownership masks')
    with np.load(verify(source_doc['data'])) as z:
        owner_masks=z['masks'];ids=z['ids'].tolist()
    def mask(binding):
        doc=read_json(verify(binding['manifest']))
        if doc['geometry_manifest']!=scene['geometry_manifest'] or doc['data']!=binding['data']:
            raise ValueError('Cross-source component binding')
        with np.load(verify(binding['data'])) as z:
            return z['masks'][z['ids'].tolist().index(binding['candidate'])].copy()
    initialized={e['id']:e for e in scene['entities']};proposed=copy.deepcopy(scene);results={}
    for e in proposed['entities']:
        if e.get('deformation',{}).get('joint_names')!=['lid_hinge']:continue
        spec=next(s for s in plan['entities'] if s['id']==e['id'])
        visible=mask(spec['lid_observation'])&mask(spec['observation'])
        _,points=points_for_mask(bundle,visible,max_points=400)
        state=e['deformation'];lid_index=state['part_ids'].index('lid')
        local=np.asarray(state['part_to_entity'],float)
        width,_,length=np.linalg.norm(local[0,lid_index,:3,:3],axis=0)
        left=np.asarray(next(p for p in e['parts'] if p['id']=='left')['canonical_to_entity'])
        bottom=np.asarray(next(p for p in e['parts'] if p['id']=='bottom')['canonical_to_entity'])
        height=np.linalg.norm(left[:3,1]);wall=np.linalg.norm(bottom[:3,1])
        constraints=constraints_for(e['id'],owner_masks[ids.index(e['id'])],initialized,scene.get('relations',[]),mask)
        previous=e['initialization']['hinge_sequence'];start=time.monotonic()
        result=dict(previous=previous,previous_action=motion_contract(previous['angles_deg'],recipe['expected_action']),
                    observed_components=[c['component'] for c in constraints])
        try:
            values,side,report=solve_hinge(points,visible,np.asarray(e['entity_to_world']),width,height,length,wall,bundle,
                                          visibility_constraints=constraints)
        except VisibilityUnresolved as exc:
            result.update(status='unresolved_joint_visibility',report=exc.report)
        else:
            for t,theta in enumerate(values):local[t,lid_index]=lid_matrix(width,report['lid_thickness'],length,height,theta,side)
            state['part_to_entity']=local.tolist();state['joint_angles']=values[:,None].tolist()
            state['state_source']=['fixed_observation_joint_visibility_solver_diagnostic']*len(values)
            e['parts'][lid_index]['canonical_to_entity']=local[0,lid_index].tolist()
            e['initialization']['hinge_sequence']=report
            action=motion_contract(report['angles_deg'],recipe['expected_action'])
            coverage=hinge_evidence_contract(report['angles_deg'],report['observed_frames'])
            passed=action['passed'] and coverage['passed'] and report['joint_visibility']['passed']
            result.update(status='solver_constraints_pass' if passed else 'rejected_solver_action_evidence',
                          report=report,action=action,observation_coverage=coverage)
        result['elapsed_seconds']=time.monotonic()-start;results[e['id']]=result
    if not results:raise ValueError('No observed hinge to check')
    if all(row['status']=='solver_constraints_pass' for row in results.values()):
        proposed['stage']='solver_only_diagnostic_not_fitted_or_visually_accepted'
        write(out/'proposed_scene.json',proposed)
        independent=exclusion(out/'proposed_scene.json');write(out/'foreground_exclusion.json',independent)
        overall='solver_constraints_pass' if independent['passed'] else 'rejected_independent_foreground_exclusion'
    else:overall='stopped_at_solver'
    if before!={name:ref(origin/name) for name in files}:raise ValueError('Frozen inputs changed')
    write(out/'result.json',dict(status=overall,inputs=before,geometry=scene['geometry_manifest'],entity_masks=scene['masks_manifest'],
                                inputs_unchanged=True,entities=results,training_accepted=False,
                                scope='Existing initial geometry held fixed; only the common joint state solver runs. No fresh initialization, root calibration, human fit, source/parser/provider calls, visual acceptance or transfer claim.'))
    print('JOINT_SOLVER',origin.name,overall,[(k,v['status']) for k,v in results.items()],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--protocol');ap.add_argument('--out',required=True)
    ap.add_argument('--origin',help='Internal frozen worker entry point')
    args=ap.parse_args();out=Path(args.out).resolve()
    if args.origin:
        worker(Path(args.origin).resolve(),out);return
    if not args.protocol:ap.error('--protocol is required')
    from code_snapshot import freeze_code,snapshot_environment
    root=Path(__file__).resolve().parents[2]
    workspace=Path(os.environ.get('SCENE_DATA_WORKSPACE','/home/tione/notebook/home/keithanwang/vlm-vla/gafu')).resolve()
    protocol_path=Path(args.protocol).resolve();protocol=json.loads(protocol_path.read_text())
    if protocol.get('hinge_evidence_model')!='joint_visibility':raise ValueError('One explicit joint visibility policy required for the entire comparison')
    origins=[Path(p).resolve() for p in protocol['initializations']]
    if not out.is_relative_to(workspace) or any(not p.is_relative_to(workspace) for p in origins):
        raise ValueError('All data paths must remain in the configured workspace')
    if len(origins)!=len(set(origins)):raise ValueError('Duplicate experiment inputs')
    out.mkdir(exist_ok=False);snapshot,record=freeze_code(out,root/'tools/scene_data')
    write(out/'experiment.json',protocol)
    write(out/'execution_binding.json',dict(commit=record['commit'],protocol=ref(protocol_path),driver=ref(__file__)))
    env=snapshot_environment(snapshot);env['PYTHONPATH']=str(snapshot/'tools/scene_data')+os.pathsep+env['PYTHONPATH']
    summary={}
    for origin in origins:
        label=origin.name;target=out/label
        if label in summary:raise ValueError('Duplicate output labels')
        with (out/(label+'.log')).open('x') as log:
            subprocess.run([sys.executable,str(snapshot/'tools/scene_data/run_joint_solver_check.py'),
                            '--origin',str(origin),'--out',str(target)],cwd=snapshot,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((target/'result.json').read_text())
        summary[label]=dict(status=result['status'],result=ref(target/'result.json'))
        print('CHECKED',label,result['status'],flush=True)
    write(out/'summary.json',dict(cases=summary,planned_solver_calls=len(origins),source_calls=0,
                                 geometry_calls=0,segmentation_calls=0,fitting_calls=0,seedance_calls=0,
                                 training_accepted=False))


if __name__=='__main__':main()
