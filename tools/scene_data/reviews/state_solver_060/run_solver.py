"""One-factor first-hit-statistic comparison without heavy pipeline repeats."""
import hashlib,json,os,subprocess,sys
from pathlib import Path

GAFU=Path('/home/tione/notebook/home/keithanwang/vlm-vla/gafu')
ROOT=GAFU/'sceneblocker/SceneGenerator_worktrees/general-scene-data'
RUNS=GAFU/'sceneblocker/scene_data_runs';OUT=RUNS/'state_solver_060'


def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,data):
    with path.open('x') as stream:json.dump(data,stream,indent=2)


def worker(origin,out):
    import numpy as np
    from scene_baseline.scene import load_scene,points_for_mask
    from scene_baseline.storage import verify,read_json
    from scene_baseline.hinge_surface_v24 import solve_hinge
    from quality import motion_contract,hinge_evidence_contract
    before={name:ref(origin/name) for name in ['initial/scene.json','plan.json','recipe.json','result.json']}
    scene,_,a=load_scene(origin/'initial/scene.json');plan=read_json(origin/'plan.json');recipe=read_json(origin/'recipe.json')
    if plan['geometry']!=scene['geometry_manifest']:raise ValueError('Cross-source plan')
    def mask(binding):
        doc=read_json(verify(binding['manifest']))
        if doc['geometry_manifest']!=scene['geometry_manifest'] or doc['data']!=binding['data']:raise ValueError('Cross-source observations')
        with np.load(verify(binding['data'])) as z:return z['masks'][z['ids'].tolist().index(binding['candidate'])].copy()
    reports={}
    for e in scene['entities']:
        if e.get('deformation',{}).get('joint_names')!=['lid_hinge']:continue
        spec=next(s for s in plan['entities'] if s['id']==e['id'])
        visible=mask(spec['lid_observation'])&mask(spec['observation']);_,points=points_for_mask(a,visible,max_points=400)
        lid=np.array(e['deformation']['part_to_entity'])[0,e['deformation']['part_ids'].index('lid')]
        width,_,length=np.linalg.norm(lid[:3,:3],axis=0)
        left=np.array(next(p for p in e['parts'] if p['id']=='left')['canonical_to_entity']);height=np.linalg.norm(left[:3,1])
        bottom=np.array(next(p for p in e['parts'] if p['id']=='bottom')['canonical_to_entity']);wall_thickness=np.linalg.norm(bottom[:3,1])
        values,side,report=solve_hinge(points,visible,np.array(e['entity_to_world']),width,height,length,wall_thickness,a)
        old=e['initialization']['hinge_sequence'];oldcheck=motion_contract(old['angles_deg'],recipe['expected_action'])
        check=motion_contract(report['angles_deg'],recipe['expected_action']);coverage=hinge_evidence_contract(report['angles_deg'],report['observed_frames'])
        reports[e['id']]=dict(previous=old,new=report,previous_action=oldcheck,new_action=check,observation_coverage=coverage,
                             max_angle_change_deg=float(np.max(np.abs(np.array(old['angles_deg'])-np.array(report['angles_deg'])))))
    if before!={name:ref(origin/name) for name in before}:raise ValueError('Frozen input changed')
    result=dict(inputs=before,inputs_unchanged=True,entities=reports,training_accepted=False)
    write(out,result);print(origin.name,[(k,v['new_action']['passed'],v['new_action']['issues']) for k,v in reports.items()],flush=True)


def main():
    if len(sys.argv)>1:
        worker(Path(sys.argv[1]),Path(sys.argv[2]));return
    sys.path.insert(0,str(ROOT/'tools/scene_data'))
    from code_snapshot import freeze_code,snapshot_environment
    OUT.mkdir(exist_ok=False);snapshot,record=freeze_code(OUT,ROOT)
    env=snapshot_environment(snapshot);env['PYTHONPATH']=str(snapshot/'tools/scene_data')+os.pathsep+env['PYTHONPATH']
    protocol=json.loads((ROOT/'tools/scene_data/reviews/state_solver_060/experiment.json').read_text())
    write(OUT/'experiment.json',protocol);write(OUT/'execution_binding.json',dict(commit=record['commit'],driver=ref(Path(__file__))))
    for sub in protocol['inputs']:
        name=Path(sub).name
        with (OUT/(name+'.log')).open('x') as log:
            subprocess.run([sys.executable,str(snapshot/'tools/scene_data/reviews/state_solver_060/run_solver.py'),str(RUNS/sub),str(OUT/(name+'.json'))],cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('SOLVED',name,flush=True)


if __name__=='__main__':main()
