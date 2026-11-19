"""Frozen-code diagnostic only; never writes to any input run."""
import hashlib,json,os,subprocess,sys
from pathlib import Path

GAFU=Path('/home/tione/notebook/home/keithanwang/vlm-vla/gafu')
ROOT=GAFU/'sceneblocker/SceneGenerator_worktrees/general-scene-data'
RUNS=GAFU/'sceneblocker/scene_data_runs'
OUT=RUNS/'state_audit_058/results'


def ref(path):
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,data):
    with path.open('x') as stream:json.dump(data,stream,indent=2)


def main():
    sys.path.insert(0,str(ROOT/'tools/scene_data'))
    from code_snapshot import freeze_code,snapshot_environment
    OUT.parent.mkdir(exist_ok=True);OUT.mkdir(exist_ok=False);snapshot,record=freeze_code(OUT,ROOT)
    env=snapshot_environment(snapshot)
    env['PYTHONPATH']=str(snapshot/'tools/scene_data')+os.pathsep+env['PYTHONPATH']
    protocol=ROOT/'tools/scene_data/reviews/state_audit_058/experiment.json'
    experiment=json.loads(protocol.read_text());write(OUT/'experiment.json',experiment)
    write(OUT/'execution_binding.json',dict(code_commit=record['commit'],driver=ref(Path(__file__)),experiment=ref(OUT/'experiment.json')))
    summaries={}
    for sub in experiment['inputs']:
        origin=RUNS/sub;label=sub.replace('/','_');dest=OUT/label;dest.mkdir()
        paths={name:origin/name for name in ['fit/scene.json','plan.json','components.json','result.json']}
        before={k:ref(v) for k,v in paths.items()}
        commands=[['component_states.py','--scene',str(paths['fit/scene.json']),'--components',str(paths['components.json']),'--out',str(dest/'component_states.json')],
                  ['audit_hinge_shape.py','--scene',str(paths['fit/scene.json']),'--plan',str(paths['plan.json']),'--out',str(dest/'hinge_shape.json')]]
        for command in commands:
            with (dest/(Path(command[0]).stem+'.log')).open('x') as log:
                subprocess.run([sys.executable,str(snapshot/'tools/scene_data'/command[0]),*command[1:]],cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        after={k:ref(v) for k,v in paths.items()}
        if before!=after:raise ValueError('Read-only audit changed input')
        states=json.loads((dest/'component_states.json').read_text());shape=json.loads((dest/'hinge_shape.json').read_text())
        summaries[sub]=dict(inputs=before,inputs_unchanged=True,critical_state_passed=states['passed'],critical_state_issues=states['issues'],
                            shape_summaries=[dict(entity=e['entity'],dimensions=e['dimensions'],summaries=e['summaries']) for e in shape['entities']],
                            reports=dict(states=ref(dest/'component_states.json'),shape=ref(dest/'hinge_shape.json')))
        print('AUDITED',sub,'critical_state_passed',states['passed'],flush=True)
    write(OUT/'summary.json',dict(cases=summaries,code_commit=record['commit'],source_generation_calls=0,geometry_prediction_calls=0,segmentation_calls=0,fitting_calls=0,seedance_calls=0,training_accepted=False))


if __name__=='__main__':main()
