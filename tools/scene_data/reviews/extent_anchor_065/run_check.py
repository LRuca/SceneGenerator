"""Frozen geometry-only near-envelope counterfactual; no state/fitting search."""
import hashlib,json,os,subprocess,sys
from pathlib import Path


def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2)


def main():
    root=Path(__file__).resolve().parents[4]
    sys.path.insert(0,str(root/'tools/scene_data'))
    from code_snapshot import freeze_code,snapshot_environment
    workspace=Path(os.environ.get('SCENE_DATA_WORKSPACE','/home/tione/notebook/home/keithanwang/vlm-vla/gafu'))
    out=workspace/'sceneblocker/scene_data_runs/extent_anchor_065'
    protocol=json.loads(Path(__file__).with_name('experiment.json').read_text())
    out.mkdir(exist_ok=False);snapshot,record=freeze_code(out,root/'tools/scene_data')
    write(out/'experiment.json',protocol);write(out/'execution_binding.json',dict(commit=record['commit'],driver=ref(Path(__file__))))
    env=snapshot_environment(snapshot);env['PYTHONPATH']=str(snapshot/'tools/scene_data')+os.pathsep+env['PYTHONPATH']
    summary={}
    for item in protocol['inputs']:
        scene=Path(item['scene']);plan=Path(item['plan']);name=scene.parent.name;before=dict(scene=ref(scene),plan=ref(plan));dest=out/name
        with (out/(name+'.log')).open('x') as log:
            subprocess.run([sys.executable,str(snapshot/'tools/scene_data/check_amodal_extent.py'),
                            '--scene',str(scene),'--plan',str(plan),'--out',str(dest)],env=env,cwd=snapshot,stdout=log,stderr=subprocess.STDOUT,check=True)
        if before!=dict(scene=ref(scene),plan=ref(plan)):raise ValueError('Fixed inputs changed')
        result=json.loads((dest/'result.json').read_text())
        summary[name]=dict(result=ref(dest/'result.json'),critical_passed=result['critical_states_passed'],exclusion_passed=result['foreground_exclusion_passed'])
        print('CHECKED',name,summary[name],flush=True)
    write(out/'summary.json',dict(cases=summary,source_calls=0,solver_calls=0,fitting_calls=0,seedance_calls=0,training_accepted=False))


if __name__=='__main__':main()
