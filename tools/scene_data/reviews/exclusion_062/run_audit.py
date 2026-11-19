"""One read-only exclusion check on each terminal run, using frozen code."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
GAFU=Path('/home/tione/notebook/home/keithanwang/vlm-vla/gafu')
ROOT=GAFU/'sceneblocker/SceneGenerator_worktrees/general-scene-data'
RUNS=GAFU/'sceneblocker/scene_data_runs';OUT=RUNS/'exclusion_062'


def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,data):
    with path.open('x') as stream:json.dump(data,stream,indent=2)


def main():
    sys.path.insert(0,str(ROOT/'tools/scene_data'))
    from code_snapshot import freeze_code,snapshot_environment
    protocol=json.loads((ROOT/'tools/scene_data/reviews/exclusion_062/experiment.json').read_text());inputs=[]
    for sub in protocol['inputs']:
        origin=RUNS/sub
        if not (origin/'result.json').exists():raise ValueError('Input not terminal')
        scene=next((origin/file for file in ['fit/scene.json','rigid_calibration/fit/scene.json','initial/scene.json'] if (origin/file).exists()),None)
        if scene is None:raise ValueError('No executed scene')
        inputs.append((sub,origin,scene))
    OUT.mkdir(exist_ok=False);snapshot,record=freeze_code(OUT,ROOT)
    env=snapshot_environment(snapshot);env['PYTHONPATH']=str(snapshot/'tools/scene_data')+os.pathsep+env['PYTHONPATH']
    write(OUT/'experiment.json',protocol);write(OUT/'execution_binding.json',dict(commit=record['commit'],driver=ref(Path(__file__))))
    summary={}
    for sub,origin,scene in inputs:
        before=dict(scene=ref(scene),original_result=ref(origin/'result.json'));label=sub.replace('/','_');out=OUT/(label+'.json')
        command=[sys.executable,str(snapshot/'tools/scene_data/audit_foreground_exclusion.py'),'--scene',str(scene),'--out',str(out)]
        with (OUT/(label+'.log')).open('x') as log:subprocess.run(command,env=env,cwd=snapshot,stdout=log,stderr=subprocess.STDOUT,check=True)
        if before!=dict(scene=ref(scene),original_result=ref(origin/'result.json')):raise ValueError('Read-only audit changed input')
        result=json.loads(out.read_text());known=[r for r in result['frames'] if r['known']]
        summary[sub]=dict(inputs=before,inputs_unchanged=True,report=ref(out),passed=result['passed'],known_frames=result['known_frames'],
                          issue_frames=[r['frame'] for r in result['issues']],worst=max(known,key=lambda r:r['fraction']) if known else None)
        print('EXCLUSION AUDIT',sub,result['passed'],result['known_frames'],flush=True)
    write(OUT/'summary.json',dict(cases=summary,commit=record['commit'],training_accepted=False))


if __name__=='__main__':main()
