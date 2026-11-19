"""Single coupled calibration per frozen input, through independent hard gates."""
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
    out=workspace/'sceneblocker/scene_data_runs/joint_calibration_066'
    protocol=json.loads(Path(__file__).with_name('experiment.json').read_text())
    out.mkdir(exist_ok=False);snapshot,record=freeze_code(out,root/'tools/scene_data')
    write(out/'experiment.json',protocol);write(out/'execution_binding.json',dict(commit=record['commit'],driver=ref(Path(__file__))))
    env=snapshot_environment(snapshot);env['PYTHONPATH']=str(snapshot/'tools/scene_data')+os.pathsep+env['PYTHONPATH'];env['CUDA_VISIBLE_DEVICES']='0'
    summary={}
    for item in protocol['inputs']:
        scene=Path(item['scene']);recipe=Path(item['recipe']);name=scene.parent.name;before=dict(scene=ref(scene),recipe=ref(recipe));dest=out/name
        expected=json.loads(recipe.read_text())['expected_action']
        with (out/(name+'.log')).open('x') as log:
            result=subprocess.run([sys.executable,str(snapshot/'tools/scene_data/calibrate_joint_state.py'),
                '--scene',str(scene),'--out',str(dest),'--expected-action',expected],env=env,cwd=snapshot,stdout=log,stderr=subprocess.STDOUT)
        if before!=dict(scene=ref(scene),recipe=ref(recipe)):raise ValueError('Frozen inputs changed')
        if result.returncode:raise RuntimeError('Calibration execution failed; preserve output and log; do not relaunch')
        report=json.loads((dest/'calibration.json').read_text())
        summary[name]=dict(status=report['status'],gates=report['gates'],report=ref(dest/'calibration.json'),inputs=before)
        print('CHECKED',name,report['status'],report['gates'],flush=True)
    write(out/'summary.json',dict(cases=summary,source_calls=0,solver_calls=0,calibration_fit_calls=len(summary),final_fit_calls=0,seedance_calls=0,
        proceed_to_full_pipeline=all(row['status']=='calibration_constraints_pass' for row in summary.values()),training_accepted=False))


if __name__=='__main__':main()
