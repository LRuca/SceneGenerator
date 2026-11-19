"""Freeze one preregistered coupled-calibration comparison and preserve failures."""
import argparse,hashlib,json,os,subprocess,sys,traceback
from pathlib import Path


def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--protocol',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();out=Path(args.out).resolve();root=Path(__file__).resolve().parents[2]
    from code_snapshot import freeze_code,snapshot_environment
    workspace=Path(os.environ.get('SCENE_DATA_WORKSPACE','/home/tione/notebook/home/keithanwang/vlm-vla/gafu')).resolve()
    protocol_path=Path(args.protocol).resolve();protocol=json.loads(protocol_path.read_text())
    visibility_policy=protocol.get('visibility_policy','none')
    if visibility_policy not in ('none','source_positive'):raise ValueError('Unsupported common visibility policy')
    if not out.is_relative_to(workspace):raise ValueError('Output outside configured workspace')
    inputs=[(Path(item['scene']).resolve(),Path(item['recipe']).resolve()) for item in protocol['inputs']]
    if not inputs or len({s.parent.name for s,_ in inputs})!=len(inputs):raise ValueError('Missing or duplicate calibration inputs')
    if any(not p.is_relative_to(workspace) for pair in inputs for p in pair):raise ValueError('Input outside configured workspace')
    out.mkdir(exist_ok=False);snapshot,record=freeze_code(out,root/'tools/scene_data')
    write(out/'experiment.json',protocol);write(out/'execution_binding.json',dict(commit=record['commit'],driver=ref(Path(__file__)),protocol=ref(protocol_path)))
    env=snapshot_environment(snapshot);env['PYTHONPATH']=str(snapshot/'tools/scene_data')+os.pathsep+env['PYTHONPATH'];env['CUDA_VISIBLE_DEVICES']='0'
    summary={};failure=None
    try:
        for scene,recipe in inputs:
            name=scene.parent.name;dest=out/name;before=dict(scene=ref(scene),recipe=ref(recipe))
            expected=json.loads(recipe.read_text())['expected_action']
            with (out/(name+'.log')).open('x') as log:
                result=subprocess.run([sys.executable,str(snapshot/'tools/scene_data/calibrate_joint_state.py'),
                    '--scene',str(scene),'--out',str(dest),'--expected-action',expected,'--visibility-policy',visibility_policy],env=env,cwd=snapshot,stdout=log,stderr=subprocess.STDOUT)
            if before!=dict(scene=ref(scene),recipe=ref(recipe)):raise ValueError('Frozen inputs changed')
            if result.returncode:
                summary[name]=dict(status='failed_execution',returncode=result.returncode,inputs=before,log=ref(out/(name+'.log')))
                raise RuntimeError('Calibration execution failed; stop without relaunch')
            report=json.loads((dest/'calibration.json').read_text())
            summary[name]=dict(status=report['status'],gates=report['gates'],report=ref(dest/'calibration.json'),inputs=before)
            print('CHECKED',name,report['status'],report['gates'],flush=True)
    except Exception as exc:
        failure=dict(reason=str(exc),traceback=traceback.format_exc());write(out/'execution_failure.json',failure)
        raise
    finally:
        write(out/'summary.json',dict(cases=summary,planned_calibrations=len(inputs),failure=failure,source_calls=0,solver_calls=0,
            calibration_fit_calls=sum((out/s.parent.name/'fit/audit.json').is_file() for s,_ in inputs),final_fit_calls=0,seedance_calls=0,
            proceed_to_full_pipeline=failure is None and len(summary)==len(inputs) and all(row['status']=='calibration_constraints_pass' for row in summary.values()),training_accepted=False))


if __name__=='__main__':main()
