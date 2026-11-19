"""Generic frozen-observation regression driver; never regenerates inputs."""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
from runner import GAFU
from code_snapshot import freeze_code,snapshot_environment
ROOT=Path(__file__).resolve().parents[2]
RUNS=GAFU/'sceneblocker/scene_data_runs'


def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,data):
    with path.open('x') as stream:json.dump(data,stream,indent=2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();out=Path(args.out).resolve();protocol=Path(args.protocol).resolve()
    if not out.is_relative_to(RUNS):raise ValueError('Regression output outside run workspace')
    experiment=json.loads(protocol.read_text());origins=[(RUNS/sub).resolve() for sub in experiment['inputs']]
    hinge_model=experiment.get('hinge_evidence_model')
    if hinge_model is not None and hinge_model not in ('legacy','shared_surface','joint_visibility'):raise ValueError('Unsupported shared regression model')
    if not origins or len(set(origins))!=len(origins) or any(not p.is_relative_to(RUNS) for p in origins):raise ValueError('Invalid fixed inputs')
    out.mkdir(exist_ok=False);snapshot,code=freeze_code(out,ROOT)
    env=snapshot_environment(snapshot);env['CUDA_VISIBLE_DEVICES']='0'
    write(out/'experiment.json',experiment);write(out/'execution_binding.json',dict(code_commit=code['commit'],driver=ref(Path(__file__)),protocol=ref(protocol)))
    summaries={};recipes=out/'recipes';recipes.mkdir()
    for origin in origins:
        sub=origin.relative_to(RUNS).as_posix();label=sub.replace('/','_');dest=out/label
        recipe=json.loads((origin/'recipe.json').read_text());source=origin/(recipe['id']+'_n50')
        selected_recipe=origin/'recipe.json'
        if hinge_model is not None:
            recipe['hinge_evidence_model']=hinge_model;selected_recipe=recipes/(label+'.json');write(selected_recipe,recipe)
        paths={name:origin/name for name in ['recipe.json','plan.json','initial/scene.json','fit/scene.json','result.json'] if (origin/name).exists()}
        paths.update({('source/'+name):source/name for name in ['rgb.npy','run.json','geometry/manifest.json','sam/summary.json']})
        before={k:ref(v) for k,v in paths.items()}
        command=[sys.executable,str(snapshot/'tools/scene_data/run_pipeline.py'),'--recipe',str(selected_recipe),'--out',str(dest),'--reuse-source',str(source),'--reuse-observations']
        start=time.monotonic()
        with (out/(label+'.log')).open('x') as log:result=subprocess.run(command,cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT)
        elapsed=time.monotonic()-start
        if before!={k:ref(v) for k,v in paths.items()}:raise ValueError('Original evidence changed')
        stages=[json.loads(p.read_text())['stage'] for p in (dest/'executions').glob('*.json')]
        if set(stages)&{'geometry','masks'}:raise ValueError('Parser unexpectedly executed')
        output=dest/'result.json';record=json.loads(output.read_text()) if output.exists() else dict(status='failed_execution')
        summaries[sub]=dict(returncode=result.returncode,elapsed_seconds=elapsed,status=record['status'],
                            inputs=before,inputs_unchanged=True,executed_stages=stages,result=ref(output) if output.exists() else None,training_accepted=False)
        write(dest/'regression_receipt.json',summaries[sub]);print('FIXED REGRESSION',sub,record['status'],round(elapsed,2),flush=True)
    write(out/'summary.json',dict(cases=summaries,code_commit=code['commit'],source_generation_calls=0,geometry_prediction_calls=0,segmentation_calls=0,seedance_calls=0,training_accepted=False))


if __name__=='__main__':main()
