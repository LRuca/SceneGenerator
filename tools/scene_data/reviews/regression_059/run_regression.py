"""One frozen observation regression per case; no new video or parser calls."""
import hashlib,json,subprocess,sys,time
from pathlib import Path

GAFU=Path('/home/tione/notebook/home/keithanwang/vlm-vla/gafu')
ROOT=GAFU/'sceneblocker/SceneGenerator_worktrees/general-scene-data'
RUNS=GAFU/'sceneblocker/scene_data_runs'
OUT=RUNS/'regression_059'


def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,data):
    with path.open('x') as stream:json.dump(data,stream,indent=2)


def main():
    sys.path.insert(0,str(ROOT/'tools/scene_data'))
    from code_snapshot import freeze_code,snapshot_environment
    OUT.mkdir(exist_ok=False);snapshot,record=freeze_code(OUT,ROOT)
    env=snapshot_environment(snapshot);env['CUDA_VISIBLE_DEVICES']='0'
    protocol=ROOT/'tools/scene_data/reviews/regression_059/experiment.json'
    experiment=json.loads(protocol.read_text());write(OUT/'experiment.json',experiment)
    write(OUT/'execution_binding.json',dict(code_commit=record['commit'],driver=ref(Path(__file__)),protocol=ref(OUT/'experiment.json')))
    results={}
    for sub in experiment['inputs']:
        origin=RUNS/sub;label=sub.replace('/','_');dest=OUT/label
        recipe=json.loads((origin/'recipe.json').read_text());source=origin/(recipe['id']+'_n50')
        before={name:ref(origin/name) for name in ['recipe.json','plan.json','initial/scene.json','fit/scene.json','result.json']}
        command=[sys.executable,str(snapshot/'tools/scene_data/run_pipeline.py'),'--recipe',str(origin/'recipe.json'),'--out',str(dest),'--reuse-source',str(source),'--reuse-observations']
        start=time.monotonic()
        with (OUT/(label+'.log')).open('x') as log:run=subprocess.run(command,cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT)
        elapsed=time.monotonic()-start
        after={name:ref(origin/name) for name in before}
        if before!=after:raise ValueError('Original evidence changed')
        executions=[json.loads(p.read_text())['stage'] for p in (dest/'executions').glob('*.json')]
        if any(stage in executions for stage in ['geometry','masks']):raise ValueError('Parser unexpectedly executed')
        result=json.loads((dest/'result.json').read_text()) if (dest/'result.json').exists() else dict(status='failed_execution')
        scene=json.loads((dest/'initial/scene.json').read_text()) if (dest/'initial/scene.json').exists() else None
        hinges={e['id']:e['initialization']['hinge_sequence'] for e in scene['entities'] if 'hinge_sequence' in e['initialization']} if scene else {}
        results[sub]=dict(returncode=run.returncode,elapsed_seconds=elapsed,status=result['status'],result=ref(dest/'result.json') if (dest/'result.json').exists() else None,
                          input_records=before,inputs_unchanged=True,executed_stages=executions,hinge_reports=hinges,training_accepted=False)
        write(dest/'regression_receipt.json',results[sub]);print('REGRESSION',sub,result['status'],round(elapsed,2),flush=True)
    write(OUT/'summary.json',dict(cases=results,code_commit=record['commit'],source_generation_calls=0,geometry_prediction_calls=0,segmentation_calls=0,seedance_calls=0,training_accepted=False))


if __name__=='__main__':main()
