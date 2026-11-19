"""Run all generic stages to the visual gate, without per-case agent orchestration.

Only successful immutable stage artifacts may be resumed. Failed stages need a
new revision directory; they are never overwritten or silently retried.
"""
import argparse,json,subprocess,sys
from code_snapshot import freeze_code,snapshot_environment
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--recipe',required=True);ap.add_argument('--out',required=True);ap.add_argument('--reuse-source');reuse=ap.add_mutually_exclusive_group();reuse.add_argument('--reuse-observations',action='store_true');reuse.add_argument('--reuse-geometry',action='store_true');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
 if (a.reuse_geometry or a.reuse_observations) and not a.reuse_source:ap.error('Geometry/observation reuse requires --reuse-source')
 a.recipe=str(Path(a.recipe).resolve());recipe=json.loads(Path(a.recipe).read_text());out=Path(a.out).resolve()
 from runner import GAFU
 if not out.is_relative_to(GAFU):raise ValueError('Output outside workspace')
 out.mkdir(parents=True,exist_ok=True)
 frozen=out/'recipe.json'
 if frozen.exists() and json.loads(frozen.read_text())!=recipe:raise ValueError('Recipe changed; choose a new output revision')
 snapshot,_=freeze_code(out,ROOT)
 runtime_root=snapshot/'tools/scene_data';stage_env=snapshot_environment(snapshot)
 logs=out/'logs';logs.mkdir(exist_ok=True)
 run=out/(recipe['id']+'_n50')
 artifacts={'source':run/'run.json','geometry':run/'geometry/manifest.json','masks':run/'sam/summary.json','model':out/'result.json'}
 for stage,artifact in artifacts.items():
  if artifact.exists():
   geometry_reused=a.reuse_geometry and stage=='geometry' and (out/'geometry_reuse.json').exists()
   if not a.resume and not geometry_reused and not (a.reuse_observations and stage in ('geometry','masks') and (out/'observation_reuse.json').exists()):raise FileExistsError('Existing artifact; use --resume or a new revision')
   print('RESUME',stage,flush=True);continue
  command=[sys.executable,str(runtime_root/'runner.py'),'--recipe',a.recipe,'--out',str(out),'--stage',stage]
  if stage=='source' and a.reuse_source:command+=['--reuse-source',a.reuse_source]
  if stage=='source' and a.reuse_observations:command+=['--reuse-observations']
  if stage=='source' and a.reuse_geometry:command+=['--reuse-geometry']
  try:
   with (logs/(stage+'.log')).open('x') as log:
    print('RUN',stage,flush=True);subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=snapshot,env=stage_env)
   if not artifact.exists():raise RuntimeError('Missing stage artifact: '+stage)
  except (subprocess.CalledProcessError,RuntimeError) as exc:
   with (out/'pipeline_failure.json').open('x') as failure:
    json.dump({'status':'failed_stage','stage':stage,'error_type':type(exc).__name__,'reason':str(exc),'returncode':getattr(exc,'returncode',None),'log':str(logs/(stage+'.log')),'seedance_submission_allowed':False},failure,indent=2)
   raise
 result=json.loads((out/'result.json').read_text())
 print('PIPELINE RESULT',result['status'],'visual acceptance and downstream checks remain separate',flush=True)

if __name__=='__main__':main()
