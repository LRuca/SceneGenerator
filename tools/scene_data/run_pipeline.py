"""Run generic stages to one agent review handoff, without automatic retries.

Only successful immutable stage artifacts may be resumed. Failed stages need a
new revision directory; they are never overwritten or silently retried.
"""
import argparse,json,subprocess,sys
from code_snapshot import freeze_code,snapshot_environment
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--recipe',required=True);ap.add_argument('--out',required=True);ap.add_argument('--reuse-source');reuse=ap.add_mutually_exclusive_group();reuse.add_argument('--reuse-observations',action='store_true');reuse.add_argument('--reuse-geometry',action='store_true');ap.add_argument('--resume',action='store_true')
 ap.add_argument('--review-policy',choices=['agent','metric_legacy'],default='agent');ap.add_argument('--revision-parent');ap.add_argument('--spatial-hypotheses');ap.add_argument('--interaction-hypotheses');ap.add_argument('--structure-hypotheses');ap.add_argument('--candidate-selection');ap.add_argument('--until',choices=['source','geometry','masks','model'],default='model',help='Stop after this stage');a=ap.parse_args()
 if a.candidate_selection and a.review_policy!='agent':ap.error('Candidate selection requires agent review')
 if a.spatial_hypotheses and a.review_policy!='agent':ap.error('Spatial hypotheses require agent review')
 if a.interaction_hypotheses and a.review_policy!='agent':ap.error('Interaction hypotheses require agent review')
 if a.structure_hypotheses and a.review_policy!='agent':ap.error('Structure hypotheses require agent review')
 if (a.reuse_geometry or a.reuse_observations) and not a.reuse_source:ap.error('Geometry/observation reuse requires --reuse-source')
 a.recipe=str(Path(a.recipe).resolve());recipe=json.loads(Path(a.recipe).read_text());out=Path(a.out).resolve()
 if a.revision_parent:
  if a.review_policy!='agent' or not a.reuse_source:raise ValueError('Agent repair must explicitly reuse its parent source')
  from agent_review import validate_decision,verify
  previous=validate_decision(a.revision_parent,require_accept=False)
  if previous['decision']!='revise' or previous['repair_attempt']>=1:raise ValueError('No unused agent repair')
  packet=json.loads(verify(previous['packet']).read_text())
  from agent_review import ref
  if packet['evidence']['source_video']['sha256']!=ref(Path(a.reuse_source)/'rgb.mp4')['sha256']:raise ValueError('Repair source differs from reviewed source')
 from runner import GAFU
 if not out.is_relative_to(GAFU):raise ValueError('Output outside workspace')
 out.mkdir(parents=True,exist_ok=True)
 spatial=out/'spatial_hypotheses.json'
 if a.spatial_hypotheses:
  supplied=Path(a.spatial_hypotheses).read_bytes()
  if spatial.exists() and spatial.read_bytes()!=supplied:raise ValueError('Spatial hypotheses changed; use a new revision')
  if not spatial.exists():spatial.write_bytes(supplied)
 elif spatial.exists():raise ValueError('Resume must explicitly retain --spatial-hypotheses')
 interactions=out/'interaction_hypotheses.json'
 if a.interaction_hypotheses:
  supplied=Path(a.interaction_hypotheses).read_bytes()
  if interactions.exists() and interactions.read_bytes()!=supplied:raise ValueError('Interaction hypotheses changed; use a new revision')
  if not interactions.exists():interactions.write_bytes(supplied)
 elif interactions.exists():raise ValueError('Resume must explicitly retain --interaction-hypotheses')
 structure=out/'structure_hypotheses.json'
 if a.structure_hypotheses:
  supplied=Path(a.structure_hypotheses).read_bytes()
  if structure.exists() and structure.read_bytes()!=supplied:raise ValueError('Structure hypotheses changed; use a new revision')
  if not structure.exists():structure.write_bytes(supplied)
 elif structure.exists():raise ValueError('Resume must explicitly retain --structure-hypotheses')
 selection=out/'candidate_selection.json'
 if a.candidate_selection:
  supplied=Path(a.candidate_selection).read_bytes()
  if selection.exists() and selection.read_bytes()!=supplied:raise ValueError('Candidate selection changed; use a new revision')
  if not selection.exists():selection.write_bytes(supplied)
 elif selection.exists():raise ValueError('Resume must explicitly retain --candidate-selection')
 frozen=out/'recipe.json'
 if frozen.exists() and json.loads(frozen.read_text())!=recipe:raise ValueError('Recipe changed; choose a new output revision')
 policy_path=out/'review_policy.json';policy={'policy':a.review_policy,'revision_parent':str(Path(a.revision_parent).resolve()) if a.revision_parent else None}
 if policy_path.exists() and json.loads(policy_path.read_text())!=policy:raise ValueError('Cannot resume a different review policy or repair lineage')
 if (out/'result.json').exists() and not policy_path.exists():raise ValueError('Historical result needs a separate review revision; do not inherit its acceptance')
 snapshot,_=freeze_code(out,ROOT)
 runtime_root=snapshot/'tools/scene_data';stage_env=snapshot_environment(snapshot)
 logs=out/'logs';logs.mkdir(exist_ok=True)
 run=out/(recipe['id']+'_n50')
 artifacts={'source':run/'run.json','geometry':run/'geometry/manifest.json','masks':run/'sam/summary.json','model':out/'result.json'}
 for stage,artifact in artifacts.items():
  if artifact.exists():
   geometry_reused=a.reuse_geometry and stage=='geometry' and (out/'geometry_reuse.json').exists()
   if not a.resume and not geometry_reused and not (a.reuse_observations and stage in ('geometry','masks') and (out/'observation_reuse.json').exists()):raise FileExistsError('Existing artifact; use --resume or a new revision')
   print('RESUME',stage,flush=True)
   if stage==a.until:break
   continue
  command=[sys.executable,str(runtime_root/'runner.py'),'--recipe',a.recipe,'--out',str(out),'--stage',stage]
  command+=['--review-policy',a.review_policy]
  if a.revision_parent:command+=['--revision-parent',a.revision_parent]
  if stage=='model' and a.spatial_hypotheses:command+=['--spatial-hypotheses',str(spatial)]
  if stage=='model' and a.interaction_hypotheses:command+=['--interaction-hypotheses',str(interactions)]
  if stage=='model' and a.structure_hypotheses:command+=['--structure-hypotheses',str(structure)]
  if stage=='model' and a.candidate_selection:command+=['--candidate-selection',str(selection)]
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
  if stage==a.until:break
 if a.until!='model':
  print('PIPELINE STOPPED AFTER',a.until,flush=True);return
 result=json.loads((out/'result.json').read_text())
 print('PIPELINE RESULT',result['status'],'inspect agent_review_packet.json; no automatic retry or downstream submission',flush=True)

if __name__=='__main__':main()
