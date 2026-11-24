"""Recipe-driven fresh video -> observations -> scene -> fit -> quality gate.

Metric coordinates come from current-source observations and optional separately
bound agent image hypotheses. Recipes contain semantic topology/action only.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,os,subprocess,sys,uuid
from pathlib import Path
from quality import motion_contract,component_contract,observed_action_candidate,geometry_contract,hinge_evidence_contract

ROOT=Path(__file__).resolve().parent
GAFU=Path(os.environ.get('SCENE_DATA_WORKSPACE','/home/tione/notebook/home/keithanwang/vlm-vla/gafu'))
GF=GAFU/'conda/envs/geometry-forcing/bin/python';SAM=GAFU/'conda/envs/sceneblocker-sam3/bin/python'
def run(python,*args):subprocess.run([str(python),*map(str,args)],check=True)
def write(path,value):
 path=Path(path)
 with path.open('x') as f:json.dump(value,f,indent=2)
def ref(path):
 p=Path(path).resolve();return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
def binding(run_dir,entity,min_visible_frames=10):
 folder=run_dir/'sam'/entity;d=json.loads((folder/'manifest.json').read_text());manifest=ref(folder/'manifest.json')
 if d.get('status')=='blocked_observation_evidence':raise ValueError(f'Blocked observation for {entity}: {d["evidence_issue"]["issue"]}')
 if d.get('association',{}).get('passed') and d.get('resolved_observation'):
  manifest=d['resolved_observation']['manifest'];d={**d,**d['resolved_observation']}
 ids=d['candidate_ids'];index=0
 # A recorded per-entity selection resolves several SAM candidates. Without
 # one, identity is never guessed.
 selection=Path(run_dir).parent/'candidate_selection.json'
 chosen=json.loads(selection.read_text())['selections'].get(entity) if selection.is_file() else None
 if isinstance(chosen,dict):
  # Several SAM tracks of one physical entity, merged by the compiler into one
  # recorded mask identity; the merged artifact must belong to this source run.
  merged=json.loads(Path(chosen['manifest']['path']).read_text())
  if merged.get('geometry_manifest')!=ref(run_dir/'geometry/manifest.json'):raise ValueError(f'Merged observation for {entity} belongs to another geometry')
  if ref(chosen['manifest']['path'])!=chosen['manifest'] or merged['data']!=chosen['data']:raise ValueError(f'Merged observation for {entity} changed')
  if sum(merged['visibility'])<min_visible_frames:raise ValueError(f'No usable observed trajectory for {entity}; required frames: {min_visible_frames}')
  return {'manifest':chosen['manifest'],'data':chosen['data'],'candidate':chosen['candidate']}
 if chosen is not None:
  if chosen not in ids:raise ValueError(f'Selected candidate for {entity} is not in its SAM manifest')
  index=ids.index(chosen)
 elif len(ids)!=1:raise ValueError(f'Ambiguous or absent candidate for {entity}; no automatic identity guessing')
 # A few isolated detections cannot support whole-clip motion fitting.
 if not d.get('visible_frames') or d['visible_frames'][index]<min_visible_frames:raise ValueError(f'No usable observed trajectory for {entity}; required frames: {min_visible_frames}')
 return {'manifest':manifest,'data':d['data'],'candidate':ids[index]}
def derive(run_dir,parent,exclude,entity,operation="subtract",agent_review=False):
 import numpy as np
 from scene_baseline.storage import new_run,write_json,verify
 minimum=1 if agent_review else 10
 bp=binding(run_dir,parent,minimum);be=binding(run_dir,exclude,minimum)
 with np.load(verify(bp['data'])) as z:pm=z['masks'][z['ids'].tolist().index(bp['candidate'])]
 with np.load(verify(be['data'])) as z:em=z['masks'][z['ids'].tolist().index(be['candidate'])]
 if operation not in ("subtract","union"):raise ValueError("Unsupported mask derivation")
 mask=(pm&~em) if operation=="subtract" else (pm|em)
 insufficient=not mask.any() if agent_review else (mask.sum((1,2))>50).sum()<3
 if insufficient:raise ValueError('Derived component has no usable evidence')
 out=new_run(run_dir/'derived'/entity);np.savez_compressed(out/'masks.npz',masks=mask[None],ids=np.array([entity+':derived']))
 doc={'geometry_manifest':ref(run_dir/'geometry/manifest.json'),'data':ref(out/'masks.npz'),'derivation':{'parent':bp,'exclude':be,'operation':operation}}
 write_json(out/'manifest.json',doc)
 return {'manifest':ref(out/'manifest.json'),'data':doc['data'],'candidate':entity+':derived'}
def plan(recipe,run_dir,agent_review=False,spatial_hypotheses=None):
 d=copy.deepcopy(recipe['scene_plan'])
 if spatial_hypotheses:
  spatial=json.loads(Path(spatial_hypotheses).read_text())
  if spatial.get('source_video_sha256')!=ref(run_dir/'rgb.mp4')['sha256']:raise ValueError('Spatial hypotheses belong to another source video')
  if spatial.get('geometry')!=ref(run_dir/'geometry/manifest.json'):raise ValueError('Spatial hypotheses belong to another geometry')
  human_ids={e['id'] for e in spatial['entities'] if e['kind']=='two_hinge_human'}
  for entity in d['entities']:
   if entity['id'] in human_ids:entity.pop('head_observation',None)
  d['spatial_hypotheses']=ref(spatial_hypotheses)
 # Resolve only bindings actually required by this representation. A body-based
 # agent hypothesis must not be blocked by an unused ambiguous head query.
 fields=['observation','head_observation','base_observation','lid_observation']
 needed={e[field] for e in d['entities'] for field in fields if field in e}
 derived=recipe.get('derived_observations',{})
 raw=set(needed)-set(derived)
 for name in needed&set(derived):
  definition=derived[name];raw.update([definition['parent'],definition.get('exclude',definition.get('other'))])
 observed={name:binding(run_dir,name,1 if agent_review else 10) for name in sorted(raw)}
 for name in sorted(needed&set(derived)):
  definition=derived[name];observed[name]=derive(run_dir,definition['parent'],definition.get('exclude',definition.get('other')),name,definition.get('operation','subtract'),agent_review=agent_review)
 if recipe.get('hinge_evidence_model'):
  if recipe['hinge_evidence_model'] not in ('legacy','shared_surface','joint_visibility'):raise ValueError('Unsupported hinge evidence model')
  d['hinge_evidence_model']=recipe['hinge_evidence_model']
 for e in d['entities']:
  for field in ['observation','head_observation','base_observation','lid_observation']:
   if field in e:e[field]=observed[e[field]]
 d.update(schema='scene_baseline.initialization_plan.v17',actor='recipe_runner',geometry=ref(run_dir/'geometry/manifest.json'),evidence='Frozen semantic recipe with unique observed identities; optional source-bound agent image hypotheses remain separately recorded priors')
 return d

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--recipe',required=True);ap.add_argument('--out',required=True);ap.add_argument('--reuse-source');reuse=ap.add_mutually_exclusive_group();reuse.add_argument('--reuse-observations',action='store_true');reuse.add_argument('--reuse-geometry',action='store_true');ap.add_argument('--stage',choices=['source','geometry','masks','annotate','model','package'],required=True)
 ap.add_argument('--review-policy',choices=['agent','metric_legacy'],default='agent');ap.add_argument('--revision-parent');ap.add_argument('--spatial-hypotheses');ap.add_argument('--interaction-hypotheses');ap.add_argument('--structure-hypotheses');ap.add_argument('--candidate-selection');a=ap.parse_args()
 if a.spatial_hypotheses and a.review_policy!='agent':ap.error('Spatial hypotheses require agent review')
 if a.candidate_selection and a.review_policy!='agent':ap.error('Candidate selection requires agent review')
 if a.interaction_hypotheses and a.review_policy!='agent':ap.error('Interaction hypotheses require agent review')
 if a.structure_hypotheses and a.review_policy!='agent':ap.error('Structure hypotheses require agent review')
 if (a.reuse_geometry or a.reuse_observations) and not a.reuse_source:ap.error('Geometry/observation reuse requires --reuse-source')
 recipe=json.loads(Path(a.recipe).read_text());out=Path(a.out).resolve()
 if recipe.get('hinge_evidence_model','legacy') not in ('legacy','shared_surface','joint_visibility'):raise ValueError('Unsupported hinge evidence model')
 if recipe.get('source_prompt_policy'):
  if recipe['source_prompt_policy']=='semantic_rigid_move_hold':
   from source_prompt import compile_rigid_move_hold
   if recipe['source_prompt']!=compile_rigid_move_hold(recipe):raise ValueError('Source prompt does not match its declared semantic compiler')
  elif recipe['source_prompt_policy']=='semantic_hinged_action':
   from hinged_prompt import compile_source,compile_control
   if recipe['source_prompt']!=compile_source(recipe) or recipe['downstream_prompt']!=compile_control(recipe):raise ValueError('Hinge source/control prompts or proxy posture differ from the declared semantic contract')
  else:raise ValueError('Unsupported source prompt policy')
 if not out.is_relative_to(GAFU):raise ValueError('All remote outputs must stay under configured workspace')
 out.mkdir(parents=True,exist_ok=True);record=out/'recipe.json'
 if record.exists():
  if json.loads(record.read_text())!=recipe:raise ValueError('Recipe changed; choose a new output directory')
 else:write(record,recipe)
 policy_path=out/'review_policy.json'
 policy={'policy':a.review_policy,'revision_parent':str(Path(a.revision_parent).resolve()) if a.revision_parent else None}
 if policy_path.exists():
  if json.loads(policy_path.read_text())!=policy:raise ValueError('Review policy or repair lineage changed; use a new revision')
 else:
  if (out/'result.json').exists():raise ValueError('Historical result has no review policy; keep its evidence and create a new revision')
  write(policy_path,policy)
 if a.candidate_selection:
  supplied=Path(a.candidate_selection).read_bytes();saved=out/'candidate_selection.json'
  if saved.exists() and saved.read_bytes()!=supplied:raise ValueError('Candidate selection changed; use a new revision')
  if not saved.exists():saved.write_bytes(supplied)
 executions=out/'executions';executions.mkdir(exist_ok=True)
 try:
  from code_snapshot import active_snapshot
  snapshot_path=active_snapshot(ROOT,os.environ.get('SCENE_DATA_CODE_SNAPSHOT'))
  if snapshot_path:
   os.environ['SCENE_DATA_CODE_SNAPSHOT']=str(snapshot_path)
   snapshot=json.loads(Path(snapshot_path).read_text());commit=snapshot['commit'];delta=b''
  else:
   commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
   delta=subprocess.check_output(['git','diff','HEAD','--','scene_baseline','tools/scene_data'])
 except subprocess.CalledProcessError:commit=None;delta=b''
 write(executions/(a.stage+'_'+uuid.uuid4().hex+'.json'),{'stage':a.stage,'code_commit':commit,'tracked_diff_sha256':hashlib.sha256(delta).hexdigest(),'dirty_tracked_code':bool(delta),'code_snapshot':ref(snapshot_path) if snapshot_path else None,'runner':ref(__file__),'recipe':ref(record)})
 run_dir=out/(recipe['id']+'_n50')
 if a.stage=='annotate':
  env = dict(os.environ, SCENEGEN_ROOT=str(GAFU))
  subprocess.run([str(GF), '-m', 'tools.scene_data.annotate', '--source-run', str(run_dir),
                  '--out', str(out/'annotations'), '--live'],
                 cwd=ROOT.parents[1], env=env, check=True)
  return
 from observation_evidence import canonical_fallbacks
 fallback=canonical_fallbacks(recipe)
 observations=[{**e,'fallback_queries':list(dict.fromkeys([*e.get('fallback_queries',[]),*fallback.get(e['id'],[])]))} for e in recipe['observations']]
 cases={'cases':[{'id':recipe['id'],'film':recipe.get('source_family','synthetic benchmark'),'source_url':recipe.get('screenplay_source_url',''),'prompt':recipe['source_prompt'],'seed':recipe['seed'],'entities':observations}]}
 if not(out/'cases.json').exists():write(out/'cases.json',cases)
 if a.stage=='source':
  if a.reuse_source:
   origin=Path(a.reuse_source).resolve()
   if not origin.is_relative_to(GAFU):raise ValueError('Source outside workspace')
   meta=json.loads((origin/'run.json').read_text())
   if meta['seed']!=recipe['seed'] or meta['prompt']!=recipe['source_prompt']:raise ValueError('Reused source does not match recipe')
   if meta['model']!=recipe.get('source_model','Wan2.1-T2V-1.3B'):raise ValueError('Reused source model differs from recipe')
   run_dir.mkdir(exist_ok=False)
   files=['rgb.npy','run.json','rgb.mp4','rgb_contact.jpg']
   for name in files:(run_dir/name).symlink_to(origin/name)
   write(out/'source_reuse.json',{'origin':str(origin),'files':{name:ref(origin/name) for name in files},'scope':'immutable source video reuse; no fitted scene inherited'})
   if a.reuse_geometry:
    from reuse_geometry import link_geometry
    link_geometry(origin,run_dir,out,GAFU)
   if a.reuse_observations:
    previous=json.loads((origin.parent/'recipe.json').read_text())
    if previous['observations']!=recipe['observations']:raise ValueError('Observation specification changed; cannot reuse parsed artifacts')
    for folder in ['geometry','sam']:(run_dir/folder).symlink_to(origin/folder,target_is_directory=True)
    write(out/'observation_reuse.json',{'origin':str(origin),'geometry':ref(origin/'geometry/manifest.json'),'segmentation':ref(origin/'sam/summary.json'),'source_recipe':ref(origin.parent/'recipe.json'),'scope':'immutable parser output reuse; no scene, pose or fitted coordinates inherited'})
  else:
   if a.reuse_observations:raise ValueError('Observation reuse requires explicit source reuse')
   run(GF,ROOT/'workers/generate_sources.py','--root',out,'--steps',50,'--cfg',5,'--model',recipe.get('source_model','Wan2.1-T2V-1.3B'))
  if not (run_dir/'run.json').exists():raise RuntimeError('Source worker did not produce successful artifact')
  if a.review_policy == 'agent':
   from agent_review import prepare_planning
   prepare_planning(out, recipe, run_dir)
  return
 if a.stage in ['geometry','masks']:
  run(SAM if a.stage=='masks' else GF,ROOT/'workers/observe.py','--root',out,'--steps',50,'--stage','sam' if a.stage=='masks' else 'geometry')
  expected=run_dir/('sam/summary.json' if a.stage=='masks' else 'geometry/manifest.json')
  if not expected.exists():raise RuntimeError(f'{a.stage} worker failed; see immutable error record and log')
  return
 if a.stage=='model':
  if a.review_policy=='agent':
   from agent_model import model
   model(recipe,out,run_dir,a.revision_parent,a.spatial_hypotheses,a.interaction_hypotheses,a.structure_hypotheses);return
  from scene_baseline.initialize_v21 import initialize
  from scene_baseline.fit_scene_v21 import fit
  from scene_baseline.review_scene_v16 import review
  from scene_baseline.scene import load_scene
  from scene_baseline.storage import new_run,write_json
  from scene_baseline.component_quality import evaluate
  try:d=plan(recipe,run_dir)
  except ValueError as exc:
   write(out/'result.json',{'status':'rejected_observation_quality','reason':str(exc),'seedance_submission_allowed':False});print('REJECTED OBSERVATION',str(exc));return
  if recipe.get('camera_policy'):
   from static_camera import constrain_plan,CameraEvidenceRejected
   try:d=constrain_plan(d,recipe,run_dir,out/'camera_contract',binding)
   except CameraEvidenceRejected as exc:
    write(out/'result.json',{'status':'rejected_camera_evidence','reason':str(exc),'seedance_submission_allowed':False});print('REJECTED CAMERA EVIDENCE',str(exc));return
  write(out/'plan.json',d)
  try:source=initialize(out/'plan.json',out/'initial')
  except ValueError as exc:
   write(out/'result.json',{'status':'unresolved_geometry','reason':str(exc),'seedance_submission_allowed':False});print('UNRESOLVED GEOMETRY',str(exc));return
  s,_,_=load_scene(source);checks=[]
  for entity in s['entities']:
   if entity.get('deformation',{}).get('joint_names')==['lid_hinge']:
    report=entity['initialization']['hinge_sequence'];q=motion_contract(report['angles_deg'],recipe['expected_action'])
    evidence=hinge_evidence_contract(report['angles_deg'],report['observed_frames']);q['observation_evidence']=evidence
    q['passed']=q['passed'] and evidence['passed'];q['issues']+=evidence['issues']
    q['observed_action_candidate']=observed_action_candidate(report['angles_deg']) if evidence['passed'] else {'status':'unresolved_observation_evidence','action':None,'training_accepted':False}
    q['entity']=entity['id'];q['hinge_score_margin']=report['score_margin'];checks.append(q)
  if recipe['expected_action'] in ('left_to_right','right_to_left'):
   from source_motion import observed_root_checks
   checks=observed_root_checks(recipe,run_dir,binding)
  write(out/'source_action_quality.json',checks)
  source_fidelity=bool(checks) and all(x['passed'] for x in checks)
  action_label=None
  if not source_fidelity and recipe.get('action_label_policy')=='observed_dataset_candidate' and recipe['expected_action'] in ('open_hold','close_hold','open_close'):
   candidates=[x['observed_action_candidate']['action'] for x in checks]
   if len(candidates)==1 and candidates[0] is not None:
    from prompt_label import observed_control_prompt
    action_label={'policy':'observed_dataset_candidate','action':candidates[0],'prompt':observed_control_prompt(candidates[0],checks[0]['start_deg'],checks[0]['end_deg']),'source_prompt_fidelity':False,'training_accepted':False,'requires_independent_visual_verification':True}
    write(out/'observed_action_label.json',action_label)
  if not source_fidelity and recipe.get('action_label_policy')=='observed_dataset_candidate' and recipe['expected_action'] in ('left_to_right','right_to_left'):
   from source_motion import observed_root_candidate
   action_label=observed_root_candidate(recipe,run_dir,binding)
   if action_label:write(out/'observed_action_label.json',action_label)
  if not source_fidelity and action_label is None:
   state='unresolved_action_evidence' if any(any(issue in x['issues'] for issue in ('unsupported_state_jump','insufficient_action_observation')) for x in checks) else 'rejected_source_action'
   write(out/'result.json',{'status':state,'quality':checks,'seedance_submission_allowed':False,'scope':'Estimated action mismatch; jumps indicate unresolved geometry, not proof of source motion'});print(state.upper(),checks);return
  if recipe.get('calibration_policy')=='shared_rigid_root':
   from calibrate_root import calibrate,CalibrationRejected
   try:source=calibrate(source,out/'rigid_calibration')
   except CalibrationRejected as exc:
    write(out/'result.json',{'status':'rejected_calibration_quality','reason':str(exc),'seedance_submission_allowed':False,'source_prompt_fidelity':source_fidelity});print('REJECTED CALIBRATION',str(exc));return
  selected=[e['id'] for e in s['entities'] if e['initialization']['representation']=='two_hinge_human' or (e['motion']!='static' and e['initialization']['representation']=='box')]
  from scene_baseline.rigid_support import eligible as rigid_support_eligible,prepare as prepare_rigid_support
  support_scene,_,_=load_scene(source);enforce_rigid_support=rigid_support_eligible(support_scene)
  if enforce_rigid_support:
   source,contact_entities=prepare_rigid_support(source,out/'rigid_support')
   selected=sorted(set(selected)|set(contact_entities))
  fit(source,out/'fit',steps=1000,resolution=96,device='cuda',lr=.002,entity_ids=selected,joint_visibility=True,term_weights={'depth_order':20.},enforce_support_contacts=enforce_rigid_support)
  review(out/'initial/scene.json',out/'fit/scene.json',out/'review');component=evaluate(out/'fit/scene.json',out/'components.json')
  run(GF,'-m','scene_baseline.render_proxy','--scene',out/'fit/scene.json','--out',out/'render','--width',256)
  independent_review=json.loads((out/'review/review.json').read_text())
  from action_preservation import audit as audit_actions
  action_preservation=audit_actions(out,recipe,action_label)
  write(out/'action_preservation.json',action_preservation)
  expected_components=[e['id']+'/'+part for e in s['entities'] for part in e.get('component_observations',{})]
  geometry_quality=geometry_contract(component['summary'],independent_review['issues'],independent_review['after']['per_entity'],expected_components)
  from audit_foreground_exclusion import evaluate as evaluate_exclusion
  exclusion_quality=evaluate_exclusion(out/'fit/scene.json');write(out/'foreground_exclusion.json',exclusion_quality)
  geometry_quality['foreground_exclusion']=ref(out/'foreground_exclusion.json')
  geometry_quality['passed']=geometry_quality['passed'] and exclusion_quality['passed']
  if not exclusion_quality['passed']:geometry_quality['issues'].append({'reason':'foreground_component_visibility_mismatch'})
  if expected_components:
   from component_states import evaluate as evaluate_states
   state_quality=evaluate_states(out/'fit/scene.json',out/'components.json');write(out/'component_states.json',state_quality)
   geometry_quality['critical_states']=ref(out/'component_states.json')
   geometry_quality['passed']=geometry_quality['passed'] and state_quality['passed']
   if not state_quality['passed']:geometry_quality['issues'].append({'reason':'component_key_state_mismatch'})
  if not expected_components:
   from audit_projection import audit
   projection=audit(out/'fit/scene.json',out/'plan.json');write(out/'projection_quality.json',projection)
   geometry_quality['source_proxy_projection']=ref(out/'projection_quality.json')
   geometry_quality['passed']=geometry_quality['passed'] and projection['passed']
   if not projection['passed']:geometry_quality['issues'].append({'reason':'source_proxy_spatial_mismatch'})
  status='rejected_proxy_action' if not action_preservation['passed'] else 'visual_review_required' if geometry_quality['passed'] else 'rejected_geometry_quality'
  write(out/'result.json',{'status':status,'geometry_quality':geometry_quality,'action_preservation':ref(out/'action_preservation.json'),'expected_components':expected_components,'whole_entities':independent_review['after']['per_entity'],'scene':ref(out/'fit/scene.json'),'recipe':ref(record),'source_action':checks,'source_prompt_fidelity':source_fidelity,'action_label':action_label,'components':component['summary'],'seedance_submission_allowed':False,'reason':'Execution and metric success do not imply training acceptance'})
  print(status.upper(),out);return
 if a.stage=='package':
  result=json.loads((out/'result.json').read_text())
  if a.review_policy=='agent':
   from agent_model import package
   package(recipe,out,run_dir,result);return
  if result['status']!='visual_review_required':raise ValueError('Upstream quality gate not passed')
  if result['scene']!=ref(out/'fit/scene.json'):raise ValueError('Scene changed since quality evaluation')
  from action_preservation import validate_gate
  action_gate=validate_gate(out,result)
  current_review=json.loads((out/'review/review.json').read_text())
  if not geometry_contract(result['components'],current_review['issues'],current_review['after']['per_entity'],result.get('expected_components'))['passed']:raise ValueError('Component or joint ownership quality not passed')
  from audit_foreground_exclusion import validate_gate as validate_exclusion
  validate_exclusion(out,result)
  if result.get('expected_components'):
   from component_states import validate_gate as validate_component_states
   validate_component_states(out,result)
  if result.get('expected_components')==[]:
   projection_binding=result['geometry_quality'].get('source_proxy_projection')
   if not projection_binding or projection_binding!=ref(out/'projection_quality.json'):raise ValueError('Missing or changed source-proxy projection gate; create a new revision')
   projection=json.loads((out/'projection_quality.json').read_text())
   if projection['scene']!=result['scene'] or projection['plan']!=ref(out/'plan.json') or not projection['passed']:raise ValueError('Source-proxy projection gate failed')
  if not result.get('source_prompt_fidelity',all(q['passed'] for q in result['source_action'])) and not result.get('action_label'):raise ValueError('Source action quality not passed')
  approval=json.loads((out/'acceptance.json').read_text())
  if approval.get('status')!='accepted_for_downstream_control_test' or approval.get('scene')!=result['scene']:raise ValueError('Visual gate not passed or belongs to another scene')
  label=result.get('action_label')
  if label and not approval.get('observed_action_verified'):raise ValueError('Observed dataset label requires explicit visual verification')
  prompt=recipe['downstream_prompt']
  if recipe.get('source_prompt_policy')=='semantic_hinged_action':
   from hinged_prompt import compile_control
   prompt=compile_control(recipe,action_gate)
  elif label:
   if label.get('family')=='root_motion':prompt=label['prompt']
   else:
    from prompt_label import observed_control_prompt
    check=result['source_action'][0]
    prompt=observed_control_prompt(label['action'],check['start_deg'],check['end_deg'])
  write(out/'conditioning_spec.json',{'references':recipe['appearance'],'prompt':prompt,'label_provenance':label,'state_summary':result['source_action'],'action_preservation':result['action_preservation'],'foreground_exclusion':result['geometry_quality']['foreground_exclusion']})
  run(GF,'-m','scene_baseline.package_conditioning','--scene',out/'fit/scene.json','--run',run_dir,'--render',out/'render','--spec',out/'conditioning_spec.json','--out',out/'conditioning')
  from audit_conditioning_lineage import audit as audit_lineage
  lineage=audit_lineage(out/'conditioning',out/'render',out/'conditioning/conditioning_lineage',allow_pending_root=True)
  write(out/'conditioning/conditioning_lineage/quality.json',lineage)
  if not lineage['passed']:
   write(out/'conditioning/acceptance.json',{**approval,'status':'unresolved_conditioning_lineage','conditioning_lineage':ref(out/'conditioning/conditioning_lineage/quality.json'),'training_accepted':False})
   raise ValueError('Conditioning decoded render/frame lineage not verified')
  # Shared submission client requires a package-local gate bound to this scene.
  write(out/'conditioning/acceptance.json',{**approval,'scene':ref(out/'fit/scene.json'),'recipe':ref(record),'conditioning_lineage':ref(out/'conditioning/conditioning_lineage/quality.json')})

if __name__=='__main__':main()
