"""Shared rigid-container root calibration; articulation and part shape are invariant."""
import copy,json
from pathlib import Path
import numpy as np
from scene_baseline.fit_scene_v21 import fit
from scene_baseline.scene import load_scene
from scene_baseline.storage import new_run,write_json,reference

class CalibrationRejected(ValueError):
 """The fitted proposal failed unchanged whole-scene evidence gates."""

def require_calibration_quality(report):
 if report['issues']:
  raise CalibrationRejected('Shared-root proposal rejected by whole-scene review: '+json.dumps(report['issues']))

def calibrate(source,out):
 out=Path(out);out.mkdir(exist_ok=False)
 scene,_,_=load_scene(source);proposal=copy.deepcopy(scene);selected=[]
 for e in proposal['entities']:
  if e.get('deformation',{}).get('joint_names')!=['lid_hinge']:continue
  poses=np.asarray(e['entity_to_world'])
  if not np.allclose(poses,poses[0],atol=1e-7):raise ValueError('Shared-root calibration requires a stationary root hypothesis')
  e['fit_constraints'].update(lock_root=False,lock_shape=True,lock_joint=True,lock_yaw=True);selected.append(e['id'])
 if not selected:raise ValueError('No observable hinged assembly')
 parents={r['object'] for r in proposal.get('relations',[]) if r.get('relation')=='supported_by' and r['subject'] in selected}
 human=[e['id'] for e in proposal['entities'] if e.get('deformation',{}).get('joint_names')==['knee','waist']]
 for e in proposal['entities']:
  if e['id'] in parents:e['fit_constraints'].update(lock_root=False,lock_shape=True,lock_joint=True,lock_yaw=True,root_translation_mode='support_normal')
 optimized=set(selected)|parents|set(human)
 from scene_baseline.support_contact import contact_constraints,SupportConstraintError
 try:contacts=contact_constraints(proposal,selected,optimized=optimized)
 except SupportConstraintError as exc:
  write_json(out/'calibration.json',{'input':reference(source),'status':'unresolved_support_evidence','reason':str(exc),'case_specific_coordinates':False})
  raise CalibrationRejected('Support contact unresolved: '+str(exc)) from exc
 p=new_run(out/'proposal');write_json(p/'scene.json',proposal)
 fit(p/'scene.json',out/'fit',steps=400,resolution=96,device='cuda',lr=.002,entity_ids=sorted(optimized),joint_visibility=True,term_weights={'depth_order':20.},enforce_support_contacts=True)
 result,_,_=load_scene(out/'fit/scene.json');checks=[]
 original={e['id']:e for e in scene['entities']}
 for e in result['entities']:
  if e['id'] not in selected:continue
  old=original[e['id']];before=np.asarray(old['deformation']['part_to_entity']);after=np.asarray(e['deformation']['part_to_entity'])
  angle_error=float(np.max(np.abs(np.asarray(e['deformation']['joint_angles'])-np.asarray(old['deformation']['joint_angles']))))
  shape_error=float(np.max(np.abs(before-after)));poses=np.asarray(e['entity_to_world'])
  if angle_error>1e-6 or shape_error>2e-5 or not np.allclose(poses,poses[0],atol=1e-6):raise ValueError('Calibration violated shared rigid articulation invariants')
  e['fit_constraints'].update(lock_root=True,lock_shape=True,lock_joint=True,lock_yaw=True)
  contact=contacts[e['id']]
  parent=next(x for x in result['entities'] if x['id']==contact['parent']);oldparent=original[contact['parent']]
  parent_delta=np.asarray(parent['entity_to_world'])[0,:3,3]-np.asarray(oldparent['entity_to_world'])[0,:3,3]
  normal=np.asarray(contact['normal']);normal_delta=float(parent_delta@normal)
  if not np.allclose(parent_delta,normal*normal_delta,atol=1e-6):raise ValueError('Support moved outside its normal subspace')
  gap=float(np.max(np.abs(poses[:,:3,3]@normal-contact['root_height']-normal_delta)))
  if gap>1e-6:raise ValueError('Calibration violated exact support contact')
  checks.append({'contact':contact,'contact_max_error':gap,'entity':e['id'],'angle_max_error':angle_error,'local_geometry_max_error':shape_error,'shared_root':True,'translation_delta':(poses[0,:3,3]-np.asarray(old['entity_to_world'])[0,:3,3]).tolist()})
 for e in result['entities']:
  if e['id'] in parents:
   old=original[e['id']]
   if not np.allclose(np.asarray(e['entity_to_world'])[:,:3,:3],np.asarray(old['entity_to_world'])[:,:3,:3],atol=1e-6):raise ValueError('Support orientation changed')
   if not np.allclose([p['canonical_to_entity'] for p in e['parts']],[p['canonical_to_entity'] for p in old['parts']],atol=2e-5):raise ValueError('Support shape changed')
   e['fit_constraints'].update(lock_root=True)
 from scene_baseline.review_scene_v16 import review
 quality=review(source,out/'fit/scene.json',out/'quality_review')
 try:require_calibration_quality(quality)
 except CalibrationRejected:
  write_json(out/'calibration.json',{'input':reference(source),'proposal':reference(out/'fit/scene.json'),'status':'rejected_calibration_quality','checks':checks,'issues':quality['issues'],'case_specific_coordinates':False})
  raise
 locked=new_run(out/'locked');write_json(locked/'scene.json',result)
 write_json(out/'calibration.json',{'input':reference(source),'output':reference(locked/'scene.json'),'policy':'coupled support-normal height and assembly-tangent translation with shared exact contact; optimize represented human jointly; preserve assembly angles/local shape and support shape/orientation','checks':checks,'case_specific_coordinates':False})
 return locked/'scene.json'
