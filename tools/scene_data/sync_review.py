"""Collect public run summaries and previews; no requests, credentials or raw tensors."""
import argparse,concurrent.futures,json,re,subprocess
from pathlib import Path
REMOTE='/home/tione/notebook/home/keithanwang/vlm-vla/gafu/sceneblocker/scene_data_runs'
PYTHON='/home/tione/notebook/home/keithanwang/vlm-vla/gafu/conda/envs/geometry-forcing/bin/python'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();out=Path(a.root).resolve();out.mkdir(parents=True,exist_ok=True)
 code='''from pathlib import Path
import json
root=Path(REMOTE);data={};media=[]
for recipe in root.glob('batch_*/*/recipe.json'):
 p=recipe.parent;d=json.loads(recipe.read_text());key=p.parent.name+'/'+p.name;result=p/'result.json'
 failure=p/'pipeline_failure.json'
 worker_errors=sorted(p.glob('*_error.json'))
 item=(json.loads(result.read_text()) if result.exists() else json.loads(failure.read_text()) if failure.exists() else {'status':'failed_stage','worker_error_records':[str(x) for x in worker_errors]} if worker_errors else {'status':'incomplete_or_running'})
 sam=p/(d['id']+'_n50')/'sam/summary.json'
 if sam.exists():
  item['observation_queries']=[{'entity':e['entity'],'primary_query':e.get('primary_query',e.get('query')),'selected_query':e.get('query'),'candidate_count':len(e['candidate_ids']),'visible_frames':e['visible_frames'],'attempt_count':len(e.get('query_attempts',[])),'status':e.get('status'),'evidence_issue':e.get('evidence_issue')} for e in json.loads(sam.read_text())['entities']]
 item['source_family']=d.get('source_family');item['split']=d.get('split');item['source_seed']=d.get('seed')
 evaluations=[]
 for evaluation in sorted(p.glob('downstream_*/quality.json')):
  q=json.loads(evaluation.read_text())
  evaluations.append({'revision':evaluation.parent.name,'schema':q.get('schema'),'passed':q['passed'],'spatial_passed':q.get('spatial_passed'),'timing':q.get('timing'),'training_accepted':q.get('training_accepted',False),'components':{name:{k:v for k,v in metrics.items() if k!='frames'} for name,metrics in q['components'].items()}})
 if evaluations:item['downstream_spatial_evaluations']=evaluations
 audits=sorted(p.glob('audit_*.json'),key=lambda x:x.stat().st_mtime)
 if audits:item['separate_latest_audit']=json.loads(audits[-1].read_text())
 for audit in audits:
  q=json.loads(audit.read_text())
  if q.get('schema')=='scene_data.projection.v1' and q.get('scene')==item.get('scene'):
   item['supplemental_projection_gate']={'audit':str(audit),'passed':q['passed'],'components':{eid:{k:v for k,v in entity['source_to_proxy'].items() if k!='frames'} for eid,entity in q['components'].items()},'original_result_preserved':True}
 data[key]=item;prefix='b'+str(int(p.parent.name.split('_')[1]))+'_'+p.name
 for src,name in [(p/(d['id']+'_n50')/'rgb_contact.jpg',prefix+'_source.jpg'),(p/'render/contact.jpg',prefix+'_proxy.jpg'),(p/(d['id']+'_n50')/'sam/candidate_contact.jpg',prefix+'_observations.jpg')]:
  if src.exists():media.append([str(src),name])
print(json.dumps({'runs':data,'media':media}))
'''.replace('REMOTE',repr(REMOTE))
 report=json.loads(subprocess.check_output(['ssh','wkx-8',PYTHON+' -'],input=code,text=True));data=report['runs']
 # Source-only visual screens remain explicit and separate from machine metrics.
 reviews=Path(__file__).resolve().parent/'reviews'
 for folder in reviews.glob('batch_*'):
  for file in folder.glob('*.json'):
   record=json.loads(file.read_text())
   if record.get('status') in ('rejected_source_visual','rejected_source_framing','source_visual_candidate'):
    case=record.get('case',file.stem);key=folder.name+'/'+case
    if key in data:data[key]['separate_visual_source_review']=record
 # Read only public provider status and the local acceptance binding.
 for accept in sorted(out.rglob('acceptance.json')):
  package=accept.parent;status=package/'generation_status.json'
  if not accept.exists() or not status.exists():continue
  scene=json.loads(accept.read_text()).get('scene',{}).get('path','');match=re.search(r'(batch_\d+/[^/]+)/fit/scene.json$',scene)
  if match and match.group(1) in data:
   item=data[match.group(1)]
   item.setdefault('downstream_executions',[]).append({'package':package.relative_to(out).as_posix(),**json.loads(status.read_text())})
   item.setdefault('local_downstream_packages',[]).append(package.relative_to(out).as_posix())
 def copy_preview(entry):
  source,name=entry;target=out/name
  if not target.exists():subprocess.run(['scp','wkx-8:'+source,str(target)],check=True,stdout=subprocess.DEVNULL)
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(copy_preview,report['media']))
 (out/'results.json').write_text(json.dumps(data,indent=2))
 subprocess.run(['python3',str(Path(__file__).with_name('build_review.py')),'--root',str(out)],check=True)
 print('REVIEW SYNCED',len(data),'runs',len(report['media']),'preview references')

if __name__=='__main__':main()
