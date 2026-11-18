"""Quantify generated component trajectory/visibility against source masks.

Uniform frame mapping follows the documented 49->96 conditioning adapter.
No new geometry or diffusion output is fed back into source scene fitting.
"""
from pathlib import Path
import argparse,json,os
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as io
from quality import spatial_contract,framing_contract,timing_contract
from query_track import query_track
from source_motion import terminal_phase_comparison

def measurements(masks):
 rows=[]
 for t,mask in enumerate(masks):
  yy,xx=np.nonzero(mask);H,W=mask.shape
  rows.append({'frame':t,'known':bool(len(xx)>=5),'visible_area':float(mask.mean()),'center':[float(xx.mean()/W),float(yy.mean()/H)] if len(xx) else [0.,0.],
               'touches_border':bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())})
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--video',required=True);ap.add_argument('--reference-scene',required=True);ap.add_argument('--reference-plan');ap.add_argument('--conditioning-manifest');ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out).resolve()
 workspace=Path(os.environ.get('SCENE_DATA_WORKSPACE','/home/tione/notebook/home/keithanwang/vlm-vla/gafu')).resolve()
 if not out.is_relative_to(workspace):raise ValueError('All outputs must stay under configured workspace')
 out.mkdir(exist_ok=False)
 from scene_baseline.storage import read_json,verify,reference
 from sam3.model_builder import build_sam3_video_predictor
 scene=read_json(a.reference_scene);entities=[];plan=None;conditioning=read_json(a.conditioning_manifest) if a.conditioning_manifest else None
 if conditioning is not None and conditioning['scene']!=reference(a.reference_scene):raise ValueError('Conditioning scene does not match evaluation source')
 for e in scene['entities']:
  for part,b in e.get('component_observations',{}).items():entities.append((e['id']+'/'+part,part,b))
 if not entities:
  if not a.reference_plan:raise ValueError('No declared components; whole-entity evaluation requires the bound source plan')
  plan=read_json(a.reference_plan)
  if plan['geometry']!=scene['geometry_manifest']:raise ValueError('Cross-source downstream plan')
  ids={e['id'] for e in scene['entities']}
  for spec in plan['entities']:
   if spec['id'] not in ids or spec['representation'] not in ('box','horizontal_surface'):raise ValueError('Whole-entity adapter requires matching full-occupancy rigid representations')
   entities.append((spec['id']+'/occupancy','occupancy',spec['observation']))
  if not entities:raise ValueError('Missing spatial evaluation evidence')
 frames=out/'frames';frames.mkdir();reader=io.get_reader(a.video);count=reader.count_frames();indices=np.linspace(0,count-1,49).round().astype(int);rgb=[]
 timing=timing_contract(conditioning['duration_s'],count,reader.get_meta_data()['fps']) if conditioning is not None else {'passed':False,'status':'not_evaluated','scope':'No conditioning manifest supplied; this evaluation cannot certify timing'}
 for t,i in enumerate(indices):
  im=Image.fromarray(reader.get_data(int(i))).resize((512,512));im.save(frames/f'{t:05d}.jpg',quality=95);rgb.append(np.asarray(im))
 predictor=build_sam3_video_predictor(checkpoint_path='/home/tione/notebook/home/keithanwang/vlm-vla/gafu/sceneblocker/baseline/weights/facebook/sam3/sam3.pt',gpus_to_use=[0],compile=False)
 results={};phases={};dynamic={e['id'] for e in plan['entities'] if e['motion']!='static'} if plan else set();board=Image.new('RGB',(1200,len(entities)*264),(24,30,36));draw=ImageDraw.Draw(board)
 for row,(name,part,binding) in enumerate(entities):
  query={'head':'human head','lid':'case lid'}.get(part,part)
  source_manifest=read_json(verify(binding['manifest']))
  with np.load(verify(binding['data'])) as z:refmask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
  assess_phase=part=='occupancy' and name.split('/')[0] in dynamic
  if assess_phase:phases[name]=terminal_phase_comparison(refmask)
  if part=='occupancy':query=source_manifest['query']
  queries=['human head','human face'] if part=='head' and source_manifest.get('derivation',{}).get('operation')=='union' else [query]
  masks=[];failures=[];query_attempts=[]
  for qi,text in enumerate(queries):
   def retain(index,raw,ids):
    dest=out/(name.replace('/','_')+f'_query{qi}_attempt{index}.npz');np.savez_compressed(dest,masks=raw,ids=np.asarray(ids,int));return reference(dest)
   current,attempts,issue=query_track(predictor,frames,text,(49,512,512),retain)
   query_attempts.append({'query':text,'attempts':attempts,'issue':issue})
   if issue:
    failures.append({'query':text,'issue':issue});continue
   masks.append(current)
   np.savez_compressed(out/(name.replace('/','_')+f'_query{qi}.npz'),masks=current)
  if failures:
   results[name]={'passed':False,'status':'unresolved_segmentation_evidence','queries':queries,'failures':failures,'query_attempts':query_attempts};continue
  mask=np.logical_or.reduce(masks);np.savez_compressed(out/(name.replace('/','_')+'.npz'),masks=mask)
  if assess_phase:phases[name]=terminal_phase_comparison(refmask,mask)
  source_rows=measurements(refmask);generated_rows=measurements(mask)
  report=spatial_contract(source_rows,generated_rows);report['queries']=queries;report['query_attempts']=query_attempts
  report['framing']=framing_contract(source_rows,generated_rows)
  report['trajectory_area_passed']=report['passed']
  report['passed']=report['passed'] and report['framing']['passed']
  if not report['framing']['passed']:
   report['status']='rejected' if report['framing']['status']=='rejected' else 'insufficient_evidence'
   report.setdefault('issues',[]).extend(report['framing']['issues'])
  results[name]=report
  for j,t in enumerate([0,12,24,36,48]):
   im=rgb[t].copy();im[mask[t]]=(im[mask[t]]*.5+np.array([255,60,30])*.5).astype('uint8');board.paste(Image.fromarray(im).resize((240,240)),(j*240,row*264+24));draw.text((j*240+4,row*264+4),name+' '+str(t),fill='white')
 if hasattr(predictor,'shutdown'):predictor.shutdown()
 board.save(out/'mask_contact.jpg')
 spatial_passed=bool(results) and all(r['passed'] for r in results.values())
 phase_gate={'passed':bool(phases) and all(r['passed'] for r in phases.values()),'status':'evaluated' if phases else 'not_evaluated','entities':phases,'scope':'Only source-supported terminal occupancy holds of declared moving rigid entities; full motion/action acceptance remains separate'}
 record={'schema':'scene_data.downstream_spatial.v5','video':reference(a.video),'source_scene':reference(a.reference_scene),'source_plan':reference(a.reference_plan) if a.reference_plan else None,'conditioning_manifest':reference(a.conditioning_manifest) if a.conditioning_manifest else None,'evaluation_code':{key:reference(Path(__file__).with_name(filename)) for key,filename in [('evaluator','evaluate_downstream.py'),('quality_contracts','quality.py'),('query_policy','query_track.py'),('propagation','sam_protocol.py'),('identity','observation_evidence.py'),('terminal_phases','source_motion.py')]},'sample_indices':indices.tolist(),'components':results,'spatial_passed':spatial_passed,'timing':timing,'passed':spatial_passed and timing['passed'],'terminal_phase_gate':phase_gate,'spatial_timing_terminal_passed':spatial_passed and timing['passed'] and phase_gate['passed'],'training_accepted':False,'scope':'passed covers spatial/framing/duration only; spatial_timing_terminal_passed additionally requires source-supported final occupancy holds. Exact onset/speed, complete actions, shape/lighting/background remain unaccepted. Bounded fixed-anchor queries preserve all raw attempts and require overlapping identity agreement; no mask interpolation.'}
 (out/'quality.json').write_text(json.dumps(record,indent=2));print('SPATIAL RESULT',{k:{i:v for i,v in r.items() if i!='frames'} for k,r in results.items()},flush=True)

if __name__=='__main__':main()
