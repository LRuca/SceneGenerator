"""Visible semantic component diagnostics, independent of whole-human mask."""
import argparse
import numpy as np
from PIL import Image
from scene_baseline.scene import load_scene
from scene_baseline.geometry import scene_parts,render_parts
from scene_baseline.storage import verify,read_json,write_json,reference
def evaluate(scene,out):
 s,m,a=load_scene(scene);n,H,W=a['depth'].shape;w=160;h=round(w*H/W);A=np.array([[w/W,0,(w/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
 rows=[]
 for e in s['entities']:
  for part,binding in e.get('component_observations',{}).items():
   with np.load(verify(binding['data'])) as z:mask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
   index=next(j for j,p in enumerate(e['parts']) if p['id']==part)
   for t in range(n):
    target=np.asarray(Image.fromarray(mask[t]).resize((w,h),Image.Resampling.NEAREST),bool)
    parts=scene_parts(s,t);_,labels=render_parts(parts,A@a['K'][t],a['c2w'][t],h,w)
    choices=[j for j,p in enumerate(parts) if p['entity_id']==e['id']]
    pred=labels==choices[index];rows.append(dict(entity=e['id'],component=part,frame=t,coverage=float((pred&target).sum()/max(target.sum(),1)),source_pixels=int(target.sum()),proxy_pixels=int(pred.sum()),false_visible_pixels=int((pred&~target).sum()),iou=float((pred&target).sum()/max((pred|target).sum(),1))))
 summary={}
 for row in rows:
  key=row['entity']+'/'+row['component']
  if key not in summary:
   rr=[r for r in rows if r['entity']==row['entity'] and r['component']==row['component']];summary[key]={k:float(np.mean([r[k] for r in rr])) for k in ['coverage','iou']};summary[key]['empty_source_frames']=[{'frame':r['frame'],'proxy_pixels':r['proxy_pixels']} for r in rr if r['source_pixels']==0]
 write_json(out,dict(scene=reference(scene),summary=summary,frames=rows,scope='visible component masks; not whole-human limb silhouette',automatic_acceptance=False));print(summary)
 return dict(summary=summary,frames=rows)
