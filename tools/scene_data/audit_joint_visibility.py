"""Independent full-scene hard-render audit of both observed visibility directions."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image


def evaluate(scene_path,width=160):
    from scene_baseline.scene import load_scene
    from scene_baseline.geometry import scene_parts,render_parts
    from scene_baseline.storage import verify,read_json,reference
    scene,_,bundle=load_scene(scene_path);n,H,W=bundle['depth'].shape;h=round(width*H/W)
    A=np.array([[width/W,0,(width/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    doc=read_json(verify(scene['masks_manifest']))
    if doc['geometry_manifest']!=scene['geometry_manifest']:raise ValueError('Cross-source ownership masks')
    with np.load(verify(doc['data'])) as z:masks=z['masks'];ids=z['ids'].tolist()
    entities={e['id']:e for e in scene['entities']};constraints=[];bindings={}
    for relation in scene.get('relations',[]):
        if relation.get('relation')!='occludes':continue
        front,back=relation['subject'],relation['object']
        for component,binding in entities[back].get('component_observations',{}).items():
            source=read_json(verify(binding['manifest']))
            if source['geometry_manifest']!=scene['geometry_manifest'] or source['data']!=binding['data']:
                raise ValueError('Cross-source component observation')
            with np.load(verify(binding['data'])) as z:mask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
            if mask.shape!=(n,H,W):raise ValueError('Component timeline differs')
            constraints.append((front,back,component,mask,relation.get('frames',list(range(n)))))
            bindings[back+'/'+component]=binding
    rows=[]
    for t in range(n):
        if not any(t in frames for _,_,_,_,frames in constraints):continue
        parts=scene_parts(scene,t);_,labels=render_parts(parts,A@bundle['K'][t],bundle['c2w'][t],h,width)
        resize=lambda mask:np.asarray(Image.fromarray(mask).resize((width,h),Image.Resampling.NEAREST),bool)
        for front,back,component,mask,frames in constraints:
            if t not in frames:continue
            choices=[i for i,p in enumerate(parts) if p['entity_id']==back and p.get('component')==component]
            if len(choices)!=1:raise ValueError('Observed component requires one analytic part')
            index=choices[0];_,solo=render_parts([parts[index]],A@bundle['K'][t],bundle['c2w'][t],h,width)
            amodal=solo==0;source_front=resize(masks[ids.index(front),t]);source_back=resize(mask[t])
            front_visible=np.isin(labels,[i for i,p in enumerate(parts) if p['entity_id']==front])
            for direction,region,wrong in [
                ('background_visible',source_back&~source_front&amodal,front_visible),
                ('foreground_excludes_background',source_front&~source_back&amodal,labels==index)]:
                count=int(region.sum());errors=int((region&wrong).sum());fraction=errors/max(count,1);known=count>=20
                rows.append(dict(frame=t,foreground=front,component=back+'/'+component,direction=direction,
                                 evidence_pixels=count,wrong_pixels=errors,fraction=fraction,known=known,
                                 passed=not known or fraction<=.12))
    return dict(schema='scene_data.joint_visibility.v1',scene=reference(scene_path),geometry=scene['geometry_manifest'],
                entity_masks=scene['masks_manifest'],component_observations=bindings,code=reference(__file__),rows=rows,
                passed=all(r['passed'] for r in rows),known_rows=sum(r['known'] for r in rows),
                thresholds=dict(width=width,minimum_evidence_pixels=20,max_fraction=.12),training_accepted=False,
                scope='Independent full-scene renderer and actual current transforms, not cached initialization angles. Source ambiguity excluded; absent overlap is unknown, not correct occlusion.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--scene',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();report=evaluate(args.scene)
    with Path(args.out).open('x') as stream:json.dump(report,stream,indent=2)
    print('JOINT_VISIBILITY',report['passed'],report['known_rows'],flush=True)
