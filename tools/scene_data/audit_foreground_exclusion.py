"""Observed foreground pixels exclude visible related background components.

Unlike owner-coverage review, this diagnostic scopes evidence to the background
component's projection. It can expose a ghost head even when the foreground
proxy under-projects. It never invents hidden source anatomy or moves geometry.
"""
import argparse,json
from pathlib import Path
import numpy as np


def exclusion(source_front,source_back,back_amodal,back_visible):
    arrays=[np.asarray(x,bool) for x in [source_front,source_back,back_amodal,back_visible]]
    if any(a.shape!=arrays[0].shape for a in arrays):raise ValueError('Exclusion coordinates differ')
    front,back,amodal,visible=arrays
    if (visible&~amodal).any():raise ValueError('Visible component outside its solo projection')
    region=front&~back&amodal;wrong=region&visible
    return dict(known=bool(region.sum()>=20),represented_foreground_pixels=int(region.sum()),
                wrongly_visible_pixels=int(wrong.sum()),fraction=float(wrong.sum()/max(region.sum(),1)),
                source_ambiguity_pixels=int((front&back).sum()))


def evaluate(scene_path,width=160):
    from PIL import Image
    from scene_baseline.scene import load_scene
    from scene_baseline.geometry import scene_parts,render_parts
    from scene_baseline.storage import read_json,verify,reference
    s,_,a=load_scene(scene_path);n,H,W=a['depth'].shape;h=round(width*H/W)
    A=np.array([[width/W,0,(width/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    source_doc=read_json(verify(s['masks_manifest']))
    if source_doc['geometry_manifest']!=s['geometry_manifest']:raise ValueError('Cross-source entity masks')
    with np.load(verify(source_doc['data'])) as z:entity_masks=z['masks'];ids=z['ids'].tolist()
    bindings={};constraints=[]
    entities={e['id']:e for e in s['entities']}
    for relation in s.get('relations',[]):
        if relation.get('relation')!='occludes':continue
        front,back=relation['subject'],relation['object']
        for component,binding in entities[back].get('component_observations',{}).items():
            doc=read_json(verify(binding['manifest']))
            if doc['geometry_manifest']!=s['geometry_manifest'] or doc['data']!=binding['data']:raise ValueError('Cross-source component mask')
            with np.load(verify(binding['data'])) as z:mask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
            if mask.shape!=(n,H,W):raise ValueError('Component timeline differs')
            key=back+'/'+component;bindings[key]=binding
            constraints.append((front,back,component,mask,relation.get('frames',list(range(n)))))
    rows=[]
    for t in range(n):
        if not any(t in valid for _,_,_,_,valid in constraints):continue
        parts=scene_parts(s,t);_,joint=render_parts(parts,A@a['K'][t],a['c2w'][t],h,width)
        for front,back,component,mask,valid in constraints:
            if t not in valid:continue
            candidates=[i for i,p in enumerate(parts) if p['entity_id']==back and p.get('component')==component]
            if len(candidates)!=1:raise ValueError('Component must map to one analytic part')
            index=candidates[0];_,solo=render_parts([parts[index]],A@a['K'][t],a['c2w'][t],h,width)
            resize=lambda mask:np.asarray(Image.fromarray(mask).resize((width,h),Image.Resampling.NEAREST),bool)
            source_front=resize(entity_masks[ids.index(front),t]);source_back=resize(mask[t])
            row=exclusion(source_front,source_back,solo==0,joint==index)
            row.update(frame=t,foreground=front,background_component=back+'/'+component);rows.append(row)
    issues=[{**r,'issue':'background_component_visible_on_observed_foreground'} for r in rows if r['known'] and r['fraction']>.12]
    return dict(schema='scene_data.foreground_exclusion.v1',scene=reference(scene_path),geometry=s['geometry_manifest'],
                entity_masks=s['masks_manifest'],component_observations=bindings,frames=rows,issues=issues,passed=not issues,
                applicable=bool(constraints),known_frames=sum(r['known'] for r in rows),
                thresholds=dict(minimum_evidence_pixels=20,max_fraction=.12),code=reference(__file__),training_accepted=False,
                scope='Same fixed ownership evidence size/fraction limits. Source foreground positives inside the related background component projection may not show that background component. No foreground-proxy coverage is assumed. No overlap supplies no evidence, and this diagnostic cannot certify source amodal scale or complete occlusion.')


def validate_gate(out,result):
    import hashlib
    out=Path(out);path=out/'foreground_exclusion.json';scene=out/'fit/scene.json'
    def ref(file):return dict(path=str(file.resolve()),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    binding=result['geometry_quality'].get('foreground_exclusion')
    if not binding or not path.is_file() or binding!=ref(path):raise ValueError('Missing or changed foreground visibility gate; create a new revision')
    report=json.loads(path.read_text())
    if report['scene']!=result['scene'] or report['scene']!=ref(scene) or not report['passed']:raise ValueError('Foreground visibility gate failed or scene changed')
    if report!=evaluate(scene):raise ValueError('Foreground visibility evidence changed')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--scene',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();report=evaluate(args.scene)
    with Path(args.out).open('x') as stream:json.dump(report,stream,indent=2)
    print('FOREGROUND EXCLUSION',report['passed'],'known',report['known_frames'],'issues',len(report['issues']),flush=True)
