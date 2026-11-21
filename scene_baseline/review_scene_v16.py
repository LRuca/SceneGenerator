"""Observed ownership and spatial regression review; never certifies true geometry."""
import argparse
import numpy as np
from PIL import Image,ImageDraw
from .scene import load_scene
from .geometry import scene_parts,render_parts,mesh_preview
from .storage import new_run,reference,verify,read_json,write_json
from .ownership_evidence import ownership_evidence, source_owners


def evaluate(scene_path,width=160,frames=None,interaction_path=None):
    s,m,a=load_scene(scene_path);n,H,W=a['depth'].shape;h=round(width*H/W)
    A=np.array([[width/W,0,(width/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    with np.load(verify(read_json(verify(s['masks_manifest']))['data'])) as z:masks=z['masks'];ids=z['ids'].tolist()
    binding=s.get('interaction_refinement',{}).get('hypotheses')
    path=interaction_path if interaction_path is not None else (verify(binding) if binding else None)
    document=read_json(path) if path is not None else {}
    relations=[r for group in document.get('groups',[]) for phase in group['phases'] for r in phase['relations']]
    visible=source_owners(masks,ids,relations)
    region_only=sorted(set(visible)-set(ids))
    ids=list(visible)
    rendered_ids=list(dict.fromkeys([*ids, *(e['id'] for e in s['entities'])]))
    index={eid:i for i,eid in enumerate(rendered_ids)}
    rows=[];pairs=[];panels=[]
    selected=list(range(n)) if frames is None else frames
    for t in selected:
        parts=scene_parts(s,t);depth,labels=render_parts(parts,A@a['K'][t],a['c2w'][t],h,width)
        owner=np.full((h,width),-1,int)
        for j,p in enumerate(parts):
            # Layout planes are source-region hypotheses, not fake instance masks.
            owner[labels==j]=index[p['entity_id']]
        for j,eid in enumerate(ids):
            target=np.asarray(Image.fromarray(visible[eid][t]).resize((width,h),Image.Resampling.NEAREST),bool)
            pred=owner==j
            if target.sum():
                rows.append(dict(frame=int(t),entity=eid,coverage=float((target&pred).sum()/target.sum()),iou=float((target&pred).sum()/max((target|pred).sum(),1)),area_ratio=float(pred.sum()/target.sum()),source_pixels=int(target.sum()),proxy_pixels=int(pred.sum())))
            _,own_labels=render_parts([part for part in parts if part['entity_id']==eid],A@a['K'][t],a['c2w'][t],h,width)
            own_amodal=own_labels>=0
            for k,other in enumerate(rendered_ids):
                if k==j:continue
                evidence=ownership_evidence(target,own_amodal,owner==k)
                if target.sum():pairs.append(dict(frame=int(t),visible_owner=eid,wrong_front_entity=other,**evidence))
        if t in np.linspace(0,n-1,7).round().astype(int):
            rgb=Image.fromarray((a['rgb'][t]*255).astype('uint8')).resize((width,h))
            white=Image.fromarray(mesh_preview(parts,A@a['K'][t],a['c2w'][t],width,h))
            colors=np.array([[245,190,50],[50,130,240],[220,80,70],[60,190,120],[190,120,220],[120,200,210],[210,210,210]])
            inst=np.full((h,width,3),30,dtype=np.uint8)
            for j in range(len(ids)):inst[owner==j]=colors[j%len(colors)]
            b=Image.new('RGB',(width*3,h+22),(25,30,38));d=ImageDraw.Draw(b)
            for j,(im,label) in enumerate([(rgb,'source'),(white,'geometry'),(Image.fromarray(inst),'instance ownership')]):b.paste(im,(j*width,22));d.text((j*width+3,3),f'{label} f{t}',fill='white')
            panels.append(np.asarray(b))
    means={eid:{key:float(np.mean([r[key] for r in rows if r['entity']==eid])) for key in ['coverage','iou','area_ratio']} for eid in ids if any(r['entity']==eid for r in rows)}
    return dict(scene=reference(scene_path),per_entity=means,frames=rows,pixel_ownership_errors=pairs,
                region_only_entities=region_only,
                scope='Same-source evidence. Structural regions measure local ownership; instance masks support whole-image coverage.'),panels


def review(before,after,out,width=160):
    p=new_run(out);bs,_,_=load_scene(before);cs,_,_=load_scene(after)
    if bs['geometry_manifest']!=cs['geometry_manifest']:raise ValueError('Cross-source comparison forbidden')
    binding=cs.get('interaction_refinement',{}).get('hypotheses')
    evidence=verify(binding) if binding else None
    b,bp=evaluate(before,width,interaction_path=evidence);c,cp=evaluate(after,width,interaction_path=evidence)
    Image.fromarray(np.concatenate(bp,0)).save(p/'before.jpg');Image.fromarray(np.concatenate(cp,0)).save(p/'after.jpg')
    issues=[]
    for e in cs['entities']:
        eid=e['id'];v=c['per_entity'].get(eid);old=b['per_entity'].get(eid)
        if not v or eid in c['region_only_entities']:continue
        human=e.get('deformation',{}).get('joint_names')==['knee','waist'] or e.get('observation_contract',{}).get('silhouette_mode')=='partial'
        if not human and (v['coverage']<.65 or v['iou']<.45):issues.append(dict(entity=eid,issue='insufficient_observed_occupancy',actions=['review segmentation and visibility','revise topology or initialization','refit with same generic optimizer']))
        if old and v['iou']<old['iou']-.03:issues.append(dict(entity=eid,issue='visible_iou_regressed',before=old['iou'],after=v['iou']))
    # Visible foreground stolen by another entity is a spatial error, not a limb-size error.
    def peak_by_pair(rows):
        peaks={}
        for row in rows:
            if row.get('known',True):
                key=(row['visible_owner'],row['wrong_front_entity'])
                peaks[key]=max(peaks.get(key,0.),row['fraction'])
        return peaks
    before_peaks=peak_by_pair(b['pixel_ownership_errors'])
    for (eid,other),peak in peak_by_pair(c['pixel_ownership_errors']).items():
        if peak>.12:
            issues.append(dict(entity=eid,other=other,issue='observed_foreground_occluded',
                               max_fraction=peak,preexisting_max_fraction=before_peaks.get((eid,other))))
    from .support_relation_quality import evaluate as support_evaluate
    support=support_evaluate(cs);issues.extend(support['issues'])
    report=dict(schema='scene_baseline.review.v16',before=b,after=c,support_relations=support,issues=issues,status='agent_revision_required' if issues else 'visual_review_required',automatic_acceptance=False)
    write_json(p/'review.json',report)
    write_json(p/'agent_request.json',dict(scene=reference(after),issues=issues,allowed_decisions=['identity/mask revision','semantic part topology','joint graph','observation confidence','evidence-bound relation'],prohibited_shortcuts=['case-name coordinate rules','unrecorded manual spatial offsets','accept from loss alone'],next_step='Create a bound revision then rerun the same generic pipeline; visual review required'))
    print('REVIEW',p,report['status'],flush=True);return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--before',required=True);ap.add_argument('--after',required=True);ap.add_argument('--out',required=True);ap.add_argument('--width',type=int,default=160);a=ap.parse_args();review(a.before,a.after,a.out,a.width)
