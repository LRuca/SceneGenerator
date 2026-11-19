"""Partition observed component misses into projection and occlusion failures.

Only the analytic component-alone and full-scene renders are compared. No hidden
source shape is inferred; the diagnostic neither changes scenes nor accepts data.
"""
import argparse
from pathlib import Path
import numpy as np


def partition(target,solo,joint,index,part_names):
    target=np.asarray(target,bool);solo=np.asarray(solo,bool);joint=np.asarray(joint)
    if target.shape!=solo.shape or target.shape!=joint.shape:raise ValueError('Mask coordinates differ')
    visible=joint==index
    if np.any(visible&~solo):raise ValueError('Joint visibility outside component-alone projection')
    blocked=target&solo&~visible
    counts={name:int((blocked&(joint==i)).sum()) for i,name in enumerate(part_names) if (blocked&(joint==i)).any()}
    if (blocked&(joint<0)).any():raise ValueError('Component-alone hit disappeared without any occluding part')
    return dict(source_pixels=int(target.sum()),explained_pixels=int((target&visible).sum()),
                projection_miss_pixels=int((target&~solo).sum()),occlusion_miss_pixels=int(blocked.sum()),
                blockers=counts,false_visible_pixels=int((visible&~target).sum()),
                visible_proxy_pixels=int(visible.sum()),solo_proxy_pixels=int(solo.sum()))


def evaluate(scene_path,out,width=160):
    from PIL import Image
    from scene_baseline.scene import load_scene
    from scene_baseline.geometry import scene_parts,render_parts
    from scene_baseline.storage import read_json,verify,reference,write_json
    scene,_,bundle=load_scene(scene_path);n,H,W=bundle['depth'].shape
    h=round(width*H/W);A=np.array([[width/W,0,(width/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    components=[];bindings={}
    for entity in scene['entities']:
        for component,binding in entity.get('component_observations',{}).items():
            doc=read_json(verify(binding['manifest']))
            if doc['data']!=binding['data'] or doc['geometry_manifest']!=scene['geometry_manifest']:
                raise ValueError('Component observation is not bound to this scene geometry')
            with np.load(verify(binding['data'])) as z:mask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
            if mask.shape!=(n,H,W):raise ValueError('Component observation coordinates differ')
            key=entity['id']+'/'+component;components.append((entity['id'],component,key,mask));bindings[key]=binding
    if not components:raise ValueError('Scene has no explicitly observed components')
    rows=[]
    for t in range(n):
        parts=scene_parts(scene,t)
        names=[p['entity_id']+'/'+p.get('component','part_'+str(i)) for i,p in enumerate(parts)]
        _,joint=render_parts(parts,A@bundle['K'][t],bundle['c2w'][t],h,width)
        for eid,pid,key,mask in components:
            indices=[i for i,p in enumerate(parts) if p['entity_id']==eid and p.get('component')==pid]
            if len(indices)!=1:raise ValueError('Observed component must map to one persistent render part')
            index=indices[0]
            _,solo=render_parts([parts[index]],A@bundle['K'][t],bundle['c2w'][t],h,width)
            target=np.asarray(Image.fromarray(mask[t]).resize((width,h),Image.Resampling.NEAREST),bool)
            row=partition(target,solo==0,joint,index,names);row.update(component=key,frame=t);rows.append(row)
    summary={}
    for _,_,key,_ in components:
        rr=[r for r in rows if r['component']==key]
        totals={field:sum(r[field] for r in rr) for field in ['source_pixels','explained_pixels','projection_miss_pixels','occlusion_miss_pixels','false_visible_pixels','visible_proxy_pixels','solo_proxy_pixels']}
        assert totals['source_pixels']==sum(totals[field] for field in ['explained_pixels','projection_miss_pixels','occlusion_miss_pixels'])
        blockers={}
        for row in rr:
            for name,count in row['blockers'].items():blockers[name]=blockers.get(name,0)+count
        summary[key]=dict(totals=totals,blockers=blockers,
                          source_fractions={field:totals[field]/max(totals['source_pixels'],1) for field in ['explained_pixels','projection_miss_pixels','occlusion_miss_pixels']},
                          worst_occlusion_frames=sorted(rr,key=lambda r:r['occlusion_miss_pixels']/max(r['source_pixels'],1),reverse=True)[:5])
    report=dict(scene=reference(scene_path),geometry=scene['geometry_manifest'],component_observations=bindings,
                render_hw=[h,width],summary=summary,frames=rows,code=reference(__file__),training_accepted=False,
                scope='Partition of the SAME observed visible component pixels. Missing component-alone projection is a shape/position/scale issue; a covered pixel lost in the scene is a depth/occlusion issue. No hidden source mask or true anatomy is assumed. Segmentation errors remain possible.')
    write_json(out,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();report=evaluate(Path(args.scene),Path(args.out))
    print(report['summary'],flush=True)


if __name__=='__main__':main()
