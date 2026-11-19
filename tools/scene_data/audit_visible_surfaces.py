"""Read-only attribution of component/ownership errors in an existing scene.

Render no new hypothesis. Compare solo and scene-visible support, and retain
which primitive owns each error. This separates silhouette mismatch from fixed
occluders, evidence binding and coarse human support without deleting evidence.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def agreement(pred,target):
    intersection=int((pred&target).sum());union=int((pred|target).sum())
    return dict(source_pixels=int(target.sum()),proxy_pixels=int(pred.sum()),intersection=intersection,
                false_positive=int((pred&~target).sum()),false_negative=int((target&~pred).sum()),
                coverage=intersection/max(int(target.sum()),1),iou=intersection/max(union,1))


def evaluate(scene_path,width=160):
    from scene_baseline.scene import load_scene
    from scene_baseline.geometry import scene_parts,render_parts
    from scene_baseline.storage import verify,read_json
    scene_path=Path(scene_path);before=ref(scene_path)
    scene,_,bundle=load_scene(scene_path);n,H,W=bundle['depth'].shape;h=round(width*H/W)
    A=np.array([[width/W,0,(width/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    doc=read_json(verify(scene['masks_manifest']))
    if doc['geometry_manifest']!=scene['geometry_manifest']:raise ValueError('Cross-source entity observations')
    with np.load(verify(doc['data'])) as z:owners=z['masks'];ids=z['ids'].tolist()
    components={};bindings={}
    for entity in scene['entities']:
        for name,binding in entity.get('component_observations',{}).items():
            source=read_json(verify(binding['manifest']))
            if source['geometry_manifest']!=scene['geometry_manifest'] or source['data']!=binding['data']:
                raise ValueError('Cross-source component observations')
            with np.load(verify(binding['data'])) as z:mask=z['masks'][z['ids'].tolist().index(binding['candidate'])]
            if mask.shape!=(n,H,W):raise ValueError('Component timeline differs')
            components[entity['id']+'/'+name]=mask;bindings[entity['id']+'/'+name]=binding
    resize=lambda mask:np.asarray(Image.fromarray(mask).resize((width,h),Image.Resampling.NEAREST),bool)
    rows=[];conflicts=[]
    for t in range(n):
        K=A@bundle['K'][t];camera=bundle['c2w'][t];parts=scene_parts(scene,t)
        _,labels=render_parts(parts,K,camera,h,width)
        part_names=[part['entity_id']+'/'+part.get('component','part_'+str(i)) for i,part in enumerate(parts)]
        truth=np.array([resize(mask[t]) for mask in owners]);unambiguous=truth.sum(0)==1
        targets={key:resize(mask[t]) for key,mask in components.items()}
        solo_labels={};solo_parts={}
        for entity in scene['entities']:
            selected=[i for i,part in enumerate(parts) if part['entity_id']==entity['id']]
            _,local_labels=render_parts([parts[i] for i in selected],K,camera,h,width)
            mapping=np.array(selected+[-1]);solo_labels[entity['id']]=mapping[local_labels]
            solo_parts[entity['id']]=local_labels>=0
        for key,target in targets.items():
            eid,component=key.split('/',1)
            choices=[i for i,part in enumerate(parts) if part['entity_id']==eid and part.get('component')==component]
            if len(choices)!=1:raise ValueError('Component must have one analytic render part')
            index=choices[0];depth,_=render_parts([parts[index]],K,camera,h,width);solo=np.isfinite(depth)
            visible=labels==index;same_entity=solo_labels[eid]==index
            wrong=visible&~target;missing=target&~visible
            false_owners={}
            for j,owner in enumerate(ids):
                false_owners[owner]=int((wrong&truth[j]&unambiguous).sum())
            missing_by={part_names[i]:int((missing&(labels==i)).sum()) for i in range(len(parts)) if (missing&(labels==i)).any()}
            rows.append(dict(frame=t,component=key,solo=agreement(solo,target),assembly_visible=agreement(same_entity,target),
                scene_visible=agreement(visible,target),solo_hidden_by_same_entity=int((solo&~same_entity).sum()),
                assembly_hidden_by_other_entity=int((same_entity&~visible).sum()),
                source_component_outside_entity=int((target&~truth[ids.index(eid)]).sum()),
                false_positive_source_owners=false_owners,
                false_positive_unknown_or_ambiguous=int((wrong&~unambiguous).sum()),missing_by_part=missing_by))
        for j,eid in enumerate(ids):
            target=truth[j]&unambiguous;support=target&solo_parts[eid]
            for other in ids:
                if other==eid:continue
                front=np.zeros((h,width),bool)
                for index,part in enumerate(parts):
                    if part['entity_id']==other:front|=labels==index
                wrong=support&front;fraction=float(wrong.sum()/max(support.sum(),1))
                if support.sum()<20 or fraction<=.12:continue
                inside={key:int((wrong&mask).sum()) for key,mask in targets.items() if key.startswith(eid+'/')}
                support_parts={part_names[i]:int((wrong&(solo_labels[eid]==i)).sum()) for i,part in enumerate(parts)
                               if part['entity_id']==eid and (wrong&(solo_labels[eid]==i)).any()}
                occluders={part_names[i]:int((wrong&(labels==i)).sum()) for i,part in enumerate(parts)
                           if part['entity_id']==other and (wrong&(labels==i)).any()}
                conflicts.append(dict(frame=t,visible_owner=eid,wrong_front_entity=other,represented_source_pixels=int(support.sum()),
                    wrong_pixels=int(wrong.sum()),fraction=fraction,inside_observed_components=inside,
                    owner_proxy_support_by_part=support_parts,wrong_front_by_part=occluders))
    if before!=ref(scene_path):raise ValueError('Read-only scene changed')
    return dict(schema='scene_data.visible_surface_partition.v1',scene=before,geometry=scene['geometry_manifest'],
        entity_masks=scene['masks_manifest'],component_observations=bindings,code=ref(__file__),width=width,
        components=rows,ownership_conflicts=conflicts,training_accepted=False,
        scope='Only the selected existing geometry is rendered. Error partitions do not establish source amodal truth or justify changing acceptance thresholds.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--scene',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();report=evaluate(args.scene)
    with Path(args.out).open('x') as stream:json.dump(report,stream,indent=2)
    print('PARTITION',len(report['components']),len(report['ownership_conflicts']),flush=True)
