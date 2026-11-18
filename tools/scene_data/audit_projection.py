"""Attribute rigid-object errors to source -> proxy -> downstream projections.

Uses unchanged spatial_contract thresholds and original raw visible masks.
Clip-average IoU cannot conceal a temporally localized projection displacement.
This audit never changes cameras, trajectories, masks, or previous acceptance.
"""
import argparse,json
from pathlib import Path
import numpy as np
from quality import spatial_contract


def measurements(masks):
    rows=[]
    for t,mask in enumerate(masks):
        y,x=np.nonzero(mask);h,w=mask.shape
        rows.append(dict(frame=t,known=len(x)>=5,visible_area=float(mask.mean()),
                         center=[float(x.mean()/w),float(y.mean()/h)] if len(x) else [0.,0.]))
    return rows


def audit(scene_path,plan_path,downstream=None,width=256):
    from scene_baseline.scene import load_scene
    from scene_baseline.storage import verify,reference,read_json
    from scene_baseline.geometry import scene_parts,render_parts
    s,_,bundle=load_scene(scene_path);plan=read_json(plan_path)
    if plan['geometry']!=s['geometry_manifest']:
        raise ValueError('Projection plan belongs to another source')
    specs={e['id']:e for e in plan['entities']}
    eligible={e['id'] for e in s['entities'] if specs[e['id']]['representation'] in ('box','horizontal_surface')
              and e['motion'] in ('rigid','static') and not e.get('component_observations')}
    n,H,W=bundle['depth'].shape;h=round(width*H/W)
    A=np.array([[width/W,0,(width/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    proxy={eid:[] for eid in eligible}
    for t in range(n):
        parts=scene_parts(s,t);_,labels=render_parts(parts,A@bundle['K'][t],bundle['c2w'][t],h,width)
        for eid in eligible:
            visible=np.isin(labels,[j for j,p in enumerate(parts) if p['entity_id']==eid])
            proxy[eid].append(visible)
    source={};components={};bindings={}
    for eid in sorted(eligible):
        binding=specs[eid]['observation'];verify(binding['manifest'])
        with np.load(verify(binding['data'])) as z:
            masks=z['masks'][z['ids'].tolist().index(binding['candidate'])]
        if masks.shape!=(n,H,W):raise ValueError('Source masks do not match geometry coordinates/timeline')
        source[eid]=measurements(masks);proxy[eid]=measurements(proxy[eid])
        components[eid]={'source_to_proxy':spatial_contract(source[eid],proxy[eid])}
        bindings[eid]=binding
    execution=[]
    for directory in downstream or []:
        directory=Path(directory);quality=read_json(directory/'quality.json')
        if quality['source_scene']!=reference(scene_path):raise ValueError('Cross-scene downstream audit')
        entities={};mask_refs={}
        for eid in sorted(eligible):
            path=directory/(eid+'_occupancy.npz')
            if not path.exists():
                entities[eid]={'status':'missing_generated_mask','passed':False};continue
            with np.load(path) as z:rows=measurements(z['masks'])
            if len(rows)!=n:raise ValueError('Downstream sampled timeline differs')
            entities[eid]={'source_to_output':spatial_contract(source[eid],rows),
                           'proxy_to_output':spatial_contract(proxy[eid],rows)}
            mask_refs[eid]=reference(path)
        execution.append(dict(evaluation=reference(directory/'quality.json'),generated_masks=mask_refs,components=entities))
    return dict(schema='scene_data.projection.v1',scene=reference(scene_path),plan=reference(plan_path),
                code={'audit':reference(__file__),'contract':reference(Path(__file__).with_name('quality.py'))},
                source_observations=bindings,components=components,
                passed=bool(components) and all(v['source_to_proxy']['passed'] for v in components.values()),
                downstream=execution,training_accepted=False,
                scope='Ideal hard-render visible rigid occupancy at normalized clip progress; raw source masks, same .06 center/area/coverage contracts. Human partial silhouettes and articulation are outside this audit. Does not certify camera truth, timing, or decoded video appearance.')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--plan',required=True)
    ap.add_argument('--downstream',action='append',default=[]);ap.add_argument('--out',required=True);a=ap.parse_args()
    result=audit(a.scene,a.plan,a.downstream)
    with Path(a.out).open('x') as f:json.dump(result,f,indent=2)
    print('PROJECTION',result['passed'],{k:v['source_to_proxy'].get('center_error_p90') for k,v in result['components'].items()},flush=True)


if __name__=='__main__':main()
