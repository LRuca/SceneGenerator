"""One geometry-only counterfactual: preserve observed near envelope on expansion.

Keep all states, part transforms and other entities fixed. Use only source-bound
base observations to reconstruct the original extent, then apply the generic
single-sided amodal rule. No fitting or state search.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np


def check(scene_path,plan_path,out):
    from scene_baseline.scene import load_scene,points_for_mask
    from scene_baseline.storage import verify,read_json,reference,write_json
    from scene_baseline.amodal_extent import anchored_extent
    from scene_baseline.component_quality import evaluate as components
    from scene_baseline.review_scene_v16 import evaluate as review
    from component_states import evaluate as states
    from audit_foreground_exclusion import evaluate as exclusion
    from audit_visible_surfaces import evaluate as partition
    from scene_baseline.support_relation_quality import evaluate as support
    scene,_,bundle=load_scene(scene_path);plan=read_json(plan_path);out=Path(out);out.mkdir(exist_ok=False)
    if plan['geometry']!=scene['geometry_manifest']:raise ValueError('Cross-source plan')
    before=reference(scene_path);proposal=copy.deepcopy(scene);records=[]
    def mask(binding):
        doc=read_json(verify(binding['manifest']))
        if doc['geometry_manifest']!=scene['geometry_manifest'] or doc['data']!=binding['data']:
            raise ValueError('Cross-source extent evidence')
        with np.load(verify(binding['data'])) as z:return z['masks'][z['ids'].tolist().index(binding['candidate'])].copy()
    for entity in proposal['entities']:
        if entity.get('deformation',{}).get('joint_names')!=['lid_hinge']:continue
        spec=next(e for e in plan['entities'] if e['id']==entity['id'])
        visible=mask(spec['base_observation'])&mask(spec['observation'])
        _,by=points_for_mask(bundle,visible,max_points=400)
        points=np.concatenate([row for row in by if len(row)>12])
        matrices=np.asarray(entity['entity_to_world'],float)
        if not np.allclose(matrices,matrices[0],atol=1e-7):raise ValueError('Shared extent requires stationary base')
        basis=matrices[0,:3,:3];local=points@basis
        lo,hi=np.quantile(local,[.03,.97],axis=0)
        # The diagnostic must reconstruct the original envelope center exactly;
        # applying this adapter to already calibrated/anchored geometry is invalid.
        if not np.allclose(basis@((lo+hi)/2),matrices[0,:3,3],atol=1e-8):
            raise ValueError('Input is not the original uncalibrated observation-envelope center')
        lid=np.asarray(entity['deformation']['part_to_entity'])[0,entity['deformation']['part_ids'].index('lid')]
        inferred=hi-lo;inferred[2]=np.linalg.norm(lid[:3,2])
        center,record=anchored_extent(lo,hi,inferred,bundle['c2w'][:,:3,3]@basis,[2])
        delta=basis@center-matrices[0,:3,3]
        matrices[:,:3,3]+=delta;entity['entity_to_world']=matrices.tolist()
        entity['initialization']['amodal_extent']=record
        records.append(dict(entity=entity['id'],base_observation=spec['base_observation'],parent_observation=spec['observation'],
                            delta_world=delta.tolist(),envelope=record))
    if not records:raise ValueError('No observed assembly for extent check')
    proposal['stage']='amodal_extent_counterfactual_states_and_local_geometry_fixed_not_accepted'
    write_json(out/'scene.json',proposal)
    comp=components(out/'scene.json',out/'components.json');state=states(out/'scene.json',out/'components.json')
    write_json(out/'component_states.json',state)
    ownership,panels=review(out/'scene.json');write_json(out/'whole_scene.json',ownership)
    from PIL import Image
    Image.fromarray(np.concatenate(panels,0)).save(out/'source_proxy.jpg')
    negative=exclusion(out/'scene.json');write_json(out/'foreground_exclusion.json',negative)
    write_json(out/'surface_partition.json',partition(out/'scene.json'))
    support_report=support(proposal);write_json(out/'support.json',support_report)
    if before!=reference(scene_path):raise ValueError('Original scene changed')
    write_json(out/'result.json',dict(scene=reference(out/'scene.json'),input=before,plan=reference(plan_path),code=reference(__file__),
        policy=reference(__import__('scene_baseline.amodal_extent',fromlist=['']).__file__),records=records,
        critical_states_passed=state['passed'],critical_issues=state['issues'],foreground_exclusion_passed=negative['passed'],
        source_unchanged=True,solver_calls=0,fitting_calls=0,training_accepted=False,
        scope='Counterfactual shared-root translation only. Does not certify current angles after moving their shared root. Independent original gates preserved.'))
    print('EXTENT',Path(scene_path).parent.name,state['passed'],negative['passed'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--scene',required=True);ap.add_argument('--plan',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();check(args.scene,args.plan,args.out)
