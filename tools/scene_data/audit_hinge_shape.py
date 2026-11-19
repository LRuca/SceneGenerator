"""Read-only lid thickness/angle identifiability diagnostic on frozen evidence.

No selected hypothesis is written back into a scene. All objects use the same
dimensionless grid and fixed first/middle/last frames. Costs retain the existing
initializer's silhouette/depth weighting; separate terms are also retained.
"""
import argparse,json
from pathlib import Path
import numpy as np

THICKNESS_TO_BASE_HEIGHT=(.05,.1,.2,.4,.8,1.)
ANGLES_DEG=np.arange(0.,176.,2.5)


def contact_lid_matrix(width,thickness,length,height,theta,side):
    """Lower rear edge is on the base rim; underside touches rim when closed."""
    from scene_baseline.hinge_sequence_v21 import lid_matrix
    matrix=lid_matrix(width,thickness,length,height,theta,side)
    matrix[:3,3]+=matrix[:3,1]/2
    return matrix


def evaluate(scene_path,plan_path):
    from PIL import Image
    from scene_baseline.scene import load_scene,points_for_mask
    from scene_baseline.storage import reference,read_json,verify
    from scene_baseline.hinge_sequence_v21 import lid_matrix,project_mask
    scene,_,bundle=load_scene(scene_path);scene_ref=reference(scene_path)
    plan=read_json(plan_path)
    if plan['geometry']!=scene['geometry_manifest']:raise ValueError('Cross-source plan')
    n,H,W=bundle['depth'].shape;frames=sorted({0,n//2,n-1});entities=[]
    for entity in scene['entities']:
        if entity.get('deformation',{}).get('joint_names')!=['lid_hinge']:continue
        spec=next(e for e in plan['entities'] if e['id']==entity['id'])
        binding=spec['lid_observation'];manifest=read_json(verify(binding['manifest']))
        if manifest['geometry_manifest']!=scene['geometry_manifest'] or manifest['data']!=binding['data']:raise ValueError('Cross-source lid observation')
        with np.load(verify(binding['data'])) as z:mask=z['masks'][z['ids'].tolist().index(binding['candidate'])].copy()
        # Match initialization's clipping to the parent's visible occupancy.
        parent=spec['observation']
        with np.load(verify(parent['data'])) as z:mask &= z['masks'][z['ids'].tolist().index(parent['candidate'])]
        if mask.shape!=(n,H,W):raise ValueError('Lid timeline mismatch')
        _,points=points_for_mask(bundle,mask,max_points=400)
        names=entity['deformation']['part_ids'];lid_index=names.index('lid')
        original=np.array(entity['deformation']['part_to_entity'])[:,lid_index]
        width,thickness,length=np.linalg.norm(original[0,:3,:3],axis=0)
        wall=next(p for p in entity['parts'] if p['id']=='left')
        height=float(np.linalg.norm(np.array(wall['canonical_to_entity'])[:3,1]))
        ratios=sorted(set([thickness/height,*THICKNESS_TO_BASE_HEIGHT]))
        side=entity['initialization']['hinge_sequence']['hinge_side']
        roots=np.array(entity['entity_to_world']);rows=[]
        for frame in frames:
            T=roots[0 if len(roots)==1 else frame];pp=points[frame]
            if mask[frame].sum()<20 or len(pp)<12:raise ValueError('Diagnostic key state unobservable')
            local=(pp-T[:3,3])@T[:3,:3]
            target=np.asarray(Image.fromarray(mask[frame]).resize((96,round(96*H/W)),Image.Resampling.NEAREST),bool)
            for convention,matrix_fn in [('legacy_midplane_pivot',lid_matrix),('rim_contact_pivot',contact_lid_matrix)]:
                for ratio in ratios:
                    candidate_thickness=height*ratio;landscape=[]
                    for degrees in ANGLES_DEG:
                        matrix=matrix_fn(width,candidate_thickness,length,height,np.deg2rad(degrees),side)
                        pred=project_mask(matrix,T,bundle['K'][frame],bundle['c2w'][frame],H,W)
                        q=(local-matrix[:3,3])@np.linalg.inv(matrix[:3,:3]).T
                        delta=np.maximum(np.abs(q)-.5,0)*[width,candidate_thickness,length]
                        geometry=float(np.median(np.linalg.norm(delta,axis=-1)))/max(width,length)
                        intersection=int((pred&target).sum());iou=intersection/max(int((pred|target).sum()),1)
                        landscape.append(dict(angle_deg=float(degrees),iou=iou,coverage=intersection/max(int(target.sum()),1),
                                              depth_cost=geometry,cost=1-iou+2*min(geometry,1)))
                    rows.append(dict(frame=frame,pivot=convention,thickness_to_base_height=ratio,
                                     source_pixels=int(target.sum()),landscape=landscape,
                                     best_joint=min(landscape,key=lambda r:r['cost']),
                                     best_silhouette=max(landscape,key=lambda r:r['iou']),
                                     best_depth=min(landscape,key=lambda r:r['depth_cost']),closed=landscape[0]))
        summaries=[]
        for frame in frames:
            rr=[r for r in rows if r['frame']==frame]
            legacy=next(r for r in rr if r['pivot']=='legacy_midplane_pivot' and r['thickness_to_base_height']==thickness/height)
            best=min(rr,key=lambda r:r['best_joint']['cost']);closed=min(rr,key=lambda r:r['closed']['cost'])
            def brief(row,field):return {k:row[k] for k in ['pivot','thickness_to_base_height']}|row[field]
            summaries.append(dict(frame=frame,original_angle_deg=float(np.rad2deg(entity['deformation']['joint_angles'][frame][0])),
                                  legacy_best=brief(legacy,'best_joint'),best_joint=brief(best,'best_joint'),best_closed=brief(closed,'closed')))
        entities.append(dict(entity=entity['id'],dimensions=dict(width=float(width),base_height=height,length=float(length),lid_thickness=float(thickness)),
                             fixed_hinge_side=side,observations=dict(lid=binding,parent=parent),summaries=summaries,rows=rows))
    if not entities:raise ValueError('No hollow revolute entity')
    if reference(scene_path)!=scene_ref:raise ValueError('Scene changed during read-only audit')
    return dict(schema='scene_data.hinge_shape_audit.v1',scene=scene_ref,plan=reference(plan_path),geometry=scene['geometry_manifest'],
                frames=frames,thickness_ratios=list(THICKNESS_TO_BASE_HEIGHT),angles_deg=ANGLES_DEG.tolist(),entities=entities,
                code=reference(__file__),training_accepted=False,scene_modified=False,
                scope='Forward hypotheses only on frozen root, base, width, length, camera, masks, hinge side. Three fixed states, not temporal fitting. Same initializer cost, component-alone convex projection, no joint occlusion. A better hypothesis diagnoses sensitivity; it does not establish true thickness, closure, or a transferable repair.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',required=True);parser.add_argument('--plan',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();report=evaluate(args.scene,args.plan)
    with Path(args.out).open('x') as stream:json.dump(report,stream,indent=2)
    print('HINGE SHAPE AUDIT',[(e['entity'],e['summaries']) for e in report['entities']],flush=True)
