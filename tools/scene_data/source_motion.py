"""Observed image-plane root motion; valid only with stable, uncropped occupancy."""
import numpy as np


def lateral_motion_contract(mask,expected,min_displacement=.15,min_known_fraction=.8):
    q=np.asarray(mask,bool)
    if q.ndim!=3 or len(q)<5:raise ValueError('Invalid temporal mask')
    if expected not in ('left_to_right','right_to_left','stationary'):raise ValueError('Unsupported root action')
    area=q.sum((1,2));n,h,w=q.shape
    border=q[:,0].any(1)|q[:,-1].any(1)|q[:,:,0].any(1)|q[:,:,-1].any(1)
    known=(area>=20) if expected=='stationary' else (area>=20)&~border;issues=[]
    if known.mean()<min_known_fraction or not known[:max(2,n//8)].any() or not known[-max(2,n//8):].any():
        return {'passed':False,'issues':['insufficient_full_object_motion_evidence'],'expected':expected,'known_frames':int(known.sum()),'total_frames':n,'scope':'Visible-mask motion only; no extrapolation through crop or occlusion'}
    median=float(np.median(area[known]));ratio=area[known]/median
    if ((ratio<.5)|(ratio>2)).mean()>.2:issues.append('unstable_object_extent')
    centers=np.array([[np.nonzero(frame)[1].mean()/w,np.nonzero(frame)[0].mean()/h] if k else [np.nan,np.nan] for frame,k in zip(q,known)])
    k=max(2,n//8);start=np.nanmedian(centers[:k],axis=0);end=np.nanmedian(centers[-k:],axis=0)
    if expected=='stationary':
        drift=float(np.max(np.linalg.norm(centers[known]-np.nanmedian(centers[known],axis=0),axis=1)))
        if drift>.03:issues.append('declared_stationary_entity_moves')
        return {'passed':not issues,'issues':issues,'expected':expected,'max_center_drift':drift,'known_frames':int(known.sum()),'total_frames':n,'scope':'Observed image-plane stationarity, camera review remains separate'}
    sign=1 if expected=='left_to_right' else -1;displacement=float(sign*(end[0]-start[0]))
    if displacement<min_displacement:issues.append('insufficient_requested_lateral_displacement')
    x=sign*centers[known,0];backtrack=float(np.max(np.maximum.accumulate(x)-x))
    if backtrack>max(.03,.25*max(displacement,0)):issues.append('root_motion_reverses')
    return {'passed':not issues,'issues':issues,'expected':expected,'start_center':start.tolist(),'end_center':end.tolist(),'signed_displacement':displacement,'max_backtrack':backtrack,'known_frames':int(known.sum()),'total_frames':n,'scope':'Single-view visible occupancy motion; semantic identity, camera and topology review remain separate'}


def observed_root_checks(recipe,run_dir,bind_observation):
    from scene_baseline.storage import verify
    specs=recipe.get('root_motion_checks',[])
    if not specs:raise ValueError('Root action requires explicit semantic observation check')
    reports=[]
    for spec in specs:
        b=bind_observation(run_dir,spec['observation'])
        with np.load(verify(b['data'])) as z:q=z['masks'][z['ids'].tolist().index(b['candidate'])]
        reports.append({**lateral_motion_contract(q,spec.get('expected',recipe['expected_action'])),'entity':spec['entity'],'observation':b})
    return reports


def observed_root_candidate(recipe,run_dir,bind_observation):
    matches=[]
    for action in ('left_to_right','right_to_left'):
        trial={**recipe,'expected_action':action}
        checks=observed_root_checks(trial,run_dir,bind_observation)
        if checks and all(x['passed'] for x in checks):matches.append((action,checks))
    if len(matches)!=1:return None
    action,checks=matches[0]
    labels={e['id']:e['label'] for e in recipe['observations']}
    direction={'left_to_right':'right','right_to_left':'left'}[action]
    references=' '.join(f"Image {i+1} supplies only the appearance of the {labels[item['entity']]}." for i,item in enumerate(recipe['appearance']))
    motions=' '.join(f"The {labels[spec['entity']]} stays stationary." if spec.get('expected')=='stationary' else f"The {labels[spec['entity']]} moves toward the {direction} side of the image, following Video 1." for spec in recipe['root_motion_checks'])
    prompt='Create one continuous four-second photorealistic shot. Video 1 supplies bounding volumes, camera framing, scales, depth and trajectories. Replace every proxy surface with realistic appearance. '+references+' Images are independent normalized cutouts and supply no spatial layout. '+motions+' Preserve the full visible object, path, relative scale and occlusion from Video 1. Generate natural environmental motion from text. Fixed camera, fixed identities, no extra objects, no proxy blocks, no labels, no watermark, no audio.'
    return {'policy':'observed_dataset_candidate','family':'root_motion','action':action,'prompt':prompt,'checks':checks,'source_prompt_fidelity':False,'training_accepted':False,'requires_independent_visual_verification':True,'scope':'Actual observed lateral motion; no inherited departure or separation claim'}
