"""Observed image-plane root motion; valid only with stable, uncropped occupancy."""
import numpy as np


def terminal_root_hold_contract(mask):
    q=np.asarray(mask,bool)
    if q.ndim!=3 or len(q)<5:raise ValueError('Invalid terminal motion mask')
    n,h,w=q.shape;k=max(3,int(np.ceil(n*.2)))
    area=q.sum((1,2));border=q[:,0].any(1)|q[:,-1].any(1)|q[:,:,0].any(1)|q[:,:,-1].any(1)
    known=(area>=20)&~border
    centers=np.array([[np.nonzero(frame)[1].mean()/w,np.nonzero(frame)[0].mean()/h] if ok else [np.nan,np.nan] for frame,ok in zip(q,known)])
    if known[-k:].mean()<.8 or not known[:max(2,n//8)].any():
        return {'passed':False,'issues':['insufficient_terminal_hold_evidence'],'terminal_known_fraction':float(known[-k:].mean())}
    start=np.nanmedian(centers[:max(2,n//8)],axis=0);end=np.nanmedian(centers[-k:],axis=0)
    span=float(np.linalg.norm(end-start));tail=centers[-k:][known[-k:]]
    extent=float(np.linalg.norm(tail[:,None]-tail[None,:],axis=-1).max())
    limit=min(.03,max(.003,.05*span))
    return {'passed':extent<=limit,'issues':[] if extent<=limit else ['source_missing_terminal_root_hold'],
            'terminal_known_fraction':float(known[-k:].mean()),'terminal_extent':extent,'extent_limit':limit,
            'scope':'Last 20% of source visible occupancy remains within 5% of full displacement, bounded by .003-.03 image fractions; no trajectory modification'}


def terminal_phase_comparison(source_mask,output_mask=None):
    source=terminal_root_hold_contract(source_mask)
    if not source['passed']:
        return {'status':'not_established_by_source','passed':False,'source':source,
                'issues':['source_terminal_hold_not_established'],'training_accepted':False}
    if output_mask is None:
        return {'status':'insufficient_output_evidence','passed':False,'source':source,
                'issues':['missing_output_terminal_evidence'],'training_accepted':False}
    output=terminal_root_hold_contract(output_mask)
    issues=['output_missing_terminal_root_hold' if issue=='source_missing_terminal_root_hold' else issue
            for issue in output['issues']]
    # Do not let an exaggerated generated trajectory enlarge the allowed hold.
    if output.get('terminal_extent',float('inf'))>source['extent_limit'] and 'output_missing_terminal_root_hold' not in issues:
        issues.append('output_missing_terminal_root_hold')
    passed=not issues
    return {'status':'passed' if passed else 'rejected_or_insufficient_evidence',
            'passed':passed,'source':source,'output':output,'issues':issues,'bound_extent_limit':source['extent_limit'],
            'training_accepted':False,'scope':'Source-supported final 20% occupancy hold at normalized progress; not exact stop time, dense physical pose or complete motion acceptance'}


def lateral_motion_contract(mask,expected,min_displacement=.15,min_known_fraction=.8,occluders=None):
    q=np.asarray(mask,bool)
    if q.ndim!=3 or len(q)<5:raise ValueError('Invalid temporal mask')
    if expected not in ('left_to_right','right_to_left','stationary'):raise ValueError('Unsupported root action')
    raw_area=q.sum((1,2));retained=np.ones(len(q));excluded=False
    if occluders is not None:
        if expected!='stationary':raise ValueError('Occlusion compensation only applies to declared stationary evidence')
        occ=np.asarray(occluders,bool)
        if occ.shape!=q.shape:raise ValueError('Occluder timeline/coordinates differ')
        q=q&~occ.any(0);retained=q.sum((1,2))/np.maximum(raw_area,1);excluded=True
    area=q.sum((1,2));n,h,w=q.shape
    border=q[:,0].any(1)|q[:,-1].any(1)|q[:,:,0].any(1)|q[:,:,-1].any(1)
    known=(area>=20)&(retained>=.2) if expected=='stationary' else (area>=20)&~border;issues=[]
    evidence={'occlusion_compensated':excluded,'min_retained_visible_fraction':float(retained.min()),'scope':'Stationary checks use a fixed region outside all declared moving-occluder tracks, not changing visible-mask centroids. This is not proof of camera pose.'} if expected=='stationary' else {}
    if known.mean()<min_known_fraction or not known[:max(2,n//8)].any() or not known[-max(2,n//8):].any():
        return {'passed':False,'issues':['insufficient_stationary_anchor_evidence' if expected=='stationary' else 'insufficient_full_object_motion_evidence'],'expected':expected,'known_frames':int(known.sum()),'total_frames':n,'stationary_evidence':evidence,'scope':'Visible-mask motion only; no extrapolation through crop or occlusion'}
    median=float(np.median(area[known]));ratio=area[known]/median
    if ((ratio<.5)|(ratio>2)).mean()>.2:issues.append('unstable_object_extent')
    centers=np.array([[np.nonzero(frame)[1].mean()/w,np.nonzero(frame)[0].mean()/h] if k else [np.nan,np.nan] for frame,k in zip(q,known)])
    k=max(2,n//8);start=np.nanmedian(centers[:k],axis=0);end=np.nanmedian(centers[-k:],axis=0)
    if expected=='stationary':
        drift=float(np.max(np.linalg.norm(centers[known]-np.nanmedian(centers[known],axis=0),axis=1)))
        if drift>.03:issues.append('declared_stationary_entity_moves')
        return {'passed':not issues,'issues':issues,'expected':expected,'max_center_drift':drift,'known_frames':int(known.sum()),'total_frames':n,'stationary_evidence':evidence,'scope':'Observed stable image-plane support region; full object and camera review remain separate'}
    sign=1 if expected=='left_to_right' else -1;displacement=float(sign*(end[0]-start[0]))
    if displacement<min_displacement:issues.append('insufficient_requested_lateral_displacement')
    x=sign*centers[known,0];backtrack=float(np.max(np.maximum.accumulate(x)-x))
    if backtrack>max(.03,.25*max(displacement,0)):issues.append('root_motion_reverses')
    return {'passed':not issues,'issues':issues,'expected':expected,'start_center':start.tolist(),'end_center':end.tolist(),'signed_displacement':displacement,'max_backtrack':backtrack,'known_frames':int(known.sum()),'total_frames':n,'scope':'Single-view visible occupancy motion; semantic identity, camera and topology review remain separate'}


def observed_root_checks(recipe,run_dir,bind_observation):
    from scene_baseline.storage import verify
    specs=recipe.get('root_motion_checks',[])
    if not specs:raise ValueError('Root action requires explicit semantic observation check')
    reports=[];dynamic={}
    for item in recipe['observations']:
        if item.get('motion') in (None,'static'):continue
        b=bind_observation(run_dir,item['id'])
        with np.load(verify(b['data'])) as z:q=z['masks'][z['ids'].tolist().index(b['candidate'])]
        dynamic[item['id']]=(b,q)
    for spec in specs:
        b=bind_observation(run_dir,spec['observation'])
        with np.load(verify(b['data'])) as z:q=z['masks'][z['ids'].tolist().index(b['candidate'])]
        expected=spec.get('expected',recipe['expected_action'])
        others={eid:v for eid,v in dynamic.items() if eid!=spec['observation']} if expected=='stationary' else {}
        occluders=np.logical_or.reduce([v[1] for v in others.values()]) if others else None
        report=lateral_motion_contract(q,expected,occluders=occluders)
        if spec.get('terminal_hold'):
            if expected=='stationary':raise ValueError('Terminal moving-object hold is separate from whole-clip stationarity')
            hold=terminal_root_hold_contract(q);report['terminal_hold']=hold
            report['passed']=report['passed'] and hold['passed'];report['issues']+=hold['issues']
        reports.append({**report,'entity':spec['entity'],'observation':b,'stationary_occluder_evidence':{eid:v[0] for eid,v in others.items()}})
    return reports


def observed_terminal_phases(recipe,run_dir,bind_observation):
    phases={}
    for spec in recipe['root_motion_checks']:
        if spec.get('expected')=='stationary':continue
        b=bind_observation(run_dir,spec['observation'])
        from scene_baseline.storage import verify
        with np.load(verify(b['data'])) as z:q=z['masks'][z['ids'].tolist().index(b['candidate'])]
        phases[spec['entity']]=terminal_root_hold_contract(q)
    return phases


def observed_root_candidate(recipe,run_dir,bind_observation):
    matches=[]
    for action in ('left_to_right','right_to_left'):
        trial={**recipe,'expected_action':action}
        checks=observed_root_checks(trial,run_dir,bind_observation)
        if checks and all(x['passed'] for x in checks):matches.append((action,checks))
    if len(matches)!=1:return None
    action,checks=matches[0]
    phases=observed_terminal_phases(recipe,run_dir,bind_observation)
    labels={e['id']:e['label'] for e in recipe['observations']}
    direction={'left_to_right':'right','right_to_left':'left'}[action]
    references=' '.join(f"Image {i+1} supplies only the {'material' if item['role']=='material_only' else 'appearance'} of the {labels[item['entity']]}." for i,item in enumerate(recipe['appearance']))
    motions=' '.join(f"The {labels[spec['entity']]} stays stationary." if spec.get('expected')=='stationary' else f"The {labels[spec['entity']]} moves toward the {direction} side of the image, following Video 1."+(' It then stops and holds its final position through the end of the shot.' if phases[spec['entity']]['passed'] else '') for spec in recipe['root_motion_checks'])
    supports=' '.join(f"Keep the {labels[r['subject']]} supported by the {labels[r['object']]} according to Video 1." for r in recipe['scene_plan'].get('relations',[]) if r.get('relation')=='supported_by')
    prompt='Create one continuous four-second photorealistic shot. Video 1 supplies bounding volumes, camera framing, scales, depth and trajectories. Replace every proxy surface with realistic appearance. '+references+' Images are independent appearance references and supply no spatial layout. '+motions+' '+supports+' Preserve the full visible object, path, relative scale and occlusion from Video 1. Generate natural environmental motion from text. Fixed camera, fixed identities, no extra objects, no proxy blocks, no labels, no watermark, no audio.'
    return {'policy':'observed_dataset_candidate','family':'root_motion','action':action,'prompt':prompt,'checks':checks,'terminal_phase_evidence':phases,'source_prompt_fidelity':False,'training_accepted':False,'requires_independent_visual_verification':True,'scope':'Actual observed lateral motion and evidence-supported terminal hold; no inherited departure or separation claim'}
