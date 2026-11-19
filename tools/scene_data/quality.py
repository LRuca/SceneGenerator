"""Reusable quality contracts for prompt fidelity and downstream control.

A run can execute successfully and still fail data acceptance. Missing evidence
is explicit; geometry/appearance/action/spatial checks remain separate gates.
"""
from __future__ import annotations
import math
import statistics

def quantile(values,p):
    a=sorted(values);t=(len(a)-1)*p;i=int(t);return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(t-i)


def timing_contract(expected_duration,output_frames,output_fps,tolerance_fraction=.05):
    values=[expected_duration,output_frames,output_fps]
    if not all(math.isfinite(x) and x>0 for x in values):raise ValueError('Invalid video timing')
    actual=output_frames/output_fps;tolerance=max(1/output_fps,tolerance_fraction*expected_duration)
    passed=abs(actual-expected_duration)<=tolerance+1e-9
    return {'passed':passed,'issues':[] if passed else ['output_duration_mismatch'],'expected_duration_s':expected_duration,'output_frames':output_frames,'output_fps':output_fps,'actual_duration_s':actual,'tolerance_s':tolerance,'scope':'Conditioning duration only; normalized-progress spatial agreement does not certify native speed or phase timing'}

def motion_contract(angles_deg,expected,closed_max=20.,open_min=45.,max_step=30.):
    a=[float(x) for x in angles_deg]
    if len(a)<5 or not all(math.isfinite(x) for x in a):raise ValueError('Invalid angle sequence')
    k=max(2,len(a)//8);start=float(statistics.median(a[:k]));end=float(statistics.median(a[-k:]));issues=[]
    hold_count=max(3,math.ceil(len(a)*.2));hold=a[-hold_count:]
    temporal_evidence={
        'frames':len(a),'endpoint_window_frames':k,
        'terminal_window':{'start_frame':len(a)-hold_count,'end_frame_inclusive':len(a)-1,
                           'frames':hold_count,'min_deg':min(hold),'max_deg':max(hold),
                           'range_deg':max(hold)-min(hold),'range_limit_deg':15.,
                           'required':expected in ('open_hold','close_hold')},
        'max_frame_step_deg':max(abs(y-x) for x,y in zip(a,a[1:])),
        'thresholds':{'closed_max_deg':closed_max,'open_min_deg':open_min,'max_frame_step_deg':max_step},
        'scope':'Estimated hinge angles in the declared base frame; not independent source-motion measurements. Terminal-window variation alone does not certify a hold.'}
    if max(abs(y-x) for x,y in zip(a,a[1:]))>max_step:issues.append('unsupported_state_jump')
    if expected in ('open_hold','close_hold'):
        if max(hold)-min(hold)>15:issues.append('source_missing_terminal_hold')
    if expected=='open_hold':
        if start>closed_max:issues.append('source_not_initially_closed')
        if end<open_min:issues.append('source_not_terminally_open')
        peak=a[0];drawdown=0.
        for value in a:peak=max(peak,value);drawdown=max(drawdown,peak-value)
        if drawdown>25:issues.append('source_recloses_after_opening')
    elif expected=='close_hold':
        if start<open_min:issues.append('source_not_initially_open')
        if end>closed_max:issues.append('source_not_terminally_closed')
        trough=a[0];rise=0.
        for value in a:trough=min(trough,value);rise=max(rise,value-trough)
        if rise>25:issues.append('source_reopens_after_closing')
    elif expected=='open_close':
        if start>closed_max or end>closed_max or max(a)<open_min:issues.append('source_missing_open_close_cycle')
    else:raise ValueError('Unknown action contract')
    return {'passed':not issues,'issues':issues,'start_deg':start,'end_deg':end,'expected':expected,'temporal_evidence':temporal_evidence,'scope':'geometric state estimate; independent visual check needed on ambiguity'}

def spatial_contract(reference,generated,center_limit=.06,relative_area_limits=(.5,2.),min_known_frames=5,min_known_fraction=.8):
    """Compare masked component trajectories at normalized image coordinates.

    Rows: frame, center [u,v] in [0,1], visible_area in [0,1], known bool.
    Area and occlusion differ for sphere/full-head, so calibrate against the
    source head masks as well as proxy; never treat missing segmentation as zero.
    """
    ref={r['frame']:r for r in reference};gen={r['frame']:r for r in generated};rows=[]
    for frame,r in ref.items():
        g=gen.get(frame)
        if not r.get('known',False) or not g or not g.get('known',False):continue
        ra=float(r['visible_area']);ga=float(g['visible_area'])
        error=None if ra<1e-4 or ga<1e-4 else math.dist(r['center'],g['center'])
        rows.append({'frame':frame,'center_error':error,'area_ratio':ga/max(ra,1e-4),'unexpected_visibility':ra<1e-4 and ga>.003})
    usable=[r['center_error'] for r in rows if r['center_error'] is not None]
    expected=sum(bool(r.get('known',False)) for r in ref.values())
    coverage=len(usable)/max(expected,1)
    if len(usable)<min_known_frames or coverage<min_known_fraction:return {'status':'insufficient_evidence','passed':False,'known_frames':len(usable),'expected_frames':expected,'coverage':coverage,'frames':rows}
    p90=quantile(usable,.9);ratio=[r['area_ratio'] for r in rows];issues=[]
    if p90>center_limit:issues.append('component_trajectory_drift')
    if sum(x<relative_area_limits[0] for x in ratio)/len(ratio)>.2 or sum(x>relative_area_limits[1] for x in ratio)/len(ratio)>.2:issues.append('visibility_or_scale_drift')
    if sum(r['unexpected_visibility'] for r in rows)>2:issues.append('occlusion_not_preserved')
    return {'status':'passed' if not issues else 'rejected','passed':not issues,'issues':issues,'center_error_p90':p90,'known_frames':len(rows),'expected_frames':expected,'coverage':coverage,'frames':rows}


def component_contract(summary):
    """Independent hard-render agreement, with fixed semantic-part thresholds."""
    issues=[]
    for name,metrics in summary.items():
        part=name.rsplit('/',1)[-1]
        minimum_iou={'head':.35,'lid':.5}.get(part,.35)
        if metrics.get('iou',0)<minimum_iou or metrics.get('coverage',0)<.5:
            issues.append({'component':name,'reason':'insufficient_hard_render_agreement','iou':metrics.get('iou'),'coverage':metrics.get('coverage')})
    if not summary:issues.append({'reason':'missing_component_evidence'})
    return {'passed':not issues,'issues':issues,'scope':'fixed semantic thresholds; visual source topology/action review still required'}


def component_state_contract(frames,frame_count,expected_components,angle_sequences=None):
    """Apply existing part thresholds at endpoints and observed motion extrema.

    This supplements, rather than replaces, the whole-clip gate. Key states are
    selected mechanically from the timeline; callers cannot nominate good frames.
    Missing/empty evidence is unresolved, never a zero-error observation.
    """
    if not isinstance(frame_count,int) or frame_count<1:raise ValueError('Invalid frame count')
    expected=set(expected_components)
    states={0:['initial'],frame_count-1:['terminal']}
    for name,sequence in (angle_sequences or {}).items():
        if len(sequence)!=frame_count or not all(math.isfinite(x) for x in sequence):raise ValueError('Invalid state timeline')
        for label,value in [('minimum',min(sequence)),('maximum',max(sequence))]:
            # Both ends of a plateau matter; no best-frame selection within it.
            indices=[i for i,x in enumerate(sequence) if x==value]
            for t in {indices[0],indices[-1]}:states.setdefault(t,[]).append(name+':'+label)
    lookup={};issues=[]
    for row in frames:
        key=row['entity']+'/'+row['component'];t=row['frame']
        if not isinstance(t,int) or not 0<=t<frame_count:raise ValueError('Component frame outside timeline')
        if (key,t) in lookup:raise ValueError('Duplicate component frame')
        for field in ['coverage','iou']:
            if not math.isfinite(row[field]) or not 0<=row[field]<=1:raise ValueError('Invalid component agreement')
        lookup[key,t]=row
    report={}
    for key in sorted(expected):
        missing=[t for t in range(frame_count) if (key,t) not in lookup]
        if missing:issues.append(dict(component=key,reason='missing_component_frames',frames=missing))
        part=key.rsplit('/',1)[-1];minimum_iou={'head':.35,'lid':.5}.get(part,.35)
        weak=[];empty=[];critical=[]
        for t in range(frame_count):
            row=lookup.get((key,t))
            if row is None:continue
            known=row.get('source_pixels',0)>0
            passed=known and row['coverage']>=.5 and row['iou']>=minimum_iou
            if not known:empty.append(t)
            elif not passed:weak.append(t)
            if t in states:
                critical.append(dict(frame=t,states=states[t],known=known,passed=passed,
                                     coverage=row['coverage'],iou=row['iou']))
                if not passed:issues.append(dict(component=key,frame=t,states=states[t],reason='insufficient_key_state_evidence' if not known else 'key_state_render_disagreement'))
        windows={}
        for name,indices in [('initial',range(min(frame_count,max(2,frame_count//8)))),
                             ('terminal',range(max(0,frame_count-max(3,math.ceil(frame_count*.2))),frame_count))]:
            rows=[lookup[key,t] for t in indices if (key,t) in lookup and lookup[key,t].get('source_pixels',0)>0]
            windows[name]=dict(frames=list(indices),observed_frames=len(rows),
                               **{field:statistics.mean(r[field] for r in rows) if rows else None for field in ['coverage','iou']})
        report[key]=dict(critical=critical,weak_frames=weak,empty_source_frames=empty,windows=windows,
                         thresholds=dict(coverage=.5,iou=minimum_iou))
    if not expected:issues.append(dict(reason='missing_declared_components'))
    return dict(passed=not issues,issues=issues,components=report,
                scope='Existing semantic component thresholds at deterministic endpoints and angle extrema; whole-clip and visual gates remain required. Empty masks cannot establish visibility or complete occlusion.')


def framing_contract(reference,generated,min_known_fraction=.8):
    """A center/area match cannot excuse newly cropped source-visible objects.

    Border contact is only necessary evidence of framing, not a certificate of
    amodal completeness. Existing source crops remain allowed. Missing border
    observations are unknown, never silently treated as fully visible.
    """
    ref={r['frame']:r for r in reference};gen={r['frame']:r for r in generated}
    expected=[r for r in ref.values() if r.get('known',False)]
    rows=[]
    for r in expected:
        g=gen.get(r['frame'])
        if not g or not g.get('known',False):continue
        if 'touches_border' not in r or 'touches_border' not in g:continue
        rows.append({'frame':r['frame'],'source_touches_border':bool(r['touches_border']),
                     'generated_touches_border':bool(g['touches_border']),
                     'unexpected_crop':not r['touches_border'] and bool(g['touches_border'])})
    coverage=len(rows)/max(len(expected),1)
    cropped=[r['frame'] for r in rows if r['unexpected_crop']]
    enough=bool(expected) and coverage>=min_known_fraction
    return {'passed':enough and not cropped,
            'status':'insufficient_evidence' if not enough else 'rejected' if cropped else 'passed',
            'issues':(['insufficient_framing_evidence'] if not enough else [])+(['new_frame_boundary_crop'] if cropped else []),
            'known_frames':len(rows),'expected_frames':len(expected),'coverage':coverage,
            'unexpected_crop_frames':cropped,
            'scope':'New image-boundary truncation only; existing source crops allowed; amodal shape and inter-object occlusion need separate checks'}


def observed_action_candidate(angles_deg):
    """Suggest a separately labelled dataset candidate; never override a prompt test.

    Geometric labels need independent topology/visibility checks before use. This
    records reuse potential without falsely passing the original generation prompt.
    """
    matches=[action for action in ('open_hold','close_hold','open_close') if motion_contract(angles_deg,action)['passed']]
    return {'status':'candidate_needs_visual_and_topology_review' if len(matches)==1 else 'unresolved','action':matches[0] if len(matches)==1 else None,'original_prompt_fidelity_overridden':False,'training_accepted':False}


def geometry_contract(components,review_issues,whole_entities=None,expected_components=None):
    if expected_components is not None and not expected_components:
        evidence=whole_entities or {}
        issues=[{'entity':name,'reason':'insufficient_whole_entity_evidence'} for name,v in evidence.items() if v.get('coverage',0)<.65 or v.get('iou',0)<.45]
        if not evidence:issues.append({'reason':'missing_whole_entity_evidence'})
        result={'passed':not issues,'issues':issues,'scope':'Whole rigid entities under independent hard rendering; no declared articulated components'}
    else:
        result=component_contract(components)
        if expected_components is not None:
            missing=set(expected_components)-set(components)
            if missing:
                result['passed']=False;result['issues'].append({'reason':'missing_declared_component_evidence','components':sorted(missing)})
    # Good isolated part silhouettes do not excuse incorrect joint depth order.
    result['ownership_or_relation_issues']=review_issues
    result['passed']=result['passed'] and not review_issues
    return result


def hinge_evidence_contract(angles_deg,observed_frames,min_fraction=.8):
    """Interpolated states cannot prove prompt endpoints or terminal hold."""
    n=len(angles_deg);observed=set(observed_frames)
    if not n or not observed<=set(range(n)):raise ValueError('Invalid hinge evidence frames')
    k=max(2,n//8);hold=max(3,math.ceil(n*.2))
    coverage=len(observed)/n
    initial=sum(t in observed for t in range(k))/k
    terminal=sum(t in observed for t in range(n-hold,n))/hold
    passed=coverage>=min_fraction and initial>=.5 and terminal>=min_fraction
    return {'passed':passed,'issues':[] if passed else ['insufficient_action_observation'],
            'observed_fraction':coverage,'initial_observed_fraction':initial,
            'terminal_hold_observed_fraction':terminal,
            'scope':'Source action labels require observed states, not Viterbi completion in missing frames'}
