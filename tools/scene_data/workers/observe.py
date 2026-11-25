"""Exercise existing SceneGenerator observation modules, retaining all SAM candidates."""
import argparse,gc,json,time,traceback,sys,inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mask_coordinates import map_native_masks
from sam_protocol import propagate,propagation_requests
from observation_evidence import ObservationEvidenceError,unique_parent_manifest,query_attempt_schedule,needs_more_query_evidence,attempt_identity_agreement,seed_membership
import numpy as np
from PIL import Image,ImageDraw

def wait_for(path,seconds=1500):
    start=time.monotonic()
    while not path.exists():
        if time.monotonic()-start>seconds:raise TimeoutError(str(path))
        time.sleep(3)

def contact(rgb,rows,path):
    times=np.linspace(0,len(rgb)-1,5).round().astype(int)
    board=Image.new('RGB',(1200,max(1,len(rows))*264),(22,26,32));d=ImageDraw.Draw(board)
    for j,(label,mask) in enumerate(rows):
        for k,t in enumerate(times):
            frame=(rgb[t]*255).clip(0,255).astype('uint8')
            if mask is not None:frame[mask[t]]=(.5*frame[mask[t]]+.5*np.array([255,80,40])).astype('uint8')
            board.paste(Image.fromarray(frame).resize((240,240)),(k*240,j*264+24));d.text((k*240+3,j*264+4),f'{label} f{t}',fill='white')
    board.save(path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--steps',type=int,required=True);ap.add_argument('--stage',choices=['geometry','sam'],required=True);ap.add_argument('--only');ap.add_argument('--sam-subdir',default='sam');ap.add_argument('--generic-queries',action='store_true');ap.add_argument('--config');a=ap.parse_args()
    root=Path(a.root);cases=json.loads((Path(a.config) if a.config else root/'cases.json').read_text())['cases']
    import torch
    torch.set_num_threads(8)
    for c in cases:
        if a.only and c['id']!=a.only:continue
        run=root/f"{c['id']}_n{a.steps:02d}"
        try:
            wait_for(run/'run.json')
            if a.stage=='geometry':
                from scene_baseline.vggt import export
                source_metadata=json.loads((run/'run.json').read_text())
                start=time.perf_counter();export(run/'rgb.npy',run/'run.json',run/'geometry',
                    fps=float(source_metadata['fps']),frame_count=min(49,source_metadata['frames']))
                from scene_baseline.contracts import load_bundle
                from matplotlib import colormaps
                _,z=load_bundle(run/'geometry/manifest.json');dep=z['depth'];lo,hi=np.quantile(np.log(dep),[.005,.995]);vis=colormaps['magma'](((np.log(dep)-lo)/(hi-lo)).clip(0,1))[...,:3]
                contact(vis,[('depth full-clip fixed log scale',None)],run/'geometry/depth_contact.jpg')
                print(c['id'],'GEOMETRY',time.perf_counter()-start,flush=True)
                del z,dep,vis;gc.collect();torch.cuda.empty_cache()
            else:
                wait_for(run/'geometry/manifest.json')
                from scene_baseline.contracts import load_bundle
                from scene_baseline.storage import reference, write_json, new_run, verify, read_json
                from sam3.model_builder import build_sam3_video_predictor
                _,z=load_bundle(run/'geometry/manifest.json');p=new_run(run/a.sam_subdir);frames=p/'frames';frames.mkdir()
                native=np.load(run/'rgb.npy',mmap_mode='r')[z['frame_indices']]
                if len(native)!=len(z['depth']):raise ValueError('Native frame selection mismatch')
                for t,rgb in enumerate(native):Image.fromarray((rgb*255).clip(0,255).astype('uint8')).save(frames/f'{t:05d}.jpg',quality=95)
                write_json(p/'coordinate_mapping.json',{'source':reference(run/'rgb.npy'),'native_shape':list(native.shape),'geometry_shape':list(z['depth'].shape),'source_frame_indices':z['frame_indices'].tolist(),'original_to_model':z['original_to_model'].tolist(),'policy':'segment native RGB; map masks by verified half-pixel pure resize; no crop/coordinate edits'})
                entities=[]
                for e in c['entities']:
                    query={'woman':'woman','man':'man','railing':'railing','ground':'floor'}.get(e['id'],e['query']) if a.generic_queries else e['query']
                    entities.append(dict(id=e['id'],label=e['label'],motion='static' if e['motion']=='static' else 'rigid',target_motion=e['motion'],segmentation_prompt=query,fallback_queries=e.get('fallback_queries',[]),additional_visible_frames=e.get('additional_visible_frames',[]),query_box=e.get('query_box_xyxy'),previous_observation=e.get('previous_observation'),recovery_seeds=e.get('recovery_seeds',[]),confidence=.5,query_frame=e.get('query_frame',0),query_frame_policy=e.get('query_frame_policy','fixed'),query_parent=e.get('query_parent'),candidate_association=e.get('candidate_association'),parts=[dict(id=e['id']+'_proxy',kind=e['kind'],role=e['role'])]))
                hyp=dict(schema='scene_baseline.hypothesis.v1',actor='semantic recipe vocabulary; not proof of observed presence',geometry_manifest_sha256=reference(run/'geometry/manifest.json')['sha256'],entities=entities,relations=[],tool_requests=[])
                write_json(p/'hypothesis.json',hyp)
                predictor=build_sam3_video_predictor(checkpoint_path='/home/tione/notebook/home/keithanwang/vlm-vla/gafu/sceneblocker/baseline/weights/facebook/sam3/sam3.pt',gpus_to_use=[0],compile=False)
                runtime_files={inspect.getsourcefile(build_sam3_video_predictor)}
                for cls in [*type(predictor).__mro__,*type(predictor.model).__mro__]:
                    if cls.__module__.startswith('sam3'):
                        path=inspect.getsourcefile(cls)
                        if path:runtime_files.add(path)
                write_json(p/'runtime.json',{'implementation_files':[reference(path) for path in sorted(runtime_files)],'predictor_class':type(predictor).__name__,'model_class':type(predictor.model).__name__,'semantic_input':'native source RGB','mask_mapping':reference(p/'coordinate_mapping.json'),'protocol':'boundary-safe public dispatch; no threshold changes'})
                allrows=[];summary=[];start=time.perf_counter()
                for ent in entities:
                    session=None;instances={};dest=p/ent['id'];dest.mkdir();report=None
                    masks=np.empty((0,*z['depth'].shape),bool);ids=[]
                    try:
                        frame_selection={'policy':ent['query_frame_policy'],'requested_frame':ent['query_frame'],'selected_frame':ent['query_frame'] if ent['query_frame_policy']=='fixed' else None}
                        if ent['query_frame_policy']=='parent_max_visible_area':
                            from observation_policy import parent_visibility_frame
                            parent=p/ent['query_parent'];meta=unique_parent_manifest(parent/'manifest.json')
                            with np.load(parent/'masks.npz') as raw:parent_mask=raw['masks'][0]
                            ent['query_frame'],frame_selection=parent_visibility_frame(parent_mask)
                        elif ent['query_frame_policy']!='fixed':raise ValueError('Unsupported query frame policy')
                        attempts=[];previous_tracks=[];agreements=[];identity_unresolved=False;attempt_dir=dest/'attempts';attempt_dir.mkdir()
                        schedule = query_attempt_schedule(ent['segmentation_prompt'], ent['fallback_queries'],
                                                          ent['query_frame'], len(z['depth']))
                        anchors = [t for t in ent['additional_visible_frames'][:2] if type(t) is int and 0 <= t < len(z['depth'])]
                        base_complete = False
                        extra_masks, extra_ids = [], []
                        previous = None
                        identity_repair = False
                        recovery = {seed['frame']: seed for seed in ent['recovery_seeds']}
                        if ent['previous_observation']:
                            prior_path = verify(ent['previous_observation'])
                            admissible = {root.resolve().parent / prior / run.name / 'sam' / ent['id'] / 'manifest.json'
                                          for prior in ('observe', 'observe_recovery')}
                            if prior_path not in admissible:
                                raise ValueError('Point recovery requires the first observation from this automatic run')
                            previous = read_json(prior_path)
                            identity_repair = bool(recovery) and (
                                previous.get('evidence_issue', {}).get('issue') == 'unresolved_cross_query_identity')
                            if previous['geometry_manifest'] != reference(run/'geometry/manifest.json'):
                                raise ValueError('Point recovery changed source geometry')
                            with np.load(verify(previous['data']), allow_pickle=False) as original:
                                base_masks, base_ids = original['masks'], original['ids'].tolist()
                            if base_ids != previous['candidate_ids']:
                                raise ValueError('Prior candidate IDs changed')
                            base_query, base_selection = previous['query'], previous['query_frame_selection']
                            base_attempt = previous.get('selected_attempt')
                            attempts = list(previous.get('query_attempts', []))
                            scheduled = [('VLM source-image points', t, 'image_points') for t in recovery]
                        else:
                            scheduled = [(q, t, 'text') for q, t in schedule]
                            scheduled += [(ent['segmentation_prompt'], t, 'visible_anchor') for t in anchors]
                            if ent['query_box'] is not None and ent['query_frame_policy'] == 'fixed':
                                scheduled.append(('VLM source-image box', ent['query_frame'], 'image_box'))
                        for attempt_index, (query, query_frame, mode) in enumerate(scheduled):
                            additional = mode != 'text'
                            if additional and mode != 'image_points' and (identity_unresolved or any(
                                track[:, query_frame].any() for track in [base_masks, *extra_masks]
                            )):
                                continue
                            if mode == 'text' and base_complete:
                                continue
                            prompt = dict(text=query)
                            if mode == 'image_box':
                                x0, y0, x1, y1 = ent['query_box']
                                prompt = dict(bounding_boxes=[[x0, y0, x1 - x0, y1 - y0]], bounding_box_labels=[1])
                            elif mode == 'image_points':
                                seed = recovery[query_frame]
                                prompt = dict(points=seed['points'], point_labels=seed['point_labels'], obj_id=1)
                            attempt=attempt_dir/f'{attempt_index:02d}';attempt.mkdir()
                            session=predictor.handle_request(dict(type='start_session',resource_path=str(frames)))['session_id']
                            try:
                                instances={}
                                predictor.handle_request(dict(type='add_prompt',session_id=session,frame_index=query_frame,**prompt))
                                for resp in propagate(predictor,session,query_frame,len(z['depth'])):
                                    t=resp['frame_index'];r=resp['outputs'];raw_masks=r['out_binary_masks']
                                    if torch.is_tensor(raw_masks):raw_masks=raw_masks.cpu().numpy()
                                    for j,oid in enumerate(r['out_obj_ids'].tolist()):instances.setdefault(int(oid),np.zeros(native.shape[:3],bool))[t]=np.asarray(raw_masks[j],bool).squeeze()
                            finally:
                                predictor.handle_request(dict(type='close_session',session_id=session));session=None
                            keys = sorted(instances)
                            suffix = f'_{mode}_{query_frame}' if additional else ''
                            ids = [f"{ent['id']}:candidate_{k}{suffix}" for k in keys]
                            if previous:
                                ids = [candidate if candidate not in base_ids else candidate + '_repair' for candidate in ids]
                            native_masks=np.stack([instances[k] for k in keys]) if keys else np.empty((0,*native.shape[:3]),bool)
                            np.savez_compressed(attempt/'native_masks.npz',masks=native_masks,ids=np.array(ids,dtype='U100'))
                            masks=map_native_masks(native_masks,z['depth'].shape[1:],z['original_to_model'])
                            np.savez_compressed(attempt/'masks.npz',masks=masks,ids=np.array(ids,dtype='U100'))
                            attempt_frame_selection={**frame_selection,'selected_frame':query_frame,'planned_frame':ent['query_frame'],'fallback_policy':'bounded canonical anchors after absent/unique sparse evidence'}
                            evidence=dict(query=query,native_data=reference(attempt/'native_masks.npz'),coordinate_mapping=reference(p/'coordinate_mapping.json'),propagation_requests=[{k:v for k,v in req.items() if k!='session_id'} for req in propagation_requests('',query_frame,len(z['depth']))],query_frame_selection=attempt_frame_selection,candidate_ids=ids,visible_frames=masks.any((2,3)).sum(1).tolist(),geometry_manifest=reference(run/'geometry/manifest.json'),data=reference(attempt/'masks.npz'),policy='canonical fallback after absent or unique sparse evidence; cross-query identity agreement required')
                            evidence.update(prompt_mode=mode, prompt=prompt)
                            if mode == 'image_points':
                                seed = recovery[query_frame]
                                evidence['visual_evidence'] = seed['evidence']
                                honors_seed = seed_membership(native_masks[:, query_frame], seed['points'], seed['point_labels'])
                                evidence['honors_points'] = [cid for cid, keep in zip(ids, honors_seed) if keep]
                            if len(ids)==1 and not additional:
                                current_agreements=[attempt_identity_agreement(old,masks[0]) for old in previous_tracks]
                                agreements.extend(current_agreements)
                                if any(not r['passed'] for r in current_agreements):identity_unresolved=True
                                previous_tracks.append(masks[0].copy())
                                evidence['cross_attempt_identity']=current_agreements
                            write_json(attempt/'manifest.json',evidence)
                            attempts.append(reference(attempt/'manifest.json'))
                            if additional:
                                covered = masks[:, query_frame].any(axis=(1, 2))
                                if mode == 'image_points' and identity_repair:
                                    covered &= honors_seed
                                extra_masks.append(masks[covered])
                                extra_ids.extend(candidate for candidate, keep in zip(ids, covered) if keep)
                            else:
                                base_masks, base_ids = masks, ids
                                base_query, base_selection, base_attempt = query, attempt_frame_selection, attempts[-1]
                                base_complete = identity_unresolved or not needs_more_query_evidence(ids, evidence['visible_frames'])
                        # Separate identities survive as candidates for visual review. The re-query
                        # cannot replace a track or independently certify any mask.
                        resolved_identity = identity_repair and bool(extra_ids)
                        if resolved_identity:
                            # Expose only independently grounded fresh tracks after an
                            # identity conflict. Raw ambiguous masks stay in prior evidence.
                            masks = np.concatenate(extra_masks, axis=0)
                            ids = extra_ids
                        else:
                            masks = np.concatenate([base_masks, *extra_masks], axis=0)
                            ids = base_ids + extra_ids
                        np.savez_compressed(dest/'masks.npz',masks=masks,ids=np.array(ids,dtype='U100'))
                        report=dict(entity=ent['id'],query=base_query,primary_query=ent['segmentation_prompt'],query_attempts=attempts,selected_attempt=base_attempt,query_frame_selection=base_selection,candidate_ids=ids,visible_frames=masks.any((2,3)).sum(1).tolist(),geometry_manifest=reference(run/'geometry/manifest.json'),data=reference(dest/'masks.npz'),status='pending_current_chat_visual_identity_review')
                        report['cross_attempt_identity'] = previous.get('cross_attempt_identity', []) if previous else agreements
                        if previous:
                            report['previous_observation'] = ent['previous_observation']
                            if previous.get('status') == 'blocked_observation_evidence':
                                if resolved_identity:
                                    report['identity_resolution'] = 'fresh_source_points_with_visual_candidate_review'
                                else:
                                    report.update(status=previous['status'], evidence_issue=previous['evidence_issue'])

                        if identity_unresolved:
                            report.update(status='blocked_observation_evidence',evidence_issue={'issue':'unresolved_cross_query_identity','attempts':attempts})
                        if ent['candidate_association']=='temporal_fragments_in_parent' and len(ids)>1:
                            from track_association import stitch_fragments
                            parent=p/ent['query_parent'];meta=unique_parent_manifest(parent/'manifest.json')
                            with np.load(parent/'masks.npz') as raw:parent_mask=raw['masks'][0]
                            merged,association=stitch_fragments(masks,parent_mask);report['association']=association
                            if merged is not None:
                                resolved_id=ent['id']+':associated_fragments'
                                np.savez_compressed(dest/'associated_masks.npz',masks=merged[None],ids=np.array([resolved_id]))
                                resolved={'data':reference(dest/'associated_masks.npz'),'candidate_ids':[resolved_id],'visible_frames':[int(merged.any((1,2)).sum())],'parent_manifest':reference(parent/'manifest.json'),'association':association,'raw_observation':{'data':report['data'],'candidate_ids':ids,'query':report['query']},'geometry_manifest':report['geometry_manifest']}
                                write_json(dest/'associated_manifest.json',resolved)
                                report['resolved_observation']={**resolved,'manifest':reference(dest/'associated_manifest.json')}
                    except ObservationEvidenceError as exc:
                        # Preserve raw child tracks if already queried; otherwise record
                        # an explicitly blocked empty observation, never a guessed mask.
                        if report is None:
                            np.savez_compressed(dest/'masks.npz',masks=masks,ids=np.array(ids,dtype='U100'))
                            report=dict(entity=ent['id'],query=ent['segmentation_prompt'],query_frame_selection=frame_selection,candidate_ids=ids,visible_frames=[],geometry_manifest=reference(run/'geometry/manifest.json'),data=reference(dest/'masks.npz'))
                        report.update(status='blocked_observation_evidence',evidence_issue=exc.evidence)
                    finally:
                        if session is not None:predictor.handle_request(dict(type='close_session',session_id=session))
                    write_json(dest/'manifest.json',report);summary.append(report)
                    for k,eid in enumerate(ids):allrows.append((eid,masks[k]))
                    print(c['id'],ent['id'],report['candidate_ids'],report['visible_frames'],report['status'],flush=True)
                if hasattr(predictor,'shutdown'):predictor.shutdown()
                contact(z['rgb'],allrows,p/'candidate_contact.jpg')
                write_json(p/'summary.json',dict(entities=summary,seconds=time.perf_counter()-start,status='candidates_only_not_accepted'))
                del predictor,z,allrows;gc.collect();torch.cuda.empty_cache()
        except Exception as e:
            print('FAILED',c['id'],a.stage,repr(e),flush=True);traceback.print_exc()
            err=root/f"{c['id']}_n{a.steps:02d}_{a.stage}_error.json"
            if not err.exists():err.write_text(json.dumps(dict(error=repr(e),traceback=traceback.format_exc()),indent=2))

if __name__=='__main__':main()
