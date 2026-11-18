"""Bounded downstream observation with unchanged text and identity agreement.

Missing propagation can request fixed anchors, never spatial prompt coordinates.
Every raw attempt survives. No masks are unioned across attempts and no missing
frames are interpolated. Any nonempty ambiguity/identity conflict stops querying.
"""
import numpy as np
from sam_protocol import propagate
from observation_evidence import attempt_identity_agreement


def query_track(predictor,resource,query,shape,retain,min_fraction=.8):
    n,h,w=shape;attempts=[];previous=[];selected=None
    for index,anchor in enumerate(dict.fromkeys((n//2,0,n-1))):
        session=predictor.handle_request({'type':'start_session','resource_path':str(resource)})['session_id'];instances={}
        try:
            predictor.handle_request({'type':'add_prompt','session_id':session,'frame_index':anchor,'text':query})
            for response in propagate(predictor,session,anchor,n):
                t=response['frame_index'];output=response['outputs'];raw=output['out_binary_masks']
                if hasattr(raw,'cpu'):raw=raw.cpu().numpy()
                ids=output['out_obj_ids']
                if hasattr(ids,'tolist'):ids=ids.tolist()
                for j,oid in enumerate(ids):instances.setdefault(int(oid),np.zeros(shape,bool))[t]=np.asarray(raw[j],bool).squeeze()
        finally:predictor.handle_request({'type':'close_session','session_id':session})
        ids=sorted(instances);masks=np.stack([instances[i] for i in ids]) if ids else np.empty((0,n,h,w),bool)
        record=dict(query=query,anchor_frame=anchor,candidate_ids=ids,visible_frames=[int((m.sum((1,2))>=5).sum()) for m in masks],
                    raw=retain(index,masks,ids),identity_agreement=[])
        attempts.append(record)
        if len(ids)>1:return None,attempts,'ambiguous_segmentation'
        if not ids:continue
        current=masks[0];agreements=[attempt_identity_agreement(old,current) for old in previous]
        record['identity_agreement']=agreements
        if any(not a['passed'] for a in agreements):return None,attempts,'unresolved_cross_query_identity'
        previous.append(current);selected=current
        if (current.sum((1,2))>=5).mean()>=min_fraction:return selected,attempts,None
    return selected,attempts,'insufficient_segmentation_coverage' if selected is not None else 'missing_segmentation'
