"""Query SAM with source-bound Agent image prompts after wrong text identity."""
import argparse
import json
from pathlib import Path
from agent_observation_view import ref,write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-run',required=True);ap.add_argument('--input',required=True)
    ap.add_argument('--out',required=True);args=ap.parse_args()
    source=Path(args.source_run).resolve();supplied=Path(args.input).resolve()
    choice=json.loads(supplied.read_text());geometry=ref(source/'geometry/manifest.json')
    if choice.get('source_video_sha256')!=ref(source/'rgb.mp4')['sha256'] or choice.get('geometry')!=geometry:
        raise ValueError('Agent box belongs to another source/geometry')
    if not choice.get('reviewer') or not choice.get('evidence'):
        raise ValueError('Agent frame evidence required')
    frame=choice['frame'];eid=choice['entity']
    if 'points' in choice:
        points=choice['points'];labels=choice['point_labels']
        if (not points or len(points)!=len(labels) or
            any(len(p)!=2 or any(not 0<=v<=1 for v in p) for p in points) or
            any(type(v) is not int or v not in (0,1) for v in labels)):
            raise ValueError('Expected normalized image points and binary labels')
        prompt=dict(points=points,point_labels=labels,obj_id=1)
        query='Agent image point prompts'
    else:
        box=choice['box_xyxy']
        if not (len(box)==4 and 0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
            raise ValueError('Expected normalized source-image box within frame')
        prompt=dict(bounding_boxes=[[box[0],box[1],box[2]-box[0],box[3]-box[1]]],bounding_box_labels=[1])
        query='Agent positive image box'
    if not eid or Path(eid).name!=eid or eid in ('.','..'):
        raise ValueError('Invalid entity identity')
    import numpy as np
    import torch
    from scene_baseline.contracts import load_bundle
    from sam3.model_builder import build_sam3_video_predictor
    from sam_protocol import propagate,propagation_requests
    from mask_coordinates import map_native_masks
    from workers.observe import contact
    _,bundle=load_bundle(source/'geometry/manifest.json')
    n=len(bundle['depth'])
    if type(frame) is not int or not 0<=frame<n:raise ValueError('Invalid source frame')
    native=np.load(source/'rgb.npy',mmap_mode='r')[bundle['frame_indices']]
    out=Path(args.out).resolve();out.mkdir(exist_ok=False);dest=out/eid;dest.mkdir()
    predictor=build_sam3_video_predictor(checkpoint_path='/home/tione/notebook/home/keithanwang/vlm-vla/gafu/sceneblocker/baseline/weights/facebook/sam3/sam3.pt',gpus_to_use=[0],compile=False)
    session=predictor.handle_request(dict(type='start_session',resource_path=str(source/'sam/frames')))['session_id']
    request=dict(type='add_prompt',session_id=session,frame_index=frame,**prompt)
    instances={}
    try:
        predictor.handle_request(request)
        for response in propagate(predictor,session,frame,n):
            t=response['frame_index'];outputs=response['outputs'];masks=outputs['out_binary_masks']
            if torch.is_tensor(masks):masks=masks.cpu().numpy()
            for j,oid in enumerate(outputs['out_obj_ids'].tolist()):
                instances.setdefault(int(oid),np.zeros(native.shape[:3],bool))[t]=np.asarray(masks[j],bool).squeeze()
    finally:
        predictor.handle_request(dict(type='close_session',session_id=session))
        if hasattr(predictor,'shutdown'):predictor.shutdown()
    keys=sorted(instances);ids=[eid+':candidate_'+str(k) for k in keys]
    raw=np.stack([instances[k] for k in keys]) if keys else np.empty((0,*native.shape[:3]),bool)
    masks=map_native_masks(raw,bundle['depth'].shape[1:],bundle['original_to_model'])
    np.savez_compressed(dest/'native_masks.npz',masks=raw,ids=np.array(ids,dtype='U100'))
    np.savez_compressed(dest/'masks.npz',masks=masks,ids=np.array(ids,dtype='U100'))
    report=dict(entity=eid,query=query,candidate_ids=ids,
        visible_frames=masks.any((2,3)).sum(1).tolist(),data=ref(dest/'masks.npz'),
        native_data=ref(dest/'native_masks.npz'),geometry_manifest=geometry,
        agent_input=ref(supplied),source_video_sha256=choice['source_video_sha256'],
        request={k:v for k,v in request.items() if k!='session_id'},
        propagation_requests=[{k:v for k,v in r.items() if k!='session_id'} for r in propagation_requests('',frame,n)],
        producer=ref(__file__),status='pending_Agent_visual_identity_review')
    write(dest/'manifest.json',report)
    contact(bundle['rgb'],[(cid,masks[j]) for j,cid in enumerate(ids)],out/'candidate_contact.jpg')
    write(out/'summary.json',dict(entities=[report],training_accepted=False))
    print(ids,report['visible_frames'])


if __name__=='__main__':main()
