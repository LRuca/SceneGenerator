"""Diagnose terminal image translation using common interior texture tracks.

Independent static-region tracks estimate camera/background translation. This
diagnostic never overrides occupancy gates or accepts training data. Rotation,
articulation, occlusion and nonrigid appearance need separate interpretation.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np


def track_region(rgb,masks,min_points):
    x=np.asarray(rgb,np.uint8);q=np.asarray(masks,bool)
    if x.ndim!=4 or x.shape[-1]!=3 or q.shape!=x.shape[:3]:raise ValueError('Texture coordinates differ')
    n,h,w=q.shape
    gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in x]
    region=cv2.erode(q[0].astype('uint8'),np.ones((15,15),np.uint8))
    points=cv2.goodFeaturesToTrack(gray[0],maxCorners=400,qualityLevel=.005,minDistance=4,mask=region*255,blockSize=7)
    count=0 if points is None else len(points)
    record=dict(feature_count=count,common_points=0,sufficient=False,frames=[])
    if count<min_points:return record
    initial=points.reshape(-1,2);positions=[];validities=[]
    for t in range(n):
        if t==0:current=points.copy();valid=np.ones(count,bool)
        else:
            current,status,error=cv2.calcOpticalFlowPyrLK(gray[0],gray[t],points,None,winSize=(15,15),maxLevel=2)
            back,bstatus,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[0],current,None,winSize=(15,15),maxLevel=2)
            xy=current.reshape(-1,2)
            valid=(status.ravel()>0)&(bstatus.ravel()>0)&np.isfinite(xy).all(1)
            valid&=np.linalg.norm(back.reshape(-1,2)-initial,axis=1)<=1.5
            valid&=error.ravel()<=12.
            valid&=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
            integer=np.rint(np.nan_to_num(xy)).astype(int).clip([0,0],[w-1,h-1])
            interior=cv2.erode(q[t].astype('uint8'),np.ones((7,7),np.uint8))
            valid&=interior[integer[:,1],integer[:,0]]>0
        positions.append(current.reshape(-1,2));validities.append(valid)
    # A changing collection of points can itself create apparent movement.
    common=np.logical_and.reduce(validities);retained=int(common.sum())
    record.update(common_points=retained,common_fraction=float(common.mean()),
                  sufficient=bool(retained>=min_points and common.mean()>=.5))
    if not record['sufficient']:return record
    for t,current in enumerate(positions):
        delta=current[common]-initial[common];median=np.median(delta,axis=0)
        record['frames'].append(dict(frame=t,median_delta_px=median.tolist(),
                                     residual_p90_px=float(np.quantile(np.linalg.norm(delta-median,axis=1),.9))))
    return record


def terminal_texture(rgb,object_masks,static_masks):
    x=np.asarray(rgb,np.uint8);moving=np.asarray(object_masks,bool);static=np.asarray(static_masks,bool)
    if moving.shape!=static.shape or moving.shape!=x.shape[:3] or len(x)<5:raise ValueError('Invalid diagnostic timeline')
    k=max(3,int(np.ceil(len(x)*.2)));tail=x[-k:]
    # Exclude every moving pixel from the shared static region.
    region=static[-k:].all(0)&~moving[-k:].any(0)
    bg=track_region(tail,np.broadcast_to(region,tail.shape[:3]),30)
    obj=track_region(tail,moving[-k:],12)
    record=dict(schema='scene_data.terminal_texture_diagnostic.v1',sufficient=False,
                terminal_start=len(x)-k,terminal_frames=k,background=bg,object=obj,
                thresholds=dict(backward_error_px=1.5,max_patch_error_gray=12.,min_common_fraction=.5,
                                min_background_points=30,min_object_points=12),training_accepted=False,
                scope='Last 20% common interior texture tracks, with median static-background translation subtracted; diagnostic only, never an acceptance override. Does not recover 3D pose or certify exact stop time.')
    if not bg['sufficient'] or not obj['sufficient']:return record
    background=np.array([f['median_delta_px'] for f in bg['frames']])
    points=np.array([f['median_delta_px'] for f in obj['frames']])-background
    h,w=x.shape[1:3];normalized=points/np.array([w,h])
    extent=float(np.linalg.norm(normalized[:,None]-normalized[None,:],axis=-1).max())
    record.update(sufficient=True,background_compensated_delta_px=points.tolist(),
                  compensated_extent_image_fraction=extent,
                  background_extent_px=float(np.linalg.norm(background[:,None]-background[None,:],axis=-1).max()))
    return record


def main():
    from scene_baseline.storage import read_json,verify,reference
    from PIL import Image
    import imageio.v2 as io
    ap=argparse.ArgumentParser();ap.add_argument('--quality',required=True);ap.add_argument('--plan',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    quality=read_json(a.quality);plan=read_json(a.plan)
    if quality['source_plan']!=reference(a.plan):raise ValueError('Diagnostic plan differs from evaluated source')
    # Verify source scene, output and selected evaluation masks before reading.
    verify(quality['source_scene']);video=verify(quality['video'])
    if read_json(quality['source_scene']['path'])['geometry_manifest']!=plan['geometry']:raise ValueError('Diagnostic source geometry differs')
    reader=io.get_reader(video)
    rgb=np.array([np.asarray(Image.fromarray(reader.get_data(int(i))).resize((512,512))) for i in quality['sample_indices']]);reader.close()
    static=[];moving=[];bindings={}
    for e in plan['entities']:
        key=e['id']+'/occupancy'
        if not quality['components'][key].get('passed'):raise ValueError('Spatial evidence unresolved for '+e['id'])
        path=Path(a.quality).parent/(e['id']+'_occupancy.npz')
        with np.load(path) as z:mask=z['masks'].astype(bool)
        bindings[e['id']]=reference(path)
        (static if e['motion']=='static' else moving).append((e['id'],mask))
    if not static or not moving:raise ValueError('Diagnostic requires static and moving entities')
    static_union=np.logical_or.reduce([q for _,q in static])
    all_moving=np.logical_or.reduce([q for _,q in moving])
    records={eid:terminal_texture(rgb,mask,static_union&~all_moving) for eid,mask in moving}
    record=dict(quality=reference(a.quality),plan=reference(a.plan),video=quality['video'],masks=bindings,
                code=reference(__file__),entities=records,training_accepted=False)
    payload=json.dumps(record,indent=2)
    with Path(a.out).open('x') as f:f.write(payload)
    print(json.dumps({k:{key:r.get(key) for key in ('sufficient','compensated_extent_image_fraction','background_extent_px')} for k,r in records.items()}),flush=True)


if __name__=='__main__':main()
