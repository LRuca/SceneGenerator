"""Verify anchor translation from persistent visible texture, not mask centroids.

This bounded diagnostic supports image translation only. Inconsistent texture,
insufficient spatial support or appearance/rotation changes are unresolved. No
failed frame is interpolated and no physical hidden center is claimed as truth.
"""
import numpy as np


def translation_evidence(rgb,masks,reference_frames):
    import cv2
    rgb=np.asarray(rgb);masks=np.asarray(masks,bool)
    if rgb.ndim!=4 or rgb.shape[-1]!=3 or masks.shape!=rgb.shape[:3]:raise ValueError('Texture/mask coordinates differ')
    n,h,w=masks.shape
    if not reference_frames or any(t<0 or t>=n for t in reference_frames):raise ValueError('Verified reference frames required')
    ref=max(reference_frames,key=lambda t:int(masks[t].sum()))
    yy,xx=np.nonzero(masks[ref])
    if len(xx)<20:raise ValueError('Reference anchor is unobserved')
    lo=np.quantile(np.c_[xx,yy],.02,axis=0);hi=np.quantile(np.c_[xx,yy],.98,axis=0)
    size=np.maximum(hi-lo,1);center=(lo+hi)/2
    gray=[cv2.cvtColor((np.clip(frame,0,1)*255).astype('uint8'),cv2.COLOR_RGB2GRAY) for frame in rgb]
    regions=[cv2.erode(mask.astype('uint8'),np.ones((5,5),np.uint8)) for mask in masks]
    points=cv2.goodFeaturesToTrack(gray[ref],maxCorners=300,qualityLevel=.005,minDistance=4,
                                  mask=regions[ref]*255,blockSize=5)
    record=dict(schema='scene_data.anchor_translation_evidence.v1',passed=False,reference_frame=ref,
                reference_mask_center_uv=center.tolist(),feature_count=0 if points is None else len(points),frames=[],
                thresholds=dict(min_tracks=8,backward_error_px=1.5,max_patch_error_gray=12.,
                                min_reference_span_fraction=.2,max_p90_translation_residual_px=2.),
                center_uv=None,issues=[],
                scope='Visible source texture translation of a fixed reference silhouette center. It does not establish true amodal anatomy, rotation, scale, depth or camera pose.')
    if points is None or len(points)<8:
        record['issues']=['insufficient_anchor_texture'];return record
    original=points.reshape(-1,2);centers=[]
    for t in range(n):
        if t==ref:current=points.copy();valid=np.ones(len(points),bool)
        else:
            current,status,error=cv2.calcOpticalFlowPyrLK(gray[ref],gray[t],points,None,winSize=(15,15),maxLevel=2)
            back,back_status,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[ref],current,None,winSize=(15,15),maxLevel=2)
            xy=current.reshape(-1,2)
            valid=(status.ravel()>0)&(back_status.ravel()>0)&np.isfinite(xy).all(1)
            valid&=np.linalg.norm(back.reshape(-1,2)-original,axis=1)<=1.5
            valid&=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)&(error.ravel()<=12.)
            integer=np.clip(np.rint(np.nan_to_num(xy)).astype(int),[0,0],[w-1,h-1])
            valid&=regions[t][integer[:,1],integer[:,0]]>0
        delta=current.reshape(-1,2)-original
        estimate=np.median(delta[valid],axis=0) if valid.any() else np.zeros(2)
        residual=np.linalg.norm(delta-estimate,axis=1)
        inliers=valid&(residual<=2.)
        if inliers.any():estimate=np.median(delta[inliers],axis=0)
        span=np.ptp(original[inliers],axis=0)/size if inliers.any() else np.zeros(2)
        p90=float(np.quantile(np.linalg.norm(delta[inliers]-estimate,axis=1),.9)) if inliers.any() else None
        # Also require the full verified set to agree. Discarding every moving
        # feature until a static minority remains would fabricate translation.
        full_p90=float(np.quantile(residual[valid],.9)) if valid.any() else None
        enough=int(inliers.sum())>=8 and bool((span>=.2).all())
        passed=enough and full_p90<=2.
        centers.append((center+estimate).tolist() if passed else None)
        record['frames'].append(dict(frame=t,verified_tracks=int(valid.sum()),inliers=int(inliers.sum()),
                                     reference_span_fraction=span.tolist(),translation_uv=estimate.tolist() if passed else None,
                                     full_verified_residual_p90_px=full_p90,inlier_residual_p90_px=p90,passed=bool(passed)))
    record['passed']=all(row['passed'] for row in record['frames'])
    if record['passed']:record['center_uv']=centers
    else:record['issues']=['unresolved_anchor_translation'];record['partial_center_uv']=centers
    return record
