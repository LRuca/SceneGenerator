"""Evidence-validated fixed-image camera model, with immutable raw observations.

An explicit static-camera intent is necessary, but insufficient. Distributed
source texture must remain stationary outside all declared moving regions.
On success a new geometry bundle uses shared intrinsics and one camera gauge;
depth values, source pixels, masks and timestamps remain numerically unchanged.
This is an effective single-view model, not recovery of physical camera truth.
"""
import copy
from pathlib import Path
import numpy as np


class CameraEvidenceRejected(ValueError):
    pass


def image_stationarity(rgb,static_masks,moving_masks=None):
    import cv2
    x=np.asarray(rgb);static=np.asarray(static_masks,bool)
    if x.ndim!=4 or x.shape[-1]!=3 or static.shape!=x.shape[:3] or len(x)<5:
        raise ValueError('Camera evidence coordinate/timeline mismatch')
    n,h,w=static.shape
    moving=np.zeros_like(static) if moving_masks is None else np.asarray(moving_masks,bool)
    if moving.shape!=static.shape:raise ValueError('Moving region coordinate mismatch')
    # Same pixels throughout the clip; variable visible centroids are not anchors.
    region=static.all(0)&~moving.any(0)
    region=cv2.erode(region.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
    gray=[cv2.cvtColor((np.clip(frame,0,1)*255).astype('uint8'),cv2.COLOR_RGB2GRAY) for frame in x]
    points=cv2.goodFeaturesToTrack(gray[0],maxCorners=600,qualityLevel=.005,minDistance=5,
                                   mask=region.astype('uint8')*255,blockSize=7)
    record=dict(schema='scene_data.static_camera_evidence.v1',passed=False,issues=[],
                stable_region_fraction=float(region.mean()),feature_count=0 if points is None else len(points),
                thresholds=dict(min_features=30,min_grid_cells=4,min_retained_fraction=.8,
                                backward_error_px=1.5,max_patch_error_gray=12.,median_diagonal_fraction=.002,p90_diagonal_fraction=.005),
                frames=[],scope='Distributed static-region texture in source images, not mask centroids or predicted camera poses; no claim of physical camera truth')
    if points is None or len(points)<30:
        record['issues']=['insufficient_static_texture'];return record
    original=points.reshape(-1,2);diag=float(np.hypot(h,w))
    for t in range(n):
        if t==0:current=points.copy();valid=np.ones(len(points),bool)
        else:
            # Test the local identity correspondence directly. Coarse pyramids
            # mix moving foreground into otherwise static texture patches.
            # Large motion is unknown/rejected, never presumed stationary.
            current,status,error=cv2.calcOpticalFlowPyrLK(gray[0],gray[t],points,None,winSize=(15,15),maxLevel=0)
            back,back_status,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[0],current,None,winSize=(15,15),maxLevel=0)
            xy=current.reshape(-1,2)
            valid=(status.ravel()>0)&(back_status.ravel()>0)&np.isfinite(xy).all(1)&(np.linalg.norm(back.reshape(-1,2)-original,axis=1)<=1.5)
            valid&=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
            valid&=error.ravel()<=12.
            integer=np.clip(np.rint(xy).astype(int),[0,0],[w-1,h-1])
            valid&=region[integer[:,1],integer[:,0]]
        selected=original[valid]
        cells={(min(2,int(u*3/w)),min(2,int(v*3/h))) for u,v in selected}
        delta=np.linalg.norm(current.reshape(-1,2)[valid]-selected,axis=1)/diag
        enough=len(selected)>=30 and len(cells)>=4 and valid.mean()>=.8
        median=float(np.median(delta)) if len(delta) else None
        p90=float(np.quantile(delta,.9)) if len(delta) else None
        stationary=enough and median<=.002 and p90<=.005
        record['frames'].append(dict(frame=t,retained=int(valid.sum()),fraction=float(valid.mean()),
                                      grid_cells=len(cells),median_displacement=median,p90_displacement=p90,
                                      enough_evidence=bool(enough),passed=bool(stationary)))
    if not all(r['enough_evidence'] for r in record['frames']):record['issues'].append('insufficient_distributed_static_tracks')
    if any(r['enough_evidence'] and not r['passed'] for r in record['frames']):record['issues'].append('source_static_region_moves')
    record['passed']=not record['issues']
    return record


def constrain_plan(plan,recipe,out):
    from scene_baseline.storage import read_json,verify,reference,new_run,write_json
    from scene_baseline.contracts import load_bundle,validate_geometry
    if recipe.get('camera_policy')!='verify_static_image':raise ValueError('Explicit fixed-camera intent required')
    p=new_run(out);original_geometry=plan['geometry'];gm=verify(original_geometry)
    manifest,bundle=load_bundle(gm);static=[];moving=[];evidence_bindings={}
    for spec in recipe['observations']:
        folder=Path(recipe['_camera_run_dir'])/'sam'/spec['id']
        doc=read_json(folder/'manifest.json')
        if doc.get('status')=='blocked_observation_evidence' or len(doc['candidate_ids'])!=1:
            raise ValueError('Camera evidence requires unambiguous declared observations')
        if doc['geometry_manifest']!=original_geometry:raise ValueError('Cross-source camera observation')
        with np.load(verify(doc['data'])) as z:mask=z['masks'][z['ids'].tolist().index(doc['candidate_ids'][0])]
        if mask.shape!=bundle['depth'].shape:raise ValueError('Camera evidence mask coordinates differ')
        (static if spec['motion']=='static' else moving).append(mask)
        evidence_bindings[spec['id']]=reference(folder/'manifest.json')
    zero=np.zeros(bundle['depth'].shape,bool)
    report=image_stationarity(bundle['rgb'],np.logical_or.reduce(static) if static else zero,
                              np.logical_or.reduce(moving) if moving else zero)
    report.update(original_geometry=original_geometry,observations=evidence_bindings,code=reference(__file__))
    write_json(p/'evidence.json',report)
    if not report['passed']:raise CameraEvidenceRejected('Fixed-camera source evidence failed: '+','.join(report['issues']))
    corrected={k:v.copy() for k,v in bundle.items()}
    corrected['K'][:]=np.median(bundle['K'],axis=0)
    corrected['c2w'][:]=np.eye(4)
    validate_geometry(corrected)
    for key in set(bundle)-{'K','c2w'}:
        if not np.array_equal(corrected[key],bundle[key]):raise AssertionError('Camera derivation changed '+key)
    np.savez_compressed(p/'geometry.npz',**corrected)
    derived=copy.deepcopy(manifest)
    derived.update(geometry=reference(p/'geometry.npz'),parent_geometry=original_geometry,
                   camera_policy='source_verified_shared_intrinsics_single_camera_gauge',
                   camera_evidence=reference(p/'evidence.json'),derivation_code=reference(__file__),
                   unchanged_arrays=sorted(set(bundle)-{'K','c2w'}),
                   method='Derived fixed-image camera model: elementwise median intrinsics, identity c2w world gauge; original camera-Z depth and scale unchanged')
    write_json(p/'manifest.json',derived);geometry=reference(p/'manifest.json')
    result=copy.deepcopy(plan);result['geometry']=geometry
    observations=p/'observations';observations.mkdir();rebound={}
    for entity in result['entities']:
        for key in ('observation','head_observation','base_observation','lid_observation'):
            if key not in entity:continue
            binding=entity[key];old_manifest=binding['manifest'];identity=(old_manifest['path'],old_manifest['sha256'])
            if identity not in rebound:
                md=read_json(verify(old_manifest))
                if md['geometry_manifest']!=original_geometry or md['data']!=binding['data']:raise ValueError('Cross-source rebound observation')
                md.update(geometry_manifest=geometry,parent_observation_manifest=old_manifest,
                          camera_derivation=reference(p/'evidence.json'),
                          pixel_data_unchanged=True,coordinate_policy='Only camera K/c2w changed; identical source pixels, masks, frame indices, depth and times')
                dest=observations/(str(len(rebound))+'.json');write_json(dest,md);rebound[identity]=reference(dest)
            entity[key]={**binding,'manifest':rebound[identity]}
    write_json(p/'plan.json',result)
    return result
