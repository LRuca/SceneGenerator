"""Same-source observation initialization with optional agent image hypotheses.

Agent plan chooses identity, representation and observation bindings. Metric
coordinates combine mask/depth with optional recorded image hypotheses.
"""
import argparse,copy
import numpy as np
from scipy.ndimage import median_filter
import torch
from .contracts import load_bundle
from .scene import points_for_mask,validate_scene
from .geometry import box_matrix
from .masks import import_masks
from .storage import reference,verify,read_json,write_json,new_run
from .articulated_proxy_v15 import human_transforms,SCHEMA,HUMAN_IDS,HUMAN_KINDS
from .temporal_occupancy import spatial_visibility


def fit_spatial_human(spec, trajectory, a, mask, up, legacy_rotation=None):
    from .temporal_occupancy import facing_rotation, lift_human, visible_depth

    points = np.asarray(trajectory['landmarks_uv'])
    weights = np.asarray(trajectory['landmark_weights'])
    facing = spec.get('facing')
    depth = visible_depth(a, mask)
    direction = dict(status='legacy_prior')
    if facing is not None:
        anchor = max(spec['keyframes'], key=lambda key: ('head' not in key.get('inferred', []), mask[key['frame']].sum()))
        legacy_rotation = facing_rotation(facing, points, a, depth, up, anchor['frame'])
        direction = dict(facing, status='source_hypothesis' if facing.get('keys') else 'unresolved',
                         reference_frames=[k['frame'] for k in facing.get('keys', [])] or [anchor['frame']])
    roots, height, values, lift = lift_human(points, spec, a, mask, legacy_rotation, weights, depth)
    angles = torch.as_tensor(values, dtype=torch.float64)
    local, _ = human_transforms(torch.tensor(height, dtype=torch.float64), angles)
    poses = np.tile(np.eye(4), (len(points), 1, 1))
    poses[:, :3, :3] = legacy_rotation
    poses[:, :3, 3] = roots
    parts = [dict(id=name, kind=kind, canonical_to_entity=local[0, j].tolist())
             for j, (name, kind) in enumerate(zip(HUMAN_IDS, HUMAN_KINDS))]
    deformation = dict(schema=SCHEMA, part_ids=HUMAN_IDS, part_kinds=HUMAN_KINDS,
        part_to_entity=local.tolist(), joint_names=['knee', 'waist'],
        joint_angles=values.tolist(), body_height=height,
        state_source=['agent_hypothesis_bidirectional_observations_joint_reprojection']*len(points))
    return poses, parts, deformation, lift, direction


def initialize(plan_path,out):
    d=read_json(plan_path);gm=verify(d['geometry']);_,a=load_bundle(gm);n,H,W=a['depth'].shape;p=new_run(out)
    allowed={'schema','actor','evidence','geometry','entities','relations','hinge_evidence_model','spatial_hypotheses','camera_calibration'}
    if set(d)-allowed:raise ValueError('Unknown plan fields')
    if d.get('camera_calibration'):
        from .camera_calibration import apply_calibration
        a = apply_calibration(a, d['geometry'], d['camera_calibration'])
    spatial={}
    if d.get('spatial_hypotheses'):
        from .temporal_occupancy import validate
        spatial=validate(read_json(verify(d['spatial_hypotheses'])),d['geometry'],(n,H,W),[e['id'] for e in d['entities']])
    hinge_model=d.get('hinge_evidence_model','legacy')
    if hinge_model not in ('legacy','shared_surface','joint_visibility'):raise ValueError('Unsupported hinge evidence model')
    up=-a['c2w'][:,:3,1].mean(0);up/=np.linalg.norm(up)
    right=a['c2w'][0,:3,0].copy();right-=up*(right@up);right/=np.linalg.norm(right)
    R=np.stack([right,up,np.cross(right,up)],1);world_scale=float(np.median(a['depth']))
    provenance=[];cache={}
    def mask(binding):
        key=(binding['data']['path'],binding['candidate'])
        if key not in cache:
            # Every observation is accompanied by a manifest bound to this geometry.
            md=read_json(verify(binding['manifest']))
            if md['geometry_manifest']!=reference(gm):raise ValueError('Cross-source mask binding')
            if md['data']!=binding['data']:raise ValueError('Mask data binding mismatch')
            with np.load(verify(binding['data'])) as z:
                ids=z['ids'].tolist();q=z['masks'][ids.index(binding['candidate'])].copy()
            if q.shape!=(n,H,W) or not q.any():raise ValueError('Missing required observed mask')
            cache[key]=q;provenance.append(binding)
        return cache[key].copy()
    masks=[mask(e['observation']) for e in d['entities']];ids=[e['id'] for e in d['entities']]
    # Visible support normal from a semantically reviewed horizontal surface.
    support=[i for i,e in enumerate(d['entities']) if e['representation']=='horizontal_surface']
    if support:
        pts,_=points_for_mask(a,masks[support[0]],max_points=300)
        pts=pts-np.median(pts,0)
        for _ in range(3):
            _,_,vt=np.linalg.svd(pts,full_matrices=False);normal=vt[-1];err=np.abs(pts@normal);pts=pts[err<=np.quantile(err,.8)]
        if abs(normal@up)>.55:up=normal*np.sign(normal@up)
        right=a['c2w'][0,:3,0].copy();right-=up*(right@up);right/=np.linalg.norm(right);R=np.stack([right,up,np.cross(right,up)],1)
    def estimate(q):
        pts,by=points_for_mask(a,q,max_points=400)
        ctr=[];size=[];valid=[]
        for t,pp in enumerate(by):
            if len(pp)<12:continue
            qq=pp@R;lo,hi=np.quantile(qq,[.03,.97],axis=0);ctr.append((lo+hi)/2);size.append(hi-lo);valid.append(t)
        if not valid:raise ValueError('Insufficient depth support')
        centers=np.array([np.interp(np.arange(n),valid,np.array(ctr)[:,k]) for k in range(3)]).T
        centers=median_filter(centers,size=(5,1),mode='nearest')
        # Largest visible-area quartile reduces truncation bias, no guessed image points.
        area=q.sum((1,2))[valid];keep=area>=np.quantile(area,.75)
        sizes=np.median(np.array(size)[keep],0);sizes=np.maximum(sizes,world_scale*.003)
        return centers@R.T,sizes,by
    def makepart(name,kind,c,size):return dict(id=name,kind=kind,canonical_to_entity=box_matrix(c,size).tolist())
    output=[];notes=[];initialized={}
    order=list(range(len(d['entities'])))
    ownership_masks=[q.copy() for q in masks];occupied=np.zeros((n,H,W),bool)
    for q in ownership_masks:q &= ~occupied;occupied |= q
    if hinge_model=='joint_visibility':
        from .joint_visibility import dependency_order
        order=dependency_order(d['entities'],d.get('relations',[]))
    for entity_index in order:
        spec=d['entities'][entity_index];q=masks[entity_index]
        eid=spec['id'];centers,size,by=estimate(q);rep=spec['representation'];motion=spec['motion']
        shown = spatial_visibility(spatial.get(eid, {}), n)
        fit_mask = q & shown[:, None, None]
        T=np.tile(np.eye(4),(1 if motion=='static' else n,1,1));T[:,:3,:3]=R;T[:,:3,3]=np.median(centers,0) if motion=='static' else centers
        parts=[makepart('occupancy','box',[0,0,0],size)];deformation=None
        note=dict(entity=eid,representation=rep,coordinate_source='same-source mask/depth quantiles',priors=[])
        if rep=='horizontal_surface':
            pts,_=points_for_mask(a,q,max_points=300);qq=pts@R;lo,hi=np.quantile(qq,[.02,.98],axis=0);height=np.median(qq[:,1]);center=(lo+hi)/2;center[1]=height
            T[0,:3,3]=R@center;thickness=max((hi[0]-lo[0])*.025,world_scale*.003)
            parts=[makepart('support_surface','box',[0,-thickness/2,0],[hi[0]-lo[0],thickness,hi[2]-lo[2]])]
            note['priors']=['hidden slab thickness is a bounded generic prior']
        elif rep=='two_hinge_human' and eid in spatial:
            from .temporal_occupancy import propagate
            if spatial[eid]['kind']!=rep:raise ValueError('Spatial hypothesis representation differs')
            bodyR = None
            if 'facing' not in spatial[eid] and 'facing' in spec:
                orient=spec['facing']
                if orient=='camera':
                    bodyR=R@np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
                elif orient=='image_right':bodyR=R
                elif orient=='image_left':bodyR=R@np.diag([-1,1,-1])
                else:raise ValueError('Unsupported semantic facing')
            human = spatial[eid]
            if bodyR is None and 'facing' not in human:
                human = dict(human, facing=dict(evidence='Facing unspecified in spatial and scene plans'))
            _,trajectory=propagate(human,a,fit_mask)
            T,parts,deformation,lift,direction=fit_spatial_human(human,trajectory,a,fit_mask,up,bodyR)
            motion='deformable'
            note.update(coordinate_source='source-bound agent image hypothesis plus bidirectional visible tracks',
                spatial_hypotheses=d['spatial_hypotheses'],temporal_occupancy=trajectory,spatial_lift=lift,facing=direction,
                priors=['shared body segment proportions','agent coarse key poses including offscreen hypotheses','hidden depth is approximate'],
                whole_shape_inference='coarse body evidence and later frames; no mandatory complete head')
        elif rep=='two_hinge_human':
            headmask=mask(spec['head_observation']);headmask &=q
            from .amodal_anchor_v22 import estimate_spherical_anchor
            foreground=np.zeros_like(headmask)
            for relation in d.get('relations',[]):
                if relation.get('relation')=='occludes' and relation.get('object')==eid:
                    foreground|=masks[ids.index(relation['subject'])]
            head,diameter,anchor_report=estimate_spherical_anchor(headmask,a,foreground,diameter_axis=spec.get('anchor_diameter_axis','horizontal'),center_model=spec.get('anchor_center_model','sphere'))
            ratio=float(spec.get('anchor_to_body_ratio',.16))
            if not .08<=ratio<=.3:raise ValueError('Unsupported semantic anchor/body proportion')
            height=diameter/ratio
            note['anchor_to_body_ratio']=ratio
            note['proportion_status']='semantic prior, not observed whole-body measurement'
            note['amodal_anchor']=anchor_report
            note['whole_shape_inference']='shared anchor scale divided by semantic head/body ratio, root from articulated anchor offset'
            if 'posture' not in spec:raise ValueError('Human proxy requires an explicit semantic posture prior')
            posture=spec['posture'];priors={'standing':[0.,0.],'crouching':[1.2,-1.2],'seated':[1.55,-1.55]}
            if posture not in priors:raise ValueError('Unknown posture')
            angles=torch.tensor([priors[posture]]*n);local,landmarks=human_transforms(torch.tensor(height),angles)
            # Sagittal direction follows semantic orientation, not guessed coordinates.
            orient=spec.get('facing','image_right')
            if orient=='camera':
                yaw=np.pi/2;Rot=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]]);bodyR=R@Rot
            elif orient=='image_right':bodyR=R
            elif orient=='image_left':bodyR=R@np.diag([-1,1,-1])
            else:raise ValueError('Unsupported semantic facing')
            roots=head-landmarks[:,0].numpy()@bodyR.T
            if spec.get('root_motion')=='stationary':
                roots[:]=np.median(roots[anchor_report['trusted_scale_frames']],0)
            T=np.tile(np.eye(4),(n,1,1));T[:,:3,:3]=bodyR;T[:,:3,3]=roots;motion='deformable'
            parts=[dict(id=name,kind=kind,canonical_to_entity=local[0,j].tolist()) for j,(name,kind) in enumerate(zip(HUMAN_IDS,HUMAN_KINDS))]
            deformation=dict(schema=SCHEMA,part_ids=HUMAN_IDS,part_kinds=HUMAN_KINDS,part_to_entity=local.tolist(),joint_names=['knee','waist'],joint_angles=angles.tolist(),body_height=height,state_source=['automatic_head_mask_depth_with_posture_prior']*n)
            note['priors']=['shared human proportions','semantic initial posture','unobserved foot support is unverified; no invented floor']
            note['posture_prior']=posture
            note['posture_prior_status']='Declared semantic prior; hidden knee/waist pose is not established by the visible head'
        elif rep=='axial_assembly':
            # Generic elongated occupancy: source-mask horizontal principal extent,
            # per-section depth samples; no animal-specific lengths or image points.
            qlocal=[]
            for t,pp in enumerate(by):
                if len(pp)>12:qlocal.append((pp-centers[t])@R)
            local=np.concatenate(qlocal);axis=int(np.argmax(size));edges=np.linspace(-size[axis]/2,size[axis]/2,int(spec.get('sections',5))+1)
            parts=[]
            for j in range(len(edges)-1):
                section=local[(local[:,axis]>=edges[j])&(local[:,axis]<=edges[j+1])]
                if len(section)<12:continue
                lo,hi=np.quantile(section,[.03,.97],axis=0);ss=np.maximum(hi-lo,world_scale*.003)
                parts.append(makepart('section_'+str(j),'box',(lo+hi)/2,ss))
            if not parts:raise ValueError('No supported axial sections')
            note['priors']=['shared axial sections approximate elongated visible occupancy','hidden cross-section remains uncertain','no fine limbs']
        elif rep=='observed_assembly':
            parts=[]
            for sub in spec['parts']:
                sq=mask(sub['observation'])&q
                sc,ss,_=estimate(sq)
                # Use frames where the component is actually visible; root from object.
                valid=sq.sum((1,2))>12
                offset=np.median((sc[valid]-centers[valid])@R,0)
                parts.append(makepart(sub['id'],sub['kind'],offset,ss))
            note['priors']=['primitive cross-sections approximate observed component shapes']
        elif rep=='hollow_revolute':
            base_mask=mask(spec['base_observation'])&q;lid_mask=mask(spec['lid_observation'])&q
            base,size,basepoints=estimate(base_mask);_,_,lidpoints=estimate(lid_mask)
            # Base is supported by table; align vertical and estimate XZ footprint PCA.
            cov=[]
            for pp in basepoints:
                if len(pp)>12:cov.append(pp)
            qq=np.concatenate(cov)@R;_,v=np.linalg.eigh(np.cov(qq[:,[0,2]].T));axis=v[:,-1]
            if axis[0]<0:axis=-axis
            yaw=np.arctan2(-axis[1],axis[0]);co,si=np.cos(yaw),np.sin(yaw);B=R@np.array([[co,0,si],[0,1,0],[-si,0,co]])
            aligned=np.concatenate(cov)@B;lo,hi=np.quantile(aligned,[.03,.97],axis=0);ww,hh,dd=np.maximum(hi-lo,world_scale*.003);center=B@((lo+hi)/2)
            # Shared lid length is measured from visible lid planes, not copied
            # from a potentially occluded base point-cloud depth extent.
            lengths=[];frames=[];visibility=[]
            for t,pp in enumerate(lidpoints):
                if len(pp)<20:continue
                yz=(pp@B)[:,1:];_,_,vt=np.linalg.svd(yz-np.median(yz,0),full_matrices=False)
                projected=yz@vt[0];lengths.append(float(np.diff(np.quantile(projected,[.02,.98]))[0]));frames.append(t)
                iy,ix=np.nonzero(lid_mask[t]);pixel_width=max(float(np.quantile(ix,.98)-np.quantile(ix,.02)),1.)
                visibility.append(float(lid_mask[t].sum()/pixel_width**2))
            if len(lengths)<3:raise ValueError('Shared lid size unobservable')
            from .lid_dimension import shared_lid_extent
            shared_length,length_evidence=shared_lid_extent(lengths,visibility)
            note['shared_lid_length_evidence']={'value':shared_length,'frames':frames,'method':length_evidence['method'],'selection':length_evidence,'per_frame_length':lengths,'per_frame_visibility':visibility,'base_depth_estimate':float(dd)}
            dd=shared_length
            thick=min(ww*.025,hh*.16)
            baseT=np.tile(np.eye(4),(n,1,1));baseT[:,:3,:3]=B;baseT[:,:3,3]=center
            if hinge_model in ('shared_surface','joint_visibility'):
                from .hinge_surface_v24 import solve_hinge,lid_matrix
            else:
                from .hinge_sequence_v21 import solve_hinge,lid_matrix
            kwargs={}
            if hinge_model=='joint_visibility':
                from .joint_visibility import constraints_for
                kwargs['visibility_constraints']=constraints_for(eid,ownership_masks[entity_index],initialized,d.get('relations',[]),mask)
            try:values,hinge_side,hinge_report=solve_hinge(lidpoints,lid_mask,baseT,ww,hh,dd,thick,a,**kwargs)
            except ValueError as exc:
                if hasattr(exc,'report'):write_json(p/'hinge_unresolved.json',dict(entity=eid,plan=reference(plan_path),report=exc.report))
                raise
            lid_thickness=hinge_report.get('lid_thickness',thick)
            if np.ptp(values)<.15:raise ValueError('Lid motion not resolved')
            names=['bottom','left','right','front','rear','lid'];timeline=[]
            for theta in values:
                timeline.append([box_matrix([0,-hh/2+thick/2,0],[ww,thick,dd]),box_matrix([-ww/2+thick/2,0,0],[thick,hh,dd]),box_matrix([ww/2-thick/2,0,0],[thick,hh,dd]),box_matrix([0,0,dd/2-thick/2],[ww,hh,thick]),box_matrix([0,0,-dd/2+thick/2],[ww,hh,thick]),lid_matrix(ww,lid_thickness,dd,hh,theta,hinge_side)])
            T=np.tile(np.eye(4),(n,1,1));T[:,:3,:3]=B;T[:,:3,3]=center;motion='deformable'
            parts=[dict(id=name,kind='box',canonical_to_entity=timeline[0][j].tolist()) for j,name in enumerate(names)]
            state_source='automatic_shared_shape_first_hit_hinge_initialization' if hinge_model in ('shared_surface','joint_visibility') else 'automatic_component_depth_normal_hinge_initialization'
            if hinge_model=='joint_visibility':state_source='automatic_source_positive_joint_visibility_hinge_initialization'
            deformation=dict(schema=SCHEMA,part_ids=names,part_kinds=['box']*6,part_to_entity=np.array(timeline).tolist(),joint_names=['lid_hinge'],joint_angles=values[:,None].tolist(),state_source=[state_source]*n)
            note['hinge_sequence']=hinge_report
            note['priors']=['rectangular hollow base','single rear-edge hinge; side ambiguity requires visual review','shared base extent and lid footprint','signed angle sequence selected jointly from depth, projection and temporal evidence']
            if hinge_model in ('shared_surface','joint_visibility'):note['priors']+=['lower rear-edge contact hinge','one shared solid lid thickness independent of wall thickness','exact camera rays with depth likelihood conditional on valid first hits']
            if hinge_model=='joint_visibility':note['priors']+=['declared observed background components initialized first','bidirectional source-positive visibility rejects incompatible candidates at unchanged width160/min20/max.12 limits']
        elif rep=='box':
            note['priors']=['unobserved transverse extent uses conservative depth-quantile initialization; requires spatial review']
            if eid in spatial:
                from .temporal_occupancy import propagate,lift_box
                if spatial[eid]['kind']!='box':raise ValueError('Spatial hypothesis representation differs')
                boxes,trajectory=propagate(spatial[eid],a,fit_mask)
                centers,size,lift=lift_box(boxes,a,fit_mask,R,shown)
                pose_spec = spatial[eid].get('rigid_pose')
                rotations = R
                if pose_spec:
                    from .rigid_pose import fit_pose
                    if motion != 'rigid':
                        raise ValueError('Moving rigid pose requires rigid scene motion')
                    centers, size, rotations, pose_report = fit_pose(pose_spec, a, boxes, centers, size, R, shown, mask=fit_mask,
                                                                    rgb=a['rgb'], workdir=p/'object_sfm'/eid)
                    lift['rigid_pose'] = pose_report
                T=np.tile(np.eye(4),(1 if motion=='static' else n,1,1));T[:,:3,:3]=rotations
                T[:,:3,3]=np.median(centers[shown],0) if motion=='static' else centers
                parts=[makepart('occupancy','box',[0,0,0],size)]
                if pose_spec and pose_spec.get('parts'):
                    parts = [makepart(p['id'], 'box', p['center'] * size, p['size'] * size)
                             for p in pose_spec['parts']]
                note.update(coordinate_source='source-bound agent complete image boxes and visible anchor tracks',
                    spatial_hypotheses=d['spatial_hypotheses'],temporal_occupancy=trajectory,spatial_lift=lift,
                    priors=['agent complete occupancy offsets','shared physical dimensions','unobserved transverse thickness'])
                if pose_spec:
                    note['priors'] = ['shared rigid dimensions', 'rotation and partial shape from sparse source landmarks']
        else:raise ValueError('Unsupported representation '+rep)
        entity=dict(id=eid,label=spec['label'],motion=motion,parts=parts,entity_to_world=T.tolist(),observed=q.any((1,2)).tolist(),renderable=shown.tolist(),fit_constraints={'lock_yaw':True},initialization=note)
        if 'semantic_style' in spec:entity['semantic_style']=copy.deepcopy(spec['semantic_style'])
        entity['fit_constraints'].update(spec.get('fit_constraints',{}))
        if eid in spatial:
            # The old visible-fragment surface objective would undo amodal placement.
            # This entity has already undergone its joint image-space/3D solve.
            entity['fit_constraints'].update(lock_shape=True,lock_root=True,lock_joint=True)
        if rep=='two_hinge_human':
            entity['fit_constraints']['lock_shape']=True
            if eid not in spatial and spec.get('root_motion')!='stationary':
                entity['fit_constraints']['lock_joint']=True
                note['hidden_pose_policy']='head-only moving-root evidence cannot identify knee/waist separately; retain semantic initial posture'

        if deformation:entity['deformation']=deformation
        if rep=='hollow_revolute':
            entity['component_observations']={'lid':spec['lid_observation']}
            entity['fit_constraints'].update(lock_shape=True,lock_root=True,lock_joint=True)
        if rep=='two_hinge_human' and spec.get('head_observation'):entity['component_observations']={'head':spec['head_observation']}
        if rep=='two_hinge_human':entity['observation_contract']={'silhouette_mode':'partial','omitted_parts':['fine limbs'],'evidence':'User-defined coarse body representation'}
        output.append(entity);notes.append(note);initialized[eid]=entity
    if hinge_model=='joint_visibility':
        output.sort(key=lambda e:ids.index(e['id']));notes.sort(key=lambda e:ids.index(e['entity']))
    # Resolve only observed ownership priority; do not invent hidden masks.
    # Keep the source silhouettes as evidence for clipped bodies. An assigned
    # ownership map cannot distinguish absence from overlapping observations.
    np.savez_compressed(p/'source_masks.npz', masks=np.asarray(masks), ids=np.asarray(ids))
    occupied=np.zeros((n,H,W),bool)
    for j in range(len(masks)):masks[j]&=~occupied;occupied|=masks[j]
    entities=[dict(id=e['id'],label=e['label'],motion=e['motion'],segmentation_prompt=e['label'],confidence=.5,parts=[dict(id=x['id'],kind=x['kind']) for x in e['parts']]) for e in output]
    hyp=dict(schema='scene_baseline.hypothesis.v1',actor=d['actor'],geometry_manifest_sha256=reference(gm)['sha256'],entities=entities,relations=d.get('relations',[]),tool_requests=[])
    write_json(p/'hypothesis.json',hyp);np.savez_compressed(p/'masks.npz',masks=np.array(masks),ids=np.array(ids));import_masks(gm,p/'hypothesis.json',p/'masks.npz',p/'masks')
    scene=dict(schema='scene_baseline.scene.v1',geometry_manifest=reference(gm),hypothesis=reference(p/'hypothesis.json'),masks_manifest=reference(p/'masks/manifest.json'),source_masks=reference(p/'source_masks.npz'),coordinate_frame='VGGT world',ground_normal=up.tolist(),entities=output,relations=d.get('relations',[]),stage='automatic_observation_initialization_requires_review',limitations=['single-view predicted geometry is not truth','hidden proportions and topology are explicit semantic priors','no inherited scene; optional source-bound agent image hypotheses are not measured hidden truth'])
    if d.get('camera_calibration'):
        scene['camera_calibration'] = d['camera_calibration']
    validate_scene(scene,n);write_json(p/'scene.json',scene);write_json(p/'initialization_provenance.json',dict(plan=reference(plan_path),source_geometry=reference(gm),observations=provenance,decisions=notes,inherited_scene=False,manual_pixel_coordinates=False,agent_image_hypotheses=d.get('spatial_hypotheses'),automatic_acceptance=False))
    print('INITIALIZED',p,flush=True);return p/'scene.json'

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();initialize(a.plan,a.out)
